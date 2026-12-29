/* SPDX-License-Identifier: MIT */
/*
 * Host unit tests for M7 Phoenix (gfx1103) RADV WDDM2 prep:
 * 1. Aligned GPU VA reservation in radv_wddm2_bo_create for high-alignment BOs
 *    (GFX11 ge_rings_bo 2 MiB 32-bit, 32-bit 64 KiB, 64-bit 256 KiB), R2
 *    idle-proven VA destruction, error-unwind VA free on Map/MakeResident
 *    failure, non-power-of-two rejection, and BC-250 R1 + BO cache invariance.
 * 2. VK_EXT_transform_feedback gating on GFX11/GFX11_5 when !ws->supports_gds,
 *    keeping GFX10 (BC-250), GFX12, and supports_gds == true enabled.
 * 3. Default bc250_progress_gpu = false on gfx_level >= GFX11 (Design A
 *    kernel-merged progress fence) while keeping GFX10/GFX10_3 at true and
 *    honoring host policy overrides.
 * 4. BC25 caps parity in radv_wddm2_try_bc250: memory_bandwidth_gbps,
 *    sparse_va_size PRT WA subtraction (with underflow guard), and
 *    ac_fill_attribute_ring_info on GFX11.
 */

#undef VK_USE_PLATFORM_WAYLAND_KHR
#undef VK_USE_PLATFORM_XLIB_KHR
#undef VK_USE_PLATFORM_XLIB_XRANDR_EXT

#include <inttypes.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ac_barrier.h"
#include "ac_gpu_info.h"
#include "ac_surface.h"
#include "common/ac_linux_drm.h"
#include "common/amd_family.h"
#include "nir.h"
#include "nir_builder.h"
#include "radv_cmd_buffer.h"
#include "radv_device.h"
#include "radv_entrypoints.h"
#include "radv_image.h"
#include "radv_instance.h"
#include "radv_physical_device.h"
#include "radv_pipeline_cache.h"
#include "radv_pipeline_graphics.h"
#include "radv_queue.h"
#include "radv_radeon_winsys.h"
#include "radv_shader.h"
#include "radv_shader_graphics.h"
#include "sid.h"
#include "tools/radv_debug.h"
#include "util/bc250_env.h"
#include "util/bc250_host_bootstrap.h"
#include "util/macros.h"
#include "util/u_debug.h"
#include "vk_command_pool.h"
#include "vk_common_entrypoints.h"
#include "vk_dx_adapter_info.h"
#include "vk_wddm2_dispatch_table.h"
#include "winsys/common/radv_winsys_cs.h"
#include "winsys/wddm2/radv_wddm2_bc250.h"
#include "winsys/wddm2/radv_wddm2_bo.h"
#include "winsys/wddm2/radv_wddm2_cs.h"
#include "winsys/wddm2/radv_wddm2_cs_placement.h"
#include "winsys/wddm2/radv_wddm2_winsys.h"
#include "winsys/wddm2/radv_wddm2_winsys_public.h"

#ifdef Status
#undef Status
#endif

#ifdef _WIN32
#include <windows.h>
#endif

static unsigned checks, failures;

#define CHECK(cond)                                                                                                    \
   do {                                                                                                                \
      checks++;                                                                                                        \
      if (!(cond)) {                                                                                                   \
         failures++;                                                                                                   \
         fprintf(stderr, "FAIL %s:%u: %s\n", __func__, __LINE__, #cond);                                               \
      }                                                                                                                \
   } while (0)

static void
wr32(uint8_t *p, uint32_t off, uint32_t v)
{
   memcpy(p + off, &v, sizeof(v));
}

static void
wr64(uint8_t *p, uint32_t off, uint64_t v)
{
   memcpy(p + off, &v, sizeof(v));
}

/* ------------------------------------------------------------------ *
 * Test 1: Aligned GPU VA reservation, R2 ownership, error unwind, cache
 * ------------------------------------------------------------------ */

struct va_range {
   uint64_t base;
   uint64_t size;
   bool live;
};

struct alloc_rec {
   uint32_t handle;
   bool live;
};

struct align_mock_host {
   uint32_t next_handle;
   /* 4 KiB-aligned cursors to reproduce VidMm 4 KiB MapGpuVirtualAddress placement. */
   uint64_t next_map_va_32;
   uint64_t next_map_va_64;
   /* 64 KiB-aligned (non-2 MiB-aligned) cursors for ReserveGpuVirtualAddress. */
   uint64_t next_res_va_32;
   uint64_t next_res_va_64;
   uint64_t next_res_va_replay;

   struct alloc_rec allocs[64];
   unsigned alloc_count;
   struct va_range reserves[64];
   unsigned reserve_count;

   unsigned reserve_calls;
   unsigned free_va_calls;
   unsigned map_calls;
   unsigned destroy_calls;
   unsigned bad_reserve_granularity;
   unsigned bad_map_bounds;
   unsigned double_free_va;

   uint64_t last_free_va_base;
   uint64_t last_free_va_size;
   uint32_t last_alloc_heap;
   uint64_t last_alloc_gem_flags;

   bool fail_next_map;
   bool fail_next_resident;
   bool fail_next_free_va;
   uint64_t override_next_reserve_va;
   uint64_t override_next_map_va;
};

static struct alloc_rec *
align_find_alloc(struct align_mock_host *m, uint32_t h)
{
   for (unsigned i = 0; i < m->alloc_count; i++) {
      if (m->allocs[i].handle == h)
         return &m->allocs[i];
   }
   return NULL;
}

static unsigned
align_live_reserves(const struct align_mock_host *m)
{
   unsigned n = 0;
   for (unsigned i = 0; i < m->reserve_count; i++)
      n += m->reserves[i].live ? 1u : 0u;
   return n;
}

static unsigned
align_live_allocs(const struct align_mock_host *m)
{
   unsigned n = 0;
   for (unsigned i = 0; i < m->alloc_count; i++)
      n += m->allocs[i].live ? 1u : 0u;
   return n;
}

static int32_t
align_mock_dispatch(void *userdata, uint32_t op, void *arg)
{
   struct align_mock_host *m = (struct align_mock_host *)userdata;

   switch (op) {
   case BC250_HOST_CHECK_STATUS:
   case BC250_HOST_REPORT_LOST:
   case BC250_HOST_RETAG_ALLOCATION:
   case BC250_HOST_WaitForSynchronizationObjectFromCpu:
      return STATUS_SUCCESS;

   case BC250_HOST_CreateAllocation2: {
      D3DKMT_CREATEALLOCATION *ca = (D3DKMT_CREATEALLOCATION *)arg;
      if (m->alloc_count >= ARRAY_SIZE(m->allocs))
         return STATUS_NO_MEMORY;
      struct alloc_rec *a = &m->allocs[m->alloc_count++];
      a->handle = ++m->next_handle;
      a->live = true;
      if (ca->pAllocationInfo2[0].pPrivateDriverData &&
          ca->pAllocationInfo2[0].PrivateDriverDataSize >= sizeof(struct bc250_alloc_blob)) {
         struct bc250_alloc_blob blob;
         memcpy(&blob, ca->pAllocationInfo2[0].pPrivateDriverData, sizeof(blob));
         if (blob.magic == BC250_ALLOC_MAGIC) {
            m->last_alloc_heap = blob.preferred_heap;
            m->last_alloc_gem_flags = blob.gem_flags;
         }
      }
      ca->pAllocationInfo2[0].hAllocation = a->handle;
      return STATUS_SUCCESS;
   }

   case BC250_HOST_DestroyAllocation2: {
      const D3DKMT_DESTROYALLOCATION2 *da = (const D3DKMT_DESTROYALLOCATION2 *)arg;
      m->destroy_calls++;
      for (unsigned i = 0; i < da->AllocationCount; i++) {
         struct alloc_rec *a = align_find_alloc(m, da->phAllocationList[i]);
         if (a)
            a->live = false;
      }
      return STATUS_SUCCESS;
   }

   case BC250_HOST_ReserveGpuVirtualAddress: {
      D3DDDI_RESERVEGPUVIRTUALADDRESS *r = (D3DDDI_RESERVEGPUVIRTUALADDRESS *)arg;
      m->reserve_calls++;
      if (!r->Size || (r->Size & 0xFFFFull) != 0 || (r->MinimumAddress & 0xFFFFull) != 0 ||
          (r->MaximumAddress & 0xFFFFull) != 0 || (r->BaseAddress & 0xFFFFull) != 0) {
         m->bad_reserve_granularity++;
         return STATUS_INVALID_PARAMETER;
      }
      if (m->reserve_count >= ARRAY_SIZE(m->reserves))
         return STATUS_NO_MEMORY;
      uint64_t va;
      if (m->override_next_reserve_va) {
         va = m->override_next_reserve_va;
         m->override_next_reserve_va = 0;
      } else if (r->BaseAddress) {
         va = r->BaseAddress;
      } else if (r->MinimumAddress == RADV_WDDM2_32BIT_HEAP_START) {
         va = m->next_res_va_32;
         m->next_res_va_32 += r->Size + 0x10000ull;
      } else if (r->MinimumAddress == RADV_WDDM2_REPLAY_HEAP_START) {
         va = m->next_res_va_replay;
         m->next_res_va_replay += r->Size + 0x10000ull;
      } else {
         va = m->next_res_va_64;
         m->next_res_va_64 += r->Size + 0x10000ull;
      }
      if (va < r->MinimumAddress || (r->MaximumAddress && va + r->Size > r->MaximumAddress))
         return STATUS_NO_MEMORY;
      r->VirtualAddress = va;
      m->reserves[m->reserve_count++] = (struct va_range){
         .base = va,
         .size = r->Size,
         .live = true,
      };
      return STATUS_SUCCESS;
   }

   case BC250_HOST_FreeGpuVirtualAddress: {
      const D3DKMT_FREEGPUVIRTUALADDRESS *f = (const D3DKMT_FREEGPUVIRTUALADDRESS *)arg;
      m->free_va_calls++;
      if (m->fail_next_free_va) {
         m->fail_next_free_va = false;
         return STATUS_UNSUCCESSFUL;
      }
      m->last_free_va_base = f->BaseAddress;
      m->last_free_va_size = f->Size;
      for (unsigned i = 0; i < m->reserve_count; i++) {
         if (m->reserves[i].base == f->BaseAddress && m->reserves[i].size == f->Size) {
            if (!m->reserves[i].live)
               m->double_free_va++;
            m->reserves[i].live = false;
            return STATUS_SUCCESS;
         }
      }
      return STATUS_SUCCESS;
   }

   case BC250_HOST_MapGpuVirtualAddress: {
      D3DDDI_MAPGPUVIRTUALADDRESS *mv = (D3DDDI_MAPGPUVIRTUALADDRESS *)arg;
      m->map_calls++;
      if (m->fail_next_map) {
         m->fail_next_map = false;
         return STATUS_NO_MEMORY;
      }
      const uint64_t bytes = mv->SizeInPages * 4096ull;
      if (mv->BaseAddress) {
         /* When mapping into a reserved range, verify the mapped span lies inside it. */
         bool in_reserved = false;
         for (unsigned i = 0; i < m->reserve_count; i++) {
            if (m->reserves[i].live && mv->BaseAddress >= m->reserves[i].base &&
                mv->BaseAddress + bytes <= m->reserves[i].base + m->reserves[i].size) {
               in_reserved = true;
               break;
            }
         }
         if (mv->BaseAddress < RADV_WDDM2_REPLAY_HEAP_START && !in_reserved)
            m->bad_map_bounds++;
         if (m->override_next_map_va) {
            mv->VirtualAddress = m->override_next_map_va;
         } else {
            mv->VirtualAddress = mv->BaseAddress;
         }
      } else if (mv->MinimumAddress == RADV_WDDM2_32BIT_HEAP_START) {
         mv->VirtualAddress = m->next_map_va_32;
         m->next_map_va_32 += bytes;
      } else {
         mv->VirtualAddress = m->next_map_va_64;
         m->next_map_va_64 += bytes;
      }
      mv->PagingFenceValue = 1;
      return STATUS_SUCCESS;
   }

   case BC250_HOST_MakeResident: {
      D3DDDI_MAKERESIDENT *mr = (D3DDDI_MAKERESIDENT *)arg;
      if (m->fail_next_resident) {
         m->fail_next_resident = false;
         return STATUS_NO_MEMORY;
      }
      mr->PagingFenceValue = 1;
      return STATUS_SUCCESS;
   }

   case BC250_HOST_Lock2: {
      static uint8_t dummy_map[4096];
      D3DKMT_LOCK2 *lk = (D3DKMT_LOCK2 *)arg;
      lk->pData = dummy_map;
      return STATUS_SUCCESS;
   }

   case BC250_HOST_Unlock2:
      return STATUS_SUCCESS;

   default:
      return STATUS_SUCCESS;
   }
}

static void
init_align_ws(struct radv_wddm2_winsys *ws, struct align_mock_host *mock, enum amd_gfx_level gfx_level)
{
   memset(ws, 0, sizeof(*ws));
   memset(mock, 0, sizeof(*mock));
   /* Place 4 KiB-aligned cursors deliberately off 64 KiB boundaries. */
   mock->next_map_va_32 = RADV_WDDM2_32BIT_HEAP_START + 0x1000ull;
   mock->next_map_va_64 = RADV_WDDM2_HEAP_START + 0x1000ull;
   /* Place 64 KiB-aligned reservation cursors off 256 KiB / 2 MiB boundaries. */
   mock->next_res_va_32 = RADV_WDDM2_32BIT_HEAP_START + 0x10000ull;
   mock->next_res_va_64 = RADV_WDDM2_HEAP_START + 0x10000ull;
   mock->next_res_va_replay = RADV_WDDM2_REPLAY_HEAP_START + 0x10000ull;

   ws->bc250 = true;
   ws->adapter_h = 0x100;
   ws->device_h = 0x200;
   ws->paging_queue_h = 0x300;
   ws->paging_fence_h = 0x400;
   ws->gpu_info.gfx_level = gfx_level;
   ws->host.dispatch = align_mock_dispatch;
   ws->host.userdata = mock;
   radv_wddm2_bo_init_functions(ws);
}

static void
finish_align_ws(struct radv_wddm2_winsys *ws)
{
   radv_wddm2_deferred_finish(ws);
   radv_wddm2_bo_pool_finish(ws);
   simple_mtx_destroy(&ws->bo_cache.lock);
   simple_mtx_destroy(&ws->deferred.lock);
   simple_mtx_destroy(&ws->summary.lock);
}

static void
test_aligned_va_reservation(void)
{
   struct radv_wddm2_winsys ws;
   struct align_mock_host mock;
   init_align_ws(&ws, &mock, GFX11);

   /* 1a. GFX11 ge_rings_bo: 768 KiB, 2 MiB alignment, 32-bit VRAM. */
   struct radeon_winsys_bo *zero_bo = NULL;
   VkResult res = ws.base.buffer_create(&ws.base, 4096, 4096, RADEON_DOMAIN_VRAM,
                                        RADEON_FLAG_32BIT | RADEON_FLAG_NO_INTERPROCESS_SHARING |
                                           RADEON_FLAG_INTERNAL,
                                        RADV_BO_PRIORITY_SCRATCH, 0, NULL, &zero_bo);
   CHECK(res == VK_SUCCESS && zero_bo != NULL);
   CHECK(mock.reserve_calls == 0);
   CHECK(radv_wddm2_bo(zero_bo)->reserved_va == 0);

   struct radeon_winsys_bo *ge_rings = NULL;
   const uint32_t align_2m = 2u * 1024u * 1024u;
   res = ws.base.buffer_create(&ws.base, 768u * 1024u, align_2m, RADEON_DOMAIN_VRAM,
                               RADEON_FLAG_32BIT | RADEON_FLAG_DISCARDABLE | RADEON_FLAG_NO_INTERPROCESS_SHARING |
                                  RADEON_FLAG_INTERNAL,
                               RADV_BO_PRIORITY_SCRATCH, 0, NULL, &ge_rings);
   CHECK(res == VK_SUCCESS && ge_rings != NULL);
   if (ge_rings) {
      struct radv_wddm2_bo *wbo = radv_wddm2_bo(ge_rings);
      CHECK(mock.reserve_calls == 1);
      CHECK(mock.bad_reserve_granularity == 0);
      CHECK(mock.bad_map_bounds == 0);
      CHECK((ge_rings->va % align_2m) == 0);
      CHECK(((ge_rings->va >> 16) << 16) == ge_rings->va);
      CHECK(ge_rings->va >= RADV_WDDM2_32BIT_HEAP_START && ge_rings->va < RADV_WDDM2_HEAP_START);
      CHECK(wbo->reserved_va != 0);
      CHECK(wbo->reserved_size >= ge_rings->size);
      CHECK((wbo->reserved_size & 0xFFFFull) == 0);
      CHECK(ge_rings->va >= wbo->reserved_va &&
            ge_rings->va + ge_rings->size <= wbo->reserved_va + wbo->reserved_size);

      /* 1d. Deferred R2 destruction: must hold VA while GPU work is in flight, then free exact reservation. */
      const uint64_t saved_res_va = wbo->reserved_va;
      const uint64_t saved_res_size = wbo->reserved_size;
      uint64_t fence_val = 0;
      struct radv_wddm2_tracker *tracker = radv_wddm2_tracker_attach(&ws, 0x500, &fence_val, 0x600);
      CHECK(tracker != NULL);
      radv_wddm2_tracker_publish(tracker, 1);

      const unsigned frees_before = mock.free_va_calls;
      ws.base.buffer_destroy(&ws.base, ge_rings);
      CHECK(mock.free_va_calls == frees_before);
      CHECK(p_atomic_read(&ws.deferred.count) == 1);
      CHECK(align_live_reserves(&mock) == 1);

      /* Complete queue work and detach tracker; deferred drain must free the exact reservation. */
      fence_val = 1;
      radv_wddm2_tracker_detach(&ws, tracker, true);
      radv_wddm2_deferred_drain(&ws);
      CHECK(mock.free_va_calls == frees_before + 1);
      CHECK(mock.last_free_va_base == saved_res_va);
      CHECK(mock.last_free_va_size == saved_res_size);
      CHECK(align_live_reserves(&mock) == 0);
      CHECK(mock.double_free_va == 0);
   }
   if (zero_bo)
      ws.base.buffer_destroy(&ws.base, zero_bo);

   /* 1b. 32-bit BO requesting 64 KiB alignment must also reserve and align to 64 KiB. */
   struct radeon_winsys_bo *bo_32_64k = NULL;
   const unsigned res_before_64k = mock.reserve_calls;
   res = ws.base.buffer_create(&ws.base, 65536, 65536, RADEON_DOMAIN_VRAM,
                               RADEON_FLAG_32BIT | RADEON_FLAG_NO_INTERPROCESS_SHARING | RADEON_FLAG_INTERNAL,
                               RADV_BO_PRIORITY_SCRATCH, 0, NULL, &bo_32_64k);
   CHECK(res == VK_SUCCESS && bo_32_64k != NULL);
   if (bo_32_64k) {
      CHECK(mock.reserve_calls == res_before_64k + 1);
      CHECK((bo_32_64k->va % 65536u) == 0);
      CHECK(radv_wddm2_bo(bo_32_64k)->reserved_va != 0);
      ws.base.buffer_destroy(&ws.base, bo_32_64k);
      CHECK(align_live_reserves(&mock) == 0);
   }

   /* 1c. 64-bit BO requesting 256 KiB alignment (GFX11 SW_256KB_* vkAllocateMemory). */
   struct radeon_winsys_bo *bo_64_256k = NULL;
   const unsigned res_before_256k = mock.reserve_calls;
   res = ws.base.buffer_create(&ws.base, 262144, 262144, RADEON_DOMAIN_VRAM,
                               RADEON_FLAG_NO_INTERPROCESS_SHARING, RADV_BO_PRIORITY_VIRTUAL, 0, NULL, &bo_64_256k);
   CHECK(res == VK_SUCCESS && bo_64_256k != NULL);
   if (bo_64_256k) {
      CHECK(mock.reserve_calls == res_before_256k + 1);
      CHECK((bo_64_256k->va % 262144u) == 0);
      CHECK(radv_wddm2_bo(bo_64_256k)->reserved_va != 0);
      ws.base.buffer_destroy(&ws.base, bo_64_256k);
      CHECK(align_live_reserves(&mock) == 0);
   }

   /* 1e-i. Error unwind: MapGpuVirtualAddress failure frees reserved VA and destroys allocation. */
   struct radeon_winsys_bo *fail_map_bo = NULL;
   const unsigned res_before_fail_map = mock.reserve_calls;
   const unsigned free_before_fail_map = mock.free_va_calls;
   mock.fail_next_map = true;
   res = ws.base.buffer_create(&ws.base, 768u * 1024u, align_2m, RADEON_DOMAIN_VRAM,
                               RADEON_FLAG_32BIT | RADEON_FLAG_NO_INTERPROCESS_SHARING | RADEON_FLAG_INTERNAL,
                               RADV_BO_PRIORITY_SCRATCH, 0, NULL, &fail_map_bo);
   CHECK(res != VK_SUCCESS && fail_map_bo == NULL);
   CHECK(mock.reserve_calls == res_before_fail_map + 1);
   CHECK(mock.free_va_calls == free_before_fail_map + 1);
   CHECK(align_live_reserves(&mock) == 0);
   CHECK(align_live_allocs(&mock) == 0);

   /* 1e-ii. Error unwind: MakeResident failure frees reserved VA and destroys allocation. */
   struct radeon_winsys_bo *fail_res_bo = NULL;
   const unsigned res_before_fail_res = mock.reserve_calls;
   const unsigned free_before_fail_res = mock.free_va_calls;
   mock.fail_next_resident = true;
   res = ws.base.buffer_create(&ws.base, 768u * 1024u, align_2m, RADEON_DOMAIN_VRAM,
                               RADEON_FLAG_32BIT | RADEON_FLAG_NO_INTERPROCESS_SHARING | RADEON_FLAG_INTERNAL,
                               RADV_BO_PRIORITY_SCRATCH, 0, NULL, &fail_res_bo);
   CHECK(res != VK_SUCCESS && fail_res_bo == NULL);
   CHECK(mock.reserve_calls == res_before_fail_res + 1);
   CHECK(mock.free_va_calls == free_before_fail_res + 1);
   CHECK(align_live_reserves(&mock) == 0);
   CHECK(align_live_allocs(&mock) == 0);

   /* 1f. R1 fast-path regression guards:
    * - On GFX11, a 64 KiB CS BO with caller alignment=4096 is routed to MTYPE_UC GTT, stays R1
    *   (no reservation), and still enters the BO cache.
    * - 64-bit BO with caller alignment=65536 (BC-250 vkAllocateMemory R1 fast path; bc250kmd honors
    *   BC2A.phys_alignment / info->Alignment up to 1 MiB) stays R1 with no reservation.
    * - Small 64-bit buffer (< 256 KiB) passing GFX11 max_alignment=262144 stays R1 with no reservation.
    * - Capture-phase RADEON_FLAG_REPLAYABLE BO (address == 0, size >= 256 KiB, alignment = 256 KiB)
    *   reserves inside the replay heap and aligns to 256 KiB.
    * - Replay-phase RADEON_FLAG_REPLAYABLE BO (address != 0) stays untouched (no reservation). */
   const enum radeon_bo_flag cs_flags =
      RADEON_FLAG_INTERNAL | RADEON_FLAG_NO_INTERPROCESS_SHARING | RADEON_FLAG_CPU_ACCESS | RADEON_FLAG_GTT_WC |
      RADEON_FLAG_GL2_BYPASS | RADEON_FLAG_READ_ONLY;
   struct radeon_winsys_bo *cs_vram = NULL;
   const unsigned res_before_bc250 = mock.reserve_calls;
   res = ws.base.buffer_create(&ws.base, 65536, 4096, RADEON_DOMAIN_VRAM, cs_flags, RADV_BO_PRIORITY_CS, 0, NULL,
                               &cs_vram);
   CHECK(res == VK_SUCCESS && cs_vram != NULL);
   CHECK(mock.reserve_calls == res_before_bc250);
   if (cs_vram) {
      CHECK(cs_vram->initial_domain == RADEON_DOMAIN_GTT);
      CHECK(mock.last_alloc_heap == BC250_HEAP_GTT);
      CHECK(radv_wddm2_bo(cs_vram)->reserved_va == 0);
      ws.base.buffer_destroy(&ws.base, cs_vram);
      CHECK(p_atomic_read(&ws.bo_cache.count) == 1);
   }

   struct radeon_winsys_bo *app_64k = NULL;
   res = ws.base.buffer_create(&ws.base, 65536, 65536, RADEON_DOMAIN_VRAM, RADEON_FLAG_NO_INTERPROCESS_SHARING, 0, 0,
                               NULL, &app_64k);
   CHECK(res == VK_SUCCESS && app_64k != NULL);
   CHECK(mock.reserve_calls == res_before_bc250);
   if (app_64k) {
      CHECK(radv_wddm2_bo(app_64k)->reserved_va == 0);
      ws.base.buffer_destroy(&ws.base, app_64k);
   }

   struct radeon_winsys_bo *small_64_256k = NULL;
   res = ws.base.buffer_create(&ws.base, 65536, 262144, RADEON_DOMAIN_VRAM, RADEON_FLAG_NO_INTERPROCESS_SHARING, 0, 0,
                               NULL, &small_64_256k);
   CHECK(res == VK_SUCCESS && small_64_256k != NULL);
   CHECK(mock.reserve_calls == res_before_bc250);
   if (small_64_256k) {
      CHECK(radv_wddm2_bo(small_64_256k)->reserved_va == 0);
      ws.base.buffer_destroy(&ws.base, small_64_256k);
   }

   struct radeon_winsys_bo *replay_capture = NULL;
   res = ws.base.buffer_create(&ws.base, 262144, 262144, RADEON_DOMAIN_VRAM,
                               RADEON_FLAG_NO_INTERPROCESS_SHARING | RADEON_FLAG_REPLAYABLE, 0, 0, NULL,
                               &replay_capture);
   CHECK(res == VK_SUCCESS && replay_capture != NULL);
   CHECK(mock.reserve_calls == res_before_bc250 + 1);
   if (replay_capture) {
      CHECK(replay_capture->va >= RADV_WDDM2_REPLAY_HEAP_START &&
            replay_capture->va < RADV_WDDM2_REPLAY_HEAP_START + (4ull << 32));
      CHECK((replay_capture->va % 262144u) == 0);
      CHECK(radv_wddm2_bo(replay_capture)->reserved_va != 0);
      ws.base.buffer_destroy(&ws.base, replay_capture);
      CHECK(align_live_reserves(&mock) == 0);
   }

   struct radeon_winsys_bo *replay = NULL;
   const unsigned res_before_replay = mock.reserve_calls;
   const uint64_t replay_va = RADV_WDDM2_REPLAY_HEAP_START + (16ull << 20);
   res = ws.base.buffer_create(&ws.base, 262144, 262144, RADEON_DOMAIN_VRAM,
                               RADEON_FLAG_NO_INTERPROCESS_SHARING | RADEON_FLAG_REPLAYABLE, 0, replay_va, NULL,
                               &replay);
   CHECK(res == VK_SUCCESS && replay != NULL && replay->va == replay_va);
   CHECK(mock.reserve_calls == res_before_replay);
   if (replay) {
      CHECK(radv_wddm2_bo(replay)->reserved_va == 0);
      ws.base.buffer_destroy(&ws.base, replay);
   }

   /* 1g. Edge cases: 4 KiB-aligned ReserveGpuVirtualAddress return fits cleanly with full
    * va_alignment headroom; moved MapGpuVirtualAddress fails closed with 0 VA/alloc leaks;
    * FreeGpuVirtualAddress refusal during error unwind keeps BO on va_refused and retries;
    * non-power-of-two high alignment is rejected cleanly with 0 leaks. */
   struct radeon_winsys_bo *res_4k_bo = NULL;
   mock.override_next_reserve_va = RADV_WDDM2_32BIT_HEAP_START + 0x1000ull;
   res = ws.base.buffer_create(&ws.base, 768u * 1024u, align_2m, RADEON_DOMAIN_VRAM,
                               RADEON_FLAG_32BIT | RADEON_FLAG_NO_INTERPROCESS_SHARING | RADEON_FLAG_INTERNAL,
                               RADV_BO_PRIORITY_SCRATCH, 0, NULL, &res_4k_bo);
   CHECK(res == VK_SUCCESS && res_4k_bo != NULL);
   if (res_4k_bo) {
      CHECK(res_4k_bo->va == RADV_WDDM2_32BIT_HEAP_START + align_2m);
      CHECK((res_4k_bo->va % align_2m) == 0);
      ws.base.buffer_destroy(&ws.base, res_4k_bo);
      CHECK(align_live_reserves(&mock) == 0);
   }

   struct radeon_winsys_bo *moved_map_bo = NULL;
   const unsigned free_before_moved = mock.free_va_calls;
   mock.override_next_map_va = RADV_WDDM2_32BIT_HEAP_START + 0x3000ull;
   res = ws.base.buffer_create(&ws.base, 768u * 1024u, align_2m, RADEON_DOMAIN_VRAM,
                               RADEON_FLAG_32BIT | RADEON_FLAG_NO_INTERPROCESS_SHARING | RADEON_FLAG_INTERNAL,
                               RADV_BO_PRIORITY_SCRATCH, 0, NULL, &moved_map_bo);
   mock.override_next_map_va = 0;
   CHECK(res != VK_SUCCESS && moved_map_bo == NULL);
   CHECK(mock.free_va_calls > free_before_moved);
   CHECK(align_live_reserves(&mock) == 0);

   struct radeon_winsys_bo *va_refused_bo = NULL;
   const uint32_t cleanups_before = p_atomic_read(&ws.create_cleanup_failures);
   mock.fail_next_map = true;
   mock.fail_next_free_va = true;
   res = ws.base.buffer_create(&ws.base, 768u * 1024u, align_2m, RADEON_DOMAIN_VRAM,
                               RADEON_FLAG_32BIT | RADEON_FLAG_NO_INTERPROCESS_SHARING | RADEON_FLAG_INTERNAL,
                               RADV_BO_PRIORITY_SCRATCH, 0, NULL, &va_refused_bo);
   CHECK(res != VK_SUCCESS && va_refused_bo == NULL);
   CHECK(p_atomic_read(&ws.create_cleanup_failures) == cleanups_before + 1);
   CHECK(p_atomic_read(&ws.deferred.va_refused_count) == 1);
   CHECK(align_live_reserves(&mock) == 1);
   ws.deferred.va_refused_next_ns = 0;
   radv_wddm2_deferred_drain(&ws);
   CHECK(p_atomic_read(&ws.deferred.va_refused_count) == 0);
   CHECK(align_live_reserves(&mock) == 0);

   struct radeon_winsys_bo *bad_align = NULL;
   res = ws.base.buffer_create(&ws.base, 65536, 3u * 65536u, RADEON_DOMAIN_VRAM,
                               RADEON_FLAG_32BIT | RADEON_FLAG_NO_INTERPROCESS_SHARING, 0, 0, NULL, &bad_align);
   CHECK(res != VK_SUCCESS && bad_align == NULL);
   CHECK(align_live_reserves(&mock) == 0);
   CHECK(mock.bad_reserve_granularity == 0);
   CHECK(mock.bad_map_bounds == 0);

   finish_align_ws(&ws);
}

/* ------------------------------------------------------------------ *
 * Test 2: VK_EXT_transform_feedback gating on GFX11 without GDS
 * ------------------------------------------------------------------ */

struct tf_case {
   const char *name;
   enum amd_gfx_level gfx_level;
   enum radeon_family family;
   bool supports_gds;
   bool expect_tf;
};

static void
test_transform_feedback_gating(void)
{
   static const struct tf_case cases[] = {
      {"GFX10 BC-250 no GDS", GFX10, CHIP_GFX1013, false, true},
      {"GFX10_3 no GDS", GFX10_3, CHIP_NAVI21, false, true},
      {"GFX11 Phoenix no GDS", GFX11, CHIP_PHOENIX, false, false},
      {"GFX11_5 Strix no GDS", GFX11_5, CHIP_STRIX1, false, false},
      {"GFX11 Phoenix with GDS", GFX11, CHIP_PHOENIX, true, true},
      {"GFX12 no GDS", GFX12, CHIP_GFX1201, false, true},
   };

   for (unsigned i = 0; i < ARRAY_SIZE(cases); i++) {
      struct radv_instance *instance = calloc(1, sizeof(*instance));
      struct radeon_winsys *ws = calloc(1, sizeof(*ws));
      struct radv_physical_device *pdev = calloc(1, sizeof(*pdev));
      CHECK(instance && ws && pdev);
      if (!instance || !ws || !pdev) {
         free(pdev);
         free(ws);
         free(instance);
         continue;
      }

      instance->vk.app_info.api_version = VK_API_VERSION_1_4;
      ws->supports_gds = cases[i].supports_gds;

      pdev->vk.instance = &instance->vk;
      pdev->ws = ws;
      pdev->info.gfx_level = cases[i].gfx_level;
      pdev->info.family = cases[i].family;
      pdev->info.has_graphics = true;
      pdev->info.ip[AMD_IP_GFX].num_queues = 1;
      pdev->info.ip[AMD_IP_COMPUTE].num_queues = 1;
      pdev->drirc.debug.force_vk_devicename = (char *)"";
      ac_fill_compiler_info(&pdev->info, NULL, false);

      struct vk_device_extension_table ext = {0};
      struct vk_features features = {0};
      radv_physical_device_get_supported_extensions(pdev, &ext);
      radv_physical_device_get_features(pdev, &features);
      radv_physical_device_get_properties(pdev);

      const bool want = cases[i].expect_tf;
      CHECK(radv_supports_transform_feedback(cases[i].gfx_level, cases[i].supports_gds) == want);
      CHECK(ext.EXT_transform_feedback == want);
      CHECK(ext.EXT_primitives_generated_query == want);
      CHECK(features.transformFeedback == want);
      CHECK(features.geometryStreams == want);
      CHECK(features.transformFeedbackPreservesProvokingVertex == want);
      CHECK(features.primitivesGeneratedQuery == want);
      CHECK(features.primitivesGeneratedQueryWithRasterizerDiscard == want);
      CHECK(features.primitivesGeneratedQueryWithNonZeroStreams == want);
      CHECK((pdev->vk.properties.maxTransformFeedbackStreams != 0) == want);
      CHECK((pdev->vk.properties.maxTransformFeedbackBuffers != 0) == want);
      CHECK(pdev->vk.properties.transformFeedbackQueries == want);
      CHECK(pdev->vk.properties.transformFeedbackDraw == want);
      CHECK(pdev->vk.properties.transformFeedbackPreservesTriangleFanProvokingVertex == want);
      CHECK(pdev->vk.properties.deviceGeneratedCommandsTransformFeedback == want);

      free(pdev);
      free(ws);
      free(instance);
   }
}

/* ------------------------------------------------------------------ *
 * Test 3: Default bc250_progress_gpu by gfx_level
 * ------------------------------------------------------------------ */

static void
test_progress_gpu_default(void)
{
   struct radv_wddm2_winsys ws;
   struct align_mock_host mock;

   _putenv_s("BC250_PROGRESS_FENCE", "");

   /* GFX10 (BC-250): keeps default true. */
   init_align_ws(&ws, &mock, GFX10);
   CHECK(ws.bc250_progress_gpu == true);
   finish_align_ws(&ws);

   /* GFX10_3: keeps default true. */
   init_align_ws(&ws, &mock, GFX10_3);
   CHECK(ws.bc250_progress_gpu == true);
   finish_align_ws(&ws);

   /* GFX11 (Phoenix): defaults to true (bit-identical RELEASE_MEM packet per Linux gfx_v11_0_ring_emit_fence). */
   init_align_ws(&ws, &mock, GFX11);
   CHECK(ws.bc250_progress_gpu == true);
   finish_align_ws(&ws);

   /* GFX11_5: defaults to true. */
   init_align_ws(&ws, &mock, GFX11_5);
   CHECK(ws.bc250_progress_gpu == true);
   finish_align_ws(&ws);

   /* GFX9, GFX12, and CLASS_UNKNOWN: stay on kernel signals by default. */
   init_align_ws(&ws, &mock, GFX9);
   CHECK(ws.bc250_progress_gpu == false);
   finish_align_ws(&ws);

   init_align_ws(&ws, &mock, GFX12);
   CHECK(ws.bc250_progress_gpu == false);
   finish_align_ws(&ws);

   init_align_ws(&ws, &mock, CLASS_UNKNOWN);
   CHECK(ws.bc250_progress_gpu == false);
   finish_align_ws(&ws);

   /* GFX11 with explicit host policy progress_gpu=0: honors policy override to kernel signals. */
   memset(&ws, 0, sizeof(ws));
   memset(&mock, 0, sizeof(mock));
   ws.bc250 = true;
   ws.gpu_info.gfx_level = GFX11;
   ws.bc250_policy.present = 1;
   ws.bc250_policy.specified = BC250_HOST_POLICY_HAS_PROGRESS_GPU;
   ws.bc250_policy.progress_gpu = 0;
   ws.host.dispatch = align_mock_dispatch;
   ws.host.userdata = &mock;
   radv_wddm2_bo_init_functions(&ws);
   CHECK(ws.bc250_progress_gpu == false);
   finish_align_ws(&ws);
}

/* ------------------------------------------------------------------ *
 * Test 4: BC25 caps parity via real radv_wddm2_winsys_create()
 * ------------------------------------------------------------------ */

static uint8_t g_caps_blob[1472];
static uint32_t g_caps_device_id;
static uint32_t g_caps_rev_id;

static NTSTATUS APIENTRY
mock_open_adapter_from_luid(D3DKMT_OPENADAPTERFROMLUID *p)
{
   p->hAdapter = 0x1111;
   return STATUS_SUCCESS;
}

static NTSTATUS APIENTRY
mock_close_adapter(const D3DKMT_CLOSEADAPTER *p)
{
   (void)p;
   return STATUS_SUCCESS;
}

static NTSTATUS APIENTRY
mock_query_statistics(const D3DKMT_QUERYSTATISTICS *p)
{
   D3DKMT_QUERYSTATISTICS *m = (D3DKMT_QUERYSTATISTICS *)p;
   memset(&m->QueryResult, 0, sizeof(m->QueryResult));
   return STATUS_SUCCESS;
}

static NTSTATUS APIENTRY
mock_query_adapter_info(const D3DKMT_QUERYADAPTERINFO *p)
{
   switch (p->Type) {
   case KMTQAITYPE_PHYSICALADAPTERDEVICEIDS: {
      D3DKMT_QUERY_DEVICE_IDS *ids = (D3DKMT_QUERY_DEVICE_IDS *)p->pPrivateDriverData;
      ids->DeviceIds.VendorID = 0x1002;
      ids->DeviceIds.DeviceID = g_caps_device_id;
      ids->DeviceIds.RevisionID = g_caps_rev_id;
      return STATUS_SUCCESS;
   }
   case KMTQAITYPE_ADAPTERADDRESS: {
      D3DKMT_ADAPTERADDRESS *addr = (D3DKMT_ADAPTERADDRESS *)p->pPrivateDriverData;
      addr->BusNumber = 0xC4;
      addr->DeviceNumber = 0;
      addr->FunctionNumber = 0;
      return STATUS_SUCCESS;
   }
   case KMTQAITYPE_GETSEGMENTSIZE: {
      D3DKMT_SEGMENTSIZEINFO *seg = (D3DKMT_SEGMENTSIZEINFO *)p->pPrivateDriverData;
      seg->DedicatedVideoMemorySize = 3ull << 30;
      seg->DedicatedSystemMemorySize = 0;
      seg->SharedSystemMemorySize = 6ull << 30;
      return STATUS_SUCCESS;
   }
   case KMTQAITYPE_UMDRIVERPRIVATE:
      if (p->PrivateDriverDataSize == sizeof(g_caps_blob)) {
         memcpy(p->pPrivateDriverData, g_caps_blob, sizeof(g_caps_blob));
         return STATUS_SUCCESS;
      }
      return STATUS_INVALID_PARAMETER;
   case KMTQAITYPE_ADAPTERREGISTRYINFO_RENDER: {
      D3DKMT_ADAPTERREGISTRYINFO *reg = (D3DKMT_ADAPTERREGISTRYINFO *)p->pPrivateDriverData;
      memset(reg, 0, sizeof(*reg));
      reg->AdapterString[0] = L'A';
      reg->AdapterString[1] = L'M';
      reg->AdapterString[2] = L'D';
      return STATUS_SUCCESS;
   }
   default:
      return STATUS_NOT_SUPPORTED;
   }
}

static NTSTATUS APIENTRY
mock_create_device(D3DKMT_CREATEDEVICE *p)
{
   p->hDevice = 0x2222;
   return STATUS_SUCCESS;
}

static NTSTATUS APIENTRY
mock_destroy_device(const D3DKMT_DESTROYDEVICE *p)
{
   (void)p;
   return STATUS_SUCCESS;
}

static NTSTATUS APIENTRY
mock_create_paging_queue(D3DKMT_CREATEPAGINGQUEUE *p)
{
   p->hPagingQueue = 0x3333;
   p->hSyncObject = 0x4444;
   p->FenceValueCPUVirtualAddress = NULL;
   return STATUS_SUCCESS;
}

static NTSTATUS APIENTRY
mock_destroy_paging_queue(D3DDDI_DESTROYPAGINGQUEUE *p)
{
   (void)p;
   return STATUS_SUCCESS;
}

static void
build_phoenix_caps_blob(uint8_t blob[1472], uint64_t virtual_address_max)
{
   memset(blob, 0, 1472);
   wr32(blob, 0, BC250_CAPS_MAGIC);
   wr32(blob, 4, 3); /* version 3 */
   wr32(blob, 8, 1472);
   wr32(blob, 12, BC250_CAPS_F_MULTI_IB_SUBMIT);

   struct drm_amdgpu_info_device dev = {0};
   dev.device_id = 0x15bf;
   dev.chip_rev = 0;
   dev.external_rev = 0x04; /* AMDGPU_PHOENIX1_RANGE */
   dev.pci_rev = 0x04;
   dev.family = 0x94; /* FAMILY_PHX */
   dev.num_shader_engines = 1;
   dev.num_shader_arrays_per_engine = 2;
   dev.gpu_counter_freq = 99810;
   dev.max_engine_clock = 2700000;
   dev.max_memory_clock = 1875000; /* 1875 MHz * 4 (LPDDR5) = 7500 MT/s -> 120 GB/s at 128-bit */
   dev.cu_active_number = 12;
   dev.cu_ao_mask = 0xfff;
   dev.cu_bitmap[0][0] = 0x3f;
   dev.cu_bitmap[0][1] = 0x3f;
   dev.enabled_rb_pipes_mask = 0xf;
   dev.num_rb_pipes = 4;
   dev.num_hw_gfx_contexts = 8;
   dev.ids_flags = AMDGPU_IDS_FLAGS_FUSION;
   dev.virtual_address_offset = 0x200000ull;
   dev.virtual_address_max = virtual_address_max;
   dev.virtual_address_alignment = 4096;
   dev.pte_fragment_size = 2u * 1024u * 1024u;
   dev.gart_page_size = 4096;
   dev.num_cu_per_sh = 6;
   dev.num_tcc_blocks = 4;
   dev.gs_vgt_table_depth = 32;
   dev.gs_prim_buffer_depth = 1792;
   dev.max_gs_waves_per_vgt = 32;
   dev.vram_type = AMDGPU_VRAM_TYPE_LPDDR5;
   dev.vram_bit_width = 128;
   dev.num_shader_visible_vgprs = 1024;
   dev.wave_front_size = 32;
   dev.num_sqc_per_wgp = 1;
   dev.sqc_inst_cache_size = 32;
   dev.sqc_data_cache_size = 16;
   dev.gl1c_cache_size = 256;
   dev.gl2c_cache_size = 2048;
   memcpy(blob + 16u, &dev, sizeof(dev));

   /* Memory heaps: 3 GiB carve-out VRAM (all CPU visible), 6 GiB GTT. */
   wr64(blob, 464u + 0 * 32u, 3ull << 30);
   wr64(blob, 464u + 1 * 32u, 3ull << 30);
   wr64(blob, 464u + 2 * 32u, 6ull << 30);

   /* HW IP GFX (index 0): GC 11.0.1. */
   wr32(blob, 560u + 0, 11);
   wr32(blob, 560u + 4, 0);
   wr32(blob, 560u + 16, 256);
   wr32(blob, 560u + 20, 4);
   wr32(blob, 560u + 24, 1);
   wr32(blob, 560u + 28, 0x0b0001u);
   wr32(blob, 960u, 1u << 0); /* hw_ip_mask: GFX */
   wr32(blob, 964u + 0, 1);   /* hw_ip_inst[GFX] */

   wr32(blob, 1008u, 0x00000042u); /* gb_addr_config */
   wr32(blob, 1272u, 3);           /* drm_major */
   wr32(blob, 1276u, 57);          /* drm_minor */
   wr32(blob, 1280u, 0);           /* drm_patchlevel */
   wr32(blob, 1344u, 16);          /* max_submitted_ibs[GFX] */
}

#ifdef _WIN32
static void
test_icd_device_name(struct radeon_winsys *rws)
{
   struct radv_wddm2_winsys routes = {0};
   struct radeon_winsys plain = {0};
   static const char base[] = "AMD Radeon Graphics (RADV PHOENIX)";
   static const char want[] = "AMD Radeon Graphics (RADV PHOENIX) (Nagyu amdgpu-wddm)";
   char name[VK_MAX_PHYSICAL_DEVICE_NAME_SIZE];

   strcpy(name, base);
   radv_wddm2_append_icd_name(&plain, name, sizeof(name));
   CHECK(!strcmp(name, base));
   routes.base.query_info = rws->query_info;
   for (unsigned i = 0; i < 16; ++i) {
      routes.bc250 = (i & 1) != 0;
      routes.cache_hosted = (i & 2) != 0;
      routes.host.dispatch = (i & 4) ? align_mock_dispatch : NULL;
      routes.adapter_query = (i & 8) != 0;
      strcpy(name, base);
      radv_wddm2_append_icd_name(&routes.base, name, sizeof(name));
      CHECK(!strcmp(name, i == 1 ? want : base));
   }

   static const char tag[] = " (Nagyu amdgpu-wddm)";
   CHECK(sizeof(name) == 256 && sizeof(tag) == 21);
   for (size_t len = 234; len < sizeof(name); ++len) {
      char expected[sizeof(name)];
      memset(name, 'a', sizeof(name));
      if (len >= 2) {
         name[len - 2] = '\xc3';
         name[len - 1] = '\xa9';
      }
      name[len] = '\0';
      memcpy(expected, name, sizeof(name));
      if (len <= 235)
         memcpy(expected + len, tag, sizeof(tag));
      radv_wddm2_append_icd_name(rws, name, sizeof(name));
      CHECK(!memcmp(name, expected, sizeof(name)));
   }
   static const char *const other[] = {"AMD BC-250 (RADV GFX1013)", "AMD Oberon GPU (RADV GFX1013)"};
   for (unsigned i = 0; i < ARRAY_SIZE(other); ++i) {
      strcpy(name, other[i]);
      radv_wddm2_append_icd_name(rws, name, sizeof(name));
      radv_wddm2_append_icd_name(rws, name, sizeof(name));
      CHECK(!strncmp(name, other[i], strlen(other[i])));
      CHECK(!strcmp(name + strlen(other[i]), " (Nagyu amdgpu-wddm)"));
   }

   struct radv_instance *instance = calloc(1, sizeof(*instance));
   struct radv_physical_device *pdev = calloc(1, sizeof(*pdev));
   CHECK(instance && pdev);
   if (!instance || !pdev)
      goto out;

   const struct vk_physical_device_dispatch_table dispatch = {0};
   instance->vk.app_info.api_version = VK_API_VERSION_1_4;
   VkResult result = vk_physical_device_init(&pdev->vk, &instance->vk, NULL, NULL, NULL, &dispatch);
   CHECK(result == VK_SUCCESS);
   if (result != VK_SUCCESS)
      goto out;

   pdev->ws = rws;
   pdev->info = *rws->query_info(rws);
   strcpy(pdev->marketing_name, base);
   pdev->drirc.debug.force_vk_devicename = (char *)"";
   radv_physical_device_get_properties(pdev);

   VkPhysicalDevice handle = radv_physical_device_to_handle(pdev);
   VkPhysicalDeviceProperties props;
   VkPhysicalDeviceProperties2 props2 = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
   vk_common_GetPhysicalDeviceProperties(handle, &props);
   vk_common_GetPhysicalDeviceProperties2(handle, &props2);
   CHECK(!strcmp(props.deviceName, want));
   CHECK(!strcmp(props2.properties.deviceName, want));
   CHECK(!strcmp(pdev->marketing_name, base));
   CHECK(props.deviceID == 0x15bf && props.vendorID == 0x1002);
   CHECK(!strcmp(pdev->vk.properties.driverName, "radv"));

   pdev->drirc.debug.force_vk_devicename = (char *)"Explicit name";
   radv_physical_device_get_properties(pdev);
   vk_common_GetPhysicalDeviceProperties(handle, &props);
   CHECK(!strcmp(props.deviceName, "Explicit name"));
   pdev->drirc.debug.force_vk_devicename = (char *)base;
   radv_physical_device_get_properties(pdev);
   vk_common_GetPhysicalDeviceProperties2(handle, &props2);
   CHECK(!strcmp(props2.properties.deviceName, base));
   vk_physical_device_finish(&pdev->vk);

out:
   free(pdev);
   free(instance);
}
#endif

static void test_phoenix_dcc(struct radeon_winsys *rws);

static void
test_phoenix_caps_parity(void)
{
   _putenv_s("BC250_PROGRESS_FENCE", "");

   struct vk_wddm2_dispatch_table *tbl = vk_wddm2_dispatch_table_get();
   const struct vk_wddm2_dispatch_table saved = *tbl;

   tbl->OpenAdapterFromLuid = mock_open_adapter_from_luid;
   tbl->CloseAdapter = mock_close_adapter;
   tbl->QueryStatistics = mock_query_statistics;
   tbl->QueryAdapterInfo = mock_query_adapter_info;
   tbl->CreateDevice = mock_create_device;
   tbl->DestroyDevice = mock_destroy_device;
   tbl->CreatePagingQueue = mock_create_paging_queue;
   tbl->DestroyPagingQueue = mock_destroy_paging_queue;

   BITSET_DECLARE(debug_flags, RADV_DEBUG_COUNT);
   BITSET_ZERO(debug_flags);

   /* 4a. Phoenix 47-bit VA: memory_bandwidth_gbps == 120, sparse_va_size == 1<<46,
    * attribute_ring_size_per_se == 1408 KiB, bc250_progress_gpu == true. */
   g_caps_device_id = 0x15bf;
   g_caps_rev_id = 0x04;
   build_phoenix_caps_blob(g_caps_blob, 1ull << 47);

   struct vk_dx_adapter_info adapter = {
      .adapter_luid = { .LowPart = 0x5011, .HighPart = 0 },
      .vendor_id = 0x1002,
      .device_id = 0x15bf,
      .revision = 0x04,
   };
   struct radeon_winsys *rws = NULL;
   VkResult res = radv_wddm2_winsys_create(&adapter, debug_flags, NULL, NULL, false, &rws);
   CHECK(res == VK_SUCCESS && rws != NULL);
   if (rws) {
      struct radv_wddm2_winsys *ws = radv_wddm2_winsys(rws);
      const struct radeon_info *info = rws->query_info(rws);
      CHECK(ws->bc250 == true);
      CHECK(info->family == CHIP_PHOENIX);
#ifdef _WIN32
      test_icd_device_name(rws);
#endif
      CHECK(info->gfx_level == GFX11);
      CHECK(info->compiler_info.has_smem_with_null_prt_bug == 1);
      CHECK(info->address_prt_wa_control_bit == RADV_WDDM2_PRT_CONTROL_BIT);
      CHECK(info->memory_bandwidth_gbps == 120u);
      CHECK(info->sparse_va_size == (1ull << 46));
      CHECK(info->attribute_ring_size_per_se == 1408u * 1024u);
      CHECK(info->total_attribute_pos_prim_ring_size == 1408u * 1024u);
      CHECK(ws->bc250_progress_gpu == true);
      CHECK(rws->supports_gds == false);
      /* Without Node 2 compute open (submittable_node_mask == 0), gang submit stays off. */
      CHECK(info->ip[AMD_IP_COMPUTE].num_queues == 0u);
      CHECK(rws->no_gang_submit == true);
      test_phoenix_dcc(rws);
      rws->destroy(rws);
   }

   /* 4c. Phoenix with Node 2 compute open (submittable_node_mask bit 2 + COMPUTE IP):
    * exposes 1 compute queue and enables dual-context BC2S gang submit (no_gang_submit == false). */
   build_phoenix_caps_blob(g_caps_blob, 1ull << 47);
   wr32(g_caps_blob, 560u + 1u * 40u + 0, 11);
   wr32(g_caps_blob, 560u + 1u * 40u + 4, 0);
   wr32(g_caps_blob, 560u + 1u * 40u + 16, 256);
   wr32(g_caps_blob, 560u + 1u * 40u + 20, 4);
   wr32(g_caps_blob, 560u + 1u * 40u + 24, 1);
   wr32(g_caps_blob, 560u + 1u * 40u + 28, 0x0b0001u);
   wr32(g_caps_blob, 960u, (1u << 0) | (1u << 1)); /* hw_ip_mask: GFX | COMPUTE */
   wr32(g_caps_blob, 964u + 1u * 4u, 1);           /* hw_ip_inst[COMPUTE] */
   wr32(g_caps_blob, 1344u + 1u * 4u, 16);         /* max_submitted_ibs[COMPUTE] */
   wr32(g_caps_blob, 1408u, (1u << 0) | (1u << 2)); /* submittable_node_mask: node 0 | node 2 */
   adapter.adapter_luid.LowPart = 0x5013;
   rws = NULL;
   res = radv_wddm2_winsys_create(&adapter, debug_flags, NULL, NULL, false, &rws);
   CHECK(res == VK_SUCCESS && rws != NULL);
   if (rws) {
      const struct radeon_info *info = rws->query_info(rws);
      CHECK(info->has_bc250_compute_node == true);
      CHECK(info->ip[AMD_IP_COMPUTE].num_queues == 1u);
      CHECK(rws->no_gang_submit == false);
      CHECK(rws->gang_sem_needs_gtt_zero == true);
      rws->destroy(rws);
   }

   /* 4b. Phoenix 44-bit VA: sparse_va_size must not underflow when virtual_address_max <= (1<<46). */
   build_phoenix_caps_blob(g_caps_blob, 1ull << 44);
   adapter.adapter_luid.LowPart = 0x5012;
   rws = NULL;
   res = radv_wddm2_winsys_create(&adapter, debug_flags, NULL, NULL, false, &rws);
   CHECK(res == VK_SUCCESS && rws != NULL);
   if (rws) {
      const struct radeon_info *info = rws->query_info(rws);
      CHECK(info->sparse_va_size == (1ull << 44));
      CHECK(info->memory_bandwidth_gbps == 120u);
      rws->destroy(rws);
   }

   *tbl = saved;
}

/* ------------------------------------------------------------------ *
 * Test 5: GFX11 NGG culling policy (max_render_backends >= 2,
 *         RADV_DEBUG=nonggc escape hatch, and VS/TES streamout guard)
 * ------------------------------------------------------------------ */

static void
test_gfx11_ngg_culling(void)
{
   struct radeon_info info;
   memset(&info, 0, sizeof(info));

   /* GFX11 Phoenix (4 RBs): enabled by default; RADV_DEBUG=nonggc disables it. */
   info.gfx_level = GFX11;
   info.family = CHIP_PHOENIX;
   info.max_render_backends = 4;
   CHECK(radv_use_ngg_culling_for_info(true, &info, false, false) == true);
   CHECK(radv_use_ngg_culling_for_info(true, &info, false, true) == false);
   CHECK(radv_use_ngg_culling_for_info(true, &info, true, true) == false);
   CHECK(radv_use_ngg_culling_for_info(false, &info, false, false) == false);

   /* Small 1-RB GFX11 part: excluded by default, opt-in via RADV_PERFTEST=nggc. */
   info.max_render_backends = 1;
   CHECK(radv_use_ngg_culling_for_info(true, &info, false, false) == false);
   CHECK(radv_use_ngg_culling_for_info(true, &info, true, false) == true);

   /* GFX10 (BC-250) stays enabled; GFX10.3 Raphael/Mendocino stays excluded. */
   info.gfx_level = GFX10;
   info.family = CHIP_NAVI10;
   info.max_render_backends = 8;
   CHECK(radv_use_ngg_culling_for_info(true, &info, false, false) == true);

   info.gfx_level = GFX10_3;
   info.family = CHIP_RAPHAEL_MENDOCINO;
   info.max_render_backends = 1;
   CHECK(radv_use_ngg_culling_for_info(true, &info, false, false) == false);

   /* radv_consider_culling streamout exclusion: VS/TES with xfb_info -> false,
    * VS without xfb_info -> true, GS with xfb_info -> true. */
   struct radv_compiler_info ci;
   memset(&ci, 0, sizeof(ci));
   ci.key.use_ngg_culling = true;
   ci.key.nggc_max_ps_params = 8;

   struct radv_shader_info sinfo;
   memset(&sinfo, 0, sizeof(sinfo));

   struct radv_graphics_state_key gkey;
   memset(&gkey, 0, sizeof(gkey));

   nir_shader shader;
   memset(&shader, 0, sizeof(shader));
   shader.info.stage = MESA_SHADER_VERTEX;
   shader.xfb_info = NULL;
   CHECK(radv_consider_culling(&ci, &shader, 0x3u, 3, &sinfo, &gkey) == true);

   char fake_xfb = 0;
   shader.xfb_info = (nir_xfb_info *)&fake_xfb;
   CHECK(radv_consider_culling(&ci, &shader, 0x3u, 3, &sinfo, &gkey) == false);

   shader.info.stage = MESA_SHADER_TESS_EVAL;
   CHECK(radv_consider_culling(&ci, &shader, 0x3u, 3, &sinfo, &gkey) == false);

   shader.info.stage = MESA_SHADER_GEOMETRY;
   CHECK(radv_consider_culling(&ci, &shader, 0x3u, 3, &sinfo, &gkey) == true);
}

/* ------------------------------------------------------------------ *
 * Test 6: GFX11 VK_EXT_mesh_shader exposure and BC2S dual-context
 *         gang submit (Node 0 GFX + Node 2 COMPUTE)
 * ------------------------------------------------------------------ */

struct gang_submit_rec {
   uint32_t context_h;
   uint32_t ip_type;
   uint32_t flags;
   uint32_t num_ibs;
   uint32_t num_primaries;
   uint64_t ib_va[16];
   uint32_t raw_blob_size;
   uint8_t raw_blob[sizeof(struct bc250_submit_blob)];
};

struct gang_mock_host {
   uint32_t next_ctx;
   uint32_t next_sync;
   uint64_t sync_vals[32];
   uint32_t gfx_ctx;
   uint32_t ace_ctx;
   void *gfx_cookie;
   unsigned create_ctx_calls;
   unsigned destroy_ctx_calls;
   unsigned ace_create_calls;
   unsigned ace_destroy_calls;
   unsigned gfx_destroy_calls;
   unsigned ace_waits_seen;
   uint32_t ace_wait_handles[8];
   uint64_t ace_wait_values[8];
   struct gang_submit_rec submits[32];
   unsigned submit_count;
   bool auto_advance_signals;
   bool fail_next_ace_submit;
   bool fail_next_gfx_submit;
   bool fail_next_sync_create;
   bool fail_next_ctx_destroy;
   bool provide_gpu_va;
   uint64_t sync_gpu_vas[32];
   /* Trace call order of SubmitCommand / Signal / Publish for pass-2 ordering check. */
   uint32_t event_log[64];
   unsigned event_count;
};

static int32_t
gang_mock_dispatch(void *userdata, uint32_t op, void *arg)
{
   struct gang_mock_host *m = (struct gang_mock_host *)userdata;
   switch (op) {
   case BC250_HOST_CHECK_STATUS:
      return 0;
   case BC250_HOST_CREATE_QUEUE_CONTEXT: {
      struct bc250_host_queue_context *w = (struct bc250_host_queue_context *)arg;
      D3DKMT_CREATECONTEXTVIRTUAL *c = (D3DKMT_CREATECONTEXTVIRTUAL *)w->arguments;
      m->create_ctx_calls++;
      const uint32_t tok = (w->queue ? 0x100u : 0x80000100u) | (++m->next_ctx);
      c->hContext = tok;
      if (c->NodeOrdinal == BC250_COMPUTE_NODE) {
         m->ace_ctx = tok;
         m->ace_create_calls++;
         CHECK(w->queue == NULL);
         CHECK(c->PrivateDriverDataSize == sizeof(struct bc250_context_blob));
         const struct bc250_context_blob *blob = (const struct bc250_context_blob *)c->pPrivateDriverData;
         CHECK(blob && blob->magic == BC250_CONTEXT_MAGIC && blob->ip_type == BC250_IP_COMPUTE &&
               blob->node_ordinal == BC250_COMPUTE_NODE);
      } else {
         m->gfx_ctx = tok;
         m->gfx_cookie = w->queue;
      }
      return 0;
   }
   case BC250_HOST_DESTROY_QUEUE_CONTEXT: {
      struct bc250_host_queue_context *w = (struct bc250_host_queue_context *)arg;
      D3DKMT_DESTROYCONTEXT *d = (D3DKMT_DESTROYCONTEXT *)w->arguments;
      if (m->fail_next_ctx_destroy) {
         m->fail_next_ctx_destroy = false;
         return (int32_t)0xC0000001u;
      }
      m->destroy_ctx_calls++;
      if (d->hContext == m->ace_ctx) {
         m->ace_destroy_calls++;
         CHECK(w->queue == NULL);
      } else if (d->hContext == m->gfx_ctx) {
         m->gfx_destroy_calls++;
      }
      return 0;
   }
   case BC250_HOST_CreateSynchronizationObject2: {
      if (m->fail_next_sync_create) {
         m->fail_next_sync_create = false;
         return (int32_t)0xC0000017u;
      }
      D3DKMT_CREATESYNCHRONIZATIONOBJECT2 *s = (D3DKMT_CREATESYNCHRONIZATIONOBJECT2 *)arg;
      const uint32_t idx = ++m->next_sync;
      CHECK(idx < ARRAY_SIZE(m->sync_vals));
      m->sync_vals[idx] = s->Info.MonitoredFence.InitialFenceValue;
      s->hSyncObject = idx;
      s->Info.MonitoredFence.FenceValueCPUVirtualAddress = &m->sync_vals[idx];
      m->sync_gpu_vas[idx] = m->provide_gpu_va ? (0x400000000ull + (uint64_t)idx * 64ull) : 0ull;
      s->Info.MonitoredFence.FenceValueGPUVirtualAddress = m->sync_gpu_vas[idx];
      return 0;
   }
   case BC250_HOST_DestroySynchronizationObject:
      return 0;
   case BC250_HOST_WaitForSynchronizationObjectFromGpu: {
      D3DKMT_WAITFORSYNCHRONIZATIONOBJECTFROMGPU *w = (D3DKMT_WAITFORSYNCHRONIZATIONOBJECTFROMGPU *)arg;
      if (w->hContext == m->ace_ctx) {
         for (uint32_t i = 0; i < w->ObjectCount && m->ace_waits_seen < ARRAY_SIZE(m->ace_wait_handles); i++) {
            m->ace_wait_handles[m->ace_waits_seen] = w->ObjectHandleArray[i];
            m->ace_wait_values[m->ace_waits_seen] = w->MonitoredFenceValueArray[i];
            m->ace_waits_seen++;
         }
      }
      return 0;
   }
   case BC250_HOST_SubmitCommand: {
      D3DKMT_SUBMITCOMMAND *s = (D3DKMT_SUBMITCOMMAND *)arg;
      if (m->fail_next_ace_submit && s->BroadcastContext[0] == m->ace_ctx) {
         m->fail_next_ace_submit = false;
         return (int32_t)0xC0000001u;
      }
      if (m->fail_next_gfx_submit && s->BroadcastContext[0] == m->gfx_ctx) {
         m->fail_next_gfx_submit = false;
         return (int32_t)0xC0000001u;
      }
      if (m->event_count < ARRAY_SIZE(m->event_log))
         m->event_log[m->event_count++] = (s->BroadcastContext[0] == m->ace_ctx) ? 1u : 2u;
      CHECK(m->submit_count < ARRAY_SIZE(m->submits));
      if (m->submit_count < ARRAY_SIZE(m->submits)) {
         struct gang_submit_rec *rec = &m->submits[m->submit_count++];
         memset(rec, 0, sizeof(*rec));
         rec->context_h = s->BroadcastContext[0];
         rec->num_primaries = s->NumPrimaries;
         rec->raw_blob_size = s->PrivateDriverDataSize;
         if (s->pPrivateDriverData && s->PrivateDriverDataSize <= sizeof(rec->raw_blob))
            memcpy(rec->raw_blob, s->pPrivateDriverData, s->PrivateDriverDataSize);
         if (s->pPrivateDriverData && s->PrivateDriverDataSize >= 40u) {
            const struct bc250_submit_blob *blob = (const struct bc250_submit_blob *)s->pPrivateDriverData;
            CHECK(blob->magic == BC250_SUBMIT_MAGIC);
            rec->ip_type = blob->ip_type;
            rec->flags = blob->flags;
            rec->num_ibs = blob->num_ibs;
            for (unsigned i = 0; i < blob->num_ibs && i < ARRAY_SIZE(rec->ib_va); i++)
               rec->ib_va[i] = blob->ib[i].va_start;
         }
      }
      return 0;
   }
   case BC250_HOST_SignalSynchronizationObjectFromGpu2: {
      D3DKMT_SIGNALSYNCHRONIZATIONOBJECTFROMGPU2 *sig = (D3DKMT_SIGNALSYNCHRONIZATIONOBJECTFROMGPU2 *)arg;
      if (m->event_count < ARRAY_SIZE(m->event_log))
         m->event_log[m->event_count++] = (sig->BroadcastContextArray[0] == m->ace_ctx) ? 3u : 4u;
      if (m->auto_advance_signals) {
         for (uint32_t i = 0; i < sig->ObjectCount; i++) {
            const uint32_t h = sig->ObjectHandleArray[i];
            if (h > 0 && h < ARRAY_SIZE(m->sync_vals))
               m->sync_vals[h] = sig->MonitoredFenceValueArray[i];
         }
      }
      return 0;
   }
   case BC250_HOST_PUBLISH_PROGRESS: {
      const struct bc250_host_progress *p = (const struct bc250_host_progress *)arg;
      if (m->event_count < ARRAY_SIZE(m->event_log))
         m->event_log[m->event_count++] = (p->context == m->ace_ctx) ? 5u : 6u;
      return 0;
   }
   default:
      return 0;
   }
}

static void
init_fake_cs(struct radv_wddm2_cs *cs, struct radv_wddm2_bo *bo, struct radv_winsys_ib *ib,
             enum amd_ip_type hw_ip, uint64_t va, uint32_t cdw)
{
   memset(cs, 0, sizeof(*cs));
   memset(bo, 0, sizeof(*bo));
   memset(ib, 0, sizeof(*ib));
   bo->base.va = va;
   bo->base.size = 4096;
   ib->bo = &bo->base;
   ib->va = va;
   ib->cdw = cdw;
   cs->base.hw_ip = hw_ip;
   cs->base.num_ib_buffers = 1;
   cs->base.ib_buffers = ib;
}

static void
test_gfx11_mesh_shader_and_gang_submit(void)
{
   /* Part A: VK_EXT_mesh_shader + taskShader/meshShader feature exposure on GFX11 Phoenix. */
   for (unsigned enable = 0; enable < 2; enable++) {
      struct radv_instance *instance = calloc(1, sizeof(*instance));
      struct radeon_winsys *ws = calloc(1, sizeof(*ws));
      struct radv_physical_device *pdev = calloc(1, sizeof(*pdev));
      CHECK(instance && ws && pdev);
      if (!instance || !ws || !pdev) {
         free(pdev);
         free(ws);
         free(instance);
         continue;
      }
      instance->vk.app_info.api_version = VK_API_VERSION_1_4;
      ws->supports_gds = false;
      ws->no_gang_submit = !enable;

      pdev->vk.instance = &instance->vk;
      pdev->ws = ws;
      pdev->use_ngg = true;
      pdev->use_llvm = false;
      pdev->info.gfx_level = GFX11;
      pdev->info.family = CHIP_PHOENIX;
      pdev->info.has_graphics = true;
      pdev->info.ip[AMD_IP_GFX].num_queues = 1;
      pdev->info.ip[AMD_IP_COMPUTE].num_queues = enable ? 1 : 0;
      pdev->drirc.debug.force_vk_devicename = (char *)"";
      ac_fill_compiler_info(&pdev->info, NULL, false);

      struct vk_device_extension_table ext = {0};
      struct vk_features features = {0};
      radv_physical_device_get_supported_extensions(pdev, &ext);
      radv_physical_device_get_features(pdev, &features);

      const bool want = enable != 0;
      CHECK(ext.EXT_mesh_shader == want);
      CHECK(features.meshShader == want);
      CHECK(features.taskShader == want);
      CHECK(features.multiviewMeshShader == want);
      CHECK(features.primitiveFragmentShadingRateMeshShader == want);
      CHECK(features.meshShaderQueries == want);

      free(pdev);
      free(ws);
      free(instance);
   }

   /* Part B: Dual-context BC2S gang submit on hosted bindable GFX context (Node 0 + Node 2),
    * testing the explicit kernel-signalled progress fence path (policy progress_gpu = 0). */
   struct radv_wddm2_winsys ws;
   struct gang_mock_host mock;
   memset(&ws, 0, sizeof(ws));
   memset(&mock, 0, sizeof(mock));
   ws.bc250 = true;
   ws.bc250_multi_ib_submit = true;
   ws.bc250_gather_slots = 8;
   ws.bc250_policy.present = 1;
   ws.bc250_policy.specified = BC250_HOST_POLICY_HAS_PROGRESS_GPU;
   ws.bc250_policy.progress_gpu = 0;
   ws.gpu_info.gfx_level = GFX11;
   ws.gpu_info.family = CHIP_PHOENIX;
   ws.gpu_info.ip[AMD_IP_GFX].num_queues = 1;
   ws.gpu_info.ip[AMD_IP_COMPUTE].num_queues = 1;
   ws.host.dispatch = gang_mock_dispatch;
   ws.host.userdata = &mock;
   radv_wddm2_bo_init_functions(&ws);
   radv_wddm2_cs_init_functions(&ws);
   CHECK(ws.bc250_progress_gpu == false);

   struct radeon_winsys_ctx *rwctx = NULL;
   VkResult res = ws.base.ctx_create_bindable(&ws.base, RADEON_CTX_PRIORITY_MEDIUM, &rwctx);
   CHECK(res == VK_SUCCESS && rwctx != NULL);
   int fake_cookie = 42;
   res = ws.base.ctx_bind(rwctx, AMD_IP_GFX, &fake_cookie);
   CHECK(res == VK_SUCCESS);
   CHECK(mock.gfx_ctx != 0 && mock.ace_ctx == 0 && mock.ace_create_calls == 0);

   /* Submit #1: non-gang GFX submit with progress fence kept in-flight (not yet retired). */
   struct radv_wddm2_cs gfx_only_cs;
   struct radv_wddm2_bo gfx_only_bo;
   struct radv_winsys_ib gfx_only_ib;
   init_fake_cs(&gfx_only_cs, &gfx_only_bo, &gfx_only_ib, AMD_IP_GFX, 0x100000ull, 16u);
   struct ac_cmdbuf *only_arr[1] = {&gfx_only_cs.base.base};
   struct radv_winsys_submit_info s1 = {
      .ip_type = AMD_IP_GFX,
      .cs_count = 1,
      .cs_array = only_arr,
   };
   mock.auto_advance_signals = false;
   res = ws.base.cs_submit(rwctx, &s1, 0, NULL, 0, NULL);
   CHECK(res == VK_SUCCESS);
   CHECK(mock.submit_count == 1 && mock.submits[0].context_h == mock.gfx_ctx &&
         mock.submits[0].ip_type == BC250_IP_GFX && mock.ace_create_calls == 0);

   /* Submit #2: gang submit (Node 0 GFX + Node 2 ACE) while Submit #1 is still in flight. */
   struct radv_wddm2_cs gfx_pre, ace_pre, ace_cs, gfx_cs, ace_post, gfx_post;
   struct radv_wddm2_bo b0, b1, b2, b3, b4, b5;
   struct radv_winsys_ib ib0, ib1, ib2, ib3, ib4, ib5;
   init_fake_cs(&gfx_pre,  &b0, &ib0, AMD_IP_GFX,     0x200000ull, 8u);
   init_fake_cs(&ace_pre,  &b1, &ib1, AMD_IP_COMPUTE, 0x210000ull, 8u);
   init_fake_cs(&ace_cs,   &b2, &ib2, AMD_IP_COMPUTE, 0x220000ull, 24u);
   init_fake_cs(&gfx_cs,   &b3, &ib3, AMD_IP_GFX,     0x230000ull, 32u);
   init_fake_cs(&ace_post, &b4, &ib4, AMD_IP_COMPUTE, 0x240000ull, 8u);
   init_fake_cs(&gfx_post, &b5, &ib5, AMD_IP_GFX,     0x250000ull, 8u);

   struct ac_cmdbuf *pre_arr[2] = {&gfx_pre.base.base, &ace_pre.base.base};
   struct ac_cmdbuf *main_arr[2] = {&ace_cs.base.base, &gfx_cs.base.base};
   struct ac_cmdbuf *post_arr[2] = {&ace_post.base.base, &gfx_post.base.base};
   struct radv_winsys_submit_info s2 = {
      .ip_type = AMD_IP_GFX,
      .is_gang = true,
      .initial_preamble_count = 2,
      .initial_preamble_cs = pre_arr,
      .cs_count = 2,
      .cs_array = main_arr,
      .postamble_count = 2,
      .postamble_cs = post_arr,
   };
   mock.auto_advance_signals = true;
   res = ws.base.cs_submit(rwctx, &s2, 0, NULL, 0, NULL);
   CHECK(res == VK_SUCCESS);
   CHECK(mock.ace_create_calls == 1 && mock.ace_ctx != 0);
   /* Within RADV_WDDM2_GANG_MAX_GFX_IN_FLIGHT (depth 1 <= 4), ACE relies on hardware
    * WAIT_MEM_PREEMPTABLE on gang_sem_bo instead of stalling on a VidSch GFX wait. */
   CHECK(mock.ace_waits_seen == 0);
   /* C2: ACE (Node 2) and GFX (Node 0) SubmitCommand run back-to-back BEFORE ACE signal/publish. */
   CHECK(mock.submit_count == 3);
   if (mock.submit_count == 3) {
      const struct gang_submit_rec *a = &mock.submits[1];
      const struct gang_submit_rec *g = &mock.submits[2];
      CHECK(a->context_h == mock.ace_ctx && a->ip_type == BC250_IP_COMPUTE && a->num_ibs == 3u && a->num_primaries == 0u);
      CHECK(a->ib_va[0] == 0x210000ull && a->ib_va[1] == 0x220000ull && a->ib_va[2] == 0x240000ull);
      CHECK(g->context_h == mock.gfx_ctx && g->ip_type == BC250_IP_GFX && g->num_ibs == 3u);
      CHECK(g->ib_va[0] == 0x200000ull && g->ib_va[1] == 0x230000ull && g->ib_va[2] == 0x250000ull);
   }
   /* Submit #1 logged [2(gfx_sub), 4(gfx_sig), 6(gfx_pub)]; Submit #2 must log
    * [1(ace_sub), 2(gfx_sub), 3(ace_sig), 5(ace_pub), 4(gfx_sig), 6(gfx_pub)]. */
   CHECK(mock.event_count == 9);
   if (mock.event_count == 9) {
      CHECK(mock.event_log[3] == 1u && mock.event_log[4] == 2u && mock.event_log[5] == 3u &&
            mock.event_log[6] == 5u && mock.event_log[7] == 4u && mock.event_log[8] == 6u);
   }

   /* C1 + M1: Multi-batch (>16 IBs) gang submit stays on native multi-IB BC2S, skips
    * is_gang_wait_preamble on continuation batches, emits postamble only on final batch,
    * and never leaks WrittenPrimaries to Node 2 ACE. */
   p_atomic_set(&ws.host_primary_count, 1);
   struct radv_wddm2_cs mb_gfx_wait_pre, mb_ace_wait_pre, mb_gfx_cont, mb_ace_cont, mb_gfx_post, mb_ace_post;
   struct radv_wddm2_bo mb_b[6];
   struct radv_winsys_ib mb_ib[6];
   init_fake_cs(&mb_gfx_wait_pre, &mb_b[0], &mb_ib[0], AMD_IP_GFX,     0x300000ull, 8u);
   init_fake_cs(&mb_ace_wait_pre, &mb_b[1], &mb_ib[1], AMD_IP_COMPUTE, 0x310000ull, 8u);
   init_fake_cs(&mb_gfx_cont,     &mb_b[2], &mb_ib[2], AMD_IP_GFX,     0x320000ull, 8u);
   init_fake_cs(&mb_ace_cont,     &mb_b[3], &mb_ib[3], AMD_IP_COMPUTE, 0x330000ull, 8u);
   init_fake_cs(&mb_gfx_post,     &mb_b[4], &mb_ib[4], AMD_IP_GFX,     0x340000ull, 8u);
   init_fake_cs(&mb_ace_post,     &mb_b[5], &mb_ib[5], AMD_IP_COMPUTE, 0x350000ull, 8u);
   mb_gfx_wait_pre.base.is_gang_wait_preamble = true;
   mb_ace_wait_pre.base.is_gang_wait_preamble = true;

   struct radv_wddm2_cs mb_ace_cs[17], mb_gfx_cs[17];
   struct radv_wddm2_bo mb_ace_bo[17], mb_gfx_bo[17];
   struct radv_winsys_ib mb_ace_ib[17], mb_gfx_ib[17];
   struct ac_cmdbuf *mb_main[34];
   for (unsigned i = 0; i < 17; i++) {
      init_fake_cs(&mb_ace_cs[i], &mb_ace_bo[i], &mb_ace_ib[i], AMD_IP_COMPUTE, 0x400000ull + i * 0x1000ull, 8u);
      init_fake_cs(&mb_gfx_cs[i], &mb_gfx_bo[i], &mb_gfx_ib[i], AMD_IP_GFX,     0x500000ull + i * 0x1000ull, 8u);
      mb_main[2 * i] = &mb_ace_cs[i].base.base;
      mb_main[2 * i + 1] = &mb_gfx_cs[i].base.base;
   }
   mb_gfx_cs[0].written_primaries[0] = 0x777u;
   mb_gfx_cs[0].num_written_primaries = 1;
   struct ac_cmdbuf *mb_pre[2] = {&mb_gfx_wait_pre.base.base, &mb_ace_wait_pre.base.base};
   struct ac_cmdbuf *mb_cont[4] = {&mb_gfx_cont.base.base, &mb_gfx_wait_pre.base.base,
                                   &mb_ace_wait_pre.base.base, &mb_ace_cont.base.base};
   struct ac_cmdbuf *mb_post[2] = {&mb_ace_post.base.base, &mb_gfx_post.base.base};
   struct radv_winsys_submit_info s_mb = {
      .ip_type = AMD_IP_GFX,
      .is_gang = true,
      .initial_preamble_count = 2,
      .initial_preamble_cs = mb_pre,
      .continue_preamble_count = 4,
      .continue_preamble_cs = mb_cont,
      .cs_count = 34,
      .cs_array = mb_main,
      .postamble_count = 2,
      .postamble_cs = mb_post,
   };
   const unsigned before_mb = mock.submit_count;
   res = ws.base.cs_submit(rwctx, &s_mb, 0, NULL, 0, NULL);
   CHECK(res == VK_SUCCESS);
   /* 2 ACE batches then 2 GFX batches on native multi-IB BC2S. */
   CHECK(mock.submit_count == before_mb + 4);
   if (mock.submit_count == before_mb + 4) {
      const struct gang_submit_rec *a0 = &mock.submits[before_mb + 0];
      const struct gang_submit_rec *a1 = &mock.submits[before_mb + 1];
      const struct gang_submit_rec *g0 = &mock.submits[before_mb + 2];
      const struct gang_submit_rec *g1 = &mock.submits[before_mb + 3];
      CHECK(a0->ip_type == BC250_IP_COMPUTE && a1->ip_type == BC250_IP_COMPUTE);
      CHECK(g0->ip_type == BC250_IP_GFX && g1->ip_type == BC250_IP_GFX);
      /* ACE never receives GFX WrittenPrimaries; GFX gets them on both batch 0 (g0) and final batch (g1). */
      CHECK(a0->num_primaries == 0 && a1->num_primaries == 0 && g0->num_primaries == 1 && g1->num_primaries == 1);
      /* gang_wait_preamble_cs appears only in batch 0, replaced by normal continue_preamble_cs in batch 1. */
      CHECK(a0->ib_va[0] == 0x310000ull && a1->ib_va[0] == 0x330000ull);
      CHECK(g0->ib_va[0] == 0x300000ull && g1->ib_va[0] == 0x320000ull);
      /* gang_wait_postamble_cs appears only at the end of the final batch (a1 / g1), never in a0 / g0. */
      CHECK(a0->ib_va[a0->num_ibs - 1] != 0x350000ull && a1->ib_va[a1->num_ibs - 1] == 0x350000ull);
      CHECK(g0->ib_va[g0->num_ibs - 1] != 0x340000ull && g1->ib_va[g1->num_ibs - 1] == 0x340000ull);
   }
   p_atomic_set(&ws.host_primary_count, 0);

   /* C2a: Invalid ACE IB fails during prepare with ZERO SubmitCommand calls to either ring. */
   struct radv_wddm2_cs bad_ace_cs;
   struct radv_wddm2_bo bad_ace_bo;
   struct radv_winsys_ib bad_ace_ib;
   init_fake_cs(&bad_ace_cs, &bad_ace_bo, &bad_ace_ib, AMD_IP_COMPUTE, 0x220000ull, 24u);
   bad_ace_ib.va = 0; /* invalid VA */
   struct ac_cmdbuf *bad_main[2] = {&bad_ace_cs.base.base, &gfx_cs.base.base};
   struct radv_winsys_submit_info s_bad = s2;
   s_bad.cs_array = bad_main;
   const unsigned before_bad = mock.submit_count;
   res = ws.base.cs_submit(rwctx, &s_bad, 0, NULL, 0, NULL);
   CHECK(res == VK_ERROR_DEVICE_LOST);
   CHECK(mock.submit_count == before_bad);

   /* C2b + L1: Kernel refusal on ACE SubmitCommand happens BEFORE GFX commit -> ZERO GFX submits,
    * and latches ace_queue->bc250_submit_failed = true so subsequent gang submits fail closed. */
   const unsigned before_ace_fail = mock.submit_count;
   mock.fail_next_ace_submit = true;
   res = ws.base.cs_submit(rwctx, &s2, 0, NULL, 0, NULL);
   CHECK(res == VK_ERROR_DEVICE_LOST);
   CHECK(mock.submit_count == before_ace_fail);
   res = ws.base.cs_submit(rwctx, &s2, 0, NULL, 0, NULL);
   CHECK(res == VK_ERROR_DEVICE_LOST);
   CHECK(mock.submit_count == before_ace_fail);

   /* ace_queue had bc250_submit_failed latched -> ctx_wait_idle and ctx_unbind both fail closed. */
   CHECK(ws.base.ctx_wait_idle(rwctx, AMD_IP_GFX, 0) == false);
   res = ws.base.ctx_unbind(rwctx);
   /* ace_queue had bc250_submit_failed latched -> unretired -> VK_ERROR_DEVICE_LOST is expected. */
   CHECK(res == VK_ERROR_DEVICE_LOST);
   ws.base.ctx_destroy(rwctx);

   /* H2: Destroying a still-bound hosted context directly (without ctx_unbind) still destroys the
    * internal NULL-cookie ACE context while leaving the embedder's bound GFX context untouched. */
   struct gang_mock_host mock2;
   memset(&mock2, 0, sizeof(mock2));
   mock2.auto_advance_signals = true;
   ws.host.userdata = &mock2;
   struct radeon_winsys_ctx *rwctx2 = NULL;
   res = ws.base.ctx_create_bindable(&ws.base, RADEON_CTX_PRIORITY_MEDIUM, &rwctx2);
   CHECK(res == VK_SUCCESS && rwctx2 != NULL);
   CHECK(ws.base.ctx_bind(rwctx2, AMD_IP_GFX, &fake_cookie) == VK_SUCCESS);
   CHECK(ws.base.cs_submit(rwctx2, &s2, 0, NULL, 0, NULL) == VK_SUCCESS);
   CHECK(mock2.ace_create_calls == 1 && mock2.ace_destroy_calls == 0);
   ws.base.ctx_destroy(rwctx2);
   CHECK(mock2.ace_destroy_calls == 1 && mock2.gfx_destroy_calls == 0);

   /* H3: Partial lazy ACE init failure (CreateSynchronizationObject2 fails AND DestroyContext fails,
    * leaving ace_queue.context_h != 0 with value_map == NULL) latches bc250_submit_failed and never
    * dereferences NULL on a follow-up gang submit. */
   struct gang_mock_host mock3;
   memset(&mock3, 0, sizeof(mock3));
   mock3.auto_advance_signals = true;
   ws.host.userdata = &mock3;
   struct radeon_winsys_ctx *rwctx3 = NULL;
   CHECK(ws.base.ctx_create_bindable(&ws.base, RADEON_CTX_PRIORITY_MEDIUM, &rwctx3) == VK_SUCCESS);
   CHECK(ws.base.ctx_bind(rwctx3, AMD_IP_GFX, &fake_cookie) == VK_SUCCESS);
   mock3.fail_next_sync_create = true;
   mock3.fail_next_ctx_destroy = true;
   CHECK(ws.base.cs_submit(rwctx3, &s2, 0, NULL, 0, NULL) == VK_ERROR_DEVICE_LOST);
   /* Second submit must fail cleanly without touching NULL value_map. */
   CHECK(ws.base.cs_submit(rwctx3, &s2, 0, NULL, 0, NULL) == VK_ERROR_DEVICE_LOST);
   CHECK(mock3.submit_count == 0);
   ws.base.ctx_destroy(rwctx3);

   /* Pass-2 H1: GFX commit failure after ACE commit latches ace_queue->bc250_submit_failed = true
    * so a subsequent gang submit fails closed without touching either ring. */
   struct gang_mock_host mock4;
   memset(&mock4, 0, sizeof(mock4));
   mock4.auto_advance_signals = true;
   ws.host.userdata = &mock4;
   struct radeon_winsys_ctx *rwctx4 = NULL;
   CHECK(ws.base.ctx_create_bindable(&ws.base, RADEON_CTX_PRIORITY_MEDIUM, &rwctx4) == VK_SUCCESS);
   CHECK(ws.base.ctx_bind(rwctx4, AMD_IP_GFX, &fake_cookie) == VK_SUCCESS);
   mock4.fail_next_gfx_submit = true;
   CHECK(ws.base.cs_submit(rwctx4, &s2, 0, NULL, 0, NULL) == VK_ERROR_DEVICE_LOST);
   CHECK(mock4.submit_count == 1 && mock4.submits[0].ip_type == BC250_IP_COMPUTE);
   /* Subsequent gang submit must fail closed immediately due to latched ace_queue->bc250_submit_failed. */
   CHECK(ws.base.cs_submit(rwctx4, &s2, 0, NULL, 0, NULL) == VK_ERROR_DEVICE_LOST);
   CHECK(mock4.submit_count == 1);
   ws.base.ctx_destroy(rwctx4);

   radv_wddm2_deferred_finish(&ws);
   radv_wddm2_bo_pool_finish(&ws);
   simple_mtx_destroy(&ws.bo_cache.lock);
   simple_mtx_destroy(&ws.deferred.lock);
   simple_mtx_destroy(&ws.summary.lock);
}

/* Fake GTT gather BOs for Part C (GFX11 default GPU-written progress fence on GFX & gang ACE). */
struct fake_gather_bo {
   struct radeon_winsys_bo base;
   uint8_t data[4096];
};

static struct fake_gather_bo g_fake_gather_bos[8];
static unsigned g_fake_gather_bo_count;

static VkResult
fake_gather_buffer_create(struct radeon_winsys *rws, uint64_t size, unsigned alignment,
                          enum radeon_bo_domain domain, enum radeon_bo_flag flags, unsigned priority,
                          uint64_t replay_address, struct radv_image *image, struct radeon_winsys_bo **out_bo)
{
   (void)rws;
   (void)alignment;
   (void)flags;
   (void)priority;
   (void)replay_address;
   (void)image;
   CHECK(domain == RADEON_DOMAIN_GTT);
   CHECK(size <= sizeof(g_fake_gather_bos[0].data));
   CHECK(g_fake_gather_bo_count < ARRAY_SIZE(g_fake_gather_bos));
   if (g_fake_gather_bo_count >= ARRAY_SIZE(g_fake_gather_bos) || size > sizeof(g_fake_gather_bos[0].data))
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   struct fake_gather_bo *fbo = &g_fake_gather_bos[g_fake_gather_bo_count];
   memset(fbo, 0, sizeof(*fbo));
   fbo->base.va = 0x500000000ull + (uint64_t)g_fake_gather_bo_count * 4096ull;
   fbo->base.size = 4096u;
   fbo->base.initial_domain = domain;
   g_fake_gather_bo_count++;
   *out_bo = &fbo->base;
   return VK_SUCCESS;
}

static void *
fake_gather_buffer_map(struct radeon_winsys *rws, struct radeon_winsys_bo *bo, bool is_internal, void *unused)
{
   (void)rws;
   (void)is_internal;
   (void)unused;
   for (unsigned i = 0; i < g_fake_gather_bo_count; i++) {
      if (&g_fake_gather_bos[i].base == bo)
         return g_fake_gather_bos[i].data;
   }
   return NULL;
}

static void
fake_gather_buffer_destroy(struct radeon_winsys *rws, struct radeon_winsys_bo *bo)
{
   (void)rws;
   (void)bo;
}

static const uint32_t *
find_fake_gather_words(uint64_t va)
{
   for (unsigned i = 0; i < g_fake_gather_bo_count; i++) {
      if (g_fake_gather_bos[i].base.va == va)
         return (const uint32_t *)g_fake_gather_bos[i].data;
   }
   return NULL;
}

static void
test_gfx11_gpu_progress_fence_submit(void)
{
   struct radv_wddm2_winsys ws;
   struct gang_mock_host mock;
   memset(&ws, 0, sizeof(ws));
   memset(&mock, 0, sizeof(mock));
   g_fake_gather_bo_count = 0;

   mock.provide_gpu_va = true;
   ws.bc250 = true;
   ws.bc250_multi_ib_submit = true;
   ws.bc250_gather_slots = 4;
   ws.gpu_info.gfx_level = GFX11;
   ws.gpu_info.family = CHIP_PHOENIX;
   ws.gpu_info.ip[AMD_IP_GFX].num_queues = 1;
   ws.gpu_info.ip[AMD_IP_GFX].ib_pad_dw_mask = 0x7u;
   ws.gpu_info.ip[AMD_IP_COMPUTE].num_queues = 1;
   ws.gpu_info.ip[AMD_IP_COMPUTE].ib_pad_dw_mask = 0x7u;
   ws.host.dispatch = gang_mock_dispatch;
   ws.host.userdata = &mock;
   radv_wddm2_bo_init_functions(&ws);
   radv_wddm2_cs_init_functions(&ws);
   ws.base.buffer_create = fake_gather_buffer_create;
   ws.base.buffer_map = fake_gather_buffer_map;
   ws.base.buffer_destroy = fake_gather_buffer_destroy;

   CHECK(ws.bc250_progress_gpu == true);

   struct radeon_winsys_ctx *rwctx = NULL;
   int fake_cookie = 99;
   CHECK(ws.base.ctx_create_bindable(&ws.base, RADEON_CTX_PRIORITY_MEDIUM, &rwctx) == VK_SUCCESS);
   CHECK(ws.base.ctx_bind(rwctx, AMD_IP_GFX, &fake_cookie) == VK_SUCCESS);

   struct radv_wddm2_ctx *wctx = (struct radv_wddm2_ctx *)rwctx;
   struct radv_wddm2_queue *gfx_q = &wctx->per_ip[AMD_IP_GFX].queue;
   CHECK(gfx_q->bc250_progress_va != 0);
   CHECK(gfx_q->bc250_progress_va == mock.sync_gpu_vas[gfx_q->bc250_progress.handle]);
   CHECK(ws.submit_stats.kernel_queues == 0);

   /* 1. Non-gang GFX submit appends 1 RELEASE_MEM progress tail IB and issues 0 kernel signals. */
   struct radv_wddm2_cs gfx_only_cs;
   struct radv_wddm2_bo gfx_only_bo;
   struct radv_winsys_ib gfx_only_ib;
   init_fake_cs(&gfx_only_cs, &gfx_only_bo, &gfx_only_ib, AMD_IP_GFX, 0x100000ull, 16u);
   struct ac_cmdbuf *only_arr[1] = {&gfx_only_cs.base.base};
   struct radv_winsys_submit_info s1 = {
      .ip_type = AMD_IP_GFX,
      .cs_count = 1,
      .cs_array = only_arr,
   };
   CHECK(ws.base.cs_submit(rwctx, &s1, 0, NULL, 0, NULL) == VK_SUCCESS);
   CHECK(mock.submit_count == 1);
   CHECK(mock.submits[0].ip_type == BC250_IP_GFX && mock.submits[0].num_ibs == 2u);
   CHECK(mock.submits[0].ib_va[0] == 0x100000ull);
   const uint32_t *g1_pkt = find_fake_gather_words(mock.submits[0].ib_va[1]);
   CHECK(g1_pkt != NULL);
   if (g1_pkt) {
      CHECK(g1_pkt[0] == PKT3(PKT3_RELEASE_MEM, 6, 0));
      CHECK(g1_pkt[1] == 0x06603514u);
      CHECK(g1_pkt[2] == 0x40000000u);
      CHECK(g1_pkt[3] == (uint32_t)gfx_q->bc250_progress_va);
      CHECK(g1_pkt[4] == (uint32_t)(gfx_q->bc250_progress_va >> 32));
      CHECK(g1_pkt[5] == 1u && g1_pkt[6] == 0u && g1_pkt[7] == 0u);
   }
   /* Event log: ONLY [2(gfx_sub), 6(gfx_pub)] -> zero SignalSynchronizationObjectFromGpu2 calls. */
   CHECK(mock.event_count == 2 && mock.event_log[0] == 2u && mock.event_log[1] == 6u);

   /* 2. Dual-context GFX + ACE gang submit: BOTH rings use GPU-written RELEASE_MEM tails, 0 kernel signals. */
   struct radv_wddm2_cs gfx_pre, ace_pre, ace_cs, gfx_cs, ace_post, gfx_post;
   struct radv_wddm2_bo b0, b1, b2, b3, b4, b5;
   struct radv_winsys_ib ib0, ib1, ib2, ib3, ib4, ib5;
   init_fake_cs(&gfx_pre,  &b0, &ib0, AMD_IP_GFX,     0x200000ull, 8u);
   init_fake_cs(&ace_pre,  &b1, &ib1, AMD_IP_COMPUTE, 0x210000ull, 8u);
   init_fake_cs(&ace_cs,   &b2, &ib2, AMD_IP_COMPUTE, 0x220000ull, 24u);
   init_fake_cs(&gfx_cs,   &b3, &ib3, AMD_IP_GFX,     0x230000ull, 32u);
   init_fake_cs(&ace_post, &b4, &ib4, AMD_IP_COMPUTE, 0x240000ull, 8u);
   init_fake_cs(&gfx_post, &b5, &ib5, AMD_IP_GFX,     0x250000ull, 8u);
   struct ac_cmdbuf *pre_arr[2] = {&gfx_pre.base.base, &ace_pre.base.base};
   struct ac_cmdbuf *main_arr[2] = {&ace_cs.base.base, &gfx_cs.base.base};
   struct ac_cmdbuf *post_arr[2] = {&ace_post.base.base, &gfx_post.base.base};
   struct radv_winsys_submit_info s2 = {
      .ip_type = AMD_IP_GFX,
      .is_gang = true,
      .initial_preamble_count = 2,
      .initial_preamble_cs = pre_arr,
      .cs_count = 2,
      .cs_array = main_arr,
      .postamble_count = 2,
      .postamble_cs = post_arr,
   };
   CHECK(ws.base.cs_submit(rwctx, &s2, 0, NULL, 0, NULL) == VK_SUCCESS);
   struct radv_wddm2_queue *ace_q = &wctx->ace_queue;
   CHECK(ace_q->bc250_progress_va != 0);
   CHECK(ace_q->bc250_progress_va == mock.sync_gpu_vas[ace_q->bc250_progress.handle]);
   CHECK(ws.submit_stats.kernel_queues == 0);
   CHECK(mock.submit_count == 3);
   if (mock.submit_count == 3) {
      const struct gang_submit_rec *a = &mock.submits[1];
      const struct gang_submit_rec *g = &mock.submits[2];
      CHECK(a->ip_type == BC250_IP_COMPUTE && a->num_ibs == 4u);
      CHECK(g->ip_type == BC250_IP_GFX && g->num_ibs == 4u);
      const uint32_t *ace_pkt = find_fake_gather_words(a->ib_va[3]);
      const uint32_t *gfx_pkt = find_fake_gather_words(g->ib_va[3]);
      CHECK(ace_pkt != NULL && gfx_pkt != NULL);
      if (ace_pkt) {
         CHECK(ace_pkt[0] == PKT3(PKT3_RELEASE_MEM, 6, 0));
         CHECK(ace_pkt[1] == 0x06603514u && ace_pkt[2] == 0x40000000u);
         CHECK(ace_pkt[3] == (uint32_t)ace_q->bc250_progress_va);
         CHECK(ace_pkt[4] == (uint32_t)(ace_q->bc250_progress_va >> 32));
         CHECK(ace_pkt[5] == 1u && ace_pkt[6] == 0u && ace_pkt[7] == 0u);
      }
      if (gfx_pkt) {
         CHECK(gfx_pkt[0] == PKT3(PKT3_RELEASE_MEM, 6, 0));
         CHECK(gfx_pkt[1] == 0x06603514u && gfx_pkt[2] == 0x40000000u);
         CHECK(gfx_pkt[3] == (uint32_t)gfx_q->bc250_progress_va);
         CHECK(gfx_pkt[4] == (uint32_t)(gfx_q->bc250_progress_va >> 32));
         CHECK(gfx_pkt[5] == 2u && gfx_pkt[6] == 0u && gfx_pkt[7] == 0u);
      }
   }
   /* Event log for s2: ONLY [1(ace_sub), 2(gfx_sub), 5(ace_pub), 6(gfx_pub)], 0 kernel signals. */
   CHECK(mock.event_count == 6 && mock.event_log[2] == 1u && mock.event_log[3] == 2u &&
         mock.event_log[4] == 5u && mock.event_log[5] == 6u);
   CHECK(ws.submit_stats.progress_gpu == 3u && ws.submit_stats.progress_separate == 0u);

   /* Retire GPU-written fences so ctx_unbind/ctx_destroy tears down cleanly. */
   mock.sync_vals[gfx_q->bc250_progress.handle] = 2u;
   mock.sync_vals[ace_q->bc250_progress.handle] = 1u;
   CHECK(ws.base.ctx_unbind(rwctx) == VK_SUCCESS);
   ws.base.ctx_destroy(rwctx);

   radv_wddm2_deferred_finish(&ws);
   radv_wddm2_bo_pool_finish(&ws);
   simple_mtx_destroy(&ws.bo_cache.lock);
   simple_mtx_destroy(&ws.deferred.lock);
   simple_mtx_destroy(&ws.summary.lock);
}

/* ------------------------------------------------------------------ *
 * Test 7: GFX11 MTYPE_UC GTT placement for GL2_BYPASS & host-visible
 *         BOs + opt-in BC2S BC250_S_NO_MEM_SYNC flag
 * ------------------------------------------------------------------ */

static void
check_bo_domain(struct radv_wddm2_winsys *ws, struct align_mock_host *mock, uint64_t size, unsigned align,
                enum radeon_bo_domain req_domain, enum radeon_bo_flag flags, unsigned priority,
                enum radeon_bo_domain expect_domain, uint32_t expect_heap)
{
   struct radeon_winsys_bo *bo = NULL;
   mock->last_alloc_heap = 0;
   mock->last_alloc_gem_flags = 0;
   VkResult res = ws->base.buffer_create(&ws->base, size, align, req_domain, flags, priority, 0, NULL, &bo);
   CHECK(res == VK_SUCCESS && bo != NULL);
   if (bo) {
      CHECK(bo->initial_domain == expect_domain);
      if (!(flags & RADEON_FLAG_VIRTUAL))
         CHECK(mock->last_alloc_heap == expect_heap);
      ws->base.buffer_destroy(&ws->base, bo);
   }
}

static void
test_gfx11_uc_gtt_placement_and_no_mem_sync(void)
{
   /* Part A: GFX11 ws->bc250 BO domain placement vs BC-250 GFX10 & non-BC250 GFX11 invariance. */
   struct radv_wddm2_winsys ws11, ws10;
   struct align_mock_host mock11, mock10;
   init_align_ws(&ws11, &mock11, GFX11);
   radv_wddm2_cs_init_functions(&ws11);
   ws11.gpu_info.all_vram_visible = true;
   ws11.deferred.enabled = false; /* keep bo_cache off so every CreateAllocation2 hits mock */
   CHECK(ws11.bc250_no_mem_sync == true);

   /* cs_domain() always returns GTT on GFX11 ws->bc250 when bc250_no_mem_sync is active. */
   CHECK(ws11.base.cs_domain(&ws11.base) == RADEON_DOMAIN_GTT);

   const enum radeon_bo_flag cs_flags =
      RADEON_FLAG_INTERNAL | RADEON_FLAG_NO_INTERPROCESS_SHARING | RADEON_FLAG_CPU_ACCESS | RADEON_FLAG_GTT_WC |
      RADEON_FLAG_GL2_BYPASS | RADEON_FLAG_READ_ONLY;
   const enum radeon_bo_flag upload_flags =
      RADEON_FLAG_INTERNAL | RADEON_FLAG_NO_INTERPROCESS_SHARING | RADEON_FLAG_CPU_ACCESS | RADEON_FLAG_32BIT;
   const enum radeon_bo_flag event_dev_only_flags =
      RADEON_FLAG_GL2_BYPASS | RADEON_FLAG_NO_INTERPROCESS_SHARING | RADEON_FLAG_NO_CPU_ACCESS;
   const enum radeon_bo_flag gang_sem_flags =
      RADEON_FLAG_INTERNAL | RADEON_FLAG_GL2_BYPASS | RADEON_FLAG_NO_INTERPROCESS_SHARING;
   const enum radeon_bo_flag dev_coherent_flags =
      RADEON_FLAG_NO_INTERPROCESS_SHARING | RADEON_FLAG_CPU_ACCESS | RADEON_FLAG_GL2_BYPASS;
   const enum radeon_bo_flag app_host_vis_flags =
      RADEON_FLAG_NO_INTERPROCESS_SHARING | RADEON_FLAG_PREFER_LOCAL_BO | RADEON_FLAG_CPU_ACCESS;
   const enum radeon_bo_flag app_host_vis_32_flags =
      RADEON_FLAG_NO_INTERPROCESS_SHARING | RADEON_FLAG_PREFER_LOCAL_BO | RADEON_FLAG_CPU_ACCESS | RADEON_FLAG_32BIT;
   const enum radeon_bo_flag app_dev_local_flags =
      RADEON_FLAG_NO_INTERPROCESS_SHARING | RADEON_FLAG_PREFER_LOCAL_BO | RADEON_FLAG_NO_CPU_ACCESS;
   const enum radeon_bo_flag shader_flags =
      RADEON_FLAG_INTERNAL | RADEON_FLAG_NO_INTERPROCESS_SHARING | RADEON_FLAG_32BIT | RADEON_FLAG_READ_ONLY;
   const enum radeon_bo_flag desc_pool_flags =
      RADEON_FLAG_NO_INTERPROCESS_SHARING | RADEON_FLAG_32BIT | RADEON_FLAG_READ_ONLY;
   const enum radeon_bo_flag task_rings_flags =
      RADEON_FLAG_INTERNAL | RADEON_FLAG_NO_INTERPROCESS_SHARING | RADEON_FLAG_CPU_ACCESS;
   const enum radeon_bo_flag border_color_flags =
      RADEON_FLAG_INTERNAL | RADEON_FLAG_NO_INTERPROCESS_SHARING | RADEON_FLAG_CPU_ACCESS |
      RADEON_FLAG_READ_ONLY | RADEON_FLAG_GL2_BYPASS;
   const enum radeon_bo_flag shadow_regs_flags =
      RADEON_FLAG_INTERNAL | RADEON_FLAG_NO_INTERPROCESS_SHARING | RADEON_FLAG_CPU_ACCESS | RADEON_FLAG_GTT_WC |
      RADEON_FLAG_GL2_BYPASS | RADEON_FLAG_READ_ONLY;
   const enum radeon_bo_flag tma_flags =
      RADEON_FLAG_INTERNAL | RADEON_FLAG_NO_INTERPROCESS_SHARING | RADEON_FLAG_CPU_ACCESS | RADEON_FLAG_32BIT |
      RADEON_FLAG_GL2_BYPASS;
   const enum radeon_bo_flag tma_flags_no_bypass =
      RADEON_FLAG_INTERNAL | RADEON_FLAG_NO_INTERPROCESS_SHARING | RADEON_FLAG_CPU_ACCESS | RADEON_FLAG_32BIT;

   /* GFX11: GL2_BYPASS (CS IB1/IB2, shadow_regs_ib, VkEvent, gang_sem, DEVICE_COHERENT_AMD,
    * border_color_data.bo, tma_bo) and writable 32-bit internal CPU upload BOs MUST land in
    * MTYPE_UC GTT. */
   check_bo_domain(&ws11, &mock11, 65536, 4096, RADEON_DOMAIN_VRAM, cs_flags, RADV_BO_PRIORITY_CS,
                   RADEON_DOMAIN_GTT, BC250_HEAP_GTT);
   check_bo_domain(&ws11, &mock11, 65536, 4096, RADEON_DOMAIN_VRAM, shadow_regs_flags, RADV_BO_PRIORITY_CS,
                   RADEON_DOMAIN_GTT, BC250_HEAP_GTT);
   check_bo_domain(&ws11, &mock11, 65536, 4096, RADEON_DOMAIN_VRAM, upload_flags, RADV_BO_PRIORITY_UPLOAD_BUFFER,
                   RADEON_DOMAIN_GTT, BC250_HEAP_GTT);
   check_bo_domain(&ws11, &mock11, 4096, 4096, RADEON_DOMAIN_VRAM, event_dev_only_flags, RADV_BO_PRIORITY_FENCE,
                   RADEON_DOMAIN_GTT, BC250_HEAP_GTT);
   check_bo_domain(&ws11, &mock11, 4096, 4096, RADEON_DOMAIN_VRAM, gang_sem_flags, RADV_BO_PRIORITY_SCRATCH,
                   RADEON_DOMAIN_GTT, BC250_HEAP_GTT);
   check_bo_domain(&ws11, &mock11, 65536, 4096, RADEON_DOMAIN_VRAM, border_color_flags, RADV_BO_PRIORITY_SHADER,
                   RADEON_DOMAIN_GTT, BC250_HEAP_GTT);
   check_bo_domain(&ws11, &mock11, 4096, 4096, RADEON_DOMAIN_VRAM, tma_flags, RADV_BO_PRIORITY_SCRATCH,
                   RADEON_DOMAIN_GTT, BC250_HEAP_GTT);
   check_bo_domain(&ws11, &mock11, 4096, 4096, RADEON_DOMAIN_VRAM, tma_flags_no_bypass, RADV_BO_PRIORITY_SCRATCH,
                   RADEON_DOMAIN_GTT, BC250_HEAP_GTT);
   check_bo_domain(&ws11, &mock11, 65536, 4096, RADEON_DOMAIN_VRAM | RADEON_DOMAIN_GTT, dev_coherent_flags, 0,
                   RADEON_DOMAIN_GTT, BC250_HEAP_GTT);
   check_bo_domain(&ws11, &mock11, 65536, 4096, RADEON_DOMAIN_VRAM, dev_coherent_flags, 0,
                   RADEON_DOMAIN_GTT, BC250_HEAP_GTT);
   /* Redirected DEVICE_COHERENT_AMD GTT BO keeps GTT_USWC clear -> Cached WB + SNOOPED. */
   CHECK((mock11.last_alloc_gem_flags & (1ull << 0)) != 0);
   CHECK((mock11.last_alloc_gem_flags & (1ull << 2)) == 0);

   /* Exact account_domain create/destroy symmetry: redirected VRAM GL2_BYPASS BOs charge
    * allocated_vram_vis (preserving requested heap for VK_EXT_memory_budget) and uncharge
    * cleanly back to 0 on destroy without touching allocated_gtt. */
   {
      CHECK(ws11.allocated_vram == 0 && ws11.allocated_vram_vis == 0 && ws11.allocated_gtt == 0);
      struct radeon_winsys_bo *bo_vis = NULL;
      CHECK(ws11.base.buffer_create(&ws11.base, 65536, 4096, RADEON_DOMAIN_VRAM, dev_coherent_flags, 0, 0, NULL,
                                    &bo_vis) == VK_SUCCESS &&
            bo_vis != NULL);
      if (bo_vis) {
         CHECK(bo_vis->initial_domain == RADEON_DOMAIN_GTT);
         CHECK(radv_wddm2_bo(bo_vis)->account_domain == RADEON_DOMAIN_VRAM);
         CHECK(ws11.allocated_vram == 0);
         CHECK(ws11.allocated_vram_vis == bo_vis->size);
         CHECK(ws11.allocated_gtt == 0);
         ws11.base.buffer_destroy(&ws11.base, bo_vis);
      }
      CHECK(ws11.allocated_vram == 0 && ws11.allocated_vram_vis == 0 && ws11.allocated_gtt == 0);

      struct radeon_winsys_bo *bo_both = NULL;
      CHECK(ws11.base.buffer_create(&ws11.base, 65536, 4096, RADEON_DOMAIN_VRAM | RADEON_DOMAIN_GTT, dev_coherent_flags,
                                    0, 0, NULL, &bo_both) == VK_SUCCESS &&
            bo_both != NULL);
      if (bo_both) {
         CHECK(bo_both->initial_domain == RADEON_DOMAIN_GTT);
         CHECK(radv_wddm2_bo(bo_both)->account_domain == (RADEON_DOMAIN_VRAM | RADEON_DOMAIN_GTT));
         CHECK(ws11.allocated_vram_vis == bo_both->size);
         CHECK(ws11.allocated_gtt == bo_both->size);
         ws11.base.buffer_destroy(&ws11.base, bo_both);
      }
      CHECK(ws11.allocated_vram == 0 && ws11.allocated_vram_vis == 0 && ws11.allocated_gtt == 0);
   }

   /* GFX11: non-GL2_BYPASS app DEVICE_LOCAL | HOST_VISIBLE ("ReBAR", both 64-bit and 32-bit),
    * DEVICE_LOCAL-only, shader arenas, descriptor pools, encrypted BOs, and internal GPU
    * task_rings_bo / queue descriptor_bo MUST stay in Segment 1 VRAM (MTYPE_NC GL2-cached).
    * ReBAR BOs, shader arenas, descriptor pools, and DGC IES tables rely on initial_preamble_cs
    * INV_L2 for CPU-write visibility while keeping full 2 MiB GL2 caching for hot GPU reads. */
   check_bo_domain(&ws11, &mock11, 65536, 4096, RADEON_DOMAIN_VRAM, app_host_vis_flags, 0,
                   RADEON_DOMAIN_VRAM, BC250_HEAP_VRAM);
   check_bo_domain(&ws11, &mock11, 65536, 4096, RADEON_DOMAIN_VRAM, app_host_vis_32_flags, 0,
                   RADEON_DOMAIN_VRAM, BC250_HEAP_VRAM);
   check_bo_domain(&ws11, &mock11, 65536, 4096, RADEON_DOMAIN_VRAM | RADEON_DOMAIN_GTT, app_host_vis_flags, 0,
                   RADEON_DOMAIN_VRAM | RADEON_DOMAIN_GTT, BC250_HEAP_VRAM);
   check_bo_domain(&ws11, &mock11, 65536, 65536, RADEON_DOMAIN_VRAM, app_dev_local_flags, 0,
                   RADEON_DOMAIN_VRAM, BC250_HEAP_VRAM);
   check_bo_domain(&ws11, &mock11, 65536, 4096, RADEON_DOMAIN_VRAM, shader_flags, RADV_BO_PRIORITY_SHADER,
                   RADEON_DOMAIN_VRAM, BC250_HEAP_VRAM);
   check_bo_domain(&ws11, &mock11, 65536, 4096, RADEON_DOMAIN_VRAM, desc_pool_flags, RADV_BO_PRIORITY_DESCRIPTOR,
                   RADEON_DOMAIN_VRAM, BC250_HEAP_VRAM);
   check_bo_domain(&ws11, &mock11, 65536, 4096, RADEON_DOMAIN_VRAM, task_rings_flags, RADV_BO_PRIORITY_SCRATCH,
                   RADEON_DOMAIN_VRAM, BC250_HEAP_VRAM);
   check_bo_domain(&ws11, &mock11, 4096, 4096, RADEON_DOMAIN_VRAM,
                   task_rings_flags | RADEON_FLAG_READ_ONLY, RADV_BO_PRIORITY_DESCRIPTOR,
                   RADEON_DOMAIN_VRAM, BC250_HEAP_VRAM);
   /* RADEON_FLAG_ENCRYPTED stays in VRAM even when combined with GL2_BYPASS or CPU_ACCESS. */
   check_bo_domain(&ws11, &mock11, 65536, 4096, RADEON_DOMAIN_VRAM,
                   dev_coherent_flags | RADEON_FLAG_ENCRYPTED, 0,
                   RADEON_DOMAIN_VRAM, BC250_HEAP_VRAM);
   check_bo_domain(&ws11, &mock11, 65536, 4096, RADEON_DOMAIN_VRAM,
                   app_host_vis_flags | RADEON_FLAG_ENCRYPTED, 0,
                   RADEON_DOMAIN_VRAM, BC250_HEAP_VRAM);
   /* Virtual BO keeps its requested domain untouched. */
   check_bo_domain(&ws11, &mock11, 65536, 65536, RADEON_DOMAIN_VRAM, RADEON_FLAG_VIRTUAL, RADV_BO_PRIORITY_VIRTUAL,
                   RADEON_DOMAIN_VRAM, 0);

   /* Opt-out kill-switch (ws11.bc250_no_mem_sync == false): cleanly reverts ALL Wave 3 GTT
    * redirects so RADV_BC250_NO_MEM_SYNC=0 restores exact Wave 2 placement for A/B isolation. */
   ws11.bc250_no_mem_sync = false;
   CHECK(!radv_wddm2_cs_use_uc_gtt(ws11.bc250, ws11.gpu_info.gfx_level >= GFX11, ws11.bc250_no_mem_sync));
   check_bo_domain(&ws11, &mock11, 65536, 4096, RADEON_DOMAIN_VRAM, cs_flags, RADV_BO_PRIORITY_CS,
                   RADEON_DOMAIN_VRAM, BC250_HEAP_VRAM);
   check_bo_domain(&ws11, &mock11, 65536, 4096, RADEON_DOMAIN_VRAM, upload_flags, RADV_BO_PRIORITY_UPLOAD_BUFFER,
                   RADEON_DOMAIN_VRAM, BC250_HEAP_VRAM);
   check_bo_domain(&ws11, &mock11, 65536, 4096, RADEON_DOMAIN_VRAM, dev_coherent_flags, 0,
                   RADEON_DOMAIN_VRAM, BC250_HEAP_VRAM);
   check_bo_domain(&ws11, &mock11, 65536, 4096, RADEON_DOMAIN_VRAM, border_color_flags, RADV_BO_PRIORITY_SHADER,
                   RADEON_DOMAIN_VRAM, BC250_HEAP_VRAM);
   check_bo_domain(&ws11, &mock11, 4096, 4096, RADEON_DOMAIN_VRAM, tma_flags, RADV_BO_PRIORITY_SCRATCH,
                   RADEON_DOMAIN_VRAM, BC250_HEAP_VRAM);
   ws11.bc250_no_mem_sync = true;

   /* Non-BC250 GFX11 isolation: bc250 == false must NEVER activate Wave 3 placement or flag. */
   {
      struct radv_wddm2_winsys ws_non;
      memset(&ws_non, 0, sizeof(ws_non));
      ws_non.bc250 = false;
      ws_non.gpu_info.gfx_level = GFX11;
      radv_wddm2_bo_init_functions(&ws_non);
      radv_wddm2_cs_init_functions(&ws_non);
      CHECK(ws_non.bc250_no_mem_sync == false);
      CHECK(!radv_wddm2_bo_needs_uc_gtt(&ws_non, RADEON_DOMAIN_VRAM, cs_flags, RADV_BO_PRIORITY_CS));
      CHECK(!radv_wddm2_bo_needs_uc_gtt(&ws_non, RADEON_DOMAIN_VRAM, dev_coherent_flags, 0));
      CHECK(!radv_wddm2_bo_needs_uc_gtt(&ws_non, RADEON_DOMAIN_VRAM, upload_flags, RADV_BO_PRIORITY_UPLOAD_BUFFER));
      CHECK(!radv_wddm2_cs_use_uc_gtt(ws_non.bc250, ws_non.gpu_info.gfx_level >= GFX11, true));
   }

   /* BC-250 GFX10: 100% untouched - VRAM requests stay in VRAM. */
   init_align_ws(&ws10, &mock10, GFX10);
   radv_wddm2_cs_init_functions(&ws10);
   ws10.deferred.enabled = false;
   CHECK(ws10.bc250_no_mem_sync == false);
   check_bo_domain(&ws10, &mock10, 65536, 4096, RADEON_DOMAIN_VRAM, cs_flags, RADV_BO_PRIORITY_CS,
                   RADEON_DOMAIN_VRAM, BC250_HEAP_VRAM);
   check_bo_domain(&ws10, &mock10, 65536, 4096, RADEON_DOMAIN_VRAM, upload_flags, RADV_BO_PRIORITY_UPLOAD_BUFFER,
                   RADEON_DOMAIN_VRAM, BC250_HEAP_VRAM);
   check_bo_domain(&ws10, &mock10, 4096, 4096, RADEON_DOMAIN_VRAM, event_dev_only_flags, RADV_BO_PRIORITY_FENCE,
                   RADEON_DOMAIN_VRAM, BC250_HEAP_VRAM);
   check_bo_domain(&ws10, &mock10, 65536, 4096, RADEON_DOMAIN_VRAM, app_host_vis_flags, 0,
                   RADEON_DOMAIN_VRAM, BC250_HEAP_VRAM);

   finish_align_ws(&ws10);
   finish_align_ws(&ws11);

   /* Part B: BC2S BC250_S_NO_MEM_SYNC (0x4) emission on GFX11 (both GFX & ACE) only when
    * an IP-matching non-gang-wait initial_preamble_cs is present; absence when
    * initial_preamble_count == 0 (radv_queue_internal_submit), gang-wait-only preambles,
    * BC-250 GFX10, and opt-out via RADV_BC250_NO_MEM_SYNC=0 / bc250_no_mem_sync=false. */
   _putenv_s("RADV_BC250_NO_MEM_SYNC", "0");
   CHECK(BC250_ENV_BOOL_LAB(RADV_BC250_NO_MEM_SYNC, true) == false);
   CHECK(BC250_ENV_BOOL_REL(RADV_BC250_NO_MEM_SYNC, true) == true);
   _putenv_s("RADV_BC250_NO_MEM_SYNC", "1");
   CHECK(BC250_ENV_BOOL_LAB(RADV_BC250_NO_MEM_SYNC, true) == true);
   CHECK(BC250_ENV_BOOL_REL(RADV_BC250_NO_MEM_SYNC, true) == true);
   _putenv_s("RADV_BC250_NO_MEM_SYNC", "");
   CHECK(BC250_ENV_BOOL_LAB(RADV_BC250_NO_MEM_SYNC, true) == true);
   CHECK(BC250_ENV_BOOL_REL(RADV_BC250_NO_MEM_SYNC, true) == true);

   struct radv_wddm2_winsys ws;
   struct gang_mock_host mock;
   memset(&ws, 0, sizeof(ws));
   memset(&mock, 0, sizeof(mock));
   mock.auto_advance_signals = true;
   ws.bc250 = true;
   ws.bc250_multi_ib_submit = true;
   ws.bc250_gather_slots = 8;
   ws.gpu_info.gfx_level = GFX11;
   ws.gpu_info.family = CHIP_PHOENIX;
   ws.gpu_info.ip[AMD_IP_GFX].num_queues = 1;
   ws.gpu_info.ip[AMD_IP_COMPUTE].num_queues = 1;
   ws.host.dispatch = gang_mock_dispatch;
   ws.host.userdata = &mock;
   radv_wddm2_bo_init_functions(&ws);
   radv_wddm2_cs_init_functions(&ws);
   CHECK(ws.bc250_no_mem_sync == true);

   struct radeon_winsys_ctx *rwctx = NULL;
   int fake_cookie = 99;
   CHECK(ws.base.ctx_create_bindable(&ws.base, RADEON_CTX_PRIORITY_MEDIUM, &rwctx) == VK_SUCCESS);
   CHECK(ws.base.ctx_bind(rwctx, AMD_IP_GFX, &fake_cookie) == VK_SUCCESS);

   struct radv_wddm2_cs ace_cs, gfx_cs, ace_pre, gfx_pre, ace_wait_pre, gfx_wait_pre;
   struct radv_wddm2_bo ace_bo, gfx_bo, ace_pre_bo, gfx_pre_bo, ace_wait_bo, gfx_wait_bo;
   struct radv_winsys_ib ace_ib, gfx_ib, ace_pre_ib, gfx_pre_ib, ace_wait_ib, gfx_wait_ib;
   init_fake_cs(&ace_cs, &ace_bo, &ace_ib, AMD_IP_COMPUTE, 0x600000ull, 16u);
   init_fake_cs(&gfx_cs, &gfx_bo, &gfx_ib, AMD_IP_GFX, 0x610000ull, 16u);
   init_fake_cs(&ace_pre, &ace_pre_bo, &ace_pre_ib, AMD_IP_COMPUTE, 0x620000ull, 8u);
   init_fake_cs(&gfx_pre, &gfx_pre_bo, &gfx_pre_ib, AMD_IP_GFX, 0x630000ull, 8u);
   init_fake_cs(&ace_wait_pre, &ace_wait_bo, &ace_wait_ib, AMD_IP_COMPUTE, 0x640000ull, 4u);
   init_fake_cs(&gfx_wait_pre, &gfx_wait_bo, &gfx_wait_ib, AMD_IP_GFX, 0x650000ull, 4u);
   ace_wait_pre.base.is_gang_wait_preamble = true;
   gfx_wait_pre.base.is_gang_wait_preamble = true;

   struct ac_cmdbuf *gang_arr[2] = {&ace_cs.base.base, &gfx_cs.base.base};
   struct ac_cmdbuf *both_pre[4] = {
      &gfx_pre.base.base,
      &gfx_wait_pre.base.base,
      &ace_wait_pre.base.base,
      &ace_pre.base.base,
   };
   struct ac_cmdbuf *wait_only_pre[2] = {&gfx_wait_pre.base.base, &ace_wait_pre.base.base};
   struct radv_winsys_submit_info gang_sub = {
      .ip_type = AMD_IP_GFX,
      .is_gang = true,
      .cs_count = 2,
      .cs_array = gang_arr,
      .initial_preamble_count = 4,
      .initial_preamble_cs = both_pre,
   };

   /* GFX11 default with IP-matching initial_preamble_cs: both ACE (Node 2) and GFX (Node 0)
    * carry BC250_S_NO_MEM_SYNC (0x4). */
   CHECK(ws.base.cs_submit(rwctx, &gang_sub, 0, NULL, 0, NULL) == VK_SUCCESS);
   CHECK(mock.submit_count == 2);
   if (mock.submit_count == 2) {
      CHECK(mock.submits[0].ip_type == BC250_IP_COMPUTE &&
            (mock.submits[0].flags & BC250_S_NO_MEM_SYNC) == BC250_S_NO_MEM_SYNC);
      CHECK(mock.submits[1].ip_type == BC250_IP_GFX &&
            (mock.submits[1].flags & BC250_S_NO_MEM_SYNC) == BC250_S_NO_MEM_SYNC);
   }

   /* initial_preamble_count == 0 (models radv_queue_internal_submit()): NEVER set BC250_S_NO_MEM_SYNC. */
   struct radv_winsys_submit_info no_pre_sub = {
      .ip_type = AMD_IP_GFX,
      .is_gang = true,
      .cs_count = 2,
      .cs_array = gang_arr,
      .initial_preamble_count = 0,
      .initial_preamble_cs = NULL,
   };
   CHECK(ws.base.cs_submit(rwctx, &no_pre_sub, 0, NULL, 0, NULL) == VK_SUCCESS);
   CHECK(mock.submit_count == 4);
   if (mock.submit_count == 4) {
      CHECK(mock.submits[2].ip_type == BC250_IP_COMPUTE && (mock.submits[2].flags & BC250_S_NO_MEM_SYNC) == 0u);
      CHECK(mock.submits[3].ip_type == BC250_IP_GFX && (mock.submits[3].flags & BC250_S_NO_MEM_SYNC) == 0u);
   }

   /* Gang-wait-only preambles (no INV_L2 initial_preamble_cs): NEVER set BC250_S_NO_MEM_SYNC. */
   struct radv_winsys_submit_info wait_only_sub = {
      .ip_type = AMD_IP_GFX,
      .is_gang = true,
      .cs_count = 2,
      .cs_array = gang_arr,
      .initial_preamble_count = 2,
      .initial_preamble_cs = wait_only_pre,
   };
   CHECK(ws.base.cs_submit(rwctx, &wait_only_sub, 0, NULL, 0, NULL) == VK_SUCCESS);
   CHECK(mock.submit_count == 6);
   if (mock.submit_count == 6) {
      CHECK(mock.submits[4].ip_type == BC250_IP_COMPUTE && (mock.submits[4].flags & BC250_S_NO_MEM_SYNC) == 0u);
      CHECK(mock.submits[5].ip_type == BC250_IP_GFX && (mock.submits[5].flags & BC250_S_NO_MEM_SYNC) == 0u);
   }

   /* Opt-out (RADV_BC250_NO_MEM_SYNC=0 in lab flavour, or bc250_no_mem_sync=false): bit clear on both rings
    * even when IP-matching initial_preamble_cs is present. */
#ifdef AMDGPU_WDDM_LAB_FLAVOUR
   _putenv_s("RADV_BC250_NO_MEM_SYNC", "0");
   radv_wddm2_bo_init_functions(&ws);
   _putenv_s("RADV_BC250_NO_MEM_SYNC", "");
   CHECK(ws.bc250_no_mem_sync == false);
#else
   ws.bc250_no_mem_sync = false;
#endif
   CHECK(ws.base.cs_submit(rwctx, &gang_sub, 0, NULL, 0, NULL) == VK_SUCCESS);
   CHECK(mock.submit_count == 8);
   if (mock.submit_count == 8) {
      CHECK(mock.submits[6].ip_type == BC250_IP_COMPUTE && (mock.submits[6].flags & BC250_S_NO_MEM_SYNC) == 0u);
      CHECK(mock.submits[7].ip_type == BC250_IP_GFX && (mock.submits[7].flags & BC250_S_NO_MEM_SYNC) == 0u);
   }
   CHECK(ws.base.ctx_unbind(rwctx) == VK_SUCCESS);
   ws.base.ctx_destroy(rwctx);
   finish_align_ws(&ws);

   /* BC-250 GFX10: bc250_no_mem_sync defaults false and BC2S never sets BC250_S_NO_MEM_SYNC
    * even with an IP-matching initial_preamble_cs. */
   struct radv_wddm2_winsys ws_bc250;
   struct gang_mock_host mock_bc250;
   memset(&ws_bc250, 0, sizeof(ws_bc250));
   memset(&mock_bc250, 0, sizeof(mock_bc250));
   mock_bc250.auto_advance_signals = true;
   ws_bc250.bc250 = true;
   ws_bc250.bc250_multi_ib_submit = true;
   ws_bc250.bc250_gather_slots = 8;
   ws_bc250.gpu_info.gfx_level = GFX10;
   ws_bc250.gpu_info.family = CHIP_GFX1013;
   ws_bc250.gpu_info.ip[AMD_IP_GFX].num_queues = 1;
   ws_bc250.host.dispatch = gang_mock_dispatch;
   ws_bc250.host.userdata = &mock_bc250;
   radv_wddm2_bo_init_functions(&ws_bc250);
   radv_wddm2_cs_init_functions(&ws_bc250);
   CHECK(ws_bc250.bc250_no_mem_sync == false);
   struct radeon_winsys_ctx *ctx10 = NULL;
   CHECK(ws_bc250.base.ctx_create_bindable(&ws_bc250.base, RADEON_CTX_PRIORITY_MEDIUM, &ctx10) == VK_SUCCESS);
   CHECK(ws_bc250.base.ctx_bind(ctx10, AMD_IP_GFX, &fake_cookie) == VK_SUCCESS);
   struct ac_cmdbuf *gfx_only[1] = {&gfx_cs.base.base};
   struct ac_cmdbuf *gfx_pre_only[1] = {&gfx_pre.base.base};
   struct radv_winsys_submit_info sub10 = {
      .ip_type = AMD_IP_GFX,
      .cs_count = 1,
      .cs_array = gfx_only,
      .initial_preamble_count = 1,
      .initial_preamble_cs = gfx_pre_only,
   };
   CHECK(ws_bc250.base.cs_submit(ctx10, &sub10, 0, NULL, 0, NULL) == VK_SUCCESS);
   CHECK(mock_bc250.submit_count == 1 && (mock_bc250.submits[0].flags & BC250_S_NO_MEM_SYNC) == 0u);
   CHECK(ws_bc250.base.ctx_unbind(ctx10) == VK_SUCCESS);
   ws_bc250.base.ctx_destroy(ctx10);
   finish_align_ws(&ws_bc250);
}

/* ------------------------------------------------------------------ *
 * Test 8: Bounded GFX-to-ACE gang wait + gang.cs reuse across resets
 * ------------------------------------------------------------------ */

struct gang_reuse_ws_stats {
   unsigned create_gfx;
   unsigned create_compute;
   unsigned reset_gfx;
   unsigned reset_compute;
   unsigned destroy_gfx;
   unsigned destroy_compute;
};

struct gang_reuse_cs {
   struct ac_cmdbuf base;
   enum amd_ip_type ip;
   struct gang_reuse_ws_stats *stats;
};

static struct gang_reuse_ws_stats g_reuse_stats;

static struct ac_cmdbuf *
gang_reuse_cs_create(struct radeon_winsys *ws, enum amd_ip_type ip, bool is_secondary)
{
   (void)ws;
   (void)is_secondary;
   struct gang_reuse_cs *c = calloc(1, sizeof(*c));
   if (!c)
      return NULL;
   c->ip = ip;
   c->stats = &g_reuse_stats;
   if (ip == AMD_IP_COMPUTE)
      g_reuse_stats.create_compute++;
   else
      g_reuse_stats.create_gfx++;
   return &c->base;
}

static void
gang_reuse_cs_reset(struct ac_cmdbuf *b)
{
   struct gang_reuse_cs *c = (struct gang_reuse_cs *)b;
   b->cdw = 0;
   if (c->ip == AMD_IP_COMPUTE)
      c->stats->reset_compute++;
   else
      c->stats->reset_gfx++;
}

static void
gang_reuse_cs_destroy(struct ac_cmdbuf *b)
{
   struct gang_reuse_cs *c = (struct gang_reuse_cs *)b;
   if (c->ip == AMD_IP_COMPUTE)
      c->stats->destroy_compute++;
   else
      c->stats->destroy_gfx++;
   free(c);
}

static void *VKAPI_PTR
gang_reuse_alloc(void *user_data, size_t size, size_t align, VkSystemAllocationScope scope)
{
   (void)user_data;
   (void)align;
   (void)scope;
   return malloc(size ? size : 1);
}

static void *VKAPI_PTR
gang_reuse_realloc(void *user_data, void *orig, size_t size, size_t align, VkSystemAllocationScope scope)
{
   (void)user_data;
   (void)align;
   (void)scope;
   return realloc(orig, size ? size : 1);
}

static void VKAPI_PTR
gang_reuse_free(void *user_data, void *mem)
{
   (void)user_data;
   free(mem);
}

static uint32_t
gang_reuse_part_hash(const void *key)
{
   return (uint32_t)(uintptr_t)key;
}

static bool
gang_reuse_part_equals(const void *a, const void *b)
{
   return a == b;
}

static struct radv_shader_part_cache_ops gang_reuse_ps_epilog_ops = {
   .hash = gang_reuse_part_hash,
   .equals = gang_reuse_part_equals,
};

static void
test_gfx11_gang_ace_pacing_and_cs_reuse(void)
{
   /* Part A: radv_wddm2_gang_gfx_wait_target helper boundary cases. */
   uint64_t target = 0xdeadbeefull;
   CHECK(!radv_wddm2_gang_gfx_wait_target(0, 0, &target));
   CHECK(!radv_wddm2_gang_gfx_wait_target(3, 5, &target)); /* seen > wait must not underflow */
   for (uint64_t depth = 0; depth <= RADV_WDDM2_GANG_MAX_GFX_IN_FLIGHT; depth++) {
      CHECK(!radv_wddm2_gang_gfx_wait_target(100u + depth, 100u, &target));
   }
   CHECK(radv_wddm2_gang_gfx_wait_target(100u + RADV_WDDM2_GANG_MAX_GFX_IN_FLIGHT + 1u, 100u, &target));
   CHECK(target == 101u);
   CHECK(radv_wddm2_gang_gfx_wait_target(50u, 10u, &target));
   CHECK(target == 50u - RADV_WDDM2_GANG_MAX_GFX_IN_FLIGHT);

   /* Part B: Live cs_submit enforces bounded in-flight depth on Node 2 ACE. */
   struct radv_wddm2_winsys ws;
   struct gang_mock_host mock;
   memset(&ws, 0, sizeof(ws));
   memset(&mock, 0, sizeof(mock));
   ws.bc250 = true;
   ws.bc250_multi_ib_submit = true;
   ws.bc250_gather_slots = 16;
   ws.gpu_info.gfx_level = GFX11;
   ws.gpu_info.family = CHIP_PHOENIX;
   ws.gpu_info.ip[AMD_IP_GFX].num_queues = 1;
   ws.gpu_info.ip[AMD_IP_COMPUTE].num_queues = 1;
   ws.host.dispatch = gang_mock_dispatch;
   ws.host.userdata = &mock;
   radv_wddm2_bo_init_functions(&ws);
   radv_wddm2_cs_init_functions(&ws);

   struct radeon_winsys_ctx *rwctx = NULL;
   CHECK(ws.base.ctx_create_bindable(&ws.base, RADEON_CTX_PRIORITY_MEDIUM, &rwctx) == VK_SUCCESS);
   int fake_cookie = 99;
   CHECK(ws.base.ctx_bind(rwctx, AMD_IP_GFX, &fake_cookie) == VK_SUCCESS);

   struct radv_wddm2_cs gfx_cs, ace_cs;
   struct radv_wddm2_bo gfx_bo, ace_bo;
   struct radv_winsys_ib gfx_ib, ace_ib;
   init_fake_cs(&gfx_cs, &gfx_bo, &gfx_ib, AMD_IP_GFX, 0x600000ull, 16u);
   init_fake_cs(&ace_cs, &ace_bo, &ace_ib, AMD_IP_COMPUTE, 0x610000ull, 16u);
   struct ac_cmdbuf *gfx_only[1] = {&gfx_cs.base.base};
   struct ac_cmdbuf *gang_arr[2] = {&ace_cs.base.base, &gfx_cs.base.base};
   struct radv_winsys_submit_info non_gang = {
      .ip_type = AMD_IP_GFX,
      .cs_count = 1,
      .cs_array = gfx_only,
   };
   struct radv_winsys_submit_info gang_sub = {
      .ip_type = AMD_IP_GFX,
      .is_gang = true,
      .cs_count = 2,
      .cs_array = gang_arr,
   };

   /* Keep GFX progress fence unretired (seen == 0). Queue RADV_WDDM2_GANG_MAX_GFX_IN_FLIGHT
    * non-gang GFX submits -> depth == 4 -> next gang submit must NOT emit an ACE->GFX wait. */
   mock.auto_advance_signals = false;
   for (unsigned i = 0; i < RADV_WDDM2_GANG_MAX_GFX_IN_FLIGHT; i++)
      CHECK(ws.base.cs_submit(rwctx, &non_gang, 0, NULL, 0, NULL) == VK_SUCCESS);
   CHECK(ws.base.cs_submit(rwctx, &gang_sub, 0, NULL, 0, NULL) == VK_SUCCESS);
   CHECK(mock.ace_waits_seen == 0);

   /* Now depth == 5 (> 4) with seen == 0 -> next gang submit MUST wait on GFX progress value
    * (5 - 4) == 1 and account submit_stats. */
   CHECK(ws.base.cs_submit(rwctx, &gang_sub, 0, NULL, 0, NULL) == VK_SUCCESS);
   CHECK(mock.ace_waits_seen == 1 && mock.ace_wait_values[0] == 1u);
   CHECK(p_atomic_read(&ws.submit_stats.wait_calls) == 1u);
   CHECK(p_atomic_read(&ws.submit_stats.wait_objects) == 1u);

   /* Advance progress so teardown unbinds cleanly. */
   mock.auto_advance_signals = true;
   CHECK(ws.base.cs_submit(rwctx, &gang_sub, 0, NULL, 0, NULL) == VK_SUCCESS);
   CHECK(ws.base.ctx_unbind(rwctx) == VK_SUCCESS);
   ws.base.ctx_destroy(rwctx);
   finish_align_ws(&ws);

   /* Part C: cmd_buffer->gang.cs is reset and parked in gang.saved_cs across resets, stays NULL
    * on a non-mesh follow-up recording, and reuses the same stream on the next radv_gang_init. */
   memset(&g_reuse_stats, 0, sizeof(g_reuse_stats));
   struct radeon_winsys fake_ws;
   memset(&fake_ws, 0, sizeof(fake_ws));
   fake_ws.cs_create = gang_reuse_cs_create;
   fake_ws.cs_reset = gang_reuse_cs_reset;
   fake_ws.cs_destroy = gang_reuse_cs_destroy;

   struct radv_instance *inst = calloc(1, sizeof(*inst));
   struct radv_physical_device *pdev = calloc(1, sizeof(*pdev));
   struct radv_device *dev = calloc(1, sizeof(*dev));
   CHECK(inst && pdev && dev);
   if (inst && pdev && dev) {
      vk_object_base_instance_init(&inst->vk, &inst->vk.base, VK_OBJECT_TYPE_INSTANCE);
      list_inithead(&inst->vk.debug_utils.instance_callbacks);
      list_inithead(&inst->vk.debug_utils.callbacks);
      list_inithead(&inst->vk.debug_report.callbacks);

      pdev->vk.instance = &inst->vk;
      pdev->ws = &fake_ws;
      pdev->info.gfx_level = GFX11;
      pdev->vk_queue_to_radv[0] = RADV_QUEUE_GENERAL;

      const VkAllocationCallbacks alloc = {
         .pfnAllocation = gang_reuse_alloc,
         .pfnReallocation = gang_reuse_realloc,
         .pfnFree = gang_reuse_free,
      };
      vk_object_base_init(&dev->vk, &dev->vk.base, VK_OBJECT_TYPE_DEVICE);
      dev->vk.physical = &pdev->vk;
      dev->vk.alloc = alloc;
      dev->vk.command_buffer_ops = &radv_cmd_buffer_ops;
      dev->ws = &fake_ws;
      dev->ps_epilogs.ops = &gang_reuse_ps_epilog_ops;

      struct vk_command_pool pool;
      memset(&pool, 0, sizeof(pool));
      const VkCommandPoolCreateInfo pool_info = {
         .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
         .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
         .queueFamilyIndex = 0,
      };
      CHECK(vk_command_pool_init(&dev->vk, &pool, &pool_info, &alloc) == VK_SUCCESS);

      const VkCommandBufferAllocateInfo cb_alloc_info = {
         .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
         .commandPool = vk_command_pool_to_handle(&pool),
         .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
         .commandBufferCount = 1,
      };
      VkCommandBuffer h_cb1 = VK_NULL_HANDLE;
      CHECK(vk_common_AllocateCommandBuffers(vk_device_to_handle(&dev->vk), &cb_alloc_info, &h_cb1) == VK_SUCCESS);
      VK_FROM_HANDLE(radv_cmd_buffer, cb1, h_cb1);
      CHECK(cb1->gang.cs == NULL && cb1->gang.saved_cs == NULL);
      CHECK(g_reuse_stats.create_compute == 0);

      /* Frame 1 (mesh): allocates compute gang stream once. */
      CHECK(radv_gang_init(cb1));
      struct radv_cmd_stream *orig_stream = cb1->gang.cs;
      CHECK(orig_stream != NULL && cb1->gang.saved_cs == NULL);
      CHECK(g_reuse_stats.create_compute == 1 && g_reuse_stats.destroy_compute == 0);

      /* Reset 1: resets and parks stream in saved_cs; gang.cs becomes NULL so a non-mesh
       * follow-up recording does not trigger a gang submission. */
      radv_cmd_buffer_ops.reset(&cb1->vk, 0);
      CHECK(cb1->gang.cs == NULL && cb1->gang.saved_cs == orig_stream);
      CHECK(g_reuse_stats.reset_compute == 1 && g_reuse_stats.destroy_compute == 0);

      /* Frame 2 (non-mesh follow-up) + Reset 2: gang.cs stays NULL, saved_cs stays parked. */
      radv_cmd_buffer_ops.reset(&cb1->vk, 0);
      CHECK(cb1->gang.cs == NULL && cb1->gang.saved_cs == orig_stream);
      CHECK(g_reuse_stats.reset_compute == 1 && g_reuse_stats.destroy_compute == 0);

      /* Frame 3 (mesh again): reuses exact same stream with zero new allocations. */
      CHECK(radv_gang_init(cb1));
      CHECK(cb1->gang.cs == orig_stream && cb1->gang.saved_cs == NULL);
      CHECK(g_reuse_stats.create_compute == 1 && g_reuse_stats.destroy_compute == 0);

      /* Destroy while active in gang.cs. */
      vk_common_FreeCommandBuffers(vk_device_to_handle(&dev->vk), vk_command_pool_to_handle(&pool), 1, &h_cb1);
      CHECK(g_reuse_stats.destroy_compute == 1);

      /* Second cmdbuf destroyed while parked in gang.saved_cs must also free with zero leak. */
      VkCommandBuffer h_cb2 = VK_NULL_HANDLE;
      CHECK(vk_common_AllocateCommandBuffers(vk_device_to_handle(&dev->vk), &cb_alloc_info, &h_cb2) == VK_SUCCESS);
      VK_FROM_HANDLE(radv_cmd_buffer, cb2, h_cb2);
      CHECK(radv_gang_init(cb2));
      CHECK(g_reuse_stats.create_compute == 2);
      radv_cmd_buffer_ops.reset(&cb2->vk, 0);
      CHECK(cb2->gang.cs == NULL && cb2->gang.saved_cs != NULL);
      vk_common_FreeCommandBuffers(vk_device_to_handle(&dev->vk), vk_command_pool_to_handle(&pool), 1, &h_cb2);
      CHECK(g_reuse_stats.destroy_compute == 2);

      /* Reset with VK_COMMAND_BUFFER_RESET_RELEASE_RESOURCES_BIT destroys both active gang.cs
       * and parked gang.saved_cs, and re-allocates cleanly on a subsequent radv_gang_init. */
      VkCommandBuffer h_cb3 = VK_NULL_HANDLE;
      CHECK(vk_common_AllocateCommandBuffers(vk_device_to_handle(&dev->vk), &cb_alloc_info, &h_cb3) == VK_SUCCESS);
      VK_FROM_HANDLE(radv_cmd_buffer, cb3, h_cb3);
      CHECK(radv_gang_init(cb3));
      CHECK(g_reuse_stats.create_compute == 3 && cb3->gang.cs != NULL && cb3->gang.saved_cs == NULL);
      radv_cmd_buffer_ops.reset(&cb3->vk, VK_COMMAND_BUFFER_RESET_RELEASE_RESOURCES_BIT);
      CHECK(cb3->gang.cs == NULL && cb3->gang.saved_cs == NULL);
      CHECK(g_reuse_stats.destroy_compute == 3);

      CHECK(radv_gang_init(cb3));
      CHECK(g_reuse_stats.create_compute == 4 && cb3->gang.cs != NULL && cb3->gang.saved_cs == NULL);
      radv_cmd_buffer_ops.reset(&cb3->vk, 0);
      CHECK(cb3->gang.cs == NULL && cb3->gang.saved_cs != NULL);
      radv_cmd_buffer_ops.reset(&cb3->vk, VK_COMMAND_BUFFER_RESET_RELEASE_RESOURCES_BIT);
      CHECK(cb3->gang.cs == NULL && cb3->gang.saved_cs == NULL);
      CHECK(g_reuse_stats.destroy_compute == 4);
      vk_common_FreeCommandBuffers(vk_device_to_handle(&dev->vk), vk_command_pool_to_handle(&pool), 1, &h_cb3);
      CHECK(g_reuse_stats.destroy_compute == 4);

      vk_command_pool_finish(&pool);
   }
   free(dev);
   free(pdev);
   free(inst);
}

/* ------------------------------------------------------------------ *
 * Test 9: Task-ring preamble barrier bits, PM4 packet emission, and
 *         gang vs non-gang GFX preamble selection
 * ------------------------------------------------------------------ */

static bool
pm4_contains_event_write(const uint32_t *buf, unsigned cdw, uint32_t event_type)
{
   const uint32_t hdr = PKT3(PKT3_EVENT_WRITE, 0, 0);
   const uint32_t want = EVENT_TYPE(event_type) | EVENT_INDEX(4);
   for (unsigned i = 0; i + 1 < cdw; i++) {
      if (buf[i] == hdr && buf[i + 1] == want)
         return true;
   }
   return false;
}

static bool
pm4_contains_pkt3_op(const uint32_t *buf, unsigned cdw, uint32_t op)
{
   for (unsigned i = 0; i < cdw; i++) {
      if ((buf[i] & 0xC000FF00u) == (0xC0000000u | (op << 8)))
         return true;
   }
   return false;
}

static void
test_gfx11_task_ring_preamble_flush_and_selection(void)
{
   /* Part A: radv_queue_preamble_flush_bits across GFX11/GFX10, GFX/COMPUTE, and task rings. */
   const enum ac_barrier_flags gfx11_full_task =
      radv_queue_preamble_flush_bits(RADV_QUEUE_GENERAL, GFX11, 0, true);
   CHECK((gfx11_full_task & (AC_BARRIER_SYNC_PS | AC_BARRIER_SYNC_VS | AC_BARRIER_SYNC_CS |
                             AC_BARRIER_INV_L2 | AC_BARRIER_PFP_SYNC_ME)) ==
         (AC_BARRIER_SYNC_PS | AC_BARRIER_SYNC_VS | AC_BARRIER_SYNC_CS |
          AC_BARRIER_INV_L2 | AC_BARRIER_PFP_SYNC_ME));

   /* GFX initial and continue preambles with task_rings MUST NOT stall on PS or GFX-queue CS
    * (nor emit a duplicate VS_PARTIAL_FLUSH after line 1265's VS_PARTIAL_FLUSH + VGT_FLUSH). */
   const enum ac_barrier_flags gfx11_init_task =
      radv_queue_preamble_flush_bits(RADV_QUEUE_GENERAL, GFX11, 1, true);
   CHECK((gfx11_init_task & (AC_BARRIER_INV_L2 | AC_BARRIER_PFP_SYNC_ME)) ==
         (AC_BARRIER_INV_L2 | AC_BARRIER_PFP_SYNC_ME));
   CHECK((gfx11_init_task & (AC_BARRIER_SYNC_PS | AC_BARRIER_SYNC_CS | AC_BARRIER_SYNC_VS)) == 0);

   const enum ac_barrier_flags gfx11_cont_task =
      radv_queue_preamble_flush_bits(RADV_QUEUE_GENERAL, GFX11, 2, true);
   CHECK((gfx11_cont_task & (AC_BARRIER_INV_L2 | AC_BARRIER_PFP_SYNC_ME)) ==
         (AC_BARRIER_INV_L2 | AC_BARRIER_PFP_SYNC_ME));
   CHECK((gfx11_cont_task & (AC_BARRIER_SYNC_PS | AC_BARRIER_SYNC_CS | AC_BARRIER_SYNC_VS)) == 0);

   /* Negative controls: non-task continue preamble has zero flush; GFX10 folds PFP_SYNC_ME into
    * ACQUIRE_MEM (without SYNC_PS/SYNC_CS), while GFX9 omits PFP_SYNC_ME. */
   CHECK(radv_queue_preamble_flush_bits(RADV_QUEUE_GENERAL, GFX11, 2, false) == 0);
   CHECK(radv_queue_preamble_flush_bits(RADV_QUEUE_COMPUTE, GFX11, 2, false) == 0);
   const enum ac_barrier_flags gfx10_init_task =
      radv_queue_preamble_flush_bits(RADV_QUEUE_GENERAL, GFX10, 1, true);
   CHECK((gfx10_init_task & (AC_BARRIER_INV_L2 | AC_BARRIER_PFP_SYNC_ME)) ==
         (AC_BARRIER_INV_L2 | AC_BARRIER_PFP_SYNC_ME));
   CHECK((gfx10_init_task & (AC_BARRIER_SYNC_PS | AC_BARRIER_SYNC_CS)) == 0);
   const enum ac_barrier_flags gfx9_init_task =
      radv_queue_preamble_flush_bits(RADV_QUEUE_GENERAL, GFX9, 1, true);
   CHECK((gfx9_init_task & AC_BARRIER_INV_L2) != 0);
   CHECK((gfx9_init_task & (AC_BARRIER_PFP_SYNC_ME | AC_BARRIER_SYNC_PS | AC_BARRIER_SYNC_CS)) == 0);

   /* Positive control: ACE compute preambles with task_rings MUST keep AC_BARRIER_SYNC_CS. */
   for (unsigned idx = 0; idx < 3; idx++) {
      const enum ac_barrier_flags ace_task =
         radv_queue_preamble_flush_bits(RADV_QUEUE_COMPUTE, GFX11, idx, true);
      CHECK((ace_task & (AC_BARRIER_SYNC_CS | AC_BARRIER_INV_L2)) ==
            (AC_BARRIER_SYNC_CS | AC_BARRIER_INV_L2));
      CHECK((ace_task & (AC_BARRIER_SYNC_PS | AC_BARRIER_SYNC_VS | AC_BARRIER_PFP_SYNC_ME)) == 0);
   }
   const enum ac_barrier_flags ace_init_no_task =
      radv_queue_preamble_flush_bits(RADV_QUEUE_COMPUTE, GFX11, 1, false);
   CHECK((ace_init_no_task & AC_BARRIER_INV_L2) != 0 && (ace_init_no_task & AC_BARRIER_SYNC_CS) == 0);

   /* Part B: Verify emitted PM4 barrier packets on GFX11 directly via ac_emit_barrier. */
   uint32_t pm4_buf[128];
   struct ac_cmdbuf cmd = { .buf = pm4_buf, .max_dw = ARRAY_SIZE(pm4_buf) };
   enum ac_rgp_flush_bits rgp = 0;
   struct ac_barrier_state barrier = {
      .flags = gfx11_init_task,
      .pws_acquire_point = AC_PWS_ACQUIRE_POINT_PFP,
   };
   ac_emit_barrier(&cmd, GFX11, AMD_IP_GFX, &barrier, NULL, &rgp);
   CHECK(cmd.cdw > 0);
   CHECK(pm4_contains_pkt3_op(pm4_buf, cmd.cdw, PKT3_ACQUIRE_MEM));
   CHECK(!pm4_contains_event_write(pm4_buf, cmd.cdw, V_028A90_PS_PARTIAL_FLUSH));
   CHECK(!pm4_contains_event_write(pm4_buf, cmd.cdw, V_028A90_CS_PARTIAL_FLUSH));
   CHECK(!pm4_contains_event_write(pm4_buf, cmd.cdw, V_028A90_VS_PARTIAL_FLUSH));

   /* Negative control: full flush preamble (i == 0) MUST emit PS, CS, and VS partial flushes. */
   cmd.cdw = 0;
   rgp = 0;
   barrier.flags = gfx11_full_task;
   ac_emit_barrier(&cmd, GFX11, AMD_IP_GFX, &barrier, NULL, &rgp);
   CHECK(pm4_contains_event_write(pm4_buf, cmd.cdw, V_028A90_PS_PARTIAL_FLUSH));
   CHECK(pm4_contains_event_write(pm4_buf, cmd.cdw, V_028A90_CS_PARTIAL_FLUSH));
   CHECK(pm4_contains_event_write(pm4_buf, cmd.cdw, V_028A90_VS_PARTIAL_FLUSH));
   CHECK(pm4_contains_pkt3_op(pm4_buf, cmd.cdw, PKT3_ACQUIRE_MEM));

   /* Positive control: ACE compute task preamble emits CS_PARTIAL_FLUSH + ACQUIRE_MEM. */
   cmd.cdw = 0;
   rgp = 0;
   barrier.flags = radv_queue_preamble_flush_bits(RADV_QUEUE_COMPUTE, GFX11, 1, true);
   ac_emit_barrier(&cmd, GFX11, AMD_IP_COMPUTE, &barrier, NULL, &rgp);
   CHECK(pm4_contains_event_write(pm4_buf, cmd.cdw, V_028A90_CS_PARTIAL_FLUSH));
   CHECK(!pm4_contains_event_write(pm4_buf, cmd.cdw, V_028A90_PS_PARTIAL_FLUSH));
   CHECK(pm4_contains_pkt3_op(pm4_buf, cmd.cdw, PKT3_ACQUIRE_MEM));

   /* Part C: Gang vs non-gang GFX preamble selection. */
   struct radv_cmd_stream s_init = {0}, s_full = {0}, s_cont = {0};
   struct radv_cmd_stream t_init = {0}, t_full = {0}, t_cont = {0};
   struct radv_queue_state qs = {
      .initial_preamble_cs = &s_init,
      .initial_full_flush_preamble_cs = &s_full,
      .continue_preamble_cs = &s_cont,
      .task_initial_preamble_cs = &t_init,
      .task_initial_full_flush_preamble_cs = &t_full,
      .task_continue_preamble_cs = &t_cont,
   };
   struct radv_cmd_stream *got_init = NULL, *got_cont = NULL;
   /* Non-gang submit selects non-task preambles even when task_rings_bo is allocated. */
   radv_queue_select_gfx_preambles(&qs, false, false, &got_init, &got_cont);
   CHECK(got_init == &s_init && got_cont == &s_cont);
   radv_queue_select_gfx_preambles(&qs, false, true, &got_init, &got_cont);
   CHECK(got_init == &s_full && got_cont == &s_cont);
   /* Gang submit selects task-ring preambles. */
   radv_queue_select_gfx_preambles(&qs, true, false, &got_init, &got_cont);
   CHECK(got_init == &t_init && got_cont == &t_cont);
   radv_queue_select_gfx_preambles(&qs, true, true, &got_init, &got_cont);
   CHECK(got_init == &t_full && got_cont == &t_cont);
   /* Gang submit without task rings (e.g. meta gang compute) falls back to normal preambles. */
   qs.task_initial_preamble_cs = NULL;
   qs.task_initial_full_flush_preamble_cs = NULL;
   qs.task_continue_preamble_cs = NULL;
   radv_queue_select_gfx_preambles(&qs, true, false, &got_init, &got_cont);
   CHECK(got_init == &s_init && got_cont == &s_cont);
}

static unsigned g_suballoc_cs_domain_calls;

static enum radeon_bo_domain
suballoc_counting_cs_domain(const struct radeon_winsys *ws)
{
   (void)ws;
   g_suballoc_cs_domain_calls++;
   return RADEON_DOMAIN_VRAM;
}

/* Test 10: VERTEX_INPUT_BINDING_STRIDE fast path, sibling viewport/scissor no-op dirtying,
 * and zero cs_domain() calls on CPU_UPLOAD / APU linear suballocations. */
static void
test_vb_stride_and_suballoc_fastpath(void)
{
   memset(&g_reuse_stats, 0, sizeof(g_reuse_stats));
   g_suballoc_cs_domain_calls = 0;

   struct radeon_winsys fake_ws;
   memset(&fake_ws, 0, sizeof(fake_ws));
   fake_ws.cs_create = gang_reuse_cs_create;
   fake_ws.cs_reset = gang_reuse_cs_reset;
   fake_ws.cs_destroy = gang_reuse_cs_destroy;
   fake_ws.cs_domain = suballoc_counting_cs_domain;

   struct radv_instance *inst = calloc(1, sizeof(*inst));
   struct radv_physical_device *pdev = calloc(1, sizeof(*pdev));
   struct radv_device *dev = calloc(1, sizeof(*dev));
   CHECK(inst && pdev && dev);
   if (!inst || !pdev || !dev) {
      free(dev);
      free(pdev);
      free(inst);
      return;
   }

   vk_object_base_instance_init(&inst->vk, &inst->vk.base, VK_OBJECT_TYPE_INSTANCE);
   list_inithead(&inst->vk.debug_utils.instance_callbacks);
   list_inithead(&inst->vk.debug_utils.callbacks);
   list_inithead(&inst->vk.debug_report.callbacks);

   pdev->vk.instance = &inst->vk;
   pdev->ws = &fake_ws;
   pdev->info.gfx_level = GFX11;
   pdev->info.has_dedicated_vram = false;
   pdev->info.smem_cache_line_size = 64;
   pdev->vk_queue_to_radv[0] = RADV_QUEUE_GENERAL;

   const VkAllocationCallbacks alloc = {
      .pfnAllocation = gang_reuse_alloc,
      .pfnReallocation = gang_reuse_realloc,
      .pfnFree = gang_reuse_free,
   };
   vk_object_base_init(&dev->vk, &dev->vk.base, VK_OBJECT_TYPE_DEVICE);
   dev->vk.physical = &pdev->vk;
   dev->vk.alloc = alloc;
   dev->vk.command_buffer_ops = &radv_cmd_buffer_ops;
   dev->ws = &fake_ws;
   dev->ps_epilogs.ops = &gang_reuse_ps_epilog_ops;

   struct vk_command_pool pool;
   memset(&pool, 0, sizeof(pool));
   const VkCommandPoolCreateInfo pool_info = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
      .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
      .queueFamilyIndex = 0,
   };
   CHECK(vk_command_pool_init(&dev->vk, &pool, &pool_info, &alloc) == VK_SUCCESS);

   const VkCommandBufferAllocateInfo cb_alloc_info = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = vk_command_pool_to_handle(&pool),
      .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
      .commandBufferCount = 1,
   };
   VkCommandBuffer h_cb = VK_NULL_HANDLE;
   CHECK(vk_common_AllocateCommandBuffers(vk_device_to_handle(&dev->vk), &cb_alloc_info, &h_cb) == VK_SUCCESS);
   VK_FROM_HANDLE(radv_cmd_buffer, cb, h_cb);

   struct radv_shader dummy_vs;
   memset(&dummy_vs, 0, sizeof(dummy_vs));

   /* Part A1: First bind after zero-init with stride == 0 (matching vi_binding_strides[0] == 0). */
   cb->state.dirty = 0;
   cb->state.dirty_dynamic = 0;
   cb->state.vb_desc_vs = &dummy_vs;
   VkBindVertexBuffer3InfoKHR vb_info = {
      .sType = VK_STRUCTURE_TYPE_BIND_VERTEX_BUFFER_3_INFO_KHR,
      .addressRange = { .address = 0x10000ull, .size = 4096u, .stride = 0u },
      .setStride = VK_TRUE,
   };
   radv_CmdBindVertexBuffers3KHR(h_cb, 0, 1, &vb_info);
   CHECK(cb->state.dynamic.vk.vi_binding_strides[0] == 0u);
   CHECK(cb->state.vb_desc_vs == NULL);
   CHECK((cb->state.dirty & RADV_CMD_DIRTY(VERTEX_BUFFER)) != 0);
   CHECK((cb->state.dirty & RADV_CMD_DIRTY(VS_PROLOG_STATE)) != 0);
   CHECK(cb->state.dynamic.vertex_input.vbo_misaligned_mask_invalid != 0);
   CHECK((cb->state.dirty_dynamic & RADV_DYNAMIC(VERTEX_INPUT_BINDING_STRIDE)) == 0);

   /* Part A2: Aligned stride change (0 -> 32) invalidates VB desc + sets VERTEX_BUFFER,
    * without dirtying dirty_dynamic or VS_PROLOG_STATE. */
   cb->state.dirty = 0;
   cb->state.dirty_dynamic = 0;
   cb->state.vb_desc_vs = &dummy_vs;
   cb->state.dynamic.vertex_input.vbo_misaligned_mask_invalid = 0;
   vb_info.addressRange.address = 0x20000ull;
   vb_info.addressRange.stride = 32u;
   radv_CmdBindVertexBuffers3KHR(h_cb, 0, 1, &vb_info);
   CHECK(cb->state.dynamic.vk.vi_binding_strides[0] == 32u);
   CHECK(cb->state.vb_desc_vs == NULL);
   CHECK((cb->state.dirty & RADV_CMD_DIRTY(VERTEX_BUFFER)) != 0);
   CHECK((cb->state.dirty & RADV_CMD_DIRTY(VS_PROLOG_STATE)) == 0);
   CHECK(cb->state.dirty_dynamic == 0);

   /* Part A3: Steady-state VB switch with unchanged stride (32 == 32): stays off dirty_dynamic. */
   cb->state.dirty = 0;
   cb->state.dirty_dynamic = 0;
   cb->state.vb_desc_vs = &dummy_vs;
   vb_info.addressRange.address = 0x30000ull;
   vb_info.addressRange.stride = 32u;
   radv_CmdBindVertexBuffers3KHR(h_cb, 0, 1, &vb_info);
   CHECK(cb->state.vb_desc_vs == NULL);
   CHECK((cb->state.dirty & RADV_CMD_DIRTY(VERTEX_BUFFER)) != 0);
   CHECK((cb->state.dirty & RADV_CMD_DIRTY(VS_PROLOG_STATE)) == 0);
   CHECK(cb->state.dirty_dynamic == 0);

   /* Part A4: Identical VB rebind (same addr, size, stride) preserves vb_desc_vs cache and skips dirtying. */
   cb->state.dirty = 0;
   cb->state.dirty_dynamic = 0;
   cb->state.vb_desc_vs = &dummy_vs;
   radv_CmdBindVertexBuffers3KHR(h_cb, 0, 1, &vb_info);
   CHECK(cb->state.vb_desc_vs == &dummy_vs);
   CHECK(cb->state.dirty == 0);
   CHECK(cb->state.dirty_dynamic == 0);

   /* Part A5 (negative control): Misaligned stride change (32 -> 33) MUST dirty VS_PROLOG_STATE,
    * invalidate vb_desc_vs, and set VERTEX_BUFFER. */
   cb->state.dirty = 0;
   cb->state.dirty_dynamic = 0;
   cb->state.vb_desc_vs = &dummy_vs;
   cb->state.dynamic.vertex_input.vbo_misaligned_mask_invalid = 0;
   vb_info.addressRange.stride = 33u;
   radv_CmdBindVertexBuffers3KHR(h_cb, 0, 1, &vb_info);
   CHECK(cb->state.dynamic.vk.vi_binding_strides[0] == 33u);
   CHECK(cb->state.vb_desc_vs == NULL);
   CHECK((cb->state.dirty & RADV_CMD_DIRTY(VERTEX_BUFFER)) != 0);
   CHECK((cb->state.dirty & RADV_CMD_DIRTY(VS_PROLOG_STATE)) != 0);
   CHECK(cb->state.dynamic.vertex_input.vbo_misaligned_mask_invalid != 0);
   CHECK(cb->state.dirty_dynamic == 0);

   /* Part A6: Rebinding same graphics pipeline with static stride 32 restores vi_binding_strides[0] = 32,
    * invalidates vb_desc_vs, and sets VERTEX_BUFFER even on the same-pipeline early return. */
   struct radv_graphics_pipeline *pipe = calloc(1, sizeof(*pipe));
   CHECK(pipe != NULL);
   if (pipe) {
      pipe->base.type = RADV_PIPELINE_GRAPHICS;
      pipe->dynamic_state.mask = RADV_DYNAMIC(VERTEX_INPUT_BINDING_STRIDE);
      pipe->dynamic_state.vk.vi_binding_strides[0] = 32u;
      cb->state.graphics_pipeline = pipe;
      cb->state.dirty = 0;
      cb->state.dirty_dynamic = 0;
      cb->state.vb_desc_vs = &dummy_vs;
      radv_CmdBindPipeline(h_cb, VK_PIPELINE_BIND_POINT_GRAPHICS, radv_pipeline_to_handle(&pipe->base));
      CHECK(cb->state.dynamic.vk.vi_binding_strides[0] == 32u);
      CHECK(cb->state.vb_desc_vs == NULL);
      CHECK((cb->state.dirty & RADV_CMD_DIRTY(VERTEX_BUFFER)) != 0);
      CHECK(cb->state.dirty_dynamic == 0);

      /* Rebinding same pipeline again with stride already 32 is a complete no-op. */
      cb->state.dirty = 0;
      cb->state.dirty_dynamic = 0;
      cb->state.vb_desc_vs = &dummy_vs;
      radv_CmdBindPipeline(h_cb, VK_PIPELINE_BIND_POINT_GRAPHICS, radv_pipeline_to_handle(&pipe->base));
      CHECK(cb->state.vb_desc_vs == &dummy_vs);
      CHECK(cb->state.dirty == 0 && cb->state.dirty_dynamic == 0);

      cb->state.graphics_pipeline = NULL;
      free(pipe);
   }

   /* Part B: Sibling viewport/scissor no-op dirtying (positive & negative controls). */
   const VkViewport vp_a = { 0.0f, 0.0f, 1280.0f, 720.0f, 0.0f, 1.0f };
   const VkRect2D sc_a = { { 0, 0 }, { 1280u, 720u } };
   cb->state.dirty = 0;
   cb->state.dirty_dynamic = 0;
   radv_CmdSetViewportWithCount(h_cb, 1, &vp_a);
   radv_CmdSetScissorWithCount(h_cb, 1, &sc_a);
   CHECK((cb->state.dirty_dynamic & RADV_DYNAMIC(VIEWPORT_WITH_COUNT)) != 0);
   CHECK((cb->state.dirty_dynamic & RADV_DYNAMIC(VIEWPORT)) != 0);
   CHECK((cb->state.dirty_dynamic & RADV_DYNAMIC(SCISSOR_WITH_COUNT)) != 0);
   CHECK((cb->state.dirty_dynamic & RADV_DYNAMIC(SCISSOR)) != 0);
   CHECK((cb->state.dirty & RADV_CMD_DIRTY(GUARDBAND)) != 0);

   /* Re-setting identical viewport and scissor must not dirty anything. */
   cb->state.dirty = 0;
   cb->state.dirty_dynamic = 0;
   radv_CmdSetViewportWithCount(h_cb, 1, &vp_a);
   radv_CmdSetScissorWithCount(h_cb, 1, &sc_a);
   CHECK(cb->state.dirty == 0 && cb->state.dirty_dynamic == 0);

   /* Negative control: changing viewport width or sign of -0.0f or scissor width MUST dirty. */
   const VkViewport vp_neg_zero = { -0.0f, 0.0f, 1280.0f, 720.0f, 0.0f, 1.0f };
   radv_CmdSetViewport(h_cb, 0, 1, &vp_neg_zero);
   CHECK((cb->state.dirty_dynamic & RADV_DYNAMIC(VIEWPORT)) != 0);
   CHECK((cb->state.dirty & RADV_CMD_DIRTY(GUARDBAND)) != 0);

   cb->state.dirty = 0;
   cb->state.dirty_dynamic = 0;
   const VkRect2D sc_b = { { 0, 0 }, { 1920u, 1080u } };
   radv_CmdSetScissorWithCount(h_cb, 1, &sc_b);
   CHECK((cb->state.dirty_dynamic & RADV_DYNAMIC(SCISSOR)) != 0);
   CHECK((cb->state.dirty_dynamic & RADV_DYNAMIC(SCISSOR_WITH_COUNT)) == 0);

   /* Part C: radv_cmd_buffer_linear_suballoc avoids cs_domain() on CPU_UPLOAD and on APUs. */
   uint8_t upload_backing[4096];
   struct radeon_winsys_bo fake_upload_bo;
   memset(&fake_upload_bo, 0, sizeof(fake_upload_bo));
   fake_upload_bo.va = 0x80000000ull;
   fake_upload_bo.size = sizeof(upload_backing);
   fake_upload_bo.initial_domain = RADEON_DOMAIN_VRAM;
   cb->linear_suballocators[RADV_SUBALLOCATOR_CPU_UPLOAD].bo = &fake_upload_bo;
   cb->linear_suballocators[RADV_SUBALLOCATOR_CPU_UPLOAD].cpu_map = upload_backing;
   cb->linear_suballocators[RADV_SUBALLOCATOR_CPU_UPLOAD].size = sizeof(upload_backing);
   cb->linear_suballocators[RADV_SUBALLOCATOR_CPU_UPLOAD].offset = 0;

   uint64_t out_va = 0;
   void *out_ptr = NULL;
   g_suballoc_cs_domain_calls = 0;
   CHECK(radv_cmd_buffer_upload_alloc(cb, 64, 16, &out_va, &out_ptr));
   CHECK(g_suballoc_cs_domain_calls == 0);
   CHECK(radv_cmd_buffer_vram_suballoc(cb, 64, 16, &out_va));
   CHECK(g_suballoc_cs_domain_calls == 0);

   /* Positive control (dGPU): CPU_UPLOAD still skips cs_domain(), while VRAM suballoc queries it. */
   pdev->info.has_dedicated_vram = true;
   g_suballoc_cs_domain_calls = 0;
   CHECK(radv_cmd_buffer_upload_alloc(cb, 64, 16, &out_va, &out_ptr));
   CHECK(g_suballoc_cs_domain_calls == 0);
   CHECK(radv_cmd_buffer_vram_suballoc(cb, 64, 16, &out_va));
   CHECK(g_suballoc_cs_domain_calls == 1);

   /* Clear mock upload buffer pointer before freeing cmd_buffer. */
   cb->linear_suballocators[RADV_SUBALLOCATOR_CPU_UPLOAD].bo = NULL;
   cb->linear_suballocators[RADV_SUBALLOCATOR_CPU_UPLOAD].cpu_map = NULL;
   cb->linear_suballocators[RADV_SUBALLOCATOR_CPU_UPLOAD].size = 0;

   /* Part D: No-op primitive topology, descriptor-buffer offsets, same-pipeline bind, and VB/IB bind. */

   /* D1: Primitive topology no-op vs change vs line-list RASTER_STATE transition. */
   cb->state.dirty = 0;
   cb->state.dirty_dynamic = 0;
   radv_CmdSetPrimitiveTopology(h_cb, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST);
   CHECK((cb->state.dirty_dynamic & RADV_DYNAMIC(PRIMITIVE_TOPOLOGY)) != 0);
   cb->state.dirty = 0;
   cb->state.dirty_dynamic = 0;
   radv_CmdSetPrimitiveTopology(h_cb, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST);
   CHECK(cb->state.dirty == 0 && cb->state.dirty_dynamic == 0);
   radv_CmdSetPrimitiveTopology(h_cb, VK_PRIMITIVE_TOPOLOGY_LINE_LIST);
   CHECK((cb->state.dirty_dynamic & RADV_DYNAMIC(PRIMITIVE_TOPOLOGY)) != 0);
   CHECK((cb->state.dirty & RADV_CMD_DIRTY(RASTER_STATE)) != 0);

   /* H1 regression: identical VB rebind preserves already-set dirty bits (e.g. post-DGC). */
   cb->state.dirty = RADV_CMD_DIRTY(VERTEX_BUFFER);
   radv_CmdBindVertexBuffers3KHR(h_cb, 0, 1, &vb_info);
   CHECK((cb->state.dirty & RADV_CMD_DIRTY(VERTEX_BUFFER)) != 0);

   /* D3: Descriptor buffer offsets no-op skip vs VA change vs set-to-buffer transition. */
   const VkDescriptorBufferBindingInfoEXT db_bind = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_BUFFER_BINDING_INFO_EXT,
      .address = 0x90000000ull,
   };
   radv_CmdBindDescriptorBuffersEXT(h_cb, 1, &db_bind);
   const uint32_t db_idx = 0;
   VkDeviceSize db_off = 0x100ull;
   VkSetDescriptorBufferOffsetsInfoEXT db_info = {
      .sType = VK_STRUCTURE_TYPE_SET_DESCRIPTOR_BUFFER_OFFSETS_INFO_EXT,
      .stageFlags = VK_SHADER_STAGE_ALL_GRAPHICS,
      .firstSet = 0,
      .setCount = 1,
      .pBufferIndices = &db_idx,
      .pOffsets = &db_off,
   };
   struct radv_descriptor_state *gfx_ds = radv_get_descriptors_state(cb, VK_PIPELINE_BIND_POINT_GRAPHICS);
   gfx_ds->valid = 0;
   gfx_ds->dirty = 0;
   radv_CmdSetDescriptorBufferOffsets2EXT(h_cb, &db_info);
   CHECK((gfx_ds->valid & 1u) != 0 && (gfx_ds->dirty & 1u) != 0);
   CHECK(gfx_ds->descriptor_buffers[0] == 0x90000100ull);
   /* Identical repeat offset skips dirtying. */
   gfx_ds->dirty = 0;
   radv_CmdSetDescriptorBufferOffsets2EXT(h_cb, &db_info);
   CHECK(gfx_ds->dirty == 0);
   /* If dirty was already set (e.g. by pipeline change), no-op must preserve it. */
   gfx_ds->dirty = 1u;
   radv_CmdSetDescriptorBufferOffsets2EXT(h_cb, &db_info);
   CHECK(gfx_ds->dirty == 1u);
   /* Switching from a bound descriptor set back to the same buffer VA MUST dirty. */
   gfx_ds->dirty = 0;
   gfx_ds->sets[0] = (struct radv_descriptor_set *)(uintptr_t)0x1000u;
   radv_CmdSetDescriptorBufferOffsets2EXT(h_cb, &db_info);
   CHECK(gfx_ds->sets[0] == NULL && (gfx_ds->dirty & 1u) != 0);
   /* Changing offset MUST dirty. */
   gfx_ds->dirty = 0;
   db_off = 0x200ull;
   radv_CmdSetDescriptorBufferOffsets2EXT(h_cb, &db_info);
   CHECK(gfx_ds->descriptor_buffers[0] == 0x90000200ull && (gfx_ds->dirty & 1u) != 0);

   /* D4: Same-pipeline CmdBindPipeline skips radv_mark_descriptors_dirty; shader-object transition dirties. */
   struct radv_graphics_pipeline *pipe_d = calloc(1, sizeof(*pipe_d));
   CHECK(pipe_d != NULL);
   if (pipe_d) {
      pipe_d->base.type = RADV_PIPELINE_GRAPHICS;
      cb->state.graphics_pipeline = pipe_d;
      cb->state.shader_obj_stages = 0;
      gfx_ds->valid = 1u;
      gfx_ds->dirty = 0;
      radv_CmdBindPipeline(h_cb, VK_PIPELINE_BIND_POINT_GRAPHICS, radv_pipeline_to_handle(&pipe_d->base));
      CHECK(gfx_ds->dirty == 0);

      /* Negative control: if a graphics shader object was bound, rebinding MUST dirty descriptors. */
      cb->state.shader_obj_stages = VK_SHADER_STAGE_VERTEX_BIT;
      gfx_ds->dirty = 0;
      radv_CmdBindPipeline(h_cb, VK_PIPELINE_BIND_POINT_GRAPHICS, radv_pipeline_to_handle(&pipe_d->base));
      CHECK((gfx_ds->dirty & 1u) != 0);
      cb->state.graphics_pipeline = NULL;
      free(pipe_d);
   }

   /* D5: Index buffer bind: first bind always dirties (index_size starts 0), identical repeat skips
    * INDEX_BUFFER while still restoring primitive_restart_index, changed VA/size/type dirties. */
   memset(&cb->state.index_buffer, 0, sizeof(cb->state.index_buffer));
   cb->state.dirty = 0;
   VkBindIndexBuffer3InfoKHR ib_info = {
      .sType = VK_STRUCTURE_TYPE_BIND_INDEX_BUFFER_3_INFO_KHR,
      .addressRange = { .address = 0xA0000000ull, .size = 256u },
      .indexType = VK_INDEX_TYPE_UINT16,
   };
   radv_CmdBindIndexBuffer3KHR(h_cb, &ib_info);
   CHECK((cb->state.dirty & RADV_CMD_DIRTY(INDEX_BUFFER)) != 0);
   CHECK(cb->state.index_buffer.index_size == 2u && cb->state.index_buffer.max_index_count == 128u);
   cb->state.dirty = 0;
   cb->state.primitive_restart_index = 0x1234u;
   radv_CmdBindIndexBuffer3KHR(h_cb, &ib_info);
   CHECK((cb->state.dirty & RADV_CMD_DIRTY(INDEX_BUFFER)) == 0);
   CHECK(cb->state.primitive_restart_index == 0xffffu);
   ib_info.addressRange.address = 0xA0000200ull;
   radv_CmdBindIndexBuffer3KHR(h_cb, &ib_info);
   CHECK((cb->state.dirty & RADV_CMD_DIRTY(INDEX_BUFFER)) != 0);
   cb->state.dirty = 0;
   ib_info.indexType = VK_INDEX_TYPE_UINT32;
   radv_CmdBindIndexBuffer3KHR(h_cb, &ib_info);
   CHECK((cb->state.dirty & RADV_CMD_DIRTY(INDEX_BUFFER)) != 0);
   CHECK(cb->state.index_buffer.index_size == 4u && cb->state.primitive_restart_index == 0xffffffffu);
   /* H1 regression: identical IB rebind preserves an already-set INDEX_BUFFER dirty bit (post-DGC). */
   radv_CmdBindIndexBuffer3KHR(h_cb, &ib_info);
   CHECK((cb->state.dirty & RADV_CMD_DIRTY(INDEX_BUFFER)) != 0);

   vk_common_FreeCommandBuffers(vk_device_to_handle(&dev->vk), vk_command_pool_to_handle(&pool), 1, &h_cb);
   vk_command_pool_finish(&pool);
   vk_object_base_finish(&dev->vk.base);
   vk_object_base_finish(&inst->vk.base);
   free(dev);
   free(pdev);
   free(inst);
}

static ATTRIBUTE_NOINLINE void
poison_stack_bytes(uint8_t fill)
{
   volatile uint8_t scratch[4096];
   for (unsigned i = 0; i < sizeof(scratch); i++)
      scratch[i] = fill;
}

static void
check_exact_bc2s_blob(const struct gang_submit_rec *rec, uint32_t expect_ip, uint32_t expect_flags,
                      unsigned expect_num_ibs, const uint64_t *expect_vas, const uint32_t *expect_bytes)
{
   struct bc250_submit_blob expect;
   memset(&expect, 0, sizeof(expect));
   const uint32_t expect_size = (uint32_t)(40u + expect_num_ibs * sizeof(struct bc250_ib_blob));
   expect.magic = BC250_SUBMIT_MAGIC;
   expect.version = 1;
   expect.size = expect_size;
   expect.flags = expect_flags;
   expect.ip_type = expect_ip;
   expect.num_ibs = expect_num_ibs;
   for (unsigned i = 0; i < expect_num_ibs; i++) {
      expect.ib[i].va_start = expect_vas[i];
      expect.ib[i].ib_bytes = expect_bytes[i];
      expect.ib[i].ip_type = expect_ip;
   }
   CHECK(rec->raw_blob_size == expect_size);
   if (rec->raw_blob_size == expect_size)
      CHECK(memcmp(rec->raw_blob, &expect, expect_size) == 0);
}

static uint32_t g_fake_cs_map_words[64];

static void *
fake_gather_or_cs_buffer_map(struct radeon_winsys *rws, struct radeon_winsys_bo *bo, bool is_internal, void *unused)
{
   void *p = fake_gather_buffer_map(rws, bo, is_internal, unused);
   return p ? p : (void *)g_fake_cs_map_words;
}

/* Test 11: Coarse GetTickCount64() pre-gate on bo_cache trim and periodic summary, plus
 * single-pass IB collection, zero-memset bc250_prepare_submit, single-batch fast path,
 * legacy single-IB1/split-gather paths, and trimmed BC2S blob byte-for-byte exactness
 * under stack poisoning. */
static void
test_wddm2_submit_and_bo_cache_fastpath(void)
{
#if defined(_WIN32) && (defined(_WIN64) || defined(USE_GCC_ATOMIC_BUILTINS))
   /* Part A: GetTickCount64() coarse pre-gate on radv_wddm2_bo_cache_maybe_trim(). */
   {
      struct radv_wddm2_winsys ws;
      struct align_mock_host mock;
      init_align_ws(&ws, &mock, GFX11);
      const enum radeon_bo_flag cs_flags =
         RADEON_FLAG_INTERNAL | RADEON_FLAG_NO_INTERPROCESS_SHARING | RADEON_FLAG_CPU_ACCESS | RADEON_FLAG_GTT_WC |
         RADEON_FLAG_GL2_BYPASS | RADEON_FLAG_READ_ONLY;

      struct radeon_winsys_bo *bo1 = NULL;
      CHECK(ws.base.buffer_create(&ws.base, 65536, 4096, RADEON_DOMAIN_GTT, cs_flags, RADV_BO_PRIORITY_CS, 0, NULL,
                                  &bo1) == VK_SUCCESS &&
            bo1 != NULL);
      ws.base.buffer_destroy(&ws.base, bo1);
      CHECK(p_atomic_read(&ws.bo_cache.count) == 1);
      const uint64_t armed_next = p_atomic_read(&ws.bo_cache.trim_next_ns);
      CHECK(armed_next != 0);
      CHECK(p_atomic_read(&ws.bo_cache.trim_gate_for_next_ns) == armed_next);
      CHECK(p_atomic_read(&ws.bo_cache.trim_gate_tick_ms) > 0);

      /* A1: Armed future coarse gate skips QPC even when trim_next_ns is already expired (== 1). */
      ws.bo_cache.max_age_ns = 1;
      Sleep(2);
      const uint64_t future_tick = (uint64_t)GetTickCount64() + 60000ull;
      p_atomic_set(&ws.bo_cache.trim_next_ns, 1ull);
      p_atomic_set(&ws.bo_cache.trim_gate_for_next_ns, 1ull);
      p_atomic_set(&ws.bo_cache.trim_gate_tick_ms, future_tick);
      radv_wddm2_deferred_drain(&ws);
      CHECK(p_atomic_read(&ws.bo_cache.count) == 1);
      CHECK(p_atomic_read(&ws.bo_cache.trim_next_ns) == 1ull);

      /* A2: Test mutation trim_next_ns = 0 immediately bypasses the armed future coarse gate. */
      const uint64_t tick_before_a2 = (uint64_t)GetTickCount64();
      p_atomic_set(&ws.bo_cache.trim_next_ns, 0ull);
      radv_wddm2_deferred_drain(&ws);
      CHECK(p_atomic_read(&ws.bo_cache.count) == 0);
      CHECK(ws.bo_cache.purges == 1);
      const uint64_t next_after_a2 = p_atomic_read(&ws.bo_cache.trim_next_ns);
      CHECK(next_after_a2 > 1ull);
      CHECK(p_atomic_read(&ws.bo_cache.trim_gate_for_next_ns) == next_after_a2);
      CHECK(p_atomic_read(&ws.bo_cache.trim_gate_tick_ms) >= tick_before_a2);

      /* A3: Test mutation trim_next_ns = 1 (mismatching trim_gate_for_next_ns) bypasses immediately. */
      struct radeon_winsys_bo *bo2 = NULL;
      CHECK(ws.base.buffer_create(&ws.base, 65536, 4096, RADEON_DOMAIN_GTT, cs_flags, RADV_BO_PRIORITY_CS, 0, NULL,
                                  &bo2) == VK_SUCCESS &&
            bo2 != NULL);
      ws.base.buffer_destroy(&ws.base, bo2);
      CHECK(p_atomic_read(&ws.bo_cache.count) == 1);
      Sleep(2);
      p_atomic_set(&ws.bo_cache.trim_next_ns, 1ull);
      radv_wddm2_deferred_drain(&ws);
      CHECK(p_atomic_read(&ws.bo_cache.count) == 0);
      CHECK(ws.bo_cache.purges == 2);
      CHECK(p_atomic_read(&ws.bo_cache.trim_gate_for_next_ns) == p_atomic_read(&ws.bo_cache.trim_next_ns));

      /* A4: Expired trim_gate_tick_ms bypasses coarse gate and runs QPC trim. */
      struct radeon_winsys_bo *bo3 = NULL;
      CHECK(ws.base.buffer_create(&ws.base, 65536, 4096, RADEON_DOMAIN_GTT, cs_flags, RADV_BO_PRIORITY_CS, 0, NULL,
                                  &bo3) == VK_SUCCESS &&
            bo3 != NULL);
      ws.base.buffer_destroy(&ws.base, bo3);
      CHECK(p_atomic_read(&ws.bo_cache.count) == 1);
      Sleep(2);
      p_atomic_set(&ws.bo_cache.trim_next_ns, 1ull);
      p_atomic_set(&ws.bo_cache.trim_gate_for_next_ns, 1ull);
      p_atomic_set(&ws.bo_cache.trim_gate_tick_ms, (uint64_t)GetTickCount64());
      radv_wddm2_deferred_drain(&ws);
      CHECK(p_atomic_read(&ws.bo_cache.count) == 0);
      CHECK(ws.bo_cache.purges == 3);
      CHECK(p_atomic_read(&ws.bo_cache.trim_gate_for_next_ns) == p_atomic_read(&ws.bo_cache.trim_next_ns));

      /* A5: Short interval <= 20 ms margin never underflows and leaves coarse gate disarmed. */
      ws.bo_cache.trim_interval_ns = 10000000ull;
      p_atomic_set(&ws.bo_cache.trim_next_ns, 0ull);
      struct radeon_winsys_bo *bo4 = NULL;
      CHECK(ws.base.buffer_create(&ws.base, 65536, 4096, RADEON_DOMAIN_GTT, cs_flags, RADV_BO_PRIORITY_CS, 0, NULL,
                                  &bo4) == VK_SUCCESS &&
            bo4 != NULL);
      ws.base.buffer_destroy(&ws.base, bo4);
      CHECK(p_atomic_read(&ws.bo_cache.trim_gate_tick_ms) == 0);
      CHECK(p_atomic_read(&ws.bo_cache.trim_gate_for_next_ns) == 0);
      Sleep(2);
      p_atomic_set(&ws.bo_cache.trim_next_ns, 0ull);
      radv_wddm2_deferred_drain(&ws);
      CHECK(p_atomic_read(&ws.bo_cache.count) == 0);
      CHECK(p_atomic_read(&ws.bo_cache.trim_gate_tick_ms) == 0);
      CHECK(p_atomic_read(&ws.bo_cache.trim_gate_for_next_ns) == 0);

      /* A6: Budgeted trim hit_limit rewinds trim_next_ns and disarms the coarse gate so the
       * next submit immediately drains remaining expired entries, then re-arms the gate. */
      ws.bo_cache.trim_interval_ns = RADV_WDDM2_BO_CACHE_TRIM_INTERVAL_NS;
      p_atomic_set(&ws.bo_cache.trim_next_ns, 0ull);
      struct radeon_winsys_bo *hit_bos[6] = {0};
      for (unsigned i = 0; i < ARRAY_SIZE(hit_bos); i++) {
         CHECK(ws.base.buffer_create(&ws.base, 65536, 4096, RADEON_DOMAIN_GTT, cs_flags, RADV_BO_PRIORITY_CS, 0, NULL,
                                     &hit_bos[i]) == VK_SUCCESS &&
               hit_bos[i] != NULL);
      }
      for (unsigned i = 0; i < ARRAY_SIZE(hit_bos); i++)
         ws.base.buffer_destroy(&ws.base, hit_bos[i]);
      CHECK(p_atomic_read(&ws.bo_cache.count) == 6);
      CHECK(p_atomic_read(&ws.bo_cache.trim_gate_for_next_ns) == p_atomic_read(&ws.bo_cache.trim_next_ns));
      CHECK(p_atomic_read(&ws.bo_cache.trim_gate_tick_ms) > 0);
      Sleep(2);
      p_atomic_set(&ws.bo_cache.trim_next_ns, 1ull);
      radv_wddm2_deferred_drain_budgeted(&ws, 4u, 4u);
      CHECK(p_atomic_read(&ws.bo_cache.count) == 2);
      CHECK(p_atomic_read(&ws.bo_cache.trim_gate_for_next_ns) == 0);
      CHECK(p_atomic_read(&ws.bo_cache.trim_gate_tick_ms) == 0);
      /* Second budgeted drain proceeds immediately without mutating trim_next_ns, and re-arms gate. */
      radv_wddm2_deferred_drain_budgeted(&ws, 4u, 4u);
      CHECK(p_atomic_read(&ws.bo_cache.count) == 0);
      CHECK(p_atomic_read(&ws.bo_cache.trim_gate_for_next_ns) == p_atomic_read(&ws.bo_cache.trim_next_ns));
      CHECK(p_atomic_read(&ws.bo_cache.trim_gate_tick_ms) > 0);

      finish_align_ws(&ws);
   }

   /* Part B: GetTickCount64() coarse pre-gate on radv_wddm2_summary_tick(). */
   {
      struct radv_wddm2_winsys ws;
      struct align_mock_host mock;
      init_align_ws(&ws, &mock, GFX11);
      ws.summary.interval_ns = 30000000000ull;
      ws.summary.start_ns = os_time_get_nano();
      p_atomic_set(&ws.submit_stats.submits, 1ull);

      /* B1: Armed future coarse gate skips QPC even when summary.next_ns is already expired (== 1). */
      const uint64_t future_tick = (uint64_t)GetTickCount64() + 60000ull;
      p_atomic_set(&ws.summary.next_ns, 1ull);
      p_atomic_set(&ws.summary.gate_for_next_ns, 1ull);
      p_atomic_set(&ws.summary.gate_tick_ms, future_tick);
      radv_wddm2_summary_tick(&ws);
      CHECK(ws.summary.lines == 0);
      CHECK(p_atomic_read(&ws.summary.next_ns) == 1ull);

      /* B2: Mutating summary.next_ns to a value != gate_for_next_ns bypasses immediately. */
      const uint64_t tick_before_b2 = (uint64_t)GetTickCount64();
      p_atomic_set(&ws.summary.next_ns, 2ull);
      radv_wddm2_summary_tick(&ws);
      CHECK(ws.summary.lines == 1);
      const uint64_t next_after_b2 = p_atomic_read(&ws.summary.next_ns);
      CHECK(next_after_b2 > 2ull);
      CHECK(p_atomic_read(&ws.summary.gate_for_next_ns) == next_after_b2);
      CHECK(p_atomic_read(&ws.summary.gate_tick_ms) > tick_before_b2);

      /* B3: Exact summary_due_now pattern (summary.next_ns = 1) bypasses the re-armed gate. */
      p_atomic_set(&ws.submit_stats.submits, 2ull);
      p_atomic_set(&ws.summary.next_ns, 1ull);
      radv_wddm2_summary_tick(&ws);
      CHECK(ws.summary.lines == 2);
      CHECK(p_atomic_read(&ws.summary.gate_for_next_ns) == p_atomic_read(&ws.summary.next_ns));

      /* B4: Expired summary.gate_tick_ms triggers QPC and re-arms gate. */
      p_atomic_set(&ws.submit_stats.submits, 3ull);
      p_atomic_set(&ws.summary.next_ns, 1ull);
      p_atomic_set(&ws.summary.gate_for_next_ns, 1ull);
      p_atomic_set(&ws.summary.gate_tick_ms, (uint64_t)GetTickCount64());
      radv_wddm2_summary_tick(&ws);
      CHECK(ws.summary.lines == 3);
      CHECK(p_atomic_read(&ws.summary.gate_for_next_ns) == p_atomic_read(&ws.summary.next_ns));

      finish_align_ws(&ws);
   }
#endif

   /* Part C: bc250_prepare_submit + bc250_commit_submit + bc250_submit_ibs byte-for-byte BC2S
    * verification for 1 IB, max single-batch (16 IBs), empty-IB overflow to queue->bc250_ibs
    * staying single-batch, and multi-batch overflow (>16 IBs) under 0xA5 stack poisoning. */
   for (unsigned gpu_prog = 0; gpu_prog < 2; gpu_prog++) {
      struct radv_wddm2_winsys ws;
      struct gang_mock_host mock;
      memset(&ws, 0, sizeof(ws));
      memset(&mock, 0, sizeof(mock));
      g_fake_gather_bo_count = 0;

      mock.provide_gpu_va = gpu_prog != 0;
      mock.auto_advance_signals = true;
      ws.bc250 = true;
      ws.bc250_multi_ib_submit = true;
      ws.gpu_info.gfx_level = GFX11;
      ws.gpu_info.family = CHIP_PHOENIX;
      ws.gpu_info.ip[AMD_IP_GFX].num_queues = 1;
      ws.gpu_info.ip[AMD_IP_GFX].ib_pad_dw_mask = 0x7u;
      ws.gpu_info.ip[AMD_IP_COMPUTE].num_queues = 1;
      ws.gpu_info.ip[AMD_IP_COMPUTE].ib_pad_dw_mask = 0x7u;
      ws.host.dispatch = gang_mock_dispatch;
      ws.host.userdata = &mock;
      radv_wddm2_bo_init_functions(&ws);
      radv_wddm2_cs_init_functions(&ws);
      if (gpu_prog) {
         ws.base.buffer_create = fake_gather_buffer_create;
         ws.base.buffer_map = fake_gather_buffer_map;
         ws.base.buffer_destroy = fake_gather_buffer_destroy;
      }

      struct radeon_winsys_ctx *rwctx = NULL;
      int fake_cookie = 77;
      CHECK(ws.base.ctx_create_bindable(&ws.base, RADEON_CTX_PRIORITY_MEDIUM, &rwctx) == VK_SUCCESS);
      CHECK(ws.base.ctx_bind(rwctx, AMD_IP_GFX, &fake_cookie) == VK_SUCCESS);
      struct radv_wddm2_ctx *wctx = (struct radv_wddm2_ctx *)rwctx;
      struct radv_wddm2_queue *gfx_q = &wctx->per_ip[AMD_IP_GFX].queue;
      CHECK((gfx_q->bc250_progress_va != 0) == (gpu_prog != 0));

      /* C1: 1 IB without preamble (flags == 0) and with preamble (flags == BC250_S_NO_MEM_SYNC). */
      {
         struct radv_wddm2_cs cs0, pre0;
         struct radv_wddm2_bo bo0, pbo0;
         struct radv_winsys_ib ib0, pib0;
         init_fake_cs(&cs0, &bo0, &ib0, AMD_IP_GFX, 0x110000ull, 12u);
         init_fake_cs(&pre0, &pbo0, &pib0, AMD_IP_GFX, 0x100000ull, 8u);
         struct ac_cmdbuf *main_arr[1] = {&cs0.base.base};
         struct radv_winsys_submit_info s1 = {
            .ip_type = AMD_IP_GFX,
            .cs_count = 1,
            .cs_array = main_arr,
         };
         const unsigned before = mock.submit_count;
         poison_stack_bytes(0xA5);
         CHECK(ws.base.cs_submit(rwctx, &s1, 0, NULL, 0, NULL) == VK_SUCCESS);
         CHECK(mock.submit_count == before + 1);
         CHECK(ws.submit_stats.splits == 0);
         if (mock.submit_count == before + 1) {
            uint64_t vas[2] = {0x110000ull, gpu_prog ? mock.submits[before].ib_va[1] : 0ull};
            uint32_t bytes[2] = {12u * 4u, 32u};
            check_exact_bc2s_blob(&mock.submits[before], BC250_IP_GFX, 0u, gpu_prog ? 2u : 1u, vas, bytes);
         }

         struct ac_cmdbuf *pre_arr[1] = {&pre0.base.base};
         s1.initial_preamble_count = 1;
         s1.initial_preamble_cs = pre_arr;
         const unsigned before_pre = mock.submit_count;
         poison_stack_bytes(0xA5);
         CHECK(ws.base.cs_submit(rwctx, &s1, 0, NULL, 0, NULL) == VK_SUCCESS);
         CHECK(mock.submit_count == before_pre + 1);
         CHECK(ws.submit_stats.splits == 0);
         if (mock.submit_count == before_pre + 1) {
            uint64_t vas[3] = {0x100000ull, 0x110000ull, gpu_prog ? mock.submits[before_pre].ib_va[2] : 0ull};
            uint32_t bytes[3] = {8u * 4u, 12u * 4u, 32u};
            check_exact_bc2s_blob(&mock.submits[before_pre], BC250_IP_GFX, BC250_S_NO_MEM_SYNC,
                                  gpu_prog ? 3u : 2u, vas, bytes);
         }
         if (gpu_prog)
            mock.sync_vals[gfx_q->bc250_progress.handle] = gfx_q->bc250_progress.wait_value;
      }

      /* C2a: Exact max single-batch boundary (16 IBs with kernel progress; 15 + 1 progress tail with GPU progress). */
      {
         const unsigned user_ibs = gpu_prog ? 15u : 16u;
         struct radv_wddm2_cs css[16];
         struct radv_wddm2_bo bos[16];
         struct radv_winsys_ib ibs[16];
         struct ac_cmdbuf *arr[16];
         uint64_t vas[16];
         uint32_t bytes[16];
         for (unsigned i = 0; i < user_ibs; i++) {
            const uint64_t va = 0x200000ull + (uint64_t)i * 0x1000ull;
            const uint32_t cdw = 8u + i;
            init_fake_cs(&css[i], &bos[i], &ibs[i], AMD_IP_GFX, va, cdw);
            arr[i] = &css[i].base.base;
            vas[i] = va;
            bytes[i] = cdw * 4u;
         }
         struct radv_winsys_submit_info s_max = {
            .ip_type = AMD_IP_GFX,
            .cs_count = user_ibs,
            .cs_array = arr,
         };
         const unsigned before = mock.submit_count;
         poison_stack_bytes(0xA5);
         CHECK(ws.base.cs_submit(rwctx, &s_max, 0, NULL, 0, NULL) == VK_SUCCESS);
         CHECK(mock.submit_count == before + 1);
         CHECK(ws.submit_stats.splits == 0);
         if (mock.submit_count == before + 1) {
            if (gpu_prog) {
               vas[15] = mock.submits[before].ib_va[15];
               bytes[15] = 32u;
            }
            check_exact_bc2s_blob(&mock.submits[before], BC250_IP_GFX, 0u, 16u, vas, bytes);
         }
         if (gpu_prog)
            mock.sync_vals[gfx_q->bc250_progress.handle] = gfx_q->bc250_progress.wait_value;
      }

      /* C2b: 18 total IBs with 4 empty (cdw == 0) overflows local_ibs[16] into queue->bc250_ibs
       * while still fitting in a single BC2S batch (14 non-empty + optional progress <= 16). */
      {
         struct radv_wddm2_cs css[18];
         struct radv_wddm2_bo bos[18];
         struct radv_winsys_ib ibs[18];
         struct ac_cmdbuf *arr[18];
         uint64_t vas[16];
         uint32_t bytes[16];
         unsigned ne = 0;
         for (unsigned i = 0; i < 18; i++) {
            const bool empty = (i == 2 || i == 7 || i == 11 || i == 16);
            const uint64_t va = 0x300000ull + (uint64_t)i * 0x1000ull;
            const uint32_t cdw = empty ? 0u : (16u + i);
            init_fake_cs(&css[i], &bos[i], &ibs[i], AMD_IP_GFX, va, cdw);
            arr[i] = &css[i].base.base;
            if (!empty) {
               vas[ne] = va;
               bytes[ne] = cdw * 4u;
               ne++;
            }
         }
         CHECK(ne == 14u);
         struct radv_winsys_submit_info s_sparse = {
            .ip_type = AMD_IP_GFX,
            .cs_count = 18,
            .cs_array = arr,
         };
         const unsigned before = mock.submit_count;
         poison_stack_bytes(0xA5);
         CHECK(ws.base.cs_submit(rwctx, &s_sparse, 0, NULL, 0, NULL) == VK_SUCCESS);
         CHECK(mock.submit_count == before + 1);
         CHECK(ws.submit_stats.splits == 0);
         CHECK(gfx_q->bc250_ib_capacity >= 18u);
         if (mock.submit_count == before + 1) {
            if (gpu_prog) {
               vas[14] = mock.submits[before].ib_va[14];
               bytes[14] = 32u;
            }
            check_exact_bc2s_blob(&mock.submits[before], BC250_IP_GFX, 0u, gpu_prog ? 15u : 14u, vas, bytes);
         }
         if (gpu_prog)
            mock.sync_vals[gfx_q->bc250_progress.handle] = gfx_q->bc250_progress.wait_value;
      }

      /* C3: Overflow multi-batch (>16 IBs) with initial_preamble_cs, continue_preamble_cs,
       * postamble_cs, and a 2-chunk CS straddling the 16-IB batch boundary. */
      {
         struct radv_wddm2_cs pre, cont, post, css[14];
         struct radv_wddm2_bo pre_bo, cont_bo, post_bo, bos[14], multi_bo[2];
         struct radv_winsys_ib pre_ib, cont_ib, post_ib, ibs[14], multi_ib[2];
         struct radv_wddm2_cs multi_cs;
         init_fake_cs(&pre, &pre_bo, &pre_ib, AMD_IP_GFX, 0x400000ull, 8u);
         init_fake_cs(&cont, &cont_bo, &cont_ib, AMD_IP_GFX, 0x410000ull, 12u);
         init_fake_cs(&post, &post_bo, &post_ib, AMD_IP_GFX, 0x420000ull, 16u);
         struct ac_cmdbuf *main_arr[15];
         for (unsigned i = 0; i < 14; i++) {
            init_fake_cs(&css[i], &bos[i], &ibs[i], AMD_IP_GFX, 0x500000ull + (uint64_t)i * 0x1000ull, 8u + i);
            main_arr[i] = &css[i].base.base;
         }
         /* CS #14 has 2 unchained chunks: batch 0 already has 1 (pre) + 14 = 15 entries, so CS #14
          * (2 chunks) must stay whole and move to batch 1 behind continue_preamble_cs. */
         memset(&multi_cs, 0, sizeof(multi_cs));
         memset(multi_bo, 0, sizeof(multi_bo));
         memset(multi_ib, 0, sizeof(multi_ib));
         for (unsigned k = 0; k < 2; k++) {
            multi_bo[k].base.va = 0x600000ull + (uint64_t)k * 0x1000ull;
            multi_bo[k].base.size = 4096u;
            multi_ib[k].bo = &multi_bo[k].base;
            multi_ib[k].va = multi_bo[k].base.va;
            multi_ib[k].cdw = 24u + k * 4u;
         }
         multi_cs.base.hw_ip = AMD_IP_GFX;
         multi_cs.base.num_ib_buffers = 2;
         multi_cs.base.ib_buffers = multi_ib;
         main_arr[14] = &multi_cs.base.base;

         struct ac_cmdbuf *pre_arr[1] = {&pre.base.base};
         struct ac_cmdbuf *cont_arr[1] = {&cont.base.base};
         struct ac_cmdbuf *post_arr[1] = {&post.base.base};
         struct radv_winsys_submit_info s_multi = {
            .ip_type = AMD_IP_GFX,
            .initial_preamble_count = 1,
            .initial_preamble_cs = pre_arr,
            .continue_preamble_count = 1,
            .continue_preamble_cs = cont_arr,
            .cs_count = 15,
            .cs_array = main_arr,
            .postamble_count = 1,
            .postamble_cs = post_arr,
         };
         const unsigned before = mock.submit_count;
         const uint64_t splits_before = ws.submit_stats.splits;
         const uint64_t parts_before = ws.submit_stats.split_parts;
         poison_stack_bytes(0xA5);
         CHECK(ws.base.cs_submit(rwctx, &s_multi, 0, NULL, 0, NULL) == VK_SUCCESS);
         CHECK(mock.submit_count == before + 2);
         CHECK(ws.submit_stats.splits == splits_before + 1);
         CHECK(ws.submit_stats.split_parts == parts_before + 2);
         if (mock.submit_count == before + 2) {
            /* Batch 0: initial_preamble + 14 single-chunk CSs (15 IBs). */
            uint64_t b0_vas[15];
            uint32_t b0_bytes[15];
            b0_vas[0] = 0x400000ull;
            b0_bytes[0] = 8u * 4u;
            for (unsigned i = 0; i < 14; i++) {
               b0_vas[1 + i] = 0x500000ull + (uint64_t)i * 0x1000ull;
               b0_bytes[1 + i] = (8u + i) * 4u;
            }
            check_exact_bc2s_blob(&mock.submits[before], BC250_IP_GFX, BC250_S_NO_MEM_SYNC, 15u, b0_vas, b0_bytes);

            /* Batch 1: continue_preamble + 2-chunk CS #14 + postamble (+ optional GPU progress tail). */
            uint64_t b1_vas[5] = {
               0x410000ull,
               0x600000ull,
               0x601000ull,
               0x420000ull,
               gpu_prog ? mock.submits[before + 1].ib_va[4] : 0ull,
            };
            uint32_t b1_bytes[5] = {12u * 4u, 24u * 4u, 28u * 4u, 16u * 4u, 32u};
            check_exact_bc2s_blob(&mock.submits[before + 1], BC250_IP_GFX, BC250_S_NO_MEM_SYNC,
                                  gpu_prog ? 5u : 4u, b1_vas, b1_bytes);
         }
         if (gpu_prog)
            mock.sync_vals[gfx_q->bc250_progress.handle] = gfx_q->bc250_progress.wait_value;
      }

      CHECK(ws.base.ctx_unbind(rwctx) == VK_SUCCESS);
      ws.base.ctx_destroy(rwctx);
      radv_wddm2_deferred_finish(&ws);
      radv_wddm2_bo_pool_finish(&ws);
      simple_mtx_destroy(&ws.bo_cache.lock);
      simple_mtx_destroy(&ws.deferred.lock);
      simple_mtx_destroy(&ws.summary.lock);
   }

   /* C4: Legacy BC250_SUBMIT_SINGLE_IB1 (direct + gathered IB2) and BC250_SUBMIT_SPLIT_GATHER
    * (chains_out split) under 0xA5 stack poisoning -> zero uninitialized fields or BC2S padding. */
   {
      struct radv_wddm2_winsys ws;
      struct gang_mock_host mock;
      memset(&ws, 0, sizeof(ws));
      memset(&mock, 0, sizeof(mock));
      memset(g_fake_cs_map_words, 0, sizeof(g_fake_cs_map_words));
      g_fake_gather_bo_count = 0;

      mock.provide_gpu_va = false;
      mock.auto_advance_signals = true;
      ws.bc250 = true;
      ws.bc250_multi_ib_submit = false;
      ws.gpu_info.gfx_level = GFX11;
      ws.gpu_info.family = CHIP_PHOENIX;
      ws.gpu_info.ip[AMD_IP_GFX].num_queues = 1;
      ws.gpu_info.ip[AMD_IP_GFX].ib_pad_dw_mask = 0x7u;
      ws.gpu_info.ip[AMD_IP_COMPUTE].num_queues = 1;
      ws.gpu_info.ip[AMD_IP_COMPUTE].ib_pad_dw_mask = 0x7u;
      ws.host.dispatch = gang_mock_dispatch;
      ws.host.userdata = &mock;
      radv_wddm2_bo_init_functions(&ws);
      radv_wddm2_cs_init_functions(&ws);
      ws.base.buffer_create = fake_gather_buffer_create;
      ws.base.buffer_map = fake_gather_or_cs_buffer_map;
      ws.base.buffer_destroy = fake_gather_buffer_destroy;

      struct radeon_winsys_ctx *rwctx = NULL;
      int fake_cookie = 88;
      CHECK(ws.base.ctx_create_bindable(&ws.base, RADEON_CTX_PRIORITY_MEDIUM, &rwctx) == VK_SUCCESS);
      CHECK(ws.base.ctx_bind(rwctx, AMD_IP_GFX, &fake_cookie) == VK_SUCCESS);

      /* C4a: BC250_SUBMIT_SINGLE_IB1 direct (n == 1, !gpu_progress). */
      {
         struct radv_wddm2_cs cs0;
         struct radv_wddm2_bo bo0;
         struct radv_winsys_ib ib0;
         init_fake_cs(&cs0, &bo0, &ib0, AMD_IP_GFX, 0x700000ull, 12u);
         struct ac_cmdbuf *main_arr[1] = {&cs0.base.base};
         struct radv_winsys_submit_info s_dir = {
            .ip_type = AMD_IP_GFX,
            .cs_count = 1,
            .cs_array = main_arr,
         };
         const unsigned before = mock.submit_count;
         poison_stack_bytes(0xA5);
         CHECK(ws.base.cs_submit(rwctx, &s_dir, 0, NULL, 0, NULL) == VK_SUCCESS);
         CHECK(mock.submit_count == before + 1);
         if (mock.submit_count == before + 1) {
            const uint64_t va = 0x700000ull;
            const uint32_t bytes = 12u * 4u;
            check_exact_bc2s_blob(&mock.submits[before], BC250_IP_GFX, 0u, 1u, &va, &bytes);
         }
      }

      /* C4b: BC250_SUBMIT_SINGLE_IB1 gathered IB2 calls (n == 3 with initial preamble). */
      {
         struct radv_wddm2_cs pre, cs0, cs1;
         struct radv_wddm2_bo pbo, bo0, bo1;
         struct radv_winsys_ib pib, ib0, ib1;
         init_fake_cs(&pre, &pbo, &pib, AMD_IP_GFX, 0x710000ull, 8u);
         init_fake_cs(&cs0, &bo0, &ib0, AMD_IP_GFX, 0x720000ull, 8u);
         init_fake_cs(&cs1, &bo1, &ib1, AMD_IP_GFX, 0x730000ull, 8u);
         struct ac_cmdbuf *pre_arr[1] = {&pre.base.base};
         struct ac_cmdbuf *main_arr[2] = {&cs0.base.base, &cs1.base.base};
         struct radv_winsys_submit_info s_gath = {
            .ip_type = AMD_IP_GFX,
            .initial_preamble_count = 1,
            .initial_preamble_cs = pre_arr,
            .cs_count = 2,
            .cs_array = main_arr,
         };
         const unsigned before = mock.submit_count;
         poison_stack_bytes(0xA5);
         CHECK(ws.base.cs_submit(rwctx, &s_gath, 0, NULL, 0, NULL) == VK_SUCCESS);
         CHECK(mock.submit_count == before + 1);
         if (mock.submit_count == before + 1) {
            const uint64_t va = g_fake_gather_bos[0].base.va;
            const uint32_t bytes = 16u * 4u; /* 3 x 4-dw IB2 calls padded to 8-dw boundary */
            check_exact_bc2s_blob(&mock.submits[before], BC250_IP_GFX, BC250_S_NO_MEM_SYNC, 1u, &va, &bytes);
         }
      }

      /* C4c: BC250_SUBMIT_SPLIT_GATHER triggered by chains_out on CS 0 with continue_preamble_cs. */
      {
         struct radv_wddm2_cs cont, cs0, cs1;
         struct radv_wddm2_bo cbo, bo0, bo1;
         struct radv_winsys_ib cib, ib0, ib1;
         init_fake_cs(&cont, &cbo, &cib, AMD_IP_GFX, 0x740000ull, 8u);
         init_fake_cs(&cs0, &bo0, &ib0, AMD_IP_GFX, 0x750000ull, 8u);
         init_fake_cs(&cs1, &bo1, &ib1, AMD_IP_GFX, 0x760000ull, 12u);
         ib0.chains_out = true;
         struct ac_cmdbuf *cont_arr[1] = {&cont.base.base};
         struct ac_cmdbuf *main_arr[2] = {&cs0.base.base, &cs1.base.base};
         struct radv_winsys_submit_info s_split = {
            .ip_type = AMD_IP_GFX,
            .continue_preamble_count = 1,
            .continue_preamble_cs = cont_arr,
            .cs_count = 2,
            .cs_array = main_arr,
         };
         const unsigned before = mock.submit_count;
         const uint64_t splits_before = ws.submit_stats.splits;
         const uint64_t parts_before = ws.submit_stats.split_parts;
         poison_stack_bytes(0xA5);
         CHECK(ws.base.cs_submit(rwctx, &s_split, 0, NULL, 0, NULL) == VK_SUCCESS);
         CHECK(mock.submit_count == before + 2);
         CHECK(ws.submit_stats.splits == splits_before + 1);
         CHECK(ws.submit_stats.split_parts == parts_before + 2);
         if (mock.submit_count == before + 2) {
            const uint64_t p0_va = g_fake_gather_bos[1].base.va;
            const uint64_t p1_va = g_fake_gather_bos[2].base.va;
            const uint32_t p0_bytes = 8u * 4u;  /* copied 8-dw chains_out CS 0 */
            const uint32_t p1_bytes = 8u * 4u;  /* 4-dw cont IB2 call + 4-dw CS 1 IB2 call */
            check_exact_bc2s_blob(&mock.submits[before], BC250_IP_GFX, 0u, 1u, &p0_va, &p0_bytes);
            check_exact_bc2s_blob(&mock.submits[before + 1], BC250_IP_GFX, 0u, 1u, &p1_va, &p1_bytes);
         }
      }

      CHECK(ws.base.ctx_unbind(rwctx) == VK_SUCCESS);
      ws.base.ctx_destroy(rwctx);
      radv_wddm2_deferred_finish(&ws);
      radv_wddm2_bo_pool_finish(&ws);
      simple_mtx_destroy(&ws.bo_cache.lock);
      simple_mtx_destroy(&ws.deferred.lock);
      simple_mtx_destroy(&ws.summary.lock);
   }
}

/* Exercise both the DCC eligibility decision and the AddrLib layout for Phoenix. */
static void
test_phoenix_dcc(struct radeon_winsys *rws)
{
   struct radv_instance *inst = calloc(1, sizeof(*inst));
   struct radv_physical_device *pdev = calloc(1, sizeof(*pdev));
   struct radv_device *dev = calloc(1, sizeof(*dev));
   CHECK(inst && pdev && dev);
   if (!inst || !pdev || !dev)
      goto free_objects;

   const VkAllocationCallbacks alloc = {
      .pfnAllocation = gang_reuse_alloc,
      .pfnReallocation = gang_reuse_realloc,
      .pfnFree = gang_reuse_free,
   };
   vk_object_base_instance_init(&inst->vk, &inst->vk.base, VK_OBJECT_TYPE_INSTANCE);
   inst->vk.alloc = alloc;
   list_inithead(&inst->vk.debug_utils.instance_callbacks);
   list_inithead(&inst->vk.debug_utils.callbacks);
   list_inithead(&inst->vk.debug_report.callbacks);
   vk_object_base_instance_init(&inst->vk, &pdev->vk.base, VK_OBJECT_TYPE_PHYSICAL_DEVICE);
   pdev->vk.instance = &inst->vk;
   pdev->info = *rws->query_info(rws);
   pdev->ws = rws;
   pdev->use_hiz = true;
   pdev->dcc_msaa_allowed = true;
   pdev->vk_queue_to_radv[0] = RADV_QUEUE_GENERAL;
   pdev->vk_queue_to_radv[1] = RADV_QUEUE_COMPUTE;
   pdev->addrlib = ac_addrlib_create(&pdev->info, &pdev->info.max_alignment);
   vk_object_base_init(&dev->vk, &dev->vk.base, VK_OBJECT_TYPE_DEVICE);
   dev->vk.physical = &pdev->vk;
   dev->vk.alloc = alloc;
   dev->ws = rws;
   dev->memory_types_allowed = ~0u;
   CHECK(pdev->addrlib != NULL);
   if (!pdev->addrlib)
      goto finish;

   const VkDevice device = radv_device_to_handle(dev);
   const VkFormat hdr = VK_FORMAT_R16G16B16A16_SFLOAT;
   const VkImageUsageFlags sampled = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
   const VkImageUsageFlags ds = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
   const uint32_t queues[] = {0, 1};
   const struct {
      const char *name;
      uint32_t width, height, layers, levels;
      VkFormat format;
      VkImageUsageFlags usage;
      VkImageCreateFlags flags;
      bool concurrent, disable_dcc, dcc;
   } cases[] = {
      {"bloom720", 640, 360, 1, 1, hdr, sampled, 0, false, false, true},
      {"bloom1600", 1280, 800, 1, 1, hdr, sampled, 0, false, false, true},
      {"cube", 384, 384, 6, 1, hdr, sampled, VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT, false, false, true},
      {"array", 448, 320, 3, 1, hdr, sampled, 0, false, false, true},
      {"single", 480, 320, 1, 1, hdr, sampled, 0, false, false, true},
      {"limit", 512, 256, 1, 1, hdr, sampled, 0, false, false, false},
      {"above", 512, 257, 1, 1, hdr, sampled, 0, false, false, true},
      {"below", 512, 255, 1, 1, hdr, sampled, 0, false, false, false},
      {"old-limit", 512, 512, 1, 1, hdr, sampled, 0, false, false, true},
      {"small", 256, 256, 6, 1, hdr, sampled, VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT, false, false, false},
      {"large", 640, 480, 1, 1, hdr, sampled, 0, false, false, true},
      {"rgba8", 384, 384, 6, 1, VK_FORMAT_R8G8B8A8_UNORM, sampled, VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT, false, false, false},
      {"storage", 384, 384, 1, 1, hdr, sampled | VK_IMAGE_USAGE_STORAGE_BIT, 0, false, false, false},
      {"texture", 384, 384, 1, 1, hdr, VK_IMAGE_USAGE_SAMPLED_BIT, 0, false, false, false},
      {"color", 384, 384, 1, 1, hdr, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, 0, false, false, false},
      {"mips", 384, 384, 1, 3, hdr, sampled, 0, false, false, false},
      {"concurrent", 384, 384, 1, 1, hdr, sampled, 0, true, false, false},
      {"alias", 384, 384, 1, 1, hdr, sampled, VK_IMAGE_CREATE_ALIAS_BIT, false, false, false},
      {"disabled", 384, 384, 1, 1, hdr, sampled, 0, false, true, false},
      {"depth", 384, 384, 1, 1, VK_FORMAT_D32_SFLOAT, ds, 0, false, false, false},
   };
   for (unsigned i = 0; i < ARRAY_SIZE(cases); ++i) {
      const VkImageCreateInfo ci = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
         .flags = cases[i].flags,
         .imageType = VK_IMAGE_TYPE_2D,
         .format = cases[i].format,
         .extent = {cases[i].width, cases[i].height, 1},
         .mipLevels = cases[i].levels,
         .arrayLayers = cases[i].layers,
         .samples = VK_SAMPLE_COUNT_1_BIT,
         .tiling = VK_IMAGE_TILING_OPTIMAL,
         .usage = cases[i].usage,
         .sharingMode = cases[i].concurrent ? VK_SHARING_MODE_CONCURRENT : VK_SHARING_MODE_EXCLUSIVE,
         .queueFamilyIndexCount = cases[i].concurrent ? 2 : 0,
         .pQueueFamilyIndices = cases[i].concurrent ? queues : NULL,
         .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
      };
      VkImage handle = VK_NULL_HANDLE;
      pdev->drirc.debug.disable_dcc = cases[i].disable_dcc;
      VkResult res = radv_CreateImage(device, &ci, NULL, &handle);
      CHECK(res == VK_SUCCESS && handle != VK_NULL_HANDLE);
      if (res != VK_SUCCESS || handle == VK_NULL_HANDLE)
         continue;
      const struct radv_image *img = radv_image_from_handle(handle);
      const struct radeon_surf *surf = &img->planes[0].surface;
      const bool dcc = radv_image_has_dcc(img);
      const unsigned mask = BITFIELD_BIT(RADV_QUEUE_GENERAL);
      if (dcc != cases[i].dcc)
         fprintf(stderr, "Unexpected DCC layout for %s\n", cases[i].name);
      CHECK(dcc == cases[i].dcc);
      CHECK(radv_dcc_enabled(img, 0) == dcc);
      CHECK(radv_layout_dcc_compressed(dev, img, 0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, mask) == dcc);
      CHECK(radv_layout_dcc_compressed(dev, img, 0, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, mask) == dcc);
      CHECK(!radv_layout_dcc_compressed(dev, img, 0, VK_IMAGE_LAYOUT_ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT, mask));
      if (dcc) {
         CHECK(surf->meta_size > 0 && surf->meta_offset > 0);
         CHECK(surf->meta_offset <= img->size && surf->meta_size <= img->size - surf->meta_offset);
      }
      radv_DestroyImage(device, handle, NULL);

      /* Change only the family selector. Keep the same GFX11 layout inputs. */
      if (!strcmp(cases[i].name, "bloom720")) {
         pdev->info.family = CHIP_NAVI31;
         handle = VK_NULL_HANDLE;
         res = radv_CreateImage(device, &ci, NULL, &handle);
         CHECK(res == VK_SUCCESS && handle != VK_NULL_HANDLE);
         if (res == VK_SUCCESS && handle != VK_NULL_HANDLE) {
            CHECK(!radv_image_has_dcc(radv_image_from_handle(handle)));
            radv_DestroyImage(device, handle, NULL);
         }
         pdev->info.family = CHIP_PHOENIX;
      }
   }
   ac_addrlib_destroy(pdev->addrlib);
finish:
   vk_object_base_finish(&dev->vk.base);
   vk_object_base_finish(&pdev->vk.base);
   vk_object_base_finish(&inst->vk.base);
free_objects:
   free(dev);
   free(pdev);
   free(inst);
}

/* Both WDDM2 enumeration paths expose one physical adapter per LUID.
 * The graphics and compute engines do not represent linked adapters.
 */
static void
test_wddm2_adapter_ids(void)
{
   struct radv_instance *instance = calloc(1, sizeof(*instance));
   struct radeon_winsys *ws = calloc(1, sizeof(*ws));
   struct radv_physical_device *pdev = calloc(1, sizeof(*pdev));
   CHECK(instance && ws && pdev);
   if (!instance || !ws || !pdev) {
      free(pdev);
      free(ws);
      free(instance);
      return;
   }

   instance->vk.app_info.api_version = VK_API_VERSION_1_4;
   pdev->vk.base.type = VK_OBJECT_TYPE_PHYSICAL_DEVICE;
   pdev->vk.instance = &instance->vk;
   pdev->ws = ws;
   pdev->info.gfx_level = GFX11;
   pdev->info.family = CHIP_PHOENIX;
   pdev->info.has_graphics = true;
   pdev->info.ip[AMD_IP_GFX].num_queues = 1;
   pdev->info.ip[AMD_IP_COMPUTE].num_queues = 1;
   pdev->drirc.debug.force_vk_devicename = (char *)"";
   ac_fill_compiler_info(&pdev->info, NULL, false);

   VkPhysicalDevice handle = radv_physical_device_to_handle(pdev);
   const uint8_t zero[VK_LUID_SIZE] = {0};
   for (unsigned i = 0; i < 3; i++) {
      const bool valid = i != 1;
      const uint32_t mask = valid ? 1u : 0u;
      uint8_t luid[VK_LUID_SIZE] = {0x81, 2, 3, 4, 5, 6, 7, (uint8_t)(0xf0 + i)};
      pdev->info.valid_luid = valid;
      memcpy(pdev->info.luid, luid, sizeof(luid));
      radv_physical_device_get_properties(pdev);

      VkPhysicalDeviceIDProperties id = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES};
      VkPhysicalDeviceVulkan11Properties core = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_PROPERTIES};
      VkPhysicalDeviceProperties2 props = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, .pNext = &id};
      id.deviceNodeMask = core.deviceNodeMask = UINT32_MAX;
      id.deviceLUIDValid = core.deviceLUIDValid = !valid;
      memset(id.deviceLUID, 0x55, VK_LUID_SIZE);
      memset(core.deviceLUID, 0xaa, VK_LUID_SIZE);
      vk_common_GetPhysicalDeviceProperties2(handle, &props);
      props.pNext = &core;
      vk_common_GetPhysicalDeviceProperties2(handle, &props);
      CHECK(id.deviceLUIDValid == valid && core.deviceLUIDValid == valid);
      CHECK(memcmp(id.deviceLUID, valid ? luid : zero, VK_LUID_SIZE) == 0);
      CHECK(memcmp(core.deviceLUID, valid ? luid : zero, VK_LUID_SIZE) == 0);
      CHECK(id.deviceNodeMask == mask);
      CHECK(core.deviceNodeMask == mask);
   }

   free(pdev);
   free(ws);
   free(instance);
}

static unsigned
choose_stage_wave_size(const struct radv_compiler_info *compiler_info, mesa_shader_stage stage,
                       unsigned wg_size_x, const struct radv_shader_stage_key *stage_key, unsigned spirv_version,
                       bool wide_subgroup, bool ray_query, unsigned *api_subgroup_out, unsigned *max_subgroup_out)
{
   nir_builder b = nir_builder_init_simple_shader(stage, &compiler_info->nir_options[stage], "wave_test");
   nir_shader *nir = b.shader;

   if (mesa_shader_stage_uses_workgroup(stage)) {
      nir->info.workgroup_size[0] = wg_size_x;
      nir->info.workgroup_size[1] = 1;
      nir->info.workgroup_size[2] = 1;
   }
   if (wide_subgroup) {
      nir_ballot(&b, 1, 64, nir_imm_true(&b));
   }
   if (ray_query) {
      nir_variable *rq = nir_local_variable_create(b.impl, glsl_uint_type(), "rq");
      rq->data.ray_query = true;
   }

   radv_shader_choose_subgroup_size(compiler_info, nir, stage_key, spirv_version);

   unsigned min_sg = nir->info.min_subgroup_size;
   if (api_subgroup_out)
      *api_subgroup_out = nir->info.api_subgroup_size;
   if (max_subgroup_out)
      *max_subgroup_out = nir->info.max_subgroup_size;

   ralloc_free(nir);
   return min_sg;
}

static void
init_wave_test_device(struct radv_instance *instance, struct radeon_winsys *ws, struct radv_physical_device *pdev,
                      struct radv_device *dev, enum amd_gfx_level gfx_level, enum radeon_family family,
                      uint8_t ge_wave_size, uint8_t rt_wave_size)
{
   memset(instance, 0, sizeof(*instance));
   memset(ws, 0, sizeof(*ws));
   memset(pdev, 0, sizeof(*pdev));
   memset(dev, 0, sizeof(*dev));

   instance->vk.app_info.api_version = VK_API_VERSION_1_4;
   pdev->vk.base.type = VK_OBJECT_TYPE_PHYSICAL_DEVICE;
   pdev->vk.instance = &instance->vk;
   pdev->ws = ws;
   pdev->info.gfx_level = gfx_level;
   pdev->info.family = family;
   pdev->info.has_graphics = true;
   pdev->info.ip[AMD_IP_GFX].num_queues = 1;
   pdev->info.ip[AMD_IP_COMPUTE].num_queues = 1;
   pdev->drirc.debug.force_vk_devicename = (char *)"";
   pdev->use_ngg = gfx_level >= GFX10;
   pdev->use_ngg_culling = gfx_level >= GFX10_3;
   pdev->ge_wave_size = ge_wave_size;
   pdev->ps_wave_size = 64;
   pdev->cs_wave_size = 64;
   pdev->rt_wave_size = rt_wave_size;
   ac_fill_compiler_info(&pdev->info, NULL, false);
   radv_physical_device_get_properties(pdev);

   dev->vk.base.type = VK_OBJECT_TYPE_DEVICE;
   dev->vk.physical = &pdev->vk;
   radv_device_init_compiler_info(dev);
}

/* Verify default MESA_SHADER_MESH wave-size selection by GFX level:
 * - GFX10.1 (CHIP_GFX1013, CHIP_NAVI14) and GFX10.3 (CHIP_NAVI21, CHIP_VANGOGH):
 *   Mesh defaults to Wave64 (ms_wave32 == 0); non-Mesh stages remain Wave64.
 * - GFX11 (CHIP_PHOENIX, CHIP_PHOENIX2, CHIP_NAVI31, CHIP_NAVI33) and GFX12 (CHIP_GFX1200):
 *   Mesh defaults to Wave32 (ms_wave32 == 1), while VS/TCS/TES/GS/PS/CS/TASK stay Wave64.
 * - Explicit subgroup overrides, wide-subgroup safety guards, ray-query rtwave64,
 *   gewave32, mesh properties, VGT wave32 state, and compiler key compatibility hold.
 */
static void
test_mesh_wave32_by_gfx_level(void)
{
   struct radv_instance *instance = calloc(1, sizeof(*instance));
   struct radeon_winsys *ws = calloc(1, sizeof(*ws));
   struct radv_physical_device *pdev = calloc(1, sizeof(*pdev));
   struct radv_device *dev = calloc(1, sizeof(*dev));
   CHECK(instance && ws && pdev && dev);
   if (!instance || !ws || !pdev || !dev) {
      free(dev);
      free(pdev);
      free(ws);
      free(instance);
      return;
   }

   const struct radv_shader_stage_key default_key = {0};
   const mesa_shader_stage wave64_stages[] = {
      MESA_SHADER_VERTEX,
      MESA_SHADER_TESS_CTRL,
      MESA_SHADER_TESS_EVAL,
      MESA_SHADER_GEOMETRY,
      MESA_SHADER_FRAGMENT,
      MESA_SHADER_COMPUTE,
      MESA_SHADER_TASK,
   };
   unsigned api_sg = 0, max_sg = 0;

   /* 1. GFX10.1 and GFX10.3: MESA_SHADER_MESH stays Wave64 (ms_wave32 == 0). */
   const struct {
      enum amd_gfx_level gfx_level;
      enum radeon_family family;
   } gfx10_cases[] = {
      {GFX10, CHIP_GFX1013},
      {GFX10, CHIP_NAVI14},
      {GFX10_3, CHIP_NAVI21},
      {GFX10_3, CHIP_VANGOGH},
   };
   uint8_t gfx1013_key[sizeof(dev->compiler_info.key)] = {0};
   uint8_t navi21_key[sizeof(dev->compiler_info.key)] = {0};

   for (unsigned i = 0; i < ARRAY_SIZE(gfx10_cases); i++) {
      init_wave_test_device(instance, ws, pdev, dev, gfx10_cases[i].gfx_level, gfx10_cases[i].family, 64, 32);
      CHECK(!dev->compiler_info.key.ms_wave32);
      CHECK(choose_stage_wave_size(&dev->compiler_info, MESA_SHADER_MESH, 64, &default_key, 0x10600, false, false,
                                   &api_sg, &max_sg) == 64);
      CHECK(max_sg == 64 && api_sg == 64);
      CHECK(choose_stage_wave_size(&dev->compiler_info, MESA_SHADER_MESH, 128, &default_key, 0x10600, false, false,
                                   &api_sg, &max_sg) == 64);
      CHECK(max_sg == 64 && api_sg == 64);
      CHECK(choose_stage_wave_size(&dev->compiler_info, MESA_SHADER_MESH, 64, &default_key, 0x10400, false, false,
                                   &api_sg, &max_sg) == 64);
      CHECK(max_sg == 64 && api_sg == 64);
      /* Small workgroups (<= 32) still select Wave32 as before. */
      CHECK(choose_stage_wave_size(&dev->compiler_info, MESA_SHADER_MESH, 32, &default_key, 0x10600, false, false,
                                   &api_sg, &max_sg) == 32);
      CHECK(max_sg == 32);
      for (unsigned s = 0; s < ARRAY_SIZE(wave64_stages); s++) {
         unsigned max_s = 0;
         unsigned min_s = choose_stage_wave_size(&dev->compiler_info, wave64_stages[s], 64, &default_key, 0x10600,
                                                 false, false, NULL, &max_s);
         CHECK(min_s == 64 && max_s == 64);
      }

      if (gfx10_cases[i].family == CHIP_GFX1013)
         memcpy(gfx1013_key, &dev->compiler_info.key, sizeof(gfx1013_key));
      if (gfx10_cases[i].family == CHIP_NAVI21)
         memcpy(navi21_key, &dev->compiler_info.key, sizeof(navi21_key));

      /* Explicit RADV_PERFTEST=gewave32 still selects Wave32 for Mesh on GFX10.1/GFX10.3. */
      init_wave_test_device(instance, ws, pdev, dev, gfx10_cases[i].gfx_level, gfx10_cases[i].family, 32, 32);
      CHECK(!dev->compiler_info.key.ms_wave32);
      CHECK(choose_stage_wave_size(&dev->compiler_info, MESA_SHADER_MESH, 64, &default_key, 0x10600, false, false,
                                   &api_sg, &max_sg) == 32);
      CHECK(max_sg == 32);
   }

   /* 2. GFX11 and GFX12: MESA_SHADER_MESH defaults to Wave32 (ms_wave32 == 1),
    * while VS/TCS/TES/GS/PS/CS/TASK stay Wave64. */
   const struct {
      enum amd_gfx_level gfx_level;
      enum radeon_family family;
   } gfx11plus_cases[] = {
      {GFX11, CHIP_PHOENIX},
      {GFX11, CHIP_PHOENIX2},
      {GFX11, CHIP_NAVI31},
      {GFX11, CHIP_NAVI33},
      {GFX12, CHIP_GFX1200},
   };
   uint8_t phoenix_key[sizeof(dev->compiler_info.key)] = {0};
   uint8_t phoenix2_key[sizeof(dev->compiler_info.key)] = {0};
   uint8_t navi33_key[sizeof(dev->compiler_info.key)] = {0};

   for (unsigned i = 0; i < ARRAY_SIZE(gfx11plus_cases); i++) {
      init_wave_test_device(instance, ws, pdev, dev, gfx11plus_cases[i].gfx_level, gfx11plus_cases[i].family, 64, 32);
      CHECK(dev->compiler_info.key.ms_wave32);

      /* SPIR-V 1.6 (varying subgroup size by default): wave32 and api_subgroup_size=32. */
      CHECK(choose_stage_wave_size(&dev->compiler_info, MESA_SHADER_MESH, 64, &default_key, 0x10600, false, false,
                                   &api_sg, &max_sg) == 32);
      CHECK(max_sg == 32 && api_sg == 32);
      CHECK(choose_stage_wave_size(&dev->compiler_info, MESA_SHADER_MESH, 128, &default_key, 0x10600, false, false,
                                   &api_sg, &max_sg) == 32);
      CHECK(max_sg == 32 && api_sg == 32);

      /* SPIR-V 1.4 without allow_varying: wave32 execution with api_subgroup_size=64. */
      CHECK(choose_stage_wave_size(&dev->compiler_info, MESA_SHADER_MESH, 64, &default_key, 0x10400, false, false,
                                   &api_sg, &max_sg) == 32);
      CHECK(max_sg == 32 && api_sg == 64);

      /* All other stages remain Wave64. */
      for (unsigned s = 0; s < ARRAY_SIZE(wave64_stages); s++) {
         unsigned max_s = 0;
         unsigned min_s = choose_stage_wave_size(&dev->compiler_info, wave64_stages[s], 64, &default_key, 0x10600,
                                                 false, false, NULL, &max_s);
         CHECK(min_s == 64 && max_s == 64);
      }

      if (gfx11plus_cases[i].family == CHIP_PHOENIX)
         memcpy(phoenix_key, &dev->compiler_info.key, sizeof(phoenix_key));
      if (gfx11plus_cases[i].family == CHIP_PHOENIX2)
         memcpy(phoenix2_key, &dev->compiler_info.key, sizeof(phoenix2_key));
      if (gfx11plus_cases[i].family == CHIP_NAVI33)
         memcpy(navi33_key, &dev->compiler_info.key, sizeof(navi33_key));
   }

   /* GFX11 compatible families (Phoenix, Phoenix2, Navi33) share identical compiler keys,
    * while GFX11 keys stay separated from GFX10.1/GFX10.3 Wave64 Mesh keys. */
   CHECK(memcmp(phoenix_key, phoenix2_key, sizeof(phoenix_key)) == 0);
   CHECK(memcmp(phoenix_key, navi33_key, sizeof(phoenix_key)) == 0);
   CHECK(memcmp(phoenix_key, navi21_key, sizeof(phoenix_key)) != 0);
   CHECK(memcmp(phoenix_key, gfx1013_key, sizeof(phoenix_key)) != 0);

   /* 3. GFX11 Phoenix properties, VGT wave32 key, explicit overrides, and safety guards. */
   init_wave_test_device(instance, ws, pdev, dev, GFX11, CHIP_PHOENIX, 64, 32);
   CHECK(pdev->vk.properties.minSubgroupSize == 32);
   CHECK(pdev->vk.properties.maxSubgroupSize == 64);
   CHECK(pdev->vk.properties.subgroupSize == 64);
   CHECK(pdev->vk.properties.maxPreferredMeshWorkGroupInvocations == 128);
   CHECK((pdev->vk.properties.maxPreferredMeshWorkGroupInvocations % 32) == 0);
   CHECK(pdev->vk.properties.maxPreferredTaskWorkGroupInvocations == 64);
   CHECK((pdev->vk.properties.requiredSubgroupSizeStages & VK_SHADER_STAGE_MESH_BIT_EXT) != 0);

   struct radv_shader fake_ms = {0};
   fake_ms.info.stage = MESA_SHADER_MESH;
   fake_ms.info.is_ngg = true;
   fake_ms.info.wave_size = choose_stage_wave_size(&dev->compiler_info, MESA_SHADER_MESH, 64, &default_key, 0x10600,
                                                   false, false, NULL, NULL);
   CHECK(fake_ms.info.wave_size == 32);
   struct radv_shader *ms_shaders[MESA_VULKAN_SHADER_STAGES] = {0};
   ms_shaders[MESA_SHADER_MESH] = &fake_ms;
   struct radv_vgt_shader_key ms_vgt = radv_get_vgt_shader_key(dev, ms_shaders, NULL);
   CHECK(ms_vgt.mesh == 1 && ms_vgt.ngg == 1 && ms_vgt.gs_wave32 == 1);

   struct radv_shader fake_vs = {0};
   fake_vs.info.stage = MESA_SHADER_VERTEX;
   fake_vs.info.is_ngg = true;
   fake_vs.info.wave_size = choose_stage_wave_size(&dev->compiler_info, MESA_SHADER_VERTEX, 0, &default_key, 0x10600,
                                                   false, false, NULL, NULL);
   CHECK(fake_vs.info.wave_size == 64);
   struct radv_shader *vs_shaders[MESA_VULKAN_SHADER_STAGES] = {0};
   vs_shaders[MESA_SHADER_VERTEX] = &fake_vs;
   struct radv_vgt_shader_key vs_vgt = radv_get_vgt_shader_key(dev, vs_shaders, NULL);
   CHECK(vs_vgt.mesh == 0 && vs_vgt.ngg == 1 && vs_vgt.gs_wave32 == 0);

   /* Independent CS=32 vs GE=64: TASK follows cs_wave_size (32), VS follows ge_wave_size (64),
    * while MESH follows ms_wave32 (32 on GFX11, 64 on GFX10.3). */
   init_wave_test_device(instance, ws, pdev, dev, GFX11, CHIP_PHOENIX, 64, 32);
   pdev->cs_wave_size = 32;
   radv_device_init_compiler_info(dev);
   CHECK(choose_stage_wave_size(&dev->compiler_info, MESA_SHADER_TASK, 64, &default_key, 0x10600, false, false,
                                NULL, &max_sg) == 32 && max_sg == 32);
   CHECK(choose_stage_wave_size(&dev->compiler_info, MESA_SHADER_VERTEX, 0, &default_key, 0x10600, false, false,
                                NULL, &max_sg) == 64 && max_sg == 64);
   CHECK(choose_stage_wave_size(&dev->compiler_info, MESA_SHADER_MESH, 64, &default_key, 0x10600, false, false,
                                NULL, &max_sg) == 32 && max_sg == 32);
   init_wave_test_device(instance, ws, pdev, dev, GFX10_3, CHIP_NAVI21, 64, 32);
   pdev->cs_wave_size = 32;
   radv_device_init_compiler_info(dev);
   CHECK(choose_stage_wave_size(&dev->compiler_info, MESA_SHADER_TASK, 64, &default_key, 0x10600, false, false,
                                NULL, &max_sg) == 32 && max_sg == 32);
   CHECK(choose_stage_wave_size(&dev->compiler_info, MESA_SHADER_MESH, 64, &default_key, 0x10600, false, false,
                                NULL, &max_sg) == 64 && max_sg == 64);
   init_wave_test_device(instance, ws, pdev, dev, GFX11, CHIP_PHOENIX, 64, 32);

   struct radv_shader_stage_key req64_key = {0};
   radv_shader_stage_key_init(&dev->compiler_info, 64, &req64_key);
   CHECK(choose_stage_wave_size(&dev->compiler_info, MESA_SHADER_MESH, 64, &req64_key, 0x10600, false, false,
                                &api_sg, &max_sg) == 64);
   CHECK(max_sg == 64 && api_sg == 64);

   struct radv_shader_stage_key full_key = {
      .subgroup_require_full = true,
   };
   CHECK(choose_stage_wave_size(&dev->compiler_info, MESA_SHADER_MESH, 64, &full_key, 0x10400, false, false,
                                &api_sg, &max_sg) == 64);
   CHECK(max_sg == 64 && api_sg == 64);

   /* Wide subgroup intrinsics with local_size % 64 == 0 stay Wave64 for safety. */
   CHECK(choose_stage_wave_size(&dev->compiler_info, MESA_SHADER_MESH, 64, &default_key, 0x10600, true, false,
                                &api_sg, &max_sg) == 64);
   CHECK(max_sg == 64);

   /* Ray queries on Mesh still honor explicit rtwave64 override. */
   init_wave_test_device(instance, ws, pdev, dev, GFX11, CHIP_PHOENIX, 64, 64);
   CHECK(choose_stage_wave_size(&dev->compiler_info, MESA_SHADER_MESH, 64, &default_key, 0x10600, false, true,
                                &api_sg, &max_sg) == 64);
   CHECK(max_sg == 64);

   /* Explicit RADV_PERFTEST=gewave32 on GFX11 makes VS Wave32 as well as Mesh. */
   init_wave_test_device(instance, ws, pdev, dev, GFX11, CHIP_PHOENIX, 32, 32);
   CHECK(choose_stage_wave_size(&dev->compiler_info, MESA_SHADER_VERTEX, 0, &default_key, 0x10600, false, false,
                                NULL, &max_sg) == 32);
   CHECK(max_sg == 32);
   CHECK(choose_stage_wave_size(&dev->compiler_info, MESA_SHADER_MESH, 64, &default_key, 0x10600, false, false,
                                NULL, &max_sg) == 32);
   CHECK(max_sg == 32);

   free(dev);
   free(pdev);
   free(ws);
   free(instance);
}

static nir_shader *
build_mesh_nir_with_policy(const struct radv_compiler_info *compiler_info, unsigned wg_size_x, unsigned spirv_version)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_MESH, &compiler_info->nir_options[MESA_SHADER_MESH],
                                                  "mesh_cache_test");
   nir_shader *nir = b.shader;
   nir->info.workgroup_size[0] = wg_size_x;
   nir->info.workgroup_size[1] = 1;
   nir->info.workgroup_size[2] = 1;
   const struct radv_shader_stage_key default_key = {0};
   radv_shader_choose_subgroup_size(compiler_info, nir, &default_key, spirv_version);
   return nir;
}

static void
init_mesh_cache_stages(struct radv_shader_stage stages[MESA_VULKAN_SHADER_STAGES], nir_shader *mesh_nir)
{
   for (unsigned s = 0; s < MESA_VULKAN_SHADER_STAGES; s++) {
      memset(&stages[s], 0, sizeof(stages[s]));
      stages[s].stage = MESA_SHADER_NONE;
   }
   stages[MESA_SHADER_MESH].stage = MESA_SHADER_MESH;
   stages[MESA_SHADER_MESH].nir = mesh_nir;
   for (unsigned i = 0; i < sizeof(stages[MESA_SHADER_MESH].shader_blake3); i++)
      stages[MESA_SHADER_MESH].shader_blake3[i] = (uint8_t)(0x40 + i);
}

/* Verify RADV_PERFTEST=nircache separates GFX10.3 (Wave64) and GFX11 (Wave32)
 * mesh NIR entries in both insertion orders, hits on repeat and compatible
 * GFX11 lookups with cold-translation subgroup sizes, and leaves non-mesh
 * NIR cache keys unchanged.
 */
static void
test_mesh_wave32_nir_cache_key(void)
{
   struct radv_instance *inst10 = calloc(1, sizeof(*inst10));
   struct radeon_winsys *ws10 = calloc(1, sizeof(*ws10));
   struct radv_physical_device *pdev10 = calloc(1, sizeof(*pdev10));
   struct radv_device *dev10 = calloc(1, sizeof(*dev10));

   struct radv_instance *inst11 = calloc(1, sizeof(*inst11));
   struct radeon_winsys *ws11 = calloc(1, sizeof(*ws11));
   struct radv_physical_device *pdev11 = calloc(1, sizeof(*pdev11));
   struct radv_device *dev11 = calloc(1, sizeof(*dev11));

   struct radv_instance *inst11b = calloc(1, sizeof(*inst11b));
   struct radeon_winsys *ws11b = calloc(1, sizeof(*ws11b));
   struct radv_physical_device *pdev11b = calloc(1, sizeof(*pdev11b));
   struct radv_device *dev11b = calloc(1, sizeof(*dev11b));

   CHECK(inst10 && ws10 && pdev10 && dev10 && inst11 && ws11 && pdev11 && dev11 && inst11b && ws11b && pdev11b &&
         dev11b);
   if (!inst10 || !ws10 || !pdev10 || !dev10 || !inst11 || !ws11 || !pdev11 || !dev11 || !inst11b || !ws11b ||
       !pdev11b || !dev11b)
      goto out_free;

   const VkAllocationCallbacks alloc = {
      .pfnAllocation = gang_reuse_alloc,
      .pfnReallocation = gang_reuse_realloc,
      .pfnFree = gang_reuse_free,
   };

   init_wave_test_device(inst10, ws10, pdev10, dev10, GFX10_3, CHIP_NAVI21, 64, 32);
   init_wave_test_device(inst11, ws11, pdev11, dev11, GFX11, CHIP_PHOENIX, 64, 32);
   init_wave_test_device(inst11b, ws11b, pdev11b, dev11b, GFX11, CHIP_NAVI33, 64, 32);

   dev10->vk.alloc = alloc;
   dev11->vk.alloc = alloc;
   dev11b->vk.alloc = alloc;
   pdev11->vk.dispatch_table.GetPhysicalDeviceProperties = vk_common_GetPhysicalDeviceProperties;
   pdev11->vk.dispatch_table.GetPhysicalDeviceProperties2 = vk_common_GetPhysicalDeviceProperties2;
   dev10->compiler_info.enable_nir_cache = true;
   dev11->compiler_info.enable_nir_cache = true;
   dev11b->compiler_info.enable_nir_cache = true;

   /* 1. Direct NIR hash checks: Mesh keys differ GFX10.3 vs GFX11, match GFX11 vs GFX11,
    * while non-mesh stages (VS, TASK, FS) stay identical across GFX10.3 and GFX11. */
   const struct radv_spirv_to_nir_options opts = {0};
   struct radv_shader_stage stage = {0};
   for (unsigned i = 0; i < sizeof(stage.shader_blake3); i++)
      stage.shader_blake3[i] = (uint8_t)(0x20 + i);

   blake3_hash k10, k11, k11b;
   stage.stage = MESA_SHADER_MESH;
   radv_hash_graphics_spirv_to_nir(k10, &dev10->compiler_info, &stage, &opts);
   radv_hash_graphics_spirv_to_nir(k11, &dev11->compiler_info, &stage, &opts);
   radv_hash_graphics_spirv_to_nir(k11b, &dev11b->compiler_info, &stage, &opts);
   CHECK(memcmp(k10, k11, sizeof(k10)) != 0);
   CHECK(memcmp(k11, k11b, sizeof(k11)) == 0);

   const mesa_shader_stage non_mesh_stages[] = {MESA_SHADER_VERTEX, MESA_SHADER_TASK, MESA_SHADER_FRAGMENT};
   for (unsigned i = 0; i < ARRAY_SIZE(non_mesh_stages); i++) {
      stage.stage = non_mesh_stages[i];
      radv_hash_graphics_spirv_to_nir(k10, &dev10->compiler_info, &stage, &opts);
      radv_hash_graphics_spirv_to_nir(k11, &dev11->compiler_info, &stage, &opts);
      CHECK(memcmp(k10, k11, sizeof(k10)) == 0);
   }

   /* 2. Real vk_pipeline_cache lookup/insert in BOTH insertion orders. */
   const VkPipelineCacheCreateInfo pc_ci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO,
   };
   const struct vk_pipeline_cache_create_info pc_info = {
      .pCreateInfo = &pc_ci,
      .skip_disk_cache = true,
   };

   /* Order A: insert GFX10.3 (Wave64) first, then lookup GFX11 (must miss), insert GFX11, repeat hits. */
   struct vk_pipeline_cache *cache_a = vk_pipeline_cache_create(&dev11->vk, &pc_info, NULL);
   CHECK(cache_a != NULL);
   if (cache_a) {
      nir_shader *cold10 = build_mesh_nir_with_policy(&dev10->compiler_info, 64, 0x10600);
      nir_shader *cold11 = build_mesh_nir_with_policy(&dev11->compiler_info, 64, 0x10600);
      CHECK(cold10->info.min_subgroup_size == 64 && cold10->info.max_subgroup_size == 64 &&
            cold10->info.api_subgroup_size == 64);
      CHECK(cold11->info.min_subgroup_size == 32 && cold11->info.max_subgroup_size == 32 &&
            cold11->info.api_subgroup_size == 32);

      struct radv_shader_stage stages[MESA_VULKAN_SHADER_STAGES];
      init_mesh_cache_stages(stages, cold10);
      radv_graphics_shaders_insert_nir(&dev10->compiler_info, cache_a, stages, VK_SHADER_STAGE_MESH_BIT_EXT);

      /* Cross-policy lookup on GFX11 must MISS (never return GFX10.3 Wave64 NIR). */
      init_mesh_cache_stages(stages, NULL);
      VkShaderStageFlags misses = radv_graphics_shaders_lookup_nir(&dev11->compiler_info, cache_a, stages);
      CHECK(misses == VK_SHADER_STAGE_MESH_BIT_EXT && stages[MESA_SHADER_MESH].nir == NULL);

      /* Insert GFX11 Wave32 NIR, then verify repeat hits on Phoenix, Navi33, and GFX10.3. */
      init_mesh_cache_stages(stages, cold11);
      radv_graphics_shaders_insert_nir(&dev11->compiler_info, cache_a, stages, VK_SHADER_STAGE_MESH_BIT_EXT);

      init_mesh_cache_stages(stages, NULL);
      misses = radv_graphics_shaders_lookup_nir(&dev11->compiler_info, cache_a, stages);
      CHECK(misses == 0 && stages[MESA_SHADER_MESH].nir != NULL);
      if (stages[MESA_SHADER_MESH].nir) {
         CHECK(stages[MESA_SHADER_MESH].nir->info.min_subgroup_size == 32);
         CHECK(stages[MESA_SHADER_MESH].nir->info.max_subgroup_size == 32);
         CHECK(stages[MESA_SHADER_MESH].nir->info.api_subgroup_size == 32);
         ralloc_free(stages[MESA_SHADER_MESH].nir);
      }

      init_mesh_cache_stages(stages, NULL);
      misses = radv_graphics_shaders_lookup_nir(&dev11b->compiler_info, cache_a, stages);
      CHECK(misses == 0 && stages[MESA_SHADER_MESH].nir != NULL);
      if (stages[MESA_SHADER_MESH].nir) {
         CHECK(stages[MESA_SHADER_MESH].nir->info.min_subgroup_size == 32);
         CHECK(stages[MESA_SHADER_MESH].nir->info.max_subgroup_size == 32);
         CHECK(stages[MESA_SHADER_MESH].nir->info.api_subgroup_size == 32);
         ralloc_free(stages[MESA_SHADER_MESH].nir);
      }

      init_mesh_cache_stages(stages, NULL);
      misses = radv_graphics_shaders_lookup_nir(&dev10->compiler_info, cache_a, stages);
      CHECK(misses == 0 && stages[MESA_SHADER_MESH].nir != NULL);
      if (stages[MESA_SHADER_MESH].nir) {
         CHECK(stages[MESA_SHADER_MESH].nir->info.min_subgroup_size == 64);
         CHECK(stages[MESA_SHADER_MESH].nir->info.max_subgroup_size == 64);
         CHECK(stages[MESA_SHADER_MESH].nir->info.api_subgroup_size == 64);
         ralloc_free(stages[MESA_SHADER_MESH].nir);
      }

      ralloc_free(cold10);
      ralloc_free(cold11);
      vk_pipeline_cache_destroy(cache_a, NULL);
   }

   /* Order B: fresh cache, insert GFX11 (Wave32) first, then lookup GFX10.3 (must miss), insert GFX10.3, repeat hits. */
   struct vk_pipeline_cache *cache_b = vk_pipeline_cache_create(&dev11->vk, &pc_info, NULL);
   CHECK(cache_b != NULL);
   if (cache_b) {
      nir_shader *cold10 = build_mesh_nir_with_policy(&dev10->compiler_info, 64, 0x10600);
      nir_shader *cold11 = build_mesh_nir_with_policy(&dev11->compiler_info, 64, 0x10600);

      struct radv_shader_stage stages[MESA_VULKAN_SHADER_STAGES];
      init_mesh_cache_stages(stages, cold11);
      radv_graphics_shaders_insert_nir(&dev11->compiler_info, cache_b, stages, VK_SHADER_STAGE_MESH_BIT_EXT);

      /* Cross-policy lookup on GFX10.3 must MISS (never return GFX11 Wave32 NIR). */
      init_mesh_cache_stages(stages, NULL);
      VkShaderStageFlags misses = radv_graphics_shaders_lookup_nir(&dev10->compiler_info, cache_b, stages);
      CHECK(misses == VK_SHADER_STAGE_MESH_BIT_EXT && stages[MESA_SHADER_MESH].nir == NULL);

      /* Insert GFX10.3 Wave64 NIR, then verify repeat hits on both GFX10.3 and GFX11. */
      init_mesh_cache_stages(stages, cold10);
      radv_graphics_shaders_insert_nir(&dev10->compiler_info, cache_b, stages, VK_SHADER_STAGE_MESH_BIT_EXT);

      init_mesh_cache_stages(stages, NULL);
      misses = radv_graphics_shaders_lookup_nir(&dev10->compiler_info, cache_b, stages);
      CHECK(misses == 0 && stages[MESA_SHADER_MESH].nir != NULL);
      if (stages[MESA_SHADER_MESH].nir) {
         CHECK(stages[MESA_SHADER_MESH].nir->info.min_subgroup_size == 64);
         CHECK(stages[MESA_SHADER_MESH].nir->info.max_subgroup_size == 64);
         CHECK(stages[MESA_SHADER_MESH].nir->info.api_subgroup_size == 64);
         ralloc_free(stages[MESA_SHADER_MESH].nir);
      }

      init_mesh_cache_stages(stages, NULL);
      misses = radv_graphics_shaders_lookup_nir(&dev11->compiler_info, cache_b, stages);
      CHECK(misses == 0 && stages[MESA_SHADER_MESH].nir != NULL);
      if (stages[MESA_SHADER_MESH].nir) {
         CHECK(stages[MESA_SHADER_MESH].nir->info.min_subgroup_size == 32);
         CHECK(stages[MESA_SHADER_MESH].nir->info.max_subgroup_size == 32);
         CHECK(stages[MESA_SHADER_MESH].nir->info.api_subgroup_size == 32);
         ralloc_free(stages[MESA_SHADER_MESH].nir);
      }

      ralloc_free(cold10);
      ralloc_free(cold11);
      vk_pipeline_cache_destroy(cache_b, NULL);
   }

out_free:
   free(dev11b);
   free(pdev11b);
   free(ws11b);
   free(inst11b);
   free(dev11);
   free(pdev11);
   free(ws11);
   free(inst11);
   free(dev10);
   free(pdev10);
   free(ws10);
   free(inst10);
}

int
main(void)
{
   test_wddm2_adapter_ids();
   test_aligned_va_reservation();
   test_transform_feedback_gating();
   test_progress_gpu_default();
   test_phoenix_caps_parity();
   test_gfx11_ngg_culling();
   test_gfx11_mesh_shader_and_gang_submit();
   test_gfx11_gpu_progress_fence_submit();
   test_gfx11_uc_gtt_placement_and_no_mem_sync();
   test_gfx11_gang_ace_pacing_and_cs_reuse();
   test_gfx11_task_ring_preamble_flush_and_selection();
   test_vb_stride_and_suballoc_fastpath();
   test_wddm2_submit_and_bo_cache_fastpath();
   test_mesh_wave32_by_gfx_level();
   test_mesh_wave32_nir_cache_key();

   printf("radv_wddm2_gfx11_prep_test: %u checks, %u failures\n", checks, failures);
   return failures ? 1 : 0;
}
