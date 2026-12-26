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

#include "ac_gpu_info.h"
#include "common/ac_linux_drm.h"
#include "common/amd_family.h"
#include "nir.h"
#include "radv_instance.h"
#include "radv_physical_device.h"
#include "radv_radeon_winsys.h"
#include "radv_shader.h"
#include "radv_shader_graphics.h"
#include "tools/radv_debug.h"
#include "util/bc250_host_bootstrap.h"
#include "util/macros.h"
#include "vk_dx_adapter_info.h"
#include "vk_wddm2_dispatch_table.h"
#include "winsys/wddm2/radv_wddm2_bc250.h"
#include "winsys/wddm2/radv_wddm2_bo.h"
#include "winsys/wddm2/radv_wddm2_winsys.h"
#include "winsys/wddm2/radv_wddm2_winsys_public.h"

#ifdef Status
#undef Status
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

   /* 1f. BC-250 / R1 fast-path regression guards:
    * - 64 KiB VRAM CS BO with caller alignment=4096 stays R1 (no reservation) and enters BO cache.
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
      CHECK(cs_vram->initial_domain == RADEON_DOMAIN_VRAM);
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

   /* GFX11 (Phoenix): defaults to false (Design A kernel-merged progress). */
   init_align_ws(&ws, &mock, GFX11);
   CHECK(ws.bc250_progress_gpu == false);
   finish_align_ws(&ws);

   /* GFX11_5: defaults to false. */
   init_align_ws(&ws, &mock, GFX11_5);
   CHECK(ws.bc250_progress_gpu == false);
   finish_align_ws(&ws);

   /* GFX11 with explicit host policy progress_gpu=1: honors policy override. */
   memset(&ws, 0, sizeof(ws));
   memset(&mock, 0, sizeof(mock));
   ws.bc250 = true;
   ws.gpu_info.gfx_level = GFX11;
   ws.bc250_policy.present = 1;
   ws.bc250_policy.specified = BC250_HOST_POLICY_HAS_PROGRESS_GPU;
   ws.bc250_policy.progress_gpu = 1;
   ws.host.dispatch = align_mock_dispatch;
   ws.host.userdata = &mock;
   radv_wddm2_bo_init_functions(&ws);
   CHECK(ws.bc250_progress_gpu == true);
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
    * attribute_ring_size_per_se == 768 KiB, bc250_progress_gpu == false. */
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
      CHECK(info->gfx_level == GFX11);
      CHECK(info->compiler_info.has_smem_with_null_prt_bug == 1);
      CHECK(info->address_prt_wa_control_bit == RADV_WDDM2_PRT_CONTROL_BIT);
      CHECK(info->memory_bandwidth_gbps == 120u);
      CHECK(info->sparse_va_size == (1ull << 46));
      CHECK(info->attribute_ring_size_per_se == 768u * 1024u);
      CHECK(info->total_attribute_pos_prim_ring_size == 768u * 1024u);
      CHECK(ws->bc250_progress_gpu == false);
      CHECK(rws->supports_gds == false);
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

int
main(void)
{
   test_aligned_va_reservation();
   test_transform_feedback_gating();
   test_progress_gpu_default();
   test_phoenix_caps_parity();
   test_gfx11_ngg_culling();

   printf("radv_wddm2_gfx11_prep_test: %u checks, %u failures\n", checks, failures);
   return failures ? 1 : 0;
}
