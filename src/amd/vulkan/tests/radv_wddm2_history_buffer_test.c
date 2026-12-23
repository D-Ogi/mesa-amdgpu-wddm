/* Copyright (c) 2026 D-Ogi */
/* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 */
/* Host unit tests for BD-506 Layer B (Mesa/RADV WDDM2 history buffers + batched markers):
 * 1. History-buffer BO creation (BC2A v4 + BC250_A_HISTORY_BUFFER + GTT + cached + CPU-visible +
 *    bo->is_history_buffer) and refusal of SHARED / SCANOUT / non-host-visible / virtual / non-BC250.
 * 2. radv_alloc_memory pNext handling (BC250_HISTORY_BUFFER_MEMORY_STYPE) including bad version/size,
 *    duplicate nodes, external/WSI/non-host-visible refusal, and valid allocation.
 * 3. Annotated submission via BC250_HOST_SubmitCommandEx (45u) carrying history_buffers, batched_markers,
 *    history_header_seq, and marker_log_type == BATCHED, plus zero change on unannotated SubmitCommand (34u).
 * 4. Refusal Rule R2 (radv_queue_prepare_submit_markers) when a submit is split or invalid.
 * 5. Refusal Rule R3 (radv_wddm2_cs.c) when history_bo is not a history buffer or IB1 exceeds 0xFFFFF dwords.
 * 6. Per-IP capability gate in bc250QueryHistoryBufferSupport (vkGetDeviceProcAddr / vkGetInstanceProcAddr)
 *    and bc250QueryPhysicalDeviceHistoryBufferSupport (vkGetInstanceProcAddr): GFX10+ hosted WDDM2 = 1,
 *    GFX9 = 0, non-hosted = 0.
 */
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "radv_bc250_history.h"
#include "radv_device.h"
#include "radv_device_memory.h"
#include "radv_entrypoints.h"
#include "radv_instance.h"
#include "radv_physical_device.h"
#include "radv_queue.h"
#include "radv_radeon_winsys.h"
#include "util/bc250_host_bootstrap.h"
#include "util/macros.h"
#include "winsys/common/radv_winsys_cs.h"
#include "winsys/wddm2/radv_wddm2_bc250.h"
#include "winsys/wddm2/radv_wddm2_bo.h"
#include "winsys/wddm2/radv_wddm2_cs.h"
#include "winsys/wddm2/radv_wddm2_winsys.h"
#include "vk_alloc.h"
#include "vk_common_entrypoints.h"
#include "wsi_common.h"

static unsigned checks, failures;
static const void *spy_last_submit_markers;
static unsigned spy_driver_submit_calls;

static VkResult
spy_driver_submit(struct vk_queue *queue, struct vk_queue_submit *submit)
{
   (void)queue;
   spy_driver_submit_calls++;
   spy_last_submit_markers = submit->bc250_submit_markers;
   return VK_SUCCESS;
}

#define CHECK(cond)                                                                                \
   do {                                                                                            \
      checks++;                                                                                    \
      if (!(cond)) {                                                                               \
         failures++;                                                                               \
         fprintf(stderr, "FAIL %s:%u: %s\n", __func__, __LINE__, #cond);                           \
      }                                                                                            \
   } while (0)

struct mock_alloc {
   uint32_t handle;
   uint64_t va;
   uint64_t size;
   void *cpu_mem;
   struct bc250_alloc_blob blob;
   bool has_blob;
   bool create_shared;
};

struct mock_host {
   uint32_t next_handle;
   uint64_t next_va;
   struct mock_alloc allocs[64];
   unsigned alloc_count;
   uint64_t fence_values[16];
   unsigned fence_count;

   unsigned submit_calls;
   unsigned submit_ex_calls;
   struct bc250_host_submit_ex last_submit_ex;
   uint32_t last_history_handle;
   D3DKMT_SUBMITCOMMAND last_cmd;
   bool last_had_cmd;
};

static struct mock_alloc *
mock_find_alloc(struct mock_host *m, uint32_t handle)
{
   for (unsigned i = 0; i < m->alloc_count; i++) {
      if (m->allocs[i].handle == handle)
         return &m->allocs[i];
   }
   return NULL;
}

static int32_t
mock_dispatch(void *userdata, uint32_t op, void *arg)
{
   struct mock_host *m = (struct mock_host *)userdata;

   switch (op) {
   case BC250_HOST_CHECK_STATUS:
      return STATUS_SUCCESS;
   case BC250_HOST_PUBLISH_PROGRESS: {
      const struct bc250_host_progress *p = (const struct bc250_host_progress *)arg;
      if (p && p->cpu_address && p->value > *(volatile const uint64_t *)p->cpu_address)
         *(volatile uint64_t *)(uintptr_t)p->cpu_address = p->value;
      return STATUS_SUCCESS;
   }
   case BC250_HOST_REPORT_LOST:
      return STATUS_SUCCESS;

   case BC250_HOST_CreateAllocation2: {
      D3DKMT_CREATEALLOCATION *ca = (D3DKMT_CREATEALLOCATION *)arg;
      if (m->alloc_count >= ARRAY_SIZE(m->allocs))
         return STATUS_NO_MEMORY;
      struct mock_alloc *a = &m->allocs[m->alloc_count++];
      memset(a, 0, sizeof(*a));
      a->handle = ++m->next_handle;
      a->create_shared = !!ca->Flags.CreateShared;
      if (ca->pAllocationInfo2 && ca->pAllocationInfo2[0].PrivateDriverDataSize == sizeof(struct bc250_alloc_blob)) {
         memcpy(&a->blob, ca->pAllocationInfo2[0].pPrivateDriverData, sizeof(a->blob));
         a->has_blob = true;
         a->size = a->blob.alloc_size;
      } else {
         a->size = 65536;
      }
      a->cpu_mem = calloc(1, (size_t)MAX2(a->size, 4096ull));
      ca->pAllocationInfo2[0].hAllocation = a->handle;
      return STATUS_SUCCESS;
   }

   case BC250_HOST_DestroyAllocation2:
      return STATUS_SUCCESS;

   case BC250_HOST_MapGpuVirtualAddress: {
      D3DDDI_MAPGPUVIRTUALADDRESS *mv = (D3DDDI_MAPGPUVIRTUALADDRESS *)arg;
      struct mock_alloc *a = mock_find_alloc(m, mv->hAllocation);
      uint64_t bytes = mv->SizeInPages * 4096ull;
      uint64_t va = mv->BaseAddress ? mv->BaseAddress : m->next_va;
      if (!mv->BaseAddress)
         m->next_va += (bytes + 0xffffull) & ~0xffffull;
      if (a)
         a->va = va;
      mv->VirtualAddress = va;
      mv->PagingFenceValue = 1;
      return STATUS_SUCCESS;
   }

   case BC250_HOST_FreeGpuVirtualAddress:
   case BC250_HOST_MakeResident:
   case BC250_HOST_Evict:
      return STATUS_SUCCESS;

   case BC250_HOST_Lock2: {
      D3DKMT_LOCK2 *lk = (D3DKMT_LOCK2 *)arg;
      struct mock_alloc *a = mock_find_alloc(m, lk->hAllocation);
      if (!a || !a->cpu_mem)
         return STATUS_INVALID_PARAMETER;
      lk->pData = a->cpu_mem;
      return STATUS_SUCCESS;
   }

   case BC250_HOST_Unlock2:
      return STATUS_SUCCESS;

   case BC250_HOST_CreateContextVirtual: {
      D3DKMT_CREATECONTEXTVIRTUAL *cc = (D3DKMT_CREATECONTEXTVIRTUAL *)arg;
      cc->hContext = ++m->next_handle;
      return STATUS_SUCCESS;
   }

   case BC250_HOST_DestroyContext:
      return STATUS_SUCCESS;

   case BC250_HOST_CreateSynchronizationObject2: {
      D3DKMT_CREATESYNCHRONIZATIONOBJECT2 *cs = (D3DKMT_CREATESYNCHRONIZATIONOBJECT2 *)arg;
      if (m->fence_count >= ARRAY_SIZE(m->fence_values))
         return STATUS_NO_MEMORY;
      unsigned idx = m->fence_count++;
      m->fence_values[idx] = cs->Info.MonitoredFence.InitialFenceValue;
      cs->hSyncObject = ++m->next_handle;
      cs->Info.MonitoredFence.FenceValueCPUVirtualAddress = &m->fence_values[idx];
      cs->Info.MonitoredFence.FenceValueGPUVirtualAddress = 0x300000000ull + idx * 4096ull;
      return STATUS_SUCCESS;
   }

   case BC250_HOST_DestroySynchronizationObject:
   case BC250_HOST_WaitForSynchronizationObjectFromCpu:
   case BC250_HOST_WaitForSynchronizationObjectFromGpu:
      return STATUS_SUCCESS;

   case BC250_HOST_SignalSynchronizationObjectFromCpu:
   case BC250_HOST_SignalSynchronizationObjectFromGpu2: {
      if (op == BC250_HOST_SignalSynchronizationObjectFromGpu2) {
         const D3DKMT_SIGNALSYNCHRONIZATIONOBJECTFROMGPU2 *sig =
            (const D3DKMT_SIGNALSYNCHRONIZATIONOBJECTFROMGPU2 *)arg;
         for (unsigned i = 0; i < m->fence_count; i++) {
            if (sig->ObjectCount > 0 && sig->MonitoredFenceValueArray[0] > m->fence_values[i])
               m->fence_values[i] = sig->MonitoredFenceValueArray[0];
         }
      }
      return STATUS_SUCCESS;
   }

   case BC250_HOST_SubmitCommand: {
      m->submit_calls++;
      if (arg) {
         m->last_cmd = *(const D3DKMT_SUBMITCOMMAND *)arg;
         m->last_had_cmd = true;
      }
      return STATUS_SUCCESS;
   }

   case BC250_HOST_SubmitCommandEx: {
      const struct bc250_host_submit_ex *ex = (const struct bc250_host_submit_ex *)arg;
      m->submit_ex_calls++;
      if (ex) {
         m->last_submit_ex = *ex;
         m->last_history_handle =
            (ex->history_buffer_count > 0 && ex->history_buffers) ? ex->history_buffers[0] : 0u;
         if (ex->submit) {
            m->last_cmd = *(const D3DKMT_SUBMITCOMMAND *)ex->submit;
            m->last_had_cmd = true;
         }
      }
      return STATUS_SUCCESS;
   }

   default:
      return STATUS_NOT_IMPLEMENTED;
   }
}

static struct radeon_info *
mock_query_info(struct radeon_winsys *_ws)
{
   struct radv_wddm2_winsys *ws = radv_wddm2_winsys(_ws);
   return &ws->gpu_info;
}

static struct radv_wddm2_winsys *
create_mock_winsys(struct mock_host *m, bool is_bc250)
{
   memset(m, 0, sizeof(*m));
   m->next_handle = 0x100u;
   m->next_va = RADV_WDDM2_HEAP_START;

   struct radv_wddm2_winsys *ws = calloc(1, sizeof(*ws));
   if (!ws)
      return NULL;

   ws->refcount = 1;
   ws->bc250 = is_bc250;
   ws->chain_ib = false;
   ws->adapter_h = 0x10u;
   ws->device_h = 0x20u;
   ws->paging_queue_h = 0x30u;
   ws->paging_fence_h = 0x34u;
   ws->bc250_gather_slots = 4;
   ws->bc250_progress_gpu = false;
   ws->host.sType = BC250_HOST_STYPE;
   ws->host.version = BC250_HOST_VERSION;
   ws->host.size = sizeof(ws->host);
   ws->host.identity = (void *)0xdeadbeef;
   ws->host.userdata = m;
   ws->host.dispatch = mock_dispatch;
   ws->gpu_info.gfx_level = GFX10;
   ws->gpu_info.family = CHIP_GFX1013;
   ws->gpu_info.pte_fragment_size = 0x200000;
   ws->gpu_info.gart_page_size = 4096;
   ws->gpu_info.ip[AMD_IP_GFX].num_queues = 1;
   ws->gpu_info.ip[AMD_IP_GFX].ib_pad_dw_mask = 7;
   ws->gpu_info.ip[AMD_IP_GFX].ib_alignment = 256;
   ws->gpu_info.ip[AMD_IP_COMPUTE].num_queues = 1;
   ws->gpu_info.ip[AMD_IP_COMPUTE].ib_pad_dw_mask = 7;
   ws->gpu_info.ip[AMD_IP_COMPUTE].ib_alignment = 256;
   ws->base.query_info = mock_query_info;
   ws->base.supports_wddm2_history_buffer = is_bc250 && (ws->host.dispatch != NULL);

   radv_winsys_bo_list_init(&ws->global_bo_list);
   radv_wddm2_bo_init_functions(ws);
   radv_wddm2_cs_init_functions(ws);
   return ws;
}

static void
destroy_mock_winsys(struct radv_wddm2_winsys *ws, struct mock_host *m)
{
   for (unsigned i = 0; i < m->alloc_count; i++)
      free(m->allocs[i].cpu_mem);
   free(ws);
}

static void
test_history_buffer_bo_creation_and_refusals(void)
{
   struct mock_host m;
   struct radv_wddm2_winsys *ws = create_mock_winsys(&m, true);
   CHECK(ws != NULL);
   if (!ws)
      return;

   /* 1. Valid history buffer allocation produces BC2A v4 + BC250_A_HISTORY_BUFFER + GTT + cached + CPU-visible. */
   struct radeon_winsys_bo *hbo = NULL;
   VkResult res = ws->base.buffer_create(
      &ws->base, 65536, 4096, RADEON_DOMAIN_GTT,
      RADEON_FLAG_CPU_ACCESS | RADEON_FLAG_NO_INTERPROCESS_SHARING | RADEON_FLAG_WDDM2_HISTORY_BUFFER,
      0, 0, NULL, &hbo);
   CHECK(res == VK_SUCCESS);
   CHECK(hbo != NULL);
   if (hbo) {
      struct radv_wddm2_bo *wbo = radv_wddm2_bo(hbo);
      CHECK(wbo->is_history_buffer);
      struct mock_alloc *a = mock_find_alloc(&m, wbo->base.handle);
      CHECK(a != NULL && a->has_blob);
      if (a && a->has_blob) {
         CHECK(a->blob.magic == BC250_ALLOC_MAGIC);
         CHECK(a->blob.version == BC250_ALLOC_VERSION_HISTORY_BUFFER);
         CHECK((a->blob.flags & BC250_A_HISTORY_BUFFER) != 0);
         CHECK((a->blob.flags & (BC250_A_SHARED | BC250_A_SCANOUT)) == 0);
         CHECK(a->blob.preferred_heap == BC250_HEAP_GTT);
         CHECK((a->blob.gem_flags & (1ull << 0)) != 0); /* AMDGPU_GEM_CREATE_CPU_ACCESS_REQUIRED */
         CHECK((a->blob.gem_flags & (1ull << 1)) == 0); /* AMDGPU_GEM_CREATE_NO_CPU_ACCESS clear */
         CHECK((a->blob.gem_flags & (1ull << 2)) == 0); /* AMDGPU_GEM_CREATE_CPU_GTT_USWC clear */
         CHECK(!a->create_shared);
      }
      ws->base.buffer_destroy(&ws->base, hbo);
   }

   /* 2. Even if RADEON_FLAG_GTT_WC is passed alongside WDDM2_HISTORY_BUFFER, USWC is cleared (cached GTT). */
   struct radeon_winsys_bo *hbo_wc = NULL;
   res = ws->base.buffer_create(
      &ws->base, 4096, 4096, RADEON_DOMAIN_GTT,
      RADEON_FLAG_CPU_ACCESS | RADEON_FLAG_GTT_WC | RADEON_FLAG_NO_INTERPROCESS_SHARING |
         RADEON_FLAG_WDDM2_HISTORY_BUFFER,
      0, 0, NULL, &hbo_wc);
   CHECK(res == VK_SUCCESS && hbo_wc != NULL);
   if (hbo_wc) {
      struct mock_alloc *a = mock_find_alloc(&m, radv_wddm2_bo(hbo_wc)->base.handle);
      CHECK(a && (a->blob.gem_flags & (1ull << 2)) == 0);
      ws->base.buffer_destroy(&ws->base, hbo_wc);
   }

   /* 3. Refusal: shared (no RADEON_FLAG_NO_INTERPROCESS_SHARING). */
   struct radeon_winsys_bo *bad = NULL;
   res = ws->base.buffer_create(&ws->base, 4096, 4096, RADEON_DOMAIN_GTT,
                                RADEON_FLAG_CPU_ACCESS | RADEON_FLAG_WDDM2_HISTORY_BUFFER, 0, 0, NULL, &bad);
   CHECK(res != VK_SUCCESS && bad == NULL);

   /* 4. Refusal: non-host-visible (RADEON_FLAG_NO_CPU_ACCESS or missing RADEON_FLAG_CPU_ACCESS). */
   res = ws->base.buffer_create(
      &ws->base, 4096, 4096, RADEON_DOMAIN_GTT,
      RADEON_FLAG_NO_CPU_ACCESS | RADEON_FLAG_NO_INTERPROCESS_SHARING | RADEON_FLAG_WDDM2_HISTORY_BUFFER,
      0, 0, NULL, &bad);
   CHECK(res != VK_SUCCESS && bad == NULL);

   res = ws->base.buffer_create(
      &ws->base, 4096, 4096, RADEON_DOMAIN_GTT,
      RADEON_FLAG_NO_INTERPROCESS_SHARING | RADEON_FLAG_WDDM2_HISTORY_BUFFER, 0, 0, NULL, &bad);
   CHECK(res != VK_SUCCESS && bad == NULL);

   /* 5. Ordinary BO without RADEON_FLAG_WDDM2_HISTORY_BUFFER stays BC2A v2 and is_history_buffer == false. */
   struct radeon_winsys_bo *plain = NULL;
   res = ws->base.buffer_create(&ws->base, 4096, 4096, RADEON_DOMAIN_GTT,
                                RADEON_FLAG_CPU_ACCESS | RADEON_FLAG_NO_INTERPROCESS_SHARING, 0, 0, NULL, &plain);
   CHECK(res == VK_SUCCESS && plain != NULL);
   if (plain) {
      struct radv_wddm2_bo *wbo = radv_wddm2_bo(plain);
      CHECK(!wbo->is_history_buffer);
      struct mock_alloc *a = mock_find_alloc(&m, wbo->base.handle);
      CHECK(a && a->has_blob && a->blob.version == 2u && (a->blob.flags & BC250_A_HISTORY_BUFFER) == 0);
      ws->base.buffer_destroy(&ws->base, plain);
   }

   destroy_mock_winsys(ws, &m);

   /* 6. Refusal on non-BC250 winsys. */
   struct radv_wddm2_winsys *ws_other = create_mock_winsys(&m, false);
   CHECK(ws_other != NULL);
   if (ws_other) {
      res = ws_other->base.buffer_create(
         &ws_other->base, 4096, 4096, RADEON_DOMAIN_GTT,
         RADEON_FLAG_CPU_ACCESS | RADEON_FLAG_NO_INTERPROCESS_SHARING | RADEON_FLAG_WDDM2_HISTORY_BUFFER,
         0, 0, NULL, &bad);
      CHECK(res != VK_SUCCESS && bad == NULL);
      destroy_mock_winsys(ws_other, &m);
   }

   printf("ok  test_history_buffer_bo_creation_and_refusals\n");
}

static void
test_submit_command_ex_and_r3_refusals(void)
{
   struct mock_host m;
   struct radv_wddm2_winsys *ws = create_mock_winsys(&m, true);
   CHECK(ws != NULL);
   if (!ws)
      return;

   struct radeon_winsys_ctx *ctx = NULL;
   VkResult res = ws->base.ctx_create(&ws->base, RADEON_CTX_PRIORITY_MEDIUM, &ctx);
   CHECK(res == VK_SUCCESS && ctx != NULL);

   struct ac_cmdbuf *cs = ws->base.cs_create(&ws->base, AMD_IP_GFX, false);
   CHECK(cs != NULL);
   /* Emit 8 NOP dwords so the CS is non-empty and IB-padded. */
   cs->reserved_dw = 8u;
   for (unsigned i = 0; i < 8; i++)
      cs->buf[cs->cdw++] = 0xffff1000u;
   res = ws->base.cs_finalize(cs);
   CHECK(res == VK_SUCCESS);

   struct radeon_winsys_bo *hist_bo = NULL;
   res = ws->base.buffer_create(
      &ws->base, 65536, 4096, RADEON_DOMAIN_GTT,
      RADEON_FLAG_CPU_ACCESS | RADEON_FLAG_NO_INTERPROCESS_SHARING | RADEON_FLAG_WDDM2_HISTORY_BUFFER,
      0, 0, NULL, &hist_bo);
   CHECK(res == VK_SUCCESS && hist_bo != NULL);

   struct radeon_winsys_bo *plain_bo = NULL;
   res = ws->base.buffer_create(&ws->base, 65536, 4096, RADEON_DOMAIN_GTT,
                                RADEON_FLAG_CPU_ACCESS | RADEON_FLAG_NO_INTERPROCESS_SHARING, 0, 0, NULL,
                                &plain_bo);
   CHECK(res == VK_SUCCESS && plain_bo != NULL);

   /* 1. Unannotated submit dispatches ordinary BC250_HOST_SubmitCommand (34u). */
   struct ac_cmdbuf *cs_arr[1] = { cs };
   struct radv_winsys_submit_info submit = {
      .ip_type = AMD_IP_GFX,
      .queue_index = 0,
      .cs_count = 1,
      .cs_array = cs_arr,
   };
   res = ws->base.cs_submit(ctx, &submit, 0, NULL, 0, NULL);
   CHECK(res == VK_SUCCESS);
   CHECK(m.submit_calls == 1);
   CHECK(m.submit_ex_calls == 0);
   CHECK(ws->submit_stats.markers_submitted == 0);
   CHECK(ws->submit_stats.markers_refused == 0);

   /* 2. Annotated submit dispatches BC250_HOST_SubmitCommandEx (45u) with exact fields. */
   uint32_t seq_low[2] = { 10u, 11u };
   uint32_t header_seq = 0u;
   struct bc250_host_submit_batched_marker batched[1] = {
      {
         .rt_command_list = (void *)0x12340000,
         .completed_seq_low = seq_low,
         .first_api_seq_high = 0u,
         .completed_seq_low_size = sizeof(seq_low),
      },
   };
   struct radv_winsys_submit_markers markers = {
      .marker_log_type = 3u, /* D3DDDIMLT_BATCHED */
      .batched_marker_count = 1u,
      .batched_markers = batched,
      .history_bo = hist_bo,
      .history_header_seq = &header_seq,
   };
   submit.bc250_markers = &markers;
   res = ws->base.cs_submit(ctx, &submit, 0, NULL, 0, NULL);
   CHECK(res == VK_SUCCESS);
   CHECK(m.submit_calls == 1);
   CHECK(m.submit_ex_calls == 1);
   CHECK(m.last_submit_ex.version == BC250_HOST_SUBMIT_EX_VERSION);
   CHECK(m.last_submit_ex.size == sizeof(struct bc250_host_submit_ex));
   CHECK(m.last_submit_ex.submit != NULL);
   CHECK(m.last_submit_ex.marker_log_type == 3u);
   CHECK(m.last_submit_ex.batched_marker_count == 1u);
   CHECK(m.last_submit_ex.batched_markers == batched);
   CHECK(m.last_submit_ex.history_buffer_count == 1u);
   CHECK(m.last_history_handle == hist_bo->handle);
   CHECK(m.last_submit_ex.history_header_seq == &header_seq);
   CHECK(m.last_submit_ex.reserved == 0u);
   CHECK(ws->submit_stats.markers_submitted == 1);
   CHECK(ws->submit_stats.markers_refused == 0);

   /* 3. R3 refusal: non-history BO passed as history_bo refuses annotation and falls back to SubmitCommand. */
   markers.history_bo = plain_bo;
   res = ws->base.cs_submit(ctx, &submit, 0, NULL, 0, NULL);
   CHECK(res == VK_SUCCESS);
   CHECK(m.submit_calls == 2);
   CHECK(m.submit_ex_calls == 1);
   CHECK(ws->submit_stats.markers_submitted == 1);
   CHECK(ws->submit_stats.markers_refused == 1);

   /* 4. R3 refusal: multi-CS oversize IB1 (> 0xFFFFF dwords, split across multiple parts by BD-564)
    * refuses annotation and never calls SubmitCommandEx, while completing via plain SubmitCommand parts.
    * Pack 65 copies of a valid 16384-dword (64 KiB) IB marked calls_ib2=true so every IB fits in
    * its BO (bc250_ib_bytes succeeds) while total packed IB1 dwords = 65 * 16384 + progress > 0xFFFFF. */
   markers.history_bo = hist_bo;
   struct ac_cmdbuf *big_cs = ws->base.cs_create(&ws->base, AMD_IP_GFX, false);
   CHECK(big_cs != NULL);
   if (big_cs) {
      struct radv_winsys_cs *bwcs = radv_winsys_cs(big_cs);
      big_cs->reserved_dw = big_cs->max_dw;
      for (unsigned i = 0; i < 16384; i++) {
         if (big_cs->cdw >= big_cs->max_dw) {
            ws->base.cs_grow(big_cs, 16384 - i);
            big_cs->reserved_dw = big_cs->max_dw;
         }
         big_cs->buf[big_cs->cdw++] = 0xffff1000u;
      }
      CHECK(ws->base.cs_finalize(big_cs) == VK_SUCCESS);
      bwcs->calls_ib2 = true;

      struct ac_cmdbuf *big_arr[65];
      for (unsigned i = 0; i < 65; i++)
         big_arr[i] = big_cs;
      struct radv_winsys_submit_info big_submit = {
         .ip_type = AMD_IP_GFX,
         .queue_index = 0,
         .cs_count = 65,
         .cs_array = big_arr,
         .bc250_markers = &markers,
      };
      const unsigned prev_submit_calls = m.submit_calls;
      res = ws->base.cs_submit(ctx, &big_submit, 0, NULL, 0, NULL);
      CHECK(res == VK_SUCCESS);
      CHECK(m.submit_calls == prev_submit_calls + 2);
      CHECK(m.submit_ex_calls == 1);
      CHECK(ws->submit_stats.markers_refused == 2);
      ws->base.cs_destroy(big_cs);
   }

   /* 5. Empty submit (cs_count == 0) and empty-IB submit (n == 0 && !gpu_progress) with markers
    *    attached both refuse cleanly and count the refusal without calling SubmitCommandEx. */
   struct radv_winsys_submit_info empty_submit = {
      .ip_type = AMD_IP_GFX,
      .queue_index = 0,
      .cs_count = 0,
      .cs_array = NULL,
      .bc250_markers = &markers,
   };
   res = ws->base.cs_submit(ctx, &empty_submit, 0, NULL, 0, NULL);
   CHECK(res == VK_SUCCESS);
   CHECK(m.submit_ex_calls == 1);
   CHECK(ws->submit_stats.markers_refused == 3);

   struct ac_cmdbuf *empty_cs = ws->base.cs_create(&ws->base, AMD_IP_GFX, false);
   CHECK(empty_cs != NULL);
   if (empty_cs) {
      struct radv_wddm2_queue *gfx_q = &radv_wddm2_ctx(ctx)->per_ip[AMD_IP_GFX].queue;
      uint64_t saved_progress_va = gfx_q->bc250_progress_va;
      gfx_q->bc250_progress_va = 0;
      struct ac_cmdbuf *empty_arr[1] = { empty_cs };
      struct radv_winsys_submit_info empty_ib_submit = {
         .ip_type = AMD_IP_GFX,
         .queue_index = 0,
         .cs_count = 1,
         .cs_array = empty_arr,
         .bc250_markers = &markers,
      };
      res = ws->base.cs_submit(ctx, &empty_ib_submit, 0, NULL, 0, NULL);
      gfx_q->bc250_progress_va = saved_progress_va;
      CHECK(res == VK_SUCCESS);
      CHECK(m.submit_ex_calls == 1);
      CHECK(ws->submit_stats.markers_refused == 4);
      ws->base.cs_destroy(empty_cs);
   }

   /* 6. BD-577 compute-queue DGC + GPU progress tail with BD-506 markers:
    *    - Single compute DGC CS + progress-only tail attaches markers cleanly to Part 0 (SubmitCommandEx),
    *      while Part 1 (progress-only tail) dispatches via ordinary SubmitCommand.
    *    - Multiple compute DGC CSes (2 CS parts + progress tail) refuse markers with split-submit. */
   ws->chain_ib = true;
   struct ac_cmdbuf *dgc_cs = ws->base.cs_create(&ws->base, AMD_IP_COMPUTE, false);
   CHECK(dgc_cs != NULL);
   if (dgc_cs) {
      dgc_cs->reserved_dw = 64u;
      ws->base.cs_chain_dgc_ib(dgc_cs, 0x500000000ull, 32u, 0x500001000ull, false);
      CHECK(ws->base.cs_finalize(dgc_cs) == VK_SUCCESS);

      struct ac_cmdbuf *dgc_one[1] = { dgc_cs };
      struct radv_winsys_submit_info dgc_submit = {
         .ip_type = AMD_IP_COMPUTE,
         .queue_index = 0,
         .cs_count = 1,
         .cs_array = dgc_one,
         .bc250_markers = &markers,
      };
      const unsigned sub_before = m.submit_calls;
      res = ws->base.cs_submit(ctx, &dgc_submit, 0, NULL, 0, NULL);
      CHECK(res == VK_SUCCESS);
      CHECK(m.submit_ex_calls == 2);
      CHECK(m.submit_calls == sub_before + 1);
      CHECK(ws->submit_stats.markers_submitted == 2);
      CHECK(ws->submit_stats.markers_refused == 4);

      struct ac_cmdbuf *dgc_two[2] = { dgc_cs, dgc_cs };
      dgc_submit.cs_count = 2;
      dgc_submit.cs_array = dgc_two;
      const unsigned sub_before2 = m.submit_calls;
      res = ws->base.cs_submit(ctx, &dgc_submit, 0, NULL, 0, NULL);
      CHECK(res == VK_SUCCESS);
      CHECK(m.submit_ex_calls == 2);
      CHECK(m.submit_calls == sub_before2 + 3);
      CHECK(ws->submit_stats.markers_submitted == 2);
      CHECK(ws->submit_stats.markers_refused == 5);
      ws->base.cs_destroy(dgc_cs);
   }

   ws->base.cs_destroy(cs);
   ws->base.buffer_destroy(&ws->base, plain_bo);
   ws->base.buffer_destroy(&ws->base, hist_bo);
   ws->base.ctx_destroy(ctx);
   destroy_mock_winsys(ws, &m);

   printf("ok  test_submit_command_ex_and_r3_refusals\n");
}

static void
test_queue_r2_and_support_queries(void)
{
   struct radv_physical_device *pdev = calloc(1, sizeof(*pdev));
   struct radv_device *device = calloc(1, sizeof(*device));
   struct radeon_winsys *fake_ws = calloc(1, sizeof(*fake_ws));
   struct radv_device_memory *mem = calloc(1, sizeof(*mem));
   struct radeon_winsys_bo *fake_bo = calloc(1, sizeof(*fake_bo));
   CHECK(pdev && device && fake_ws && mem && fake_bo);
   if (!pdev || !device || !fake_ws || !mem || !fake_bo)
      return;

   pdev->ws = fake_ws;
   pdev->info.gfx_level = GFX10;
   pdev->info.family = CHIP_GFX1013;
   device->vk.physical = &pdev->vk;
   device->ws = fake_ws;
   mem->bo = fake_bo;

   /* 1. Query proc lookup via radv_GetDeviceProcAddr and radv_GetInstanceProcAddr. */
   PFN_bc250_query_history_buffer_support q_dev =
      (PFN_bc250_query_history_buffer_support)radv_GetDeviceProcAddr(radv_device_to_handle(device),
                                                                     BC250_HISTORY_BUFFER_SUPPORT_QUERY_NAME);
   PFN_bc250_query_physical_device_history_buffer_support q_pdev =
      (PFN_bc250_query_physical_device_history_buffer_support)radv_GetInstanceProcAddr(
         VK_NULL_HANDLE, BC250_PHYSICAL_DEVICE_HISTORY_BUFFER_SUPPORT_QUERY_NAME);
   CHECK(q_dev != NULL);
   CHECK(q_pdev != NULL);

   if (q_dev && q_pdev) {
      struct bc250_history_buffer_support out;

      /* Hosted WDDM2 + GFX10/GFX10.3/GFX11/GFX12 -> supported == 1. */
      const enum amd_gfx_level supported_levels[] = { GFX10, GFX10_3, GFX11, GFX12 };
      fake_ws->supports_wddm2_history_buffer = true;
      for (unsigned i = 0; i < ARRAY_SIZE(supported_levels); i++) {
         pdev->info.gfx_level = supported_levels[i];

         memset(&out, 0, sizeof(out));
         out.revision = BC250_HISTORY_BUFFER_SUPPORT_REVISION;
         out.size = sizeof(out);
         CHECK(q_dev(radv_device_to_handle(device), &out) == VK_SUCCESS);
         CHECK(out.supported == 1u && out.reserved == 0u);

         memset(&out, 0, sizeof(out));
         out.revision = BC250_HISTORY_BUFFER_SUPPORT_REVISION;
         out.size = sizeof(out);
         CHECK(q_pdev(radv_physical_device_to_handle(pdev), &out) == VK_SUCCESS);
         CHECK(out.supported == 1u && out.reserved == 0u);
      }

      /* Hosted WDDM2 + GFX9 (Raven/Raven2) -> supported == 0. */
      pdev->info.gfx_level = GFX9;
      memset(&out, 0, sizeof(out));
      out.revision = BC250_HISTORY_BUFFER_SUPPORT_REVISION;
      out.size = sizeof(out);
      CHECK(q_dev(radv_device_to_handle(device), &out) == VK_SUCCESS);
      CHECK(out.supported == 0u);

      memset(&out, 0, sizeof(out));
      out.revision = BC250_HISTORY_BUFFER_SUPPORT_REVISION;
      out.size = sizeof(out);
      CHECK(q_pdev(radv_physical_device_to_handle(pdev), &out) == VK_SUCCESS);
      CHECK(out.supported == 0u);

      /* Non-hosted + GFX10 -> supported == 0. */
      pdev->info.gfx_level = GFX10;
      fake_ws->supports_wddm2_history_buffer = false;
      memset(&out, 0, sizeof(out));
      out.revision = BC250_HISTORY_BUFFER_SUPPORT_REVISION;
      out.size = sizeof(out);
      CHECK(q_dev(radv_device_to_handle(device), &out) == VK_SUCCESS);
      CHECK(out.supported == 0u);

      /* Bad revision / size -> VK_ERROR_INITIALIZATION_FAILED. */
      out.revision = 99u;
      CHECK(q_dev(radv_device_to_handle(device), &out) == VK_ERROR_INITIALIZATION_FAILED);
      out.revision = BC250_HISTORY_BUFFER_SUPPORT_REVISION;
      out.size = 4u;
      CHECK(q_pdev(radv_physical_device_to_handle(pdev), &out) == VK_ERROR_INITIALIZATION_FAILED);
   }

   /* 2. Queue R2 preparation and refusal. */
   fake_ws->supports_wddm2_history_buffer = true;
   uint32_t seq_low[1] = { 7u };
   uint32_t header_seq = 0u;
   struct bc250_host_submit_batched_marker bm = {
      .rt_command_list = (void *)0x55550000,
      .completed_seq_low = seq_low,
      .first_api_seq_high = 0u,
      .completed_seq_low_size = sizeof(seq_low),
   };
   struct bc250_submit_markers_info info = {
      .sType = BC250_SUBMIT_MARKERS_STYPE,
      .pNext = NULL,
      .version = BC250_SUBMIT_MARKERS_VERSION,
      .size = sizeof(info),
      .marker_log_type = 3u,
      .batched_marker_count = 1u,
      .batched_markers = &bm,
      .history_memory = radv_device_memory_to_handle(mem),
      .history_header_seq = &header_seq,
   };
   struct radv_winsys_submit_markers storage;

   /* Single cs_submit (will_split == false): admitted. */
   const struct radv_winsys_submit_markers *prepared =
      radv_queue_prepare_submit_markers(device, &info, false, &storage);
   CHECK(prepared == &storage);
   if (prepared) {
      CHECK(prepared->marker_log_type == 3u);
      CHECK(prepared->batched_marker_count == 1u);
      CHECK(prepared->batched_markers == &bm);
      CHECK(prepared->history_bo == fake_bo);
      CHECK(prepared->history_header_seq == &header_seq);
   }

   /* R2 refusal: will_split == true (fault detection) -> refused cleanly (NULL). */
   CHECK(radv_queue_prepare_submit_markers(device, &info, true, &storage) == NULL);

   /* Per-IP refusal: GFX9 (Raven/Raven2) refuses marker preparation even if winsys flag is set. */
   pdev->info.gfx_level = GFX9;
   CHECK(radv_queue_prepare_submit_markers(device, &info, false, &storage) == NULL);
   pdev->info.gfx_level = GFX10;

   /* Invalid version / missing BO -> refused cleanly (NULL). */
   info.version = 99u;
   CHECK(radv_queue_prepare_submit_markers(device, &info, false, &storage) == NULL);
   info.version = BC250_SUBMIT_MARKERS_VERSION;
   mem->bo = NULL;
   CHECK(radv_queue_prepare_submit_markers(device, &info, false, &storage) == NULL);

   /* 3. vk_common_QueueSubmit2 submit_mode safety: only preserve pNext when both device and queue
    *    are VK_QUEUE_SUBMIT_MODE_IMMEDIATE (never under VK_QUEUE_SUBMIT_MODE_THREADED_ON_DEMAND). */
   struct vk_queue fake_queue;
   memset(&fake_queue, 0, sizeof(fake_queue));
   device->vk.alloc = *vk_default_allocator();
   fake_queue.base.device = &device->vk;
   fake_queue.submit.mode = VK_QUEUE_SUBMIT_MODE_IMMEDIATE;
   fake_queue.driver_submit = spy_driver_submit;

   VkSubmitInfo2 s2 = {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
      .pNext = &info,
   };

   spy_driver_submit_calls = 0;
   spy_last_submit_markers = NULL;
   device->vk.submit_mode = VK_QUEUE_SUBMIT_MODE_IMMEDIATE;
   CHECK(vk_common_QueueSubmit2(vk_queue_to_handle(&fake_queue), 1, &s2, VK_NULL_HANDLE) == VK_SUCCESS);
   CHECK(spy_driver_submit_calls == 1);
   CHECK(spy_last_submit_markers == &info);

   spy_driver_submit_calls = 0;
   spy_last_submit_markers = (const void *)0x1;
   device->vk.submit_mode = VK_QUEUE_SUBMIT_MODE_THREADED_ON_DEMAND;
   CHECK(vk_common_QueueSubmit2(vk_queue_to_handle(&fake_queue), 1, &s2, VK_NULL_HANDLE) == VK_SUCCESS);
   CHECK(spy_driver_submit_calls == 1);
   CHECK(spy_last_submit_markers == NULL);

   free(fake_bo);
   free(mem);
   free(fake_ws);
   free(device);
   free(pdev);

   printf("ok  test_queue_r2_and_support_queries\n");
}

static void
test_alloc_memory_pnext_history_buffer(void)
{
   struct mock_host m;
   struct radv_wddm2_winsys *ws = create_mock_winsys(&m, true);
   struct radv_instance *instance = calloc(1, sizeof(*instance));
   struct radv_physical_device *pdev = calloc(1, sizeof(*pdev));
   struct radv_device *device = calloc(1, sizeof(*device));
   CHECK(ws && instance && pdev && device);
   if (!ws || !instance || !pdev || !device)
      return;

   instance->vk.alloc = *vk_default_allocator();
   list_inithead(&instance->vk.debug_utils.callbacks);
   list_inithead(&instance->vk.debug_utils.instance_callbacks);
   mtx_init(&instance->vk.debug_utils.callbacks_mutex, mtx_plain);
   pdev->vk.instance = &instance->vk;
   pdev->ws = &ws->base;
   pdev->info = ws->gpu_info;
   pdev->info.max_alignment = 4096;
   pdev->memory_properties.memoryHeapCount = 2;
   pdev->memory_properties.memoryHeaps[0].size = 256ull << 20;
   pdev->memory_properties.memoryHeaps[1].size = 256ull << 20;
   pdev->memory_properties.memoryTypeCount = 2;
   /* Type 0: host-visible cached GTT */
   pdev->memory_properties.memoryTypes[0].heapIndex = 0;
   pdev->memory_properties.memoryTypes[0].propertyFlags =
      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
      VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
   pdev->memory_domains[0] = RADEON_DOMAIN_GTT;
   pdev->memory_flags[0] = RADEON_FLAG_CPU_ACCESS;
   /* Type 1: device-local non-host-visible VRAM */
   pdev->memory_properties.memoryTypes[1].heapIndex = 1;
   pdev->memory_properties.memoryTypes[1].propertyFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
   pdev->memory_domains[1] = RADEON_DOMAIN_VRAM;
   pdev->memory_flags[1] = RADEON_FLAG_NO_CPU_ACCESS;

   device->vk.base.device = &device->vk;
   device->vk.physical = &pdev->vk;
   device->vk.alloc = *vk_default_allocator();
   device->ws = &ws->base;

   /* 1. Valid BC250_HISTORY_BUFFER_MEMORY_STYPE on host-visible type 0 succeeds with is_history_buffer=true. */
   struct bc250_history_buffer_memory_info hinfo = {
      .sType = BC250_HISTORY_BUFFER_MEMORY_STYPE,
      .pNext = NULL,
      .version = BC250_HISTORY_BUFFER_MEMORY_VERSION,
      .size = sizeof(hinfo),
   };
   VkMemoryAllocateInfo ainfo = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .pNext = &hinfo,
      .allocationSize = 65536,
      .memoryTypeIndex = 0,
   };
   VkDeviceMemory vk_mem = VK_NULL_HANDLE;
   CHECK(radv_alloc_memory(device, &ainfo, NULL, &vk_mem, false) == VK_SUCCESS);
   CHECK(vk_mem != VK_NULL_HANDLE);
   if (vk_mem != VK_NULL_HANDLE) {
      struct radv_device_memory *mem = radv_device_memory_from_handle(vk_mem);
      CHECK(mem->bo != NULL && radv_wddm2_bo(mem->bo)->is_history_buffer);
      struct mock_alloc *a = mock_find_alloc(&m, mem->bo->handle);
      CHECK(a && a->has_blob && a->blob.version == BC250_ALLOC_VERSION_HISTORY_BUFFER &&
            (a->blob.flags & BC250_A_HISTORY_BUFFER) != 0);
      radv_free_memory(device, NULL, mem);
   }

   /* 2. Bad version / bad size / duplicate pNext -> VK_ERROR_INITIALIZATION_FAILED. */
   hinfo.version = 2u;
   CHECK(radv_alloc_memory(device, &ainfo, NULL, &vk_mem, false) == VK_ERROR_INITIALIZATION_FAILED);
   hinfo.version = BC250_HISTORY_BUFFER_MEMORY_VERSION;
   hinfo.size = 8u;
   CHECK(radv_alloc_memory(device, &ainfo, NULL, &vk_mem, false) == VK_ERROR_INITIALIZATION_FAILED);
   hinfo.size = sizeof(hinfo);

   struct bc250_history_buffer_memory_info dup = hinfo;
   hinfo.pNext = &dup;
   CHECK(radv_alloc_memory(device, &ainfo, NULL, &vk_mem, false) == VK_ERROR_INITIALIZATION_FAILED);
   hinfo.pNext = NULL;

   /* 3. Non-host-visible memory type -> VK_ERROR_FEATURE_NOT_PRESENT. */
   ainfo.memoryTypeIndex = 1;
   CHECK(radv_alloc_memory(device, &ainfo, NULL, &vk_mem, false) == VK_ERROR_FEATURE_NOT_PRESENT);
   ainfo.memoryTypeIndex = 0;

   /* 4. Combined with export or WSI/scanout -> VK_ERROR_FEATURE_NOT_PRESENT. */
   VkExportMemoryAllocateInfo exp_info = {
      .sType = VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO,
      .pNext = NULL,
      .handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_BIT,
   };
   hinfo.pNext = &exp_info;
   CHECK(radv_alloc_memory(device, &ainfo, NULL, &vk_mem, false) == VK_ERROR_FEATURE_NOT_PRESENT);

   struct wsi_memory_allocate_info wsi_info = {
      .sType = VK_STRUCTURE_TYPE_WSI_MEMORY_ALLOCATE_INFO_MESA,
      .pNext = NULL,
   };
   hinfo.pNext = &wsi_info;
   CHECK(radv_alloc_memory(device, &ainfo, NULL, &vk_mem, false) == VK_ERROR_FEATURE_NOT_PRESENT);
   hinfo.pNext = NULL;

   /* 5. GFX9 (Raven/Raven2) per-IP gate refuses history-buffer allocation even if winsys flag is set. */
   pdev->info.gfx_level = GFX9;
   CHECK(radv_alloc_memory(device, &ainfo, NULL, &vk_mem, false) == VK_ERROR_FEATURE_NOT_PRESENT);
   pdev->info.gfx_level = GFX10;

   /* 6. Unsupported winsys -> VK_ERROR_FEATURE_NOT_PRESENT. */
   ws->base.supports_wddm2_history_buffer = false;
   CHECK(radv_alloc_memory(device, &ainfo, NULL, &vk_mem, false) == VK_ERROR_FEATURE_NOT_PRESENT);

   free(device);
   free(pdev);
   free(instance);
   destroy_mock_winsys(ws, &m);

   printf("ok  test_alloc_memory_pnext_history_buffer\n");
}

int
main(void)
{
   test_history_buffer_bo_creation_and_refusals();
   test_alloc_memory_pnext_history_buffer();
   test_submit_command_ex_and_r3_refusals();
   test_queue_r2_and_support_queries();

   if (failures) {
      fprintf(stderr, "radv_wddm2_history_buffer_test: %u/%u checks failed\n", failures, checks);
      return 1;
   }
   printf("radv_wddm2_history_buffer_test: %u checks passed\n", checks);
   return 0;
}
