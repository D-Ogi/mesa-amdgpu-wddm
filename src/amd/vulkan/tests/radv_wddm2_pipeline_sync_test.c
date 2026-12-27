/* SPDX-License-Identifier: MIT */
/* Host unit tests for Zero-KMD Design B Part 1 (per-VkQueue inter-submit pipeline sync):
 * 1. Capability query (bc250QueryPipelineSyncSupport): GFX11/GFX11.5 + bc250_progress_gpu -> 1;
 *    GFX10 default -> 0 (lab-only BC250_PIPELINE_SYNC_GFX10=1 override -> 1); GFX9/GFX12 -> 0;
 *    bc250_progress_gpu=false -> 0; bc250_ib_dwords_cap!=0 -> 0; non-bc250 / non-WDDM2 -> 0.
 * 2. Per-queue opt-in (bc250SetQueuePipelineSync): GFX and Compute succeed; Transfer/Sparse/Video/
 *    Emulated/Unsupported fail closed; non-opted-in sibling queue emits ZERO head WAIT_REG_MEM.
 * 3. First submit (pending == 0): emits ZERO head WAIT_REG_MEM, tail progress at slot +0, pending -> 1.
 * 4. Busy back-to-back submit (observed == 0 < pending == 1) on GFX and Compute: emits 8-DW head
 *    WAIT_REG_MEM at entries[0] strictly BEFORE initial_preamble_cs, FUNCTION=EQUAL(3),
 *    ENGINE=PFP(1) on GFX and ME(0) on Compute, CACHE_POLICY=BYPASS(3u<<25), exact 64-bit
 *    bc250_progress_va, low 32-bit ref, mask 0xFFFFFFFF, poll 4, sharing ONE 4 KiB gather slot
 *    (head_va + 32 == tail_va, 0 extra gather BOs).
 * 5. Idle fast-path elision (observed >= pending): emits ZERO head WAIT_REG_MEM (0 DW) while
 *    preserving cross-queue waits[] untouched.
 * 6. 32-bit wraparound boundary (0xFFFFFFFF, 0x100000000, 0x100000001): FUNCTION=EQUAL with low
 *    32-bit ref 0xFFFFFFFF, 0x00000000, 0x00000001 (never GEQUAL).
 * 7. Multi-batch split (>14 unchainable IBs, plus exact 15-IB boundary) and legacy single-IB1 /
 *    split-gather paths: head WAIT_REG_MEM ONLY on batch 0 entries[0], tail progress ONLY on final
 *    batch entries[last], never overflows BC250_SUBMIT_MAX_IBS.
 * 8. Gang submit (GFX + ACE): head wait emitted on GFX batch 0 before initial_preamble_cs and
 *    leader_pre_cs, never on ACE.
 * 9. Pre-commit failure, commit failure (radv_wddm2_progress_repair -> bc250_progress_repaired),
 *    VK_ERROR_DEVICE_LOST, and defensive WDDM wait fallback when bc250_progress_va == 0.
 * 10. GFX10 (gfx1013) initial_preamble_cs sets AC_BARRIER_PFP_SYNC_ME (ENGINE_SEL=PFP in
 *     PKT3_ACQUIRE_MEM, 0 extra packets).
 */
#undef VK_USE_PLATFORM_WAYLAND_KHR
#undef VK_USE_PLATFORM_XLIB_KHR
#undef VK_USE_PLATFORM_XLIB_XRANDR_EXT

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ac_barrier.h"
#include "ac_cmdbuf.h"
#include "sid.h"
#include "radv_bc250_pipeline_sync.h"
#include "radv_device.h"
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
#include "vk_wddm2_monitored_fence.h"

extern VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL vk_icdGetInstanceProcAddr(VkInstance instance, const char *pName);

static unsigned checks, failures;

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
};

struct mock_submit_record {
   uint32_t context_h;
   uint64_t commands;
   uint32_t command_length;
   struct bc250_submit_blob blob;
   bool has_blob;
};

struct mock_wait_record {
   uint32_t context_h;
   uint32_t object_count;
   uint32_t handles[8];
   uint64_t values[8];
};

struct mock_host {
   uint32_t next_handle;
   uint64_t next_va;
   struct mock_alloc allocs[128];
   unsigned alloc_count;
   uint64_t fence_values[32];
   uint64_t fence_gpu_vas[32];
   uint32_t fence_handles[32];
   unsigned fence_count;

   unsigned submit_calls;
   struct mock_submit_record submits[32];
   unsigned submit_rec_count;

   unsigned wait_calls;
   struct mock_wait_record waits[16];
   unsigned wait_rec_count;

   unsigned signal_calls;
   unsigned fail_after_submits;
   unsigned fail_next_submits;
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

static const uint32_t *
mock_va_to_cpu(const struct mock_host *m, uint64_t va, uint32_t bytes)
{
   for (unsigned i = 0; i < m->alloc_count; i++) {
      const struct mock_alloc *a = &m->allocs[i];
      if (a->cpu_mem && va >= a->va && va - a->va <= a->size && bytes <= a->size - (va - a->va))
         return (const uint32_t *)((const uint8_t *)a->cpu_mem + (va - a->va));
   }
   return NULL;
}

static void
mock_reset_records(struct mock_host *m)
{
   m->submit_rec_count = 0;
   m->wait_rec_count = 0;
}

static int32_t
mock_dispatch(void *userdata, uint32_t op, void *arg)
{
   struct mock_host *m = (struct mock_host *)userdata;

   switch (op) {
   case BC250_HOST_CHECK_STATUS:
   case BC250_HOST_PUBLISH_PROGRESS:
   case BC250_HOST_REPORT_LOST:
      return STATUS_SUCCESS;

   case BC250_HOST_CreateAllocation2: {
      D3DKMT_CREATEALLOCATION *ca = (D3DKMT_CREATEALLOCATION *)arg;
      if (m->alloc_count >= ARRAY_SIZE(m->allocs))
         return STATUS_NO_MEMORY;
      struct mock_alloc *a = &m->allocs[m->alloc_count++];
      memset(a, 0, sizeof(*a));
      a->handle = ++m->next_handle;
      if (ca->pAllocationInfo2 && ca->pAllocationInfo2[0].PrivateDriverDataSize == sizeof(struct bc250_alloc_blob)) {
         memcpy(&a->blob, ca->pAllocationInfo2[0].pPrivateDriverData, sizeof(a->blob));
         a->size = a->blob.alloc_size;
      } else {
         a->size = 65536;
      }
      a->cpu_mem = calloc(1, (size_t)MAX2(a->size, 4096ull));
      if (!a->cpu_mem)
         return STATUS_NO_MEMORY;
      ca->pAllocationInfo2[0].hAllocation = a->handle;
      return STATUS_SUCCESS;
   }

   case BC250_HOST_DestroyAllocation2:
   case BC250_HOST_FreeGpuVirtualAddress:
   case BC250_HOST_MakeResident:
   case BC250_HOST_Evict:
   case BC250_HOST_Unlock2:
   case BC250_HOST_DestroyContext:
   case BC250_HOST_DestroySynchronizationObject:
   case BC250_HOST_WaitForSynchronizationObjectFromCpu:
   case BC250_HOST_SignalSynchronizationObjectFromCpu:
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

   case BC250_HOST_Lock2: {
      D3DKMT_LOCK2 *lk = (D3DKMT_LOCK2 *)arg;
      struct mock_alloc *a = mock_find_alloc(m, lk->hAllocation);
      if (!a || !a->cpu_mem)
         return STATUS_INVALID_PARAMETER;
      lk->pData = a->cpu_mem;
      return STATUS_SUCCESS;
   }

   case BC250_HOST_CreateContextVirtual: {
      D3DKMT_CREATECONTEXTVIRTUAL *cc = (D3DKMT_CREATECONTEXTVIRTUAL *)arg;
      cc->hContext = ++m->next_handle;
      return STATUS_SUCCESS;
   }

   case BC250_HOST_CREATE_QUEUE_CONTEXT: {
      struct bc250_host_queue_context *qc = (struct bc250_host_queue_context *)arg;
      D3DKMT_CREATECONTEXTVIRTUAL *cc = (D3DKMT_CREATECONTEXTVIRTUAL *)qc->arguments;
      cc->hContext = ++m->next_handle;
      return STATUS_SUCCESS;
   }

   case BC250_HOST_DESTROY_QUEUE_CONTEXT:
      return STATUS_SUCCESS;

   case BC250_HOST_CreateSynchronizationObject2: {
      D3DKMT_CREATESYNCHRONIZATIONOBJECT2 *cs = (D3DKMT_CREATESYNCHRONIZATIONOBJECT2 *)arg;
      if (m->fence_count >= ARRAY_SIZE(m->fence_values))
         return STATUS_NO_MEMORY;
      unsigned idx = m->fence_count++;
      m->fence_values[idx] = cs->Info.MonitoredFence.InitialFenceValue;
      m->fence_handles[idx] = ++m->next_handle;
      m->fence_gpu_vas[idx] = 0x300000000ull + (uint64_t)idx * 4096ull;
      cs->hSyncObject = m->fence_handles[idx];
      cs->Info.MonitoredFence.FenceValueCPUVirtualAddress = &m->fence_values[idx];
      cs->Info.MonitoredFence.FenceValueGPUVirtualAddress = m->fence_gpu_vas[idx];
      return STATUS_SUCCESS;
   }

   case BC250_HOST_WaitForSynchronizationObjectFromGpu: {
      const D3DKMT_WAITFORSYNCHRONIZATIONOBJECTFROMGPU *w =
         (const D3DKMT_WAITFORSYNCHRONIZATIONOBJECTFROMGPU *)arg;
      m->wait_calls++;
      if (w && m->wait_rec_count < ARRAY_SIZE(m->waits)) {
         struct mock_wait_record *rec = &m->waits[m->wait_rec_count++];
         memset(rec, 0, sizeof(*rec));
         rec->context_h = w->hContext;
         rec->object_count = w->ObjectCount;
         for (unsigned i = 0; i < MIN2(w->ObjectCount, (uint32_t)ARRAY_SIZE(rec->handles)); i++) {
            rec->handles[i] = w->ObjectHandleArray[i];
            rec->values[i] = w->MonitoredFenceValueArray[i];
         }
      }
      return STATUS_SUCCESS;
   }

   case BC250_HOST_SignalSynchronizationObjectFromGpu2:
      m->signal_calls++;
      return STATUS_SUCCESS;

   case BC250_HOST_SubmitCommand: {
      if (m->fail_after_submits > 0) {
         m->fail_after_submits--;
      } else if (m->fail_next_submits > 0) {
         m->fail_next_submits--;
         return STATUS_DEVICE_REMOVED;
      }
      m->submit_calls++;
      if (arg && m->submit_rec_count < ARRAY_SIZE(m->submits)) {
         const D3DKMT_SUBMITCOMMAND *cmd = (const D3DKMT_SUBMITCOMMAND *)arg;
         struct mock_submit_record *rec = &m->submits[m->submit_rec_count++];
         memset(rec, 0, sizeof(*rec));
         rec->context_h = cmd->BroadcastContext[0];
         rec->commands = cmd->Commands;
         rec->command_length = cmd->CommandLength;
         if (cmd->pPrivateDriverData && cmd->PrivateDriverDataSize >= 40u &&
             cmd->PrivateDriverDataSize <= sizeof(rec->blob)) {
            memcpy(&rec->blob, cmd->pPrivateDriverData, cmd->PrivateDriverDataSize);
            rec->has_blob = (rec->blob.magic == BC250_SUBMIT_MAGIC);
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
create_mock_winsys(struct mock_host *m, enum amd_gfx_level gfx_level, bool multi_ib)
{
   memset(m, 0, sizeof(*m));
   m->next_handle = 0x100u;
   m->next_va = RADV_WDDM2_HEAP_START;

   struct radv_wddm2_winsys *ws = calloc(1, sizeof(*ws));
   if (!ws)
      return NULL;

   ws->refcount = 1;
   ws->bc250 = true;
   ws->bc250_multi_ib_submit = multi_ib;
   ws->chain_ib = false;
   ws->adapter_h = 0x10u;
   ws->device_h = 0x20u;
   ws->paging_queue_h = 0x30u;
   ws->paging_fence_h = 0x34u;
   ws->host.sType = BC250_HOST_STYPE;
   ws->host.version = BC250_HOST_VERSION;
   ws->host.size = sizeof(ws->host);
   ws->host.identity = (void *)0xdeadbeef;
   ws->host.userdata = m;
   ws->host.dispatch = mock_dispatch;
   ws->gpu_info.gfx_level = gfx_level;
   ws->gpu_info.family = gfx_level >= GFX11 ? CHIP_PHOENIX : CHIP_GFX1013;
   ws->gpu_info.pte_fragment_size = 0x200000;
   ws->gpu_info.gart_page_size = 4096;
   ws->gpu_info.ip[AMD_IP_GFX].num_queues = 1;
   ws->gpu_info.ip[AMD_IP_GFX].ib_pad_dw_mask = 7;
   ws->gpu_info.ip[AMD_IP_GFX].ib_alignment = 256;
   ws->gpu_info.ip[AMD_IP_COMPUTE].num_queues = 1;
   ws->gpu_info.ip[AMD_IP_COMPUTE].ib_pad_dw_mask = 7;
   ws->gpu_info.ip[AMD_IP_COMPUTE].ib_alignment = 256;
   ws->base.query_info = mock_query_info;

   radv_winsys_bo_list_init(&ws->global_bo_list);
   radv_wddm2_bo_init_functions(ws);
   radv_wddm2_cs_init_functions(ws);

   /* Pin deterministic submit-path knobs independent of host environment. */
   ws->bc250_gather_slots = 16;
   ws->bc250_progress_gpu = true;
   ws->bc250_ib_dwords_cap = 0;
   ws->bc250_gather_copy = false;
   ws->bc250_drop_waits = true;
   ws->deferred.enabled = false;
   ws->deferred.witness = false;
   return ws;
}

static void
retire_all_fences(struct mock_host *m, struct radv_wddm2_ctx *ctx)
{
   for (unsigned ip = 0; ip < AMD_NUM_IP_TYPES; ip++) {
      struct radv_wddm2_queue *q = &ctx->per_ip[ip].queue;
      if (q->bc250_progress.value_map)
         *q->bc250_progress.value_map = q->bc250_progress.wait_value;
   }
   if (ctx->ace_queue.bc250_progress.value_map)
      *ctx->ace_queue.bc250_progress.value_map = ctx->ace_queue.bc250_progress.wait_value;
   (void)m;
}

static void
destroy_mock_winsys(struct radv_wddm2_winsys *ws, struct mock_host *m)
{
   for (unsigned i = 0; i < m->alloc_count; i++)
      free(m->allocs[i].cpu_mem);
   free(ws);
}

static struct ac_cmdbuf *
make_test_cs(struct radv_wddm2_winsys *ws, enum amd_ip_type ip, unsigned dwords)
{
   struct ac_cmdbuf *cs = ws->base.cs_create(&ws->base, ip, false);
   CHECK(cs != NULL);
   if (!cs)
      return NULL;
   cs->reserved_dw = dwords;
   for (unsigned i = 0; i < dwords; i++)
      cs->buf[cs->cdw++] = PKT3_NOP_PAD;
   VkResult res = ws->base.cs_finalize(cs);
   CHECK(res == VK_SUCCESS);
   return cs;
}

static uint64_t
cs_first_va(struct ac_cmdbuf *cs)
{
   return radv_winsys_cs(cs)->ib_buffers[0].va;
}

static void
check_head_wait_pkt(const uint32_t *dw, enum amd_ip_type ip, uint64_t progress_va, uint32_t ref_lo,
                    bool expect_nop_pad)
{
   const uint32_t expected_dw1 =
      WAIT_REG_MEM_MEM_SPACE(1) | WAIT_REG_MEM_EQUAL | (ip == AMD_IP_GFX ? WAIT_REG_MEM_PFP : 0u) | (3u << 25);
   CHECK(dw != NULL);
   if (!dw)
      return;
   CHECK(dw[0] == PKT3(PKT3_WAIT_REG_MEM, 5, 0));
   CHECK(dw[1] == expected_dw1);
   CHECK((dw[1] & 7u) == WAIT_REG_MEM_EQUAL);
   CHECK(((dw[1] >> 8) & 3u) == (ip == AMD_IP_GFX ? 1u : 0u));
   CHECK(((dw[1] >> 25) & 3u) == 3u);
   CHECK(dw[2] == (uint32_t)progress_va);
   CHECK(dw[3] == (uint32_t)(progress_va >> 32));
   CHECK(dw[4] == ref_lo);
   CHECK(dw[5] == 0xFFFFFFFFu);
   CHECK(dw[6] == 4u);
   if (expect_nop_pad)
      CHECK(dw[7] == PKT3_NOP_PAD);
}

static void
check_progress_pkt(const uint32_t *dw, uint64_t progress_va, uint64_t value)
{
   CHECK(dw != NULL);
   if (!dw)
      return;
   CHECK(dw[0] == PKT3(PKT3_RELEASE_MEM, 6, 0));
   CHECK(dw[3] == (uint32_t)progress_va);
   CHECK(dw[4] == (uint32_t)(progress_va >> 32));
   CHECK(dw[5] == (uint32_t)value);
   CHECK(dw[6] == (uint32_t)(value >> 32));
}

/* 1 & 2. Capability query + per-queue opt-in + sibling queue isolation. */
static void
test_cap_query_and_per_queue_opt_in(void)
{
   struct mock_host m;
   struct radv_wddm2_winsys *ws = create_mock_winsys(&m, GFX11, true);
   struct radv_instance *inst = calloc(1, sizeof(*inst));
   struct radv_physical_device *pdev = calloc(1, sizeof(*pdev));
   struct radv_device *device = calloc(1, sizeof(*device));
   CHECK(ws && inst && pdev && device);
   if (!ws || !inst || !pdev || !device) {
      free(device);
      free(pdev);
      free(inst);
      if (ws)
         destroy_mock_winsys(ws, &m);
      return;
   }

   pdev->vk.instance = &inst->vk;
   pdev->ws = &ws->base;
   pdev->info = ws->gpu_info;
   device->vk.physical = &pdev->vk;
   device->ws = &ws->base;

   PFN_bc250_query_pipeline_sync_support q_inst =
      (PFN_bc250_query_pipeline_sync_support)radv_GetInstanceProcAddr(VK_NULL_HANDLE,
                                                                      BC250_PIPELINE_SYNC_SUPPORT_QUERY_NAME);
   PFN_bc250_query_pipeline_sync_support q_icd =
      (PFN_bc250_query_pipeline_sync_support)vk_icdGetInstanceProcAddr(VK_NULL_HANDLE,
                                                                       BC250_PIPELINE_SYNC_SUPPORT_QUERY_NAME);
   PFN_bc250_query_pipeline_sync_support q_nonnull_inst =
      (PFN_bc250_query_pipeline_sync_support)radv_GetInstanceProcAddr(radv_instance_to_handle(inst),
                                                                      BC250_PIPELINE_SYNC_SUPPORT_QUERY_NAME);
   PFN_bc250_query_pipeline_sync_support q_dev =
      (PFN_bc250_query_pipeline_sync_support)radv_GetDeviceProcAddr(radv_device_to_handle(device),
                                                                    BC250_PIPELINE_SYNC_SUPPORT_QUERY_NAME);
   PFN_bc250_set_queue_pipeline_sync s_inst =
      (PFN_bc250_set_queue_pipeline_sync)radv_GetInstanceProcAddr(VK_NULL_HANDLE,
                                                                  BC250_SET_QUEUE_PIPELINE_SYNC_NAME);
   PFN_bc250_set_queue_pipeline_sync s_icd =
      (PFN_bc250_set_queue_pipeline_sync)vk_icdGetInstanceProcAddr(VK_NULL_HANDLE,
                                                                   BC250_SET_QUEUE_PIPELINE_SYNC_NAME);
   PFN_bc250_set_queue_pipeline_sync s_dev =
      (PFN_bc250_set_queue_pipeline_sync)radv_GetDeviceProcAddr(radv_device_to_handle(device),
                                                                BC250_SET_QUEUE_PIPELINE_SYNC_NAME);
   CHECK(q_inst != NULL && q_inst == q_icd);
   CHECK(q_nonnull_inst == NULL);
   CHECK(q_dev == NULL);
   CHECK(s_inst != NULL && s_inst == s_icd && s_inst == s_dev);

   uint32_t supported = 99u;
   CHECK(q_inst(VK_NULL_HANDLE, &supported) == VK_ERROR_INITIALIZATION_FAILED && supported == 0u);
   CHECK(q_inst(radv_physical_device_to_handle(pdev), NULL) == VK_ERROR_INITIALIZATION_FAILED);

   /* GFX11 + bc250 + bc250_progress_gpu + no cap -> supported == 1. */
   pdev->info.gfx_level = GFX11;
   CHECK(q_inst(radv_physical_device_to_handle(pdev), &supported) == VK_SUCCESS && supported == 1u);
   pdev->info.gfx_level = GFX11_5;
   CHECK(q_inst(radv_physical_device_to_handle(pdev), &supported) == VK_SUCCESS && supported == 1u);

   /* GFX10 default -> 0; GFX9 / GFX12 -> 0. */
   pdev->info.gfx_level = GFX10;
   CHECK(q_inst(radv_physical_device_to_handle(pdev), &supported) == VK_SUCCESS && supported == 0u);
   pdev->info.gfx_level = GFX10_3;
   CHECK(q_inst(radv_physical_device_to_handle(pdev), &supported) == VK_SUCCESS && supported == 0u);
   pdev->info.gfx_level = GFX9;
   CHECK(q_inst(radv_physical_device_to_handle(pdev), &supported) == VK_SUCCESS && supported == 0u);
   pdev->info.gfx_level = GFX12;
   CHECK(q_inst(radv_physical_device_to_handle(pdev), &supported) == VK_SUCCESS && supported == 0u);

#if defined(AMDGPU_WDDM_LAB_FLAVOUR) && defined(_WIN32)
   /* Lab-only GFX10 override enables GFX10/GFX10.3 while still rejecting GFX9/GFX12. */
   _putenv_s("BC250_PIPELINE_SYNC_GFX10", "1");
   pdev->info.gfx_level = GFX10;
   CHECK(q_inst(radv_physical_device_to_handle(pdev), &supported) == VK_SUCCESS && supported == 1u);
   pdev->info.gfx_level = GFX10_3;
   CHECK(q_inst(radv_physical_device_to_handle(pdev), &supported) == VK_SUCCESS && supported == 1u);
   pdev->info.gfx_level = GFX9;
   CHECK(q_inst(radv_physical_device_to_handle(pdev), &supported) == VK_SUCCESS && supported == 0u);
   pdev->info.gfx_level = GFX12;
   CHECK(q_inst(radv_physical_device_to_handle(pdev), &supported) == VK_SUCCESS && supported == 0u);
   _putenv_s("BC250_PIPELINE_SYNC_GFX10", "");
   pdev->info.gfx_level = GFX10;
   CHECK(q_inst(radv_physical_device_to_handle(pdev), &supported) == VK_SUCCESS && supported == 0u);
#endif

   /* Gated off by bc250_progress_gpu=false, bc250_ib_dwords_cap!=0, bc250=false, or non-WDDM2. */
   pdev->info.gfx_level = GFX11;
   ws->bc250_progress_gpu = false;
   CHECK(q_inst(radv_physical_device_to_handle(pdev), &supported) == VK_SUCCESS && supported == 0u);
   ws->bc250_progress_gpu = true;

   ws->bc250_ib_dwords_cap = 256;
   CHECK(q_inst(radv_physical_device_to_handle(pdev), &supported) == VK_SUCCESS && supported == 0u);
   ws->bc250_ib_dwords_cap = 0;

   ws->bc250 = false;
   CHECK(q_inst(radv_physical_device_to_handle(pdev), &supported) == VK_SUCCESS && supported == 0u);
   ws->bc250 = true;

   struct radeon_winsys fake_ws = {0};
   pdev->ws = &fake_ws;
   CHECK(q_inst(radv_physical_device_to_handle(pdev), &supported) == VK_SUCCESS && supported == 0u);
   pdev->ws = &ws->base;

   /* Per-VkQueue opt-in validation. */
   CHECK(s_dev(VK_NULL_HANDLE, VK_TRUE) == VK_ERROR_INITIALIZATION_FAILED);

   struct radv_queue gfx_q = {0}, sibling_gfx_q = {0}, comp_q = {0}, xfer_q = {0}, sparse_q = {0}, vdec_q = {0},
                     venc_q = {0}, emul_q = {0};
   struct radv_queue *all_qs[] = { &gfx_q, &sibling_gfx_q, &comp_q, &xfer_q, &sparse_q, &vdec_q, &venc_q, &emul_q };
   for (unsigned i = 0; i < ARRAY_SIZE(all_qs); i++)
      all_qs[i]->vk.base.device = &device->vk;
   gfx_q.state.qf = RADV_QUEUE_GENERAL;
   sibling_gfx_q.state.qf = RADV_QUEUE_GENERAL;
   comp_q.state.qf = RADV_QUEUE_COMPUTE;
   xfer_q.state.qf = RADV_QUEUE_TRANSFER;
   sparse_q.state.qf = RADV_QUEUE_SPARSE;
   vdec_q.state.qf = RADV_QUEUE_VIDEO_DEC;
   venc_q.state.qf = RADV_QUEUE_VIDEO_ENC;
   emul_q.state.qf = RADV_QUEUE_GENERAL;
   emul_q.vk.real_queue = &gfx_q.vk;

   /* GFX and Compute succeed; sibling remains untouched. */
   CHECK(s_dev(radv_queue_to_handle(&gfx_q), VK_TRUE) == VK_SUCCESS);
   CHECK(gfx_q.bc250_pipeline_sync == true);
   CHECK(sibling_gfx_q.bc250_pipeline_sync == false);

   CHECK(s_dev(radv_queue_to_handle(&comp_q), VK_TRUE) == VK_SUCCESS);
   CHECK(comp_q.bc250_pipeline_sync == true);

   /* Disabling works cleanly. */
   CHECK(s_dev(radv_queue_to_handle(&comp_q), VK_FALSE) == VK_SUCCESS);
   CHECK(comp_q.bc250_pipeline_sync == false);

   /* Transfer, Sparse, Video, and Emulated queues fail closed. */
   CHECK(s_dev(radv_queue_to_handle(&xfer_q), VK_TRUE) == VK_ERROR_FEATURE_NOT_PRESENT && !xfer_q.bc250_pipeline_sync);
   CHECK(s_dev(radv_queue_to_handle(&sparse_q), VK_TRUE) == VK_ERROR_FEATURE_NOT_PRESENT &&
         !sparse_q.bc250_pipeline_sync);
   CHECK(s_dev(radv_queue_to_handle(&vdec_q), VK_TRUE) == VK_ERROR_FEATURE_NOT_PRESENT && !vdec_q.bc250_pipeline_sync);
   CHECK(s_dev(radv_queue_to_handle(&venc_q), VK_TRUE) == VK_ERROR_FEATURE_NOT_PRESENT && !venc_q.bc250_pipeline_sync);
   CHECK(s_dev(radv_queue_to_handle(&emul_q), VK_TRUE) == VK_ERROR_FEATURE_NOT_PRESENT && !emul_q.bc250_pipeline_sync);

   /* Unsupported capability fails closed on GFX queue too. */
   ws->bc250_progress_gpu = false;
   CHECK(s_dev(radv_queue_to_handle(&sibling_gfx_q), VK_TRUE) == VK_ERROR_FEATURE_NOT_PRESENT &&
         !sibling_gfx_q.bc250_pipeline_sync);

   free(device);
   free(pdev);
   free(inst);
   destroy_mock_winsys(ws, &m);
   printf("ok  test_cap_query_and_per_queue_opt_in\n");
}

/* 3, 4, 5 & sibling non-opted-in check: first submit, busy GFX + Compute, same gather slot, idle elision + waits[]. */
static void
test_first_busy_idle_and_sibling_multi_ib(void)
{
   struct mock_host m;
   struct radv_wddm2_winsys *ws = create_mock_winsys(&m, GFX11, true);
   CHECK(ws != NULL);
   if (!ws)
      return;

   struct radeon_winsys_ctx *ctx = NULL;
   CHECK(ws->base.ctx_create(&ws->base, RADEON_CTX_PRIORITY_MEDIUM, &ctx) == VK_SUCCESS && ctx != NULL);
   struct radv_wddm2_ctx *wctx = radv_wddm2_ctx(ctx);
   struct radv_wddm2_queue *gfx_q = &wctx->per_ip[AMD_IP_GFX].queue;
   CHECK(gfx_q->bc250_progress_va != 0);

   struct ac_cmdbuf *pre = make_test_cs(ws, AMD_IP_GFX, 8);
   struct ac_cmdbuf *cs = make_test_cs(ws, AMD_IP_GFX, 8);
   struct ac_cmdbuf *pre_arr[1] = { pre };
   struct ac_cmdbuf *cs_arr[1] = { cs };

   /* 3. First submit (pending == 0): ZERO head WAIT_REG_MEM, progress at slot +0, pending -> 1. */
   struct radv_winsys_submit_info submit = {
      .ip_type = AMD_IP_GFX,
      .queue_index = 0,
      .cs_count = 1,
      .cs_array = cs_arr,
      .initial_preamble_count = 1,
      .initial_preamble_cs = pre_arr,
      .bc250_pipeline_sync = true,
   };
   mock_reset_records(&m);
   CHECK(ws->base.cs_submit(ctx, &submit, 0, NULL, 0, NULL) == VK_SUCCESS);
   CHECK(m.submit_rec_count == 1 && m.submits[0].has_blob);
   CHECK(m.submits[0].blob.num_ibs == 3u);
   CHECK(m.submits[0].blob.ib[0].va_start == cs_first_va(pre));
   CHECK(m.submits[0].blob.ib[1].va_start == cs_first_va(cs));
   CHECK(m.submits[0].blob.ib[2].ib_bytes == 32u);
   CHECK(gfx_q->bc250_progress.wait_value == 1u);
   check_progress_pkt(mock_va_to_cpu(&m, m.submits[0].blob.ib[2].va_start, 32u), gfx_q->bc250_progress_va, 1u);

   /* Sibling non-opted-in submit while busy (observed == 0 < pending == 1): ZERO head WAIT_REG_MEM. */
   submit.bc250_pipeline_sync = false;
   mock_reset_records(&m);
   CHECK(ws->base.cs_submit(ctx, &submit, 0, NULL, 0, NULL) == VK_SUCCESS);
   CHECK(m.submit_rec_count == 1 && m.submits[0].blob.num_ibs == 3u);
   CHECK(m.submits[0].blob.ib[0].va_start == cs_first_va(pre));
   CHECK(gfx_q->bc250_progress.wait_value == 2u);

   /* 4a. Busy back-to-back opted-in GFX submit (observed == 0 < pending == 2):
    * entries[0] == head WAIT_REG_MEM (32 B, PFP, EQUAL, BYPASS), strictly before preamble;
    * entries[3] == tail progress (32 B) in the SAME 4 KiB gather slot (head_va + 32 == tail_va). */
   submit.bc250_pipeline_sync = true;
   const unsigned allocs_before = m.alloc_count;
   mock_reset_records(&m);
   CHECK(ws->base.cs_submit(ctx, &submit, 0, NULL, 0, NULL) == VK_SUCCESS);
   CHECK(m.submit_rec_count == 1 && m.submits[0].has_blob);
   CHECK(m.submits[0].blob.num_ibs == 4u);
   CHECK(m.submits[0].blob.ib[0].ib_bytes == 32u);
   CHECK(m.submits[0].blob.ib[1].va_start == cs_first_va(pre));
   CHECK(m.submits[0].blob.ib[2].va_start == cs_first_va(cs));
   CHECK(m.submits[0].blob.ib[3].ib_bytes == 32u);
   /* Head and tail share ONE 4 KiB gather slot (at most 1 BO for the fresh slot, 0 extra BOs). */
   CHECK(m.submits[0].blob.ib[0].va_start + 32u == m.submits[0].blob.ib[3].va_start);
   CHECK(m.alloc_count <= allocs_before + 1u);
   check_head_wait_pkt(mock_va_to_cpu(&m, m.submits[0].blob.ib[0].va_start, 32u), AMD_IP_GFX,
                       gfx_q->bc250_progress_va, 2u, true);
   check_progress_pkt(mock_va_to_cpu(&m, m.submits[0].blob.ib[3].va_start, 32u), gfx_q->bc250_progress_va, 3u);
   CHECK(gfx_q->bc250_progress.wait_value == 3u);

   /* Empty signal-only submit (cs_count == 0) on an opted-in queue MUST NOT touch bc250_progress
    * or emit any IB; pending_value stays at 3. */
   {
      uint64_t app_sig_val = 0;
      struct vk_wddm2_monitored_fence app_sig_fence = {
         .base = { .type = &vk_wddm2_monitored_fence_hosted_type },
         .handle = 0x8888u,
         .value_map = &app_sig_val,
      };
      const struct vk_sync_signal app_sig = {
         .sync = &app_sig_fence.base,
         .signal_value = 1u,
      };
      struct radv_winsys_submit_info empty_submit = {
         .ip_type = AMD_IP_GFX,
         .queue_index = 0,
         .cs_count = 0,
         .bc250_pipeline_sync = true,
      };
      mock_reset_records(&m);
      const unsigned sig_before = m.signal_calls;
      CHECK(ws->base.cs_submit(ctx, &empty_submit, 0, NULL, 1, &app_sig) == VK_SUCCESS);
      CHECK(m.submit_rec_count == 0u);
      CHECK(m.signal_calls == sig_before + 1u);
      CHECK(gfx_q->bc250_progress.wait_value == 3u);
   }

   /* 5. Idle fast-path elision (observed >= pending): 0 head WAIT_REG_MEM packets, cross-queue waits[] preserved! */
   *gfx_q->bc250_progress.value_map = gfx_q->bc250_progress.wait_value;
   uint64_t ext_fence_val = 3u;
   struct vk_wddm2_monitored_fence ext_fence = {
      .base = { .type = &vk_wddm2_monitored_fence_hosted_type },
      .handle = 0x7777u,
      .value_map = &ext_fence_val,
   };
   const struct vk_sync_wait cross_wait = {
      .sync = &ext_fence.base,
      .wait_value = 7u,
   };
   mock_reset_records(&m);
   CHECK(ws->base.cs_submit(ctx, &submit, 1, &cross_wait, 0, NULL) == VK_SUCCESS);
   CHECK(m.submit_rec_count == 1 && m.submits[0].blob.num_ibs == 3u);
   CHECK(m.submits[0].blob.ib[0].va_start == cs_first_va(pre));
   CHECK(m.wait_rec_count == 1 && m.waits[0].object_count == 1u);
   CHECK(m.waits[0].handles[0] == 0x7777u && m.waits[0].values[0] == 7u);

   /* 4b. Busy Compute queue (AMD_IP_COMPUTE): ENGINE_SEL = ME (0), SAME single gather slot. */
   struct ac_cmdbuf *c_pre = make_test_cs(ws, AMD_IP_COMPUTE, 8);
   struct ac_cmdbuf *c_cs = make_test_cs(ws, AMD_IP_COMPUTE, 8);
   struct ac_cmdbuf *c_pre_arr[1] = { c_pre };
   struct ac_cmdbuf *c_cs_arr[1] = { c_cs };
   struct radv_winsys_submit_info c_submit = {
      .ip_type = AMD_IP_COMPUTE,
      .queue_index = 0,
      .cs_count = 1,
      .cs_array = c_cs_arr,
      .initial_preamble_count = 1,
      .initial_preamble_cs = c_pre_arr,
      .bc250_pipeline_sync = true,
   };
   mock_reset_records(&m);
   CHECK(ws->base.cs_submit(ctx, &c_submit, 0, NULL, 0, NULL) == VK_SUCCESS);
   struct radv_wddm2_queue *comp_q = &wctx->per_ip[AMD_IP_COMPUTE].queue;
   CHECK(comp_q->bc250_progress_va != 0 && comp_q->bc250_progress.wait_value == 1u);
   CHECK(m.submit_rec_count == 1 && m.submits[0].blob.num_ibs == 3u);

   mock_reset_records(&m);
   CHECK(ws->base.cs_submit(ctx, &c_submit, 0, NULL, 0, NULL) == VK_SUCCESS);
   CHECK(m.submit_rec_count == 1 && m.submits[0].blob.num_ibs == 4u);
   CHECK(m.submits[0].blob.ib[0].ib_bytes == 32u);
   CHECK(m.submits[0].blob.ib[1].va_start == cs_first_va(c_pre));
   CHECK(m.submits[0].blob.ib[0].va_start + 32u == m.submits[0].blob.ib[3].va_start);
   check_head_wait_pkt(mock_va_to_cpu(&m, m.submits[0].blob.ib[0].va_start, 32u), AMD_IP_COMPUTE,
                       comp_q->bc250_progress_va, 1u, true);
   check_progress_pkt(mock_va_to_cpu(&m, m.submits[0].blob.ib[3].va_start, 32u), comp_q->bc250_progress_va, 2u);

   retire_all_fences(&m, wctx);
   ws->base.cs_destroy(c_cs);
   ws->base.cs_destroy(c_pre);
   ws->base.cs_destroy(cs);
   ws->base.cs_destroy(pre);
   ws->base.ctx_destroy(ctx);
   destroy_mock_winsys(ws, &m);
   printf("ok  test_first_busy_idle_and_sibling_multi_ib\n");
}

/* 6. 32-bit wraparound boundary: 0xFFFFFFFF -> 0x100000000 -> 0x100000001 with WAIT_REG_MEM_EQUAL. */
static void
test_32bit_wraparound(void)
{
   struct mock_host m;
   struct radv_wddm2_winsys *ws = create_mock_winsys(&m, GFX11, true);
   CHECK(ws != NULL);
   if (!ws)
      return;

   struct radeon_winsys_ctx *ctx = NULL;
   CHECK(ws->base.ctx_create(&ws->base, RADEON_CTX_PRIORITY_MEDIUM, &ctx) == VK_SUCCESS);
   struct radv_wddm2_ctx *wctx = radv_wddm2_ctx(ctx);
   struct radv_wddm2_queue *gfx_q = &wctx->per_ip[AMD_IP_GFX].queue;

   struct ac_cmdbuf *cs = make_test_cs(ws, AMD_IP_GFX, 8);
   struct ac_cmdbuf *cs_arr[1] = { cs };
   struct radv_winsys_submit_info submit = {
      .ip_type = AMD_IP_GFX,
      .queue_index = 0,
      .cs_count = 1,
      .cs_array = cs_arr,
      .bc250_pipeline_sync = true,
   };

   const struct {
      uint64_t pending;
      uint64_t observed;
      uint32_t expect_ref;
      uint64_t expect_next;
   } cases[] = {
      { 0xFFFFFFFFull,  0xFFFFFFFEull, 0xFFFFFFFFu, 0x100000000ull },
      { 0x100000000ull, 0xFFFFFFFFull, 0x00000000u, 0x100000001ull },
      { 0x100000001ull, 0x100000000ull, 0x00000001u, 0x100000002ull },
   };

   for (unsigned i = 0; i < ARRAY_SIZE(cases); i++) {
      gfx_q->bc250_progress.wait_value = cases[i].pending;
      *gfx_q->bc250_progress.value_map = cases[i].observed;
      gfx_q->bc250_last_observed = cases[i].observed;
      mock_reset_records(&m);
      CHECK(ws->base.cs_submit(ctx, &submit, 0, NULL, 0, NULL) == VK_SUCCESS);
      CHECK(m.submit_rec_count == 1 && m.submits[0].blob.num_ibs == 3u);
      check_head_wait_pkt(mock_va_to_cpu(&m, m.submits[0].blob.ib[0].va_start, 32u), AMD_IP_GFX,
                          gfx_q->bc250_progress_va, cases[i].expect_ref, true);
      check_progress_pkt(mock_va_to_cpu(&m, m.submits[0].blob.ib[2].va_start, 32u), gfx_q->bc250_progress_va,
                         cases[i].expect_next);
      CHECK(gfx_q->bc250_progress.wait_value == cases[i].expect_next);
   }

   retire_all_fences(&m, wctx);
   ws->base.cs_destroy(cs);
   ws->base.ctx_destroy(ctx);
   destroy_mock_winsys(ws, &m);
   printf("ok  test_32bit_wraparound\n");
}

/* 7. Multi-batch split (>14 unchainable IBs + exact 15-IB boundary) and legacy single-IB1 / split-gather. */
static void
test_multi_batch_and_legacy_gather(void)
{
   /* Part A: Native multi-IB multi-batch split. */
   {
      struct mock_host m;
      struct radv_wddm2_winsys *ws = create_mock_winsys(&m, GFX11, true);
      CHECK(ws != NULL);
      if (!ws)
         return;

      struct radeon_winsys_ctx *ctx = NULL;
      CHECK(ws->base.ctx_create(&ws->base, RADEON_CTX_PRIORITY_MEDIUM, &ctx) == VK_SUCCESS);
      struct radv_wddm2_ctx *wctx = radv_wddm2_ctx(ctx);
      struct radv_wddm2_queue *gfx_q = &wctx->per_ip[AMD_IP_GFX].queue;

      struct ac_cmdbuf *pre = make_test_cs(ws, AMD_IP_GFX, 8);
      struct ac_cmdbuf *cont = make_test_cs(ws, AMD_IP_GFX, 8);
      struct ac_cmdbuf *ibs[16];
      for (unsigned i = 0; i < 16; i++)
         ibs[i] = make_test_cs(ws, AMD_IP_GFX, 8);

      /* Prime pending = 1, observed = 0. */
      struct radv_winsys_submit_info prime = {
         .ip_type = AMD_IP_GFX,
         .cs_count = 1,
         .cs_array = &ibs[0],
         .bc250_pipeline_sync = true,
      };
      CHECK(ws->base.cs_submit(ctx, &prime, 0, NULL, 0, NULL) == VK_SUCCESS);

      /* Exact boundary: 1 preamble + 14 CS = 15 non-empty IBs + head(1) + tail(1) = 17 > 16 -> 2 batches! */
      struct ac_cmdbuf *pre_arr[1] = { pre };
      struct ac_cmdbuf *cont_arr[1] = { cont };
      struct radv_winsys_submit_info split15 = {
         .ip_type = AMD_IP_GFX,
         .cs_count = 14,
         .cs_array = ibs,
         .initial_preamble_count = 1,
         .initial_preamble_cs = pre_arr,
         .continue_preamble_count = 1,
         .continue_preamble_cs = cont_arr,
         .bc250_pipeline_sync = true,
      };
      mock_reset_records(&m);
      CHECK(ws->base.cs_submit(ctx, &split15, 0, NULL, 0, NULL) == VK_SUCCESS);
      CHECK(m.submit_rec_count == 2u);
      /* Batch 0: [head_wait, pre, ibs[0..13]] = 16 entries (<= BC250_SUBMIT_MAX_IBS). */
      CHECK(m.submits[0].blob.num_ibs == BC250_SUBMIT_MAX_IBS);
      CHECK(m.submits[0].blob.ib[0].ib_bytes == 32u);
      CHECK(m.submits[0].blob.ib[1].va_start == cs_first_va(pre));
      /* Batch 1: [progress] only (NO head_wait, NO cont_pre since no user IBs left). */
      CHECK(m.submits[1].blob.num_ibs == 1u);
      CHECK(m.submits[1].blob.ib[0].ib_bytes == 32u);
      CHECK(m.submits[0].blob.ib[0].va_start + 32u == m.submits[1].blob.ib[0].va_start);
      check_head_wait_pkt(mock_va_to_cpu(&m, m.submits[0].blob.ib[0].va_start, 32u), AMD_IP_GFX,
                          gfx_q->bc250_progress_va, 1u, true);
      check_progress_pkt(mock_va_to_cpu(&m, m.submits[1].blob.ib[0].va_start, 32u), gfx_q->bc250_progress_va, 2u);

      /* 1 preamble + 16 CS = 17 non-empty IBs -> Batch 0 (16) + Batch 1 ([cont_pre, ibs[14], ibs[15], progress]). */
      struct radv_winsys_submit_info split17 = split15;
      split17.cs_count = 16;
      mock_reset_records(&m);
      CHECK(ws->base.cs_submit(ctx, &split17, 0, NULL, 0, NULL) == VK_SUCCESS);
      CHECK(m.submit_rec_count == 2u);
      CHECK(m.submits[0].blob.num_ibs == BC250_SUBMIT_MAX_IBS);
      CHECK(m.submits[0].blob.ib[0].ib_bytes == 32u);
      CHECK(m.submits[0].blob.ib[1].va_start == cs_first_va(pre));
      CHECK(m.submits[1].blob.num_ibs == 4u);
      CHECK(m.submits[1].blob.ib[0].va_start == cs_first_va(cont));
      CHECK(m.submits[1].blob.ib[1].va_start == cs_first_va(ibs[14]));
      CHECK(m.submits[1].blob.ib[2].va_start == cs_first_va(ibs[15]));
      CHECK(m.submits[1].blob.ib[3].ib_bytes == 32u);
      CHECK(m.submits[0].blob.ib[0].va_start + 32u == m.submits[1].blob.ib[3].va_start);
      check_head_wait_pkt(mock_va_to_cpu(&m, m.submits[0].blob.ib[0].va_start, 32u), AMD_IP_GFX,
                          gfx_q->bc250_progress_va, 2u, true);
      check_progress_pkt(mock_va_to_cpu(&m, m.submits[1].blob.ib[3].va_start, 32u), gfx_q->bc250_progress_va, 3u);

      retire_all_fences(&m, wctx);
      for (unsigned i = 0; i < 16; i++)
         ws->base.cs_destroy(ibs[i]);
      ws->base.cs_destroy(cont);
      ws->base.cs_destroy(pre);
      ws->base.ctx_destroy(ctx);
      destroy_mock_winsys(ws, &m);
   }

   /* Part B: Legacy single-IB1 gather and split-gather paths (bc250_multi_ib_submit = false). */
   {
      struct mock_host m;
      struct radv_wddm2_winsys *ws = create_mock_winsys(&m, GFX11, false);
      CHECK(ws != NULL);
      if (!ws)
         return;

      struct radeon_winsys_ctx *ctx = NULL;
      CHECK(ws->base.ctx_create(&ws->base, RADEON_CTX_PRIORITY_MEDIUM, &ctx) == VK_SUCCESS);
      struct radv_wddm2_ctx *wctx = radv_wddm2_ctx(ctx);
      struct radv_wddm2_queue *gfx_q = &wctx->per_ip[AMD_IP_GFX].queue;

      struct ac_cmdbuf *pre = make_test_cs(ws, AMD_IP_GFX, 8);
      struct ac_cmdbuf *cs = make_test_cs(ws, AMD_IP_GFX, 8);
      struct ac_cmdbuf *pre_arr[1] = { pre };
      struct ac_cmdbuf *cs_arr[1] = { cs };
      struct radv_winsys_submit_info submit = {
         .ip_type = AMD_IP_GFX,
         .cs_count = 1,
         .cs_array = cs_arr,
         .initial_preamble_count = 1,
         .initial_preamble_cs = pre_arr,
         .bc250_pipeline_sync = true,
      };
      CHECK(ws->base.cs_submit(ctx, &submit, 0, NULL, 0, NULL) == VK_SUCCESS);

      /* Second busy submit in legacy single-IB1 gather: 7-DW WAIT_REG_MEM at dword 0 before IB2 calls. */
      mock_reset_records(&m);
      CHECK(ws->base.cs_submit(ctx, &submit, 0, NULL, 0, NULL) == VK_SUCCESS);
      CHECK(m.submit_rec_count == 1u && m.submits[0].blob.num_ibs == 1u);
      const uint32_t ib_bytes = m.submits[0].blob.ib[0].ib_bytes;
      const uint32_t *ib1 = mock_va_to_cpu(&m, m.submits[0].blob.ib[0].va_start, ib_bytes);
      CHECK(ib1 != NULL && (ib_bytes % 32u) == 0u);
      check_head_wait_pkt(ib1, AMD_IP_GFX, gfx_q->bc250_progress_va, 1u, false);
      /* Immediately after 7-DW WAIT_REG_MEM sits the 4-DW IB2 call to initial_preamble_cs. */
      CHECK(ib1[7] == PKT3(PKT3_INDIRECT_BUFFER, 2, 0));
      CHECK(ib1[8] == (uint32_t)cs_first_va(pre));
      CHECK(ib1[9] == (uint32_t)(cs_first_va(pre) >> 32));
      /* Tail RELEASE_MEM sits at the last 8 dwords. */
      check_progress_pkt(ib1 + (ib_bytes / 4u) - 8u, gfx_q->bc250_progress_va, 2u);

      /* Legacy split-gather via chains_out = true: Part 0 carries head WAIT_REG_MEM, Part 1 carries progress. */
      radv_winsys_cs(cs)->ib_buffers[0].chains_out = true;
      mock_reset_records(&m);
      CHECK(ws->base.cs_submit(ctx, &submit, 0, NULL, 0, NULL) == VK_SUCCESS);
      CHECK(m.submit_rec_count == 2u);
      const uint32_t p0_bytes = m.submits[0].blob.ib[0].ib_bytes;
      const uint32_t p1_bytes = m.submits[1].blob.ib[0].ib_bytes;
      const uint32_t *p0 = mock_va_to_cpu(&m, m.submits[0].blob.ib[0].va_start, p0_bytes);
      const uint32_t *p1 = mock_va_to_cpu(&m, m.submits[1].blob.ib[0].va_start, p1_bytes);
      CHECK(p0 != NULL && (p0_bytes % 32u) == 0u);
      CHECK(p1 != NULL && (p1_bytes % 32u) == 0u);
      check_head_wait_pkt(p0, AMD_IP_GFX, gfx_q->bc250_progress_va, 2u, false);
      check_progress_pkt(p1 + (p1_bytes / 4u) - 8u, gfx_q->bc250_progress_va, 3u);
      /* Part 1 must NOT start with WAIT_REG_MEM. */
      CHECK(p1[0] != PKT3(PKT3_WAIT_REG_MEM, 5, 0));

      retire_all_fences(&m, wctx);
      ws->base.cs_destroy(cs);
      ws->base.cs_destroy(pre);
      ws->base.ctx_destroy(ctx);
      destroy_mock_winsys(ws, &m);
   }

   printf("ok  test_multi_batch_and_legacy_gather\n");
}

/* 8. Gang submit (GFX + ACE): head wait on GFX batch 0 before initial_preamble_cs and leader_pre_cs, never ACE. */
static void
test_gang_submit(void)
{
   struct mock_host m;
   struct radv_wddm2_winsys *ws = create_mock_winsys(&m, GFX11, true);
   CHECK(ws != NULL);
   if (!ws)
      return;

   struct radeon_winsys_ctx *ctx = NULL;
   CHECK(ws->base.ctx_create(&ws->base, RADEON_CTX_PRIORITY_MEDIUM, &ctx) == VK_SUCCESS);
   struct radv_wddm2_ctx *wctx = radv_wddm2_ctx(ctx);
   struct radv_wddm2_queue *gfx_q = &wctx->per_ip[AMD_IP_GFX].queue;

   struct ac_cmdbuf *gfx_pre = make_test_cs(ws, AMD_IP_GFX, 8);
   struct ac_cmdbuf *leader_pre = make_test_cs(ws, AMD_IP_GFX, 8);
   struct ac_cmdbuf *gfx_cs = make_test_cs(ws, AMD_IP_GFX, 8);
   struct ac_cmdbuf *leader_post = make_test_cs(ws, AMD_IP_GFX, 8);
   struct ac_cmdbuf *ace_pre = make_test_cs(ws, AMD_IP_COMPUTE, 8);
   struct ac_cmdbuf *ace_init = make_test_cs(ws, AMD_IP_COMPUTE, 8);
   struct ac_cmdbuf *ace_cs = make_test_cs(ws, AMD_IP_COMPUTE, 8);
   struct ac_cmdbuf *ace_post = make_test_cs(ws, AMD_IP_COMPUTE, 8);
   radv_winsys_cs(leader_pre)->is_gang_wait_preamble = true;
   radv_winsys_cs(ace_pre)->is_gang_wait_preamble = true;

   /* Prime GFX pending = 1, observed = 0. */
   struct ac_cmdbuf *prime_arr[1] = { gfx_cs };
   struct radv_winsys_submit_info prime = {
      .ip_type = AMD_IP_GFX,
      .cs_count = 1,
      .cs_array = prime_arr,
      .bc250_pipeline_sync = true,
   };
   CHECK(ws->base.cs_submit(ctx, &prime, 0, NULL, 0, NULL) == VK_SUCCESS);

   struct ac_cmdbuf *init_preambles[4] = { gfx_pre, leader_pre, ace_pre, ace_init };
   struct ac_cmdbuf *cs_array[2] = { ace_cs, gfx_cs };
   struct ac_cmdbuf *postambles[2] = { ace_post, leader_post };
   struct radv_winsys_submit_info gang = {
      .ip_type = AMD_IP_GFX,
      .is_gang = true,
      .cs_count = 2,
      .cs_array = cs_array,
      .initial_preamble_count = 4,
      .initial_preamble_cs = init_preambles,
      .postamble_count = 2,
      .postamble_cs = postambles,
      .bc250_pipeline_sync = true,
   };
   mock_reset_records(&m);
   CHECK(ws->base.cs_submit(ctx, &gang, 0, NULL, 0, NULL) == VK_SUCCESS);
   /* Commit order: ACE first (rec 0), GFX second (rec 1). */
   CHECK(m.submit_rec_count == 2u);
   CHECK(m.submits[0].context_h == wctx->ace_queue.context_h);
   CHECK(m.submits[0].blob.num_ibs == 5u);
   CHECK(m.submits[0].blob.ib[0].va_start == cs_first_va(ace_pre));
   CHECK(m.submits[0].blob.ib[1].va_start == cs_first_va(ace_init));
   CHECK(m.submits[0].blob.ib[2].va_start == cs_first_va(ace_cs));
   CHECK(m.submits[0].blob.ib[3].va_start == cs_first_va(ace_post));

   CHECK(m.submits[1].context_h == gfx_q->context_h);
   CHECK(m.submits[1].blob.num_ibs == 6u);
   CHECK(m.submits[1].blob.ib[0].ib_bytes == 32u);
   CHECK(m.submits[1].blob.ib[1].va_start == cs_first_va(gfx_pre));
   CHECK(m.submits[1].blob.ib[2].va_start == cs_first_va(leader_pre));
   CHECK(m.submits[1].blob.ib[3].va_start == cs_first_va(gfx_cs));
   CHECK(m.submits[1].blob.ib[4].va_start == cs_first_va(leader_post));
   CHECK(m.submits[1].blob.ib[5].ib_bytes == 32u);
   CHECK(m.submits[1].blob.ib[0].va_start + 32u == m.submits[1].blob.ib[5].va_start);
   check_head_wait_pkt(mock_va_to_cpu(&m, m.submits[1].blob.ib[0].va_start, 32u), AMD_IP_GFX,
                       gfx_q->bc250_progress_va, 1u, true);
   check_progress_pkt(mock_va_to_cpu(&m, m.submits[1].blob.ib[5].va_start, 32u), gfx_q->bc250_progress_va, 2u);

   retire_all_fences(&m, wctx);
   ws->base.cs_destroy(ace_post);
   ws->base.cs_destroy(ace_cs);
   ws->base.cs_destroy(ace_init);
   ws->base.cs_destroy(ace_pre);
   ws->base.cs_destroy(leader_post);
   ws->base.cs_destroy(gfx_cs);
   ws->base.cs_destroy(leader_pre);
   ws->base.cs_destroy(gfx_pre);
   ws->base.ctx_destroy(ctx);
   destroy_mock_winsys(ws, &m);
   printf("ok  test_gang_submit\n");
}

/* 9. Pre-commit failure, commit failure (progress_repair -> fail-closed), and bc250_progress_va == 0 fallback. */
static void
test_failure_safety_and_defensive_fallback(void)
{
   struct mock_host m;
   struct radv_wddm2_winsys *ws = create_mock_winsys(&m, GFX11, true);
   CHECK(ws != NULL);
   if (!ws)
      return;

   struct radeon_winsys_ctx *ctx = NULL;
   CHECK(ws->base.ctx_create(&ws->base, RADEON_CTX_PRIORITY_MEDIUM, &ctx) == VK_SUCCESS);
   struct radv_wddm2_ctx *wctx = radv_wddm2_ctx(ctx);
   struct radv_wddm2_queue *gfx_q = &wctx->per_ip[AMD_IP_GFX].queue;

   struct ac_cmdbuf *good_cs = make_test_cs(ws, AMD_IP_GFX, 8);
   struct ac_cmdbuf *bad_cs = make_test_cs(ws, AMD_IP_GFX, 8);
   /* Corrupt bad_cs so bc250_prepare_submit fails before any commit. */
   radv_winsys_cs(bad_cs)->ib_buffers[0].va = 0x1000ull; /* outside BO */

   struct ac_cmdbuf *good_arr[1] = { good_cs };
   struct ac_cmdbuf *bad_arr[1] = { bad_cs };
   struct radv_winsys_submit_info submit = {
      .ip_type = AMD_IP_GFX,
      .cs_count = 1,
      .cs_array = good_arr,
      .bc250_pipeline_sync = true,
   };

   /* Submit 1 succeeds -> pending = 1. */
   CHECK(ws->base.cs_submit(ctx, &submit, 0, NULL, 0, NULL) == VK_SUCCESS);
   CHECK(gfx_q->bc250_progress.wait_value == 1u);

   /* Pre-commit failure: pending stays 1 (NOT 2), bc250_progress_repaired stays false. */
   submit.cs_array = bad_arr;
   mock_reset_records(&m);
   CHECK(ws->base.cs_submit(ctx, &submit, 0, NULL, 0, NULL) == VK_ERROR_DEVICE_LOST);
   CHECK(m.submit_rec_count == 0u);
   CHECK(gfx_q->bc250_progress.wait_value == 1u);
   CHECK(!gfx_q->bc250_progress_repaired);

   /* Next valid submit still waits on committed sequence 1 (NEVER on uncommitted 2). */
   submit.cs_array = good_arr;
   mock_reset_records(&m);
   CHECK(ws->base.cs_submit(ctx, &submit, 0, NULL, 0, NULL) == VK_SUCCESS);
   CHECK(m.submit_rec_count == 1u && m.submits[0].blob.num_ibs == 3u);
   check_head_wait_pkt(mock_va_to_cpu(&m, m.submits[0].blob.ib[0].va_start, 32u), AMD_IP_GFX,
                       gfx_q->bc250_progress_va, 1u, true);
   CHECK(gfx_q->bc250_progress.wait_value == 2u);

   /* Defensive fallback when bc250_progress_va == 0 on a busy pipeline-sync submit:
    * emits WDDM WaitForSynchronizationObjectFromGpu(progress.handle, 2) instead of silently skipping. */
   const uint64_t saved_va = gfx_q->bc250_progress_va;
   gfx_q->bc250_progress_va = 0;
   mock_reset_records(&m);
   CHECK(ws->base.cs_submit(ctx, &submit, 0, NULL, 0, NULL) == VK_SUCCESS);
   CHECK(m.wait_rec_count == 1u && m.waits[0].object_count == 1u);
   CHECK(m.waits[0].handles[0] == gfx_q->bc250_progress.handle && m.waits[0].values[0] == 2u);
   CHECK(m.submit_rec_count == 1u && m.submits[0].blob.num_ibs == 1u); /* no head WAIT_REG_MEM IB */
   CHECK(gfx_q->bc250_progress.wait_value == 3u);
   gfx_q->bc250_progress_va = saved_va;

   /* Commit failure: bc250_commit_submit fails -> repair runs, bc250_progress_repaired latches,
    * pending stays 3, and subsequent pipeline-sync submit fails closed with 0 SubmitCommands. */
   m.fail_next_submits = 1;
   mock_reset_records(&m);
   CHECK(ws->base.cs_submit(ctx, &submit, 0, NULL, 0, NULL) == VK_ERROR_DEVICE_LOST);
   CHECK(gfx_q->bc250_progress.wait_value == 3u);
   CHECK(gfx_q->bc250_progress_repaired == true);

   mock_reset_records(&m);
   CHECK(ws->base.cs_submit(ctx, &submit, 0, NULL, 0, NULL) == VK_ERROR_DEVICE_LOST);
   CHECK(m.submit_rec_count == 0u);
   CHECK(m.wait_rec_count == 0u);

   retire_all_fences(&m, wctx);
   ws->base.cs_destroy(bad_cs);
   ws->base.cs_destroy(good_cs);
   ws->base.ctx_destroy(ctx);
   destroy_mock_winsys(ws, &m);

   /* Multi-batch partial commit failure (H1): 2-batch BC250_SUBMIT_MULTI_IB with has_head_wait=true
    * where batch 0 succeeds (referencing slot->bo->va) and batch 1 fails must retire that gather slot
    * against next_value so it is never overwritten while batch 0 is still in flight. */
   {
      struct mock_host m2;
      struct radv_wddm2_winsys *ws2 = create_mock_winsys(&m2, GFX11, true);
      CHECK(ws2 != NULL);
      if (ws2) {
         struct radeon_winsys_ctx *ctx2 = NULL;
         CHECK(ws2->base.ctx_create(&ws2->base, RADEON_CTX_PRIORITY_MEDIUM, &ctx2) == VK_SUCCESS && ctx2 != NULL);
         struct radv_wddm2_ctx *wctx2 = radv_wddm2_ctx(ctx2);
         struct radv_wddm2_queue *gfx_q2 = &wctx2->per_ip[AMD_IP_GFX].queue;

         struct ac_cmdbuf *pre2 = make_test_cs(ws2, AMD_IP_GFX, 8);
         struct ac_cmdbuf *ibs2[14];
         for (unsigned i = 0; i < 14; i++)
            ibs2[i] = make_test_cs(ws2, AMD_IP_GFX, 8);

         struct radv_winsys_submit_info prime2 = {
            .ip_type = AMD_IP_GFX,
            .cs_count = 1,
            .cs_array = &ibs2[0],
            .bc250_pipeline_sync = true,
         };
         CHECK(ws2->base.cs_submit(ctx2, &prime2, 0, NULL, 0, NULL) == VK_SUCCESS);
         CHECK(gfx_q2->bc250_progress.wait_value == 1u);

         const unsigned slot_idx = gfx_q2->bc250_gather_index;
         CHECK(gfx_q2->bc250_gather[slot_idx].retire_value == 0u);

         struct ac_cmdbuf *pre2_arr[1] = { pre2 };
         struct radv_winsys_submit_info split2 = {
            .ip_type = AMD_IP_GFX,
            .cs_count = 14,
            .cs_array = ibs2,
            .initial_preamble_count = 1,
            .initial_preamble_cs = pre2_arr,
            .bc250_pipeline_sync = true,
         };
         /* Batch 0 (head_wait + pre2 + 14 CS = 16 IBs) succeeds; Batch 1 (progress) fails. */
         m2.fail_after_submits = 1;
         m2.fail_next_submits = 1;
         mock_reset_records(&m2);
         CHECK(ws2->base.cs_submit(ctx2, &split2, 0, NULL, 0, NULL) == VK_ERROR_DEVICE_LOST);
         CHECK(m2.submit_rec_count == 1u);
         CHECK(gfx_q2->bc250_progress_repaired == true);
         CHECK(gfx_q2->bc250_progress.wait_value == 1u);
         CHECK(gfx_q2->bc250_gather[slot_idx].retire_value == 2u);

         retire_all_fences(&m2, wctx2);
         for (unsigned i = 0; i < 14; i++)
            ws2->base.cs_destroy(ibs2[i]);
         ws2->base.cs_destroy(pre2);
         ws2->base.ctx_destroy(ctx2);
         destroy_mock_winsys(ws2, &m2);
      }
   }

   printf("ok  test_failure_safety_and_defensive_fallback\n");
}

/* 10. GFX10 (gfx1013) initial_preamble_cs sets AC_BARRIER_PFP_SYNC_ME (ENGINE_SEL=PFP in ACQUIRE_MEM). */
static void
test_gfx10_initial_preamble_pfp_sync_me(void)
{
   const enum ac_barrier_flags gfx10_init =
      radv_queue_preamble_flush_bits(RADV_QUEUE_GENERAL, GFX10, 1, false);
   CHECK((gfx10_init & (AC_BARRIER_INV_L2 | AC_BARRIER_PFP_SYNC_ME)) ==
         (AC_BARRIER_INV_L2 | AC_BARRIER_PFP_SYNC_ME));
   CHECK((gfx10_init & (AC_BARRIER_SYNC_VS | AC_BARRIER_SYNC_PS | AC_BARRIER_SYNC_CS)) == 0);

   uint32_t pm4_buf[64];
   struct ac_cmdbuf cmd = { .buf = pm4_buf, .max_dw = ARRAY_SIZE(pm4_buf) };
   enum ac_rgp_flush_bits rgp = 0;
   struct ac_barrier_state barrier = {
      .flags = gfx10_init,
      .pws_acquire_point = AC_PWS_ACQUIRE_POINT_PFP,
   };
   ac_emit_barrier(&cmd, GFX10, AMD_IP_GFX, &barrier, NULL, &rgp);
   CHECK(cmd.cdw > 0);

   bool found_acquire_pfp = false;
   bool found_separate_pfp_sync_me = false;
   for (unsigned i = 0; i < cmd.cdw;) {
      const uint32_t hdr = pm4_buf[i];
      const uint32_t op = PKT3_IT_OPCODE_G(hdr);
      const uint32_t len = (hdr == PKT3_NOP_PAD) ? 1u : (PKT_COUNT_G(hdr) + 2u);
      if (op == PKT3_ACQUIRE_MEM && i + 1 < cmd.cdw) {
         if (G_581A_ENGINE_SEL(pm4_buf[i + 1]) == V_581A_PREFETCH_PARSER)
            found_acquire_pfp = true;
      }
      if (op == PKT3_PFP_SYNC_ME)
         found_separate_pfp_sync_me = true;
      i += len;
   }
   CHECK(found_acquire_pfp);
   CHECK(!found_separate_pfp_sync_me);
   printf("ok  test_gfx10_initial_preamble_pfp_sync_me\n");
}

int
main(void)
{
   test_cap_query_and_per_queue_opt_in();
   test_first_busy_idle_and_sibling_multi_ib();
   test_32bit_wraparound();
   test_multi_batch_and_legacy_gather();
   test_gang_submit();
   test_failure_safety_and_defensive_fallback();
   test_gfx10_initial_preamble_pfp_sync_me();

   printf("radv_wddm2_pipeline_sync_test: checks=%u failures=%u\n", checks, failures);
   return failures ? 1 : 0;
}
