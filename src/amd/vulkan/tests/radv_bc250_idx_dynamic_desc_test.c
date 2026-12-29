/* SPDX-License-Identifier: MIT */
/*
 * Copyright 2026 D-Ogi
 *
 * Host unit tests for BC-250 index-pass dynamic descriptor propagation,
 * multi-set offset layout preservation, independent-sets handling, zero-drift
 * control parity, and dynamic-descriptor SGPR validation.
 */
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ac_gpu_info.h"
#include "amdgfxregs.h"
#include "meta/radv_meta.h"
#include "nir/nir_builder.h"
#include "radv_bc250.h"
#include "radv_descriptor_set.h"
#include "radv_device.h"
#include "radv_entrypoints.h"
#include "radv_instance.h"
#include "radv_physical_device.h"
#include "radv_pipeline_compute.h"
#include "radv_pipeline_graphics.h"
#include "radv_pipeline_layout.h"
#include "radv_radeon_winsys.h"
#include "radv_shader.h"
#include "util/bc250_host_bootstrap.h"
#include "util/macros.h"
#include "util/mesa-blake3.h"
#include "vk_alloc.h"
#include "vk_common_entrypoints.h"
#include "vk_pipeline_cache.h"
#include "vk_shader_module.h"
#include "winsys/wddm2/radv_wddm2_bc250.h"
#include "winsys/wddm2/radv_wddm2_bc250_caps.h"
#include "winsys/wddm2/radv_wddm2_bo.h"
#include "winsys/wddm2/radv_wddm2_cs.h"
#include "winsys/wddm2/radv_wddm2_winsys.h"

static unsigned checks, failures;

#define CHECK(cond)                                                                                                    \
   do {                                                                                                                \
      checks++;                                                                                                        \
      if (!(cond)) {                                                                                                   \
         failures++;                                                                                                   \
         fprintf(stderr, "FAIL %s:%u: %s\n", __func__, __LINE__, #cond);                                              \
      }                                                                                                                \
   } while (0)

#define CHECKF(cond, ...)                                                                                              \
   do {                                                                                                                \
      checks++;                                                                                                        \
      if (!(cond)) {                                                                                                   \
         failures++;                                                                                                   \
         fprintf(stderr, "FAIL %s:%u: %s: ", __func__, __LINE__, #cond);                                              \
         fprintf(stderr, __VA_ARGS__);                                                                                 \
         fputc('\n', stderr);                                                                                          \
      }                                                                                                                \
   } while (0)

static void *VKAPI_PTR
test_vk_alloc(void *user, size_t size, size_t align, VkSystemAllocationScope scope)
{
   (void)user;
   (void)scope;
   if (align < sizeof(void *))
      align = sizeof(void *);
   return _aligned_malloc(MAX2(size, 1u), align);
}

static void *VKAPI_PTR
test_vk_realloc(void *user, void *orig, size_t size, size_t align, VkSystemAllocationScope scope)
{
   (void)user;
   (void)scope;
   if (align < sizeof(void *))
      align = sizeof(void *);
   if (!orig)
      return _aligned_malloc(MAX2(size, 1u), align);
   return _aligned_realloc(orig, MAX2(size, 1u), align);
}

static void VKAPI_PTR
test_vk_free(void *user, void *ptr)
{
   (void)user;
   _aligned_free(ptr);
}

static const VkAllocationCallbacks test_allocator = {
   .pfnAllocation = test_vk_alloc,
   .pfnReallocation = test_vk_realloc,
   .pfnFree = test_vk_free,
};

struct mock_alloc {
   uint32_t handle;
   uint64_t va;
   uint64_t size;
   void *cpu_mem;
};

struct mock_host {
   uint32_t next_handle;
   uint64_t next_va;
   uint64_t next_va_32;
   struct mock_alloc allocs[1024];
   unsigned alloc_count;
   uint64_t fence_values[32];
   unsigned fence_count;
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
   case BC250_HOST_REPORT_LOST:
   case BC250_HOST_DestroyAllocation2:
   case BC250_HOST_FreeGpuVirtualAddress:
   case BC250_HOST_MakeResident:
   case BC250_HOST_Evict:
   case BC250_HOST_Unlock2:
   case BC250_HOST_DestroyContext:
   case BC250_HOST_DestroySynchronizationObject:
   case BC250_HOST_WaitForSynchronizationObjectFromCpu:
   case BC250_HOST_WaitForSynchronizationObjectFromGpu:
   case BC250_HOST_SignalSynchronizationObjectFromCpu:
   case BC250_HOST_SubmitCommand:
      return STATUS_SUCCESS;

   case BC250_HOST_PUBLISH_PROGRESS: {
      const struct bc250_host_progress *p = (const struct bc250_host_progress *)arg;
      if (p && p->cpu_address && p->value > *(volatile const uint64_t *)p->cpu_address)
         *(volatile uint64_t *)(uintptr_t)p->cpu_address = p->value;
      return STATUS_SUCCESS;
   }

   case BC250_HOST_CreateAllocation2: {
      D3DKMT_CREATEALLOCATION *ca = (D3DKMT_CREATEALLOCATION *)arg;
      if (m->alloc_count >= ARRAY_SIZE(m->allocs))
         return STATUS_NO_MEMORY;
      struct mock_alloc *a = &m->allocs[m->alloc_count++];
      memset(a, 0, sizeof(*a));
      a->handle = ++m->next_handle;
      if (ca->pAllocationInfo2 &&
          ca->pAllocationInfo2[0].PrivateDriverDataSize == sizeof(struct bc250_alloc_blob)) {
         struct bc250_alloc_blob blob;
         memcpy(&blob, ca->pAllocationInfo2[0].pPrivateDriverData, sizeof(blob));
         a->size = blob.alloc_size;
      } else {
         a->size = 65536;
      }
      a->cpu_mem = calloc(1, (size_t)MAX2(a->size, 4096ull));
      if (!a->cpu_mem)
         return STATUS_NO_MEMORY;
      ca->pAllocationInfo2[0].hAllocation = a->handle;
      return STATUS_SUCCESS;
   }

   case BC250_HOST_MapGpuVirtualAddress: {
      D3DDDI_MAPGPUVIRTUALADDRESS *mv = (D3DDDI_MAPGPUVIRTUALADDRESS *)arg;
      struct mock_alloc *a = mock_find_alloc(m, mv->hAllocation);
      uint64_t bytes = mv->SizeInPages * 4096ull;
      uint64_t step = (bytes + 0xffffull) & ~0xffffull;
      uint64_t va;
      if (mv->BaseAddress) {
         va = mv->BaseAddress;
      } else if (mv->MaximumAddress && mv->MaximumAddress <= RADV_WDDM2_HEAP_START) {
         va = m->next_va_32;
         m->next_va_32 += step;
      } else {
         va = m->next_va;
         m->next_va += step;
      }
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

   case BC250_HOST_SignalSynchronizationObjectFromGpu2: {
      const D3DKMT_SIGNALSYNCHRONIZATIONOBJECTFROMGPU2 *sig =
         (const D3DKMT_SIGNALSYNCHRONIZATIONOBJECTFROMGPU2 *)arg;
      for (unsigned i = 0; i < m->fence_count; i++) {
         if (sig->ObjectCount > 0 && sig->MonitoredFenceValueArray[0] > m->fence_values[i])
            m->fence_values[i] = sig->MonitoredFenceValueArray[0];
      }
      return STATUS_SUCCESS;
   }

   default:
      return STATUS_NOT_IMPLEMENTED;
   }
}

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

static void
build_bc250_test_blob(uint8_t blob[1472])
{
   struct drm_amdgpu_info_device dev;
   memset(blob, 0, 1472);
   memset(&dev, 0, sizeof(dev));

   wr32(blob, 0, BC250_CAPS_MAGIC);
   wr32(blob, 4, 3u);
   wr32(blob, 8, 1472u);
   wr32(blob, 12, BC250_CAPS_F_MULTI_IB_SUBMIT);

   dev.device_id = 0x13feu;
   dev.chip_rev = 0x00u;
   dev.external_rev = 0x84u; /* GFX1013 */
   dev.family = FAMILY_NV;
   dev.num_shader_engines = 2u;
   dev.num_shader_arrays_per_engine = 2u;
   dev.gpu_counter_freq = 100000u;
   dev.max_engine_clock = 2000000u;
   dev.max_memory_clock = 1000000u;
   dev.cu_active_number = 24u;
   dev.cu_bitmap[0][0] = 0x3fu;
   dev.cu_bitmap[0][1] = 0x3fu;
   dev.cu_bitmap[1][0] = 0x3fu;
   dev.cu_bitmap[1][1] = 0x3fu;
   dev.cu_ao_bitmap[0][0] = 0x3fu;
   dev.cu_ao_bitmap[0][1] = 0x3fu;
   dev.cu_ao_bitmap[1][0] = 0x3fu;
   dev.cu_ao_bitmap[1][1] = 0x3fu;
   dev.enabled_rb_pipes_mask = 0xffffu;
   dev.num_rb_pipes = 16u;
   dev.num_hw_gfx_contexts = 8u;
   dev.virtual_address_offset = 0x200000ull;
   dev.virtual_address_max = 0x0000ffff80000000ull;
   dev.virtual_address_alignment = 4096u;
   dev.pte_fragment_size = 2u * 1024u * 1024u;
   dev.gart_page_size = 4096u;
   dev.num_tcc_blocks = 8u;
   dev.tcp_cache_size = 16u;
   dev.gl1c_cache_size = 128u;
   dev.gl2c_cache_size = 4096u;
   dev.vram_type = AMDGPU_VRAM_TYPE_GDDR6;
   dev.vram_bit_width = 256u;
   memcpy(blob + BC250_OFF_DEVICE, &dev, sizeof(dev));

   wr64(blob, BC250_OFF_MEMORY + 0 * 32, 12ull << 30);
   wr64(blob, BC250_OFF_MEMORY + 1 * 32, 12ull << 30);
   wr64(blob, BC250_OFF_MEMORY + 2 * 32, 4ull << 30);

   wr32(blob, BC250_OFF_HW_IP_MASK, (1u << AMD_IP_GFX) | (1u << AMD_IP_COMPUTE) | (1u << AMD_IP_SDMA));
   wr32(blob, BC250_OFF_HW_IP + AMD_IP_GFX * 40u + 0, 10u);
   wr32(blob, BC250_OFF_HW_IP + AMD_IP_GFX * 40u + 4, 1u);
   wr32(blob, BC250_OFF_HW_IP + AMD_IP_GFX * 40u + 16, 256u);
   wr32(blob, BC250_OFF_HW_IP + AMD_IP_GFX * 40u + 20, 32u);
   wr32(blob, BC250_OFF_HW_IP + AMD_IP_GFX * 40u + 24, 1u);
   wr32(blob, BC250_OFF_HW_IP + AMD_IP_GFX * 40u + 28, 0x0a0103u);
   wr32(blob, BC250_OFF_HW_IP_INST + AMD_IP_GFX * 4u, 1u);
   wr32(blob, BC250_OFF_HW_IP + AMD_IP_COMPUTE * 40u + 0, 10u);
   wr32(blob, BC250_OFF_HW_IP + AMD_IP_COMPUTE * 40u + 4, 1u);
   wr32(blob, BC250_OFF_HW_IP + AMD_IP_COMPUTE * 40u + 16, 256u);
   wr32(blob, BC250_OFF_HW_IP + AMD_IP_COMPUTE * 40u + 20, 32u);
   wr32(blob, BC250_OFF_HW_IP + AMD_IP_COMPUTE * 40u + 24, 1u);
   wr32(blob, BC250_OFF_HW_IP + AMD_IP_COMPUTE * 40u + 28, 0x0a0103u);
   wr32(blob, BC250_OFF_HW_IP_INST + AMD_IP_COMPUTE * 4u, 1u);
   wr32(blob, BC250_OFF_HW_IP + AMD_IP_SDMA * 40u + 0, 5u);
   wr32(blob, BC250_OFF_HW_IP + AMD_IP_SDMA * 40u + 4, 0u);
   wr32(blob, BC250_OFF_HW_IP + AMD_IP_SDMA * 40u + 16, 256u);
   wr32(blob, BC250_OFF_HW_IP + AMD_IP_SDMA * 40u + 20, 4u);
   wr32(blob, BC250_OFF_HW_IP + AMD_IP_SDMA * 40u + 24, 1u);
   wr32(blob, BC250_OFF_HW_IP + AMD_IP_SDMA * 40u + 28, 0x050000u);
   wr32(blob, BC250_OFF_HW_IP_INST + AMD_IP_SDMA * 4u, 1u);

   wr32(blob, BC250_OFF_MAX_IBS + AMD_IP_GFX * 4u, 16u);
   wr32(blob, BC250_OFF_MAX_IBS + AMD_IP_COMPUTE * 4u, 16u);
   wr32(blob, BC250_OFF_MAX_IBS + AMD_IP_SDMA * 4u, 4u);
   wr32(blob, BC250_OFF_GB_ADDR, 0x00100044u);
   wr32(blob, BC250_OFF_DRM_MAJOR, 3u);
   wr32(blob, BC250_OFF_DRM_MAJOR + 4, 57u);
   wr32(blob, BC250_OFF_NODE_MASK, 0x7u);
}

static struct radeon_info *
mock_query_info(struct radeon_winsys *_ws)
{
   struct radv_wddm2_winsys *ws = radv_wddm2_winsys(_ws);
   return &ws->gpu_info;
}

static uint64_t
mock_query_value(struct radeon_winsys *_ws, enum radeon_value_id value)
{
   (void)_ws;
   (void)value;
   return 0;
}

static struct radv_shader_part *
test_create_ps_epilog(struct radv_device *device, const void *_key)
{
   struct radv_ps_epilog_key *key = (struct radv_ps_epilog_key *)_key;
   return radv_create_ps_epilog(device, key, NULL);
}

static uint32_t
test_hash_ps_epilog(const void *key_)
{
   const struct radv_ps_epilog_key *key = key_;
   return _mesa_hash_data(key, sizeof(*key));
}

static bool
test_cmp_ps_epilog(const void *a_, const void *b_)
{
   const struct radv_ps_epilog_key *a = a_;
   const struct radv_ps_epilog_key *b = b_;
   return memcmp(a, b, sizeof(*a)) == 0;
}

static struct radv_shader_part_cache_ops test_ps_epilog_ops = {
   .create = test_create_ps_epilog,
   .hash = test_hash_ps_epilog,
   .equals = test_cmp_ps_epilog,
};

struct test_env {
   struct mock_host host;
   struct radv_wddm2_winsys *ws;
   struct radeon_winsys_ctx *ctx;
   struct radv_instance *instance;
   struct radv_physical_device *pdev;
   struct radv_device *device;
};

static bool
test_env_init(struct test_env *e)
{
   memset(e, 0, sizeof(*e));
   e->host.next_handle = 0x100u;
   e->host.next_va = RADV_WDDM2_HEAP_START;
   e->host.next_va_32 = RADV_WDDM2_32BIT_HEAP_START;

   struct radv_wddm2_winsys *ws = calloc(1, sizeof(*ws));
   if (!ws)
      return false;
   e->ws = ws;

   uint8_t blob[1472];
   struct drm_amdgpu_info_device amd_dev;
   struct drm_amdgpu_memory_info amd_mem;
   bool multi_ib = false;
   build_bc250_test_blob(blob);
   memset(&amd_dev, 0, sizeof(amd_dev));
   memset(&amd_mem, 0, sizeof(amd_mem));
   if (!radv_wddm2_parse_bc250_caps_blob(blob, sizeof(blob), false, false,
                                         (uint32_t)(RADV_WDDM2_32BIT_HEAP_START >> 32), 0u, &amd_dev, &amd_mem,
                                         &ws->gpu_info, &multi_ib))
      return false;

   ws->refcount = 1;
   ws->bc250 = true;
   ws->bc250_multi_ib_submit = multi_ib;
   ws->chain_ib = true;
   ws->adapter_h = 0x10u;
   ws->device_h = 0x20u;
   ws->paging_queue_h = 0x30u;
   ws->paging_fence_h = 0x34u;
   ws->bc250_gather_slots = 8;
   ws->bc250_progress_gpu = false;
   ws->host.sType = BC250_HOST_STYPE;
   ws->host.version = BC250_HOST_VERSION;
   ws->host.size = sizeof(ws->host);
   ws->host.identity = (void *)(uintptr_t)0xdeadbeef;
   ws->host.userdata = &e->host;
   ws->host.dispatch = mock_dispatch;
   ws->base.query_info = mock_query_info;
   ws->base.query_value = mock_query_value;

   radv_winsys_bo_list_init(&ws->global_bo_list);
   radv_wddm2_bo_init_functions(ws);
   radv_wddm2_cs_init_functions(ws);

   if (ws->base.ctx_create(&ws->base, RADEON_CTX_PRIORITY_MEDIUM, &e->ctx) != VK_SUCCESS)
      return false;

   e->instance = calloc(1, sizeof(*e->instance));
   e->pdev = calloc(1, sizeof(*e->pdev));
   e->device = calloc(1, sizeof(*e->device));
   if (!e->instance || !e->pdev || !e->device)
      return false;

   vk_object_base_instance_init(&e->instance->vk, &e->instance->vk.base, VK_OBJECT_TYPE_INSTANCE);
   e->instance->vk.alloc = test_allocator;
   vk_instance_dispatch_table_from_entrypoints(&e->instance->vk.dispatch_table, &radv_instance_entrypoints, true);
   vk_instance_dispatch_table_from_entrypoints(&e->instance->vk.dispatch_table, &vk_common_instance_entrypoints, false);
   list_inithead(&e->instance->vk.debug_utils.instance_callbacks);
   list_inithead(&e->instance->vk.debug_utils.callbacks);
   list_inithead(&e->instance->vk.debug_report.callbacks);
   simple_mtx_init(&e->instance->shader_dump_mtx, mtx_plain);

   vk_object_base_init(NULL, &e->pdev->vk.base, VK_OBJECT_TYPE_PHYSICAL_DEVICE);
   e->pdev->vk.instance = &e->instance->vk;
   vk_physical_device_dispatch_table_from_entrypoints(&e->pdev->vk.dispatch_table, &radv_physical_device_entrypoints,
                                                      true);
   vk_physical_device_dispatch_table_from_entrypoints(&e->pdev->vk.dispatch_table,
                                                      &vk_common_physical_device_entrypoints, false);
   e->pdev->ws = &ws->base;
   e->pdev->info = ws->gpu_info;
   e->pdev->addrlib = ac_addrlib_create(&e->pdev->info, &e->pdev->info.max_alignment);
   if (!e->pdev->addrlib)
      return false;
   e->pdev->use_llvm = false;
   e->pdev->use_ngg = true;
   e->pdev->use_fmask = true;
   e->pdev->use_hiz = true;
   e->pdev->dcc_msaa_allowed = true;
   e->pdev->cs_wave_size = 64;
   e->pdev->ge_wave_size = 64;
   e->pdev->ps_wave_size = 64;
   e->pdev->rt_wave_size = 64;
   e->pdev->vk.properties.subgroupSize = 64;
   e->pdev->vk.properties.minSubgroupSize = 32;
   e->pdev->vk.properties.maxSubgroupSize = 64;
   e->pdev->vk.properties.imageDescriptorSize = 32;
   e->pdev->vk.properties.imageDescriptorAlignment = 32;
   e->pdev->vk.properties.bufferDescriptorSize = 16;
   e->pdev->vk.properties.bufferDescriptorAlignment = 16;
   e->pdev->vk.properties.samplerDescriptorSize = 16;
   e->pdev->vk.properties.samplerDescriptorAlignment = 16;
   e->pdev->vk_queue_to_radv[0] = RADV_QUEUE_GENERAL;
   e->pdev->vk_queue_to_radv[1] = RADV_QUEUE_COMPUTE;
   e->pdev->vk_queue_to_radv[2] = RADV_QUEUE_TRANSFER;

   vk_object_base_init(&e->device->vk, &e->device->vk.base, VK_OBJECT_TYPE_DEVICE);
   e->device->vk.physical = &e->pdev->vk;
   e->device->vk.alloc = test_allocator;
   e->device->ws = &ws->base;
   e->device->memory_types_allowed = ~0u;
   vk_device_dispatch_table_from_entrypoints(&e->device->vk.dispatch_table, &radv_device_entrypoints, true);
   vk_device_dispatch_table_from_entrypoints(&e->device->vk.dispatch_table, &vk_common_device_entrypoints, false);

   simple_mtx_init(&e->device->ctx_roll_mtx, mtx_plain);
   simple_mtx_init(&e->device->storage_primaries_lock, mtx_plain);
   simple_mtx_init(&e->device->trace_mtx, mtx_plain);
   simple_mtx_init(&e->device->rt_handles_mtx, mtx_plain);
   simple_mtx_init(&e->device->pso_cache_stats_mtx, mtx_plain);
   simple_mtx_init(&e->device->blit_queue_mtx, mtx_plain);
   simple_mtx_init(&e->device->fault.mtx, mtx_plain);
   mtx_init(&e->device->overallocation_mutex, mtx_plain);
   mtx_init(&e->device->pstate_mtx, mtx_plain);
   cnd_init(&e->device->pstate_cond);

   radv_init_shader_arenas(e->device);
   radv_shader_part_cache_init(&e->device->ps_epilogs, &test_ps_epilog_ops);
   e->device->sample_locations_1x[0][0] = 0.5f;
   e->device->sample_locations_1x[0][1] = 0.5f;

   const VkPipelineCacheCreateInfo pc_ci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO,
   };
   const struct vk_pipeline_cache_create_info pc_info = {
      .pCreateInfo = &pc_ci,
      .skip_disk_cache = true,
   };
   e->device->mem_cache = vk_pipeline_cache_create(&e->device->vk, &pc_info, NULL);
   if (!e->device->mem_cache)
      return false;

   e->device->dispatch_initiator =
      S_00B800_COMPUTE_SHADER_EN(1) | S_00B800_ORDER_MODE_GFX6(1) | S_00B800_TUNNEL_ENABLE(1);
   e->device->dispatch_initiator_task = e->device->dispatch_initiator | S_00B800_DISABLE_DISP_PREMPT_EN(1);

   struct radv_compiler_info ci = {
      .ac = &e->pdev->info.compiler_info,
      .mem_cache = e->device->mem_cache,
      .hw =
         {
            .address32_hi = e->pdev->info.address32_hi,
            .instr_prefetch_distance = e->pdev->info.instr_prefetch_distance,
            .rbplus_allowed = e->pdev->info.rbplus_allowed,
         },
      .key =
         {
            .use_llvm = false,
            .use_ngg = true,
            .use_fmask = true,
            .ge_wave_size = 64,
            .ps_wave_size = 64,
            .cs_wave_size = 64,
            .rt_wave_size = 64,
         },
      .bc250x =
         {
            .idxpass = 1,
         },
      .debug =
         {
            .debug_report = &e->instance->vk.debug_report,
            .debug_nir = &e->device->debug_nir,
            .shader_dump_mtx = &e->instance->shader_dump_mtx,
            .family = e->pdev->info.family,
         },
      .rra_trace = &e->device->rra_trace,
      .cache_disabled = true,
      .sampled_image_desc_size = radv_get_sampled_image_desc_size(e->pdev),
      .combined_image_sampler_desc_size = radv_get_combined_image_sampler_desc_size(e->pdev),
      .combined_image_sampler_offset = radv_get_combined_image_sampler_offset(e->pdev),
      .sampler_descriptor_size = 16,
      .sampler_descriptor_alignment = 16,
      .image_descriptor_size = 32,
      .image_descriptor_alignment = 32,
      .buffer_descriptor_size = 16,
      .buffer_descriptor_alignment = 16,
      .subgroup_size = 64,
      .min_subgroup_size = 32,
      .max_subgroup_size = 64,
   };
   radv_get_nir_options(&ci);
   radv_init_ps_epilog_format_infos(&ci);
   e->device->compiler_info = ci;

   if (radv_device_init_meta(e->device) != VK_SUCCESS)
      return false;

   return true;
}

static void
test_env_finish(struct test_env *e)
{
   if (e->device) {
      radv_shader_part_cache_finish(e->device, &e->device->ps_epilogs);
      radv_device_finish_meta(e->device);
      if (e->device->mem_cache)
         vk_pipeline_cache_destroy(e->device->mem_cache, NULL);
      radv_destroy_shader_arenas(e->device);
      simple_mtx_destroy(&e->device->ctx_roll_mtx);
      simple_mtx_destroy(&e->device->storage_primaries_lock);
      simple_mtx_destroy(&e->device->trace_mtx);
      simple_mtx_destroy(&e->device->rt_handles_mtx);
      simple_mtx_destroy(&e->device->pso_cache_stats_mtx);
      simple_mtx_destroy(&e->device->blit_queue_mtx);
      simple_mtx_destroy(&e->device->fault.mtx);
      mtx_destroy(&e->device->overallocation_mutex);
      mtx_destroy(&e->device->pstate_mtx);
      cnd_destroy(&e->device->pstate_cond);
   }
   if (e->ctx)
      e->ws->base.ctx_destroy(e->ctx);
   if (e->ws) {
      radv_wddm2_deferred_finish(e->ws);
      radv_wddm2_bo_pool_finish(e->ws);
#ifdef AMDGPU_WDDM_LAB_FLAVOUR
      simple_mtx_destroy(&e->ws->omitted_primaries.lock);
#endif
   }
   if (e->instance)
      simple_mtx_destroy(&e->instance->shader_dump_mtx);
   if (e->pdev && e->pdev->addrlib)
      ac_addrlib_destroy(e->pdev->addrlib);
   free(e->device);
   free(e->pdev);
   free(e->instance);
   for (unsigned i = 0; i < e->host.alloc_count; i++)
      free(e->host.allocs[i].cpu_mem);
   free(e->ws);
}

static nir_def *
load_buf_vec4(nir_builder *b, uint32_t set, uint32_t binding, bool is_ssbo, nir_def *byte_offset)
{
   const nir_descriptor_type desc_type =
      is_ssbo ? nir_descriptor_type_storage_buffer : nir_descriptor_type_uniform_buffer;
   const nir_resource_type res_type =
      is_ssbo ? nir_resource_type_read_only_storage_buffer : nir_resource_type_uniform_buffer;
   nir_def *idx = nir_vulkan_resource_index(b, 3, 32, nir_imm_int(b, 0), .desc_set = set, .binding = binding,
                                            .desc_type = desc_type, .resource_type = res_type);
   nir_def *desc = nir_load_vulkan_descriptor(b, 3, 32, idx, .desc_type = desc_type);
   nir_def *rsrc = nir_trim_vector(b, desc, 2);
   if (is_ssbo)
      return nir_load_ssbo(b, 4, 32, rsrc, byte_offset, .align_mul = 16, .access = ACCESS_NON_WRITEABLE);
   return nir_load_ubo(b, 4, 32, rsrc, byte_offset, .align_mul = 16, .range_base = 0, .range = 4096);
}

struct buf_ref {
   uint32_t set;
   uint32_t binding;
   bool is_ssbo;
};

/* Build a Mesh NIR shader:
 * - stored == false: V=64, P=63, numthreads=64, straight-line (unmodeled by
 *   radv_bc250_idx_cost_build -> automatic selects legacy replay, output_bytes == 0).
 * - stored == true:  V=256, P=128, numthreads=128, canonical 0-based loop with
 *   push-constant bound -> automatic selects stored outputs, output_bytes > 0.
 * Both modes feed the loaded buffer values into BOTH VARYING_SLOT_POS and
 * VARYING_SLOT_PRIMITIVE_INDICES so cs, cs_ind, and replay vs all keep live
 * dynamic-descriptor loads. */
static nir_shader *
build_mesh_shader(struct radv_device *device, bool stored, const struct buf_ref *refs, unsigned num_refs,
                  bool use_push_const)
{
   const unsigned V = stored ? 256u : 64u;
   const unsigned P = stored ? 128u : 63u;
   const unsigned threads = stored ? 128u : 64u;

   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_MESH, &device->compiler_info.nir_options[MESA_SHADER_MESH],
                                                  stored ? "test_mesh_stored" : "test_mesh_replay");
   b.shader->info.workgroup_size[0] = threads;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.min_subgroup_size = 64;
   b.shader->info.max_subgroup_size = 64;
   b.shader->info.mesh.max_vertices_out = V;
   b.shader->info.mesh.max_primitives_out = P;
   b.shader->info.mesh.primitive_type = MESA_PRIM_TRIANGLES;

   nir_set_vertex_and_primitive_count(&b, nir_imm_int(&b, V), nir_imm_int(&b, P), nir_imm_int(&b, 0));

   nir_def *tid = nir_load_local_invocation_index(&b);
   nir_def *off = nir_imul_imm(&b, tid, 16);

   nir_def *acc = nir_imm_ivec4(&b, 0x3f800000, 0, 0, 0x3f800000);
   for (unsigned i = 0; i < num_refs; i++) {
      nir_def *v = load_buf_vec4(&b, refs[i].set, refs[i].binding, refs[i].is_ssbo, off);
      acc = nir_iadd(&b, acc, v);
   }
   if (use_push_const) {
      nir_def *pc = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0), .base = 4, .range = 4);
      acc = nir_iadd(&b, acc, nir_vec4(&b, pc, pc, pc, pc));
   }

   nir_variable *pos =
      nir_variable_create(b.shader, nir_var_shader_out, glsl_array_type(glsl_vec4_type(), V, 0), "gl_Position");
   pos->data.location = VARYING_SLOT_POS;

   nir_variable *prim = nir_variable_create(b.shader, nir_var_shader_out, glsl_array_type(glsl_uvec_type(3), P, 0),
                                            "gl_PrimitiveTriangleIndicesEXT");
   prim->data.location = VARYING_SLOT_PRIMITIVE_INDICES;
   prim->data.per_primitive = true;

   if (stored) {
      nir_variable *val_var = nir_local_variable_create(b.impl, glsl_uint_type(), "val");
      nir_variable *step_var = nir_local_variable_create(b.impl, glsl_uint_type(), "step");
      nir_store_var(&b, val_var, nir_channel(&b, acc, 0), 1);
      nir_store_var(&b, step_var, nir_imm_int(&b, 0), 1);

      nir_loop *loop = nir_push_loop(&b);
      nir_def *n = nir_load_var(&b, step_var);
      nir_def *limit = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0), .base = 0, .range = 4);
      nir_if *stop = nir_push_if(&b, nir_uge(&b, n, limit));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, stop);

      nir_def *x = nir_load_var(&b, val_var);
      x = nir_ixor(&b, x, nir_ishl_imm(&b, x, 13));
      x = nir_ixor(&b, x, nir_ushr_imm(&b, x, 17));
      x = nir_ixor(&b, x, nir_ishl_imm(&b, x, 5));
      x = nir_iadd_imm(&b, nir_imul_imm(&b, x, 1664525), 1013904223);
      nir_store_var(&b, val_var, x, 1);
      nir_store_var(&b, step_var, nir_iadd_imm(&b, n, 1), 1);
      nir_pop_loop(&b, loop);

      nir_def *res = nir_load_var(&b, val_var);
      nir_def *out0 = nir_vec4(&b, res, nir_channel(&b, acc, 1), nir_channel(&b, acc, 2), nir_channel(&b, acc, 3));
      nir_def *out1 = nir_iadd_imm(&b, out0, 1);
      nir_store_deref(&b, nir_build_deref_array(&b, nir_build_deref_var(&b, pos), tid), out0, 0xf);
      nir_store_deref(&b, nir_build_deref_array(&b, nir_build_deref_var(&b, pos), nir_iadd_imm(&b, tid, 128)), out1,
                      0xf);

      nir_def *i0 = nir_iand_imm(&b, nir_iadd(&b, tid, res), V - 1);
      nir_def *i1 = nir_iand_imm(&b, nir_iadd_imm(&b, i0, 1), V - 1);
      nir_def *i2 = nir_iand_imm(&b, nir_iadd_imm(&b, i0, 2), V - 1);
      nir_store_deref(&b, nir_build_deref_array(&b, nir_build_deref_var(&b, prim), tid), nir_vec3(&b, i0, i1, i2), 0x7);
   } else {
      nir_store_deref(&b, nir_build_deref_array(&b, nir_build_deref_var(&b, pos), tid), acc, 0xf);

      nir_push_if(&b, nir_ult_imm(&b, tid, P));
      nir_def *bias = nir_iand_imm(&b, nir_channel(&b, acc, 0), 1);
      nir_def *i0 = tid;
      nir_def *i1 = nir_iand_imm(&b, nir_iadd(&b, nir_iadd_imm(&b, tid, 1), bias), V - 1);
      nir_def *i2 = nir_iand_imm(&b, nir_iadd_imm(&b, tid, 2), V - 1);
      nir_store_deref(&b, nir_build_deref_array(&b, nir_build_deref_var(&b, prim), tid), nir_vec3(&b, i0, i1, i2), 0x7);
      nir_pop_if(&b, NULL);
   }

   nir_shader_gather_info(b.shader, b.impl);
   nir_validate_shader(b.shader, "test mesh shader");
   return b.shader;
}

static nir_shader *
build_frag_shader(struct radv_device *device, const struct buf_ref *ref, bool use_push_const)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &device->compiler_info.nir_options[MESA_SHADER_FRAGMENT], "test_frag");

   nir_def *col = nir_imm_vec4(&b, 1.0f, 0.5f, 0.25f, 1.0f);
   if (ref) {
      nir_def *v = load_buf_vec4(&b, ref->set, ref->binding, ref->is_ssbo, nir_imm_int(&b, 0));
      col = nir_fadd(&b, col, v);
   }
   if (use_push_const) {
      nir_def *pc = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0), .base = 8, .range = 4);
      col = nir_fadd(&b, col, nir_vec4(&b, pc, pc, pc, pc));
   }

   nir_variable *out = nir_variable_create(b.shader, nir_var_shader_out, glsl_vec4_type(), "color");
   out->data.location = FRAG_RESULT_DATA0;
   nir_store_deref(&b, nir_build_deref_var(&b, out), col, 0xf);

   nir_shader_gather_info(b.shader, b.impl);
   nir_validate_shader(b.shader, "test frag shader");
   return b.shader;
}

struct shader_snapshot {
   bool present;
   blake3_hash hash;
   uint32_t code_size;
   uint32_t exec_size;
   bool loads_dynamic_offsets;
   int8_t dyn_sgpr_idx;
   struct radv_userdata_locations user_sgprs_locs;
};

static void
snapshot_shader(const struct radv_shader *s, struct shader_snapshot *out)
{
   memset(out, 0, sizeof(*out));
   out->dyn_sgpr_idx = -1;
   if (!s)
      return;
   out->present = true;
   memcpy(out->hash, s->hash, sizeof(out->hash));
   out->code_size = s->code_size;
   out->exec_size = s->exec_size;
   out->loads_dynamic_offsets = s->info.loads_dynamic_offsets;
   out->dyn_sgpr_idx = s->info.user_sgprs_locs.shader_data[AC_UD_DYNAMIC_DESCRIPTORS].sgpr_idx;
   out->user_sgprs_locs = s->info.user_sgprs_locs;
}

static void
print_snapshot(const char *tag, const char *stage, const struct shader_snapshot *snap)
{
   char hex[BLAKE3_HEX_LEN];
   _mesa_blake3_format(hex, snap->hash);
   printf("SHADER %s %-6s present=%u hash=%s code=%u exec=%u loads_dyn=%u dyn_sgpr=%d\n", tag, stage, snap->present,
          hex, snap->code_size, snap->exec_size, snap->loads_dynamic_offsets, (int)snap->dyn_sgpr_idx);
}

static void
check_snapshots_equal(const char *label, const char *stage, const struct shader_snapshot *a,
                      const struct shader_snapshot *b)
{
   char ha[BLAKE3_HEX_LEN], hb[BLAKE3_HEX_LEN];
   _mesa_blake3_format(ha, a->hash);
   _mesa_blake3_format(hb, b->hash);
   CHECKF(a->present && b->present, "%s %s present=%u/%u", label, stage, a->present, b->present);
   CHECKF(memcmp(a->hash, b->hash, sizeof(a->hash)) == 0, "%s %s hash mismatch: %s vs %s", label, stage, ha, hb);
   CHECKF(a->code_size == b->code_size, "%s %s code_size %u vs %u", label, stage, a->code_size, b->code_size);
   CHECKF(a->exec_size == b->exec_size, "%s %s exec_size %u vs %u", label, stage, a->exec_size, b->exec_size);
   CHECKF(memcmp(&a->user_sgprs_locs, &b->user_sgprs_locs, sizeof(a->user_sgprs_locs)) == 0,
          "%s %s user_sgprs_locs mismatch", label, stage);
}

static void
destroy_idx_pipeline(struct radv_device *device, struct radv_graphics_pipeline *pipeline)
{
   VkDevice dev = radv_device_to_handle(device);
   if (pipeline->bc250_idx_gfx)
      radv_DestroyPipeline(dev, pipeline->bc250_idx_gfx, NULL);
   if (pipeline->bc250_idx_cs)
      radv_DestroyPipeline(dev, pipeline->bc250_idx_cs, NULL);
   if (pipeline->bc250_idx_cs_ind)
      radv_DestroyPipeline(dev, pipeline->bc250_idx_cs_ind, NULL);
   if (pipeline->bc250_idx_setup)
      radv_DestroyPipeline(dev, pipeline->bc250_idx_setup, NULL);
   if (pipeline->bc250_idx_setup_batch)
      radv_DestroyPipeline(dev, pipeline->bc250_idx_setup_batch, NULL);
   if (pipeline->bc250_idx_layout)
      radv_DestroyPipelineLayout(dev, pipeline->bc250_idx_layout, NULL);
   if (pipeline->bc250_idx_setup_layout)
      radv_DestroyPipelineLayout(dev, pipeline->bc250_idx_setup_layout, NULL);
   memset(pipeline, 0, sizeof(*pipeline));
}

static void
run_idx_create(struct radv_device *device, VkPipelineLayout app_layout, nir_shader *mesh_nir, nir_shader *frag_nir,
               struct radv_graphics_pipeline *out_pipeline)
{
   memset(out_pipeline, 0, sizeof(*out_pipeline));

   const VkFormat color_fmt = VK_FORMAT_R8G8B8A8_UNORM;
   const VkPipelineRenderingCreateInfo rendering_ci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
      .colorAttachmentCount = 1,
      .pColorAttachmentFormats = &color_fmt,
   };
   const VkPipelineShaderStageCreateInfo stages[2] = {
      {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = VK_SHADER_STAGE_MESH_BIT_EXT,
         .module = vk_shader_module_handle_from_nir(mesh_nir),
         .pName = "main",
      },
      {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = VK_SHADER_STAGE_FRAGMENT_BIT,
         .module = vk_shader_module_handle_from_nir(frag_nir),
         .pName = "main",
      },
   };
   const VkViewport viewport = {0.0f, 0.0f, 64.0f, 64.0f, 0.0f, 1.0f};
   const VkRect2D scissor = {{0, 0}, {64, 64}};
   const VkPipelineViewportStateCreateInfo vp_state = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
      .viewportCount = 1,
      .pViewports = &viewport,
      .scissorCount = 1,
      .pScissors = &scissor,
   };
   const VkPipelineRasterizationStateCreateInfo rs_state = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
      .polygonMode = VK_POLYGON_MODE_FILL,
      .cullMode = VK_CULL_MODE_NONE,
      .frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE,
      .lineWidth = 1.0f,
   };
   const VkPipelineMultisampleStateCreateInfo ms_state = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
      .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
   };
   const VkPipelineColorBlendAttachmentState cb_att = {
      .colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT |
                        VK_COLOR_COMPONENT_A_BIT,
   };
   const VkPipelineColorBlendStateCreateInfo cb_state = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
      .attachmentCount = 1,
      .pAttachments = &cb_att,
   };
   const VkGraphicsPipelineCreateInfo gci = {
      .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
      .pNext = &rendering_ci,
      .stageCount = 2,
      .pStages = stages,
      .pViewportState = &vp_state,
      .pRasterizationState = &rs_state,
      .pMultisampleState = &ms_state,
      .pColorBlendState = &cb_state,
      .layout = app_layout,
      .renderPass = VK_NULL_HANDLE,
   };

   radv_bc250_idx_create(device, out_pipeline, &gci);
}

static void
check_all_idx_handles_null(const char *label, const struct radv_graphics_pipeline *p)
{
   CHECKF(p->bc250_idx_gfx == VK_NULL_HANDLE, "%s bc250_idx_gfx not NULL", label);
   CHECKF(p->bc250_idx_cs == VK_NULL_HANDLE, "%s bc250_idx_cs not NULL", label);
   CHECKF(p->bc250_idx_cs_ind == VK_NULL_HANDLE, "%s bc250_idx_cs_ind not NULL", label);
   CHECKF(p->bc250_idx_setup == VK_NULL_HANDLE, "%s bc250_idx_setup not NULL", label);
   CHECKF(p->bc250_idx_setup_batch == VK_NULL_HANDLE, "%s bc250_idx_setup_batch not NULL", label);
   CHECKF(p->bc250_idx_layout == VK_NULL_HANDLE, "%s bc250_idx_layout not NULL", label);
   CHECKF(p->bc250_idx_setup_layout == VK_NULL_HANDLE, "%s bc250_idx_setup_layout not NULL", label);
}

static VkDescriptorSetLayout
make_dsl(struct radv_device *device, const VkDescriptorSetLayoutBinding *bindings, uint32_t count)
{
   VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
   const VkDescriptorSetLayoutCreateInfo ci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .bindingCount = count,
      .pBindings = bindings,
   };
   VkResult res = radv_CreateDescriptorSetLayout(radv_device_to_handle(device), &ci, NULL, &dsl);
   CHECKF(res == VK_SUCCESS && dsl != VK_NULL_HANDLE, "CreateDescriptorSetLayout res=%d", res);
   return dsl;
}

static VkPipelineLayout
make_pl(struct radv_device *device, VkPipelineLayoutCreateFlags flags, const VkDescriptorSetLayout *dsls,
        uint32_t dsl_count, const VkPushConstantRange *pc, uint32_t pc_count)
{
   VkPipelineLayout pl = VK_NULL_HANDLE;
   const VkPipelineLayoutCreateInfo ci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .flags = flags,
      .setLayoutCount = dsl_count,
      .pSetLayouts = dsls,
      .pushConstantRangeCount = pc_count,
      .pPushConstantRanges = pc,
   };
   VkResult res = radv_CreatePipelineLayout(radv_device_to_handle(device), &ci, NULL, &pl);
   CHECKF(res == VK_SUCCESS && pl != VK_NULL_HANDLE, "CreatePipelineLayout res=%d", res);
   return pl;
}

/* Case 1: Matrix {UBO_DYNAMIC, SSBO_DYNAMIC} x {stored=false, stored=true} with MESH_BIT_EXT only. */
static void
test_case1_matrix(struct radv_device *device)
{
   const VkDescriptorType types[2] = {
      VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
      VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC,
   };
   const VkPushConstantRange pc = {
      .stageFlags = VK_SHADER_STAGE_MESH_BIT_EXT,
      .offset = 0,
      .size = 16,
   };

   for (unsigned ti = 0; ti < 2; ti++) {
      const bool is_ssbo = types[ti] == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC;
      const VkDescriptorSetLayoutBinding b0 = {
         .binding = 0,
         .descriptorType = types[ti],
         .descriptorCount = 1,
         .stageFlags = VK_SHADER_STAGE_MESH_BIT_EXT,
      };
      VkDescriptorSetLayout dsl = make_dsl(device, &b0, 1);
      VkPipelineLayout app_pl = make_pl(device, 0, &dsl, 1, &pc, 1);
      VK_FROM_HANDLE(radv_pipeline_layout, app_layout, app_pl);

      for (unsigned si = 0; si < 2; si++) {
         const bool stored = si != 0;
         const char *label = is_ssbo ? (stored ? "case1_ssbo_stored" : "case1_ssbo_replay")
                                     : (stored ? "case1_ubo_stored" : "case1_ubo_replay");
         const struct buf_ref ref = {.set = 0, .binding = 0, .is_ssbo = is_ssbo};
         nir_shader *mesh = build_mesh_shader(device, stored, &ref, 1, false);
         nir_shader *frag = build_frag_shader(device, NULL, false);

         struct radv_graphics_pipeline pipe;
         run_idx_create(device, app_pl, mesh, frag, &pipe);

         CHECKF(pipe.bc250_idx_gfx != VK_NULL_HANDLE, "%s bc250_idx_gfx NULL", label);
         CHECKF(pipe.bc250_idx_cs != VK_NULL_HANDLE, "%s bc250_idx_cs NULL", label);
         CHECKF(pipe.bc250_idx_cs_ind != VK_NULL_HANDLE, "%s bc250_idx_cs_ind NULL", label);
         CHECKF(pipe.bc250_idx_layout != VK_NULL_HANDLE, "%s bc250_idx_layout NULL", label);
         if (stored)
            CHECKF(pipe.bc250_idx_output_bytes > 0, "%s expected stored output_bytes > 0", label);
         else
            CHECKF(pipe.bc250_idx_output_bytes == 0, "%s expected replay output_bytes == 0, got %u", label,
                   pipe.bc250_idx_output_bytes);

         if (pipe.bc250_idx_cs != VK_NULL_HANDLE) {
            VK_FROM_HANDLE(radv_pipeline, cs_p, pipe.bc250_idx_cs);
            const struct radv_shader *cs_s = cs_p->shaders[MESA_SHADER_COMPUTE];
            CHECKF(cs_s && cs_s->info.loads_dynamic_offsets, "%s cs loads_dynamic_offsets=0", label);
            CHECKF(cs_s && cs_s->info.user_sgprs_locs.shader_data[AC_UD_DYNAMIC_DESCRIPTORS].sgpr_idx >= 0,
                   "%s cs AC_UD_DYNAMIC_DESCRIPTORS sgpr_idx=%d", label,
                   cs_s ? (int)cs_s->info.user_sgprs_locs.shader_data[AC_UD_DYNAMIC_DESCRIPTORS].sgpr_idx : -99);
         }
         if (pipe.bc250_idx_cs_ind != VK_NULL_HANDLE) {
            VK_FROM_HANDLE(radv_pipeline, ind_p, pipe.bc250_idx_cs_ind);
            const struct radv_shader *ind_s = ind_p->shaders[MESA_SHADER_COMPUTE];
            CHECKF(ind_s && ind_s->info.loads_dynamic_offsets, "%s cs_ind loads_dynamic_offsets=0", label);
            CHECKF(ind_s && ind_s->info.user_sgprs_locs.shader_data[AC_UD_DYNAMIC_DESCRIPTORS].sgpr_idx >= 0,
                   "%s cs_ind AC_UD_DYNAMIC_DESCRIPTORS sgpr_idx=%d", label,
                   ind_s ? (int)ind_s->info.user_sgprs_locs.shader_data[AC_UD_DYNAMIC_DESCRIPTORS].sgpr_idx : -99);
         }
         if (!stored && pipe.bc250_idx_gfx != VK_NULL_HANDLE) {
            VK_FROM_HANDLE(radv_pipeline, gfx_p, pipe.bc250_idx_gfx);
            const struct radv_shader *vs_s = gfx_p->shaders[MESA_SHADER_VERTEX];
            CHECKF(vs_s && vs_s->info.loads_dynamic_offsets, "%s vs loads_dynamic_offsets=0", label);
            CHECKF(vs_s && vs_s->info.user_sgprs_locs.shader_data[AC_UD_DYNAMIC_DESCRIPTORS].sgpr_idx >= 0,
                   "%s vs AC_UD_DYNAMIC_DESCRIPTORS sgpr_idx=%d", label,
                   vs_s ? (int)vs_s->info.user_sgprs_locs.shader_data[AC_UD_DYNAMIC_DESCRIPTORS].sgpr_idx : -99);
         }

         /* App pipeline layout and descriptor set layout must remain completely unmodified. */
         CHECKF(app_layout->dynamic_shader_stages == VK_SHADER_STAGE_MESH_BIT_EXT,
                "%s app_layout->dynamic_shader_stages mutated to 0x%x", label, app_layout->dynamic_shader_stages);
         VK_FROM_HANDLE(radv_descriptor_set_layout, set_layout, dsl);
         CHECKF(set_layout->dynamic_shader_stages == VK_SHADER_STAGE_MESH_BIT_EXT,
                "%s set_layout->dynamic_shader_stages mutated to 0x%x", label, set_layout->dynamic_shader_stages);

         destroy_idx_pipeline(device, &pipe);
         ralloc_free(mesh);
         ralloc_free(frag);
      }

      radv_DestroyPipelineLayout(radv_device_to_handle(device), app_pl, NULL);
      vk_common_DestroyDescriptorSetLayout(radv_device_to_handle(device), dsl, NULL);
   }
}

/* Case 2: Multi-set (sets 0..3 with NULL hole at set 1 + FS dynamic UBO + push constants). */
static void
test_case2_multiset(struct radv_device *device)
{
   const VkDescriptorSetLayoutBinding set0_b[1] = {
      {
         .binding = 0,
         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
         .descriptorCount = 1,
         .stageFlags = VK_SHADER_STAGE_MESH_BIT_EXT,
      },
   };
   const VkDescriptorSetLayoutBinding set2_b[2] = {
      {
         .binding = 0,
         .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
         .descriptorCount = 1,
         .stageFlags = VK_SHADER_STAGE_MESH_BIT_EXT,
      },
      {
         .binding = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
         .descriptorCount = 1,
         .stageFlags = VK_SHADER_STAGE_MESH_BIT_EXT,
      },
   };
   const VkDescriptorSetLayoutBinding set3_b[2] = {
      {
         .binding = 0,
         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC,
         .descriptorCount = 1,
         .stageFlags = VK_SHADER_STAGE_MESH_BIT_EXT,
      },
      {
         .binding = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
         .descriptorCount = 1,
         .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
      },
   };

   VkDescriptorSetLayout dsl0 = make_dsl(device, set0_b, 1);
   VkDescriptorSetLayout dsl2 = make_dsl(device, set2_b, 2);
   VkDescriptorSetLayout dsl3 = make_dsl(device, set3_b, 2);
   const VkDescriptorSetLayout sets[4] = {dsl0, VK_NULL_HANDLE, dsl2, dsl3};
   const VkPushConstantRange pc = {
      .stageFlags = VK_SHADER_STAGE_MESH_BIT_EXT | VK_SHADER_STAGE_FRAGMENT_BIT,
      .offset = 0,
      .size = 16,
   };
   VkPipelineLayout app_pl = make_pl(device, 0, sets, 4, &pc, 1);
   VK_FROM_HANDLE(radv_pipeline_layout, app_layout, app_pl);

   const struct buf_ref ms_refs[4] = {
      {.set = 0, .binding = 0, .is_ssbo = true},
      {.set = 2, .binding = 0, .is_ssbo = false},
      {.set = 2, .binding = 1, .is_ssbo = false},
      {.set = 3, .binding = 0, .is_ssbo = true},
   };
   const struct buf_ref fs_ref = {.set = 3, .binding = 1, .is_ssbo = false};

   for (unsigned si = 0; si < 2; si++) {
      const bool stored = si != 0;
      const char *label = stored ? "case2_multiset_stored" : "case2_multiset_replay";
      nir_shader *mesh = build_mesh_shader(device, stored, ms_refs, 4, true);
      nir_shader *frag = build_frag_shader(device, &fs_ref, true);

      struct radv_graphics_pipeline pipe;
      run_idx_create(device, app_pl, mesh, frag, &pipe);

      CHECKF(pipe.bc250_idx_gfx != VK_NULL_HANDLE, "%s bc250_idx_gfx NULL", label);
      CHECKF(pipe.bc250_idx_cs != VK_NULL_HANDLE, "%s bc250_idx_cs NULL", label);
      CHECKF(pipe.bc250_idx_cs_ind != VK_NULL_HANDLE, "%s bc250_idx_cs_ind NULL", label);
      CHECKF(pipe.bc250_idx_layout != VK_NULL_HANDLE, "%s bc250_idx_layout NULL", label);

      if (pipe.bc250_idx_layout != VK_NULL_HANDLE) {
         VK_FROM_HANDLE(radv_pipeline_layout, idx_layout, pipe.bc250_idx_layout);
         CHECKF(idx_layout->num_sets == 4, "%s num_sets=%u", label, idx_layout->num_sets);
         CHECKF(idx_layout->set[1].layout == NULL, "%s set[1] not NULL", label);
         CHECKF(idx_layout->set[2].dynamic_offset_start == 0, "%s set[2].dynamic_offset_start=%u", label,
                idx_layout->set[2].dynamic_offset_start);
         CHECKF(idx_layout->set[3].dynamic_offset_start == 2, "%s set[3].dynamic_offset_start=%u", label,
                idx_layout->set[3].dynamic_offset_start);
         CHECKF(idx_layout->dynamic_offset_count == 4, "%s dynamic_offset_count=%u", label,
                idx_layout->dynamic_offset_count);
      }

      if (pipe.bc250_idx_cs != VK_NULL_HANDLE && pipe.bc250_idx_cs_ind != VK_NULL_HANDLE &&
          pipe.bc250_idx_gfx != VK_NULL_HANDLE) {
         VK_FROM_HANDLE(radv_pipeline, cs_p, pipe.bc250_idx_cs);
         VK_FROM_HANDLE(radv_pipeline, ind_p, pipe.bc250_idx_cs_ind);
         VK_FROM_HANDLE(radv_pipeline, gfx_p, pipe.bc250_idx_gfx);
         const struct radv_shader *cs_s = cs_p->shaders[MESA_SHADER_COMPUTE];
         const struct radv_shader *ind_s = ind_p->shaders[MESA_SHADER_COMPUTE];
         const struct radv_shader *vs_s = gfx_p->shaders[MESA_SHADER_VERTEX];
         const struct radv_shader *fs_s = gfx_p->shaders[MESA_SHADER_FRAGMENT];

         CHECKF(cs_s && cs_s->info.user_sgprs_locs.shader_data[AC_UD_DYNAMIC_DESCRIPTORS].sgpr_idx >= 0,
                "%s cs dyn sgpr=%d", label,
                cs_s ? (int)cs_s->info.user_sgprs_locs.shader_data[AC_UD_DYNAMIC_DESCRIPTORS].sgpr_idx : -99);
         CHECKF(ind_s && ind_s->info.user_sgprs_locs.shader_data[AC_UD_DYNAMIC_DESCRIPTORS].sgpr_idx >= 0,
                "%s cs_ind dyn sgpr=%d", label,
                ind_s ? (int)ind_s->info.user_sgprs_locs.shader_data[AC_UD_DYNAMIC_DESCRIPTORS].sgpr_idx : -99);
         CHECKF(vs_s && vs_s->info.user_sgprs_locs.shader_data[AC_UD_DYNAMIC_DESCRIPTORS].sgpr_idx >= 0,
                "%s vs dyn sgpr=%d", label,
                vs_s ? (int)vs_s->info.user_sgprs_locs.shader_data[AC_UD_DYNAMIC_DESCRIPTORS].sgpr_idx : -99);
         CHECKF(fs_s && fs_s->info.user_sgprs_locs.shader_data[AC_UD_DYNAMIC_DESCRIPTORS].sgpr_idx >= 0,
                "%s fs dyn sgpr=%d", label,
                fs_s ? (int)fs_s->info.user_sgprs_locs.shader_data[AC_UD_DYNAMIC_DESCRIPTORS].sgpr_idx : -99);
      }

      CHECKF(app_layout->dynamic_shader_stages == (VK_SHADER_STAGE_MESH_BIT_EXT | VK_SHADER_STAGE_FRAGMENT_BIT),
             "%s app_layout->dynamic_shader_stages mutated to 0x%x", label, app_layout->dynamic_shader_stages);
      {
         VK_FROM_HANDLE(radv_descriptor_set_layout, sl0, dsl0);
         VK_FROM_HANDLE(radv_descriptor_set_layout, sl2, dsl2);
         VK_FROM_HANDLE(radv_descriptor_set_layout, sl3, dsl3);
         CHECKF(sl0->dynamic_shader_stages == 0, "%s set0 dynamic_shader_stages mutated to 0x%x", label,
                sl0->dynamic_shader_stages);
         CHECKF(sl2->dynamic_shader_stages == VK_SHADER_STAGE_MESH_BIT_EXT,
                "%s set2 dynamic_shader_stages mutated to 0x%x", label, sl2->dynamic_shader_stages);
         CHECKF(sl3->dynamic_shader_stages == (VK_SHADER_STAGE_MESH_BIT_EXT | VK_SHADER_STAGE_FRAGMENT_BIT),
                "%s set3 dynamic_shader_stages mutated to 0x%x", label, sl3->dynamic_shader_stages);
      }

      destroy_idx_pipeline(device, &pipe);
      ralloc_free(mesh);
      ralloc_free(frag);
   }

   radv_DestroyPipelineLayout(radv_device_to_handle(device), app_pl, NULL);
   vk_common_DestroyDescriptorSetLayout(radv_device_to_handle(device), dsl0, NULL);
   vk_common_DestroyDescriptorSetLayout(radv_device_to_handle(device), dsl2, NULL);
   vk_common_DestroyDescriptorSetLayout(radv_device_to_handle(device), dsl3, NULL);
}

/* Case 3: VK_PIPELINE_LAYOUT_CREATE_INDEPENDENT_SETS_BIT_EXT with and without dynamic descriptors. */
static void
test_case3_independent_sets(struct radv_device *device)
{
   const VkPushConstantRange pc = {
      .stageFlags = VK_SHADER_STAGE_MESH_BIT_EXT,
      .offset = 0,
      .size = 16,
   };

   /* 3a: independent_sets + dynamic UBO -> must decline cleanly with all handles NULL. */
   {
      const VkDescriptorSetLayoutBinding b0 = {
         .binding = 0,
         .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
         .descriptorCount = 1,
         .stageFlags = VK_SHADER_STAGE_MESH_BIT_EXT,
      };
      VkDescriptorSetLayout dsl = make_dsl(device, &b0, 1);
      VkPipelineLayout app_pl =
         make_pl(device, VK_PIPELINE_LAYOUT_CREATE_INDEPENDENT_SETS_BIT_EXT, &dsl, 1, &pc, 1);

      const struct buf_ref ref = {.set = 0, .binding = 0, .is_ssbo = false};
      for (unsigned si = 0; si < 2; si++) {
         const bool stored = si != 0;
         const char *label = stored ? "case3a_indep_dyn_stored" : "case3a_indep_dyn_replay";
         nir_shader *mesh = build_mesh_shader(device, stored, &ref, 1, false);
         nir_shader *frag = build_frag_shader(device, NULL, false);

         struct radv_graphics_pipeline pipe;
         run_idx_create(device, app_pl, mesh, frag, &pipe);
         check_all_idx_handles_null(label, &pipe);

         destroy_idx_pipeline(device, &pipe);
         ralloc_free(mesh);
         ralloc_free(frag);
      }

      radv_DestroyPipelineLayout(radv_device_to_handle(device), app_pl, NULL);
      vk_common_DestroyDescriptorSetLayout(radv_device_to_handle(device), dsl, NULL);
   }

   /* 3b: independent_sets without dynamic descriptors -> must succeed and preserve independent_sets + hash. */
   {
      const VkDescriptorSetLayoutBinding b0 = {
         .binding = 0,
         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
         .descriptorCount = 1,
         .stageFlags = VK_SHADER_STAGE_MESH_BIT_EXT,
      };
      VkDescriptorSetLayout dsl = make_dsl(device, &b0, 1);
      VkPipelineLayout app_pl =
         make_pl(device, VK_PIPELINE_LAYOUT_CREATE_INDEPENDENT_SETS_BIT_EXT, &dsl, 1, &pc, 1);
      VK_FROM_HANDLE(radv_pipeline_layout, app_layout, app_pl);

      const struct buf_ref ref = {.set = 0, .binding = 0, .is_ssbo = true};
      for (unsigned si = 0; si < 2; si++) {
         const bool stored = si != 0;
         const char *label = stored ? "case3b_indep_nodyn_stored" : "case3b_indep_nodyn_replay";
         nir_shader *mesh = build_mesh_shader(device, stored, &ref, 1, false);
         nir_shader *frag = build_frag_shader(device, NULL, false);

         struct radv_graphics_pipeline pipe;
         run_idx_create(device, app_pl, mesh, frag, &pipe);

         CHECKF(pipe.bc250_idx_gfx != VK_NULL_HANDLE, "%s bc250_idx_gfx NULL", label);
         CHECKF(pipe.bc250_idx_layout != VK_NULL_HANDLE, "%s bc250_idx_layout NULL", label);
         if (pipe.bc250_idx_layout != VK_NULL_HANDLE) {
            VK_FROM_HANDLE(radv_pipeline_layout, idx_layout, pipe.bc250_idx_layout);
            CHECKF(idx_layout->independent_sets == true, "%s idx_layout->independent_sets=0", label);
            CHECKF(memcmp(idx_layout->hash, app_layout->hash, sizeof(idx_layout->hash)) == 0,
                   "%s idx_layout->hash differs from app_layout->hash", label);
         }

         destroy_idx_pipeline(device, &pipe);
         ralloc_free(mesh);
         ralloc_free(frag);
      }

      radv_DestroyPipelineLayout(radv_device_to_handle(device), app_pl, NULL);
      vk_common_DestroyDescriptorSetLayout(radv_device_to_handle(device), dsl, NULL);
   }
}

/* Case 4: Control / Zero-Drift proof:
 *   (a) Control (MESH|VERTEX|COMPUTE|FRAGMENT) and No-Dynamic Control dump exact hashes/sizes.
 *   (b) Patched (MESH|FRAGMENT) must produce bit-identical shaders to Control (MESH|VERTEX|COMPUTE|FRAGMENT). */
static void
compile_and_snapshot(struct radv_device *device, const char *tag, bool stored, VkDescriptorType desc_type,
                     VkShaderStageFlags stage_flags, struct shader_snapshot out[4])
{
   const VkDescriptorSetLayoutBinding b0 = {
      .binding = 0,
      .descriptorType = desc_type,
      .descriptorCount = 1,
      .stageFlags = stage_flags,
   };
   const VkPushConstantRange pc = {
      .stageFlags = VK_SHADER_STAGE_MESH_BIT_EXT | VK_SHADER_STAGE_FRAGMENT_BIT,
      .offset = 0,
      .size = 16,
   };
   VkDescriptorSetLayout dsl = make_dsl(device, &b0, 1);
   VkPipelineLayout app_pl = make_pl(device, 0, &dsl, 1, &pc, 1);

   const struct buf_ref ref = {.set = 0, .binding = 0, .is_ssbo = false};
   nir_shader *mesh = build_mesh_shader(device, stored, &ref, 1, false);
   nir_shader *frag = build_frag_shader(device, &ref, false);

   struct radv_graphics_pipeline pipe;
   run_idx_create(device, app_pl, mesh, frag, &pipe);

   CHECKF(pipe.bc250_idx_cs != VK_NULL_HANDLE, "%s bc250_idx_cs NULL", tag);
   CHECKF(pipe.bc250_idx_cs_ind != VK_NULL_HANDLE, "%s bc250_idx_cs_ind NULL", tag);
   CHECKF(pipe.bc250_idx_gfx != VK_NULL_HANDLE, "%s bc250_idx_gfx NULL", tag);

   memset(out, 0, 4 * sizeof(out[0]));
   if (pipe.bc250_idx_cs != VK_NULL_HANDLE) {
      VK_FROM_HANDLE(radv_pipeline, p, pipe.bc250_idx_cs);
      snapshot_shader(p->shaders[MESA_SHADER_COMPUTE], &out[0]);
   }
   if (pipe.bc250_idx_cs_ind != VK_NULL_HANDLE) {
      VK_FROM_HANDLE(radv_pipeline, p, pipe.bc250_idx_cs_ind);
      snapshot_shader(p->shaders[MESA_SHADER_COMPUTE], &out[1]);
   }
   if (pipe.bc250_idx_gfx != VK_NULL_HANDLE) {
      VK_FROM_HANDLE(radv_pipeline, p, pipe.bc250_idx_gfx);
      snapshot_shader(p->shaders[MESA_SHADER_VERTEX], &out[2]);
      snapshot_shader(p->shaders[MESA_SHADER_FRAGMENT], &out[3]);
   }

   const char *names[4] = {"cs", "cs_ind", "vs", "fs"};
   for (unsigned i = 0; i < 4; i++)
      print_snapshot(tag, names[i], &out[i]);

   destroy_idx_pipeline(device, &pipe);
   ralloc_free(mesh);
   ralloc_free(frag);
   radv_DestroyPipelineLayout(radv_device_to_handle(device), app_pl, NULL);
   vk_common_DestroyDescriptorSetLayout(radv_device_to_handle(device), dsl, NULL);
}

static void
test_case4_control_zero_drift(struct radv_device *device)
{
   const VkShaderStageFlags all_stages = VK_SHADER_STAGE_MESH_BIT_EXT | VK_SHADER_STAGE_VERTEX_BIT |
                                         VK_SHADER_STAGE_COMPUTE_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
   const VkShaderStageFlags mesh_frag = VK_SHADER_STAGE_MESH_BIT_EXT | VK_SHADER_STAGE_FRAGMENT_BIT;
   const char *names[4] = {"cs", "cs_ind", "vs", "fs"};

   for (unsigned si = 0; si < 2; si++) {
      const bool stored = si != 0;
      struct shader_snapshot ctrl[4], patched[4], nodyn[4];

      compile_and_snapshot(device, stored ? "ctrl_all_stored" : "ctrl_all_replay", stored,
                           VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, all_stages, ctrl);
      compile_and_snapshot(device, stored ? "mesh_frag_stored" : "mesh_frag_replay", stored,
                           VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, mesh_frag, patched);
      compile_and_snapshot(device, stored ? "ctrl_nodyn_stored" : "ctrl_nodyn_replay", stored,
                           VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, mesh_frag, nodyn);

      for (unsigned i = 0; i < 4; i++) {
         check_snapshots_equal(stored ? "case4_stored_parity" : "case4_replay_parity", names[i], &patched[i],
                               &ctrl[i]);
         CHECKF(!nodyn[i].loads_dynamic_offsets && nodyn[i].dyn_sgpr_idx == -1,
                "ctrl_nodyn %s unexpected dyn sgpr=%d", names[i], (int)nodyn[i].dyn_sgpr_idx);
      }
   }
}

/* Case 5: Second line of defense (refusal without crash or leak when stageFlags omits MESH/VERTEX/COMPUTE). */
static void
test_case5_second_line_of_defense(struct radv_device *device)
{
   const VkDescriptorSetLayoutBinding b0 = {
      .binding = 0,
      .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
      .descriptorCount = 1,
      .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
   };
   const VkPushConstantRange pc = {
      .stageFlags = VK_SHADER_STAGE_MESH_BIT_EXT | VK_SHADER_STAGE_FRAGMENT_BIT,
      .offset = 0,
      .size = 16,
   };
   VkDescriptorSetLayout dsl = make_dsl(device, &b0, 1);
   VkPipelineLayout app_pl = make_pl(device, 0, &dsl, 1, &pc, 1);

   const struct buf_ref ref = {.set = 0, .binding = 0, .is_ssbo = false};
   for (unsigned si = 0; si < 2; si++) {
      const bool stored = si != 0;
      const char *label = stored ? "case5_e2e_stored" : "case5_e2e_replay";
      nir_shader *mesh = build_mesh_shader(device, stored, &ref, 1, false);
      nir_shader *frag = build_frag_shader(device, &ref, false);

      struct radv_graphics_pipeline pipe;
      run_idx_create(device, app_pl, mesh, frag, &pipe);
      check_all_idx_handles_null(label, &pipe);

      destroy_idx_pipeline(device, &pipe);
      ralloc_free(mesh);
      ralloc_free(frag);
   }

   /* Direct helper checks for pre-compile and post-compile dynamic-descriptor guards. */
   {
      VK_FROM_HANDLE(radv_pipeline_layout, app_layout, app_pl);
      nir_shader *mesh = build_mesh_shader(device, false, &ref, 1, false);
      nir_shader *frag_no_dyn = build_frag_shader(device, NULL, false);

      CHECK(radv_bc250_nir_uses_dynamic_descriptors(mesh, app_layout));
      CHECK(!radv_bc250_nir_uses_dynamic_descriptors(frag_no_dyn, app_layout));

      CHECK(!radv_bc250_idx_dynamic_descriptors_ready(mesh, app_layout));
      CHECK(radv_bc250_idx_dynamic_descriptors_ready(frag_no_dyn, app_layout));

      struct radv_shader fake_shader;
      memset(&fake_shader, 0, sizeof(fake_shader));
      fake_shader.info.loads_dynamic_offsets = false;
      fake_shader.info.user_sgprs_locs.shader_data[AC_UD_DYNAMIC_DESCRIPTORS].sgpr_idx = -1;
      CHECK(!radv_bc250_idx_shader_dynamic_sgpr_ok(mesh, app_layout, &fake_shader));
      CHECK(!radv_bc250_idx_shader_dynamic_sgpr_ok(mesh, app_layout, NULL));
      CHECK(radv_bc250_idx_shader_dynamic_sgpr_ok(frag_no_dyn, app_layout, &fake_shader));

      fake_shader.info.loads_dynamic_offsets = true;
      fake_shader.info.user_sgprs_locs.shader_data[AC_UD_DYNAMIC_DESCRIPTORS].sgpr_idx = -1;
      CHECK(!radv_bc250_idx_shader_dynamic_sgpr_ok(mesh, app_layout, &fake_shader));

      fake_shader.info.loads_dynamic_offsets = true;
      fake_shader.info.user_sgprs_locs.shader_data[AC_UD_DYNAMIC_DESCRIPTORS].sgpr_idx = 2;
      CHECK(radv_bc250_idx_shader_dynamic_sgpr_ok(mesh, app_layout, &fake_shader));

      ralloc_free(mesh);
      ralloc_free(frag_no_dyn);
   }

   radv_DestroyPipelineLayout(radv_device_to_handle(device), app_pl, NULL);
   vk_common_DestroyDescriptorSetLayout(radv_device_to_handle(device), dsl, NULL);
}

/* Case 6: GPL pipeline layout merge must not leak dynamic_shader_stages from a skipped duplicate set. */
static void
test_case6_gpl_merge_no_stage_leak(struct radv_device *device)
{
   const VkDescriptorSetLayoutBinding b_fs = {
      .binding = 0,
      .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
      .descriptorCount = 1,
      .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
   };
   const VkDescriptorSetLayoutBinding b_vs = {
      .binding = 0,
      .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
      .descriptorCount = 1,
      .stageFlags = VK_SHADER_STAGE_VERTEX_BIT,
   };

   VkDescriptorSetLayout dsl_fs = make_dsl(device, &b_fs, 1);
   VkDescriptorSetLayout dsl_vs = make_dsl(device, &b_vs, 1);
   VkPipelineLayout lib_vi_pl = make_pl(device, 0, &dsl_fs, 1, NULL, 0);
   VkPipelineLayout lib_pr_pl = make_pl(device, 0, &dsl_vs, 1, NULL, 0);
   VK_FROM_HANDLE(radv_descriptor_set_layout, set_fs, dsl_fs);
   VK_FROM_HANDLE(radv_pipeline_layout, lib_vi, lib_vi_pl);
   VK_FROM_HANDLE(radv_pipeline_layout, lib_pr, lib_pr_pl);

   struct radv_pipeline_layout dst;
   radv_pipeline_layout_init(device, &dst, false);
   radv_pipeline_layout_merge(&dst, lib_vi);
   radv_pipeline_layout_merge(&dst, lib_pr);

   CHECKF(dst.set[0].layout == set_fs, "case6 dst.set[0].layout mismatch");
   CHECKF(dst.dynamic_shader_stages == VK_SHADER_STAGE_FRAGMENT_BIT,
          "case6 dst.dynamic_shader_stages=0x%x (expected 0x%x)", dst.dynamic_shader_stages,
          VK_SHADER_STAGE_FRAGMENT_BIT);
   CHECKF(dst.bc250_extra_dynamic_shader_stages == 0, "case6 dst.bc250_extra_dynamic_shader_stages=0x%x",
          dst.bc250_extra_dynamic_shader_stages);

   struct radv_shader_layout sl = {0};
   radv_shader_layout_init(&dst, MESA_SHADER_VERTEX, &sl);
   CHECKF(!sl.use_dynamic_descriptors, "case6 VERTEX leaked use_dynamic_descriptors=1");

   radv_pipeline_layout_finish(device, &dst);
   radv_DestroyPipelineLayout(radv_device_to_handle(device), lib_pr_pl, NULL);
   radv_DestroyPipelineLayout(radv_device_to_handle(device), lib_vi_pl, NULL);
   vk_common_DestroyDescriptorSetLayout(radv_device_to_handle(device), dsl_vs, NULL);
   vk_common_DestroyDescriptorSetLayout(radv_device_to_handle(device), dsl_fs, NULL);
}

/* Case 7: Pipeline cache-key separation (direct, CS pipeline hash, and GFX post-merge) when extra
 * dynamic stages are added, and zero-drift hash identity when extra == 0. */
static void
test_case7_cache_key_separation(struct radv_device *device)
{
   const VkPushConstantRange pc = {
      .stageFlags = VK_SHADER_STAGE_MESH_BIT_EXT | VK_SHADER_STAGE_FRAGMENT_BIT,
      .offset = 0,
      .size = 16,
   };

   /* 7a: MESH_BIT_EXT only dynamic UBO -> extra != 0, hashes must differ before and after merge. */
   {
      const VkDescriptorSetLayoutBinding b0 = {
         .binding = 0,
         .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
         .descriptorCount = 1,
         .stageFlags = VK_SHADER_STAGE_MESH_BIT_EXT,
      };
      VkDescriptorSetLayout dsl = make_dsl(device, &b0, 1);
      VkPipelineLayout app_pl = make_pl(device, 0, &dsl, 1, &pc, 1);
      VK_FROM_HANDLE(radv_pipeline_layout, app_layout, app_pl);

      const struct buf_ref ref = {.set = 0, .binding = 0, .is_ssbo = false};
      nir_shader *mesh = build_mesh_shader(device, false, &ref, 1, false);
      nir_shader *frag = build_frag_shader(device, NULL, false);

      struct radv_graphics_pipeline pipe;
      run_idx_create(device, app_pl, mesh, frag, &pipe);
      CHECKF(pipe.bc250_idx_layout != VK_NULL_HANDLE, "case7a bc250_idx_layout NULL");

      if (pipe.bc250_idx_layout != VK_NULL_HANDLE) {
         VK_FROM_HANDLE(radv_pipeline_layout, idx_layout, pipe.bc250_idx_layout);
         const uint16_t expected_extra = VK_SHADER_STAGE_COMPUTE_BIT | VK_SHADER_STAGE_VERTEX_BIT;
         CHECKF(app_layout->bc250_extra_dynamic_shader_stages == 0, "case7a app extra=0x%x",
                app_layout->bc250_extra_dynamic_shader_stages);
         CHECKF(idx_layout->bc250_extra_dynamic_shader_stages == expected_extra,
                "case7a idx extra=0x%x (expected 0x%x)", idx_layout->bc250_extra_dynamic_shader_stages, expected_extra);
         CHECKF(memcmp(app_layout->hash, idx_layout->hash, sizeof(app_layout->hash)) != 0,
                "case7a app_layout->hash collided with idx_layout->hash");

         /* CS pipeline hash separation via radv_pipeline_hash. */
         blake3_hasher ctx_app, ctx_idx;
         blake3_hash cs_hash_app, cs_hash_idx;
         _mesa_blake3_init(&ctx_app);
         radv_pipeline_hash(device, app_layout, &ctx_app);
         _mesa_blake3_final(&ctx_app, cs_hash_app);

         _mesa_blake3_init(&ctx_idx);
         radv_pipeline_hash(device, idx_layout, &ctx_idx);
         _mesa_blake3_final(&ctx_idx, cs_hash_idx);
         CHECKF(memcmp(cs_hash_app, cs_hash_idx, sizeof(cs_hash_app)) != 0,
                "case7a radv_pipeline_hash collided between app_layout and idx_layout");

         /* GFX post-merge layout hash separation and extra-stage preservation. */
         struct radv_pipeline_layout merged_app, merged_idx;
         radv_pipeline_layout_init(device, &merged_app, false);
         radv_pipeline_layout_merge(&merged_app, app_layout);
         radv_pipeline_layout_hash(&merged_app);

         radv_pipeline_layout_init(device, &merged_idx, false);
         radv_pipeline_layout_merge(&merged_idx, idx_layout);
         radv_pipeline_layout_hash(&merged_idx);

         CHECKF(merged_app.bc250_extra_dynamic_shader_stages == 0, "case7a merged_app extra=0x%x",
                merged_app.bc250_extra_dynamic_shader_stages);
         CHECKF(merged_idx.bc250_extra_dynamic_shader_stages == idx_layout->bc250_extra_dynamic_shader_stages,
                "case7a merged_idx extra=0x%x vs idx extra=0x%x", merged_idx.bc250_extra_dynamic_shader_stages,
                idx_layout->bc250_extra_dynamic_shader_stages);
         CHECKF(memcmp(merged_app.hash, merged_idx.hash, sizeof(merged_app.hash)) != 0,
                "case7a post-merge GFX layout hash collided");

         radv_pipeline_layout_finish(device, &merged_idx);
         radv_pipeline_layout_finish(device, &merged_app);
      }

      destroy_idx_pipeline(device, &pipe);
      ralloc_free(mesh);
      ralloc_free(frag);
      radv_DestroyPipelineLayout(radv_device_to_handle(device), app_pl, NULL);
      vk_common_DestroyDescriptorSetLayout(radv_device_to_handle(device), dsl, NULL);
   }

   /* 7b: Controls with extra == 0 (all-stages dynamic UBO and static UBO) must have zero hash drift. */
   const struct {
      const char *name;
      VkDescriptorType type;
      VkShaderStageFlags stages;
   } controls[2] = {
      {
         "case7b_ctrl_all_stages",
         VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
         VK_SHADER_STAGE_MESH_BIT_EXT | VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_COMPUTE_BIT |
            VK_SHADER_STAGE_FRAGMENT_BIT,
      },
      {
         "case7b_ctrl_nodyn",
         VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
         VK_SHADER_STAGE_MESH_BIT_EXT | VK_SHADER_STAGE_FRAGMENT_BIT,
      },
   };

   for (unsigned i = 0; i < ARRAY_SIZE(controls); i++) {
      const VkDescriptorSetLayoutBinding b0 = {
         .binding = 0,
         .descriptorType = controls[i].type,
         .descriptorCount = 1,
         .stageFlags = controls[i].stages,
      };
      VkDescriptorSetLayout dsl = make_dsl(device, &b0, 1);
      VkPipelineLayout app_pl = make_pl(device, 0, &dsl, 1, &pc, 1);
      VK_FROM_HANDLE(radv_pipeline_layout, app_layout, app_pl);

      const struct buf_ref ref = {.set = 0, .binding = 0, .is_ssbo = false};
      nir_shader *mesh = build_mesh_shader(device, false, &ref, 1, false);
      nir_shader *frag = build_frag_shader(device, &ref, false);

      struct radv_graphics_pipeline pipe;
      run_idx_create(device, app_pl, mesh, frag, &pipe);
      CHECKF(pipe.bc250_idx_layout != VK_NULL_HANDLE, "%s bc250_idx_layout NULL", controls[i].name);

      if (pipe.bc250_idx_layout != VK_NULL_HANDLE) {
         VK_FROM_HANDLE(radv_pipeline_layout, idx_layout, pipe.bc250_idx_layout);
         CHECKF(idx_layout->bc250_extra_dynamic_shader_stages == 0, "%s idx extra=0x%x", controls[i].name,
                idx_layout->bc250_extra_dynamic_shader_stages);
         CHECKF(memcmp(idx_layout->hash, app_layout->hash, sizeof(idx_layout->hash)) == 0,
                "%s idx_layout->hash drifted from app_layout->hash", controls[i].name);

         struct radv_pipeline_layout merged_app, merged_idx;
         radv_pipeline_layout_init(device, &merged_app, false);
         radv_pipeline_layout_merge(&merged_app, app_layout);
         radv_pipeline_layout_hash(&merged_app);

         radv_pipeline_layout_init(device, &merged_idx, false);
         radv_pipeline_layout_merge(&merged_idx, idx_layout);
         radv_pipeline_layout_hash(&merged_idx);

         CHECKF(merged_idx.bc250_extra_dynamic_shader_stages == 0, "%s merged_idx extra=0x%x", controls[i].name,
                merged_idx.bc250_extra_dynamic_shader_stages);
         CHECKF(memcmp(merged_idx.hash, merged_app.hash, sizeof(merged_idx.hash)) == 0,
                "%s merged_idx.hash drifted from merged_app.hash", controls[i].name);

         radv_pipeline_layout_finish(device, &merged_idx);
         radv_pipeline_layout_finish(device, &merged_app);
      }

      destroy_idx_pipeline(device, &pipe);
      ralloc_free(mesh);
      ralloc_free(frag);
      radv_DestroyPipelineLayout(radv_device_to_handle(device), app_pl, NULL);
      vk_common_DestroyDescriptorSetLayout(radv_device_to_handle(device), dsl, NULL);
   }
}

/* Case 8: Normal radv_CreatePipelineLayout always initializes bc250_extra_dynamic_shader_stages == 0. */
static void
test_case8_normal_layout_extra_zero(struct radv_device *device)
{
   const VkDescriptorSetLayoutBinding b_dyn = {
      .binding = 0,
      .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
      .descriptorCount = 1,
      .stageFlags = VK_SHADER_STAGE_MESH_BIT_EXT,
   };
   const VkDescriptorSetLayoutBinding b_static = {
      .binding = 0,
      .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
      .descriptorCount = 1,
      .stageFlags = VK_SHADER_STAGE_MESH_BIT_EXT,
   };
   VkDescriptorSetLayout dsl_dyn = make_dsl(device, &b_dyn, 1);
   VkDescriptorSetLayout dsl_static = make_dsl(device, &b_static, 1);
   const VkDescriptorSetLayout multi_sets[4] = {dsl_static, VK_NULL_HANDLE, dsl_dyn, dsl_static};

   VkPipelineLayout pls[5];
   pls[0] = make_pl(device, 0, &dsl_dyn, 1, NULL, 0);
   pls[1] = make_pl(device, 0, &dsl_static, 1, NULL, 0);
   pls[2] = make_pl(device, 0, multi_sets, 4, NULL, 0);
   pls[3] = make_pl(device, VK_PIPELINE_LAYOUT_CREATE_INDEPENDENT_SETS_BIT_EXT, &dsl_dyn, 1, NULL, 0);
   pls[4] = make_pl(device, VK_PIPELINE_LAYOUT_CREATE_INDEPENDENT_SETS_BIT_EXT, &dsl_static, 1, NULL, 0);

   for (unsigned i = 0; i < ARRAY_SIZE(pls); i++) {
      VK_FROM_HANDLE(radv_pipeline_layout, pl, pls[i]);
      CHECKF(pl && pl->bc250_extra_dynamic_shader_stages == 0,
             "case8 normal layout[%u] bc250_extra_dynamic_shader_stages=0x%x", i,
             pl ? pl->bc250_extra_dynamic_shader_stages : 0xffffu);
      radv_DestroyPipelineLayout(radv_device_to_handle(device), pls[i], NULL);
   }

   vk_common_DestroyDescriptorSetLayout(radv_device_to_handle(device), dsl_static, NULL);
   vk_common_DestroyDescriptorSetLayout(radv_device_to_handle(device), dsl_dyn, NULL);
}

int
main(void)
{
   glsl_type_singleton_init_or_ref();

   struct test_env env;
   if (!test_env_init(&env)) {
      fprintf(stderr, "FAIL: test_env_init failed\n");
      glsl_type_singleton_decref();
      return 1;
   }

   test_case1_matrix(env.device);
   test_case2_multiset(env.device);
   test_case3_independent_sets(env.device);
   test_case4_control_zero_drift(env.device);
   test_case5_second_line_of_defense(env.device);
   test_case6_gpl_merge_no_stage_leak(env.device);
   test_case7_cache_key_separation(env.device);
   test_case8_normal_layout_extra_zero(env.device);

   printf("radv_bc250_idx_dynamic_desc_test: %u checks, %u failures\n", checks, failures);
   test_env_finish(&env);
   glsl_type_singleton_decref();
   return failures ? 1 : 0;
}
