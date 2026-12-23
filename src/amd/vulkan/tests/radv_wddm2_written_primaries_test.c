/* SPDX-License-Identifier: MIT */
/*
 * Copyright 2026 D-Ogi
 *
 * Host unit tests for BD-613 (write-only D3DKMT_SUBMITCOMMAND::WrittenPrimaries):
 *
 * Side A (read-only primaries MUST NOT enter WrittenPrimaries):
 *   A1: CopyImage on SDMA TRANSFER queue (src = primary_src [0xA001], dst = img_normal) -> 0xA001 absent.
 *   A2: CopyImageToBuffer on TRANSFER and GENERAL queues (src = primary_src, dst = buf_normal) -> 0xA001 absent.
 *   A3: radv_meta_bind_descriptors (SAMPLED_IMAGE + COMBINED_IMAGE_SAMPLER on primary_src) -> 0xA001 absent.
 *   A4: radv_meta_cs_blit_execute (src = primary_src, dst = img_normal):
 *       - A4a: RGBA8 copy with linear_filter = false (STORAGE_IMAGE read-only src path) -> 0xA001 absent.
 *       - A4b: 96-bit R32G32B32_SFLOAT linear path (STORAGE_BUFFER loop) -> 0xA001 absent.
 *   A5: Witness-mode parity (ws->deferred.witness = true): primary_src IS in cs->buffers (lifetime witness
 *       intact) AND NOT in WrittenPrimaries.
 *
 * Side B (every true write path MUST include primary_dst [0xA002] and NOT primary_src [0xA001]):
 *   B1: CopyImage dst (TRANSFER SDMA queue and GENERAL queue; src = primary_src, dst = primary_dst) -> [0xA002].
 *   B2: CopyBufferToImage dst (TRANSFER and GENERAL queues) -> [0xA002].
 *   B3: ClearColorImage (fast-clear on DCC/CMASK optimal primary_dst + slow-clear on linear primary_dst) -> [0xA002].
 *   B4: Render-pass color attachment (radv_CmdBeginRendering / radv_emit_framebuffer_state) -> [0xA002].
 *   B5: BlitImage and ResolveImage (src = primary_src, dst = primary_dst) -> [0xA002] only.
 *   B6: Classic VkDescriptorSet (STORAGE_IMAGE primary_dst + SAMPLED_IMAGE primary_src + CmdBindDescriptorSets2)
 *       and radv_CmdPushDescriptorSet2 (STORAGE_IMAGE primary_dst + SAMPLED_IMAGE primary_src) -> [0xA002] only.
 *   B7: radv_CmdPipelineBarrier2 (SHADER_STORAGE_WRITE on primary_dst + SHADER_SAMPLED_READ on primary_src) -> [0xA002].
 *   B8: Secondary CB (radv_CmdExecuteCommands / cs_execute_secondary) + cs_merge_buffers + cs_chain propagation
 *       for read-only primary (absent) and written primary (present), in BOTH witness=false and witness=true modes.
 */
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ac_gpu_info.h"
#include "ac_surface.h"
#include "amdgfxregs.h"
#include "meta/radv_meta.h"
#include "radv_buffer.h"
#include "radv_cmd_buffer.h"
#include "radv_descriptor_pool.h"
#include "radv_descriptor_set.h"
#include "radv_device.h"
#include "radv_device_memory.h"
#include "radv_entrypoints.h"
#include "radv_image.h"
#include "radv_image_view.h"
#include "radv_instance.h"
#include "radv_physical_device.h"
#include "radv_pipeline_layout.h"
#include "radv_radeon_winsys.h"
#include "radv_sampler.h"
#include "radv_sdma.h"
#include "radv_shader.h"
#include "radv_shader_graphics.h"
#include "util/bc250_host_bootstrap.h"
#include "util/macros.h"
#include "util/set.h"
#include "vk_alloc.h"
#include "vk_command_pool.h"
#include "vk_common_entrypoints.h"
#include "vk_pipeline_cache.h"
#include "winsys/common/radv_winsys_cs.h"
#include "winsys/wddm2/radv_wddm2_bc250.h"
#include "winsys/wddm2/radv_wddm2_bc250_caps.h"
#include "winsys/wddm2/radv_wddm2_bo.h"
#include "winsys/wddm2/radv_wddm2_cs.h"
#include "winsys/wddm2/radv_wddm2_winsys.h"

#define PRIMARY_SRC_HANDLE 0xA001u
#define PRIMARY_DST_HANDLE 0xA002u

static unsigned checks, failures;

#define CHECK(cond)                                                                                \
   do {                                                                                            \
      checks++;                                                                                    \
      if (!(cond)) {                                                                               \
         failures++;                                                                               \
         fprintf(stderr, "FAIL %s:%u: %s\n", __func__, __LINE__, #cond);                           \
      }                                                                                            \
   } while (0)

#define CHECKF(cond, ...)                                                                          \
   do {                                                                                            \
      checks++;                                                                                    \
      if (!(cond)) {                                                                               \
         failures++;                                                                               \
         fprintf(stderr, "FAIL %s:%u: %s: ", __func__, __LINE__, #cond);                           \
         fprintf(stderr, __VA_ARGS__);                                                             \
         fputc('\n', stderr);                                                                      \
      }                                                                                            \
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
   struct mock_alloc allocs[512];
   unsigned alloc_count;
   uint64_t fence_values[32];
   unsigned fence_count;

   unsigned submit_calls;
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
      if (ca->pAllocationInfo2 && ca->pAllocationInfo2[0].PrivateDriverDataSize == sizeof(struct bc250_alloc_blob)) {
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

   case BC250_HOST_DestroyAllocation2:
      return STATUS_SUCCESS;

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
   /* GFX 10.1.3 */
   wr32(blob, BC250_OFF_HW_IP + AMD_IP_GFX * 40u + 0, 10u);
   wr32(blob, BC250_OFF_HW_IP + AMD_IP_GFX * 40u + 4, 1u);
   wr32(blob, BC250_OFF_HW_IP + AMD_IP_GFX * 40u + 16, 256u);
   wr32(blob, BC250_OFF_HW_IP + AMD_IP_GFX * 40u + 20, 32u);
   wr32(blob, BC250_OFF_HW_IP + AMD_IP_GFX * 40u + 24, 1u);
   wr32(blob, BC250_OFF_HW_IP + AMD_IP_GFX * 40u + 28, 0x0a0103u);
   wr32(blob, BC250_OFF_HW_IP_INST + AMD_IP_GFX * 4u, 1u);
   /* COMPUTE 10.1.3 */
   wr32(blob, BC250_OFF_HW_IP + AMD_IP_COMPUTE * 40u + 0, 10u);
   wr32(blob, BC250_OFF_HW_IP + AMD_IP_COMPUTE * 40u + 4, 1u);
   wr32(blob, BC250_OFF_HW_IP + AMD_IP_COMPUTE * 40u + 16, 256u);
   wr32(blob, BC250_OFF_HW_IP + AMD_IP_COMPUTE * 40u + 20, 32u);
   wr32(blob, BC250_OFF_HW_IP + AMD_IP_COMPUTE * 40u + 24, 1u);
   wr32(blob, BC250_OFF_HW_IP + AMD_IP_COMPUTE * 40u + 28, 0x0a0103u);
   wr32(blob, BC250_OFF_HW_IP_INST + AMD_IP_COMPUTE * 4u, 1u);
   /* SDMA 5.0 */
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
   struct vk_command_pool pool_gfx;
   struct vk_command_pool pool_xfer;

   struct radeon_winsys_bo *bo_primary_src;
   struct radeon_winsys_bo *bo_primary_dst;
   struct radeon_winsys_bo *bo_normal;
   struct radeon_winsys_bo *bo_buf_normal;
   struct radv_device_memory mem_primary_src;
   struct radv_device_memory mem_primary_dst;
   struct radv_device_memory mem_normal;
   struct radv_device_memory mem_buf_normal;

   VkImage img_primary_src;
   VkImage img_primary_dst;
   VkImage img_normal;
   VkImage img_primary_src_lin;
   VkImage img_primary_dst_lin;
   VkImage img_normal_lin;
   VkImage img_primary_src_96;
   VkImage img_normal_96;
   VkImage img_primary_dst_fast;
   VkImage img_primary_src_msaa;

   VkImageView iview_primary_src;
   VkImageView iview_primary_dst;
   VkImageView iview_normal;
   VkBuffer buf_normal;
   VkSampler sampler;
};

static VkImage
make_bound_image(struct test_env *e, struct radv_device_memory *mem, VkFormat fmt, VkImageTiling tiling,
                 VkSampleCountFlagBits samples, VkImageUsageFlags usage, uint32_t w, uint32_t h)
{
   VkDevice dev = radv_device_to_handle(e->device);
   const VkImageCreateInfo ci = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = fmt,
      .extent = {w, h, 1},
      .mipLevels = 1,
      .arrayLayers = 1,
      .samples = samples,
      .tiling = tiling,
      .usage = usage,
      .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
      .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
   };
   VkImage img = VK_NULL_HANDLE;
   VkResult res = radv_CreateImage(dev, &ci, NULL, &img);
   CHECKF(res == VK_SUCCESS && img != VK_NULL_HANDLE, "radv_CreateImage fmt=%d tiling=%d res=%d", fmt, tiling, res);
   if (res != VK_SUCCESS)
      return VK_NULL_HANDLE;

   const VkBindImageMemoryInfo bi = {
      .sType = VK_STRUCTURE_TYPE_BIND_IMAGE_MEMORY_INFO,
      .image = img,
      .memory = radv_device_memory_to_handle(mem),
      .memoryOffset = 0,
   };
   res = radv_BindImageMemory2(dev, 1, &bi);
   CHECKF(res == VK_SUCCESS, "radv_BindImageMemory2 res=%d", res);
   return img;
}

static VkImageView
make_iview(struct test_env *e, VkImage img, VkFormat fmt)
{
   VkDevice dev = radv_device_to_handle(e->device);
   const VkImageViewCreateInfo ci = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .image = img,
      .viewType = VK_IMAGE_VIEW_TYPE_2D,
      .format = fmt,
      .subresourceRange =
         {
            .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
            .baseMipLevel = 0,
            .levelCount = 1,
            .baseArrayLayer = 0,
            .layerCount = 1,
         },
   };
   VkImageView iv = VK_NULL_HANDLE;
   VkResult res = radv_CreateImageView(dev, &ci, NULL, &iv);
   CHECKF(res == VK_SUCCESS && iv != VK_NULL_HANDLE, "radv_CreateImageView res=%d", res);
   return iv;
}

static bool
test_env_init(struct test_env *e, bool witness)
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
   if (!radv_wddm2_parse_bc250_caps_blob(blob, false, false, (uint32_t)(RADV_WDDM2_32BIT_HEAP_START >> 32), 0u,
                                         &amd_dev, &amd_mem, &ws->gpu_info, &multi_ib))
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
   /* Override witness deterministically after radv_wddm2_bo_init_functions(). */
   ws->deferred.witness = witness;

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
   e->pdev->drirc.performance.image_meta_path = RADV_IMAGE_META_PATH_FAST_CLEAR_ELSE_COMPUTE;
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
   e->device->vk.command_buffer_ops = &radv_cmd_buffer_ops;
   e->device->ws = &ws->base;
   e->device->memory_types_allowed = ~0u;
   vk_device_dispatch_table_from_entrypoints(&e->device->vk.dispatch_table, &radv_device_entrypoints, true);
   vk_device_dispatch_table_from_entrypoints(&e->device->vk.dispatch_table, &vk_common_device_entrypoints, false);

   simple_mtx_init(&e->device->ctx_roll_mtx, mtx_plain);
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

   const VkCommandPoolCreateInfo pool_gfx_ci = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
      .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
      .queueFamilyIndex = 0, /* RADV_QUEUE_GENERAL */
   };
   const VkCommandPoolCreateInfo pool_xfer_ci = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
      .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
      .queueFamilyIndex = 2, /* RADV_QUEUE_TRANSFER */
   };
   if (vk_command_pool_init(&e->device->vk, &e->pool_gfx, &pool_gfx_ci, &test_allocator) != VK_SUCCESS)
      return false;
   if (vk_command_pool_init(&e->device->vk, &e->pool_xfer, &pool_xfer_ci, &test_allocator) != VK_SUCCESS)
      return false;

   /* Import two borrowed scan-out primaries (0xA001 = src, 0xA002 = dst) and create two normal BOs. */
   const uint64_t img_bo_size = 4ull * 1024ull * 1024ull;
   if (ws->base.buffer_from_hosted(&ws->base, ws->host.identity, PRIMARY_SRC_HANDLE, BC250_HOST_IMPORT_PRIMARY,
                                   0x600000000ull, img_bo_size, &e->bo_primary_src) != VK_SUCCESS)
      return false;
   if (ws->base.buffer_from_hosted(&ws->base, ws->host.identity, PRIMARY_DST_HANDLE, BC250_HOST_IMPORT_PRIMARY,
                                   0x610000000ull, img_bo_size, &e->bo_primary_dst) != VK_SUCCESS)
      return false;
   if (ws->base.buffer_create(&ws->base, img_bo_size, 65536, RADEON_DOMAIN_VRAM,
                              RADEON_FLAG_NO_CPU_ACCESS | RADEON_FLAG_NO_INTERPROCESS_SHARING, 0, 0, NULL,
                              &e->bo_normal) != VK_SUCCESS)
      return false;
   if (ws->base.buffer_create(&ws->base, 1024ull * 1024ull, 4096, RADEON_DOMAIN_GTT,
                              RADEON_FLAG_CPU_ACCESS | RADEON_FLAG_NO_INTERPROCESS_SHARING, 0, 0, NULL,
                              &e->bo_buf_normal) != VK_SUCCESS)
      return false;

   vk_object_base_init(&e->device->vk, &e->mem_primary_src.vk.base, VK_OBJECT_TYPE_DEVICE_MEMORY);
   e->mem_primary_src.bo = e->bo_primary_src;
   e->mem_primary_src.alloc_size = e->bo_primary_src->size;

   vk_object_base_init(&e->device->vk, &e->mem_primary_dst.vk.base, VK_OBJECT_TYPE_DEVICE_MEMORY);
   e->mem_primary_dst.bo = e->bo_primary_dst;
   e->mem_primary_dst.alloc_size = e->bo_primary_dst->size;

   vk_object_base_init(&e->device->vk, &e->mem_normal.vk.base, VK_OBJECT_TYPE_DEVICE_MEMORY);
   e->mem_normal.bo = e->bo_normal;
   e->mem_normal.alloc_size = e->bo_normal->size;

   vk_object_base_init(&e->device->vk, &e->mem_buf_normal.vk.base, VK_OBJECT_TYPE_DEVICE_MEMORY);
   e->mem_buf_normal.bo = e->bo_buf_normal;
   e->mem_buf_normal.alloc_size = e->bo_buf_normal->size;

   const VkImageUsageFlags full_usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                        VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                                        VK_IMAGE_USAGE_STORAGE_BIT;
   e->img_primary_src = make_bound_image(e, &e->mem_primary_src, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_TILING_OPTIMAL,
                                         VK_SAMPLE_COUNT_1_BIT, full_usage, 64, 64);
   e->img_primary_dst = make_bound_image(e, &e->mem_primary_dst, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_TILING_OPTIMAL,
                                         VK_SAMPLE_COUNT_1_BIT, full_usage, 64, 64);
   e->img_normal = make_bound_image(e, &e->mem_normal, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_TILING_OPTIMAL,
                                    VK_SAMPLE_COUNT_1_BIT, full_usage, 64, 64);

   /* Linear images guaranteed uncompressed so SDMA transfer queue accepts them on GFX1013. */
   e->img_primary_src_lin = make_bound_image(e, &e->mem_primary_src, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_TILING_LINEAR,
                                             VK_SAMPLE_COUNT_1_BIT, full_usage, 64, 64);
   e->img_primary_dst_lin = make_bound_image(e, &e->mem_primary_dst, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_TILING_LINEAR,
                                             VK_SAMPLE_COUNT_1_BIT, full_usage, 64, 64);
   e->img_normal_lin = make_bound_image(e, &e->mem_normal, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_TILING_LINEAR,
                                        VK_SAMPLE_COUNT_1_BIT, full_usage, 64, 64);

   /* 96-bit linear images for radv_meta_cs_blit_execute format_is_96bit path. */
   const VkImageUsageFlags xfer_usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
   e->img_primary_src_96 = make_bound_image(e, &e->mem_primary_src, VK_FORMAT_R32G32B32_SFLOAT, VK_IMAGE_TILING_LINEAR,
                                            VK_SAMPLE_COUNT_1_BIT, xfer_usage, 16, 16);
   e->img_normal_96 = make_bound_image(e, &e->mem_normal, VK_FORMAT_R32G32B32_SFLOAT, VK_IMAGE_TILING_LINEAR,
                                       VK_SAMPLE_COUNT_1_BIT, xfer_usage, 16, 16);

   /* Optimal 512x1024 color image (> 512x512 fast-clear threshold) so GFX10 enables DCC for fast-clear. */
   const VkImageUsageFlags fast_clear_usage =
      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
   e->img_primary_dst_fast = make_bound_image(e, &e->mem_primary_dst, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_TILING_OPTIMAL,
                                              VK_SAMPLE_COUNT_1_BIT, fast_clear_usage, 512, 1024);

   /* 4x MSAA primary_src for ResolveImage. */
   const VkImageUsageFlags msaa_usage =
      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
   e->img_primary_src_msaa = make_bound_image(e, &e->mem_primary_src, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_TILING_OPTIMAL,
                                              VK_SAMPLE_COUNT_4_BIT, msaa_usage, 64, 64);

   e->iview_primary_src = make_iview(e, e->img_primary_src, VK_FORMAT_R8G8B8A8_UNORM);
   e->iview_primary_dst = make_iview(e, e->img_primary_dst, VK_FORMAT_R8G8B8A8_UNORM);
   e->iview_normal = make_iview(e, e->img_normal, VK_FORMAT_R8G8B8A8_UNORM);

   VkDevice dev = radv_device_to_handle(e->device);
   const VkBufferCreateInfo bci = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
      .size = 256 * 1024,
      .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
      .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
   };
   if (radv_CreateBuffer(dev, &bci, NULL, &e->buf_normal) != VK_SUCCESS)
      return false;
   const VkBindBufferMemoryInfo bbi = {
      .sType = VK_STRUCTURE_TYPE_BIND_BUFFER_MEMORY_INFO,
      .buffer = e->buf_normal,
      .memory = radv_device_memory_to_handle(&e->mem_buf_normal),
      .memoryOffset = 0,
   };
   if (radv_BindBufferMemory2(dev, 1, &bbi) != VK_SUCCESS)
      return false;

   const VkSamplerCreateInfo sci = {
      .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
      .magFilter = VK_FILTER_LINEAR,
      .minFilter = VK_FILTER_LINEAR,
      .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
      .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
      .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
   };
   if (radv_CreateSampler(dev, &sci, NULL, &e->sampler) != VK_SUCCESS)
      return false;

   return true;
}

static void
test_env_finish(struct test_env *e)
{
   VkDevice dev = radv_device_to_handle(e->device);
   if (e->sampler)
      radv_DestroySampler(dev, e->sampler, NULL);
   if (e->buf_normal)
      radv_DestroyBuffer(dev, e->buf_normal, NULL);
   if (e->iview_primary_src)
      radv_DestroyImageView(dev, e->iview_primary_src, NULL);
   if (e->iview_primary_dst)
      radv_DestroyImageView(dev, e->iview_primary_dst, NULL);
   if (e->iview_normal)
      radv_DestroyImageView(dev, e->iview_normal, NULL);
   VkImage imgs[] = {
      e->img_primary_src,     e->img_primary_dst,     e->img_normal,          e->img_primary_src_lin,
      e->img_primary_dst_lin, e->img_normal_lin,      e->img_primary_src_96,  e->img_normal_96,
      e->img_primary_dst_fast, e->img_primary_src_msaa,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(imgs); i++) {
      if (imgs[i])
         radv_DestroyImage(dev, imgs[i], NULL);
   }

   vk_command_pool_finish(&e->pool_xfer);
   vk_command_pool_finish(&e->pool_gfx);

   radv_shader_part_cache_finish(e->device, &e->device->ps_epilogs);
   radv_device_finish_meta(e->device);
   if (e->device->mem_cache)
      vk_pipeline_cache_destroy(e->device->mem_cache, NULL);
   radv_destroy_shader_arenas(e->device);

   if (e->bo_primary_src)
      e->ws->base.buffer_destroy(&e->ws->base, e->bo_primary_src);
   if (e->bo_primary_dst)
      e->ws->base.buffer_destroy(&e->ws->base, e->bo_primary_dst);
   if (e->bo_normal)
      e->ws->base.buffer_destroy(&e->ws->base, e->bo_normal);
   if (e->bo_buf_normal)
      e->ws->base.buffer_destroy(&e->ws->base, e->bo_buf_normal);
   if (e->ctx)
      e->ws->base.ctx_destroy(e->ctx);
   radv_wddm2_deferred_finish(e->ws);
   radv_wddm2_bo_pool_finish(e->ws);

   if (e->pdev && e->pdev->addrlib)
      ac_addrlib_destroy(e->pdev->addrlib);
   free(e->device);
   free(e->pdev);
   free(e->instance);
   for (unsigned i = 0; i < e->host.alloc_count; i++)
      free(e->host.allocs[i].cpu_mem);
   free(e->ws);
}

static VkCommandBuffer
alloc_and_begin_cmd(struct test_env *e, struct vk_command_pool *pool, VkCommandBufferLevel level)
{
   VkDevice dev = radv_device_to_handle(e->device);
   const VkCommandBufferAllocateInfo ai = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = vk_command_pool_to_handle(pool),
      .level = level,
      .commandBufferCount = 1,
   };
   VkCommandBuffer cmd = VK_NULL_HANDLE;
   VkResult res = vk_common_AllocateCommandBuffers(dev, &ai, &cmd);
   CHECKF(res == VK_SUCCESS && cmd != VK_NULL_HANDLE, "AllocateCommandBuffers res=%d", res);
   if (res != VK_SUCCESS)
      return VK_NULL_HANDLE;

   const VkCommandBufferInheritanceInfo inh = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_INFO,
   };
   const VkCommandBufferBeginInfo bi = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
      .pInheritanceInfo = level == VK_COMMAND_BUFFER_LEVEL_SECONDARY ? &inh : NULL,
   };
   res = radv_BeginCommandBuffer(cmd, &bi);
   CHECKF(res == VK_SUCCESS, "radv_BeginCommandBuffer res=%d", res);
   return cmd;
}

static void
submit_and_free_cmd(struct test_env *e, struct vk_command_pool *pool, VkCommandBuffer cmd,
                    uint32_t *out_num_primaries, uint32_t out_primaries[D3DDDI_MAX_WRITTEN_PRIMARIES])
{
   struct radv_cmd_buffer *rcmd = radv_cmd_buffer_from_handle(cmd);
   VkResult res = radv_EndCommandBuffer(cmd);
   CHECKF(res == VK_SUCCESS, "radv_EndCommandBuffer res=%d", res);

   /* Ensure non-empty IB so bc250_submit_ibs always emits a SubmitCommand carrying WrittenPrimaries. */
   if (radv_winsys_cs(rcmd->cs->b)->num_ib_buffers == 0 ||
       radv_winsys_cs(rcmd->cs->b)->ib_buffers[0].cdw == 0) {
      const uint32_t nop = rcmd->cs->hw_ip == AMD_IP_SDMA ? 0x00000000u : 0xffff1000u;
      rcmd->cs->b->reserved_dw = rcmd->cs->b->cdw + 8u;
      for (unsigned i = 0; i < 8; i++)
         rcmd->cs->b->buf[rcmd->cs->b->cdw++] = nop;
      CHECK(e->ws->base.cs_finalize(rcmd->cs->b) == VK_SUCCESS);
   }

   e->host.last_had_cmd = false;
   memset(&e->host.last_cmd, 0, sizeof(e->host.last_cmd));
   struct ac_cmdbuf *arr[1] = {rcmd->cs->b};
   struct radv_winsys_submit_info submit = {
      /* BC-250 WDDM2 submits only on GFX (node 0) and COMPUTE (node 2); SDMA recording CSs
       * are submitted on the GFX queue to inspect bc250_collect_written_primaries. */
      .ip_type = rcmd->cs->hw_ip == AMD_IP_COMPUTE ? AMD_IP_COMPUTE : AMD_IP_GFX,
      .queue_index = 0,
      .cs_count = 1,
      .cs_array = arr,
   };
   res = e->ws->base.cs_submit(e->ctx, &submit, 0, NULL, 0, NULL);
   CHECKF(res == VK_SUCCESS && e->host.last_had_cmd, "cs_submit res=%d had_cmd=%d", res, e->host.last_had_cmd);

   *out_num_primaries = e->host.last_cmd.NumPrimaries;
   memcpy(out_primaries, e->host.last_cmd.WrittenPrimaries, sizeof(e->host.last_cmd.WrittenPrimaries));

   VkDevice dev = radv_device_to_handle(e->device);
   vk_common_FreeCommandBuffers(dev, vk_command_pool_to_handle(pool), 1, &cmd);
}

static bool
has_primary(uint32_t count, const uint32_t primaries[D3DDDI_MAX_WRITTEN_PRIMARIES], uint32_t handle)
{
   for (uint32_t i = 0; i < count && i < D3DDDI_MAX_WRITTEN_PRIMARIES; i++) {
      if (primaries[i] == handle)
         return true;
   }
   return false;
}

static void
check_primaries_empty(const char *tag, uint32_t n, const uint32_t p[D3DDDI_MAX_WRITTEN_PRIMARIES])
{
   CHECKF(n == 0 && !has_primary(n, p, PRIMARY_SRC_HANDLE) && !has_primary(n, p, PRIMARY_DST_HANDLE),
          "%s: expected 0 WrittenPrimaries, got n=%u [0x%x, 0x%x]", tag, n, n > 0 ? p[0] : 0u, n > 1 ? p[1] : 0u);
}

static void
check_primaries_dst_only(const char *tag, uint32_t n, const uint32_t p[D3DDDI_MAX_WRITTEN_PRIMARIES])
{
   CHECKF(n == 1 && p[0] == PRIMARY_DST_HANDLE && !has_primary(n, p, PRIMARY_SRC_HANDLE),
          "%s: expected [0x%x] ONLY, got n=%u [0x%x, 0x%x]", tag, PRIMARY_DST_HANDLE, n, n > 0 ? p[0] : 0u,
          n > 1 ? p[1] : 0u);
}

/* ==========================================================================
 * Side A: Read-only primaries MUST NOT enter WrittenPrimaries
 * ========================================================================== */

static void
test_A1_copy_image_sdma_read_only(struct test_env *e)
{
   VkCommandBuffer cmd = alloc_and_begin_cmd(e, &e->pool_xfer, VK_COMMAND_BUFFER_LEVEL_PRIMARY);
   struct radv_cmd_buffer *rcmd = radv_cmd_buffer_from_handle(cmd);
   const VkImageCopy2 region = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_COPY_2,
      .srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
      .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
      .extent = {64, 64, 1},
   };
   CHECK(radv_sdma_supports_image(rcmd, radv_image_from_handle(e->img_primary_src_lin),
                                  VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, &region.srcSubresource, false));
   CHECK(radv_sdma_supports_image(rcmd, radv_image_from_handle(e->img_normal_lin),
                                  VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &region.dstSubresource, true));
   const VkCopyImageInfo2 info = {
      .sType = VK_STRUCTURE_TYPE_COPY_IMAGE_INFO_2,
      .srcImage = e->img_primary_src_lin,
      .srcImageLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
      .dstImage = e->img_normal_lin,
      .dstImageLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
      .regionCount = 1,
      .pRegions = &region,
   };
   radv_CmdCopyImage2(cmd, &info);

   uint32_t n = 0, p[D3DDDI_MAX_WRITTEN_PRIMARIES] = {0};
   submit_and_free_cmd(e, &e->pool_xfer, cmd, &n, p);
   check_primaries_empty("A1 CopyImage SDMA read-only primary_src", n, p);
}

static void
test_A2_copy_image_to_buffer_read_only(struct test_env *e)
{
   const VkBufferImageCopy2 region = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_IMAGE_COPY_2,
      .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
      .imageExtent = {64, 64, 1},
   };

   /* A2a: TRANSFER (SDMA) queue */
   {
      VkCommandBuffer cmd = alloc_and_begin_cmd(e, &e->pool_xfer, VK_COMMAND_BUFFER_LEVEL_PRIMARY);
      struct radv_cmd_buffer *rcmd = radv_cmd_buffer_from_handle(cmd);
      CHECK(radv_sdma_supports_image(rcmd, radv_image_from_handle(e->img_primary_src_lin),
                                     VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, &region.imageSubresource, false));
      const VkCopyImageToBufferInfo2 info = {
         .sType = VK_STRUCTURE_TYPE_COPY_IMAGE_TO_BUFFER_INFO_2,
         .srcImage = e->img_primary_src_lin,
         .srcImageLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
         .dstBuffer = e->buf_normal,
         .regionCount = 1,
         .pRegions = &region,
      };
      radv_CmdCopyImageToBuffer2(cmd, &info);

      uint32_t n = 0, p[D3DDDI_MAX_WRITTEN_PRIMARIES] = {0};
      submit_and_free_cmd(e, &e->pool_xfer, cmd, &n, p);
      check_primaries_empty("A2a CopyImageToBuffer TRANSFER read-only primary_src", n, p);
   }

   /* A2b: GENERAL (compute/gfx) queue */
   {
      VkCommandBuffer cmd = alloc_and_begin_cmd(e, &e->pool_gfx, VK_COMMAND_BUFFER_LEVEL_PRIMARY);
      const VkCopyImageToBufferInfo2 info = {
         .sType = VK_STRUCTURE_TYPE_COPY_IMAGE_TO_BUFFER_INFO_2,
         .srcImage = e->img_primary_src,
         .srcImageLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
         .dstBuffer = e->buf_normal,
         .regionCount = 1,
         .pRegions = &region,
      };
      radv_CmdCopyImageToBuffer2(cmd, &info);

      uint32_t n = 0, p[D3DDDI_MAX_WRITTEN_PRIMARIES] = {0};
      submit_and_free_cmd(e, &e->pool_gfx, cmd, &n, p);
      check_primaries_empty("A2b CopyImageToBuffer GENERAL read-only primary_src", n, p);
   }
}

static void
test_A3_meta_bind_descriptors_read_only(struct test_env *e)
{
   VkDevice dev = radv_device_to_handle(e->device);
   const VkDescriptorSetLayoutBinding bindings[2] = {
      {
         .binding = 0,
         .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
         .descriptorCount = 1,
         .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
      },
      {
         .binding = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
         .descriptorCount = 1,
         .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
      },
   };
   const VkDescriptorSetLayoutCreateInfo dsl_ci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .bindingCount = 2,
      .pBindings = bindings,
   };
   VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
   CHECK(radv_CreateDescriptorSetLayout(dev, &dsl_ci, NULL, &dsl) == VK_SUCCESS);

   const VkPipelineLayoutCreateInfo pl_ci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .setLayoutCount = 1,
      .pSetLayouts = &dsl,
   };
   VkPipelineLayout pl = VK_NULL_HANDLE;
   CHECK(radv_CreatePipelineLayout(dev, &pl_ci, NULL, &pl) == VK_SUCCESS);

   VkCommandBuffer cmd = alloc_and_begin_cmd(e, &e->pool_gfx, VK_COMMAND_BUFFER_LEVEL_PRIMARY);
   struct radv_cmd_buffer *rcmd = radv_cmd_buffer_from_handle(cmd);
   radv_meta_begin(rcmd);

   const VkDescriptorImageInfo img_sampled = {
      .sampler = VK_NULL_HANDLE,
      .imageView = e->iview_primary_src,
      .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
   };
   const VkDescriptorImageInfo img_combined = {
      .sampler = e->sampler,
      .imageView = e->iview_primary_src,
      .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
   };
   const VkDescriptorGetInfoEXT descs[2] = {
      {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT,
         .type = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
         .data.pSampledImage = &img_sampled,
      },
      {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT,
         .type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
         .data.pCombinedImageSampler = &img_combined,
      },
   };
   radv_meta_bind_descriptors(rcmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pl, 2, descs);
   radv_meta_end(rcmd);

   uint32_t n = 0, p[D3DDDI_MAX_WRITTEN_PRIMARIES] = {0};
   submit_and_free_cmd(e, &e->pool_gfx, cmd, &n, p);
   check_primaries_empty("A3 radv_meta_bind_descriptors sampled/combined primary_src", n, p);

   radv_DestroyPipelineLayout(dev, pl, NULL);
   vk_common_DestroyDescriptorSetLayout(dev, dsl, NULL);
}

static void
test_A4_meta_cs_blit_read_only(struct test_env *e)
{
   /* A4a: STORAGE_IMAGE read-only src path (linear_filter = false, non-FMASK 1x RGBA8 copy). */
   {
      VkCommandBuffer cmd = alloc_and_begin_cmd(e, &e->pool_gfx, VK_COMMAND_BUFFER_LEVEL_PRIMARY);
      struct radv_cmd_buffer *rcmd = radv_cmd_buffer_from_handle(cmd);
      radv_meta_begin(rcmd);
      const struct radv_meta_cs_blit_region region = {
         .src_aspect = VK_IMAGE_ASPECT_COLOR_BIT,
         .dst_aspect = VK_IMAGE_ASPECT_COLOR_BIT,
         .src_format = VK_FORMAT_R8G8B8A8_UNORM,
         .dst_format = VK_FORMAT_R8G8B8A8_UNORM,
         .src_level = 0,
         .dst_level = 0,
         .src_offset = {0, 0, 0},
         .dst_offset = {0, 0, 0},
         .src_extent = {64, 64, 1},
         .dst_extent = {64, 64, 1},
      };
      const struct radv_meta_cs_blit_info info = {
         .src_image = radv_image_from_handle(e->img_primary_src),
         .dst_image = radv_image_from_handle(e->img_normal),
         .src_layout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
         .dst_layout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
         .src_stencil_layout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
         .dst_stencil_layout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
         .linear_filter = false,
         .is_copy = true,
         .num_regions = 1,
         .regions = &region,
      };
      CHECK(radv_meta_cs_blit_execute(rcmd, &info));
      radv_meta_end(rcmd);

      uint32_t n = 0, p[D3DDDI_MAX_WRITTEN_PRIMARIES] = {0};
      submit_and_free_cmd(e, &e->pool_gfx, cmd, &n, p);
      check_primaries_empty("A4a radv_meta_cs_blit_execute STORAGE_IMAGE read-only src", n, p);
   }

   /* A4b: 96-bit R32G32B32_SFLOAT linear path (STORAGE_BUFFER loop in radv_meta_cs_blit.c). */
   {
      VkCommandBuffer cmd = alloc_and_begin_cmd(e, &e->pool_gfx, VK_COMMAND_BUFFER_LEVEL_PRIMARY);
      struct radv_cmd_buffer *rcmd = radv_cmd_buffer_from_handle(cmd);
      radv_meta_begin(rcmd);
      const struct radv_meta_cs_blit_region region = {
         .src_aspect = VK_IMAGE_ASPECT_COLOR_BIT,
         .dst_aspect = VK_IMAGE_ASPECT_COLOR_BIT,
         .src_format = VK_FORMAT_R32G32B32_SFLOAT,
         .dst_format = VK_FORMAT_R32G32B32_SFLOAT,
         .src_level = 0,
         .dst_level = 0,
         .src_offset = {0, 0, 0},
         .dst_offset = {0, 0, 0},
         .src_extent = {16, 16, 1},
         .dst_extent = {16, 16, 1},
      };
      const struct radv_meta_cs_blit_info info = {
         .src_image = radv_image_from_handle(e->img_primary_src_96),
         .dst_image = radv_image_from_handle(e->img_normal_96),
         .src_layout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
         .dst_layout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
         .src_stencil_layout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
         .dst_stencil_layout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
         .linear_filter = false,
         .is_copy = true,
         .num_regions = 1,
         .regions = &region,
      };
      CHECK(radv_meta_cs_blit_execute(rcmd, &info));
      radv_meta_end(rcmd);

      uint32_t n = 0, p[D3DDDI_MAX_WRITTEN_PRIMARIES] = {0};
      submit_and_free_cmd(e, &e->pool_gfx, cmd, &n, p);
      check_primaries_empty("A4b radv_meta_cs_blit_execute 96-bit read-only src", n, p);
   }
}

static void
test_A5_witness_mode_parity(void)
{
   struct test_env e;
   CHECK(test_env_init(&e, true));
   if (!e.device)
      return;

   VkCommandBuffer cmd = alloc_and_begin_cmd(&e, &e.pool_gfx, VK_COMMAND_BUFFER_LEVEL_PRIMARY);
   struct radv_cmd_buffer *rcmd = radv_cmd_buffer_from_handle(cmd);
   struct radv_wddm2_cs *wcs = (struct radv_wddm2_cs *)rcmd->cs->b;
   CHECK(wcs->buffers != NULL);

   const VkBufferImageCopy2 region = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_IMAGE_COPY_2,
      .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
      .imageExtent = {64, 64, 1},
   };
   const VkCopyImageToBufferInfo2 info = {
      .sType = VK_STRUCTURE_TYPE_COPY_IMAGE_TO_BUFFER_INFO_2,
      .srcImage = e.img_primary_src,
      .srcImageLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
      .dstBuffer = e.buf_normal,
      .regionCount = 1,
      .pRegions = &region,
   };
   radv_CmdCopyImageToBuffer2(cmd, &info);

   /* Deferred-destruction witness MUST keep primary_src in cs->buffers! */
   CHECK(wcs->buffers && _mesa_set_search(wcs->buffers, radv_wddm2_bo(e.bo_primary_src)) != NULL);

   uint32_t n = 0, p[D3DDDI_MAX_WRITTEN_PRIMARIES] = {0};
   submit_and_free_cmd(&e, &e.pool_gfx, cmd, &n, p);
   check_primaries_empty("A5 witness=true read-only primary_src in cs->buffers but absent from WrittenPrimaries", n, p);

   test_env_finish(&e);
}

/* ==========================================================================
 * Side B: Every true write path MUST include primary_dst (and NOT primary_src)
 * ========================================================================== */

static void
test_B1_copy_image_dst(struct test_env *e)
{
   const VkImageCopy2 region = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_COPY_2,
      .srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
      .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
      .extent = {64, 64, 1},
   };

   /* B1a: TRANSFER (SDMA) queue */
   {
      VkCommandBuffer cmd = alloc_and_begin_cmd(e, &e->pool_xfer, VK_COMMAND_BUFFER_LEVEL_PRIMARY);
      struct radv_cmd_buffer *rcmd = radv_cmd_buffer_from_handle(cmd);
      CHECK(radv_sdma_supports_image(rcmd, radv_image_from_handle(e->img_primary_src_lin),
                                     VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, &region.srcSubresource, false));
      CHECK(radv_sdma_supports_image(rcmd, radv_image_from_handle(e->img_primary_dst_lin),
                                     VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &region.dstSubresource, true));
      const VkCopyImageInfo2 info = {
         .sType = VK_STRUCTURE_TYPE_COPY_IMAGE_INFO_2,
         .srcImage = e->img_primary_src_lin,
         .srcImageLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
         .dstImage = e->img_primary_dst_lin,
         .dstImageLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
         .regionCount = 1,
         .pRegions = &region,
      };
      radv_CmdCopyImage2(cmd, &info);

      uint32_t n = 0, p[D3DDDI_MAX_WRITTEN_PRIMARIES] = {0};
      submit_and_free_cmd(e, &e->pool_xfer, cmd, &n, p);
      check_primaries_dst_only("B1a CopyImage TRANSFER primary_src -> primary_dst", n, p);
   }

   /* B1b: GENERAL queue */
   {
      VkCommandBuffer cmd = alloc_and_begin_cmd(e, &e->pool_gfx, VK_COMMAND_BUFFER_LEVEL_PRIMARY);
      const VkCopyImageInfo2 info = {
         .sType = VK_STRUCTURE_TYPE_COPY_IMAGE_INFO_2,
         .srcImage = e->img_primary_src,
         .srcImageLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
         .dstImage = e->img_primary_dst,
         .dstImageLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
         .regionCount = 1,
         .pRegions = &region,
      };
      radv_CmdCopyImage2(cmd, &info);

      uint32_t n = 0, p[D3DDDI_MAX_WRITTEN_PRIMARIES] = {0};
      submit_and_free_cmd(e, &e->pool_gfx, cmd, &n, p);
      check_primaries_dst_only("B1b CopyImage GENERAL primary_src -> primary_dst", n, p);
   }
}

static void
test_B2_copy_buffer_to_image_dst(struct test_env *e)
{
   const VkBufferImageCopy2 region = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_IMAGE_COPY_2,
      .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
      .imageExtent = {64, 64, 1},
   };

   /* B2a: TRANSFER (SDMA) queue */
   {
      VkCommandBuffer cmd = alloc_and_begin_cmd(e, &e->pool_xfer, VK_COMMAND_BUFFER_LEVEL_PRIMARY);
      struct radv_cmd_buffer *rcmd = radv_cmd_buffer_from_handle(cmd);
      CHECK(radv_sdma_supports_image(rcmd, radv_image_from_handle(e->img_primary_dst_lin),
                                     VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &region.imageSubresource, true));
      const VkCopyBufferToImageInfo2 info = {
         .sType = VK_STRUCTURE_TYPE_COPY_BUFFER_TO_IMAGE_INFO_2,
         .srcBuffer = e->buf_normal,
         .dstImage = e->img_primary_dst_lin,
         .dstImageLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
         .regionCount = 1,
         .pRegions = &region,
      };
      radv_CmdCopyBufferToImage2(cmd, &info);

      uint32_t n = 0, p[D3DDDI_MAX_WRITTEN_PRIMARIES] = {0};
      submit_and_free_cmd(e, &e->pool_xfer, cmd, &n, p);
      check_primaries_dst_only("B2a CopyBufferToImage TRANSFER dst=primary_dst", n, p);
   }

   /* B2b: GENERAL queue */
   {
      VkCommandBuffer cmd = alloc_and_begin_cmd(e, &e->pool_gfx, VK_COMMAND_BUFFER_LEVEL_PRIMARY);
      const VkCopyBufferToImageInfo2 info = {
         .sType = VK_STRUCTURE_TYPE_COPY_BUFFER_TO_IMAGE_INFO_2,
         .srcBuffer = e->buf_normal,
         .dstImage = e->img_primary_dst,
         .dstImageLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
         .regionCount = 1,
         .pRegions = &region,
      };
      radv_CmdCopyBufferToImage2(cmd, &info);

      uint32_t n = 0, p[D3DDDI_MAX_WRITTEN_PRIMARIES] = {0};
      submit_and_free_cmd(e, &e->pool_gfx, cmd, &n, p);
      check_primaries_dst_only("B2b CopyBufferToImage GENERAL dst=primary_dst", n, p);
   }
}

static void
test_B3_clear_color_image(struct test_env *e)
{
   const VkImageSubresourceRange range = {
      .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
      .baseMipLevel = 0,
      .levelCount = 1,
      .baseArrayLayer = 0,
      .layerCount = 1,
   };

   /* B3a: Fast-clear (DCC/CMASK optimal image, clear color 0,0,0,1). */
   {
      struct radv_image *fast_img = radv_image_from_handle(e->img_primary_dst_fast);
      CHECK(radv_dcc_enabled(fast_img, 0) || radv_image_has_cmask(fast_img));
      VkCommandBuffer cmd = alloc_and_begin_cmd(e, &e->pool_gfx, VK_COMMAND_BUFFER_LEVEL_PRIMARY);
      const VkClearColorValue black = {.float32 = {0.0f, 0.0f, 0.0f, 1.0f}};
      radv_CmdClearColorImage(cmd, e->img_primary_dst_fast, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &black, 1, &range);

      uint32_t n = 0, p[D3DDDI_MAX_WRITTEN_PRIMARIES] = {0};
      submit_and_free_cmd(e, &e->pool_gfx, cmd, &n, p);
      check_primaries_dst_only("B3a ClearColorImage fast-clear primary_dst", n, p);
   }

   /* B3b: Slow-clear (linear image without DCC/CMASK, arbitrary clear color). */
   {
      VkCommandBuffer cmd = alloc_and_begin_cmd(e, &e->pool_gfx, VK_COMMAND_BUFFER_LEVEL_PRIMARY);
      const VkClearColorValue color = {.float32 = {0.25f, 0.5f, 0.75f, 0.5f}};
      radv_CmdClearColorImage(cmd, e->img_primary_dst_lin, VK_IMAGE_LAYOUT_GENERAL, &color, 1, &range);

      uint32_t n = 0, p[D3DDDI_MAX_WRITTEN_PRIMARIES] = {0};
      submit_and_free_cmd(e, &e->pool_gfx, cmd, &n, p);
      check_primaries_dst_only("B3b ClearColorImage slow-clear primary_dst", n, p);
   }
}

static void
test_B4_render_pass_color_attachment(struct test_env *e)
{
   VkCommandBuffer cmd = alloc_and_begin_cmd(e, &e->pool_gfx, VK_COMMAND_BUFFER_LEVEL_PRIMARY);
   const VkRenderingAttachmentInfo color_att = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = e->iview_primary_dst,
      .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
   };
   const VkRenderingInfo ri = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = {.offset = {0, 0}, .extent = {64, 64}},
      .layerCount = 1,
      .colorAttachmentCount = 1,
      .pColorAttachments = &color_att,
   };
   const VkRenderingEndInfoKHR end_info = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_END_INFO_KHR,
   };
   radv_CmdBeginRendering(cmd, &ri);
   radv_CmdEndRendering2KHR(cmd, &end_info);

   uint32_t n = 0, p[D3DDDI_MAX_WRITTEN_PRIMARIES] = {0};
   submit_and_free_cmd(e, &e->pool_gfx, cmd, &n, p);
   check_primaries_dst_only("B4 radv_CmdBeginRendering color attachment primary_dst", n, p);
}

static void
test_B5_blit_and_resolve_image(struct test_env *e)
{
   /* B5a: BlitImage (scaled linear blit: primary_src -> primary_dst). */
   {
      VkCommandBuffer cmd = alloc_and_begin_cmd(e, &e->pool_gfx, VK_COMMAND_BUFFER_LEVEL_PRIMARY);
      const VkImageBlit2 region = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_BLIT_2,
         .srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
         .srcOffsets = {{0, 0, 0}, {64, 64, 1}},
         .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
         .dstOffsets = {{0, 0, 0}, {32, 32, 1}},
      };
      const VkBlitImageInfo2 info = {
         .sType = VK_STRUCTURE_TYPE_BLIT_IMAGE_INFO_2,
         .srcImage = e->img_primary_src,
         .srcImageLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
         .dstImage = e->img_primary_dst,
         .dstImageLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
         .regionCount = 1,
         .pRegions = &region,
         .filter = VK_FILTER_LINEAR,
      };
      radv_CmdBlitImage2(cmd, &info);

      uint32_t n = 0, p[D3DDDI_MAX_WRITTEN_PRIMARIES] = {0};
      submit_and_free_cmd(e, &e->pool_gfx, cmd, &n, p);
      check_primaries_dst_only("B5a BlitImage primary_src -> primary_dst", n, p);
   }

   /* B5b: ResolveImage (4x MSAA primary_src -> 1x primary_dst). */
   {
      VkCommandBuffer cmd = alloc_and_begin_cmd(e, &e->pool_gfx, VK_COMMAND_BUFFER_LEVEL_PRIMARY);
      const VkImageResolve2 region = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_RESOLVE_2,
         .srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
         .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
         .extent = {64, 64, 1},
      };
      const VkResolveImageInfo2 info = {
         .sType = VK_STRUCTURE_TYPE_RESOLVE_IMAGE_INFO_2,
         .srcImage = e->img_primary_src_msaa,
         .srcImageLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
         .dstImage = e->img_primary_dst,
         .dstImageLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
         .regionCount = 1,
         .pRegions = &region,
      };
      radv_CmdResolveImage2(cmd, &info);

      uint32_t n = 0, p[D3DDDI_MAX_WRITTEN_PRIMARIES] = {0};
      submit_and_free_cmd(e, &e->pool_gfx, cmd, &n, p);
      check_primaries_dst_only("B5b ResolveImage 4x MSAA primary_src -> primary_dst", n, p);
   }
}

static void
test_B6_descriptors_storage_vs_sampled(struct test_env *e)
{
   VkDevice dev = radv_device_to_handle(e->device);
   const VkDescriptorSetLayoutBinding bindings[2] = {
      {
         .binding = 0,
         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
         .descriptorCount = 1,
         .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
      },
      {
         .binding = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
         .descriptorCount = 1,
         .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
      },
   };

   /* B6a: Classic VkDescriptorSet via radv_UpdateDescriptorSets + radv_CmdBindDescriptorSets2. */
   {
      const VkDescriptorSetLayoutCreateInfo dsl_ci = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
         .bindingCount = 2,
         .pBindings = bindings,
      };
      VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
      CHECK(radv_CreateDescriptorSetLayout(dev, &dsl_ci, NULL, &dsl) == VK_SUCCESS);

      const VkPipelineLayoutCreateInfo pl_ci = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
         .setLayoutCount = 1,
         .pSetLayouts = &dsl,
      };
      VkPipelineLayout pl = VK_NULL_HANDLE;
      CHECK(radv_CreatePipelineLayout(dev, &pl_ci, NULL, &pl) == VK_SUCCESS);

      const VkDescriptorPoolSize pool_sizes[2] = {
         {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 2},
         {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 2},
      };
      const VkDescriptorPoolCreateInfo pool_ci = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
         .flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT,
         .maxSets = 2,
         .poolSizeCount = 2,
         .pPoolSizes = pool_sizes,
      };
      VkDescriptorPool dpool = VK_NULL_HANDLE;
      CHECK(radv_CreateDescriptorPool(dev, &pool_ci, NULL, &dpool) == VK_SUCCESS);

      const VkDescriptorSetAllocateInfo ds_ai = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
         .descriptorPool = dpool,
         .descriptorSetCount = 1,
         .pSetLayouts = &dsl,
      };
      VkDescriptorSet dset = VK_NULL_HANDLE;
      CHECK(radv_AllocateDescriptorSets(dev, &ds_ai, &dset) == VK_SUCCESS);

      const VkDescriptorImageInfo dst_img_info = {
         .imageView = e->iview_primary_dst,
         .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
      };
      const VkDescriptorImageInfo src_img_info = {
         .imageView = e->iview_primary_src,
         .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
      };
      const VkWriteDescriptorSet writes[2] = {
         {
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet = dset,
            .dstBinding = 0,
            .descriptorCount = 1,
            .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
            .pImageInfo = &dst_img_info,
         },
         {
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet = dset,
            .dstBinding = 1,
            .descriptorCount = 1,
            .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
            .pImageInfo = &src_img_info,
         },
      };
      radv_UpdateDescriptorSets(dev, 2, writes, 0, NULL);

      VkCommandBuffer cmd = alloc_and_begin_cmd(e, &e->pool_gfx, VK_COMMAND_BUFFER_LEVEL_PRIMARY);
      const VkBindDescriptorSetsInfo bind_info = {
         .sType = VK_STRUCTURE_TYPE_BIND_DESCRIPTOR_SETS_INFO,
         .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
         .layout = pl,
         .firstSet = 0,
         .descriptorSetCount = 1,
         .pDescriptorSets = &dset,
      };
      radv_CmdBindDescriptorSets2(cmd, &bind_info);

      uint32_t n = 0, p[D3DDDI_MAX_WRITTEN_PRIMARIES] = {0};
      submit_and_free_cmd(e, &e->pool_gfx, cmd, &n, p);
      check_primaries_dst_only("B6a Classic VkDescriptorSet STORAGE(primary_dst)+SAMPLED(primary_src)", n, p);

      /* Re-update binding 0 from primary_dst to normal image: next bind must NOT report primary_dst. */
      const VkDescriptorImageInfo normal_img_info = {
         .imageView = e->iview_normal,
         .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
      };
      const VkWriteDescriptorSet overwrite = {
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstSet = dset,
         .dstBinding = 0,
         .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
         .pImageInfo = &normal_img_info,
      };
      radv_UpdateDescriptorSets(dev, 1, &overwrite, 0, NULL);

      VkCommandBuffer cmd2 = alloc_and_begin_cmd(e, &e->pool_gfx, VK_COMMAND_BUFFER_LEVEL_PRIMARY);
      radv_CmdBindDescriptorSets2(cmd2, &bind_info);
      submit_and_free_cmd(e, &e->pool_gfx, cmd2, &n, p);
      check_primaries_empty("B6a-reupdate Classic VkDescriptorSet overwritten with normal image", n, p);

      radv_DestroyDescriptorPool(dev, dpool, NULL);
      radv_DestroyPipelineLayout(dev, pl, NULL);
      vk_common_DestroyDescriptorSetLayout(dev, dsl, NULL);
   }

   /* B6b: Push descriptors via radv_CmdPushDescriptorSet2. */
   {
      const VkDescriptorSetLayoutCreateInfo dsl_ci = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
         .flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT,
         .bindingCount = 2,
         .pBindings = bindings,
      };
      VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
      CHECK(radv_CreateDescriptorSetLayout(dev, &dsl_ci, NULL, &dsl) == VK_SUCCESS);

      const VkPipelineLayoutCreateInfo pl_ci = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
         .setLayoutCount = 1,
         .pSetLayouts = &dsl,
      };
      VkPipelineLayout pl = VK_NULL_HANDLE;
      CHECK(radv_CreatePipelineLayout(dev, &pl_ci, NULL, &pl) == VK_SUCCESS);

      const VkDescriptorImageInfo dst_img_info = {
         .imageView = e->iview_primary_dst,
         .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
      };
      const VkDescriptorImageInfo src_img_info = {
         .imageView = e->iview_primary_src,
         .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
      };
      const VkWriteDescriptorSet writes[2] = {
         {
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstBinding = 0,
            .descriptorCount = 1,
            .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
            .pImageInfo = &dst_img_info,
         },
         {
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstBinding = 1,
            .descriptorCount = 1,
            .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
            .pImageInfo = &src_img_info,
         },
      };

      VkCommandBuffer cmd = alloc_and_begin_cmd(e, &e->pool_gfx, VK_COMMAND_BUFFER_LEVEL_PRIMARY);
      const VkPushDescriptorSetInfo push_info = {
         .sType = VK_STRUCTURE_TYPE_PUSH_DESCRIPTOR_SET_INFO,
         .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
         .layout = pl,
         .set = 0,
         .descriptorWriteCount = 2,
         .pDescriptorWrites = writes,
      };
      radv_CmdPushDescriptorSet2(cmd, &push_info);

      uint32_t n = 0, p[D3DDDI_MAX_WRITTEN_PRIMARIES] = {0};
      submit_and_free_cmd(e, &e->pool_gfx, cmd, &n, p);
      check_primaries_dst_only("B6b radv_CmdPushDescriptorSet2 STORAGE(primary_dst)+SAMPLED(primary_src)", n, p);

      radv_DestroyPipelineLayout(dev, pl, NULL);
      vk_common_DestroyDescriptorSetLayout(dev, dsl, NULL);
   }
}

static void
test_B7_pipeline_barrier2(struct test_env *e)
{
   VkCommandBuffer cmd = alloc_and_begin_cmd(e, &e->pool_gfx, VK_COMMAND_BUFFER_LEVEL_PRIMARY);
   const VkImageMemoryBarrier2 barriers[2] = {
      {
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
         .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
         .dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT,
         .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
         .newLayout = VK_IMAGE_LAYOUT_GENERAL,
         .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .image = e->img_primary_dst,
         .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
      },
      {
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
         .srcAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
         .dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT,
         .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
         .newLayout = VK_IMAGE_LAYOUT_GENERAL,
         .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .image = e->img_primary_src,
         .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
      },
   };
   const VkDependencyInfo dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 2,
      .pImageMemoryBarriers = barriers,
   };
   radv_CmdPipelineBarrier2(cmd, &dep);

   uint32_t n = 0, p[D3DDDI_MAX_WRITTEN_PRIMARIES] = {0};
   submit_and_free_cmd(e, &e->pool_gfx, cmd, &n, p);
   check_primaries_dst_only("B7 radv_CmdPipelineBarrier2 STORAGE_WRITE(primary_dst)+SAMPLED_READ(primary_src)", n, p);
}

static void
run_B8_propagation(bool witness)
{
   struct test_env e;
   CHECK(test_env_init(&e, witness));
   if (!e.device)
      return;

   const VkBufferImageCopy2 region = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_IMAGE_COPY_2,
      .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
      .imageExtent = {64, 64, 1},
   };
   const VkCopyImageToBufferInfo2 read_info = {
      .sType = VK_STRUCTURE_TYPE_COPY_IMAGE_TO_BUFFER_INFO_2,
      .srcImage = e.img_primary_src,
      .srcImageLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
      .dstBuffer = e.buf_normal,
      .regionCount = 1,
      .pRegions = &region,
   };
   const VkCopyBufferToImageInfo2 write_info = {
      .sType = VK_STRUCTURE_TYPE_COPY_BUFFER_TO_IMAGE_INFO_2,
      .srcBuffer = e.buf_normal,
      .dstImage = e.img_primary_dst,
      .dstImageLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
      .regionCount = 1,
      .pRegions = &region,
   };
   VkDevice dev = radv_device_to_handle(e.device);

   /* B8a: Secondary CB via radv_CmdExecuteCommands (read-only primary_src + written primary_dst). */
   {
      VkCommandBuffer sec_ro = alloc_and_begin_cmd(&e, &e.pool_gfx, VK_COMMAND_BUFFER_LEVEL_SECONDARY);
      radv_CmdCopyImageToBuffer2(sec_ro, &read_info);
      CHECK(radv_EndCommandBuffer(sec_ro) == VK_SUCCESS);

      VkCommandBuffer pri_ro = alloc_and_begin_cmd(&e, &e.pool_gfx, VK_COMMAND_BUFFER_LEVEL_PRIMARY);
      radv_CmdExecuteCommands(pri_ro, 1, &sec_ro);
      if (witness) {
         struct radv_wddm2_cs *pwcs = (struct radv_wddm2_cs *)radv_cmd_buffer_from_handle(pri_ro)->cs->b;
         CHECK(pwcs->buffers && _mesa_set_search(pwcs->buffers, radv_wddm2_bo(e.bo_primary_src)) != NULL);
      }
      uint32_t n = 0, p[D3DDDI_MAX_WRITTEN_PRIMARIES] = {0};
      submit_and_free_cmd(&e, &e.pool_gfx, pri_ro, &n, p);
      check_primaries_empty(witness ? "B8a-ro execute_secondary (witness=true)"
                                    : "B8a-ro execute_secondary (witness=false)",
                            n, p);

      VkCommandBuffer sec_rw = alloc_and_begin_cmd(&e, &e.pool_gfx, VK_COMMAND_BUFFER_LEVEL_SECONDARY);
      radv_CmdCopyImageToBuffer2(sec_rw, &read_info);
      radv_CmdCopyBufferToImage2(sec_rw, &write_info);
      CHECK(radv_EndCommandBuffer(sec_rw) == VK_SUCCESS);

      VkCommandBuffer pri_rw = alloc_and_begin_cmd(&e, &e.pool_gfx, VK_COMMAND_BUFFER_LEVEL_PRIMARY);
      radv_CmdExecuteCommands(pri_rw, 1, &sec_rw);
      submit_and_free_cmd(&e, &e.pool_gfx, pri_rw, &n, p);
      check_primaries_dst_only(witness ? "B8a-rw execute_secondary (witness=true)"
                                       : "B8a-rw execute_secondary (witness=false)",
                               n, p);

      vk_common_FreeCommandBuffers(dev, vk_command_pool_to_handle(&e.pool_gfx), 1, &sec_ro);
      vk_common_FreeCommandBuffers(dev, vk_command_pool_to_handle(&e.pool_gfx), 1, &sec_rw);
   }

   /* B8b: cs_merge_buffers propagation (read-only primary_src absent, written primary_dst present). */
   {
      VkCommandBuffer helper_rw = alloc_and_begin_cmd(&e, &e.pool_gfx, VK_COMMAND_BUFFER_LEVEL_PRIMARY);
      radv_CmdCopyImageToBuffer2(helper_rw, &read_info);
      radv_CmdCopyBufferToImage2(helper_rw, &write_info);
      CHECK(radv_EndCommandBuffer(helper_rw) == VK_SUCCESS);

      VkCommandBuffer parent = alloc_and_begin_cmd(&e, &e.pool_gfx, VK_COMMAND_BUFFER_LEVEL_PRIMARY);
      e.ws->base.cs_merge_buffers(radv_cmd_buffer_from_handle(parent)->cs->b,
                                  radv_cmd_buffer_from_handle(helper_rw)->cs->b);
      if (witness) {
         struct radv_wddm2_cs *pwcs = (struct radv_wddm2_cs *)radv_cmd_buffer_from_handle(parent)->cs->b;
         CHECK(pwcs->buffers && _mesa_set_search(pwcs->buffers, radv_wddm2_bo(e.bo_primary_src)) != NULL);
      }
      uint32_t n = 0, p[D3DDDI_MAX_WRITTEN_PRIMARIES] = {0};
      submit_and_free_cmd(&e, &e.pool_gfx, parent, &n, p);
      check_primaries_dst_only(witness ? "B8b cs_merge_buffers (witness=true)"
                                       : "B8b cs_merge_buffers (witness=false)",
                               n, p);

      vk_common_FreeCommandBuffers(dev, vk_command_pool_to_handle(&e.pool_gfx), 1, &helper_rw);
   }

   /* B8c: cs_chain propagation (cb_a -> cb_b, where cb_b has read-only primary_src + written primary_dst). */
   {
      e.ws->chain_ib = true;
      VkCommandBuffer cb_a = alloc_and_begin_cmd(&e, &e.pool_gfx, VK_COMMAND_BUFFER_LEVEL_PRIMARY);
      {
         struct ac_cmdbuf *a = radv_cmd_buffer_from_handle(cb_a)->cs->b;
         a->reserved_dw = a->cdw + 4u;
         for (unsigned i = 0; i < 4; i++)
            a->buf[a->cdw++] = 0xffff1000u;
      }
      CHECK(radv_EndCommandBuffer(cb_a) == VK_SUCCESS);

      VkCommandBuffer cb_b = alloc_and_begin_cmd(&e, &e.pool_gfx, VK_COMMAND_BUFFER_LEVEL_PRIMARY);
      radv_CmdCopyImageToBuffer2(cb_b, &read_info);
      radv_CmdCopyBufferToImage2(cb_b, &write_info);
      CHECK(radv_EndCommandBuffer(cb_b) == VK_SUCCESS);

      struct ac_cmdbuf *cs_a = radv_cmd_buffer_from_handle(cb_a)->cs->b;
      struct ac_cmdbuf *cs_b = radv_cmd_buffer_from_handle(cb_b)->cs->b;
      if (e.ws->base.cs_chain(cs_a, cs_b, false)) {
         e.host.last_had_cmd = false;
         memset(&e.host.last_cmd, 0, sizeof(e.host.last_cmd));
         struct ac_cmdbuf *arr[1] = {cs_a};
         struct radv_winsys_submit_info submit = {
            .ip_type = AMD_IP_GFX,
            .queue_index = 0,
            .cs_count = 1,
            .cs_array = arr,
         };
         CHECK(e.ws->base.cs_submit(e.ctx, &submit, 0, NULL, 0, NULL) == VK_SUCCESS);
         check_primaries_dst_only(witness ? "B8c cs_chain (witness=true)" : "B8c cs_chain (witness=false)",
                                  e.host.last_cmd.NumPrimaries, e.host.last_cmd.WrittenPrimaries);
         e.ws->base.cs_unchain(cs_a);
      } else {
         CHECKF(false, "B8c cs_chain returned false (witness=%d)", witness);
      }

      vk_common_FreeCommandBuffers(dev, vk_command_pool_to_handle(&e.pool_gfx), 1, &cb_a);
      vk_common_FreeCommandBuffers(dev, vk_command_pool_to_handle(&e.pool_gfx), 1, &cb_b);
   }

   test_env_finish(&e);
}

int
main(void)
{
   struct test_env e;
   if (!test_env_init(&e, false)) {
      fprintf(stderr, "FAIL: test_env_init(witness=false) failed\n");
      return 1;
   }

   test_A1_copy_image_sdma_read_only(&e);
   test_A2_copy_image_to_buffer_read_only(&e);
   test_A3_meta_bind_descriptors_read_only(&e);
   test_A4_meta_cs_blit_read_only(&e);

   test_B1_copy_image_dst(&e);
   test_B2_copy_buffer_to_image_dst(&e);
   test_B3_clear_color_image(&e);
   test_B4_render_pass_color_attachment(&e);
   test_B5_blit_and_resolve_image(&e);
   test_B6_descriptors_storage_vs_sampled(&e);
   test_B7_pipeline_barrier2(&e);

   test_env_finish(&e);

   test_A5_witness_mode_parity();
   run_B8_propagation(false);
   run_B8_propagation(true);

   if (failures) {
      fprintf(stderr, "radv_wddm2_written_primaries_test: %u/%u checks failed\n", failures, checks);
      return 1;
   }
   printf("radv_wddm2_written_primaries_test: %u checks passed\n", checks);
   return 0;
}
