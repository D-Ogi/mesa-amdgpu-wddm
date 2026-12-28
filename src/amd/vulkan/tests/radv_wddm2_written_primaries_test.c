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
   unsigned submit_log_count;
   uint32_t submit_log_num_primaries[16];
   uint32_t submit_log_primary0[16];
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
         const D3DKMT_SUBMITCOMMAND *cmd = (const D3DKMT_SUBMITCOMMAND *)arg;
         m->last_cmd = *cmd;
         m->last_had_cmd = true;
         if (m->submit_log_count < ARRAY_SIZE(m->submit_log_num_primaries)) {
            m->submit_log_num_primaries[m->submit_log_count] = cmd->NumPrimaries;
            m->submit_log_primary0[m->submit_log_count] = cmd->NumPrimaries ? cmd->WrittenPrimaries[0] : 0u;
            m->submit_log_count++;
         }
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
   if (!radv_wddm2_parse_bc250_caps_blob(blob, sizeof(blob), false, false, (uint32_t)(RADV_WDDM2_32BIT_HEAP_START >> 32), 0u,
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
   /* Override witness deterministically before radv_wddm2_cs_init_functions() wires cs_add_buffer. */
   ws->deferred.witness = witness;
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
      .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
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
   simple_mtx_destroy(&e->device->storage_primaries_lock);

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
#ifdef AMDGPU_WDDM_LAB_FLAVOUR
   simple_mtx_destroy(&e->ws->omitted_primaries.lock);
#endif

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
test_B4b_depth_stencil_attachment_ro_vs_rw(struct test_env *e)
{
   VkDevice dev = radv_device_to_handle(e->device);
   const VkImageUsageFlags ds_usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
   VkImage ds_ro_img = make_bound_image(e, &e->mem_primary_src, VK_FORMAT_D32_SFLOAT, VK_IMAGE_TILING_OPTIMAL,
                                        VK_SAMPLE_COUNT_1_BIT, ds_usage, 64, 64);
   VkImage ds_rw_img = make_bound_image(e, &e->mem_primary_dst, VK_FORMAT_D32_SFLOAT, VK_IMAGE_TILING_OPTIMAL,
                                        VK_SAMPLE_COUNT_1_BIT, ds_usage, 64, 64);
   const VkImageViewCreateInfo iv_ro_ci = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .image = ds_ro_img,
      .viewType = VK_IMAGE_VIEW_TYPE_2D,
      .format = VK_FORMAT_D32_SFLOAT,
      .subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1},
   };
   const VkImageViewCreateInfo iv_rw_ci = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .image = ds_rw_img,
      .viewType = VK_IMAGE_VIEW_TYPE_2D,
      .format = VK_FORMAT_D32_SFLOAT,
      .subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1},
   };
   VkImageView iv_ro = VK_NULL_HANDLE, iv_rw = VK_NULL_HANDLE;
   CHECK(radv_CreateImageView(dev, &iv_ro_ci, NULL, &iv_ro) == VK_SUCCESS);
   CHECK(radv_CreateImageView(dev, &iv_rw_ci, NULL, &iv_rw) == VK_SUCCESS);

   const VkRenderingEndInfoKHR end_info = {.sType = VK_STRUCTURE_TYPE_RENDERING_END_INFO_KHR};

   /* Read-only depth attachment (DEPTH_STENCIL_READ_ONLY_OPTIMAL) on primary_src -> EMPTY. */
   {
      VkCommandBuffer cmd = alloc_and_begin_cmd(e, &e->pool_gfx, VK_COMMAND_BUFFER_LEVEL_PRIMARY);
      const VkRenderingAttachmentInfo depth_att = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = iv_ro,
         .imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
         .storeOp = VK_ATTACHMENT_STORE_OP_NONE,
      };
      const VkRenderingInfo ri = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea = {.offset = {0, 0}, .extent = {64, 64}},
         .layerCount = 1,
         .pDepthAttachment = &depth_att,
      };
      radv_CmdBeginRendering(cmd, &ri);
      radv_CmdEndRendering2KHR(cmd, &end_info);

      uint32_t n = 0, p[D3DDDI_MAX_WRITTEN_PRIMARIES] = {0};
      submit_and_free_cmd(e, &e->pool_gfx, cmd, &n, p);
      check_primaries_empty("B4b-ro BeginRendering DEPTH_STENCIL_READ_ONLY_OPTIMAL primary_src", n, p);
   }

   /* Writable depth attachment (DEPTH_STENCIL_ATTACHMENT_OPTIMAL) on primary_dst -> [0xA002]. */
   {
      VkCommandBuffer cmd = alloc_and_begin_cmd(e, &e->pool_gfx, VK_COMMAND_BUFFER_LEVEL_PRIMARY);
      const VkRenderingAttachmentInfo depth_att = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = iv_rw,
         .imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      };
      const VkRenderingInfo ri = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea = {.offset = {0, 0}, .extent = {64, 64}},
         .layerCount = 1,
         .pDepthAttachment = &depth_att,
      };
      radv_CmdBeginRendering(cmd, &ri);
      radv_CmdEndRendering2KHR(cmd, &end_info);

      uint32_t n = 0, p[D3DDDI_MAX_WRITTEN_PRIMARIES] = {0};
      submit_and_free_cmd(e, &e->pool_gfx, cmd, &n, p);
      check_primaries_dst_only("B4b-rw BeginRendering DEPTH_STENCIL_ATTACHMENT_OPTIMAL primary_dst", n, p);
   }

   radv_DestroyImageView(dev, iv_ro, NULL);
   radv_DestroyImageView(dev, iv_rw, NULL);
   radv_DestroyImage(dev, ds_ro_img, NULL);
   radv_DestroyImage(dev, ds_rw_img, NULL);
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
test_B6c_dynamic_buffer_preserves_storage_primary(struct test_env *e)
{
   VkDevice dev = radv_device_to_handle(e->device);
   /* Binding 0 (UNIFORM_BUFFER_DYNAMIC) and binding 1 (STORAGE_IMAGE) both get layout offset 0
    * (dynamic buffers consume 0 bytes in mapped_ptr). Updating binding 0 MUST NOT erase binding 1. */
   const VkDescriptorSetLayoutBinding bindings[2] = {
      {
         .binding = 0,
         .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
         .descriptorCount = 1,
         .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
      },
      {
         .binding = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
         .descriptorCount = 1,
         .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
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

   const VkDescriptorPoolSize pool_sizes[2] = {
      {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 2},
      {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 2},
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
   const VkDescriptorBufferInfo dyn_buf_info = {
      .buffer = e->buf_normal,
      .offset = 0,
      .range = 256,
   };

   /* (a) radv_UpdateDescriptorSets: write STORAGE_IMAGE first, then UNIFORM_BUFFER_DYNAMIC. */
   const VkWriteDescriptorSet writes[2] = {
      {
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstSet = dset,
         .dstBinding = 1,
         .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
         .pImageInfo = &dst_img_info,
      },
      {
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstSet = dset,
         .dstBinding = 0,
         .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
         .pBufferInfo = &dyn_buf_info,
      },
   };
   radv_UpdateDescriptorSets(dev, 2, writes, 0, NULL);

   const uint32_t dyn_off = 0;
   const VkBindDescriptorSetsInfo bind_info = {
      .sType = VK_STRUCTURE_TYPE_BIND_DESCRIPTOR_SETS_INFO,
      .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
      .layout = pl,
      .firstSet = 0,
      .descriptorSetCount = 1,
      .pDescriptorSets = &dset,
      .dynamicOffsetCount = 1,
      .pDynamicOffsets = &dyn_off,
   };
   {
      VkCommandBuffer cmd = alloc_and_begin_cmd(e, &e->pool_gfx, VK_COMMAND_BUFFER_LEVEL_PRIMARY);
      radv_CmdBindDescriptorSets2(cmd, &bind_info);
      uint32_t n = 0, p[D3DDDI_MAX_WRITTEN_PRIMARIES] = {0};
      submit_and_free_cmd(e, &e->pool_gfx, cmd, &n, p);
      check_primaries_dst_only("B6c-update UNIFORM_BUFFER_DYNAMIC does not erase STORAGE_IMAGE primary_dst", n, p);
   }

   /* (b) radv_UpdateDescriptorSetWithTemplate: STORAGE_IMAGE then UNIFORM_BUFFER_DYNAMIC. */
   struct b6c_templ_data {
      VkDescriptorImageInfo img;
      VkDescriptorBufferInfo buf;
   } templ_data = {
      .img = dst_img_info,
      .buf = dyn_buf_info,
   };
   const VkDescriptorUpdateTemplateEntry entries[2] = {
      {
         .dstBinding = 1,
         .dstArrayElement = 0,
         .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
         .offset = 0,
         .stride = sizeof(VkDescriptorImageInfo),
      },
      {
         .dstBinding = 0,
         .dstArrayElement = 0,
         .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
         .offset = offsetof(struct b6c_templ_data, buf),
         .stride = sizeof(VkDescriptorBufferInfo),
      },
   };
   const VkDescriptorUpdateTemplateCreateInfo tci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_UPDATE_TEMPLATE_CREATE_INFO,
      .descriptorUpdateEntryCount = 2,
      .pDescriptorUpdateEntries = entries,
      .templateType = VK_DESCRIPTOR_UPDATE_TEMPLATE_TYPE_DESCRIPTOR_SET,
      .descriptorSetLayout = dsl,
   };
   VkDescriptorUpdateTemplate templ = VK_NULL_HANDLE;
   CHECK(radv_CreateDescriptorUpdateTemplate(dev, &tci, NULL, &templ) == VK_SUCCESS);

   VkDescriptorSet dset2 = VK_NULL_HANDLE;
   CHECK(radv_AllocateDescriptorSets(dev, &ds_ai, &dset2) == VK_SUCCESS);
   radv_UpdateDescriptorSetWithTemplate(dev, dset2, templ, &templ_data);
   {
      VkBindDescriptorSetsInfo bind2 = bind_info;
      bind2.pDescriptorSets = &dset2;
      VkCommandBuffer cmd = alloc_and_begin_cmd(e, &e->pool_gfx, VK_COMMAND_BUFFER_LEVEL_PRIMARY);
      radv_CmdBindDescriptorSets2(cmd, &bind2);
      uint32_t n = 0, p[D3DDDI_MAX_WRITTEN_PRIMARIES] = {0};
      submit_and_free_cmd(e, &e->pool_gfx, cmd, &n, p);
      check_primaries_dst_only("B6c-template UNIFORM_BUFFER_DYNAMIC does not erase STORAGE_IMAGE primary_dst", n, p);
   }

   radv_DestroyDescriptorUpdateTemplate(dev, templ, NULL);
   radv_DestroyDescriptorPool(dev, dpool, NULL);
   radv_DestroyPipelineLayout(dev, pl, NULL);
   vk_common_DestroyDescriptorSetLayout(dev, dsl, NULL);
}

static void
test_B6d_templates_copy_and_mutable(struct test_env *e)
{
   VkDevice dev = radv_device_to_handle(e->device);
   const VkDescriptorImageInfo dst_img_info = {
      .imageView = e->iview_primary_dst,
      .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
   };
   const VkDescriptorImageInfo src_img_info = {
      .imageView = e->iview_primary_src,
      .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
   };
   const VkDescriptorImageInfo normal_img_info = {
      .imageView = e->iview_normal,
      .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
   };

   /* (a) UpdateDescriptorSetWithTemplate + CopyDescriptorSet */
   {
      const VkDescriptorSetLayoutBinding bindings[2] = {
         {0, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
         {1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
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

      const VkDescriptorPoolSize pool_sizes[2] = {
         {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 4},
         {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 4},
      };
      const VkDescriptorPoolCreateInfo pool_ci = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
         .maxSets = 2,
         .poolSizeCount = 2,
         .pPoolSizes = pool_sizes,
      };
      VkDescriptorPool dpool = VK_NULL_HANDLE;
      CHECK(radv_CreateDescriptorPool(dev, &pool_ci, NULL, &dpool) == VK_SUCCESS);

      const VkDescriptorSetLayout layouts[2] = {dsl, dsl};
      const VkDescriptorSetAllocateInfo ds_ai = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
         .descriptorPool = dpool,
         .descriptorSetCount = 2,
         .pSetLayouts = layouts,
      };
      VkDescriptorSet sets[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
      CHECK(radv_AllocateDescriptorSets(dev, &ds_ai, sets) == VK_SUCCESS);

      const VkDescriptorImageInfo imgs[2] = {dst_img_info, src_img_info};
      const VkDescriptorUpdateTemplateEntry entries[2] = {
         {0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 0, sizeof(VkDescriptorImageInfo)},
         {1, 0, 1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, sizeof(VkDescriptorImageInfo), sizeof(VkDescriptorImageInfo)},
      };
      const VkDescriptorUpdateTemplateCreateInfo tci = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_UPDATE_TEMPLATE_CREATE_INFO,
         .descriptorUpdateEntryCount = 2,
         .pDescriptorUpdateEntries = entries,
         .templateType = VK_DESCRIPTOR_UPDATE_TEMPLATE_TYPE_DESCRIPTOR_SET,
         .descriptorSetLayout = dsl,
      };
      VkDescriptorUpdateTemplate templ = VK_NULL_HANDLE;
      CHECK(radv_CreateDescriptorUpdateTemplate(dev, &tci, NULL, &templ) == VK_SUCCESS);

      radv_UpdateDescriptorSetWithTemplate(dev, sets[0], templ, imgs);
      {
         VkCommandBuffer cmd = alloc_and_begin_cmd(e, &e->pool_gfx, VK_COMMAND_BUFFER_LEVEL_PRIMARY);
         const VkBindDescriptorSetsInfo bi = {
            .sType = VK_STRUCTURE_TYPE_BIND_DESCRIPTOR_SETS_INFO,
            .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
            .layout = pl,
            .firstSet = 0,
            .descriptorSetCount = 1,
            .pDescriptorSets = &sets[0],
         };
         radv_CmdBindDescriptorSets2(cmd, &bi);
         uint32_t n = 0, p[D3DDDI_MAX_WRITTEN_PRIMARIES] = {0};
         submit_and_free_cmd(e, &e->pool_gfx, cmd, &n, p);
         check_primaries_dst_only("B6d-template UpdateDescriptorSetWithTemplate", n, p);
      }

      /* Copy binding 0 (primary_dst) and binding 1 (primary_src) from sets[0] to sets[1]. */
      const VkCopyDescriptorSet copies[2] = {
         {VK_STRUCTURE_TYPE_COPY_DESCRIPTOR_SET, NULL, sets[0], 0, 0, sets[1], 0, 0, 1},
         {VK_STRUCTURE_TYPE_COPY_DESCRIPTOR_SET, NULL, sets[0], 1, 0, sets[1], 1, 0, 1},
      };
      radv_UpdateDescriptorSets(dev, 0, NULL, 2, copies);
      {
         VkCommandBuffer cmd = alloc_and_begin_cmd(e, &e->pool_gfx, VK_COMMAND_BUFFER_LEVEL_PRIMARY);
         const VkBindDescriptorSetsInfo bi = {
            .sType = VK_STRUCTURE_TYPE_BIND_DESCRIPTOR_SETS_INFO,
            .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
            .layout = pl,
            .firstSet = 0,
            .descriptorSetCount = 1,
            .pDescriptorSets = &sets[1],
         };
         radv_CmdBindDescriptorSets2(cmd, &bi);
         uint32_t n = 0, p[D3DDDI_MAX_WRITTEN_PRIMARIES] = {0};
         submit_and_free_cmd(e, &e->pool_gfx, cmd, &n, p);
         check_primaries_dst_only("B6d-copy CopyDescriptorSet propagates STORAGE primary_dst only", n, p);
      }

      /* Overwrite sets[0] binding 0 with normal image and copy again -> clears sets[1]. */
      const VkWriteDescriptorSet w_norm = {
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstSet = sets[0],
         .dstBinding = 0,
         .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
         .pImageInfo = &normal_img_info,
      };
      radv_UpdateDescriptorSets(dev, 1, &w_norm, 0, NULL);
      radv_UpdateDescriptorSets(dev, 0, NULL, 1, &copies[0]);
      {
         VkCommandBuffer cmd = alloc_and_begin_cmd(e, &e->pool_gfx, VK_COMMAND_BUFFER_LEVEL_PRIMARY);
         const VkBindDescriptorSetsInfo bi = {
            .sType = VK_STRUCTURE_TYPE_BIND_DESCRIPTOR_SETS_INFO,
            .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
            .layout = pl,
            .firstSet = 0,
            .descriptorSetCount = 1,
            .pDescriptorSets = &sets[1],
         };
         radv_CmdBindDescriptorSets2(cmd, &bi);
         uint32_t n = 0, p[D3DDDI_MAX_WRITTEN_PRIMARIES] = {0};
         submit_and_free_cmd(e, &e->pool_gfx, cmd, &n, p);
         check_primaries_empty("B6d-copy-clear CopyDescriptorSet clears overwritten slot", n, p);
      }

      radv_DestroyDescriptorUpdateTemplate(dev, templ, NULL);
      radv_DestroyDescriptorPool(dev, dpool, NULL);
      radv_DestroyPipelineLayout(dev, pl, NULL);
      vk_common_DestroyDescriptorSetLayout(dev, dsl, NULL);
   }

   /* (b) radv_CmdPushDescriptorSetWithTemplate2 */
   {
      const VkDescriptorSetLayoutBinding bindings[2] = {
         {0, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
         {1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
      };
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

      const VkDescriptorImageInfo imgs[2] = {dst_img_info, src_img_info};
      const VkDescriptorUpdateTemplateEntry entries[2] = {
         {0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 0, sizeof(VkDescriptorImageInfo)},
         {1, 0, 1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, sizeof(VkDescriptorImageInfo), sizeof(VkDescriptorImageInfo)},
      };
      const VkDescriptorUpdateTemplateCreateInfo tci = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_UPDATE_TEMPLATE_CREATE_INFO,
         .descriptorUpdateEntryCount = 2,
         .pDescriptorUpdateEntries = entries,
         .templateType = VK_DESCRIPTOR_UPDATE_TEMPLATE_TYPE_PUSH_DESCRIPTORS,
         .pipelineBindPoint = VK_PIPELINE_BIND_POINT_COMPUTE,
         .pipelineLayout = pl,
         .set = 0,
      };
      VkDescriptorUpdateTemplate templ = VK_NULL_HANDLE;
      CHECK(radv_CreateDescriptorUpdateTemplate(dev, &tci, NULL, &templ) == VK_SUCCESS);

      VkCommandBuffer cmd = alloc_and_begin_cmd(e, &e->pool_gfx, VK_COMMAND_BUFFER_LEVEL_PRIMARY);
      const VkPushDescriptorSetWithTemplateInfo pi = {
         .sType = VK_STRUCTURE_TYPE_PUSH_DESCRIPTOR_SET_WITH_TEMPLATE_INFO,
         .descriptorUpdateTemplate = templ,
         .layout = pl,
         .set = 0,
         .pData = imgs,
      };
      radv_CmdPushDescriptorSetWithTemplate2(cmd, &pi);
      uint32_t n = 0, p[D3DDDI_MAX_WRITTEN_PRIMARIES] = {0};
      submit_and_free_cmd(e, &e->pool_gfx, cmd, &n, p);
      check_primaries_dst_only("B6d-push-template CmdPushDescriptorSetWithTemplate2", n, p);

      radv_DestroyDescriptorUpdateTemplate(dev, templ, NULL);
      radv_DestroyPipelineLayout(dev, pl, NULL);
      vk_common_DestroyDescriptorSetLayout(dev, dsl, NULL);
   }

   /* (c) Mutable descriptor overwrite: STORAGE_IMAGE primary_dst -> SAMPLED_IMAGE primary_src. */
   {
      const VkDescriptorType mut_types[2] = {
         VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
         VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
      };
      const VkMutableDescriptorTypeListEXT mut_list = {
         .descriptorTypeCount = 2,
         .pDescriptorTypes = mut_types,
      };
      const VkMutableDescriptorTypeCreateInfoEXT mut_ci = {
         .sType = VK_STRUCTURE_TYPE_MUTABLE_DESCRIPTOR_TYPE_CREATE_INFO_EXT,
         .mutableDescriptorTypeListCount = 1,
         .pMutableDescriptorTypeLists = &mut_list,
      };
      const VkDescriptorSetLayoutBinding binding = {
         .binding = 0,
         .descriptorType = VK_DESCRIPTOR_TYPE_MUTABLE_EXT,
         .descriptorCount = 1,
         .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
      };
      const VkDescriptorSetLayoutCreateInfo dsl_ci = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
         .pNext = &mut_ci,
         .bindingCount = 1,
         .pBindings = &binding,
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

      const VkDescriptorPoolSize pool_size = {VK_DESCRIPTOR_TYPE_MUTABLE_EXT, 1};
      const VkDescriptorPoolCreateInfo pool_ci = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
         .pNext = &mut_ci,
         .maxSets = 1,
         .poolSizeCount = 1,
         .pPoolSizes = &pool_size,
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

      const VkWriteDescriptorSet w_storage = {
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstSet = dset,
         .dstBinding = 0,
         .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
         .pImageInfo = &dst_img_info,
      };
      radv_UpdateDescriptorSets(dev, 1, &w_storage, 0, NULL);

      const VkBindDescriptorSetsInfo bi = {
         .sType = VK_STRUCTURE_TYPE_BIND_DESCRIPTOR_SETS_INFO,
         .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
         .layout = pl,
         .firstSet = 0,
         .descriptorSetCount = 1,
         .pDescriptorSets = &dset,
      };
      {
         VkCommandBuffer cmd = alloc_and_begin_cmd(e, &e->pool_gfx, VK_COMMAND_BUFFER_LEVEL_PRIMARY);
         radv_CmdBindDescriptorSets2(cmd, &bi);
         uint32_t n = 0, p[D3DDDI_MAX_WRITTEN_PRIMARIES] = {0};
         submit_and_free_cmd(e, &e->pool_gfx, cmd, &n, p);
         check_primaries_dst_only("B6d-mutable STORAGE_IMAGE primary_dst", n, p);
      }

      const VkWriteDescriptorSet w_sampled = {
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstSet = dset,
         .dstBinding = 0,
         .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
         .pImageInfo = &src_img_info,
      };
      radv_UpdateDescriptorSets(dev, 1, &w_sampled, 0, NULL);
      {
         VkCommandBuffer cmd = alloc_and_begin_cmd(e, &e->pool_gfx, VK_COMMAND_BUFFER_LEVEL_PRIMARY);
         radv_CmdBindDescriptorSets2(cmd, &bi);
         uint32_t n = 0, p[D3DDDI_MAX_WRITTEN_PRIMARIES] = {0};
         submit_and_free_cmd(e, &e->pool_gfx, cmd, &n, p);
         check_primaries_empty("B6d-mutable overwritten with SAMPLED_IMAGE clears primary_dst", n, p);
      }

      radv_DestroyDescriptorPool(dev, dpool, NULL);
      radv_DestroyPipelineLayout(dev, pl, NULL);
      vk_common_DestroyDescriptorSetLayout(dev, dsl, NULL);
   }
}

static void
test_B6e_destroyed_and_recycled_primary_no_uaf(struct test_env *e)
{
   VkDevice dev = radv_device_to_handle(e->device);
   const uint32_t tmp_handle = 0xA003u;
   const uint64_t bo_size = 4ull * 1024ull * 1024ull;

   struct radeon_winsys_bo *tmp_bo_1 = NULL;
   CHECK(e->ws->base.buffer_from_hosted(&e->ws->base, e->ws->host.identity, tmp_handle, BC250_HOST_IMPORT_PRIMARY,
                                        0x620000000ull, bo_size, &tmp_bo_1) == VK_SUCCESS && tmp_bo_1);
   if (!tmp_bo_1)
      return;

   struct radv_device_memory tmp_mem_1 = {0};
   vk_object_base_init(&e->device->vk, &tmp_mem_1.vk.base, VK_OBJECT_TYPE_DEVICE_MEMORY);
   tmp_mem_1.bo = tmp_bo_1;
   tmp_mem_1.alloc_size = bo_size;

   const VkImageUsageFlags usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
   VkImage tmp_img_1 = make_bound_image(e, &tmp_mem_1, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_TILING_OPTIMAL,
                                        VK_SAMPLE_COUNT_1_BIT, usage, 64, 64);
   VkImageView tmp_iv_1 = make_iview(e, tmp_img_1, VK_FORMAT_R8G8B8A8_UNORM);

   const VkDescriptorSetLayoutBinding binding = {
      .binding = 0,
      .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
      .descriptorCount = 1,
      .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
   };
   const VkDescriptorSetLayoutCreateInfo dsl_ci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .bindingCount = 1,
      .pBindings = &binding,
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

   const VkDescriptorPoolSize pool_size = {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 2};
   const VkDescriptorPoolCreateInfo pool_ci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
      .maxSets = 2,
      .poolSizeCount = 1,
      .pPoolSizes = &pool_size,
   };
   VkDescriptorPool dpool = VK_NULL_HANDLE;
   CHECK(radv_CreateDescriptorPool(dev, &pool_ci, NULL, &dpool) == VK_SUCCESS);

   const VkDescriptorSetLayout layouts[2] = {dsl, dsl};
   const VkDescriptorSetAllocateInfo ds_ai = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
      .descriptorPool = dpool,
      .descriptorSetCount = 2,
      .pSetLayouts = layouts,
   };
   VkDescriptorSet sets[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
   CHECK(radv_AllocateDescriptorSets(dev, &ds_ai, sets) == VK_SUCCESS);

   const VkDescriptorImageInfo img_info_1 = {
      .imageView = tmp_iv_1,
      .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
   };
   const VkWriteDescriptorSet w1 = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstSet = sets[0],
      .dstBinding = 0,
      .descriptorCount = 1,
      .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
      .pImageInfo = &img_info_1,
   };
   radv_UpdateDescriptorSets(dev, 1, &w1, 0, NULL);

   /* Destroy the primary BO while sets[0] still references its unused slot (swapchain resize). */
   radv_DestroyImageView(dev, tmp_iv_1, NULL);
   radv_DestroyImage(dev, tmp_img_1, NULL);
   e->ws->base.buffer_destroy(&e->ws->base, tmp_bo_1);

   const VkBindDescriptorSetsInfo bind0 = {
      .sType = VK_STRUCTURE_TYPE_BIND_DESCRIPTOR_SETS_INFO,
      .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
      .layout = pl,
      .firstSet = 0,
      .descriptorSetCount = 1,
      .pDescriptorSets = &sets[0],
   };
   {
      VkCommandBuffer cmd = alloc_and_begin_cmd(e, &e->pool_gfx, VK_COMMAND_BUFFER_LEVEL_PRIMARY);
      radv_CmdBindDescriptorSets2(cmd, &bind0);
      uint32_t n = 0, p[D3DDDI_MAX_WRITTEN_PRIMARIES] = {0};
      submit_and_free_cmd(e, &e->pool_gfx, cmd, &n, p);
      CHECKF(n == 0 && !has_primary(n, p, tmp_handle),
             "B6e-dead stale destroyed primary slot must not UAF or emit handle (n=%u)", n);
   }

   /* Recycle the EXACT same handle 0xA003u as a brand new primary BO (new primary_id):
    * old sets[0] MUST still NOT emit 0xA003u (zero ABA), while sets[1] pointing at tmp_bo_2 DOES. */
   struct radeon_winsys_bo *tmp_bo_2 = NULL;
   CHECK(e->ws->base.buffer_from_hosted(&e->ws->base, e->ws->host.identity, tmp_handle, BC250_HOST_IMPORT_PRIMARY,
                                        0x621000000ull, bo_size, &tmp_bo_2) == VK_SUCCESS && tmp_bo_2);
   if (tmp_bo_2) {
      struct radv_device_memory tmp_mem_2 = {0};
      vk_object_base_init(&e->device->vk, &tmp_mem_2.vk.base, VK_OBJECT_TYPE_DEVICE_MEMORY);
      tmp_mem_2.bo = tmp_bo_2;
      tmp_mem_2.alloc_size = bo_size;
      VkImage tmp_img_2 = make_bound_image(e, &tmp_mem_2, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_TILING_OPTIMAL,
                                           VK_SAMPLE_COUNT_1_BIT, usage, 64, 64);
      VkImageView tmp_iv_2 = make_iview(e, tmp_img_2, VK_FORMAT_R8G8B8A8_UNORM);

      {
         VkCommandBuffer cmd = alloc_and_begin_cmd(e, &e->pool_gfx, VK_COMMAND_BUFFER_LEVEL_PRIMARY);
         radv_CmdBindDescriptorSets2(cmd, &bind0);
         uint32_t n = 0, p[D3DDDI_MAX_WRITTEN_PRIMARIES] = {0};
         submit_and_free_cmd(e, &e->pool_gfx, cmd, &n, p);
         CHECKF(n == 0 && !has_primary(n, p, tmp_handle),
                "B6e-aba stale primary_id must not match recycled handle 0x%x (n=%u)", tmp_handle, n);
      }

      const VkDescriptorImageInfo img_info_2 = {
         .imageView = tmp_iv_2,
         .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
      };
      const VkWriteDescriptorSet w2 = {
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstSet = sets[1],
         .dstBinding = 0,
         .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
         .pImageInfo = &img_info_2,
      };
      radv_UpdateDescriptorSets(dev, 1, &w2, 0, NULL);
      {
         VkBindDescriptorSetsInfo bind1 = bind0;
         bind1.pDescriptorSets = &sets[1];
         VkCommandBuffer cmd = alloc_and_begin_cmd(e, &e->pool_gfx, VK_COMMAND_BUFFER_LEVEL_PRIMARY);
         radv_CmdBindDescriptorSets2(cmd, &bind1);
         uint32_t n = 0, p[D3DDDI_MAX_WRITTEN_PRIMARIES] = {0};
         submit_and_free_cmd(e, &e->pool_gfx, cmd, &n, p);
         CHECKF(n == 1 && p[0] == tmp_handle,
                "B6e-live fresh primary_id emits recycled handle 0x%x (n=%u, p[0]=0x%x)", tmp_handle, n, p[0]);
      }

      radv_DestroyImageView(dev, tmp_iv_2, NULL);
      radv_DestroyImage(dev, tmp_img_2, NULL);
      e->ws->base.buffer_destroy(&e->ws->base, tmp_bo_2);
   }

   radv_DestroyDescriptorPool(dev, dpool, NULL);
   radv_DestroyPipelineLayout(dev, pl, NULL);
   vk_common_DestroyDescriptorSetLayout(dev, dsl, NULL);
}

static void
test_B6f_large_storage_primaries_snapshot(struct test_env *e)
{
   VkDevice dev = radv_device_to_handle(e->device);
   const uint32_t extra_handle = 0xA004u;
   const uint64_t bo_size = 4ull * 1024ull * 1024ull;

   struct radeon_winsys_bo *extra_bo = NULL;
   CHECK(e->ws->base.buffer_from_hosted(&e->ws->base, e->ws->host.identity, extra_handle, BC250_HOST_IMPORT_PRIMARY,
                                        0x622000000ull, bo_size, &extra_bo) == VK_SUCCESS && extra_bo);
   if (!extra_bo)
      return;

   struct radv_device_memory extra_mem = {0};
   vk_object_base_init(&e->device->vk, &extra_mem.vk.base, VK_OBJECT_TYPE_DEVICE_MEMORY);
   extra_mem.bo = extra_bo;
   extra_mem.alloc_size = bo_size;
   VkImage extra_img = make_bound_image(e, &extra_mem, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_TILING_OPTIMAL,
                                        VK_SAMPLE_COUNT_1_BIT, VK_IMAGE_USAGE_STORAGE_BIT, 64, 64);
   VkImageView extra_iv = make_iview(e, extra_img, VK_FORMAT_R8G8B8A8_UNORM);

   /* 18 STORAGE_IMAGE array elements (> 16 stack snapshot threshold):
    * slots 0..15 -> primary_src (0xA001), slot 16 -> primary_dst (0xA002), slot 17 -> extra (0xA004). */
   const VkDescriptorSetLayoutBinding binding = {
      .binding = 0,
      .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
      .descriptorCount = 18,
      .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
   };
   const VkDescriptorSetLayoutCreateInfo dsl_ci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .bindingCount = 1,
      .pBindings = &binding,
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

   const VkDescriptorPoolSize pool_size = {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 18};
   const VkDescriptorPoolCreateInfo pool_ci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
      .maxSets = 1,
      .poolSizeCount = 1,
      .pPoolSizes = &pool_size,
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

   VkDescriptorImageInfo infos[18];
   for (unsigned i = 0; i < 16; i++) {
      infos[i] = (VkDescriptorImageInfo){
         .imageView = e->iview_primary_src,
         .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
      };
   }
   infos[16] = (VkDescriptorImageInfo){
      .imageView = e->iview_primary_dst,
      .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
   };
   infos[17] = (VkDescriptorImageInfo){
      .imageView = extra_iv,
      .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
   };
   const VkWriteDescriptorSet w = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstSet = dset,
      .dstBinding = 0,
      .dstArrayElement = 0,
      .descriptorCount = 18,
      .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
      .pImageInfo = infos,
   };
   radv_UpdateDescriptorSets(dev, 1, &w, 0, NULL);
   CHECK(radv_descriptor_set_from_handle(dset)->num_storage_primaries == 18u);

   VkCommandBuffer cmd = alloc_and_begin_cmd(e, &e->pool_gfx, VK_COMMAND_BUFFER_LEVEL_PRIMARY);
   const VkBindDescriptorSetsInfo bi = {
      .sType = VK_STRUCTURE_TYPE_BIND_DESCRIPTOR_SETS_INFO,
      .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
      .layout = pl,
      .firstSet = 0,
      .descriptorSetCount = 1,
      .pDescriptorSets = &dset,
   };
   radv_CmdBindDescriptorSets2(cmd, &bi);

   uint32_t n = 0, p[D3DDDI_MAX_WRITTEN_PRIMARIES] = {0};
   submit_and_free_cmd(e, &e->pool_gfx, cmd, &n, p);
   CHECKF(n == 3 && has_primary(n, p, PRIMARY_SRC_HANDLE) && has_primary(n, p, PRIMARY_DST_HANDLE) &&
             has_primary(n, p, extra_handle),
          "B6f >16 STORAGE_IMAGE single-snapshot emits all entries including indices 16..17 (n=%u)", n);

   radv_DestroyDescriptorPool(dev, dpool, NULL);
   radv_DestroyPipelineLayout(dev, pl, NULL);
   vk_common_DestroyDescriptorSetLayout(dev, dsl, NULL);
   radv_DestroyImageView(dev, extra_iv, NULL);
   radv_DestroyImage(dev, extra_img, NULL);
   e->ws->base.buffer_destroy(&e->ws->base, extra_bo);
}

static void
test_B7_pipeline_barrier2(struct test_env *e)
{
   /* B7a: dstAccessMask SHADER_STORAGE_WRITE in GENERAL on primary_dst + SAMPLED_READ on primary_src -> [0xA002]. */
   {
      VkCommandBuffer cmd = alloc_and_begin_cmd(e, &e->pool_gfx, VK_COMMAND_BUFFER_LEVEL_PRIMARY);
      const VkImageMemoryBarrier2 barriers[2] = {
         {
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
            .srcStageMask = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
            .srcAccessMask = 0,
            .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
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
      check_primaries_dst_only("B7a PipelineBarrier2 dst=STORAGE_WRITE(primary_dst)+SAMPLED_READ(primary_src)", n, p);
   }

   /* B7b: Leading cross-submit read-only transition GENERAL (SHADER_WRITE) -> SHADER_READ_ONLY_OPTIMAL
    * in a fresh CB with NO prior draw/dispatch -> MUST NOT mark primary_src. */
   {
      VkCommandBuffer cmd = alloc_and_begin_cmd(e, &e->pool_gfx, VK_COMMAND_BUFFER_LEVEL_PRIMARY);
      const VkImageMemoryBarrier2 barrier = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
         .srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
         .dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
         .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
         .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
         .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .image = e->img_primary_src,
         .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
      };
      const VkDependencyInfo dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &barrier,
      };
      radv_CmdPipelineBarrier2(cmd, &dep);

      uint32_t n = 0, p[D3DDDI_MAX_WRITTEN_PRIMARIES] = {0};
      submit_and_free_cmd(e, &e->pool_gfx, cmd, &n, p);
      check_primaries_empty("B7b PipelineBarrier2 leading GENERAL(SHADER_WRITE)->SHADER_READ_ONLY_OPTIMAL", n, p);
   }

   /* B7c: Same GENERAL (SHADER_WRITE) -> SHADER_READ_ONLY_OPTIMAL AFTER a real application dispatch -> [0xA002]. */
   {
      static const uint32_t noop_cs_spv[] = {
         0x07230203u, 0x00010000u, 0x00000000u, 0x00000005u, 0x00000000u,
         (2u << 16) | 17u, 1u,
         (3u << 16) | 14u, 0u, 0u,
         (5u << 16) | 15u, 5u, 4u, 0x6e69616du, 0x00000000u,
         (6u << 16) | 16u, 4u, 17u, 1u, 1u, 1u,
         (2u << 16) | 19u, 1u,
         (3u << 16) | 33u, 2u, 1u,
         (5u << 16) | 54u, 1u, 4u, 0u, 2u,
         (2u << 16) | 248u, 3u,
         (1u << 16) | 253u,
         (1u << 16) | 56u,
      };
      VkDevice dev = radv_device_to_handle(e->device);
      const VkShaderModuleCreateInfo sm_ci = {
         .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
         .codeSize = sizeof(noop_cs_spv),
         .pCode = noop_cs_spv,
      };
      VkShaderModule sm = VK_NULL_HANDLE;
      CHECK(vk_common_CreateShaderModule(dev, &sm_ci, NULL, &sm) == VK_SUCCESS);

      const VkPipelineLayoutCreateInfo pl_ci = {.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
      VkPipelineLayout pl = VK_NULL_HANDLE;
      CHECK(radv_CreatePipelineLayout(dev, &pl_ci, NULL, &pl) == VK_SUCCESS);

      const VkComputePipelineCreateInfo cp_ci = {
         .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
         .stage =
            {
               .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
               .stage = VK_SHADER_STAGE_COMPUTE_BIT,
               .module = sm,
               .pName = "main",
            },
         .layout = pl,
      };
      VkPipeline pipe = VK_NULL_HANDLE;
      CHECK(radv_CreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cp_ci, NULL, &pipe) == VK_SUCCESS);

      VkCommandBuffer cmd = alloc_and_begin_cmd(e, &e->pool_gfx, VK_COMMAND_BUFFER_LEVEL_PRIMARY);
      radv_CmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
      radv_CmdDispatchBase(cmd, 0, 0, 0, 1, 1, 1);

      const VkImageMemoryBarrier2 barrier = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
         .srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
         .dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
         .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
         .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
         .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .image = e->img_primary_dst,
         .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
      };
      const VkDependencyInfo dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &barrier,
      };
      radv_CmdPipelineBarrier2(cmd, &dep);

      uint32_t n = 0, p[D3DDDI_MAX_WRITTEN_PRIMARIES] = {0};
      submit_and_free_cmd(e, &e->pool_gfx, cmd, &n, p);
      check_primaries_dst_only("B7c PipelineBarrier2 post-dispatch GENERAL(SHADER_WRITE)->SHADER_READ_ONLY", n, p);

      /* B7g: secondary dispatch -> radv_CmdExecuteCommands (calls radv_invalidate_state) ->
       * primary barrier GENERAL(SHADER_WRITE)->SHADER_READ_ONLY_OPTIMAL MUST preserve has_draw_or_dispatch. */
      {
         VkCommandBuffer sec = alloc_and_begin_cmd(e, &e->pool_gfx, VK_COMMAND_BUFFER_LEVEL_SECONDARY);
         radv_CmdBindPipeline(sec, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
         radv_CmdDispatchBase(sec, 0, 0, 0, 1, 1, 1);
         CHECK(radv_EndCommandBuffer(sec) == VK_SUCCESS);

         VkCommandBuffer pri = alloc_and_begin_cmd(e, &e->pool_gfx, VK_COMMAND_BUFFER_LEVEL_PRIMARY);
         radv_CmdExecuteCommands(pri, 1, &sec);
         radv_CmdPipelineBarrier2(pri, &dep);
         submit_and_free_cmd(e, &e->pool_gfx, pri, &n, p);
         check_primaries_dst_only("B7g secondary dispatch -> ExecuteCommands -> primary barrier GENERAL->RO", n, p);

         vk_common_FreeCommandBuffers(dev, vk_command_pool_to_handle(&e->pool_gfx), 1, &sec);
      }

      /* B7h..B7n: exact vkd3d-proton D3D12 resource state masks on GENERAL-layout swapchain primaries,
       * plus bindless Vulkan GENERAL -> PRESENT_SRC_KHR control.
       * PRESENT (COMMON): ALL_COMMANDS / MEMORY_READ | MEMORY_WRITE
       * COPY_SOURCE:      COPY / TRANSFER_READ
       * PIXEL_SHADER_RES: FRAGMENT_SHADER / SHADER_READ
       * UNORDERED_ACCESS: PRE_RASTERIZATION_SHADERS | FRAGMENT_SHADER | COMPUTE_SHADER / SHADER_READ | SHADER_WRITE */
      {
         const VkPipelineStageFlags2 vkd3d_uav_stages =
            VK_PIPELINE_STAGE_2_PRE_RASTERIZATION_SHADERS_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
         const VkImageMemoryBarrier2 present_to_copy_src = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
            .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
            .srcAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
            .dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
            .dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT,
            .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
            .newLayout = VK_IMAGE_LAYOUT_GENERAL,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = e->img_primary_src,
            .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
         };
         const VkImageMemoryBarrier2 copy_src_to_present = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
            .srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
            .srcAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT,
            .dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
            .dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
            .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
            .newLayout = VK_IMAGE_LAYOUT_GENERAL,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = e->img_primary_src,
            .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
         };
         const VkImageMemoryBarrier2 present_to_psr = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
            .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
            .srcAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
            .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
            .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
            .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
            .newLayout = VK_IMAGE_LAYOUT_GENERAL,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = e->img_primary_src,
            .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
         };
         const VkImageMemoryBarrier2 psr_to_present = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
            .srcStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
            .srcAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
            .dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
            .dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
            .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
            .newLayout = VK_IMAGE_LAYOUT_GENERAL,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = e->img_primary_src,
            .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
         };
         const VkImageMemoryBarrier2 uav_to_present = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
            .srcStageMask = vkd3d_uav_stages,
            .srcAccessMask = VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT,
            .dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
            .dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
            .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
            .newLayout = VK_IMAGE_LAYOUT_GENERAL,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = e->img_primary_dst,
            .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
         };
         const VkImageMemoryBarrier2 present_to_uav = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
            .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
            .srcAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
            .dstStageMask = vkd3d_uav_stages,
            .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT,
            .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
            .newLayout = VK_IMAGE_LAYOUT_GENERAL,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = e->img_primary_dst,
            .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
         };
         const VkImageMemoryBarrier2 bindless_general_to_present_src = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
            .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
            .srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT,
            .dstStageMask = VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT,
            .dstAccessMask = 0,
            .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
            .newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = e->img_primary_dst,
            .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
         };
         const VkDependencyInfo dep_p2c = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                                           .imageMemoryBarrierCount = 1,
                                           .pImageMemoryBarriers = &present_to_copy_src};
         const VkDependencyInfo dep_c2p = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                                           .imageMemoryBarrierCount = 1,
                                           .pImageMemoryBarriers = &copy_src_to_present};
         const VkDependencyInfo dep_p2s = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                                           .imageMemoryBarrierCount = 1,
                                           .pImageMemoryBarriers = &present_to_psr};
         const VkDependencyInfo dep_s2p = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                                           .imageMemoryBarrierCount = 1,
                                           .pImageMemoryBarriers = &psr_to_present};
         const VkDependencyInfo dep_u2p = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                                           .imageMemoryBarrierCount = 1,
                                           .pImageMemoryBarriers = &uav_to_present};
         const VkDependencyInfo dep_p2u = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                                           .imageMemoryBarrierCount = 1,
                                           .pImageMemoryBarriers = &present_to_uav};
         const VkDependencyInfo dep_g2p = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                                           .imageMemoryBarrierCount = 1,
                                           .pImageMemoryBarriers = &bindless_general_to_present_src};

         /* B7h: vkd3d PRESENT -> COPY_SOURCE -> PRESENT (no prior draw/dispatch) -> EMPTY. */
         {
            VkCommandBuffer c = alloc_and_begin_cmd(e, &e->pool_gfx, VK_COMMAND_BUFFER_LEVEL_PRIMARY);
            radv_CmdPipelineBarrier2(c, &dep_p2c);
            radv_CmdPipelineBarrier2(c, &dep_c2p);
            submit_and_free_cmd(e, &e->pool_gfx, c, &n, p);
            check_primaries_empty("B7h vkd3d PRESENT->COPY_SOURCE->PRESENT (no draw)", n, p);
         }

         /* B7i: vkd3d PRESENT -> COPY_SOURCE -> PRESENT (with earlier draw/dispatch) -> EMPTY.
          * Also test dispatch + PRESENT -> COPY_SOURCE alone to prove src_shader_write does not fire. */
         {
            VkCommandBuffer c = alloc_and_begin_cmd(e, &e->pool_gfx, VK_COMMAND_BUFFER_LEVEL_PRIMARY);
            radv_CmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
            radv_CmdDispatchBase(c, 0, 0, 0, 1, 1, 1);
            radv_CmdPipelineBarrier2(c, &dep_p2c);
            submit_and_free_cmd(e, &e->pool_gfx, c, &n, p);
            check_primaries_empty("B7i-src vkd3d dispatch + PRESENT->COPY_SOURCE alone", n, p);
         }
         {
            VkCommandBuffer c = alloc_and_begin_cmd(e, &e->pool_gfx, VK_COMMAND_BUFFER_LEVEL_PRIMARY);
            radv_CmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
            radv_CmdDispatchBase(c, 0, 0, 0, 1, 1, 1);
            radv_CmdPipelineBarrier2(c, &dep_p2c);
            radv_CmdPipelineBarrier2(c, &dep_c2p);
            submit_and_free_cmd(e, &e->pool_gfx, c, &n, p);
            check_primaries_empty("B7i vkd3d PRESENT->COPY_SOURCE->PRESENT (after draw/dispatch)", n, p);
         }

         /* B7j: vkd3d PRESENT -> PIXEL_SHADER_RESOURCE -> PRESENT (no prior draw/dispatch) -> EMPTY. */
         {
            VkCommandBuffer c = alloc_and_begin_cmd(e, &e->pool_gfx, VK_COMMAND_BUFFER_LEVEL_PRIMARY);
            radv_CmdPipelineBarrier2(c, &dep_p2s);
            radv_CmdPipelineBarrier2(c, &dep_s2p);
            submit_and_free_cmd(e, &e->pool_gfx, c, &n, p);
            check_primaries_empty("B7j vkd3d PRESENT->PIXEL_SHADER_RESOURCE->PRESENT (no draw)", n, p);
         }

         /* B7k: vkd3d PRESENT -> PIXEL_SHADER_RESOURCE -> PRESENT (with earlier draw/dispatch) -> EMPTY. */
         {
            VkCommandBuffer c = alloc_and_begin_cmd(e, &e->pool_gfx, VK_COMMAND_BUFFER_LEVEL_PRIMARY);
            radv_CmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
            radv_CmdDispatchBase(c, 0, 0, 0, 1, 1, 1);
            radv_CmdPipelineBarrier2(c, &dep_p2s);
            radv_CmdPipelineBarrier2(c, &dep_s2p);
            submit_and_free_cmd(e, &e->pool_gfx, c, &n, p);
            check_primaries_empty("B7k vkd3d PRESENT->PIXEL_SHADER_RESOURCE->PRESENT (after draw/dispatch)", n, p);
         }

         /* B7l (control): vkd3d dispatch + UNORDERED_ACCESS -> PRESENT -> MUST mark primary_dst. */
         {
            VkCommandBuffer c = alloc_and_begin_cmd(e, &e->pool_gfx, VK_COMMAND_BUFFER_LEVEL_PRIMARY);
            radv_CmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
            radv_CmdDispatchBase(c, 0, 0, 0, 1, 1, 1);
            radv_CmdPipelineBarrier2(c, &dep_u2p);
            submit_and_free_cmd(e, &e->pool_gfx, c, &n, p);
            check_primaries_dst_only("B7l control vkd3d dispatch + UNORDERED_ACCESS->PRESENT", n, p);
         }

         /* B7m (control): vkd3d PRESENT -> UNORDERED_ACCESS -> MUST mark primary_dst. */
         {
            VkCommandBuffer c = alloc_and_begin_cmd(e, &e->pool_gfx, VK_COMMAND_BUFFER_LEVEL_PRIMARY);
            radv_CmdPipelineBarrier2(c, &dep_p2u);
            submit_and_free_cmd(e, &e->pool_gfx, c, &n, p);
            check_primaries_dst_only("B7m control vkd3d PRESENT->UNORDERED_ACCESS", n, p);
         }

         /* B7n (control): native Vulkan bindless GENERAL(ALL_COMMANDS|MEMORY_WRITE) -> PRESENT_SRC_KHR -> MUST mark. */
         {
            VkCommandBuffer c = alloc_and_begin_cmd(e, &e->pool_gfx, VK_COMMAND_BUFFER_LEVEL_PRIMARY);
            radv_CmdPipelineBarrier2(c, &dep_g2p);
            submit_and_free_cmd(e, &e->pool_gfx, c, &n, p);
            check_primaries_dst_only("B7n control bindless GENERAL(ALL_COMMANDS|MEMORY_WRITE)->PRESENT_SRC_KHR", n, p);
         }
      }

      radv_DestroyPipeline(dev, pipe, NULL);
      radv_DestroyPipelineLayout(dev, pl, NULL);
      vk_common_DestroyShaderModule(dev, sm, NULL);
   }

   /* B7d: GENERAL (SHADER_WRITE) -> PRESENT_SRC_KHR -> [0xA002] even without prior dispatch in same CB. */
   {
      VkCommandBuffer cmd = alloc_and_begin_cmd(e, &e->pool_gfx, VK_COMMAND_BUFFER_LEVEL_PRIMARY);
      const VkImageMemoryBarrier2 barrier = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
         .srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT,
         .dstAccessMask = 0,
         .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
         .newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
         .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .image = e->img_primary_dst,
         .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
      };
      const VkDependencyInfo dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &barrier,
      };
      radv_CmdPipelineBarrier2(cmd, &dep);

      uint32_t n = 0, p[D3DDDI_MAX_WRITTEN_PRIMARIES] = {0};
      submit_and_free_cmd(e, &e->pool_gfx, cmd, &n, p);
      check_primaries_dst_only("B7d PipelineBarrier2 GENERAL(SHADER_WRITE)->PRESENT_SRC_KHR", n, p);
   }

   /* B7e: dstAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT + COMPUTE_SHADER_BIT in GENERAL -> [0xA002]. */
   {
      VkCommandBuffer cmd = alloc_and_begin_cmd(e, &e->pool_gfx, VK_COMMAND_BUFFER_LEVEL_PRIMARY);
      const VkImageMemoryBarrier2 barrier = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
         .srcAccessMask = 0,
         .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
         .dstAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT,
         .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
         .newLayout = VK_IMAGE_LAYOUT_GENERAL,
         .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .image = e->img_primary_dst,
         .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
      };
      const VkDependencyInfo dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &barrier,
      };
      radv_CmdPipelineBarrier2(cmd, &dep);

      uint32_t n = 0, p[D3DDDI_MAX_WRITTEN_PRIMARIES] = {0};
      submit_and_free_cmd(e, &e->pool_gfx, cmd, &n, p);
      check_primaries_dst_only("B7e PipelineBarrier2 dst=MEMORY_WRITE+COMPUTE_SHADER in GENERAL", n, p);
   }

   /* B7f: dstAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT + TRANSFER_BIT (non-shader stage) -> EMPTY. */
   {
      VkCommandBuffer cmd = alloc_and_begin_cmd(e, &e->pool_gfx, VK_COMMAND_BUFFER_LEVEL_PRIMARY);
      const VkImageMemoryBarrier2 barrier = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
         .srcAccessMask = 0,
         .dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT,
         .dstAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT,
         .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
         .newLayout = VK_IMAGE_LAYOUT_GENERAL,
         .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .image = e->img_primary_src,
         .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
      };
      const VkDependencyInfo dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &barrier,
      };
      radv_CmdPipelineBarrier2(cmd, &dep);

      uint32_t n = 0, p[D3DDDI_MAX_WRITTEN_PRIMARIES] = {0};
      submit_and_free_cmd(e, &e->pool_gfx, cmd, &n, p);
      check_primaries_empty("B7f PipelineBarrier2 dst=MEMORY_WRITE+TRANSFER_BIT (non-shader)", n, p);
   }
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

#ifdef AMDGPU_WDDM_LAB_FLAVOUR
static void
touch_primary_site_1(struct test_env *e, struct ac_cmdbuf *cs, struct radeon_winsys_bo *bo)
{
   radv_cs_add_buffer(&e->ws->base, cs, bo);
}

static void
touch_primary_site_2(struct test_env *e, struct ac_cmdbuf *cs, struct radeon_winsys_bo *bo)
{
   radv_cs_add_buffer(&e->ws->base, cs, bo);
}

static void
touch_primary_site_3_written(struct test_env *e, struct ac_cmdbuf *cs, struct radeon_winsys_bo *bo)
{
   radv_cs_add_buffer(&e->ws->base, cs, bo);
   radv_cs_mark_written_bo(&e->ws->base, cs, bo);
}

static void
touch_primary_site_4_secondary(struct test_env *e, struct ac_cmdbuf *cs, struct radeon_winsys_bo *bo)
{
   radv_cs_add_buffer(&e->ws->base, cs, bo);
}

static void
touch_primary_site_5_reset(struct test_env *e, struct ac_cmdbuf *cs, struct radeon_winsys_bo *bo)
{
   radv_cs_add_buffer(&e->ws->base, cs, bo);
}

static void
test_lab_omitted_primary_once_per_site(void)
{
   struct test_env e;
   CHECK(test_env_init(&e, false));
   if (!e.device)
      return;

   uint32_t n = 0, p[D3DDDI_MAX_WRITTEN_PRIMARIES] = {0};
   const uint32_t base_logged = e.ws->omitted_primaries.omitted_logged;

   /* 1. First touch at site 1 without write mark -> logs once (+1). */
   {
      VkCommandBuffer cmd = alloc_and_begin_cmd(&e, &e.pool_gfx, VK_COMMAND_BUFFER_LEVEL_PRIMARY);
      touch_primary_site_1(&e, radv_cmd_buffer_from_handle(cmd)->cs->b, e.bo_primary_src);
      submit_and_free_cmd(&e, &e.pool_gfx, cmd, &n, p);
      check_primaries_empty("Lab-1 site 1 omitted from WrittenPrimaries", n, p);
      CHECKF(e.ws->omitted_primaries.omitted_logged == base_logged + 1u,
             "Lab-1 expected omitted_logged=%u, got %u", base_logged + 1u, e.ws->omitted_primaries.omitted_logged);
   }

   /* 2. Second touch at the exact same site 1 -> deduplicated, still +1. */
   {
      VkCommandBuffer cmd = alloc_and_begin_cmd(&e, &e.pool_gfx, VK_COMMAND_BUFFER_LEVEL_PRIMARY);
      touch_primary_site_1(&e, radv_cmd_buffer_from_handle(cmd)->cs->b, e.bo_primary_src);
      submit_and_free_cmd(&e, &e.pool_gfx, cmd, &n, p);
      check_primaries_empty("Lab-2 site 1 repeat omitted from WrittenPrimaries", n, p);
      CHECKF(e.ws->omitted_primaries.omitted_logged == base_logged + 1u,
             "Lab-2 expected omitted_logged=%u (deduped), got %u", base_logged + 1u,
             e.ws->omitted_primaries.omitted_logged);
   }

   /* 3. Touch at a distinct site 2 -> logs again (+2). */
   {
      VkCommandBuffer cmd = alloc_and_begin_cmd(&e, &e.pool_gfx, VK_COMMAND_BUFFER_LEVEL_PRIMARY);
      touch_primary_site_2(&e, radv_cmd_buffer_from_handle(cmd)->cs->b, e.bo_primary_src);
      submit_and_free_cmd(&e, &e.pool_gfx, cmd, &n, p);
      check_primaries_empty("Lab-3 site 2 omitted from WrittenPrimaries", n, p);
      CHECKF(e.ws->omitted_primaries.omitted_logged == base_logged + 2u,
             "Lab-3 expected omitted_logged=%u, got %u", base_logged + 2u, e.ws->omitted_primaries.omitted_logged);
   }

   /* 4. Touch at site 3 WITH write mark -> zero log (stays +2), primary_dst in WrittenPrimaries. */
   {
      VkCommandBuffer cmd = alloc_and_begin_cmd(&e, &e.pool_gfx, VK_COMMAND_BUFFER_LEVEL_PRIMARY);
      touch_primary_site_3_written(&e, radv_cmd_buffer_from_handle(cmd)->cs->b, e.bo_primary_dst);
      submit_and_free_cmd(&e, &e.pool_gfx, cmd, &n, p);
      check_primaries_dst_only("Lab-4 site 3 written primary_dst", n, p);
      CHECKF(e.ws->omitted_primaries.omitted_logged == base_logged + 2u,
             "Lab-4 expected omitted_logged=%u (no log when written), got %u", base_logged + 2u,
             e.ws->omitted_primaries.omitted_logged);
   }

   /* 5. Secondary CB touch at site 4 propagates to primary -> logs once (+3), second submit stays +3. */
   {
      VkDevice dev = radv_device_to_handle(e.device);
      VkCommandBuffer sec = alloc_and_begin_cmd(&e, &e.pool_gfx, VK_COMMAND_BUFFER_LEVEL_SECONDARY);
      touch_primary_site_4_secondary(&e, radv_cmd_buffer_from_handle(sec)->cs->b, e.bo_primary_src);
      CHECK(radv_EndCommandBuffer(sec) == VK_SUCCESS);

      VkCommandBuffer pri1 = alloc_and_begin_cmd(&e, &e.pool_gfx, VK_COMMAND_BUFFER_LEVEL_PRIMARY);
      radv_CmdExecuteCommands(pri1, 1, &sec);
      submit_and_free_cmd(&e, &e.pool_gfx, pri1, &n, p);
      CHECKF(e.ws->omitted_primaries.omitted_logged == base_logged + 3u,
             "Lab-5a expected omitted_logged=%u, got %u", base_logged + 3u, e.ws->omitted_primaries.omitted_logged);

      VkCommandBuffer pri2 = alloc_and_begin_cmd(&e, &e.pool_gfx, VK_COMMAND_BUFFER_LEVEL_PRIMARY);
      radv_CmdExecuteCommands(pri2, 1, &sec);
      submit_and_free_cmd(&e, &e.pool_gfx, pri2, &n, p);
      CHECKF(e.ws->omitted_primaries.omitted_logged == base_logged + 3u,
             "Lab-5b expected omitted_logged=%u (deduped), got %u", base_logged + 3u,
             e.ws->omitted_primaries.omitted_logged);

      vk_common_FreeCommandBuffers(dev, vk_command_pool_to_handle(&e.pool_gfx), 1, &sec);
   }

   /* 6. cs_reset clears num_touched_primaries so a reset CS logs zero omitted sites. */
   {
      VkCommandBuffer cmd = alloc_and_begin_cmd(&e, &e.pool_gfx, VK_COMMAND_BUFFER_LEVEL_PRIMARY);
      struct ac_cmdbuf *cs = radv_cmd_buffer_from_handle(cmd)->cs->b;
      struct radv_wddm2_cs *wcs = (struct radv_wddm2_cs *)cs;
      touch_primary_site_5_reset(&e, cs, e.bo_primary_src);
      CHECK(wcs->num_touched_primaries == 1);
      e.ws->base.cs_reset(cs);
      CHECK(wcs->num_touched_primaries == 0);
      submit_and_free_cmd(&e, &e.pool_gfx, cmd, &n, p);
      CHECKF(e.ws->omitted_primaries.omitted_logged == base_logged + 3u,
             "Lab-6 expected omitted_logged=%u after cs_reset, got %u", base_logged + 3u,
             e.ws->omitted_primaries.omitted_logged);
   }

   test_env_finish(&e);
}
#endif

/* B9: Non-borrowed BO marked via buffer_mark_primary (WSI Stage 1B imported DXGI backbuffer):
 * - idempotent mark increments host_primary_count once and registers active primary,
 * - CopyImage from OPTIMAL normal image -> LINEAR marked primary on GENERAL queue emits the
 *   marked handle in D3DKMT_SUBMITCOMMAND::WrittenPrimaries[],
 * - buffer_destroy unregisters active primary and decrements host_primary_count back to baseline.
 */
static void
test_B9_buffer_mark_primary_lifecycle(struct test_env *e)
{
   VkDevice dev = radv_device_to_handle(e->device);
   const uint32_t base_count = p_atomic_read(&e->ws->host_primary_count);
   struct radeon_winsys_bo *bo = NULL;

   CHECK(e->ws->base.buffer_mark_primary != NULL);
   CHECK(e->ws->base.buffer_create(&e->ws->base, 256 * 1024, 65536, RADEON_DOMAIN_VRAM,
                                   RADEON_FLAG_NO_CPU_ACCESS, 0, 0, NULL, &bo) == VK_SUCCESS);
   CHECK(bo != NULL && bo->handle != 0 && !bo->is_primary);
   if (!bo)
      return;

   const uint32_t handle = bo->handle;
   CHECK(e->ws->base.buffer_mark_primary(&e->ws->base, bo) == VK_SUCCESS);
   CHECK(bo->is_primary && bo->primary_id != 0);
   CHECK(p_atomic_read(&e->ws->host_primary_count) == base_count + 1u);
   CHECK(radv_wddm2_primary_is_active(e->ws, handle, bo->primary_id));

   /* Idempotent repeat mark must not double-count. */
   const uint64_t saved_id = bo->primary_id;
   CHECK(e->ws->base.buffer_mark_primary(&e->ws->base, bo) == VK_SUCCESS);
   CHECK(bo->primary_id == saved_id);
   CHECK(p_atomic_read(&e->ws->host_primary_count) == base_count + 1u);

   struct radv_device_memory mem = {0};
   vk_object_base_init(&e->device->vk, &mem.vk.base, VK_OBJECT_TYPE_DEVICE_MEMORY);
   mem.bo = bo;
   mem.alloc_size = bo->size;

   const VkImageUsageFlags dst_usage =
      VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
   VkImage dst_img = make_bound_image(e, &mem, VK_FORMAT_B8G8R8A8_UNORM, VK_IMAGE_TILING_LINEAR,
                                      VK_SAMPLE_COUNT_1_BIT, dst_usage, 64, 64);
   CHECK(dst_img != VK_NULL_HANDLE);

   const VkImageCopy2 region = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_COPY_2,
      .srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
      .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
      .extent = {64, 64, 1},
   };
   const VkCopyImageInfo2 copy_info = {
      .sType = VK_STRUCTURE_TYPE_COPY_IMAGE_INFO_2,
      .srcImage = e->img_normal,
      .srcImageLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
      .dstImage = dst_img,
      .dstImageLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
      .regionCount = 1,
      .pRegions = &region,
   };

   VkCommandBuffer cmd = alloc_and_begin_cmd(e, &e->pool_gfx, VK_COMMAND_BUFFER_LEVEL_PRIMARY);
   radv_CmdCopyImage2(cmd, &copy_info);

   uint32_t n = 0, p[D3DDDI_MAX_WRITTEN_PRIMARIES] = {0};
   submit_and_free_cmd(e, &e->pool_gfx, cmd, &n, p);
   CHECKF(n == 1 && p[0] == handle,
          "B9 CopyImage to marked non-borrowed primary expected [%#x], got n=%u [0]=%#x",
          handle, n, p[0]);

   radv_DestroyImage(dev, dst_img, NULL);
   vk_object_base_finish(&mem.vk.base);
   e->ws->base.buffer_destroy(&e->ws->base, bo);
   CHECK(!radv_wddm2_primary_is_active(e->ws, handle, saved_id));
   CHECKF(p_atomic_read(&e->ws->host_primary_count) == base_count,
          "B9 host_primary_count expected %u after destroy, got %u",
          base_count, p_atomic_read(&e->ws->host_primary_count));
}

/* B10: multi-batch (BC250_SUBMIT_MULTI_IB) and split-gather (BC250_SUBMIT_SPLIT_GATHER) submissions
 * must carry WrittenPrimaries on BOTH part 0 (so host bridges and dxgkrnl serialize incoming present
 * waits before part 0 writes the backbuffer) AND the final part (so dxgkrnl records the final part as
 * the latest writer for outgoing presents), while intermediate parts pass NULL. */
static void
test_B10_split_primaries_part0_and_final(struct test_env *e)
{
   struct radv_wddm2_winsys *ws = e->ws;
   struct radeon_winsys_ctx *ctx = e->ctx;

   /* B10a: 3-batch BC250_SUBMIT_MULTI_IB (34 multi-chunk chains_out GFX CSs -> 16 + 16 + 2 [+ progress]). */
   {
      struct ac_cmdbuf *cs34[34];
      for (unsigned i = 0; i < 34; i++) {
         cs34[i] = ws->base.cs_create(&ws->base, AMD_IP_GFX, false);
         CHECK(cs34[i] != NULL);
         if (!cs34[i])
            return;
         cs34[i]->reserved_dw = cs34[i]->cdw + 8u;
         for (unsigned d = 0; d < 8; d++)
            cs34[i]->buf[cs34[i]->cdw++] = 0xffff1000u;
         ws->base.cs_grow(cs34[i], 8);
         cs34[i]->reserved_dw = cs34[i]->cdw + 8u;
         for (unsigned d = 0; d < 8; d++)
            cs34[i]->buf[cs34[i]->cdw++] = 0xffff1000u;
         radv_cs_add_buffer(&ws->base, cs34[i], e->bo_primary_src);
         CHECK(ws->base.cs_finalize(cs34[i]) == VK_SUCCESS);
      }

      struct radv_winsys_submit_info submit = {
         .ip_type = AMD_IP_GFX,
         .queue_index = 0,
         .cs_count = 34,
         .cs_array = cs34,
      };

      /* Negative control: read-only primary_src only -> 0 primaries on all 3 batches. */
      e->host.submit_log_count = 0;
      CHECK(ws->base.cs_submit(ctx, &submit, 0, NULL, 0, NULL) == VK_SUCCESS);
      CHECKF(e->host.submit_log_count == 3 &&
                e->host.submit_log_num_primaries[0] == 0 &&
                e->host.submit_log_num_primaries[1] == 0 &&
                e->host.submit_log_num_primaries[2] == 0,
             "B10a negative: expected 3 batches with 0/0/0 primaries, got count=%u (%u/%u/%u)",
             e->host.submit_log_count, e->host.submit_log_num_primaries[0],
             e->host.submit_log_num_primaries[1], e->host.submit_log_num_primaries[2]);

      /* Positive: mark primary_dst written on the last CS -> batch 0 and batch 2 name it, middle batch 1 passes NULL. */
      ws->base.cs_mark_written_primary(cs34[33], e->bo_primary_dst);
      e->host.submit_log_count = 0;
      CHECK(ws->base.cs_submit(ctx, &submit, 0, NULL, 0, NULL) == VK_SUCCESS);
      CHECKF(e->host.submit_log_count == 3 &&
                e->host.submit_log_num_primaries[0] == 1 && e->host.submit_log_primary0[0] == PRIMARY_DST_HANDLE &&
                e->host.submit_log_num_primaries[1] == 0 && e->host.submit_log_primary0[1] == 0u &&
                e->host.submit_log_num_primaries[2] == 1 && e->host.submit_log_primary0[2] == PRIMARY_DST_HANDLE,
             "B10a positive: expected 3 batches [0x%x]/[]/[0x%x], got count=%u (%u:0x%x / %u:0x%x / %u:0x%x)",
             PRIMARY_DST_HANDLE, PRIMARY_DST_HANDLE, e->host.submit_log_count,
             e->host.submit_log_num_primaries[0], e->host.submit_log_primary0[0],
             e->host.submit_log_num_primaries[1], e->host.submit_log_primary0[1],
             e->host.submit_log_num_primaries[2], e->host.submit_log_primary0[2]);

      for (unsigned i = 0; i < 34; i++)
         ws->base.cs_destroy(cs34[i]);
   }

   /* B10b: 3-part BC250_SUBMIT_SPLIT_GATHER (3 COMPUTE IBs of 0x80000 dwords each -> 3 gather parts). */
   {
      const bool saved_multi_ib = ws->bc250_multi_ib_submit;
      ws->bc250_multi_ib_submit = false;
      const unsigned half = 0x80000u;
      struct radeon_winsys_bo *ib_bo[3] = {NULL, NULL, NULL};
      struct radv_wddm2_cs fake_cs[3];
      struct radv_winsys_ib fake_ib[3];
      struct ac_cmdbuf *arr[3];
      memset(fake_cs, 0, sizeof(fake_cs));
      memset(fake_ib, 0, sizeof(fake_ib));

      for (unsigned i = 0; i < 3; i++) {
         VkResult r = ws->base.buffer_create(&ws->base, (uint64_t)half * 4ull, 4096, RADEON_DOMAIN_GTT,
                                             RADEON_FLAG_CPU_ACCESS | RADEON_FLAG_NO_INTERPROCESS_SHARING,
                                             RADV_BO_PRIORITY_CS, 0, NULL, &ib_bo[i]);
         CHECK(r == VK_SUCCESS && ib_bo[i] != NULL);
         if (!ib_bo[i]) {
            ws->bc250_multi_ib_submit = saved_multi_ib;
            return;
         }
         uint32_t *map = ws->base.buffer_map(&ws->base, ib_bo[i], false, NULL);
         CHECK(map != NULL);
         if (map) {
            for (unsigned d = 0; d < half; d++)
               map[d] = 0xffff1000u;
         }
         fake_ib[i].bo = ib_bo[i];
         fake_ib[i].va = ib_bo[i]->va;
         fake_ib[i].cdw = half;
         fake_cs[i].base.ib_buffers = &fake_ib[i];
         fake_cs[i].base.num_ib_buffers = 1;
         fake_cs[i].base.hw_ip = AMD_IP_COMPUTE;
         fake_cs[i].base.status = VK_SUCCESS;
         arr[i] = &fake_cs[i].base.base;
      }

      struct radv_winsys_submit_info submit = {
         .ip_type = AMD_IP_COMPUTE,
         .queue_index = 0,
         .cs_count = 3,
         .cs_array = arr,
      };

      /* Negative control: no marked written primary -> 0 primaries on all 3 split parts. */
      e->host.submit_log_count = 0;
      memset(e->host.submit_log_num_primaries, 0, sizeof(e->host.submit_log_num_primaries));
      memset(e->host.submit_log_primary0, 0, sizeof(e->host.submit_log_primary0));
      CHECK(ws->base.cs_submit(ctx, &submit, 0, NULL, 0, NULL) == VK_SUCCESS);
      CHECKF(e->host.submit_log_count == 3 &&
                e->host.submit_log_num_primaries[0] == 0 &&
                e->host.submit_log_num_primaries[1] == 0 &&
                e->host.submit_log_num_primaries[2] == 0,
             "B10b negative: expected 3 split parts with 0/0/0 primaries, got count=%u (%u/%u/%u)",
             e->host.submit_log_count, e->host.submit_log_num_primaries[0],
             e->host.submit_log_num_primaries[1], e->host.submit_log_num_primaries[2]);

      /* Positive: mark primary_dst written on part 0's CS -> part 0 and part 2 name it, middle part 1 passes NULL. */
      ws->base.cs_mark_written_primary(arr[0], e->bo_primary_dst);
      e->host.submit_log_count = 0;
      memset(e->host.submit_log_num_primaries, 0, sizeof(e->host.submit_log_num_primaries));
      memset(e->host.submit_log_primary0, 0, sizeof(e->host.submit_log_primary0));
      CHECK(ws->base.cs_submit(ctx, &submit, 0, NULL, 0, NULL) == VK_SUCCESS);
      CHECKF(e->host.submit_log_count == 3 &&
                e->host.submit_log_num_primaries[0] == 1 && e->host.submit_log_primary0[0] == PRIMARY_DST_HANDLE &&
                e->host.submit_log_num_primaries[1] == 0 && e->host.submit_log_primary0[1] == 0u &&
                e->host.submit_log_num_primaries[2] == 1 && e->host.submit_log_primary0[2] == PRIMARY_DST_HANDLE,
             "B10b positive: expected 3 split parts [0x%x]/[]/[0x%x], got count=%u (%u:0x%x / %u:0x%x / %u:0x%x)",
             PRIMARY_DST_HANDLE, PRIMARY_DST_HANDLE, e->host.submit_log_count,
             e->host.submit_log_num_primaries[0], e->host.submit_log_primary0[0],
             e->host.submit_log_num_primaries[1], e->host.submit_log_primary0[1],
             e->host.submit_log_num_primaries[2], e->host.submit_log_primary0[2]);

      for (unsigned i = 0; i < 3; i++)
         ws->base.buffer_destroy(&ws->base, ib_bo[i]);
      ws->bc250_multi_ib_submit = saved_multi_ib;
   }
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
   test_B4b_depth_stencil_attachment_ro_vs_rw(&e);
   test_B5_blit_and_resolve_image(&e);
   test_B6_descriptors_storage_vs_sampled(&e);
   test_B6c_dynamic_buffer_preserves_storage_primary(&e);
   test_B6d_templates_copy_and_mutable(&e);
   test_B6e_destroyed_and_recycled_primary_no_uaf(&e);
   test_B6f_large_storage_primaries_snapshot(&e);
   test_B7_pipeline_barrier2(&e);
   test_B9_buffer_mark_primary_lifecycle(&e);
   test_B10_split_primaries_part0_and_final(&e);

   test_env_finish(&e);

   test_A5_witness_mode_parity();
   run_B8_propagation(false);
   run_B8_propagation(true);
#ifdef AMDGPU_WDDM_LAB_FLAVOUR
   test_lab_omitted_primary_once_per_site();
#endif

   if (failures) {
      fprintf(stderr, "radv_wddm2_written_primaries_test: %u/%u checks failed\n", failures, checks);
      return 1;
   }
   printf("radv_wddm2_written_primaries_test: %u checks passed\n", checks);
   return 0;
}
