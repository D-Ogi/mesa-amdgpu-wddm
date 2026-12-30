/*
 * Copyright © 2016 Red Hat.
 * Copyright © 2016 Bas Nieuwenhuizen
 *
 * based in part on anv driver which is:
 * Copyright © 2015 Intel Corporation
 *
 * SPDX-License-Identifier: MIT
 */
/* Changes for Nagi (amdgpu-wddm): Copyright (c) 2026 D-Ogi. PolyForm Noncommercial License 1.0.0, see NOTICE. */

#include "radv_queue.h"
#include "radv_bc250.h"
#include "radv_bc250_history.h"
#include "radv_bc250_pipeline_sync.h"
#include "util/os_time.h"
#include "util/u_atomic.h"
#if defined(_M_X64) || defined(_M_IX86) || defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#endif
#include "tools/radv_debug_hang.h"
#include "tools/radv_debug_nir.h"
#include "tools/radv_rmv.h"
#include "radv_buffer.h"
#include "radv_cp_reg_shadowing.h"
#include "radv_cs.h"
#include "radv_device_memory.h"
#include "radv_entrypoints.h"
#include "radv_image.h"
#include "vk_common_entrypoints.h"
#include "vk_semaphore.h"
#include "vk_sync.h"

#include "ac_cmdbuf.h"
#include "ac_debug.h"
#include "ac_descriptors.h"

enum radeon_ctx_priority
radv_get_queue_global_priority(const VkDeviceQueueGlobalPriorityCreateInfo *pObj)
{
   /* Default to MEDIUM when a specific global priority isn't requested */
   if (!pObj)
      return RADEON_CTX_PRIORITY_MEDIUM;

   return vk_to_radeon_priority(pObj->globalPriority);
}

/* RADV_BC250_COMPUTE_QUEUE_PRIORITY=low|medium|high|realtime (GFX1013 only, default off): the kernel
 * context priority of the compute-family queues whose creator did not chain a global priority (vkd3d-proton
 * never does). HIGH / REALTIME select the kernel's high-priority compute ring (HQD pipe/queue priority) and
 * need CAP_SYS_NICE or DRM master: when the kernel refuses, device creation falls back to MEDIUM (printed).
 * LOW only changes the drm scheduler's software priority. Graphics and the other families are unchanged. */
enum radeon_ctx_priority
radv_bc250_compute_priority_option(const struct radv_physical_device *pdev)
{
   const char *v = BC250_OS_OPTION(RADV_BC250_COMPUTE_QUEUE_PRIORITY);
   if (!v || !v[0] || !radv_bc250_family(pdev->info.family) || !radv_compute_queue_enabled(pdev))
      return RADEON_CTX_PRIORITY_INVALID;
   if (!strcmp(v, "low"))
      return RADEON_CTX_PRIORITY_LOW;
   if (!strcmp(v, "medium"))
      return RADEON_CTX_PRIORITY_MEDIUM;
   if (!strcmp(v, "high"))
      return RADEON_CTX_PRIORITY_HIGH;
   if (!strcmp(v, "realtime"))
      return RADEON_CTX_PRIORITY_REALTIME;
#ifdef AMDGPU_WDDM_LAB_FLAVOUR
   fprintf(stderr, "radv/bc250: RADV_BC250_COMPUTE_QUEUE_PRIORITY=%s ignored (low|medium|high|realtime)\n", v);
#endif
   return RADEON_CTX_PRIORITY_INVALID;
}

enum radeon_ctx_priority
radv_bc250_queue_priority(const struct radv_device *device, uint32_t queue_family_index,
                          const VkDeviceQueueGlobalPriorityCreateInfo *global_priority)
{
   const struct radv_physical_device *pdev = radv_device_physical(device);
   if (!global_priority && device->bc250_compute_priority != RADEON_CTX_PRIORITY_INVALID &&
       vk_queue_to_radv(pdev, queue_family_index) == RADV_QUEUE_COMPUTE)
      return device->bc250_compute_priority;
   return radv_get_queue_global_priority(global_priority);
}

static VkResult
radv_sparse_buffer_bind_memory(struct radv_queue *queue, const VkSparseBufferMemoryBindInfo *bind)
{
   VK_FROM_HANDLE(radv_buffer, buffer, bind->buffer);
   VkResult result = VK_SUCCESS;

   struct radv_device_memory *mem = NULL;
   VkDeviceSize resourceOffset = 0;
   VkDeviceSize size = 0;
   VkDeviceSize memoryOffset = 0;
   for (uint32_t i = 0; i < bind->bindCount; ++i) {
      struct radv_device_memory *cur_mem = NULL;

      if (bind->pBinds[i].memory != VK_NULL_HANDLE)
         cur_mem = radv_device_memory_from_handle(bind->pBinds[i].memory);
      if (i && mem == cur_mem) {
         if (mem) {
            if (bind->pBinds[i].resourceOffset == resourceOffset + size &&
                bind->pBinds[i].memoryOffset == memoryOffset + size) {
               size += bind->pBinds[i].size;
               continue;
            }
         } else {
            if (bind->pBinds[i].resourceOffset == resourceOffset + size) {
               size += bind->pBinds[i].size;
               continue;
            }
         }
      }
      if (size) {
         result = radv_bo_virtual_bind(queue, &buffer->vk.base, buffer->bo, resourceOffset, size, mem ? mem->bo : NULL,
                                       memoryOffset);
         if (result != VK_SUCCESS)
            return result;
      }
      mem = cur_mem;
      resourceOffset = bind->pBinds[i].resourceOffset;
      size = bind->pBinds[i].size;
      memoryOffset = bind->pBinds[i].memoryOffset;
   }
   if (size) {
      result = radv_bo_virtual_bind(queue, &buffer->vk.base, buffer->bo, resourceOffset, size, mem ? mem->bo : NULL,
                                    memoryOffset);
   }

   return result;
}

static VkResult
radv_sparse_image_opaque_bind_memory(struct radv_queue *queue, const VkSparseImageOpaqueMemoryBindInfo *bind)
{
   VK_FROM_HANDLE(radv_image, image, bind->image);
   VkResult result;

   for (uint32_t i = 0; i < bind->bindCount; ++i) {
      struct radv_device_memory *mem = NULL;

      if (bind->pBinds[i].memory != VK_NULL_HANDLE)
         mem = radv_device_memory_from_handle(bind->pBinds[i].memory);

      result = radv_bo_virtual_bind(queue, &image->vk.base, image->bindings[0].bo, bind->pBinds[i].resourceOffset,
                                    bind->pBinds[i].size, mem ? mem->bo : NULL, bind->pBinds[i].memoryOffset);
      if (result != VK_SUCCESS)
         return result;
   }

   return VK_SUCCESS;
}

static VkResult
radv_sparse_image_bind_memory(struct radv_queue *queue, const VkSparseImageMemoryBindInfo *bind)
{
   VK_FROM_HANDLE(radv_image, image, bind->image);
   const struct radv_physical_device *pdev = radv_device_physical(radv_queue_device(queue));
   const struct radeon_surf *surface = &image->planes[0].surface;
   uint32_t bs = vk_format_get_blocksize(image->vk.format);
   VkResult result;

   for (uint32_t i = 0; i < bind->bindCount; ++i) {
      struct radv_device_memory *mem = NULL;
      uint64_t offset, depth_pitch;
      uint32_t pitch;
      uint64_t mem_offset = bind->pBinds[i].memoryOffset;
      const uint32_t layer = bind->pBinds[i].subresource.arrayLayer;
      const uint32_t level = bind->pBinds[i].subresource.mipLevel;

      VkExtent3D bind_extent = bind->pBinds[i].extent;
      bind_extent.width = DIV_ROUND_UP(bind_extent.width, vk_format_get_blockwidth(image->vk.format));
      bind_extent.height = DIV_ROUND_UP(bind_extent.height, vk_format_get_blockheight(image->vk.format));

      VkOffset3D bind_offset = bind->pBinds[i].offset;
      bind_offset.x /= vk_format_get_blockwidth(image->vk.format);
      bind_offset.y /= vk_format_get_blockheight(image->vk.format);

      if (bind->pBinds[i].memory != VK_NULL_HANDLE)
         mem = radv_device_memory_from_handle(bind->pBinds[i].memory);

      if (pdev->info.gfx_level >= GFX9) {
         offset = surface->u.gfx9.surf_slice_size * layer + surface->u.gfx9.prt_level_offset[level];
         pitch = surface->u.gfx9.prt_level_pitch[level];
         depth_pitch = surface->u.gfx9.surf_slice_size;
      } else {
         depth_pitch = surface->u.legacy.level[level].slice_size_dw * 4;
         offset = (uint64_t)surface->u.legacy.level[level].offset_256B * 256 + depth_pitch * layer;
         pitch = surface->u.legacy.level[level].nblk_x;
      }

      offset +=
         bind_offset.z * depth_pitch + ((uint64_t)bind_offset.y * pitch * surface->prt_tile_depth +
                                        (uint64_t)bind_offset.x * surface->prt_tile_height * surface->prt_tile_depth) *
                                          bs;

      uint32_t aligned_extent_width = align(bind_extent.width, surface->prt_tile_width);
      uint32_t aligned_extent_height = align(bind_extent.height, surface->prt_tile_height);
      uint32_t aligned_extent_depth = align(bind_extent.depth, surface->prt_tile_depth);

      bool whole_subres = (bind_extent.height <= surface->prt_tile_height || aligned_extent_width == pitch) &&
                          (bind_extent.depth <= surface->prt_tile_depth ||
                           (uint64_t)aligned_extent_width * aligned_extent_height * bs == depth_pitch);

      if (whole_subres) {
         uint64_t size = (uint64_t)aligned_extent_width * aligned_extent_height * aligned_extent_depth * bs;
         result = radv_bo_virtual_bind(queue, &image->vk.base, image->bindings[0].bo, offset, size,
                                       mem ? mem->bo : NULL, mem_offset);
         if (result != VK_SUCCESS)
            return result;
      } else {
         uint32_t img_y_increment = pitch * bs * surface->prt_tile_depth;
         uint32_t mem_y_increment = aligned_extent_width * bs * surface->prt_tile_depth;
         uint64_t mem_z_increment = (uint64_t)aligned_extent_width * aligned_extent_height * bs;
         uint64_t size = mem_y_increment * surface->prt_tile_height;
         for (unsigned z = 0; z < bind_extent.depth;
              z += surface->prt_tile_depth, offset += depth_pitch * surface->prt_tile_depth) {
            for (unsigned y = 0; y < bind_extent.height; y += surface->prt_tile_height) {
               uint64_t bo_offset = offset + (uint64_t)img_y_increment * y;

               result = radv_bo_virtual_bind(queue, &image->vk.base, image->bindings[0].bo, bo_offset, size,
                                             mem ? mem->bo : NULL,
                                             mem_offset + (uint64_t)mem_y_increment * y + mem_z_increment * z);
               if (result != VK_SUCCESS)
                  return result;
            }
         }
      }
   }

   return VK_SUCCESS;
}

static bool
radv_queue_has_sparse_binds(const struct vk_queue_submit *submission)
{
   return submission->buffer_bind_count || submission->image_opaque_bind_count || submission->image_bind_count;
}

static VkResult
radv_queue_submit_bind_sparse_memory(struct radv_queue *queue, struct vk_queue_submit *submission)
{
   struct radv_device *device = radv_queue_device(queue);
   struct radeon_winsys *ws = device->ws;
   VkResult result = VK_SUCCESS;
   const bool transaction = ws->buffer_virtual_bind_begin && radv_queue_has_sparse_binds(submission);
   if (transaction) {
      result = ws->buffer_virtual_bind_begin(ws, queue->hw_ctx, radv_queue_ring(queue));
      if (result != VK_SUCCESS)
         return result;
   }
   for (uint32_t i = 0; i < submission->buffer_bind_count; ++i) {
      result = radv_sparse_buffer_bind_memory(queue, submission->buffer_binds + i);
      if (result != VK_SUCCESS)
         goto finish;
   }

   for (uint32_t i = 0; i < submission->image_opaque_bind_count; ++i) {
      result = radv_sparse_image_opaque_bind_memory(queue, submission->image_opaque_binds + i);
      if (result != VK_SUCCESS)
         goto finish;
   }

   for (uint32_t i = 0; i < submission->image_bind_count; ++i) {
      result = radv_sparse_image_bind_memory(queue, submission->image_binds + i);
      if (result != VK_SUCCESS)
         goto finish;
   }

finish:
   if (transaction) {
      VkResult end_result = ws->buffer_virtual_bind_end(ws, queue->hw_ctx, radv_queue_ring(queue),
                                                       queue->vk.index_in_family, submission->wait_count,
                                                       submission->waits, result == VK_SUCCESS);
      if (result == VK_SUCCESS)
         result = end_result;
   }
   return result;
}

static void
radv_queue_note_markers_refused(const char *reason)
{
   static uint64_t count;
   const uint64_t n = p_atomic_inc_return(&count);
   if (n <= 16 || util_is_power_of_two_or_zero64(n))
      amdgpu_wddm_log("radv/bc250: submit markers refused (R2): reason=%s count=%" PRIu64 "\n", reason, n);
}

static VkResult
radv_queue_submit_empty(struct radv_queue *queue, struct vk_queue_submit *submission)
{
   struct radv_device *device = radv_queue_device(queue);
   struct radeon_winsys_ctx *ctx = queue->hw_ctx;
   if (submission->bc250_submit_markers)
      radv_queue_note_markers_refused("empty-submit");
   struct radv_winsys_submit_info submit = {
      .ip_type = radv_queue_ring(queue),
      .queue_index = queue->vk.index_in_family,
      .secure = submission->is_protected,
   };

   return device->ws->cs_submit(ctx, &submit, submission->wait_count, submission->waits, submission->signal_count,
                                submission->signals);
}

static uint32_t
radv_mesh_scratch_ring_size(const struct radv_physical_device *pdev)
{
   /* The lowering extracts a 12-bit ordered wave ID. The 2048-entry
    * bound is documented for GFX10.3; cover the full index on BC250. */
   const unsigned entries = pdev->info.gfx_level == GFX10 && pdev->bc250_native_mesh
                               ? 4096 : AC_MESH_SCRATCH_NUM_ENTRIES;
   return entries * AC_MESH_SCRATCH_ENTRY_BYTES;
}

static void
radv_set_ring_buffer(const struct radv_physical_device *pdev, struct radeon_winsys_bo *bo, uint32_t offset,
                     uint64_t ring_size, bool add_tid, bool swizzle_enable, bool oob_select_raw, uint32_t element_size,
                     uint32_t index_stride, uint32_t desc[4])
{
   const uint8_t oob_select = oob_select_raw ? V_008F0C_OOB_SELECT_RAW : V_008F0C_OOB_SELECT_DISABLED;
   const uint64_t va = radv_buffer_get_va(bo) + offset;
   const struct ac_buffer_state ac_state = {
      .va = va,
      .size = ring_size,
      .format = PIPE_FORMAT_R32_FLOAT,
      .swizzle =
         {
            PIPE_SWIZZLE_X,
            PIPE_SWIZZLE_Y,
            PIPE_SWIZZLE_Z,
            PIPE_SWIZZLE_W,
         },
      .swizzle_enable = swizzle_enable,
      .element_size = element_size,
      .index_stride = index_stride,
      .add_tid = add_tid,
      .gfx10_oob_select = oob_select,
      .has_desc_resource_level = pdev->info.compiler_info.has_desc_resource_level,
   };

   ac_build_buffer_descriptor(pdev->info.gfx_level, &ac_state, desc);
}

/* Largest power of two that fits in ac_task_info's uint16_t num_entries. */
#define RADV_TASK_MAX_NUM_ENTRIES (1u << 15)

static void
radv_get_task_ring_info(const struct radv_physical_device *pdev, uint32_t min_payload_entry_size,
                        struct ac_task_info *task_info)
{
   assert(min_payload_entry_size <= pdev->task_info.payload_entry_size);

   uint32_t min_stride = align(min_payload_entry_size, AMD_MEMCHANNEL_INTERLEAVE_BYTES);

   if (!((min_stride / AMD_MEMCHANNEL_INTERLEAVE_BYTES) & 1))
      min_stride += AMD_MEMCHANNEL_INTERLEAVE_BYTES;

   const uint32_t ring_bytes = pdev->task_info.bo_size_bytes - pdev->task_info.draw_ring_offset;
   uint32_t num_entries = MIN2(ring_bytes / (min_stride + AC_TASK_DRAW_ENTRY_BYTES), RADV_TASK_MAX_NUM_ENTRIES);

   if (!util_is_power_of_two_nonzero(num_entries))
      num_entries = util_next_power_of_two(num_entries) / 2;

   /* Use the largest odd number of interleave units per entry that fits in
    * the BO sized by ac_get_task_info() for this GPU. When a payload outgrows
    * that stride, the layout with fewer entries needs a larger BO.
    */
   uint32_t interleave_units = (ring_bytes / num_entries - AC_TASK_DRAW_ENTRY_BYTES) / AMD_MEMCHANNEL_INTERLEAVE_BYTES;

   if (!(interleave_units & 1))
      interleave_units--;

   ac_get_task_info_layout(num_entries, interleave_units * AMD_MEMCHANNEL_INTERLEAVE_BYTES, task_info);
   assert(task_info->bo_size_bytes <= pdev->task_info.bo_size_bytes);
}

static void
radv_fill_shader_rings(struct radv_device *device, uint32_t *desc, struct radeon_winsys_bo *scratch_bo,
                       uint32_t esgs_ring_size, struct radeon_winsys_bo *esgs_ring_bo, uint32_t gsvs_ring_size,
                       struct radeon_winsys_bo *gsvs_ring_bo, struct radeon_winsys_bo *tess_rings_bo,
                       struct radeon_winsys_bo *task_rings_bo, const struct ac_task_info *task_info,
                       struct radeon_winsys_bo *mesh_scratch_ring_bo, struct radeon_winsys_bo *ge_rings_bo)
{
   const struct radv_physical_device *pdev = radv_device_physical(device);

   if (scratch_bo) {
      uint64_t scratch_va = radv_buffer_get_va(scratch_bo);
      uint32_t rsrc1 = S_008F04_BASE_ADDRESS_HI(scratch_va >> 32);

      if (pdev->info.gfx_level >= GFX11)
         rsrc1 |= S_008F04_SWIZZLE_ENABLE_GFX11(1);
      else
         rsrc1 |= S_008F04_SWIZZLE_ENABLE_GFX6(1);

      desc[0] = scratch_va;
      desc[1] = rsrc1;
   }

   desc += 4;

   if (esgs_ring_bo) {
      /* stride 0, num records - size, add tid, swizzle, elsize4,
         index stride 64 */
      radv_set_ring_buffer(pdev, esgs_ring_bo, 0, esgs_ring_size, true, true, false, 1, 3, &desc[0]);

      /* GS entry for ES->GS ring */
      /* stride 0, num records - size, elsize0,
         index stride 0 */
      radv_set_ring_buffer(pdev, esgs_ring_bo, 0, esgs_ring_size, false, false, false, 0, 0, &desc[4]);
   }

   desc += 8;

   if (gsvs_ring_bo) {
      /* VS entry for GS->VS ring */
      /* stride 0, num records - size, elsize0,
         index stride 0 */
      radv_set_ring_buffer(pdev, gsvs_ring_bo, 0, gsvs_ring_size, false, false, false, 0, 0, &desc[0]);

      /* stride gsvs_itemsize, num records 64
         elsize 4, index stride 16 */
      /* shader will patch stride and desc[2] */
      radv_set_ring_buffer(pdev, gsvs_ring_bo, 0, 0, true, true, false, 1, 1, &desc[4]);
   }

   desc += 8;

   if (tess_rings_bo) {
      radv_set_ring_buffer(pdev, tess_rings_bo, pdev->info.tess_offchip_ring_size, pdev->info.tess_factor_ring_size,
                           false, false, true, 0, 0, &desc[0]);

      radv_set_ring_buffer(pdev, tess_rings_bo, 0, pdev->info.tess_offchip_ring_size, false, false, true, 0, 0,
                           &desc[4]);
   }

   desc += 8;

   if (task_rings_bo) {
      radv_set_ring_buffer(pdev, task_rings_bo, task_info->draw_ring_offset,
                           task_info->num_entries * AC_TASK_DRAW_ENTRY_BYTES, false, false, false, 0, 0, &desc[0]);

      radv_set_ring_buffer(pdev, task_rings_bo, task_info->payload_ring_offset,
                           task_info->num_entries * task_info->payload_entry_size, false, false, false, 0, 0, &desc[4]);
   }

   desc += 8;

   if (mesh_scratch_ring_bo) {
      radv_set_ring_buffer(pdev, mesh_scratch_ring_bo, 0, radv_mesh_scratch_ring_size(pdev),
                           false, false, false, 0, 0, &desc[0]);
   }

   desc += 4;

   if (ge_rings_bo) {
      assert(pdev->info.gfx_level >= GFX11);

      ac_build_attr_ring_descriptor(pdev->info.gfx_level, pdev->info.compiler_info.has_desc_resource_level,
                                    radv_buffer_get_va(ge_rings_bo), pdev->info.total_attribute_pos_prim_ring_size, 0,
                                    &desc[0]);
   }

   desc += 4;

   /* add sample positions after all rings */
   memcpy(desc, device->sample_locations_1x, 8);
   desc += 2;
   memcpy(desc, device->sample_locations_2x, 16);
   desc += 4;
   memcpy(desc, device->sample_locations_4x, 32);
   desc += 8;
   memcpy(desc, device->sample_locations_8x, 64);
   desc += 16;
   memcpy(desc, device->sample_locations_16x, 128);
}

static void
radv_emit_gs_ring_sizes(struct radv_device *device, struct radv_cmd_stream *cs, struct radeon_winsys_bo *esgs_ring_bo,
                        uint32_t esgs_ring_size, struct radeon_winsys_bo *gsvs_ring_bo, uint32_t gsvs_ring_size)
{
   const struct radv_physical_device *pdev = radv_device_physical(device);

   if (!esgs_ring_bo && !gsvs_ring_bo)
      return;

   if (esgs_ring_bo)
      radv_cs_add_buffer(device->ws, cs->b, esgs_ring_bo);

   if (gsvs_ring_bo)
      radv_cs_add_buffer(device->ws, cs->b, gsvs_ring_bo);

   radeon_begin(cs);

   if (pdev->info.gfx_level >= GFX7) {
      radeon_set_uconfig_reg_seq(R_030900_VGT_ESGS_RING_SIZE, 2);
      radeon_emit(esgs_ring_size >> 8);
      radeon_emit(gsvs_ring_size >> 8);
   } else {
      radeon_set_config_reg_seq(R_0088C8_VGT_ESGS_RING_SIZE, 2);
      radeon_emit(esgs_ring_size >> 8);
      radeon_emit(gsvs_ring_size >> 8);
   }

   radeon_end();
}

static void
radv_emit_tess_factor_ring(struct radv_device *device, struct radv_cmd_stream *cs,
                           struct radeon_winsys_bo *tess_rings_bo)
{
   const struct radv_physical_device *pdev = radv_device_physical(device);
   uint64_t va;

   if (!tess_rings_bo)
      return;

   va = radv_buffer_get_va(tess_rings_bo);

   radv_cs_add_buffer(device->ws, cs->b, tess_rings_bo);

   ac_emit_cp_tess_rings(cs->b, &pdev->info, va);
}

static VkResult
radv_initialise_task_control_buffer(struct radv_device *device, struct radeon_winsys_bo *task_rings_bo,
                                    const struct ac_task_info *task_info)
{
   uint32_t *ptr = (uint32_t *)radv_buffer_map(device->ws, task_rings_bo);

   if (!ptr)
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;

   const uint32_t num_entries = task_info->num_entries;
   const uint64_t task_va = radv_buffer_get_va(task_rings_bo);
   const uint64_t task_draw_ring_va = task_va + task_info->draw_ring_offset;

   assert((task_draw_ring_va & 0xFFFFFF00) == (task_draw_ring_va & 0xFFFFFFFF));

   /* 64-bit write_ptr */
   ptr[0] = num_entries;
   ptr[1] = 0;
   /* 64-bit read_ptr */
   ptr[2] = num_entries;
   ptr[3] = 0;
   /* 64-bit dealloc_ptr */
   ptr[4] = num_entries;
   ptr[5] = 0;
   /* num_entries */
   ptr[6] = num_entries;
   /* 64-bit draw ring address */
   ptr[7] = task_draw_ring_va;
   ptr[8] = task_draw_ring_va >> 32;

   device->ws->buffer_unmap(device->ws, task_rings_bo, false);
   return VK_SUCCESS;
}

static void
radv_emit_task_rings(struct radv_device *device, struct radv_cmd_stream *cs, struct radeon_winsys_bo *task_rings_bo,
                     bool compute)
{
   if (!task_rings_bo)
      return;

   const uint64_t task_ctrlbuf_va = radv_buffer_get_va(task_rings_bo);
   assert(util_is_aligned(task_ctrlbuf_va, 256));
   radv_cs_add_buffer(device->ws, cs->b, task_rings_bo);

   radeon_begin(cs);

   /* Tell the GPU where the task control buffer is.
    * CP reads the buffer and caches the data structure internally.
    */
   radeon_emit(PKT3(PKT3_DISPATCH_TASK_STATE_INIT, 1, 0) | PKT3_SHADER_TYPE_S(!!compute));
   /* bits [31:8]: control buffer address lo, bits[7:0]: reserved (set to zero) */
   radeon_emit(task_ctrlbuf_va & 0xFFFFFF00);
   /* bits [31:0]: control buffer address hi */
   radeon_emit(task_ctrlbuf_va >> 32);

   radeon_end();
}

static void
radv_emit_graphics_scratch(struct radv_device *device, struct radv_cmd_stream *cs, uint32_t size_per_wave,
                           uint32_t waves, struct radeon_winsys_bo *scratch_bo)
{
   const struct radv_physical_device *pdev = radv_device_physical(device);
   const struct radeon_info *gpu_info = &pdev->info;
   uint32_t tmpring_size;

   if (!scratch_bo)
      return;

   const uint64_t va = radv_buffer_get_va(scratch_bo);

   ac_get_scratch_tmpring_size(gpu_info, waves, size_per_wave, &tmpring_size);

   radv_cs_add_buffer(device->ws, cs->b, scratch_bo);

   ac_emit_cp_gfx_scratch(cs->b, pdev->info.gfx_level, va, tmpring_size);
}

static void
radv_emit_compute_scratch(struct radv_device *device, struct radv_cmd_stream *cs, uint32_t size_per_wave,
                          uint32_t waves, struct radeon_winsys_bo *compute_scratch_bo)
{
   const struct radv_physical_device *pdev = radv_device_physical(device);
   const struct radeon_info *gpu_info = &pdev->info;
   uint32_t tmpring_size;
   uint64_t scratch_va;

   /* Ensure there is always a mapped BO in s[0:1] for the SMEM OOB mitigation */
   if (!compute_scratch_bo && device->compiler_info.key.mitigate_smem_oob)
      compute_scratch_bo = device->zero_bo;

   if (!compute_scratch_bo)
      return;

   scratch_va = radv_buffer_get_va(compute_scratch_bo);

   ac_get_scratch_tmpring_size(gpu_info, waves, size_per_wave, &tmpring_size);

   radv_cs_add_buffer(device->ws, cs->b, compute_scratch_bo);

   radeon_begin(cs);

   if (gpu_info->gfx_level >= GFX11) {
      assert(!device->compiler_info.key.mitigate_smem_oob);

      radeon_set_sh_reg_seq(R_00B840_COMPUTE_DISPATCH_SCRATCH_BASE_LO, 2);
      radeon_emit(scratch_va >> 8);
      radeon_emit(scratch_va >> 40);
   } else {
      uint32_t rsrc1 = S_008F04_BASE_ADDRESS_HI(scratch_va >> 32) | S_008F04_SWIZZLE_ENABLE_GFX6(1);

      radeon_set_sh_reg_seq(R_00B900_COMPUTE_USER_DATA_0, 2);
      radeon_emit(scratch_va);
      radeon_emit(rsrc1);
   }

   if (gpu_info->gfx_level >= GFX13)
      radeon_set_sh_reg(R_00B858_COMPUTE_TMPRING_SIZE, tmpring_size);
   else
      radeon_set_sh_reg(R_00B860_COMPUTE_TMPRING_SIZE, tmpring_size);

   radeon_end();
}

static void
radv_emit_compute_shader_pointers(struct radv_device *device, struct radv_cmd_stream *cs,
                                  struct radeon_winsys_bo *descriptor_bo)
{
   const struct radv_physical_device *pdev = radv_device_physical(device);

   if (!descriptor_bo)
      return;

   uint64_t va = radv_buffer_get_va(descriptor_bo);
   radv_cs_add_buffer(device->ws, cs->b, descriptor_bo);

   /* Compute shader user data 0-1 have the scratch pointer (unlike GFX shaders),
    * so emit the descriptor pointer to user data 2-3 instead (task_ring_offsets arg).
    */
   radeon_begin(cs);
   if (pdev->info.gfx_level >= GFX11)
      radeon_emit_64bit_pointer(R_00B900_COMPUTE_USER_DATA_0, va);
   else
      radeon_emit_64bit_pointer(R_00B908_COMPUTE_USER_DATA_2, va);
   radeon_end();
}

static void
radv_emit_graphics_shader_pointers(struct radv_device *device, struct radv_cmd_stream *cs,
                                   struct radeon_winsys_bo *descriptor_bo)
{
   const struct radv_physical_device *pdev = radv_device_physical(device);
   uint64_t va;

   /* Ensure there is always a mapped BO in s[0:1] for the SMEM OOB mitigation */
   if (!descriptor_bo && device->compiler_info.key.mitigate_smem_oob)
      descriptor_bo = device->zero_bo;

   if (!descriptor_bo)
      return;

   va = radv_buffer_get_va(descriptor_bo);

   radv_cs_add_buffer(device->ws, cs->b, descriptor_bo);

   radeon_begin(cs);

   if (pdev->info.gfx_level >= GFX12) {
      uint32_t regs[] = {R_00B030_SPI_SHADER_USER_DATA_PS_0, R_00B410_SPI_SHADER_PGM_LO_HS,
                         R_00B210_SPI_SHADER_PGM_LO_GS};

      for (int i = 0; i < ARRAY_SIZE(regs); ++i) {
         radeon_emit_64bit_pointer(regs[i], va);
      }
   } else if (pdev->info.gfx_level >= GFX11) {
      uint32_t regs[] = {R_00B030_SPI_SHADER_USER_DATA_PS_0, R_00B420_SPI_SHADER_PGM_LO_HS,
                         R_00B220_SPI_SHADER_PGM_LO_GS};

      for (int i = 0; i < ARRAY_SIZE(regs); ++i) {
         radeon_emit_64bit_pointer(regs[i], va);
      }
   } else if (pdev->info.gfx_level >= GFX10) {
      uint32_t regs[] = {R_00B030_SPI_SHADER_USER_DATA_PS_0, R_00B130_SPI_SHADER_USER_DATA_VS_0,
                         R_00B208_SPI_SHADER_USER_DATA_ADDR_LO_GS, R_00B408_SPI_SHADER_USER_DATA_ADDR_LO_HS};

      for (int i = 0; i < ARRAY_SIZE(regs); ++i) {
         radeon_emit_64bit_pointer(regs[i], va);
      }
   } else if (pdev->info.gfx_level == GFX9) {
      uint32_t regs[] = {R_00B030_SPI_SHADER_USER_DATA_PS_0, R_00B130_SPI_SHADER_USER_DATA_VS_0,
                         R_00B208_SPI_SHADER_USER_DATA_ADDR_LO_GS, R_00B408_SPI_SHADER_USER_DATA_ADDR_LO_HS};

      for (int i = 0; i < ARRAY_SIZE(regs); ++i) {
         radeon_emit_64bit_pointer(regs[i], va);
      }
   } else {
      uint32_t regs[] = {R_00B030_SPI_SHADER_USER_DATA_PS_0, R_00B130_SPI_SHADER_USER_DATA_VS_0,
                         R_00B230_SPI_SHADER_USER_DATA_GS_0, R_00B330_SPI_SHADER_USER_DATA_ES_0,
                         R_00B430_SPI_SHADER_USER_DATA_HS_0, R_00B530_SPI_SHADER_USER_DATA_LS_0};

      for (int i = 0; i < ARRAY_SIZE(regs); ++i) {
         radeon_emit_64bit_pointer(regs[i], va);
      }
   }

   radeon_end();
}

static void
radv_emit_ge_rings(struct radv_device *device, struct radv_cmd_stream *cs, struct radeon_winsys_bo *ge_rings_bo)
{
   const struct radv_physical_device *pdev = radv_device_physical(device);
   uint64_t va;

   if (!ge_rings_bo)
      return;

   va = radv_buffer_get_va(ge_rings_bo);

   radv_cs_add_buffer(device->ws, cs->b, ge_rings_bo);

   /* We must wait for idle using an EOP event before changing the attribute ring registers. Use the
    * bottom-of-pipe EOP event, but increment the PWS counter instead of writing memory.
    */
   ac_emit_cp_release_mem_pws(cs->b, pdev->info.gfx_level, AMD_IP_GFX, V_028A90_BOTTOM_OF_PIPE_TS, 0);

   /* Wait for the PWS counter. */
   ac_emit_cp_acquire_mem_pws(cs->b, pdev->info.gfx_level, AMD_IP_GFX, V_028A90_BOTTOM_OF_PIPE_TS, V_581B_CP_ME, 0, 0);

   ac_emit_cp_gfx11_ge_rings(cs->b, &pdev->info, va, pdev->gfx12_hiz_wa == RADV_GFX12_HIZ_WA_PARTIAL);
}

static void
radv_emit_compute(struct radv_device *device, struct radv_cmd_stream *cs, bool is_compute_queue)
{
   const struct radv_physical_device *pdev = radv_device_physical(device);
   const uint64_t border_color_va = device->border_color_data.bo ? radv_buffer_get_va(device->border_color_data.bo) : 0;

   struct ac_pm4_state *pm4 = ac_pm4_create_sized(&pdev->info, false, 64, is_compute_queue);
   if (!pm4)
      return;

   const struct ac_preamble_state preamble_state = {
      .border_color_va = border_color_va,
      /* The BC-250 compute node: every compute queue preamble waits, also when this device keeps the
       * transparent black replacement, because its write of the address changes the palette of the job
       * before it (radv_custom_border_on_compute_queue). */
      .cs_idle_before_border_color = is_compute_queue && pdev->info.has_bc250_compute_node,
      .gfx11 =
         {
            .compute_dispatch_interleave = 64,
         },
   };

   ac_init_compute_preamble_state(&preamble_state, pm4);

   ac_pm4_set_reg(pm4, R_00B810_COMPUTE_START_X, 0);
   ac_pm4_set_reg(pm4, R_00B814_COMPUTE_START_Y, 0);
   ac_pm4_set_reg(pm4, R_00B818_COMPUTE_START_Z, 0);

   if (pdev->info.gfx_level == GFX8 && device->tma_bo) {
      uint64_t tba_va, tma_va;

      tba_va = radv_shader_get_va(device->trap_handler_shader);
      tma_va = radv_buffer_get_va(device->tma_bo);

      ac_pm4_set_reg(pm4, R_00B838_COMPUTE_TBA_LO, tba_va >> 8);
      ac_pm4_set_reg(pm4, R_00B83C_COMPUTE_TBA_HI, tba_va >> 40);
      ac_pm4_set_reg(pm4, R_00B840_COMPUTE_TMA_LO, tma_va >> 8);
      ac_pm4_set_reg(pm4, R_00B844_COMPUTE_TMA_HI, tma_va >> 40);
   }

   if (pdev->info.gfx_level >= GFX12) {
      unsigned reg =
         pdev->info.gfx_level >= GFX13 ? R_00B898_COMPUTE_DISPATCH_INTERLEAVE : R_00B8BC_COMPUTE_DISPATCH_INTERLEAVE;
      unsigned value = pdev->info.gfx_level >= GFX13
                          ? S_00B898_INTERLEAVE_1D(preamble_state.gfx11.compute_dispatch_interleave)
                          : S_00B8BC_INTERLEAVE_1D(preamble_state.gfx11.compute_dispatch_interleave);

      if (is_compute_queue)
         ac_pm4_set_reg(pm4, reg, value);
      else
         ac_pm4_set_reg_custom(pm4, reg - SI_SH_REG_OFFSET, value, PKT3_SET_SH_REG_INDEX, 2);
   }

   ac_pm4_finalize(pm4);
   ac_pm4_emit_commands(cs->b, pm4);
   ac_pm4_free_state(pm4);
}

/* 12.4 fixed-point */
static unsigned
radv_pack_float_12p4(float x)
{
   return x <= 0 ? 0 : x >= 4096 ? 0xffff : x * 16;
}

void
radv_emit_graphics(struct radv_device *device, struct radv_cmd_stream *cs)
{
   struct radv_physical_device *pdev = radv_device_physical(device);
   const uint64_t border_color_va = device->border_color_data.bo ? radv_buffer_get_va(device->border_color_data.bo) : 0;
   bool has_clear_state = pdev->info.has_clear_state;
   int i;

   struct ac_pm4_state *pm4 = ac_pm4_create_sized(&pdev->info, false, 512, false);
   if (!pm4)
      return;

   if (!device->uses_shadow_regs) {
      ac_pm4_cmd_add(pm4, PKT3(PKT3_CONTEXT_CONTROL, 1, 0));
      ac_pm4_cmd_add(pm4, S_281_UPDATE_LOAD_ENABLES(1));
      ac_pm4_cmd_add(pm4, S_282_UPDATE_SHADOW_ENABLES(1));

      if (has_clear_state) {
         ac_pm4_cmd_add(pm4, PKT3(PKT3_CLEAR_STATE, 0, 0));
         ac_pm4_cmd_add(pm4, 0);
      }
   }

   const struct ac_preamble_state preamble_state = {
      .border_color_va = border_color_va,
   };

   ac_init_graphics_preamble_state(&preamble_state, pm4);

   if (!has_clear_state) {
      for (i = 0; i < 16; i++) {
         ac_pm4_set_reg(pm4, R_0282D0_PA_SC_VPORT_ZMIN_0 + i * 8, 0);
         ac_pm4_set_reg(pm4, R_0282D4_PA_SC_VPORT_ZMAX_0 + i * 8, fui(1.0));
      }
   }

   if (!has_clear_state) {
      ac_pm4_set_reg(pm4, R_028230_PA_SC_EDGERULE, 0xAAAAAAAA);
   }

   if (pdev->info.gfx_level <= GFX8)
      ac_pm4_set_reg(pm4, R_00B324_SPI_SHADER_PGM_HI_ES, S_00B324_MEM_BASE(pdev->info.address32_hi >> 8));

   if (pdev->info.gfx_level < GFX11)
      ac_pm4_set_reg(pm4, R_00B124_SPI_SHADER_PGM_HI_VS, S_00B124_MEM_BASE(pdev->info.address32_hi >> 8));

   if (pdev->info.gfx_level >= GFX10) {
      /* Vulkan doesn't support user edge flags and it also doesn't
       * need to prevent drawing lines on internal edges of
       * decomposed primitives (such as quads) with polygon mode = lines.
       */
      unsigned vertex_reuse_depth = pdev->info.gfx_level >= GFX10_3 ? 30 : 0;
      ac_pm4_set_reg(pm4, R_028838_PA_CL_NGG_CNTL,
                     S_028838_INDEX_BUF_EDGE_FLAG_ENA(0) | S_028838_VERTEX_REUSE_DEPTH(vertex_reuse_depth));
   }

   unsigned tmp = (unsigned)(1.0 * 8.0);
   ac_pm4_set_reg(pm4, R_028A00_PA_SU_POINT_SIZE, S_028A00_HEIGHT(tmp) | S_028A00_WIDTH(tmp));
   ac_pm4_set_reg(pm4, R_028A04_PA_SU_POINT_MINMAX,
                  S_028A04_MIN_SIZE(radv_pack_float_12p4(0)) | S_028A04_MAX_SIZE(radv_pack_float_12p4(8191.875 / 2)));

   /* Enable the Polaris small primitive filter control.
    * XXX: There is possibly an issue when MSAA is off (see RadeonSI
    * has_msaa_sample_loc_bug). But this doesn't seem to regress anything,
    * and AMDVLK doesn't have a workaround as well.
    */
   if (pdev->info.family >= CHIP_POLARIS10) {
      unsigned small_prim_filter_cntl = S_028830_SMALL_PRIM_FILTER_ENABLE(1) |
                                        /* Workaround for a hw line bug. */
                                        S_028830_LINE_FILTER_DISABLE(pdev->info.family <= CHIP_POLARIS12) |
                                        S_028830_SC_1XMSAA_COMPATIBLE_DISABLE(pdev->info.gfx_level >= GFX10);

      ac_pm4_set_reg(pm4, R_028830_PA_SU_SMALL_PRIM_FILTER_CNTL, small_prim_filter_cntl);
   }

   if (pdev->info.gfx_level >= GFX12) {
      ac_pm4_set_reg(pm4, R_028644_SPI_INTERP_CONTROL_0,
                     S_0286D4_FLAT_SHADE_ENA(1) | S_0286D4_PNT_SPRITE_ENA(1) |
                        S_0286D4_PNT_SPRITE_OVRD_X(V_0286D4_SPI_PNT_SPRITE_SEL_S) |
                        S_0286D4_PNT_SPRITE_OVRD_Y(V_0286D4_SPI_PNT_SPRITE_SEL_T) |
                        S_0286D4_PNT_SPRITE_OVRD_Z(V_0286D4_SPI_PNT_SPRITE_SEL_0) |
                        S_0286D4_PNT_SPRITE_OVRD_W(V_0286D4_SPI_PNT_SPRITE_SEL_1) |
                        S_0286D4_PNT_SPRITE_TOP_1(0)); /* vulkan is top to bottom - 1.0 at bottom */
   } else {
      ac_pm4_set_reg(pm4, R_0286D4_SPI_INTERP_CONTROL_0,
                     S_0286D4_FLAT_SHADE_ENA(1) | S_0286D4_PNT_SPRITE_ENA(1) |
                        S_0286D4_PNT_SPRITE_OVRD_X(V_0286D4_SPI_PNT_SPRITE_SEL_S) |
                        S_0286D4_PNT_SPRITE_OVRD_Y(V_0286D4_SPI_PNT_SPRITE_SEL_T) |
                        S_0286D4_PNT_SPRITE_OVRD_Z(V_0286D4_SPI_PNT_SPRITE_SEL_0) |
                        S_0286D4_PNT_SPRITE_OVRD_W(V_0286D4_SPI_PNT_SPRITE_SEL_1) |
                        S_0286D4_PNT_SPRITE_TOP_1(0)); /* vulkan is top to bottom - 1.0 at bottom */
   }

   ac_pm4_set_reg(pm4, R_028BE4_PA_SU_VTX_CNTL,
                  S_028BE4_PIX_CENTER(1) | S_028BE4_ROUND_MODE(V_028BE4_X_ROUND_TO_EVEN) |
                     S_028BE4_QUANT_MODE(V_028BE4_X_16_8_FIXED_POINT_1_256TH));

   if (pdev->info.gfx_level >= GFX12) {
      ac_pm4_set_reg(pm4, R_028814_PA_CL_VTE_CNTL,
                     S_028818_VTX_W0_FMT(1) | S_028818_VPORT_X_SCALE_ENA(1) | S_028818_VPORT_X_OFFSET_ENA(1) |
                        S_028818_VPORT_Y_SCALE_ENA(1) | S_028818_VPORT_Y_OFFSET_ENA(1) | S_028818_VPORT_Z_SCALE_ENA(1) |
                        S_028818_VPORT_Z_OFFSET_ENA(1));
   } else {
      ac_pm4_set_reg(pm4, R_028818_PA_CL_VTE_CNTL,
                     S_028818_VTX_W0_FMT(1) | S_028818_VPORT_X_SCALE_ENA(1) | S_028818_VPORT_X_OFFSET_ENA(1) |
                        S_028818_VPORT_Y_SCALE_ENA(1) | S_028818_VPORT_Y_OFFSET_ENA(1) | S_028818_VPORT_Z_SCALE_ENA(1) |
                        S_028818_VPORT_Z_OFFSET_ENA(1));
   }

   if (pdev->info.gfx_level == GFX8 && device->tma_bo) {
      uint64_t tba_va, tma_va;

      tba_va = radv_shader_get_va(device->trap_handler_shader);
      tma_va = radv_buffer_get_va(device->tma_bo);

      uint32_t regs[] = {R_00B000_SPI_SHADER_TBA_LO_PS, R_00B100_SPI_SHADER_TBA_LO_VS, R_00B200_SPI_SHADER_TBA_LO_GS,
                         R_00B300_SPI_SHADER_TBA_LO_ES, R_00B400_SPI_SHADER_TBA_LO_HS, R_00B500_SPI_SHADER_TBA_LO_LS};

      for (i = 0; i < ARRAY_SIZE(regs); ++i) {
         ac_pm4_set_reg(pm4, regs[i] + 0, tba_va >> 8);
         ac_pm4_set_reg(pm4, regs[i] + 4, tba_va >> 40);
         ac_pm4_set_reg(pm4, regs[i] + 8, tma_va >> 8);
         ac_pm4_set_reg(pm4, regs[i] + 12, tma_va >> 40);
      }
   }

   ac_pm4_set_reg(pm4, R_028828_PA_SU_LINE_STIPPLE_SCALE, 0x3f800000);

   if (pdev->info.gfx_level >= GFX12) {
      ac_pm4_set_reg(pm4, R_028000_DB_RENDER_CONTROL, 0);
   }

   if (pdev->info.family >= CHIP_NAVI31 && pdev->info.family <= CHIP_STRIX1) {
      /* Disable SINGLE clear codes on GFX11 (including first GFX11.5 rev) to workaround a hw bug
       * with DCC. */
      ac_pm4_set_reg(pm4, R_028424_CB_FDCC_CONTROL, S_028424_DISABLE_CONSTANT_ENCODE_SINGLE(1));
   }

   ac_pm4_finalize(pm4);
   ac_pm4_emit_commands(cs->b, pm4);
   ac_pm4_free_state(pm4);

   radv_emit_compute(device, cs, false);
}

static void
radv_init_graphics_state(struct radv_cmd_stream *cs, struct radv_device *device)
{
   struct radeon_winsys *ws = device->ws;

   if (device->gfx_init) {
      ws->cs_execute_ib(cs->b, device->gfx_init, 0, device->gfx_init_size_dw & 0xffff, false);

      radv_cs_add_buffer(ws, cs->b, device->gfx_init);
   } else {
      radv_emit_graphics(device, cs);
   }
}

/* Whether radv_update_preamble_cs waits for the queue before it destroys the replaced preamble objects.
 *
 * BD-254: not when the winsys releases an ordinary BO only after the work queued before the destroy
 * (destroy_defers_to_queued_work). The wait is a CPU wait inside vkQueueSubmit. When the queue's older work
 * waits on the GPU for a fence value that the application signals only in a later submission (a D3D12
 * queue Wait, a timeline wait-before-signal), the wait never ends and the submitting thread stops. Every
 * replaced object is an ordinary BO (scratch, rings, descriptors, and the IB buffers of the preamble
 * streams), and the destroy runs on the thread that handed every older submission of this queue to the OS
 * already, under vk_queue::lock, so the deferred release covers all the work that can use it.
 *
 * The lab flavour has two switches. BC250_PREAMBLE_NO_IDLE_WAIT=1 skips the wait on every winsys: the
 * BD-201 lab case (DESIGN.md 6.6 and 6.7) uses it to destroy the old objects under running work. Else
 * BC250_PREAMBLE_IDLE_WAIT=1 puts the wait back on every winsys, which is the BD-254 stall's negative
 * control. The release flavour reads neither (BD-167). */
enum radv_preamble_wait {
   RADV_PREAMBLE_WAIT,
   RADV_PREAMBLE_WAIT_SKIPPED_BY_WINSYS,
   RADV_PREAMBLE_WAIT_SKIPPED_BY_SWITCH,
};

static enum radv_preamble_wait
radv_preamble_idle_wait(const struct radeon_winsys *ws)
{
#if defined(AMDGPU_WDDM_LAB_FLAVOUR)
   static int mode = -1; /* benign race: every thread computes the same value */
   if (mode < 0) {
      const char *skip = BC250_GETENV(BC250_PREAMBLE_NO_IDLE_WAIT);
      const char *wait = BC250_GETENV(BC250_PREAMBLE_IDLE_WAIT);
      mode = skip && !strcmp(skip, "1") ? 1 : wait && !strcmp(wait, "1") ? 2 : 0;
   }
   if (mode == 1)
      return RADV_PREAMBLE_WAIT_SKIPPED_BY_SWITCH;
   if (mode == 2)
      return RADV_PREAMBLE_WAIT;
#endif
   return ws->destroy_defers_to_queued_work ? RADV_PREAMBLE_WAIT_SKIPPED_BY_WINSYS : RADV_PREAMBLE_WAIT;
}

enum ac_barrier_flags
radv_queue_preamble_flush_bits(enum radv_queue_family qf, enum amd_gfx_level gfx_level, unsigned preamble_idx,
                               bool with_task_rings)
{
   if (preamble_idx >= 2 && !with_task_rings)
      return 0;

   /* The two initial preambles (and task-ring continuation preambles) flush caches at the start. */
   enum ac_barrier_flags flush_bits = AC_BARRIER_INV_ICACHE | AC_BARRIER_INV_SMEM | AC_BARRIER_INV_VMEM |
                                      AC_BARRIER_INV_L2 | AC_BARRIER_PIPELINESTAT_START;

   if (qf == RADV_QUEUE_GENERAL && gfx_level >= GFX10) {
      /* Fold PFP_SYNC_ME into the existing PKT3_ACQUIRE_MEM (S_581A_ENGINE_SEL(PFP),
       * zero extra packets) so CP PFP waits for GL2_INV before reading CPU-updated
       * DEVICE_LOCAL | HOST_VISIBLE (MTYPE_NC VRAM) indirect-draw / predication buffers
       * when KMD elides per-submit MEM_SYNC or when inter-submit pipeline sync drains
       * prior work before initial_preamble_cs. */
      flush_bits |= AC_BARRIER_PFP_SYNC_ME;
   }

   if (preamble_idx == 0) {
      /* The full flush preamble should also wait for previous shader work to finish. */
      flush_bits |= AC_BARRIER_SYNC_CS;
      if (qf == RADV_QUEUE_GENERAL)
         flush_bits |= AC_BARRIER_SYNC_VS | AC_BARRIER_SYNC_PS;
   } else if (with_task_rings && qf == RADV_QUEUE_COMPUTE) {
      /* Task shaders run on ACE compute; drain prior ACE waves before re-initializing the task
       * control buffer. On GFX (RADV_QUEUE_GENERAL), pixel shaders and GFX-queue compute shaders
       * never touch task_rings_bo, and mesh/geometry waves are already drained by the preceding
       * VS_PARTIAL_FLUSH + VGT_FLUSH, so avoid stalling Frame N+1 geometry on Frame N's PS/CS tail. */
      flush_bits |= AC_BARRIER_SYNC_CS;
   }

   return flush_bits;
}

static VkResult
radv_build_preamble_cs(struct radv_queue_state *queue, struct radv_device *device,
                       const struct radv_queue_ring_info *needs, enum amd_ip_type hw_ip, unsigned preamble_idx,
                       bool with_task_rings, struct radeon_winsys_bo *scratch_bo,
                       struct radeon_winsys_bo *compute_scratch_bo, struct radeon_winsys_bo *esgs_ring_bo,
                       struct radeon_winsys_bo *gsvs_ring_bo, struct radeon_winsys_bo *tess_rings_bo,
                       struct radeon_winsys_bo *task_rings_bo, struct radeon_winsys_bo *mesh_scratch_ring_bo,
                       struct radeon_winsys_bo *ge_rings_bo, struct radeon_winsys_bo *descriptor_bo,
                       struct radv_cmd_stream **cs_out)
{
   const struct radv_physical_device *pdev = radv_device_physical(device);
   struct radeon_winsys *ws = device->ws;
   enum ac_rgp_flush_bits rgp_flush_bits = 0;
   struct radv_cmd_stream *cs = NULL;
   VkResult result;

   result = radv_create_cmd_stream(device, hw_ip, false, &cs);
   if (result != VK_SUCCESS)
      return result;

   radeon_check_space(ws, cs->b, 512);
   *cs_out = cs;

   if (scratch_bo)
      radv_cs_add_buffer(ws, cs->b, scratch_bo);

   /* Emit initial configuration. */
   switch (queue->qf) {
   case RADV_QUEUE_GENERAL:
      if (queue->uses_shadow_regs)
         radv_emit_shadow_regs_preamble(cs, device, queue);
      radv_init_graphics_state(cs, device);

      if (esgs_ring_bo || gsvs_ring_bo || tess_rings_bo || (with_task_rings && task_rings_bo)) {
         radeon_begin(cs);
         radeon_event_write(V_028A90_VS_PARTIAL_FLUSH);
         radeon_event_write(V_028A90_VGT_FLUSH);
         radeon_end();
      }

      if (mesh_scratch_ring_bo)
         radv_cs_add_buffer(device->ws, cs->b, mesh_scratch_ring_bo);

      radv_emit_gs_ring_sizes(device, cs, esgs_ring_bo, needs->esgs_ring_size, gsvs_ring_bo, needs->gsvs_ring_size);
      radv_emit_tess_factor_ring(device, cs, tess_rings_bo);
      radv_emit_ge_rings(device, cs, ge_rings_bo);
      radv_emit_graphics_shader_pointers(device, cs, descriptor_bo);
      radv_emit_compute_scratch(device, cs, needs->compute_scratch_size_per_wave, needs->compute_scratch_waves,
                                compute_scratch_bo);
      radv_emit_graphics_scratch(device, cs, needs->scratch_size_per_wave, needs->scratch_waves, scratch_bo);
      break;
   case RADV_QUEUE_COMPUTE:
      radv_emit_compute(device, cs, true);
      radv_emit_compute_shader_pointers(device, cs, descriptor_bo);
      radv_emit_compute_scratch(device, cs, needs->compute_scratch_size_per_wave, needs->compute_scratch_waves,
                                compute_scratch_bo);
      break;
   default:
      break;
   }

   const enum amd_gfx_level gfx_level = pdev->info.gfx_level;
   const enum ac_barrier_flags flush_bits =
      radv_queue_preamble_flush_bits(queue->qf, gfx_level, preamble_idx, with_task_rings && task_rings_bo);
   if (flush_bits)
      radv_cs_emit_cache_flush(ws, cs, gfx_level, NULL, 0, flush_bits, &rgp_flush_bits, AC_PWS_ACQUIRE_POINT_PFP, 0);

   /* Emit task rings after the initial cache flush and wait
    * to make sure that we aren't reading stale data from cache
    * and that a previous submission isn't perturbing the BO.
    */
   if (with_task_rings && task_rings_bo)
      radv_emit_task_rings(device, cs, task_rings_bo, queue->qf == RADV_QUEUE_COMPUTE);

   return radv_finalize_cmd_stream(device, cs);
}

static VkResult
radv_update_preamble_cs(struct radv_queue_state *queue, struct radv_device *device,
                        const struct radv_queue_ring_info *needs, bool secure,
                        struct radeon_winsys_ctx *hw_ctx, enum amd_ip_type ip)
{
   const struct radv_physical_device *pdev = radv_device_physical(device);
   struct radeon_winsys *ws = device->ws;
   struct radeon_winsys_bo *scratch_bo = queue->scratch_bo;
   struct radeon_winsys_bo *descriptor_bo = queue->descriptor_bo;
   struct radeon_winsys_bo *compute_scratch_bo = queue->compute_scratch_bo;
   struct radeon_winsys_bo *esgs_ring_bo = queue->esgs_ring_bo;
   struct radeon_winsys_bo *gsvs_ring_bo = queue->gsvs_ring_bo;
   struct radeon_winsys_bo *tess_rings_bo = queue->tess_rings_bo;
   struct radeon_winsys_bo *task_rings_bo = queue->task_rings_bo;
   struct radeon_winsys_bo *mesh_scratch_ring_bo = queue->mesh_scratch_ring_bo;
   struct radeon_winsys_bo *ge_rings_bo = queue->ge_rings_bo;
   struct radeon_winsys_bo *gds_bo = queue->gds_bo;
   struct radeon_winsys_bo *gds_oa_bo = queue->gds_oa_bo;
   struct radv_cmd_stream *dest_cs[3] = {0};
   struct radv_cmd_stream *task_dest_cs[3] = {0};
   const uint32_t ring_bo_flags = RADEON_FLAG_NO_CPU_ACCESS | RADEON_FLAG_NO_INTERPROCESS_SHARING;
   const uint32_t ring_bo_flags_tmz = ring_bo_flags | (secure ? RADEON_FLAG_ENCRYPTED : 0);
   VkResult result = VK_SUCCESS;

   struct ac_task_info task_info = pdev->task_info;

   if (needs->task_rings)
      radv_get_task_ring_info(pdev, needs->task_payload_entry_size, &task_info);

   const bool task_rings_changed =
      needs->task_rings &&
      (!queue->ring_info.task_rings || queue->ring_info.task_payload_entry_size != needs->task_payload_entry_size);

   const bool add_sample_positions = !queue->ring_info.sample_positions && needs->sample_positions;
   const uint32_t scratch_size = needs->scratch_size_per_wave * needs->scratch_waves;
   const uint32_t queue_scratch_size = queue->ring_info.scratch_size_per_wave * queue->ring_info.scratch_waves;

   if (scratch_size > queue_scratch_size) {
      result = radv_bo_create(device, NULL, scratch_size, 4096, RADEON_DOMAIN_VRAM, ring_bo_flags,
                              RADV_BO_PRIORITY_SCRATCH, 0, true, &scratch_bo);
      if (result != VK_SUCCESS)
         goto fail;
      radv_rmv_log_command_buffer_bo_create(device, scratch_bo, 0, 0, scratch_size);
   }

   const uint32_t compute_scratch_size = needs->compute_scratch_size_per_wave * needs->compute_scratch_waves;
   const uint32_t compute_queue_scratch_size =
      queue->ring_info.compute_scratch_size_per_wave * queue->ring_info.compute_scratch_waves;
   if (compute_scratch_size > compute_queue_scratch_size) {
      result = radv_bo_create(device, NULL, compute_scratch_size, 4096, RADEON_DOMAIN_VRAM, ring_bo_flags_tmz,
                              RADV_BO_PRIORITY_SCRATCH, 0, true, &compute_scratch_bo);
      if (result != VK_SUCCESS)
         goto fail;
      radv_rmv_log_command_buffer_bo_create(device, compute_scratch_bo, 0, 0, compute_scratch_size);
   }

   if (needs->esgs_ring_size > queue->ring_info.esgs_ring_size) {
      result = radv_bo_create(device, NULL, needs->esgs_ring_size, 4096, RADEON_DOMAIN_VRAM, ring_bo_flags,
                              RADV_BO_PRIORITY_SCRATCH, 0, true, &esgs_ring_bo);
      if (result != VK_SUCCESS)
         goto fail;
      radv_rmv_log_command_buffer_bo_create(device, esgs_ring_bo, 0, 0, needs->esgs_ring_size);
   }

   if (needs->gsvs_ring_size > queue->ring_info.gsvs_ring_size) {
      result = radv_bo_create(device, NULL, needs->gsvs_ring_size, 4096, RADEON_DOMAIN_VRAM, ring_bo_flags,
                              RADV_BO_PRIORITY_SCRATCH, 0, true, &gsvs_ring_bo);
      if (result != VK_SUCCESS)
         goto fail;
      radv_rmv_log_command_buffer_bo_create(device, gsvs_ring_bo, 0, 0, needs->gsvs_ring_size);
   }

   if (!queue->ring_info.tess_rings && needs->tess_rings) {
      result = radv_bo_create(device, NULL, pdev->info.total_tess_ring_size, 256, RADEON_DOMAIN_VRAM, ring_bo_flags_tmz,
                              RADV_BO_PRIORITY_SCRATCH, 0, true, &tess_rings_bo);
      if (result != VK_SUCCESS)
         goto fail;
      radv_rmv_log_command_buffer_bo_create(device, tess_rings_bo, 0, 0, pdev->info.total_tess_ring_size);
   }

   if (needs->task_rings && (!task_rings_bo || task_info.bo_size_bytes > task_rings_bo->size)) {
      assert(pdev->info.gfx_level >= GFX10_3 || pdev->bc250_native_task);

      /* We write the control buffer from the CPU, so need to grant CPU access to the BO.
       * The draw ring needs to be zero-initialized otherwise the ready bits will be incorrect.
       */
      uint32_t task_rings_bo_flags = RADEON_FLAG_CPU_ACCESS | RADEON_FLAG_NO_INTERPROCESS_SHARING;

      result = radv_bo_create(device, NULL, task_info.bo_size_bytes, 256, RADEON_DOMAIN_VRAM, task_rings_bo_flags,
                              RADV_BO_PRIORITY_SCRATCH, 0, true, &task_rings_bo);
      if (result != VK_SUCCESS)
         goto fail;
      radv_rmv_log_command_buffer_bo_create(device, task_rings_bo, 0, 0, task_info.bo_size_bytes);

      result = radv_initialise_task_control_buffer(device, task_rings_bo, &task_info);
      if (result != VK_SUCCESS)
         goto fail;
   }

   if (!queue->ring_info.mesh_scratch_ring && needs->mesh_scratch_ring) {
      /* Mesh output scratch uses ordinary buffer accesses, including on the
       * opt-in BC250 GFX10 mesh path. This does not enable native task rings. */
      assert(pdev->info.gfx_level >= GFX10_3 ||
             (pdev->info.gfx_level == GFX10 && pdev->bc250_native_mesh));
      result =
         radv_bo_create(device, NULL, radv_mesh_scratch_ring_size(pdev), 256,
                        RADEON_DOMAIN_VRAM, ring_bo_flags, RADV_BO_PRIORITY_SCRATCH, 0, true, &mesh_scratch_ring_bo);

      if (result != VK_SUCCESS)
         goto fail;
      radv_rmv_log_command_buffer_bo_create(device, mesh_scratch_ring_bo, 0, 0,
                                            radv_mesh_scratch_ring_size(pdev));
   }

   if (!queue->ring_info.ge_rings && needs->ge_rings) {
      assert(pdev->info.gfx_level >= GFX11);
      result = radv_bo_create(device, NULL, pdev->info.total_attribute_pos_prim_ring_size, 2 * 1024 * 1024 /* 2MiB */,
                              RADEON_DOMAIN_VRAM, RADEON_FLAG_32BIT | RADEON_FLAG_DISCARDABLE | ring_bo_flags_tmz,
                              RADV_BO_PRIORITY_SCRATCH, 0, true, &ge_rings_bo);
      if (result != VK_SUCCESS)
         goto fail;
      radv_rmv_log_command_buffer_bo_create(device, ge_rings_bo, 0, 0, pdev->info.total_attribute_pos_prim_ring_size);
   }

   if (!queue->ring_info.gds && needs->gds && !ws->supports_gds) {
      /* BD-119: RADEON_DOMAIN_GDS is not GDS on this winsys. The allocation succeeds as ordinary GTT
       * memory and the submission still runs with a zero-size GDS partition, which is how a shader's
       * GDS access came to wait forever. Allocate nothing and say so once. Nothing in the preamble
       * reads this buffer: it exists only so that a kernel that programs the partition sees it. The
       * hybrid-task producer no longer asks for GDS at all (radv_bc250.c); what remains are the
       * emulated pipeline-statistics queries of radv_query.c, whose shader-side counting is a runtime
       * branch on the query state and is therefore reachable only while such a query is active. */
      static bool said;
      if (!said) {
         said = true;
         fprintf(stderr, "radv/bc250: this winsys has no GDS; no GDS buffer is allocated. A shader that "
                         "still executes a GDS access here would not retire (BD-119).\n");
      }
   }

   if (!queue->ring_info.gds && needs->gds && ws->supports_gds) {
      assert(pdev->info.gfx_level == GFX10 || pdev->info.gfx_level == GFX10_3);

      /* 4 streamout GDS counters.
       * We need 256B (64 dw) of GDS, otherwise streamout hangs.
       */
      result = radv_bo_create(device, NULL, 256, 4, RADEON_DOMAIN_GDS, ring_bo_flags, RADV_BO_PRIORITY_SCRATCH, 0, true,
                              &gds_bo);
      if (result != VK_SUCCESS)
         goto fail;

      /* Add the GDS BO to our global BO list to prevent the kernel to emit a GDS switch and reset
       * the state when a compute queue is used.
       */
      result = device->ws->buffer_make_resident(ws, gds_bo, true);
      if (result != VK_SUCCESS)
         goto fail;
   }

   if (!queue->ring_info.gds_oa && needs->gds_oa && !ws->supports_gds) {
      /* BD-119: RADEON_DOMAIN_OA is the ordered-append side of the same gap. The written contract
       * names them together ("AMDGPU_GEM_DOMAIN_VRAM / _GTT / _GDS / _OA ... GDS and OA are a gap on
       * WDDM", driver/contract/bc250_umd_submit.h), the KMD's blob parser refuses the GDS heap in the
       * same block of unimplemented heaps, and nothing writes GDS_OA_VMID<n>. So the allocation would
       * be ordinary GTT memory under another name. Nothing on gfx1013 reaches here today (gds_oa comes
       * from GFX11 NGG streamout), and it is guarded so that it cannot become the next BD-119. */
      static bool said;
      if (!said) {
         said = true;
         fprintf(stderr, "radv/bc250: this winsys has no GDS OA; no OA buffer is allocated (BD-119).\n");
      }
   }

   if (!queue->ring_info.gds_oa && needs->gds_oa && ws->supports_gds) {
      assert(pdev->info.gfx_level >= GFX10 && pdev->info.gfx_level < GFX12);

      result = radv_bo_create(device, NULL, 1, 1, RADEON_DOMAIN_OA, ring_bo_flags, RADV_BO_PRIORITY_SCRATCH, 0, true,
                              &gds_oa_bo);
      if (result != VK_SUCCESS)
         goto fail;

      /* Add the GDS OA BO to our global BO list to prevent the kernel to emit a GDS switch and
       * reset the state when a compute queue is used.
       */
      result = device->ws->buffer_make_resident(ws, gds_oa_bo, true);
      if (result != VK_SUCCESS)
         goto fail;
   }

   /* Re-initialize the descriptor BO when any ring BOs changed.
    *
    * Additionally, make sure to create the descriptor BO for the compute queue
    * when it uses the task shader rings. The task rings BO is shared between the
    * GFX and compute queues and already initialized here.
    */
   if ((queue->qf == RADV_QUEUE_COMPUTE && !descriptor_bo && task_rings_bo) || scratch_bo != queue->scratch_bo ||
       esgs_ring_bo != queue->esgs_ring_bo || gsvs_ring_bo != queue->gsvs_ring_bo ||
       tess_rings_bo != queue->tess_rings_bo || task_rings_changed ||
       mesh_scratch_ring_bo != queue->mesh_scratch_ring_bo || ge_rings_bo != queue->ge_rings_bo ||
       add_sample_positions) {
      /* 11 ring descriptors, then the sample positions of 1, 2, 4, 8 and 16 samples. */
      const uint32_t size = 432;

      result = radv_bo_create(device, NULL, size, 4096, RADEON_DOMAIN_VRAM,
                              RADEON_FLAG_CPU_ACCESS | RADEON_FLAG_NO_INTERPROCESS_SHARING | RADEON_FLAG_READ_ONLY,
                              RADV_BO_PRIORITY_DESCRIPTOR, 0, true, &descriptor_bo);
      if (result != VK_SUCCESS)
         goto fail;
   }

   if (descriptor_bo != queue->descriptor_bo) {
      uint32_t *map = (uint32_t *)radv_buffer_map(ws, descriptor_bo);
      if (!map) {
         result = VK_ERROR_OUT_OF_DEVICE_MEMORY;
         goto fail;
      }

      radv_fill_shader_rings(device, map, scratch_bo, needs->esgs_ring_size, esgs_ring_bo, needs->gsvs_ring_size,
                             gsvs_ring_bo, tess_rings_bo, task_rings_bo, &task_info, mesh_scratch_ring_bo, ge_rings_bo);

      ws->buffer_unmap(ws, descriptor_bo, false);
   }

   const enum amd_ip_type hw_ip = radv_queue_family_to_ring(pdev, queue->qf);
   const bool base_with_task_rings = queue->qf == RADV_QUEUE_COMPUTE && task_rings_bo != NULL;

   for (int i = 0; i < 3; ++i) {
      result = radv_build_preamble_cs(queue, device, needs, hw_ip, i, base_with_task_rings, scratch_bo,
                                      compute_scratch_bo, esgs_ring_bo, gsvs_ring_bo, tess_rings_bo, task_rings_bo,
                                      mesh_scratch_ring_bo, ge_rings_bo, descriptor_bo, &dest_cs[i]);
      if (result != VK_SUCCESS)
         goto fail;
   }

   /* On GFX queues with task rings allocated, keep a dedicated task-ring preamble triple for gang
    * submissions so non-gang submissions stay free of VS_PARTIAL_FLUSH / VGT_FLUSH /
    * PKT3_DISPATCH_TASK_STATE_INIT while gang submissions pay zero extra IBs. */
   if (queue->qf == RADV_QUEUE_GENERAL && task_rings_bo) {
      for (int i = 0; i < 3; ++i) {
         result = radv_build_preamble_cs(queue, device, needs, hw_ip, i, true, scratch_bo, compute_scratch_bo,
                                         esgs_ring_bo, gsvs_ring_bo, tess_rings_bo, task_rings_bo,
                                         mesh_scratch_ring_bo, ge_rings_bo, descriptor_bo, &task_dest_cs[i]);
         if (result != VK_SUCCESS)
            goto fail;
      }
   }

   /* Submissions in flight on this queue still use the old scratch, rings, descriptors and preamble
    * streams. A winsys that defers the release of a BO behind that work needs no wait here
    * (radv_preamble_idle_wait, BD-254). For any other winsys, wait for the queue before anything below is
    * destroyed, and if the wait fails, keep the old objects (a leak) rather than release pages under
    * running waves.
    *
    * BD-200: one of those submissions can wait for a signal that comes only after this submit returns (a
    * wait before signal), and a destroy that waits for its work here never returns. So the replaced objects
    * go through the queued destroys (radv_destroy_cmd_stream_queued, radv_bo_destroy_queued): the winsys
    * keeps them until the work retires and makes no wait in this call. */
   const enum radv_preamble_wait wait = radv_preamble_idle_wait(ws);
   const bool no_wait = wait != RADV_PREAMBLE_WAIT;
#if defined(AMDGPU_WDDM_LAB_FLAVOUR)
   const int64_t wait_start = os_time_get_nano();
#endif
   const bool old_idle = no_wait || !queue->initial_full_flush_preamble_cs || ws->ctx_wait_idle(hw_ctx, ip, 0);
#if defined(AMDGPU_WDDM_LAB_FLAVOUR)
   const uint64_t wait_ns = os_time_get_nano() - wait_start;
   /* The destroys below must return at once when the winsys skips the wait: the release of a BO that
    * queued work still uses is deferred by the kernel, not done on this thread. A long destroy here means
    * the queue wait moved into the destroy call, and the BD-254 deadlock is possible again. */
   uint64_t destroy_ns = 0, destroy_max_ns = 0;
   unsigned destroy_count = 0;
#define RADV_PREAMBLE_DESTROY(call)                                                                                    \
   do {                                                                                                                \
      const int64_t start_ = os_time_get_nano();                                                                      \
      call;                                                                                                            \
      const uint64_t ns_ = os_time_get_nano() - start_;                                                               \
      destroy_ns += ns_;                                                                                               \
      destroy_max_ns = MAX2(destroy_max_ns, ns_);                                                                      \
      destroy_count++;                                                                                                 \
   } while (0)
#else
#define RADV_PREAMBLE_DESTROY(call) call
#endif
   if (!old_idle)
      fprintf(stderr, "radv: queue not idle, keeping the replaced preamble objects\n");

#if defined(AMDGPU_WDDM_LAB_FLAVOUR)
   /* One line per replacement, which is what the BD-201 lab case (DESIGN.md 6.6) has to see happen: the
    * sizes before and after, the bytes of the compute scratch the queue gives up, and whether the queue
    * wait was skipped, and why (radv_preamble_idle_wait). */
   if (scratch_bo != queue->scratch_bo || compute_scratch_bo != queue->compute_scratch_bo ||
       esgs_ring_bo != queue->esgs_ring_bo || gsvs_ring_bo != queue->gsvs_ring_bo ||
       descriptor_bo != queue->descriptor_bo)
      fprintf(stderr,
              "radv: preamble replaced: scratch %u -> %u per wave, compute scratch %u -> %u per wave, "
              "old compute scratch %llu bytes, old objects %s%s\n",
              queue->ring_info.scratch_size_per_wave, needs->scratch_size_per_wave,
              queue->ring_info.compute_scratch_size_per_wave, needs->compute_scratch_size_per_wave,
              (unsigned long long)(compute_scratch_bo != queue->compute_scratch_bo && queue->compute_scratch_bo
                                      ? queue->compute_scratch_bo->size
                                      : 0),
              old_idle ? "destroyed" : "kept",
              wait == RADV_PREAMBLE_WAIT_SKIPPED_BY_SWITCH   ? ", queue wait skipped by BC250_PREAMBLE_NO_IDLE_WAIT"
              : wait == RADV_PREAMBLE_WAIT_SKIPPED_BY_WINSYS ? ", queue wait skipped: the release waits for the queued work"
                                                             : "");
   fflush(stderr);
#endif

   if (queue->initial_full_flush_preamble_cs && old_idle)
      RADV_PREAMBLE_DESTROY(radv_destroy_cmd_stream_queued(device, queue->initial_full_flush_preamble_cs));

   if (queue->initial_preamble_cs && old_idle)
      RADV_PREAMBLE_DESTROY(radv_destroy_cmd_stream_queued(device, queue->initial_preamble_cs));

   if (queue->continue_preamble_cs && old_idle)
      RADV_PREAMBLE_DESTROY(radv_destroy_cmd_stream_queued(device, queue->continue_preamble_cs));

   if (queue->task_initial_full_flush_preamble_cs && old_idle)
      RADV_PREAMBLE_DESTROY(radv_destroy_cmd_stream_queued(device, queue->task_initial_full_flush_preamble_cs));

   if (queue->task_initial_preamble_cs && old_idle)
      RADV_PREAMBLE_DESTROY(radv_destroy_cmd_stream_queued(device, queue->task_initial_preamble_cs));

   if (queue->task_continue_preamble_cs && old_idle)
      RADV_PREAMBLE_DESTROY(radv_destroy_cmd_stream_queued(device, queue->task_continue_preamble_cs));

   queue->initial_full_flush_preamble_cs = dest_cs[0];
   queue->initial_preamble_cs = dest_cs[1];
   queue->continue_preamble_cs = dest_cs[2];
   queue->task_initial_full_flush_preamble_cs = task_dest_cs[0];
   queue->task_initial_preamble_cs = task_dest_cs[1];
   queue->task_continue_preamble_cs = task_dest_cs[2];

   if (scratch_bo != queue->scratch_bo) {
      if (queue->scratch_bo && old_idle) {
         radv_rmv_log_command_buffer_bo_destroy(device, queue->scratch_bo);
         RADV_PREAMBLE_DESTROY(radv_bo_destroy_queued(device, NULL, queue->scratch_bo));
      }
      queue->scratch_bo = scratch_bo;
   }

   if (compute_scratch_bo != queue->compute_scratch_bo) {
      if (queue->compute_scratch_bo && old_idle) {
         radv_rmv_log_command_buffer_bo_destroy(device, queue->compute_scratch_bo);
         RADV_PREAMBLE_DESTROY(radv_bo_destroy_queued(device, NULL, queue->compute_scratch_bo));
      }
      queue->compute_scratch_bo = compute_scratch_bo;
   }

   if (esgs_ring_bo != queue->esgs_ring_bo) {
      if (queue->esgs_ring_bo && old_idle) {
         radv_rmv_log_command_buffer_bo_destroy(device, queue->esgs_ring_bo);
         RADV_PREAMBLE_DESTROY(radv_bo_destroy_queued(device, NULL, queue->esgs_ring_bo));
      }
      queue->esgs_ring_bo = esgs_ring_bo;
   }

   if (gsvs_ring_bo != queue->gsvs_ring_bo) {
      if (queue->gsvs_ring_bo && old_idle) {
         radv_rmv_log_command_buffer_bo_destroy(device, queue->gsvs_ring_bo);
         RADV_PREAMBLE_DESTROY(radv_bo_destroy_queued(device, NULL, queue->gsvs_ring_bo));
      }
      queue->gsvs_ring_bo = gsvs_ring_bo;
   }

   if (descriptor_bo != queue->descriptor_bo) {
      if (queue->descriptor_bo && old_idle)
         RADV_PREAMBLE_DESTROY(radv_bo_destroy_queued(device, NULL, queue->descriptor_bo));
      queue->descriptor_bo = descriptor_bo;
   }

   if (task_rings_bo != queue->task_rings_bo) {
      if (queue->task_rings_bo && old_idle) {
         radv_rmv_log_command_buffer_bo_destroy(device, queue->task_rings_bo);
         RADV_PREAMBLE_DESTROY(radv_bo_destroy_queued(device, NULL, queue->task_rings_bo));
      }
      queue->task_rings_bo = task_rings_bo;
   }
#undef RADV_PREAMBLE_DESTROY

#if defined(AMDGPU_WDDM_LAB_FLAVOUR)
   if (destroy_count || wait_ns >= 1000000) {
      fprintf(stderr,
              "radv: preamble replaced: queue wait %llu us, %u old objects destroyed in %llu us, longest destroy "
              "%llu us\n",
              (unsigned long long)(wait_ns / 1000), destroy_count, (unsigned long long)(destroy_ns / 1000),
              (unsigned long long)(destroy_max_ns / 1000));
      fflush(stderr);
   }
#endif

   queue->tess_rings_bo = tess_rings_bo;
   queue->mesh_scratch_ring_bo = mesh_scratch_ring_bo;
   queue->ge_rings_bo = ge_rings_bo;
   queue->gds_bo = gds_bo;
   queue->gds_oa_bo = gds_oa_bo;
   queue->ring_info = *needs;
   return VK_SUCCESS;
fail:
   for (int i = 0; i < ARRAY_SIZE(dest_cs); ++i)
      if (dest_cs[i])
         radv_destroy_cmd_stream(device, dest_cs[i]);
   for (int i = 0; i < ARRAY_SIZE(task_dest_cs); ++i)
      if (task_dest_cs[i])
         radv_destroy_cmd_stream(device, task_dest_cs[i]);
   if (descriptor_bo && descriptor_bo != queue->descriptor_bo)
      radv_bo_destroy(device, NULL, descriptor_bo);
   if (scratch_bo && scratch_bo != queue->scratch_bo)
      radv_bo_destroy(device, NULL, scratch_bo);
   if (compute_scratch_bo && compute_scratch_bo != queue->compute_scratch_bo)
      radv_bo_destroy(device, NULL, compute_scratch_bo);
   if (esgs_ring_bo && esgs_ring_bo != queue->esgs_ring_bo)
      radv_bo_destroy(device, NULL, esgs_ring_bo);
   if (gsvs_ring_bo && gsvs_ring_bo != queue->gsvs_ring_bo)
      radv_bo_destroy(device, NULL, gsvs_ring_bo);
   if (tess_rings_bo && tess_rings_bo != queue->tess_rings_bo)
      radv_bo_destroy(device, NULL, tess_rings_bo);
   if (mesh_scratch_ring_bo && mesh_scratch_ring_bo != queue->mesh_scratch_ring_bo)
      radv_bo_destroy(device, NULL, mesh_scratch_ring_bo);
   if (task_rings_bo && task_rings_bo != queue->task_rings_bo)
      radv_bo_destroy(device, NULL, task_rings_bo);
   if (ge_rings_bo && ge_rings_bo != queue->ge_rings_bo)
      radv_bo_destroy(device, NULL, ge_rings_bo);
   if (gds_bo && gds_bo != queue->gds_bo) {
      ws->buffer_make_resident(ws, gds_bo, false);
      radv_bo_destroy(device, NULL, gds_bo);
   }
   if (gds_oa_bo && gds_oa_bo != queue->gds_oa_bo) {
      ws->buffer_make_resident(ws, gds_oa_bo, false);
      radv_bo_destroy(device, NULL, gds_oa_bo);
   }

   return vk_error(device, result);
}

static VkResult
radv_update_preambles(struct radv_queue_state *queue, struct radv_device *device,
                      struct vk_command_buffer *const *cmd_buffers, uint32_t cmd_buffer_count, bool *use_perf_counters,
                      bool *has_follower, bool secure)
{
   const struct radv_physical_device *pdev = radv_device_physical(device);

   if (queue->qf != RADV_QUEUE_GENERAL && queue->qf != RADV_QUEUE_COMPUTE) {
      for (uint32_t j = 0; j < cmd_buffer_count; j++) {
         struct radv_cmd_buffer *cmd_buffer = container_of(cmd_buffers[j], struct radv_cmd_buffer, vk);

         *has_follower |= !!cmd_buffer->gang.cs;
      }

      return VK_SUCCESS;
   }

   /* Figure out the needs of the current submission.
    * Start by copying the queue's current info.
    * This is done because we only allow two possible behaviours for these buffers:
    * - Grow when the newly needed amount is larger than what we had
    * - Allocate the max size and reuse it, but don't free it until the queue is destroyed
    */
   struct radv_queue_ring_info needs = queue->ring_info;
   uint32_t task_payload_size = 0;

   *use_perf_counters = false;
   *has_follower = false;

   for (uint32_t j = 0; j < cmd_buffer_count; j++) {
      struct radv_cmd_buffer *cmd_buffer = container_of(cmd_buffers[j], struct radv_cmd_buffer, vk);

      needs.scratch_size_per_wave =
         MAX2(needs.scratch_size_per_wave, cmd_buffer->queue_state.scratch_size_per_wave_needed);
      needs.scratch_waves = MAX2(needs.scratch_waves, cmd_buffer->queue_state.scratch_waves_wanted);
      needs.compute_scratch_size_per_wave =
         MAX2(needs.compute_scratch_size_per_wave, cmd_buffer->queue_state.compute_scratch_size_per_wave_needed);
      needs.compute_scratch_waves =
         MAX2(needs.compute_scratch_waves, cmd_buffer->queue_state.compute_scratch_waves_wanted);
      needs.esgs_ring_size = MAX2(needs.esgs_ring_size, cmd_buffer->queue_state.esgs_ring_size_needed);
      needs.gsvs_ring_size = MAX2(needs.gsvs_ring_size, cmd_buffer->queue_state.gsvs_ring_size_needed);
      needs.tess_rings |= cmd_buffer->queue_state.tess_rings_needed;
      needs.task_rings |= cmd_buffer->queue_state.task_rings_needed;
      task_payload_size = MAX2(task_payload_size, cmd_buffer->queue_state.task_payload_size_needed);
      needs.mesh_scratch_ring |= cmd_buffer->queue_state.mesh_scratch_ring_needed;
      needs.gds |= cmd_buffer->queue_state.gds_needed;
      needs.gds_oa |= cmd_buffer->queue_state.gds_oa_needed;
      needs.sample_positions |= cmd_buffer->queue_state.sample_positions_needed;
      *use_perf_counters |= cmd_buffer->queue_state.uses_perf_counters;
      *has_follower |= !!cmd_buffer->gang.cs;
   }

   if (needs.task_rings && (!needs.task_payload_entry_size || task_payload_size > needs.task_payload_entry_size)) {
      struct ac_task_info task_info;

      radv_get_task_ring_info(pdev, task_payload_size, &task_info);
      needs.task_payload_entry_size = task_info.payload_entry_size;
   }

   /* Sanitize scratch size information. */
   needs.scratch_waves =
      needs.scratch_size_per_wave ? MIN2(needs.scratch_waves, UINT32_MAX / needs.scratch_size_per_wave) : 0;
   needs.compute_scratch_waves =
      needs.compute_scratch_size_per_wave
         ? MIN2(needs.compute_scratch_waves, UINT32_MAX / needs.compute_scratch_size_per_wave)
         : 0;

   /* Compute the optimal scratch wavesize. */
   needs.scratch_size_per_wave = ac_compute_scratch_wavesize(&pdev->info, needs.scratch_size_per_wave);
   needs.compute_scratch_size_per_wave = ac_compute_scratch_wavesize(&pdev->info, needs.compute_scratch_size_per_wave);

   if (pdev->info.gfx_level >= GFX11 && queue->qf == RADV_QUEUE_GENERAL) {
      needs.ge_rings = true;
   }

   /* Return early if we already match these needs.
    * Note that it's not possible for any of the needed values to be less
    * than what the queue already had, because we only ever increase the allocated size.
    */
   if (queue->initial_full_flush_preamble_cs && queue->ring_info.scratch_size_per_wave == needs.scratch_size_per_wave &&
       queue->ring_info.scratch_waves == needs.scratch_waves &&
       queue->ring_info.compute_scratch_size_per_wave == needs.compute_scratch_size_per_wave &&
       queue->ring_info.compute_scratch_waves == needs.compute_scratch_waves &&
       queue->ring_info.esgs_ring_size == needs.esgs_ring_size &&
       queue->ring_info.gsvs_ring_size == needs.gsvs_ring_size && queue->ring_info.tess_rings == needs.tess_rings &&
       queue->ring_info.task_rings == needs.task_rings &&
       queue->ring_info.task_payload_entry_size == needs.task_payload_entry_size &&
       queue->ring_info.mesh_scratch_ring == needs.mesh_scratch_ring && queue->ring_info.ge_rings == needs.ge_rings &&
       queue->ring_info.gds == needs.gds && queue->ring_info.gds_oa == needs.gds_oa &&
       queue->ring_info.sample_positions == needs.sample_positions)
      return VK_SUCCESS;

   /* Only reached through &radv_queue::state (radv_queue_submit_normal). */
   struct radv_queue *owner = container_of(queue, struct radv_queue, state);
   return radv_update_preamble_cs(queue, device, &needs, secure, owner->hw_ctx, radv_queue_ring(owner));
}

/**
 * Creates a postamble CS that executes cache flush commands
 * that we can use at the end of each submission.
 *
 * GFX6:
 * The kernel uses an EVENT_WRITE_EOP packet for signalling the
 * fence after each submission. Due to a firmware bug, this
 * packet can't wait for L2 writeback to finish, even with
 * the INV_L2 bit set, because it doesn't properly program
 * the CP_COHER_SIZE register.
 * As a workaround, the kernel uses a SURFACE_SYNC before the
 * fence. That has the side effect of flushing the L2 cache
 * while shaders are still in flight, which is suboptimal,
 * and is also incorrect as the shader may still write L2.
 *
 * GFX7:
 * The kernel uses an EVENT_WRITE_EOP packet for signalling the
 * fence after each submission. Due to a firmware bug, this
 * packet can't wait for L2 writeback to finish. As a workaround,
 * the kernel emits the EVENT_WRITE_EOP packet twice, but that
 * may just reduce the likelihood of the issue and may not fully
 * mitigate it.
 * We see random hangs on Hawaii which can be solved by
 * an L2 cache flush at the end of each submission.
 * Let's also wait for shaders to finish to avoid flushing
 * the cache while shaders are still in flight.
 *
 * Until we find a better way to mitigate the problems in the kernel,
 * let's wait for shaders to finish and then do a full flush
 * of all caches to be sure.
 */
static VkResult
radv_create_flush_postamble(struct radv_queue *queue)
{
   const struct radv_device *device = radv_queue_device(queue);
   const struct radv_physical_device *pdev = radv_device_physical(device);
   const enum amd_ip_type ip = radv_queue_family_to_ring(pdev, queue->state.qf);
   struct radeon_winsys *ws = device->ws;
   struct radv_cmd_stream *cs;
   VkResult result;

   result = radv_create_cmd_stream(device, ip, false, &cs);
   if (result != VK_SUCCESS)
      return result;

   enum ac_barrier_flags flush_bits = AC_BARRIER_SYNC_CS | AC_BARRIER_INV_L2;

   if (ip == AMD_IP_GFX)
      flush_bits |= AC_BARRIER_SYNC_VS | AC_BARRIER_SYNC_PS | AC_BARRIER_SYNC_AND_INV_CB | AC_BARRIER_SYNC_AND_INV_DB |
                    AC_BARRIER_SYNC_AND_INV_CB_META | AC_BARRIER_SYNC_AND_INV_DB_META;

   enum ac_rgp_flush_bits rgp_flush_bits = 0;
   uint32_t flush_cnt = 0;

   radv_cs_emit_cache_flush(ws, cs, pdev->info.gfx_level, &flush_cnt, 0, flush_bits, &rgp_flush_bits,
                            AC_PWS_ACQUIRE_POINT_PFP, 0);

   result = radv_finalize_cmd_stream(device, cs);
   if (result != VK_SUCCESS) {
      radv_destroy_cmd_stream(device, cs);
      return result;
   }

   queue->state.flush_postamble_cs = cs;
   return VK_SUCCESS;
}

static VkResult
radv_create_gang_wait_preambles_postambles(struct radv_queue *queue)
{
   struct radv_device *device = radv_queue_device(queue);
   const struct radv_physical_device *pdev = radv_device_physical(device);
   const enum amd_ip_type ip = radv_queue_family_to_ring(pdev, queue->state.qf);

   if (queue->gang_sem_bo)
      return VK_SUCCESS;

   VkResult r = VK_SUCCESS;
   struct radeon_winsys *ws = device->ws;
   struct radeon_winsys_bo *gang_sem_bo = NULL;
   enum radeon_bo_flag gang_sem_bo_flags = RADEON_FLAG_NO_INTERPROCESS_SHARING;

   /* Gang wait preamble is executed before the main preamble which means it may be
    * before a cache flush, which may cause the CP to read stale values. Bypass the
    * L2 cache to make sure it works.
    *
    * Also when the "gang leader" is SDMA, we need to ensure that the gang semaphores BO
    * is coherent between SDMA and CP. To achieve this, we need bypass the L2 cache
    * when either SDMA or CP are connected to L2.
    *
    * GFX6-8:
    *   neither CP nor SDMA are connected to L2
    * GFX9:
    *   CP is connected to L2, SDMA isn't connected to L2
    * GFX10:
    *   CP is connected to L2
    *   SDMA is connected to L2 but there are possible hw bugs with
    *   cache_policy=BYPASS which is currently the default configuration set by SDMA0_UTCL1_PAGE
    * GFX10.3-11.5:
    *   CP is connected to L2
    *   SDMA is connected to L2, and an alternative solution would be to
    *   configure the cache policy in SDMA packets (ie. with CVP=1) directly to overwrite the
    *   default behavior, but it doesn't seem worth it.
    * GFX12:
    *   neither CP nor SDMA are connected to L2
    */
   gang_sem_bo_flags |= RADEON_FLAG_GL2_BYPASS;

   /* Gang semaphores BO.
    * DWORD 0: used in preambles, gang leader writes, gang members wait.
    * DWORD 1: used in postambles, gang leader waits, gang members write.
    */
   enum radeon_bo_domain gang_sem_domain = RADEON_DOMAIN_VRAM;
   if (ws->gang_sem_needs_gtt_zero) {
      gang_sem_domain = RADEON_DOMAIN_GTT;
      gang_sem_bo_flags |= RADEON_FLAG_CPU_ACCESS;
   }
   r = radv_bo_create(device, NULL, 8, 4, gang_sem_domain, gang_sem_bo_flags, RADV_BO_PRIORITY_SCRATCH, 0, true,
                      &gang_sem_bo);
   if (r != VK_SUCCESS)
      return r;
   if (ws->gang_sem_needs_gtt_zero) {
      void *ptr = radv_buffer_map(ws, gang_sem_bo);
      if (!ptr) {
         radv_bo_destroy(device, &queue->vk.base, gang_sem_bo);
         return VK_ERROR_OUT_OF_HOST_MEMORY;
      }
      memset(ptr, 0, 8);
#if defined(_M_X64) || defined(_M_IX86) || defined(__x86_64__) || defined(__i386__)
      _mm_sfence();
#else
      __sync_synchronize();
#endif
      ws->buffer_unmap(ws, gang_sem_bo, false);
   }

   struct radv_cmd_stream *leader_pre_cs = NULL, *leader_post_cs = NULL;
   struct radv_cmd_stream *ace_pre_cs = NULL, *ace_post_cs = NULL;

   r = radv_create_cmd_stream(device, ip, false, &leader_pre_cs);
   if (r != VK_SUCCESS)
      goto fail;

   r = radv_create_cmd_stream(device, ip, false, &leader_post_cs);
   if (r != VK_SUCCESS)
      goto fail;

   r = radv_create_cmd_stream(device, AMD_IP_COMPUTE, false, &ace_pre_cs);
   if (r != VK_SUCCESS)
      goto fail;

   r = radv_create_cmd_stream(device, AMD_IP_COMPUTE, false, &ace_post_cs);
   if (r != VK_SUCCESS)
      goto fail;

   radeon_check_space(ws, leader_pre_cs->b, 256);
   radeon_check_space(ws, leader_post_cs->b, 256);
   radeon_check_space(ws, ace_pre_cs->b, 256);
   radeon_check_space(ws, ace_post_cs->b, 256);

   radv_cs_add_buffer(ws, leader_pre_cs->b, gang_sem_bo);
   radv_cs_add_buffer(ws, leader_post_cs->b, gang_sem_bo);
   radv_cs_add_buffer(ws, ace_pre_cs->b, gang_sem_bo);
   radv_cs_add_buffer(ws, ace_post_cs->b, gang_sem_bo);

   const uint64_t ace_wait_va = radv_buffer_get_va(gang_sem_bo);
   const uint64_t leader_wait_va = ace_wait_va + 4;
   const uint32_t zero = 0;
   const uint32_t one = 1;

   /* Preambles for gang submission.
    * Make gang members wait until the gang leader starts.
    * Userspace is required to emit this wait to make sure it behaves correctly
    * in a multi-process environment, because task shader dispatches are not
    * meant to be executed on multiple compute engines at the same time.
    */

   uint32_t ace_pre_wait_flags = S_3C1_FUNCTION(V_3C1_GREATER_THAN_OR_EQUAL_REFERENCE_VALUE);
   if (pdev->info.gfx_level >= GFX9)
      ace_pre_wait_flags |= S_3C1_OPERATION(V_3C1_WAIT_MEM_PREEMPTABLE);
   else if (pdev->info.gfx_level == GFX8)
      ace_pre_wait_flags |= WAIT_REG_MEM_UNCACHED_VI_MEC;

   ac_emit_cp_wait_mem(ace_pre_cs->b, ace_wait_va, 1, 0xffffffff, ace_pre_wait_flags);
   radv_cs_write_data(device, ace_pre_cs, V_371_MICRO_ENGINE, ace_wait_va, 1, &zero, false);

   if (ip == AMD_IP_SDMA) {
      radv_sdma_write_data(device, leader_pre_cs, ace_wait_va, 1, &one);
   } else {
      radv_cs_write_data(device, leader_pre_cs, V_371_MICRO_ENGINE, ace_wait_va, 1, &one, false);
   }

   /* Create postambles for gang submission.
    * This ensures that the gang leader waits for the whole gang,
    * which is necessary because the kernel signals the userspace fence
    * as soon as the gang leader is done, which may lead to bugs because the
    * same command buffers could be submitted again while still being executed.
    */

   const uint32_t leader_engine_sel = ip == AMD_IP_GFX ? V_371_PREFETCH_PARSER : V_371_MICRO_ENGINE;

   if (ip == AMD_IP_SDMA) {
      radv_sdma_wait_mem(device, leader_post_cs, WAIT_REG_MEM_GREATER_OR_EQUAL, leader_wait_va, 1);
      radv_sdma_write_data(device, leader_post_cs, leader_wait_va, 1, &zero);
   } else {
      uint32_t cp_post_wait_flags =
         S_3C1_FUNCTION(V_3C1_GREATER_THAN_OR_EQUAL_REFERENCE_VALUE) | S_3C1_ENGINE_SEL(leader_engine_sel);
      if (pdev->info.gfx_level == GFX8 && ip == AMD_IP_COMPUTE)
         cp_post_wait_flags |= WAIT_REG_MEM_UNCACHED_VI_MEC;

      ac_emit_cp_wait_mem(leader_post_cs->b, leader_wait_va, 1, 0xffffffff, cp_post_wait_flags);
      radv_cs_write_data(device, leader_post_cs, leader_engine_sel, leader_wait_va, 1, &zero, false);
   }
   radv_cs_emit_write_event_eop(ace_post_cs, pdev->info.gfx_level, V_028A90_BOTTOM_OF_PIPE_TS, 0, EOP_DST_SEL_MEM,
                                EOP_INT_SEL_SEND_DATA_AFTER_WR_CONFIRM, EOP_DATA_SEL_VALUE_32BIT, leader_wait_va, 1, 0);

   r = radv_finalize_cmd_stream(device, leader_pre_cs);
   if (r != VK_SUCCESS)
      goto fail;
   r = radv_finalize_cmd_stream(device, leader_post_cs);
   if (r != VK_SUCCESS)
      goto fail;
   r = radv_finalize_cmd_stream(device, ace_pre_cs);
   if (r != VK_SUCCESS)
      goto fail;
   r = radv_finalize_cmd_stream(device, ace_post_cs);
   if (r != VK_SUCCESS)
      goto fail;

   queue->gang_sem_bo = gang_sem_bo;
   queue->state.gang_wait_preamble_cs = leader_pre_cs;
   queue->state.gang_wait_postamble_cs = leader_post_cs;
   queue->follower_state->gang_wait_preamble_cs = ace_pre_cs;
   queue->follower_state->gang_wait_postamble_cs = ace_post_cs;

   return VK_SUCCESS;

fail:
   if (leader_pre_cs)
      radv_destroy_cmd_stream(device, leader_pre_cs);
   if (leader_post_cs)
      radv_destroy_cmd_stream(device, leader_post_cs);
   if (ace_pre_cs)
      radv_destroy_cmd_stream(device, ace_pre_cs);
   if (ace_post_cs)
      radv_destroy_cmd_stream(device, ace_post_cs);
   if (gang_sem_bo)
      radv_bo_destroy(device, &queue->vk.base, gang_sem_bo);

   return r;
}

static bool
radv_queue_init_follower_state(struct radv_queue *queue)
{
   if (queue->follower_state)
      return true;

   queue->follower_state = calloc(1, sizeof(struct radv_queue_state));
   if (!queue->follower_state)
      return false;

   queue->follower_state->qf = RADV_QUEUE_COMPUTE;
   return true;
}

static VkResult
radv_update_gang_preambles(struct radv_queue *queue, bool secure)
{
   struct radv_device *device = radv_queue_device(queue);

   if (!radv_queue_init_follower_state(queue))
      return VK_ERROR_OUT_OF_HOST_MEMORY;

   VkResult r = VK_SUCCESS;

   /* Copy task rings state.
    * Task shaders that are submitted on the ACE queue need to share
    * their ring buffers with the mesh shaders on the GFX queue.
    */
   queue->follower_state->ring_info.task_rings = queue->state.ring_info.task_rings;
   queue->follower_state->task_rings_bo = queue->state.task_rings_bo;

   /* Copy some needed states from the parent queue state.
    * These can only increase so it's okay to copy them as-is without checking.
    * Note, task shaders use the scratch size from their graphics pipeline.
    */
   struct radv_queue_ring_info needs = queue->follower_state->ring_info;
   needs.compute_scratch_size_per_wave = queue->state.ring_info.scratch_size_per_wave;
   needs.compute_scratch_waves = queue->state.ring_info.scratch_waves;
   needs.task_rings = queue->state.ring_info.task_rings;
   needs.task_payload_entry_size = queue->state.ring_info.task_payload_entry_size;

   r = radv_update_preamble_cs(queue->follower_state, device, &needs, secure, queue->hw_ctx,
                               radv_queue_ring(queue));
   if (r != VK_SUCCESS)
      return r;

   r = radv_create_gang_wait_preambles_postambles(queue);
   if (r != VK_SUCCESS)
      return r;

   return VK_SUCCESS;
}

static struct radv_cmd_stream *
radv_create_perf_counter_lock_cs(struct radv_device *device, unsigned pass, bool unlock)
{
   struct radv_cmd_stream **cs_ref = &device->perf_counter_lock_cs[pass * 2 + (unlock ? 1 : 0)];
   struct radv_cmd_stream *cs;
   VkResult result;

   if (*cs_ref)
      return *cs_ref;

   result = radv_create_cmd_stream(device, AMD_IP_GFX, false, &cs);
   if (result != VK_SUCCESS)
      return NULL;

   ASSERTED unsigned cdw = radeon_check_space(device->ws, cs->b, 21);

   radv_cs_add_buffer(device->ws, cs->b, device->perf_counter_bo);

   if (!unlock) {
      uint64_t mutex_va = radv_buffer_get_va(device->perf_counter_bo) + PERF_CTR_BO_LOCK_OFFSET;

      ac_emit_cp_atomic_mem(cs->b, V_1E1_GL2_OP_ATOMIC_CMPSWAP_32, V_1E1_LOOP_UNTIL_COMPARE_SATISFIED, mutex_va, 1, 0);
   }

   uint64_t va = radv_buffer_get_va(device->perf_counter_bo) + PERF_CTR_BO_PASS_OFFSET;
   uint64_t unset_va = va + (unlock ? 8 * pass : 0);
   uint64_t set_va = va + (unlock ? 0 : 8 * pass);

   ac_emit_cp_copy_data(cs->b, COPY_DATA_IMM, COPY_DATA_DST_MEM, 0, unset_va,
                        AC_CP_COPY_DATA_COUNT_SEL | AC_CP_COPY_DATA_WR_CONFIRM, false);

   ac_emit_cp_copy_data(cs->b, COPY_DATA_IMM, COPY_DATA_DST_MEM, 1, set_va,
                        AC_CP_COPY_DATA_COUNT_SEL | AC_CP_COPY_DATA_WR_CONFIRM, false);

   if (unlock) {
      uint64_t mutex_va = radv_buffer_get_va(device->perf_counter_bo) + PERF_CTR_BO_LOCK_OFFSET;

      ac_emit_cp_copy_data(cs->b, COPY_DATA_IMM, COPY_DATA_DST_MEM, 0, mutex_va,
                           AC_CP_COPY_DATA_COUNT_SEL | AC_CP_COPY_DATA_WR_CONFIRM, false);
   }

   assert(cs->b->cdw <= cdw);

   result = radv_finalize_cmd_stream(device, cs);
   if (result != VK_SUCCESS) {
      radv_destroy_cmd_stream(device, cs);
      return NULL;
   }

   /* All the casts are to avoid MSVC errors around pointer truncation in a non-taken
    * alternative.
    */
   if (p_atomic_cmpxchg((uintptr_t *)cs_ref, 0, (uintptr_t)cs) != 0) {
      radv_destroy_cmd_stream(device, cs);
   }

   return *cs_ref;
}

static void
radv_get_shader_upload_sync_wait(struct radv_device *device, uint64_t shader_upload_seq,
                                 struct vk_sync_wait *out_sync_wait)
{
   struct vk_semaphore *semaphore = vk_semaphore_from_handle(device->shader_upload.sem);
   struct vk_sync *sync = vk_semaphore_get_active_sync(semaphore);
   *out_sync_wait = (struct vk_sync_wait){
      .sync = sync,
      .wait_value = shader_upload_seq,
      .stage_mask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
   };
}

static VkResult
radv_queue_submit_normal(struct radv_queue *queue, struct vk_queue_submit *submission, const char **step)
{
   struct radv_device *device = radv_queue_device(queue);
   struct radeon_winsys_ctx *ctx = queue->hw_ctx;
   bool use_ace = false;
   bool use_perf_counters = false;
   VkResult result;
   uint64_t shader_upload_seq = 0;
   uint32_t wait_count = submission->wait_count;
   struct vk_sync_wait *waits = submission->waits;

   /* amdgpu-wddm: *step names the step that ran last, for radv_queue_note_lost_submit. */
   *step = "preambles";
   result = radv_update_preambles(&queue->state, device, submission->command_buffers, submission->command_buffer_count,
                                  &use_perf_counters, &use_ace, submission->is_protected);
   if (result != VK_SUCCESS)
      return result;

   if (use_ace) {
      *step = "gang-preambles";
      result = radv_update_gang_preambles(queue, submission->is_protected);
      if (result != VK_SUCCESS)
         return result;
   }
   *step = "host-memory";

   const unsigned cmd_buffer_count = submission->command_buffer_count;
   const unsigned max_cs_submission = radv_device_fault_detection_enabled(device) ? 1 : cmd_buffer_count;
   const unsigned cs_array_size = (use_ace ? 2 : 1) * MIN2(max_cs_submission, cmd_buffer_count);

   struct ac_cmdbuf *cs_array_inline[16];
   struct ac_cmdbuf **cs_array = cs_array_inline;
   if (cs_array_size > ARRAY_SIZE(cs_array_inline)) {
      cs_array = malloc(sizeof(struct ac_cmdbuf *) * cs_array_size);
      if (!cs_array)
         return VK_ERROR_OUT_OF_HOST_MEMORY;
   }

   if (radv_device_fault_detection_enabled(device))
      simple_mtx_lock(&device->trace_mtx);

   /* BD-119: true only when a command buffer of THIS submission recorded a witnessed hybrid-task
    * draw, so no other submission of this device can consume or be blamed for the witness. */
   bool bc250_task_witness = false;

   for (uint32_t j = 0; j < submission->command_buffer_count; j++) {
      struct radv_cmd_buffer *cmd_buffer = (struct radv_cmd_buffer *)submission->command_buffers[j];
      shader_upload_seq = MAX2(shader_upload_seq, cmd_buffer->queue_state.shader_upload_seq);
      bc250_task_witness |= cmd_buffer->bc250_task_witness;
   }

   if (shader_upload_seq > queue->last_shader_upload_seq) {
      /* Patch the wait array to add waiting for referenced shaders to upload. */
      struct vk_sync_wait *new_waits = malloc(sizeof(struct vk_sync_wait) * (wait_count + 1));
      if (!new_waits) {
         result = VK_ERROR_OUT_OF_HOST_MEMORY;
         goto fail;
      }

      memcpy(new_waits, submission->waits, sizeof(struct vk_sync_wait) * submission->wait_count);
      radv_get_shader_upload_sync_wait(device, shader_upload_seq, &new_waits[submission->wait_count]);

      waits = new_waits;
      wait_count += 1;
   }

   /* For fences on the same queue/vm amdgpu doesn't wait till all processing is finished
    * before starting the next cmdbuffer, so we need to do it here. When the winsys confirms
    * every wait fence has already retired past its target value, all signalling waves have
    * already drained to memory, so the lighter initial preamble suffices.
    */
   bool need_wait = false;
   for (uint32_t i = 0; i < wait_count; i++) {
      if (!device->ws->wait_is_signaled || !device->ws->wait_is_signaled(device->ws, &waits[i])) {
         need_wait = true;
         break;
      }
   }
   unsigned num_initial_preambles = 0;
   unsigned num_continue_preambles = 0;
   unsigned num_postambles = 0;
   struct ac_cmdbuf *initial_preambles[5] = {0};
   struct ac_cmdbuf *continue_preambles[5] = {0};
   struct ac_cmdbuf *postambles[4] = {0};

   if (queue->state.qf == RADV_QUEUE_GENERAL || queue->state.qf == RADV_QUEUE_COMPUTE) {
      initial_preambles[num_initial_preambles++] =
         need_wait ? queue->state.initial_full_flush_preamble_cs->b : queue->state.initial_preamble_cs->b;

      continue_preambles[num_continue_preambles++] = queue->state.continue_preamble_cs->b;

      if (use_perf_counters) {
         /* RADV only supports perf counters on the GFX queue currently. */
         assert(queue->state.qf == RADV_QUEUE_GENERAL);

         /* Create the lock/unlock CS. */
         struct radv_cmd_stream *perf_ctr_lock_cs =
            radv_create_perf_counter_lock_cs(device, submission->perf_pass_index, false);
         struct radv_cmd_stream *perf_ctr_unlock_cs =
            radv_create_perf_counter_lock_cs(device, submission->perf_pass_index, true);

         if (!perf_ctr_lock_cs || !perf_ctr_unlock_cs) {
            result = VK_ERROR_OUT_OF_HOST_MEMORY;
            goto fail;
         }

         initial_preambles[num_initial_preambles++] = perf_ctr_lock_cs->b;
         continue_preambles[num_continue_preambles++] = perf_ctr_lock_cs->b;
         postambles[num_postambles++] = perf_ctr_unlock_cs->b;
      }
   }

   if (queue->state.flush_postamble_cs) {
      postambles[num_postambles++] = queue->state.flush_postamble_cs->b;
   }

   const unsigned num_1q_initial_preambles = num_initial_preambles;
   const unsigned num_1q_continue_preambles = num_continue_preambles;
   const unsigned num_1q_postambles = num_postambles;

   if (use_ace) {
      initial_preambles[num_initial_preambles++] = queue->state.gang_wait_preamble_cs->b;
      initial_preambles[num_initial_preambles++] = queue->follower_state->gang_wait_preamble_cs->b;
      initial_preambles[num_initial_preambles++] = need_wait ? queue->follower_state->initial_full_flush_preamble_cs->b
                                                             : queue->follower_state->initial_preamble_cs->b;

      if (!device->ws->gang_sem_needs_gtt_zero) {
         continue_preambles[num_continue_preambles++] = queue->state.gang_wait_preamble_cs->b;
         continue_preambles[num_continue_preambles++] = queue->follower_state->gang_wait_preamble_cs->b;
      }
      continue_preambles[num_continue_preambles++] = queue->follower_state->continue_preamble_cs->b;

      postambles[num_postambles++] = queue->follower_state->gang_wait_postamble_cs->b;
      postambles[num_postambles++] = queue->state.gang_wait_postamble_cs->b;
   }

   struct radv_winsys_submit_markers submit_markers;
   const bool will_split = max_cs_submission < cmd_buffer_count;
   const struct radv_winsys_submit_markers *bc250_markers =
      radv_queue_prepare_submit_markers(device, submission->bc250_submit_markers, will_split, &submit_markers);

   struct radv_winsys_submit_info submit = {
      .ip_type = radv_queue_ring(queue),
      .queue_index = queue->vk.index_in_family,
      .cs_array = cs_array,
      .cs_count = 0,
      .initial_preamble_count = num_1q_initial_preambles,
      .continue_preamble_count = num_1q_continue_preambles,
      .postamble_count = num_1q_postambles,
      .initial_preamble_cs = initial_preambles,
      .continue_preamble_cs = continue_preambles,
      .postamble_cs = postambles,
      .uses_shadow_regs = queue->state.uses_shadow_regs,
      .secure = submission->is_protected,
      .bc250_pipeline_sync = queue->bc250_pipeline_sync,
      .bc250_markers = bc250_markers,
   };

   for (uint32_t j = 0, advance; j < cmd_buffer_count; j += advance) {
      advance = MIN2(max_cs_submission, cmd_buffer_count - j);
      const bool last_submit = j + advance == cmd_buffer_count;
      bool submit_ace = false;
      unsigned num_submitted_cs = 0;

      if (radv_device_fault_detection_enabled(device))
         device->trace_data->primary_id = 0;

      struct ac_cmdbuf *chainable = NULL;
      struct ac_cmdbuf *chainable_ace = NULL;

      /* Add CS from submitted command buffers. */
      for (unsigned c = 0; c < advance; ++c) {
         struct radv_cmd_buffer *cmd_buffer = (struct radv_cmd_buffer *)submission->command_buffers[j + c];
         assert(cmd_buffer->vk.level == VK_COMMAND_BUFFER_LEVEL_PRIMARY);
         const bool can_chain_next = !(cmd_buffer->usage_flags & VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT);
         struct radv_cmd_stream *cs = cmd_buffer->cs;
         struct radv_cmd_stream *ace_cs = cmd_buffer->gang.cs;

         /* Follower needs to be before the gang leader because the last CS must match the queue's IP type. */
         if (ace_cs) {
            device->ws->cs_unchain(ace_cs->b);
            if (!chainable_ace || cs->hw_ip == AMD_IP_SDMA || !device->ws->cs_chain(chainable_ace, ace_cs->b, false)) {
               cs_array[num_submitted_cs++] = ace_cs->b;

               /* Prevent chaining the gang leader when the follower couldn't be chained.
                * Otherwise, they would be in the wrong order.
                */
               chainable = NULL;
            }

            chainable_ace = can_chain_next ? ace_cs->b : NULL;
            submit_ace = true;
         }

         device->ws->cs_unchain(cs->b);
         if (!chainable || !device->ws->cs_chain(chainable, cs->b, queue->state.uses_shadow_regs)) {
            /* don't submit empty command buffers to the kernel. */
            if ((radv_queue_ring(queue) != AMD_IP_VCN_ENC && radv_queue_ring(queue) != AMD_IP_UVD) || cs->b->cdw != 0)
               cs_array[num_submitted_cs++] = cs->b;
         }

         chainable = can_chain_next ? cs->b : NULL;
      }

      if (num_1q_initial_preambles) {
         struct radv_cmd_stream *init_pre = NULL;
         struct radv_cmd_stream *cont_pre = NULL;
         radv_queue_select_gfx_preambles(&queue->state, submit_ace, j == 0 && need_wait, &init_pre, &cont_pre);
         initial_preambles[0] = init_pre->b;
         continue_preambles[0] = cont_pre->b;
      }

      submit.is_gang = submit_ace;
      submit.cs_count = num_submitted_cs;
      submit.initial_preamble_count = submit_ace ? num_initial_preambles : num_1q_initial_preambles;
      submit.continue_preamble_count = submit_ace ? num_continue_preambles : num_1q_continue_preambles;
      submit.postamble_count = submit_ace ? num_postambles : num_1q_postambles;

      *step = "cs_submit";
      result = device->ws->cs_submit(ctx, &submit, j == 0 ? wait_count : 0, waits,
                                     last_submit ? submission->signal_count : 0, submission->signals);

      if (result != VK_SUCCESS)
         goto fail;

      if (radv_device_fault_detection_enabled(device)) {
         *step = "hang-check";
         result = radv_check_gpu_hangs(queue, &submit);
         /* The lost-submit note names this step, not the one after it. */
         if (result != VK_SUCCESS)
            goto fail;
      }
      *step = "host-memory";

      if (device->tma_bo) {
         radv_check_trap_handler(queue);
      }
   }

   queue->last_shader_upload_seq = MAX2(queue->last_shader_upload_seq, shader_upload_seq);

   radv_dump_printf_data(device, stderr, true);

   /* BD-119: never waits. It records the submit time when this submission carried the witnessed
    * hybrid-task draw, and resolves an earlier one that is now done or past its bound. */
   radv_bc250_task_witness_after_submit(device, bc250_task_witness);

fail:
   if (cs_array != cs_array_inline)
      free(cs_array);
   if (waits != submission->waits)
      free(waits);
   if (radv_device_fault_detection_enabled(device))
      simple_mtx_unlock(&device->trace_mtx);

   return result;
}

static void
radv_report_gpuvm_fault(struct radv_device *device)
{
   const struct radv_physical_device *pdev = radv_device_physical(device);
   struct radv_winsys_gpuvm_fault_info fault_info = {0};

   if (!radv_vm_fault_occurred(device, &fault_info))
      return;

   fprintf(stderr, "radv: GPUVM fault detected at address 0x%08" PRIx64 ".\n", fault_info.addr);
   ac_print_gpuvm_fault_status(stderr, pdev->info.gfx_level, fault_info.status);
}

void
radv_queue_handle_fault_state(struct radv_queue *queue)
{
   struct radv_device *device = radv_queue_device(queue);

   radv_report_gpuvm_fault(device);
}

/* amdgpu-wddm (explorer spin, tester.34): one line for each submission that loses the device, at most 16 for each
 * process, in both flavours: the call, the step that failed and its own VkResult, before radv_queue_set_lost turns it
 * into VK_ERROR_DEVICE_LOST. The winsys names its own failures inside cs_submit; a failure outside it (sparse binding,
 * an empty submission, the preambles, a host allocation, the hang check) lost the device with no line. The line goes
 * to the amdgpu-wddm stream (amdgpu_wddm_log, u_amdgpu_wddm_stdio.c), which writes only where the process asked for
 * those lines: the control app's timed switch in both flavours, or AMDGPU_WDDM_LOG in the lab flavour. */
static void
radv_queue_note_lost_submit(struct radv_queue *queue, const char *call, const char *step, VkResult result)
{
   static uint32_t notes;
   if (p_atomic_inc_return(&notes) > 16)
      return;
   amdgpu_wddm_log("radv/bc250: %s lost the device: step=%s result=%d queue=%p family=%d\n", call, step,
                   (int)result, (void *)queue, (int)queue->state.qf);
}

static VkResult
radv_queue_sparse_submit(struct vk_queue *vqueue, struct vk_queue_submit *submission)
{
   struct radv_queue *queue = (struct radv_queue *)vqueue;
   struct radv_device *device = radv_queue_device(queue);
   const char *step = "bind-sparse";
   VkResult result;

   /* BD-201 (DESIGN.md 6.7): the winsys hands every submission to the OS inline, under this queue's
    * lock, because that is the only order the deferred-destruction contract covers. */
   assert(queue->vk.submit.mode == VK_QUEUE_SUBMIT_MODE_IMMEDIATE);

   if (radv_queue_is_unbound(queue))
      return vk_errorf(queue, VK_ERROR_VALIDATION_FAILED, "vkQueueBindSparse() on an unbound queue");

   result = radv_queue_submit_bind_sparse_memory(queue, submission);
   if (result != VK_SUCCESS)
      goto fail;

   if (device->ws->buffer_virtual_bind_end) {
      /* WDDM mapping completion is queued on the GPU. Signal application
       * fences there too, after the mapping wait inserted by the winsys. */
      struct vk_queue_submit queued = *submission;
      if (radv_queue_has_sparse_binds(submission))
         queued.wait_count = 0;
      step = "empty-submit";
      result = radv_queue_submit_empty(queue, &queued);
      goto fail;
   }

   /* We do a CPU wait here, in part to avoid more winsys mechanisms. In the likely kernel explicit
    * sync mechanism, we'd need to do a CPU wait anyway. Haven't seen this be a perf issue yet, but
    * we have to make sure the queue always has its submission thread enabled. */
   step = "cpu-wait";
   result = vk_sync_wait_many(&device->vk, submission->wait_count, submission->waits, 0, UINT64_MAX);
   if (result != VK_SUCCESS)
      goto fail;

   /* Ignore all the commandbuffers. They're necessarily empty anyway. */

   step = "cpu-signal";
   for (unsigned i = 0; i < submission->signal_count; ++i) {
      result = vk_sync_signal(&device->vk, submission->signals[i].sync, submission->signals[i].signal_value);
      if (result != VK_SUCCESS)
         goto fail;
   }

fail:
   if (result != VK_SUCCESS) {
      radv_queue_note_lost_submit(queue, "vkQueueBindSparse", step, result);
      /* When something bad happened during the submission, such as
       * an out of memory issue, it might be hard to recover from
       * this inconsistent state. To avoid this sort of problem, we
       * assume that we are in a really bad situation and return
       * VK_ERROR_DEVICE_LOST to ensure the clients do not attempt
       * to submit the same job again to this device.
       */
      result = radv_queue_set_lost(queue, "vkQueueBindSparse() failed");
   }
   return result;
}

static VkResult
radv_queue_submit(struct vk_queue *vqueue, struct vk_queue_submit *submission)
{
   struct radv_queue *queue = (struct radv_queue *)vqueue;
   struct radv_device *device = radv_queue_device(queue);
   const uint64_t timer_call_ns = unlikely(device->bc250_timer.enabled) ? os_time_get_nano() : 0;

   bool trace_target_submit = false;
   if (radv_bc250_chain_enabled(device)) {
      for (uint32_t i = 0; i < submission->command_buffer_count; ++i) {
         struct radv_cmd_buffer *cb = (struct radv_cmd_buffer *)submission->command_buffers[i];
         trace_target_submit |= cb->bc250_trace_has_target;
      }
   }
   uint64_t trace_submit = trace_target_submit ? radv_bc250_chain_event(device, "TARGET_QUEUE_INTENT",
      "queue=%p submission=%p commands=%u waits=%u signals=%u",
      (void *)queue, (void *)submission, submission->command_buffer_count, submission->wait_count,
      submission->signal_count) : 0;
   if (trace_submit) {
      for (uint32_t i = 0; i < submission->command_buffer_count; ++i) {
         struct radv_cmd_buffer *cb = (struct radv_cmd_buffer *)submission->command_buffers[i];
         radv_bc250_chain_event(device, "TARGET_QUEUE_CMD", "submit=%llu index=%u cmd=%p epoch=%llu cs=%p bridge=%s",
            (unsigned long long)trace_submit, i, (void *)cb, (unsigned long long)cb->bc250_trace_epoch,
            cb->cs ? (void *)cb->cs->b : NULL,
            cb->vk.base.object_name && !strncmp(cb->vk.base.object_name, "BC250.", 6) ? cb->vk.base.object_name
                                                                                      : "UNAVAILABLE");
      }
      for (uint32_t i = 0; i < submission->wait_count; ++i)
         radv_bc250_chain_event(device, "TARGET_QUEUE_WAIT_INTENT", "submit=%llu sync=%p value=%llu",
            (unsigned long long)trace_submit, (void *)submission->waits[i].sync,
            (unsigned long long)submission->waits[i].wait_value);
      for (uint32_t i = 0; i < submission->signal_count; ++i)
         radv_bc250_chain_event(device, "TARGET_QUEUE_SIGNAL_INTENT", "submit=%llu sync=%p value=%llu",
            (unsigned long long)trace_submit, (void *)submission->signals[i].sync,
            (unsigned long long)submission->signals[i].signal_value);
   }

   /* BD-201 (DESIGN.md 6.7): see radv_queue_sparse_submit. */
   assert(queue->vk.submit.mode == VK_QUEUE_SUBMIT_MODE_IMMEDIATE);

   /* Refused without a host call and without losing the device: nothing
    * was queued, and the queue may still be bound later. */
   if (radv_queue_is_unbound(queue))
      return vk_errorf(queue, VK_ERROR_VALIDATION_FAILED, "vkQueueSubmit() on an unbound queue");

   const char *step = "bind-sparse";
   VkResult result = radv_queue_submit_bind_sparse_memory(queue, submission);
   if (result != VK_SUCCESS)
      goto fail;

   /* Keep the runtime-owned submission intact for its cleanup. WDDM has
    * already queued these waits before the mapping transaction. */
   struct vk_queue_submit queued = *submission;
   if (radv_queue_device(queue)->ws->buffer_virtual_bind_end && radv_queue_has_sparse_binds(submission)) {
      queued.wait_count = 0;
      submission = &queued;
   }

   if (!submission->command_buffer_count && !submission->wait_count && !submission->signal_count)
      return VK_SUCCESS;

   if (!submission->command_buffer_count) {
      step = "empty-submit";
      result = radv_queue_submit_empty(queue, submission);
   } else {
      result = radv_queue_submit_normal(queue, submission, &step);
   }

   if (trace_submit)
      radv_bc250_chain_event(device, "TARGET_QUEUE_RESULT", "submit=%llu result=%d gpu_completion=UNOBSERVED",
         (unsigned long long)trace_submit, result);
   if (result == VK_SUCCESS && unlikely(device->bc250_timer.enabled))
      radv_bc250_timer_submit(device, queue, submission, timer_call_ns); /* BC250_MESH_TIMER: queue + lazy readback */
#ifdef AMDGPU_WDDM_LAB_FLAVOUR
   if (result == VK_SUCCESS && device->bc250_env.trace_usage) {
      static uint64_t submits, mesh_total, task_total, idx_direct_total, idx_indirect_total, idx_records_total;
      uint64_t mesh = 0, task = 0, idx_direct = 0, idx_indirect = 0, idx_records = 0;
      for (uint32_t j = 0; j < submission->command_buffer_count; j++) {
         struct radv_cmd_buffer *cb = (struct radv_cmd_buffer *)submission->command_buffers[j];
         mesh += cb->bc250_diag_mesh;
         task += cb->bc250_diag_task;
         idx_direct += cb->bc250_diag_idx_direct;
         idx_indirect += cb->bc250_diag_idx_indirect;
         idx_records += cb->bc250_diag_idx_records;
      }
      p_atomic_fetch_add(&idx_direct_total, idx_direct);
      p_atomic_fetch_add(&idx_indirect_total, idx_indirect);
      p_atomic_fetch_add(&idx_records_total, idx_records);
      uint64_t m = p_atomic_fetch_add(&mesh_total, mesh);
      uint64_t t = p_atomic_fetch_add(&task_total, task);
      uint64_t n = p_atomic_add_return(&submits, 1);
      if (n == 1 || n % 300 == 0 || (mesh && !m) || (task && !t))
         fprintf(stderr, "BC250_USAGE v5-diag submits=%llu mesh_only_commands=%llu task_mesh_commands=%llu idx_direct=%llu "
                 "idx_indirect_calls=%llu idx_indirect_max_records=%llu (accepted submissions; not GPU completion)\n",
                 (unsigned long long)n, (unsigned long long)(m + mesh), (unsigned long long)(t + task),
                 (unsigned long long)idx_direct_total, (unsigned long long)idx_indirect_total,
                 (unsigned long long)idx_records_total);
   }
#endif

fail:
   if (result != VK_SUCCESS) {
      radv_queue_note_lost_submit(queue, "vkQueueSubmit", step, result);
      /* When something bad happened during the submission, such as
       * an out of memory issue, it might be hard to recover from
       * this inconsistent state. To avoid this sort of problem, we
       * assume that we are in a really bad situation and return
       * VK_ERROR_DEVICE_LOST to ensure the clients do not attempt
       * to submit the same job again to this device.
       */
      result = radv_queue_set_lost(queue, "vkQueueSubmit() failed");
   }
   return result;
}

bool
radv_queue_internal_submit(struct radv_queue *queue, struct ac_cmdbuf *cs)
{
   struct radv_device *device = radv_queue_device(queue);
   struct radeon_winsys_ctx *ctx = queue->hw_ctx;
   struct radv_winsys_submit_info submit = {
      .ip_type = radv_queue_ring(queue),
      .queue_index = queue->vk.index_in_family,
      .cs_array = &cs,
      .cs_count = 1,
      .bc250_pipeline_sync = queue->bc250_pipeline_sync,
   };

   if (radv_queue_is_unbound(queue))
      return false;

   VkResult result = device->ws->cs_submit(ctx, &submit, 0, NULL, 0, NULL);
   if (result != VK_SUCCESS)
      return false;

   return true;
}

static VkResult
radv_queue_init_common(struct radv_device *device, struct radv_queue *queue, int idx,
                       const VkDeviceQueueCreateInfo *create_info,
                       const VkDeviceQueueGlobalPriorityCreateInfo *global_priority)
{
   const struct radv_physical_device *pdev = radv_device_physical(device);

   queue->priority = radv_bc250_queue_priority(device, create_info->queueFamilyIndex, global_priority);
   queue->state.qf = vk_queue_to_radv(pdev, create_info->queueFamilyIndex);

   if (queue->state.qf == RADV_QUEUE_VIDEO_ENC && device->hw_vcn_enc_ctx)
      queue->hw_ctx = device->hw_vcn_enc_ctx;
   else
      queue->hw_ctx = device->hw_ctx[queue->priority];

   return vk_queue_init(&queue->vk, &device->vk, create_info, idx);
}

static VkResult
radv_queue_init_utrace_command_pool(struct radv_device *device, struct radv_queue *queue)
{
   if (!device->utrace.context)
      return VK_SUCCESS;

   VkCommandPoolCreateInfo pool_info = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
      .queueFamilyIndex = queue->vk.queue_family_index,
   };

   return vk_common_CreateCommandPool(radv_device_to_handle(device), &pool_info, NULL, &queue->utrace_command_pool);
}

VkResult
radv_queue_init(struct radv_device *device, struct radv_queue *queue, int idx,
                const VkDeviceQueueCreateInfo *create_info,
                const VkDeviceQueueGlobalPriorityCreateInfo *global_priority)
{
   const struct radv_physical_device *pdev = radv_device_physical(device);

   VkResult result = radv_queue_init_common(device, queue, idx, create_info, global_priority);
   if (result != VK_SUCCESS)
      return result;

   queue->owns_hw_ctx = false;
   if (radv_bound_queues_enabled(pdev)) {
      /* Every queue of a bound instance owns its context, which gets its
       * kernel objects from the embedder's queue when bound. No two
       * VkQueues share one, and none exists before the bind. */
      struct radeon_winsys_ctx *bound_ctx = NULL;
      result = device->ws->ctx_create_bindable(device->ws, queue->priority, &bound_ctx);
      if (result != VK_SUCCESS)
         goto fail;
      queue->hw_ctx = bound_ctx;
      queue->owns_hw_ctx = true;
      queue->bindable = true;
      /* Binding and submission take the queue lock. */
      queue->vk.internally_synchronized = true;
   } else if (queue->state.qf == RADV_QUEUE_SPARSE && device->ws->buffer_virtual_bind_end) {
      /* WDDM queues mapping waits and signals through its companion context.
       * A distinct render context keeps waits on this sparse queue from
       * blocking a signal submitted later to the graphics queue. */
      struct radeon_winsys_ctx *sparse_ctx = NULL;
      result = device->ws->ctx_create(device->ws, queue->priority, &sparse_ctx);
      if (result != VK_SUCCESS)
         goto fail;
      queue->hw_ctx = sparse_ctx;
      queue->owns_hw_ctx = true;
   }

   queue->state.uses_shadow_regs = device->uses_shadow_regs && queue->state.qf == RADV_QUEUE_GENERAL;
   if (queue->state.uses_shadow_regs) {
      result = radv_create_shadow_regs_preamble(device, &queue->state);
      if (result != VK_SUCCESS)
         goto fail;
      result = radv_init_shadowed_regs_buffer_state(device, queue);
      if (result != VK_SUCCESS)
         goto fail;
   }

   if (pdev->info.gfx_level <= GFX7 &&
       (queue->state.qf == RADV_QUEUE_GENERAL || queue->state.qf == RADV_QUEUE_COMPUTE)) {
      result = radv_create_flush_postamble(queue);
      if (result != VK_SUCCESS)
         goto fail;
   }

   if (queue->state.qf == RADV_QUEUE_SPARSE) {
      queue->vk.driver_submit = radv_queue_sparse_submit;
      /* Linux performs host waits here. WDDM already queues GPU waits and
       * signals and uses native timelines, so it must remain immediate.
       *
       * BD-201 (DESIGN.md 6.7): and it must remain immediate in every build, release included. The
       * winsys releases an ordinary BO's allocation at its destroy and relies on the OS to defer that
       * destruction until the commands queued before it finish (d3dukmdt.md:3398-3402). A submit thread
       * would leave submissions naming the BO in a software queue, which that contract does not cover,
       * so a winsys without buffer_virtual_bind_end is refused here instead of silently getting one. */
      if (!device->ws->buffer_virtual_bind_end) {
         result = VK_ERROR_INITIALIZATION_FAILED;
         goto fail;
      }
   } else {
      queue->vk.driver_submit = radv_queue_submit;
   }

   /* Enable submit_thread for virtio to let vkQueueSubmit return early.
    * WDDM sparse queues use buffer_virtual_bind_end for immediate GPU-ordered waits. */
   if ((queue->state.qf == RADV_QUEUE_SPARSE && !device->ws->buffer_virtual_bind_end) || pdev->info.is_virtio) {
      result = vk_queue_enable_submit_thread(&queue->vk);
      if (result != VK_SUCCESS)
         goto fail;
   }

   result = radv_queue_init_utrace_command_pool(device, queue);
   if (result != VK_SUCCESS)
      goto fail;

   /* Use internal synchronization for UVD < 6.3 to prevent a possible
    * race between application submissions and destroying the video session.
    */
   if (pdev->info.family < CHIP_POLARIS10 && queue->state.qf == RADV_QUEUE_VIDEO_DEC)
      queue->vk.internally_synchronized = true;

   return VK_SUCCESS;
fail:
   vk_queue_finish(&queue->vk);
   if (queue->owns_hw_ctx) {
      device->ws->ctx_destroy(queue->hw_ctx);
      queue->owns_hw_ctx = false;
   }
   return result;
}

VkResult
radv_queue_init_emulated(struct radv_device *device, struct radv_queue *queue, int idx,
                         const VkDeviceQueueCreateInfo *create_info,
                         const VkDeviceQueueGlobalPriorityCreateInfo *global_priority, struct radv_queue *real_queue)
{
   VkResult result = radv_queue_init_common(device, queue, idx, create_info, global_priority);
   if (result != VK_SUCCESS)
      return result;

   /* Submissions to an emulated queue are redirected to the real queue by the common runtime, so it doesn't own any
    * hardware state.
    */
   assert(real_queue->state.qf == queue->state.qf && real_queue->hw_ctx == queue->hw_ctx);
   vk_queue_set_emulated(&queue->vk, &real_queue->vk);

   /* The utrace layer allocates command buffers from the pool of the queue the application submits to. */
   result = radv_queue_init_utrace_command_pool(device, queue);
   if (result != VK_SUCCESS) {
      vk_queue_finish(&queue->vk);
      return result;
   }

   return VK_SUCCESS;
}

static void
radv_queue_state_finish(struct radv_queue_state *queue, struct radv_device *device)
{
   radv_destroy_shadow_regs_preamble(device, queue, device->ws);
   if (queue->initial_full_flush_preamble_cs)
      radv_destroy_cmd_stream(device, queue->initial_full_flush_preamble_cs);
   if (queue->initial_preamble_cs)
      radv_destroy_cmd_stream(device, queue->initial_preamble_cs);
   if (queue->continue_preamble_cs)
      radv_destroy_cmd_stream(device, queue->continue_preamble_cs);
   if (queue->task_initial_full_flush_preamble_cs)
      radv_destroy_cmd_stream(device, queue->task_initial_full_flush_preamble_cs);
   if (queue->task_initial_preamble_cs)
      radv_destroy_cmd_stream(device, queue->task_initial_preamble_cs);
   if (queue->task_continue_preamble_cs)
      radv_destroy_cmd_stream(device, queue->task_continue_preamble_cs);
   if (queue->gang_wait_preamble_cs)
      radv_destroy_cmd_stream(device, queue->gang_wait_preamble_cs);
   if (queue->gang_wait_postamble_cs)
      radv_destroy_cmd_stream(device, queue->gang_wait_postamble_cs);
   if (queue->flush_postamble_cs)
      radv_destroy_cmd_stream(device, queue->flush_postamble_cs);
   if (queue->descriptor_bo)
      radv_bo_destroy(device, NULL, queue->descriptor_bo);
   if (queue->scratch_bo) {
      radv_rmv_log_command_buffer_bo_destroy(device, queue->scratch_bo);
      radv_bo_destroy(device, NULL, queue->scratch_bo);
   }
   if (queue->esgs_ring_bo) {
      radv_rmv_log_command_buffer_bo_destroy(device, queue->esgs_ring_bo);
      radv_bo_destroy(device, NULL, queue->esgs_ring_bo);
   }
   if (queue->gsvs_ring_bo) {
      radv_rmv_log_command_buffer_bo_destroy(device, queue->gsvs_ring_bo);
      radv_bo_destroy(device, NULL, queue->gsvs_ring_bo);
   }
   if (queue->tess_rings_bo) {
      radv_rmv_log_command_buffer_bo_destroy(device, queue->tess_rings_bo);
      radv_bo_destroy(device, NULL, queue->tess_rings_bo);
   }
   if (queue->task_rings_bo) {
      radv_rmv_log_command_buffer_bo_destroy(device, queue->task_rings_bo);
      radv_bo_destroy(device, NULL, queue->task_rings_bo);
   }
   if (queue->mesh_scratch_ring_bo) {
      radv_rmv_log_command_buffer_bo_destroy(device, queue->mesh_scratch_ring_bo);
      radv_bo_destroy(device, NULL, queue->mesh_scratch_ring_bo);
   }
   if (queue->ge_rings_bo) {
      radv_rmv_log_command_buffer_bo_destroy(device, queue->ge_rings_bo);
      radv_bo_destroy(device, NULL, queue->ge_rings_bo);
   }
   if (queue->gds_bo) {
      device->ws->buffer_make_resident(device->ws, queue->gds_bo, false);
      radv_bo_destroy(device, NULL, queue->gds_bo);
   }
   if (queue->gds_oa_bo) {
      device->ws->buffer_make_resident(device->ws, queue->gds_oa_bo, false);
      radv_bo_destroy(device, NULL, queue->gds_oa_bo);
   }
   if (queue->compute_scratch_bo) {
      radv_rmv_log_command_buffer_bo_destroy(device, queue->compute_scratch_bo);
      radv_bo_destroy(device, NULL, queue->compute_scratch_bo);
   }
}

void
radv_queue_finish(struct radv_queue *queue)
{
   struct radv_device *device = radv_queue_device(queue);

   vk_common_DestroyCommandPool(radv_device_to_handle(device), queue->utrace_command_pool, NULL);

   if (queue->follower_state) {
      /* Prevent double free */
      queue->follower_state->task_rings_bo = NULL;

      /* Clean up the internal ACE queue state. */
      radv_queue_state_finish(queue->follower_state, device);
      free(queue->follower_state);
   }

   if (queue->gang_sem_bo)
      radv_bo_destroy(device, &queue->vk.base, queue->gang_sem_bo);

   radv_queue_state_finish(&queue->state, device);
   vk_queue_finish(&queue->vk);
   if (queue->owns_hw_ctx)
      device->ws->ctx_destroy(queue->hw_ctx);
}

/* The bind and unbind entry points of struct bc250_host_queue_funcs
 * (draft). The embedder calls them on the thread of its own call and
 * synchronizes them with every other use of the VkQueue, as it does for
 * vkQueueSubmit; they also take the queue lock that submission takes.
 */
const struct radv_winsys_submit_markers *
radv_queue_prepare_submit_markers(const struct radv_device *device, const void *submit_markers_pnext,
                                  bool will_split, struct radv_winsys_submit_markers *storage)
{
   if (!submit_markers_pnext)
      return NULL;

   const struct bc250_submit_markers_info *m = (const struct bc250_submit_markers_info *)submit_markers_pnext;
   if (m->sType != BC250_SUBMIT_MARKERS_STYPE || m->version != BC250_SUBMIT_MARKERS_VERSION ||
       m->size != sizeof(*m)) {
      radv_queue_note_markers_refused("invalid-struct");
      return NULL;
   }
   const struct radv_physical_device *pdev =
      (device && device->vk.physical) ? radv_device_physical(device) : NULL;
   if (!device || !device->ws || !device->ws->supports_wddm2_history_buffer || !pdev ||
       pdev->info.gfx_level < GFX10) {
      radv_queue_note_markers_refused("unsupported-winsys");
      return NULL;
   }
   /* Refusal Rule R2: never split marker data across multiple kernel submissions. */
   if (will_split) {
      radv_queue_note_markers_refused("split-submit");
      return NULL;
   }
   if (m->marker_log_type != 0u && m->marker_log_type != 3u) {
      radv_queue_note_markers_refused("unsupported-log-type");
      return NULL;
   }
   if (m->marker_log_type == 3u && (m->batched_marker_count == 0u || !m->batched_markers)) {
      radv_queue_note_markers_refused("empty-batched-markers");
      return NULL;
   }

   struct radeon_winsys_bo *history_bo = NULL;
   if (m->history_memory != VK_NULL_HANDLE) {
      VK_FROM_HANDLE(radv_device_memory, hist_mem, m->history_memory);
      history_bo = hist_mem ? hist_mem->bo : NULL;
      if (!history_bo) {
         radv_queue_note_markers_refused("missing-history-bo");
         return NULL;
      }
   } else if (m->marker_log_type == 3u) {
      radv_queue_note_markers_refused("missing-history-memory");
      return NULL;
   }

   memset(storage, 0, sizeof(*storage));
   storage->marker_log_type = m->marker_log_type;
   storage->batched_marker_count = m->batched_marker_count;
   storage->batched_markers = m->batched_markers;
   storage->history_bo = history_bo;
   storage->history_header_seq = m->history_header_seq;
   return storage;
}

int32_t
radv_bc250_bind_queue(void *vk_queue, void *cookie)
{
   if (!vk_queue)
      return VK_ERROR_INITIALIZATION_FAILED;

   VK_FROM_HANDLE(radv_queue, queue, (VkQueue)vk_queue);
   struct radv_device *device = radv_queue_device(queue);
   VkResult result = VK_ERROR_INITIALIZATION_FAILED;

   if (!queue->bindable)
      return VK_ERROR_INITIALIZATION_FAILED;
   if (vk_device_is_lost(&device->vk))
      return VK_ERROR_DEVICE_LOST;
   /* A bound queue submits only in the call that submits. */
   if (queue->vk.submit.mode != VK_QUEUE_SUBMIT_MODE_IMMEDIATE)
      return VK_ERROR_FEATURE_NOT_PRESENT;

   vk_queue_lock(&queue->vk);
   if (!queue->bound) {
      result = device->ws->ctx_bind(queue->hw_ctx, radv_queue_ring(queue), cookie);
      queue->bound = result == VK_SUCCESS;
   }
   vk_queue_unlock(&queue->vk);
   return result;
}

VKAPI_ATTR VkResult VKAPI_CALL
radv_bc250_set_queue_pipeline_sync(VkQueue _queue, VkBool32 enable)
{
   if (!_queue)
      return VK_ERROR_INITIALIZATION_FAILED;

   VK_FROM_HANDLE(radv_queue, queue, _queue);
   struct radv_device *device = radv_queue_device(queue);
   if (!device || !device->vk.physical || !device->ws)
      return VK_ERROR_INITIALIZATION_FAILED;

   const struct radv_physical_device *pdev = radv_device_physical(device);
   if (vk_queue_is_emulated(&queue->vk))
      return VK_ERROR_FEATURE_NOT_PRESENT;
   if (queue->state.qf != RADV_QUEUE_GENERAL && queue->state.qf != RADV_QUEUE_COMPUTE)
      return VK_ERROR_FEATURE_NOT_PRESENT;

   const enum amd_ip_type ip = radv_queue_family_to_ring(pdev, queue->state.qf);
   if (ip != AMD_IP_GFX && ip != AMD_IP_COMPUTE)
      return VK_ERROR_FEATURE_NOT_PRESENT;

   if (!device->ws->supports_queue_pipeline_sync ||
       !device->ws->supports_queue_pipeline_sync(device->ws, pdev->info.gfx_level))
      return VK_ERROR_FEATURE_NOT_PRESENT;

   vk_queue_lock(&queue->vk);
   queue->bc250_pipeline_sync = (enable != VK_FALSE);
   vk_queue_unlock(&queue->vk);
   return VK_SUCCESS;
}

int32_t
radv_bc250_unbind_queue(void *vk_queue)
{
   if (!vk_queue)
      return VK_ERROR_INITIALIZATION_FAILED;

   VK_FROM_HANDLE(radv_queue, queue, (VkQueue)vk_queue);
   struct radv_device *device = radv_queue_device(queue);
   VkResult result = VK_ERROR_INITIALIZATION_FAILED;

   if (!queue->bindable)
      return VK_ERROR_INITIALIZATION_FAILED;

   vk_queue_lock(&queue->vk);
   if (queue->bound) {
      /* Releases the queue's objects once its work retired. Otherwise, or
       * when the host fails to destroy one, the context keeps what it could
       * not release, and the queue is never bound again. */
      result = device->ws->ctx_unbind(queue->hw_ctx);
      queue->bound = false;
      if (result == VK_ERROR_DEVICE_LOST)
         vk_queue_set_lost(&queue->vk, "queue unbound before its last submission retired");
   }
   vk_queue_unlock(&queue->vk);
   return result;
}

VKAPI_ATTR VkResult VKAPI_CALL
radv_QueueWaitIdle(VkQueue _queue)
{
   VK_FROM_HANDLE(radv_queue, queue, _queue);

   /* An unbound queue has nothing in flight: unbinding retired its last
    * submission, or else lost the queue, and it cannot submit again before
    * the next bind. Waiting
    * the common way would itself be a submission. vkDeviceWaitIdle comes
    * here for every queue of the device, bound or not. */
   if (radv_queue_is_unbound(queue))
      return vk_device_is_lost(&radv_queue_device(queue)->vk) ? VK_ERROR_DEVICE_LOST : VK_SUCCESS;

   const VkResult result = vk_common_QueueWaitIdle(_queue);
   /* BD-119: a process that submits the witnessed draw and then only waits would otherwise hear the
    * verdict at device destruction. Reading the phase word here costs one load. */
   radv_bc250_task_witness_poll(radv_queue_device(queue), "queue wait idle");
   return result;
}

enum amd_ip_type
radv_queue_ring(const struct radv_queue *queue)
{
   struct radv_device *device = radv_queue_device(queue);
   const struct radv_physical_device *pdev = radv_device_physical(device);
   return radv_queue_family_to_ring(pdev, queue->state.qf);
}

enum amd_ip_type
radv_queue_family_to_ring(const struct radv_physical_device *pdev, enum radv_queue_family f)
{
   switch (f) {
   case RADV_QUEUE_GENERAL:
      return AMD_IP_GFX;
   case RADV_QUEUE_COMPUTE:
      return AMD_IP_COMPUTE;
   case RADV_QUEUE_TRANSFER:
      return AMD_IP_SDMA;
   case RADV_QUEUE_SPARSE:
      /* The WDDM companion attaches to a separately owned graphics context.
       * Linux sparse queues have no hardware ring and never reach this path. */
      assert(pdev->ws->buffer_virtual_bind_end);
      return AMD_IP_GFX;
   case RADV_QUEUE_VIDEO_DEC:
      return pdev->vid_decode_ip;
   case RADV_QUEUE_VIDEO_ENC:
      return AMD_IP_VCN_ENC;
   default:
      UNREACHABLE("Unknown queue family");
   }
}
