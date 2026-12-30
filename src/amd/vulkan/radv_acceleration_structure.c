/*
 * Copyright © 2021 Bas Nieuwenhuizen
 *
 * SPDX-License-Identifier: MIT
 */
/* Changes for Nagi (amdgpu-wddm): Copyright (c) 2026 D-Ogi. PolyForm Noncommercial License 1.0.0, see NOTICE. */

#include "meta/radv_meta.h"
#include "nir/radv_meta_nir.h"
#include "radv_buffer.h"
#include "radv_cs.h"
#include "radv_entrypoints.h"
#include "radv_rtas_tools_vis.h"
#include "radv_tracepoints.h"
#include "ac_cmdbuf_cp.h"

#include "bvh/bvh_defines.h"

#include "vk_acceleration_structure.h"
#include "vk_common_entrypoints.h"
#include "vk_shader_module.h"

#include "nir_builder.h"

static const uint32_t copy_addrs_spv[] = {
#include "bvh/copy_addrs.spv.h"
};

static const uint32_t copy_spv[] = {
#include "bvh/copy.spv.h"
};

static const uint32_t encode_spv[] = {
#include "bvh/encode.spv.h"
};

static const uint32_t encode_gfx12_spv[] = {
#include "bvh/encode_gfx12.spv.h"
};

static const uint32_t encode_triangles_gfx12_spv[] = {
#include "bvh/encode_triangles_gfx12.spv.h"
};

static const uint32_t header_spv[] = {
#include "bvh/header.spv.h"
};

static const uint32_t update_spv[] = {
#include "bvh/update.spv.h"
};

static const uint32_t update_gfx12_spv[] = {
#include "bvh/update_gfx12.spv.h"
};

static const uint32_t leaf_spv[] = {
#include "bvh/radv_leaf.spv.h"
};

static const uint32_t micromap_global_prefix_sum_spv[] = {
#include "bvh/micromap_global_prefix_sum.spv.h"
};

static const uint32_t micromap_local_prefix_sum_spv[] = {
#include "bvh/micromap_local_prefix_sum.spv.h"
};

static const uint32_t micromap_transcode_spv[] = {
#include "bvh/micromap_transcode.spv.h"
};

static const uint32_t tools_decode_spv[] = {
#include "bvh/tools_decode.spv.h"
};

struct micromap_layout {
   uint32_t triangle_count;

   uint32_t data_offset;
   uint32_t data_size;

   uint32_t size;

   /* scratch */
   uint32_t prefix_sum_partition_count;
   uint32_t prefix_sum_partitions_offset;
   uint32_t local_prefix_sum_offset;
   uint32_t scratch_size;
};

static struct micromap_layout
get_micromap_layout(const VkAccelerationStructureBuildGeometryInfoKHR *build_info)
{
   struct micromap_layout layout = {0};

   layout.data_offset = sizeof(struct radv_accel_struct_header);

   for (uint32_t i = 0; i < build_info->geometryCount; i++) {
      const VkAccelerationStructureGeometryKHR *geometry =
         build_info->pGeometries ? &build_info->pGeometries[i] : build_info->ppGeometries[i];
      const VkAccelerationStructureGeometryMicromapDataKHR *micromap_data =
         vk_find_struct_const(geometry->pNext, ACCELERATION_STRUCTURE_GEOMETRY_MICROMAP_DATA_KHR);
      for (uint32_t j = 0; j < micromap_data->usageCountsCount; j++) {
         const VkMicromapUsageKHR *usage;
         if (micromap_data->pUsageCounts)
            usage = micromap_data->pUsageCounts + j;
         else
            usage = micromap_data->ppUsageCounts[j];

         layout.triangle_count += usage->count;
         layout.data_offset += usage->count * sizeof(struct radv_micromap_triangle_header);

         uint32_t subtriangle_count = 1u << (usage->subdivisionLevel * 2);
         /* Always use 4-state opacity to avoid divergence during traversal. */
         layout.data_size += usage->count * MAX2(DIV_ROUND_UP(subtriangle_count * 2, 8), sizeof(uint32_t));
      }
   }

   layout.size = align(layout.data_offset + layout.data_size, 16);

   layout.prefix_sum_partition_count = DIV_ROUND_UP(layout.triangle_count, 64);

   uint32_t offset = 0;

   layout.prefix_sum_partitions_offset = offset;
   offset += sizeof(struct radv_micromap_prefix_sum_partition) * layout.prefix_sum_partition_count;

   layout.local_prefix_sum_offset = offset;
   offset += sizeof(uint32_t) * layout.triangle_count;

   layout.scratch_size = offset;

   return layout;
}

struct acceleration_structure_layout {
   uint32_t geometry_info_offset;
   uint32_t leaf_node_offsets_offset;
   uint32_t bvh_offset;
   uint32_t leaf_nodes_offset;
   uint32_t internal_nodes_offset;
   uint32_t size;
};

struct update_scratch_layout {
   uint32_t geometry_data_offset;
   uint32_t bounds_offsets;
   uint32_t internal_ready_count_offset;
   uint32_t size;
};

static inline bool
radv_is_micromap_build(const struct vk_acceleration_structure_build_state *state)
{
   return state->build_info->type == VK_ACCELERATION_STRUCTURE_TYPE_OPACITY_MICROMAP_KHR;
}

static void
radv_get_acceleration_structure_layout(struct radv_device *device,
                                       const struct vk_acceleration_structure_build_state *state,
                                       struct acceleration_structure_layout *accel_struct)
{
   const struct radv_physical_device *pdev = radv_device_physical(device);

   assert(!radv_is_micromap_build(state));

   memset(accel_struct, 0, sizeof(*accel_struct));

   uint32_t internal_node_max_child_count = radv_use_bvh8(pdev) ? 8 : 4;
   /* There are no internal nodes with only one child node except the root node which does't matter here. */
   uint32_t last_internal_node_min_child_count = 2;
   /* With pair compression on GFX12, internal nodes with two triangles are always collapsed so they don't exist. the
    * minimum child count therefore has to be 3.
    */
   if (state->config.build_flags & (RADV_BUILD_FLAG_PAIR_COMPRESS_TRIANGLES | RADV_BUILD_FLAG_BATCH_COMPRESS_TRIANGLES))
      last_internal_node_min_child_count = 3;

   /* See CalcAccelStructInternalNodeCount (gpurt). */
   uint32_t internal_count = (state->leaf_node_count * internal_node_max_child_count) /
                                (last_internal_node_min_child_count * (internal_node_max_child_count - 1)) +
                             1;

   VkGeometryTypeKHR geometry_type = vk_get_as_geometry_type(state->build_info);

   uint32_t bvh_leaf_size;
   if (radv_use_bvh8(pdev)) {
      switch (geometry_type) {
      case VK_GEOMETRY_TYPE_TRIANGLES_KHR:
         bvh_leaf_size = sizeof(struct radv_gfx12_primitive_node);
         break;
      case VK_GEOMETRY_TYPE_AABBS_KHR:
         bvh_leaf_size = sizeof(struct radv_gfx12_primitive_node);
         break;
      case VK_GEOMETRY_TYPE_INSTANCES_KHR:
         bvh_leaf_size = sizeof(struct radv_gfx12_instance_node) + sizeof(struct radv_gfx12_instance_node_user_data);
         break;
      default:
         UNREACHABLE("Unknown VkGeometryTypeKHR");
      }
   } else {
      switch (geometry_type) {
      case VK_GEOMETRY_TYPE_TRIANGLES_KHR:
         bvh_leaf_size = sizeof(struct radv_bvh_triangle_node);
         break;
      case VK_GEOMETRY_TYPE_AABBS_KHR:
         bvh_leaf_size = sizeof(struct radv_bvh_aabb_node);
         break;
      case VK_GEOMETRY_TYPE_INSTANCES_KHR:
         bvh_leaf_size = sizeof(struct radv_bvh_instance_node);
         break;
      default:
         UNREACHABLE("Unknown VkGeometryTypeKHR");
      }
   }

   uint32_t internal_node_size =
      radv_use_bvh8(pdev) ? sizeof(struct radv_gfx12_box_node) : sizeof(struct radv_bvh_box32_node);

   uint32_t hw_leaf_node_count = state->leaf_node_count;
   if (state->config.build_flags & RADV_BUILD_FLAG_BATCH_COMPRESS_TRIANGLES)
      hw_leaf_node_count = DIV_ROUND_UP(hw_leaf_node_count, 2);

   uint64_t bvh_size = bvh_leaf_size * hw_leaf_node_count + internal_node_size * internal_count;
   uint32_t offset = 0;
   if (state->config.build_flags & RADV_BUILD_FLAG_BVH8)
      offset += sizeof(struct radv_accel_struct_header_gfx12);
   else
      offset += sizeof(struct radv_accel_struct_header);

   if (device->rra_trace.accel_structs ||
       state->build_info->type != VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR) {
      accel_struct->geometry_info_offset = offset;
      offset += sizeof(struct radv_accel_struct_geometry_info) * state->build_info->geometryCount;
   }

   /* On GFX12, we need additional space for leaf node offsets since they do not have the same
    * order as the application provided data.
    */
   accel_struct->leaf_node_offsets_offset = offset;
   if (state->config.build_flags & RADV_BUILD_FLAG_WRITE_LEAF_NODE_OFFSETS)
      offset += state->leaf_node_count * 4;

   /* Parent links, which have to go directly before bvh_offset as we index them using negative
    * offsets from there. */
   if (!radv_use_bvh8(pdev))
      offset += bvh_size / 64 * 4;

   /* The BVH and hence bvh_offset needs 64 byte alignment for RT nodes. */
   offset = align(offset, radv_use_bvh8(pdev) ? 128 : 64);
   accel_struct->bvh_offset = offset;

   /* root node */
   offset += internal_node_size;

   if (!(state->config.build_flags & RADV_BUILD_FLAG_BATCH_COMPRESS_TRIANGLES)) {
      accel_struct->leaf_nodes_offset = offset;
      offset += bvh_leaf_size * hw_leaf_node_count;
   }

   accel_struct->internal_nodes_offset = offset;
   /* Factor out the root node. */
   offset += internal_node_size * (internal_count - 1);
   if (state->config.build_flags & RADV_BUILD_FLAG_BATCH_COMPRESS_TRIANGLES)
      offset += bvh_leaf_size * hw_leaf_node_count;

   accel_struct->size = offset;
}

static void
radv_get_update_scratch_layout(struct radv_device *device, const struct vk_acceleration_structure_build_state *state,
                               struct update_scratch_layout *scratch)
{
   const struct radv_physical_device *pdev = radv_device_physical(device);
   uint32_t offset = 0;

   memset(scratch, 0, sizeof(*scratch));

   if (radv_use_bvh8(pdev)) {
      scratch->geometry_data_offset = offset;
      offset += sizeof(struct vk_bvh_geometry_data) * state->build_info->geometryCount;

      scratch->bounds_offsets = offset;
      offset += sizeof(vk_aabb) * state->internal_node_count;
   }

   scratch->internal_ready_count_offset = offset;
   offset += sizeof(uint32_t) * state->internal_node_count;

   scratch->size = offset;
}

VKAPI_ATTR void VKAPI_CALL
radv_GetAccelerationStructureBuildSizesKHR(VkDevice _device, VkAccelerationStructureBuildTypeKHR buildType,
                                           const VkAccelerationStructureBuildGeometryInfoKHR *pBuildInfo,
                                           const uint32_t *pMaxPrimitiveCounts,
                                           VkAccelerationStructureBuildSizesInfoKHR *pSizeInfo)
{
   VK_FROM_HANDLE(radv_device, device, _device);

   STATIC_ASSERT(sizeof(struct radv_bvh_triangle_node) == 64);
   STATIC_ASSERT(sizeof(struct radv_bvh_aabb_node) == 64);
   STATIC_ASSERT(sizeof(struct radv_bvh_instance_node) == 128);
   STATIC_ASSERT(sizeof(struct radv_bvh_box16_node) == 64);
   STATIC_ASSERT(sizeof(struct radv_bvh_box32_node) == 128);
   STATIC_ASSERT(sizeof(struct radv_gfx12_box_node) == RADV_GFX12_BVH_NODE_SIZE);
   STATIC_ASSERT(sizeof(struct radv_gfx12_primitive_node) == RADV_GFX12_BVH_NODE_SIZE);
   STATIC_ASSERT(sizeof(struct radv_gfx12_instance_node) == RADV_GFX12_BVH_NODE_SIZE);
   STATIC_ASSERT(sizeof(struct radv_gfx12_instance_node_user_data) == RADV_GFX12_BVH_NODE_SIZE);
   STATIC_ASSERT(sizeof(struct radv_accel_struct_geometry_info) == 16);
   STATIC_ASSERT(sizeof(struct radv_accel_struct_header) == 152);
   STATIC_ASSERT(sizeof(struct radv_accel_struct_header_gfx12) == 216);
   STATIC_ASSERT(offsetof(struct radv_accel_struct_header, tools_visualization_size) == 120);
   STATIC_ASSERT(sizeof(struct radv_header_init_data) == 64);
   STATIC_ASSERT(sizeof(struct tools_decode_args) == 24);

   if (pBuildInfo->type == VK_ACCELERATION_STRUCTURE_TYPE_OPACITY_MICROMAP_KHR) {
      struct micromap_layout layout = get_micromap_layout(pBuildInfo);
      pSizeInfo->accelerationStructureSize = layout.size;
      pSizeInfo->buildScratchSize = layout.scratch_size;
      pSizeInfo->updateScratchSize = 0;
   } else {
      vk_get_as_build_sizes(_device, buildType, pBuildInfo, pMaxPrimitiveCounts, pSizeInfo,
                            &device->meta_state.accel_struct_build.build_args);
   }
}

static VkDeviceSize
radv_get_as_size(VkDevice _device, const struct vk_acceleration_structure_build_state *state)
{
   VK_FROM_HANDLE(radv_device, device, _device);

   struct acceleration_structure_layout accel_struct;
   radv_get_acceleration_structure_layout(device, state, &accel_struct);
   return accel_struct.size;
}

static uint32_t
radv_get_triangle_batches_size(const struct vk_acceleration_structure_build_state *state)
{
   return state->leaf_node_count * sizeof(struct radv_triangle_encode_task);
}

static VkDeviceSize
radv_get_encode_scratch_size(VkDevice _device, const struct vk_acceleration_structure_build_state *state)
{
   if (state->config.build_flags & RADV_BUILD_FLAG_BATCH_COMPRESS_TRIANGLES) {
      uint32_t retry_batch_indices_size = state->leaf_node_count * sizeof(uint32_t);
      return radv_get_triangle_batches_size(state) + retry_batch_indices_size;
   }

   return 0;
}

static VkDeviceSize
radv_get_update_scratch_size(VkDevice _device, const struct vk_acceleration_structure_build_state *state)
{
   VK_FROM_HANDLE(radv_device, device, _device);

   struct update_scratch_layout scratch;
   radv_get_update_scratch_layout(device, state, &scratch);
   return scratch.size;
}

static uint32_t
radv_default_build_flags(const struct radv_physical_device *pdev)
{
   uint32_t flags = 0;
   if (radv_use_bvh8(pdev))
      flags |= RADV_BUILD_FLAG_BVH8;
   if (!radv_emulate_rt(pdev)) {
      /* gfx11 box intersection tests can return garbage with infs and non-standard box sorting */
      if (pdev->info.gfx_level == GFX11)
         flags |= RADV_BUILD_FLAG_NO_INFS;
      if (pdev->info.gfx_level >= GFX11)
         flags |= VK_BUILD_FLAG_PROPAGATE_CULL_FLAGS;
   }

   return flags;
}

static void
radv_get_build_config(VkDevice _device, struct vk_acceleration_structure_build_state *state)
{
   VK_FROM_HANDLE(radv_device, device, _device);
   struct radv_physical_device *pdev = radv_device_physical(device);

   VkGeometryTypeKHR geometry_type = vk_get_as_geometry_type(state->build_info);

   if (state->build_info->type == VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR) {
      /* BD-102 diagnostic switch: BC250_BVH_BUILD=lbvh keeps the LBVH builder
       * the common runtime selected, so that a top-level build does not reach
       * HPLOC's device-wide spin barrier either. The 64-bit morton keys are
       * independent of the internal builder and stay as they are.
       */
      if (!vk_acceleration_structure_force_lbvh())
         state->config.internal_type = VK_INTERNAL_BUILD_TYPE_HPLOC;
      state->config.u64_keys = true;
   }

   state->config.build_flags = radv_default_build_flags(pdev);
   if (radv_use_bvh8(pdev)) {
      /*
       * Leaf nodes are not written in the order provided by the application when BVH8 encoding is used.
       * The proper order leaf nodes is used...
       *    1. When fetching vertex positions for triangles.
       *    2. When applying/writing BLAS pointers during TLAS deserialization/serialization. The type
       *       compared to VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR to handle the
       *       VK_ACCELERATION_STRUCTURE_TYPE_GENERIC_KHR case when the application queries the
       *       acceleration structure size.
       */
      if ((state->build_info->flags & VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_DATA_ACCESS_BIT_KHR) ||
          state->build_info->type != VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR)
         state->config.build_flags |= RADV_BUILD_FLAG_WRITE_LEAF_NODE_OFFSETS;

      if (!(state->build_info->flags & VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_DATA_ACCESS_BIT_KHR) &&
          geometry_type == VK_GEOMETRY_TYPE_TRIANGLES_KHR) {
         if (state->build_info->flags & VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR)
            state->config.build_flags |= RADV_BUILD_FLAG_PAIR_COMPRESS_TRIANGLES;
         else
            state->config.build_flags |= RADV_BUILD_FLAG_BATCH_COMPRESS_TRIANGLES;
      }
   } else if (!radv_emulate_rt(pdev)) {
      if (!(state->build_info->flags & VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR))
         state->config.build_flags |= RADV_BUILD_FLAG_USE_BOX16;
   }

   /* Build flags for updates. They can be set unconditionally because passes filter out unused build flags. */
   if (state->build_info->srcAccelerationStructure == state->build_info->dstAccelerationStructure)
      state->config.build_flags |= RADV_BUILD_FLAG_UPDATE_IN_PLACE;

   if (state->build_info->geometryCount == 1)
      state->config.build_flags |= RADV_BUILD_FLAG_UPDATE_SINGLE_GEOMETRY;
}

static void
radv_bvh_build_bind_pipeline(VkCommandBuffer commandBuffer, enum radv_meta_object_key_type type, const uint32_t *spirv,
                             uint32_t spirv_size, uint32_t push_constants_size, uint32_t flags)
{
   VK_FROM_HANDLE(radv_cmd_buffer, cmd_buffer, commandBuffer);
   struct radv_device *device = radv_cmd_buffer_device(cmd_buffer);

   VkPipeline pipeline;
   VkResult result = vk_get_bvh_build_pipeline_spv(
      &device->vk, &device->meta_state.device, (enum vk_meta_object_key_type)type, spirv, spirv_size,
      push_constants_size, &device->meta_state.accel_struct_build.build_args, flags, &pipeline, false);

   if (result != VK_SUCCESS) {
      vk_command_buffer_set_error(&cmd_buffer->vk, result);
      return;
   }

   device->vk.dispatch_table.CmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
}

static void
radv_bvh_build_set_args(VkCommandBuffer commandBuffer, const void *args, uint32_t size)
{
   VK_FROM_HANDLE(radv_cmd_buffer, cmd_buffer, commandBuffer);
   struct radv_device *device = radv_cmd_buffer_device(cmd_buffer);

   VkPipelineLayout layout;
   vk_get_bvh_build_pipeline_layout(&device->vk, &device->meta_state.device, size, &layout);

   const VkPushConstantsInfo pc_info = {
      .sType = VK_STRUCTURE_TYPE_PUSH_CONSTANTS_INFO,
      .layout = layout,
      .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
      .offset = 0,
      .size = size,
      .pValues = args,
   };

   radv_CmdPushConstants2(commandBuffer, &pc_info);
}

struct radv_update_memory_batch {
   uint32_t dword_count;
   uint32_t update_count;
   void *data;
   uint64_t src_addr;
   bool use_cpdma;
};

static void
radv_update_memory_batch_init(struct radv_update_memory_batch *batch, struct radv_cmd_buffer *cmd_buffer, uint32_t size,
                              uint32_t count)
{
   memset(batch, 0, sizeof(struct radv_update_memory_batch));

   assert(!(size & 0x3));
   batch->dword_count = size / 4;

   batch->update_count = count;

   if (count == 0) {
      batch->use_cpdma = true;
      return;
   }

   batch->use_cpdma = size * count < RADV_BUFFER_UPDATE_THRESHOLD;
   if (batch->use_cpdma)
      return;

   if (!radv_cmd_buffer_upload_alloc(cmd_buffer, (align(size, sizeof(uint64_t)) + sizeof(uint64_t)) * count,
                                     sizeof(uint64_t), &batch->src_addr, &batch->data))
      vk_command_buffer_set_error(&cmd_buffer->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
}

static void
radv_update_memory_batch_add(struct radv_update_memory_batch *batch, struct radv_cmd_buffer *cmd_buffer,
                             uint64_t dst_addr, void *data, uint32_t count)
{
   if (batch->use_cpdma) {
      radv_update_memory(cmd_buffer, dst_addr, count * batch->dword_count * sizeof(uint32_t), data,
                         VK_ADDRESS_COPY_DEVICE_LOCAL_BIT_KHR);
      return;
   }

   uint32_t update_size = batch->dword_count * sizeof(uint32_t);

   uint8_t *src = data;
   for (uint32_t i = 0; i < count; i++) {
      uint8_t *dst = batch->data;

      *((uint64_t *)dst) = dst_addr;
      dst += sizeof(uint64_t);

      memcpy(dst, src, update_size);
      dst += align(update_size, sizeof(uint64_t));

      batch->data = dst;

      dst_addr += update_size;
      src += update_size;
   }
}

struct radv_update_memory_key {
   enum radv_meta_object_key_type type;
   uint32_t dword_count;
};

static VkResult
radv_get_update_memory_pipeline(struct radv_device *device, uint32_t dword_count, VkPipeline *pipeline_out,
                                VkPipelineLayout *layout_out)
{
   struct radv_update_memory_key key;
   VkResult result;

   memset(&key, 0, sizeof(key));
   key.type = RADV_META_OBJECT_KEY_UPDATE_MEMORY_BATCH;
   key.dword_count = dword_count;

   const VkPushConstantRange pc_range = {
      .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
      .size = sizeof(uint64_t),
   };

   result = vk_meta_get_pipeline_layout(&device->vk, &device->meta_state.device, NULL, &pc_range, &key.type,
                                        sizeof(key.type), layout_out);
   if (result != VK_SUCCESS)
      return result;

   VkPipeline pipeline_from_cache = vk_meta_lookup_pipeline(&device->meta_state.device, &key, sizeof(key));
   if (pipeline_from_cache != VK_NULL_HANDLE) {
      *pipeline_out = pipeline_from_cache;
      return VK_SUCCESS;
   }

   nir_builder _b = radv_meta_nir_init_shader(MESA_SHADER_COMPUTE, "update_memory_batch(dword_count=%u)", dword_count);
   nir_builder *b = &_b;
   b->shader->info.workgroup_size[0] = 64;

   nir_def *invocation_index = radv_meta_nir_get_global_ids(b, 1);
   nir_def *params_addr = nir_load_push_constant(b, 1, 64, nir_imm_int(b, 0), .range = sizeof(uint64_t));
   uint32_t stride = align(dword_count * sizeof(uint32_t), sizeof(uint64_t)) + sizeof(uint64_t);
   params_addr = nir_iadd(b, params_addr, nir_u2u64(b, nir_imul_imm(b, invocation_index, stride)));

   nir_def *dst_addr = nir_load_global(b, 1, 64, params_addr, .align_mul = sizeof(uint64_t),
                                       .access = ACCESS_CAN_REORDER | ACCESS_NON_WRITEABLE);

   for (uint32_t i = 0; i < dword_count; i++) {
      nir_def *data =
         nir_load_global(b, 1, 32, nir_iadd_imm(b, params_addr, sizeof(uint64_t) + i * sizeof(uint32_t)),
                         .align_mul = sizeof(uint32_t), .access = ACCESS_CAN_REORDER | ACCESS_NON_WRITEABLE);
      nir_store_global(b, data, nir_iadd_imm(b, dst_addr, i * sizeof(uint32_t)), .align_mul = sizeof(uint32_t),
                       .access = ACCESS_CAN_REORDER | ACCESS_NON_READABLE);
   }

   const VkPipelineShaderStageCreateInfo stage_info = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
      .stage = VK_SHADER_STAGE_COMPUTE_BIT,
      .module = vk_shader_module_handle_from_nir(b->shader),
      .pName = "main",
      .pSpecializationInfo = NULL,
   };

   const VkComputePipelineCreateInfo pipeline_info = {
      .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
      .stage = stage_info,
      .flags = 0,
      .layout = *layout_out,
   };

   result = vk_meta_create_compute_pipeline(&device->vk, &device->meta_state.device, &pipeline_info, &key, sizeof(key),
                                            pipeline_out);

   ralloc_free(b->shader);
   return result;
}

static void
radv_update_memory_batch_finish(struct radv_update_memory_batch *batch, struct radv_cmd_buffer *cmd_buffer)
{
   if (!batch->update_count || batch->use_cpdma)
      return;

   struct radv_device *device = radv_cmd_buffer_device(cmd_buffer);

   VkPipeline pipeline;
   VkPipelineLayout layout;
   VkResult result = radv_get_update_memory_pipeline(device, batch->dword_count, &pipeline, &layout);
   if (result != VK_SUCCESS) {
      vk_command_buffer_set_error(&cmd_buffer->vk, result);
      return;
   }

   radv_meta_bind_compute_pipeline(cmd_buffer, pipeline);

   radv_meta_push_constants(cmd_buffer, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(uint64_t), &batch->src_addr);

   radv_unaligned_dispatch(cmd_buffer, batch->update_count, 1, 1);
}

static void
radv_init_scratch(VkCommandBuffer commandBuffer, const struct vk_acceleration_structure_build_state *states,
                  uint32_t build_count)
{
   VK_FROM_HANDLE(radv_cmd_buffer, cmd_buffer, commandBuffer);
   struct radv_device *device = radv_cmd_buffer_device(cmd_buffer);
   const struct radv_physical_device *pdev = radv_device_physical(device);

   bool has_update = false;
   for (uint32_t i = 0; i < build_count; i++) {
      const struct vk_acceleration_structure_build_state *state = &states[i];
      if (radv_is_micromap_build(state))
         continue;
      if (state->config.internal_type != VK_INTERNAL_BUILD_TYPE_UPDATE)
         continue;

      has_update = true;
      uint64_t scratch = state->build_info->scratchData.deviceAddress;

      struct update_scratch_layout layout;
      radv_get_update_scratch_layout(device, state, &layout);

      /* Prepare ready counts for internal nodes */
      radv_fill_memory(cmd_buffer, scratch + layout.internal_ready_count_offset,
                       layout.size - layout.internal_ready_count_offset, 0x0, VK_ADDRESS_COPY_DEVICE_LOCAL_BIT_KHR,
                       false);
   }

   uint32_t total_header_update_count = 0;
   uint32_t total_geometry_update_count = 0;
   for (uint32_t i = 0; i < build_count; i++) {
      const struct vk_acceleration_structure_build_state *state = &states[i];
      if (radv_is_micromap_build(state))
         continue;
      if (state->config.internal_type != VK_INTERNAL_BUILD_TYPE_UPDATE) {
         total_header_update_count++;
         continue;
      }

      /* geometryCount == 1 passes the data as push constant. */
      if (radv_use_bvh8(pdev) && !(state->config.build_flags & RADV_BUILD_FLAG_UPDATE_SINGLE_GEOMETRY))
         total_geometry_update_count += state->build_info->geometryCount;
   }

   if (!has_update && total_header_update_count == 0 && total_geometry_update_count == 0)
      return;

   struct radv_update_memory_batch header_batch;
   radv_update_memory_batch_init(&header_batch, cmd_buffer, sizeof(struct vk_ir_header), total_header_update_count);

   struct radv_update_memory_batch geometry_batch;
   radv_update_memory_batch_init(&geometry_batch, cmd_buffer, sizeof(struct vk_bvh_geometry_data),
                                 total_geometry_update_count);

   for (uint32_t i = 0; i < build_count; i++) {
      const struct vk_acceleration_structure_build_state *state = &states[i];
      if (radv_is_micromap_build(state))
         continue;
      if (state->config.internal_type != VK_INTERNAL_BUILD_TYPE_UPDATE)
         continue;

      /* geometryCount == 1 passes the data as push constant. */
      if (radv_use_bvh8(pdev) && !(state->config.build_flags & RADV_BUILD_FLAG_UPDATE_SINGLE_GEOMETRY)) {
         uint64_t scratch = state->build_info->scratchData.deviceAddress;

         struct update_scratch_layout layout;
         radv_get_update_scratch_layout(device, state, &layout);

         uint32_t data_size = sizeof(struct vk_bvh_geometry_data) * state->build_info->geometryCount;
         struct vk_bvh_geometry_data *data = malloc(data_size);
         if (!data) {
            vk_command_buffer_set_error(&cmd_buffer->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
            return;
         }

         uint32_t first_id = 0;
         for (uint32_t j = 0; j < state->build_info->geometryCount; j++) {
            const VkAccelerationStructureGeometryKHR *geom =
               state->build_info->pGeometries ? &state->build_info->pGeometries[j] : state->build_info->ppGeometries[j];

            const VkAccelerationStructureBuildRangeInfoKHR *build_range_info = &state->build_range_infos[j];

            data[j] = vk_fill_geometry_data(state->build_info->type, first_id, j, geom, build_range_info);

            first_id += build_range_info->primitiveCount;
         }

         radv_update_memory_batch_add(&geometry_batch, cmd_buffer, scratch + layout.geometry_data_offset, data,
                                      state->build_info->geometryCount);
         free(data);
      }
   }

   uint32_t fill_flush_bits = 0;
   for (uint32_t i = 0; i < build_count; i++) {
      const struct vk_acceleration_structure_build_state *state = &states[i];
      if (radv_is_micromap_build(state))
         continue;
      if (state->config.internal_type != VK_INTERNAL_BUILD_TYPE_UPDATE) {
         struct vk_ir_header header = VK_IR_HEADER_INIT;

         struct acceleration_structure_layout layout;
         radv_get_acceleration_structure_layout(device, state, &layout);

         header.dst_node_offset = layout.internal_nodes_offset - layout.bvh_offset;

         if (state->config.build_flags & RADV_BUILD_FLAG_BVH8) {
            header.dst_leaf_node_offset = layout.leaf_nodes_offset - layout.bvh_offset;
            header.driver_internal[RADV_IR_HEADER_ENCODE_TRIANGLES_INVOCATIONS_X] = 0;
            header.driver_internal[RADV_IR_HEADER_ENCODE_TRIANGLES_INVOCATIONS_Y] = 1;
            header.driver_internal[RADV_IR_HEADER_ENCODE_TRIANGLES_INVOCATIONS_Z] = 1;
            header.driver_internal[RADV_IR_HEADER_ENCODE_TRIANGLES_RETRY_INVOCATIONS_X] = 0;
            header.driver_internal[RADV_IR_HEADER_ENCODE_TRIANGLES_RETRY_INVOCATIONS_Y] = 1;
            header.driver_internal[RADV_IR_HEADER_ENCODE_TRIANGLES_RETRY_INVOCATIONS_Z] = 1;

            /* Pre-fill TLAS leaf_node_offsets with 0xffffffff so inactive instances are distinguishable
             * during TOOLS_VISUALIZATION decode and serialization.
             */
            if ((state->config.build_flags & RADV_BUILD_FLAG_WRITE_LEAF_NODE_OFFSETS) &&
                state->build_info->type == VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR &&
                state->leaf_node_count > 0) {
               VK_FROM_HANDLE(vk_acceleration_structure, dst, state->build_info->dstAccelerationStructure);
               fill_flush_bits |= radv_fill_memory(
                  cmd_buffer, vk_acceleration_structure_get_va(dst) + layout.leaf_node_offsets_offset,
                  state->leaf_node_count * sizeof(uint32_t), 0xffffffffu, VK_ADDRESS_COPY_DEVICE_LOCAL_BIT_KHR, false);
            }
         }

         radv_update_memory_batch_add(&header_batch, cmd_buffer,
                                      state->build_info->scratchData.deviceAddress + state->scratch.header_offset,
                                      &header, 1);
      }
   }

   radv_update_memory_batch_finish(&geometry_batch, cmd_buffer);
   radv_update_memory_batch_finish(&header_batch, cmd_buffer);

   cmd_buffer->state.flush_bits |= fill_flush_bits | AC_BARRIER_SYNC_CP_DMA;

   if (pdev->info.cp_sdma_ge_use_system_memory_scope ||
       (cmd_buffer->state.xfer_l2_inv && radv_barrier_track(device)))
      cmd_buffer->state.flush_bits |= AC_BARRIER_INV_L2;

   /* Only wait for header init since updates always sync compute. */
   if (!header_batch.use_cpdma || fill_flush_bits)
      vk_bvh_build_barrier_compute_to_compute(commandBuffer, false);
}

static VkResult
radv_update_as(VkCommandBuffer commandBuffer, struct vk_device *vk_device, struct vk_meta_device *meta,
               const struct vk_acceleration_structure_build_args *args,
               struct vk_acceleration_structure_build_state *states, uint32_t build_count, uint32_t build_flags)
{
   VK_FROM_HANDLE(radv_cmd_buffer, cmd_buffer, commandBuffer);
   struct radv_device *device = radv_cmd_buffer_device(cmd_buffer);

   if (args->emit_markers) {
      vk_accel_struct_cmd_begin_debug_marker_formatted(commandBuffer, "update_as(build_flags=0x%x)", build_flags);
      radv_utrace_begin_update_as(cmd_buffer, build_flags);
   }

   radv_bvh_build_bind_pipeline(commandBuffer, RADV_META_OBJECT_KEY_BVH_UPDATE, update_spv, sizeof(update_spv),
                                sizeof(struct update_args), build_flags);

   for (uint32_t i = 0; i < build_count; i++) {
      struct vk_acceleration_structure_build_state *state = &states[i];
      if (radv_is_micromap_build(state))
         continue;
      if (state->config.internal_type != VK_INTERNAL_BUILD_TYPE_UPDATE)
         continue;
      if ((state->config.build_flags & RADV_UPDATE_BUILD_FLAGS) != build_flags)
         continue;

      VK_FROM_HANDLE(vk_acceleration_structure, src, state->build_info->srcAccelerationStructure);
      VK_FROM_HANDLE(vk_acceleration_structure, dst, state->build_info->dstAccelerationStructure);

      struct update_scratch_layout layout;
      radv_get_update_scratch_layout(device, state, &layout);

      struct update_args update_consts = {
         .src = vk_acceleration_structure_get_va(src),
         .dst = vk_acceleration_structure_get_va(dst),
         .internal_ready_count = state->build_info->scratchData.deviceAddress + layout.internal_ready_count_offset,
         .leaf_node_count = state->leaf_node_count,
      };

      uint32_t first_id = 0;
      for (uint32_t j = 0; j < state->build_info->geometryCount; j++) {
         const VkAccelerationStructureGeometryKHR *geom =
            state->build_info->pGeometries ? &state->build_info->pGeometries[j] : state->build_info->ppGeometries[j];

         const VkAccelerationStructureBuildRangeInfoKHR *build_range_info = &state->build_range_infos[j];

         update_consts.geom_data = vk_fill_geometry_data(state->build_info->type, first_id, j, geom, build_range_info);

         radv_bvh_build_set_args(commandBuffer, &update_consts, sizeof(update_consts));

         radv_unaligned_dispatch(cmd_buffer, build_range_info->primitiveCount, 1, 1);

         first_id += build_range_info->primitiveCount;
      }
   }

   if (args->emit_markers) {
      vk_accel_struct_cmd_end_debug_marker(commandBuffer, NULL);
      radv_utrace_end_update_as(cmd_buffer);
   }

   return VK_SUCCESS;
}

static VkResult
radv_update_as_gfx12(VkCommandBuffer commandBuffer, struct vk_device *vk_device, struct vk_meta_device *meta,
                     const struct vk_acceleration_structure_build_args *args,
                     struct vk_acceleration_structure_build_state *states, uint32_t build_count, uint32_t build_flags)
{
   VK_FROM_HANDLE(radv_cmd_buffer, cmd_buffer, commandBuffer);
   struct radv_device *device = radv_cmd_buffer_device(cmd_buffer);

   if (args->emit_markers) {
      vk_accel_struct_cmd_begin_debug_marker_formatted(commandBuffer, "update_as(build_flags=0x%x)", build_flags);
      radv_utrace_begin_update_as(cmd_buffer, build_flags);
   }

   radv_bvh_build_bind_pipeline(commandBuffer, RADV_META_OBJECT_KEY_BVH_UPDATE, update_gfx12_spv,
                                sizeof(update_gfx12_spv), sizeof(struct update_gfx12_args), build_flags);

   for (uint32_t i = 0; i < build_count; i++) {
      struct vk_acceleration_structure_build_state *state = &states[i];
      if (radv_is_micromap_build(state))
         continue;
      if (state->config.internal_type != VK_INTERNAL_BUILD_TYPE_UPDATE)
         continue;
      if ((state->config.build_flags & RADV_UPDATE_GFX12_BUILD_FLAGS) != build_flags)
         continue;

      VK_FROM_HANDLE(vk_acceleration_structure, src, state->build_info->srcAccelerationStructure);
      VK_FROM_HANDLE(vk_acceleration_structure, dst, state->build_info->dstAccelerationStructure);

      struct update_scratch_layout layout;
      radv_get_update_scratch_layout(device, state, &layout);

      struct update_gfx12_args update_consts = {
         .src = vk_acceleration_structure_get_va(src),
         .dst = vk_acceleration_structure_get_va(dst),
         .geom_data = state->build_info->scratchData.deviceAddress + layout.geometry_data_offset,
         .bounds = state->build_info->scratchData.deviceAddress + layout.bounds_offsets,
         .internal_ready_count = state->build_info->scratchData.deviceAddress + layout.internal_ready_count_offset,
         .leaf_node_count = state->leaf_node_count,
      };

      if (build_flags & RADV_BUILD_FLAG_UPDATE_SINGLE_GEOMETRY) {
         const VkAccelerationStructureGeometryKHR *geom =
            state->build_info->pGeometries ? &state->build_info->pGeometries[0] : state->build_info->ppGeometries[0];
         update_consts.geom_data0 =
            vk_fill_geometry_data(state->build_info->type, 0, 0, geom, state->build_range_infos);
      }

      radv_bvh_build_set_args(commandBuffer, &update_consts, sizeof(update_consts));

      struct radv_dispatch_info dispatch = {
         .ordered = true,
         .unaligned = true,
         .indirect_va = vk_acceleration_structure_get_va(src) +
                        offsetof(struct radv_accel_struct_header_gfx12, update_dispatch_size[0]),
      };

      radv_compute_dispatch(cmd_buffer, &dispatch);
   }

   if (args->emit_markers) {
      vk_accel_struct_cmd_end_debug_marker(commandBuffer, NULL);
      radv_utrace_end_update_as(cmd_buffer);
   }

   return VK_SUCCESS;
}

static VkResult
radv_encode_as(VkCommandBuffer commandBuffer, struct vk_device *vk_device, struct vk_meta_device *meta,
               const struct vk_acceleration_structure_build_args *vk_args,
               struct vk_acceleration_structure_build_state *states, uint32_t build_count, uint32_t build_flags)
{
   VK_FROM_HANDLE(radv_cmd_buffer, cmd_buffer, commandBuffer);
   struct radv_device *device = radv_cmd_buffer_device(cmd_buffer);

   if (vk_args->emit_markers) {
      vk_accel_struct_cmd_begin_debug_marker_formatted(commandBuffer, "encode_as(build_flags=0x%x)", build_flags);
      radv_utrace_begin_encode_as(cmd_buffer, build_flags);
   }

   radv_bvh_build_bind_pipeline(commandBuffer, RADV_META_OBJECT_KEY_BVH_ENCODE, encode_spv, sizeof(encode_spv),
                                sizeof(struct encode_args), build_flags);

   for (uint32_t i = 0; i < build_count; i++) {
      struct vk_acceleration_structure_build_state *state = &states[i];
      if (radv_is_micromap_build(state))
         continue;
      if (state->config.internal_type == VK_INTERNAL_BUILD_TYPE_UPDATE)
         continue;
      if ((state->config.build_flags & RADV_ENCODE_BUILD_FLAGS) != build_flags)
         continue;

      VK_FROM_HANDLE(vk_acceleration_structure, dst, state->build_info->dstAccelerationStructure);

      struct acceleration_structure_layout layout;
      radv_get_acceleration_structure_layout(device, state, &layout);

      uint64_t intermediate_header_addr = state->build_info->scratchData.deviceAddress + state->scratch.header_offset;
      uint64_t intermediate_bvh_addr = state->build_info->scratchData.deviceAddress + state->scratch.ir_offset;

      const struct encode_args args = {
         .intermediate_bvh = intermediate_bvh_addr,
         .output_bvh = vk_acceleration_structure_get_va(dst) + layout.bvh_offset,
         .header = intermediate_header_addr,
         .output_bvh_offset = layout.bvh_offset,
         .leaf_node_count = state->leaf_node_count,
         .geometry_type = vk_get_as_geometry_type(state->build_info),
      };
      radv_bvh_build_set_args(commandBuffer, &args, sizeof(args));

      struct radv_dispatch_info dispatch = {
         .unaligned = true,
         .ordered = true,
         .blocks = {MAX2(state->leaf_node_count, 1), 1, 1},
      };

      radv_compute_dispatch(cmd_buffer, &dispatch);
   }

   if (vk_args->emit_markers) {
      vk_accel_struct_cmd_end_debug_marker(commandBuffer, NULL);
      radv_utrace_end_encode_as(cmd_buffer);
   }

   return VK_SUCCESS;
}

static VkResult
radv_encode_as_gfx12(VkCommandBuffer commandBuffer, struct vk_device *vk_device, struct vk_meta_device *meta,
                     const struct vk_acceleration_structure_build_args *vk_args,
                     struct vk_acceleration_structure_build_state *states, uint32_t build_count, uint32_t build_flags)
{
   VK_FROM_HANDLE(radv_cmd_buffer, cmd_buffer, commandBuffer);
   struct radv_device *device = radv_cmd_buffer_device(cmd_buffer);

   if (vk_args->emit_markers) {
      vk_accel_struct_cmd_begin_debug_marker_formatted(commandBuffer, "encode_as(build_flags=0x%x)", build_flags);
      radv_utrace_begin_encode_as(cmd_buffer, build_flags);
   }

   radv_bvh_build_bind_pipeline(commandBuffer, RADV_META_OBJECT_KEY_BVH_ENCODE, encode_gfx12_spv,
                                sizeof(encode_gfx12_spv), sizeof(struct encode_gfx12_args), build_flags);

   for (uint32_t i = 0; i < build_count; i++) {
      struct vk_acceleration_structure_build_state *state = &states[i];
      if (radv_is_micromap_build(state))
         continue;
      if (state->config.internal_type == VK_INTERNAL_BUILD_TYPE_UPDATE)
         continue;
      if ((state->config.build_flags & RADV_ENCODE_GFX12_BUILD_FLAGS) != build_flags)
         continue;

      VK_FROM_HANDLE(vk_acceleration_structure, dst, state->build_info->dstAccelerationStructure);

      struct acceleration_structure_layout layout;
      radv_get_acceleration_structure_layout(device, state, &layout);

      uint64_t intermediate_header_addr = state->build_info->scratchData.deviceAddress + state->scratch.header_offset;
      uint64_t intermediate_bvh_addr = state->build_info->scratchData.deviceAddress + state->scratch.ir_offset;

      const struct encode_gfx12_args args = {
         .intermediate_bvh = intermediate_bvh_addr,
         .output_base = vk_acceleration_structure_get_va(dst),
         .header = intermediate_header_addr,
         .output_bvh_offset = layout.bvh_offset,
         .leaf_node_offsets_offset = layout.leaf_node_offsets_offset,
         .leaf_node_count = state->leaf_node_count,
         .geometry_type = vk_get_as_geometry_type(state->build_info),
      };
      radv_bvh_build_set_args(commandBuffer, &args, sizeof(args));

      struct radv_dispatch_info dispatch = {
         .ordered = true,
         .blocks = {DIV_ROUND_UP(state->internal_node_count * 8, 64), 1, 1},
      };

      radv_compute_dispatch(cmd_buffer, &dispatch);
   }

   if (vk_args->emit_markers) {
      vk_accel_struct_cmd_end_debug_marker(commandBuffer, NULL);
      radv_utrace_end_encode_as(cmd_buffer);
   }

   return VK_SUCCESS;
}

static VkResult
radv_encode_triangles_gfx12(VkCommandBuffer commandBuffer, struct vk_device *vk_device, struct vk_meta_device *meta,
                            const struct vk_acceleration_structure_build_args *vk_args,
                            struct vk_acceleration_structure_build_state *states, uint32_t build_count,
                            uint32_t build_flags)
{
   VK_FROM_HANDLE(radv_cmd_buffer, cmd_buffer, commandBuffer);
   struct radv_device *device = radv_cmd_buffer_device(cmd_buffer);

   if (vk_args->emit_markers) {
      vk_accel_struct_cmd_begin_debug_marker_formatted(commandBuffer, "encode_triangles(build_flags=0x%x)",
                                                       build_flags);
      radv_utrace_begin_encode_triangles(cmd_buffer, build_flags);
   }

   radv_bvh_build_bind_pipeline(commandBuffer, RADV_META_OBJECT_KEY_BVH_ENCODE_TRIANGLES_GFX12,
                                encode_triangles_gfx12_spv, sizeof(encode_triangles_gfx12_spv),
                                sizeof(struct encode_triangles_gfx12_args), build_flags);

   for (uint32_t i = 0; i < build_count; i++) {
      struct vk_acceleration_structure_build_state *state = &states[i];
      if (radv_is_micromap_build(state))
         continue;
      if (state->config.internal_type == VK_INTERNAL_BUILD_TYPE_UPDATE)
         continue;
      if ((state->config.build_flags & RADV_ENCODE_TRIANGLES_GFX12_BUILD_FLAGS) != build_flags)
         continue;
      if (!(state->config.build_flags & RADV_BUILD_FLAG_BATCH_COMPRESS_TRIANGLES))
         continue;

      VK_FROM_HANDLE(vk_acceleration_structure, dst, state->build_info->dstAccelerationStructure);

      uint64_t intermediate_header_addr = state->build_info->scratchData.deviceAddress + state->scratch.header_offset;
      uint64_t intermediate_bvh_addr = state->build_info->scratchData.deviceAddress + state->scratch.ir_offset;

      struct acceleration_structure_layout layout;
      radv_get_acceleration_structure_layout(device, state, &layout);

      const struct encode_triangles_gfx12_args args = {
         .intermediate_bvh = intermediate_bvh_addr,
         .output_base = vk_acceleration_structure_get_va(dst),
         .header = intermediate_header_addr,
         .output_bvh_offset = layout.bvh_offset,
         .leaf_node_offsets_offset = layout.leaf_node_offsets_offset,
         .batches_size = radv_get_triangle_batches_size(state),
      };
      radv_bvh_build_set_args(commandBuffer, &args, sizeof(args));

      struct radv_dispatch_info dispatch = {
         .unaligned = true,
         .indirect_va = intermediate_header_addr +
                        offsetof(struct vk_ir_header, driver_internal[RADV_IR_HEADER_ENCODE_TRIANGLES_INVOCATIONS_X]),
      };

      radv_compute_dispatch(cmd_buffer, &dispatch);
   }

   if (vk_args->emit_markers) {
      vk_accel_struct_cmd_end_debug_marker(commandBuffer, NULL);
      radv_utrace_end_encode_triangles(cmd_buffer);
   }

   return VK_SUCCESS;
}

static VkResult
radv_encode_triangles_retry_gfx12(VkCommandBuffer commandBuffer, struct vk_device *vk_device,
                                  struct vk_meta_device *meta,
                                  const struct vk_acceleration_structure_build_args *vk_args,
                                  struct vk_acceleration_structure_build_state *states, uint32_t build_count,
                                  uint32_t build_flags)
{
   VK_FROM_HANDLE(radv_cmd_buffer, cmd_buffer, commandBuffer);
   struct radv_device *device = radv_cmd_buffer_device(cmd_buffer);

   if (vk_args->emit_markers) {
      vk_accel_struct_cmd_begin_debug_marker_formatted(commandBuffer, "encode_triangles_retry(build_flags=0x%x)",
                                                       build_flags);
      radv_utrace_begin_encode_triangles_retry(cmd_buffer, build_flags);
   }

   radv_bvh_build_bind_pipeline(commandBuffer, RADV_META_OBJECT_KEY_BVH_ENCODE_TRIANGLES_GFX12,
                                encode_triangles_gfx12_spv, sizeof(encode_triangles_gfx12_spv),
                                sizeof(struct encode_triangles_gfx12_args),
                                build_flags | RADV_BUILD_FLAG_BATCH_COMPRESS_TRIANGLES_RETRY);

   for (uint32_t i = 0; i < build_count; i++) {
      struct vk_acceleration_structure_build_state *state = &states[i];
      if (radv_is_micromap_build(state))
         continue;
      if (state->config.internal_type == VK_INTERNAL_BUILD_TYPE_UPDATE)
         continue;
      if ((state->config.build_flags & RADV_ENCODE_TRIANGLES_GFX12_BUILD_FLAGS) != build_flags)
         continue;
      if (!(state->config.build_flags & RADV_BUILD_FLAG_BATCH_COMPRESS_TRIANGLES))
         continue;

      VK_FROM_HANDLE(vk_acceleration_structure, dst, state->build_info->dstAccelerationStructure);

      uint64_t intermediate_header_addr = state->build_info->scratchData.deviceAddress + state->scratch.header_offset;
      uint64_t intermediate_bvh_addr = state->build_info->scratchData.deviceAddress + state->scratch.ir_offset;

      struct acceleration_structure_layout layout;
      radv_get_acceleration_structure_layout(device, state, &layout);

      const struct encode_triangles_gfx12_args args = {
         .intermediate_bvh = intermediate_bvh_addr,
         .output_base = vk_acceleration_structure_get_va(dst),
         .header = intermediate_header_addr,
         .output_bvh_offset = layout.bvh_offset,
         .leaf_node_offsets_offset = layout.leaf_node_offsets_offset,
         .batches_size = radv_get_triangle_batches_size(state),
      };
      radv_bvh_build_set_args(commandBuffer, &args, sizeof(args));

      struct radv_dispatch_info dispatch = {
         .unaligned = true,
         .indirect_va =
            intermediate_header_addr +
            offsetof(struct vk_ir_header, driver_internal[RADV_IR_HEADER_ENCODE_TRIANGLES_RETRY_INVOCATIONS_X]),
      };

      radv_compute_dispatch(cmd_buffer, &dispatch);
   }

   if (vk_args->emit_markers) {
      vk_accel_struct_cmd_end_debug_marker(commandBuffer, NULL);
      radv_utrace_end_encode_triangles_retry(cmd_buffer);
   }

   return VK_SUCCESS;
}

static VkResult
radv_init_header(VkCommandBuffer commandBuffer, struct vk_device *vk_device, struct vk_meta_device *meta,
                 const struct vk_acceleration_structure_build_args *vk_args,
                 struct vk_acceleration_structure_build_state *states, uint32_t build_count, uint32_t build_flags)
{
   VK_FROM_HANDLE(radv_cmd_buffer, cmd_buffer, commandBuffer);
   struct radv_device *device = radv_cmd_buffer_device(cmd_buffer);

   uint32_t invocation_count = 0;
   for (uint32_t i = 0; i < build_count; i++) {
      struct vk_acceleration_structure_build_state *state = &states[i];
      if (radv_is_micromap_build(state))
         continue;
      if (state->config.internal_type == VK_INTERNAL_BUILD_TYPE_UPDATE)
         continue;
      if ((state->config.build_flags & RADV_HEADER_BUILD_FLAGS) != build_flags)
         continue;
      invocation_count++;
   }

   if (invocation_count == 0)
      return VK_SUCCESS;

   if (vk_args->emit_markers) {
      vk_accel_struct_cmd_begin_debug_marker_formatted(commandBuffer, "init_header(build_flags=0x%x)", build_flags);
      radv_utrace_begin_init_header(cmd_buffer, build_flags);
   }

   uint64_t data_addr = 0;
   void *data = NULL;
   if (!radv_cmd_buffer_upload_alloc(cmd_buffer, invocation_count * sizeof(struct radv_header_init_data),
                                     alignof(struct radv_header_init_data), &data_addr, &data))
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;

   struct radv_header_init_data *headers = data;

   invocation_count = 0;
   for (uint32_t i = 0; i < build_count; i++) {
      struct vk_acceleration_structure_build_state *state = &states[i];
      if (radv_is_micromap_build(state))
         continue;
      if (state->config.internal_type == VK_INTERNAL_BUILD_TYPE_UPDATE)
         continue;
      if ((state->config.build_flags & RADV_HEADER_BUILD_FLAGS) != build_flags)
         continue;

      VK_FROM_HANDLE(vk_acceleration_structure, dst, state->build_info->dstAccelerationStructure);

      uint64_t intermediate_header_addr = state->build_info->scratchData.deviceAddress + state->scratch.header_offset;

      struct acceleration_structure_layout layout;
      radv_get_acceleration_structure_layout(device, state, &layout);

      headers[invocation_count] = (struct radv_header_init_data){
         .src = intermediate_header_addr,
         .dst = vk_acceleration_structure_get_va(dst),
         .bvh_offset = layout.bvh_offset,
         .internal_nodes_offset = layout.internal_nodes_offset - layout.bvh_offset,
         .primitive_count = state->leaf_node_count,
         .type = state->build_info->type,
         .geometry_type = vk_get_as_geometry_type(state->build_info),
         .geometry_count = state->build_info->geometryCount,
         .leaf_node_offsets_offset = layout.leaf_node_offsets_offset,
         .build_flags = state->build_info->flags,
         .has_micromaps = !!(state->config.build_flags & VK_BUILD_FLAG_HAS_MICROMAPS),
         .geometry_info_offset = layout.geometry_info_offset,
         .prim_nodes_offset = layout.leaf_nodes_offset,
         .batch_compress = !!(state->config.build_flags & RADV_BUILD_FLAG_BATCH_COMPRESS_TRIANGLES),
      };
      invocation_count++;
   }

   radv_bvh_build_bind_pipeline(commandBuffer, RADV_META_OBJECT_KEY_BVH_HEADER, header_spv, sizeof(header_spv),
                                sizeof(struct header_args), build_flags);

   struct header_args args = {
      .headers = data_addr,
   };
   radv_bvh_build_set_args(commandBuffer, &args, sizeof(args));
   radv_unaligned_dispatch(cmd_buffer, invocation_count, 1, 1);

   if (vk_args->emit_markers) {
      vk_accel_struct_cmd_end_debug_marker(commandBuffer, NULL);
      radv_utrace_end_init_header(cmd_buffer);
   }

   return VK_SUCCESS;
}

static void
radv_init_geometry_infos(VkCommandBuffer commandBuffer, const struct vk_acceleration_structure_build_state *state)
{
   VK_FROM_HANDLE(radv_cmd_buffer, cmd_buffer, commandBuffer);
   VK_FROM_HANDLE(vk_acceleration_structure, dst, state->build_info->dstAccelerationStructure);
   struct radv_device *device = radv_cmd_buffer_device(cmd_buffer);

   if (radv_is_micromap_build(state) || !state->build_range_infos || state->build_info->geometryCount == 0)
      return;

   struct acceleration_structure_layout layout;
   radv_get_acceleration_structure_layout(device, state, &layout);

   uint64_t geometry_infos_size = state->build_info->geometryCount * sizeof(struct radv_accel_struct_geometry_info);

   struct radv_accel_struct_geometry_info *geometry_infos = malloc(geometry_infos_size);
   if (!geometry_infos)
      return;

   uint32_t first_primitive = 0;
   for (uint32_t i = 0; i < state->build_info->geometryCount; i++) {
      const VkAccelerationStructureGeometryKHR *geometry =
         state->build_info->pGeometries ? &state->build_info->pGeometries[i] : state->build_info->ppGeometries[i];
      geometry_infos[i].type = geometry->geometryType;
      geometry_infos[i].flags = geometry->flags;
      geometry_infos[i].primitive_count = state->build_range_infos[i].primitiveCount;
      geometry_infos[i].first_primitive = first_primitive;
      first_primitive += state->build_range_infos[i].primitiveCount;
   }

   radv_update_memory(cmd_buffer, vk_acceleration_structure_get_va(dst) + layout.geometry_info_offset,
                      geometry_infos_size, geometry_infos, VK_ADDRESS_COPY_DEVICE_LOCAL_BIT_KHR);

   free(geometry_infos);
}

static void
radv_encode(VkCommandBuffer commandBuffer, struct vk_device *vk_device, struct vk_meta_device *meta,
            const struct vk_acceleration_structure_build_args *args,
            struct vk_acceleration_structure_build_state *states, uint32_t build_count,
            bool flushed_compute_after_init_scratch)
{
   VK_FROM_HANDLE(radv_cmd_buffer, cmd_buffer, commandBuffer);
   struct radv_device *device = radv_cmd_buffer_device(cmd_buffer);
   const struct radv_physical_device *pdev = radv_device_physical(device);

   bool has_build = false;
   bool has_batch_compress = false;
   bool has_update = false;
   bool flushed_compute = false;
   for (uint32_t i = 0; i < build_count; i++) {
      struct vk_acceleration_structure_build_state *state = &states[i];
      if (radv_is_micromap_build(state))
         continue;
      if (state->config.internal_type == VK_INTERNAL_BUILD_TYPE_UPDATE) {
         has_update = true;
      } else {
         has_build = true;
         if (state->config.build_flags & RADV_BUILD_FLAG_BATCH_COMPRESS_TRIANGLES)
            has_batch_compress = true;
      }
   }

   if (has_update) {
      if (!flushed_compute_after_init_scratch) {
         vk_bvh_build_barrier_compute_to_compute(commandBuffer, false);
         flushed_compute = true;
      }

      /* Copy acceleration structure metadata if the update is not in place. */
      for (uint32_t i = 0; i < build_count; i++) {
         struct vk_acceleration_structure_build_state *state = &states[i];
         if (radv_is_micromap_build(state))
            continue;
         if (state->config.internal_type != VK_INTERNAL_BUILD_TYPE_UPDATE)
            continue;

         VK_FROM_HANDLE(vk_acceleration_structure, src, state->build_info->srcAccelerationStructure);
         VK_FROM_HANDLE(vk_acceleration_structure, dst, state->build_info->dstAccelerationStructure);

         if (src != dst) {
            struct acceleration_structure_layout layout;
            radv_get_acceleration_structure_layout(device, state, &layout);

            /* Copy header/metadata */
            const uint64_t src_va = vk_acceleration_structure_get_va(src);
            const uint64_t dst_va = vk_acceleration_structure_get_va(dst);

            radv_copy_memory(cmd_buffer, src_va, dst_va, layout.bvh_offset, VK_ADDRESS_COPY_DEVICE_LOCAL_BIT_KHR,
                             VK_ADDRESS_COPY_DEVICE_LOCAL_BIT_KHR);
         }
      }

      if (radv_use_bvh8(pdev)) {
         vk_build_stage(radv_update_as_gfx12, commandBuffer, vk_device, meta, args, states, build_count,
                        RADV_UPDATE_GFX12_BUILD_FLAGS, true);
      } else {
         vk_build_stage(radv_update_as, commandBuffer, vk_device, meta, args, states, build_count,
                        RADV_UPDATE_BUILD_FLAGS, true);
      }
   }

   if (!has_build)
      return;

   if (!flushed_compute)
      vk_bvh_build_barrier_compute_to_compute(commandBuffer, false);

   if (radv_use_bvh8(pdev)) {
      vk_build_stage(radv_encode_as_gfx12, commandBuffer, vk_device, meta, args, states, build_count,
                     RADV_ENCODE_GFX12_BUILD_FLAGS, false);
   } else {
      vk_build_stage(radv_encode_as, commandBuffer, vk_device, meta, args, states, build_count, RADV_ENCODE_BUILD_FLAGS,
                     false);
   }

   if (has_batch_compress) {
      /* Wait for internal encoding to finish. */
      vk_bvh_build_barrier_compute_to_compute(commandBuffer, true);

      /* Capture dst_node_offset (start of batch-compressed primitive nodes) into dst_leaf_node_offset
       * before triangle encoding advances dst_node_offset, so header.comp records [prim_nodes_offset, count).
       */
      cmd_buffer->state.flush_bits |=
         radv_src_access_flush(cmd_buffer, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_WRITE_BIT, 0,
                               NULL, NULL) |
         radv_dst_access_flush(cmd_buffer, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT, 0, NULL, NULL);
      radv_emit_cache_flush(cmd_buffer, false);

      struct radv_cmd_stream *cs = cmd_buffer->cs;
      for (uint32_t i = 0; i < build_count; i++) {
         struct vk_acceleration_structure_build_state *state = &states[i];
         if (radv_is_micromap_build(state))
            continue;
         if (state->config.internal_type == VK_INTERNAL_BUILD_TYPE_UPDATE)
            continue;
         if (!(state->config.build_flags & RADV_BUILD_FLAG_BATCH_COMPRESS_TRIANGLES))
            continue;

         uint64_t hdr_va = state->build_info->scratchData.deviceAddress + state->scratch.header_offset;
         ASSERTED unsigned cdw_max = radeon_check_space(device->ws, cs->b, 6);
         ac_emit_cp_copy_data(cs->b, COPY_DATA_SRC_MEM, COPY_DATA_DST_MEM,
                              hdr_va + offsetof(struct vk_ir_header, dst_node_offset),
                              hdr_va + offsetof(struct vk_ir_header, dst_leaf_node_offset),
                              AC_CP_COPY_DATA_WR_CONFIRM, false);
         assert(cs->b->cdw <= cdw_max);
      }
      if (pdev->info.cp_sdma_ge_use_system_memory_scope)
         cmd_buffer->state.flush_bits |= AC_BARRIER_INV_L2;

      vk_build_stage(radv_encode_triangles_gfx12, commandBuffer, vk_device, meta, args, states, build_count,
                     RADV_ENCODE_TRIANGLES_GFX12_BUILD_FLAGS, false);

      /* Wait for the first triangle compression pass to finish. */
      vk_bvh_build_barrier_compute_to_compute(commandBuffer, true);

      vk_build_stage(radv_encode_triangles_retry_gfx12, commandBuffer, vk_device, meta, args, states, build_count,
                     RADV_ENCODE_TRIANGLES_GFX12_BUILD_FLAGS, false);
   }

   /* Wait for encoding to finish. */
   vk_bvh_build_barrier_compute_to_compute(commandBuffer, false);

   vk_build_stage(radv_init_header, commandBuffer, vk_device, meta, args, states, build_count, RADV_HEADER_BUILD_FLAGS,
                  false);

   for (uint32_t i = 0; i < build_count; i++) {
      struct vk_acceleration_structure_build_state *state = &states[i];
      if (radv_is_micromap_build(state))
         continue;
      if (state->config.internal_type == VK_INTERNAL_BUILD_TYPE_UPDATE)
         continue;
      if (!device->rra_trace.accel_structs &&
          state->build_info->type == VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR)
         continue;

      radv_init_geometry_infos(commandBuffer, state);
   }
}

static uint32_t
pack_geometry_id_and_flags(uint32_t geometry_id, uint32_t flags)
{
   uint32_t geometry_id_and_flags = geometry_id;
   if (flags & VK_GEOMETRY_OPAQUE_BIT_KHR)
      geometry_id_and_flags |= RADV_GEOMETRY_OPAQUE;

   return geometry_id_and_flags;
}

static void
radv_build_micromaps(VkCommandBuffer commandBuffer, uint32_t build_count,
                     const VkAccelerationStructureBuildGeometryInfoKHR *build_infos)
{
   VK_FROM_HANDLE(radv_cmd_buffer, cmd_buffer, commandBuffer);
   struct radv_device *device = radv_cmd_buffer_device(cmd_buffer);

   const struct vk_acceleration_structure_build_args *build_args = &device->meta_state.accel_struct_build.build_args;

   STACK_ARRAY(struct micromap_layout, layouts, build_count);

   bool has_micromap = false;
   uint32_t fill_flush_bits = 0;
   for (uint32_t i = 0; i < build_count; i++) {
      if (build_infos[i].type != VK_ACCELERATION_STRUCTURE_TYPE_OPACITY_MICROMAP_KHR)
         continue;

      has_micromap = true;

      layouts[i] = get_micromap_layout(build_infos + i);

      uint64_t scratch_addr = build_infos[i].scratchData.deviceAddress;

      fill_flush_bits |=
         radv_fill_memory(cmd_buffer, scratch_addr + layouts[i].prefix_sum_partitions_offset,
                          layouts[i].prefix_sum_partition_count * sizeof(struct radv_micromap_prefix_sum_partition), 0,
                          VK_ADDRESS_COPY_DEVICE_LOCAL_BIT_KHR, false);

      /* The transcode pass accumulates the opacity states of each micromap in its header. */
      if (layouts[i].triangle_count) {
         VK_FROM_HANDLE(vk_acceleration_structure, micromap, build_infos[i].dstAccelerationStructure);
         fill_flush_bits |= radv_fill_memory(
            cmd_buffer, vk_acceleration_structure_get_va(micromap) + sizeof(struct radv_accel_struct_header),
            layouts[i].triangle_count * sizeof(struct radv_micromap_triangle_header), 0,
            VK_ADDRESS_COPY_DEVICE_LOCAL_BIT_KHR, false);
      }
   }

   if (!has_micromap) {
      STACK_ARRAY_FINISH(layouts);
      return;
   }

   /* Wait for update scratch initialization to finish. */
   cmd_buffer->state.flush_bits |= fill_flush_bits | AC_BARRIER_SYNC_CS |
                                   radv_src_access_flush(cmd_buffer, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                                                         VK_ACCESS_2_SHADER_WRITE_BIT, 0, NULL, NULL) |
                                   radv_dst_access_flush(cmd_buffer, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                                                         VK_ACCESS_2_SHADER_READ_BIT, 0, NULL, NULL);

   if (build_args->emit_markers) {
      vk_accel_struct_cmd_begin_debug_marker_formatted(commandBuffer, "micromap_local_prefix_sum");
      radv_utrace_begin_micromap_local_prefix_sum(cmd_buffer);
   }

   radv_bvh_build_bind_pipeline(commandBuffer, RADV_META_OBJECT_KEY_MICROMAP_LOCAL_PREFIX_SUM,
                                micromap_local_prefix_sum_spv, sizeof(micromap_local_prefix_sum_spv),
                                sizeof(struct micromap_prefix_sum_args), 0);

   for (uint32_t i = 0; i < build_count; i++) {
      const VkAccelerationStructureBuildGeometryInfoKHR *build_info = build_infos + i;
      if (build_info->type != VK_ACCELERATION_STRUCTURE_TYPE_OPACITY_MICROMAP_KHR)
         continue;

      for (uint32_t j = 0; j < build_info->geometryCount; j++) {
         const VkAccelerationStructureGeometryKHR *geometry =
            build_info->pGeometries ? &build_info->pGeometries[j] : build_info->ppGeometries[j];
         const VkAccelerationStructureGeometryMicromapDataKHR *micromap_data =
            vk_find_struct_const(geometry->pNext, ACCELERATION_STRUCTURE_GEOMETRY_MICROMAP_DATA_KHR);

         uint64_t scratch_addr = build_info->scratchData.deviceAddress;

         struct micromap_prefix_sum_args args = {
            .triangles = micromap_data->triangleArray,
            .partitions = scratch_addr + layouts[i].prefix_sum_partitions_offset,
            .local_offsets = scratch_addr + layouts[i].local_prefix_sum_offset,
            .partition_count = layouts[i].prefix_sum_partition_count,
            .stride = micromap_data->triangleArrayStride,
         };

         radv_bvh_build_set_args(commandBuffer, &args, sizeof(args));

         radv_unaligned_dispatch(cmd_buffer, layouts[i].triangle_count, 1, 1);
      }
   }

   /* Wait for the local pass to finish. */
   cmd_buffer->state.flush_bits |= AC_BARRIER_SYNC_CS |
                                   radv_src_access_flush(cmd_buffer, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                                                         VK_ACCESS_2_SHADER_WRITE_BIT, 0, NULL, NULL) |
                                   radv_dst_access_flush(cmd_buffer, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                                                         VK_ACCESS_2_SHADER_READ_BIT, 0, NULL, NULL);
   if (build_args->emit_markers) {
      vk_accel_struct_cmd_end_debug_marker(commandBuffer, NULL);
      radv_utrace_end_micromap_local_prefix_sum(cmd_buffer);
      vk_accel_struct_cmd_begin_debug_marker_formatted(commandBuffer, "micromap_global_prefix_sum");
      radv_utrace_begin_micromap_global_prefix_sum(cmd_buffer);
   }

   radv_bvh_build_bind_pipeline(commandBuffer, RADV_META_OBJECT_KEY_MICROMAP_GLOBAL_PREFIX_SUM,
                                micromap_global_prefix_sum_spv, sizeof(micromap_global_prefix_sum_spv),
                                sizeof(struct micromap_prefix_sum_args), 0);

   for (uint32_t i = 0; i < build_count; i++) {
      const VkAccelerationStructureBuildGeometryInfoKHR *build_info = build_infos + i;
      if (build_info->type != VK_ACCELERATION_STRUCTURE_TYPE_OPACITY_MICROMAP_KHR)
         continue;

      for (uint32_t j = 0; j < build_info->geometryCount; j++) {
         const VkAccelerationStructureGeometryKHR *geometry =
            build_info->pGeometries ? &build_info->pGeometries[j] : build_info->ppGeometries[j];
         const VkAccelerationStructureGeometryMicromapDataKHR *micromap_data =
            vk_find_struct_const(geometry->pNext, ACCELERATION_STRUCTURE_GEOMETRY_MICROMAP_DATA_KHR);

         uint64_t scratch_addr = build_info->scratchData.deviceAddress;

         struct micromap_prefix_sum_args args = {
            .triangles = micromap_data->triangleArray,
            .partitions = scratch_addr + layouts[i].prefix_sum_partitions_offset,
            .local_offsets = scratch_addr + layouts[i].local_prefix_sum_offset,
            .partition_count = layouts[i].prefix_sum_partition_count,
            .stride = micromap_data->triangleArrayStride,
         };

         radv_bvh_build_set_args(commandBuffer, &args, sizeof(args));

         radv_CmdDispatchBase(commandBuffer, 0, 0, 0, DIV_ROUND_UP(layouts[i].prefix_sum_partition_count, 64), 1, 1);
      }
   }

   /* Wait for the global pass to finish. */
   cmd_buffer->state.flush_bits |= AC_BARRIER_SYNC_CS |
                                   radv_src_access_flush(cmd_buffer, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                                                         VK_ACCESS_2_SHADER_WRITE_BIT, 0, NULL, NULL) |
                                   radv_dst_access_flush(cmd_buffer, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                                                         VK_ACCESS_2_SHADER_READ_BIT, 0, NULL, NULL);

   if (build_args->emit_markers) {
      vk_accel_struct_cmd_end_debug_marker(commandBuffer, NULL);
      radv_utrace_end_micromap_global_prefix_sum(cmd_buffer);
      vk_accel_struct_cmd_begin_debug_marker_formatted(commandBuffer, "micromap_transcode");
      radv_utrace_begin_micromap_transcode(cmd_buffer);
   }

   radv_bvh_build_bind_pipeline(commandBuffer, RADV_META_OBJECT_KEY_MICROMAP_TRANSCODE, micromap_transcode_spv,
                                sizeof(micromap_transcode_spv), sizeof(struct micromap_transcode_args), 0);

   for (uint32_t i = 0; i < build_count; i++) {
      const VkAccelerationStructureBuildGeometryInfoKHR *build_info = build_infos + i;
      if (build_info->type != VK_ACCELERATION_STRUCTURE_TYPE_OPACITY_MICROMAP_KHR)
         continue;

      VK_FROM_HANDLE(vk_acceleration_structure, micromap, build_info->dstAccelerationStructure);

      for (uint32_t j = 0; j < build_info->geometryCount; j++) {
         const VkAccelerationStructureGeometryKHR *geometry =
            build_info->pGeometries ? &build_info->pGeometries[j] : build_info->ppGeometries[j];
         const VkAccelerationStructureGeometryMicromapDataKHR *micromap_data =
            vk_find_struct_const(geometry->pNext, ACCELERATION_STRUCTURE_GEOMETRY_MICROMAP_DATA_KHR);

         uint64_t scratch_addr = build_info->scratchData.deviceAddress;

         struct micromap_transcode_args args = {
            .triangles = micromap_data->triangleArray,
            .data = micromap_data->data,
            .dst = vk_acceleration_structure_get_va(micromap),
            .partitions = scratch_addr + layouts[i].prefix_sum_partitions_offset,
            .local_offsets = scratch_addr + layouts[i].local_prefix_sum_offset,
            .triangle_count = layouts[i].triangle_count,
            .data_offset = layouts[i].data_offset,
            .stride = micromap_data->triangleArrayStride,
         };

         radv_bvh_build_set_args(commandBuffer, &args, sizeof(args));

         radv_unaligned_dispatch(cmd_buffer, layouts[i].data_size / sizeof(uint32_t), 1, 1);

         struct radv_accel_struct_header header = {};

         header.compacted_size = layouts[i].size;

         header.copy_dispatch_size[0] = DIV_ROUND_UP(header.compacted_size, 16 * 64);
         header.copy_dispatch_size[1] = 1;
         header.copy_dispatch_size[2] = 1;

         header.serialization_size = header.compacted_size + sizeof(struct radv_accel_struct_serialization_header_base);

         header.size = header.compacted_size;

         header.type = VK_ACCELERATION_STRUCTURE_TYPE_OPACITY_MICROMAP_KHR;

         radv_update_memory_cp(cmd_buffer, vk_acceleration_structure_get_va(micromap), &header, sizeof(header));
      }
   }

   if (radv_device_physical(device)->info.cp_sdma_ge_use_system_memory_scope)
      cmd_buffer->state.flush_bits |= AC_BARRIER_INV_L2;

   if (build_args->emit_markers) {
      vk_accel_struct_cmd_end_debug_marker(commandBuffer, NULL);
      radv_utrace_end_micromap_transcode(cmd_buffer);
   }

   STACK_ARRAY_FINISH(layouts);
}

static void
radv_cmd_dispatch_unaligned(VkCommandBuffer commandBuffer, uint32_t x, uint32_t y, uint32_t z)
{
   VK_FROM_HANDLE(radv_cmd_buffer, cmd_buffer, commandBuffer);
   radv_unaligned_dispatch(cmd_buffer, x, y, z);
}

static void
radv_cmd_fill_buffer_addr(VkCommandBuffer commandBuffer, VkDeviceAddress addr, VkDeviceSize size, uint32_t data)
{
   VK_FROM_HANDLE(radv_cmd_buffer, cmd_buffer, commandBuffer);
   radv_fill_memory(cmd_buffer, addr, size, data, VK_ADDRESS_COPY_DEVICE_LOCAL_BIT_KHR, false);
}

static void
radv_accel_struct_cmd_begin_debug_marker(VkCommandBuffer commandBuffer,
                                         struct vk_acceleration_structure_build_marker *marker)
{
   VK_FROM_HANDLE(radv_cmd_buffer, cmd_buffer, commandBuffer);
   struct radv_device *device = radv_cmd_buffer_device(cmd_buffer);

   if (device->sqtt.bo)
      vk_accel_struct_cmd_begin_debug_marker(commandBuffer, marker);

   switch (marker->step) {
   case VK_ACCELERATION_STRUCTURE_BUILD_STEP_TOP:
      break;
   case VK_ACCELERATION_STRUCTURE_BUILD_STEP_INIT_SCRATCH:
      radv_utrace_begin_init_scratch(cmd_buffer);
      break;
   case VK_ACCELERATION_STRUCTURE_BUILD_STEP_BUILD_LEAVES:
      radv_utrace_begin_leaves(cmd_buffer);
      break;
   case VK_ACCELERATION_STRUCTURE_BUILD_STEP_MORTON_SORT:
      radv_utrace_begin_morton_sort(cmd_buffer);
      break;
   case VK_ACCELERATION_STRUCTURE_BUILD_STEP_LBVH_MAIN:
      radv_utrace_begin_lbvh_main(cmd_buffer);
      break;
   case VK_ACCELERATION_STRUCTURE_BUILD_STEP_LBVH_GENERATE_IR:
      radv_utrace_begin_lbvh_generate_ir(cmd_buffer);
      break;
   case VK_ACCELERATION_STRUCTURE_BUILD_STEP_PLOC_BUILD_INTERNAL:
      radv_utrace_begin_ploc(cmd_buffer);
      break;
   case VK_ACCELERATION_STRUCTURE_BUILD_STEP_HPLOC_BUILD_INTERNAL:
      radv_utrace_begin_hploc(cmd_buffer);
      break;
   default:
      UNREACHABLE("Invalid build step");
   }
}

static void
radv_accel_struct_cmd_end_debug_marker(VkCommandBuffer commandBuffer,
                                       struct vk_acceleration_structure_build_marker *marker)
{
   VK_FROM_HANDLE(radv_cmd_buffer, cmd_buffer, commandBuffer);
   struct radv_device *device = radv_cmd_buffer_device(cmd_buffer);

   switch (marker->step) {
   case VK_ACCELERATION_STRUCTURE_BUILD_STEP_TOP:
      break;
   case VK_ACCELERATION_STRUCTURE_BUILD_STEP_INIT_SCRATCH:
      radv_utrace_end_init_scratch(cmd_buffer);
      break;
   case VK_ACCELERATION_STRUCTURE_BUILD_STEP_BUILD_LEAVES:
      radv_utrace_end_leaves(cmd_buffer);
      break;
   case VK_ACCELERATION_STRUCTURE_BUILD_STEP_MORTON_SORT:
      radv_utrace_end_morton_sort(cmd_buffer);
      break;
   case VK_ACCELERATION_STRUCTURE_BUILD_STEP_LBVH_MAIN:
      radv_utrace_end_lbvh_main(cmd_buffer);
      break;
   case VK_ACCELERATION_STRUCTURE_BUILD_STEP_LBVH_GENERATE_IR:
      radv_utrace_end_lbvh_generate_ir(cmd_buffer);
      break;
   case VK_ACCELERATION_STRUCTURE_BUILD_STEP_PLOC_BUILD_INTERNAL:
      radv_utrace_end_ploc(cmd_buffer);
      break;
   case VK_ACCELERATION_STRUCTURE_BUILD_STEP_HPLOC_BUILD_INTERNAL:
      radv_utrace_end_hploc(cmd_buffer);
      break;
   default:
      UNREACHABLE("Invalid build step");
   }

   if (device->sqtt.bo)
      vk_accel_struct_cmd_end_debug_marker(commandBuffer, marker);
}

void
radv_device_init_accel_struct_build_state(struct radv_device *device)
{
   const struct radv_physical_device *pdev = radv_device_physical(device);

   device->meta_state.accel_struct_build.build_ops = (struct vk_acceleration_structure_build_ops){
      .begin_debug_marker = radv_accel_struct_cmd_begin_debug_marker,
      .end_debug_marker = radv_accel_struct_cmd_end_debug_marker,
      .get_build_config = radv_get_build_config,
      .get_as_size = radv_get_as_size,
      .get_encode_scratch_size = radv_get_encode_scratch_size,
      .get_update_scratch_size = radv_get_update_scratch_size,
      .init_scratch = radv_init_scratch,
      .encode = radv_encode,
   };

   if (!radv_use_bvh8(pdev)) {
      device->meta_state.accel_struct_build.build_ops.leaf_spirv_override = leaf_spv;
      device->meta_state.accel_struct_build.build_ops.leaf_spirv_override_size = sizeof(leaf_spv);
   }

   device->vk.as_build_ops = &device->meta_state.accel_struct_build.build_ops;
   device->vk.cmd_dispatch_unaligned = radv_cmd_dispatch_unaligned;
   device->vk.cmd_fill_buffer_addr = radv_cmd_fill_buffer_addr;

   struct vk_acceleration_structure_build_args *build_args = &device->meta_state.accel_struct_build.build_args;
   build_args->subgroup_size = 64;
   build_args->bvh_bounds_offset = offsetof(struct radv_accel_struct_header, aabb);
   build_args->root_flags_offset = offsetof(struct radv_accel_struct_header, root_flags);
   /* encode.h applies BLAS has_micromaps directly so raw instance flags remain intact in IR. */
   build_args->has_micromaps_offset = UINT32_MAX;
   build_args->propagate_cull_flags = pdev->info.gfx_level >= GFX11;
   build_args->emit_markers = device->sqtt.bo || device->utrace.context;
   build_args->has_update = true;
   build_args->morton_sort_workgroup_size = 512;
   build_args->morton_sort_kvs_per_thread = 2;
}

VKAPI_ATTR void VKAPI_CALL
radv_CmdBuildAccelerationStructuresKHR(VkCommandBuffer commandBuffer, uint32_t infoCount,
                                       const VkAccelerationStructureBuildGeometryInfoKHR *pInfos,
                                       const VkAccelerationStructureBuildRangeInfoKHR *const *ppBuildRangeInfos)
{
   VK_FROM_HANDLE(radv_cmd_buffer, cmd_buffer, commandBuffer);
   struct radv_device *device = radv_cmd_buffer_device(cmd_buffer);

   radv_suspend_conditional_rendering(cmd_buffer);

   radv_meta_begin(cmd_buffer);
   radv_meta_save(cmd_buffer, RADV_META_SAVE_COMPUTE_PIPELINE | RADV_META_SAVE_CONSTANTS);

   cmd_buffer->state.current_event_type = EventInternalUnknown;

   vk_cmd_build_acceleration_structures(commandBuffer, &device->vk, &device->meta_state.device, infoCount, pInfos,
                                        ppBuildRangeInfos, &device->meta_state.accel_struct_build.build_args);

   radv_build_micromaps(commandBuffer, infoCount, pInfos);

   radv_meta_end(cmd_buffer);

   radv_resume_conditional_rendering(cmd_buffer);
}

VKAPI_ATTR void VKAPI_CALL
radv_CmdCopyAccelerationStructureKHR(VkCommandBuffer commandBuffer, const VkCopyAccelerationStructureInfoKHR *pInfo)
{
   VK_FROM_HANDLE(radv_cmd_buffer, cmd_buffer, commandBuffer);
   VK_FROM_HANDLE(vk_acceleration_structure, src, pInfo->src);
   VK_FROM_HANDLE(vk_acceleration_structure, dst, pInfo->dst);

   struct radv_device *device = radv_cmd_buffer_device(cmd_buffer);
   const struct radv_physical_device *pdev = radv_device_physical(device);

   radv_suspend_conditional_rendering(cmd_buffer);

   radv_meta_begin(cmd_buffer);
   radv_meta_save(cmd_buffer, RADV_META_SAVE_COMPUTE_PIPELINE | RADV_META_SAVE_CONSTANTS);

   radv_bvh_build_bind_pipeline(commandBuffer, RADV_META_OBJECT_KEY_BVH_COPY, copy_spv, sizeof(copy_spv),
                                sizeof(struct copy_args), radv_default_build_flags(pdev) & RADV_BUILD_FLAG_BVH8);

   struct copy_args consts = {
      .src_addr = vk_acceleration_structure_get_va(src),
      .dst_addr = vk_acceleration_structure_get_va(dst),
      .mode = RADV_COPY_MODE_COPY,
   };
   radv_bvh_build_set_args(commandBuffer, &consts, sizeof(consts));

   cmd_buffer->state.flush_bits |= radv_dst_access_flush(cmd_buffer, VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT,
                                                         VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT, 0, NULL, NULL);

   const uint64_t offset = offsetof(struct radv_accel_struct_header, copy_dispatch_size);

   const VkDispatchIndirect2InfoKHR info = {
      .sType = VK_STRUCTURE_TYPE_DISPATCH_INDIRECT_2_INFO_KHR,
      .addressRange.address = vk_acceleration_structure_get_va(src) + offset,
      .addressRange.size = 12,
      .addressFlags = src->buffer ? src->buffer->address_flags : 0,
   };

   radv_CmdDispatchIndirect2KHR(commandBuffer, &info);

   radv_meta_end(cmd_buffer);

   radv_resume_conditional_rendering(cmd_buffer);
}

VKAPI_ATTR void VKAPI_CALL
radv_GetDeviceAccelerationStructureCompatibilityKHR(VkDevice _device,
                                                    const VkAccelerationStructureVersionInfoKHR *pVersionInfo,
                                                    VkAccelerationStructureCompatibilityKHR *pCompatibility)
{
   VK_FROM_HANDLE(radv_device, device, _device);
   const struct radv_physical_device *pdev = radv_device_physical(device);
   bool compat = memcmp(pVersionInfo->pVersionData, pdev->driver_uuid, VK_UUID_SIZE) == 0 &&
                 memcmp(pVersionInfo->pVersionData + VK_UUID_SIZE, pdev->cache_uuid, VK_UUID_SIZE) == 0;
   *pCompatibility = compat ? VK_ACCELERATION_STRUCTURE_COMPATIBILITY_COMPATIBLE_KHR
                            : VK_ACCELERATION_STRUCTURE_COMPATIBILITY_INCOMPATIBLE_KHR;
}

VKAPI_ATTR void VKAPI_CALL
radv_CmdCopyMemoryToAccelerationStructureKHR(VkCommandBuffer commandBuffer,
                                             const VkCopyMemoryToAccelerationStructureInfoKHR *pInfo)
{
   VK_FROM_HANDLE(radv_cmd_buffer, cmd_buffer, commandBuffer);
   VK_FROM_HANDLE(vk_acceleration_structure, dst, pInfo->dst);
   struct radv_device *device = radv_cmd_buffer_device(cmd_buffer);
   const struct radv_physical_device *pdev = radv_device_physical(device);

   radv_suspend_conditional_rendering(cmd_buffer);

   radv_meta_begin(cmd_buffer);
   radv_meta_save(cmd_buffer, RADV_META_SAVE_COMPUTE_PIPELINE | RADV_META_SAVE_CONSTANTS);

   radv_bvh_build_bind_pipeline(commandBuffer, RADV_META_OBJECT_KEY_BVH_COPY, copy_spv, sizeof(copy_spv),
                                sizeof(struct copy_args), 0);

   const struct copy_args consts = {
      .src_addr = pInfo->src.deviceAddress,
      .dst_addr = vk_acceleration_structure_get_va(dst),
      .mode = RADV_COPY_MODE_DESERIALIZE,
   };
   radv_bvh_build_set_args(commandBuffer, &consts, sizeof(consts));

   radv_CmdDispatchBase(commandBuffer, 0, 0, 0, 512, 1, 1);

   /* Wait for the main copy dispatch to finish. */
   vk_bvh_build_barrier_compute_to_compute(commandBuffer, false);

   radv_bvh_build_bind_pipeline(commandBuffer, RADV_META_OBJECT_KEY_BVH_COPY_BLAS_ADDRS, copy_addrs_spv,
                                sizeof(copy_addrs_spv), sizeof(struct copy_args),
                                radv_default_build_flags(pdev) & RADV_COPY_ADDRS_BUILD_FLAGS);

   radv_CmdDispatchBase(commandBuffer, 0, 0, 0, 256, 1, 1);

   radv_meta_end(cmd_buffer);

   radv_resume_conditional_rendering(cmd_buffer);
}

VKAPI_ATTR void VKAPI_CALL
radv_CmdCopyAccelerationStructureToMemoryKHR(VkCommandBuffer commandBuffer,
                                             const VkCopyAccelerationStructureToMemoryInfoKHR *pInfo)
{
   VK_FROM_HANDLE(radv_cmd_buffer, cmd_buffer, commandBuffer);
   VK_FROM_HANDLE(vk_acceleration_structure, src, pInfo->src);
   struct radv_device *device = radv_cmd_buffer_device(cmd_buffer);
   const struct radv_physical_device *pdev = radv_device_physical(device);

   radv_suspend_conditional_rendering(cmd_buffer);

   radv_meta_begin(cmd_buffer);
   radv_meta_save(cmd_buffer, RADV_META_SAVE_COMPUTE_PIPELINE | RADV_META_SAVE_CONSTANTS);

   radv_bvh_build_bind_pipeline(commandBuffer, RADV_META_OBJECT_KEY_BVH_COPY, copy_spv, sizeof(copy_spv),
                                sizeof(struct copy_args), 0);

   const struct copy_args consts = {
      .src_addr = vk_acceleration_structure_get_va(src),
      .dst_addr = pInfo->dst.deviceAddress,
      .mode = RADV_COPY_MODE_SERIALIZE,
   };
   radv_bvh_build_set_args(commandBuffer, &consts, sizeof(consts));

   cmd_buffer->state.flush_bits |= radv_dst_access_flush(cmd_buffer, VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT,
                                                         VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT, 0, NULL, NULL);

   const uint64_t offset = offsetof(struct radv_accel_struct_header, copy_dispatch_size);

   const VkDispatchIndirect2InfoKHR info = {
      .sType = VK_STRUCTURE_TYPE_DISPATCH_INDIRECT_2_INFO_KHR,
      .addressRange.address = vk_acceleration_structure_get_va(src) + offset,
      .addressRange.size = 12,
      .addressFlags = src->buffer ? src->buffer->address_flags : 0,
   };

   radv_CmdDispatchIndirect2KHR(commandBuffer, &info);

   /* Wait for the main copy dispatch to finish. */
   vk_bvh_build_barrier_compute_to_compute(commandBuffer, false);

   radv_bvh_build_bind_pipeline(commandBuffer, RADV_META_OBJECT_KEY_BVH_COPY_BLAS_ADDRS, copy_addrs_spv,
                                sizeof(copy_addrs_spv), sizeof(struct copy_args),
                                radv_default_build_flags(pdev) & RADV_COPY_ADDRS_BUILD_FLAGS);

   radv_CmdDispatchBase(commandBuffer, 0, 0, 0, 256, 1, 1);

   radv_meta_end(cmd_buffer);

   /* Set the header of the serialized data. */
   uint8_t header_data[2 * VK_UUID_SIZE];
   memcpy(header_data, pdev->driver_uuid, VK_UUID_SIZE);
   memcpy(header_data + VK_UUID_SIZE, pdev->cache_uuid, VK_UUID_SIZE);

   radv_update_memory_cp(cmd_buffer, pInfo->dst.deviceAddress, header_data, sizeof(header_data));

   radv_resume_conditional_rendering(cmd_buffer);
}

VKAPI_ATTR void VKAPI_CALL
radv_bc250_cmd_write_rtas_tools_visualization_size(VkCommandBuffer commandBuffer,
                                                   VkAccelerationStructureKHR accelerationStructure,
                                                   VkDeviceAddress dstAddress)
{
   VK_FROM_HANDLE(radv_cmd_buffer, cmd_buffer, commandBuffer);
   VK_FROM_HANDLE(vk_acceleration_structure, accel_struct, accelerationStructure);
   struct radv_device *device = radv_cmd_buffer_device(cmd_buffer);
   struct radv_cmd_stream *cs = cmd_buffer->cs;

   if (!accel_struct || !dstAddress)
      return;

   if (radv_barrier_track(device))
      cmd_buffer->state.flush_bits |= AC_BARRIER_INV_L2;

   radv_emit_cache_flush(cmd_buffer, false);

   ASSERTED unsigned cdw_max = radeon_check_space(device->ws, cs->b, 6);
   uint64_t src_va = vk_acceleration_structure_get_va(accel_struct) +
                     offsetof(struct radv_accel_struct_header, tools_visualization_size);

   ac_emit_cp_copy_data(cs->b, COPY_DATA_SRC_MEM, COPY_DATA_DST_MEM, src_va, dstAddress,
                        AC_CP_COPY_DATA_WR_CONFIRM | AC_CP_COPY_DATA_COUNT_SEL, false);
   cmd_buffer->state.xfer_l2_inv = true;
   assert(cs->b->cdw <= cdw_max);
}

VKAPI_ATTR void VKAPI_CALL
radv_bc250_cmd_copy_rtas_tools_visualization(VkCommandBuffer commandBuffer,
                                             VkAccelerationStructureKHR accelerationStructure,
                                             VkDeviceAddress dstAddress)
{
   VK_FROM_HANDLE(radv_cmd_buffer, cmd_buffer, commandBuffer);
   VK_FROM_HANDLE(vk_acceleration_structure, src, accelerationStructure);
   struct radv_device *device = radv_cmd_buffer_device(cmd_buffer);
   const struct radv_physical_device *pdev = radv_device_physical(device);

   if (!src || !dstAddress)
      return;

   radv_suspend_conditional_rendering(cmd_buffer);

   radv_meta_begin(cmd_buffer);
   radv_meta_save(cmd_buffer, RADV_META_SAVE_COMPUTE_PIPELINE | RADV_META_SAVE_CONSTANTS);

   radv_bvh_build_bind_pipeline(commandBuffer, RADV_META_OBJECT_KEY_BVH_TOOLS_DECODE, tools_decode_spv,
                                sizeof(tools_decode_spv), sizeof(struct tools_decode_args),
                                radv_default_build_flags(pdev) & RADV_TOOLS_DECODE_BUILD_FLAGS);

   const uint64_t src_va = vk_acceleration_structure_get_va(src);

   /* Pass 1: header + TLAS instances OR BLAS geometry descs + NaN payload pre-fill. */
   struct tools_decode_args consts = {
      .src_addr = src_va,
      .dst_addr = dstAddress,
      .mode = RADV_TOOLS_DECODE_MODE_INIT,
   };
   radv_bvh_build_set_args(commandBuffer, &consts, sizeof(consts));
   radv_CmdDispatchBase(commandBuffer, 0, 0, 0, 256, 1, 1);

   /* Wait for NaN payload pre-fill before scattering active BLAS primitives. */
   vk_bvh_build_barrier_compute_to_compute(commandBuffer, true);

   /* Pass 2: scatter active BLAS triangles/AABBs (indirect; 0 workgroups for TLAS or empty BLAS). */
   consts.mode = RADV_TOOLS_DECODE_MODE_PRIMS;
   radv_bvh_build_set_args(commandBuffer, &consts, sizeof(consts));

   const VkDispatchIndirect2InfoKHR dispatch_info = {
      .sType = VK_STRUCTURE_TYPE_DISPATCH_INDIRECT_2_INFO_KHR,
      .addressRange.address = src_va + offsetof(struct radv_accel_struct_header, tools_prim_dispatch_size),
      .addressRange.size = 12,
      .addressFlags = src->buffer ? src->buffer->address_flags : 0,
   };
   radv_CmdDispatchIndirect2KHR(commandBuffer, &dispatch_info);

   radv_meta_end(cmd_buffer);

   radv_resume_conditional_rendering(cmd_buffer);
}

VKAPI_ATTR VkBool32 VKAPI_CALL
radv_bc250_get_rtas_tools_visualization_procs(VkDevice _device, Bc250RtasToolsVisualizationProcs *out_procs)
{
   if (!_device || !out_procs || out_procs->abi_version != BC250_RTAS_TOOLS_VISUALIZATION_ABI_VERSION)
      return VK_FALSE;

   out_procs->reserved = 0;
   out_procs->cmd_write_size = radv_bc250_cmd_write_rtas_tools_visualization_size;
   out_procs->cmd_copy = radv_bc250_cmd_copy_rtas_tools_visualization;
   return VK_TRUE;
}
