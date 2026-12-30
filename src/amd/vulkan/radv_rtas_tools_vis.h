/* Copyright (c) 2026 D-Ogi */
/* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
 * Private hosted-driver contract (BD-488): DXR acceleration structure TOOLS_VISUALIZATION
 * postbuild size and VISUALIZATION_DECODE_FOR_TOOLS decode across GFX10-GFX12 (BVH4 and BVH8).
 */
#ifndef RADV_RTAS_TOOLS_VIS_H
#define RADV_RTAS_TOOLS_VIS_H

#include <stdint.h>
#include <vulkan/vulkan_core.h>

#ifdef __cplusplus
extern "C" {
#endif

#define BC250_RTAS_TOOLS_VISUALIZATION_QUERY_NAME  "bc250GetRtasToolsVisualizationProcs"
#define BC250_RTAS_TOOLS_VISUALIZATION_ABI_VERSION 1u

typedef void(VKAPI_PTR *PFN_bc250CmdWriteRtasToolsVisualizationSize)(VkCommandBuffer commandBuffer,
                                                                     VkAccelerationStructureKHR accelerationStructure,
                                                                     VkDeviceAddress dstAddress);
typedef void(VKAPI_PTR *PFN_bc250CmdCopyRtasToolsVisualization)(VkCommandBuffer commandBuffer,
                                                                VkAccelerationStructureKHR accelerationStructure,
                                                                VkDeviceAddress dstAddress);

typedef struct Bc250RtasToolsVisualizationProcs {
   uint32_t abi_version;
   uint32_t reserved;
   PFN_bc250CmdWriteRtasToolsVisualizationSize cmd_write_size;
   PFN_bc250CmdCopyRtasToolsVisualization cmd_copy;
} Bc250RtasToolsVisualizationProcs;

typedef VkBool32(VKAPI_PTR *PFN_bc250GetRtasToolsVisualizationProcs)(VkDevice device,
                                                                     Bc250RtasToolsVisualizationProcs *out_procs);

VKAPI_ATTR void VKAPI_CALL radv_bc250_cmd_write_rtas_tools_visualization_size(
   VkCommandBuffer commandBuffer, VkAccelerationStructureKHR accelerationStructure, VkDeviceAddress dstAddress);

VKAPI_ATTR void VKAPI_CALL radv_bc250_cmd_copy_rtas_tools_visualization(
   VkCommandBuffer commandBuffer, VkAccelerationStructureKHR accelerationStructure, VkDeviceAddress dstAddress);

VKAPI_ATTR VkBool32 VKAPI_CALL radv_bc250_get_rtas_tools_visualization_procs(
   VkDevice device, Bc250RtasToolsVisualizationProcs *out_procs);

static inline uint64_t
radv_rtas_tools_visualization_size(VkAccelerationStructureTypeKHR type, VkGeometryTypeKHR geometry_type,
                                   uint32_t geometry_count, uint64_t primitive_count)
{
   if (type == VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR)
      return 8ull + primitive_count * 64ull;
   if (type == VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR) {
      const uint64_t prim_stride = (geometry_type == VK_GEOMETRY_TYPE_AABBS_KHR) ? 24ull : 36ull;
      return 8ull + (uint64_t)geometry_count * 56ull + primitive_count * prim_stride;
   }
   return 0ull;
}

#ifdef __cplusplus
}
#endif

#endif /* RADV_RTAS_TOOLS_VIS_H */
