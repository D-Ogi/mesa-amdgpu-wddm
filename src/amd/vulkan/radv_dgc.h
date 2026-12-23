/*
 * Copyright © 2024 Valve Corporation
 *
 * SPDX-License-Identifier: MIT
 */
/* Changes for Nagi (amdgpu-wddm): Copyright (c) 2026 D-Ogi. PolyForm Noncommercial License 1.0.0, see NOTICE. */

#ifndef RADV_DGC_H
#define RADV_DGC_H

#include "compiler/shader_enums.h"
#include "util/bitset.h"

#include "radv_constants.h"

#include "vk_device_generated_commands.h"

struct radv_cmd_buffer;
struct radv_device;

/* The dwords of the push constant and push data space. */
#define RADV_DGC_PUSH_DWORDS (MAX_PUSH_DATA_SIZE / 4)

/* A shader can have inline push constants only in the first 64 dwords (radv_shader_info.inline_push_constant_mask
 * has one bit for each), and push constants fill them.
 */
#define RADV_DGC_INLINE_PUSH_DWORDS 64
static_assert(RADV_DGC_PUSH_DWORDS >= RADV_DGC_INLINE_PUSH_DWORDS, "push space smaller than the inline dwords");

struct radv_indirect_command_layout {
   struct vk_indirect_command_layout vk;

   /* The push dwords that a token of the layout writes, the offset in the sequence of the value of each, and the
    * dword that receives the sequence index.
    */
   BITSET_DECLARE(push_constant_mask, RADV_DGC_PUSH_DWORDS);
   uint32_t push_constant_offsets[RADV_DGC_PUSH_DWORDS];
   BITSET_DECLARE(sequence_index_mask, RADV_DGC_PUSH_DWORDS);
   bool bc250_pc_stages_valid;

   VkPipelineLayout pipeline_layout;
   VkPipeline pipeline;
};

VK_DEFINE_NONDISP_HANDLE_CASTS(radv_indirect_command_layout, vk.base, VkIndirectCommandsLayoutEXT,
                               VK_OBJECT_TYPE_INDIRECT_COMMANDS_LAYOUT_EXT)

/* The first RADV_DGC_INLINE_PUSH_DWORDS dwords of a push map, one bit for each. */
static inline uint64_t
radv_dgc_push_map_inline(const BITSET_WORD *map)
{
   static_assert(BITSET_WORDBITS == 32, "two words of a push map make 64 dwords");
   return (uint64_t)map[0] | (uint64_t)map[1] << 32;
}

struct radv_indirect_execution_set {
   struct vk_object_base base;

   struct radeon_winsys_bo *bo;
   uint64_t va;
   uint8_t *mapped_ptr;

   uint32_t stride;

   uint32_t cs_num_dw;
   bool uses_grid_base_sgpr;
   bool uses_upload_sgpr;
   bool uses_indirect_descriptors_sgpr;
   bool uses_cs_state_sgpr;
   uint16_t push_constant_size;

   uint32_t compute_scratch_size_per_wave;
   uint32_t compute_scratch_waves;

   bool descriptor_heap;
};

VK_DEFINE_NONDISP_HANDLE_CASTS(radv_indirect_execution_set, base, VkIndirectExecutionSetEXT,
                               VK_OBJECT_TYPE_INDIRECT_EXECUTION_SET_EXT);

uint32_t radv_dgc_get_buffer_alignment(const struct radv_device *device);

uint32_t radv_get_indirect_main_cmdbuf_offset(const VkGeneratedCommandsInfoEXT *pGeneratedCommandsInfo);
uint32_t radv_get_indirect_ace_cmdbuf_offset(const VkGeneratedCommandsInfoEXT *pGeneratedCommandsInfo);

uint32_t radv_get_indirect_main_cmdbuf_size(const VkGeneratedCommandsInfoEXT *pGeneratedCommandsInfo);
uint32_t radv_get_indirect_ace_cmdbuf_size(const VkGeneratedCommandsInfoEXT *pGeneratedCommandsInfo);

uint32_t radv_get_indirect_main_trailer_offset(const VkGeneratedCommandsInfoEXT *pGeneratedCommandsInfo);
uint32_t radv_get_indirect_ace_trailer_offset(const VkGeneratedCommandsInfoEXT *pGeneratedCommandsInfo);

void radv_prepare_dgc(struct radv_cmd_buffer *cmd_buffer, const VkGeneratedCommandsInfoEXT *pGeneratedCommandsInfo,
                      struct radv_cmd_buffer *state_cmd_buffer, bool cond_render_enabled);

bool radv_use_dgc_predication(struct radv_cmd_buffer *cmd_buffer,
                              const VkGeneratedCommandsInfoEXT *pGeneratedCommandsInfo);

struct radv_shader *radv_dgc_get_shader(const VkGeneratedCommandsPipelineInfoEXT *pipeline_info,
                                        const VkGeneratedCommandsShaderInfoEXT *eso_info, mesa_shader_stage stage);

#endif /* RADV_DGC_H */
