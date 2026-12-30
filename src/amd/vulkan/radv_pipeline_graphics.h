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

#ifndef RADV_PIPELINE_GRAPHICS_H
#define RADV_PIPELINE_GRAPHICS_H

#include "amdgfxregs.h"

#include "radv_descriptor_set.h"
#include "radv_graphics_state.h"
#include "radv_pipeline.h"
#include "radv_pipeline_layout.h"
#include "radv_shader.h"
#include "radv_bc250_pipeline_plan.h"
#include "radv_bc250_idx_cost.h"
#include "radv_shader_graphics.h"

#include "vk_graphics_state.h"

#define VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO_RADV (VkStructureType)2000290001

#define VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO_RADV_cast VkGraphicsPipelineCreateInfoRADV

typedef struct VkGraphicsPipelineCreateInfoRADV {
   VkStructureType sType;
   const void *pNext;
   uint32_t custom_blend_mode;
} VkGraphicsPipelineCreateInfoRADV;

struct radv_bc250_sw_vrs_lazy {
   uint32_t ref_cnt;
   simple_mtx_t mtx;
   int ready;
   struct radv_shader *fs;

   /* Pipeline-local specializations. Bit i publishes fixed_fs[i] under
    * the same mutex as the generic shader and its retained NIR.
    */
   int fixed_ready;
   struct radv_shader *fixed_fs[3];

   void *serialized_nir;
   size_t serialized_nir_size;
   struct vk_pipeline_cache_object *nir_cache_obj;
   struct vk_pipeline_cache_object *fs_hash_cache_obj;
   bool keep_nir_after_compile;
   bool error_logged;
   uint32_t error_count;

   blake3_hash sw_vrs_nir_blake3;
   blake3_hash sw_vrs_fs_blake3;

   struct radv_shader_stage_key stage_key;
   struct radv_shader_layout layout;
   struct radv_graphics_state_key gfx_state;
   blake3_hash shader_blake3;
};

struct radv_graphics_pipeline {
   struct radv_pipeline base;

   /* Final, declared RTV state. Never inferred from a bound render pass. */
   uint8_t tir_pgp_forced_samples;
   uint8_t tir_pgp_output_samples;
   bool bc250_pgp_so_capture;
   struct bc250_pgp_so_table *bc250_pgp_so_table;

   uint64_t dynamic_states;
   uint64_t needed_dynamic_state;

   VkShaderStageFlags active_stages;
   /* RADV_BC250_ASYNC_COMPILE: the background job, and the shader set bound once bc250_opt_ready is set
    * (acquire/release); base.shaders keeps the unoptimized binaries until the pipeline is destroyed. */
   struct radv_bc250_async_job *bc250_async;
   struct radv_shader *bc250_opt_shaders[MESA_VULKAN_SHADER_STAGES];
   int bc250_opt_ready;
   /* BC-250 SW-VRS lazy PS specialization (ref-counted across GPL fast-links) and
    * pipeline-private Tier 2 per-primitive rate FS variant. */
   struct radv_bc250_sw_vrs_lazy *bc250_sw_vrs_lazy;
   struct radv_shader *bc250_rate_fs;
   VkPipeline bc250_task_pipeline;
   VkPipeline bc250_setup_pipeline;
   bool bc250_shared_setup; /* Setup pipeline and layout owned by the device meta cache. */
   /* BD-119: the producer of this pipeline contains the GDS TASK-invocation counter, so a draw with it
    * needs the queue's shader-query GDS region. False wherever the winsys programs no GDS partition,
    * and then the counter is not in the shader either (radv_bc250_prepare_task). */
   bool bc250_task_gds;
   /* BD-119: this pipeline carries an APPLICATION TASK (amplification) stage, so its producer is the
    * one the defect is about. False for a mesh-only pipeline whose producer is the internal synthetic
    * one, which contains no GDS access and is refused by nothing (radv_bc250_prepare_task). */
   bool bc250_task_app;
   VkPipelineLayout bc250_task_layout;
   /* RADV_BC250_MESH_IDXPASS: index-pass compute pipeline (+ its layout) and the indexed-draw pipeline. */
   VkPipeline bc250_idx_cs;
   VkPipeline bc250_idx_gfx;
   VkPipelineLayout bc250_idx_layout;
   /* Indirect draws: the setup pass (+ its layout) and the indirect index pass. */
   VkPipeline bc250_idx_setup;
   VkPipeline bc250_idx_setup_batch;
   VkPipelineLayout bc250_idx_setup_layout;
   VkPipeline bc250_idx_cs_ind;
   uint16_t bc250_idx_vertices, bc250_idx_primitives;
   uint32_t bc250_idx_vertex_stride;
   uint32_t bc250_idx_output_bytes; /* Experimental stored outputs, bytes per logical group. */
   bool bc250_idx_automatic;
   struct radv_bc250_idx_cost bc250_idx_cost;
   uint32_t bc250_payload_stride;
   bool bc250_ordered;
   uint32_t bc250_direct_split_pieces;
   /* RADV_BC250_SPLIT_PREP_FREE: the fragment shader's effects do not depend
    * on the order of its primitives (radv_bc250.c, bc250_fs_order_independent). */
   bool bc250_split_order_free;
   struct radv_bc250_pipeline_plan bc250_plan;

   struct radv_dynamic_state dynamic_state;

   struct radv_ia_multi_vgt_param_helpers ia_multi_vgt_param;

   /* Last pre-PS API stage */
   mesa_shader_stage last_vgt_api_stage;

   /* Custom blend mode for internal operations. */
   unsigned custom_blend_mode;

   /* Whether the pipeline uses out-of-order rasterization. */
   bool uses_out_of_order_rast;

   /* Rasterization stream from VkPipelineRasterizationStateStreamCreateInfoEXT. */
   uint8_t rasterization_stream;

   /* Whether the pipeline uses a VRS attachment. */
   bool uses_vrs_attachment;

   /* Whether depth/stencil states must be ignored because the pipeline has no depth/stencil attachments. */
   bool ignore_ds_state;

   /* Whether the pipeline imported binaries. */
   bool has_pipeline_binaries;
};

RADV_DECL_PIPELINE_DOWNCAST(graphics, RADV_PIPELINE_GRAPHICS)

struct radv_retained_shaders {
   struct {
      void *serialized_nir;
      size_t serialized_nir_size;
      unsigned char shader_blake3[BLAKE3_KEY_LEN];
      struct radv_shader_stage_key key;
   } stages[MESA_VULKAN_SHADER_STAGES];
};

struct radv_graphics_lib_pipeline {
   struct radv_graphics_pipeline base;

   struct vk_graphics_pipeline_state graphics_state;

   /* For vk_graphics_pipeline_state */
   void *state_data;

   struct radv_pipeline_layout layout;

   VkGraphicsPipelineLibraryFlagsEXT lib_flags;

   bool bc250_source_only;
   struct radv_retained_shaders retained_shaders;

   void *mem_ctx;

   unsigned stage_count;
   VkPipelineShaderStageCreateInfo *stages;
   struct radv_shader_stage_key stage_keys[MESA_VULKAN_SHADER_STAGES];
};

RADV_DECL_PIPELINE_DOWNCAST(graphics_lib, RADV_PIPELINE_GRAPHICS_LIB)

static inline bool
radv_pipeline_has_stage(const struct radv_graphics_pipeline *pipeline, mesa_shader_stage stage)
{
   return pipeline->base.shaders[stage];
}

void radv_destroy_graphics_pipeline(struct radv_device *device, struct radv_graphics_pipeline *pipeline);

struct radv_shader *radv_graphics_pipeline_get_sw_vrs_fs(struct radv_device *device,
                                                         struct radv_graphics_pipeline *pipeline);

struct radv_shader *radv_bc250_get_fixed_vrs_fs(struct radv_device *device,
                                                struct radv_graphics_pipeline *pipeline, unsigned rate);

VkResult radv_bc250_pipeline_link_vrs(struct radv_device *device, struct radv_graphics_pipeline *pipeline,
                                      const struct vk_graphics_pipeline_state *vk_state, bool no16_logical16,
                                      bool has_tir, bool is_gpl_fast_link);

void radv_destroy_graphics_lib_pipeline(struct radv_device *device, struct radv_graphics_lib_pipeline *pipeline);

struct radv_graphics_pipeline_key {
   struct radv_graphics_state_key gfx_state;

   struct radv_shader_stage_key stage_info[MESA_VULKAN_SHADER_STAGES];
};

struct radv_graphics_pipeline_state {
   uint8_t bc250_pgp_so_link_hash[32];
   struct vk_rasterization_state bc250_pgp_so_rs;
   uint32_t tir_pgp_output_samples;
   uint32_t tir_pgp_output_mask;
   struct vk_graphics_pipeline_state vk;
   void *vk_data;

   bool compilation_required;

   struct radv_shader_stage *stages;

   struct radv_graphics_pipeline_key key;

   struct radv_pipeline_layout layout;
   /* radv_no16.h: an admitted 16-sample request without attachments. */
   bool no16_logical16;

   blake3_hash libs_blake3;
};

void radv_graphics_pipeline_hash(const struct radv_device *device, const struct radv_graphics_pipeline_state *gfx_state,
                                 unsigned char *hash);

VkResult radv_generate_graphics_pipeline_state(struct radv_device *device,
                                               const VkGraphicsPipelineCreateInfo *pCreateInfo,
                                               struct radv_graphics_pipeline_state *gfx_state);

void radv_graphics_pipeline_state_finish(struct radv_device *device, struct radv_graphics_pipeline_state *gfx_state);

#endif /* RADV_PIPELINE_GRAPHICS_H */
