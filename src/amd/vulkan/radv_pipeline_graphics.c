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

#include "radv_s16f8_probe.h"
#include "nir/radv_nir_no16.h"
#include "util/u_compile_stack.h"
#include "meta/radv_meta.h"
#include "nir/nir.h"
#include "nir/nir_builder.h"
#include "nir/nir_serialize.h"
#include "tools/radv_rmv.h"
#include "util/mesa-blake3.h"
#include "util/os_time.h"
#include "radv_device.h"
#include "radv_bc250.h"
#include "radv_bc250_mesh_contract.h"
#include "radv_entrypoints.h"
#include "radv_formats.h"
#include "radv_physical_device.h"
#include "radv_tir.h"
#include "radv_pgp_so.h"
#include "radv_pipeline_binary.h"
#include "radv_pipeline_cache.h"
#include "radv_pipeline_stage_cover.h"
#include "radv_shader.h"
#include "shader_enums.h"
#include "vk_pipeline.h"
#include "vk_pipeline_cache.h"
#include "vk_util.h"

#include "ac_shader_util.h"
#include "radv_bc250_vrs_route.h"

static struct radv_bc250_sw_vrs_lazy *
radv_bc250_sw_vrs_lazy_ref(struct radv_bc250_sw_vrs_lazy *lazy)
{
   if (lazy)
      p_atomic_inc(&lazy->ref_cnt);
   return lazy;
}

static void
radv_bc250_sw_vrs_lazy_unref(struct radv_device *device, struct radv_bc250_sw_vrs_lazy *lazy)
{
   if (!lazy || !p_atomic_dec_zero(&lazy->ref_cnt))
      return;

   if (lazy->fs_hash_cache_obj)
      vk_pipeline_cache_object_unref(&device->vk, lazy->fs_hash_cache_obj);
   if (lazy->fs)
      radv_shader_unref(device, lazy->fs);
   for (unsigned i = 0; i < ARRAY_SIZE(lazy->fixed_fs); ++i) {
      if (lazy->fixed_fs[i])
         radv_shader_unref(device, lazy->fixed_fs[i]);
   }
   free(lazy->serialized_nir);
   if (lazy->nir_cache_obj)
      vk_pipeline_cache_object_unref(&device->vk, lazy->nir_cache_obj);
   for (uint32_t i = 0; i < lazy->layout.num_sets; i++) {
      if (lazy->layout.set[i].layout)
         vk_descriptor_set_layout_unref(&device->vk, &lazy->layout.set[i].layout->vk);
   }
   simple_mtx_destroy(&lazy->mtx);
   free(lazy);
}

static void
radv_bc250_sw_vrs_compute_keys(const blake3_hash pipeline_blake3, blake3_hash nir_key_out, blake3_hash fs_key_out)
{
   static const char nir_tag[] = "bc250-sw-vrs-nir-v1";
   static const char fs_tag[] = "bc250-sw-vrs-fs-v1";
   struct mesa_blake3 ctx;

   _mesa_blake3_init(&ctx);
   _mesa_blake3_update(&ctx, nir_tag, sizeof(nir_tag));
   _mesa_blake3_update(&ctx, pipeline_blake3, sizeof(blake3_hash));
   _mesa_blake3_final(&ctx, nir_key_out);

   _mesa_blake3_init(&ctx);
   _mesa_blake3_update(&ctx, fs_tag, sizeof(fs_tag));
   _mesa_blake3_update(&ctx, pipeline_blake3, sizeof(blake3_hash));
   _mesa_blake3_final(&ctx, fs_key_out);
}

static bool
radv_is_static_vrs_enabled(const struct vk_graphics_pipeline_state *state)
{
   if (!state->fsr)
      return false;

   return state->fsr->fragment_size.width != 1 || state->fsr->fragment_size.height != 1 ||
          state->fsr->combiner_ops[0] != VK_FRAGMENT_SHADING_RATE_COMBINER_OP_KEEP_KHR ||
          state->fsr->combiner_ops[1] != VK_FRAGMENT_SHADING_RATE_COMBINER_OP_KEEP_KHR;
}

static bool
radv_pipeline_has_ds_attachments(const struct vk_render_pass_state *rp)
{
   return rp->depth_attachment_format != VK_FORMAT_UNDEFINED || rp->stencil_attachment_format != VK_FORMAT_UNDEFINED;
}

static bool
radv_pipeline_has_color_attachments(const struct vk_render_pass_state *rp)
{
   for (uint32_t i = 0; i < rp->color_attachment_count; ++i) {
      if (rp->color_attachment_formats[i] != VK_FORMAT_UNDEFINED)
         return true;
   }

   return false;
}

static bool
color_outputs_need_ps_epilog(const struct vk_graphics_pipeline_state *state,
                             VkGraphicsPipelineLibraryFlagBitsEXT lib_flags)
{
   /* Use a PS epilog when the fragment shader is compiled without the fragment output interface. */
   if ((state->shader_stages & VK_SHADER_STAGE_FRAGMENT_BIT) &&
       (lib_flags & VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_SHADER_BIT_EXT) &&
       !(lib_flags & VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_OUTPUT_INTERFACE_BIT_EXT))
      return true;

   /* These dynamic states need to compile PS epilogs on-demand. */
   if (BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_CB_BLEND_ENABLES) ||
       BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_CB_WRITE_MASKS) ||
       BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_CB_BLEND_EQUATIONS) ||
       BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_CB_LOGIC_OP_ENABLE) ||
       BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_MS_ALPHA_TO_ONE_ENABLE))
      return true;

   return false;
}

static bool
radv_pipeline_uses_vrs_attachment(const struct radv_graphics_pipeline *pipeline,
                                  const struct vk_graphics_pipeline_state *state)
{
   VkPipelineCreateFlags2 create_flags = pipeline->base.create_flags;
   if (state->rp)
      create_flags |= state->pipeline_flags;

   return (create_flags & VK_PIPELINE_CREATE_2_RENDERING_FRAGMENT_SHADING_RATE_ATTACHMENT_BIT_KHR) != 0;
}

static uint64_t
radv_dynamic_state_mask(VkDynamicState state)
{
   switch (state) {
   case VK_DYNAMIC_STATE_VIEWPORT:
      return RADV_DYNAMIC(VIEWPORT);
   case VK_DYNAMIC_STATE_SCISSOR:
      return RADV_DYNAMIC(SCISSOR);
   case VK_DYNAMIC_STATE_LINE_WIDTH:
      return RADV_DYNAMIC(LINE_WIDTH);
   case VK_DYNAMIC_STATE_DEPTH_BIAS:
      return RADV_DYNAMIC(DEPTH_BIAS);
   case VK_DYNAMIC_STATE_BLEND_CONSTANTS:
      return RADV_DYNAMIC(BLEND_CONSTANTS);
   case VK_DYNAMIC_STATE_DEPTH_BOUNDS:
      return RADV_DYNAMIC(DEPTH_BOUNDS);
   case VK_DYNAMIC_STATE_STENCIL_COMPARE_MASK:
      return RADV_DYNAMIC(STENCIL_COMPARE_MASK);
   case VK_DYNAMIC_STATE_STENCIL_WRITE_MASK:
      return RADV_DYNAMIC(STENCIL_WRITE_MASK);
   case VK_DYNAMIC_STATE_STENCIL_REFERENCE:
      return RADV_DYNAMIC(STENCIL_REFERENCE);
   case VK_DYNAMIC_STATE_DISCARD_RECTANGLE_EXT:
      return RADV_DYNAMIC(DISCARD_RECTANGLE);
   case VK_DYNAMIC_STATE_SAMPLE_LOCATIONS_EXT:
      return RADV_DYNAMIC(SAMPLE_LOCATIONS);
   case VK_DYNAMIC_STATE_LINE_STIPPLE:
      return RADV_DYNAMIC(LINE_STIPPLE);
   case VK_DYNAMIC_STATE_CULL_MODE:
      return RADV_DYNAMIC(CULL_MODE);
   case VK_DYNAMIC_STATE_FRONT_FACE:
      return RADV_DYNAMIC(FRONT_FACE);
   case VK_DYNAMIC_STATE_PRIMITIVE_TOPOLOGY:
      return RADV_DYNAMIC(PRIMITIVE_TOPOLOGY);
   case VK_DYNAMIC_STATE_DEPTH_TEST_ENABLE:
      return RADV_DYNAMIC(DEPTH_TEST_ENABLE);
   case VK_DYNAMIC_STATE_DEPTH_WRITE_ENABLE:
      return RADV_DYNAMIC(DEPTH_WRITE_ENABLE);
   case VK_DYNAMIC_STATE_DEPTH_COMPARE_OP:
      return RADV_DYNAMIC(DEPTH_COMPARE_OP);
   case VK_DYNAMIC_STATE_DEPTH_BOUNDS_TEST_ENABLE:
      return RADV_DYNAMIC(DEPTH_BOUNDS_TEST_ENABLE);
   case VK_DYNAMIC_STATE_STENCIL_TEST_ENABLE:
      return RADV_DYNAMIC(STENCIL_TEST_ENABLE);
   case VK_DYNAMIC_STATE_STENCIL_OP:
      return RADV_DYNAMIC(STENCIL_OP);
   case VK_DYNAMIC_STATE_VERTEX_INPUT_BINDING_STRIDE:
      return RADV_DYNAMIC(VERTEX_INPUT_BINDING_STRIDE);
   case VK_DYNAMIC_STATE_FRAGMENT_SHADING_RATE_KHR:
      return RADV_DYNAMIC(FRAGMENT_SHADING_RATE);
   case VK_DYNAMIC_STATE_PATCH_CONTROL_POINTS_EXT:
      return RADV_DYNAMIC(PATCH_CONTROL_POINTS);
   case VK_DYNAMIC_STATE_RASTERIZER_DISCARD_ENABLE:
      return RADV_DYNAMIC(RASTERIZER_DISCARD_ENABLE);
   case VK_DYNAMIC_STATE_DEPTH_BIAS_ENABLE:
      return RADV_DYNAMIC(DEPTH_BIAS_ENABLE);
   case VK_DYNAMIC_STATE_LOGIC_OP_EXT:
      return RADV_DYNAMIC(LOGIC_OP);
   case VK_DYNAMIC_STATE_PRIMITIVE_RESTART_ENABLE:
      return RADV_DYNAMIC(PRIMITIVE_RESTART_ENABLE);
   case VK_DYNAMIC_STATE_COLOR_WRITE_ENABLE_EXT:
      return RADV_DYNAMIC(COLOR_WRITE_ENABLE);
   case VK_DYNAMIC_STATE_VERTEX_INPUT_EXT:
      return RADV_DYNAMIC(VERTEX_INPUT);
   case VK_DYNAMIC_STATE_POLYGON_MODE_EXT:
      return RADV_DYNAMIC(POLYGON_MODE);
   case VK_DYNAMIC_STATE_TESSELLATION_DOMAIN_ORIGIN_EXT:
      return RADV_DYNAMIC(TESS_DOMAIN_ORIGIN);
   case VK_DYNAMIC_STATE_LOGIC_OP_ENABLE_EXT:
      return RADV_DYNAMIC(LOGIC_OP_ENABLE);
   case VK_DYNAMIC_STATE_LINE_STIPPLE_ENABLE_EXT:
      return RADV_DYNAMIC(LINE_STIPPLE_ENABLE);
   case VK_DYNAMIC_STATE_ALPHA_TO_COVERAGE_ENABLE_EXT:
      return RADV_DYNAMIC(ALPHA_TO_COVERAGE_ENABLE);
   case VK_DYNAMIC_STATE_SAMPLE_MASK_EXT:
      return RADV_DYNAMIC(SAMPLE_MASK);
   case VK_DYNAMIC_STATE_DEPTH_CLIP_ENABLE_EXT:
      return RADV_DYNAMIC(DEPTH_CLIP_ENABLE);
   case VK_DYNAMIC_STATE_CONSERVATIVE_RASTERIZATION_MODE_EXT:
      return RADV_DYNAMIC(CONSERVATIVE_RAST_MODE);
   case VK_DYNAMIC_STATE_DEPTH_CLIP_NEGATIVE_ONE_TO_ONE_EXT:
      return RADV_DYNAMIC(DEPTH_CLIP_NEGATIVE_ONE_TO_ONE);
   case VK_DYNAMIC_STATE_PROVOKING_VERTEX_MODE_EXT:
      return RADV_DYNAMIC(PROVOKING_VERTEX_MODE);
   case VK_DYNAMIC_STATE_DEPTH_CLAMP_ENABLE_EXT:
      return RADV_DYNAMIC(DEPTH_CLAMP_ENABLE);
   case VK_DYNAMIC_STATE_COLOR_WRITE_MASK_EXT:
      return RADV_DYNAMIC(COLOR_WRITE_MASK);
   case VK_DYNAMIC_STATE_COLOR_BLEND_ENABLE_EXT:
      return RADV_DYNAMIC(COLOR_BLEND_ENABLE);
   case VK_DYNAMIC_STATE_RASTERIZATION_SAMPLES_EXT:
      return RADV_DYNAMIC(RASTERIZATION_SAMPLES);
   case VK_DYNAMIC_STATE_LINE_RASTERIZATION_MODE_EXT:
      return RADV_DYNAMIC(LINE_RASTERIZATION_MODE);
   case VK_DYNAMIC_STATE_COLOR_BLEND_EQUATION_EXT:
      return RADV_DYNAMIC(COLOR_BLEND_EQUATION);
   case VK_DYNAMIC_STATE_DISCARD_RECTANGLE_ENABLE_EXT:
      return RADV_DYNAMIC(DISCARD_RECTANGLE_ENABLE);
   case VK_DYNAMIC_STATE_DISCARD_RECTANGLE_MODE_EXT:
      return RADV_DYNAMIC(DISCARD_RECTANGLE_MODE);
   case VK_DYNAMIC_STATE_ATTACHMENT_FEEDBACK_LOOP_ENABLE_EXT:
      return RADV_DYNAMIC(ATTACHMENT_FEEDBACK_LOOP_ENABLE);
   case VK_DYNAMIC_STATE_SAMPLE_LOCATIONS_ENABLE_EXT:
      return RADV_DYNAMIC(SAMPLE_LOCATIONS_ENABLE);
   case VK_DYNAMIC_STATE_ALPHA_TO_ONE_ENABLE_EXT:
      return RADV_DYNAMIC(ALPHA_TO_ONE_ENABLE);
   case VK_DYNAMIC_STATE_DEPTH_CLAMP_RANGE_EXT:
      return RADV_DYNAMIC(DEPTH_CLAMP_RANGE);
   case VK_DYNAMIC_STATE_VIEWPORT_WITH_COUNT:
      return RADV_DYNAMIC(VIEWPORT) | RADV_DYNAMIC(VIEWPORT_WITH_COUNT);
   case VK_DYNAMIC_STATE_SCISSOR_WITH_COUNT:
      return RADV_DYNAMIC(SCISSOR) | RADV_DYNAMIC(SCISSOR_WITH_COUNT);
   default:
      UNREACHABLE("Unhandled dynamic state");
   }
}

#define RADV_DYNAMIC_CB_STATES                                                                                         \
   (RADV_DYNAMIC(LOGIC_OP_ENABLE) | RADV_DYNAMIC(LOGIC_OP) | RADV_DYNAMIC(COLOR_WRITE_ENABLE) |                        \
    RADV_DYNAMIC(COLOR_WRITE_MASK) | RADV_DYNAMIC(COLOR_BLEND_ENABLE) | RADV_DYNAMIC(COLOR_BLEND_EQUATION) |           \
    RADV_DYNAMIC(BLEND_CONSTANTS))

#define RADV_DYNAMIC_DS_STATES                                                                                         \
   (RADV_DYNAMIC(DEPTH_BOUNDS) | RADV_DYNAMIC(STENCIL_COMPARE_MASK) | RADV_DYNAMIC(STENCIL_WRITE_MASK) |               \
    RADV_DYNAMIC(STENCIL_REFERENCE) | RADV_DYNAMIC(DEPTH_TEST_ENABLE) | RADV_DYNAMIC(DEPTH_WRITE_ENABLE) |             \
    RADV_DYNAMIC(DEPTH_COMPARE_OP) | RADV_DYNAMIC(DEPTH_BOUNDS_TEST_ENABLE) | RADV_DYNAMIC(STENCIL_TEST_ENABLE) |      \
    RADV_DYNAMIC(STENCIL_OP))

static bool
radv_pipeline_is_blend_enabled(const struct radv_graphics_pipeline *pipeline, const struct vk_color_blend_state *cb)
{
   /* If we don't know then we have to assume that blend may be enabled. cb may also be NULL in this
    * case.
    */
   if (pipeline->dynamic_states & (RADV_DYNAMIC(COLOR_BLEND_ENABLE) | RADV_DYNAMIC(COLOR_WRITE_MASK)))
      return true;

   /* If we have the blend enable state, then cb being NULL indicates no attachments are written. */
   if (cb) {
      for (uint32_t i = 0; i < cb->attachment_count; i++) {
         if (cb->attachments[i].write_mask && cb->attachments[i].blend_enable)
            return true;
      }
   }

   return false;
}

static uint64_t
radv_pipeline_needed_dynamic_state(const struct radv_device *device, const struct radv_graphics_pipeline *pipeline,
                                   const struct vk_graphics_pipeline_state *state)
{
   const struct radv_physical_device *pdev = radv_device_physical(device);
   bool raster_enabled =
      !state->rs->rasterizer_discard_enable || (pipeline->dynamic_states & RADV_DYNAMIC(RASTERIZER_DISCARD_ENABLE));
   uint64_t states = RADV_DYNAMIC_ALL;

   if (pdev->info.gfx_level < GFX10_3 && !pdev->bc250_sw_vrs)
      states &= ~RADV_DYNAMIC(FRAGMENT_SHADING_RATE);

   /* Disable dynamic states that are useless to mesh shading. */
   if (radv_pipeline_has_stage(pipeline, MESA_SHADER_MESH)) {
      if (!raster_enabled)
         return RADV_DYNAMIC(RASTERIZER_DISCARD_ENABLE);

      states &= ~(RADV_DYNAMIC(VERTEX_INPUT) | RADV_DYNAMIC(VERTEX_INPUT_BINDING_STRIDE) |
                  RADV_DYNAMIC(PRIMITIVE_RESTART_ENABLE) | RADV_DYNAMIC(PRIMITIVE_TOPOLOGY));
   }

   /* Disable dynamic states that are useless when rasterization is disabled. */
   if (!raster_enabled) {
      states = RADV_DYNAMIC(RASTERIZER_DISCARD_ENABLE);

      if (state->ia)
         states |= RADV_DYNAMIC(PRIMITIVE_TOPOLOGY) | RADV_DYNAMIC(PRIMITIVE_RESTART_ENABLE);

      if (state->vi)
         states |= RADV_DYNAMIC(VERTEX_INPUT) | RADV_DYNAMIC(VERTEX_INPUT_BINDING_STRIDE);

      if (pipeline->active_stages & VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT)
         states |= RADV_DYNAMIC(PATCH_CONTROL_POINTS) | RADV_DYNAMIC(TESS_DOMAIN_ORIGIN);

      return states;
   }

   if (!state->rs->depth_bias.enable && !(pipeline->dynamic_states & RADV_DYNAMIC(DEPTH_BIAS_ENABLE)))
      states &= ~RADV_DYNAMIC(DEPTH_BIAS);

   if (!(pipeline->dynamic_states & RADV_DYNAMIC(DEPTH_BOUNDS_TEST_ENABLE)) &&
       (!state->ds || !state->ds->depth.bounds_test.enable))
      states &= ~RADV_DYNAMIC(DEPTH_BOUNDS);

   if (!(pipeline->dynamic_states & RADV_DYNAMIC(STENCIL_TEST_ENABLE)) &&
       (!state->ds || !state->ds->stencil.test_enable))
      states &= ~(RADV_DYNAMIC(STENCIL_COMPARE_MASK) | RADV_DYNAMIC(STENCIL_WRITE_MASK) |
                  RADV_DYNAMIC(STENCIL_REFERENCE) | RADV_DYNAMIC(STENCIL_OP));

   if (!(pipeline->dynamic_states & RADV_DYNAMIC(DISCARD_RECTANGLE_ENABLE)) && (!state->dr || !state->dr->rectangle_count))
      states &= ~RADV_DYNAMIC(DISCARD_RECTANGLE);

   if (!(pipeline->dynamic_states & RADV_DYNAMIC(SAMPLE_LOCATIONS_ENABLE)) &&
       (!state->ms || !state->ms->sample_locations_enable))
      states &= ~RADV_DYNAMIC(SAMPLE_LOCATIONS);

   if (!radv_pipeline_is_blend_enabled(pipeline, state->cb))
      states &= ~RADV_DYNAMIC(BLEND_CONSTANTS);

   if (!(pipeline->active_stages & VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT))
      states &= ~(RADV_DYNAMIC(PATCH_CONTROL_POINTS) | RADV_DYNAMIC(TESS_DOMAIN_ORIGIN));

   if (pipeline->dynamic_states & RADV_DYNAMIC(VERTEX_INPUT))
      states &= ~RADV_DYNAMIC(VERTEX_INPUT_BINDING_STRIDE);

   if (!radv_pipeline_has_color_attachments(state->rp))
      states &= ~RADV_DYNAMIC_CB_STATES;

   if (!radv_pipeline_has_ds_attachments(state->rp))
      states &= ~RADV_DYNAMIC_DS_STATES;

   return states;
}

#define ALL_GRAPHICS_LIB_FLAGS                                                                                         \
   (VK_GRAPHICS_PIPELINE_LIBRARY_VERTEX_INPUT_INTERFACE_BIT_EXT |                                                      \
    VK_GRAPHICS_PIPELINE_LIBRARY_PRE_RASTERIZATION_SHADERS_BIT_EXT |                                                   \
    VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_SHADER_BIT_EXT |                                                             \
    VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_OUTPUT_INTERFACE_BIT_EXT)

static void
radv_pipeline_import_graphics_info(struct radv_graphics_pipeline *pipeline,
                                   const VkGraphicsPipelineCreateInfo *pCreateInfo)
{
   /* Mark all states declared dynamic at pipeline creation. */
   if (pCreateInfo->pDynamicState) {
      uint32_t count = pCreateInfo->pDynamicState->dynamicStateCount;
      for (uint32_t s = 0; s < count; s++) {
         pipeline->dynamic_states |= radv_dynamic_state_mask(pCreateInfo->pDynamicState->pDynamicStates[s]);
      }
   }

   /* Mark all active stages at pipeline creation. */
   for (uint32_t i = 0; i < pCreateInfo->stageCount; i++) {
      const VkPipelineShaderStageCreateInfo *sinfo = &pCreateInfo->pStages[i];

      pipeline->active_stages |= sinfo->stage;
   }

   if (pipeline->active_stages & VK_SHADER_STAGE_MESH_BIT_EXT) {
      pipeline->last_vgt_api_stage = MESA_SHADER_MESH;
   } else {
      pipeline->last_vgt_api_stage = util_last_bit(pipeline->active_stages & BITFIELD_MASK(MESA_SHADER_FRAGMENT)) - 1;
   }
}

static bool
radv_should_import_lib_binaries(const VkPipelineCreateFlags2 create_flags)
{
   return !(create_flags & (VK_PIPELINE_CREATE_2_LINK_TIME_OPTIMIZATION_BIT_EXT |
                            VK_PIPELINE_CREATE_2_RETAIN_LINK_TIME_OPTIMIZATION_INFO_BIT_EXT));
}

static void
radv_graphics_pipeline_import_lib(struct radv_graphics_pipeline *pipeline, struct radv_graphics_lib_pipeline *lib,
                                  bool import_pipeline_binaries)
{
   bool import_binaries = false;

   /* There should be no common blocks between a lib we import and the current
    * pipeline we're building.
    */
   assert((pipeline->active_stages & lib->base.active_stages) == 0);

   pipeline->dynamic_states |= lib->base.dynamic_states;
   pipeline->active_stages |= lib->base.active_stages;

   /* Import binaries when LTO is disabled and when the library doesn't retain any shaders. */
   if (!import_pipeline_binaries &&
       (lib->base.has_pipeline_binaries || radv_should_import_lib_binaries(pipeline->base.create_flags))) {
      import_binaries = true;
   }

   if (import_binaries) {
      /* Import the compiled shaders. */
      for (uint32_t s = 0; s < ARRAY_SIZE(lib->base.base.shaders); s++) {
         if (!lib->base.base.shaders[s])
            continue;

         pipeline->base.shaders[s] = radv_shader_ref(lib->base.base.shaders[s]);
      }

      /* Import the GS copy shader if present. */
      if (lib->base.base.gs_copy_shader) {
         assert(!pipeline->base.gs_copy_shader);
         pipeline->base.gs_copy_shader = radv_shader_ref(lib->base.base.gs_copy_shader);
      }

      if (lib->base.bc250_sw_vrs_lazy && !pipeline->bc250_sw_vrs_lazy)
         pipeline->bc250_sw_vrs_lazy = radv_bc250_sw_vrs_lazy_ref(lib->base.bc250_sw_vrs_lazy);
   }
}

static bool
radv_pipeline_uses_ds_feedback_loop(const struct radv_graphics_pipeline *pipeline,
                                    const struct vk_graphics_pipeline_state *state)
{
   VkPipelineCreateFlags2 create_flags = pipeline->base.create_flags;
   if (state->rp)
      create_flags |= state->pipeline_flags;

   return (create_flags & VK_PIPELINE_CREATE_2_DEPTH_STENCIL_ATTACHMENT_FEEDBACK_LOOP_BIT_EXT) != 0;
}

static void
radv_pipeline_init_vertex_input_state(const struct radv_device *device, struct radv_graphics_pipeline *pipeline,
                                      const struct vk_graphics_pipeline_state *state)
{
   const struct radv_physical_device *pdev = radv_device_physical(device);
   const struct radv_shader *vs = radv_get_shader(pipeline->base.shaders, MESA_SHADER_VERTEX);
   struct radv_dynamic_state *dynamic = &pipeline->dynamic_state;

   if (vs->info.vs.use_per_attribute_vb_descs) {
      const enum amd_gfx_level gfx_level = pdev->info.gfx_level;
      const bool alpha_adjust = pdev->info.compiler_info.has_vtx_format_alpha_adjust_bug;
      const struct ac_vtx_format_info *vtx_info_table = ac_get_vtx_format_info_table(gfx_level, alpha_adjust);

      dynamic->vertex_input.bindings_match_attrib = true;

      u_foreach_bit (i, state->vi->attributes_valid) {
         uint32_t binding = state->vi->attributes[i].binding;
         uint32_t offset = state->vi->attributes[i].offset;

         dynamic->vertex_input.attribute_mask |= BITFIELD_BIT(i);
         dynamic->vertex_input.bindings[i] = binding;
         dynamic->vertex_input.bindings_match_attrib &= binding == i;

         if (state->vi->bindings[binding].input_rate) {
            dynamic->vertex_input.instance_rate_inputs |= BITFIELD_BIT(i);
            dynamic->vertex_input.divisors[i] = state->vi->bindings[binding].divisor;

            if (state->vi->bindings[binding].divisor == 0) {
               dynamic->vertex_input.zero_divisors |= BITFIELD_BIT(i);
            } else if (state->vi->bindings[binding].divisor > 1) {
               dynamic->vertex_input.nontrivial_divisors |= BITFIELD_BIT(i);
            }
         }

         dynamic->vertex_input.offsets[i] = offset;

         enum pipe_format format = radv_format_to_pipe_format(state->vi->attributes[i].format);
         const struct ac_vtx_format_info *vtx_info = &vtx_info_table[format];
         const uint32_t hw_format = vtx_info->hw_format[vtx_info->num_channels - 1];

         dynamic->vertex_input.formats[i] = format;
         uint8_t format_align_req_minus_1 = vtx_info->chan_byte_size >= 4 ? 3 : (vtx_info->element_size - 1);
         dynamic->vertex_input.format_align_req_minus_1[i] = format_align_req_minus_1;
         uint8_t component_align_req_minus_1 =
            MIN2(vtx_info->chan_byte_size ? vtx_info->chan_byte_size : vtx_info->element_size, 4) - 1;
         dynamic->vertex_input.component_align_req_minus_1[i] = component_align_req_minus_1;
         dynamic->vertex_input.format_sizes[i] = vtx_info->element_size;
         dynamic->vertex_input.alpha_adjust_lo |= (vtx_info->alpha_adjust & 0x1) << i;
         dynamic->vertex_input.alpha_adjust_hi |= (vtx_info->alpha_adjust >> 1) << i;
         if (G_008F0C_DST_SEL_X(vtx_info->dst_sel) == V_008F0C_SQ_SEL_Z) {
            dynamic->vertex_input.post_shuffle |= BITFIELD_BIT(i);
         }

         if (vtx_info->has_hw_format & BITFIELD_BIT(vtx_info->num_channels - 1)) {
            if (pdev->info.gfx_level >= GFX10) {
               dynamic->vertex_input.non_trivial_format[i] =
                  vtx_info->dst_sel | S_008F0C_FORMAT_GFX10(hw_format) |
                  S_008F0C_RESOURCE_LEVEL(pdev->info.compiler_info.has_desc_resource_level);
            } else {
               dynamic->vertex_input.non_trivial_format[i] = vtx_info->dst_sel |
                                                             S_008F0C_NUM_FORMAT((hw_format >> 4) & 0x7) |
                                                             S_008F0C_DATA_FORMAT(hw_format & 0xf);
            }
         } else {
            dynamic->vertex_input.nontrivial_formats |= BITFIELD_BIT(i);
         }
      }

      dynamic->vertex_input.vbo_misaligned_mask_invalid = dynamic->vertex_input.attribute_mask;
   } else {
      u_foreach_bit (i, vs->info.vs.vb_desc_usage_mask) {
         dynamic->vertex_input.bindings[i] = i;
      }
   }
}

static void
radv_pipeline_init_dynamic_state(const struct radv_device *device, struct radv_graphics_pipeline *pipeline,
                                 const struct vk_graphics_pipeline_state *state)
{
   const struct radv_physical_device *pdev = radv_device_physical(device);
   uint64_t needed_states = radv_pipeline_needed_dynamic_state(device, pipeline, state);
   struct radv_dynamic_state *dynamic = &pipeline->dynamic_state;
   uint64_t states = needed_states;

   /* Initialize non-zero values for default dynamic state. */
   dynamic->vk.rs.line.width = 1.0f;
   dynamic->vk.fsr.fragment_size.width = 1u;
   dynamic->vk.fsr.fragment_size.height = 1u;
   dynamic->vk.ds.depth.bounds_test.max = 1.0f;
   dynamic->vk.ds.stencil.front.compare_mask = ~0;
   dynamic->vk.ds.stencil.front.write_mask = ~0;
   dynamic->vk.ds.stencil.back.compare_mask = ~0;
   dynamic->vk.ds.stencil.back.write_mask = ~0;
   dynamic->vk.ms.rasterization_samples = VK_SAMPLE_COUNT_1_BIT;

   pipeline->needed_dynamic_state = needed_states;

   states &= ~pipeline->dynamic_states;

   /* Input assembly. */
   if (states & RADV_DYNAMIC(PRIMITIVE_TOPOLOGY)) {
      dynamic->vk.ia.primitive_topology = radv_translate_prim(state->ia->primitive_topology);
   }

   if (states & RADV_DYNAMIC(PRIMITIVE_RESTART_ENABLE)) {
      dynamic->vk.ia.primitive_restart_enable = state->ia->primitive_restart_enable;
   }

   /* Tessellation. */
   if (states & RADV_DYNAMIC(PATCH_CONTROL_POINTS)) {
      dynamic->vk.ts.patch_control_points = state->ts->patch_control_points;
   }

   if (states & RADV_DYNAMIC(TESS_DOMAIN_ORIGIN)) {
      dynamic->vk.ts.domain_origin = state->ts->domain_origin;
   }

   /* Viewport. */
   if (state->vp) {
      if (states & RADV_DYNAMIC(VIEWPORT)) {
         typed_memcpy(dynamic->vk.vp.viewports, state->vp->viewports, state->vp->viewport_count);
         for (unsigned i = 0; i < state->vp->viewport_count; i++)
            radv_get_viewport_xform(&dynamic->vk.vp.viewports[i], dynamic->vp_xform[i].scale,
                                    dynamic->vp_xform[i].translate);
      }

      if (states & RADV_DYNAMIC(VIEWPORT_WITH_COUNT)) {
         dynamic->vk.vp.viewport_count = state->vp->viewport_count;
      }

      /* Scissor. */
      if (states & RADV_DYNAMIC(SCISSOR)) {
         typed_memcpy(dynamic->vk.vp.scissors, state->vp->scissors, state->vp->scissor_count);
      }

      if (states & RADV_DYNAMIC(SCISSOR_WITH_COUNT)) {
         dynamic->vk.vp.scissor_count = state->vp->scissor_count;
      }

      if (states & RADV_DYNAMIC(DEPTH_CLIP_NEGATIVE_ONE_TO_ONE)) {
         dynamic->vk.vp.depth_clip_negative_one_to_one = state->vp->depth_clip_negative_one_to_one;
      }

      if (states & RADV_DYNAMIC(DEPTH_CLAMP_RANGE)) {
         dynamic->vk.vp.depth_clamp_mode = state->vp->depth_clamp_mode;
         dynamic->vk.vp.depth_clamp_range = state->vp->depth_clamp_range;
      }
   }

   /* Discard rectangles. */
   if (state->dr && (needed_states & RADV_DYNAMIC(DISCARD_RECTANGLE))) {
      dynamic->vk.dr.rectangle_count = state->dr->rectangle_count;
      if (states & RADV_DYNAMIC(DISCARD_RECTANGLE)) {
         typed_memcpy(dynamic->vk.dr.rectangles, state->dr->rectangles, state->dr->rectangle_count);
      }
   }

   /* Rasterization. */
   if (states & RADV_DYNAMIC(LINE_WIDTH)) {
      dynamic->vk.rs.line.width = state->rs->line.width;
   }

   if (states & RADV_DYNAMIC(DEPTH_BIAS)) {
      dynamic->vk.rs.depth_bias.constant_factor = state->rs->depth_bias.constant_factor;
      dynamic->vk.rs.depth_bias.clamp = state->rs->depth_bias.clamp;
      dynamic->vk.rs.depth_bias.slope_factor = state->rs->depth_bias.slope_factor;
      dynamic->vk.rs.depth_bias.representation = state->rs->depth_bias.representation;
   }

   if (states & RADV_DYNAMIC(CULL_MODE)) {
      dynamic->vk.rs.cull_mode = state->rs->cull_mode;
   }

   if (states & RADV_DYNAMIC(FRONT_FACE)) {
      dynamic->vk.rs.front_face = state->rs->front_face;
   }

   if (states & RADV_DYNAMIC(LINE_STIPPLE)) {
      dynamic->vk.rs.line.stipple.factor = state->rs->line.stipple.factor;
      dynamic->vk.rs.line.stipple.pattern = state->rs->line.stipple.pattern;
   }

   if (states & RADV_DYNAMIC(DEPTH_BIAS_ENABLE)) {
      dynamic->vk.rs.depth_bias.enable = state->rs->depth_bias.enable;
   }

   if (states & RADV_DYNAMIC(RASTERIZER_DISCARD_ENABLE)) {
      dynamic->vk.rs.rasterizer_discard_enable = state->rs->rasterizer_discard_enable;
   }

   if (states & RADV_DYNAMIC(POLYGON_MODE)) {
      dynamic->vk.rs.polygon_mode = radv_translate_fill(state->rs->polygon_mode);
   }

   if (states & RADV_DYNAMIC(LINE_STIPPLE_ENABLE)) {
      dynamic->vk.rs.line.stipple.enable = state->rs->line.stipple.enable;
   }

   if (states & RADV_DYNAMIC(DEPTH_CLIP_ENABLE)) {
      dynamic->vk.rs.depth_clip_enable = state->rs->depth_clip_enable;
   }

   if (states & RADV_DYNAMIC(CONSERVATIVE_RAST_MODE)) {
      dynamic->vk.rs.conservative_mode = state->rs->conservative_mode;
   }

   if (states & RADV_DYNAMIC(PROVOKING_VERTEX_MODE)) {
      dynamic->vk.rs.provoking_vertex = state->rs->provoking_vertex;
   }

   if (states & RADV_DYNAMIC(DEPTH_CLAMP_ENABLE)) {
      dynamic->vk.rs.depth_clamp_enable = state->rs->depth_clamp_enable;
   }

   if (states & RADV_DYNAMIC(LINE_RASTERIZATION_MODE)) {
      dynamic->vk.rs.line.mode = state->rs->line.mode;
   }

   /* Fragment shading rate. */
   if ((states & RADV_DYNAMIC(FRAGMENT_SHADING_RATE)) && state->fsr) {
      dynamic->vk.fsr = *state->fsr;
   }

   /* Multisample. */
   if (states & RADV_DYNAMIC(ALPHA_TO_COVERAGE_ENABLE)) {
      dynamic->vk.ms.alpha_to_coverage_enable = state->ms->alpha_to_coverage_enable;
   }

   if (states & RADV_DYNAMIC(ALPHA_TO_ONE_ENABLE)) {
      dynamic->vk.ms.alpha_to_one_enable = state->ms->alpha_to_one_enable;
   }

   if (states & RADV_DYNAMIC(SAMPLE_MASK)) {
      dynamic->vk.ms.sample_mask = state->ms->sample_mask & 0xffff;
   }

   if (states & RADV_DYNAMIC(RASTERIZATION_SAMPLES)) {
      dynamic->vk.ms.rasterization_samples = state->ms->rasterization_samples;
   }

   if (states & RADV_DYNAMIC(SAMPLE_LOCATIONS_ENABLE)) {
      dynamic->vk.ms.sample_locations_enable = state->ms->sample_locations_enable;
   }

   if (states & RADV_DYNAMIC(SAMPLE_LOCATIONS)) {
      unsigned count = state->ms->sample_locations->per_pixel * state->ms->sample_locations->grid_size.width *
                       state->ms->sample_locations->grid_size.height;

      dynamic->sample_location.per_pixel = state->ms->sample_locations->per_pixel;
      dynamic->sample_location.grid_size = state->ms->sample_locations->grid_size;
      dynamic->sample_location.count = count;
      typed_memcpy(&dynamic->sample_location.locations[0], state->ms->sample_locations->locations, count);
   }

   /* Depth stencil. */
   if (states & RADV_DYNAMIC(DEPTH_BOUNDS)) {
      dynamic->vk.ds.depth.bounds_test.min = state->ds->depth.bounds_test.min;
      dynamic->vk.ds.depth.bounds_test.max = state->ds->depth.bounds_test.max;
   }

   if (states & RADV_DYNAMIC(STENCIL_COMPARE_MASK)) {
      dynamic->vk.ds.stencil.front.compare_mask = state->ds->stencil.front.compare_mask;
      dynamic->vk.ds.stencil.back.compare_mask = state->ds->stencil.back.compare_mask;
   }

   if (states & RADV_DYNAMIC(STENCIL_WRITE_MASK)) {
      dynamic->vk.ds.stencil.front.write_mask = state->ds->stencil.front.write_mask;
      dynamic->vk.ds.stencil.back.write_mask = state->ds->stencil.back.write_mask;
   }

   if (states & RADV_DYNAMIC(STENCIL_REFERENCE)) {
      dynamic->vk.ds.stencil.front.reference = state->ds->stencil.front.reference;
      dynamic->vk.ds.stencil.back.reference = state->ds->stencil.back.reference;
   }

   if (states & RADV_DYNAMIC(DEPTH_TEST_ENABLE)) {
      dynamic->vk.ds.depth.test_enable = state->ds->depth.test_enable;
   }

   if (states & RADV_DYNAMIC(DEPTH_WRITE_ENABLE)) {
      dynamic->vk.ds.depth.write_enable = state->ds->depth.write_enable;
   }

   if (states & RADV_DYNAMIC(DEPTH_COMPARE_OP)) {
      dynamic->vk.ds.depth.compare_op = state->ds->depth.compare_op;
   }

   if (states & RADV_DYNAMIC(DEPTH_BOUNDS_TEST_ENABLE)) {
      dynamic->vk.ds.depth.bounds_test.enable = state->ds->depth.bounds_test.enable;
   }

   if (states & RADV_DYNAMIC(STENCIL_TEST_ENABLE)) {
      dynamic->vk.ds.stencil.test_enable = state->ds->stencil.test_enable;
   }

   if (states & RADV_DYNAMIC(STENCIL_OP)) {
      dynamic->vk.ds.stencil.front.op.compare = state->ds->stencil.front.op.compare;
      dynamic->vk.ds.stencil.front.op.fail = radv_translate_stencil_op(state->ds->stencil.front.op.fail);
      dynamic->vk.ds.stencil.front.op.pass = radv_translate_stencil_op(state->ds->stencil.front.op.pass);
      dynamic->vk.ds.stencil.front.op.depth_fail = radv_translate_stencil_op(state->ds->stencil.front.op.depth_fail);

      dynamic->vk.ds.stencil.back.op.compare = state->ds->stencil.back.op.compare;
      dynamic->vk.ds.stencil.back.op.fail = radv_translate_stencil_op(state->ds->stencil.back.op.fail);
      dynamic->vk.ds.stencil.back.op.pass = radv_translate_stencil_op(state->ds->stencil.back.op.pass);
      dynamic->vk.ds.stencil.back.op.depth_fail = radv_translate_stencil_op(state->ds->stencil.back.op.depth_fail);
   }

   /* Color blend. */
   /* Section 9.2 of the Vulkan 1.0.15 spec says:
    *
    *    pColorBlendState is [...] NULL if the pipeline has rasterization
    *    disabled or if the subpass of the render pass the pipeline is
    *    created against does not use any color attachments.
    */
   if (states & RADV_DYNAMIC(BLEND_CONSTANTS)) {
      typed_memcpy(dynamic->vk.cb.blend_constants, state->cb->blend_constants, 4);
   }

   if (states & RADV_DYNAMIC(LOGIC_OP)) {
      if ((pipeline->dynamic_states & RADV_DYNAMIC(LOGIC_OP_ENABLE)) || state->cb->logic_op_enable) {
         dynamic->vk.cb.logic_op = radv_translate_blend_logic_op(state->cb->logic_op);
      }
   }

   if (states & RADV_DYNAMIC(COLOR_WRITE_ENABLE)) {
      u_foreach_bit (i, state->cb->color_write_enables) {
         dynamic->color_write_enable |= BITFIELD_RANGE(i * 4, 4);
      }
   }

   if (states & RADV_DYNAMIC(LOGIC_OP_ENABLE)) {
      dynamic->vk.cb.logic_op_enable = state->cb->logic_op_enable;
   }

   if (states & RADV_DYNAMIC(COLOR_WRITE_MASK)) {
      for (unsigned i = 0; i < state->cb->attachment_count; i++) {
         dynamic->color_write_mask |= (uint32_t)state->cb->attachments[i].write_mask << (4 * i);
      }
   }

   if (states & RADV_DYNAMIC(COLOR_BLEND_ENABLE)) {
      for (unsigned i = 0; i < state->cb->attachment_count; i++) {
         dynamic->color_blend_enable |= state->cb->attachments[i].blend_enable << i;
      }
   }

   if (states & RADV_DYNAMIC(COLOR_BLEND_EQUATION)) {
      for (unsigned i = 0; i < state->cb->attachment_count; i++) {
         const struct vk_color_blend_attachment_state *att = &state->cb->attachments[i];

         radv_translate_blend_equation(pdev, att->color_blend_op, att->src_color_blend_factor,
                                       att->dst_color_blend_factor, att->alpha_blend_op, att->src_alpha_blend_factor,
                                       att->dst_alpha_blend_factor, &dynamic->blend_eq.att[i].cb_blend_control,
                                       &dynamic->blend_eq.att[i].sx_mrt_blend_opt);
      }

      dynamic->blend_eq.mrt0_is_dual_src = radv_can_enable_dual_src(&state->cb->attachments[0]);
   }

   if (states & RADV_DYNAMIC(DISCARD_RECTANGLE_ENABLE)) {
      dynamic->vk.dr.enable = state->dr->rectangle_count > 0;
   }

   if (states & RADV_DYNAMIC(DISCARD_RECTANGLE_MODE)) {
      dynamic->vk.dr.mode = state->dr->mode;
   }

   if (states & RADV_DYNAMIC(ATTACHMENT_FEEDBACK_LOOP_ENABLE)) {
      bool uses_ds_feedback_loop = radv_pipeline_uses_ds_feedback_loop(pipeline, state);

      dynamic->feedback_loop_aspects =
         uses_ds_feedback_loop ? (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT) : VK_IMAGE_ASPECT_NONE;
   }

   if (states & RADV_DYNAMIC(VERTEX_INPUT_BINDING_STRIDE)) {
      u_foreach_bit (i, state->vi->bindings_valid) {
         dynamic->vk.vi_binding_strides[i] = state->vi->bindings[i].stride;
      }
   }

   if (states & RADV_DYNAMIC(VERTEX_INPUT)) {
      radv_pipeline_init_vertex_input_state(device, pipeline, state);
   }

   for (uint32_t i = 0; i < MAX_RTS; i++) {
      dynamic->vk.cal.color_map[i] = state->cal ? state->cal->color_map[i] : i;
      dynamic->vk.ial.color_map[i] = state->ial ? state->ial->color_map[i] : i;
   }

   dynamic->vk.ial.depth_att = state->ial ? state->ial->depth_att : MESA_VK_ATTACHMENT_UNUSED;
   dynamic->vk.ial.stencil_att = state->ial ? state->ial->stencil_att : MESA_VK_ATTACHMENT_UNUSED;

   pipeline->dynamic_state.mask = states;
}

static bool
radv_pipeline_needs_noop_fs(struct radv_graphics_pipeline *pipeline, const struct radv_graphics_state_key *gfx_state)
{
   if (pipeline->base.type == RADV_PIPELINE_GRAPHICS &&
       !(radv_pipeline_to_graphics(&pipeline->base)->active_stages & VK_SHADER_STAGE_FRAGMENT_BIT))
      return true;

   if (pipeline->base.type == RADV_PIPELINE_GRAPHICS_LIB &&
       (gfx_state->lib_flags & VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_SHADER_BIT_EXT) &&
       !(radv_pipeline_to_graphics_lib(&pipeline->base)->base.active_stages & VK_SHADER_STAGE_FRAGMENT_BIT))
      return true;

   return false;
}

static struct radv_ps_epilog_key
radv_pipeline_generate_ps_epilog_key(const struct radv_compiler_info *compiler_info,
                                     const struct vk_graphics_pipeline_state *state,
                                     const struct radv_graphics_state_key *key)
{
   struct radv_ps_epilog_state ps_epilog = {0};

   if (state->ms && state->ms->alpha_to_coverage_enable)
      ps_epilog.need_src_alpha |= 0x1;

   if (state->cb) {
      for (uint32_t i = 0; i < state->cb->attachment_count; i++) {
         VkBlendOp eqRGB = state->cb->attachments[i].color_blend_op;
         VkBlendFactor srcRGB = state->cb->attachments[i].src_color_blend_factor;
         VkBlendFactor dstRGB = state->cb->attachments[i].dst_color_blend_factor;

         /* Ignore other blend targets if dual-source blending is enabled to prevent wrong
          * behaviour.
          */
         if (i > 0 && ps_epilog.mrt0_is_dual_src)
            continue;

         ps_epilog.color_write_mask |= (unsigned)state->cb->attachments[i].write_mask << (4 * i);
         if (!((ps_epilog.color_write_mask >> (i * 4)) & 0xf))
            continue;

         ps_epilog.color_blend_enable |= state->cb->attachments[i].blend_enable << i;

         if (!((ps_epilog.color_blend_enable >> i) & 0x1u))
            continue;

         if (i == 0 && !state->cb->logic_op_enable && radv_can_enable_dual_src(&state->cb->attachments[i])) {
            ps_epilog.mrt0_is_dual_src = true;
         }

         radv_normalize_blend_factor(eqRGB, &srcRGB, &dstRGB);

         if (srcRGB == VK_BLEND_FACTOR_SRC_ALPHA || dstRGB == VK_BLEND_FACTOR_SRC_ALPHA ||
             srcRGB == VK_BLEND_FACTOR_SRC_ALPHA_SATURATE || dstRGB == VK_BLEND_FACTOR_SRC_ALPHA_SATURATE ||
             srcRGB == VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA || dstRGB == VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA ||
             srcRGB == VK_BLEND_FACTOR_SRC1_ALPHA || dstRGB == VK_BLEND_FACTOR_SRC1_ALPHA ||
             srcRGB == VK_BLEND_FACTOR_ONE_MINUS_SRC1_ALPHA || dstRGB == VK_BLEND_FACTOR_ONE_MINUS_SRC1_ALPHA)
            ps_epilog.need_src_alpha |= 1 << i;
      }
   }

   const bool has_attachment_info = state->rp && vk_render_pass_state_has_attachment_info(state->rp);

   if (has_attachment_info) {
      ps_epilog.color_attachment_count = state->rp->color_attachment_count;

      for (uint32_t i = 0; i < ps_epilog.color_attachment_count; i++) {
         ps_epilog.color_attachment_formats[i] = state->rp->color_attachment_formats[i];
      }
   }

   if (state->ms)
      ps_epilog.alpha_to_one = state->ms->alpha_to_one_enable;

   const bool may_have_depth_attachment =
      !has_attachment_info || state->rp->depth_attachment_format != VK_FORMAT_UNDEFINED;
   const bool may_have_stencil_attachment =
      !has_attachment_info || state->rp->stencil_attachment_format != VK_FORMAT_UNDEFINED;

   ps_epilog.ignore_depth_output =
      !may_have_depth_attachment || (state->ds && !BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_DS_DEPTH_TEST_ENABLE) &&
                                     !state->ds->depth.test_enable);
   ps_epilog.ignore_stencil_output =
      !may_have_stencil_attachment ||
      (state->ds && !BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_DS_STENCIL_TEST_ENABLE) &&
       !state->ds->stencil.test_enable);

   ps_epilog.lower_1bit_sample_mask_to_discard =
      (key->has_vrs_ds_export_bug || !key->vrs_may_be_enabled) && state->ms &&
      !BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_MS_RASTERIZATION_SAMPLES) && state->ms->rasterization_samples == 1;

   for (uint32_t i = 0; i < MAX_RTS; i++) {
      ps_epilog.color_attachment_mappings[i] = state->cal ? state->cal->color_map[i] : i;
   }

   return radv_generate_ps_epilog_key(compiler_info, &ps_epilog);
}

static void
radv_bc250_sw_vrs_state_from_vk(const struct radv_compiler_info *compiler_info,
                                const struct vk_graphics_pipeline_state *state,
                                VkGraphicsPipelineLibraryFlagBitsEXT lib_flags, bool no16_logical16, bool has_tir,
                                bool *vrs_is_possible_out, bool *static_vrs_out, struct radv_graphics_state_key *key)
{
   const bool dynamic_samples = BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_MS_RASTERIZATION_SAMPLES) ||
                                ((state->shader_stages & VK_SHADER_STAGE_FRAGMENT_BIT) && !state->ms);
   const unsigned rasterization_samples =
      (!BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_MS_RASTERIZATION_SAMPLES) && state->ms &&
       state->ms->rasterization_samples > 1)
         ? state->ms->rasterization_samples
         : 0;
   const bool sample_shading_enable = state->ms && state->ms->sample_shading_enable;

   const bool vrs_disabled_by_msaa_8x = !dynamic_samples && rasterization_samples == 8;
   const bool vrs_is_possible = !vrs_disabled_by_msaa_8x && !sample_shading_enable;

   const bool dynamic_fsr = BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_FSR);
   const bool static_vrs = !dynamic_fsr && radv_is_static_vrs_enabled(state);
   const bool gpl_fs_only_tier2 = compiler_info->bc250x.sw_vrs_tier2 &&
                                  !(lib_flags & VK_GRAPHICS_PIPELINE_LIBRARY_PRE_RASTERIZATION_SHADERS_BIT_EXT);

   radv_bc250_sw_vrs_configure_key(compiler_info, vrs_is_possible, static_vrs && !gpl_fs_only_tier2,
                                   dynamic_fsr || (static_vrs && gpl_fs_only_tier2), key);
   if (no16_logical16)
      key->bc250_sw_vrs_lazy = false;
   if (has_tir) {
      key->vrs_may_be_enabled = false;
      key->bc250_sw_vrs_lazy = false;
   }

   if (vrs_is_possible_out)
      *vrs_is_possible_out = vrs_is_possible;
   if (static_vrs_out)
      *static_vrs_out = static_vrs;
}

static struct radv_graphics_state_key
radv_generate_graphics_state_key(const struct radv_compiler_info *compiler_info,
                                 const struct vk_graphics_pipeline_state *state,
                                 VkGraphicsPipelineLibraryFlagBitsEXT lib_flags, uint32_t custom_blend_mode)
{
   struct radv_graphics_state_key key;

   radv_graphics_state_key_init(compiler_info, &key);

   key.lib_flags = lib_flags;

   /* Make sure to require a VS prolog when the VS is compiled without the vertex input state (this
    * can happen with GPL).
    */
   if (!BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_VI) &&
       (!(state->shader_stages & VK_SHADER_STAGE_VERTEX_BIT) || state->vi))
      key.vs.has_prolog = false;

   /* Vertex input state */
   if (state->vi) {
      key.vi.attributes_valid = state->vi->attributes_valid;

      u_foreach_bit (i, state->vi->attributes_valid) {
         uint32_t binding = state->vi->attributes[i].binding;
         uint32_t offset = state->vi->attributes[i].offset;
         enum pipe_format format = radv_format_to_pipe_format(state->vi->attributes[i].format);

         key.vi.vertex_attribute_formats[i] = format;
         key.vi.vertex_attribute_bindings[i] = binding;
         key.vi.vertex_attribute_offsets[i] = offset;
         key.vi.instance_rate_divisors[i] = state->vi->bindings[binding].divisor;

         if (state->vi->bindings[binding].input_rate) {
            key.vi.instance_rate_inputs |= 1u << i;
         }

         const struct ac_vtx_format_info *vtx_info = ac_get_vtx_format_info(
            compiler_info->ac->gfx_level, compiler_info->ac->has_vtx_format_alpha_adjust_bug, format);
         unsigned attrib_align = vtx_info->chan_byte_size ? vtx_info->chan_byte_size : vtx_info->element_size;

         /* If offset is misaligned, then the buffer offset must be too. Just skip updating
          * vertex_binding_align in this case.
          */
         if (offset % attrib_align == 0) {
            key.vi.vertex_binding_align[binding] = MAX2(key.vi.vertex_binding_align[binding], attrib_align);
         }
      }
   }

   if (state->ts)
      key.ts.patch_control_points = state->ts->patch_control_points;

   /* On GFX11+, DB always reads alpha-to-coverage from the first export but also mrtz must be
    * the first export if it's present. That means alpha-to-coverage comes from mrtz.w if it's
    * present, else it comes from mrt0.w. That's because the first export (mrtz or mrt0) is always
    * forwarded to DB, and DB uses it to determine the final coverage.
    *
    * Additionally if alpha-to-one is enabled, alpha-to-coverage must be exported via mrtz.w on all
    * generations because alpha-to-one forces mrt0.w to 1 and there is no other way to export alpha
    * for coverage. Pre-GFX11 HW can optionally export 2 alpha values for mrt0:
    * - via mrtz.w, which is only used for alpha-to-coverage (it's the color 0 output alpha value
    *   if alpha-to-one is enabled)
    * - via mrt0.w, which is only used by blending or written to color attachment 0 (1 if alpha-to-one
    *   is enabled)
    */
   bool alpha_to_one_unknown = !state->ms || BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_MS_ALPHA_TO_ONE_ENABLE);

   if (state->ms && !BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_MS_ALPHA_TO_COVERAGE_ENABLE)) {
      key.ms.alpha_to_coverage_unknown = false;
      key.ms.alpha_to_coverage_enable = state->ms->alpha_to_coverage_enable;
   }

   key.ms.alpha_to_one_enable = !alpha_to_one_unknown && state->ms->alpha_to_one_enable;

   if (state->ms) {
      key.ms.sample_shading_enable = state->ms->sample_shading_enable;
      if (state->ms->sample_shading_enable)
         key.ms.min_sample_shading = state->ms->min_sample_shading;
      key.ms.max_sample_shading_enable = state->ms->sample_shading_enable && state->ms->min_sample_shading == 1;

      if (!BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_MS_RASTERIZATION_SAMPLES) &&
          state->ms->rasterization_samples > 1) {
         key.ms.rasterization_samples = state->ms->rasterization_samples;

         if (state->ms->sample_shading_enable) {
            key.ms.ps_iter_samples =
               util_next_power_of_two(ceilf(state->ms->rasterization_samples * state->ms->min_sample_shading));
         }
      }
   }

   if (state->ia) {
      key.ia.topology = radv_translate_prim(state->ia->primitive_topology);
   }

   if (state->rs && !BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_RS_POLYGON_MODE)) {
      key.rs.polygon_mode_unknown = false;

      switch (state->rs->polygon_mode) {
      case VK_POLYGON_MODE_FILL:
      case VK_POLYGON_MODE_LINE:
      case VK_POLYGON_MODE_POINT:
         key.rs.polygon_mode = state->rs->polygon_mode;
         break;
      default:
         UNREACHABLE("unexpected polygon mode");
      }
   }

   key.bc250_ps_dynamic_provoking =
      compiler_info->hw.bc250_barycentrics && BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_RS_PROVOKING_VERTEX);

   if (state->rs) {
      if (compiler_info->ac->gfx_level >= GFX10)
         key.rs.provoking_vtx_last = state->rs->provoking_vertex == VK_PROVOKING_VERTEX_MODE_LAST_VERTEX_EXT;

      if (!BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_RS_CULL_MODE))
         key.rs.cull_mode = state->rs->cull_mode;

      /* Don't generate face culling code if face culling is disabled and rasterization is enabled.
       * The only thing the face culling would do is cull zero-area triangles.
       *
       * When rasterizer discard is dynamic, the driver dynamically enables both front and back face culling
       * through a user SGPR.
       */
      key.rs.skip_ngg_cull_face = compiler_info->key.use_ngg_culling &&
                                  !BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_RS_CULL_MODE) &&
                                  !BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_RS_RASTERIZER_DISCARD_ENABLE) &&
                                  !state->rs->cull_mode && !state->rs->rasterizer_discard_enable;

      key.rs.skip_all_ngg_culling = compiler_info->key.use_ngg_culling &&
                                    !BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_RS_RASTERIZER_DISCARD_ENABLE) &&
                                    !BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_RS_CONSERVATIVE_MODE) &&
                                    !state->rs->rasterizer_discard_enable &&
                                    state->rs->conservative_mode == VK_CONSERVATIVE_RASTERIZATION_MODE_OVERESTIMATE_EXT;

      key.rs.rasterizer_discard = !BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_RS_RASTERIZER_DISCARD_ENABLE) &&
                                  state->rs->rasterizer_discard_enable;
      key.rs.rasterized_stream = state->rs->rasterization_stream < 4 ? state->rs->rasterization_stream : 0;
   }

   if (!BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_MS_RASTERIZATION_SAMPLES) &&
       (!(state->shader_stages & VK_SHADER_STAGE_FRAGMENT_BIT) || state->ms))
      key.dynamic_rasterization_samples = false;

   key.has_vrs_ds_export_bug = compiler_info->ac->has_vrs_ds_export_bug;

   bool vrs_is_possible = false;
   bool static_vrs = false;
   radv_bc250_sw_vrs_state_from_vk(compiler_info, state, lib_flags, false, false, &vrs_is_possible, &static_vrs, &key);
   key.ps.force_vrs_enabled = vrs_is_possible && compiler_info->force_vrs_enabled && !static_vrs;

   if (!BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_MS_SAMPLE_LOCATIONS_ENABLE) && state->ms &&
       !state->ms->sample_locations_enable)
      key.custom_sample_locs_may_be_enabled = false;

   if (!color_outputs_need_ps_epilog(state, lib_flags))
      key.ps.color_outputs_need_epilog = false;

   key.ps.epilog = radv_pipeline_generate_ps_epilog_key(compiler_info, state, &key);

   /* Use the PS epilog if a FS depth/stencil/samplemask output is present and could be eliminated based on dynamic
    * state or unknown render pass attachment info (GPL fragment shader libraries).
    */
   const bool has_attachment_info = state->rp && vk_render_pass_state_has_attachment_info(state->rp);

   if (key.ps.epilog.ignore_depth_output ||
       (has_attachment_info && !BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_DS_DEPTH_TEST_ENABLE)))
      key.ps.depth_output_needs_epilog = false;

   if (key.ps.epilog.ignore_stencil_output ||
       (has_attachment_info && !BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_DS_STENCIL_TEST_ENABLE)))
      key.ps.stencil_output_needs_epilog = false;

   if (key.ps.epilog.lower_1bit_sample_mask_to_discard ||
       (state->ms && !BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_MS_RASTERIZATION_SAMPLES)))
      key.ps.sample_mask_output_needs_epilog = false;

   /* Set whether alpha_to_one makes MRT0 alpha dead. */
   key.ps.mrt0_alpha_is_dead = !alpha_to_one_unknown && !key.ms.alpha_to_coverage_unknown &&
                               key.ms.alpha_to_one_enable && !key.ms.alpha_to_coverage_enable;

   VkShaderStageFlags ngg_stage;

   if (state->shader_stages & VK_SHADER_STAGE_GEOMETRY_BIT) {
      ngg_stage = VK_SHADER_STAGE_GEOMETRY_BIT;
   } else if (state->shader_stages & VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT) {
      ngg_stage = VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT;
   } else if (state->shader_stages & VK_SHADER_STAGE_MESH_BIT_EXT) {
      ngg_stage = VK_SHADER_STAGE_MESH_BIT_EXT;
   } else {
      ngg_stage = VK_SHADER_STAGE_VERTEX_BIT;
   }

   /* Mesh: the BC250 Mesh paths that place per-primitive data on one provoking corner
    * (the base driver's compact vertex map, RADV_BC250_MESH_MERGE stage 2,
    * RADV_BC250_MESH_COMPACT owned corners) must know that the mode can change at draw
    * time. Mesh pipelines always had the flag (their NGG stage used to fall through to
    * the vertex case above); it is spelled out so that it cannot get lost. */
   const bool uses_ngg =
      compiler_info->key.use_ngg ||
      (compiler_info->key.bc250_native_mesh && (state->shader_stages & VK_SHADER_STAGE_MESH_BIT_EXT));
   if (!uses_ngg || !BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_RS_PROVOKING_VERTEX) ||
       ngg_stage == VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT)
      key.dynamic_provoking_vtx_mode = false;

   if (!compiler_info->smooth_lines || (!BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_RS_LINE_MODE) && state->rs &&
                                        state->rs->line.mode != VK_LINE_RASTERIZATION_MODE_RECTANGULAR_SMOOTH))
      key.smooth_lines_may_be_enabled = false;

   key.dcc_decompress_gfx11 =
      compiler_info->ac->gfx_level >= GFX11 && custom_blend_mode == V_028808_CB_DCC_DECOMPRESS_GFX11;

   return key;
}

static struct radv_graphics_pipeline_key
radv_generate_graphics_pipeline_key(const struct radv_device *device, const VkGraphicsPipelineCreateInfo *pCreateInfo,
                                    const struct vk_graphics_pipeline_state *state,
                                    VkGraphicsPipelineLibraryFlagBitsEXT lib_flags)
{
   const struct radv_compiler_info *compiler_info = &device->compiler_info;
   VkPipelineCreateFlags2 create_flags = vk_graphics_pipeline_create_flags(pCreateInfo);
   struct radv_graphics_pipeline_key key = {0};
   uint32_t custom_blend_mode = 0;

   const VkGraphicsPipelineCreateInfoRADV *radv_info =
      vk_find_struct_const(pCreateInfo->pNext, GRAPHICS_PIPELINE_CREATE_INFO_RADV);
   if (radv_info) {
      custom_blend_mode = radv_info->custom_blend_mode;
   }

   key.gfx_state = radv_generate_graphics_state_key(compiler_info, state, lib_flags, custom_blend_mode);

   for (uint32_t i = 0; i < pCreateInfo->stageCount; i++) {
      const VkPipelineShaderStageCreateInfo *stage = &pCreateInfo->pStages[i];
      mesa_shader_stage s = vk_to_mesa_shader_stage(stage->stage);

      key.stage_info[s] = radv_pipeline_get_shader_key(compiler_info, stage, create_flags, pCreateInfo->pNext);

      if (state->mv && state->mv->view_mask)
         key.stage_info[s].multiview = true;

      if (s == MESA_SHADER_MESH && (state->shader_stages & VK_SHADER_STAGE_TASK_BIT_EXT))
         key.stage_info[s].has_task_shader = true;
   }

   return key;
}

static void
radv_pipeline_retain_shaders(struct radv_retained_shaders *retained_shaders, struct radv_shader_stage *stages)
{
   for (unsigned s = 0; s < MESA_VULKAN_SHADER_STAGES; s++) {
      if (stages[s].stage == MESA_SHADER_NONE)
         continue;
      int64_t stage_start = os_time_get_nano();

      /* Serialize the NIR shader to reduce memory pressure. */
      struct blob blob;

      blob_init(&blob);
      /* Keep pointer-free BC250 lowering state with the in-memory retained NIR.
       * No shader/layout pointers or external cache representation are serialized. */
      blob_write_bytes(&blob, &stages[s].bc250_split_mesh,
                       offsetof(struct radv_shader_stage, gs_copy_shader) -
                       offsetof(struct radv_shader_stage, bc250_split_mesh));
      nir_serialize(&blob, stages[s].nir, true);
      blob_finish_get_buffer(&blob, &retained_shaders->stages[s].serialized_nir,
                             &retained_shaders->stages[s].serialized_nir_size);

      memcpy(retained_shaders->stages[s].shader_blake3, stages[s].shader_blake3, sizeof(stages[s].shader_blake3));
      memcpy(&retained_shaders->stages[s].key, &stages[s].key, sizeof(stages[s].key));

      stages[s].feedback.duration += os_time_get_nano() - stage_start;
   }
}

static void
radv_pipeline_import_retained_shaders(const struct radv_device *device, struct radv_graphics_lib_pipeline *lib,
                                      struct radv_shader_stage *stages)
{
   struct radv_retained_shaders *retained_shaders = &lib->retained_shaders;

   /* Import the stages (SPIR-V only in case of cache hits). */
   for (uint32_t i = 0; i < lib->stage_count; i++) {
      const VkPipelineShaderStageCreateInfo *sinfo = &lib->stages[i];
      mesa_shader_stage s = vk_to_mesa_shader_stage(sinfo->stage);
      if (s == MESA_SHADER_TASK && lib->base.bc250_task_pipeline)
         continue; /* The private compute producer owns the original Task stage. */

      radv_pipeline_stage_init(lib->base.base.create_flags, sinfo, &lib->layout, &lib->stage_keys[s], &stages[s]);
   }

   /* Import the NIR shaders (after SPIRV->NIR). */
   for (uint32_t s = 0; s < ARRAY_SIZE(lib->base.base.shaders); s++) {
      if (!retained_shaders->stages[s].serialized_nir_size)
         continue;

      int64_t stage_start = os_time_get_nano();

      /* Deserialize the NIR shader. */
      const struct nir_shader_compiler_options *options = &device->compiler_info.nir_options[s];
      struct blob_reader blob_reader;
      blob_reader_init(&blob_reader, retained_shaders->stages[s].serialized_nir,
                       retained_shaders->stages[s].serialized_nir_size);
      blob_copy_bytes(&blob_reader, &stages[s].bc250_split_mesh,
                      offsetof(struct radv_shader_stage, gs_copy_shader) -
                      offsetof(struct radv_shader_stage, bc250_split_mesh));

      stages[s].stage = s;
      stages[s].nir = nir_deserialize(NULL, options, &blob_reader);
      stages[s].bc250_imported_nir = true;
      stages[s].entrypoint = nir_shader_get_entrypoint(stages[s].nir)->function->name;
      memcpy(stages[s].shader_blake3, retained_shaders->stages[s].shader_blake3, sizeof(stages[s].shader_blake3));
      memcpy(&stages[s].key, &retained_shaders->stages[s].key, sizeof(stages[s].key));
      stages[s].bc250_imported_nir = true;

      radv_shader_layout_init(&lib->layout, s, &stages[s].layout);

      stages[s].feedback.flags |= VK_PIPELINE_CREATION_FEEDBACK_VALID_BIT;

      stages[s].feedback.duration += os_time_get_nano() - stage_start;
   }
}

static void
radv_pipeline_load_retained_shaders(const struct radv_device *device, const VkGraphicsPipelineCreateInfo *pCreateInfo,
                                    struct radv_shader_stage *stages)
{
   const VkPipelineCreateFlags2 create_flags = vk_graphics_pipeline_create_flags(pCreateInfo);
   const VkPipelineLibraryCreateInfoKHR *libs_info =
      vk_find_struct_const(pCreateInfo->pNext, PIPELINE_LIBRARY_CREATE_INFO_KHR);

   /* Nothing to load if no libs are imported. */
   if (!libs_info)
      return;

   /* Nothing to load if fast-linking is enabled and if there is no retained shaders. */
   if (radv_should_import_lib_binaries(create_flags) && !device->bc250_env.gpl_source_link)
      return;

   for (uint32_t i = 0; i < libs_info->libraryCount; i++) {
      VK_FROM_HANDLE(radv_pipeline, pipeline_lib, libs_info->pLibraries[i]);
      struct radv_graphics_lib_pipeline *gfx_pipeline_lib = radv_pipeline_to_graphics_lib(pipeline_lib);

      radv_pipeline_import_retained_shaders(device, gfx_pipeline_lib, stages);
   }
}

static bool
radv_is_fast_linking_enabled(const VkGraphicsPipelineCreateInfo *pCreateInfo)
{
   const VkPipelineCreateFlags2 create_flags = vk_graphics_pipeline_create_flags(pCreateInfo);
   const VkPipelineLibraryCreateInfoKHR *libs_info =
      vk_find_struct_const(pCreateInfo->pNext, PIPELINE_LIBRARY_CREATE_INFO_KHR);

   if (!libs_info)
      return false;

   return !(create_flags & VK_PIPELINE_CREATE_2_LINK_TIME_OPTIMIZATION_BIT_EXT);
}

static bool
radv_skip_graphics_pipeline_compile(const struct radv_device *device, const VkGraphicsPipelineCreateInfo *pCreateInfo)
{
   const VkPipelineBinaryInfoKHR *binary_info = vk_find_struct_const(pCreateInfo->pNext, PIPELINE_BINARY_INFO_KHR);
   const VkPipelineCreateFlags2 create_flags = vk_graphics_pipeline_create_flags(pCreateInfo);
   const struct radv_physical_device *pdev = radv_device_physical(device);
   VkShaderStageFlagBits binary_stages = 0;
   VkShaderStageFlags active_stages = 0;

   /* No compilation when pipeline binaries are imported. */
   if (binary_info && binary_info->binaryCount > 0)
      return true;

   /* Do not skip for libraries. */
   if (create_flags & VK_PIPELINE_CREATE_2_LIBRARY_BIT_KHR)
      return false;

   /* Do not skip when fast-linking isn't enabled. */
   if (!radv_is_fast_linking_enabled(pCreateInfo))
      return false;

   for (uint32_t i = 0; i < pCreateInfo->stageCount; i++) {
      const VkPipelineShaderStageCreateInfo *sinfo = &pCreateInfo->pStages[i];
      active_stages |= sinfo->stage;
   }

   const VkPipelineLibraryCreateInfoKHR *libs_info =
      vk_find_struct_const(pCreateInfo->pNext, PIPELINE_LIBRARY_CREATE_INFO_KHR);
   if (libs_info) {
      for (uint32_t i = 0; i < libs_info->libraryCount; i++) {
         VK_FROM_HANDLE(radv_pipeline, pipeline_lib, libs_info->pLibraries[i]);
         struct radv_graphics_lib_pipeline *gfx_pipeline_lib = radv_pipeline_to_graphics_lib(pipeline_lib);

         assert(pipeline_lib->type == RADV_PIPELINE_GRAPHICS_LIB);

         active_stages |= gfx_pipeline_lib->base.active_stages;

         for (uint32_t s = 0; s < MESA_VULKAN_SHADER_STAGES; s++) {
            if (!gfx_pipeline_lib->base.base.shaders[s])
               continue;

            binary_stages |= mesa_to_vk_shader_stage(s);
         }
      }
   }

   if (pdev->info.gfx_level >= GFX9) {
      /* On GFX9+, TES is merged with GS and VS is merged with TCS or GS. */
      if (binary_stages & VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT) {
         binary_stages |= VK_SHADER_STAGE_VERTEX_BIT;
      }

      if (binary_stages & VK_SHADER_STAGE_GEOMETRY_BIT) {
         if (binary_stages & VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT) {
            binary_stages |= VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT;
         } else {
            binary_stages |= VK_SHADER_STAGE_VERTEX_BIT;
         }
      }
   }

   /* Only skip compilation when all binaries have been imported. */
   return binary_stages == active_stages;
}

void
radv_graphics_pipeline_state_finish(struct radv_device *device, struct radv_graphics_pipeline_state *gfx_state)
{
   radv_pipeline_layout_finish(device, &gfx_state->layout);
   vk_free(&device->vk.alloc, gfx_state->vk_data);

   if (gfx_state->stages) {
      for (uint32_t i = 0; i < MESA_VULKAN_SHADER_STAGES; i++)
         radv_shader_stage_finish(&gfx_state->stages[i]);

      ralloc_free(gfx_state->stages[MESA_SHADER_GEOMETRY].gs_copy_shader);

      free(gfx_state->stages);
   }
}

/* radv_no16.h: admits a pipeline (or fragment shader library) that asks for
 * 16 rasterization samples without attachments. Its fragment shader must then
 * pass radv_no16_lower_fs. A pipeline that does not ask for 16 samples returns
 * at the first test and is not changed. The lab flavour prints one marker
 * line for each 16-sample request.
 */
static bool
radv_no16_pipeline_candidate(const struct radv_device *device, VkPipelineCreateFlags2 create_flags,
                             const VkPipelineLibraryCreateInfoKHR *libs_info,
                             struct radv_graphics_pipeline_state *gfx_state)
{
   const struct vk_graphics_pipeline_state *state = &gfx_state->vk;
   const unsigned samples = state->ms ? state->ms->rasterization_samples : 0;
   if (samples != 16)
      return false;
   const struct radv_physical_device *pdev = radv_device_physical(device);
   const bool has_attachment_info = state->rp && vk_render_pass_state_has_attachment_info(state->rp);
   bool attachments = !has_attachment_info || state->rp->depth_attachment_format != VK_FORMAT_UNDEFINED ||
                      state->rp->stencil_attachment_format != VK_FORMAT_UNDEFINED;
   for (unsigned i = 0; has_attachment_info && i < state->rp->color_attachment_count; i++)
      attachments |= state->rp->color_attachment_formats[i] != VK_FORMAT_UNDEFINED;
   (void)create_flags;
   (void)libs_info;
   const struct radv_no16_pipeline_inputs in = {
      .mode = radv_no16_auto_mode(),
      .gfx_level_ok = radv_no16_gfx_level_ok(pdev->info.gfx_level == GFX10,
                                             pdev->info.gfx_level == GFX10_3,
                                             pdev->info.gfx_level == GFX11 || pdev->info.gfx_level == GFX11_5),
      .samples = samples,
      .dynamic_samples = BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_MS_RASTERIZATION_SAMPLES),
      .sample_locations = BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_MS_SAMPLE_LOCATIONS_ENABLE) ||
                          BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_MS_SAMPLE_LOCATIONS) ||
                          state->ms->sample_locations_enable,
      .conservative = state->rs && (BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_RS_CONSERVATIVE_MODE) ||
                                    state->rs->conservative_mode != VK_CONSERVATIVE_RASTERIZATION_MODE_DISABLED_EXT),
      .attachments = attachments,
   };
   const char *reason;
   const bool admitted = radv_no16_pipeline_admit(&in, &reason);
#if defined(RADV_S16F8_PROBE) && RADV_S16F8_PROBE
   fprintf(stderr, "RADV_NO16_AUTO pipeline mode=%s samples=%u candidate=%u reason=%s\n",
           radv_no16_auto_mode_name(in.mode), samples, admitted, reason);
#endif
   return admitted;
}

/* The rev2 pixel library has normalized multisample state for shader reuse.
 * Only the final output interface owns the actual RTV count and output mask.
 * Select its immutable state without modifying either imported library. */
static const struct vk_multisample_state *
radv_tir_link_multisample(const VkPipelineLibraryCreateInfoKHR *libs,
                          const struct bc250_tir_pipeline *tir)
{
   const struct vk_multisample_state *output = NULL;
   if (!libs || !bc250_tir_valid(tir))
      return NULL;
   for (uint32_t i = 0; i < libs->libraryCount; i++) {
      VK_FROM_HANDLE(radv_pipeline, base, libs->pLibraries[i]);
      const struct radv_graphics_lib_pipeline *lib = radv_pipeline_to_graphics_lib(base);
      if (!(lib->lib_flags & VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_OUTPUT_INTERFACE_BIT_EXT))
         continue;
      if (output || !lib->graphics_state.ms)
         return NULL;
      output = lib->graphics_state.ms;
   }
   const uint32_t mask = (1u << tir->output_samples) - 1;
   if (!output || output->rasterization_samples != tir->output_samples ||
       (output->sample_mask & mask) != (tir->output_mask & mask))
      return NULL;
   return output;
}

static bool
radv_pgp_so_compiles_capture(const struct bc250_pgp_so_pipeline *so)
{
   if (!so || so->revision != BC250_PGP_SO_REVISION)
      return false;
   return so->mode == BC250_PGP_SO_CAPTURE || so->mode == BC250_PGP_SO_FULL ||
      (so->mode == BC250_PGP_SO_LINK && bc250_pgp_so_table_valid(so->table));
}

VkResult
radv_generate_graphics_pipeline_state(struct radv_device *device, const VkGraphicsPipelineCreateInfo *pCreateInfo,
                                      struct radv_graphics_pipeline_state *gfx_state)
{
   VK_FROM_HANDLE(radv_pipeline_layout, pipeline_layout, pCreateInfo->layout);
   const VkPipelineCreateFlags2 create_flags = vk_graphics_pipeline_create_flags(pCreateInfo);
   VkResult result;

   memset(gfx_state, 0, sizeof(*gfx_state));

   VkGraphicsPipelineLibraryFlagBitsEXT needed_lib_flags = ALL_GRAPHICS_LIB_FLAGS;
   if (create_flags & VK_PIPELINE_CREATE_2_LIBRARY_BIT_KHR) {
      const VkGraphicsPipelineLibraryCreateInfoEXT *lib_info =
         vk_find_struct_const(pCreateInfo->pNext, GRAPHICS_PIPELINE_LIBRARY_CREATE_INFO_EXT);
      needed_lib_flags = lib_info ? lib_info->flags : 0;
   }

   radv_pipeline_layout_init(device, &gfx_state->layout, false);

   /* If we have libraries, import them first. */
   const VkPipelineLibraryCreateInfoKHR *libs_info =
      vk_find_struct_const(pCreateInfo->pNext, PIPELINE_LIBRARY_CREATE_INFO_KHR);
   if (libs_info) {
      blake3_hash lib_hashes[4] = {0};
      struct mesa_blake3 ctx;

      for (uint32_t i = 0; i < libs_info->libraryCount; i++) {
         VK_FROM_HANDLE(radv_pipeline, pipeline_lib, libs_info->pLibraries[i]);
         const struct radv_graphics_lib_pipeline *gfx_pipeline_lib = radv_pipeline_to_graphics_lib(pipeline_lib);

         /* Hash libraries by flags to keep the key stable if the import order changes. */
         if (gfx_pipeline_lib->lib_flags) {
            const unsigned slot = ffs(gfx_pipeline_lib->lib_flags) - 1;
            assert(slot < ARRAY_SIZE(lib_hashes));
            memcpy(lib_hashes[slot], gfx_pipeline_lib->base.base.blake3, sizeof(blake3_hash));
         }

         vk_graphics_pipeline_state_merge(&gfx_state->vk, &gfx_pipeline_lib->graphics_state);

         radv_pipeline_layout_merge(&gfx_state->layout, &gfx_pipeline_lib->layout);

         needed_lib_flags &= ~gfx_pipeline_lib->lib_flags;
      }

      _mesa_blake3_init(&ctx);
      _mesa_blake3_update(&ctx, lib_hashes, sizeof(lib_hashes));
      _mesa_blake3_final(&ctx, gfx_state->libs_blake3);
   }

   result = vk_graphics_pipeline_state_fill(&device->vk, &gfx_state->vk, pCreateInfo, NULL /* driver_mv */,
                                            NULL /* driver_rp */, 0, NULL, NULL, VK_SYSTEM_ALLOCATION_SCOPE_OBJECT,
                                            &gfx_state->vk_data);
   if (result != VK_SUCCESS)
      goto fail;

   if (pipeline_layout)
      radv_pipeline_layout_merge(&gfx_state->layout, pipeline_layout);

   gfx_state->no16_logical16 = radv_no16_pipeline_candidate(device, create_flags, libs_info, gfx_state);

   const struct bc250_pgp_so_pipeline *pgp_so = __vk_find_struct((void *)pCreateInfo->pNext, BC250_STRUCTURE_TYPE_PGP_SO);
   if (pgp_so && (pgp_so->mode == BC250_PGP_SO_LINK || pgp_so->mode == BC250_PGP_SO_FULL)) {
      if (!bc250_pgp_so_table_valid(pgp_so->table)) {
         result = VK_ERROR_FEATURE_NOT_PRESENT;
         goto fail;
      }
      struct mesa_blake3 so_hash;
      _mesa_blake3_init(&so_hash);
      _mesa_blake3_update(&so_hash, pgp_so->table, sizeof(*pgp_so->table));
      _mesa_blake3_final(&so_hash, gfx_state->bc250_pgp_so_link_hash);
      if (gfx_state->vk.rs) {
         gfx_state->bc250_pgp_so_rs = *gfx_state->vk.rs;
         gfx_state->bc250_pgp_so_rs.rasterizer_discard_enable |=
            pgp_so->table->rasterized_stream == BC250_PGP_SO_END;
         gfx_state->vk.rs = &gfx_state->bc250_pgp_so_rs;
      }
   }

   const struct bc250_tir_pipeline *tir = __vk_find_struct((void *)pCreateInfo->pNext, BC250_STRUCTURE_TYPE_TIR);
   if (tir) {
      /* Version one uses a complete pipeline: no library can lose the private
       * state or reuse a fragment shader compiled for another output mask. */
      const struct radv_physical_device *pdev = radv_device_physical(device);
      const struct vk_graphics_pipeline_state *vk = &gfx_state->vk;
      const bool partial = tir->revision == BC250_TIR_PGP_REVISION;
      const bool library = create_flags & VK_PIPELINE_CREATE_2_LIBRARY_BIT_KHR;
      if (partial && !library) {
         const struct vk_multisample_state *output_ms = radv_tir_link_multisample(libs_info, tir);
         if (!output_ms) {
            result = VK_ERROR_FEATURE_NOT_PRESENT;
            goto fail;
         }
         gfx_state->vk.ms = output_ms;
      }
      if (partial) {
         gfx_state->tir_pgp_output_samples = tir->output_samples;
         gfx_state->tir_pgp_output_mask = tir->output_mask;
      }
      /* Rev2 libraries contain the pixel stage only. The separate no-output
       * library retains attachment-free semantics and has no rev2 contract. */
      if (partial && library && (!(needed_lib_flags & VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_SHADER_BIT_EXT) ||
          (needed_lib_flags & VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_OUTPUT_INTERFACE_BIT_EXT))) {
         result = VK_ERROR_FEATURE_NOT_PRESENT;
         goto fail;
      }
      if (!bc250_tir_valid(tir) || pdev->info.gfx_level < GFX10 || (!partial && (libs_info || library)) || !vk->ms ||
          ((!partial || !library) && (!vk->rp || !vk->rp->color_attachment_count)) || vk->ms->rasterization_samples != tir->output_samples ||
          vk->ms->sample_shading_enable || (vk->rp &&
          (vk->rp->depth_attachment_format != VK_FORMAT_UNDEFINED ||
           vk->rp->stencil_attachment_format != VK_FORMAT_UNDEFINED)) ||
          BITSET_TEST(vk->dynamic, MESA_VK_DYNAMIC_MS_RASTERIZATION_SAMPLES) ||
          BITSET_TEST(vk->dynamic, MESA_VK_DYNAMIC_MS_SAMPLE_MASK)) {
         result = VK_ERROR_FEATURE_NOT_PRESENT;
         goto fail;
      }
   }

   radv_pipeline_layout_hash(&gfx_state->layout);

   gfx_state->compilation_required = !radv_skip_graphics_pipeline_compile(device, pCreateInfo);
   if (gfx_state->compilation_required) {
      gfx_state->key = radv_generate_graphics_pipeline_key(device, pCreateInfo, &gfx_state->vk, needed_lib_flags);
      const struct bc250_pgp_so_pipeline *so = __vk_find_struct((void *)pCreateInfo->pNext, BC250_STRUCTURE_TYPE_PGP_SO);
      gfx_state->key.gfx_state.bc250_pgp_so_capture = radv_pgp_so_compiles_capture(so);
      /* A final link may recompile retained producer NIR (for example a GS
       * linked with a nonconstant PS). It still uses canonical capture and
       * the immutable runtime raster map, just like the source library. */
      /* In the pipeline hash: an admitted 16-sample request never shares cache entries with another pipeline. */
      gfx_state->key.gfx_state.no16_logical16 = gfx_state->no16_logical16;
      if (gfx_state->no16_logical16)
         gfx_state->key.gfx_state.bc250_sw_vrs_lazy = false;
      if (tir) {
         struct radv_graphics_state_key *key = &gfx_state->key.gfx_state;
         key->tir_forced_samples = tir->forced_samples;
         key->tir_dynamic_output = tir->revision == BC250_TIR_PGP_REVISION;
      key->tir_output_samples = key->tir_dynamic_output ? 1 : tir->output_samples;
      key->tir_output_mask = key->tir_dynamic_output ?
         (tir->forced_samples == 1 ? 0xffff : 1) : tir->output_mask & ((1u << tir->output_samples) - 1);
         key->ms.rasterization_samples = tir->forced_samples == 1 ? 0 : tir->forced_samples;
         key->vrs_may_be_enabled = false;
         key->bc250_sw_vrs_lazy = false;
         key->rs.skip_all_ngg_culling = true;
      }

      gfx_state->stages = calloc(MESA_VULKAN_SHADER_STAGES, sizeof(struct radv_shader_stage));
      if (!gfx_state->stages) {
         result = VK_ERROR_OUT_OF_HOST_MEMORY;
         goto fail;
      }

      for (unsigned i = 0; i < MESA_VULKAN_SHADER_STAGES; i++) {
         gfx_state->stages[i].stage = MESA_SHADER_NONE;
         gfx_state->stages[i].next_stage = MESA_SHADER_NONE;
      }

      for (uint32_t i = 0; i < pCreateInfo->stageCount; i++) {
         const VkPipelineShaderStageCreateInfo *sinfo = &pCreateInfo->pStages[i];
         mesa_shader_stage stage = vk_to_mesa_shader_stage(sinfo->stage);

         radv_pipeline_stage_init(create_flags, sinfo, &gfx_state->layout, &gfx_state->key.stage_info[stage],
                                  &gfx_state->stages[stage]);
      }

      radv_pipeline_load_retained_shaders(device, pCreateInfo, gfx_state->stages);
   }

   return VK_SUCCESS;

fail:
   radv_graphics_pipeline_state_finish(device, gfx_state);
   return result;
}

/* Normalize the library subsets: a complete library and its final link must
 * describe the same compiler state even when the link contributes no subset. */
static void
radv_bc250_graphics_state_hash(const struct radv_device *device,
                               const VkGraphicsPipelineCreateInfo *info,
                               const struct radv_graphics_pipeline_state *gfx_state, uint8_t hash[32])
{
   struct radv_pipeline_layout layout = gfx_state->layout;
   radv_pipeline_layout_hash(&layout);
   struct radv_graphics_pipeline_key key =
      radv_generate_graphics_pipeline_key(device, info, &gfx_state->vk, ALL_GRAPHICS_LIB_FLAGS);
   const struct bc250_pgp_so_pipeline *so = __vk_find_struct((void *)info->pNext, BC250_STRUCTURE_TYPE_PGP_SO);
   key.gfx_state.bc250_pgp_so_capture = radv_pgp_so_compiles_capture(so);
   const struct bc250_tir_pipeline *tir = __vk_find_struct((void *)info->pNext, BC250_STRUCTURE_TYPE_TIR);
   if (tir) {
      key.gfx_state.tir_forced_samples = tir->forced_samples;
      key.gfx_state.tir_dynamic_output = tir->revision == BC250_TIR_PGP_REVISION;
      key.gfx_state.tir_output_samples = key.gfx_state.tir_dynamic_output ? 1 : tir->output_samples;
      key.gfx_state.tir_output_mask = key.gfx_state.tir_dynamic_output ?
         (tir->forced_samples == 1 ? 0xffff : 1) : tir->output_mask & ((1u << tir->output_samples) - 1);
      key.gfx_state.ms.rasterization_samples = tir->forced_samples == 1 ? 0 : tir->forced_samples;
      key.gfx_state.vrs_may_be_enabled = false;
      key.gfx_state.bc250_sw_vrs_lazy = false;
      key.gfx_state.rs.skip_all_ngg_culling = true;
   }
   struct mesa_blake3 ctx;
   _mesa_blake3_init(&ctx);
   radv_pipeline_hash(device, &layout, &ctx);
   _mesa_blake3_update(&ctx, &key.gfx_state, sizeof(key.gfx_state));
   if (so && (so->mode == BC250_PGP_SO_LINK || so->mode == BC250_PGP_SO_FULL) && so->table)
      _mesa_blake3_update(&ctx, so->table, sizeof(*so->table));
   /* Shader keys normalize late fields; whole-pipeline identity must not. */
   if (tir && tir->revision == BC250_TIR_PGP_REVISION) {
      _mesa_blake3_update(&ctx, &tir->output_samples, sizeof(tir->output_samples));
      _mesa_blake3_update(&ctx, &tir->output_mask, sizeof(tir->output_mask));
   }
   _mesa_blake3_final(&ctx, hash);
}

void
radv_graphics_pipeline_hash(const struct radv_device *device, const struct radv_graphics_pipeline_state *gfx_state,
                            unsigned char *hash)
{
   blake3_hasher ctx;

   _mesa_blake3_init(&ctx);
   radv_pipeline_hash(device, &gfx_state->layout, &ctx);

   _mesa_blake3_update(&ctx, &gfx_state->key.gfx_state, sizeof(gfx_state->key.gfx_state));
   _mesa_blake3_update(&ctx, gfx_state->bc250_pgp_so_link_hash, sizeof(gfx_state->bc250_pgp_so_link_hash));
   if (gfx_state->tir_pgp_output_samples) {
      _mesa_blake3_update(&ctx, &gfx_state->tir_pgp_output_samples, sizeof(gfx_state->tir_pgp_output_samples));
      _mesa_blake3_update(&ctx, &gfx_state->tir_pgp_output_mask, sizeof(gfx_state->tir_pgp_output_mask));
   }

   _mesa_blake3_update(&ctx, gfx_state->libs_blake3, sizeof(gfx_state->libs_blake3));

   if (gfx_state->stages) {
      for (unsigned s = 0; s < MESA_VULKAN_SHADER_STAGES; s++) {
         const struct radv_shader_stage *stage = &gfx_state->stages[s];

         if (stage->stage == MESA_SHADER_NONE)
            continue;

         _mesa_blake3_update(&ctx, stage->shader_blake3, sizeof(stage->shader_blake3));
         _mesa_blake3_update(&ctx, &stage->key, sizeof(stage->key));
      }
   }

   _mesa_blake3_final(&ctx, hash);
}

static void
radv_bc250_async_free_nir(struct radv_bc250_async_job *job)
{
   for (unsigned s = 0; s < MESA_VULKAN_SHADER_STAGES; ++s) {
      ralloc_free(job->nir[s]);
      job->nir[s] = NULL;
   }
}

/* Background: the optimized binaries of the same NIR. Published only if every stage compiled without scratch
 * and with shader info and LDS equal to the quick binaries; otherwise the quick binaries stay bound. */
static void
radv_bc250_async_execute(void *data, void *gdata, int thread_index)
{
   struct radv_bc250_async_job *job = data;
   struct radv_device *device = job->device;
   struct radv_graphics_pipeline *pipeline = job->pipeline;
   struct radv_shader *opt[MESA_VULKAN_SHADER_STAGES] = {NULL};
   bool ok = true;

   /* RADV_BC250_ASYNC_NEVER_SWAP=1 (testing): keep the quick binaries bound for the pipeline's lifetime. */
   if (BC250_ENV_BOOL(RADV_BC250_ASYNC_NEVER_SWAP, false)) {
      radv_bc250_async_free_nir(job);
      return;
   }

   u_foreach_bit (s, job->stage_mask) {
      nir_shader *nir = job->nir[s];
      struct radv_shader_binary *binary = radv_shader_nir_to_asm(&device->compiler_info, &job->stage[s], &nir, 1,
                                                                 &job->gfx_state);
      struct radv_shader_debug_info debug = {0};
      /* Cached like the synchronous path's shaders, so the pipeline entry below resolves on the next run. */
      opt[s] = binary ? radv_shader_create(device, NULL, binary, job->skip_shaders_cache, &debug) : NULL;
      free(binary);
      const struct radv_shader *quick = pipeline->base.shaders[s];
      if (!opt[s] || !quick || opt[s]->config.scratch_bytes_per_wave || opt[s]->config.lds_size != quick->config.lds_size ||
          memcmp(&opt[s]->info, &quick->info, sizeof(quick->info))) {
         ok = false;
         break;
      }
   }
   radv_bc250_async_free_nir(job);

   if (!ok) {
      for (unsigned s = 0; s < MESA_VULKAN_SHADER_STAGES; ++s) {
         if (opt[s])
            radv_shader_unref(device, opt[s]);
      }
      if (BC250_GETENV(BC250_TRACE_COMPILE))
         fprintf(stderr, "BC250 ASYNC COMPILE: optimized binaries not published (quick binaries stay)\n");
      return;
   }

   for (unsigned s = 0; s < MESA_VULKAN_SHADER_STAGES; ++s)
      pipeline->bc250_opt_shaders[s] = opt[s] ? opt[s] : pipeline->base.shaders[s];
   radv_bc250_release_store(&pipeline->bc250_opt_ready, 1);

   /* The disk cache gets the entry the synchronous path would have written, so the next run loads the
    * optimized binaries directly. */
   if (!job->skip_shaders_cache) {
      struct radv_graphics_pipeline *copy = malloc(sizeof(*copy));
      if (copy) {
         memcpy(copy, pipeline, sizeof(*copy));
         memcpy(copy->base.shaders, pipeline->bc250_opt_shaders, sizeof(copy->base.shaders));
         copy->base.cache_object = NULL;
         radv_pipeline_cache_insert(device, NULL, &copy->base);
         /* The entry reached the disk cache when it was added; this copy holds no reference. */
         if (copy->base.cache_object)
            vk_pipeline_cache_object_unref(&device->vk, copy->base.cache_object);
         free(copy);
      }
   }
   if (BC250_GETENV(BC250_TRACE_COMPILE))
      fprintf(stderr, "BC250 ASYNC COMPILE: optimized binaries published (stages 0x%x)\n", job->stage_mask);
}

static bool
radv_bc250_async_allowed(const struct radv_device *device, const struct radv_graphics_pipeline *pipeline,
                         const struct radv_shader_stage *stages, bool fast_linking_enabled)
{
   const VkPipelineCreateFlags2 excluded = VK_PIPELINE_CREATE_2_LIBRARY_BIT_KHR |
      VK_PIPELINE_CREATE_2_RETAIN_LINK_TIME_OPTIMIZATION_INFO_BIT_EXT |
      VK_PIPELINE_CREATE_2_DISABLE_OPTIMIZATION_BIT | VK_PIPELINE_CREATE_2_CAPTURE_STATISTICS_BIT_KHR |
      VK_PIPELINE_CREATE_2_CAPTURE_INTERNAL_REPRESENTATIONS_BIT_KHR | VK_PIPELINE_CREATE_2_INDIRECT_BINDABLE_BIT_EXT;
   return device->bc250_async && !pipeline->base.is_internal && !fast_linking_enabled &&
          !(pipeline->base.create_flags & excluded) &&
          (pipeline->active_stages & VK_SHADER_STAGE_MESH_BIT_EXT) &&
          !stages[MESA_SHADER_MESH].key.keep_executable_info &&
          !stages[MESA_SHADER_FRAGMENT].key.keep_executable_info;
}

static void
radv_graphics_pipeline_attach_sw_vrs_lazy(struct radv_device *device, struct vk_pipeline_cache *cache,
                                          struct radv_graphics_pipeline *pipeline,
                                          const struct radv_graphics_pipeline_state *gfx_state,
                                          struct radv_shader_stage *stages, bool from_cache_hit,
                                          bool skip_shaders_cache)
{
   const struct radv_compiler_info *compiler_info = &device->compiler_info;
   const struct radv_shader *fs = pipeline->base.shaders[MESA_SHADER_FRAGMENT];

   if (!compiler_info->hw.bc250_sw_vrs || !gfx_state->key.gfx_state.bc250_sw_vrs_lazy || pipeline->base.is_internal ||
       !fs || fs->info.ps.uses_bc250_sw_vrs || fs->info.ps.force_disable_vrs || !stages ||
       stages[MESA_SHADER_FRAGMENT].stage == MESA_SHADER_NONE)
      return;

   if (!from_cache_hit && (!stages[MESA_SHADER_FRAGMENT].bc250_sw_vrs_nir ||
                           !stages[MESA_SHADER_FRAGMENT].bc250_sw_vrs_nir_size))
      return;

   struct radv_bc250_sw_vrs_lazy *lazy = calloc(1, sizeof(*lazy));
   if (!lazy)
      return;

   lazy->ref_cnt = 1;
   simple_mtx_init(&lazy->mtx, mtx_plain);
   lazy->keep_nir_after_compile =
      compiler_info->bc250x.sw_vrs_tier2 && pipeline->base.type == RADV_PIPELINE_GRAPHICS_LIB;
   radv_bc250_sw_vrs_compute_keys(pipeline->base.blake3, lazy->sw_vrs_nir_blake3, lazy->sw_vrs_fs_blake3);

   lazy->stage_key = stages[MESA_SHADER_FRAGMENT].key;
   lazy->layout = stages[MESA_SHADER_FRAGMENT].layout;
   lazy->layout.mapping = NULL;
   for (uint32_t i = 0; i < lazy->layout.num_sets; i++) {
      if (lazy->layout.set[i].layout)
         vk_descriptor_set_layout_ref(&lazy->layout.set[i].layout->vk);
   }
   lazy->gfx_state = gfx_state->key.gfx_state;
   lazy->gfx_state.vrs_may_be_enabled = true;
   lazy->gfx_state.bc250_sw_vrs_lazy = false;
   memcpy(lazy->shader_blake3, stages[MESA_SHADER_FRAGMENT].shader_blake3, sizeof(lazy->shader_blake3));

   if (!from_cache_hit) {
      void *nir_buf = stages[MESA_SHADER_FRAGMENT].bc250_sw_vrs_nir;
      size_t nir_size = stages[MESA_SHADER_FRAGMENT].bc250_sw_vrs_nir_size;
      stages[MESA_SHADER_FRAGMENT].bc250_sw_vrs_nir = NULL;
      stages[MESA_SHADER_FRAGMENT].bc250_sw_vrs_nir_size = 0;

      struct vk_pipeline_cache *dst_cache = cache ? cache : device->mem_cache;
      if (!skip_shaders_cache && !compiler_info->cache_disabled && dst_cache) {
         lazy->nir_cache_obj = vk_pipeline_cache_create_and_insert_object(
            dst_cache, lazy->sw_vrs_nir_blake3, sizeof(lazy->sw_vrs_nir_blake3), nir_buf, nir_size,
            &vk_raw_data_cache_object_ops);
      }
      if (lazy->nir_cache_obj) {
         free(nir_buf);
      } else {
         lazy->serialized_nir = nir_buf;
         lazy->serialized_nir_size = nir_size;
      }
   } else if (!compiler_info->cache_disabled) {
      struct vk_pipeline_cache *src_cache = cache ? cache : device->mem_cache;
      if (src_cache) {
         lazy->nir_cache_obj = vk_pipeline_cache_lookup_object(
            src_cache, lazy->sw_vrs_nir_blake3, sizeof(lazy->sw_vrs_nir_blake3), &vk_raw_data_cache_object_ops, NULL);
      }
      if (!lazy->nir_cache_obj && device->mem_cache) {
         struct vk_pipeline_cache_object *hash_obj = vk_pipeline_cache_lookup_object(
            device->mem_cache, lazy->sw_vrs_fs_blake3, sizeof(lazy->sw_vrs_fs_blake3), &vk_raw_data_cache_object_ops,
            NULL);
         if (hash_obj) {
            struct vk_raw_data_cache_object *raw = container_of(hash_obj, struct vk_raw_data_cache_object, base);
            if (raw->data_size == sizeof(blake3_hash)) {
               struct vk_pipeline_cache_object *shader_obj = vk_pipeline_cache_lookup_object(
                  device->mem_cache, raw->data, sizeof(blake3_hash), &radv_shader_ops, NULL);
               if (shader_obj) {
                  lazy->fs = container_of(shader_obj, struct radv_shader, base);
                  lazy->fs_hash_cache_obj = hash_obj;
                  hash_obj = NULL;
                  lazy->ready = 1;
               }
            } else if (raw->data_size == 1) {
               lazy->fs_hash_cache_obj = hash_obj;
               hash_obj = NULL;
               lazy->ready = 1;
            }
            if (hash_obj)
               vk_pipeline_cache_object_unref(&device->vk, hash_obj);
         }
      }
   }

   radv_bc250_sw_vrs_lazy_unref(device, pipeline->bc250_sw_vrs_lazy);
   pipeline->bc250_sw_vrs_lazy = lazy;
}

#include "radv_bc250_vrs_link.h"

static bool
radv_bc250_fs_accepts_rate_route(const struct radv_shader_info *fs_info, uint16_t route)
{
   if (route == RADV_RATE_NONE)
      return true;
   if (route == RADV_RATE_DEDICATED)
      return fs_info->ps.prim_shading_rate_input || fs_info->ps.num_inputs < 32;
   if (!radv_rate_is_packed(route))
      return false;

   const unsigned sem = radv_rate_packed_slot(route);
   if (sem == VARYING_SLOT_PRIMITIVE_ID)
      return fs_info->ps.prim_id_input || fs_info->ps.num_inputs < 32;
   if (sem == VARYING_SLOT_VIEWPORT)
      return fs_info->ps.viewport_index_input || fs_info->ps.num_inputs < 32;
   if (sem >= VARYING_SLOT_VAR0 && sem <= VARYING_SLOT_VAR31) {
      const uint32_t bit = BITFIELD_BIT(sem - VARYING_SLOT_VAR0);
      if (fs_info->ps.input_per_primitive_mask & bit)
         return false;
      if (fs_info->ps.input_mask & bit)
         return true;
      return fs_info->ps.num_inputs < 32;
   }
   return false;
}

VkResult
radv_bc250_pipeline_link_vrs(struct radv_device *device, struct radv_graphics_pipeline *pipeline,
                             const struct vk_graphics_pipeline_state *vk_state, bool no16_logical16, bool has_tir,
                             bool is_gpl_fast_link)
{
   if (!device->compiler_info.bc250x.sw_vrs_tier2)
      return VK_SUCCESS;

   const struct radv_shader *producer = pipeline->last_vgt_api_stage < MESA_VULKAN_SHADER_STAGES
                                           ? pipeline->base.shaders[pipeline->last_vgt_api_stage]
                                           : NULL;
   const struct radv_shader *fs = pipeline->base.shaders[MESA_SHADER_FRAGMENT];
   if (!producer || !fs || fs->info.ps.force_disable_vrs || producer->info.stage == MESA_SHADER_MESH)
      return VK_SUCCESS;

   if (!producer->info.outinfo.writes_primitive_shading_rate)
      return VK_SUCCESS;

   struct radv_graphics_state_key vrs_key;
   radv_graphics_state_key_init(&device->compiler_info, &vrs_key);
   radv_bc250_sw_vrs_state_from_vk(&device->compiler_info, vk_state, ALL_GRAPHICS_LIB_FLAGS, no16_logical16, has_tir,
                                   NULL, NULL, &vrs_key);

   /* VRS is statically disabled (e.g., GPL static 1x1 KEEP/KEEP, 8x MSAA, or sample shading). */
   if (!vrs_key.vrs_may_be_enabled && !vrs_key.bc250_sw_vrs_lazy)
      return VK_SUCCESS;

   const uint16_t route = producer->info.outinfo.bc250_psr_route;
   if (route == RADV_RATE_NONE || route >= RADV_RATE_LIMIT) {
      fprintf(stderr, "radv: BC-250 SW-VRS Tier 2 unresolved PrimitiveShadingRateKHR route (%u)\n", route);
      return VK_ERROR_FEATURE_NOT_PRESENT;
   }

   if (fs->info.ps.uses_bc250_sw_vrs) {
      if (fs->info.ps.bc250_psr_route == route)
         return VK_SUCCESS;
      fprintf(stderr, "radv: BC-250 SW-VRS Tier 2 static FS route mismatch (producer=%u, fs=%u)\n", route,
              fs->info.ps.bc250_psr_route);
      return VK_ERROR_FEATURE_NOT_PRESENT;
   }

   /* Monolithic static-VRS compile where radv_nir_lower_sw_vrs() intentionally declined coarse
    * lowering (e.g., non-hoistable derivative with wave subgroup op) keeps fine 1x1 FS. */
   if (!is_gpl_fast_link && vrs_key.vrs_may_be_enabled && !vrs_key.bc250_sw_vrs_lazy && !pipeline->bc250_sw_vrs_lazy)
      return VK_SUCCESS;

   if (!radv_bc250_fs_accepts_rate_route(&fs->info, route) || !radv_bc250_link_vrs(device, pipeline, route)) {
      fprintf(stderr, "radv: BC-250 SW-VRS Tier 2 failed to link PrimitiveShadingRateKHR route %u (fs inputs=%u)\n",
              route, fs->info.ps.num_inputs);
      return VK_ERROR_FEATURE_NOT_PRESENT;
   }

   return VK_SUCCESS;
}

static VkResult
radv_graphics_pipeline_compile(struct radv_device *device, struct vk_pipeline_cache *cache,
                               const VkGraphicsPipelineCreateInfo *pCreateInfo,
                               const struct radv_graphics_pipeline_state *gfx_state,
                               struct radv_graphics_pipeline *pipeline)
{
   const bool fast_linking_enabled = !device->bc250_env.gpl_source_link && radv_is_fast_linking_enabled(pCreateInfo);
   const struct radv_compiler_info *compiler_info = &device->compiler_info;
   bool skip_shaders_cache = radv_pipeline_skip_shaders_cache(device, &pipeline->base);
   /* GPL Task transport owns private compute executables not serialized by the ordinary
    * library shader cache. Retained NIR must keep its transport metadata as well. */
   skip_shaders_cache |= pipeline->bc250_task_pipeline ||
      (pipeline->base.type == RADV_PIPELINE_GRAPHICS_LIB &&
       (pipeline->active_stages & VK_SHADER_STAGE_TASK_BIT_EXT));
   const bool bc250_prepare_before_cache = radv_device_physical(device)->bc250_native_mesh &&
      ((pipeline->active_stages & VK_SHADER_STAGE_TASK_BIT_EXT) ||
       (compiler_info->key.bc250_split_mesh && (pipeline->active_stages & VK_SHADER_STAGE_MESH_BIT_EXT)));
   struct radv_shader_stage *stages = gfx_state->stages;
   const VkPipelineCreationFeedbackCreateInfo *creation_feedback =
      vk_find_struct_const(pCreateInfo->pNext, PIPELINE_CREATION_FEEDBACK_CREATE_INFO);
   VkPipelineCreationFeedback pipeline_feedback = {
      .flags = VK_PIPELINE_CREATION_FEEDBACK_VALID_BIT,
   };
   VkResult result = VK_SUCCESS;
   const bool retain_shaders =
      !!(pipeline->base.create_flags & VK_PIPELINE_CREATE_2_RETAIN_LINK_TIME_OPTIMIZATION_INFO_BIT_EXT);
   struct radv_retained_shaders *retained_shaders = NULL;

   int64_t pipeline_start = os_time_get_nano();

   /* Skip the shaders cache when any of the below are true:
    * - fast-linking is enabled because it's useless to cache unoptimized pipelines
    * - graphics pipeline libraries are created with the RETAIN_LINK_TIME_OPTIMIZATION flag and
    *   module identifiers are used (ie. no SPIR-V provided).
    */
   if (fast_linking_enabled) {
      skip_shaders_cache = true;
   } else if (retain_shaders) {
      assert(pipeline->base.create_flags & VK_PIPELINE_CREATE_2_LIBRARY_BIT_KHR);
      for (uint32_t i = 0; i < MESA_VULKAN_SHADER_STAGES; i++) {
         if (stages[i].stage != MESA_SHADER_NONE && !stages[i].spirv.size) {
            skip_shaders_cache = true;
            break;
         }
      }
   }

   /* BC250 Mesh LDS fit retry (radv_bc250_fit_retry): without the cached plan,
    * a cache hit would pair the retried shaders with the first attempt's split
    * draw multiplier (radv_bc250_prepare_task runs before the lookup). */
   if ((stages[MESA_SHADER_MESH].bc250_fit_reclaim || stages[MESA_SHADER_MESH].bc250_fit_allow_scratch) &&
       !compiler_info->key.bc250_cache_plan)
      skip_shaders_cache = true;

   /* Cached native split shaders still require their draw multiplier and
    * argument helper. Reconstruct those before lookup; task-backed pipelines
    * retain their existing cache exclusion until their metadata is covered. */
   bool found_in_application_cache = true;
   const bool restored_bc250 = bc250_prepare_before_cache &&
      (compiler_info->key.bc250_cache_plan || device->bc250_env.pipeline_plan) &&
      pipeline->base.type == RADV_PIPELINE_GRAPHICS && !skip_shaders_cache &&
      radv_graphics_pipeline_cache_search(device, cache, pipeline, &gfx_state->layout, &found_in_application_cache);
   if (bc250_prepare_before_cache && !restored_bc250) {
      if (pipeline->base.create_flags & VK_PIPELINE_CREATE_2_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT)
         return VK_PIPELINE_COMPILE_REQUIRED;
      result = radv_bc250_prepare_task(device, pipeline, gfx_state);
      if (result != VK_SUCCESS)
         return result;
      skip_shaders_cache |= pipeline->bc250_task_pipeline != VK_NULL_HANDLE && !device->bc250_env.pipeline_plan;
   }

   if (restored_bc250 || (!skip_shaders_cache &&
       radv_graphics_pipeline_cache_search(device, cache, pipeline, &gfx_state->layout, &found_in_application_cache))) {
      if (bc250_prepare_before_cache && BC250_GETENV(BC250_TRACE_COMPILE))
         fprintf(stderr, "BC250 graphics cache hit: split_pieces=%u\n", pipeline->bc250_direct_split_pieces);
      if (found_in_application_cache)
         pipeline_feedback.flags |= VK_PIPELINE_CREATION_FEEDBACK_APPLICATION_PIPELINE_CACHE_HIT_BIT;

      if (retain_shaders) {
         /* For graphics pipeline libraries created with the RETAIN_LINK_TIME_OPTIMIZATION flag, we
          * need to retain the stage info because we can't know if the LTO pipelines will
          * be find in the shaders cache.
          */
         struct radv_graphics_lib_pipeline *gfx_pipeline_lib = radv_pipeline_to_graphics_lib(&pipeline->base);

         gfx_pipeline_lib->stages = radv_copy_shader_stage_create_info(device, pCreateInfo->stageCount,
                                                                       pCreateInfo->pStages, gfx_pipeline_lib->mem_ctx);
         if (!gfx_pipeline_lib->stages)
            return VK_ERROR_OUT_OF_HOST_MEMORY;

         gfx_pipeline_lib->stage_count = pCreateInfo->stageCount;

         for (unsigned i = 0; i < pCreateInfo->stageCount; i++) {
            mesa_shader_stage s = vk_to_mesa_shader_stage(pCreateInfo->pStages[i].stage);
            gfx_pipeline_lib->stage_keys[s] = gfx_state->key.stage_info[s];
         }
      }

      radv_graphics_pipeline_attach_sw_vrs_lazy(device, cache, pipeline, gfx_state, stages, true, skip_shaders_cache);

      result = VK_SUCCESS;
      goto done;
   }

   if (pipeline->base.create_flags & VK_PIPELINE_CREATE_2_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT)
      return VK_PIPELINE_COMPILE_REQUIRED;

   if (retain_shaders) {
      struct radv_graphics_lib_pipeline *gfx_pipeline_lib = radv_pipeline_to_graphics_lib(&pipeline->base);
      retained_shaders = &gfx_pipeline_lib->retained_shaders;
   }

   if (radv_device_physical(device)->bc250_native_mesh && !bc250_prepare_before_cache) {
      VkResult hybrid_result = radv_bc250_prepare_task(device, pipeline, gfx_state);
      if (hybrid_result != VK_SUCCESS)
         return hybrid_result;
   }

   const bool noop_fs = radv_pipeline_needs_noop_fs(pipeline, &gfx_state->key.gfx_state);

   struct radv_bc250_async_job *async_job = NULL;
   /* The pipeline plan is captured from the final binaries: no quick/optimized swap with it. */
   if (!retained_shaders && !device->bc250_env.pipeline_plan &&
       radv_bc250_async_allowed(device, pipeline, stages, fast_linking_enabled))
      async_job = calloc(1, sizeof(*async_job));

   const VkShaderStageFlags nir_cache_misses = radv_graphics_shaders_lookup_nir(compiler_info, cache, stages);
   result = radv_graphics_shaders_spirv_to_nir(compiler_info, stages, pipeline->base.is_internal);
   if (result != VK_SUCCESS) {
      free(async_job);
      return result;
   }
   radv_graphics_shaders_insert_nir(compiler_info, cache, stages, nir_cache_misses);

   if (retained_shaders)
      radv_pipeline_retain_shaders(retained_shaders, stages);

   bc250_async_capture = async_job;
   /* RADV_BC250_ASYNC_COMPILE: the quick binaries are never cached. */
   result = radv_graphics_shaders_create(device, cache, stages, &gfx_state->key.gfx_state,
                                         skip_shaders_cache || async_job, noop_fs, retained_shaders != NULL,
                                         pipeline->base.shaders, &pipeline->base.gs_copy_shader);
   bc250_async_capture = NULL;
   if (async_job && (result != VK_SUCCESS || !async_job->stage_mask)) {
      radv_bc250_async_free_nir(async_job);
      free(async_job);
      async_job = NULL;
   }

   if (result == VK_SUCCESS)
      radv_graphics_pipeline_attach_sw_vrs_lazy(device, cache, pipeline, gfx_state, stages, false, skip_shaders_cache);

   if (result == VK_SUCCESS && device->bc250_env.pipeline_plan && pipeline->base.shaders[MESA_SHADER_MESH]) {
      radv_bc250_capture_pipeline_plan(device, pipeline, &stages[MESA_SHADER_MESH]);
      radv_bc250_graphics_state_hash(device, pCreateInfo, gfx_state, pipeline->bc250_plan.state_hash);
      if (!radv_bc250_pipeline_plan_admitted(&pipeline->bc250_plan, pipeline->base.shaders[MESA_SHADER_MESH]))
         result = VK_ERROR_FEATURE_NOT_PRESENT;
   }

   if (result == VK_SUCCESS && async_job) {
      async_job->device = device;
      async_job->pipeline = pipeline;
      async_job->skip_shaders_cache = skip_shaders_cache;
      async_job->gfx_state = gfx_state->key.gfx_state;
      util_queue_fence_init(&async_job->fence);
      pipeline->bc250_async = async_job;
      util_queue_add_job(&device->bc250_async_queue, async_job, &async_job->fence, radv_bc250_async_execute, NULL, 0);
      if (BC250_GETENV(BC250_TRACE_COMPILE))
         fprintf(stderr, "BC250 ASYNC COMPILE: quick binaries bound, optimized queued (stages 0x%x)\n",
                 async_job->stage_mask);
   } else if (result == VK_SUCCESS && !skip_shaders_cache) {
      /* Only a pipeline that has all of its shaders goes into the shaders cache. An entry without them
       * is a hit for every later creation of the same pipeline (session 486). */
      radv_pipeline_cache_insert(device, cache, &pipeline->base);
   }

   for (int i = 0; i < MESA_VULKAN_SHADER_STAGES; ++i) {
      if (stages[i].nir) {
         if (radv_can_dump_shader_stats(&device->compiler_info, stages[i].nir) && pipeline->base.shaders[i]) {
            radv_dump_shader_stats(device, &pipeline->base, pipeline->base.shaders[i], stderr);
         }
      }
   }

done:
   pipeline_feedback.duration = os_time_get_nano() - pipeline_start;

   if (creation_feedback) {
      *creation_feedback->pPipelineCreationFeedback = pipeline_feedback;

      if (creation_feedback->pipelineStageCreationFeedbackCount > 0) {
         uint32_t num_feedbacks = 0;

         for (uint32_t i = 0; i < pCreateInfo->stageCount; i++) {
            mesa_shader_stage s = vk_to_mesa_shader_stage(pCreateInfo->pStages[i].stage);
            creation_feedback->pPipelineStageCreationFeedbacks[num_feedbacks++] = stages[s].feedback;
         }

         /* Stages imported from graphics pipeline libraries are defined as additional entries in the
          * order they were imported.
          */
         const VkPipelineLibraryCreateInfoKHR *libs_info =
            vk_find_struct_const(pCreateInfo->pNext, PIPELINE_LIBRARY_CREATE_INFO_KHR);
         if (libs_info) {
            for (uint32_t i = 0; i < libs_info->libraryCount; i++) {
               VK_FROM_HANDLE(radv_pipeline, pipeline_lib, libs_info->pLibraries[i]);
               struct radv_graphics_lib_pipeline *gfx_pipeline_lib = radv_pipeline_to_graphics_lib(pipeline_lib);

               if (!gfx_pipeline_lib->base.active_stages)
                  continue;

               radv_foreach_stage (s, gfx_pipeline_lib->base.active_stages) {
                  creation_feedback->pPipelineStageCreationFeedbacks[num_feedbacks++] = stages[s].feedback;
               }
            }
         }

         assert(num_feedbacks == creation_feedback->pipelineStageCreationFeedbackCount);
      }
   }

   return result;
}

static VkResult
radv_graphics_pipeline_import_binaries(struct radv_device *device, struct radv_graphics_pipeline *pipeline,
                                       const struct radv_pipeline_layout *layout,
                                       const VkPipelineBinaryInfoKHR *binary_info)
{
   struct mesa_blake3 ctx;

   _mesa_blake3_init(&ctx);
   const struct radv_pipeline_binary *plan_binary = NULL;

   for (uint32_t i = 0; i < binary_info->binaryCount; i++) {
      VK_FROM_HANDLE(radv_pipeline_binary, pipeline_binary, binary_info->pPipelineBinaries[i]);
      struct radv_shader *shader;
      struct blob_reader blob;

      if (radv_bc250_pipeline_binary_is_plan(pipeline_binary)) {
         const bool complete_lib = pipeline->base.type == RADV_PIPELINE_GRAPHICS_LIB &&
            device->bc250_env.gpl_binary_link &&
            radv_pipeline_to_graphics_lib(&pipeline->base)->lib_flags == ALL_GRAPHICS_LIB_FLAGS;
         if (!device->bc250_env.pipeline_plan || plan_binary ||
             (pipeline->base.type != RADV_PIPELINE_GRAPHICS && !complete_lib))
            return VK_ERROR_FEATURE_NOT_PRESENT;
         plan_binary = pipeline_binary;
         _mesa_blake3_update(&ctx, pipeline_binary->key, sizeof(pipeline_binary->key));
         continue;
      }

      blob_reader_init(&blob, pipeline_binary->data, pipeline_binary->size);

      shader = radv_shader_deserialize(device, pipeline_binary->key, sizeof(pipeline_binary->key), &blob);
      if (!shader)
         return VK_ERROR_OUT_OF_DEVICE_MEMORY;
      if (device->bc250_env.pipeline_plan &&
          (blob.overrun || shader->info.stage >= MESA_VULKAN_SHADER_STAGES ||
           shader->info.stage == MESA_SHADER_TASK || shader->info.stage == MESA_SHADER_COMPUTE ||
           pipeline->base.shaders[shader->info.stage])) {
         radv_shader_unref(device, shader);
         return VK_ERROR_FEATURE_NOT_PRESENT;
      }

      if (shader->info.stage == MESA_SHADER_VERTEX && i > 0) {
         /* The GS copy-shader is a VS placed after all other stages. */
         pipeline->base.gs_copy_shader = shader;
      } else {
         pipeline->base.shaders[shader->info.stage] = shader;
      }

      _mesa_blake3_update(&ctx, pipeline_binary->key, sizeof(pipeline_binary->key));
   }

   _mesa_blake3_final(&ctx, pipeline->base.blake3);

   if (device->bc250_env.pipeline_plan && pipeline->base.shaders[MESA_SHADER_MESH]) {
      if (!plan_binary)
         return VK_ERROR_FEATURE_NOT_PRESENT;
      VkResult result = radv_bc250_pipeline_binary_restore(device, pipeline, layout, plan_binary);
      if (result != VK_SUCCESS)
         return result;
   } else if (plan_binary) {
      return VK_ERROR_FEATURE_NOT_PRESENT;
   }

   pipeline->has_pipeline_binaries = true;

   return VK_SUCCESS;
}

/* BC250 Mesh LDS fit. An expanded Mesh shader (every triangle owns three
 * private vertices) keeps its output staging and the expanded outputs in LDS.
 * When they do not fit, the NGG lowering would move outputs to the Mesh
 * scratch ring, which is not validated on GFX1013, and the pipeline is refused
 * (bc250_lds_refused). Instead of failing pipeline creation, compile it again:
 *   1. same pieces, dead shared-variable copies dropped (bc250_fit_reclaim);
 *   2. then one more piece per retry (bc250_fit_min_pieces), each piece
 *      handling fewer triangles: fewer expanded vertices, the same launch
 *      class (expanded private vertices, fast launch 0, no scratch ring),
 *      until it fits or the split refuses (at most 5 pieces).
 * Only pipelines refused today take this path: every pipeline that fits is
 * compiled exactly as before. Each retry is a deterministic function of the
 * pipeline's inputs and the compiler key, so a cached result stays valid;
 * the split draw multiplier is restored from the cached plan
 * (BC250_CACHE_PLAN), and without it a retried pipeline is not cached (see
 * radv_graphics_pipeline_compile). Returns true when gfx_state is ready for
 * another compile. */
static bool
radv_bc250_fit_reset(struct radv_device *device, struct radv_graphics_pipeline *pipeline,
                     const VkGraphicsPipelineCreateInfo *pCreateInfo, struct radv_graphics_pipeline_state *gfx_state,
                     VkShaderStageFlags active_stages, bool reclaim, unsigned min_pieces, bool allow_scratch);

static bool
radv_bc250_fit_retry(struct radv_device *device, struct radv_graphics_pipeline *pipeline,
                     const VkGraphicsPipelineCreateInfo *pCreateInfo, struct radv_graphics_pipeline_state *gfx_state,
                     VkShaderStageFlags active_stages, unsigned attempt)
{
   if (!radv_device_physical(device)->bc250_native_mesh || !gfx_state->stages ||
       pipeline->base.type != RADV_PIPELINE_GRAPHICS ||
       vk_find_struct_const(pCreateInfo->pNext, PIPELINE_LIBRARY_CREATE_INFO_KHR))
      return false;
   const struct radv_shader_stage *ms = &gfx_state->stages[MESA_SHADER_MESH];
   if (!ms->bc250_lds_refused)
      return false;
   /* Skip the same-pieces step when there is nothing to drop, or when the
    * refused attempt already had the compact layout (RADV_BC250_MESH_COMPACT_LDS)
    * or dropped the dead copies itself (RADV_BC250_MESH_DIRECT_READ dead part). */
   const unsigned pieces = MAX2(ms->bc250_split_pieces, 1);
   const bool reclaimed = ms->bc250_fit_reclaim || device->compiler_info.key.bc250_mesh_compact_lds ||
                          (device->compiler_info.key.bc250_mesh_direct_read & RADV_BC250_DIRECT_READ_DEAD) ||
                          !ms->bc250_dead_shared;
   bool reclaim = false;
   bool allow_scratch = false;
   unsigned min_pieces = 0;
   if (!radv_bc250_fit_retry_next(pieces, ms->bc250_fit_min_pieces, ms->bc250_fit_allow_scratch, reclaimed,
                                  ms->bc250_lds_needs_scratch, RADV_BC250_MAX_SPLIT_PIECES, attempt, &reclaim,
                                  &min_pieces, &allow_scratch))
      return false;
   if (BC250_GETENV(BC250_TRACE_COMPILE))
      fprintf(stderr,
              "BC250 Mesh LDS fit: retry %u after refusal with pieces=%u reclaim=%u allow_scratch=%u: "
              "min_pieces=%u reclaim=%u allow_scratch=%u\n",
              attempt, pieces, ms->bc250_fit_reclaim, ms->bc250_fit_allow_scratch, min_pieces, reclaim, allow_scratch);
   return radv_bc250_fit_reset(device, pipeline, pCreateInfo, gfx_state, active_stages, reclaim, min_pieces,
                               allow_scratch);
}

/* Undo a refused attempt's pipeline state (radv_bc250_prepare_task) and regenerate gfx_state for
 * another compile with the given fit parameters. Returns true when gfx_state is ready. */
static bool
radv_bc250_fit_reset(struct radv_device *device, struct radv_graphics_pipeline *pipeline,
                     const VkGraphicsPipelineCreateInfo *pCreateInfo, struct radv_graphics_pipeline_state *gfx_state,
                     VkShaderStageFlags active_stages, bool reclaim, unsigned min_pieces, bool allow_scratch)
{
   /* Undo the refused attempt's pipeline state (radv_bc250_prepare_task). */
   VkDevice _device = radv_device_to_handle(device);
   if (pipeline->bc250_task_pipeline)
      radv_DestroyPipeline(_device, pipeline->bc250_task_pipeline, NULL);
   if (pipeline->bc250_setup_pipeline && !pipeline->bc250_shared_setup)
      radv_DestroyPipeline(_device, pipeline->bc250_setup_pipeline, NULL);
   if (pipeline->bc250_task_layout && !pipeline->bc250_shared_setup)
      radv_DestroyPipelineLayout(_device, pipeline->bc250_task_layout, NULL);
   pipeline->bc250_task_pipeline = VK_NULL_HANDLE;
   pipeline->bc250_setup_pipeline = VK_NULL_HANDLE;
   pipeline->bc250_task_layout = VK_NULL_HANDLE;
   pipeline->bc250_shared_setup = false;
   pipeline->bc250_payload_stride = 0;
   pipeline->bc250_ordered = false;
   pipeline->bc250_direct_split_pieces = 0;
   pipeline->active_stages = active_stages;
   for (unsigned i = 0; i < MESA_VULKAN_SHADER_STAGES; i++) {
      if (pipeline->base.shaders[i]) {
         radv_shader_unref(device, pipeline->base.shaders[i]);
         pipeline->base.shaders[i] = NULL;
      }
   }
   radv_bc250_sw_vrs_lazy_unref(device, pipeline->bc250_sw_vrs_lazy);
   pipeline->bc250_sw_vrs_lazy = NULL;
   if (pipeline->bc250_rate_fs) {
      radv_shader_unref(device, pipeline->bc250_rate_fs);
      pipeline->bc250_rate_fs = NULL;
   }

   if (pipeline->base.gs_copy_shader) {
      radv_shader_unref(device, pipeline->base.gs_copy_shader);
      pipeline->base.gs_copy_shader = NULL;
   }

   radv_graphics_pipeline_state_finish(device, gfx_state);
   if (radv_generate_graphics_pipeline_state(device, pCreateInfo, gfx_state) != VK_SUCCESS || !gfx_state->stages) {
      /* The caller finishes gfx_state again: leave it empty. */
      memset(gfx_state, 0, sizeof(*gfx_state));
      radv_pipeline_layout_init(device, &gfx_state->layout, false);
      return false;
   }
   gfx_state->stages[MESA_SHADER_MESH].bc250_fit_reclaim = reclaim;
   gfx_state->stages[MESA_SHADER_MESH].bc250_fit_min_pieces = min_pieces;
   gfx_state->stages[MESA_SHADER_MESH].bc250_fit_allow_scratch = allow_scratch;
   return true;
}

/* session 486: the state setup of a complete graphics pipeline reads the pipeline's shaders without a
 * null check. radv_pipeline_init_vertex_input_state reads the vertex shader's info, and
 * radv_pipeline_init_shader_stages_state reads the registers of every stage. Each of the four ways a
 * pipeline gets its shaders - a compile, imported libraries, imported pipeline binaries and a hit in
 * the shaders cache - can leave a stage empty, so check the shaders the state setup needs before it
 * runs and refuse the pipeline instead of faulting on a null shader.
 */
/* radv_pipeline_stage_cover.h mirrors two enums by value, because a host test drives its rule without
 * a Vulkan or a Mesa header. These hold the two in step. */
/* The casts keep MSVC quiet about a comparison of two enumeration types (C5287). */
static_assert((uint32_t)RADV_STAGE_COVER_VERTEX == (uint32_t)VK_SHADER_STAGE_VERTEX_BIT &&
                 (uint32_t)RADV_STAGE_COVER_TESS_CTRL == (uint32_t)VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT &&
                 (uint32_t)RADV_STAGE_COVER_TESS_EVAL == (uint32_t)VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT &&
                 (uint32_t)RADV_STAGE_COVER_GEOMETRY == (uint32_t)VK_SHADER_STAGE_GEOMETRY_BIT &&
                 (uint32_t)RADV_STAGE_COVER_FRAGMENT == (uint32_t)VK_SHADER_STAGE_FRAGMENT_BIT &&
                 (uint32_t)RADV_STAGE_COVER_TASK == (uint32_t)VK_SHADER_STAGE_TASK_BIT_EXT &&
                 (uint32_t)RADV_STAGE_COVER_MESH == (uint32_t)VK_SHADER_STAGE_MESH_BIT_EXT,
              "radv_stage_cover_stage must hold VkShaderStageFlagBits values");
static_assert((uint32_t)RADV_STAGE_COVER_SLOT_VERTEX == BITFIELD_BIT(MESA_SHADER_VERTEX) &&
                 (uint32_t)RADV_STAGE_COVER_SLOT_TESS_CTRL == BITFIELD_BIT(MESA_SHADER_TESS_CTRL) &&
                 (uint32_t)RADV_STAGE_COVER_SLOT_TESS_EVAL == BITFIELD_BIT(MESA_SHADER_TESS_EVAL) &&
                 (uint32_t)RADV_STAGE_COVER_SLOT_GEOMETRY == BITFIELD_BIT(MESA_SHADER_GEOMETRY) &&
                 (uint32_t)RADV_STAGE_COVER_SLOT_FRAGMENT == BITFIELD_BIT(MESA_SHADER_FRAGMENT) &&
                 (uint32_t)RADV_STAGE_COVER_SLOT_TASK == BITFIELD_BIT(MESA_SHADER_TASK) &&
                 (uint32_t)RADV_STAGE_COVER_SLOT_MESH == BITFIELD_BIT(MESA_SHADER_MESH),
              "radv_stage_cover_slot must hold 1u << mesa_shader_stage");

static uint32_t
radv_pipeline_shader_slots(struct radv_shader *const *shaders)
{
   uint32_t slots = 0;

   for (unsigned s = 0; s < MESA_VULKAN_SHADER_STAGES; s++) {
      if (shaders[s])
         slots |= BITFIELD_BIT(s);
   }

   return slots;
}

static VkResult
radv_graphics_pipeline_import_task_library(struct radv_device *device,
   struct radv_graphics_pipeline *pipeline, const VkGraphicsPipelineCreateInfo *info,
   const struct radv_pipeline_layout *layout)
{
   const VkPipelineLibraryCreateInfoKHR *libs = vk_find_struct_const(info->pNext, PIPELINE_LIBRARY_CREATE_INFO_KHR);
   const struct radv_graphics_pipeline *source = NULL;
   if (!libs)
      return VK_SUCCESS;
   for (unsigned i = 0; i < libs->libraryCount; i++) {
      VK_FROM_HANDLE(radv_pipeline, base, libs->pLibraries[i]);
      const struct radv_graphics_lib_pipeline *lib = radv_pipeline_to_graphics_lib(base);
      if (!lib->base.bc250_task_pipeline)
         continue;
      if (source)
         return VK_ERROR_FEATURE_NOT_PRESENT;
      source = &lib->base;
   }
   return source ? radv_bc250_clone_task_library(device, pipeline, source, layout) : VK_SUCCESS;
}

static VkResult
radv_graphics_pipeline_check_shaders(struct radv_device *device, const struct radv_graphics_pipeline *pipeline)
{
   const uint32_t slots = radv_pipeline_shader_slots(pipeline->base.shaders);
   const struct radv_shader *ps = pipeline->base.shaders[MESA_SHADER_FRAGMENT];
   if (pipeline->tir_pgp_forced_samples || (ps && ps->info.ps.tir_dynamic_output)) {
      if (!ps || !ps->info.ps.tir_dynamic_output ||
          ps->info.ps.tir_forced_samples != pipeline->tir_pgp_forced_samples)
         return VK_ERROR_FEATURE_NOT_PRESENT;
   }

   /* Every stage the application asked for must resolve to a shader, including through the stage
    * merging of GFX9 and later (radv_pipeline_stage_cover.h). The state setup and the draw read the
    * shaders without a null check (session 486). */
   if (!radv_pipeline_stages_covered(pipeline->active_stages, slots)) {
      return vk_errorf(device, VK_ERROR_OUT_OF_DEVICE_MEMORY,
                       "pipeline stages 0x%x have shaders in slots 0x%x only", pipeline->active_stages, slots);
   }

   return VK_SUCCESS;
}

static VkResult
radv_pgp_so_pipeline_init(struct radv_graphics_pipeline *pipeline, struct radv_device *device,
   const VkGraphicsPipelineCreateInfo *pCreateInfo)
{
   const struct bc250_pgp_so_pipeline *so = __vk_find_struct((void *)pCreateInfo->pNext, BC250_STRUCTURE_TYPE_PGP_SO);
   if (so) {
      const bool library = vk_graphics_pipeline_create_flags(pCreateInfo) & VK_PIPELINE_CREATE_2_LIBRARY_BIT_KHR;
      const enum amd_gfx_level gfx_level = radv_device_physical(device)->info.gfx_level;
      if (so->revision != BC250_PGP_SO_REVISION || gfx_level < GFX10 || gfx_level > GFX10_3 ||
          (so->mode != BC250_PGP_SO_CAPTURE && so->mode != BC250_PGP_SO_LINK && so->mode != BC250_PGP_SO_FULL) ||
          (so->mode == BC250_PGP_SO_CAPTURE && !library) ||
          ((so->mode == BC250_PGP_SO_LINK || so->mode == BC250_PGP_SO_FULL) && library) ||
          (so->mode == BC250_PGP_SO_CAPTURE && so->table) ||
          ((so->mode == BC250_PGP_SO_LINK || so->mode == BC250_PGP_SO_FULL) && !bc250_pgp_so_table_valid(so->table)))
         return VK_ERROR_FEATURE_NOT_PRESENT;
      pipeline->bc250_pgp_so_capture = so->mode == BC250_PGP_SO_CAPTURE || so->mode == BC250_PGP_SO_FULL;
      if (so->mode == BC250_PGP_SO_LINK || so->mode == BC250_PGP_SO_FULL) {
         pipeline->bc250_pgp_so_table = malloc(sizeof(*so->table));
         if (!pipeline->bc250_pgp_so_table) return VK_ERROR_OUT_OF_HOST_MEMORY;
         memcpy(pipeline->bc250_pgp_so_table, so->table, sizeof(*so->table));
      }
   }
   return VK_SUCCESS;
}

static VkResult
radv_graphics_pipeline_init(struct radv_device *device, struct vk_pipeline_cache *cache,
                            const VkGraphicsPipelineCreateInfo *pCreateInfo, struct radv_graphics_pipeline *pipeline)
{
   VkResult so_result = radv_pgp_so_pipeline_init(pipeline, device, pCreateInfo);
   if (so_result != VK_SUCCESS) return so_result;
   const struct bc250_tir_pipeline *tir = __vk_find_struct((void *)pCreateInfo->pNext, BC250_STRUCTURE_TYPE_TIR);
   if (tir && tir->revision == BC250_TIR_PGP_REVISION) {
      pipeline->tir_pgp_forced_samples = tir->forced_samples;
      pipeline->tir_pgp_output_samples = tir->output_samples;
   }
   struct radv_graphics_pipeline_state gfx_state;
   VkResult result = VK_SUCCESS;

   pipeline->last_vgt_api_stage = MESA_SHADER_NONE;

   const VkPipelineLibraryCreateInfoKHR *libs_info =
      vk_find_struct_const(pCreateInfo->pNext, PIPELINE_LIBRARY_CREATE_INFO_KHR);

   const VkPipelineBinaryInfoKHR *binary_info = vk_find_struct_const(pCreateInfo->pNext, PIPELINE_BINARY_INFO_KHR);
   const bool import_pipeline_binaries = binary_info && binary_info->binaryCount > 0;

   /* If we have libraries, import them first. */
   if (libs_info) {
      for (uint32_t i = 0; i < libs_info->libraryCount; i++) {
         VK_FROM_HANDLE(radv_pipeline, pipeline_lib, libs_info->pLibraries[i]);
         struct radv_graphics_lib_pipeline *gfx_pipeline_lib = radv_pipeline_to_graphics_lib(pipeline_lib);

         assert(pipeline_lib->type == RADV_PIPELINE_GRAPHICS_LIB);

         radv_graphics_pipeline_import_lib(pipeline, gfx_pipeline_lib, import_pipeline_binaries);
      }
   }

   radv_pipeline_import_graphics_info(pipeline, pCreateInfo);

   result = radv_generate_graphics_pipeline_state(device, pCreateInfo, &gfx_state);
   if (result != VK_SUCCESS)
      return result;

   result = radv_graphics_pipeline_import_task_library(device, pipeline, pCreateInfo, &gfx_state.layout);
   if (result != VK_SUCCESS) {
      radv_graphics_pipeline_state_finish(device, &gfx_state);
      return result;
   }

   /* A fast link owns its private handles, even after library destruction.
    * Partial compiled interfaces are refused until their route compatibility
    * has been proven independently. */
   if (!import_pipeline_binaries && libs_info && device->bc250_env.gpl_binary_link && !pipeline->bc250_task_pipeline) {
      struct radv_graphics_lib_pipeline *compiled = NULL;
      for (unsigned i = 0; i < libs_info->libraryCount; i++) {
         VK_FROM_HANDLE(radv_pipeline, imported, libs_info->pLibraries[i]);
         struct radv_graphics_lib_pipeline *lib = radv_pipeline_to_graphics_lib(imported);
         if (lib->base.bc250_plan.version)
            compiled = lib;
      }
      if (compiled) {
         uint8_t hash[32];
         radv_bc250_graphics_state_hash(device, pCreateInfo, &gfx_state, hash);
         if (libs_info->libraryCount != 1 || pCreateInfo->stageCount ||
             compiled->lib_flags != ALL_GRAPHICS_LIB_FLAGS || !radv_is_fast_linking_enabled(pCreateInfo) ||
             memcmp(hash, compiled->base.bc250_plan.state_hash, sizeof(hash))) {
            result = VK_ERROR_FEATURE_NOT_PRESENT;
         } else {
            VK_FROM_HANDLE(radv_pipeline, producer, compiled->base.bc250_task_pipeline);
            VK_FROM_HANDLE(radv_pipeline, setup, compiled->base.bc250_setup_pipeline);
            result = radv_bc250_restore_cached_plan(device, pipeline, &gfx_state.layout,
               &compiled->base.bc250_plan, pipeline->base.shaders[MESA_SHADER_MESH],
               pipeline->base.shaders[MESA_SHADER_FRAGMENT],
               producer ? producer->shaders[MESA_SHADER_COMPUTE] : NULL,
               producer && setup ? setup->shaders[MESA_SHADER_COMPUTE] : NULL);
         }
         if (result != VK_SUCCESS) {
            radv_graphics_pipeline_state_finish(device, &gfx_state);
            return result;
         }
      }
   }

   if (import_pipeline_binaries) {
      result = radv_graphics_pipeline_import_binaries(device, pipeline, &gfx_state.layout, binary_info);
      if (result == VK_SUCCESS && pipeline->bc250_plan.version) {
         uint8_t hash[32];
         radv_bc250_graphics_state_hash(device, pCreateInfo, &gfx_state, hash);
         if (memcmp(hash, pipeline->bc250_plan.state_hash, sizeof(hash)))
            result = VK_ERROR_FEATURE_NOT_PRESENT;
      }
   } else {
      radv_graphics_pipeline_hash(device, &gfx_state, pipeline->base.blake3);

      if (gfx_state.compilation_required) {
         const VkShaderStageFlags active_stages = pipeline->active_stages;
         result = radv_graphics_pipeline_compile(device, cache, pCreateInfo, &gfx_state, pipeline);
         /* BC250 Mesh LDS fit: see radv_bc250_fit_retry. */
         unsigned retries = 0;
         while (result == VK_ERROR_FEATURE_NOT_PRESENT &&
                radv_bc250_fit_retry(device, pipeline, pCreateInfo, &gfx_state, active_stages, retries + 1)) {
            retries++;
            result = radv_graphics_pipeline_compile(device, cache, pCreateInfo, &gfx_state, pipeline);
         }
         /* RADV_BC250_MESH_SPLIT_ANY: one last attempt for a Mesh pipeline every route refused,
          * letting Mesh-only lines/points split. Pipelines that already compile never get here.
          * A multiview pipeline that is still refused gets a second pass that also lets the owned and AMD
          * routes take it (radv_bc250_multiview_fast_retry), so the routes proven for it stay first. */
         const bool multiview_pipeline = gfx_state.vk.mv && gfx_state.vk.mv->view_mask;
         for (unsigned pass = 0; pass < (multiview_pipeline ? 2u : 1u); pass++) {
            if (!(result == VK_ERROR_FEATURE_NOT_PRESENT && (active_stages & VK_SHADER_STAGE_MESH_BIT_EXT) &&
                  BC250_ENV_BOOL_P(RADV_BC250_MESH_SPLIT_ANY, false) &&
                  radv_device_physical(device)->bc250_native_mesh && pipeline->base.type == RADV_PIPELINE_GRAPHICS &&
                  !vk_find_struct_const(pCreateInfo->pNext, PIPELINE_LIBRARY_CREATE_INFO_KHR) &&
                  radv_bc250_fit_reset(device, pipeline, pCreateInfo, &gfx_state, active_stages, false, 0, false)))
               break;
            radv_bc250_split_refused_retry = true;
            radv_bc250_multiview_fast_retry = pass == 1;
            result = radv_graphics_pipeline_compile(device, cache, pCreateInfo, &gfx_state, pipeline);
            /* The same LDS fit steps (more, smaller pieces) for the retried form. */
            unsigned split_retries = 0;
            while (result == VK_ERROR_FEATURE_NOT_PRESENT &&
                   radv_bc250_fit_retry(device, pipeline, pCreateInfo, &gfx_state, active_stages, ++split_retries))
               result = radv_graphics_pipeline_compile(device, cache, pCreateInfo, &gfx_state, pipeline);
            radv_bc250_split_refused_retry = false;
            radv_bc250_multiview_fast_retry = false;
            if (BC250_GETENV(BC250_TRACE_COMPILE))
               fprintf(stderr, "BC250 Mesh refused retry (split any topology%s): %s\n",
                       pass ? ", multiview owned/AMD routes" : "", result == VK_SUCCESS ? "admitted" : "refused");
         }
         if (retries && BC250_GETENV(BC250_TRACE_COMPILE))
            fprintf(stderr, "BC250 Mesh LDS fit: %s after %u retries (pieces=%u reclaim=%u allow_scratch=%u)\n",
                    result == VK_SUCCESS ? "admitted" : "refused", retries,
                    gfx_state.stages ? gfx_state.stages[MESA_SHADER_MESH].bc250_split_pieces : 0,
                    gfx_state.stages ? gfx_state.stages[MESA_SHADER_MESH].bc250_fit_reclaim : 0,
                    gfx_state.stages ? gfx_state.stages[MESA_SHADER_MESH].bc250_fit_allow_scratch : 0);
      }
   }

   if (result == VK_SUCCESS)
      result = radv_graphics_pipeline_check_shaders(device, pipeline);

   if (result == VK_SUCCESS)
      result = radv_bc250_pipeline_link_vrs(device, pipeline, &gfx_state.vk, gfx_state.no16_logical16, tir != NULL,
                                            libs_info != NULL && !gfx_state.compilation_required);

   if (result == VK_SUCCESS && gfx_state.vk.mv && gfx_state.vk.mv->view_mask) {
      for (unsigned s = 0; s < MESA_VULKAN_SHADER_STAGES; s++)
         if (pipeline->base.shaders[s] && pipeline->base.shaders[s]->info.bc250_pgp_view_data)
            result = VK_ERROR_FEATURE_NOT_PRESENT;
   }

   /* radv_no16.h: whatever path produced the shaders of an admitted 16-sample
    * request (compile, binaries, libraries), a fragment shader must carry a
    * route marker, or the pipeline is not created. Without a fragment shader
    * the draw is NATIVE16 (radv_no16_update_draw_slow). */
   if (result == VK_SUCCESS && gfx_state.no16_logical16) {
      const struct radv_shader *fs = pipeline->base.shaders[MESA_SHADER_FRAGMENT];
      const bool marked =
         !fs || fs->info.ps.no16 == RADV_NO16_DRAW_NATIVE16 || fs->info.ps.no16 == RADV_NO16_DRAW_SPLIT16;
#if defined(RADV_S16F8_PROBE) && RADV_S16F8_PROBE
      fprintf(stderr, "RADV_NO16_AUTO pipeline-result marked=%u\n", marked);
#endif
      if (!marked)
         result = VK_ERROR_FEATURE_NOT_PRESENT;
   }

   if (result != VK_SUCCESS) {
      radv_graphics_pipeline_state_finish(device, &gfx_state);
      return result;
   }

   pipeline->base.pipeline_hash = *(uint64_t *)pipeline->base.blake3;

   if (!radv_pipeline_has_stage(pipeline, MESA_SHADER_MESH))
      pipeline->ia_multi_vgt_param = radv_compute_ia_multi_vgt_param(device, pipeline->base.shaders);
   radv_pipeline_init_dynamic_state(device, pipeline, &gfx_state.vk);

   {
      const struct radv_shader *producer = pipeline->last_vgt_api_stage < MESA_VULKAN_SHADER_STAGES ?
         pipeline->base.shaders[pipeline->last_vgt_api_stage] : NULL;
      if (!!pipeline->bc250_pgp_so_table != !!(producer && producer->info.bc250_pgp_so_capture) ||
          (pipeline->bc250_pgp_so_table && producer->info.is_ngg)) {
         fprintf(stderr, "stream-output final producer refused: table=%u stage=%u producer=%u capture=%u ngg=%u\n",
                 !!pipeline->bc250_pgp_so_table, pipeline->last_vgt_api_stage, !!producer,
                 producer ? producer->info.bc250_pgp_so_capture : 0, producer ? producer->info.is_ngg : 0);
         radv_graphics_pipeline_state_finish(device, &gfx_state);
         return VK_ERROR_FEATURE_NOT_PRESENT;
      }
   }
   pipeline->uses_out_of_order_rast = gfx_state.vk.rs->rasterization_order_amd == VK_RASTERIZATION_ORDER_RELAXED_AMD;
   pipeline->rasterization_stream =
      gfx_state.vk.rs && gfx_state.vk.rs->rasterization_stream < 4 ? gfx_state.vk.rs->rasterization_stream : 0;
   pipeline->uses_vrs_attachment = radv_pipeline_uses_vrs_attachment(pipeline, &gfx_state.vk);
   pipeline->ignore_ds_state = gfx_state.vk.rp && !radv_pipeline_has_ds_attachments(gfx_state.vk.rp);

   const VkGraphicsPipelineCreateInfoRADV *radv_info =
      vk_find_struct_const(pCreateInfo->pNext, GRAPHICS_PIPELINE_CREATE_INFO_RADV);
   if (radv_info)
      pipeline->custom_blend_mode = radv_info->custom_blend_mode;

   radv_graphics_pipeline_state_finish(device, &gfx_state);
   return result;
}

static VkResult
radv_graphics_pipeline_create(VkDevice _device, VkPipelineCache _cache, const VkGraphicsPipelineCreateInfo *pCreateInfo,
                              const VkAllocationCallbacks *pAllocator, VkPipeline *pPipeline)
{
   VK_FROM_HANDLE(radv_device, device, _device);
   VK_FROM_HANDLE(vk_pipeline_cache, cache, _cache);
   struct radv_graphics_pipeline *pipeline;
   VkResult result;

   pipeline = vk_zalloc2(&device->vk.alloc, pAllocator, sizeof(*pipeline), 8, VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   if (pipeline == NULL)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   radv_pipeline_init(device, &pipeline->base, RADV_PIPELINE_GRAPHICS);
   pipeline->base.create_flags = vk_graphics_pipeline_create_flags(pCreateInfo);
   pipeline->base.is_internal = _cache == device->meta_state.cache;

   result = radv_graphics_pipeline_init(device, cache, pCreateInfo, pipeline);
   if (result != VK_SUCCESS) {
      radv_pipeline_destroy(device, &pipeline->base, pAllocator);
      return result;
   }

   radv_bc250_report_mesh_route(device, pipeline->base.shaders[MESA_SHADER_MESH],
      "pipeline", pipeline->bc250_direct_split_pieces, pipeline->bc250_task_pipeline != VK_NULL_HANDLE,
      pipeline->bc250_ordered, pipeline->bc250_plan.flags & RADV_BC250_PLAN_EMPTY);
   /* RADV_BC250_MESH_IDXPASS: a declined or failed index route keeps the Mesh route. */
   if (device->compiler_info.bc250x.idxpass && pipeline->base.shaders[MESA_SHADER_MESH] && !pipeline->bc250_task_pipeline)
      radv_bc250_idx_create(device, pipeline, pCreateInfo);

   radv_pipeline_report_pso_history(device, &pipeline->base);

   *pPipeline = radv_pipeline_to_handle(&pipeline->base);
   radv_rmv_log_graphics_pipeline_create(device, &pipeline->base, pipeline->base.is_internal);
   return VK_SUCCESS;
}

void
radv_destroy_graphics_pipeline(struct radv_device *device, struct radv_graphics_pipeline *pipeline)
{
   if (pipeline->bc250_async) {
      /* Removes a queued job, or waits for a running one. */
      util_queue_drop_job(&device->bc250_async_queue, &pipeline->bc250_async->fence);
      util_queue_fence_destroy(&pipeline->bc250_async->fence);
      radv_bc250_async_free_nir(pipeline->bc250_async);
      free(pipeline->bc250_async);
      pipeline->bc250_async = NULL;
      if (radv_bc250_acquire_load(&pipeline->bc250_opt_ready)) {
         for (unsigned i = 0; i < MESA_VULKAN_SHADER_STAGES; ++i) {
            if (pipeline->bc250_opt_shaders[i] && pipeline->bc250_opt_shaders[i] != pipeline->base.shaders[i])
               radv_shader_unref(device, pipeline->bc250_opt_shaders[i]);
         }
      }
   }
   /* Keep immutable output mapping alive until all pipeline users have joined. */
   free(pipeline->bc250_pgp_so_table);
   if (pipeline->bc250_task_pipeline)
      radv_DestroyPipeline(radv_device_to_handle(device), pipeline->bc250_task_pipeline, NULL);
   if (pipeline->bc250_idx_cs)
      radv_DestroyPipeline(radv_device_to_handle(device), pipeline->bc250_idx_cs, NULL);
   if (pipeline->bc250_idx_gfx)
      radv_DestroyPipeline(radv_device_to_handle(device), pipeline->bc250_idx_gfx, NULL);
   if (pipeline->bc250_idx_layout)
      radv_DestroyPipelineLayout(radv_device_to_handle(device), pipeline->bc250_idx_layout, NULL);
   if (pipeline->bc250_idx_setup)
      radv_DestroyPipeline(radv_device_to_handle(device), pipeline->bc250_idx_setup, NULL);
   if (pipeline->bc250_idx_setup_batch)
      radv_DestroyPipeline(radv_device_to_handle(device), pipeline->bc250_idx_setup_batch, NULL);
   if (pipeline->bc250_idx_setup_layout)
      radv_DestroyPipelineLayout(radv_device_to_handle(device), pipeline->bc250_idx_setup_layout, NULL);
   if (pipeline->bc250_idx_cs_ind)
      radv_DestroyPipeline(radv_device_to_handle(device), pipeline->bc250_idx_cs_ind, NULL);
   if (pipeline->bc250_setup_pipeline && !pipeline->bc250_shared_setup)
      radv_DestroyPipeline(radv_device_to_handle(device), pipeline->bc250_setup_pipeline, NULL);
   if (pipeline->bc250_task_layout && !pipeline->bc250_shared_setup)
      radv_DestroyPipelineLayout(radv_device_to_handle(device), pipeline->bc250_task_layout, NULL);
   radv_bc250_sw_vrs_lazy_unref(device, pipeline->bc250_sw_vrs_lazy);
   pipeline->bc250_sw_vrs_lazy = NULL;
   if (pipeline->bc250_rate_fs) {
      radv_shader_unref(device, pipeline->bc250_rate_fs);
      pipeline->bc250_rate_fs = NULL;
   }

   for (unsigned i = 0; i < MESA_VULKAN_SHADER_STAGES; ++i) {
      if (pipeline->base.shaders[i])
         radv_shader_unref(device, pipeline->base.shaders[i]);
   }

   if (pipeline->base.gs_copy_shader)
      radv_shader_unref(device, pipeline->base.gs_copy_shader);
}

static VkResult
radv_graphics_lib_pipeline_init(struct radv_device *device, struct vk_pipeline_cache *cache,
                                const VkGraphicsPipelineCreateInfo *pCreateInfo,
                                struct radv_graphics_lib_pipeline *pipeline)
{
   VkResult so_result = radv_pgp_so_pipeline_init(&pipeline->base, device, pCreateInfo);
   if (so_result != VK_SUCCESS) return so_result;
   VK_FROM_HANDLE(radv_pipeline_layout, pipeline_layout, pCreateInfo->layout);
   VkResult result;

   const VkGraphicsPipelineLibraryCreateInfoEXT *lib_info =
      vk_find_struct_const(pCreateInfo->pNext, GRAPHICS_PIPELINE_LIBRARY_CREATE_INFO_EXT);
   const VkPipelineLibraryCreateInfoKHR *libs_info =
      vk_find_struct_const(pCreateInfo->pNext, PIPELINE_LIBRARY_CREATE_INFO_KHR);

   struct vk_graphics_pipeline_state *state = &pipeline->graphics_state;

   pipeline->base.last_vgt_api_stage = MESA_SHADER_NONE;
   pipeline->lib_flags = lib_info ? lib_info->flags : 0;

   radv_pipeline_layout_init(device, &pipeline->layout, false);

   const VkPipelineBinaryInfoKHR *binary_info = vk_find_struct_const(pCreateInfo->pNext, PIPELINE_BINARY_INFO_KHR);
   const bool import_pipeline_binaries = binary_info && binary_info->binaryCount > 0;

   /* If we have libraries, import them first. */
   if (libs_info) {
      for (uint32_t i = 0; i < libs_info->libraryCount; i++) {
         VK_FROM_HANDLE(radv_pipeline, pipeline_lib, libs_info->pLibraries[i]);
         struct radv_graphics_lib_pipeline *gfx_pipeline_lib = radv_pipeline_to_graphics_lib(pipeline_lib);

         vk_graphics_pipeline_state_merge(state, &gfx_pipeline_lib->graphics_state);

         radv_pipeline_layout_merge(&pipeline->layout, &gfx_pipeline_lib->layout);

         radv_graphics_pipeline_import_lib(&pipeline->base, gfx_pipeline_lib, import_pipeline_binaries);

         pipeline->lib_flags |= gfx_pipeline_lib->lib_flags;
      }
   }

   result = vk_graphics_pipeline_state_fill(&device->vk, state, pCreateInfo, NULL /* driver_mv */, NULL /* driver_rp */,
                                            0, NULL, NULL, VK_SYSTEM_ALLOCATION_SCOPE_OBJECT, &pipeline->state_data);
   if (result != VK_SUCCESS)
      return result;

   radv_pipeline_import_graphics_info(&pipeline->base, pCreateInfo);

   if (pipeline_layout)
      radv_pipeline_layout_merge(&pipeline->layout, pipeline_layout);

   result = radv_graphics_pipeline_import_task_library(device, &pipeline->base, pCreateInfo, &pipeline->layout);
   if (result != VK_SUCCESS)
      return result;

   if (import_pipeline_binaries) {
      result = radv_graphics_pipeline_import_binaries(device, &pipeline->base, &pipeline->layout, binary_info);
      if (result == VK_SUCCESS && pipeline->base.bc250_plan.version) {
         struct radv_graphics_pipeline_state gfx_state;
         result = radv_generate_graphics_pipeline_state(device, pCreateInfo, &gfx_state);
         if (result == VK_SUCCESS) {
            uint8_t hash[32];
            radv_bc250_graphics_state_hash(device, pCreateInfo, &gfx_state, hash);
            if (memcmp(hash, pipeline->base.bc250_plan.state_hash, sizeof(hash)))
               result = VK_ERROR_FEATURE_NOT_PRESENT;
            radv_graphics_pipeline_state_finish(device, &gfx_state);
         }
      }
   } else {
      struct radv_graphics_pipeline_state gfx_state;

      result = radv_generate_graphics_pipeline_state(device, pCreateInfo, &gfx_state);
      if (result != VK_SUCCESS)
         return result;

      radv_graphics_pipeline_hash(device, &gfx_state, pipeline->base.base.blake3);

      if (device->bc250_env.gpl_binary_link && pipeline->lib_flags == ALL_GRAPHICS_LIB_FLAGS &&
          (pipeline->base.active_stages & VK_SHADER_STAGE_MESH_BIT_EXT) && !libs_info) {
         /* The entire interface is present. Use the monolithic admission and
          * preparation path, then retain only the executables and their plan.
          * Partial libraries keep the conservative source fallback below. */
         VkPipelineCreateFlags2 flags = pipeline->base.base.create_flags;
         pipeline->base.base.type = RADV_PIPELINE_GRAPHICS;
         pipeline->base.base.create_flags &= ~(VK_PIPELINE_CREATE_2_LIBRARY_BIT_KHR |
            VK_PIPELINE_CREATE_2_RETAIN_LINK_TIME_OPTIMIZATION_INFO_BIT_EXT);
         result = radv_graphics_pipeline_compile(device, cache, pCreateInfo, &gfx_state, &pipeline->base);
         pipeline->base.base.type = RADV_PIPELINE_GRAPHICS_LIB;
         pipeline->base.base.create_flags = flags;
      } else if (device->bc250_env.gpl_source_link) {
         VkPipelineShaderStageCreateInfo source[MESA_VULKAN_SHADER_STAGES];
         unsigned count = 0;
         if (libs_info) {
            for (unsigned i = 0; i < libs_info->libraryCount; i++) {
               VK_FROM_HANDLE(radv_pipeline, imported, libs_info->pLibraries[i]);
               struct radv_graphics_lib_pipeline *lib = radv_pipeline_to_graphics_lib(imported);
               if (!lib->bc250_source_only || count + lib->stage_count > ARRAY_SIZE(source)) {
                  result = VK_ERROR_FEATURE_NOT_PRESENT;
                  goto source_done;
               }
               if (lib->stage_count)
                  memcpy(source + count, lib->stages, lib->stage_count * sizeof(source[0]));
               count += lib->stage_count;
            }
         }
         if (count + pCreateInfo->stageCount > ARRAY_SIZE(source)) {
            result = VK_ERROR_FEATURE_NOT_PRESENT;
            goto source_done;
         }
         if (pCreateInfo->stageCount)
            memcpy(source + count, pCreateInfo->pStages, pCreateInfo->stageCount * sizeof(source[0]));
         count += pCreateInfo->stageCount;
         for (unsigned i = 0; i < count; i++) {
            mesa_shader_stage stage = vk_to_mesa_shader_stage(source[i].stage);
            if (!gfx_state.stages[stage].spirv.size || gfx_state.stages[stage].layout.mapping) {
               result = VK_ERROR_FEATURE_NOT_PRESENT;
               goto source_done;
            }
            pipeline->stage_keys[stage] = gfx_state.stages[stage].key;
         }
         pipeline->stages = radv_copy_shader_stage_create_info(device, count, source, pipeline->mem_ctx);
         if (!pipeline->stages) {
            result = VK_ERROR_OUT_OF_HOST_MEMORY;
            goto source_done;
         }
         pipeline->stage_count = count;
         pipeline->bc250_source_only = true;
         result = VK_SUCCESS;
      } else {
         result = radv_graphics_pipeline_compile(device, cache, pCreateInfo, &gfx_state, &pipeline->base);
      }

source_done:
      radv_graphics_pipeline_state_finish(device, &gfx_state);
   }

   if (result != VK_SUCCESS)
      return result;

   pipeline->base.base.pipeline_hash = *(uint64_t *)pipeline->base.base.blake3;

   return result;
}

static VkResult
radv_graphics_lib_pipeline_create(VkDevice _device, VkPipelineCache _cache,
                                  const VkGraphicsPipelineCreateInfo *pCreateInfo,
                                  const VkAllocationCallbacks *pAllocator, VkPipeline *pPipeline)
{
   VK_FROM_HANDLE(vk_pipeline_cache, cache, _cache);
   VK_FROM_HANDLE(radv_device, device, _device);
   struct radv_graphics_lib_pipeline *pipeline;
   VkResult result;

   pipeline = vk_zalloc2(&device->vk.alloc, pAllocator, sizeof(*pipeline), 8, VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   if (pipeline == NULL)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   radv_pipeline_init(device, &pipeline->base.base, RADV_PIPELINE_GRAPHICS_LIB);
   pipeline->base.base.create_flags = vk_graphics_pipeline_create_flags(pCreateInfo);

   pipeline->mem_ctx = ralloc_context(NULL);

   result = radv_graphics_lib_pipeline_init(device, cache, pCreateInfo, pipeline);
   if (result != VK_SUCCESS) {
      radv_pipeline_destroy(device, &pipeline->base.base, pAllocator);
      return result;
   }

   radv_bc250_report_mesh_route(device, pipeline->base.base.shaders[MESA_SHADER_MESH],
      "library", 0, false, false, pipeline->base.bc250_plan.flags & RADV_BC250_PLAN_EMPTY);

   radv_pipeline_report_pso_history(device, &pipeline->base.base);

   *pPipeline = radv_pipeline_to_handle(&pipeline->base.base);

   return VK_SUCCESS;
}

void
radv_destroy_graphics_lib_pipeline(struct radv_device *device, struct radv_graphics_lib_pipeline *pipeline)
{
   struct radv_retained_shaders *retained_shaders = &pipeline->retained_shaders;

   radv_pipeline_layout_finish(device, &pipeline->layout);

   vk_free(&device->vk.alloc, pipeline->state_data);

   for (unsigned i = 0; i < MESA_VULKAN_SHADER_STAGES; ++i) {
      free(retained_shaders->stages[i].serialized_nir);
   }

   ralloc_free(pipeline->mem_ctx);

   radv_destroy_graphics_pipeline(device, &pipeline->base);
}

/* Keep this wrapper small: even the implementation's prologue must run on
 * the compiler stack, including linked stages and lazy shader variants. */
struct radv_CreateGraphicsPipelines_stack_args {
   VkDevice _device;
   VkPipelineCache pipelineCache;
   uint32_t count;
   const VkGraphicsPipelineCreateInfo *pCreateInfos;
   const VkAllocationCallbacks *pAllocator;
   VkPipeline *pPipelines;
   VkResult result;
};

static ATTRIBUTE_NOINLINE VkResult
radv_CreateGraphicsPipelines_on_stack(VkDevice _device, VkPipelineCache pipelineCache, uint32_t count, const VkGraphicsPipelineCreateInfo *pCreateInfos, const VkAllocationCallbacks *pAllocator, VkPipeline *pPipelines);

static void
radv_CreateGraphicsPipelines_stack_call(void *data)
{
   struct radv_CreateGraphicsPipelines_stack_args *args = data;
   args->result = radv_CreateGraphicsPipelines_on_stack(args->_device, args->pipelineCache, args->count, args->pCreateInfos, args->pAllocator, args->pPipelines);
}

VKAPI_ATTR VkResult VKAPI_CALL
radv_CreateGraphicsPipelines(VkDevice _device, VkPipelineCache pipelineCache, uint32_t count, const VkGraphicsPipelineCreateInfo *pCreateInfos, const VkAllocationCallbacks *pAllocator, VkPipeline *pPipelines)
{
   struct radv_CreateGraphicsPipelines_stack_args args = {
      ._device = _device,
      .pipelineCache = pipelineCache,
      .count = count,
      .pCreateInfos = pCreateInfos,
      .pAllocator = pAllocator,
      .pPipelines = pPipelines,
   };
   if (!util_call_on_compile_stack("radv_CreateGraphicsPipelines", radv_CreateGraphicsPipelines_stack_call, &args)) {
      for (uint32_t i = 0; i < count; ++i)
         pPipelines[i] = VK_NULL_HANDLE;
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   }
   return args.result;
}

static ATTRIBUTE_NOINLINE VkResult
radv_CreateGraphicsPipelines_on_stack(VkDevice _device, VkPipelineCache pipelineCache, uint32_t count, const VkGraphicsPipelineCreateInfo *pCreateInfos, const VkAllocationCallbacks *pAllocator, VkPipeline *pPipelines)
{
   VkResult result = VK_SUCCESS;
   unsigned i = 0;

   VK_FROM_HANDLE(radv_device, device, _device);
   for (; i < count; i++) {
      /* The experimental producer is a separate compute pipeline and is not
       * serialized by the graphics pipeline binary format.
       */
      const VkPipelineBinaryInfoKHR *bc250_binaries =
         vk_find_struct_const(pCreateInfos[i].pNext, PIPELINE_BINARY_INFO_KHR);
      if (radv_device_physical(device)->bc250_hybrid_task && !device->bc250_env.pipeline_plan &&
          bc250_binaries && bc250_binaries->binaryCount) {
         pPipelines[i] = VK_NULL_HANDLE;
         result = VK_ERROR_FEATURE_NOT_PRESENT;
         if (vk_graphics_pipeline_create_flags(&pCreateInfos[i]) & VK_PIPELINE_CREATE_2_EARLY_RETURN_ON_FAILURE_BIT)
            goto done_pipelines;
         goto next_pipeline;
      }

      if (radv_device_physical(device)->bc250_native_mesh &&
          !radv_device_physical(device)->bc250_hybrid_task &&
          !radv_device_physical(device)->bc250_native_task) {
         for (uint32_t j = 0; j < pCreateInfos[i].stageCount; j++) {
            if (pCreateInfos[i].pStages[j].stage == VK_SHADER_STAGE_TASK_BIT_EXT) {
               pPipelines[i] = VK_NULL_HANDLE;
               result = VK_ERROR_FEATURE_NOT_PRESENT;
               if (vk_graphics_pipeline_create_flags(&pCreateInfos[i]) & VK_PIPELINE_CREATE_2_EARLY_RETURN_ON_FAILURE_BIT)
                  goto done_pipelines;
               goto next_pipeline;
            }
         }
      }
      const VkPipelineCreateFlagBits2 create_flags = vk_graphics_pipeline_create_flags(&pCreateInfos[i]);
      VkResult r;
      if (create_flags & VK_PIPELINE_CREATE_2_LIBRARY_BIT_KHR) {
         r = radv_graphics_lib_pipeline_create(_device, pipelineCache, &pCreateInfos[i], pAllocator, &pPipelines[i]);
      } else {
         r = radv_graphics_pipeline_create(_device, pipelineCache, &pCreateInfos[i], pAllocator, &pPipelines[i]);
      }
      if (r != VK_SUCCESS) {
         result = r;
         pPipelines[i] = VK_NULL_HANDLE;

         if (create_flags & VK_PIPELINE_CREATE_2_EARLY_RETURN_ON_FAILURE_BIT)
            break;
      }

   next_pipeline:;
   }

done_pipelines:
   for (; i < count; ++i)
      pPipelines[i] = VK_NULL_HANDLE;

   return result;
}
