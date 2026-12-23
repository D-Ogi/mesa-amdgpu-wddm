/* Copyright (c) 2026 D-Ogi */
/* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 */
/* Unit test for D3D11/D3D12 sample-frequency fragment shader semantics (BD-472):
 *
 * 1. ac_nir_lower_ps_early:
 *    - With sample_shading=true and preserve_pixel_centroid_interp=false (standard Vulkan),
 *      pixel and centroid barycentrics collapse to sample barycentrics.
 *    - With sample_shading=true and preserve_pixel_centroid_interp=true (D3D11/D3D12),
 *      pixel and centroid barycentrics stay intact for both SMOOTH and NOPERSPECTIVE,
 *      while at_sample(SampleId) still simplifies when custom sample locations are disabled,
 *      and msaa_disabled still collapses centroid/sample to pixel.
 * 2. ac_nir_lower_sample_mask_in:
 *    - ac_nir_lower_samplemask_sample_shading_max lowers load_sample_mask_in to (!helper) << sample_id.
 *    - ac_nir_lower_samplemask_unknown_states_no_sample_shading preserves raw load_sample_mask_in
 *      gated by load_use_sample_mask_in_amd.
 * 3. radv_parse_dri_options:
 *    - engineName="vkd3d" enables d3d_sample_shading_semantics across GFX10..GFX12.
 *    - Non-vkd3d Vulkan engines leave d3d_sample_shading_semantics false.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ac_nir.h"
#include "nir_builder.h"
#include "radv_drirc.h"

static unsigned checks, failures;

#define CHECK(condition)                                                                                           \
   do {                                                                                                            \
      checks++;                                                                                                    \
      if (!(condition)) {                                                                                          \
         failures++;                                                                                               \
         fprintf(stderr, "FAIL line %u: %s\n", __LINE__, #condition);                                              \
      }                                                                                                            \
   } while (0)

struct baryc_counts {
   unsigned persp_pixel;
   unsigned persp_centroid;
   unsigned persp_sample;
   unsigned linear_pixel;
   unsigned linear_centroid;
   unsigned linear_sample;
   unsigned sample_mask_in;
   unsigned use_sample_mask_in_amd;
   unsigned sample_id;
};

static void
count_intrinsics(nir_shader *nir, struct baryc_counts *c)
{
   memset(c, 0, sizeof(*c));
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_foreach_block (block, impl) {
      nir_foreach_instr (instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         switch (intr->intrinsic) {
         case nir_intrinsic_load_barycentric_pixel:
            if (nir_intrinsic_interp_mode(intr) == INTERP_MODE_NOPERSPECTIVE)
               c->linear_pixel++;
            else
               c->persp_pixel++;
            break;
         case nir_intrinsic_load_barycentric_centroid:
            if (nir_intrinsic_interp_mode(intr) == INTERP_MODE_NOPERSPECTIVE)
               c->linear_centroid++;
            else
               c->persp_centroid++;
            break;
         case nir_intrinsic_load_barycentric_sample:
            if (nir_intrinsic_interp_mode(intr) == INTERP_MODE_NOPERSPECTIVE)
               c->linear_sample++;
            else
               c->persp_sample++;
            break;
         case nir_intrinsic_load_sample_mask_in:
            c->sample_mask_in++;
            break;
         case nir_intrinsic_load_use_sample_mask_in_amd:
            c->use_sample_mask_in_amd++;
            break;
         case nir_intrinsic_load_sample_id:
            c->sample_id++;
            break;
         default:
            break;
         }
      }
   }
}

static nir_shader *
build_baryc_test_fs(bool include_at_sample_self)
{
   static const nir_shader_compiler_options nir_opts = {0};
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, &nir_opts, "d3d_sample_shading_fs");
   b.shader->info.fs.uses_sample_shading = true;

   nir_def *p_px = nir_load_barycentric_pixel(&b, 32, .interp_mode = INTERP_MODE_SMOOTH);
   nir_def *p_ct = nir_load_barycentric_centroid(&b, 32, .interp_mode = INTERP_MODE_SMOOTH);
   nir_def *l_px = nir_load_barycentric_pixel(&b, 32, .interp_mode = INTERP_MODE_NOPERSPECTIVE);
   nir_def *l_ct = nir_load_barycentric_centroid(&b, 32, .interp_mode = INTERP_MODE_NOPERSPECTIVE);

   nir_def *sum = nir_fadd(&b, nir_fadd(&b, p_px, p_ct), nir_fadd(&b, l_px, l_ct));
   if (include_at_sample_self) {
      nir_def *sid = nir_load_sample_id(&b);
      nir_def *at_s = nir_load_barycentric_at_sample(&b, 32, sid, .interp_mode = INTERP_MODE_SMOOTH);
      sum = nir_fadd(&b, sum, at_s);
   }

   nir_def *rgba = nir_vec4(&b, nir_channel(&b, sum, 0), nir_channel(&b, sum, 1), nir_imm_float(&b, 0.0f),
                            nir_imm_float(&b, 1.0f));
   nir_store_output(&b, rgba, nir_imm_int(&b, 0), .base = 0, .write_mask = 0xf, .src_type = nir_type_float32,
                    .io_semantics = {.location = FRAG_RESULT_DATA0, .num_slots = 1});
   b.shader->info.outputs_written |= BITFIELD64_BIT(FRAG_RESULT_DATA0);
   return b.shader;
}

static void
test_ps_early_barycentrics(void)
{
   struct baryc_counts c;

   /* 1. Default Vulkan semantics: sample_shading collapses pixel & centroid to sample. */
   {
      nir_shader *nir = build_baryc_test_fs(false);
      ac_nir_lower_ps_early_options opts = {
         .msaa_disabled = false,
         .vrs_disabled = true,
         .custom_sample_locations_disabled = true,
         .sample_shading = true,
         .preserve_pixel_centroid_interp = false,
         .alpha_func = COMPARE_FUNC_ALWAYS,
         .color_mask = 0xffffffff,
      };
      CHECK(ac_nir_lower_ps_early(nir, &opts));
      nir_validate_shader(nir, "vk_sample_shading");
      count_intrinsics(nir, &c);
      CHECK(c.persp_pixel == 0);
      CHECK(c.persp_centroid == 0);
      CHECK(c.linear_pixel == 0);
      CHECK(c.linear_centroid == 0);
      CHECK(c.persp_sample == 1);
      CHECK(c.linear_sample == 1);
      ralloc_free(nir);
   }

   /* 2. D3D11/D3D12 semantics: preserve pixel & centroid under sample_shading, keep at_sample(SampleId) opt. */
   {
      nir_shader *nir = build_baryc_test_fs(true);
      ac_nir_lower_ps_early_options opts = {
         .msaa_disabled = false,
         .vrs_disabled = true,
         .custom_sample_locations_disabled = true,
         .sample_shading = true,
         .preserve_pixel_centroid_interp = true,
         .alpha_func = COMPARE_FUNC_ALWAYS,
         .color_mask = 0xffffffff,
      };
      CHECK(ac_nir_lower_ps_early(nir, &opts));
      nir_validate_shader(nir, "d3d_sample_shading");
      count_intrinsics(nir, &c);
      CHECK(c.persp_pixel == 1);
      CHECK(c.persp_centroid == 1);
      CHECK(c.linear_pixel == 1);
      CHECK(c.linear_centroid == 1);
      CHECK(c.persp_sample == 1);
      CHECK(c.linear_sample == 0);
      ralloc_free(nir);
   }

   /* 3. Single-sample MSAA disabled still collapses centroid & sample to pixel. */
   {
      nir_shader *nir = build_baryc_test_fs(true);
      ac_nir_lower_ps_early_options opts = {
         .msaa_disabled = true,
         .vrs_disabled = true,
         .custom_sample_locations_disabled = true,
         .sample_shading = true,
         .preserve_pixel_centroid_interp = true,
         .alpha_func = COMPARE_FUNC_ALWAYS,
         .color_mask = 0xffffffff,
      };
      CHECK(ac_nir_lower_ps_early(nir, &opts));
      nir_validate_shader(nir, "d3d_sample_shading_1x");
      count_intrinsics(nir, &c);
      CHECK(c.persp_centroid == 0);
      CHECK(c.linear_centroid == 0);
      CHECK(c.persp_sample == 0);
      CHECK(c.linear_sample == 0);
      CHECK(c.persp_pixel >= 1);
      CHECK(c.linear_pixel >= 1);
      ralloc_free(nir);
   }
}

static void
test_sample_mask_in_lowering(void)
{
   static const nir_shader_compiler_options nir_opts = {0};
   struct baryc_counts c;

   /* Vulkan max sample shading replaces load_sample_mask_in with (!helper) << sample_id. */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, &nir_opts, "smask_vk");
      nir_def *mask = nir_load_sample_mask_in(&b);
      nir_store_output(&b, mask, nir_imm_int(&b, 0), .base = 0, .write_mask = 1, .src_type = nir_type_uint32,
                       .io_semantics = {.location = FRAG_RESULT_DATA0, .num_slots = 1});
      ac_nir_lower_sample_mask_in_options opts = {.behavior = ac_nir_lower_samplemask_sample_shading_max};
      CHECK(ac_nir_lower_sample_mask_in(b.shader, &opts));
      nir_validate_shader(b.shader, "smask_vk");
      count_intrinsics(b.shader, &c);
      CHECK(c.sample_mask_in == 0);
      CHECK(c.sample_id == 1);
      ralloc_free(b.shader);
   }

   /* D3D11/D3D12 full-pixel coverage uses unknown_states_no_sample_shading (raw SAMPLE_COVERAGE for MSAA). */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, &nir_opts, "smask_d3d");
      nir_def *mask = nir_load_sample_mask_in(&b);
      nir_store_output(&b, mask, nir_imm_int(&b, 0), .base = 0, .write_mask = 1, .src_type = nir_type_uint32,
                       .io_semantics = {.location = FRAG_RESULT_DATA0, .num_slots = 1});
      ac_nir_lower_sample_mask_in_options opts = {.behavior = ac_nir_lower_samplemask_unknown_states_no_sample_shading};
      CHECK(ac_nir_lower_sample_mask_in(b.shader, &opts));
      nir_validate_shader(b.shader, "smask_d3d");
      count_intrinsics(b.shader, &c);
      CHECK(c.sample_mask_in == 1);
      CHECK(c.use_sample_mask_in_amd == 1);
      CHECK(c.sample_id == 0);
      ralloc_free(b.shader);
   }
}

static void
test_drirc_gating(void)
{
   static const uint32_t gfx_versions[] = {100, 103, 110, 115, 120};
   const struct radv_drirc_defaults defaults = {0};

   for (unsigned i = 0; i < ARRAY_SIZE(gfx_versions); i++) {
      struct radv_drirc drirc_vkd3d = {0};
      radv_parse_dri_options(&drirc_vkd3d,
                             &(driConfigFileParseParams){
                                .driverName = "radv",
                                .deviceVersion = gfx_versions[i],
                                .engineName = "vkd3d",
                             },
                             &defaults);
      CHECK(drirc_vkd3d.debug.d3d_sample_shading_semantics);

      struct radv_drirc drirc_vk = {0};
      radv_parse_dri_options(&drirc_vk,
                             &(driConfigFileParseParams){
                                .driverName = "radv",
                                .deviceVersion = gfx_versions[i],
                                .engineName = "dEQP",
                             },
                             &defaults);
      CHECK(!drirc_vk.debug.d3d_sample_shading_semantics);
   }
}

int
main(void)
{
   glsl_type_singleton_init_or_ref();
   test_ps_early_barycentrics();
   test_sample_mask_in_lowering();
   test_drirc_gating();
   glsl_type_singleton_decref();

   printf("radv_d3d_sample_shading_test: %u checks, %u failures\n", checks, failures);
   return failures ? 1 : 0;
}
