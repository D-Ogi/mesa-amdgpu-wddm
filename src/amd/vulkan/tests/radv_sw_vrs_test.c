/*
 * Copyright © 2026 D-Ogi
 *
 * SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
 *
 * Host unit tests for BC-250 / GFX10.1 Software VRS Tier 1 (Layers A1-A4):
 * 1. bc250QueryVrsProvenance across GFX10/10.3/11/11.5/12, bc250_sw_vrs, bc250_vrs_noop.
 * 2. radv_force_disable_vrs exclusions for bc250_sw_vrs vs native HW VRS.
 * 3. radv_nir_lower_sw_vrs IR lowering + nir_validate_shader:
 *    - leader election (constant quad_broadcast only), 2-step DPP butterfly
 *    - coarse SV_Position.xyzw and perspective/noperspective barycentrics
 *    - explicit ddx/ddy, implicit-LOD tex->txd, txb->txd, hoisted lod
 *    - terminate->demote & discard propagation (and Early-Z preservation without discard)
 *    - fallback mode for impure/divergent-CF derivatives (guarded UAV atomics + scaled ddx)
 * 4. radv_nir_shader_info_pass + radv_declare_shader_args + radv_nir_lower_abi
 *    for WDDM shader_query_buf (offset 56) vs Linux GDS fallback.
 * 5. Query pool flag/offset/stride composition across all 8 combinations of
 *    (GS_PRIM, BC250_HW_WG, BC250_PS_VRS).
 * 6. Exhaustive mathematical verification of leader election, 2-step DPP butterfly,
 *    coarse SV_Position, perspective barycentrics, and PSInvocations delta across
 *    all 4 rates (1x1, 2x1, 1x2, 2x2) and all 16 quad coverage masks.
 */

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "nir/radv_nir.h"
#include "nir_builder.h"
#include "radv_bc250_vrs.h"
#include "radv_bc250_vrs_route.h"
#include "radv_bc250_vrs_state.h"
#include "radv_cmd_buffer.h"
#include "radv_constants.h"
#include "radv_device.h"
#include "radv_entrypoints.h"
#include "radv_image.h"
#include "radv_image_view.h"
#include "radv_instance.h"
#include "radv_physical_device.h"
#include "radv_pipeline_cache.h"
#include "radv_pipeline_graphics.h"
#include "radv_pipeline_layout.h"
#include "radv_query.h"
#include "radv_shader.h"
#include "radv_shader_args.h"
#include "radv_shader_graphics.h"
#include "radv_shader_info.h"
#include "vk_command_pool.h"
#include "vk_common_entrypoints.h"
#include "vk_pipeline_cache.h"
#include "vk_shader_module.h"
#include "winsys/common/radv_winsys_cs.h"
#include "ac_gpu_info.h"
#include "ac_nir.h"
#include "sid.h"

extern VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL vk_icdGetInstanceProcAddr(VkInstance instance, const char *pName);

static int failures = 0;
static int checks = 0;

#define CHECK(cond)                                                                                                    \
   do {                                                                                                                \
      checks++;                                                                                                        \
      if (!(cond)) {                                                                                                   \
         fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                                               \
         failures++;                                                                                                   \
      }                                                                                                                \
   } while (0)

static const nir_shader_compiler_options test_nir_options = {
   .lower_to_scalar = true,
   .has_fsub = true,
   .has_isub = true,
};

static unsigned
count_intrinsic(nir_shader *nir, nir_intrinsic_op op)
{
   unsigned n = 0;
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_foreach_block (block, impl) {
      nir_foreach_instr (instr, block) {
         if (instr->type == nir_instr_type_intrinsic && nir_instr_as_intrinsic(instr)->intrinsic == op)
            n++;
      }
   }
   return n;
}

static unsigned
count_tex_op(nir_shader *nir, nir_texop op)
{
   unsigned n = 0;
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_foreach_block (block, impl) {
      nir_foreach_instr (instr, block) {
         if (instr->type == nir_instr_type_tex && nir_instr_as_tex(instr)->op == op)
            n++;
      }
   }
   return n;
}

static bool
all_quad_broadcasts_const(nir_shader *nir)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_foreach_block (block, impl) {
      nir_foreach_instr (instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_quad_broadcast) {
            if (!nir_src_is_const(intr->src[1]) || nir_src_as_uint(intr->src[1]) > 3)
               return false;
         }
      }
   }
   return true;
}

static void
test_vrs_provenance_query(void)
{
   PFN_bc250_query_vrs_provenance query =
      (PFN_bc250_query_vrs_provenance)vk_icdGetInstanceProcAddr(VK_NULL_HANDLE, BC250_VRS_PROVENANCE_QUERY_NAME);
   CHECK(query != NULL);
   if (!query)
      return;

   CHECK(query(VK_NULL_HANDLE) == BC250_VRS_MODE_NONE);

   struct radv_physical_device pdev;
   memset(&pdev, 0, sizeof(pdev));

   /* GFX10 BC-250 with SW VRS Tier 1 */
   pdev.info.gfx_level = GFX10;
   pdev.info.family = CHIP_GFX1013;
   pdev.bc250_sw_vrs = true;
   pdev.bc250_sw_vrs_tier2 = false;
   pdev.bc250_vrs_noop = false;
   CHECK(query(radv_physical_device_to_handle(&pdev)) == BC250_VRS_MODE_SOFTWARE_TIER1);

   /* GFX10 BC-250 with SW VRS Tier 2 */
   pdev.bc250_sw_vrs = true;
   pdev.bc250_sw_vrs_tier2 = true;
   pdev.bc250_vrs_noop = false;
   CHECK(BC250_VRS_MODE_SOFTWARE_TIER2 == 4);
   CHECK(query(radv_physical_device_to_handle(&pdev)) == BC250_VRS_MODE_SOFTWARE_TIER2);

   /* GFX10 BC-250 with vrs_noop stub (mutually exclusive with sw_vrs, takes precedence over tier2) */
   pdev.bc250_sw_vrs = false;
   pdev.bc250_sw_vrs_tier2 = true;
   pdev.bc250_vrs_noop = true;
   CHECK(query(radv_physical_device_to_handle(&pdev)) == BC250_VRS_MODE_NOOP_STUB);

   /* GFX10 BC-250 with sw_vrs off and tier2 erroneously set: still NONE */
   pdev.bc250_sw_vrs = false;
   pdev.bc250_sw_vrs_tier2 = true;
   pdev.bc250_vrs_noop = false;
   CHECK(query(radv_physical_device_to_handle(&pdev)) == BC250_VRS_MODE_NONE);

   /* GFX10 BC-250 with all disabled */
   pdev.bc250_sw_vrs = false;
   pdev.bc250_sw_vrs_tier2 = false;
   pdev.bc250_vrs_noop = false;
   CHECK(query(radv_physical_device_to_handle(&pdev)) == BC250_VRS_MODE_NONE);

   /* Non-BC250 GFX10 (Navi10) */
   pdev.info.family = CHIP_NAVI10;
   CHECK(query(radv_physical_device_to_handle(&pdev)) == BC250_VRS_MODE_NONE);

   /* Native HW VRS generations: GFX10.3, GFX11, GFX11.5, GFX12 (unaffected even if tier2 set) */
   const enum amd_gfx_level native_gens[] = {GFX10_3, GFX11, GFX11_5, GFX12};
   for (unsigned i = 0; i < ARRAY_SIZE(native_gens); i++) {
      memset(&pdev, 0, sizeof(pdev));
      pdev.info.gfx_level = native_gens[i];
      pdev.bc250_sw_vrs_tier2 = true;
      CHECK(query(radv_physical_device_to_handle(&pdev)) == BC250_VRS_MODE_NATIVE_HW);
   }
}

static void
test_force_disable_vrs_exclusions(void)
{
   struct ac_compiler_info ac = {.gfx_level = GFX10};
   struct radv_compiler_info ci = {.ac = &ac};
   ci.hw.bc250_sw_vrs = 1;

   struct radv_graphics_state_key gfx_state = {0};
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, &test_nir_options, "vrs_excl");

   /* Base color-only shader: SW VRS allowed. */
   CHECK(!radv_force_disable_vrs(&ci, b.shader, &gfx_state));

   /* writes_z */
   b.shader->info.outputs_written = BITFIELD64_BIT(FRAG_RESULT_DEPTH);
   CHECK(radv_force_disable_vrs(&ci, b.shader, &gfx_state));
   b.shader->info.outputs_written = 0;

   /* writes_stencil */
   b.shader->info.outputs_written = BITFIELD64_BIT(FRAG_RESULT_STENCIL);
   CHECK(radv_force_disable_vrs(&ci, b.shader, &gfx_state));
   b.shader->info.outputs_written = 0;

   /* sample_mask_in / sample_mask_out: blocked on Tier 1, admitted on Tier 2 */
   struct radv_compiler_info ci_t2 = ci;
   ci_t2.bc250x.sw_vrs_tier2 = 1;

   b.shader->info.fs.sample_mask_in_declared = true;
   CHECK(radv_force_disable_vrs(&ci, b.shader, &gfx_state));
   CHECK(!radv_force_disable_vrs(&ci_t2, b.shader, &gfx_state));
   b.shader->info.fs.sample_mask_in_declared = false;

   b.shader->info.fs.sample_mask_out_declared = true;
   CHECK(radv_force_disable_vrs(&ci, b.shader, &gfx_state));
   CHECK(!radv_force_disable_vrs(&ci_t2, b.shader, &gfx_state));
   b.shader->info.fs.sample_mask_out_declared = false;

   /* Sample mask outputs / system values even without *_declared flags (parity with gather_shader_info_fs). */
   b.shader->info.outputs_written = BITFIELD64_BIT(FRAG_RESULT_SAMPLE_MASK);
   CHECK(radv_force_disable_vrs(&ci, b.shader, &gfx_state));
   CHECK(!radv_force_disable_vrs(&ci_t2, b.shader, &gfx_state));
   b.shader->info.outputs_written = 0;

   BITSET_SET(b.shader->info.system_values_read, SYSTEM_VALUE_SAMPLE_MASK_IN);
   CHECK(radv_force_disable_vrs(&ci, b.shader, &gfx_state));
   CHECK(!radv_force_disable_vrs(&ci_t2, b.shader, &gfx_state));
   BITSET_CLEAR(b.shader->info.system_values_read, SYSTEM_VALUE_SAMPLE_MASK_IN);

   /* ROV / fragment shader interlock */
   b.shader->info.fs.pixel_interlock_ordered = true;
   CHECK(radv_force_disable_vrs(&ci, b.shader, &gfx_state));
   b.shader->info.fs.pixel_interlock_ordered = false;

   b.shader->info.fs.sample_interlock_unordered = true;
   CHECK(radv_force_disable_vrs(&ci, b.shader, &gfx_state));
   b.shader->info.fs.sample_interlock_unordered = false;

   /* fbfetch output */
   b.shader->info.fs.uses_fbfetch_output = true;
   CHECK(radv_force_disable_vrs(&ci, b.shader, &gfx_state));
   b.shader->info.fs.uses_fbfetch_output = false;

   /* sample shading */
   b.shader->info.fs.uses_sample_shading = true;
   CHECK(radv_force_disable_vrs(&ci, b.shader, &gfx_state));
   b.shader->info.fs.uses_sample_shading = false;

   gfx_state.ms.sample_shading_enable = true;
   CHECK(radv_force_disable_vrs(&ci, b.shader, &gfx_state));
   gfx_state.ms.sample_shading_enable = false;

   /* no16_logical16 and TIR */
   gfx_state.no16_logical16 = true;
   CHECK(radv_force_disable_vrs(&ci, b.shader, &gfx_state));
   gfx_state.no16_logical16 = false;

   gfx_state.tir_forced_samples = 4;
   CHECK(radv_force_disable_vrs(&ci, b.shader, &gfx_state));
   gfx_state.tir_forced_samples = 0;

   /* Fine-quad and indexed lane-read/write exclusions on BC-250 SW-VRS (untouched on GFX10.3+
    * native HW VRS). require_full_quads, quad_derivatives, shuffle, read_invocation, and
    * write_invocation_amd clamp to 1x1; maximally_reconverges and wave-wide ops are admitted. */
   struct ac_compiler_info ac103 = {.gfx_level = GFX10_3};
   struct radv_compiler_info ci103 = {.ac = &ac103};

   b.shader->info.fs.require_full_quads = true;
   CHECK(radv_force_disable_vrs(&ci, b.shader, &gfx_state));
   CHECK(!radv_force_disable_vrs(&ci103, b.shader, &gfx_state));
   b.shader->info.fs.require_full_quads = false;

   b.shader->info.fs.quad_derivatives = true;
   CHECK(radv_force_disable_vrs(&ci, b.shader, &gfx_state));
   CHECK(!radv_force_disable_vrs(&ci103, b.shader, &gfx_state));
   b.shader->info.fs.quad_derivatives = false;

   b.shader->info.maximally_reconverges = true;
   CHECK(radv_force_disable_vrs(&ci, b.shader, &gfx_state));
   CHECK(!radv_force_disable_vrs(&ci_t2, b.shader, &gfx_state));
   CHECK(!radv_force_disable_vrs(&ci103, b.shader, &gfx_state));
   b.shader->info.maximally_reconverges = false;

   BITSET_SET(b.shader->info.system_values_read, SYSTEM_VALUE_HELPER_INVOCATION);
   CHECK(radv_force_disable_vrs(&ci, b.shader, &gfx_state));
   CHECK(!radv_force_disable_vrs(&ci_t2, b.shader, &gfx_state));
   CHECK(!radv_force_disable_vrs(&ci103, b.shader, &gfx_state));
   BITSET_CLEAR(b.shader->info.system_values_read, SYSTEM_VALUE_HELPER_INVOCATION);

   /* Fine-quad topology, shuffle, read_invocation, write_invocation_amd, and sub-quad clustered
    * reduce intrinsics must disable BC-250 SW-VRS, while wave-wide elect/ballot/reduce/
    * read_first_invocation and ddx/ddy must NOT; helper queries stay clamped on Tier 1. */
   {
      nir_builder bh = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, &test_nir_options, "sw_vrs_helper_intr");
      nir_def *h = nir_is_helper_invocation(&bh, 1);
      nir_store_output(&bh, nir_b2f32(&bh, h), nir_imm_int(&bh, 0),
                       .base = 0, .write_mask = 0x1, .src_type = nir_type_float32,
                       .io_semantics.location = FRAG_RESULT_DATA0);
      nir_shader_gather_info(bh.shader, nir_shader_get_entrypoint(bh.shader));
      CHECK(radv_force_disable_vrs(&ci, bh.shader, &gfx_state));
      CHECK(!radv_force_disable_vrs(&ci_t2, bh.shader, &gfx_state));
      CHECK(!radv_force_disable_vrs(&ci103, bh.shader, &gfx_state));
      ralloc_free(bh.shader);

      nir_builder bq = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, &test_nir_options, "sw_vrs_quad_intr");
      nir_def *fc = nir_load_frag_coord_z(&bq);
      nir_def *sw = nir_quad_swap_horizontal(&bq, fc);
      nir_store_output(&bq, sw, nir_imm_int(&bq, 0),
                       .base = 0, .write_mask = 0x1, .src_type = nir_type_float32,
                       .io_semantics.location = FRAG_RESULT_DATA0);
      nir_shader_gather_info(bq.shader, nir_shader_get_entrypoint(bq.shader));
      CHECK(radv_force_disable_vrs(&ci, bq.shader, &gfx_state));
      CHECK(!radv_force_disable_vrs(&ci103, bq.shader, &gfx_state));
      ralloc_free(bq.shader);

      nir_builder bv = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, &test_nir_options, "sw_vrs_qvote_intr");
      nir_def *qany = nir_quad_vote_any(&bv, 1, nir_imm_true(&bv));
      nir_store_output(&bv, nir_b2f32(&bv, qany), nir_imm_int(&bv, 0),
                       .base = 0, .write_mask = 0x1, .src_type = nir_type_float32,
                       .io_semantics.location = FRAG_RESULT_DATA0);
      nir_shader_gather_info(bv.shader, nir_shader_get_entrypoint(bv.shader));
      CHECK(radv_force_disable_vrs(&ci, bv.shader, &gfx_state));
      CHECK(!radv_force_disable_vrs(&ci103, bv.shader, &gfx_state));
      ralloc_free(bv.shader);

      nir_builder bm = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, &test_nir_options, "sw_vrs_mswiz_intr");
      nir_def *mval = nir_masked_swizzle_amd(&bm, nir_load_frag_coord_z(&bm), .swizzle_mask = 0x041f);
      nir_store_output(&bm, mval, nir_imm_int(&bm, 0),
                       .base = 0, .write_mask = 0x1, .src_type = nir_type_float32,
                       .io_semantics.location = FRAG_RESULT_DATA0);
      nir_shader_gather_info(bm.shader, nir_shader_get_entrypoint(bm.shader));
      CHECK(radv_force_disable_vrs(&ci, bm.shader, &gfx_state));
      CHECK(!radv_force_disable_vrs(&ci103, bm.shader, &gfx_state));
      ralloc_free(bm.shader);

      nir_builder bs = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, &test_nir_options, "sw_vrs_shuf_intr");
      nir_def *sval = nir_shuffle(&bs, nir_load_frag_coord_z(&bs), nir_imm_int(&bs, 1));
      nir_store_output(&bs, sval, nir_imm_int(&bs, 0),
                       .base = 0, .write_mask = 0x1, .src_type = nir_type_float32,
                       .io_semantics.location = FRAG_RESULT_DATA0);
      nir_shader_gather_info(bs.shader, nir_shader_get_entrypoint(bs.shader));
      CHECK(radv_force_disable_vrs(&ci, bs.shader, &gfx_state));
      CHECK(!radv_force_disable_vrs(&ci103, bs.shader, &gfx_state));
      ralloc_free(bs.shader);

      nir_builder bsx = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, &test_nir_options, "sw_vrs_shufx_intr");
      nir_def *sxval = nir_shuffle_xor(&bsx, nir_load_frag_coord_z(&bsx), nir_imm_int(&bsx, 1));
      nir_store_output(&bsx, sxval, nir_imm_int(&bsx, 0),
                       .base = 0, .write_mask = 0x1, .src_type = nir_type_float32,
                       .io_semantics.location = FRAG_RESULT_DATA0);
      nir_shader_gather_info(bsx.shader, nir_shader_get_entrypoint(bsx.shader));
      CHECK(radv_force_disable_vrs(&ci, bsx.shader, &gfx_state));
      CHECK(!radv_force_disable_vrs(&ci103, bsx.shader, &gfx_state));
      ralloc_free(bsx.shader);

      nir_builder br = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, &test_nir_options, "sw_vrs_readinv_intr");
      nir_def *rval = nir_read_invocation(&br, nir_load_frag_coord_z(&br), nir_imm_int(&br, 2));
      nir_store_output(&br, rval, nir_imm_int(&br, 0),
                       .base = 0, .write_mask = 0x1, .src_type = nir_type_float32,
                       .io_semantics.location = FRAG_RESULT_DATA0);
      nir_shader_gather_info(br.shader, nir_shader_get_entrypoint(br.shader));
      CHECK(radv_force_disable_vrs(&ci, br.shader, &gfx_state));
      CHECK(!radv_force_disable_vrs(&ci103, br.shader, &gfx_state));
      ralloc_free(br.shader);

      nir_builder bwi = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, &test_nir_options, "sw_vrs_writeinv_intr");
      nir_def *wval = nir_write_invocation_amd(&bwi, nir_load_frag_coord_z(&bwi), nir_imm_float(&bwi, 1.0f),
                                               nir_imm_int(&bwi, 0));
      nir_store_output(&bwi, wval, nir_imm_int(&bwi, 0),
                       .base = 0, .write_mask = 0x1, .src_type = nir_type_float32,
                       .io_semantics.location = FRAG_RESULT_DATA0);
      nir_shader_gather_info(bwi.shader, nir_shader_get_entrypoint(bwi.shader));
      CHECK(radv_force_disable_vrs(&ci, bwi.shader, &gfx_state));
      CHECK(!radv_force_disable_vrs(&ci103, bwi.shader, &gfx_state));
      ralloc_free(bwi.shader);

      nir_builder bc4 = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, &test_nir_options, "sw_vrs_cred4_intr");
      nir_def *c4 = nir_reduce(&bc4, nir_load_frag_coord_z(&bc4), .reduction_op = nir_op_fadd, .cluster_size = 4);
      nir_store_output(&bc4, c4, nir_imm_int(&bc4, 0),
                       .base = 0, .write_mask = 0x1, .src_type = nir_type_float32,
                       .io_semantics.location = FRAG_RESULT_DATA0);
      nir_shader_gather_info(bc4.shader, nir_shader_get_entrypoint(bc4.shader));
      CHECK(radv_force_disable_vrs(&ci, bc4.shader, &gfx_state));
      CHECK(!radv_force_disable_vrs(&ci103, bc4.shader, &gfx_state));
      ralloc_free(bc4.shader);

      nir_builder bw = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, &test_nir_options, "sw_vrs_wave_ok");
      nir_def *wz = nir_load_frag_coord_z(&bw);
      nir_def *el = nir_b2f32(&bw, nir_elect(&bw, 1));
      nir_def *bal = nir_u2f32(&bw, nir_bit_count(&bw, nir_ballot(&bw, 1, 64, nir_flt_imm(&bw, wz, 0.5f))));
      nir_def *wred = nir_reduce(&bw, wz, .reduction_op = nir_op_fadd, .cluster_size = 0);
      nir_def *rfi = nir_read_first_invocation(&bw, wz);
      nir_store_output(&bw, nir_fadd(&bw, nir_fadd(&bw, el, bal), nir_fadd(&bw, wred, rfi)), nir_imm_int(&bw, 0),
                       .base = 0, .write_mask = 0x1, .src_type = nir_type_float32,
                       .io_semantics.location = FRAG_RESULT_DATA0);
      nir_shader_gather_info(bw.shader, nir_shader_get_entrypoint(bw.shader));
      CHECK(!radv_force_disable_vrs(&ci, bw.shader, &gfx_state));
      ralloc_free(bw.shader);

      nir_builder bd = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, &test_nir_options, "sw_vrs_ddx_ok");
      nir_def *z = nir_load_frag_coord_z(&bd);
      nir_def *dx = nir_ddx_fine(&bd, z);
      nir_def *dy = nir_ddy_fine(&bd, z);
      nir_store_output(&bd, nir_fadd(&bd, dx, dy), nir_imm_int(&bd, 0),
                       .base = 0, .write_mask = 0x1, .src_type = nir_type_float32,
                       .io_semantics.location = FRAG_RESULT_DATA0);
      nir_shader_gather_info(bd.shader, nir_shader_get_entrypoint(bd.shader));
      CHECK(!radv_force_disable_vrs(&ci, bd.shader, &gfx_state));
      ralloc_free(bd.shader);
   }

   /* Native HW VRS (GFX10.3, bc250_sw_vrs = 0) is NOT disabled by writes_z. */
   b.shader->info.outputs_written = BITFIELD64_BIT(FRAG_RESULT_DEPTH);
   CHECK(!radv_force_disable_vrs(&ci103, b.shader, &gfx_state));

   ralloc_free(b.shader);
}

static void
test_nir_basic_pos_bary_and_abi(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, &test_nir_options, "sw_vrs_basic");

   nir_def *fc_xy = nir_load_frag_coord_xy(&b);
   nir_def *fc_z = nir_load_frag_coord_z(&b);
   nir_def *fsr = nir_load_frag_shading_rate(&b);
   nir_def *persp_bary = nir_load_barycentric_pixel(&b, 32, .interp_mode = INTERP_MODE_SMOOTH);
   nir_def *lin_bary = nir_load_barycentric_pixel(&b, 32, .interp_mode = INTERP_MODE_NOPERSPECTIVE);
   nir_def *v_persp = nir_load_interpolated_input(&b, 2, 32, persp_bary, nir_imm_int(&b, 0),
                                                  .base = 0, .io_semantics.location = VARYING_SLOT_VAR0);
   nir_def *v_lin = nir_load_interpolated_input(&b, 1, 32, lin_bary, nir_imm_int(&b, 0),
                                                .base = 1, .io_semantics.location = VARYING_SLOT_VAR1);

   nir_def *r = nir_fadd(&b, nir_channel(&b, fc_xy, 0), nir_channel(&b, v_persp, 0));
   nir_def *g = nir_fadd(&b, nir_channel(&b, fc_xy, 1), nir_channel(&b, v_persp, 1));
   nir_def *bl = nir_fadd(&b, fc_z, v_lin);
   nir_def *a = nir_u2f32(&b, fsr);
   nir_store_output(&b, nir_vec4(&b, r, g, bl, a), nir_imm_int(&b, 0),
                    .base = 0, .write_mask = 0xf, .src_type = nir_type_float32,
                    .io_semantics.location = FRAG_RESULT_DATA0);

   CHECK(radv_nir_lower_sw_vrs(b.shader, false, RADV_RATE_NONE, false));
   CHECK(b.shader->info.fs.require_full_quads);
   nir_validate_shader(b.shader, "after radv_nir_lower_sw_vrs basic");
   nir_lower_vars_to_ssa(b.shader);
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "after vars_to_ssa basic");
   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));
   CHECK(b.shader->info.fs.require_full_quads);

   CHECK(count_intrinsic(b.shader, nir_intrinsic_load_bc250_sw_vrs_rate_amd) == 1);
   CHECK(count_intrinsic(b.shader, nir_intrinsic_load_bc250_ps_query_buf_va_amd) == 1);
   CHECK(count_intrinsic(b.shader, nir_intrinsic_atomic_add_bc250_ps_vrs_skipped_amd) == 1);
   /* BLOCKER regression: skipped atomic must be elected from active skipped lanes via find_lsb(ballot),
    * never ungated WQM nir_elect (which would pick helper lane 0 and drop the atomic). */
   CHECK(count_intrinsic(b.shader, nir_intrinsic_elect) == 0);
   bool atomic_guarded_by_find_lsb = false;
   nir_foreach_block (block, nir_shader_get_entrypoint(b.shader)) {
      nir_foreach_instr (instr, block) {
         if (instr->type == nir_instr_type_intrinsic &&
             nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_atomic_add_bc250_ps_vrs_skipped_amd) {
            if (block->cf_node.parent->type == nir_cf_node_if) {
               nir_if *nif = nir_cf_node_as_if(block->cf_node.parent);
               nir_instr *cond_i = nir_def_instr(nif->condition.ssa);
               if (cond_i->type == nir_instr_type_alu && nir_instr_as_alu(cond_i)->op == nir_op_ieq) {
                  nir_alu_instr *eq = nir_instr_as_alu(cond_i);
                  nir_instr *s0 = nir_def_instr(eq->src[0].src.ssa);
                  nir_instr *s1 = nir_def_instr(eq->src[1].src.ssa);
                  bool has_lane = (s0->type == nir_instr_type_intrinsic &&
                                   nir_instr_as_intrinsic(s0)->intrinsic == nir_intrinsic_load_subgroup_invocation) ||
                                  (s1->type == nir_instr_type_intrinsic &&
                                   nir_instr_as_intrinsic(s1)->intrinsic == nir_intrinsic_load_subgroup_invocation);
                  bool has_lsb = (s0->type == nir_instr_type_alu && nir_instr_as_alu(s0)->op == nir_op_find_lsb) ||
                                 (s1->type == nir_instr_type_alu && nir_instr_as_alu(s1)->op == nir_op_find_lsb);
                  atomic_guarded_by_find_lsb = has_lane && has_lsb;
               }
            }
         }
      }
   }
   CHECK(atomic_guarded_by_find_lsb);
   /* BD-578: Verify body if(is_leader) is bcsel(is_coarse, iand(active, q==leader), true),
    * where is_coarse = ine(load_bc250_sw_vrs_rate_amd, 0), so rate == 0 (1x1) keeps all
    * lanes including initial helpers active inside the shader body. */
   bool found_is_leader_bcsel = false;
   foreach_list_typed (nir_cf_node, cf, node, &nir_shader_get_entrypoint(b.shader)->body) {
      if (cf->type != nir_cf_node_if)
         continue;
      nir_if *nif = nir_cf_node_as_if(cf);
      nir_instr *ci_instr = nir_def_instr(nif->condition.ssa);
      if (ci_instr->type != nir_instr_type_alu || nir_instr_as_alu(ci_instr)->op != nir_op_bcsel)
         continue;
      nir_alu_instr *sel = nir_instr_as_alu(ci_instr);
      nir_instr *c_instr = nir_def_instr(sel->src[0].src.ssa);
      nir_instr *t_instr = nir_def_instr(sel->src[1].src.ssa);
      bool cond_is_coarse = false;
      if (c_instr->type == nir_instr_type_alu && nir_instr_as_alu(c_instr)->op == nir_op_ine) {
         nir_alu_instr *ne = nir_instr_as_alu(c_instr);
         nir_instr *a = nir_def_instr(ne->src[0].src.ssa);
         nir_instr *b_op = nir_def_instr(ne->src[1].src.ssa);
         bool has_rate = (a->type == nir_instr_type_intrinsic &&
                          nir_instr_as_intrinsic(a)->intrinsic == nir_intrinsic_load_bc250_sw_vrs_rate_amd) ||
                         (b_op->type == nir_instr_type_intrinsic &&
                          nir_instr_as_intrinsic(b_op)->intrinsic == nir_intrinsic_load_bc250_sw_vrs_rate_amd);
         bool has_zero = (nir_src_is_const(ne->src[0].src) && nir_src_as_uint(ne->src[0].src) == 0) ||
                         (nir_src_is_const(ne->src[1].src) && nir_src_as_uint(ne->src[1].src) == 0);
         cond_is_coarse = has_rate && has_zero;
      }
      bool then_is_and = (t_instr->type == nir_instr_type_alu && nir_instr_as_alu(t_instr)->op == nir_op_iand);
      bool else_is_true = (nir_src_is_const(sel->src[2].src) && nir_src_as_bool(sel->src[2].src));
      if (cond_is_coarse && then_is_and && else_is_true) {
         found_is_leader_bcsel = true;
         break;
      }
   }
   CHECK(found_is_leader_bcsel);

   CHECK(count_intrinsic(b.shader, nir_intrinsic_load_frag_coord_xy) == 0);
   CHECK(count_intrinsic(b.shader, nir_intrinsic_load_pixel_coord) == 1);
   CHECK(count_intrinsic(b.shader, nir_intrinsic_load_frag_coord_w_rcp) == 1);
   CHECK(count_intrinsic(b.shader, nir_intrinsic_load_frag_shading_rate) == 0);
   CHECK(count_intrinsic(b.shader, nir_intrinsic_quad_broadcast) == 3);
   CHECK(all_quad_broadcasts_const(b.shader));
   CHECK(count_intrinsic(b.shader, nir_intrinsic_quad_swap_horizontal) >= 4);
   CHECK(count_intrinsic(b.shader, nir_intrinsic_quad_swap_vertical) >= 4);
   /* No discard in source -> Early-Z preserved (zero demote/demote_if). */
   CHECK(count_intrinsic(b.shader, nir_intrinsic_demote) == 0);
   CHECK(count_intrinsic(b.shader, nir_intrinsic_demote_if) == 0);
   CHECK(count_intrinsic(b.shader, nir_intrinsic_store_output) == 1);

   /* Verify shader_info + SGPR args + ABI lowering for WDDM (use_shader_query_buf=true). */
   struct ac_compiler_info ac = {.gfx_level = GFX10};
   struct radv_compiler_info ci = {.ac = &ac};
   ci.hw.bc250_sw_vrs = 1;
   ci.hw.address32_hi = 0x1000u;
   ci.key.use_shader_query_buf = 1;

   struct radv_graphics_state_key gfx_state = {0};
   gfx_state.vrs_may_be_enabled = 1;

   struct radv_shader_stage stage = {0};
   stage.stage = MESA_SHADER_FRAGMENT;
   stage.next_stage = MESA_SHADER_NONE;
   stage.nir = nir_shader_clone(NULL, b.shader);

   radv_nir_shader_info_pass(&ci, stage.nir, &stage.layout, &stage.key, &gfx_state, false, &stage.info);
   CHECK(stage.info.ps.uses_bc250_sw_vrs);
   CHECK(!stage.info.ps.allow_flat_shading);
   CHECK(!stage.info.ps.can_discard);
   CHECK(!stage.info.ps.force_disable_vrs);
   CHECK(!stage.info.ps.writes_memory);

   radv_declare_shader_args(&ci, &gfx_state, &stage, MESA_SHADER_NONE, NULL);
   CHECK(stage.args.user_sgprs_locs.shader_data[AC_UD_PS_STATE].sgpr_idx >= 0);
   CHECK(stage.args.user_sgprs_locs.shader_data[AC_UD_PS_QUERY_BUF_VA].sgpr_idx >= 0);

   radv_nir_lower_abi(stage.nir, GFX10, &stage, &gfx_state, ci.hw.address32_hi, true);
   nir_validate_shader(stage.nir, "after radv_nir_lower_abi WDDM");
   CHECK(count_intrinsic(stage.nir, nir_intrinsic_load_bc250_sw_vrs_rate_amd) == 0);
   CHECK(count_intrinsic(stage.nir, nir_intrinsic_load_bc250_ps_query_buf_va_amd) == 0);
   CHECK(count_intrinsic(stage.nir, nir_intrinsic_atomic_add_bc250_ps_vrs_skipped_amd) == 0);
   CHECK(count_intrinsic(stage.nir, nir_intrinsic_global_atomic_amd) == 1);
   CHECK(count_intrinsic(stage.nir, nir_intrinsic_gds_atomic_add_amd) == 0);

   /* Verify offset == RADV_SHADER_QUERY_PS_VRS_SKIPPED_OFFSET (56). */
   bool found_off56 = false;
   nir_foreach_block (block, nir_shader_get_entrypoint(stage.nir)) {
      nir_foreach_instr (instr, block) {
         if (instr->type == nir_instr_type_intrinsic &&
             nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_global_atomic_amd) {
            nir_intrinsic_instr *atom = nir_instr_as_intrinsic(instr);
            if (nir_src_is_const(atom->src[2]) &&
                nir_src_as_uint(atom->src[2]) == RADV_SHADER_QUERY_PS_VRS_SKIPPED_OFFSET)
               found_off56 = true;
         }
      }
   }
   CHECK(found_off56);
   ralloc_free(stage.nir);

   /* Verify Linux GDS fallback (use_shader_query_buf=false): no AC_UD_PS_QUERY_BUF_VA SGPR, GDS atomic at offset 56. */
   ci.key.use_shader_query_buf = 0;
   memset(&stage, 0, sizeof(stage));
   stage.stage = MESA_SHADER_FRAGMENT;
   stage.next_stage = MESA_SHADER_NONE;
   stage.nir = nir_shader_clone(NULL, b.shader);

   radv_nir_shader_info_pass(&ci, stage.nir, &stage.layout, &stage.key, &gfx_state, false, &stage.info);
   radv_declare_shader_args(&ci, &gfx_state, &stage, MESA_SHADER_NONE, NULL);
   CHECK(stage.args.user_sgprs_locs.shader_data[AC_UD_PS_STATE].sgpr_idx >= 0);
   CHECK(stage.args.user_sgprs_locs.shader_data[AC_UD_PS_QUERY_BUF_VA].sgpr_idx == -1);

   radv_nir_lower_abi(stage.nir, GFX10, &stage, &gfx_state, ci.hw.address32_hi, false);
   nir_validate_shader(stage.nir, "after radv_nir_lower_abi GDS");
   CHECK(count_intrinsic(stage.nir, nir_intrinsic_global_atomic_amd) == 0);
   CHECK(count_intrinsic(stage.nir, nir_intrinsic_gds_atomic_add_amd) == 1);
   ralloc_free(stage.nir);
   ralloc_free(b.shader);
}

static void
test_nir_derivs_and_implicit_tex(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, &test_nir_options, "sw_vrs_tex_deriv");

   nir_def *persp_bary = nir_load_barycentric_pixel(&b, 32, .interp_mode = INTERP_MODE_SMOOTH);
   nir_def *uv = nir_load_interpolated_input(&b, 2, 32, persp_bary, nir_imm_int(&b, 0),
                                             .base = 0, .io_semantics.location = VARYING_SLOT_VAR0);
   nir_def *dx = nir_ddx(&b, uv);
   nir_def *dy = nir_ddy(&b, uv);

   /* Implicit-LOD tex */
   nir_tex_instr *tex = nir_tex_instr_create(b.shader, 1);
   tex->op = nir_texop_tex;
   tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
   tex->dest_type = nir_type_float32;
   tex->coord_components = 2;
   tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, uv);
   nir_def_init(&tex->instr, &tex->def, 4, 32);
   nir_builder_instr_insert(&b, &tex->instr);

   /* Implicit-LOD txb with bias */
   nir_tex_instr *txb = nir_tex_instr_create(b.shader, 2);
   txb->op = nir_texop_txb;
   txb->sampler_dim = GLSL_SAMPLER_DIM_2D;
   txb->dest_type = nir_type_float32;
   txb->coord_components = 2;
   txb->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, uv);
   txb->src[1] = nir_tex_src_for_ssa(nir_tex_src_bias, nir_imm_float(&b, 0.5f));
   nir_def_init(&txb->instr, &txb->def, 4, 32);
   nir_builder_instr_insert(&b, &txb->instr);

   /* Implicit-LOD query (lod) */
   nir_tex_instr *lod = nir_tex_instr_create(b.shader, 1);
   lod->op = nir_texop_lod;
   lod->sampler_dim = GLSL_SAMPLER_DIM_2D;
   lod->dest_type = nir_type_float32;
   lod->coord_components = 2;
   lod->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, uv);
   nir_def_init(&lod->instr, &lod->def, 2, 32);
   nir_builder_instr_insert(&b, &lod->instr);

   nir_def *sum = nir_fadd(&b, &tex->def, &txb->def);
   nir_def *out = nir_vec4(&b, nir_fadd(&b, nir_channel(&b, sum, 0), nir_channel(&b, dx, 0)),
                           nir_fadd(&b, nir_channel(&b, sum, 1), nir_channel(&b, dy, 1)),
                           nir_fadd(&b, nir_channel(&b, sum, 2), nir_channel(&b, &lod->def, 0)),
                           nir_channel(&b, sum, 3));
   nir_store_output(&b, out, nir_imm_int(&b, 0),
                    .base = 0, .write_mask = 0xf, .src_type = nir_type_float32,
                    .io_semantics.location = FRAG_RESULT_DATA0);

   CHECK(radv_nir_lower_sw_vrs(b.shader, false, RADV_RATE_NONE, false));
   CHECK(b.shader->info.fs.require_full_quads);
   nir_validate_shader(b.shader, "after radv_nir_lower_sw_vrs tex_deriv");
   nir_lower_vars_to_ssa(b.shader);
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "after vars_to_ssa tex_deriv");

   /* Explicit ddx/ddy lowered to fine-quad prologue ops. */
   CHECK(count_intrinsic(b.shader, nir_intrinsic_ddx) == 0);
   CHECK(count_intrinsic(b.shader, nir_intrinsic_ddy) == 0);
   /* tex and txb both converted to txd with explicit ddx/ddy, bias stripped. */
   CHECK(count_tex_op(b.shader, nir_texop_tex) == 0);
   CHECK(count_tex_op(b.shader, nir_texop_txb) == 0);
   CHECK(count_tex_op(b.shader, nir_texop_txd) == 2);
   CHECK(count_tex_op(b.shader, nir_texop_lod) == 1);
   CHECK(all_quad_broadcasts_const(b.shader));

   /* Verify lod was hoisted to top-level CF (outside if (is_leader)). */
   bool lod_top_level = false;
   nir_foreach_block (block, nir_shader_get_entrypoint(b.shader)) {
      nir_foreach_instr (instr, block) {
         if (instr->type == nir_instr_type_tex && nir_instr_as_tex(instr)->op == nir_texop_lod) {
            lod_top_level = (block->cf_node.parent->type == nir_cf_node_function);
         }
      }
   }
   CHECK(lod_top_level);

   ralloc_free(b.shader);
}

static void
test_nir_discard_propagation(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, &test_nir_options, "sw_vrs_discard");

   nir_def *fc = nir_load_frag_coord_xy(&b);
   nir_def *cond = nir_flt_imm(&b, nir_channel(&b, fc, 0), 4.0f);
   nir_terminate_if(&b, cond);
   nir_store_output(&b, nir_imm_vec4(&b, 1.0f, 0.5f, 0.25f, 1.0f), nir_imm_int(&b, 0),
                    .base = 0, .write_mask = 0xf, .src_type = nir_type_float32,
                    .io_semantics.location = FRAG_RESULT_DATA0);

   CHECK(radv_nir_lower_sw_vrs(b.shader, false, RADV_RATE_NONE, false));
   CHECK(b.shader->info.fs.require_full_quads);
   nir_validate_shader(b.shader, "after radv_nir_lower_sw_vrs discard");

   /* Verify 32-bit sw_vrs_discarded local var was created before lowering to SSA. */
   bool has_discard_var = false;
   nir_foreach_function_temp_variable (var, nir_shader_get_entrypoint(b.shader)) {
      if (var->name && strcmp(var->name, "sw_vrs_discarded") == 0 && var->type == glsl_uint_type())
         has_discard_var = true;
   }
   CHECK(has_discard_var);

   nir_lower_vars_to_ssa(b.shader);
   nir_validate_shader(b.shader, "after vars_to_ssa discard");

   /* terminate_if rewritten to demote_if + post-body group demote_if via 32-bit DPP broadcast. */
   CHECK(count_intrinsic(b.shader, nir_intrinsic_terminate) == 0);
   CHECK(count_intrinsic(b.shader, nir_intrinsic_terminate_if) == 0);
   CHECK(count_intrinsic(b.shader, nir_intrinsic_demote_if) == 2);
   /* Single is_helper_invocation at entry (discard tracked in 32-bit VGPR before demote). */
   CHECK(count_intrinsic(b.shader, nir_intrinsic_is_helper_invocation) == 1);
   CHECK(count_intrinsic(b.shader, nir_intrinsic_quad_broadcast) == 3);
   CHECK(all_quad_broadcasts_const(b.shader));

   /* 32-bit DPP broadcast for discard flag + 4 MRT channels (>= 5 each), zero 1-bit quad_swap_*. */
   unsigned dpp32_h = 0, dpp32_v = 0, bool_quad_swaps = 0;
   nir_foreach_block (block, nir_shader_get_entrypoint(b.shader)) {
      nir_foreach_instr (instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_quad_swap_horizontal) {
            if (intr->def.bit_size == 1)
               bool_quad_swaps++;
            else if (intr->def.bit_size == 32)
               dpp32_h++;
         } else if (intr->intrinsic == nir_intrinsic_quad_swap_vertical) {
            if (intr->def.bit_size == 1)
               bool_quad_swaps++;
            else if (intr->def.bit_size == 32)
               dpp32_v++;
         }
      }
   }
   CHECK(bool_quad_swaps == 0);
   CHECK(dpp32_h >= 5);
   CHECK(dpp32_v >= 5);

   ralloc_free(b.shader);
}

static void
test_nir_uav_only_zero_io(void)
{
   /* Regression (live Unit A CF-tree cycle crash): zero-input, zero-output UAV-only PS.
    * Prologue emits 0 instructions after emit_common_prologue's nir_pop_if; cursor reset
    * after nir_cf_extract must prevent CF-tree cycles on nir_cf_reinsert. */
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, &test_nir_options, "sw_vrs_uav_only");

   nir_ssbo_atomic(&b, 32, nir_imm_int(&b, 0), nir_imm_int(&b, 0), nir_imm_int(&b, 1),
                   .atomic_op = nir_atomic_op_iadd);

   CHECK(radv_nir_lower_sw_vrs(b.shader, false, RADV_RATE_NONE, false));
   nir_validate_shader(b.shader, "after radv_nir_lower_sw_vrs uav_only");
   nir_lower_vars_to_ssa(b.shader);
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "after vars_to_ssa uav_only");

   /* Bounded traversal verifies acyclic CF tree. */
   unsigned block_count = 0;
   bool atomic_guarded = false;
   nir_function_impl *impl = nir_shader_get_entrypoint(b.shader);
   for (nir_block *block = nir_start_block(impl); block != NULL && block_count < 64;
        block = nir_block_cf_tree_next(block)) {
      block_count++;
      nir_foreach_instr (instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         if (nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_ssbo_atomic)
            atomic_guarded = (block->cf_node.parent->type == nir_cf_node_if);
      }
   }
   CHECK(block_count > 0 && block_count < 32);
   CHECK(count_intrinsic(b.shader, nir_intrinsic_ssbo_atomic) == 1);
   CHECK(atomic_guarded);
   CHECK(count_intrinsic(b.shader, nir_intrinsic_load_bc250_sw_vrs_rate_amd) == 1);
   CHECK(count_intrinsic(b.shader, nir_intrinsic_atomic_add_bc250_ps_vrs_skipped_amd) == 1);
   CHECK(all_quad_broadcasts_const(b.shader));

   ralloc_free(b.shader);
}

static void
test_nir_fallback_impure_deriv(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, &test_nir_options, "sw_vrs_fallback");

   /* Impure UAV atomic whose return value feeds ddx -> must take fallback mode. */
   nir_def *prev = nir_ssbo_atomic(&b, 32, nir_imm_int(&b, 0), nir_imm_int(&b, 0), nir_imm_int(&b, 1),
                                   .atomic_op = nir_atomic_op_iadd);
   nir_def *fval = nir_u2f32(&b, prev);
   nir_def *dx = nir_ddx(&b, fval);
   nir_store_ssbo(&b, nir_f2u32(&b, dx), nir_imm_int(&b, 0), nir_imm_int(&b, 4), .write_mask = 0x1);
   nir_store_output(&b, nir_vec4(&b, dx, dx, dx, dx), nir_imm_int(&b, 0),
                    .base = 0, .write_mask = 0xf, .src_type = nir_type_float32,
                    .io_semantics.location = FRAG_RESULT_DATA0);

   CHECK(radv_nir_lower_sw_vrs(b.shader, false, RADV_RATE_NONE, false));
   nir_validate_shader(b.shader, "after radv_nir_lower_sw_vrs fallback");
   nir_lower_vars_to_ssa(b.shader);
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "after vars_to_ssa fallback");

   /* In fallback mode, ddx remains in-place (scaled), while ssbo_atomic and store_ssbo are inside if (is_leader). */
   CHECK(count_intrinsic(b.shader, nir_intrinsic_ddx) == 1);
   CHECK(count_intrinsic(b.shader, nir_intrinsic_ssbo_atomic) == 1);
   CHECK(count_intrinsic(b.shader, nir_intrinsic_store_ssbo) == 1);
   CHECK(all_quad_broadcasts_const(b.shader));

   bool atomic_guarded = false;
   bool store_guarded = false;
   nir_foreach_block (block, nir_shader_get_entrypoint(b.shader)) {
      nir_foreach_instr (instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_op op = nir_instr_as_intrinsic(instr)->intrinsic;
         if (op == nir_intrinsic_ssbo_atomic)
            atomic_guarded = (block->cf_node.parent->type == nir_cf_node_if);
         if (op == nir_intrinsic_store_ssbo)
            store_guarded = (block->cf_node.parent->type == nir_cf_node_if);
      }
   }
   CHECK(atomic_guarded);
   CHECK(store_guarded);

   ralloc_free(b.shader);
}

static void
test_nir_fallback_with_discard_and_global_load(void)
{
   /* 1. Fallback mode with unconditional terminate + conditional demote_if:
    *    all body discards must be gated by is_leader so non-leader lanes cannot kill themselves. */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, &test_nir_options, "sw_vrs_fb_discard");
      nir_def *prev = nir_ssbo_atomic(&b, 32, nir_imm_int(&b, 0), nir_imm_int(&b, 0), nir_imm_int(&b, 1),
                                      .atomic_op = nir_atomic_op_iadd);
      nir_def *dx = nir_ddx(&b, nir_u2f32(&b, prev));
      nir_def *cond = nir_flt_imm(&b, dx, 0.0f);
      nir_demote_if(&b, cond);
      nir_push_if(&b, nir_fgt_imm(&b, dx, 10.0f));
      nir_terminate(&b);
      nir_pop_if(&b, NULL);
      nir_store_output(&b, nir_vec4(&b, dx, dx, dx, dx), nir_imm_int(&b, 0),
                       .base = 0, .write_mask = 0xf, .src_type = nir_type_float32,
                       .io_semantics.location = FRAG_RESULT_DATA0);

      CHECK(radv_nir_lower_sw_vrs(b.shader, false, RADV_RATE_NONE, false));
      nir_validate_shader(b.shader, "after radv_nir_lower_sw_vrs fb_discard");
      bool has_fb_discard_var = false;
      nir_foreach_function_temp_variable (var, nir_shader_get_entrypoint(b.shader)) {
         if (var->name && strcmp(var->name, "sw_vrs_discarded") == 0 && var->type == glsl_uint_type())
            has_fb_discard_var = true;
      }
      CHECK(has_fb_discard_var);
      nir_lower_vars_to_ssa(b.shader);
      nir_opt_dce(b.shader);
      nir_validate_shader(b.shader, "after vars_to_ssa fb_discard");

      CHECK(count_intrinsic(b.shader, nir_intrinsic_ddx) == 1);
      CHECK(count_intrinsic(b.shader, nir_intrinsic_terminate) == 0);
      CHECK(count_intrinsic(b.shader, nir_intrinsic_terminate_if) == 0);
      CHECK(count_intrinsic(b.shader, nir_intrinsic_demote) == 0);
      /* 2 gated body demote_if + 1 epilogue 32-bit DPP group broadcast demote_if = 3. */
      CHECK(count_intrinsic(b.shader, nir_intrinsic_demote_if) == 3);
      CHECK(count_intrinsic(b.shader, nir_intrinsic_is_helper_invocation) == 1);
      ralloc_free(b.shader);
   }

   /* 2. Non-speculatable load_global (without ACCESS_CAN_SPECULATE) feeding ddx after discard
    *    must NOT be hoisted above discard (takes fallback mode). */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, &test_nir_options, "sw_vrs_bda_nospec");
      nir_def *fc = nir_load_frag_coord_xy(&b);
      nir_terminate_if(&b, nir_flt_imm(&b, nir_channel(&b, fc, 0), 1.0f));
      nir_def *val = nir_load_global(&b, 1, 32, nir_imm_int64(&b, 0x10000), .access = ACCESS_NON_WRITEABLE);
      nir_def *dx = nir_ddx(&b, val);
      nir_store_output(&b, nir_vec4(&b, dx, dx, dx, dx), nir_imm_int(&b, 0),
                       .base = 0, .write_mask = 0xf, .src_type = nir_type_float32,
                       .io_semantics.location = FRAG_RESULT_DATA0);

      CHECK(radv_nir_lower_sw_vrs(b.shader, false, RADV_RATE_NONE, false));
      nir_validate_shader(b.shader, "after radv_nir_lower_sw_vrs bda_nospec");
      CHECK(count_intrinsic(b.shader, nir_intrinsic_ddx) == 1);
      ralloc_free(b.shader);
   }

   /* 3. Speculatable load_global (ACCESS_NON_WRITEABLE | ACCESS_CAN_SPECULATE) hoists in Full Mode. */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, &test_nir_options, "sw_vrs_bda_spec");
      nir_def *val = nir_load_global(&b, 1, 32, nir_imm_int64(&b, 0x10000),
                                     .access = ACCESS_NON_WRITEABLE | ACCESS_CAN_SPECULATE);
      nir_def *dx = nir_ddx(&b, val);
      nir_store_output(&b, nir_vec4(&b, dx, dx, dx, dx), nir_imm_int(&b, 0),
                       .base = 0, .write_mask = 0xf, .src_type = nir_type_float32,
                       .io_semantics.location = FRAG_RESULT_DATA0);

      CHECK(radv_nir_lower_sw_vrs(b.shader, false, RADV_RATE_NONE, false));
      nir_validate_shader(b.shader, "after radv_nir_lower_sw_vrs bda_spec");
      CHECK(count_intrinsic(b.shader, nir_intrinsic_ddx) == 0);
      ralloc_free(b.shader);
   }
}

static void
test_query_pool_composition(void)
{
   /* Verify offset/size constants coordinated with Batch 16c. */
   CHECK(RADV_SHADER_QUERY_BC250_MESH_HW_WG_OFFSET == 52);
   CHECK(RADV_SHADER_QUERY_PS_VRS_SKIPPED_OFFSET == 56);
   CHECK(RADV_SHADER_QUERY_BUF_SIZE == 60);
   CHECK(RADV_SHADER_QUERY_BUF_SIZE <= 64);

   struct radeon_winsys ws = {.supports_gds = false};
   struct radv_physical_device pdev;
   memset(&pdev, 0, sizeof(pdev));
   pdev.ws = &ws;
   pdev.info.gfx_level = GFX10;
   pdev.info.family = CHIP_GFX1013;
   pdev.use_ngg = true;
   pdev.bc250_native_mesh = true;
   pdev.bc250_sw_vrs = true;
   pdev.emulate_ngg_gs_query_pipeline_stat = true;
   pdev.emulate_mesh_shader_queries = true;

   const uint32_t block_size = 14 * 8; /* 112 bytes */

   /* Exhaustively test all 8 combinations of (uses_emulated_queries, uses_bc250_mesh_hw_wg, uses_bc250_ps_vrs_skipped). */
   for (unsigned mask = 0; mask < 8; mask++) {
      const bool want_emu = !!(mask & 1);
      const bool want_hw_wg = !!(mask & 2);
      const bool want_ps_vrs = !!(mask & 4);

      VkQueryPipelineStatisticFlags stats = VK_QUERY_PIPELINE_STATISTIC_CLIPPING_INVOCATIONS_BIT;
      if (want_emu)
         stats |= VK_QUERY_PIPELINE_STATISTIC_GEOMETRY_SHADER_PRIMITIVES_BIT;
      if (want_hw_wg)
         stats |= VK_QUERY_PIPELINE_STATISTIC_INPUT_ASSEMBLY_VERTICES_BIT;
      if (want_ps_vrs)
         stats |= VK_QUERY_PIPELINE_STATISTIC_FRAGMENT_SHADER_INVOCATIONS_BIT;

      struct radv_query_pool pool;
      memset(&pool, 0, sizeof(pool));
      radv_init_query_pool_flags(&pdev, VK_QUERY_TYPE_PIPELINE_STATISTICS, stats, &pool);

      CHECK(pool.uses_emulated_queries == want_emu);
      CHECK(pool.uses_bc250_mesh_hw_wg == want_hw_wg);
      CHECK(pool.uses_bc250_ps_vrs_skipped == want_ps_vrs);
      CHECK(pool.uses_shader_query_buf == (want_emu || want_hw_wg || want_ps_vrs));

      uint32_t expected_flags = (want_emu ? RADV_PIPELINE_STAT_EMU_GS_PRIM_BIT : 0u) |
                                (want_hw_wg ? RADV_PIPELINE_STAT_EMU_BC250_HW_WG_BIT : 0u) |
                                (want_ps_vrs ? RADV_PIPELINE_STAT_EMU_BC250_PS_VRS_BIT : 0u);
      CHECK(radv_pipeline_stat_query_emu_flags(pool.uses_emulated_queries, pool.uses_bc250_mesh_hw_wg,
                                               pool.uses_bc250_ps_vrs_skipped) == expected_flags);

      uint32_t expected_hw_wg_off = block_size * 2 + (want_emu ? 16u : 0u);
      uint32_t expected_ps_vrs_off = expected_hw_wg_off + (want_hw_wg ? 16u : 0u);
      uint32_t expected_stride = expected_ps_vrs_off + (want_ps_vrs ? 16u : 0u);

      CHECK(radv_pipeline_stat_query_hw_wg_offset(block_size, pool.uses_emulated_queries) == expected_hw_wg_off);
      CHECK(radv_pipeline_stat_query_ps_vrs_offset(block_size, pool.uses_emulated_queries,
                                                   pool.uses_bc250_mesh_hw_wg) == expected_ps_vrs_off);
      CHECK(radv_pipeline_stat_query_stride(block_size, pool.uses_emulated_queries, pool.uses_bc250_mesh_hw_wg,
                                            pool.uses_bc250_ps_vrs_skipped) == expected_stride);
   }

   /* Linux GDS (supports_gds=true): uses_bc250_ps_vrs_skipped is still true, uses_shader_query_buf is false. */
   ws.supports_gds = true;
   struct radv_query_pool gds_pool;
   memset(&gds_pool, 0, sizeof(gds_pool));
   radv_init_query_pool_flags(&pdev, VK_QUERY_TYPE_PIPELINE_STATISTICS,
                              VK_QUERY_PIPELINE_STATISTIC_FRAGMENT_SHADER_INVOCATIONS_BIT, &gds_pool);
   CHECK(gds_pool.uses_bc250_ps_vrs_skipped);
   CHECK(!gds_pool.uses_shader_query_buf);

   /* Non-BC250 (GFX10.3/11/12): uses_bc250_ps_vrs_skipped is always false. */
   const enum amd_gfx_level other_gens[] = {GFX10_3, GFX11, GFX12};
   for (unsigned i = 0; i < ARRAY_SIZE(other_gens); i++) {
      struct radv_physical_device other;
      memset(&other, 0, sizeof(other));
      other.ws = &ws;
      other.info.gfx_level = other_gens[i];
      struct radv_query_pool op;
      memset(&op, 0, sizeof(op));
      radv_init_query_pool_flags(&other, VK_QUERY_TYPE_PIPELINE_STATISTICS,
                                 VK_QUERY_PIPELINE_STATISTIC_FRAGMENT_SHADER_INVOCATIONS_BIT, &op);
      CHECK(!op.uses_bc250_ps_vrs_skipped);
   }
}

static void
test_quad_math_invariants(void)
{
   /* Exhaustively simulate all 4 rates (0=1x1, 1=2x1, 2=1x2, 3=2x2) and all 16 quad active masks. */
   for (unsigned rate = 0; rate < 4; rate++) {
      const bool rate_x = !!(rate & 1);
      const bool rate_y = !!(rate & 2);
      const float scale_x = rate_x ? 2.0f : 1.0f;
      const float scale_y = rate_y ? 2.0f : 1.0f;

      for (unsigned active_mask = 0; active_mask < 16; active_mask++) {
         bool active[4];
         for (unsigned q = 0; q < 4; q++)
            active[q] = !!(active_mask & (1u << q));

         unsigned leader[4];
         bool is_leader[4];
         for (unsigned q = 0; q < 4; q++) {
            unsigned l_2x1 = (q < 2) ? (active[0] ? 0 : 1) : (active[2] ? 2 : 3);
            unsigned l_1x2 = ((q & 1) == 0) ? (active[0] ? 0 : 2) : (active[1] ? 1 : 3);
            unsigned l_2x2 = active[0] ? 0 : (active[1] ? 1 : (active[2] ? 2 : 3));
            leader[q] = rate_x ? (rate_y ? l_2x2 : l_2x1) : (rate_y ? l_1x2 : q);
            is_leader[q] = (rate != 0) ? (active[q] && (q == leader[q])) : true;
         }

         /* Verify 2-step DPP butterfly broadcasts leader's unique value to every active lane in its coarse group,
          * and at 1x1 (rate == 0) keeps every lane's own value intact including initial helper lanes. */
         int val[4] = {-1, -1, -1, -1};
         for (unsigned q = 0; q < 4; q++) {
            if (is_leader[q])
               val[q] = 100 + (int)q;
         }
         int v1[4], vout[4];
         for (unsigned q = 0; q < 4; q++) {
            bool need_h = (((leader[q] ^ q) & 1) != 0);
            v1[q] = need_h ? val[q ^ 1] : val[q];
         }
         for (unsigned q = 0; q < 4; q++) {
            bool need_v = (((leader[q] ^ q) & 2) != 0);
            vout[q] = need_v ? v1[q ^ 2] : v1[q];
         }
         for (unsigned q = 0; q < 4; q++) {
            if (rate == 0) {
               CHECK(vout[q] == 100 + (int)q);
            } else if (active[q]) {
               CHECK(is_leader[leader[q]]);
               CHECK(vout[q] == 100 + (int)leader[q]);
            }
         }

         /* Verify PSInvocations delta subtraction and non-helper skipped-lane election
          * (even when lane 0 is a helper lane). */
         unsigned hw_ps = 0, skipped = 0, skipped_ballot = 0;
         for (unsigned q = 0; q < 4; q++) {
            if (active[q])
               hw_ps++;
            if (active[q] && !is_leader[q]) {
               skipped++;
               skipped_ballot |= 1u << q;
            }
         }
         int elected_lane = skipped_ballot ? (__builtin_ffs((int)skipped_ballot) - 1) : -1;
         if (skipped == 0) {
            CHECK(elected_lane == -1);
         } else {
            CHECK(elected_lane >= 0 && elected_lane < 4);
            CHECK(active[elected_lane] && !is_leader[elected_lane]);
         }
         unsigned expected_coarse = 0;
         if (rate == 0)
            expected_coarse = hw_ps;
         else if (rate == 1)
            expected_coarse = ((active[0] || active[1]) ? 1u : 0u) + ((active[2] || active[3]) ? 1u : 0u);
         else if (rate == 2)
            expected_coarse = ((active[0] || active[2]) ? 1u : 0u) + ((active[1] || active[3]) ? 1u : 0u);
         else
            expected_coarse = (active_mask != 0) ? 1u : 0u;

         CHECK(hw_ps - skipped == expected_coarse);
      }

      /* Verify coarse SV_Position.xy and ddx/ddy of SV_Position on quad [10..11, 20..21]. */
      const unsigned px[4] = {10, 11, 10, 11};
      const unsigned py[4] = {20, 20, 21, 21};
      float fine_x[4], fine_y[4];
      for (unsigned q = 0; q < 4; q++) {
         fine_x[q] = (float)px[q] + 0.5f;
         fine_y[q] = (float)py[q] + 0.5f;
         float cx = rate_x ? (float)(px[q] | 1u) : fine_x[q];
         float cy = rate_y ? (float)(py[q] | 1u) : fine_y[q];
         if (rate_x)
            CHECK(cx == 11.0f);
         if (rate_y)
            CHECK(cy == 21.0f);
      }
      for (unsigned q = 0; q < 4; q++) {
         float row_dx = (q & 1) ? (fine_x[q] - fine_x[q ^ 1]) : (fine_x[q ^ 1] - fine_x[q]);
         float col_dy = (q & 2) ? (fine_y[q] - fine_y[q ^ 2]) : (fine_y[q ^ 2] - fine_y[q]);
         CHECK(fabsf(row_dx * scale_x - (rate_x ? 2.0f : 1.0f)) < 1e-6f);
         CHECK(fabsf(col_dy * scale_y - (rate_y ? 2.0f : 1.0f)) < 1e-6f);
      }

      /* Verify perspective-correct coarse barycentric: coarse_avg(I * w_rcp) / coarse_avg(w_rcp). */
      const float a1_0 = 0.2f, da1_dx = 0.1f, da1_dy = 0.05f;
      const float w_0 = 0.5f, dw_dx = 0.08f, dw_dy = -0.04f;
      float fine_w[4], fine_I[4], fine_Iw[4];
      for (unsigned q = 0; q < 4; q++) {
         float dx = (float)(q & 1);
         float dy = (float)((q >> 1) & 1);
         fine_w[q] = w_0 + dw_dx * dx + dw_dy * dy;
         fine_Iw[q] = a1_0 + da1_dx * dx + da1_dy * dy;
         fine_I[q] = fine_Iw[q] / fine_w[q];
      }
      for (unsigned q = 0; q < 4; q++) {
         float hw_h = rate_x ? 0.5f * (fine_w[q] + fine_w[q ^ 1]) : fine_w[q];
         float cw = rate_y ? 0.5f * (hw_h + (rate_x ? 0.5f * (fine_w[q ^ 2] + fine_w[q ^ 3]) : fine_w[q ^ 2])) : hw_h;
         float hiw_h = rate_x ? 0.5f * (fine_Iw[q] + fine_Iw[q ^ 1]) : fine_Iw[q];
         float ciw =
            rate_y ? 0.5f * (hiw_h + (rate_x ? 0.5f * (fine_Iw[q ^ 2] + fine_Iw[q ^ 3]) : fine_Iw[q ^ 2])) : hiw_h;
         float got_I = ciw / cw;
         float cx_off = rate_x ? 0.5f : (float)(q & 1);
         float cy_off = rate_y ? 0.5f : (float)((q >> 1) & 1);
         float exact_I = (a1_0 + da1_dx * cx_off + da1_dy * cy_off) / (w_0 + dw_dx * cx_off + dw_dy * cy_off);
         CHECK(fabsf(got_I - exact_I) < 1e-6f);
      }
   }
}

static nir_shader *
build_sample_and_fragcoord_fs(const nir_shader_compiler_options *opts, bool writes_z, const char *name)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, opts, "%s", name);
   b.shader->info.internal = false;

   nir_def *fc = nir_load_frag_coord_xy(&b);
   nir_def *uv = nir_fmul_imm(&b, fc, 1.0f / 256.0f);

   nir_def *img_words[8];
   for (unsigned i = 0; i < 8; i++)
      img_words[i] = nir_imm_int(&b, i == 1 ? 0x100u : 0u);
   nir_def *img = nir_vec(&b, img_words, 8);
   nir_def *samp = nir_imm_ivec4(&b, 0, 0, 0, 0);

   nir_tex_instr *tex = nir_tex_instr_create(b.shader, 3);
   tex->op = nir_texop_tex;
   tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
   tex->dest_type = nir_type_float32;
   tex->coord_components = 2;
   tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, uv);
   tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_texture_handle, img);
   tex->src[2] = nir_tex_src_for_ssa(nir_tex_src_sampler_handle, samp);
   nir_def_init(&tex->instr, &tex->def, 4, 32);
   nir_builder_instr_insert(&b, &tex->instr);

   nir_variable *out = nir_variable_create(b.shader, nir_var_shader_out, glsl_vec4_type(), "out_color");
   out->data.location = FRAG_RESULT_DATA0;
   nir_store_var(&b, out, &tex->def, 0xf);

   if (writes_z) {
      nir_variable *z_out = nir_variable_create(b.shader, nir_var_shader_out, glsl_float_type(), "out_depth");
      z_out->data.location = FRAG_RESULT_DEPTH;
      nir_store_var(&b, z_out, nir_channel(&b, &tex->def, 0), 0x1);
   }

   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));
   return b.shader;
}

static bool
binary_has_gfx10_exec_wqm(const struct radv_shader_binary *bin)
{
   if (!bin || bin->type != RADV_BINARY_TYPE_LEGACY)
      return false;

   const struct radv_shader_binary_legacy *legacy = (const struct radv_shader_binary_legacy *)bin;
   const uint32_t *code = (const uint32_t *)(legacy->data + legacy->stats_size);
   const uint32_t count = legacy->exec_size / sizeof(uint32_t);

   for (uint32_t i = 0; i < count; i++) {
      /* GFX10 SOP1 writing EXEC (sdst = 0x7e): bits [31:23] = 0b101111101,
       * sdst [22:16] = 0x7e -> 0xBEFE0000; opcode [15:8]: s_wqm_b32 = 0x09, s_wqm_b64 = 0x0a.
       * Checking sdst == exec distinguishes real WQM entry from SALU 1-bit quad_broadcast.
       */
      const uint32_t masked = code[i] & 0xFFFFFF00u;
      if (masked == 0xBEFE0900u || masked == 0xBEFE0A00u)
         return true;
   }
   return false;
}

static void
test_lazy_sw_vrs_specialization(void)
{
   struct radeon_info gpu;
   memset(&gpu, 0, sizeof(gpu));
   gpu.gfx_level = GFX10;
   gpu.family = CHIP_GFX1013;
   ac_fill_compiler_info(&gpu, NULL, false);

   struct radv_compiler_info ci;
   memset(&ci, 0, sizeof(ci));
   ci.ac = &gpu.compiler_info;
   ci.hw.bc250_sw_vrs = 1;
   ci.hw.address32_hi = 0x1000u;
   ci.key.use_shader_query_buf = 1;
   ci.key.ps_wave_size = 64;
   ci.debug.family = CHIP_GFX1013;
   radv_init_ps_epilog_format_infos(&ci);
   radv_get_nir_options(&ci);

   /* 1. Mode selection across BC-250 dynamic, static, disabled, noop, and native HW VRS. */
   struct radv_graphics_state_key key;
   radv_graphics_state_key_init(&ci, &key);
   radv_bc250_sw_vrs_configure_key(&ci, true, false, true, &key);
   CHECK(!key.vrs_may_be_enabled);
   CHECK(key.bc250_sw_vrs_lazy);

   radv_graphics_state_key_init(&ci, &key);
   radv_bc250_sw_vrs_configure_key(&ci, true, true, false, &key);
   CHECK(key.vrs_may_be_enabled);
   CHECK(!key.bc250_sw_vrs_lazy);

   radv_graphics_state_key_init(&ci, &key);
   radv_bc250_sw_vrs_configure_key(&ci, false, false, true, &key);
   CHECK(!key.vrs_may_be_enabled);
   CHECK(!key.bc250_sw_vrs_lazy);

   ci.hw.bc250_vrs_noop = 1;
   radv_graphics_state_key_init(&ci, &key);
   radv_bc250_sw_vrs_configure_key(&ci, true, false, true, &key);
   CHECK(!key.vrs_may_be_enabled);
   CHECK(!key.bc250_sw_vrs_lazy);
   ci.hw.bc250_vrs_noop = 0;

   /* Native HW VRS (GFX10.3, bc250_sw_vrs=0) never uses bc250_sw_vrs_lazy. */
   struct radeon_info gpu103;
   memset(&gpu103, 0, sizeof(gpu103));
   gpu103.gfx_level = GFX10_3;
   gpu103.family = CHIP_NAVI21;
   ac_fill_compiler_info(&gpu103, NULL, false);
   struct radv_compiler_info ci103 = ci;
   ci103.ac = &gpu103.compiler_info;
   ci103.hw.bc250_sw_vrs = 0;
   radv_graphics_state_key_init(&ci103, &key);
   radv_bc250_sw_vrs_configure_key(&ci103, true, false, true, &key);
   CHECK(key.vrs_may_be_enabled);
   CHECK(!key.bc250_sw_vrs_lazy);

   /* 2. Dynamic FSR on BC-250 compiles a clean fast 1x1 FS and retains post-link NIR for lazy SW-VRS. */
   struct radv_ps_epilog_state epilog_state = {0};
   epilog_state.color_attachment_count = 1;
   epilog_state.color_attachment_formats[0] = VK_FORMAT_R8G8B8A8_UNORM;
   epilog_state.color_write_mask = 0xf;
   epilog_state.colors_written = 0xf;
   for (unsigned i = 0; i < MAX_RTS; i++)
      epilog_state.color_attachment_mappings[i] = i;

   struct radv_graphics_state_key dyn_gfx_state;
   radv_graphics_state_key_init(&ci, &dyn_gfx_state);
   dyn_gfx_state.ps.color_outputs_need_epilog = false;
   dyn_gfx_state.ps.depth_output_needs_epilog = false;
   dyn_gfx_state.ps.stencil_output_needs_epilog = false;
   dyn_gfx_state.ps.sample_mask_output_needs_epilog = false;
   dyn_gfx_state.ps.epilog = radv_generate_ps_epilog_key(&ci, &epilog_state);
   dyn_gfx_state.dynamic_rasterization_samples = false;
   radv_bc250_sw_vrs_configure_key(&ci, true, false, true, &dyn_gfx_state);

   struct radv_shader_stage stages[MESA_VULKAN_SHADER_STAGES];
   memset(stages, 0, sizeof(stages));
   for (unsigned i = 0; i < MESA_VULKAN_SHADER_STAGES; i++) {
      stages[i].stage = MESA_SHADER_NONE;
      stages[i].next_stage = MESA_SHADER_NONE;
   }
   stages[MESA_SHADER_FRAGMENT].stage = MESA_SHADER_FRAGMENT;
   stages[MESA_SHADER_FRAGMENT].nir =
      build_sample_and_fragcoord_fs(&ci.nir_options[MESA_SHADER_FRAGMENT], false, "lazy_sw_vrs_dyn_fs");

   struct radv_shader_binary *binaries[MESA_VULKAN_SHADER_STAGES] = {NULL};
   struct radv_shader_debug_info debug[MESA_VULKAN_SHADER_STAGES] = {0};
   struct radv_shader_binary *gs_copy_binary = NULL;
   struct radv_shader_debug_info gs_copy_debug = {0};

   VkResult res = radv_graphics_shaders_compile(&ci, stages, &dyn_gfx_state, false, false, debug, binaries,
                                                &gs_copy_debug, &gs_copy_binary);
   CHECK(res == VK_SUCCESS);
   CHECK(binaries[MESA_SHADER_FRAGMENT] != NULL);
   CHECK(!binaries[MESA_SHADER_FRAGMENT]->info.ps.uses_bc250_sw_vrs);
   CHECK(count_tex_op(stages[MESA_SHADER_FRAGMENT].nir, nir_texop_txd) == 0);
   CHECK(count_tex_op(stages[MESA_SHADER_FRAGMENT].nir, nir_texop_tex) == 1);
   CHECK(stages[MESA_SHADER_FRAGMENT].bc250_sw_vrs_nir != NULL);
   CHECK(stages[MESA_SHADER_FRAGMENT].bc250_sw_vrs_nir_size > 0);

   /* 3. Lazy SW-VRS compilation from the retained NIR produces a valid SW-VRS FS binary. */
   struct radv_bc250_sw_vrs_compile_input lazy_in;
   memset(&lazy_in, 0, sizeof(lazy_in));
   lazy_in.serialized_nir = stages[MESA_SHADER_FRAGMENT].bc250_sw_vrs_nir;
   lazy_in.serialized_nir_size = stages[MESA_SHADER_FRAGMENT].bc250_sw_vrs_nir_size;
   lazy_in.stage_key = stages[MESA_SHADER_FRAGMENT].key;
   lazy_in.layout = stages[MESA_SHADER_FRAGMENT].layout;
   lazy_in.gfx_state = dyn_gfx_state;
   lazy_in.gfx_state.vrs_may_be_enabled = true;
   lazy_in.gfx_state.bc250_sw_vrs_lazy = false;

   struct radv_shader_debug_info lazy_debug = {0};
   bool declined_benign = true;
   struct radv_shader_binary *sw_vrs_bin =
      radv_compile_bc250_sw_vrs_fs_binary(&ci, &lazy_in, &lazy_debug, &declined_benign);
   CHECK(sw_vrs_bin != NULL);
   CHECK(!declined_benign);
   if (sw_vrs_bin) {
      CHECK(sw_vrs_bin->info.ps.uses_bc250_sw_vrs);
      CHECK(!sw_vrs_bin->info.ps.force_disable_vrs);
      CHECK(sw_vrs_bin->info.user_sgprs_locs.shader_data[AC_UD_PS_STATE].sgpr_idx >= 0);
      CHECK(sw_vrs_bin->info.user_sgprs_locs.shader_data[AC_UD_PS_QUERY_BUF_VA].sgpr_idx >= 0);
      CHECK(sw_vrs_bin->info.user_sgprs_locs.shader_data[AC_UD_PS_SW_VRS_STATE].sgpr_idx < 0);
      CHECK(binary_has_gfx10_exec_wqm(sw_vrs_bin));
      free(sw_vrs_bin);
   }

   /* The new state pointer belongs only to a Tier 2 variant. Compile the
    * same retained shader with both variants. Do not change device caps.
    */
   struct radv_compiler_info tier2_ci = ci;
   tier2_ci.bc250x.sw_vrs_tier2 = 1;
   struct radv_shader_debug_info tier2_debug = {0};
   struct radv_shader_binary *tier2_bin = radv_compile_bc250_sw_vrs_fs_binary(&tier2_ci, &lazy_in, &tier2_debug, NULL);
   CHECK(tier2_bin != NULL);
   if (tier2_bin) {
      CHECK(tier2_bin->info.ps.uses_bc250_sw_vrs);
      CHECK(!tier2_bin->info.ps.force_disable_vrs);
      CHECK(tier2_bin->info.user_sgprs_locs.shader_data[AC_UD_PS_SW_VRS_STATE].sgpr_idx >= 0);
      CHECK(tier2_bin->info.user_sgprs_locs.shader_data[AC_UD_PS_QUERY_BUF_VA].sgpr_idx >= 0);
      CHECK(binary_has_gfx10_exec_wqm(tier2_bin));
      free(tier2_bin);
   }

   /* Dynamic line smoothing still requires PS_STATE even when the
    * query buffer and fixed rate would otherwise allow removing it.
    */
   for (unsigned rate = 1; rate <= 3; ++rate) {
      struct radv_bc250_sw_vrs_compile_input fixed = lazy_in;
      fixed.fixed_rate = rate;
      struct radv_shader_debug_info fixed_debug = {0};
      struct radv_shader_binary *bin = radv_compile_bc250_sw_vrs_fs_binary(&tier2_ci, &fixed, &fixed_debug, NULL);
      CHECK(bin != NULL);
      if (bin) {
         CHECK(bin->info.ps.uses_bc250_sw_vrs && bin->info.ps.bc250_fixed_rate == rate);
         CHECK(bin->info.user_sgprs_locs.shader_data[AC_UD_PS_SW_VRS_STATE].sgpr_idx < 0);
         CHECK(bin->info.ps.needs_poly_line_smooth);
         CHECK(bin->info.user_sgprs_locs.shader_data[AC_UD_PS_STATE].sgpr_idx >= 0);
         CHECK(bin->info.user_sgprs_locs.shader_data[AC_UD_PS_QUERY_BUF_VA].sgpr_idx >= 0);
         CHECK(binary_has_gfx10_exec_wqm(bin));
         free(bin);
      }
      CHECK(!radv_compile_bc250_sw_vrs_fs_binary(&ci, &fixed, &fixed_debug, NULL));
      fixed.rate_route = RADV_RATE_DEDICATED;
      CHECK(!radv_compile_bc250_sw_vrs_fs_binary(&tier2_ci, &fixed, &fixed_debug, NULL));
   }

   free(binaries[MESA_SHADER_FRAGMENT]);
   free(stages[MESA_SHADER_FRAGMENT].bc250_sw_vrs_nir);
   ralloc_free(stages[MESA_SHADER_FRAGMENT].nir);

   /* 4. Depth-writing FS under dynamic FSR is ineligible -> no retained SW-VRS NIR. */
   memset(stages, 0, sizeof(stages));
   for (unsigned i = 0; i < MESA_VULKAN_SHADER_STAGES; i++) {
      stages[i].stage = MESA_SHADER_NONE;
      stages[i].next_stage = MESA_SHADER_NONE;
   }
   stages[MESA_SHADER_FRAGMENT].stage = MESA_SHADER_FRAGMENT;
   stages[MESA_SHADER_FRAGMENT].nir =
      build_sample_and_fragcoord_fs(&ci.nir_options[MESA_SHADER_FRAGMENT], true, "lazy_sw_vrs_depth_fs");
   memset(binaries, 0, sizeof(binaries));
   memset(debug, 0, sizeof(debug));

   res = radv_graphics_shaders_compile(&ci, stages, &dyn_gfx_state, false, false, debug, binaries, &gs_copy_debug,
                                       &gs_copy_binary);
   CHECK(res == VK_SUCCESS);
   CHECK(binaries[MESA_SHADER_FRAGMENT] != NULL);
   CHECK(!binaries[MESA_SHADER_FRAGMENT]->info.ps.uses_bc250_sw_vrs);
   CHECK(stages[MESA_SHADER_FRAGMENT].bc250_sw_vrs_nir == NULL);
   free(binaries[MESA_SHADER_FRAGMENT]);
   ralloc_free(stages[MESA_SHADER_FRAGMENT].nir);

   /* 5. Static non-1x1 VRS compiles SW-VRS immediately without retaining lazy NIR. */
   struct radv_graphics_state_key static_gfx_state = dyn_gfx_state;
   radv_bc250_sw_vrs_configure_key(&ci, true, true, false, &static_gfx_state);
   memset(stages, 0, sizeof(stages));
   for (unsigned i = 0; i < MESA_VULKAN_SHADER_STAGES; i++) {
      stages[i].stage = MESA_SHADER_NONE;
      stages[i].next_stage = MESA_SHADER_NONE;
   }
   stages[MESA_SHADER_FRAGMENT].stage = MESA_SHADER_FRAGMENT;
   stages[MESA_SHADER_FRAGMENT].nir =
      build_sample_and_fragcoord_fs(&ci.nir_options[MESA_SHADER_FRAGMENT], false, "lazy_sw_vrs_static_fs");
   memset(binaries, 0, sizeof(binaries));
   memset(debug, 0, sizeof(debug));

   res = radv_graphics_shaders_compile(&ci, stages, &static_gfx_state, false, false, debug, binaries, &gs_copy_debug,
                                       &gs_copy_binary);
   CHECK(res == VK_SUCCESS);
   CHECK(binaries[MESA_SHADER_FRAGMENT] != NULL);
   if (binaries[MESA_SHADER_FRAGMENT]) {
      CHECK(binaries[MESA_SHADER_FRAGMENT]->info.ps.uses_bc250_sw_vrs);
      CHECK(!binaries[MESA_SHADER_FRAGMENT]->info.ps.force_disable_vrs);
      CHECK(binary_has_gfx10_exec_wqm(binaries[MESA_SHADER_FRAGMENT]));
      free(binaries[MESA_SHADER_FRAGMENT]);
   }
   CHECK(stages[MESA_SHADER_FRAGMENT].bc250_sw_vrs_nir == NULL);
   ralloc_free(stages[MESA_SHADER_FRAGMENT].nir);

   /* 6. BD-578: Static non-1x1 VRS with helper-lane/quad shader stays cleanly unlowered (1x1). */
   memset(stages, 0, sizeof(stages));
   for (unsigned i = 0; i < MESA_VULKAN_SHADER_STAGES; i++) {
      stages[i].stage = MESA_SHADER_NONE;
      stages[i].next_stage = MESA_SHADER_NONE;
   }
   stages[MESA_SHADER_FRAGMENT].stage = MESA_SHADER_FRAGMENT;
   {
      nir_builder bh =
         nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, &ci.nir_options[MESA_SHADER_FRAGMENT],
                                        "sw_vrs_helper_static_fs");
      bh.shader->info.internal = false;
      bh.shader->info.fs.require_full_quads = true;
      nir_def *is_h = nir_is_helper_invocation(&bh, 1);
      nir_def *hf = nir_b2f32(&bh, is_h);
      nir_def *across = nir_quad_swap_horizontal(&bh, hf);
      nir_variable *out = nir_variable_create(bh.shader, nir_var_shader_out, glsl_vec4_type(), "out_color");
      out->data.location = FRAG_RESULT_DATA0;
      nir_store_var(&bh, out, nir_vec4(&bh, hf, across, hf, across), 0xf);
      nir_shader_gather_info(bh.shader, nir_shader_get_entrypoint(bh.shader));
      stages[MESA_SHADER_FRAGMENT].nir = bh.shader;
   }
   memset(binaries, 0, sizeof(binaries));
   memset(debug, 0, sizeof(debug));

   res = radv_graphics_shaders_compile(&ci, stages, &static_gfx_state, false, false, debug, binaries, &gs_copy_debug,
                                       &gs_copy_binary);
   CHECK(res == VK_SUCCESS);
   CHECK(binaries[MESA_SHADER_FRAGMENT] != NULL);
   if (binaries[MESA_SHADER_FRAGMENT]) {
      CHECK(!binaries[MESA_SHADER_FRAGMENT]->info.ps.uses_bc250_sw_vrs);
      CHECK(binaries[MESA_SHADER_FRAGMENT]->info.ps.force_disable_vrs);
      free(binaries[MESA_SHADER_FRAGMENT]);
   }
   CHECK(stages[MESA_SHADER_FRAGMENT].bc250_sw_vrs_nir == NULL);
   ralloc_free(stages[MESA_SHADER_FRAGMENT].nir);

   /* 7. Dynamic FSR with genuine fine-quad shader (quad_derivatives) retains no lazy SW-VRS NIR. */
   memset(stages, 0, sizeof(stages));
   for (unsigned i = 0; i < MESA_VULKAN_SHADER_STAGES; i++) {
      stages[i].stage = MESA_SHADER_NONE;
      stages[i].next_stage = MESA_SHADER_NONE;
   }
   stages[MESA_SHADER_FRAGMENT].stage = MESA_SHADER_FRAGMENT;
   {
      nir_builder bh =
         nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, &ci.nir_options[MESA_SHADER_FRAGMENT],
                                        "sw_vrs_quad_deriv_dyn_fs");
      bh.shader->info.internal = false;
      bh.shader->info.fs.quad_derivatives = true;
      nir_def *fc = nir_load_frag_coord_z(&bh);
      nir_variable *out = nir_variable_create(bh.shader, nir_var_shader_out, glsl_vec4_type(), "out_color");
      out->data.location = FRAG_RESULT_DATA0;
      nir_store_var(&bh, out, nir_vec4(&bh, fc, fc, fc, fc), 0xf);
      nir_shader_gather_info(bh.shader, nir_shader_get_entrypoint(bh.shader));
      stages[MESA_SHADER_FRAGMENT].nir = bh.shader;
   }
   memset(binaries, 0, sizeof(binaries));
   memset(debug, 0, sizeof(debug));

   res = radv_graphics_shaders_compile(&ci, stages, &dyn_gfx_state, false, false, debug, binaries, &gs_copy_debug,
                                       &gs_copy_binary);
   CHECK(res == VK_SUCCESS);
   CHECK(binaries[MESA_SHADER_FRAGMENT] != NULL);
   if (binaries[MESA_SHADER_FRAGMENT]) {
      CHECK(!binaries[MESA_SHADER_FRAGMENT]->info.ps.uses_bc250_sw_vrs);
      CHECK(binaries[MESA_SHADER_FRAGMENT]->info.ps.force_disable_vrs);
      free(binaries[MESA_SHADER_FRAGMENT]);
   }
   CHECK(stages[MESA_SHADER_FRAGMENT].bc250_sw_vrs_nir == NULL);
   ralloc_free(stages[MESA_SHADER_FRAGMENT].nir);

   /* 8. Static non-1x1 VRS with quad_swap eliminated only by late radv_optimize_nir must NOT run
    * SW-VRS after radv_nir_lower_opt_fs_frag_pos already lowered load_frag_coord_xy. */
   memset(stages, 0, sizeof(stages));
   for (unsigned i = 0; i < MESA_VULKAN_SHADER_STAGES; i++) {
      stages[i].stage = MESA_SHADER_NONE;
      stages[i].next_stage = MESA_SHADER_NONE;
   }
   stages[MESA_SHADER_FRAGMENT].stage = MESA_SHADER_FRAGMENT;
   {
      nir_builder bdce =
         nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, &ci.nir_options[MESA_SHADER_FRAGMENT],
                                        "sw_vrs_dce_quad_static_fs");
      bdce.shader->info.internal = false;
      nir_def *fc = nir_load_frag_coord_xy(&bdce);
      nir_def *qsw = nir_quad_swap_horizontal(&bdce, nir_channel(&bdce, fc, 0));
      /* Survives early nir_opt_dce before frag_pos lowering, folded to fc.x by radv_optimize_nir. */
      nir_def *sel = nir_bcsel(&bdce, nir_ieq(&bdce, nir_imm_int(&bdce, 0), nir_imm_int(&bdce, 1)), qsw,
                               nir_channel(&bdce, fc, 0));
      nir_variable *out = nir_variable_create(bdce.shader, nir_var_shader_out, glsl_vec4_type(), "out_color");
      out->data.location = FRAG_RESULT_DATA0;
      nir_store_var(&bdce, out, nir_vec4(&bdce, sel, nir_channel(&bdce, fc, 1),
                                         nir_imm_float(&bdce, 0.0f), nir_imm_float(&bdce, 1.0f)), 0xf);
      nir_shader_gather_info(bdce.shader, nir_shader_get_entrypoint(bdce.shader));
      stages[MESA_SHADER_FRAGMENT].nir = bdce.shader;
   }
   memset(binaries, 0, sizeof(binaries));
   memset(debug, 0, sizeof(debug));

   res = radv_graphics_shaders_compile(&ci, stages, &static_gfx_state, false, false, debug, binaries, &gs_copy_debug,
                                       &gs_copy_binary);
   CHECK(res == VK_SUCCESS);
   CHECK(binaries[MESA_SHADER_FRAGMENT] != NULL);
   if (binaries[MESA_SHADER_FRAGMENT]) {
      CHECK(!binaries[MESA_SHADER_FRAGMENT]->info.ps.uses_bc250_sw_vrs);
      free(binaries[MESA_SHADER_FRAGMENT]);
   }
   CHECK(stages[MESA_SHADER_FRAGMENT].bc250_sw_vrs_nir == NULL);
   ralloc_free(stages[MESA_SHADER_FRAGMENT].nir);

   /* 9. Fallback Mode (impure non-hoistable deriv) + wave-wide subgroup op (elect):
    * Tier 1 (tier2=false) declines cleanly to match baseline behavior; Tier 2 (tier2=true)
    * lowers cleanly by guarding elect inside if (is_leader) + quad broadcast. */
   for (unsigned t2 = 0; t2 < 2; t2++) {
      nir_builder bfb =
         nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, &test_nir_options, "sw_vrs_fb_elect");
      nir_def *prev = nir_ssbo_atomic(&bfb, 32, nir_imm_int(&bfb, 0), nir_imm_int(&bfb, 0), nir_imm_int(&bfb, 1),
                                      .atomic_op = nir_atomic_op_iadd);
      nir_def *dx = nir_ddx(&bfb, nir_u2f32(&bfb, prev));
      nir_def *el = nir_b2f32(&bfb, nir_elect(&bfb, 1));
      nir_store_output(&bfb, nir_fadd(&bfb, dx, el), nir_imm_int(&bfb, 0),
                       .base = 0, .write_mask = 0x1, .src_type = nir_type_float32,
                       .io_semantics.location = FRAG_RESULT_DATA0);
      if (!t2) {
         CHECK(!radv_nir_lower_sw_vrs(bfb.shader, false, RADV_RATE_NONE, false));
         CHECK(count_intrinsic(bfb.shader, nir_intrinsic_load_bc250_sw_vrs_rate_amd) == 0);
      } else {
         CHECK(radv_nir_lower_sw_vrs(bfb.shader, true, RADV_RATE_NONE, false));
         CHECK(count_intrinsic(bfb.shader, nir_intrinsic_load_bc250_sw_vrs_control_amd) == 1);
         nir_validate_shader(bfb.shader, "after sw_vrs fallback elect wrap");
      }
      ralloc_free(bfb.shader);
   }
}

static void
test_layer_viewport_no_phantom_param_exports(void)
{
   struct radeon_info gpu;
   memset(&gpu, 0, sizeof(gpu));
   gpu.gfx_level = GFX10;
   gpu.family = CHIP_GFX1013;
   gpu.pc_lines = 64;
   ac_fill_compiler_info(&gpu, NULL, false);

   struct radv_compiler_info ci;
   memset(&ci, 0, sizeof(ci));
   ci.ac = &gpu.compiler_info;
   ci.key.ps_wave_size = 64;
   ci.key.ge_wave_size = 64;
   ci.key.use_ngg = 1;
   ci.debug.family = CHIP_GFX1013;
   radv_init_ps_epilog_format_infos(&ci);
   radv_get_nir_options(&ci);

   struct radv_ps_epilog_state epilog_state = {0};
   epilog_state.color_attachment_count = 1;
   epilog_state.color_attachment_formats[0] = VK_FORMAT_R8G8B8A8_UNORM;
   epilog_state.color_write_mask = 0xf;
   epilog_state.colors_written = 0xf;
   for (unsigned i = 0; i < MAX_RTS; i++)
      epilog_state.color_attachment_mappings[i] = i;

   for (unsigned mode = 0; mode < 3; mode++) {
      /* mode 0: linked FS does NOT read VIEWPORT -> neither LAYER nor VIEWPORT allocates a PARAM.
       * mode 1: linked FS DOES read VIEWPORT -> VIEWPORT allocates a PARAM, LAYER does not.
       * mode 2: standalone pre-raster GPL VS (no FS) -> VIEWPORT allocates a PARAM, LAYER does not.
       */
      struct radv_graphics_state_key gfx_state;
      radv_graphics_state_key_init(&ci, &gfx_state);
      gfx_state.ps.color_outputs_need_epilog = false;
      gfx_state.ps.depth_output_needs_epilog = false;
      gfx_state.ps.stencil_output_needs_epilog = false;
      gfx_state.ps.sample_mask_output_needs_epilog = false;
      gfx_state.ps.epilog = radv_generate_ps_epilog_key(&ci, &epilog_state);
      gfx_state.dynamic_rasterization_samples = false;
      gfx_state.ia.topology = V_008958_DI_PT_TRILIST;
      if (mode == 2)
         gfx_state.lib_flags = VK_GRAPHICS_PIPELINE_LIBRARY_PRE_RASTERIZATION_SHADERS_BIT_EXT;

      struct radv_shader_stage stages[MESA_VULKAN_SHADER_STAGES];
      memset(stages, 0, sizeof(stages));
      for (unsigned i = 0; i < MESA_VULKAN_SHADER_STAGES; i++) {
         stages[i].stage = MESA_SHADER_NONE;
         stages[i].next_stage = MESA_SHADER_NONE;
      }

      nir_builder vs_b =
         nir_builder_init_simple_shader(MESA_SHADER_VERTEX, &ci.nir_options[MESA_SHADER_VERTEX], "lv_vs");
      vs_b.shader->info.internal = false;
      vs_b.shader->info.api_subgroup_size = 64;
      vs_b.shader->info.min_subgroup_size = 64;
      vs_b.shader->info.max_subgroup_size = 64;
      nir_def *vid = nir_load_vertex_id_zero_base(&vs_b);
      nir_def *fvid = nir_u2f32(&vs_b, vid);
      nir_variable *pos = nir_variable_create(vs_b.shader, nir_var_shader_out, glsl_vec4_type(), "pos");
      pos->data.location = VARYING_SLOT_POS;
      nir_store_var(&vs_b, pos, nir_vec4(&vs_b, fvid, fvid, nir_imm_float(&vs_b, 0.5f), nir_imm_float(&vs_b, 1.0f)),
                    0xf);
      nir_variable *v0 = nir_variable_create(vs_b.shader, nir_var_shader_out, glsl_vec4_type(), "v0");
      v0->data.location = VARYING_SLOT_VAR0;
      nir_store_var(&vs_b, v0, nir_vec4(&vs_b, fvid, fvid, fvid, fvid), 0xf);
      nir_variable *layer = nir_variable_create(vs_b.shader, nir_var_shader_out, glsl_int_type(), "layer");
      layer->data.location = VARYING_SLOT_LAYER;
      nir_store_var(&vs_b, layer, vid, 0x1);
      nir_variable *vp = nir_variable_create(vs_b.shader, nir_var_shader_out, glsl_int_type(), "vp");
      vp->data.location = VARYING_SLOT_VIEWPORT;
      nir_store_var(&vs_b, vp, nir_iadd_imm(&vs_b, vid, 1), 0x1);
      nir_shader_gather_info(vs_b.shader, nir_shader_get_entrypoint(vs_b.shader));
      stages[MESA_SHADER_VERTEX].stage = MESA_SHADER_VERTEX;
      stages[MESA_SHADER_VERTEX].nir = vs_b.shader;

      if (mode != 2) {
         nir_builder fs_b =
            nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, &ci.nir_options[MESA_SHADER_FRAGMENT], "lv_fs");
         fs_b.shader->info.internal = false;
         fs_b.shader->info.api_subgroup_size = 64;
         fs_b.shader->info.min_subgroup_size = 64;
         fs_b.shader->info.max_subgroup_size = 64;
         nir_variable *fv0 = nir_variable_create(fs_b.shader, nir_var_shader_in, glsl_vec4_type(), "fv0");
         fv0->data.location = VARYING_SLOT_VAR0;
         nir_def *c = nir_load_var(&fs_b, fv0);
         if (mode == 1) {
            nir_variable *fvp = nir_variable_create(fs_b.shader, nir_var_shader_in, glsl_int_type(), "fvp");
            fvp->data.location = VARYING_SLOT_VIEWPORT;
            fvp->data.interpolation = INTERP_MODE_FLAT;
            nir_def *vf = nir_i2f32(&fs_b, nir_load_var(&fs_b, fvp));
            c = nir_fadd(&fs_b, c, nir_vec4(&fs_b, vf, vf, vf, vf));
         }
         nir_variable *out = nir_variable_create(fs_b.shader, nir_var_shader_out, glsl_vec4_type(), "out_color");
         out->data.location = FRAG_RESULT_DATA0;
         nir_store_var(&fs_b, out, c, 0xf);
         nir_shader_gather_info(fs_b.shader, nir_shader_get_entrypoint(fs_b.shader));
         stages[MESA_SHADER_FRAGMENT].stage = MESA_SHADER_FRAGMENT;
         stages[MESA_SHADER_FRAGMENT].nir = fs_b.shader;
      }

      struct radv_shader_binary *binaries[MESA_VULKAN_SHADER_STAGES] = {NULL};
      struct radv_shader_debug_info debug[MESA_VULKAN_SHADER_STAGES] = {0};
      struct radv_shader_binary *gs_copy_binary = NULL;
      struct radv_shader_debug_info gs_copy_debug = {0};

      VkResult res = radv_graphics_shaders_compile(&ci, stages, &gfx_state, false, false, debug, binaries,
                                                   &gs_copy_debug, &gs_copy_binary);
      CHECK(res == VK_SUCCESS);
      CHECK(binaries[MESA_SHADER_VERTEX] != NULL);
      if (binaries[MESA_SHADER_VERTEX]) {
         const struct radv_vs_output_info *oi = &binaries[MESA_SHADER_VERTEX]->info.outinfo;
         CHECK(oi->writes_layer);
         CHECK(oi->writes_viewport_index);
         CHECK(oi->vs_output_param_offset[VARYING_SLOT_LAYER] == AC_EXP_PARAM_UNDEFINED);
         CHECK(oi->vs_output_param_offset[VARYING_SLOT_VAR0] <= AC_EXP_PARAM_OFFSET_31);
         if (mode == 0) {
            CHECK(oi->vs_output_param_offset[VARYING_SLOT_VIEWPORT] == AC_EXP_PARAM_UNDEFINED);
            CHECK(oi->param_exports == 1);
         } else {
            CHECK(oi->vs_output_param_offset[VARYING_SLOT_VIEWPORT] <= AC_EXP_PARAM_OFFSET_31);
            /* Standalone pre-raster GPL VS (mode 2) also exports implicit PRIMITIVE_ID. */
            CHECK(oi->param_exports == (mode == 2 ? 3u : 2u));
         }
      }

      free(binaries[MESA_SHADER_VERTEX]);
      free(binaries[MESA_SHADER_FRAGMENT]);
      ralloc_free(stages[MESA_SHADER_VERTEX].nir);
      ralloc_free(stages[MESA_SHADER_FRAGMENT].nir);
   }
}

static void
set_test_wave64(nir_shader *nir)
{
   nir->info.internal = false;
   nir->info.api_subgroup_size = 64;
   nir->info.min_subgroup_size = 64;
   nir->info.max_subgroup_size = 64;
}

static void
init_bc250_test_compiler_info(struct radeon_info *gpu, struct radv_compiler_info *ci, bool tier2)
{
   memset(gpu, 0, sizeof(*gpu));
   gpu->gfx_level = GFX10;
   gpu->family = CHIP_GFX1013;
   gpu->pc_lines = 64;
   ac_fill_compiler_info(gpu, NULL, false);

   memset(ci, 0, sizeof(*ci));
   ci->ac = &gpu->compiler_info;
   ci->hw.bc250_sw_vrs = 1;
   ci->hw.bc250_barycentrics = 1;
   ci->hw.address32_hi = 0x1000u;
   ci->key.use_shader_query_buf = 1;
   ci->key.ps_wave_size = 64;
   ci->key.ge_wave_size = 64;
   ci->bc250x.sw_vrs_tier2 = tier2 ? 1 : 0;
   ci->debug.family = CHIP_GFX1013;
   radv_init_ps_epilog_format_infos(ci);
   radv_get_nir_options(ci);
}

static void
init_test_gfx_state(const struct radv_compiler_info *ci, bool static_vrs, bool dynamic_fsr,
                    struct radv_graphics_state_key *out)
{
   struct radv_ps_epilog_state epilog_state = {0};
   epilog_state.color_attachment_count = 1;
   epilog_state.color_attachment_formats[0] = VK_FORMAT_R8G8B8A8_UNORM;
   epilog_state.color_write_mask = 0xf;
   epilog_state.colors_written = 0xf;
   for (unsigned i = 0; i < MAX_RTS; i++)
      epilog_state.color_attachment_mappings[i] = i;

   radv_graphics_state_key_init(ci, out);
   out->ps.color_outputs_need_epilog = false;
   out->ps.depth_output_needs_epilog = false;
   out->ps.stencil_output_needs_epilog = false;
   out->ps.sample_mask_output_needs_epilog = false;
   out->ps.epilog = radv_generate_ps_epilog_key(ci, &epilog_state);
   out->dynamic_rasterization_samples = false;
   out->ia.topology = V_008958_DI_PT_TRILIST;
   radv_bc250_sw_vrs_configure_key(ci, true, static_vrs, dynamic_fsr, out);
}

static nir_shader *
build_vs_with_vars(const nir_shader_compiler_options *opts, unsigned num_smooth, unsigned num_flat1, bool write_psr,
                   bool write_layer_vp, unsigned clip_cull_count, const char *name)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_VERTEX, opts, "%s", name);
   set_test_wave64(b.shader);

   nir_def *vid_u = nir_load_vertex_id_zero_base(&b);
   nir_def *vid = nir_u2f32(&b, vid_u);
   nir_def *vaddr = nir_iadd_imm(&b, nir_imul_imm(&b, nir_u2u64(&b, vid_u), 1024), 0x10000);
   nir_variable *pos = nir_variable_create(b.shader, nir_var_shader_out, glsl_vec4_type(), "pos");
   pos->data.location = VARYING_SLOT_POS;
   nir_store_var(&b, pos, nir_vec4(&b, vid, vid, nir_imm_float(&b, 0.5f), nir_imm_float(&b, 1.0f)), 0xf);

   unsigned slot = 0;
   for (unsigned i = 0; i < num_smooth; i++, slot++) {
      char vname[32];
      snprintf(vname, sizeof(vname), "vs_smooth_%u", slot);
      nir_variable *v = nir_variable_create(b.shader, nir_var_shader_out, glsl_vec4_type(), vname);
      v->data.location = VARYING_SLOT_VAR0 + slot;
      nir_def *val = nir_load_global(&b, 4, 32, nir_iadd_imm(&b, vaddr, slot * 16), .align_mul = 16);
      nir_store_var(&b, v, val, 0xf);
   }
   for (unsigned i = 0; i < num_flat1; i++, slot++) {
      char vname[32];
      snprintf(vname, sizeof(vname), "vs_flat_%u", slot);
      nir_variable *v = nir_variable_create(b.shader, nir_var_shader_out, glsl_uint_type(), vname);
      v->data.location = VARYING_SLOT_VAR0 + slot;
      v->data.interpolation = INTERP_MODE_FLAT;
      nir_def *val = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, vaddr, slot * 16), .align_mul = 4);
      nir_store_var(&b, v, val, 0x1);
   }
   if (write_layer_vp) {
      nir_variable *layer = nir_variable_create(b.shader, nir_var_shader_out, glsl_int_type(), "layer");
      layer->data.location = VARYING_SLOT_LAYER;
      nir_store_var(&b, layer, vid_u, 0x1);
      nir_variable *vp = nir_variable_create(b.shader, nir_var_shader_out, glsl_int_type(), "vp");
      vp->data.location = VARYING_SLOT_VIEWPORT;
      nir_store_var(&b, vp, nir_iadd_imm(&b, vid_u, 1), 0x1);
   }
   if (clip_cull_count > 0) {
      b.shader->info.clip_distance_array_size = clip_cull_count;
      nir_variable *cd = nir_variable_create(b.shader, nir_var_shader_out,
                                             glsl_array_type(glsl_float_type(), clip_cull_count, 0), "clip_dist");
      cd->data.location = VARYING_SLOT_CLIP_DIST0;
      cd->data.compact = true;
      nir_deref_instr *deref = nir_build_deref_var(&b, cd);
      for (unsigned c = 0; c < clip_cull_count; c++) {
         nir_def *val = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, vaddr, 600 + c * 4), .align_mul = 4);
         nir_store_deref(&b, nir_build_deref_array_imm(&b, deref, c), val, 0x1);
      }
   }
   if (write_psr) {
      nir_variable *psr = nir_variable_create(b.shader, nir_var_shader_out, glsl_uint_type(), "psr");
      psr->data.location = VARYING_SLOT_PRIMITIVE_SHADING_RATE;
      nir_def *raw_rate =
         nir_bcsel(&b, nir_ieq_imm(&b, nir_iand_imm(&b, vid_u, 1), 0), nir_imm_int(&b, 5), nir_imm_int(&b, 4));
      nir_store_var(&b, psr, raw_rate, 0x1);
   }

   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));
   return b.shader;
}

static nir_shader *
build_fs_with_vars(const nir_shader_compiler_options *opts, unsigned num_smooth, unsigned num_flat1,
                   unsigned clip_cull_count, bool use_bary_coord, const char *name)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, opts, "%s", name);
   set_test_wave64(b.shader);

   nir_def *acc = nir_imm_vec4(&b, 0.0f, 0.0f, 0.0f, 1.0f);
   unsigned slot = 0;
   for (unsigned i = 0; i < num_smooth; i++, slot++) {
      char vname[32];
      snprintf(vname, sizeof(vname), "fs_smooth_%u", slot);
      nir_variable *v = nir_variable_create(b.shader, nir_var_shader_in, glsl_vec4_type(), vname);
      v->data.location = VARYING_SLOT_VAR0 + slot;
      v->data.interpolation = INTERP_MODE_SMOOTH;
      nir_def *val = nir_load_var(&b, v);
      acc = nir_fadd(&b, acc, nir_fmul(&b, val, val));
   }
   for (unsigned i = 0; i < num_flat1; i++, slot++) {
      char vname[32];
      snprintf(vname, sizeof(vname), "fs_flat_%u", slot);
      nir_variable *v = nir_variable_create(b.shader, nir_var_shader_in, glsl_uint_type(), vname);
      v->data.location = VARYING_SLOT_VAR0 + slot;
      v->data.interpolation = INTERP_MODE_FLAT;
      nir_def *fv = nir_u2f32(&b, nir_load_var(&b, v));
      acc = nir_fadd(&b, acc, nir_fmul(&b, acc, nir_vec4(&b, fv, fv, fv, fv)));
   }
   if (clip_cull_count > 0) {
      b.shader->info.clip_distance_array_size = clip_cull_count;
      nir_variable *cd = nir_variable_create(b.shader, nir_var_shader_in,
                                             glsl_array_type(glsl_float_type(), clip_cull_count, 0), "fs_clip_dist");
      cd->data.location = VARYING_SLOT_CLIP_DIST0;
      cd->data.compact = true;
      nir_deref_instr *deref = nir_build_deref_var(&b, cd);
      for (unsigned c = 0; c < clip_cull_count; c++) {
         nir_def *v = nir_load_deref(&b, nir_build_deref_array_imm(&b, deref, c));
         nir_def *v2 = nir_fmul(&b, v, v);
         acc = nir_fadd(&b, acc, nir_vec4(&b, v2, v2, v2, v2));
      }
   }
   if (use_bary_coord) {
      nir_def *bc = nir_load_barycentric_coord_pixel(&b, 32, .interp_mode = INTERP_MODE_SMOOTH);
      acc = nir_fadd(&b, acc, nir_vec4(&b, nir_channel(&b, bc, 0), nir_channel(&b, bc, 1), nir_channel(&b, bc, 2),
                                       nir_imm_float(&b, 0.0f)));
   }

   nir_variable *out = nir_variable_create(b.shader, nir_var_shader_out, glsl_vec4_type(), "out_color");
   out->data.location = FRAG_RESULT_DATA0;
   nir_store_var(&b, out, acc, 0xf);
   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));
   return b.shader;
}

static bool
nir_has_export_target(const nir_shader *nir, unsigned target)
{
   nir_foreach_function_impl (impl, nir) {
      nir_foreach_block (block, impl) {
         nir_foreach_instr (instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_export_amd && nir_intrinsic_target(intr) == target)
               return true;
         }
      }
   }
   return false;
}

static void
test_tier2_psr_producer_consumer_and_counterexamples(void)
{
   struct radeon_info gpu;
   struct radv_compiler_info ci;
   init_bc250_test_compiler_info(&gpu, &ci, true);

   /* 1. Producer VS writing VARYING_SLOT_PRIMITIVE_SHADING_RATE + Consumer FS (DEDICATED route,
    *    since 0 flat32 slots exist): verify NO USE_VTX_VRS_RATE, NO POS1 PSR export, NO IDX0 2-comp,
    *    raw 4-bit rate exported via flat PARAM, and consumer FS compiles cleanly through NIR + ACO. */
   for (unsigned use_ngg = 0; use_ngg < 2; use_ngg++) {
      ci.key.use_ngg = use_ngg;

      struct radv_graphics_state_key gfx_state;
      init_test_gfx_state(&ci, false, true, &gfx_state);

      struct radv_shader_stage stages[MESA_VULKAN_SHADER_STAGES];
      memset(stages, 0, sizeof(stages));
      for (unsigned i = 0; i < MESA_VULKAN_SHADER_STAGES; i++) {
         stages[i].stage = MESA_SHADER_NONE;
         stages[i].next_stage = MESA_SHADER_NONE;
      }
      stages[MESA_SHADER_VERTEX].stage = MESA_SHADER_VERTEX;
      stages[MESA_SHADER_VERTEX].nir =
         build_vs_with_vars(&ci.nir_options[MESA_SHADER_VERTEX], 1, 0, true, false, 0, "psr_ded_vs");
      stages[MESA_SHADER_FRAGMENT].stage = MESA_SHADER_FRAGMENT;
      stages[MESA_SHADER_FRAGMENT].nir =
         build_fs_with_vars(&ci.nir_options[MESA_SHADER_FRAGMENT], 1, 0, 0, false, "psr_ded_fs");

      struct radv_shader_binary *binaries[MESA_VULKAN_SHADER_STAGES] = {NULL};
      struct radv_shader_debug_info debug[MESA_VULKAN_SHADER_STAGES] = {0};
      struct radv_shader_binary *gs_copy_binary = NULL;
      struct radv_shader_debug_info gs_copy_debug = {0};

      VkResult res = radv_graphics_shaders_compile(&ci, stages, &gfx_state, false, false, debug, binaries,
                                                   &gs_copy_debug, &gs_copy_binary);
      CHECK(res == VK_SUCCESS);
      CHECK(binaries[MESA_SHADER_VERTEX] != NULL);
      CHECK(binaries[MESA_SHADER_FRAGMENT] != NULL);

      const struct radv_shader_info *vs_info = &binaries[MESA_SHADER_VERTEX]->info;
      CHECK(vs_info->outinfo.writes_primitive_shading_rate);
      CHECK(vs_info->outinfo.bc250_psr_route == RADV_RATE_DEDICATED);
      const unsigned psr_param = vs_info->outinfo.vs_output_param_offset[VARYING_SLOT_PRIMITIVE_SHADING_RATE];
      CHECK(psr_param <= AC_EXP_PARAM_OFFSET_31);
      CHECK(vs_info->outinfo.param_exports == 2); /* VAR0 + PSR */

      CHECK(nir_has_export_target(stages[MESA_SHADER_VERTEX].nir, V_008DFC_SQ_EXP_POS));
      CHECK(!nir_has_export_target(stages[MESA_SHADER_VERTEX].nir, V_008DFC_SQ_EXP_POS + 1));
      CHECK(nir_has_export_target(stages[MESA_SHADER_VERTEX].nir, V_008DFC_SQ_EXP_PARAM + psr_param));

      struct radv_physical_device pdev;
      memset(&pdev, 0, sizeof(pdev));
      pdev.info = gpu;
      pdev.bc250_sw_vrs = true;
      pdev.bc250_sw_vrs_tier2 = true;
      struct radv_device fake_dev;
      memset(&fake_dev, 0, sizeof(fake_dev));
      fake_dev.vk.physical = &pdev.vk;
      fake_dev.compiler_info = ci;

      struct radv_shader fake_vs;
      memset(&fake_vs, 0, sizeof(fake_vs));
      fake_vs.info = *vs_info;
      if (use_ngg) {
         radv_precompute_registers_hw_ngg(&fake_dev, &fake_vs);
         CHECK(G_028708_IDX0_EXPORT_FORMAT(fake_vs.regs.ngg.spi_shader_idx_format) == V_028708_SPI_SHADER_1COMP);
      } else {
         radv_precompute_registers_hw_vs(&fake_dev, &fake_vs);
      }
      CHECK(G_02881C_USE_VTX_VRS_RATE(fake_vs.regs.pa_cl_vs_out_cntl) == 0);
      CHECK(G_02881C_VS_OUT_MISC_VEC_ENA(fake_vs.regs.pa_cl_vs_out_cntl) == 0);
      CHECK(G_02870C_POS1_EXPORT_FORMAT(fake_vs.regs.spi_shader_pos_format) == V_02870C_SPI_SHADER_NONE);
      radv_precompute_vgt_ps_inputs(&pdev, &fake_vs);
      CHECK(fake_vs.regs.ps_inputs.exported_mask & VARYING_BIT_PRIMITIVE_SHADING_RATE);
      CHECK(G_028644_OFFSET(fake_vs.regs.ps_inputs.offset[VARYING_SLOT_PRIMITIVE_SHADING_RATE]) == psr_param);

      CHECK(stages[MESA_SHADER_FRAGMENT].bc250_sw_vrs_nir != NULL);
      struct radv_bc250_sw_vrs_compile_input lazy_in;
      memset(&lazy_in, 0, sizeof(lazy_in));
      lazy_in.serialized_nir = stages[MESA_SHADER_FRAGMENT].bc250_sw_vrs_nir;
      lazy_in.serialized_nir_size = stages[MESA_SHADER_FRAGMENT].bc250_sw_vrs_nir_size;
      lazy_in.stage_key = stages[MESA_SHADER_FRAGMENT].key;
      lazy_in.layout = stages[MESA_SHADER_FRAGMENT].layout;
      lazy_in.gfx_state = gfx_state;
      lazy_in.gfx_state.vrs_may_be_enabled = true;
      lazy_in.gfx_state.bc250_sw_vrs_lazy = false;
      lazy_in.rate_route = RADV_RATE_DEDICATED;

      struct radv_shader_debug_info lazy_debug = {0};
      bool declined_benign = true;
      struct radv_shader_binary *ded_fs =
         radv_compile_bc250_sw_vrs_fs_binary(&ci, &lazy_in, &lazy_debug, &declined_benign);
      CHECK(ded_fs != NULL);
      CHECK(!declined_benign);
      if (ded_fs) {
         CHECK(ded_fs->info.ps.uses_bc250_sw_vrs);
         CHECK(ded_fs->info.ps.prim_shading_rate_input);
         CHECK(ded_fs->info.ps.bc250_psr_route == RADV_RATE_DEDICATED);
         CHECK(ded_fs->info.ps.num_inputs == 2);
         CHECK(binary_has_gfx10_exec_wqm(ded_fs));

         struct radv_shader fake_fs;
         memset(&fake_fs, 0, sizeof(fake_fs));
         fake_fs.info = ded_fs->info;
         radv_precompute_registers_hw_fs(&fake_dev, &fake_fs);
         CHECK(fake_fs.regs.ps.inputs.num == 2);
         CHECK(fake_fs.regs.ps.inputs.slot[0] == VARYING_SLOT_VAR0);
         CHECK(fake_fs.regs.ps.inputs.slot[1] == VARYING_SLOT_PRIMITIVE_SHADING_RATE);
         CHECK(G_028644_FLAT_SHADE(fake_fs.regs.ps.inputs.cntl[1]) == 1);
         free(ded_fs);
      }

      /* Reject RADV_RATE_UNRESOLVED and Tier 1 non-zero route (hard errors, not benign declines). */
      lazy_in.rate_route = RADV_RATE_UNRESOLVED;
      declined_benign = true;
      CHECK(radv_compile_bc250_sw_vrs_fs_binary(&ci, &lazy_in, &lazy_debug, &declined_benign) == NULL);
      CHECK(!declined_benign);
      struct radv_compiler_info tier1_ci = ci;
      tier1_ci.bc250x.sw_vrs_tier2 = 0;
      lazy_in.rate_route = RADV_RATE_DEDICATED;
      declined_benign = true;
      CHECK(radv_compile_bc250_sw_vrs_fs_binary(&tier1_ci, &lazy_in, &lazy_debug, &declined_benign) == NULL);
      CHECK(!declined_benign);

      free(binaries[MESA_SHADER_VERTEX]);
      free(binaries[MESA_SHADER_FRAGMENT]);
      free(stages[MESA_SHADER_FRAGMENT].bc250_sw_vrs_nir);
      ralloc_free(stages[MESA_SHADER_VERTEX].nir);
      ralloc_free(stages[MESA_SHADER_FRAGMENT].nir);
   }

   /* 2. Priority 1 (PACKED_FLAT32): 1 smooth + 1 flat32 1-comp + PSR (< 32 PARAMs) STILL packs
    *    into VAR1.y (saving an entire PARAM slot) AND 31 smooth + 1 flat32 1-comp + PSR packs
    *    into VAR31.y at 32 PARAMs. */
   for (unsigned n_smooth = 1; n_smooth <= 31; n_smooth += 30) {
      ci.key.use_ngg = 1;
      struct radv_graphics_state_key gfx_state;
      init_test_gfx_state(&ci, true, false, &gfx_state);

      struct radv_shader_stage stages[MESA_VULKAN_SHADER_STAGES];
      memset(stages, 0, sizeof(stages));
      for (unsigned i = 0; i < MESA_VULKAN_SHADER_STAGES; i++) {
         stages[i].stage = MESA_SHADER_NONE;
         stages[i].next_stage = MESA_SHADER_NONE;
      }
      stages[MESA_SHADER_VERTEX].stage = MESA_SHADER_VERTEX;
      stages[MESA_SHADER_VERTEX].nir =
         build_vs_with_vars(&ci.nir_options[MESA_SHADER_VERTEX], n_smooth, 1, true, false, 0, "psr_pack_vs");
      stages[MESA_SHADER_FRAGMENT].stage = MESA_SHADER_FRAGMENT;
      stages[MESA_SHADER_FRAGMENT].nir =
         build_fs_with_vars(&ci.nir_options[MESA_SHADER_FRAGMENT], n_smooth, 1, 0, false, "psr_pack_fs");

      struct radv_shader_binary *binaries[MESA_VULKAN_SHADER_STAGES] = {NULL};
      struct radv_shader_debug_info debug[MESA_VULKAN_SHADER_STAGES] = {0};
      struct radv_shader_binary *gs_copy_binary = NULL;
      struct radv_shader_debug_info gs_copy_debug = {0};

      VkResult res = radv_graphics_shaders_compile(&ci, stages, &gfx_state, false, false, debug, binaries,
                                                   &gs_copy_debug, &gs_copy_binary);
      CHECK(res == VK_SUCCESS);
      if (binaries[MESA_SHADER_VERTEX] && binaries[MESA_SHADER_FRAGMENT]) {
         const uint16_t expected_route = (uint16_t)(RADV_RATE_PACKED + 4 * (VARYING_SLOT_VAR0 + n_smooth) + 1);
         CHECK(binaries[MESA_SHADER_VERTEX]->info.outinfo.writes_primitive_shading_rate);
         CHECK(binaries[MESA_SHADER_VERTEX]->info.outinfo.bc250_psr_route == expected_route);
         CHECK(binaries[MESA_SHADER_VERTEX]->info.outinfo.param_exports == n_smooth + 1);
         CHECK(binaries[MESA_SHADER_FRAGMENT]->info.ps.uses_bc250_sw_vrs);
         CHECK(binaries[MESA_SHADER_FRAGMENT]->info.ps.bc250_psr_route == expected_route);
         CHECK(binaries[MESA_SHADER_FRAGMENT]->info.ps.num_inputs == n_smooth + 1);
         CHECK(!binaries[MESA_SHADER_FRAGMENT]->info.ps.prim_shading_rate_input);
      }
      free(binaries[MESA_SHADER_VERTEX]);
      free(binaries[MESA_SHADER_FRAGMENT]);
      ralloc_free(stages[MESA_SHADER_VERTEX].nir);
      ralloc_free(stages[MESA_SHADER_FRAGMENT].nir);
   }

   /* 3. CE2: 30x float4 smooth + LAYER + unread VIEWPORT + SV_ShadingRate.
    *    Passes via Commit 1 phantom LAYER/VIEWPORT elimination (30 PARAMs < 32) + DEDICATED. */
   {
      ci.key.use_ngg = 1;
      struct radv_graphics_state_key gfx_state;
      init_test_gfx_state(&ci, true, false, &gfx_state);

      struct radv_shader_stage stages[MESA_VULKAN_SHADER_STAGES];
      memset(stages, 0, sizeof(stages));
      for (unsigned i = 0; i < MESA_VULKAN_SHADER_STAGES; i++) {
         stages[i].stage = MESA_SHADER_NONE;
         stages[i].next_stage = MESA_SHADER_NONE;
      }
      stages[MESA_SHADER_VERTEX].stage = MESA_SHADER_VERTEX;
      stages[MESA_SHADER_VERTEX].nir =
         build_vs_with_vars(&ci.nir_options[MESA_SHADER_VERTEX], 30, 0, true, true, 0, "psr_ce2_vs");
      stages[MESA_SHADER_FRAGMENT].stage = MESA_SHADER_FRAGMENT;
      stages[MESA_SHADER_FRAGMENT].nir =
         build_fs_with_vars(&ci.nir_options[MESA_SHADER_FRAGMENT], 30, 0, 0, false, "psr_ce2_fs");

      struct radv_shader_binary *binaries[MESA_VULKAN_SHADER_STAGES] = {NULL};
      struct radv_shader_debug_info debug[MESA_VULKAN_SHADER_STAGES] = {0};
      struct radv_shader_binary *gs_copy_binary = NULL;
      struct radv_shader_debug_info gs_copy_debug = {0};

      VkResult res = radv_graphics_shaders_compile(&ci, stages, &gfx_state, false, false, debug, binaries,
                                                   &gs_copy_debug, &gs_copy_binary);
      CHECK(res == VK_SUCCESS);
      if (binaries[MESA_SHADER_VERTEX] && binaries[MESA_SHADER_FRAGMENT]) {
         CHECK(binaries[MESA_SHADER_VERTEX]->info.outinfo.writes_layer);
         CHECK(binaries[MESA_SHADER_VERTEX]->info.outinfo.writes_viewport_index);
         CHECK(binaries[MESA_SHADER_VERTEX]->info.outinfo.writes_primitive_shading_rate);
         CHECK(binaries[MESA_SHADER_VERTEX]->info.outinfo.bc250_psr_route == RADV_RATE_DEDICATED);
         CHECK(binaries[MESA_SHADER_VERTEX]->info.outinfo.param_exports == 31);
         CHECK(binaries[MESA_SHADER_FRAGMENT]->info.ps.prim_shading_rate_input);
         CHECK(binaries[MESA_SHADER_FRAGMENT]->info.ps.num_inputs == 31);
      }
      free(binaries[MESA_SHADER_VERTEX]);
      free(binaries[MESA_SHADER_FRAGMENT]);
      ralloc_free(stages[MESA_SHADER_VERTEX].nir);
      ralloc_free(stages[MESA_SHADER_FRAGMENT].nir);
   }

   /* 4. CE3: 29x float4 smooth + SV_Position + SV_ShadingRate + SV_Barycentrics.
    *    Rate routing runs AFTER radv_bc250_link_bary_rotation so bary_ref_slots (+2 PARAMs)
    *    succeeds, and SV_ShadingRate packs into bary flat_slot.z (0 extra PARAMs, FLAT_SHADE=1). */
   {
      ci.key.use_ngg = 1;
      struct radv_graphics_state_key gfx_state;
      init_test_gfx_state(&ci, true, false, &gfx_state);

      struct radv_shader_stage stages[MESA_VULKAN_SHADER_STAGES];
      memset(stages, 0, sizeof(stages));
      for (unsigned i = 0; i < MESA_VULKAN_SHADER_STAGES; i++) {
         stages[i].stage = MESA_SHADER_NONE;
         stages[i].next_stage = MESA_SHADER_NONE;
      }
      stages[MESA_SHADER_VERTEX].stage = MESA_SHADER_VERTEX;
      stages[MESA_SHADER_VERTEX].nir =
         build_vs_with_vars(&ci.nir_options[MESA_SHADER_VERTEX], 29, 0, true, false, 0, "psr_ce3_vs");
      stages[MESA_SHADER_FRAGMENT].stage = MESA_SHADER_FRAGMENT;
      stages[MESA_SHADER_FRAGMENT].nir =
         build_fs_with_vars(&ci.nir_options[MESA_SHADER_FRAGMENT], 29, 0, 0, true, "psr_ce3_fs");

      struct radv_shader_binary *binaries[MESA_VULKAN_SHADER_STAGES] = {NULL};
      struct radv_shader_debug_info debug[MESA_VULKAN_SHADER_STAGES] = {0};
      struct radv_shader_binary *gs_copy_binary = NULL;
      struct radv_shader_debug_info gs_copy_debug = {0};

      VkResult res = radv_graphics_shaders_compile(&ci, stages, &gfx_state, false, false, debug, binaries,
                                                   &gs_copy_debug, &gs_copy_binary);
      CHECK(res == VK_SUCCESS);
      CHECK(stages[MESA_SHADER_VERTEX].bc250_bary_raw_slot >= VARYING_SLOT_VAR0);
      CHECK(stages[MESA_SHADER_VERTEX].bc250_bary_flat_slot >= VARYING_SLOT_VAR0);
      if (binaries[MESA_SHADER_VERTEX] && binaries[MESA_SHADER_FRAGMENT]) {
         const uint16_t expected_bary_z =
            (uint16_t)(RADV_RATE_PACKED + 4 * (unsigned)stages[MESA_SHADER_VERTEX].bc250_bary_flat_slot + 2);
         CHECK(binaries[MESA_SHADER_VERTEX]->info.outinfo.writes_primitive_shading_rate);
         CHECK(binaries[MESA_SHADER_VERTEX]->info.outinfo.bc250_psr_route == expected_bary_z);
         CHECK(binaries[MESA_SHADER_VERTEX]->info.outinfo.param_exports == 31); /* 29 smooth + 2 bary_ref */
         CHECK(binaries[MESA_SHADER_FRAGMENT]->info.ps.uses_bc250_sw_vrs);
         CHECK(binaries[MESA_SHADER_FRAGMENT]->info.ps.bc250_psr_route == expected_bary_z);
         CHECK(binaries[MESA_SHADER_FRAGMENT]->info.ps.num_inputs == 31);
      }
      free(binaries[MESA_SHADER_VERTEX]);
      free(binaries[MESA_SHADER_FRAGMENT]);
      ralloc_free(stages[MESA_SHADER_VERTEX].nir);
      ralloc_free(stages[MESA_SHADER_FRAGMENT].nir);
   }

   /* 5. CE1 (known GFX10.1 silicon limit, P0_NOT_PROVOKING_ON_SMOOTH):
    *    30x float4 smooth + CLIP_DIST0 + CLIP_DIST1 = 32 non-flat PARAMs (0 flat32 channels) + PSR.
    *    Must fail closed with VK_ERROR_FEATURE_NOT_PRESENT (NEVER silent 1x1 fallback!). */
   {
      ci.key.use_ngg = 1;
      struct radv_graphics_state_key gfx_state;
      init_test_gfx_state(&ci, false, true, &gfx_state);

      struct radv_shader_stage stages[MESA_VULKAN_SHADER_STAGES];
      memset(stages, 0, sizeof(stages));
      for (unsigned i = 0; i < MESA_VULKAN_SHADER_STAGES; i++) {
         stages[i].stage = MESA_SHADER_NONE;
         stages[i].next_stage = MESA_SHADER_NONE;
      }
      stages[MESA_SHADER_VERTEX].stage = MESA_SHADER_VERTEX;
      stages[MESA_SHADER_VERTEX].nir =
         build_vs_with_vars(&ci.nir_options[MESA_SHADER_VERTEX], 30, 0, true, false, 5, "psr_ce1_vs");
      stages[MESA_SHADER_FRAGMENT].stage = MESA_SHADER_FRAGMENT;
      stages[MESA_SHADER_FRAGMENT].nir =
         build_fs_with_vars(&ci.nir_options[MESA_SHADER_FRAGMENT], 30, 0, 5, false, "psr_ce1_fs");

      struct radv_shader_binary *binaries[MESA_VULKAN_SHADER_STAGES] = {NULL};
      struct radv_shader_debug_info debug[MESA_VULKAN_SHADER_STAGES] = {0};
      struct radv_shader_binary *gs_copy_binary = NULL;
      struct radv_shader_debug_info gs_copy_debug = {0};

      VkResult res = radv_graphics_shaders_compile(&ci, stages, &gfx_state, false, false, debug, binaries,
                                                   &gs_copy_debug, &gs_copy_binary);
      CHECK(res == VK_ERROR_FEATURE_NOT_PRESENT);
      CHECK(binaries[MESA_SHADER_VERTEX] == NULL);
      CHECK(binaries[MESA_SHADER_FRAGMENT] == NULL);
      ralloc_free(stages[MESA_SHADER_VERTEX].nir);
      ralloc_free(stages[MESA_SHADER_FRAGMENT].nir);
   }

   /* 6. GS with bc250_pgp_so_capture or rasterized_stream > 0:
    *    - WITHOUT SV_ShadingRate: compiles cleanly unchanged.
    *    - WITH SV_ShadingRate: fails closed with VK_ERROR_FEATURE_NOT_PRESENT. */
   for (unsigned mode = 0; mode < 2; mode++) {
      for (unsigned write_psr = 0; write_psr < 2; write_psr++) {
         ci.key.use_ngg = (mode == 1) ? 1 : 0; /* pgp_so_capture uses legacy GS; raster_stream>0 uses NGG GS */
         struct radv_graphics_state_key gfx_state;
         init_test_gfx_state(&ci, false, true, &gfx_state);
         if (mode == 0)
            gfx_state.bc250_pgp_so_capture = true;
         else
            gfx_state.rs.rasterized_stream = 1;

         struct radv_shader_stage stages[MESA_VULKAN_SHADER_STAGES];
         memset(stages, 0, sizeof(stages));
         for (unsigned i = 0; i < MESA_VULKAN_SHADER_STAGES; i++) {
            stages[i].stage = MESA_SHADER_NONE;
            stages[i].next_stage = MESA_SHADER_NONE;
         }

         nir_builder vs_b =
            nir_builder_init_simple_shader(MESA_SHADER_VERTEX, &ci.nir_options[MESA_SHADER_VERTEX], "gs_so_vs");
         set_test_wave64(vs_b.shader);
         nir_def *vid = nir_u2f32(&vs_b, nir_load_vertex_id_zero_base(&vs_b));
         nir_variable *vpos = nir_variable_create(vs_b.shader, nir_var_shader_out, glsl_vec4_type(), "vpos");
         vpos->data.location = VARYING_SLOT_POS;
         nir_store_var(&vs_b, vpos, nir_vec4(&vs_b, vid, vid, nir_imm_float(&vs_b, 0.5f), nir_imm_float(&vs_b, 1.0f)),
                       0xf);
         nir_shader_gather_info(vs_b.shader, nir_shader_get_entrypoint(vs_b.shader));

         nir_builder gs_b =
            nir_builder_init_simple_shader(MESA_SHADER_GEOMETRY, &ci.nir_options[MESA_SHADER_GEOMETRY], "gs_so_gs");
         set_test_wave64(gs_b.shader);
         gs_b.shader->info.gs.input_primitive = MESA_PRIM_POINTS;
         gs_b.shader->info.gs.output_primitive = MESA_PRIM_POINTS;
         gs_b.shader->info.gs.vertices_in = 1;
         gs_b.shader->info.gs.vertices_out = 1;
         gs_b.shader->info.gs.invocations = 1;
         gs_b.shader->info.gs.active_stream_mask = (mode == 1) ? 0x3 : 0x1;
         nir_variable *gpos = nir_variable_create(gs_b.shader, nir_var_shader_out, glsl_vec4_type(), "gpos");
         gpos->data.location = VARYING_SLOT_POS;
         gpos->data.stream = (mode == 1) ? 1 : 0;
         nir_store_var(&gs_b, gpos, nir_imm_vec4(&gs_b, 0.0f, 0.0f, 0.5f, 1.0f), 0xf);
         if (write_psr) {
            nir_variable *gpsr = nir_variable_create(gs_b.shader, nir_var_shader_out, glsl_uint_type(), "gpsr");
            gpsr->data.location = VARYING_SLOT_PRIMITIVE_SHADING_RATE;
            gpsr->data.stream = 0;
            nir_store_var(&gs_b, gpsr, nir_imm_int(&gs_b, 5), 0x1);
         }
         nir_emit_vertex(&gs_b, .stream_id = (mode == 1) ? 1 : 0);
         nir_end_primitive(&gs_b, .stream_id = (mode == 1) ? 1 : 0);
         nir_shader_gather_info(gs_b.shader, nir_shader_get_entrypoint(gs_b.shader));

         stages[MESA_SHADER_VERTEX].stage = MESA_SHADER_VERTEX;
         stages[MESA_SHADER_VERTEX].nir = vs_b.shader;
         stages[MESA_SHADER_GEOMETRY].stage = MESA_SHADER_GEOMETRY;
         stages[MESA_SHADER_GEOMETRY].nir = gs_b.shader;
         stages[MESA_SHADER_FRAGMENT].stage = MESA_SHADER_FRAGMENT;
         stages[MESA_SHADER_FRAGMENT].nir =
            build_fs_with_vars(&ci.nir_options[MESA_SHADER_FRAGMENT], 0, 0, 0, false, "gs_so_fs");

         struct radv_shader_binary *binaries[MESA_VULKAN_SHADER_STAGES] = {NULL};
         struct radv_shader_debug_info debug[MESA_VULKAN_SHADER_STAGES] = {0};
         struct radv_shader_binary *gs_copy_binary = NULL;
         struct radv_shader_debug_info gs_copy_debug = {0};

         VkResult res = radv_graphics_shaders_compile(&ci, stages, &gfx_state, false, false, debug, binaries,
                                                      &gs_copy_debug, &gs_copy_binary);
         if (write_psr) {
            CHECK(res == VK_ERROR_FEATURE_NOT_PRESENT);
         } else {
            CHECK(res == VK_SUCCESS);
            CHECK(binaries[MESA_SHADER_GEOMETRY] != NULL);
            CHECK(binaries[MESA_SHADER_FRAGMENT] != NULL);
         }
         for (unsigned i = 0; i < MESA_VULKAN_SHADER_STAGES; i++) {
            free(binaries[i]);
            free(stages[i].bc250_sw_vrs_nir);
            ralloc_free(stages[i].nir);
         }
         free(gs_copy_binary);
      }
   }
}

static void
test_tier2_static_1x1_and_elect_bailout(void)
{
   struct radeon_info gpu;
   struct radv_compiler_info ci;
   init_bc250_test_compiler_info(&gpu, &ci, true);
   ci.key.use_ngg = 1;

   struct radv_physical_device pdev;
   memset(&pdev, 0, sizeof(pdev));
   pdev.info = gpu;
   pdev.bc250_sw_vrs = true;
   pdev.bc250_sw_vrs_tier2 = true;

   struct radv_device fake_dev;
   memset(&fake_dev, 0, sizeof(fake_dev));
   fake_dev.vk.physical = &pdev.vk;
   fake_dev.compiler_info = ci;
   fake_dev.compiler_info.cache_disabled = true;

   struct vk_multisample_state vk_ms_1x = {
      .rasterization_samples = VK_SAMPLE_COUNT_1_BIT,
      .sample_shading_enable = false,
   };
   struct vk_fragment_shading_rate_state vk_fsr_1x1 = {
      .fragment_size = {1, 1},
      .combiner_ops = {VK_FRAGMENT_SHADING_RATE_COMBINER_OP_KEEP_KHR, VK_FRAGMENT_SHADING_RATE_COMBINER_OP_KEEP_KHR},
   };
   struct vk_fragment_shading_rate_state vk_fsr_2x2 = {
      .fragment_size = {2, 2},
      .combiner_ops = {VK_FRAGMENT_SHADING_RATE_COMBINER_OP_REPLACE_KHR,
                       VK_FRAGMENT_SHADING_RATE_COMBINER_OP_KEEP_KHR},
   };
   struct vk_graphics_pipeline_state vk_static_1x1 = {
      .shader_stages = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
      .ms = &vk_ms_1x,
      .fsr = &vk_fsr_1x1,
   };
   struct vk_graphics_pipeline_state vk_static_2x2 = {
      .shader_stages = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
      .ms = &vk_ms_1x,
      .fsr = &vk_fsr_2x2,
   };
   struct vk_graphics_pipeline_state vk_dyn_fsr = {
      .shader_stages = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
      .ms = &vk_ms_1x,
   };
   BITSET_SET(vk_dyn_fsr.dynamic, MESA_VK_DYNAMIC_FSR);

   /* 1. Static-1x1 (vrs_may_be_enabled = false, bc250_sw_vrs_lazy = false) with 32 non-flat
    *    PARAMs (CE1) + VS writing PSR: must SUCCEED with PSR stripped cleanly. */
   {
      struct radv_graphics_state_key gfx_state;
      init_test_gfx_state(&ci, false, false, &gfx_state);
      CHECK(!gfx_state.vrs_may_be_enabled && !gfx_state.bc250_sw_vrs_lazy);

      struct radv_shader_stage stages[MESA_VULKAN_SHADER_STAGES];
      memset(stages, 0, sizeof(stages));
      for (unsigned i = 0; i < MESA_VULKAN_SHADER_STAGES; i++) {
         stages[i].stage = MESA_SHADER_NONE;
         stages[i].next_stage = MESA_SHADER_NONE;
      }
      stages[MESA_SHADER_VERTEX].stage = MESA_SHADER_VERTEX;
      stages[MESA_SHADER_VERTEX].nir =
         build_vs_with_vars(&ci.nir_options[MESA_SHADER_VERTEX], 30, 0, true, false, 5, "s1x1_ce1_vs");
      stages[MESA_SHADER_FRAGMENT].stage = MESA_SHADER_FRAGMENT;
      stages[MESA_SHADER_FRAGMENT].nir =
         build_fs_with_vars(&ci.nir_options[MESA_SHADER_FRAGMENT], 30, 0, 5, false, "s1x1_ce1_fs");

      struct radv_shader_binary *binaries[MESA_VULKAN_SHADER_STAGES] = {NULL};
      struct radv_shader_debug_info debug[MESA_VULKAN_SHADER_STAGES] = {0};
      struct radv_shader_binary *gs_copy_binary = NULL;
      struct radv_shader_debug_info gs_copy_debug = {0};

      VkResult res = radv_graphics_shaders_compile(&ci, stages, &gfx_state, false, false, debug, binaries,
                                                   &gs_copy_debug, &gs_copy_binary);
      CHECK(res == VK_SUCCESS);
      CHECK(binaries[MESA_SHADER_VERTEX] != NULL && binaries[MESA_SHADER_FRAGMENT] != NULL);
      if (binaries[MESA_SHADER_VERTEX] && binaries[MESA_SHADER_FRAGMENT]) {
         CHECK(!binaries[MESA_SHADER_VERTEX]->info.outinfo.writes_primitive_shading_rate);
         CHECK(binaries[MESA_SHADER_VERTEX]->info.outinfo.bc250_psr_route == RADV_RATE_NONE);
         CHECK(binaries[MESA_SHADER_VERTEX]->info.outinfo.param_exports == 32);
         CHECK(!binaries[MESA_SHADER_FRAGMENT]->info.ps.uses_bc250_sw_vrs);

         struct radv_shader fake_vs, fake_fs;
         memset(&fake_vs, 0, sizeof(fake_vs));
         memset(&fake_fs, 0, sizeof(fake_fs));
         fake_vs.info = binaries[MESA_SHADER_VERTEX]->info;
         fake_fs.info = binaries[MESA_SHADER_FRAGMENT]->info;
         struct radv_graphics_pipeline fake_pipe;
         memset(&fake_pipe, 0, sizeof(fake_pipe));
         fake_pipe.last_vgt_api_stage = MESA_SHADER_VERTEX;
         fake_pipe.base.shaders[MESA_SHADER_VERTEX] = &fake_vs;
         fake_pipe.base.shaders[MESA_SHADER_FRAGMENT] = &fake_fs;
         CHECK(radv_bc250_pipeline_link_vrs(&fake_dev, &fake_pipe, &vk_static_1x1, false, false, false) == VK_SUCCESS);
      }
      free(binaries[MESA_SHADER_VERTEX]);
      free(binaries[MESA_SHADER_FRAGMENT]);
      ralloc_free(stages[MESA_SHADER_VERTEX].nir);
      ralloc_free(stages[MESA_SHADER_FRAGMENT].nir);
   }

   /* 2. Static-1x1 with normal DEDICATED (n_flat=0) and PACKED_FLAT32 (n_flat=1) layouts +
    *    VS writing PSR, plus GPL fast-link (!compilation_required, zeroed key) with static-1x1. */
   for (unsigned n_flat = 0; n_flat < 2; n_flat++) {
      struct radv_graphics_state_key gfx_state;
      init_test_gfx_state(&ci, false, false, &gfx_state);

      struct radv_shader_stage stages[MESA_VULKAN_SHADER_STAGES];
      memset(stages, 0, sizeof(stages));
      for (unsigned i = 0; i < MESA_VULKAN_SHADER_STAGES; i++) {
         stages[i].stage = MESA_SHADER_NONE;
         stages[i].next_stage = MESA_SHADER_NONE;
      }
      stages[MESA_SHADER_VERTEX].stage = MESA_SHADER_VERTEX;
      stages[MESA_SHADER_VERTEX].nir =
         build_vs_with_vars(&ci.nir_options[MESA_SHADER_VERTEX], 1, n_flat, true, false, 0, "s1x1_norm_vs");
      stages[MESA_SHADER_FRAGMENT].stage = MESA_SHADER_FRAGMENT;
      stages[MESA_SHADER_FRAGMENT].nir =
         build_fs_with_vars(&ci.nir_options[MESA_SHADER_FRAGMENT], 1, n_flat, 0, false, "s1x1_norm_fs");

      struct radv_shader_binary *binaries[MESA_VULKAN_SHADER_STAGES] = {NULL};
      struct radv_shader_debug_info debug[MESA_VULKAN_SHADER_STAGES] = {0};
      struct radv_shader_binary *gs_copy_binary = NULL;
      struct radv_shader_debug_info gs_copy_debug = {0};

      VkResult res = radv_graphics_shaders_compile(&ci, stages, &gfx_state, false, false, debug, binaries,
                                                   &gs_copy_debug, &gs_copy_binary);
      CHECK(res == VK_SUCCESS);
      if (binaries[MESA_SHADER_VERTEX] && binaries[MESA_SHADER_FRAGMENT]) {
         CHECK(!binaries[MESA_SHADER_VERTEX]->info.outinfo.writes_primitive_shading_rate);
         CHECK(binaries[MESA_SHADER_VERTEX]->info.outinfo.bc250_psr_route == RADV_RATE_NONE);
         CHECK(!binaries[MESA_SHADER_FRAGMENT]->info.ps.uses_bc250_sw_vrs);

         struct radv_shader fake_vs, fake_fs;
         memset(&fake_vs, 0, sizeof(fake_vs));
         memset(&fake_fs, 0, sizeof(fake_fs));
         fake_vs.info = binaries[MESA_SHADER_VERTEX]->info;
         fake_fs.info = binaries[MESA_SHADER_FRAGMENT]->info;
         struct radv_graphics_pipeline fake_pipe;
         memset(&fake_pipe, 0, sizeof(fake_pipe));
         fake_pipe.last_vgt_api_stage = MESA_SHADER_VERTEX;
         fake_pipe.base.shaders[MESA_SHADER_VERTEX] = &fake_vs;
         fake_pipe.base.shaders[MESA_SHADER_FRAGMENT] = &fake_fs;
         CHECK(radv_bc250_pipeline_link_vrs(&fake_dev, &fake_pipe, &vk_static_1x1, false, false, false) == VK_SUCCESS);

         /* Simulate GPL fast-link of a standalone PSR-writing VS with static-1x1 KEEP/KEEP state. */
         fake_vs.info.outinfo.writes_primitive_shading_rate = true;
         fake_vs.info.outinfo.bc250_psr_route =
            n_flat ? (uint16_t)(RADV_RATE_PACKED + 4 * (VARYING_SLOT_VAR0 + 1) + 1) : RADV_RATE_DEDICATED;
         CHECK(radv_bc250_pipeline_link_vrs(&fake_dev, &fake_pipe, &vk_static_1x1, false, false, true) == VK_SUCCESS);
         /* Same GPL fast-link with static 2x2 or dynamic FSR and no lazy NIR must fail closed. */
         CHECK(radv_bc250_pipeline_link_vrs(&fake_dev, &fake_pipe, &vk_static_2x2, false, false, true) ==
               VK_ERROR_FEATURE_NOT_PRESENT);
         CHECK(radv_bc250_pipeline_link_vrs(&fake_dev, &fake_pipe, &vk_dyn_fsr, false, false, true) ==
               VK_ERROR_FEATURE_NOT_PRESENT);
      }
      free(binaries[MESA_SHADER_VERTEX]);
      free(binaries[MESA_SHADER_FRAGMENT]);
      ralloc_free(stages[MESA_SHADER_VERTEX].nir);
      ralloc_free(stages[MESA_SHADER_FRAGMENT].nir);
   }

   /* 3. Monolithic static_vrs == true AND dynamic_fsr == true where FS uses fallback-mode elect
    *    (now lowers cleanly!) OR benign decline via sample_shading_enable: benign decline keeps
    *    fine 1x1 FS and succeeds, while genuine GPL/lazy failures still fail closed. */
   for (unsigned is_dyn = 0; is_dyn < 2; is_dyn++) {
      struct radv_graphics_state_key gfx_state;
      init_test_gfx_state(&ci, !is_dyn, !!is_dyn, &gfx_state);
      CHECK(gfx_state.vrs_may_be_enabled == !is_dyn && gfx_state.bc250_sw_vrs_lazy == !!is_dyn);

      struct radv_shader_stage stages[MESA_VULKAN_SHADER_STAGES];
      memset(stages, 0, sizeof(stages));
      for (unsigned i = 0; i < MESA_VULKAN_SHADER_STAGES; i++) {
         stages[i].stage = MESA_SHADER_NONE;
         stages[i].next_stage = MESA_SHADER_NONE;
      }
      stages[MESA_SHADER_VERTEX].stage = MESA_SHADER_VERTEX;
      stages[MESA_SHADER_VERTEX].nir =
         build_vs_with_vars(&ci.nir_options[MESA_SHADER_VERTEX], 1, 0, true, false, 0, "elect_bail_vs");

      nir_builder fs_b =
         nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, &ci.nir_options[MESA_SHADER_FRAGMENT], "elect_bail_fs");
      set_test_wave64(fs_b.shader);
      nir_variable *fv0 = nir_variable_create(fs_b.shader, nir_var_shader_in, glsl_vec4_type(), "fv0");
      fv0->data.location = VARYING_SLOT_VAR0;
      fv0->data.interpolation = INTERP_MODE_SMOOTH;
      nir_def *v = nir_load_var(&fs_b, fv0);
      /* Non-hoistable derivative (non-speculatable raw BDA load) + wave elect -> lowers cleanly! */
      nir_def *addr = nir_iadd_imm(&fs_b, nir_u2u64(&fs_b, nir_f2u32(&fs_b, nir_channel(&fs_b, v, 0))), 0x20000);
      nir_def *gval = nir_load_global(&fs_b, 1, 32, addr, .align_mul = 4);
      nir_def *dx = nir_ddx(&fs_b, gval);
      nir_def *el = nir_b2f32(&fs_b, nir_elect(&fs_b, 1));
      nir_def *c = nir_fadd(&fs_b, v, nir_vec4(&fs_b, dx, el, dx, el));
      nir_variable *out = nir_variable_create(fs_b.shader, nir_var_shader_out, glsl_vec4_type(), "out_color");
      out->data.location = FRAG_RESULT_DATA0;
      nir_store_var(&fs_b, out, c, 0xf);
      nir_shader_gather_info(fs_b.shader, nir_shader_get_entrypoint(fs_b.shader));
      stages[MESA_SHADER_FRAGMENT].stage = MESA_SHADER_FRAGMENT;
      stages[MESA_SHADER_FRAGMENT].nir = fs_b.shader;

      struct radv_shader_binary *binaries[MESA_VULKAN_SHADER_STAGES] = {NULL};
      struct radv_shader_debug_info debug[MESA_VULKAN_SHADER_STAGES] = {0};
      struct radv_shader_binary *gs_copy_binary = NULL;
      struct radv_shader_debug_info gs_copy_debug = {0};

      VkResult res = radv_graphics_shaders_compile(&ci, stages, &gfx_state, false, false, debug, binaries,
                                                   &gs_copy_debug, &gs_copy_binary);
      CHECK(res == VK_SUCCESS);
      CHECK(binaries[MESA_SHADER_VERTEX] != NULL && binaries[MESA_SHADER_FRAGMENT] != NULL);
      if (binaries[MESA_SHADER_VERTEX] && binaries[MESA_SHADER_FRAGMENT]) {
         CHECK(binaries[MESA_SHADER_VERTEX]->info.outinfo.writes_primitive_shading_rate);
         CHECK(binaries[MESA_SHADER_VERTEX]->info.outinfo.bc250_psr_route == RADV_RATE_DEDICATED);
         CHECK(binaries[MESA_SHADER_FRAGMENT]->info.ps.uses_bc250_sw_vrs == !is_dyn);

         struct radv_shader fake_vs, fake_fs;
         memset(&fake_vs, 0, sizeof(fake_vs));
         memset(&fake_fs, 0, sizeof(fake_fs));
         fake_vs.info = binaries[MESA_SHADER_VERTEX]->info;
         fake_fs.info = binaries[MESA_SHADER_FRAGMENT]->info;
         struct radv_graphics_pipeline fake_pipe;
         memset(&fake_pipe, 0, sizeof(fake_pipe));
         fake_pipe.last_vgt_api_stage = MESA_SHADER_VERTEX;
         fake_pipe.base.shaders[MESA_SHADER_VERTEX] = &fake_vs;
         fake_pipe.base.shaders[MESA_SHADER_FRAGMENT] = &fake_fs;

         if (!is_dyn) {
            CHECK(radv_bc250_pipeline_link_vrs(&fake_dev, &fake_pipe, &vk_static_2x2, false, false, false) ==
                  VK_SUCCESS);
            /* Simulate a fine 1x1 FS whose coarse lowering was declined (monolithic vs GPL). */
            fake_fs.info.ps.uses_bc250_sw_vrs = false;
            CHECK(radv_bc250_pipeline_link_vrs(&fake_dev, &fake_pipe, &vk_static_2x2, false, false, false) ==
                  VK_SUCCESS);
            /* Genuine GPL fast-link without bc250_sw_vrs_lazy still fails closed. */
            CHECK(radv_bc250_pipeline_link_vrs(&fake_dev, &fake_pipe, &vk_static_2x2, false, false, true) ==
                  VK_ERROR_FEATURE_NOT_PRESENT);
            /* Dynamic-VRS lazy link without bc250_sw_vrs_lazy still fails closed. */
            CHECK(radv_bc250_pipeline_link_vrs(&fake_dev, &fake_pipe, &vk_dyn_fsr, false, false, false) ==
                  VK_ERROR_FEATURE_NOT_PRESENT);
         } else {
            CHECK(stages[MESA_SHADER_FRAGMENT].bc250_sw_vrs_nir != NULL);
            struct radv_bc250_sw_vrs_compile_input lazy_in;
            memset(&lazy_in, 0, sizeof(lazy_in));
            lazy_in.serialized_nir = stages[MESA_SHADER_FRAGMENT].bc250_sw_vrs_nir;
            lazy_in.serialized_nir_size = stages[MESA_SHADER_FRAGMENT].bc250_sw_vrs_nir_size;
            lazy_in.stage_key = stages[MESA_SHADER_FRAGMENT].key;
            lazy_in.layout = stages[MESA_SHADER_FRAGMENT].layout;
            lazy_in.gfx_state = gfx_state;
            lazy_in.gfx_state.vrs_may_be_enabled = true;
            lazy_in.gfx_state.bc250_sw_vrs_lazy = false;
            lazy_in.rate_route = RADV_RATE_DEDICATED;

            struct radv_shader_debug_info lazy_dbg = {0};
            bool declined_benign = true;
            struct radv_shader_binary *elect_bin =
               radv_compile_bc250_sw_vrs_fs_binary(&ci, &lazy_in, &lazy_dbg, &declined_benign);
            CHECK(elect_bin != NULL);
            CHECK(!declined_benign);
            if (elect_bin) {
               CHECK(elect_bin->info.ps.uses_bc250_sw_vrs);
               CHECK(binary_has_gfx10_exec_wqm(elect_bin));
               free(elect_bin);
            }

            /* Benign decline via sample_shading_enable on lazy_in keeps fine 1x1 FS and succeeds. */
            lazy_in.gfx_state.ms.sample_shading_enable = true;
            declined_benign = false;
            CHECK(radv_compile_bc250_sw_vrs_fs_binary(&ci, &lazy_in, &lazy_dbg, &declined_benign) == NULL);
            CHECK(declined_benign);

            struct radv_bc250_sw_vrs_lazy lazy;
            memset(&lazy, 0, sizeof(lazy));
            lazy.serialized_nir = stages[MESA_SHADER_FRAGMENT].bc250_sw_vrs_nir;
            lazy.serialized_nir_size = stages[MESA_SHADER_FRAGMENT].bc250_sw_vrs_nir_size;
            lazy.stage_key = stages[MESA_SHADER_FRAGMENT].key;
            lazy.layout = stages[MESA_SHADER_FRAGMENT].layout;
            lazy.gfx_state = lazy_in.gfx_state;
            fake_pipe.bc250_sw_vrs_lazy = &lazy;

            CHECK(radv_bc250_pipeline_link_vrs(&fake_dev, &fake_pipe, &vk_dyn_fsr, false, false, false) == VK_SUCCESS);
            CHECK(fake_pipe.bc250_rate_fs == NULL);

            CHECK(radv_bc250_pipeline_link_vrs(&fake_dev, &fake_pipe, &vk_dyn_fsr, false, false, true) == VK_SUCCESS);
            CHECK(fake_pipe.bc250_rate_fs == NULL);

            /* Hard error: missing NIR in lazy state still fails closed. */
            lazy.serialized_nir = NULL;
            lazy.serialized_nir_size = 0;
            CHECK(radv_bc250_pipeline_link_vrs(&fake_dev, &fake_pipe, &vk_dyn_fsr, false, false, false) ==
                  VK_ERROR_FEATURE_NOT_PRESENT);
         }
      }
      free(binaries[MESA_SHADER_VERTEX]);
      free(binaries[MESA_SHADER_FRAGMENT]);
      free(stages[MESA_SHADER_FRAGMENT].bc250_sw_vrs_nir);
      ralloc_free(stages[MESA_SHADER_VERTEX].nir);
      ralloc_free(stages[MESA_SHADER_FRAGMENT].nir);
   }

   /* 4. Hard failure (num_inputs > 32 when adding DEDICATED PSR input) must NOT be treated as
    *    benign decline and must still fail closed with VK_ERROR_FEATURE_NOT_PRESENT. */
   {
      struct radv_graphics_state_key fs_state;
      init_test_gfx_state(&ci, false, true, &fs_state);
      fs_state.lib_flags = VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_SHADER_BIT_EXT;

      struct radv_shader_stage stages[MESA_VULKAN_SHADER_STAGES];
      memset(stages, 0, sizeof(stages));
      for (unsigned i = 0; i < MESA_VULKAN_SHADER_STAGES; i++) {
         stages[i].stage = MESA_SHADER_NONE;
         stages[i].next_stage = MESA_SHADER_NONE;
      }
      stages[MESA_SHADER_FRAGMENT].stage = MESA_SHADER_FRAGMENT;
      stages[MESA_SHADER_FRAGMENT].nir =
         build_fs_with_vars(&ci.nir_options[MESA_SHADER_FRAGMENT], 30, 0, 5, false, "hard_32in_fs");

      struct radv_shader_binary *binaries[MESA_VULKAN_SHADER_STAGES] = {NULL};
      struct radv_shader_debug_info debug[MESA_VULKAN_SHADER_STAGES] = {0};
      struct radv_shader_binary *gs_copy_binary = NULL;
      struct radv_shader_debug_info gs_copy_debug = {0};

      VkResult res = radv_graphics_shaders_compile(&ci, stages, &fs_state, false, false, debug, binaries,
                                                   &gs_copy_debug, &gs_copy_binary);
      CHECK(res == VK_SUCCESS);
      CHECK(binaries[MESA_SHADER_FRAGMENT] != NULL);
      CHECK(stages[MESA_SHADER_FRAGMENT].bc250_sw_vrs_nir != NULL);
      if (binaries[MESA_SHADER_FRAGMENT] && stages[MESA_SHADER_FRAGMENT].bc250_sw_vrs_nir) {
         CHECK(binaries[MESA_SHADER_FRAGMENT]->info.ps.num_inputs == 32);

         struct radv_bc250_sw_vrs_compile_input lazy_in;
         memset(&lazy_in, 0, sizeof(lazy_in));
         lazy_in.serialized_nir = stages[MESA_SHADER_FRAGMENT].bc250_sw_vrs_nir;
         lazy_in.serialized_nir_size = stages[MESA_SHADER_FRAGMENT].bc250_sw_vrs_nir_size;
         lazy_in.stage_key = stages[MESA_SHADER_FRAGMENT].key;
         lazy_in.layout = stages[MESA_SHADER_FRAGMENT].layout;
         lazy_in.gfx_state = fs_state;
         lazy_in.gfx_state.vrs_may_be_enabled = true;
         lazy_in.gfx_state.bc250_sw_vrs_lazy = false;
         lazy_in.rate_route = RADV_RATE_DEDICATED;

         struct radv_shader_debug_info lazy_dbg = {0};
         bool declined_benign = true;
         CHECK(radv_compile_bc250_sw_vrs_fs_binary(&ci, &lazy_in, &lazy_dbg, &declined_benign) == NULL);
         CHECK(!declined_benign);

         struct radv_shader fake_vs, fake_fs;
         memset(&fake_vs, 0, sizeof(fake_vs));
         memset(&fake_fs, 0, sizeof(fake_fs));
         fake_vs.info.stage = MESA_SHADER_VERTEX;
         fake_vs.info.outinfo.writes_primitive_shading_rate = true;
         fake_vs.info.outinfo.bc250_psr_route = RADV_RATE_DEDICATED;
         fake_fs.info = binaries[MESA_SHADER_FRAGMENT]->info;

         struct radv_bc250_sw_vrs_lazy lazy;
         memset(&lazy, 0, sizeof(lazy));
         lazy.serialized_nir = stages[MESA_SHADER_FRAGMENT].bc250_sw_vrs_nir;
         lazy.serialized_nir_size = stages[MESA_SHADER_FRAGMENT].bc250_sw_vrs_nir_size;
         lazy.stage_key = stages[MESA_SHADER_FRAGMENT].key;
         lazy.layout = stages[MESA_SHADER_FRAGMENT].layout;
         lazy.gfx_state = lazy_in.gfx_state;

         struct radv_graphics_pipeline fake_pipe;
         memset(&fake_pipe, 0, sizeof(fake_pipe));
         fake_pipe.last_vgt_api_stage = MESA_SHADER_VERTEX;
         fake_pipe.base.shaders[MESA_SHADER_VERTEX] = &fake_vs;
         fake_pipe.base.shaders[MESA_SHADER_FRAGMENT] = &fake_fs;
         fake_pipe.bc250_sw_vrs_lazy = &lazy;

         /* Both pre-check (num_inputs == 32) and deep compile check (33 > 32) fail closed. */
         CHECK(radv_bc250_pipeline_link_vrs(&fake_dev, &fake_pipe, &vk_dyn_fsr, false, false, true) ==
               VK_ERROR_FEATURE_NOT_PRESENT);
         fake_fs.info.ps.num_inputs = 31;
         CHECK(radv_bc250_pipeline_link_vrs(&fake_dev, &fake_pipe, &vk_dyn_fsr, false, false, true) ==
               VK_ERROR_FEATURE_NOT_PRESENT);
      }
      free(binaries[MESA_SHADER_FRAGMENT]);
      free(stages[MESA_SHADER_FRAGMENT].bc250_sw_vrs_nir);
      ralloc_free(stages[MESA_SHADER_FRAGMENT].nir);
   }
}

static void
test_tier2_ps_input_slot_order_prim_id_viewport_psr(void)
{
   struct radeon_info gpu;
   struct radv_compiler_info ci;
   init_bc250_test_compiler_info(&gpu, &ci, true);
   ci.key.use_ngg = 1;

   struct radv_physical_device pdev;
   memset(&pdev, 0, sizeof(pdev));
   pdev.info = gpu;
   pdev.bc250_sw_vrs = true;
   pdev.bc250_sw_vrs_tier2 = true;

   struct radv_device fake_dev;
   memset(&fake_dev, 0, sizeof(fake_dev));
   fake_dev.vk.physical = &pdev.vk;
   fake_dev.compiler_info = ci;

   /* Part A: FS reading VAR0 + PRIMITIVE_ID + VIEWPORT + PRIMITIVE_SHADING_RATE.
    * Verify radv_precompute_ps_inputs() matches ac_nir_assign_fs_input_locations() for all slots. */
   {
      struct radv_graphics_state_key gfx_state;
      init_test_gfx_state(&ci, true, false, &gfx_state);

      nir_builder b =
         nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, &ci.nir_options[MESA_SHADER_FRAGMENT], "slot_order_fs");
      set_test_wave64(b.shader);

      nir_variable *v0 = nir_variable_create(b.shader, nir_var_shader_in, glsl_vec4_type(), "v0");
      v0->data.location = VARYING_SLOT_VAR0;
      v0->data.interpolation = INTERP_MODE_SMOOTH;
      nir_variable *pid = nir_variable_create(b.shader, nir_var_shader_in, glsl_uint_type(), "pid");
      pid->data.location = VARYING_SLOT_PRIMITIVE_ID;
      pid->data.interpolation = INTERP_MODE_FLAT;
      nir_variable *vp = nir_variable_create(b.shader, nir_var_shader_in, glsl_uint_type(), "vp");
      vp->data.location = VARYING_SLOT_VIEWPORT;
      vp->data.interpolation = INTERP_MODE_FLAT;

      nir_def *c = nir_load_var(&b, v0);
      nir_def *sum = nir_u2f32(&b, nir_iadd(&b, nir_load_var(&b, pid), nir_load_var(&b, vp)));
      nir_variable *out = nir_variable_create(b.shader, nir_var_shader_out, glsl_vec4_type(), "out_color");
      out->data.location = FRAG_RESULT_DATA0;
      nir_store_var(&b, out, nir_fadd(&b, c, nir_vec4(&b, sum, sum, sum, sum)), 0xf);
      nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));

      radv_nir_lower_io(b.shader);
      CHECK(radv_nir_lower_sw_vrs(b.shader, true, RADV_RATE_DEDICATED, false));
      nir_lower_vars_to_ssa(b.shader);
      nir_opt_dce(b.shader);
      nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));
      ac_nir_assign_fs_input_locations(b.shader);

      struct radv_shader_stage st;
      memset(&st, 0, sizeof(st));
      st.stage = MESA_SHADER_FRAGMENT;
      st.next_stage = MESA_SHADER_NONE;
      st.nir = b.shader;
      radv_nir_shader_info_init(MESA_SHADER_FRAGMENT, MESA_SHADER_NONE, &st.info);
      radv_nir_shader_info_pass(&ci, st.nir, &st.layout, &st.key, &gfx_state, false, &st.info);

      struct radv_shader fake_fs;
      memset(&fake_fs, 0, sizeof(fake_fs));
      fake_fs.info = st.info;
      radv_precompute_registers_hw_fs(&fake_dev, &fake_fs);

      const struct radv_ps_inputs_regs *in = &fake_fs.regs.ps.inputs;
      CHECK(in->num == 4);
      unsigned seen_mask = 0;
      unsigned prim_id_base = 99, viewport_base = 99, psr_base = 99;
      nir_foreach_function_impl (impl, b.shader) {
         nir_foreach_block (block, impl) {
            nir_foreach_instr (instr, block) {
               if (instr->type != nir_instr_type_intrinsic)
                  continue;
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               if (!nir_is_input_load(intr))
                  continue;
               const unsigned loc = nir_intrinsic_io_semantics(intr).location;
               const unsigned base = nir_intrinsic_base(intr);
               CHECK(base < in->num);
               if (base < in->num)
                  CHECK(in->slot[base] == loc);
               if (loc == VARYING_SLOT_VAR0)
                  seen_mask |= 1u;
               else if (loc == VARYING_SLOT_PRIMITIVE_ID) {
                  seen_mask |= 2u;
                  prim_id_base = base;
               } else if (loc == VARYING_SLOT_VIEWPORT) {
                  seen_mask |= 4u;
                  viewport_base = base;
               } else if (loc == VARYING_SLOT_PRIMITIVE_SHADING_RATE) {
                  seen_mask |= 8u;
                  psr_base = base;
               }
            }
         }
      }
      CHECK(seen_mask == 0xfu);
      CHECK(prim_id_base < viewport_base && viewport_base < psr_base);
      CHECK(in->prim_id_index == prim_id_base);
      CHECK(in->viewport_index == viewport_base);
      ralloc_free(b.shader);
   }

   /* Part B: Standalone GPL pre-raster VS packing PSR into PRIMITIVE_ID.y linked with a
    * VIEWPORT-reading FS: verify PRIMITIVE_ID (21) precedes VIEWPORT (23) in SPI_PS_INPUT_CNTL. */
   {
      struct radv_graphics_state_key vs_state;
      init_test_gfx_state(&ci, false, true, &vs_state);
      vs_state.lib_flags = VK_GRAPHICS_PIPELINE_LIBRARY_PRE_RASTERIZATION_SHADERS_BIT_EXT;

      struct radv_shader_stage vs_stages[MESA_VULKAN_SHADER_STAGES];
      memset(vs_stages, 0, sizeof(vs_stages));
      for (unsigned i = 0; i < MESA_VULKAN_SHADER_STAGES; i++) {
         vs_stages[i].stage = MESA_SHADER_NONE;
         vs_stages[i].next_stage = MESA_SHADER_NONE;
      }
      vs_stages[MESA_SHADER_VERTEX].stage = MESA_SHADER_VERTEX;
      vs_stages[MESA_SHADER_VERTEX].nir =
         build_vs_with_vars(&ci.nir_options[MESA_SHADER_VERTEX], 1, 0, true, true, 0, "gpl_pid_vs");

      struct radv_shader_binary *vs_bins[MESA_VULKAN_SHADER_STAGES] = {NULL};
      struct radv_shader_debug_info vs_dbg[MESA_VULKAN_SHADER_STAGES] = {0};
      struct radv_shader_binary *gs_copy = NULL;
      struct radv_shader_debug_info gs_dbg = {0};

      CHECK(radv_graphics_shaders_compile(&ci, vs_stages, &vs_state, false, false, vs_dbg, vs_bins, &gs_dbg,
                                          &gs_copy) == VK_SUCCESS);
      CHECK(vs_bins[MESA_SHADER_VERTEX] != NULL);
      const uint16_t expected_pid_y = (uint16_t)(RADV_RATE_PACKED + 4 * VARYING_SLOT_PRIMITIVE_ID + 1);
      if (vs_bins[MESA_SHADER_VERTEX])
         CHECK(vs_bins[MESA_SHADER_VERTEX]->info.outinfo.bc250_psr_route == expected_pid_y);

      struct radv_graphics_state_key fs_state;
      init_test_gfx_state(&ci, false, true, &fs_state);
      fs_state.lib_flags = VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_SHADER_BIT_EXT;

      struct radv_shader_stage fs_stages[MESA_VULKAN_SHADER_STAGES];
      memset(fs_stages, 0, sizeof(fs_stages));
      for (unsigned i = 0; i < MESA_VULKAN_SHADER_STAGES; i++) {
         fs_stages[i].stage = MESA_SHADER_NONE;
         fs_stages[i].next_stage = MESA_SHADER_NONE;
      }
      nir_builder fs_b =
         nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, &ci.nir_options[MESA_SHADER_FRAGMENT], "gpl_vp_fs");
      set_test_wave64(fs_b.shader);
      nir_variable *fv0 = nir_variable_create(fs_b.shader, nir_var_shader_in, glsl_vec4_type(), "fv0");
      fv0->data.location = VARYING_SLOT_VAR0;
      fv0->data.interpolation = INTERP_MODE_SMOOTH;
      nir_variable *fvp = nir_variable_create(fs_b.shader, nir_var_shader_in, glsl_uint_type(), "fvp");
      fvp->data.location = VARYING_SLOT_VIEWPORT;
      fvp->data.interpolation = INTERP_MODE_FLAT;
      nir_def *vf = nir_u2f32(&fs_b, nir_load_var(&fs_b, fvp));
      nir_def *c = nir_fadd(&fs_b, nir_load_var(&fs_b, fv0), nir_vec4(&fs_b, vf, vf, vf, vf));
      nir_variable *out = nir_variable_create(fs_b.shader, nir_var_shader_out, glsl_vec4_type(), "out_color");
      out->data.location = FRAG_RESULT_DATA0;
      nir_store_var(&fs_b, out, c, 0xf);
      nir_shader_gather_info(fs_b.shader, nir_shader_get_entrypoint(fs_b.shader));
      fs_stages[MESA_SHADER_FRAGMENT].stage = MESA_SHADER_FRAGMENT;
      fs_stages[MESA_SHADER_FRAGMENT].nir = fs_b.shader;

      struct radv_shader_binary *fs_bins[MESA_VULKAN_SHADER_STAGES] = {NULL};
      struct radv_shader_debug_info fs_dbg[MESA_VULKAN_SHADER_STAGES] = {0};
      CHECK(radv_graphics_shaders_compile(&ci, fs_stages, &fs_state, false, false, fs_dbg, fs_bins, &gs_dbg,
                                          &gs_copy) == VK_SUCCESS);
      CHECK(fs_stages[MESA_SHADER_FRAGMENT].bc250_sw_vrs_nir != NULL);

      struct radv_bc250_sw_vrs_compile_input lazy_in;
      memset(&lazy_in, 0, sizeof(lazy_in));
      lazy_in.serialized_nir = fs_stages[MESA_SHADER_FRAGMENT].bc250_sw_vrs_nir;
      lazy_in.serialized_nir_size = fs_stages[MESA_SHADER_FRAGMENT].bc250_sw_vrs_nir_size;
      lazy_in.stage_key = fs_stages[MESA_SHADER_FRAGMENT].key;
      lazy_in.layout = fs_stages[MESA_SHADER_FRAGMENT].layout;
      lazy_in.gfx_state = fs_state;
      lazy_in.gfx_state.vrs_may_be_enabled = true;
      lazy_in.gfx_state.bc250_sw_vrs_lazy = false;
      lazy_in.rate_route = expected_pid_y;

      struct radv_shader_debug_info spec_dbg = {0};
      bool spec_declined = true;
      struct radv_shader_binary *spec_fs =
         radv_compile_bc250_sw_vrs_fs_binary(&ci, &lazy_in, &spec_dbg, &spec_declined);
      CHECK(spec_fs != NULL);
      CHECK(!spec_declined);
      if (spec_fs) {
         CHECK(spec_fs->info.ps.prim_id_input);
         CHECK(spec_fs->info.ps.viewport_index_input);
         CHECK(!spec_fs->info.ps.prim_shading_rate_input);

         struct radv_shader fake_fs;
         memset(&fake_fs, 0, sizeof(fake_fs));
         fake_fs.info = spec_fs->info;
         radv_precompute_registers_hw_fs(&fake_dev, &fake_fs);
         const struct radv_ps_inputs_regs *in = &fake_fs.regs.ps.inputs;
         CHECK(in->num == 3);
         CHECK(in->slot[0] == VARYING_SLOT_VAR0);
         CHECK(in->slot[1] == VARYING_SLOT_PRIMITIVE_ID);
         CHECK(in->slot[2] == VARYING_SLOT_VIEWPORT);
         CHECK(in->prim_id_index == 1);
         CHECK(in->viewport_index == 2);
         free(spec_fs);
      }

      free(vs_bins[MESA_SHADER_VERTEX]);
      free(fs_bins[MESA_SHADER_FRAGMENT]);
      free(fs_stages[MESA_SHADER_FRAGMENT].bc250_sw_vrs_nir);
      ralloc_free(vs_stages[MESA_SHADER_VERTEX].nir);
      ralloc_free(fs_stages[MESA_SHADER_FRAGMENT].nir);
   }
}

static void
test_ps_input_slot_order_prim_id_before_viewport(void)
{
   /* Standalone regression test: an FS reading BOTH VARYING_SLOT_PRIMITIVE_ID (21) and
    * VARYING_SLOT_VIEWPORT (23) gets driver_location(PRIMITIVE_ID) < driver_location(VIEWPORT)
    * from ac_nir_assign_fs_input_locations(). radv_precompute_ps_inputs() must emit them in
    * that exact slot order regardless of SW-VRS Tier 2. */
   struct radeon_info gpu;
   struct radv_compiler_info ci;
   init_bc250_test_compiler_info(&gpu, &ci, false);

   nir_builder b =
      nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, &ci.nir_options[MESA_SHADER_FRAGMENT], "pid_vp_order_fs");
   nir_variable *v0 = nir_variable_create(b.shader, nir_var_shader_in, glsl_vec4_type(), "v0");
   v0->data.location = VARYING_SLOT_VAR0;
   v0->data.interpolation = INTERP_MODE_SMOOTH;
   nir_variable *pid = nir_variable_create(b.shader, nir_var_shader_in, glsl_uint_type(), "pid");
   pid->data.location = VARYING_SLOT_PRIMITIVE_ID;
   pid->data.interpolation = INTERP_MODE_FLAT;
   nir_variable *vp = nir_variable_create(b.shader, nir_var_shader_in, glsl_uint_type(), "vp");
   vp->data.location = VARYING_SLOT_VIEWPORT;
   vp->data.interpolation = INTERP_MODE_FLAT;

   nir_def *sum = nir_fadd(&b, nir_channel(&b, nir_load_var(&b, v0), 0),
                           nir_u2f32(&b, nir_iadd(&b, nir_load_var(&b, pid), nir_load_var(&b, vp))));
   nir_variable *out = nir_variable_create(b.shader, nir_var_shader_out, glsl_vec4_type(), "out");
   out->data.location = FRAG_RESULT_DATA0;
   nir_store_var(&b, out, nir_vec4(&b, sum, sum, sum, sum), 0xf);

   radv_nir_lower_io(b.shader);
   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));
   ac_nir_assign_fs_input_locations(b.shader);

   unsigned pid_base = 99, vp_base = 99, v0_base = 99;
   nir_foreach_block (blk, nir_shader_get_entrypoint(b.shader)) {
      nir_foreach_instr (instr, blk) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_load_input &&
             intr->intrinsic != nir_intrinsic_load_interpolated_input)
            continue;
         const unsigned loc = nir_intrinsic_io_semantics(intr).location;
         if (loc == VARYING_SLOT_VAR0)
            v0_base = nir_intrinsic_base(intr);
         else if (loc == VARYING_SLOT_PRIMITIVE_ID)
            pid_base = nir_intrinsic_base(intr);
         else if (loc == VARYING_SLOT_VIEWPORT)
            vp_base = nir_intrinsic_base(intr);
      }
   }
   CHECK(v0_base == 0 && pid_base == 1 && vp_base == 2);

   struct radv_physical_device pdev;
   memset(&pdev, 0, sizeof(pdev));
   pdev.info = gpu;
   struct radv_device fake_dev;
   memset(&fake_dev, 0, sizeof(fake_dev));
   fake_dev.vk.physical = &pdev.vk;

   struct radv_shader fake_fs;
   memset(&fake_fs, 0, sizeof(fake_fs));
   radv_nir_shader_info_init(MESA_SHADER_FRAGMENT, MESA_SHADER_NONE, &fake_fs.info);
   struct radv_graphics_state_key gfx_state;
   init_test_gfx_state(&ci, false, false, &gfx_state);
   struct radv_shader_layout layout = {0};
   struct radv_shader_stage_key skey = {0};
   radv_nir_shader_info_pass(&ci, b.shader, &layout, &skey, &gfx_state, false, &fake_fs.info);
   radv_precompute_registers_hw_fs(&fake_dev, &fake_fs);

   const struct radv_ps_inputs_regs *in = &fake_fs.regs.ps.inputs;
   CHECK(in->num == 3);
   CHECK(in->slot[v0_base] == VARYING_SLOT_VAR0);
   CHECK(in->slot[pid_base] == VARYING_SLOT_PRIMITIVE_ID);
   CHECK(in->slot[vp_base] == VARYING_SLOT_VIEWPORT);
   CHECK(in->prim_id_index == pid_base);
   CHECK(in->viewport_index == vp_base);
   ralloc_free(b.shader);
}

static void
test_bary_ref_masked_pos_store_split(void)
{
   /* Test masked VARYING_SLOT_POS stores (comp == 0, wmask == 0xe (.yzw) and 0x6 (.yz)):
    * - With omit_z_for_psr == true (Tier 2): flat_slot receives .y at component 1 (wmask 0x1)
    *   and .w at component 3 (wmask 0x1), leaving .x (bit 0) and .z (bit 2) untouched.
    * - With omit_z_for_psr == false (Tier 1 / release): flat_slot keeps the exact unsplit store
    *   including .z (bit-identical to baseline). */
   const unsigned masks[] = {0xeu, 0x6u};
   const unsigned expected_flat_masks[] = {0xau, 0x2u};

   for (unsigned k = 0; k < ARRAY_SIZE(masks); k++) {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_VERTEX, &test_nir_options, "bary_mask_vs");
      nir_def *vid = nir_u2f32(&b, nir_load_vertex_id_zero_base(&b));
      nir_def *vec = nir_vec4(&b, nir_fadd_imm(&b, vid, 1.0f), nir_fadd_imm(&b, vid, 2.0f),
                              nir_fadd_imm(&b, vid, 3.0f), nir_fadd_imm(&b, vid, 4.0f));
      nir_io_semantics sem = {0};
      sem.location = VARYING_SLOT_POS;
      sem.num_slots = 1;
      nir_store_output(&b, vec, nir_imm_int(&b, 0), .base = 0, .component = 0, .write_mask = masks[k],
                       .src_type = nir_type_float32, .io_semantics = sem);

      CHECK(radv_nir_bc250_export_bary_ref(b.shader, VARYING_SLOT_VAR0, VARYING_SLOT_VAR1, true));
      nir_validate_shader(b.shader, "bary_ref_masked_pos_store_split");

      unsigned flat_written_mask = 0;
      unsigned y_stores = 0, w_stores = 0;
      nir_foreach_function_impl (impl, b.shader) {
         nir_foreach_block (block, impl) {
            nir_foreach_instr (instr, block) {
               if (instr->type != nir_instr_type_intrinsic)
                  continue;
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               if (intr->intrinsic != nir_intrinsic_store_output)
                  continue;
               if (nir_intrinsic_io_semantics(intr).location != VARYING_SLOT_VAR1)
                  continue;
               const unsigned c = nir_intrinsic_component(intr);
               const unsigned wm = nir_intrinsic_write_mask(intr);
               CHECK(intr->num_components == 1);
               CHECK(wm == 0x1u);
               flat_written_mask |= (wm << c);
               if (c == 1)
                  y_stores++;
               else if (c == 3)
                  w_stores++;
            }
         }
      }
      CHECK(flat_written_mask == expected_flat_masks[k]);
      CHECK(y_stores == 1);
      CHECK(w_stores == ((masks[k] & 0x8u) ? 1u : 0u));
      ralloc_free(b.shader);

      /* Tier 1 / release parity: omit_z_for_psr == false preserves the unsplit store including .z. */
      nir_builder bt1 = nir_builder_init_simple_shader(MESA_SHADER_VERTEX, &test_nir_options, "bary_mask_t1_vs");
      nir_def *vid1 = nir_u2f32(&bt1, nir_load_vertex_id_zero_base(&bt1));
      nir_def *vec1 = nir_vec4(&bt1, nir_fadd_imm(&bt1, vid1, 1.0f), nir_fadd_imm(&bt1, vid1, 2.0f),
                               nir_fadd_imm(&bt1, vid1, 3.0f), nir_fadd_imm(&bt1, vid1, 4.0f));
      nir_store_output(&bt1, vec1, nir_imm_int(&bt1, 0), .base = 0, .component = 0, .write_mask = masks[k],
                       .src_type = nir_type_float32, .io_semantics = sem);
      CHECK(radv_nir_bc250_export_bary_ref(bt1.shader, VARYING_SLOT_VAR0, VARYING_SLOT_VAR1, false));
      nir_validate_shader(bt1.shader, "bary_ref_masked_pos_store_tier1");
      unsigned t1_flat_stores = 0, t1_flat_mask = 0;
      nir_foreach_block (block, nir_shader_get_entrypoint(bt1.shader)) {
         nir_foreach_instr (instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_store_output &&
                nir_intrinsic_io_semantics(intr).location == VARYING_SLOT_VAR1) {
               t1_flat_stores++;
               t1_flat_mask |= (nir_intrinsic_write_mask(intr) << nir_intrinsic_component(intr));
            }
         }
      }
      CHECK(t1_flat_stores == 1);
      CHECK(t1_flat_mask == masks[k]);
      ralloc_free(bt1.shader);
   }
}

static void
test_gfx10_tier1_no_pos1_for_psr(void)
{
   /* On < GFX10_3 with bc250_sw_vrs_tier2 == false, writes_primitive_shading_rate alone must
    * NOT set POS1_EXPORT_FORMAT, VS_OUT_MISC_VEC_ENA, USE_VTX_VRS_RATE, or IDX0 2-comp. */
   struct radeon_info gpu;
   struct radv_compiler_info ci;
   init_bc250_test_compiler_info(&gpu, &ci, false);

   struct radv_physical_device pdev;
   memset(&pdev, 0, sizeof(pdev));
   pdev.info = gpu;
   pdev.bc250_sw_vrs = true;
   pdev.bc250_sw_vrs_tier2 = false;

   struct radv_device fake_dev;
   memset(&fake_dev, 0, sizeof(fake_dev));
   fake_dev.vk.physical = &pdev.vk;
   fake_dev.compiler_info = ci;

   struct radv_shader fake_vs;
   memset(&fake_vs, 0, sizeof(fake_vs));
   fake_vs.info.stage = MESA_SHADER_VERTEX;
   fake_vs.info.outinfo.writes_primitive_shading_rate = true;
   fake_vs.info.outinfo.writes_primitive_shading_rate_per_primitive = true;
   fake_vs.info.outinfo.param_exports = 1;

   radv_precompute_registers_hw_vs(&fake_dev, &fake_vs);
   CHECK(G_02870C_POS1_EXPORT_FORMAT(fake_vs.regs.spi_shader_pos_format) == V_02870C_SPI_SHADER_NONE);
   CHECK(G_02881C_VS_OUT_MISC_VEC_ENA(fake_vs.regs.pa_cl_vs_out_cntl) == 0);
   CHECK(G_02881C_USE_VTX_VRS_RATE(fake_vs.regs.pa_cl_vs_out_cntl) == 0);

   memset(&fake_vs.regs, 0, sizeof(fake_vs.regs));
   radv_precompute_registers_hw_ngg(&fake_dev, &fake_vs);
   CHECK(G_02870C_POS1_EXPORT_FORMAT(fake_vs.regs.spi_shader_pos_format) == V_02870C_SPI_SHADER_NONE);
   CHECK(G_02881C_VS_OUT_MISC_VEC_ENA(fake_vs.regs.pa_cl_vs_out_cntl) == 0);
   CHECK(G_02881C_USE_VTX_VRS_RATE(fake_vs.regs.pa_cl_vs_out_cntl) == 0);
   CHECK(G_028708_IDX0_EXPORT_FORMAT(fake_vs.regs.ngg.spi_shader_idx_format) == V_028708_SPI_SHADER_1COMP);

   /* Positive control: GFX10_3 with sw_vrs_tier2 == false DOES emit hardware VRS POS1/MISC. */
   struct radeon_info gpu103;
   memset(&gpu103, 0, sizeof(gpu103));
   gpu103.gfx_level = GFX10_3;
   gpu103.family = CHIP_NAVI21;
   gpu103.pc_lines = 64;
   ac_fill_compiler_info(&gpu103, NULL, false);
   pdev.info = gpu103;
   pdev.bc250_sw_vrs = false;
   pdev.bc250_sw_vrs_tier2 = false;

   memset(&fake_vs.regs, 0, sizeof(fake_vs.regs));
   radv_precompute_registers_hw_ngg(&fake_dev, &fake_vs);
   CHECK(G_02870C_POS1_EXPORT_FORMAT(fake_vs.regs.spi_shader_pos_format) == V_02870C_SPI_SHADER_4COMP);
   CHECK(G_02881C_VS_OUT_MISC_VEC_ENA(fake_vs.regs.pa_cl_vs_out_cntl) == 1);
   CHECK(G_02881C_USE_VTX_VRS_RATE(fake_vs.regs.pa_cl_vs_out_cntl) == 1);
   CHECK(G_028708_IDX0_EXPORT_FORMAT(fake_vs.regs.ngg.spi_shader_idx_format) == V_028708_SPI_SHADER_2COMP);
}

static void
test_tier2_multislot_varying_disqualified(void)
{
   /* Multi-slot (num_slots == 2) flat array varying at VAR0..VAR1 indexed uniformly in FS:
    * slot VAR1 (location + 1) must ALSO be disqualified from PACKED_FLAT32 even when a direct
    * scalar load/store also touches VAR1.x, so PSR selects DEDICATED instead of VAR1.y. */
   struct radeon_info gpu;
   struct radv_compiler_info ci;
   init_bc250_test_compiler_info(&gpu, &ci, true);
   ci.key.use_ngg = 1;

   struct radv_graphics_state_key gfx_state;
   init_test_gfx_state(&ci, true, false, &gfx_state);

   struct radv_shader_stage stages[MESA_VULKAN_SHADER_STAGES];
   memset(stages, 0, sizeof(stages));
   for (unsigned i = 0; i < MESA_VULKAN_SHADER_STAGES; i++) {
      stages[i].stage = MESA_SHADER_NONE;
      stages[i].next_stage = MESA_SHADER_NONE;
   }

   nir_builder vs_b =
      nir_builder_init_simple_shader(MESA_SHADER_VERTEX, &ci.nir_options[MESA_SHADER_VERTEX], "mslot_vs");
   set_test_wave64(vs_b.shader);
   nir_def *vid_u = nir_load_vertex_id_zero_base(&vs_b);
   nir_def *vid = nir_u2f32(&vs_b, vid_u);
   nir_variable *pos = nir_variable_create(vs_b.shader, nir_var_shader_out, glsl_vec4_type(), "pos");
   pos->data.location = VARYING_SLOT_POS;
   nir_store_var(&vs_b, pos, nir_vec4(&vs_b, vid, vid, nir_imm_float(&vs_b, 0.5f), nir_imm_float(&vs_b, 1.0f)), 0xf);

   nir_variable *v_arr =
      nir_variable_create(vs_b.shader, nir_var_shader_out, glsl_array_type(glsl_uint_type(), 2, 0), "vs_arr");
   v_arr->data.location = VARYING_SLOT_VAR0;
   v_arr->data.interpolation = INTERP_MODE_FLAT;
   nir_deref_instr *v_arr_d = nir_build_deref_var(&vs_b, v_arr);
   nir_store_deref(&vs_b, nir_build_deref_array_imm(&vs_b, v_arr_d, 0), vid_u, 0x1);
   nir_store_deref(&vs_b, nir_build_deref_array_imm(&vs_b, v_arr_d, 1), nir_iadd_imm(&vs_b, vid_u, 1), 0x1);

   nir_variable *psr = nir_variable_create(vs_b.shader, nir_var_shader_out, glsl_uint_type(), "psr");
   psr->data.location = VARYING_SLOT_PRIMITIVE_SHADING_RATE;
   nir_store_var(&vs_b, psr, nir_imm_int(&vs_b, 5), 0x1);
   nir_shader_gather_info(vs_b.shader, nir_shader_get_entrypoint(vs_b.shader));

   nir_builder fs_b =
      nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, &ci.nir_options[MESA_SHADER_FRAGMENT], "mslot_fs");
   set_test_wave64(fs_b.shader);
   nir_variable *f_arr =
      nir_variable_create(fs_b.shader, nir_var_shader_in, glsl_array_type(glsl_uint_type(), 2, 0), "fs_arr");
   f_arr->data.location = VARYING_SLOT_VAR0;
   f_arr->data.interpolation = INTERP_MODE_FLAT;
   nir_deref_instr *f_arr_d = nir_build_deref_var(&fs_b, f_arr);
   nir_def *idx = nir_iand_imm(&fs_b, nir_load_push_constant(&fs_b, 1, 32, nir_imm_int(&fs_b, 0), .range = 4), 1);
   /* Uniform dynamic index into VAR0..VAR1 (num_slots == 2) + direct scalar read of VAR1.x. */
   nir_def *a_dyn = nir_load_deref(&fs_b, nir_build_deref_array(&fs_b, f_arr_d, idx));
   nir_def *a1 = nir_load_deref(&fs_b, nir_build_deref_array_imm(&fs_b, f_arr_d, 1));
   nir_def *s = nir_u2f32(&fs_b, nir_iadd(&fs_b, a_dyn, a1));
   nir_variable *out = nir_variable_create(fs_b.shader, nir_var_shader_out, glsl_vec4_type(), "out_color");
   out->data.location = FRAG_RESULT_DATA0;
   nir_store_var(&fs_b, out, nir_vec4(&fs_b, s, s, s, s), 0xf);
   nir_shader_gather_info(fs_b.shader, nir_shader_get_entrypoint(fs_b.shader));

   stages[MESA_SHADER_VERTEX].stage = MESA_SHADER_VERTEX;
   stages[MESA_SHADER_VERTEX].nir = vs_b.shader;
   stages[MESA_SHADER_FRAGMENT].stage = MESA_SHADER_FRAGMENT;
   stages[MESA_SHADER_FRAGMENT].nir = fs_b.shader;

   struct radv_shader_binary *binaries[MESA_VULKAN_SHADER_STAGES] = {NULL};
   struct radv_shader_debug_info debug[MESA_VULKAN_SHADER_STAGES] = {0};
   struct radv_shader_binary *gs_copy_binary = NULL;
   struct radv_shader_debug_info gs_copy_debug = {0};

   VkResult res = radv_graphics_shaders_compile(&ci, stages, &gfx_state, false, false, debug, binaries,
                                                &gs_copy_debug, &gs_copy_binary);
   CHECK(res == VK_SUCCESS);
   if (binaries[MESA_SHADER_VERTEX] && binaries[MESA_SHADER_FRAGMENT]) {
      /* VAR0 and VAR1 are both covered by num_slots == 2, so neither may be packed. */
      CHECK(binaries[MESA_SHADER_VERTEX]->info.outinfo.bc250_psr_route == RADV_RATE_DEDICATED);
      CHECK(binaries[MESA_SHADER_FRAGMENT]->info.ps.bc250_psr_route == RADV_RATE_DEDICATED);
      CHECK(binaries[MESA_SHADER_FRAGMENT]->info.ps.prim_shading_rate_input);
   }
   free(binaries[MESA_SHADER_VERTEX]);
   free(binaries[MESA_SHADER_FRAGMENT]);
   ralloc_free(stages[MESA_SHADER_VERTEX].nir);
   ralloc_free(stages[MESA_SHADER_FRAGMENT].nir);
}

static void
test_tier2_sv_coverage_gather_scatter_and_cov_out_6(void)
{
   /* 1. Exhaustive bit-exact verification of 2-DPP WQM gather & scatter across all 4 rates
    *    (1x1, 2x1, 1x2, 2x2) and 1x / 2x / 4x MSAA, including cov-out-6 (2x2 1x MSAA where
    *    leader q=0 is discarded by SampleMaskOut while q=1,2 survive). */
   const unsigned msaa_counts[] = {1u, 2u, 4u};
   for (unsigned mi = 0; mi < ARRAY_SIZE(msaa_counts); mi++) {
      const unsigned n = msaa_counts[mi];
      const unsigned n_mask = (1u << n) - 1u;
      const uint32_t fine[4] = {
         (0xdu & n_mask),
         (0xau & n_mask),
         (0x7u & n_mask),
         (0x3u & n_mask),
      };

      for (unsigned rate = 0; rate < 4; rate++) {
         const bool rx = (rate & 1u) != 0;
         const bool ry = (rate & 2u) != 0;
         const unsigned shift_v = rx ? (2u * n) : n;

         uint32_t row_cov[4];
         for (unsigned q = 0; q < 4; q++) {
            const uint32_t h_peer = fine[q ^ 1u];
            const uint32_t left = (q & 1u) ? h_peer : fine[q];
            const uint32_t right = (q & 1u) ? fine[q] : h_peer;
            row_cov[q] = rx ? ((left << n) | right) : fine[q];
         }
         uint32_t coarse_cov[4];
         for (unsigned q = 0; q < 4; q++) {
            const uint32_t v_peer = row_cov[q ^ 2u];
            const uint32_t top = (q & 2u) ? v_peer : row_cov[q];
            const uint32_t bot = (q & 2u) ? row_cov[q] : v_peer;
            coarse_cov[q] = ry ? ((top << shift_v) | bot) : row_cov[q];
         }

         /* Verify MSB->LSB left-to-right, top-to-bottom packing and exact scatter round-trip. */
         for (unsigned q = 0; q < 4; q++) {
            const unsigned col_shift = (rx && (q & 1u) == 0) ? n : 0;
            const unsigned row_shift = (ry && (q & 2u) == 0) ? shift_v : 0;
            const unsigned shift_q = col_shift + row_shift;
            const uint32_t scattered = (coarse_cov[q] >> shift_q) & n_mask;
            CHECK(scattered == fine[q]);
         }
         if (rate == 1) {
            /* 2x1: top row = (TL << N) | TR, bottom row = (BL << N) | BR. */
            const uint32_t expect_top = (fine[0] << n) | fine[1];
            const uint32_t expect_bot = (fine[2] << n) | fine[3];
            CHECK(coarse_cov[0] == expect_top && coarse_cov[1] == expect_top);
            CHECK(coarse_cov[2] == expect_bot && coarse_cov[3] == expect_bot);
         } else if (rate == 2) {
            /* 1x2: left col = (TL << N) | BL, right col = (TR << N) | BR. */
            const uint32_t expect_left = (fine[0] << n) | fine[2];
            const uint32_t expect_right = (fine[1] << n) | fine[3];
            CHECK(coarse_cov[0] == expect_left && coarse_cov[2] == expect_left);
            CHECK(coarse_cov[1] == expect_right && coarse_cov[3] == expect_right);
         } else if (rate == 3) {
            const uint32_t expected_2x2 = (fine[0] << (3u * n)) | (fine[1] << (2u * n)) | (fine[2] << n) | fine[3];
            for (unsigned q = 0; q < 4; q++)
               CHECK(coarse_cov[q] == expected_2x2);
         }
      }
   }

   /* Verify cov-out-6 at 2x2 1x MSAA: bit3=TL(0)=0, bit2=TR(1)=1, bit1=BL(2)=1, bit0=BR(3)=0. */
   {
      const uint32_t cov_out_6 = 0x6u;
      const uint32_t expect_fine[4] = {0u, 1u, 1u, 0u};
      for (unsigned q = 0; q < 4; q++) {
         const unsigned shift_q = ((q & 1u) == 0 ? 1u : 0u) + ((q & 2u) == 0 ? 2u : 0u);
         CHECK(((cov_out_6 >> shift_q) & 1u) == expect_fine[q]);
      }
   }

   /* 2. NIR epilogue ordering check: ALL color quad_swap broadcasts MUST precede ANY demote_if
    *    and any FRAG_RESULT_SAMPLE_MASK store (so cov-out-6 never kills q=0 before q=1,2 read). */
   for (unsigned lower_1bit = 0; lower_1bit < 2; lower_1bit++) {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, &test_nir_options, "cov_epilogue_order");
      nir_def *cov_in = nir_load_sample_mask_in(&b);
      nir_def *fc = nir_u2f32(&b, cov_in);
      nir_store_output(&b, nir_vec4(&b, fc, fc, fc, fc), nir_imm_int(&b, 0), .base = 0, .write_mask = 0xf,
                       .src_type = nir_type_float32, .io_semantics.location = FRAG_RESULT_DATA0);
      nir_store_output(&b, nir_iand_imm(&b, cov_in, 0x6), nir_imm_int(&b, 0), .base = 1, .write_mask = 0x1,
                       .src_type = nir_type_uint32, .io_semantics.location = FRAG_RESULT_SAMPLE_MASK);

      CHECK(radv_nir_lower_sw_vrs(b.shader, true, RADV_RATE_NONE, !!lower_1bit));
      nir_validate_shader(b.shader, "after sv_coverage lowering");

      /* Walk the final block (epilogue) and check broadcast < demote_if / sample_mask < color store. */
      nir_block *last_blk = nir_impl_last_block(nir_shader_get_entrypoint(b.shader));
      int last_dpp_idx = -1, first_demote_idx = 99999, first_sm_store_idx = 99999, first_color_store_idx = 99999;
      int idx = 0;
      nir_foreach_instr (instr, last_blk) {
         if (instr->type == nir_instr_type_intrinsic) {
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_quad_swap_horizontal ||
                intr->intrinsic == nir_intrinsic_quad_swap_vertical)
               last_dpp_idx = idx;
            else if (intr->intrinsic == nir_intrinsic_demote_if && idx < first_demote_idx)
               first_demote_idx = idx;
            else if (intr->intrinsic == nir_intrinsic_store_output) {
               unsigned loc = nir_intrinsic_io_semantics(intr).location;
               if (loc == FRAG_RESULT_SAMPLE_MASK && idx < first_sm_store_idx)
                  first_sm_store_idx = idx;
               else if (loc == FRAG_RESULT_DATA0 && idx < first_color_store_idx)
                  first_color_store_idx = idx;
            }
         }
         idx++;
      }
      CHECK(last_dpp_idx >= 0);
      CHECK(first_color_store_idx < 99999);
      if (lower_1bit) {
         CHECK(first_demote_idx < 99999);
         CHECK(first_sm_store_idx == 99999);
         CHECK(last_dpp_idx < first_demote_idx);
         CHECK(first_demote_idx < first_color_store_idx);
      } else {
         CHECK(first_sm_store_idx < 99999);
         CHECK(last_dpp_idx < first_sm_store_idx);
         CHECK(first_sm_store_idx < first_color_store_idx);
      }
      ralloc_free(b.shader);
   }

   /* 3. End-to-end ACO compile on CHIP_GFX1013 across static 1x (lower_1bit_sm), 2x, 4x, and
    *    dynamic MSAA, for both static VRS and lazy SW-VRS specialization. */
   struct radeon_info gpu;
   struct radv_compiler_info ci;
   init_bc250_test_compiler_info(&gpu, &ci, true);
   ci.key.use_ngg = 1;

   const struct {
      bool dyn_msaa;
      unsigned samples;
      bool lower_1bit;
      bool dyn_fsr;
   } cases[] = {
      {false, 0, true, false},
      {false, 0, true, true},
      {false, 2, false, false},
      {false, 4, false, true},
      {true, 0, false, true},
   };

   for (unsigned k = 0; k < ARRAY_SIZE(cases); k++) {
      struct radv_graphics_state_key gfx_state;
      init_test_gfx_state(&ci, !cases[k].dyn_fsr, cases[k].dyn_fsr, &gfx_state);
      gfx_state.dynamic_rasterization_samples = cases[k].dyn_msaa;
      gfx_state.ms.rasterization_samples = cases[k].samples;
      gfx_state.ps.epilog.lower_1bit_sample_mask_to_discard = cases[k].lower_1bit;

      struct radv_shader_stage stages[MESA_VULKAN_SHADER_STAGES];
      memset(stages, 0, sizeof(stages));
      for (unsigned i = 0; i < MESA_VULKAN_SHADER_STAGES; i++) {
         stages[i].stage = MESA_SHADER_NONE;
         stages[i].next_stage = MESA_SHADER_NONE;
      }
      stages[MESA_SHADER_VERTEX].stage = MESA_SHADER_VERTEX;
      stages[MESA_SHADER_VERTEX].nir =
         build_vs_with_vars(&ci.nir_options[MESA_SHADER_VERTEX], 1, 0, false, false, 0, "cov_vs");

      nir_builder fs_b =
         nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, &ci.nir_options[MESA_SHADER_FRAGMENT], "cov_fs");
      set_test_wave64(fs_b.shader);
      nir_variable *fv0 = nir_variable_create(fs_b.shader, nir_var_shader_in, glsl_vec4_type(), "fv0");
      fv0->data.location = VARYING_SLOT_VAR0;
      fv0->data.interpolation = INTERP_MODE_SMOOTH;
      nir_def *cov_in = nir_load_sample_mask_in(&fs_b);
      nir_def *cf = nir_u2f32(&fs_b, cov_in);
      nir_def *col = nir_fadd(&fs_b, nir_load_var(&fs_b, fv0), nir_vec4(&fs_b, cf, cf, cf, cf));
      nir_variable *out = nir_variable_create(fs_b.shader, nir_var_shader_out, glsl_vec4_type(), "out_color");
      out->data.location = FRAG_RESULT_DATA0;
      nir_store_var(&fs_b, out, col, 0xf);
      nir_variable *sm_out = nir_variable_create(fs_b.shader, nir_var_shader_out, glsl_uint_type(), "out_sm");
      sm_out->data.location = FRAG_RESULT_SAMPLE_MASK;
      nir_store_var(&fs_b, sm_out, nir_iand_imm(&fs_b, cov_in, 0x6), 0x1);
      fs_b.shader->info.fs.sample_mask_in_declared = true;
      fs_b.shader->info.fs.sample_mask_out_declared = true;
      nir_shader_gather_info(fs_b.shader, nir_shader_get_entrypoint(fs_b.shader));
      stages[MESA_SHADER_FRAGMENT].stage = MESA_SHADER_FRAGMENT;
      stages[MESA_SHADER_FRAGMENT].nir = fs_b.shader;

      struct radv_shader_binary *binaries[MESA_VULKAN_SHADER_STAGES] = {NULL};
      struct radv_shader_debug_info debug[MESA_VULKAN_SHADER_STAGES] = {0};
      struct radv_shader_binary *gs_copy_binary = NULL;
      struct radv_shader_debug_info gs_copy_debug = {0};

      VkResult res = radv_graphics_shaders_compile(&ci, stages, &gfx_state, false, false, debug, binaries,
                                                   &gs_copy_debug, &gs_copy_binary);
      CHECK(res == VK_SUCCESS);
      CHECK(binaries[MESA_SHADER_FRAGMENT] != NULL);
      if (binaries[MESA_SHADER_FRAGMENT]) {
         CHECK(!binaries[MESA_SHADER_FRAGMENT]->info.ps.force_disable_vrs);
         if (!cases[k].dyn_fsr) {
            CHECK(binaries[MESA_SHADER_FRAGMENT]->info.ps.uses_bc250_sw_vrs);
            CHECK(binary_has_gfx10_exec_wqm(binaries[MESA_SHADER_FRAGMENT]));
            if (cases[k].lower_1bit) {
               CHECK(!binaries[MESA_SHADER_FRAGMENT]->info.ps.writes_sample_mask);
               CHECK(binaries[MESA_SHADER_FRAGMENT]->info.ps.can_discard);
            } else {
               CHECK(binaries[MESA_SHADER_FRAGMENT]->info.ps.writes_sample_mask);
            }
         } else {
            CHECK(!binaries[MESA_SHADER_FRAGMENT]->info.ps.uses_bc250_sw_vrs);
            CHECK(stages[MESA_SHADER_FRAGMENT].bc250_sw_vrs_nir != NULL);
            if (cases[k].lower_1bit) {
               CHECK(!binaries[MESA_SHADER_FRAGMENT]->info.ps.writes_sample_mask);
               CHECK(binaries[MESA_SHADER_FRAGMENT]->info.ps.can_discard);
            }
            struct radv_bc250_sw_vrs_compile_input lazy_in;
            memset(&lazy_in, 0, sizeof(lazy_in));
            lazy_in.serialized_nir = stages[MESA_SHADER_FRAGMENT].bc250_sw_vrs_nir;
            lazy_in.serialized_nir_size = stages[MESA_SHADER_FRAGMENT].bc250_sw_vrs_nir_size;
            lazy_in.stage_key = stages[MESA_SHADER_FRAGMENT].key;
            lazy_in.layout = stages[MESA_SHADER_FRAGMENT].layout;
            lazy_in.gfx_state = gfx_state;
            lazy_in.gfx_state.vrs_may_be_enabled = true;
            lazy_in.gfx_state.bc250_sw_vrs_lazy = false;
            lazy_in.rate_route = RADV_RATE_NONE;

            struct radv_shader_debug_info lazy_dbg = {0};
            bool declined = true;
            struct radv_shader_binary *sw_bin =
               radv_compile_bc250_sw_vrs_fs_binary(&ci, &lazy_in, &lazy_dbg, &declined);
            CHECK(sw_bin != NULL);
            CHECK(!declined);
            if (sw_bin) {
               const struct radv_shader_binary_legacy *leg = (const struct radv_shader_binary_legacy *)sw_bin;
               CHECK(leg->exec_size > 0);
               CHECK(sw_bin->info.ps.uses_bc250_sw_vrs);
               CHECK(binary_has_gfx10_exec_wqm(sw_bin));
               if (cases[k].lower_1bit) {
                  CHECK(!sw_bin->info.ps.writes_sample_mask);
                  CHECK(sw_bin->info.ps.can_discard);
               } else {
                  CHECK(sw_bin->info.ps.writes_sample_mask);
               }
               if (cases[k].dyn_msaa)
                  CHECK(sw_bin->info.ps.selects_sample_mask_in_dynamically);
               free(sw_bin);
            }
         }
      }
      free(binaries[MESA_SHADER_VERTEX]);
      free(binaries[MESA_SHADER_FRAGMENT]);
      free(stages[MESA_SHADER_FRAGMENT].bc250_sw_vrs_nir);
      ralloc_free(stages[MESA_SHADER_VERTEX].nir);
      ralloc_free(stages[MESA_SHADER_FRAGMENT].nir);
   }

   /* 4. Conditional FRAG_RESULT_SAMPLE_MASK store inside non-last block with
    *    lower_1bit_sample_mask_to_discard on lazy SW-VRS fast_fs must produce valid NIR
    *    and compile cleanly through ACO (no dominance break). */
   {
      struct radv_graphics_state_key gfx_state;
      init_test_gfx_state(&ci, false, true, &gfx_state);
      gfx_state.ps.epilog.lower_1bit_sample_mask_to_discard = true;

      struct radv_shader_stage stages[MESA_VULKAN_SHADER_STAGES];
      memset(stages, 0, sizeof(stages));
      for (unsigned i = 0; i < MESA_VULKAN_SHADER_STAGES; i++) {
         stages[i].stage = MESA_SHADER_NONE;
         stages[i].next_stage = MESA_SHADER_NONE;
      }
      stages[MESA_SHADER_VERTEX].stage = MESA_SHADER_VERTEX;
      stages[MESA_SHADER_VERTEX].nir =
         build_vs_with_vars(&ci.nir_options[MESA_SHADER_VERTEX], 1, 0, false, false, 0, "cond_sm_vs");

      nir_builder fs_b =
         nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, &ci.nir_options[MESA_SHADER_FRAGMENT], "cond_sm_fs");
      set_test_wave64(fs_b.shader);
      nir_variable *fv0 = nir_variable_create(fs_b.shader, nir_var_shader_in, glsl_vec4_type(), "fv0");
      fv0->data.location = VARYING_SLOT_VAR0;
      fv0->data.interpolation = INTERP_MODE_SMOOTH;
      nir_def *v = nir_load_var(&fs_b, fv0);
      nir_def *cov_in = nir_load_sample_mask_in(&fs_b);
      nir_variable *sm_out = nir_variable_create(fs_b.shader, nir_var_shader_out, glsl_uint_type(), "out_sm");
      sm_out->data.location = FRAG_RESULT_SAMPLE_MASK;
      nir_push_if(&fs_b, nir_flt_imm(&fs_b, nir_channel(&fs_b, v, 0), 0.5f));
      {
         nir_store_var(&fs_b, sm_out, nir_iand_imm(&fs_b, cov_in, 0x6), 0x1);
      }
      nir_pop_if(&fs_b, NULL);
      nir_variable *out = nir_variable_create(fs_b.shader, nir_var_shader_out, glsl_vec4_type(), "out_color");
      out->data.location = FRAG_RESULT_DATA0;
      nir_store_var(&fs_b, out, v, 0xf);
      fs_b.shader->info.fs.sample_mask_in_declared = true;
      fs_b.shader->info.fs.sample_mask_out_declared = true;
      nir_shader_gather_info(fs_b.shader, nir_shader_get_entrypoint(fs_b.shader));
      stages[MESA_SHADER_FRAGMENT].stage = MESA_SHADER_FRAGMENT;
      stages[MESA_SHADER_FRAGMENT].nir = fs_b.shader;

      struct radv_shader_binary *binaries[MESA_VULKAN_SHADER_STAGES] = {NULL};
      struct radv_shader_debug_info debug[MESA_VULKAN_SHADER_STAGES] = {0};
      struct radv_shader_binary *gs_copy_binary = NULL;
      struct radv_shader_debug_info gs_copy_debug = {0};

      VkResult res = radv_graphics_shaders_compile(&ci, stages, &gfx_state, false, false, debug, binaries,
                                                   &gs_copy_debug, &gs_copy_binary);
      CHECK(res == VK_SUCCESS);
      CHECK(binaries[MESA_SHADER_FRAGMENT] != NULL);
      if (binaries[MESA_SHADER_FRAGMENT]) {
         CHECK(!binaries[MESA_SHADER_FRAGMENT]->info.ps.writes_sample_mask);
         CHECK(binaries[MESA_SHADER_FRAGMENT]->info.ps.can_discard);
      }
      free(binaries[MESA_SHADER_VERTEX]);
      free(binaries[MESA_SHADER_FRAGMENT]);
      free(stages[MESA_SHADER_FRAGMENT].bc250_sw_vrs_nir);
      ralloc_free(stages[MESA_SHADER_VERTEX].nir);
      ralloc_free(stages[MESA_SHADER_FRAGMENT].nir);
   }
}

static void
test_tier2_trimmed_subgroup_aco_compile(void)
{
   struct radeon_info gpu;
   struct radv_compiler_info ci;
   init_bc250_test_compiler_info(&gpu, &ci, true);
   ci.key.use_ngg = 1;

   /* 1. Fallback-mode FS with impure non-hoistable ddx + top-level wave-wide subgroup ops
    *    (1-bit elect, 64-bit ballot, 32-bit wave reduce, inclusive_scan, vote_any,
    *    read_first_invocation): must compile cleanly through ACO on CHIP_GFX1013 with SW-VRS active. */
   {
      struct radv_graphics_state_key gfx_state;
      init_test_gfx_state(&ci, true, false, &gfx_state);

      struct radv_shader_stage stages[MESA_VULKAN_SHADER_STAGES];
      memset(stages, 0, sizeof(stages));
      for (unsigned i = 0; i < MESA_VULKAN_SHADER_STAGES; i++) {
         stages[i].stage = MESA_SHADER_NONE;
         stages[i].next_stage = MESA_SHADER_NONE;
      }
      stages[MESA_SHADER_VERTEX].stage = MESA_SHADER_VERTEX;
      stages[MESA_SHADER_VERTEX].nir =
         build_vs_with_vars(&ci.nir_options[MESA_SHADER_VERTEX], 1, 0, false, false, 0, "subgrp_vs");

      nir_builder fs_b =
         nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, &ci.nir_options[MESA_SHADER_FRAGMENT], "subgrp_fs");
      set_test_wave64(fs_b.shader);
      nir_variable *fv0 = nir_variable_create(fs_b.shader, nir_var_shader_in, glsl_vec4_type(), "fv0");
      fv0->data.location = VARYING_SLOT_VAR0;
      fv0->data.interpolation = INTERP_MODE_SMOOTH;
      nir_def *v = nir_load_var(&fs_b, fv0);
      nir_def *addr = nir_iadd_imm(&fs_b, nir_u2u64(&fs_b, nir_f2u32(&fs_b, nir_channel(&fs_b, v, 0))), 0x20000);
      nir_def *gval = nir_load_global(&fs_b, 1, 32, addr, .align_mul = 4);
      nir_def *dx = nir_ddx(&fs_b, gval);
      nir_def *el = nir_b2f32(&fs_b, nir_elect(&fs_b, 1));
      nir_def *bal = nir_ballot(&fs_b, 1, 64, nir_flt_imm(&fs_b, dx, 1.0f));
      nir_def *bal_cnt = nir_u2f32(&fs_b, nir_bit_count(&fs_b, bal));
      nir_def *red = nir_reduce(&fs_b, dx, .reduction_op = nir_op_fadd, .cluster_size = 0);
      nir_def *rfi = nir_read_first_invocation(&fs_b, dx);
      nir_def *scan = nir_inclusive_scan(&fs_b, dx, .reduction_op = nir_op_fadd);
      nir_def *vany = nir_b2f32(&fs_b, nir_vote_any(&fs_b, 1, nir_flt_imm(&fs_b, dx, 0.5f)));
      nir_def *out_v = nir_vec4(&fs_b, nir_fadd(&fs_b, el, bal_cnt), nir_fadd(&fs_b, red, rfi),
                                nir_fadd(&fs_b, scan, vany), nir_imm_float(&fs_b, 1.0f));
      nir_variable *out = nir_variable_create(fs_b.shader, nir_var_shader_out, glsl_vec4_type(), "out_color");
      out->data.location = FRAG_RESULT_DATA0;
      nir_store_var(&fs_b, out, out_v, 0xf);
      nir_shader_gather_info(fs_b.shader, nir_shader_get_entrypoint(fs_b.shader));
      stages[MESA_SHADER_FRAGMENT].stage = MESA_SHADER_FRAGMENT;
      stages[MESA_SHADER_FRAGMENT].nir = fs_b.shader;

      struct radv_shader_binary *binaries[MESA_VULKAN_SHADER_STAGES] = {NULL};
      struct radv_shader_debug_info debug[MESA_VULKAN_SHADER_STAGES] = {0};
      struct radv_shader_binary *gs_copy_binary = NULL;
      struct radv_shader_debug_info gs_copy_debug = {0};

      VkResult res = radv_graphics_shaders_compile(&ci, stages, &gfx_state, false, false, debug, binaries,
                                                   &gs_copy_debug, &gs_copy_binary);
      CHECK(res == VK_SUCCESS);
      CHECK(binaries[MESA_SHADER_FRAGMENT] != NULL);
      if (binaries[MESA_SHADER_FRAGMENT]) {
         const struct radv_shader_binary_legacy *leg =
            (const struct radv_shader_binary_legacy *)binaries[MESA_SHADER_FRAGMENT];
         CHECK(leg->exec_size > 0);
         CHECK(!binaries[MESA_SHADER_FRAGMENT]->info.ps.force_disable_vrs);
         CHECK(binaries[MESA_SHADER_FRAGMENT]->info.ps.uses_bc250_sw_vrs);
         CHECK(binary_has_gfx10_exec_wqm(binaries[MESA_SHADER_FRAGMENT]));
      }
      free(binaries[MESA_SHADER_VERTEX]);
      free(binaries[MESA_SHADER_FRAGMENT]);
      ralloc_free(stages[MESA_SHADER_VERTEX].nir);
      ralloc_free(stages[MESA_SHADER_FRAGMENT].nir);
   }

   /* 2. Fine-quad and indexed lane ops (quad_swap_horizontal, quad_broadcast, shuffle,
    *    read_invocation, write_invocation_amd, require_full_quads) MUST clamp to 1x1. */
   for (unsigned op = 0; op < 6; op++) {
      struct radv_graphics_state_key gfx_state;
      init_test_gfx_state(&ci, true, false, &gfx_state);

      struct radv_shader_stage stages[MESA_VULKAN_SHADER_STAGES];
      memset(stages, 0, sizeof(stages));
      for (unsigned i = 0; i < MESA_VULKAN_SHADER_STAGES; i++) {
         stages[i].stage = MESA_SHADER_NONE;
         stages[i].next_stage = MESA_SHADER_NONE;
      }
      stages[MESA_SHADER_VERTEX].stage = MESA_SHADER_VERTEX;
      stages[MESA_SHADER_VERTEX].nir =
         build_vs_with_vars(&ci.nir_options[MESA_SHADER_VERTEX], 1, 0, false, false, 0, "quad_clamp_vs");

      nir_builder fs_b =
         nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, &ci.nir_options[MESA_SHADER_FRAGMENT], "quad_clamp_fs");
      set_test_wave64(fs_b.shader);
      nir_variable *fv0 = nir_variable_create(fs_b.shader, nir_var_shader_in, glsl_vec4_type(), "fv0");
      fv0->data.location = VARYING_SLOT_VAR0;
      fv0->data.interpolation = INTERP_MODE_SMOOTH;
      nir_def *v = nir_load_var(&fs_b, fv0);
      nir_def *v0 = nir_channel(&fs_b, v, 0);
      nir_def *qop = v0;
      if (op == 0)
         qop = nir_quad_swap_horizontal(&fs_b, v0);
      else if (op == 1)
         qop = nir_quad_broadcast(&fs_b, v0, nir_imm_int(&fs_b, 1));
      else if (op == 2)
         qop = nir_shuffle(&fs_b, v0, nir_imm_int(&fs_b, 1));
      else if (op == 3)
         qop = nir_read_invocation(&fs_b, v0, nir_imm_int(&fs_b, 2));
      else if (op == 4)
         qop = nir_write_invocation_amd(&fs_b, v0, nir_imm_float(&fs_b, 1.0f), nir_imm_int(&fs_b, 0));
      else
         fs_b.shader->info.fs.require_full_quads = true;
      nir_variable *out = nir_variable_create(fs_b.shader, nir_var_shader_out, glsl_vec4_type(), "out_color");
      out->data.location = FRAG_RESULT_DATA0;
      nir_store_var(&fs_b, out, nir_vec4(&fs_b, qop, qop, qop, qop), 0xf);
      nir_shader_gather_info(fs_b.shader, nir_shader_get_entrypoint(fs_b.shader));
      stages[MESA_SHADER_FRAGMENT].stage = MESA_SHADER_FRAGMENT;
      stages[MESA_SHADER_FRAGMENT].nir = fs_b.shader;

      struct radv_shader_binary *binaries[MESA_VULKAN_SHADER_STAGES] = {NULL};
      struct radv_shader_debug_info debug[MESA_VULKAN_SHADER_STAGES] = {0};
      struct radv_shader_binary *gs_copy_binary = NULL;
      struct radv_shader_debug_info gs_copy_debug = {0};

      VkResult res = radv_graphics_shaders_compile(&ci, stages, &gfx_state, false, false, debug, binaries,
                                                   &gs_copy_debug, &gs_copy_binary);
      CHECK(res == VK_SUCCESS);
      CHECK(binaries[MESA_SHADER_FRAGMENT] != NULL);
      if (binaries[MESA_SHADER_FRAGMENT]) {
         CHECK(binaries[MESA_SHADER_FRAGMENT]->info.ps.force_disable_vrs);
         CHECK(!binaries[MESA_SHADER_FRAGMENT]->info.ps.uses_bc250_sw_vrs);
      }
      free(binaries[MESA_SHADER_VERTEX]);
      free(binaries[MESA_SHADER_FRAGMENT]);
      ralloc_free(stages[MESA_SHADER_VERTEX].nir);
      ralloc_free(stages[MESA_SHADER_FRAGMENT].nir);
   }

   /* 3. Fallback Mode with nested-CF subgroup op, is_helper_invocation, discard + wave
    *    subgroup op, or maximally_reconverges must decline cleanly (benign 1x1 bailout). */
   for (unsigned fb_bail = 0; fb_bail < 4; fb_bail++) {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, &test_nir_options, "fb_bail_nir");
      nir_def *fc = nir_load_frag_coord_z(&b);
      nir_def *addr = nir_iadd_imm(&b, nir_u2u64(&b, nir_f2u32(&b, fc)), 0x20000);
      nir_def *gv = nir_load_global(&b, 1, 32, addr, .align_mul = 4);
      nir_def *dx = nir_ddx(&b, gv);
      nir_def *extra;
      if (fb_bail == 0) {
         nir_def *t, *f;
         nir_push_if(&b, nir_flt_imm(&b, fc, 0.5f));
         {
            t = nir_b2f32(&b, nir_elect(&b, 1));
         }
         nir_push_else(&b, NULL);
         {
            f = nir_imm_float(&b, 0.0f);
         }
         nir_pop_if(&b, NULL);
         extra = nir_if_phi(&b, t, f);
      } else if (fb_bail == 1) {
         extra = nir_b2f32(&b, nir_is_helper_invocation(&b, 1));
      } else if (fb_bail == 2) {
         nir_demote_if(&b, nir_flt_imm(&b, fc, 0.25f));
         nir_def *bal = nir_ballot(&b, 1, 64, nir_flt_imm(&b, dx, 1.0f));
         extra = nir_u2f32(&b, nir_bit_count(&b, bal));
      } else {
         b.shader->info.maximally_reconverges = true;
         extra = nir_imm_float(&b, 0.0f);
      }
      nir_store_output(&b, nir_fadd(&b, dx, extra), nir_imm_int(&b, 0), .base = 0, .write_mask = 0x1,
                       .src_type = nir_type_float32, .io_semantics.location = FRAG_RESULT_DATA0);
      CHECK(!radv_nir_lower_sw_vrs(b.shader, true, RADV_RATE_NONE, false));
      ralloc_free(b.shader);
   }
}

static void
test_tier2_bary_at_offset_centroid_and_sample(void)
{
   /* 1. NIR-level EvaluateAttributeSnapped (load_barycentric_at_offset) hoisting & fallback:
    *    - Smooth + ddx(AtOffset): hoisted in Full Mode, pull-model loaded, zero at_offset/ddx left.
    *    - Noperspective + ddx(AtOffset): hoisted in Full Mode, zero at_offset/ddx left.
    *    - Fallback Mode (impure ddx(load_global) + AtOffset): zero at_offset left. */
   for (unsigned mode_case = 0; mode_case < 3; mode_case++) {
      const bool is_linear = (mode_case == 1);
      const bool is_fallback = (mode_case == 2);
      const enum glsl_interp_mode imode = is_linear ? INTERP_MODE_NOPERSPECTIVE : INTERP_MODE_SMOOTH;

      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, &test_nir_options, "at_off_nir");
      nir_def *off = nir_imm_vec2(&b, 0.25f, -0.25f);
      nir_def *bary = nir_load_barycentric_at_offset(&b, 32, off, .interp_mode = imode);
      nir_def *val = nir_load_interpolated_input(&b, 1, 32, bary, nir_imm_int(&b, 0), .base = 0, .component = 0,
                                                 .dest_type = nir_type_float32,
                                                 .io_semantics = {.location = VARYING_SLOT_VAR0, .num_slots = 1});
      nir_def *dx;
      if (is_fallback) {
         nir_def *addr = nir_iadd_imm(&b, nir_u2u64(&b, nir_f2u32(&b, val)), 0x30000);
         nir_def *gv = nir_load_global(&b, 1, 32, addr, .align_mul = 4);
         dx = nir_ddx(&b, gv);
      } else {
         dx = nir_ddx(&b, val);
      }
      nir_def *out_v = nir_vec4(&b, val, dx, nir_imm_float(&b, 0.0f), nir_imm_float(&b, 1.0f));
      nir_store_output(&b, out_v, nir_imm_int(&b, 0), .base = 0, .write_mask = 0xf, .src_type = nir_type_float32,
                       .io_semantics.location = FRAG_RESULT_DATA0);

      CHECK(radv_nir_lower_sw_vrs(b.shader, true, RADV_RATE_NONE, false));
      nir_validate_shader(b.shader, "after at_offset sw_vrs lowering");

      CHECK(count_intrinsic(b.shader, nir_intrinsic_load_barycentric_at_offset) == 0);
      if (is_linear) {
         CHECK(count_intrinsic(b.shader, nir_intrinsic_load_barycentric_model) == 0);
         CHECK(count_intrinsic(b.shader, nir_intrinsic_load_barycentric_pixel) >= 1);
      } else {
         CHECK(count_intrinsic(b.shader, nir_intrinsic_load_barycentric_model) == 1);
      }
      if (!is_fallback) {
         CHECK(count_intrinsic(b.shader, nir_intrinsic_ddx) == 0);
      } else {
         CHECK(count_intrinsic(b.shader, nir_intrinsic_ddx) == 1);
         /* Verify Fallback Mode uses fine_pm (load_barycentric_model directly) rather than
          * coarse_pm so derivatives across the fine 2x2 quad remain non-zero. */
         bool found_fine_pm_add = false;
         nir_foreach_block (blk, nir_shader_get_entrypoint(b.shader)) {
            nir_foreach_instr (instr, blk) {
               if (instr->type != nir_instr_type_alu || nir_instr_as_alu(instr)->op != nir_op_fadd)
                  continue;
               nir_alu_instr *add = nir_instr_as_alu(instr);
               for (unsigned s = 0; s < 2; s++) {
                  nir_instr *src_i = nir_def_instr(add->src[s].src.ssa);
                  if (src_i->type == nir_instr_type_intrinsic &&
                      nir_instr_as_intrinsic(src_i)->intrinsic == nir_intrinsic_load_barycentric_model)
                     found_fine_pm_add = true;
               }
            }
         }
         CHECK(found_fine_pm_add);
      }
      ralloc_free(b.shader);
   }

   /* 1b. NIR-level ddx(AtSample) hoisting check: load_sample_positions_amd +
    *     load_rasterization_samples_amd + load_barycentric_at_offset must hoist in Full Mode. */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, &test_nir_options, "at_samp_hoist");
      nir_def *ns = nir_load_rasterization_samples_amd(&b);
      nir_def *sp = nir_fadd_imm(&b, nir_load_sample_positions_amd(&b, 32, nir_imm_int(&b, 1), ns), -0.5f);
      nir_def *bary = nir_load_barycentric_at_offset(&b, 32, sp, .interp_mode = INTERP_MODE_SMOOTH);
      nir_def *val = nir_load_interpolated_input(&b, 1, 32, bary, nir_imm_int(&b, 0), .base = 0, .component = 0,
                                                 .dest_type = nir_type_float32,
                                                 .io_semantics = {.location = VARYING_SLOT_VAR0, .num_slots = 1});
      nir_def *dx = nir_ddx(&b, val);
      nir_store_output(&b, nir_vec4(&b, val, dx, nir_imm_float(&b, 0.0f), nir_imm_float(&b, 1.0f)),
                       nir_imm_int(&b, 0), .base = 0, .write_mask = 0xf, .src_type = nir_type_float32,
                       .io_semantics.location = FRAG_RESULT_DATA0);
      CHECK(radv_nir_lower_sw_vrs(b.shader, true, RADV_RATE_NONE, false));
      nir_validate_shader(b.shader, "after at_sample ddx hoist");
      CHECK(count_intrinsic(b.shader, nir_intrinsic_load_barycentric_at_offset) == 0);
      CHECK(count_intrinsic(b.shader, nir_intrinsic_ddx) == 0);
      ralloc_free(b.shader);
   }

   struct radeon_info gpu;
   struct radv_compiler_info ci;
   init_bc250_test_compiler_info(&gpu, &ci, true);
   ci.key.use_ngg = 1;

   /* 2. End-to-end ACO compile on CHIP_GFX1013 for EvaluateAttributeSnapped (smooth +
    *    noperspective + ddx(AtOffset)), both static VRS and lazy fast_fs + sw_vrs_fs. */
   for (unsigned dyn_fsr = 0; dyn_fsr < 2; dyn_fsr++) {
      struct radv_graphics_state_key gfx_state;
      init_test_gfx_state(&ci, !dyn_fsr, !!dyn_fsr, &gfx_state);

      struct radv_shader_stage stages[MESA_VULKAN_SHADER_STAGES];
      memset(stages, 0, sizeof(stages));
      for (unsigned i = 0; i < MESA_VULKAN_SHADER_STAGES; i++) {
         stages[i].stage = MESA_SHADER_NONE;
         stages[i].next_stage = MESA_SHADER_NONE;
      }
      stages[MESA_SHADER_VERTEX].stage = MESA_SHADER_VERTEX;
      stages[MESA_SHADER_VERTEX].nir =
         build_vs_with_vars(&ci.nir_options[MESA_SHADER_VERTEX], 2, 0, false, false, 0, "atoff_vs");

      nir_builder fs_b =
         nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, &ci.nir_options[MESA_SHADER_FRAGMENT], "atoff_fs");
      set_test_wave64(fs_b.shader);
      nir_variable *vs0 = nir_variable_create(fs_b.shader, nir_var_shader_in, glsl_vec4_type(), "vs0");
      vs0->data.location = VARYING_SLOT_VAR0;
      vs0->data.interpolation = INTERP_MODE_SMOOTH;
      nir_variable *vn1 = nir_variable_create(fs_b.shader, nir_var_shader_in, glsl_vec4_type(), "vn1");
      vn1->data.location = VARYING_SLOT_VAR1;
      vn1->data.interpolation = INTERP_MODE_NOPERSPECTIVE;

      nir_def *off = nir_imm_vec2(&fs_b, 0.125f, -0.25f);
      nir_def *s_val = nir_interp_deref_at_offset(&fs_b, 4, 32, &nir_build_deref_var(&fs_b, vs0)->def, off);
      nir_def *n_val = nir_interp_deref_at_offset(&fs_b, 4, 32, &nir_build_deref_var(&fs_b, vn1)->def, off);
      nir_def *s_dx = nir_ddx(&fs_b, nir_channel(&fs_b, s_val, 0));
      nir_def *n_dy = nir_ddy(&fs_b, nir_channel(&fs_b, n_val, 1));
      nir_def *out_v =
         nir_vec4(&fs_b, nir_channel(&fs_b, s_val, 0), nir_channel(&fs_b, n_val, 1), s_dx, n_dy);
      nir_variable *out = nir_variable_create(fs_b.shader, nir_var_shader_out, glsl_vec4_type(), "out_color");
      out->data.location = FRAG_RESULT_DATA0;
      nir_store_var(&fs_b, out, out_v, 0xf);
      nir_shader_gather_info(fs_b.shader, nir_shader_get_entrypoint(fs_b.shader));
      stages[MESA_SHADER_FRAGMENT].stage = MESA_SHADER_FRAGMENT;
      stages[MESA_SHADER_FRAGMENT].nir = fs_b.shader;

      struct radv_shader_binary *binaries[MESA_VULKAN_SHADER_STAGES] = {NULL};
      struct radv_shader_debug_info debug[MESA_VULKAN_SHADER_STAGES] = {0};
      struct radv_shader_binary *gs_copy_binary = NULL;
      struct radv_shader_debug_info gs_copy_debug = {0};

      VkResult res = radv_graphics_shaders_compile(&ci, stages, &gfx_state, false, false, debug, binaries,
                                                   &gs_copy_debug, &gs_copy_binary);
      CHECK(res == VK_SUCCESS);
      CHECK(binaries[MESA_SHADER_FRAGMENT] != NULL);
      if (binaries[MESA_SHADER_FRAGMENT]) {
         const struct radv_shader_binary_legacy *leg =
            (const struct radv_shader_binary_legacy *)binaries[MESA_SHADER_FRAGMENT];
         CHECK(leg->exec_size > 0);
         CHECK(binaries[MESA_SHADER_FRAGMENT]->info.ps.reads_barycentric_model);
         if (!dyn_fsr) {
            CHECK(binaries[MESA_SHADER_FRAGMENT]->info.ps.uses_bc250_sw_vrs);
            CHECK(binary_has_gfx10_exec_wqm(binaries[MESA_SHADER_FRAGMENT]));
         } else {
            CHECK(!binaries[MESA_SHADER_FRAGMENT]->info.ps.uses_bc250_sw_vrs);
            CHECK(stages[MESA_SHADER_FRAGMENT].bc250_sw_vrs_nir != NULL);

            struct radv_bc250_sw_vrs_compile_input lazy_in;
            memset(&lazy_in, 0, sizeof(lazy_in));
            lazy_in.serialized_nir = stages[MESA_SHADER_FRAGMENT].bc250_sw_vrs_nir;
            lazy_in.serialized_nir_size = stages[MESA_SHADER_FRAGMENT].bc250_sw_vrs_nir_size;
            lazy_in.stage_key = stages[MESA_SHADER_FRAGMENT].key;
            lazy_in.layout = stages[MESA_SHADER_FRAGMENT].layout;
            lazy_in.gfx_state = gfx_state;
            lazy_in.gfx_state.vrs_may_be_enabled = true;
            lazy_in.gfx_state.bc250_sw_vrs_lazy = false;
            lazy_in.rate_route = RADV_RATE_NONE;

            struct radv_shader_debug_info lazy_dbg = {0};
            bool declined = true;
            struct radv_shader_binary *sw_bin =
               radv_compile_bc250_sw_vrs_fs_binary(&ci, &lazy_in, &lazy_dbg, &declined);
            CHECK(sw_bin != NULL);
            CHECK(!declined);
            if (sw_bin) {
               const struct radv_shader_binary_legacy *sw_leg = (const struct radv_shader_binary_legacy *)sw_bin;
               CHECK(sw_leg->exec_size > 0);
               CHECK(sw_bin->info.ps.uses_bc250_sw_vrs);
               CHECK(sw_bin->info.ps.reads_barycentric_model);
               CHECK(binary_has_gfx10_exec_wqm(sw_bin));
               free(sw_bin);
            }
         }
      }
      free(binaries[MESA_SHADER_VERTEX]);
      free(binaries[MESA_SHADER_FRAGMENT]);
      free(stages[MESA_SHADER_FRAGMENT].bc250_sw_vrs_nir);
      ralloc_free(stages[MESA_SHADER_VERTEX].nir);
      ralloc_free(stages[MESA_SHADER_FRAGMENT].nir);
   }

   /* 3. End-to-end ACO compile on CHIP_GFX1013 for AtCentroid (1x MSAA and 4x MSAA, static
    *    and lazy SW-VRS): verify lazy 1x fast_fs lowers centroid -> pixel while sw_vrs_fs
    *    preserves PERSP_CENTROID / LINEAR_CENTROID for exact leader evaluation. */
   const struct {
      unsigned samples;
      bool dyn_fsr;
   } centroid_cases[] = {
      {0, false},
      {0, true},
      {4, false},
      {4, true},
   };
   for (unsigned k = 0; k < ARRAY_SIZE(centroid_cases); k++) {
      struct radv_graphics_state_key gfx_state;
      init_test_gfx_state(&ci, !centroid_cases[k].dyn_fsr, centroid_cases[k].dyn_fsr, &gfx_state);
      gfx_state.ms.rasterization_samples = centroid_cases[k].samples;

      struct radv_shader_stage stages[MESA_VULKAN_SHADER_STAGES];
      memset(stages, 0, sizeof(stages));
      for (unsigned i = 0; i < MESA_VULKAN_SHADER_STAGES; i++) {
         stages[i].stage = MESA_SHADER_NONE;
         stages[i].next_stage = MESA_SHADER_NONE;
      }
      stages[MESA_SHADER_VERTEX].stage = MESA_SHADER_VERTEX;
      stages[MESA_SHADER_VERTEX].nir =
         build_vs_with_vars(&ci.nir_options[MESA_SHADER_VERTEX], 2, 0, false, false, 0, "cent_vs");

      nir_builder fs_b =
         nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, &ci.nir_options[MESA_SHADER_FRAGMENT], "cent_fs");
      set_test_wave64(fs_b.shader);
      nir_variable *vs0 = nir_variable_create(fs_b.shader, nir_var_shader_in, glsl_vec4_type(), "vs0");
      vs0->data.location = VARYING_SLOT_VAR0;
      vs0->data.interpolation = INTERP_MODE_SMOOTH;
      vs0->data.centroid = 1;
      nir_variable *vn1 = nir_variable_create(fs_b.shader, nir_var_shader_in, glsl_vec4_type(), "vn1");
      vn1->data.location = VARYING_SLOT_VAR1;
      vn1->data.interpolation = INTERP_MODE_NOPERSPECTIVE;
      vn1->data.centroid = 1;

      nir_def *out_v = nir_fadd(&fs_b, nir_load_var(&fs_b, vs0), nir_load_var(&fs_b, vn1));
      nir_variable *out = nir_variable_create(fs_b.shader, nir_var_shader_out, glsl_vec4_type(), "out_color");
      out->data.location = FRAG_RESULT_DATA0;
      nir_store_var(&fs_b, out, out_v, 0xf);
      nir_shader_gather_info(fs_b.shader, nir_shader_get_entrypoint(fs_b.shader));
      stages[MESA_SHADER_FRAGMENT].stage = MESA_SHADER_FRAGMENT;
      stages[MESA_SHADER_FRAGMENT].nir = fs_b.shader;

      struct radv_shader_binary *binaries[MESA_VULKAN_SHADER_STAGES] = {NULL};
      struct radv_shader_debug_info debug[MESA_VULKAN_SHADER_STAGES] = {0};
      struct radv_shader_binary *gs_copy_binary = NULL;
      struct radv_shader_debug_info gs_copy_debug = {0};

      VkResult res = radv_graphics_shaders_compile(&ci, stages, &gfx_state, false, false, debug, binaries,
                                                   &gs_copy_debug, &gs_copy_binary);
      CHECK(res == VK_SUCCESS);
      CHECK(binaries[MESA_SHADER_FRAGMENT] != NULL);
      if (binaries[MESA_SHADER_FRAGMENT]) {
         if (!centroid_cases[k].dyn_fsr) {
            CHECK(binaries[MESA_SHADER_FRAGMENT]->info.ps.uses_bc250_sw_vrs);
            CHECK(binaries[MESA_SHADER_FRAGMENT]->info.ps.reads_persp_centroid);
            CHECK(binaries[MESA_SHADER_FRAGMENT]->info.ps.reads_linear_centroid);
            CHECK(binary_has_gfx10_exec_wqm(binaries[MESA_SHADER_FRAGMENT]));
         } else {
            CHECK(!binaries[MESA_SHADER_FRAGMENT]->info.ps.uses_bc250_sw_vrs);
            if (centroid_cases[k].samples == 0) {
               CHECK(!binaries[MESA_SHADER_FRAGMENT]->info.ps.reads_persp_centroid);
               CHECK(!binaries[MESA_SHADER_FRAGMENT]->info.ps.reads_linear_centroid);
               CHECK(binaries[MESA_SHADER_FRAGMENT]->info.ps.reads_persp_center);
               CHECK(binaries[MESA_SHADER_FRAGMENT]->info.ps.reads_linear_center);
            } else {
               CHECK(binaries[MESA_SHADER_FRAGMENT]->info.ps.reads_persp_centroid);
               CHECK(binaries[MESA_SHADER_FRAGMENT]->info.ps.reads_linear_centroid);
            }
            CHECK(stages[MESA_SHADER_FRAGMENT].bc250_sw_vrs_nir != NULL);

            struct radv_bc250_sw_vrs_compile_input lazy_in;
            memset(&lazy_in, 0, sizeof(lazy_in));
            lazy_in.serialized_nir = stages[MESA_SHADER_FRAGMENT].bc250_sw_vrs_nir;
            lazy_in.serialized_nir_size = stages[MESA_SHADER_FRAGMENT].bc250_sw_vrs_nir_size;
            lazy_in.stage_key = stages[MESA_SHADER_FRAGMENT].key;
            lazy_in.layout = stages[MESA_SHADER_FRAGMENT].layout;
            lazy_in.gfx_state = gfx_state;
            lazy_in.gfx_state.vrs_may_be_enabled = true;
            lazy_in.gfx_state.bc250_sw_vrs_lazy = false;
            lazy_in.rate_route = RADV_RATE_NONE;

            struct radv_shader_debug_info lazy_dbg = {0};
            bool declined = true;
            struct radv_shader_binary *sw_bin =
               radv_compile_bc250_sw_vrs_fs_binary(&ci, &lazy_in, &lazy_dbg, &declined);
            CHECK(sw_bin != NULL);
            CHECK(!declined);
            if (sw_bin) {
               const struct radv_shader_binary_legacy *sw_leg = (const struct radv_shader_binary_legacy *)sw_bin;
               CHECK(sw_leg->exec_size > 0);
               CHECK(sw_bin->info.ps.uses_bc250_sw_vrs);
               CHECK(sw_bin->info.ps.reads_persp_centroid);
               CHECK(sw_bin->info.ps.reads_linear_centroid);
               CHECK(binary_has_gfx10_exec_wqm(sw_bin));
               free(sw_bin);
            }
         }
      }
      free(binaries[MESA_SHADER_VERTEX]);
      free(binaries[MESA_SHADER_FRAGMENT]);
      free(stages[MESA_SHADER_FRAGMENT].bc250_sw_vrs_nir);
      ralloc_free(stages[MESA_SHADER_VERTEX].nir);
      ralloc_free(stages[MESA_SHADER_FRAGMENT].nir);
   }

   /* 4. End-to-end ACO compile on CHIP_GFX1013 for AtSample (1x, 4x, and dynamic MSAA,
    *    smooth + noperspective, static VRS and lazy SW-VRS). */
   const struct {
      bool dyn_msaa;
      unsigned samples;
      bool dyn_fsr;
   } sample_cases[] = {
      {false, 0, false},
      {false, 4, false},
      {false, 4, true},
      {true, 0, true},
   };
   for (unsigned k = 0; k < ARRAY_SIZE(sample_cases); k++) {
      struct radv_graphics_state_key gfx_state;
      init_test_gfx_state(&ci, !sample_cases[k].dyn_fsr, sample_cases[k].dyn_fsr, &gfx_state);
      gfx_state.dynamic_rasterization_samples = sample_cases[k].dyn_msaa;
      gfx_state.ms.rasterization_samples = sample_cases[k].samples;

      struct radv_shader_stage stages[MESA_VULKAN_SHADER_STAGES];
      memset(stages, 0, sizeof(stages));
      for (unsigned i = 0; i < MESA_VULKAN_SHADER_STAGES; i++) {
         stages[i].stage = MESA_SHADER_NONE;
         stages[i].next_stage = MESA_SHADER_NONE;
      }
      stages[MESA_SHADER_VERTEX].stage = MESA_SHADER_VERTEX;
      stages[MESA_SHADER_VERTEX].nir =
         build_vs_with_vars(&ci.nir_options[MESA_SHADER_VERTEX], 2, 0, false, false, 0, "atsamp_vs");

      nir_builder fs_b =
         nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, &ci.nir_options[MESA_SHADER_FRAGMENT], "atsamp_fs");
      set_test_wave64(fs_b.shader);
      nir_variable *vs0 = nir_variable_create(fs_b.shader, nir_var_shader_in, glsl_vec4_type(), "vs0");
      vs0->data.location = VARYING_SLOT_VAR0;
      vs0->data.interpolation = INTERP_MODE_SMOOTH;
      nir_variable *vn1 = nir_variable_create(fs_b.shader, nir_var_shader_in, glsl_vec4_type(), "vn1");
      vn1->data.location = VARYING_SLOT_VAR1;
      vn1->data.interpolation = INTERP_MODE_NOPERSPECTIVE;

      nir_def *s_val = nir_interp_deref_at_sample(&fs_b, 4, 32, &nir_build_deref_var(&fs_b, vs0)->def,
                                                  nir_imm_int(&fs_b, 1));
      nir_def *n_val = nir_interp_deref_at_sample(&fs_b, 4, 32, &nir_build_deref_var(&fs_b, vn1)->def,
                                                  nir_imm_int(&fs_b, 2));
      nir_def *out_v = nir_fadd(&fs_b, s_val, n_val);
      nir_variable *out = nir_variable_create(fs_b.shader, nir_var_shader_out, glsl_vec4_type(), "out_color");
      out->data.location = FRAG_RESULT_DATA0;
      nir_store_var(&fs_b, out, out_v, 0xf);
      nir_shader_gather_info(fs_b.shader, nir_shader_get_entrypoint(fs_b.shader));
      stages[MESA_SHADER_FRAGMENT].stage = MESA_SHADER_FRAGMENT;
      stages[MESA_SHADER_FRAGMENT].nir = fs_b.shader;

      struct radv_shader_binary *binaries[MESA_VULKAN_SHADER_STAGES] = {NULL};
      struct radv_shader_debug_info debug[MESA_VULKAN_SHADER_STAGES] = {0};
      struct radv_shader_binary *gs_copy_binary = NULL;
      struct radv_shader_debug_info gs_copy_debug = {0};

      VkResult res = radv_graphics_shaders_compile(&ci, stages, &gfx_state, false, false, debug, binaries,
                                                   &gs_copy_debug, &gs_copy_binary);
      CHECK(res == VK_SUCCESS);
      CHECK(binaries[MESA_SHADER_FRAGMENT] != NULL);
      if (binaries[MESA_SHADER_FRAGMENT]) {
         const struct radv_shader_binary_legacy *leg =
            (const struct radv_shader_binary_legacy *)binaries[MESA_SHADER_FRAGMENT];
         CHECK(leg->exec_size > 0);
         if (!sample_cases[k].dyn_fsr) {
            CHECK(binaries[MESA_SHADER_FRAGMENT]->info.ps.uses_bc250_sw_vrs);
            CHECK(binary_has_gfx10_exec_wqm(binaries[MESA_SHADER_FRAGMENT]));
            if (sample_cases[k].samples > 0 || sample_cases[k].dyn_msaa)
               CHECK(binaries[MESA_SHADER_FRAGMENT]->info.ps.reads_barycentric_model);
         } else {
            CHECK(!binaries[MESA_SHADER_FRAGMENT]->info.ps.uses_bc250_sw_vrs);
            CHECK(stages[MESA_SHADER_FRAGMENT].bc250_sw_vrs_nir != NULL);

            struct radv_bc250_sw_vrs_compile_input lazy_in;
            memset(&lazy_in, 0, sizeof(lazy_in));
            lazy_in.serialized_nir = stages[MESA_SHADER_FRAGMENT].bc250_sw_vrs_nir;
            lazy_in.serialized_nir_size = stages[MESA_SHADER_FRAGMENT].bc250_sw_vrs_nir_size;
            lazy_in.stage_key = stages[MESA_SHADER_FRAGMENT].key;
            lazy_in.layout = stages[MESA_SHADER_FRAGMENT].layout;
            lazy_in.gfx_state = gfx_state;
            lazy_in.gfx_state.vrs_may_be_enabled = true;
            lazy_in.gfx_state.bc250_sw_vrs_lazy = false;
            lazy_in.rate_route = RADV_RATE_NONE;

            struct radv_shader_debug_info lazy_dbg = {0};
            bool declined = true;
            struct radv_shader_binary *sw_bin =
               radv_compile_bc250_sw_vrs_fs_binary(&ci, &lazy_in, &lazy_dbg, &declined);
            CHECK(sw_bin != NULL);
            CHECK(!declined);
            if (sw_bin) {
               const struct radv_shader_binary_legacy *sw_leg = (const struct radv_shader_binary_legacy *)sw_bin;
               CHECK(sw_leg->exec_size > 0);
               CHECK(sw_bin->info.ps.uses_bc250_sw_vrs);
               CHECK(sw_bin->info.ps.reads_barycentric_model);
               CHECK(binary_has_gfx10_exec_wqm(sw_bin));
               free(sw_bin);
            }
         }
      }
      free(binaries[MESA_SHADER_VERTEX]);
      free(binaries[MESA_SHADER_FRAGMENT]);
      free(stages[MESA_SHADER_FRAGMENT].bc250_sw_vrs_nir);
      ralloc_free(stages[MESA_SHADER_VERTEX].nir);
      ralloc_free(stages[MESA_SHADER_FRAGMENT].nir);
   }

   /* 5. AtOffset paired with a genuine 1x1 clamp (quad_swap_horizontal): must fall back
    *    cleanly to standard 1x1 lowering with zero unlowered at_offset reaching ACO. */
   {
      struct radv_graphics_state_key gfx_state;
      init_test_gfx_state(&ci, true, false, &gfx_state);

      struct radv_shader_stage stages[MESA_VULKAN_SHADER_STAGES];
      memset(stages, 0, sizeof(stages));
      for (unsigned i = 0; i < MESA_VULKAN_SHADER_STAGES; i++) {
         stages[i].stage = MESA_SHADER_NONE;
         stages[i].next_stage = MESA_SHADER_NONE;
      }
      stages[MESA_SHADER_VERTEX].stage = MESA_SHADER_VERTEX;
      stages[MESA_SHADER_VERTEX].nir =
         build_vs_with_vars(&ci.nir_options[MESA_SHADER_VERTEX], 2, 0, false, false, 0, "atoff_clamp_vs");

      nir_builder fs_b =
         nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, &ci.nir_options[MESA_SHADER_FRAGMENT], "atoff_clamp_fs");
      set_test_wave64(fs_b.shader);
      nir_variable *vs0 = nir_variable_create(fs_b.shader, nir_var_shader_in, glsl_vec4_type(), "vs0");
      vs0->data.location = VARYING_SLOT_VAR0;
      vs0->data.interpolation = INTERP_MODE_SMOOTH;
      nir_variable *vn1 = nir_variable_create(fs_b.shader, nir_var_shader_in, glsl_vec4_type(), "vn1");
      vn1->data.location = VARYING_SLOT_VAR1;
      vn1->data.interpolation = INTERP_MODE_NOPERSPECTIVE;

      nir_def *off = nir_imm_vec2(&fs_b, 0.25f, 0.25f);
      nir_def *s_val = nir_interp_deref_at_offset(&fs_b, 4, 32, &nir_build_deref_var(&fs_b, vs0)->def, off);
      nir_def *n_val = nir_interp_deref_at_offset(&fs_b, 4, 32, &nir_build_deref_var(&fs_b, vn1)->def, off);
      nir_def *qop = nir_quad_swap_horizontal(&fs_b, nir_channel(&fs_b, s_val, 0));
      nir_def *out_v = nir_vec4(&fs_b, qop, nir_channel(&fs_b, n_val, 1), nir_imm_float(&fs_b, 0.0f),
                                nir_imm_float(&fs_b, 1.0f));
      nir_variable *out = nir_variable_create(fs_b.shader, nir_var_shader_out, glsl_vec4_type(), "out_color");
      out->data.location = FRAG_RESULT_DATA0;
      nir_store_var(&fs_b, out, out_v, 0xf);
      nir_shader_gather_info(fs_b.shader, nir_shader_get_entrypoint(fs_b.shader));
      stages[MESA_SHADER_FRAGMENT].stage = MESA_SHADER_FRAGMENT;
      stages[MESA_SHADER_FRAGMENT].nir = fs_b.shader;

      struct radv_shader_binary *binaries[MESA_VULKAN_SHADER_STAGES] = {NULL};
      struct radv_shader_debug_info debug[MESA_VULKAN_SHADER_STAGES] = {0};
      struct radv_shader_binary *gs_copy_binary = NULL;
      struct radv_shader_debug_info gs_copy_debug = {0};

      VkResult res = radv_graphics_shaders_compile(&ci, stages, &gfx_state, false, false, debug, binaries,
                                                   &gs_copy_debug, &gs_copy_binary);
      CHECK(res == VK_SUCCESS);
      CHECK(binaries[MESA_SHADER_FRAGMENT] != NULL);
      if (binaries[MESA_SHADER_FRAGMENT]) {
         const struct radv_shader_binary_legacy *leg =
            (const struct radv_shader_binary_legacy *)binaries[MESA_SHADER_FRAGMENT];
         CHECK(leg->exec_size > 0);
         CHECK(binaries[MESA_SHADER_FRAGMENT]->info.ps.force_disable_vrs);
         CHECK(!binaries[MESA_SHADER_FRAGMENT]->info.ps.uses_bc250_sw_vrs);
         CHECK(binaries[MESA_SHADER_FRAGMENT]->info.ps.reads_barycentric_model);
      }
      free(binaries[MESA_SHADER_VERTEX]);
      free(binaries[MESA_SHADER_FRAGMENT]);
      ralloc_free(stages[MESA_SHADER_VERTEX].nir);
      ralloc_free(stages[MESA_SHADER_FRAGMENT].nir);
   }

   /* 6. Early/late eligibility lock under lazy SW-VRS when kill_z removes FRAG_RESULT_DEPTH
    *    during ac_nir_lower_ps_early: early deferrals were skipped (writes_z was true early),
    *    so bc250_sw_vrs_early_eligible MUST stay false and NEVER snapshot already-1x1-lowered NIR. */
   {
      struct radv_graphics_state_key gfx_state;
      init_test_gfx_state(&ci, false, true, &gfx_state);
      gfx_state.ps.epilog.ignore_depth_output = true;
      gfx_state.ps.epilog.lower_1bit_sample_mask_to_discard = true;

      struct radv_shader_stage stages[MESA_VULKAN_SHADER_STAGES];
      memset(stages, 0, sizeof(stages));
      for (unsigned i = 0; i < MESA_VULKAN_SHADER_STAGES; i++) {
         stages[i].stage = MESA_SHADER_NONE;
         stages[i].next_stage = MESA_SHADER_NONE;
      }
      stages[MESA_SHADER_VERTEX].stage = MESA_SHADER_VERTEX;
      stages[MESA_SHADER_VERTEX].nir =
         build_vs_with_vars(&ci.nir_options[MESA_SHADER_VERTEX], 2, 0, false, false, 0, "killz_lazy_vs");

      nir_builder fs_b =
         nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, &ci.nir_options[MESA_SHADER_FRAGMENT], "killz_lazy_fs");
      set_test_wave64(fs_b.shader);
      nir_variable *vs0 = nir_variable_create(fs_b.shader, nir_var_shader_in, glsl_vec4_type(), "vs0");
      vs0->data.location = VARYING_SLOT_VAR0;
      vs0->data.interpolation = INTERP_MODE_SMOOTH;
      vs0->data.centroid = 1;
      nir_variable *vs1 = nir_variable_create(fs_b.shader, nir_var_shader_in, glsl_vec4_type(), "vs1");
      vs1->data.location = VARYING_SLOT_VAR1;
      vs1->data.interpolation = INTERP_MODE_SMOOTH;

      nir_def *off = nir_imm_vec2(&fs_b, 0.25f, -0.25f);
      nir_def *c_val = nir_load_var(&fs_b, vs0);
      nir_def *o_val = nir_interp_deref_at_offset(&fs_b, 4, 32, &nir_build_deref_var(&fs_b, vs1)->def, off);
      nir_def *cov_in = nir_load_sample_mask_in(&fs_b);
      nir_def *cf = nir_u2f32(&fs_b, cov_in);
      nir_def *out_v = nir_fadd(&fs_b, nir_fadd(&fs_b, c_val, o_val), nir_vec4(&fs_b, cf, cf, cf, cf));
      nir_variable *out = nir_variable_create(fs_b.shader, nir_var_shader_out, glsl_vec4_type(), "out_color");
      out->data.location = FRAG_RESULT_DATA0;
      nir_store_var(&fs_b, out, out_v, 0xf);
      nir_variable *z_out = nir_variable_create(fs_b.shader, nir_var_shader_out, glsl_float_type(), "out_z");
      z_out->data.location = FRAG_RESULT_DEPTH;
      nir_store_var(&fs_b, z_out, nir_imm_float(&fs_b, 0.5f), 0x1);
      nir_variable *sm_out = nir_variable_create(fs_b.shader, nir_var_shader_out, glsl_uint_type(), "out_sm");
      sm_out->data.location = FRAG_RESULT_SAMPLE_MASK;
      nir_store_var(&fs_b, sm_out, cov_in, 0x1);
      fs_b.shader->info.fs.sample_mask_in_declared = true;
      fs_b.shader->info.fs.sample_mask_out_declared = true;
      nir_shader_gather_info(fs_b.shader, nir_shader_get_entrypoint(fs_b.shader));
      stages[MESA_SHADER_FRAGMENT].stage = MESA_SHADER_FRAGMENT;
      stages[MESA_SHADER_FRAGMENT].nir = fs_b.shader;

      struct radv_shader_binary *binaries[MESA_VULKAN_SHADER_STAGES] = {NULL};
      struct radv_shader_debug_info debug[MESA_VULKAN_SHADER_STAGES] = {0};
      struct radv_shader_binary *gs_copy_binary = NULL;
      struct radv_shader_debug_info gs_copy_debug = {0};

      VkResult res = radv_graphics_shaders_compile(&ci, stages, &gfx_state, false, false, debug, binaries,
                                                   &gs_copy_debug, &gs_copy_binary);
      CHECK(res == VK_SUCCESS);
      CHECK(binaries[MESA_SHADER_FRAGMENT] != NULL);
      CHECK(stages[MESA_SHADER_FRAGMENT].bc250_sw_vrs_nir == NULL);
      if (binaries[MESA_SHADER_FRAGMENT]) {
         const struct radv_shader_binary_legacy *leg =
            (const struct radv_shader_binary_legacy *)binaries[MESA_SHADER_FRAGMENT];
         CHECK(leg->exec_size > 0);
         CHECK(!binaries[MESA_SHADER_FRAGMENT]->info.ps.uses_bc250_sw_vrs);
      }
      free(binaries[MESA_SHADER_VERTEX]);
      free(binaries[MESA_SHADER_FRAGMENT]);
      free(stages[MESA_SHADER_FRAGMENT].bc250_sw_vrs_nir);
      ralloc_free(stages[MESA_SHADER_VERTEX].nir);
      ralloc_free(stages[MESA_SHADER_FRAGMENT].nir);
   }
}

static void
test_tier2_physical_device_caps_and_cache_keys(void)
{
   struct synthetic_vrs_pdev {
      struct radv_instance instance;
      struct radeon_winsys ws;
      struct radv_physical_device pdev;
   };

   /* 1. BC-250 Tier 1 (default OFF) vs Tier 2 (ON, with use_hiz=true and use_hiz=false),
    *    plus shaderBinaryUUID ^0x04 separation and cache_uuid invariance. */
   struct synthetic_vrs_pdev *t1 = calloc(1, sizeof(*t1));
   struct synthetic_vrs_pdev *t2_hiz = calloc(1, sizeof(*t2_hiz));
   struct synthetic_vrs_pdev *t2_nohiz = calloc(1, sizeof(*t2_nohiz));
   struct synthetic_vrs_pdev *phx = calloc(1, sizeof(*phx));
   CHECK(t1 && t2_hiz && t2_nohiz && phx);
   if (!t1 || !t2_hiz || !t2_nohiz || !phx) {
      free(t1);
      free(t2_hiz);
      free(t2_nohiz);
      free(phx);
      return;
   }

   struct synthetic_vrs_pdev *all[] = {t1, t2_hiz, t2_nohiz, phx};
   for (unsigned i = 0; i < ARRAY_SIZE(all); i++) {
      struct synthetic_vrs_pdev *sp = all[i];
      sp->instance.vk.app_info.api_version = VK_API_VERSION_1_4;
      sp->pdev.vk.instance = &sp->instance.vk;
      sp->pdev.ws = &sp->ws;
      sp->pdev.info.has_graphics = true;
      sp->pdev.info.ip[AMD_IP_GFX].num_queues = 1;
      sp->pdev.info.ip[AMD_IP_COMPUTE].num_queues = 1;
      sp->pdev.drirc.debug.force_vk_devicename = (char *)"";
   }

   /* BC-250 Tier 1 (default OFF) */
   t1->pdev.info.gfx_level = GFX10;
   t1->pdev.info.family = CHIP_GFX1013;
   t1->pdev.use_hiz = true;
   t1->pdev.bc250_sw_vrs = true;
   t1->pdev.bc250_sw_vrs_tier2 = false;
   memset(t1->pdev.cache_uuid, 0xA5, VK_UUID_SIZE);
   ac_fill_compiler_info(&t1->pdev.info, NULL, false);
   radv_physical_device_get_supported_extensions(&t1->pdev, &t1->pdev.vk.supported_extensions);
   radv_physical_device_get_features(&t1->pdev, &t1->pdev.vk.supported_features);
   radv_physical_device_get_properties(&t1->pdev);

   CHECK(t1->pdev.vk.supported_extensions.EXT_shader_object);
   CHECK(t1->pdev.vk.supported_features.shaderObject);
   CHECK(t1->pdev.vk.supported_features.pipelineFragmentShadingRate);
   CHECK(!t1->pdev.vk.supported_features.primitiveFragmentShadingRate);
   CHECK(!t1->pdev.vk.supported_features.attachmentFragmentShadingRate);
   CHECK(!t1->pdev.vk.supported_features.primitiveFragmentShadingRateMeshShader);
   CHECK(!t1->pdev.vk.properties.primitiveFragmentShadingRateWithMultipleViewports);
   CHECK(!t1->pdev.vk.properties.fragmentShadingRateNonTrivialCombinerOps);
   CHECK(!t1->pdev.vk.properties.fragmentShadingRateWithShaderSampleMask);
   CHECK(!t1->pdev.vk.properties.fragmentShadingRateStrictMultiplyCombiner);
   CHECK(!t1->pdev.vk.properties.fragmentShadingRateWithShaderDepthStencilWrites);
   CHECK(!t1->pdev.vk.properties.fragmentShadingRateWithFragmentShaderInterlock);
   CHECK(!t1->pdev.vk.properties.layeredShadingRateAttachments);

   /* BC-250 Tier 2 ON (both use_hiz=true and use_hiz=false) */
   struct synthetic_vrs_pdev *t2_list[] = {t2_hiz, t2_nohiz};
   for (unsigned i = 0; i < ARRAY_SIZE(t2_list); i++) {
      struct synthetic_vrs_pdev *sp = t2_list[i];
      sp->pdev.info.gfx_level = GFX10;
      sp->pdev.info.family = CHIP_GFX1013;
      sp->pdev.use_hiz = (i == 0);
      sp->pdev.bc250_sw_vrs = true;
      sp->pdev.bc250_sw_vrs_tier2 = true;
      memcpy(sp->pdev.cache_uuid, t1->pdev.cache_uuid, VK_UUID_SIZE);
      ac_fill_compiler_info(&sp->pdev.info, NULL, false);
      radv_physical_device_get_supported_extensions(&sp->pdev, &sp->pdev.vk.supported_extensions);
      radv_physical_device_get_features(&sp->pdev, &sp->pdev.vk.supported_features);
      radv_physical_device_get_properties(&sp->pdev);

      CHECK(!sp->pdev.vk.supported_extensions.EXT_shader_object);
      CHECK(!sp->pdev.vk.supported_features.shaderObject);
      CHECK(sp->pdev.vk.supported_features.pipelineFragmentShadingRate);
      CHECK(sp->pdev.vk.supported_features.primitiveFragmentShadingRate);
      CHECK(sp->pdev.vk.supported_features.attachmentFragmentShadingRate);
      CHECK(!sp->pdev.vk.supported_features.primitiveFragmentShadingRateMeshShader);
      CHECK(sp->pdev.vk.properties.minFragmentShadingRateAttachmentTexelSize.width == 8);
      CHECK(sp->pdev.vk.properties.minFragmentShadingRateAttachmentTexelSize.height == 8);
      CHECK(sp->pdev.vk.properties.maxFragmentShadingRateAttachmentTexelSize.width == 8);
      CHECK(sp->pdev.vk.properties.maxFragmentShadingRateAttachmentTexelSize.height == 8);
      CHECK(sp->pdev.vk.properties.primitiveFragmentShadingRateWithMultipleViewports);
      CHECK(sp->pdev.vk.properties.fragmentShadingRateNonTrivialCombinerOps);
      CHECK(sp->pdev.vk.properties.fragmentShadingRateWithShaderSampleMask);
      CHECK(sp->pdev.vk.properties.fragmentShadingRateStrictMultiplyCombiner);
      CHECK(!sp->pdev.vk.properties.fragmentShadingRateWithShaderDepthStencilWrites);
      CHECK(!sp->pdev.vk.properties.fragmentShadingRateWithFragmentShaderInterlock);
      CHECK(!sp->pdev.vk.properties.layeredShadingRateAttachments);
   }

   /* shaderBinaryUUID XORs 0x04 on Tier 2 while non-zero pipelineCacheUUID stays invariant. */
   CHECK(t1->pdev.vk.properties.pipelineCacheUUID[0] == 0xA5);
   CHECK(memcmp(t1->pdev.vk.properties.pipelineCacheUUID, t2_hiz->pdev.vk.properties.pipelineCacheUUID,
                VK_UUID_SIZE) == 0);
   CHECK(memcmp(t1->pdev.vk.properties.shaderBinaryUUID, t2_hiz->pdev.vk.properties.shaderBinaryUUID,
                VK_UUID_SIZE - 1) == 0);
   CHECK((t1->pdev.vk.properties.shaderBinaryUUID[VK_UUID_SIZE - 1] ^ 0x04) ==
         t2_hiz->pdev.vk.properties.shaderBinaryUUID[VK_UUID_SIZE - 1]);

   /* Non-BC250 GFX11 (Phoenix): native HW VRS and shaderObject unaffected (bc250_sw_vrs=0, tier2=0). */
   phx->pdev.info.gfx_level = GFX11;
   phx->pdev.info.family = CHIP_PHOENIX;
   phx->pdev.bc250_sw_vrs = false;
   phx->pdev.bc250_sw_vrs_tier2 = false;
   ac_fill_compiler_info(&phx->pdev.info, NULL, false);
   radv_physical_device_get_supported_extensions(&phx->pdev, &phx->pdev.vk.supported_extensions);
   radv_physical_device_get_features(&phx->pdev, &phx->pdev.vk.supported_features);
   radv_physical_device_get_properties(&phx->pdev);
   CHECK(phx->pdev.vk.supported_extensions.EXT_shader_object);
   CHECK(phx->pdev.vk.supported_features.shaderObject);
   CHECK(phx->pdev.vk.supported_features.pipelineFragmentShadingRate);
   CHECK(phx->pdev.vk.supported_features.primitiveFragmentShadingRate);
   CHECK(phx->pdev.vk.supported_features.attachmentFragmentShadingRate);
   CHECK(phx->pdev.vk.properties.minFragmentShadingRateAttachmentTexelSize.width == 8);
   CHECK(phx->pdev.vk.properties.minFragmentShadingRateAttachmentTexelSize.height == 8);
   CHECK(phx->pdev.vk.properties.fragmentShadingRateNonTrivialCombinerOps);
   CHECK(phx->pdev.vk.properties.fragmentShadingRateStrictMultiplyCombiner);

   free(t1);
   free(t2_hiz);
   free(t2_nohiz);
   free(phx);

   /* 2. radv_hash_graphics_spirv_to_nir separation: Tier 2 diverges from Tier 1 on VS, GS,
    *    and MESH (where HW PSR lowering is skipped), while FS and TES stay identical. */
   struct radeon_info gpu0, gpu1;
   struct radv_compiler_info ci0, ci1;
   init_bc250_test_compiler_info(&gpu0, &ci0, false);
   init_bc250_test_compiler_info(&gpu1, &ci1, true);

   struct radv_spirv_to_nir_options opts;
   memset(&opts, 0, sizeof(opts));

   const mesa_shader_stage all_stages[] = {
      MESA_SHADER_VERTEX,
      MESA_SHADER_TESS_EVAL,
      MESA_SHADER_GEOMETRY,
      MESA_SHADER_MESH,
      MESA_SHADER_FRAGMENT,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(all_stages); i++) {
      struct radv_shader_stage st;
      memset(&st, 0, sizeof(st));
      st.stage = all_stages[i];
      st.shader_blake3[0] = (uint8_t)(0x40 + i);

      blake3_hash h0, h1, h0_repeat;
      radv_hash_graphics_spirv_to_nir(h0, &ci0, &st, &opts);
      radv_hash_graphics_spirv_to_nir(h0_repeat, &ci0, &st, &opts);
      radv_hash_graphics_spirv_to_nir(h1, &ci1, &st, &opts);

      CHECK(memcmp(h0, h0_repeat, sizeof(blake3_hash)) == 0);
      const bool expect_diff =
         (all_stages[i] == MESA_SHADER_VERTEX || all_stages[i] == MESA_SHADER_GEOMETRY ||
          all_stages[i] == MESA_SHADER_MESH);
      CHECK((memcmp(h0, h1, sizeof(blake3_hash)) != 0) == expect_diff);
   }
}

static void
test_non_vrs_bit_identical_binary(void)
{
   /* 1. GFX10.1 (CHIP_GFX1013): Tier 1 (sw_vrs_tier2 = 0) vs Tier 2 (sw_vrs_tier2 = 1) must
    *    produce bit-identical VS and FS binaries when VRS/PSR is inactive. */
   {
      struct radeon_info gpu0, gpu1;
      struct radv_compiler_info ci0, ci1;
      init_bc250_test_compiler_info(&gpu0, &ci0, false);
      init_bc250_test_compiler_info(&gpu1, &ci1, true);
      ci0.key.use_ngg = 1;
      ci1.key.use_ngg = 1;

      struct radv_graphics_state_key key0, key1;
      init_test_gfx_state(&ci0, false, true, &key0);
      init_test_gfx_state(&ci1, false, true, &key1);

      struct radv_shader_stage st0[MESA_VULKAN_SHADER_STAGES], st1[MESA_VULKAN_SHADER_STAGES];
      memset(st0, 0, sizeof(st0));
      memset(st1, 0, sizeof(st1));
      for (unsigned i = 0; i < MESA_VULKAN_SHADER_STAGES; i++) {
         st0[i].stage = MESA_SHADER_NONE;
         st0[i].next_stage = MESA_SHADER_NONE;
         st1[i].stage = MESA_SHADER_NONE;
         st1[i].next_stage = MESA_SHADER_NONE;
      }
      st0[MESA_SHADER_VERTEX].stage = MESA_SHADER_VERTEX;
      st0[MESA_SHADER_VERTEX].nir =
         build_vs_with_vars(&ci0.nir_options[MESA_SHADER_VERTEX], 2, 1, false, false, 0, "novrs_vs");
      st0[MESA_SHADER_FRAGMENT].stage = MESA_SHADER_FRAGMENT;
      st0[MESA_SHADER_FRAGMENT].nir =
         build_sample_and_fragcoord_fs(&ci0.nir_options[MESA_SHADER_FRAGMENT], false, "novrs_fs");
      set_test_wave64(st0[MESA_SHADER_FRAGMENT].nir);

      st1[MESA_SHADER_VERTEX].stage = MESA_SHADER_VERTEX;
      st1[MESA_SHADER_VERTEX].nir =
         build_vs_with_vars(&ci1.nir_options[MESA_SHADER_VERTEX], 2, 1, false, false, 0, "novrs_vs");
      st1[MESA_SHADER_FRAGMENT].stage = MESA_SHADER_FRAGMENT;
      st1[MESA_SHADER_FRAGMENT].nir =
         build_sample_and_fragcoord_fs(&ci1.nir_options[MESA_SHADER_FRAGMENT], false, "novrs_fs");
      set_test_wave64(st1[MESA_SHADER_FRAGMENT].nir);

      struct radv_shader_binary *bin0[MESA_VULKAN_SHADER_STAGES] = {NULL};
      struct radv_shader_binary *bin1[MESA_VULKAN_SHADER_STAGES] = {NULL};
      struct radv_shader_debug_info dbg0[MESA_VULKAN_SHADER_STAGES] = {0};
      struct radv_shader_debug_info dbg1[MESA_VULKAN_SHADER_STAGES] = {0};
      struct radv_shader_binary *gs0 = NULL, *gs1 = NULL;
      struct radv_shader_debug_info gsd0 = {0}, gsd1 = {0};

      CHECK(radv_graphics_shaders_compile(&ci0, st0, &key0, false, false, dbg0, bin0, &gsd0, &gs0) == VK_SUCCESS);
      CHECK(radv_graphics_shaders_compile(&ci1, st1, &key1, false, false, dbg1, bin1, &gsd1, &gs1) == VK_SUCCESS);

      const mesa_shader_stage check_stages[] = {MESA_SHADER_VERTEX, MESA_SHADER_FRAGMENT};
      for (unsigned idx = 0; idx < ARRAY_SIZE(check_stages); idx++) {
         const mesa_shader_stage s = check_stages[idx];
         CHECK(bin0[s] != NULL && bin1[s] != NULL);
         if (!bin0[s] || !bin1[s])
            continue;
         CHECK(bin0[s]->type == RADV_BINARY_TYPE_LEGACY && bin1[s]->type == RADV_BINARY_TYPE_LEGACY);
         const struct radv_shader_binary_legacy *l0 = (const struct radv_shader_binary_legacy *)bin0[s];
         const struct radv_shader_binary_legacy *l1 = (const struct radv_shader_binary_legacy *)bin1[s];
         CHECK(l0->code_size == l1->code_size);
         CHECK(l0->exec_size == l1->exec_size);
         CHECK(l0->exec_size > 0);
         CHECK(memcmp(l0->data + l0->stats_size, l1->data + l1->stats_size, l0->code_size) == 0);
         CHECK(bin0[s]->config.num_sgprs == bin1[s]->config.num_sgprs);
         CHECK(bin0[s]->config.num_vgprs == bin1[s]->config.num_vgprs);
         CHECK(memcmp(&bin0[s]->info.user_sgprs_locs, &bin1[s]->info.user_sgprs_locs,
                      sizeof(bin0[s]->info.user_sgprs_locs)) == 0);
      }

      for (unsigned idx = 0; idx < ARRAY_SIZE(check_stages); idx++) {
         const mesa_shader_stage s = check_stages[idx];
         free(bin0[s]);
         free(bin1[s]);
         free(st0[s].bc250_sw_vrs_nir);
         free(st1[s].bc250_sw_vrs_nir);
         ralloc_free(st0[s].nir);
         ralloc_free(st1[s].nir);
      }
   }

   /* 2. GFX11 (CHIP_PHOENIX): verify clean compilation with zero BC-250 SW-VRS info/args
    *    leakage (bc250_sw_vrs = 0, sw_vrs_tier2 = 0). */
   {
      struct radeon_info gpu;
      memset(&gpu, 0, sizeof(gpu));
      gpu.gfx_level = GFX11;
      gpu.family = CHIP_PHOENIX;
      gpu.pc_lines = 64;
      ac_fill_compiler_info(&gpu, NULL, false);

      struct radv_compiler_info ci;
      memset(&ci, 0, sizeof(ci));
      ci.ac = &gpu.compiler_info;
      ci.hw.address32_hi = 0x1000u;
      ci.key.ps_wave_size = 64;
      ci.key.ge_wave_size = 64;
      ci.key.use_ngg = 1;
      ci.debug.family = CHIP_PHOENIX;
      radv_init_ps_epilog_format_infos(&ci);
      radv_get_nir_options(&ci);

      struct radv_graphics_state_key key;
      init_test_gfx_state(&ci, false, true, &key);
      CHECK(key.vrs_may_be_enabled && !key.bc250_sw_vrs_lazy);

      struct radv_shader_stage st[MESA_VULKAN_SHADER_STAGES];
      memset(st, 0, sizeof(st));
      for (unsigned i = 0; i < MESA_VULKAN_SHADER_STAGES; i++) {
         st[i].stage = MESA_SHADER_NONE;
         st[i].next_stage = MESA_SHADER_NONE;
      }
      st[MESA_SHADER_VERTEX].stage = MESA_SHADER_VERTEX;
      st[MESA_SHADER_VERTEX].nir =
         build_vs_with_vars(&ci.nir_options[MESA_SHADER_VERTEX], 2, 1, false, false, 0, "gfx11_novrs_vs");
      st[MESA_SHADER_FRAGMENT].stage = MESA_SHADER_FRAGMENT;
      st[MESA_SHADER_FRAGMENT].nir =
         build_sample_and_fragcoord_fs(&ci.nir_options[MESA_SHADER_FRAGMENT], false, "gfx11_novrs_fs");
      set_test_wave64(st[MESA_SHADER_FRAGMENT].nir);

      struct radv_shader_binary *bin[MESA_VULKAN_SHADER_STAGES] = {NULL};
      struct radv_shader_debug_info dbg[MESA_VULKAN_SHADER_STAGES] = {0};
      struct radv_shader_binary *gs = NULL;
      struct radv_shader_debug_info gsd = {0};

      CHECK(radv_graphics_shaders_compile(&ci, st, &key, false, false, dbg, bin, &gsd, &gs) == VK_SUCCESS);
      CHECK(bin[MESA_SHADER_VERTEX] != NULL && bin[MESA_SHADER_FRAGMENT] != NULL);
      if (bin[MESA_SHADER_VERTEX] && bin[MESA_SHADER_FRAGMENT]) {
         const struct radv_shader_binary_legacy *lvs = (const struct radv_shader_binary_legacy *)bin[MESA_SHADER_VERTEX];
         const struct radv_shader_binary_legacy *lfs =
            (const struct radv_shader_binary_legacy *)bin[MESA_SHADER_FRAGMENT];
         CHECK(lvs->exec_size > 0 && lfs->exec_size > 0);
         CHECK(bin[MESA_SHADER_VERTEX]->info.outinfo.bc250_psr_route == RADV_RATE_NONE);
         CHECK(!bin[MESA_SHADER_FRAGMENT]->info.ps.uses_bc250_sw_vrs);
         CHECK(bin[MESA_SHADER_FRAGMENT]->info.ps.bc250_psr_route == RADV_RATE_NONE);
         CHECK(!bin[MESA_SHADER_FRAGMENT]->info.ps.prim_shading_rate_input);
         CHECK(bin[MESA_SHADER_FRAGMENT]->info.user_sgprs_locs.shader_data[AC_UD_PS_SW_VRS_STATE].sgpr_idx == -1);
         CHECK(st[MESA_SHADER_FRAGMENT].bc250_sw_vrs_nir == NULL);
      }
      free(bin[MESA_SHADER_VERTEX]);
      free(bin[MESA_SHADER_FRAGMENT]);
      ralloc_free(st[MESA_SHADER_VERTEX].nir);
      ralloc_free(st[MESA_SHADER_FRAGMENT].nir);
   }
}

static void
test_force_disable_vrs_frag_pos_tier2_gate(void)
{
   /* Verify FS with radv_force_disable_vrs (depth write) reading gl_FragCoord.xy under both
    * dynamic lazy FSR and static VRS: Tier 1 (sw_vrs_tier2 = false) keeps the exact Tier 1
    * frag_pos pass schedule, and Tier 2 (sw_vrs_tier2 = true) lowers frag_pos cleanly without
    * producing a SW-VRS variant. */
   for (unsigned mode = 0; mode < 2; mode++) {
      const bool lazy_mode = (mode == 0);
      struct radeon_info gpu0, gpu1;
      struct radv_compiler_info ci0, ci1;
      init_bc250_test_compiler_info(&gpu0, &ci0, false);
      init_bc250_test_compiler_info(&gpu1, &ci1, true);
      ci0.key.use_ngg = 1;
      ci1.key.use_ngg = 1;

      struct radv_graphics_state_key key0, key1;
      radv_graphics_state_key_init(&ci0, &key0);
      radv_bc250_sw_vrs_configure_key(&ci0, true, !lazy_mode, lazy_mode, &key0);
      radv_graphics_state_key_init(&ci1, &key1);
      radv_bc250_sw_vrs_configure_key(&ci1, true, !lazy_mode, lazy_mode, &key1);
      CHECK(key0.bc250_sw_vrs_lazy == lazy_mode && key0.vrs_may_be_enabled == !lazy_mode);
      CHECK(key1.bc250_sw_vrs_lazy == lazy_mode && key1.vrs_may_be_enabled == !lazy_mode);

      struct radv_shader_stage st0[MESA_VULKAN_SHADER_STAGES], st1[MESA_VULKAN_SHADER_STAGES];
      memset(st0, 0, sizeof(st0));
      memset(st1, 0, sizeof(st1));
      for (unsigned i = 0; i < MESA_VULKAN_SHADER_STAGES; i++) {
         st0[i].stage = MESA_SHADER_NONE;
         st0[i].next_stage = MESA_SHADER_NONE;
         st1[i].stage = MESA_SHADER_NONE;
         st1[i].next_stage = MESA_SHADER_NONE;
      }
      st0[MESA_SHADER_VERTEX].stage = MESA_SHADER_VERTEX;
      st0[MESA_SHADER_VERTEX].nir =
         build_vs_with_vars(&ci0.nir_options[MESA_SHADER_VERTEX], 1, 1, false, false, 0, "fdvrs_vs");
      st0[MESA_SHADER_FRAGMENT].stage = MESA_SHADER_FRAGMENT;
      st0[MESA_SHADER_FRAGMENT].nir =
         build_sample_and_fragcoord_fs(&ci0.nir_options[MESA_SHADER_FRAGMENT], true, "fdvrs_fs");
      set_test_wave64(st0[MESA_SHADER_FRAGMENT].nir);

      st1[MESA_SHADER_VERTEX].stage = MESA_SHADER_VERTEX;
      st1[MESA_SHADER_VERTEX].nir =
         build_vs_with_vars(&ci1.nir_options[MESA_SHADER_VERTEX], 1, 1, false, false, 0, "fdvrs_vs");
      st1[MESA_SHADER_FRAGMENT].stage = MESA_SHADER_FRAGMENT;
      st1[MESA_SHADER_FRAGMENT].nir =
         build_sample_and_fragcoord_fs(&ci1.nir_options[MESA_SHADER_FRAGMENT], true, "fdvrs_fs");
      set_test_wave64(st1[MESA_SHADER_FRAGMENT].nir);

      struct radv_shader_binary *bin0[MESA_VULKAN_SHADER_STAGES] = {NULL};
      struct radv_shader_binary *bin1[MESA_VULKAN_SHADER_STAGES] = {NULL};
      struct radv_shader_debug_info dbg0[MESA_VULKAN_SHADER_STAGES] = {0};
      struct radv_shader_debug_info dbg1[MESA_VULKAN_SHADER_STAGES] = {0};
      struct radv_shader_binary *gs0 = NULL, *gs1 = NULL;
      struct radv_shader_debug_info gsd0 = {0}, gsd1 = {0};

      CHECK(radv_graphics_shaders_compile(&ci0, st0, &key0, false, false, dbg0, bin0, &gsd0, &gs0) == VK_SUCCESS);
      CHECK(radv_graphics_shaders_compile(&ci1, st1, &key1, false, false, dbg1, bin1, &gsd1, &gs1) == VK_SUCCESS);

      CHECK(bin0[MESA_SHADER_FRAGMENT] != NULL && bin1[MESA_SHADER_FRAGMENT] != NULL);
      if (bin0[MESA_SHADER_FRAGMENT] && bin1[MESA_SHADER_FRAGMENT]) {
         const struct radv_shader_binary_legacy *l0 =
            (const struct radv_shader_binary_legacy *)bin0[MESA_SHADER_FRAGMENT];
         const struct radv_shader_binary_legacy *l1 =
            (const struct radv_shader_binary_legacy *)bin1[MESA_SHADER_FRAGMENT];
         CHECK(!bin0[MESA_SHADER_FRAGMENT]->info.ps.uses_bc250_sw_vrs);
         CHECK(!bin1[MESA_SHADER_FRAGMENT]->info.ps.uses_bc250_sw_vrs);
         CHECK(st0[MESA_SHADER_FRAGMENT].bc250_sw_vrs_nir == NULL);
         CHECK(st1[MESA_SHADER_FRAGMENT].bc250_sw_vrs_nir == NULL);
         CHECK(count_intrinsic(st0[MESA_SHADER_FRAGMENT].nir, nir_intrinsic_load_frag_coord_xy) == 0);
         CHECK(count_intrinsic(st1[MESA_SHADER_FRAGMENT].nir, nir_intrinsic_load_frag_coord_xy) == 0);
         CHECK(l0->exec_size > 0 && l1->exec_size > 0);
         CHECK(bin0[MESA_SHADER_FRAGMENT]->info.ps.reads_frag_coord_mask ==
               bin1[MESA_SHADER_FRAGMENT]->info.ps.reads_frag_coord_mask);
         if (!lazy_mode) {
            CHECK(l0->code_size == l1->code_size);
            CHECK(memcmp(l0->data + l0->stats_size, l1->data + l1->stats_size, l0->code_size) == 0);
         }
      }

      for (unsigned s = 0; s < MESA_VULKAN_SHADER_STAGES; s++) {
         free(bin0[s]);
         free(bin1[s]);
         free(st0[s].bc250_sw_vrs_nir);
         free(st1[s].bc250_sw_vrs_nir);
         ralloc_free(st0[s].nir);
         ralloc_free(st1[s].nir);
      }
   }
}

struct sw_vrs_mock_bo {
   struct radeon_winsys_bo base;
   void *cpu;
};

struct sw_vrs_mock_ws {
   struct radeon_winsys base;
   struct radeon_info info;
   uint64_t next_va;
   struct sw_vrs_mock_bo *bos[512];
   unsigned bo_count;
   struct radeon_winsys_bo *added_bos[512];
   unsigned added_bo_count;
   unsigned ib2_calls;
   unsigned patched_calls;
};

static void *VKAPI_PTR
sw_vrs_vk_alloc(void *user, size_t size, size_t align, VkSystemAllocationScope scope)
{
   (void)user;
   (void)scope;
   if (align < sizeof(void *))
      align = sizeof(void *);
#ifdef _WIN32
   return _aligned_malloc(MAX2(size, 1u), align);
#else
   void *p = NULL;
   if (posix_memalign(&p, align, MAX2(size, 1u)) != 0)
      return NULL;
   return p;
#endif
}

static void *VKAPI_PTR
sw_vrs_vk_realloc(void *user, void *orig, size_t size, size_t align, VkSystemAllocationScope scope)
{
   (void)user;
   (void)scope;
   if (align < sizeof(void *))
      align = sizeof(void *);
#ifdef _WIN32
   if (!orig)
      return _aligned_malloc(MAX2(size, 1u), align);
   return _aligned_realloc(orig, MAX2(size, 1u), align);
#else
   (void)align;
   return realloc(orig, MAX2(size, 1u));
#endif
}

static void VKAPI_PTR
sw_vrs_vk_free(void *user, void *ptr)
{
   (void)user;
#ifdef _WIN32
   _aligned_free(ptr);
#else
   free(ptr);
#endif
}

static const VkAllocationCallbacks sw_vrs_vk_allocator = {
   .pfnAllocation = sw_vrs_vk_alloc,
   .pfnReallocation = sw_vrs_vk_realloc,
   .pfnFree = sw_vrs_vk_free,
};

static VkResult
sw_vrs_mock_buffer_create(struct radeon_winsys *_ws, uint64_t size, unsigned alignment, enum radeon_bo_domain domain,
                          enum radeon_bo_flag flags, unsigned priority, uint64_t address, struct radv_image *image,
                          struct radeon_winsys_bo **out_bo)
{
   (void)domain;
   (void)flags;
   (void)priority;
   (void)image;
   struct sw_vrs_mock_ws *ws = (struct sw_vrs_mock_ws *)_ws;
   struct sw_vrs_mock_bo *bo = calloc(1, sizeof(*bo));
   if (!bo)
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   bo->cpu = calloc(1, (size_t)MAX2(size, 4096ull));
   if (!bo->cpu) {
      free(bo);
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   }
   uint64_t align_mask = MAX2((uint64_t)alignment, 4096ull) - 1ull;
   if (address) {
      bo->base.va = address;
   } else {
      ws->next_va = (ws->next_va + align_mask) & ~align_mask;
      bo->base.va = ws->next_va;
      ws->next_va += (size + 0xffffull) & ~0xffffull;
   }
   bo->base.size = size;
   if (ws->bo_count < ARRAY_SIZE(ws->bos))
      ws->bos[ws->bo_count++] = bo;
   *out_bo = &bo->base;
   return VK_SUCCESS;
}

static void
sw_vrs_mock_buffer_destroy(struct radeon_winsys *_ws, struct radeon_winsys_bo *_bo)
{
   struct sw_vrs_mock_ws *ws = (struct sw_vrs_mock_ws *)_ws;
   struct sw_vrs_mock_bo *bo = (struct sw_vrs_mock_bo *)_bo;
   for (unsigned i = 0; i < ws->bo_count; i++) {
      if (ws->bos[i] == bo) {
         ws->bos[i] = ws->bos[--ws->bo_count];
         break;
      }
   }
   free(bo->cpu);
   free(bo);
}

static void *
sw_vrs_mock_find_cpu(const struct sw_vrs_mock_ws *ws, uint64_t va)
{
   for (unsigned i = 0; i < ws->bo_count; i++) {
      const struct sw_vrs_mock_bo *bo = ws->bos[i];
      if (va >= bo->base.va && va < bo->base.va + bo->base.size)
         return (uint8_t *)bo->cpu + (va - bo->base.va);
   }
   return NULL;
}

static struct radeon_info *
sw_vrs_mock_query_info(struct radeon_winsys *_ws)
{
   return &((struct sw_vrs_mock_ws *)_ws)->info;
}

static uint64_t
sw_vrs_mock_query_value(struct radeon_winsys *_ws, enum radeon_value_id value)
{
   (void)_ws;
   (void)value;
   return 0;
}

static enum radeon_bo_domain
sw_vrs_mock_cs_domain(const struct radeon_winsys *_ws)
{
   (void)_ws;
   return RADEON_DOMAIN_GTT;
}

static void
sw_vrs_mock_cs_add_buffer(struct ac_cmdbuf *_cs, struct radeon_winsys_bo *bo)
{
   struct radv_winsys_cs *cs = radv_winsys_cs(_cs);
   struct sw_vrs_mock_ws *ws = (struct sw_vrs_mock_ws *)cs->ws;
   if (!cs->is_secondary && bo && ws->added_bo_count < ARRAY_SIZE(ws->added_bos))
      ws->added_bos[ws->added_bo_count++] = bo;
}

static struct ac_cmdbuf *
sw_vrs_mock_cs_create(struct radeon_winsys *_ws, enum amd_ip_type ip_type, bool is_secondary)
{
   struct radv_winsys_cs *cs = calloc(1, sizeof(*cs));
   if (!cs)
      return NULL;
   cs->ws = _ws;
   cs->hw_ip = ip_type;
   cs->is_secondary = is_secondary;
   cs->chain_ib = true;
   cs->status = VK_SUCCESS;
   if (radv_winsys_cs_get_new_ib(cs, 65536) != VK_SUCCESS) {
      free(cs);
      return NULL;
   }
   return &cs->base;
}

static void
sw_vrs_mock_cs_destroy(struct ac_cmdbuf *_cs)
{
   struct radv_winsys_cs *cs = radv_winsys_cs(_cs);
   radv_winsys_cs_destroy(cs);
   free(cs);
}

static VkResult
sw_vrs_mock_cs_finalize(struct ac_cmdbuf *_cs)
{
   return radv_winsys_cs_finalize_ib(_cs, false);
}

static void
sw_vrs_mock_cs_reset(struct ac_cmdbuf *_cs)
{
   radv_winsys_cs_reset(radv_winsys_cs(_cs));
}

static void
sw_vrs_mock_cs_execute_secondary(struct ac_cmdbuf *_parent, struct ac_cmdbuf *_child, bool allow_ib2)
{
   struct radv_winsys_cs *parent = radv_winsys_cs(_parent);
   struct sw_vrs_mock_ws *ws = (struct sw_vrs_mock_ws *)parent->ws;
   if (!parent->is_secondary && allow_ib2 && parent->hw_ip == AMD_IP_GFX)
      ws->ib2_calls++;
   radv_winsys_cs_execute_secondary(parent, radv_winsys_cs(_child), allow_ib2);
}

static bool
sw_vrs_mock_cs_execute_secondary_patched(struct ac_cmdbuf *_parent, struct ac_cmdbuf *_child,
                                         struct radv_winsys_cs_patch *patches, unsigned num_patches,
                                         bool rebase_only)
{
   struct radv_winsys_cs *parent = radv_winsys_cs(_parent);
   struct sw_vrs_mock_ws *ws = (struct sw_vrs_mock_ws *)parent->ws;
   ws->patched_calls++;
   return radv_winsys_cs_execute_secondary_patched(parent, radv_winsys_cs(_child), patches, num_patches, rebase_only);
}

static void *
sw_vrs_mock_buffer_map(struct radeon_winsys *_ws, struct radeon_winsys_bo *_bo, bool use_fixed_addr, void *fixed_addr)
{
   (void)_ws;
   (void)use_fixed_addr;
   (void)fixed_addr;
   struct sw_vrs_mock_bo *bo = (struct sw_vrs_mock_bo *)_bo;
   return bo->cpu;
}

static bool
sw_vrs_mock_buffer_unmap(struct radeon_winsys *_ws, struct radeon_winsys_bo *_bo, bool replace)
{
   (void)_ws;
   (void)_bo;
   (void)replace;
   return true;
}

static struct radv_shader_part *
sw_vrs_test_create_ps_epilog(struct radv_device *device, const void *_key)
{
   return radv_create_ps_epilog(device, (const struct radv_ps_epilog_key *)_key, NULL);
}

static uint32_t
sw_vrs_test_hash_ps_epilog(const void *key)
{
   return _mesa_hash_data(key, sizeof(struct radv_ps_epilog_key));
}

static bool
sw_vrs_test_cmp_ps_epilog(const void *a, const void *b)
{
   return memcmp(a, b, sizeof(struct radv_ps_epilog_key)) == 0;
}

static struct radv_shader_part_cache_ops sw_vrs_test_ps_epilog_ops = {
   .create = sw_vrs_test_create_ps_epilog,
   .hash = sw_vrs_test_hash_ps_epilog,
   .equals = sw_vrs_test_cmp_ps_epilog,
};

struct sw_vrs_test_dev {
   struct sw_vrs_mock_ws ws;
   struct radv_instance *instance;
   struct radv_physical_device *pdev;
   struct radv_device *device;
   VkPipelineLayout layout;
   VkRenderPass rp_no_sri;
   VkRenderPass rp_with_sri;
};

static bool
sw_vrs_test_dev_init(struct sw_vrs_test_dev *t, bool sw_vrs, bool sw_vrs_tier2)
{
   memset(t, 0, sizeof(*t));
   t->ws.next_va = (0x1000ull << 32) | 0x10000000ull;
   t->ws.base.query_info = sw_vrs_mock_query_info;
   t->ws.base.query_value = sw_vrs_mock_query_value;
   t->ws.base.cs_domain = sw_vrs_mock_cs_domain;
   t->ws.base.buffer_create = sw_vrs_mock_buffer_create;
   t->ws.base.buffer_destroy = sw_vrs_mock_buffer_destroy;
   t->ws.base.buffer_map = sw_vrs_mock_buffer_map;
   t->ws.base.buffer_unmap = sw_vrs_mock_buffer_unmap;
   t->ws.base.cs_create = sw_vrs_mock_cs_create;
   t->ws.base.cs_destroy = sw_vrs_mock_cs_destroy;
   t->ws.base.cs_finalize = sw_vrs_mock_cs_finalize;
   t->ws.base.cs_reset = sw_vrs_mock_cs_reset;
   t->ws.base.cs_grow = radv_winsys_cs_grow;
   t->ws.base.cs_pad = radv_winsys_cs_pad;
   t->ws.base.cs_add_buffer = sw_vrs_mock_cs_add_buffer;
   t->ws.base.cs_execute_secondary = sw_vrs_mock_cs_execute_secondary;
   t->ws.base.cs_current_ib_index = radv_winsys_cs_current_ib_index;
   t->ws.base.cs_execute_secondary_patched = sw_vrs_mock_cs_execute_secondary_patched;
   t->ws.base.cs_set_last_cp_dma_header = radv_winsys_cs_set_last_cp_dma_header;
   t->ws.base.cs_get_last_cp_dma_header = radv_winsys_cs_get_last_cp_dma_header;

   t->instance = calloc(1, sizeof(*t->instance));
   t->pdev = calloc(1, sizeof(*t->pdev));
   t->device = calloc(1, sizeof(*t->device));
   if (!t->instance || !t->pdev || !t->device)
      return false;

   vk_object_base_instance_init(&t->instance->vk, &t->instance->vk.base, VK_OBJECT_TYPE_INSTANCE);
   t->instance->vk.alloc = sw_vrs_vk_allocator;
   vk_instance_dispatch_table_from_entrypoints(&t->instance->vk.dispatch_table, &radv_instance_entrypoints, true);
   vk_instance_dispatch_table_from_entrypoints(&t->instance->vk.dispatch_table, &vk_common_instance_entrypoints, false);
   list_inithead(&t->instance->vk.debug_utils.instance_callbacks);
   list_inithead(&t->instance->vk.debug_utils.callbacks);
   list_inithead(&t->instance->vk.debug_report.callbacks);
   simple_mtx_init(&t->instance->shader_dump_mtx, mtx_plain);

   vk_object_base_init(NULL, &t->pdev->vk.base, VK_OBJECT_TYPE_PHYSICAL_DEVICE);
   t->pdev->vk.instance = &t->instance->vk;
   vk_physical_device_dispatch_table_from_entrypoints(&t->pdev->vk.dispatch_table, &radv_physical_device_entrypoints,
                                                      true);
   vk_physical_device_dispatch_table_from_entrypoints(&t->pdev->vk.dispatch_table,
                                                      &vk_common_physical_device_entrypoints, false);
   t->pdev->ws = &t->ws.base;
   t->pdev->info.gfx_level = GFX10;
   t->pdev->info.family = CHIP_GFX1013;
   t->pdev->info.pc_lines = 64;
   t->pdev->info.address32_hi = 0x1000u;
   t->pdev->info.instr_prefetch_distance = 0;
   t->pdev->info.ip[AMD_IP_GFX].ib_alignment = 256;
   t->pdev->info.ip[AMD_IP_GFX].ib_pad_dw_mask = 7;
   t->pdev->info.gfx_ib_pad_with_type2 = false;
   ac_fill_compiler_info(&t->pdev->info, NULL, false);
   t->ws.info = t->pdev->info;
   t->pdev->vk_queue_to_radv[0] = RADV_QUEUE_GENERAL;
   t->pdev->use_ngg = true;
   t->pdev->use_fmask = true;
   t->pdev->cs_wave_size = 64;
   t->pdev->ge_wave_size = 64;
   t->pdev->ps_wave_size = 64;
   t->pdev->rt_wave_size = 64;
   t->pdev->bc250_sw_vrs = sw_vrs;
   t->pdev->bc250_sw_vrs_tier2 = sw_vrs_tier2;
   t->pdev->vk.properties.subgroupSize = 64;
   t->pdev->vk.properties.minSubgroupSize = 32;
   t->pdev->vk.properties.maxSubgroupSize = 64;

   vk_object_base_init(&t->device->vk, &t->device->vk.base, VK_OBJECT_TYPE_DEVICE);
   t->device->vk.physical = &t->pdev->vk;
   t->device->vk.alloc = sw_vrs_vk_allocator;
   t->device->vk.command_buffer_ops = &radv_cmd_buffer_ops;
   t->device->ws = &t->ws.base;
   vk_device_dispatch_table_from_entrypoints(&t->device->vk.dispatch_table, &radv_device_entrypoints, true);
   vk_device_dispatch_table_from_entrypoints(&t->device->vk.dispatch_table, &vk_common_device_entrypoints, false);
   simple_mtx_init(&t->device->ctx_roll_mtx, mtx_plain);
   simple_mtx_init(&t->device->storage_primaries_lock, mtx_plain);
   simple_mtx_init(&t->device->trace_mtx, mtx_plain);
   simple_mtx_init(&t->device->rt_handles_mtx, mtx_plain);
   simple_mtx_init(&t->device->pso_cache_stats_mtx, mtx_plain);
   simple_mtx_init(&t->device->blit_queue_mtx, mtx_plain);
   simple_mtx_init(&t->device->fault.mtx, mtx_plain);
   mtx_init(&t->device->overallocation_mutex, mtx_plain);
   mtx_init(&t->device->pstate_mtx, mtx_plain);
   cnd_init(&t->device->pstate_cond);

   radv_init_shader_arenas(t->device);
   radv_shader_part_cache_init(&t->device->ps_epilogs, &sw_vrs_test_ps_epilog_ops);

   /* Match radv_device_init_memory_cache(): weak_ref = true, no disk cache. */
   const struct vk_pipeline_cache_create_info pc_info = {
      .weak_ref = true,
      .skip_disk_cache = true,
   };
   t->device->mem_cache = vk_pipeline_cache_create(&t->device->vk, &pc_info, NULL);
   if (!t->device->mem_cache)
      return false;
   const struct vk_pipeline_cache_create_info meta_pc_info = {
      .skip_disk_cache = true,
   };
   struct vk_pipeline_cache *meta_cache = vk_pipeline_cache_create(&t->device->vk, &meta_pc_info, NULL);
   if (!meta_cache)
      return false;
   t->device->meta_state.cache = vk_pipeline_cache_to_handle(meta_cache);

   struct radv_compiler_info ci = {
      .ac = &t->pdev->info.compiler_info,
      .mem_cache = t->device->mem_cache,
      .hw =
         {
            .address32_hi = t->pdev->info.address32_hi,
            .bc250_sw_vrs = sw_vrs,
         },
      .key =
         {
            .use_ngg = true,
            .use_fmask = true,
            .ge_wave_size = 64,
            .ps_wave_size = 64,
            .cs_wave_size = 64,
            .rt_wave_size = 64,
         },
      .bc250x =
         {
            .sw_vrs_tier2 = sw_vrs_tier2,
         },
      .debug =
         {
            .debug_report = &t->instance->vk.debug_report,
            .debug_nir = &t->device->debug_nir,
            .shader_dump_mtx = &t->instance->shader_dump_mtx,
            .family = CHIP_GFX1013,
         },
      .rra_trace = &t->device->rra_trace,
      .cache_disabled = false,
      .subgroup_size = 64,
      .min_subgroup_size = 32,
      .max_subgroup_size = 64,
   };
   radv_get_nir_options(&ci);
   radv_init_ps_epilog_format_infos(&ci);
   t->device->compiler_info = ci;

   const VkPipelineLayoutCreateInfo pl_ci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
   };
   if (radv_CreatePipelineLayout(radv_device_to_handle(t->device), &pl_ci, NULL, &t->layout) != VK_SUCCESS)
      return false;

   const VkAttachmentDescription2 color_att = {
      .sType = VK_STRUCTURE_TYPE_ATTACHMENT_DESCRIPTION_2,
      .format = VK_FORMAT_R8G8B8A8_UNORM,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      .initialLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      .finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
   };
   const VkAttachmentReference2 color_ref = {
      .sType = VK_STRUCTURE_TYPE_ATTACHMENT_REFERENCE_2,
      .attachment = 0,
      .layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
   };
   const VkSubpassDescription2 sub_no_sri = {
      .sType = VK_STRUCTURE_TYPE_SUBPASS_DESCRIPTION_2,
      .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
      .colorAttachmentCount = 1,
      .pColorAttachments = &color_ref,
   };
   const VkRenderPassCreateInfo2 rp_no_sri_ci = {
      .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO_2,
      .attachmentCount = 1,
      .pAttachments = &color_att,
      .subpassCount = 1,
      .pSubpasses = &sub_no_sri,
   };
   if (vk_common_CreateRenderPass2(radv_device_to_handle(t->device), &rp_no_sri_ci, NULL, &t->rp_no_sri) != VK_SUCCESS)
      return false;

   const VkAttachmentDescription2 atts_sri[2] = {
      color_att,
      {
         .sType = VK_STRUCTURE_TYPE_ATTACHMENT_DESCRIPTION_2,
         .format = VK_FORMAT_R8_UINT,
         .samples = VK_SAMPLE_COUNT_1_BIT,
         .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
         .storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
         .initialLayout = VK_IMAGE_LAYOUT_FRAGMENT_SHADING_RATE_ATTACHMENT_OPTIMAL_KHR,
         .finalLayout = VK_IMAGE_LAYOUT_FRAGMENT_SHADING_RATE_ATTACHMENT_OPTIMAL_KHR,
      },
   };
   const VkAttachmentReference2 sri_ref = {
      .sType = VK_STRUCTURE_TYPE_ATTACHMENT_REFERENCE_2,
      .attachment = 1,
      .layout = VK_IMAGE_LAYOUT_FRAGMENT_SHADING_RATE_ATTACHMENT_OPTIMAL_KHR,
   };
   const VkFragmentShadingRateAttachmentInfoKHR sri_info = {
      .sType = VK_STRUCTURE_TYPE_FRAGMENT_SHADING_RATE_ATTACHMENT_INFO_KHR,
      .pFragmentShadingRateAttachment = &sri_ref,
      .shadingRateAttachmentTexelSize = {8, 8},
   };
   const VkSubpassDescription2 sub_sri = {
      .sType = VK_STRUCTURE_TYPE_SUBPASS_DESCRIPTION_2,
      .pNext = &sri_info,
      .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
      .colorAttachmentCount = 1,
      .pColorAttachments = &color_ref,
   };
   const VkRenderPassCreateInfo2 rp_sri_ci = {
      .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO_2,
      .attachmentCount = 2,
      .pAttachments = atts_sri,
      .subpassCount = 1,
      .pSubpasses = &sub_sri,
   };
   if (vk_common_CreateRenderPass2(radv_device_to_handle(t->device), &rp_sri_ci, NULL, &t->rp_with_sri) != VK_SUCCESS)
      return false;

   return true;
}

static void
sw_vrs_test_dev_finish(struct sw_vrs_test_dev *t)
{
   VkDevice dev = radv_device_to_handle(t->device);
   if (t->rp_with_sri)
      vk_common_DestroyRenderPass(dev, t->rp_with_sri, NULL);
   if (t->rp_no_sri)
      vk_common_DestroyRenderPass(dev, t->rp_no_sri, NULL);
   if (t->layout)
      radv_DestroyPipelineLayout(dev, t->layout, NULL);
   if (t->device) {
      radv_shader_part_cache_finish(t->device, &t->device->ps_epilogs);
      if (t->device->meta_state.cache) {
         VK_FROM_HANDLE(vk_pipeline_cache, meta_cache, t->device->meta_state.cache);
         vk_pipeline_cache_destroy(meta_cache, NULL);
      }
      if (t->device->mem_cache)
         vk_pipeline_cache_destroy(t->device->mem_cache, NULL);
      radv_destroy_shader_arenas(t->device);
      simple_mtx_destroy(&t->device->ctx_roll_mtx);
      simple_mtx_destroy(&t->device->storage_primaries_lock);
      simple_mtx_destroy(&t->device->trace_mtx);
      simple_mtx_destroy(&t->device->rt_handles_mtx);
      simple_mtx_destroy(&t->device->pso_cache_stats_mtx);
      simple_mtx_destroy(&t->device->blit_queue_mtx);
      simple_mtx_destroy(&t->device->fault.mtx);
      mtx_destroy(&t->device->overallocation_mutex);
      mtx_destroy(&t->device->pstate_mtx);
      cnd_destroy(&t->device->pstate_cond);
   }
   if (t->instance)
      simple_mtx_destroy(&t->instance->shader_dump_mtx);
   free(t->device);
   free(t->pdev);
   free(t->instance);
}

static nir_shader *
build_simple_vs_for_lazy_cache(const nir_shader_compiler_options *opts)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_VERTEX, opts, "lazy_cache_vs");
   nir_variable *pos = nir_variable_create(b.shader, nir_var_shader_out, glsl_vec4_type(), "pos");
   pos->data.location = VARYING_SLOT_POS;
   nir_def *vid = nir_u2f32(&b, nir_load_vertex_id(&b));
   nir_store_var(&b, pos, nir_vec4(&b, vid, nir_imm_float(&b, 0.0f), nir_imm_float(&b, 0.0f), nir_imm_float(&b, 1.0f)),
                 0xf);
   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));
   return b.shader;
}

static VkPipeline
create_lazy_test_pipeline(struct sw_vrs_test_dev *t, nir_shader *vs, nir_shader *fs, bool dynamic_rendering,
                          bool with_sri)
{
   const VkFormat color_fmt = VK_FORMAT_R8G8B8A8_UNORM;
   const VkPipelineRenderingCreateInfo rendering_ci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
      .colorAttachmentCount = 1,
      .pColorAttachmentFormats = &color_fmt,
   };
   const VkPipelineShaderStageCreateInfo stages[2] = {
      {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = VK_SHADER_STAGE_VERTEX_BIT,
         .module = vk_shader_module_handle_from_nir(vs),
         .pName = "main",
      },
      {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = VK_SHADER_STAGE_FRAGMENT_BIT,
         .module = vk_shader_module_handle_from_nir(fs),
         .pName = "main",
      },
   };
   const VkPipelineVertexInputStateCreateInfo vi_state = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
   };
   const VkPipelineInputAssemblyStateCreateInfo ia_state = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
      .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
   };
   const VkViewport viewport = {0.0f, 0.0f, 1920.0f, 1080.0f, 0.0f, 1.0f};
   const VkRect2D scissor = {{0, 0}, {1920, 1080}};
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
   const VkDynamicState dyn_states[1] = {VK_DYNAMIC_STATE_FRAGMENT_SHADING_RATE_KHR};
   const VkPipelineDynamicStateCreateInfo dyn_state = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
      .dynamicStateCount = 1,
      .pDynamicStates = dyn_states,
   };
   const VkGraphicsPipelineCreateInfo gci = {
      .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
      .pNext = dynamic_rendering ? &rendering_ci : NULL,
      .flags = (dynamic_rendering && with_sri)
                  ? VK_PIPELINE_CREATE_RENDERING_FRAGMENT_SHADING_RATE_ATTACHMENT_BIT_KHR
                  : 0,
      .stageCount = 2,
      .pStages = stages,
      .pVertexInputState = &vi_state,
      .pInputAssemblyState = &ia_state,
      .pViewportState = &vp_state,
      .pRasterizationState = &rs_state,
      .pMultisampleState = &ms_state,
      .pColorBlendState = &cb_state,
      .pDynamicState = &dyn_state,
      .layout = t->layout,
      .renderPass = dynamic_rendering ? VK_NULL_HANDLE : (with_sri ? t->rp_with_sri : t->rp_no_sri),
      .subpass = 0,
   };
   VkPipeline pipe = VK_NULL_HANDLE;
   VkResult res =
      radv_CreateGraphicsPipelines(radv_device_to_handle(t->device), VK_NULL_HANDLE, 1, &gci, NULL, &pipe);
   CHECK(res == VK_SUCCESS && pipe != VK_NULL_HANDLE);
   return pipe;
}

static void
test_lazy_sw_vrs_weak_mem_cache_lifetime(void)
{
   /* Report exact measured struct sizes for memory retention budgeting. */
   printf("SW_VRS_MEM_SIZES: sizeof(radv_bc250_sw_vrs_lazy)=%zu sizeof(vk_raw_data_cache_object)=%zu blake3=%zu\n",
          sizeof(struct radv_bc250_sw_vrs_lazy), sizeof(struct vk_raw_data_cache_object), sizeof(blake3_hash));

   /* 1 & 2: VkRenderPass (rpNoSri -> rpWithSri AND reverse rpWithSri -> rpNoSri),
    * 3:     Dynamic rendering (no-SRI -> with-SRI AND reverse with-SRI -> no-SRI),
    * all with VK_NULL_HANDLE VkPipelineCache against real weak-ref device->mem_cache. */
   for (unsigned mode = 0; mode < 4; mode++) {
      const bool dyn = (mode >= 2);
      const bool first_sri = (mode & 1) != 0;
      struct sw_vrs_test_dev t;
      CHECK(sw_vrs_test_dev_init(&t, true, true));
      nir_shader *vs = build_simple_vs_for_lazy_cache(&t.device->compiler_info.nir_options[MESA_SHADER_VERTEX]);
      nir_shader *fs =
         build_sample_and_fragcoord_fs(&t.device->compiler_info.nir_options[MESA_SHADER_FRAGMENT], false, "lazy_fs");

      VkPipeline h1 = create_lazy_test_pipeline(&t, vs, fs, dyn, first_sri);
      VkPipeline h2 = create_lazy_test_pipeline(&t, vs, fs, dyn, !first_sri);
      VK_FROM_HANDLE(radv_pipeline, b1, h1);
      VK_FROM_HANDLE(radv_pipeline, b2, h2);
      struct radv_graphics_pipeline *p1 = radv_pipeline_to_graphics(b1);
      struct radv_graphics_pipeline *p2 = radv_pipeline_to_graphics(b2);
      CHECK(memcmp(p1->base.blake3, p2->base.blake3, sizeof(blake3_hash)) == 0);
      CHECK(p1->bc250_sw_vrs_lazy != NULL && p2->bc250_sw_vrs_lazy != NULL);
      if (mode == 0 && p1->bc250_sw_vrs_lazy) {
         size_t sample_nir_size = p1->bc250_sw_vrs_lazy->serialized_nir_size;
         if (!sample_nir_size && p1->bc250_sw_vrs_lazy->nir_cache_obj) {
            struct vk_raw_data_cache_object *raw =
               container_of(p1->bc250_sw_vrs_lazy->nir_cache_obj, struct vk_raw_data_cache_object, base);
            sample_nir_size = raw->data_size;
         }
         printf("SW_VRS_MEM_SIZES: sample_serialized_fs_nir=%zu\n", sample_nir_size);
         CHECK(sample_nir_size > 0);
      }

      /* Pipeline #2 (created via device->mem_cache hit) draws coarse first. */
      struct radv_shader *s2 = radv_graphics_pipeline_get_sw_vrs_fs(t.device, p2);
      CHECK(s2 != NULL);
      if (s2)
         CHECK(s2->info.ps.uses_bc250_sw_vrs);
      /* Monolithic Tier 2 pipeline releases retained NIR immediately after compile. */
      if (p2->bc250_sw_vrs_lazy) {
         CHECK(p2->bc250_sw_vrs_lazy->serialized_nir == NULL);
         CHECK(p2->bc250_sw_vrs_lazy->nir_cache_obj == NULL);
      }

      /* Pipeline #1 draws coarse second and must hit the cached SW-VRS FS binary. */
      struct radv_shader *s1 = radv_graphics_pipeline_get_sw_vrs_fs(t.device, p1);
      CHECK(s1 != NULL);
      if (s1 && s2)
         CHECK(s1 == s2);
      if (p1->bc250_sw_vrs_lazy) {
         CHECK(p1->bc250_sw_vrs_lazy->serialized_nir == NULL);
         CHECK(p1->bc250_sw_vrs_lazy->nir_cache_obj == NULL);
      }

      radv_DestroyPipeline(radv_device_to_handle(t.device), h2, NULL);
      radv_DestroyPipeline(radv_device_to_handle(t.device), h1, NULL);
      ralloc_free(vs);
      ralloc_free(fs);
      sw_vrs_test_dev_finish(&t);
   }

   /* 4a: Destroy Pipeline #1 BEFORE Pipeline #2's first draw (VkRenderPass & dynamic rendering). */
   for (unsigned dyn = 0; dyn < 2; dyn++) {
      struct sw_vrs_test_dev t;
      CHECK(sw_vrs_test_dev_init(&t, true, true));
      nir_shader *vs = build_simple_vs_for_lazy_cache(&t.device->compiler_info.nir_options[MESA_SHADER_VERTEX]);
      nir_shader *fs =
         build_sample_and_fragcoord_fs(&t.device->compiler_info.nir_options[MESA_SHADER_FRAGMENT], false, "lazy_fs_4a");

      VkPipeline h1 = create_lazy_test_pipeline(&t, vs, fs, dyn != 0, false);
      VkPipeline h2 = create_lazy_test_pipeline(&t, vs, fs, dyn != 0, true);
      radv_DestroyPipeline(radv_device_to_handle(t.device), h1, NULL);

      VK_FROM_HANDLE(radv_pipeline, b2, h2);
      struct radv_graphics_pipeline *p2 = radv_pipeline_to_graphics(b2);
      struct radv_shader *s2 = radv_graphics_pipeline_get_sw_vrs_fs(t.device, p2);
      CHECK(s2 != NULL);
      if (s2)
         CHECK(s2->info.ps.uses_bc250_sw_vrs);

      radv_DestroyPipeline(radv_device_to_handle(t.device), h2, NULL);
      ralloc_free(vs);
      ralloc_free(fs);
      sw_vrs_test_dev_finish(&t);
   }

   /* 4b: Pipeline #1 draws coarse & releases NIR BEFORE Pipeline #2 is created,
    *     and Pipeline #1 is destroyed BEFORE Pipeline #2 draws (VkRenderPass & dynamic rendering). */
   for (unsigned dyn = 0; dyn < 2; dyn++) {
      struct sw_vrs_test_dev t;
      CHECK(sw_vrs_test_dev_init(&t, true, true));
      nir_shader *vs = build_simple_vs_for_lazy_cache(&t.device->compiler_info.nir_options[MESA_SHADER_VERTEX]);
      nir_shader *fs =
         build_sample_and_fragcoord_fs(&t.device->compiler_info.nir_options[MESA_SHADER_FRAGMENT], false, "lazy_fs_4b");

      VkPipeline h1 = create_lazy_test_pipeline(&t, vs, fs, dyn != 0, false);
      VK_FROM_HANDLE(radv_pipeline, b1, h1);
      struct radv_graphics_pipeline *p1 = radv_pipeline_to_graphics(b1);
      struct radv_shader *s1 = radv_graphics_pipeline_get_sw_vrs_fs(t.device, p1);
      CHECK(s1 != NULL);
      if (p1->bc250_sw_vrs_lazy) {
         CHECK(p1->bc250_sw_vrs_lazy->serialized_nir == NULL);
         CHECK(p1->bc250_sw_vrs_lazy->nir_cache_obj == NULL);
      }

      VkPipeline h2 = create_lazy_test_pipeline(&t, vs, fs, dyn != 0, true);
      radv_DestroyPipeline(radv_device_to_handle(t.device), h1, NULL);

      VK_FROM_HANDLE(radv_pipeline, b2, h2);
      struct radv_graphics_pipeline *p2 = radv_pipeline_to_graphics(b2);
      struct radv_shader *s2 = radv_graphics_pipeline_get_sw_vrs_fs(t.device, p2);
      CHECK(s2 != NULL);
      if (s2)
         CHECK(s2->info.ps.uses_bc250_sw_vrs);
      if (s1 && s2)
         CHECK(s2 == s1);

      radv_DestroyPipeline(radv_device_to_handle(t.device), h2, NULL);
      ralloc_free(vs);
      ralloc_free(fs);
      sw_vrs_test_dev_finish(&t);
   }

   /* 5: Missing-entry draw returns NULL, logs error, and does NOT latch ready=1 on NULL. */
   {
      struct sw_vrs_test_dev t;
      CHECK(sw_vrs_test_dev_init(&t, true, true));
      nir_shader *vs = build_simple_vs_for_lazy_cache(&t.device->compiler_info.nir_options[MESA_SHADER_VERTEX]);
      nir_shader *fs =
         build_sample_and_fragcoord_fs(&t.device->compiler_info.nir_options[MESA_SHADER_FRAGMENT], false, "lazy_miss");

      VkPipeline h1 = create_lazy_test_pipeline(&t, vs, fs, false, false);
      VK_FROM_HANDLE(radv_pipeline, b1, h1);
      struct radv_graphics_pipeline *p1 = radv_pipeline_to_graphics(b1);
      CHECK(p1->bc250_sw_vrs_lazy != NULL);
      if (p1->bc250_sw_vrs_lazy) {
         free(p1->bc250_sw_vrs_lazy->serialized_nir);
         p1->bc250_sw_vrs_lazy->serialized_nir = NULL;
         p1->bc250_sw_vrs_lazy->serialized_nir_size = 0;
         if (p1->bc250_sw_vrs_lazy->nir_cache_obj) {
            vk_pipeline_cache_object_unref(&t.device->vk, p1->bc250_sw_vrs_lazy->nir_cache_obj);
            p1->bc250_sw_vrs_lazy->nir_cache_obj = NULL;
         }
         CHECK(radv_graphics_pipeline_get_sw_vrs_fs(t.device, p1) == NULL);
         CHECK(p1->bc250_sw_vrs_lazy->ready == 0);
         CHECK(p1->bc250_sw_vrs_lazy->fs == NULL);
         CHECK(p1->bc250_sw_vrs_lazy->error_logged);
         CHECK(p1->bc250_sw_vrs_lazy->error_count == 1u);
         CHECK(radv_graphics_pipeline_get_sw_vrs_fs(t.device, p1) == NULL);
         CHECK(p1->bc250_sw_vrs_lazy->ready == 0);
         CHECK(p1->bc250_sw_vrs_lazy->fs == NULL);
         CHECK(p1->bc250_sw_vrs_lazy->error_logged);
         CHECK(p1->bc250_sw_vrs_lazy->error_count == 2u);
      }

      radv_DestroyPipeline(radv_device_to_handle(t.device), h1, NULL);
      ralloc_free(vs);
      ralloc_free(fs);
      sw_vrs_test_dev_finish(&t);
   }

   /* 6: SW-VRS / Tier 2 OFF allocates and retains 0 bytes (lazy == NULL). */
   {
      struct sw_vrs_test_dev t;
      CHECK(sw_vrs_test_dev_init(&t, false, false));
      nir_shader *vs = build_simple_vs_for_lazy_cache(&t.device->compiler_info.nir_options[MESA_SHADER_VERTEX]);
      nir_shader *fs =
         build_sample_and_fragcoord_fs(&t.device->compiler_info.nir_options[MESA_SHADER_FRAGMENT], false, "lazy_off");

      VkPipeline h1 = create_lazy_test_pipeline(&t, vs, fs, false, false);
      VK_FROM_HANDLE(radv_pipeline, b1, h1);
      struct radv_graphics_pipeline *p1 = radv_pipeline_to_graphics(b1);
      CHECK(p1->bc250_sw_vrs_lazy == NULL);
      CHECK(radv_graphics_pipeline_get_sw_vrs_fs(t.device, p1) == NULL);

      radv_DestroyPipeline(radv_device_to_handle(t.device), h1, NULL);
      ralloc_free(vs);
      ralloc_free(fs);
      sw_vrs_test_dev_finish(&t);
   }
}

static VkCommandBuffer
alloc_sw_vrs_cmd(struct sw_vrs_test_dev *t, struct vk_command_pool *pool, VkCommandBufferLevel level)
{
   VkDevice dev = radv_device_to_handle(t->device);
   const VkCommandBufferAllocateInfo ai = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = vk_command_pool_to_handle(pool),
      .level = level,
      .commandBufferCount = 1,
   };
   VkCommandBuffer cmd = VK_NULL_HANDLE;
   CHECK(vk_common_AllocateCommandBuffers(dev, &ai, &cmd) == VK_SUCCESS && cmd != VK_NULL_HANDLE);
   return cmd;
}

static void
begin_secondary_dyn_render(VkCommandBuffer cmd)
{
   const VkFormat color_fmt = VK_FORMAT_R8G8B8A8_UNORM;
   const VkCommandBufferInheritanceRenderingInfo inh_ren = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_RENDERING_INFO,
      .colorAttachmentCount = 1,
      .pColorAttachmentFormats = &color_fmt,
      .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
   };
   const VkCommandBufferInheritanceInfo inh = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_INFO,
      .pNext = &inh_ren,
   };
   const VkCommandBufferBeginInfo bi = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      .flags = VK_COMMAND_BUFFER_USAGE_RENDER_PASS_CONTINUE_BIT | VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT,
      .pInheritanceInfo = &inh,
   };
   CHECK(radv_BeginCommandBuffer(cmd, &bi) == VK_SUCCESS);
}

static void
begin_primary_with_sri(VkCommandBuffer cmd, struct radv_image_view *sri_view, VkExtent2D tile)
{
   const VkCommandBufferBeginInfo bi = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
   };
   CHECK(radv_BeginCommandBuffer(cmd, &bi) == VK_SUCCESS);
   struct radv_cmd_buffer *rcmd = radv_cmd_buffer_from_handle(cmd);
   rcmd->state.render.active = true;
   rcmd->state.render.has_image_views = true;
   rcmd->state.render.vrs_att.iview = sri_view;
   rcmd->state.render.vrs_texel_size = tile;
}

static unsigned
collect_sh_reg_values(struct sw_vrs_test_dev *t, struct radv_cmd_buffer *cmd, uint32_t sh_reg_offset,
                      uint32_t *out_vals, unsigned max_vals)
{
   struct radv_winsys_cs *wcs = radv_winsys_cs(cmd->cs->b);
   unsigned found = 0;
   for (unsigned i = 0; i < wcs->num_ib_buffers; i++) {
      const uint32_t cdw = wcs->ib_buffers[i].cdw - (wcs->chain_ib ? 4u : 0u);
      const uint32_t *buf = (const uint32_t *)radv_buffer_map(&t->ws.base, wcs->ib_buffers[i].bo);
      for (uint32_t d = 2; d < cdw; d++) {
         const uint32_t hdr = buf[d - 2];
         if (PKT_TYPE_G(hdr) == 3 && PKT3_IT_OPCODE_G(hdr) == PKT3_SET_SH_REG && PKT_COUNT_G(hdr) == 1 &&
             buf[d - 1] == sh_reg_offset) {
            if (found < max_vals)
               out_vals[found] = buf[d];
            found++;
         }
      }
   }
   return found;
}

static bool
ws_has_added_bo(const struct sw_vrs_mock_ws *ws, const struct radeon_winsys_bo *bo)
{
   for (unsigned i = 0; i < ws->added_bo_count; i++) {
      if (ws->added_bos[i] == bo)
         return true;
   }
   return false;
}

static void
test_fixed_draw_rates(void)
{
   for (unsigned query_buf = 0; query_buf < 2; ++query_buf) {
      struct sw_vrs_test_dev t;
      CHECK(sw_vrs_test_dev_init(&t, true, true));
      VkDevice dev = radv_device_to_handle(t.device);
      t.ws.base.supports_gds = !query_buf;
      t.device->compiler_info.key.use_shader_query_buf = query_buf;

      struct vk_command_pool pool;
      const VkCommandPoolCreateInfo pool_ci = {
         .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
         .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
         .queueFamilyIndex = 0,
      };
      CHECK(vk_command_pool_init(&t.device->vk, &pool, &pool_ci, NULL) == VK_SUCCESS);

      nir_shader *vs = build_simple_vs_for_lazy_cache(&t.device->compiler_info.nir_options[MESA_SHADER_VERTEX]);
      nir_shader *fs =
         build_sample_and_fragcoord_fs(&t.device->compiler_info.nir_options[MESA_SHADER_FRAGMENT], false, "fixed_rate_fs");
      VkPipeline pipe = create_lazy_test_pipeline(&t, vs, fs, true, true);
      const VkFragmentShadingRateCombinerOpKHR ops_keep[] = {
         VK_FRAGMENT_SHADING_RATE_COMBINER_OP_KEEP_KHR, VK_FRAGMENT_SHADING_RATE_COMBINER_OP_KEEP_KHR,
      };
      const VkFragmentShadingRateCombinerOpKHR ops_max[] = {
         VK_FRAGMENT_SHADING_RATE_COMBINER_OP_KEEP_KHR, VK_FRAGMENT_SHADING_RATE_COMBINER_OP_MAX_KHR,
      };

      /* No SRI. Switch rate on the same pipeline, exercise a generic
       * combiner, then reuse a fixed variant and return to the original FS.
       */
      VkCommandBuffer cmd = alloc_sw_vrs_cmd(&t, &pool, VK_COMMAND_BUFFER_LEVEL_PRIMARY);
      begin_primary_with_sri(cmd, NULL, (VkExtent2D){0, 0});
      struct radv_cmd_buffer *rcmd = radv_cmd_buffer_from_handle(cmd);
      radv_CmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
      struct radv_shader *fine = rcmd->state.shaders[MESA_SHADER_FRAGMENT];
      const VkExtent2D sizes[] = {{2, 1}, {2, 2}, {1, 2}, {1, 1}};
      const unsigned codes[] = {1, 3, 2, 0};
      struct radv_shader *first = NULL;
      for (unsigned i = 0; i < ARRAY_SIZE(sizes); ++i) {
         radv_CmdSetFragmentShadingRateKHR(cmd, &sizes[i], ops_keep);
         radv_CmdDraw(cmd, 3, 1, 0, 0);
         struct radv_shader *ps = rcmd->state.shaders[MESA_SHADER_FRAGMENT];
         if (!i)
            first = ps;
         CHECK(ps->info.ps.bc250_fixed_rate == codes[i]);
         CHECK(ps->info.ps.uses_bc250_sw_vrs == (codes[i] != 0));
         CHECK(!radv_get_user_sgpr_loc(ps, AC_UD_PS_SW_VRS_STATE));
         if (codes[i]) {
            CHECK(!!radv_get_user_sgpr_loc(ps, AC_UD_PS_STATE) == !query_buf);
            CHECK(!!radv_get_user_sgpr_loc(ps, AC_UD_PS_QUERY_BUF_VA) == query_buf);
         } else {
            CHECK(ps == fine);
         }
      }
      radv_CmdSetFragmentShadingRateKHR(cmd, &sizes[1], ops_max);
      radv_CmdDraw(cmd, 3, 1, 0, 0);
      struct radv_shader *generic = rcmd->state.shaders[MESA_SHADER_FRAGMENT];
      CHECK(!generic->info.ps.bc250_fixed_rate && radv_get_user_sgpr_loc(generic, AC_UD_PS_SW_VRS_STATE));
      /* Even a cached rate must yield to the general path when a rate
       * attachment is present. Simulate the rendering state used below.
       */
      struct radv_image image = {0};
      image.vk.array_layers = 1;
      struct radv_image_view view = {.image = &image};
      rcmd->state.render.vrs_att.iview = &view;
      rcmd->state.render.vrs_texel_size = (VkExtent2D){8, 8};
      radv_CmdSetFragmentShadingRateKHR(cmd, &sizes[0], ops_keep);
      radv_CmdDraw(cmd, 3, 1, 0, 0);
      CHECK(rcmd->state.shaders[MESA_SHADER_FRAGMENT] == generic);
      const VkFragmentShadingRateCombinerOpKHR ops_rep[] = {
         VK_FRAGMENT_SHADING_RATE_COMBINER_OP_KEEP_KHR, VK_FRAGMENT_SHADING_RATE_COMBINER_OP_REPLACE_KHR,
      };
      radv_CmdSetFragmentShadingRateKHR(cmd, &sizes[3], ops_rep);
      radv_CmdDraw(cmd, 3, 1, 0, 0);
      CHECK(rcmd->state.shaders[MESA_SHADER_FRAGMENT] == generic);
      rcmd->state.render.vrs_att.iview = NULL;
      radv_CmdSetFragmentShadingRateKHR(cmd, &sizes[0], ops_keep);
      radv_CmdDraw(cmd, 3, 1, 0, 0);
      CHECK(rcmd->state.shaders[MESA_SHADER_FRAGMENT] == first);
      radv_CmdSetFragmentShadingRateKHR(cmd, &sizes[3], ops_keep);
      radv_CmdDraw(cmd, 3, 1, 0, 0);
      CHECK(rcmd->state.shaders[MESA_SHADER_FRAGMENT] == fine);
      CHECK(radv_EndCommandBuffer(cmd) == VK_SUCCESS);
      vk_common_FreeCommandBuffers(dev, vk_command_pool_to_handle(&pool), 1, &cmd);

      radv_DestroyPipeline(dev, pipe, NULL);
      ralloc_free(fs);
      ralloc_free(vs);
      vk_command_pool_finish(&pool);
      sw_vrs_test_dev_finish(&t);
   }
}

static void
test_secondary_cmdbuf_sw_vrs_sri_inheritance(void)
{
   /* (a)-(e): Tier 2 ON tests */
   {
      struct sw_vrs_test_dev t;
      CHECK(sw_vrs_test_dev_init(&t, true, true));
      VkDevice dev = radv_device_to_handle(t.device);

      struct vk_command_pool pool;
      const VkCommandPoolCreateInfo pool_ci = {
         .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
         .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
         .queueFamilyIndex = 0,
      };
      CHECK(vk_command_pool_init(&t.device->vk, &pool, &pool_ci, NULL) == VK_SUCCESS);

      nir_shader *vs = build_simple_vs_for_lazy_cache(&t.device->compiler_info.nir_options[MESA_SHADER_VERTEX]);
      nir_shader *fs =
         build_sample_and_fragcoord_fs(&t.device->compiler_info.nir_options[MESA_SHADER_FRAGMENT], false, "sec_sri_fs");
      nir_shader *fs_depth =
         build_sample_and_fragcoord_fs(&t.device->compiler_info.nir_options[MESA_SHADER_FRAGMENT], true, "sec_depth_fs");

      VkPipeline pipe_sri = create_lazy_test_pipeline(&t, vs, fs, true, true);
      VkPipeline pipe_nosri = create_lazy_test_pipeline(&t, vs, fs, true, false);
      VkPipeline pipe_depth = create_lazy_test_pipeline(&t, vs, fs_depth, true, true);

      /* Prepare mock 2D SRI (A) and 2D-array SRI (B) image views + BOs. */
      struct sw_vrs_mock_bo bo_a = {.base = {.va = (0x1000ull << 32) | 0x20000000ull, .size = 4096}};
      struct sw_vrs_mock_bo bo_b = {.base = {.va = (0x1000ull << 32) | 0x20010000ull, .size = 4096}};
      struct radv_image img_a = {0}, img_b = {0};
      img_a.vk.array_layers = 1;
      img_a.bindings[0].bo = &bo_a.base;
      img_b.vk.array_layers = 4;
      img_b.bindings[0].bo = &bo_b.base;
      struct radv_image_view view_a = {0}, view_b = {0};
      view_a.image = &img_a;
      view_b.image = &img_b;
      for (unsigned i = 0; i < 8; i++) {
         view_a.descriptor.plane0_descriptor[i] = 0xaaaa0000u + i;
         view_b.descriptor.plane0_descriptor[i] = 0xbbbb0000u + i;
      }

      const VkExtent2D sz1x1 = {1, 1}, sz2x2 = {2, 2};
      const VkFragmentShadingRateCombinerOpKHR ops_rep[2] = {
         VK_FRAGMENT_SHADING_RATE_COMBINER_OP_KEEP_KHR,
         VK_FRAGMENT_SHADING_RATE_COMBINER_OP_REPLACE_KHR,
      };
      const VkFragmentShadingRateCombinerOpKHR ops_max[2] = {
         VK_FRAGMENT_SHADING_RATE_COMBINER_OP_KEEP_KHR,
         VK_FRAGMENT_SHADING_RATE_COMBINER_OP_MAX_KHR,
      };
      const VkFragmentShadingRateCombinerOpKHR ops_keep[2] = {
         VK_FRAGMENT_SHADING_RATE_COMBINER_OP_KEEP_KHR,
         VK_FRAGMENT_SHADING_RATE_COMBINER_OP_KEEP_KHR,
      };

      /* (a)+(b): Secondary with 2 draws separated by cs_grow (IB 0 & IB 1) + distinct FSR states. */
      VkCommandBuffer sec = alloc_sw_vrs_cmd(&t, &pool, VK_COMMAND_BUFFER_LEVEL_SECONDARY);
      begin_secondary_dyn_render(sec);
      radv_CmdBindPipeline(sec, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_sri);
      radv_CmdSetFragmentShadingRateKHR(sec, &sz1x1, ops_rep);
      radv_CmdDraw(sec, 3, 1, 0, 0);

      struct radv_cmd_buffer *rsec = radv_cmd_buffer_from_handle(sec);
      CHECK(util_dynarray_num_elements(&rsec->bc250_sw_vrs_patches, struct radv_bc250_sw_vrs_patch) == 1);
      /* Force cs_grow in secondary before draw 2 so patch 1 lands in IB 1. */
      t.ws.base.cs_grow(rsec->cs->b, 16);
      radv_CmdSetFragmentShadingRateKHR(sec, &sz2x2, ops_max);
      radv_CmdDraw(sec, 3, 1, 0, 0);
      CHECK(radv_EndCommandBuffer(sec) == VK_SUCCESS);

      CHECK(util_dynarray_num_elements(&rsec->bc250_sw_vrs_patches, struct radv_bc250_sw_vrs_patch) == 2);
      struct radv_bc250_sw_vrs_patch *sec_patches =
         (struct radv_bc250_sw_vrs_patch *)rsec->bc250_sw_vrs_patches.data;
      CHECK(sec_patches[0].ib_idx == 0 && sec_patches[1].ib_idx == 1);
      const uint32_t sh_reg_off = sec_patches[0].sh_reg_offset;

      /* Verify secondary's own uploaded state has RADV_BC250_VRS_IMAGE == 0 (safe for no-SRI primary). */
      const uint64_t hi = ((uint64_t)t.pdev->info.address32_hi) << 32;
      const struct radv_bc250_sw_vrs_state_buf *sec_st0 =
         (const struct radv_bc250_sw_vrs_state_buf *)sw_vrs_mock_find_cpu(&t.ws, hi | sec_patches[0].expected_old_va);
      CHECK(sec_st0 != NULL && (sec_st0->control & RADV_BC250_VRS_IMAGE) == 0);

      /* Snapshot secondary IB BO bytes before all executions. */
      struct radv_winsys_cs *wcs_sec = radv_winsys_cs(rsec->cs->b);
      CHECK(wcs_sec->num_ib_buffers == 2);
      uint32_t s0_bytes = wcs_sec->ib_buffers[0].cdw * 4u, s1_bytes = wcs_sec->ib_buffers[1].cdw * 4u;
      uint8_t *snap0 = malloc(s0_bytes), *snap1 = malloc(s1_bytes);
      CHECK(snap0 && snap1);
      memcpy(snap0, radv_buffer_map(&t.ws.base, wcs_sec->ib_buffers[0].bo), s0_bytes);
      memcpy(snap1, radv_buffer_map(&t.ws.base, wcs_sec->ib_buffers[1].bo), s1_bytes);

      /* (c): Reuse SAME secondary TWICE in one primary with 2D SRI A then 2D-array SRI B (+ primary cs_grow!). */
      VkCommandBuffer pri = alloc_sw_vrs_cmd(&t, &pool, VK_COMMAND_BUFFER_LEVEL_PRIMARY);
      begin_primary_with_sri(pri, &view_a, (VkExtent2D){8, 8});
      struct radv_cmd_buffer *rpri = radv_cmd_buffer_from_handle(pri);
      /* Push pri close to max_dw so copying sec IB 1 forces primary cs_grow mid-copy. */
      const uint32_t c0_dw = wcs_sec->ib_buffers[0].cdw - 4u;
      if (rpri->cs->b->max_dw > c0_dw + 8) {
         const uint32_t pad = rpri->cs->b->max_dw - c0_dw;
         rpri->cs->b->reserved_dw = pad;
         while (rpri->cs->b->cdw < pad)
            rpri->cs->b->buf[rpri->cs->b->cdw++] = PKT3_NOP_PAD;
      }
      t.ws.added_bo_count = 0;
      t.ws.patched_calls = 0;
      radv_CmdExecuteCommands(pri, 1, &sec);
      CHECK(t.ws.patched_calls == 1);
      CHECK(ws_has_added_bo(&t.ws, &bo_a.base));

      /* Switch primary's active rendering SRI to 2D-array view_b and execute SAME secondary again. */
      rpri->state.render.vrs_att.iview = &view_b;
      radv_CmdExecuteCommands(pri, 1, &sec);
      CHECK(t.ws.patched_calls == 2);
      CHECK(ws_has_added_bo(&t.ws, &bo_b.base));
      CHECK(radv_EndCommandBuffer(pri) == VK_SUCCESS);

      uint32_t pri_vas[8] = {0};
      unsigned n_vas = collect_sh_reg_values(&t, rpri, sh_reg_off, pri_vas, 8);
      CHECK(n_vas == 4);
      for (unsigned k = 0; k < 4 && k < n_vas; k++) {
         const struct radv_bc250_sw_vrs_state_buf *st =
            (const struct radv_bc250_sw_vrs_state_buf *)sw_vrs_mock_find_cpu(&t.ws, hi | pri_vas[k]);
         CHECK(st != NULL);
         if (!st)
            continue;
         CHECK((st->control & RADV_BC250_VRS_IMAGE) != 0);
         const bool want_arr = (k >= 2);
         CHECK(!!(st->control & RADV_BC250_VRS_ARRAY) == want_arr);
         CHECK((st->control & ~(RADV_BC250_VRS_IMAGE | RADV_BC250_VRS_ARRAY)) == sec_patches[k & 1].base_control);
         const uint32_t *want_desc = want_arr ? view_b.descriptor.plane0_descriptor : view_a.descriptor.plane0_descriptor;
         CHECK(memcmp(st->image, want_desc, sizeof(st->image)) == 0);
      }

      /* 3rd primary with NO SRI must take fast allow_ib2=true path (0 patched calls). */
      VkCommandBuffer pri_nosri = alloc_sw_vrs_cmd(&t, &pool, VK_COMMAND_BUFFER_LEVEL_PRIMARY);
      begin_primary_with_sri(pri_nosri, NULL, (VkExtent2D){0, 0});
      t.ws.ib2_calls = 0;
      t.ws.patched_calls = 0;
      radv_CmdExecuteCommands(pri_nosri, 1, &sec);
      CHECK(t.ws.patched_calls == 0 && t.ws.ib2_calls == 1);
      CHECK(radv_EndCommandBuffer(pri_nosri) == VK_SUCCESS);

      /* Secondary IB BOs MUST remain bit-identical after all 3 executions. */
      CHECK(memcmp(snap0, radv_buffer_map(&t.ws.base, wcs_sec->ib_buffers[0].bo), s0_bytes) == 0);
      CHECK(memcmp(snap1, radv_buffer_map(&t.ws.base, wcs_sec->ib_buffers[1].bo), s1_bytes) == 0);

      /* (d): Nested secondary Primary(SRI) -> SecOuter (draw 1, cs_grow, Exec(SecInner), draw 2). */
      VkCommandBuffer sec_in = alloc_sw_vrs_cmd(&t, &pool, VK_COMMAND_BUFFER_LEVEL_SECONDARY);
      begin_secondary_dyn_render(sec_in);
      radv_CmdBindPipeline(sec_in, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_sri);
      radv_CmdSetFragmentShadingRateKHR(sec_in, &sz2x2, ops_max);
      radv_CmdDraw(sec_in, 3, 1, 0, 0);
      CHECK(radv_EndCommandBuffer(sec_in) == VK_SUCCESS);

      VkCommandBuffer sec_out = alloc_sw_vrs_cmd(&t, &pool, VK_COMMAND_BUFFER_LEVEL_SECONDARY);
      begin_secondary_dyn_render(sec_out);
      radv_CmdBindPipeline(sec_out, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_sri);
      radv_CmdSetFragmentShadingRateKHR(sec_out, &sz1x1, ops_rep);
      radv_CmdDraw(sec_out, 3, 1, 0, 0);
      struct radv_cmd_buffer *rsec_out = radv_cmd_buffer_from_handle(sec_out);
      t.ws.base.cs_grow(rsec_out->cs->b, 16);
      radv_CmdExecuteCommands(sec_out, 1, &sec_in);
      radv_CmdBindPipeline(sec_out, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_sri);
      radv_CmdSetFragmentShadingRateKHR(sec_out, &sz1x1, ops_rep);
      radv_CmdDraw(sec_out, 3, 1, 0, 0);
      CHECK(radv_EndCommandBuffer(sec_out) == VK_SUCCESS);
      CHECK(util_dynarray_num_elements(&rsec_out->bc250_sw_vrs_patches, struct radv_bc250_sw_vrs_patch) == 3);

      VkCommandBuffer pri_nest = alloc_sw_vrs_cmd(&t, &pool, VK_COMMAND_BUFFER_LEVEL_PRIMARY);
      begin_primary_with_sri(pri_nest, &view_b, (VkExtent2D){8, 8});
      radv_CmdExecuteCommands(pri_nest, 1, &sec_out);
      CHECK(radv_EndCommandBuffer(pri_nest) == VK_SUCCESS);

      uint32_t nest_vas[8] = {0};
      unsigned n_nest = collect_sh_reg_values(&t, radv_cmd_buffer_from_handle(pri_nest), sh_reg_off, nest_vas, 8);
      CHECK(n_nest == 3);
      for (unsigned k = 0; k < 3 && k < n_nest; k++) {
         const struct radv_bc250_sw_vrs_state_buf *st =
            (const struct radv_bc250_sw_vrs_state_buf *)sw_vrs_mock_find_cpu(&t.ws, hi | nest_vas[k]);
         CHECK(st != NULL && (st->control & (RADV_BC250_VRS_IMAGE | RADV_BC250_VRS_ARRAY)) ==
                                (RADV_BC250_VRS_IMAGE | RADV_BC250_VRS_ARRAY));
         if (st)
            CHECK(memcmp(st->image, view_b.descriptor.plane0_descriptor, sizeof(st->image)) == 0);
      }

      /* (e): Fail-closed VK_ERROR_UNKNOWN & VK_ERROR_FEATURE_NOT_PRESENT checks. */
      {
         /* Bad tile size 16x16 -> VK_ERROR_FEATURE_NOT_PRESENT */
         VkCommandBuffer p_tile = alloc_sw_vrs_cmd(&t, &pool, VK_COMMAND_BUFFER_LEVEL_PRIMARY);
         begin_primary_with_sri(p_tile, &view_a, (VkExtent2D){16, 16});
         radv_CmdExecuteCommands(p_tile, 1, &sec);
         CHECK(radv_EndCommandBuffer(p_tile) == VK_ERROR_FEATURE_NOT_PRESENT);
         vk_common_FreeCommandBuffers(dev, vk_command_pool_to_handle(&pool), 1, &p_tile);

         /* Corrupt expected_old_va -> VK_ERROR_UNKNOWN */
         struct radv_bc250_sw_vrs_patch orig_p0 = sec_patches[0];
         sec_patches[0].expected_old_va ^= 0x10u;
         VkCommandBuffer p_va = alloc_sw_vrs_cmd(&t, &pool, VK_COMMAND_BUFFER_LEVEL_PRIMARY);
         begin_primary_with_sri(p_va, &view_a, (VkExtent2D){8, 8});
         radv_CmdExecuteCommands(p_va, 1, &sec);
         CHECK(radv_EndCommandBuffer(p_va) == VK_ERROR_UNKNOWN);
         vk_common_FreeCommandBuffers(dev, vk_command_pool_to_handle(&pool), 1, &p_va);
         sec_patches[0] = orig_p0;

         /* Corrupt dw_offset OOB -> VK_ERROR_UNKNOWN */
         sec_patches[0].dw_offset = 999999u;
         VkCommandBuffer p_dw = alloc_sw_vrs_cmd(&t, &pool, VK_COMMAND_BUFFER_LEVEL_PRIMARY);
         begin_primary_with_sri(p_dw, &view_a, (VkExtent2D){8, 8});
         radv_CmdExecuteCommands(p_dw, 1, &sec);
         CHECK(radv_EndCommandBuffer(p_dw) == VK_ERROR_UNKNOWN);
         vk_common_FreeCommandBuffers(dev, vk_command_pool_to_handle(&pool), 1, &p_dw);
         sec_patches[0] = orig_p0;

         /* Corrupt ib_idx OOB -> VK_ERROR_UNKNOWN */
         sec_patches[0].ib_idx = 99u;
         VkCommandBuffer p_ib = alloc_sw_vrs_cmd(&t, &pool, VK_COMMAND_BUFFER_LEVEL_PRIMARY);
         begin_primary_with_sri(p_ib, &view_a, (VkExtent2D){8, 8});
         radv_CmdExecuteCommands(p_ib, 1, &sec);
         CHECK(radv_EndCommandBuffer(p_ib) == VK_ERROR_UNKNOWN);
         vk_common_FreeCommandBuffers(dev, vk_command_pool_to_handle(&pool), 1, &p_ib);
         sec_patches[0] = orig_p0;

         /* Corrupt PKT3_SET_SH_REG opcode in secondary IB -> VK_ERROR_UNKNOWN */
         uint32_t *sec_ib = (uint32_t *)radv_buffer_map(&t.ws.base, wcs_sec->ib_buffers[orig_p0.ib_idx].bo);
         const uint32_t orig_hdr = sec_ib[orig_p0.dw_offset - 2];
         sec_ib[orig_p0.dw_offset - 2] = PKT3(PKT3_NOP, 1, 0);
         VkCommandBuffer p_op = alloc_sw_vrs_cmd(&t, &pool, VK_COMMAND_BUFFER_LEVEL_PRIMARY);
         begin_primary_with_sri(p_op, &view_a, (VkExtent2D){8, 8});
         radv_CmdExecuteCommands(p_op, 1, &sec);
         CHECK(radv_EndCommandBuffer(p_op) == VK_ERROR_UNKNOWN);
         vk_common_FreeCommandBuffers(dev, vk_command_pool_to_handle(&pool), 1, &p_op);
         sec_ib[orig_p0.dw_offset - 2] = orig_hdr;
      }

      /* (f)-1: Negative guards with Tier 2 ON: op1==KEEP, uses_vrs_attachment==false, force_fine==true -> 0 patches. */
      {
         VkCommandBuffer sec_neg = alloc_sw_vrs_cmd(&t, &pool, VK_COMMAND_BUFFER_LEVEL_SECONDARY);
         begin_secondary_dyn_render(sec_neg);
         /* op1 == KEEP (1x1 and 2x2) */
         radv_CmdBindPipeline(sec_neg, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_sri);
         radv_CmdSetFragmentShadingRateKHR(sec_neg, &sz1x1, ops_keep);
         radv_CmdDraw(sec_neg, 3, 1, 0, 0);
         radv_CmdSetFragmentShadingRateKHR(sec_neg, &sz2x2, ops_keep);
         radv_CmdDraw(sec_neg, 3, 1, 0, 0);
         /* uses_vrs_attachment == false */
         radv_CmdBindPipeline(sec_neg, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_nosri);
         radv_CmdSetFragmentShadingRateKHR(sec_neg, &sz1x1, ops_rep);
         radv_CmdDraw(sec_neg, 3, 1, 0, 0);
         /* force_fine == true (depth-writing FS) */
         radv_CmdBindPipeline(sec_neg, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_depth);
         radv_CmdSetFragmentShadingRateKHR(sec_neg, &sz1x1, ops_rep);
         radv_CmdDraw(sec_neg, 3, 1, 0, 0);
         CHECK(radv_EndCommandBuffer(sec_neg) == VK_SUCCESS);
         CHECK(util_dynarray_num_elements(&radv_cmd_buffer_from_handle(sec_neg)->bc250_sw_vrs_patches,
                                          struct radv_bc250_sw_vrs_patch) == 0);
         vk_common_FreeCommandBuffers(dev, vk_command_pool_to_handle(&pool), 1, &sec_neg);
      }

      free(snap0);
      free(snap1);
      vk_common_FreeCommandBuffers(dev, vk_command_pool_to_handle(&pool), 1, &pri_nest);
      vk_common_FreeCommandBuffers(dev, vk_command_pool_to_handle(&pool), 1, &sec_out);
      vk_common_FreeCommandBuffers(dev, vk_command_pool_to_handle(&pool), 1, &sec_in);
      vk_common_FreeCommandBuffers(dev, vk_command_pool_to_handle(&pool), 1, &pri_nosri);
      vk_common_FreeCommandBuffers(dev, vk_command_pool_to_handle(&pool), 1, &pri);
      vk_common_FreeCommandBuffers(dev, vk_command_pool_to_handle(&pool), 1, &sec);
      radv_DestroyPipeline(dev, pipe_depth, NULL);
      radv_DestroyPipeline(dev, pipe_nosri, NULL);
      radv_DestroyPipeline(dev, pipe_sri, NULL);
      ralloc_free(fs_depth);
      ralloc_free(fs);
      ralloc_free(vs);
      vk_command_pool_finish(&pool);
      sw_vrs_test_dev_finish(&t);
   }

   /* (f)-2: Tier 2 OFF (sw_vrs=true, sw_vrs_tier2=false) byte-identical PM4 & 0 patches control. */
   {
      uint32_t ib_bytes[2] = {0, 0};
      uint8_t *ib_copy[2] = {NULL, NULL};
      for (unsigned with_sri_flag = 0; with_sri_flag < 2; with_sri_flag++) {
         struct sw_vrs_test_dev t;
         CHECK(sw_vrs_test_dev_init(&t, true, false));
         VkDevice dev = radv_device_to_handle(t.device);

         struct vk_command_pool pool;
         const VkCommandPoolCreateInfo pool_ci = {
            .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
            .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
            .queueFamilyIndex = 0,
         };
         CHECK(vk_command_pool_init(&t.device->vk, &pool, &pool_ci, NULL) == VK_SUCCESS);

         nir_shader *vs = build_simple_vs_for_lazy_cache(&t.device->compiler_info.nir_options[MESA_SHADER_VERTEX]);
         nir_shader *fs = build_sample_and_fragcoord_fs(
            &t.device->compiler_info.nir_options[MESA_SHADER_FRAGMENT], false, "t1_ctrl_fs");
         VkPipeline pipe = create_lazy_test_pipeline(&t, vs, fs, true, with_sri_flag != 0);

         const VkExtent2D sz1x1 = {1, 1};
         const VkFragmentShadingRateCombinerOpKHR ops_rep[2] = {
            VK_FRAGMENT_SHADING_RATE_COMBINER_OP_KEEP_KHR,
            VK_FRAGMENT_SHADING_RATE_COMBINER_OP_REPLACE_KHR,
         };

         VkCommandBuffer sec = alloc_sw_vrs_cmd(&t, &pool, VK_COMMAND_BUFFER_LEVEL_SECONDARY);
         begin_secondary_dyn_render(sec);
         radv_CmdBindPipeline(sec, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
         radv_CmdSetFragmentShadingRateKHR(sec, &sz1x1, ops_rep);
         radv_CmdDraw(sec, 3, 1, 0, 0);
         CHECK(radv_EndCommandBuffer(sec) == VK_SUCCESS);

         struct radv_cmd_buffer *rsec = radv_cmd_buffer_from_handle(sec);
         CHECK(util_dynarray_num_elements(&rsec->bc250_sw_vrs_patches, struct radv_bc250_sw_vrs_patch) == 0);
         struct radv_winsys_cs *wcs = radv_winsys_cs(rsec->cs->b);
         CHECK(wcs->num_ib_buffers == 1);
         ib_bytes[with_sri_flag] = (wcs->ib_buffers[0].cdw - (wcs->chain_ib ? 4u : 0u)) * 4u;
         ib_copy[with_sri_flag] = malloc(ib_bytes[with_sri_flag]);
         CHECK(ib_copy[with_sri_flag] != NULL);
         memcpy(ib_copy[with_sri_flag], radv_buffer_map(&t.ws.base, wcs->ib_buffers[0].bo), ib_bytes[with_sri_flag]);

         /* Primary execution uses fast allow_ib2=true with 0 patched calls even if view is non-NULL. */
         if (with_sri_flag) {
            struct radv_image img = {0};
            struct radv_image_view view = {.image = &img};
            VkCommandBuffer pri = alloc_sw_vrs_cmd(&t, &pool, VK_COMMAND_BUFFER_LEVEL_PRIMARY);
            begin_primary_with_sri(pri, &view, (VkExtent2D){8, 8});
            t.ws.ib2_calls = 0;
            t.ws.patched_calls = 0;
            radv_CmdExecuteCommands(pri, 1, &sec);
            CHECK(t.ws.patched_calls == 0 && t.ws.ib2_calls == 1);
            CHECK(radv_EndCommandBuffer(pri) == VK_SUCCESS);
            vk_common_FreeCommandBuffers(dev, vk_command_pool_to_handle(&pool), 1, &pri);
         }

         vk_common_FreeCommandBuffers(dev, vk_command_pool_to_handle(&pool), 1, &sec);
         radv_DestroyPipeline(dev, pipe, NULL);
         ralloc_free(fs);
         ralloc_free(vs);
         vk_command_pool_finish(&pool);
         sw_vrs_test_dev_finish(&t);
      }
      CHECK(ib_bytes[0] > 0 && ib_bytes[0] == ib_bytes[1]);
      CHECK(memcmp(ib_copy[0], ib_copy[1], ib_bytes[0]) == 0);
      free(ib_copy[0]);
      free(ib_copy[1]);
   }
}

static void
sw_vrs_set_env(const char *name, const char *val)
{
#ifdef _WIN32
   _putenv_s(name, val ? val : "");
#else
   if (val && val[0])
      setenv(name, val, 1);
   else
      unsetenv(name);
#endif
}

static void
test_tier2_default_release_and_lab_env_contract(void)
{
   PFN_bc250_query_vrs_provenance query =
      (PFN_bc250_query_vrs_provenance)vk_icdGetInstanceProcAddr(VK_NULL_HANDLE, BC250_VRS_PROVENANCE_QUERY_NAME);
   CHECK(query != NULL);
   if (!query)
      return;

   struct saved_env {
      const char *name;
      char *old_val;
   } saved[3] = {
      {"RADV_BC250_SW_VRS", NULL},
      {"RADV_BC250_SW_VRS_TIER2", NULL},
      {"RADV_BC250_VRS_NOOP", NULL},
   };
   for (unsigned i = 0; i < ARRAY_SIZE(saved); i++) {
      const char *cur = getenv(saved[i].name);
      if (cur)
         saved[i].old_val = strdup(cur);
      sw_vrs_set_env(saved[i].name, NULL);
   }

   struct synthetic_default_pdev {
      struct radv_instance instance;
      struct radeon_winsys ws;
      struct radv_physical_device pdev;
   };

   /* 1. Zero env vars on CHIP_GFX1013: Tier 2 SW-VRS must be ON by default in both Release and Lab. */
   struct synthetic_default_pdev *sp = calloc(1, sizeof(*sp));
   CHECK(sp != NULL);
   if (sp) {
      sp->instance.vk.app_info.api_version = VK_API_VERSION_1_4;
      sp->pdev.vk.instance = &sp->instance.vk;
      sp->pdev.ws = &sp->ws;
      sp->pdev.info.gfx_level = GFX10;
      sp->pdev.info.family = CHIP_GFX1013;
      sp->pdev.info.has_graphics = true;
      sp->pdev.info.ip[AMD_IP_GFX].num_queues = 1;
      sp->pdev.info.ip[AMD_IP_COMPUTE].num_queues = 1;
      sp->pdev.drirc.debug.force_vk_devicename = (char *)"";
      ac_fill_compiler_info(&sp->pdev.info, NULL, false);

      radv_bc250_init_vrs_mode(&sp->pdev);
      radv_physical_device_get_supported_extensions(&sp->pdev, &sp->pdev.vk.supported_extensions);
      radv_physical_device_get_features(&sp->pdev, &sp->pdev.vk.supported_features);
      radv_physical_device_get_properties(&sp->pdev);

      const enum bc250_vrs_mode zero_env_mode = query(radv_physical_device_to_handle(&sp->pdev));
      CHECK(!sp->pdev.bc250_vrs_noop);
      CHECK(sp->pdev.bc250_sw_vrs);
      CHECK(sp->pdev.bc250_sw_vrs_tier2);
      CHECK(sp->pdev.vk.supported_extensions.KHR_fragment_shading_rate);
      CHECK(!sp->pdev.vk.supported_extensions.EXT_shader_object);
      CHECK(sp->pdev.vk.supported_features.pipelineFragmentShadingRate);
      CHECK(sp->pdev.vk.supported_features.primitiveFragmentShadingRate);
      CHECK(sp->pdev.vk.supported_features.attachmentFragmentShadingRate);
      CHECK(!sp->pdev.vk.supported_features.shaderObject);
      CHECK(sp->pdev.vk.properties.minFragmentShadingRateAttachmentTexelSize.width == 8);
      CHECK(sp->pdev.vk.properties.minFragmentShadingRateAttachmentTexelSize.height == 8);
      CHECK(sp->pdev.vk.properties.maxFragmentShadingRateAttachmentTexelSize.width == 8);
      CHECK(sp->pdev.vk.properties.maxFragmentShadingRateAttachmentTexelSize.height == 8);
      CHECK(sp->pdev.vk.properties.fragmentShadingRateNonTrivialCombinerOps);
      CHECK(sp->pdev.vk.properties.fragmentShadingRateStrictMultiplyCombiner);
      CHECK(sp->pdev.vk.properties.fragmentShadingRateWithShaderSampleMask);
      CHECK(sp->pdev.vk.properties.primitiveFragmentShadingRateWithMultipleViewports);
      CHECK(zero_env_mode == BC250_VRS_MODE_SOFTWARE_TIER2);

      /* 2. RADV_BC250_SW_VRS_TIER2=0 in env: Lab opts out to Tier 1; Release ignores env and stays Tier 2. */
      sw_vrs_set_env("RADV_BC250_SW_VRS_TIER2", "0");
      radv_bc250_init_vrs_mode(&sp->pdev);
      radv_physical_device_get_supported_extensions(&sp->pdev, &sp->pdev.vk.supported_extensions);
      radv_physical_device_get_features(&sp->pdev, &sp->pdev.vk.supported_features);
      radv_physical_device_get_properties(&sp->pdev);
      const enum bc250_vrs_mode opt_out_mode = query(radv_physical_device_to_handle(&sp->pdev));
#ifdef AMDGPU_WDDM_LAB_FLAVOUR
      CHECK(sp->pdev.bc250_sw_vrs);
      CHECK(!sp->pdev.bc250_sw_vrs_tier2);
      CHECK(sp->pdev.vk.supported_extensions.EXT_shader_object);
      CHECK(sp->pdev.vk.supported_features.pipelineFragmentShadingRate);
      CHECK(!sp->pdev.vk.supported_features.primitiveFragmentShadingRate);
      CHECK(!sp->pdev.vk.supported_features.attachmentFragmentShadingRate);
      CHECK(opt_out_mode == BC250_VRS_MODE_SOFTWARE_TIER1);
      printf("VRS_DEFAULT_CONTRACT: flavour=lab zero_env_mode=%u opt_out_mode=%u\n", (unsigned)zero_env_mode,
             (unsigned)opt_out_mode);
#else
      CHECK(sp->pdev.bc250_sw_vrs);
      CHECK(sp->pdev.bc250_sw_vrs_tier2);
      CHECK(!sp->pdev.vk.supported_extensions.EXT_shader_object);
      CHECK(sp->pdev.vk.supported_features.pipelineFragmentShadingRate);
      CHECK(sp->pdev.vk.supported_features.primitiveFragmentShadingRate);
      CHECK(sp->pdev.vk.supported_features.attachmentFragmentShadingRate);
      CHECK(opt_out_mode == BC250_VRS_MODE_SOFTWARE_TIER2);
      printf("VRS_DEFAULT_CONTRACT: flavour=release zero_env_mode=%u opt_out_mode=%u\n", (unsigned)zero_env_mode,
             (unsigned)opt_out_mode);
#endif
      sw_vrs_set_env("RADV_BC250_SW_VRS_TIER2", NULL);

      /* 3. Non-BC250 adapters never enable BC-250 SW-VRS Tier 2. */
      sp->pdev.info.gfx_level = GFX10;
      sp->pdev.info.family = CHIP_NAVI10;
      radv_bc250_init_vrs_mode(&sp->pdev);
      CHECK(!sp->pdev.bc250_sw_vrs && !sp->pdev.bc250_sw_vrs_tier2);
      CHECK(query(radv_physical_device_to_handle(&sp->pdev)) == BC250_VRS_MODE_NONE);

      sp->pdev.info.gfx_level = GFX11;
      sp->pdev.info.family = CHIP_PHOENIX;
      radv_bc250_init_vrs_mode(&sp->pdev);
      CHECK(!sp->pdev.bc250_sw_vrs && !sp->pdev.bc250_sw_vrs_tier2);
      CHECK(query(radv_physical_device_to_handle(&sp->pdev)) == BC250_VRS_MODE_NATIVE_HW);

      free(sp);
   }

   for (unsigned i = 0; i < ARRAY_SIZE(saved); i++) {
      sw_vrs_set_env(saved[i].name, saved[i].old_val);
      free(saved[i].old_val);
   }
}

static VkPipeline
create_non_vrs_static_pipeline(struct sw_vrs_test_dev *t, nir_shader *vs, nir_shader *fs)
{
   const VkFormat color_fmt = VK_FORMAT_R8G8B8A8_UNORM;
   const VkPipelineRenderingCreateInfo rendering_ci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
      .colorAttachmentCount = 1,
      .pColorAttachmentFormats = &color_fmt,
   };
   const VkPipelineShaderStageCreateInfo stages[2] = {
      {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = VK_SHADER_STAGE_VERTEX_BIT,
         .module = vk_shader_module_handle_from_nir(vs),
         .pName = "main",
      },
      {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = VK_SHADER_STAGE_FRAGMENT_BIT,
         .module = vk_shader_module_handle_from_nir(fs),
         .pName = "main",
      },
   };
   const VkPipelineVertexInputStateCreateInfo vi_state = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
   };
   const VkPipelineInputAssemblyStateCreateInfo ia_state = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
      .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
   };
   const VkViewport viewport = {0.0f, 0.0f, 1920.0f, 1080.0f, 0.0f, 1.0f};
   const VkRect2D scissor = {{0, 0}, {1920, 1080}};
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
   /* Static non-VRS pipeline: no FSR attachment flag, no dynamic FSR state (static 1x1). */
   const VkGraphicsPipelineCreateInfo gci = {
      .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
      .pNext = &rendering_ci,
      .flags = 0,
      .stageCount = 2,
      .pStages = stages,
      .pVertexInputState = &vi_state,
      .pInputAssemblyState = &ia_state,
      .pViewportState = &vp_state,
      .pRasterizationState = &rs_state,
      .pMultisampleState = &ms_state,
      .pColorBlendState = &cb_state,
      .pDynamicState = NULL,
      .layout = t->layout,
      .renderPass = VK_NULL_HANDLE,
      .subpass = 0,
   };
   VkPipeline pipe = VK_NULL_HANDLE;
   VkResult res =
      radv_CreateGraphicsPipelines(radv_device_to_handle(t->device), VK_NULL_HANDLE, 1, &gci, NULL, &pipe);
   CHECK(res == VK_SUCCESS && pipe != VK_NULL_HANDLE);
   return pipe;
}

static void
test_non_vrs_pipeline_byte_identical_isa(void)
{
   struct sw_vrs_test_dev t_on, t_off;
   CHECK(sw_vrs_test_dev_init(&t_on, true, true));
   CHECK(sw_vrs_test_dev_init(&t_off, true, false));

   nir_shader *vs_on = build_simple_vs_for_lazy_cache(&t_on.device->compiler_info.nir_options[MESA_SHADER_VERTEX]);
   nir_shader *fs_on_nir =
      build_sample_and_fragcoord_fs(&t_on.device->compiler_info.nir_options[MESA_SHADER_FRAGMENT], false, "novrs_fs");
   nir_shader *vs_off = build_simple_vs_for_lazy_cache(&t_off.device->compiler_info.nir_options[MESA_SHADER_VERTEX]);
   nir_shader *fs_off_nir =
      build_sample_and_fragcoord_fs(&t_off.device->compiler_info.nir_options[MESA_SHADER_FRAGMENT], false, "novrs_fs");

   VkPipeline h_on = create_non_vrs_static_pipeline(&t_on, vs_on, fs_on_nir);
   VkPipeline h_off = create_non_vrs_static_pipeline(&t_off, vs_off, fs_off_nir);
   if (h_on != VK_NULL_HANDLE && h_off != VK_NULL_HANDLE) {
      VK_FROM_HANDLE(radv_pipeline, b_on, h_on);
      VK_FROM_HANDLE(radv_pipeline, b_off, h_off);
      struct radv_graphics_pipeline *p_on = radv_pipeline_to_graphics(b_on);
      struct radv_graphics_pipeline *p_off = radv_pipeline_to_graphics(b_off);

      CHECK(!p_on->uses_vrs_attachment && !p_off->uses_vrs_attachment);
      CHECK(p_on->bc250_sw_vrs_lazy == NULL ||
            (p_on->bc250_sw_vrs_lazy->fs == NULL && p_on->bc250_sw_vrs_lazy->ready == 0));
      CHECK(p_off->bc250_sw_vrs_lazy == NULL ||
            (p_off->bc250_sw_vrs_lazy->fs == NULL && p_off->bc250_sw_vrs_lazy->ready == 0));

      const mesa_shader_stage stages[2] = {MESA_SHADER_VERTEX, MESA_SHADER_FRAGMENT};
      for (unsigned i = 0; i < ARRAY_SIZE(stages); i++) {
         const struct radv_shader *s_on = p_on->base.shaders[stages[i]];
         const struct radv_shader *s_off = p_off->base.shaders[stages[i]];
         CHECK(s_on != NULL && s_off != NULL);
         if (!s_on || !s_off)
            continue;
         CHECK(s_on->code_size > 0 && s_on->code_size == s_off->code_size);
         CHECK(s_on->exec_size > 0 && s_on->exec_size == s_off->exec_size);
         CHECK(s_on->config.num_sgprs == s_off->config.num_sgprs);
         CHECK(s_on->config.num_vgprs == s_off->config.num_vgprs);
         CHECK(s_on->alloc != NULL && s_off->alloc != NULL);
         if (s_on->alloc && s_off->alloc && s_on->code_size == s_off->code_size) {
            const uint8_t *code_on = (const uint8_t *)s_on->alloc->arena->ptr + s_on->alloc->offset;
            const uint8_t *code_off = (const uint8_t *)s_off->alloc->arena->ptr + s_off->alloc->offset;
            CHECK(memcmp(code_on, code_off, s_on->code_size) == 0);
         }
         if (stages[i] == MESA_SHADER_FRAGMENT) {
            CHECK(!s_on->info.ps.uses_bc250_sw_vrs && !s_off->info.ps.uses_bc250_sw_vrs);
            printf("NON_VRS_PIPELINE_ISA: fs code_size=%u exec_size=%u sgprs=%u vgprs=%u identical=1 lazy=%s\n",
                   s_on->code_size, s_on->exec_size, s_on->config.num_sgprs, s_on->config.num_vgprs,
                   p_on->bc250_sw_vrs_lazy ? "uncompiled" : "null");
         }
      }
   }

   radv_DestroyPipeline(radv_device_to_handle(t_on.device), h_on, NULL);
   radv_DestroyPipeline(radv_device_to_handle(t_off.device), h_off, NULL);
   ralloc_free(fs_on_nir);
   ralloc_free(vs_on);
   ralloc_free(fs_off_nir);
   ralloc_free(vs_off);
   sw_vrs_test_dev_finish(&t_on);
   sw_vrs_test_dev_finish(&t_off);
}

int
main(void)
{
   glsl_type_singleton_init_or_ref();

   test_vrs_provenance_query();
   test_force_disable_vrs_exclusions();
   test_nir_basic_pos_bary_and_abi();
   test_nir_derivs_and_implicit_tex();
   test_nir_discard_propagation();
   test_nir_uav_only_zero_io();
   test_nir_fallback_impure_deriv();
   test_nir_fallback_with_discard_and_global_load();
   test_query_pool_composition();
   test_quad_math_invariants();
   test_lazy_sw_vrs_specialization();
   test_layer_viewport_no_phantom_param_exports();
   test_tier2_psr_producer_consumer_and_counterexamples();
   test_tier2_static_1x1_and_elect_bailout();
   test_tier2_ps_input_slot_order_prim_id_viewport_psr();
   test_ps_input_slot_order_prim_id_before_viewport();
   test_bary_ref_masked_pos_store_split();
   test_gfx10_tier1_no_pos1_for_psr();
   test_tier2_multislot_varying_disqualified();
   test_tier2_sv_coverage_gather_scatter_and_cov_out_6();
   test_tier2_trimmed_subgroup_aco_compile();
   test_tier2_bary_at_offset_centroid_and_sample();
   test_tier2_physical_device_caps_and_cache_keys();
   test_non_vrs_bit_identical_binary();
   test_force_disable_vrs_frag_pos_tier2_gate();
   test_lazy_sw_vrs_weak_mem_cache_lifetime();
   test_fixed_draw_rates();
   test_secondary_cmdbuf_sw_vrs_sri_inheritance();
   test_tier2_default_release_and_lab_env_contract();
   test_non_vrs_pipeline_byte_identical_isa();

   glsl_type_singleton_decref();

   if (failures) {
      fprintf(stderr, "radv_sw_vrs_test: %d/%d checks FAILED\n", failures, checks);
      return 1;
   }
   printf("radv_sw_vrs_test: %d/%d checks PASSED\n", checks, checks);
   return 0;
}
