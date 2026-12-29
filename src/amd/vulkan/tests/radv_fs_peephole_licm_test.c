/*
 * SPDX-License-Identifier: MIT
 *
 * Host unit tests for RADV fragment-shader peephole_select expensive ALU
 * handling and stage isolation.
 */

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ac_gpu_info.h"
#include "nir.h"
#include "nir_builder.h"
#include "radv_shader.h"
#include "radv_shader_graphics.h"

static unsigned checks = 0;
static unsigned failures = 0;

#define CHECK(cond)                                                                                                    \
   do {                                                                                                                \
      checks++;                                                                                                        \
      if (!(cond)) {                                                                                                   \
         fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                                               \
         failures++;                                                                                                   \
      }                                                                                                                \
   } while (0)

static void
init_test_compiler_info(struct radeon_info *gpu, struct radv_compiler_info *ci, bool phoenix)
{
   memset(gpu, 0, sizeof(*gpu));
   gpu->gfx_level = phoenix ? GFX11 : GFX10;
   gpu->family = phoenix ? CHIP_PHOENIX : CHIP_GFX1013;
   ac_fill_compiler_info(gpu, NULL, false);

   memset(ci, 0, sizeof(*ci));
   ci->ac = &gpu->compiler_info;
   ci->hw.address32_hi = 0x1000u;
   ci->key.ps_wave_size = 64;
   ci->key.cs_wave_size = 64;
   ci->key.ge_wave_size = 64;
   ci->debug.family = gpu->family;
   radv_init_ps_epilog_format_infos(ci);
   radv_get_nir_options(ci);
}

static unsigned
count_nir_top_ifs(nir_shader *nir)
{
   unsigned n = 0;
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   foreach_list_typed (nir_cf_node, node, node, &impl->body) {
      if (node->type == nir_cf_node_if)
         n++;
   }
   return n;
}

static unsigned
count_nir_alu_op(nir_shader *nir, nir_op op)
{
   unsigned n = 0;
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_foreach_block (block, impl) {
      nir_foreach_instr (instr, block) {
         if (instr->type == nir_instr_type_alu && nir_instr_as_alu(instr)->op == op)
            n++;
      }
   }
   return n;
}

enum branch_alu_kind {
   BRANCH_ALU_FSQRT,
   BRANCH_ALU_FSQRT_DIV,
   BRANCH_ALU_CHEAP_FADD,
};

static nir_shader *
build_branch_shader(mesa_shader_stage stage, const nir_shader_compiler_options *options,
                    enum branch_alu_kind kind, nir_selection_control control)
{
   nir_builder b = nir_builder_init_simple_shader(stage, options, "radv_fs_peephole_branch");
   nir_def *disc = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0), .base = 0, .range = 16);
   nir_def *a = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 4), .base = 0, .range = 16);
   nir_def *cond = nir_flt_imm(&b, disc, 0.0f);
   nir_def *res_then = NULL;
   nir_def *res_else = NULL;

   nir_if *nif = nir_push_if(&b, cond);
   nif->control = control;
   {
      res_then = nir_imm_float(&b, 0.0f);
   }
   nir_push_else(&b, nif);
   {
      if (kind == BRANCH_ALU_CHEAP_FADD) {
         res_else = nir_fadd(&b, disc, a);
      } else {
         nir_def *sq = nir_fsqrt(&b, disc);
         res_else = (kind == BRANCH_ALU_FSQRT_DIV) ? nir_fdiv(&b, sq, a) : sq;
      }
   }
   nir_pop_if(&b, nif);

   nir_def *res = nir_if_phi(&b, res_then, res_else);
   if (stage == MESA_SHADER_FRAGMENT) {
      nir_store_output(&b, res, nir_imm_int(&b, 0),
                       .base = 0, .write_mask = 0x1,
                       .io_semantics = {
                          .location = FRAG_RESULT_DATA0,
                          .num_slots = 1,
                       });
   } else {
      nir_store_global(&b, res, nir_imm_int64(&b, 0x1000), .align_mul = 4);
   }
   nir_validate_shader(b.shader, "build_branch_shader");
   return b.shader;
}

static void
test_direct_nir_peephole_select_fsqrt(const struct radv_compiler_info *ci)
{
   const nir_shader_compiler_options *opts = &ci->nir_options[MESA_SHADER_FRAGMENT];

   /* 1. fsqrt with expensive_alu_ok=false must not flatten. */
   nir_shader *s_no = build_branch_shader(MESA_SHADER_FRAGMENT, opts, BRANCH_ALU_FSQRT, nir_selection_control_none);
   nir_opt_peephole_select_options opt_no = {
      .limit = 8,
      .indirect_load_ok = true,
      .expensive_alu_ok = false,
      .discard_ok = true,
      .fsqrt_is_expensive = true,
   };
   CHECK(!nir_opt_peephole_select(s_no, &opt_no));
   CHECK(count_nir_top_ifs(s_no) == 1u);
   CHECK(count_nir_alu_op(s_no, nir_op_fsqrt) == 1u);
   ralloc_free(s_no);

   /* 2. fsqrt with expensive_alu_ok=true must flatten. */
   nir_shader *s_yes = build_branch_shader(MESA_SHADER_FRAGMENT, opts, BRANCH_ALU_FSQRT, nir_selection_control_none);
   nir_opt_peephole_select_options opt_yes = {
      .limit = 8,
      .indirect_load_ok = true,
      .expensive_alu_ok = true,
      .discard_ok = true,
   };
   CHECK(nir_opt_peephole_select(s_yes, &opt_yes));
   CHECK(count_nir_top_ifs(s_yes) == 0u);
   CHECK(count_nir_alu_op(s_yes, nir_op_fsqrt) == 1u);
   ralloc_free(s_yes);

   /* 3. Explicit nir_selection_control_flatten overrides expensive_alu_ok=false. */
   nir_shader *s_flat =
      build_branch_shader(MESA_SHADER_FRAGMENT, opts, BRANCH_ALU_FSQRT, nir_selection_control_flatten);
   CHECK(nir_opt_peephole_select(s_flat, &opt_no));
   CHECK(count_nir_top_ifs(s_flat) == 0u);
   CHECK(count_nir_alu_op(s_flat, nir_op_fsqrt) == 1u);
   ralloc_free(s_flat);
}

static void
test_radv_peephole_select_stage_isolation(const struct radv_compiler_info *ci)
{
   /* 1. Fragment shader preserves fsqrt and fsqrt/a branches across both passes. */
   const enum branch_alu_kind expensive_kinds[] = {BRANCH_ALU_FSQRT, BRANCH_ALU_FSQRT_DIV};
   for (unsigned k = 0; k < ARRAY_SIZE(expensive_kinds); k++) {
      nir_shader *fs_opt = build_branch_shader(MESA_SHADER_FRAGMENT, &ci->nir_options[MESA_SHADER_FRAGMENT],
                                               expensive_kinds[k], nir_selection_control_none);
      radv_optimize_nir(fs_opt, false);
      CHECK(count_nir_top_ifs(fs_opt) == 1u);
      CHECK(count_nir_alu_op(fs_opt, nir_op_fsqrt) >= 1u);
      radv_optimize_nir_algebraic_early(fs_opt);
      CHECK(count_nir_top_ifs(fs_opt) == 1u);
      CHECK(count_nir_alu_op(fs_opt, nir_op_fsqrt) >= 1u);
      ralloc_free(fs_opt);

      nir_shader *fs_early = build_branch_shader(MESA_SHADER_FRAGMENT, &ci->nir_options[MESA_SHADER_FRAGMENT],
                                                 expensive_kinds[k], nir_selection_control_none);
      radv_optimize_nir_algebraic_early(fs_early);
      CHECK(count_nir_top_ifs(fs_early) == 1u);
      CHECK(count_nir_alu_op(fs_early, nir_op_fsqrt) >= 1u);
      ralloc_free(fs_early);
   }

   /* 2. Fragment shader still honors explicit nir_selection_control_flatten and flattens cheap ALU. */
   nir_shader *fs_flatten = build_branch_shader(MESA_SHADER_FRAGMENT, &ci->nir_options[MESA_SHADER_FRAGMENT],
                                                BRANCH_ALU_FSQRT, nir_selection_control_flatten);
   radv_optimize_nir(fs_flatten, false);
   CHECK(count_nir_top_ifs(fs_flatten) == 0u);
   CHECK(count_nir_alu_op(fs_flatten, nir_op_fsqrt) >= 1u);
   ralloc_free(fs_flatten);

   nir_shader *fs_flatten_early = build_branch_shader(MESA_SHADER_FRAGMENT, &ci->nir_options[MESA_SHADER_FRAGMENT],
                                                      BRANCH_ALU_FSQRT, nir_selection_control_flatten);
   radv_optimize_nir_algebraic_early(fs_flatten_early);
   CHECK(count_nir_top_ifs(fs_flatten_early) == 0u);
   CHECK(count_nir_alu_op(fs_flatten_early, nir_op_fsqrt) >= 1u);
   ralloc_free(fs_flatten_early);

   nir_shader *fs_cheap = build_branch_shader(MESA_SHADER_FRAGMENT, &ci->nir_options[MESA_SHADER_FRAGMENT],
                                              BRANCH_ALU_CHEAP_FADD, nir_selection_control_none);
   radv_optimize_nir(fs_cheap, false);
   CHECK(count_nir_top_ifs(fs_cheap) == 0u);
   ralloc_free(fs_cheap);

   /* 3. Non-fragment stages keep expensive_alu_ok=true in both passes. */
   const mesa_shader_stage non_fs_stages[] = {
      MESA_SHADER_VERTEX,
      MESA_SHADER_TESS_CTRL,
      MESA_SHADER_TESS_EVAL,
      MESA_SHADER_GEOMETRY,
      MESA_SHADER_MESH,
      MESA_SHADER_TASK,
      MESA_SHADER_COMPUTE,
   };
   for (unsigned s = 0; s < ARRAY_SIZE(non_fs_stages); s++) {
      const mesa_shader_stage stage = non_fs_stages[s];
      for (unsigned k = 0; k < ARRAY_SIZE(expensive_kinds); k++) {
         nir_shader *sh_opt =
            build_branch_shader(stage, &ci->nir_options[stage], expensive_kinds[k], nir_selection_control_none);
         radv_optimize_nir(sh_opt, false);
         CHECK(count_nir_top_ifs(sh_opt) == 0u);
         ralloc_free(sh_opt);

         nir_shader *sh_early =
            build_branch_shader(stage, &ci->nir_options[stage], expensive_kinds[k], nir_selection_control_none);
         radv_optimize_nir_algebraic_early(sh_early);
         CHECK(count_nir_top_ifs(sh_early) == 0u);
         ralloc_free(sh_early);
      }
   }
}

int
main(void)
{
   glsl_type_singleton_init_or_ref();

   struct radeon_info gpu;
   struct radv_compiler_info ci;
   init_test_compiler_info(&gpu, &ci, true);
   CHECK(ci.nir_options[MESA_SHADER_FRAGMENT].prefer_branch_for_expensive_alu);
   CHECK(!ci.nir_options[MESA_SHADER_VERTEX].prefer_branch_for_expensive_alu);

   test_direct_nir_peephole_select_fsqrt(&ci);
   test_radv_peephole_select_stage_isolation(&ci);

   init_test_compiler_info(&gpu, &ci, false);
   const nir_shader_compiler_options *opts = &ci.nir_options[MESA_SHADER_FRAGMENT];
   CHECK(!opts->prefer_branch_for_expensive_alu);
   nir_shader *fs = build_branch_shader(MESA_SHADER_FRAGMENT, opts, BRANCH_ALU_FSQRT, nir_selection_control_none);
   radv_optimize_nir(fs, false);
   CHECK(count_nir_top_ifs(fs) == 0u);
   ralloc_free(fs);
   fs = build_branch_shader(MESA_SHADER_FRAGMENT, opts, BRANCH_ALU_FSQRT, nir_selection_control_none);
   radv_optimize_nir_algebraic_early(fs);
   CHECK(count_nir_top_ifs(fs) == 0u);
   ralloc_free(fs);

   glsl_type_singleton_decref();

   printf("radv_fs_peephole_licm_test: %u checks, %u failures\n", checks, failures);
   return failures ? 1 : 0;
}
