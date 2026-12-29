/*
 * SPDX-License-Identifier: MIT
 *
 * Host unit tests for RADV fragment-shader peephole_select expensive ALU
 * handling, loop-direct pure ALU LICM filtering, and stage isolation.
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
#include "radv_shader_args.h"
#include "radv_shader_graphics.h"
#include "radv_shader_info.h"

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

static nir_loop *
find_first_loop_in_list(struct exec_list *list)
{
   foreach_list_typed (nir_cf_node, node, node, list) {
      if (node->type == nir_cf_node_loop)
         return nir_cf_node_as_loop(node);
      if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         nir_loop *found = find_first_loop_in_list(&nif->then_list);
         if (found)
            return found;
         found = find_first_loop_in_list(&nif->else_list);
         if (found)
            return found;
      }
   }
   return NULL;
}

static nir_loop *
find_first_loop(nir_shader *nir)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   return find_first_loop_in_list(&impl->body);
}

static unsigned
count_alu_op_inside_loop(nir_loop *loop, nir_op op)
{
   unsigned n = 0;
   nir_foreach_block_in_cf_node (block, &loop->cf_node) {
      nir_foreach_instr (instr, block) {
         if (instr->type == nir_instr_type_alu && nir_instr_as_alu(instr)->op == op)
            n++;
      }
   }
   return n;
}

static unsigned
count_alu_op_before_loop(nir_shader *nir, nir_loop *loop, nir_op op)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_metadata_require(impl, nir_metadata_block_index);
   const unsigned pre_idx = nir_loop_predecessor_block(loop)->index;
   unsigned n = 0;
   nir_foreach_block (block, impl) {
      if (block->index > pre_idx)
         continue;
      nir_foreach_instr (instr, block) {
         if (instr->type == nir_instr_type_alu && nir_instr_as_alu(instr)->op == op)
            n++;
      }
   }
   return n;
}

static unsigned
count_intrinsic_inside_loop(nir_loop *loop, nir_intrinsic_op op)
{
   unsigned n = 0;
   nir_foreach_block_in_cf_node (block, &loop->cf_node) {
      nir_foreach_instr (instr, block) {
         if (instr->type == nir_instr_type_intrinsic && nir_instr_as_intrinsic(instr)->intrinsic == op)
            n++;
      }
   }
   return n;
}

static unsigned
count_intrinsic_before_loop(nir_shader *nir, nir_loop *loop, nir_intrinsic_op op)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_metadata_require(impl, nir_metadata_block_index);
   const unsigned pre_idx = nir_loop_predecessor_block(loop)->index;
   unsigned n = 0;
   nir_foreach_block (block, impl) {
      if (block->index > pre_idx)
         continue;
      nir_foreach_instr (instr, block) {
         if (instr->type == nir_instr_type_intrinsic && nir_instr_as_intrinsic(instr)->intrinsic == op)
            n++;
      }
   }
   return n;
}

static unsigned
count_tex_inside_loop(nir_loop *loop)
{
   unsigned n = 0;
   nir_foreach_block_in_cf_node (block, &loop->cf_node) {
      nir_foreach_instr (instr, block) {
         if (instr->type == nir_instr_type_tex)
            n++;
      }
   }
   return n;
}

static unsigned
count_tex_before_loop(nir_shader *nir, nir_loop *loop)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_metadata_require(impl, nir_metadata_block_index);
   const unsigned pre_idx = nir_loop_predecessor_block(loop)->index;
   unsigned n = 0;
   nir_foreach_block (block, impl) {
      if (block->index > pre_idx)
         continue;
      nir_foreach_instr (instr, block) {
         if (instr->type == nir_instr_type_tex)
            n++;
      }
   }
   return n;
}

static nir_shader *
build_licm_header_break_shader(mesa_shader_stage stage, const nir_shader_compiler_options *options,
                               bool include_fs_non_alu_guards)
{
   nir_builder b = nir_builder_init_simple_shader(stage, options, "radv_fs_licm_header_break");
   nir_variable *k_var = nir_local_variable_create(b.impl, glsl_int_type(), "k");
   nir_variable *acc_var = nir_local_variable_create(b.impl, glsl_float_type(), "acc");

   nir_def *n_in = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0), .base = 0, .range = 32);
   nir_def *base_f = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 4), .base = 0, .range = 32);
   nir_def *addr_lo = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 16), .base = 0, .range = 32);
   nir_def *addr_hi = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 20), .base = 0, .range = 32);
   nir_def *mem_addr = nir_pack_64_2x32_split(&b, addr_lo, addr_hi);
   nir_def *uv_in = NULL;
   if (include_fs_non_alu_guards) {
      uv_in = nir_load_input(&b, 2, 32, nir_imm_int(&b, 0),
                             .base = 0, .component = 0,
                             .io_semantics = {.location = VARYING_SLOT_VAR0, .num_slots = 1});
   }

   nir_store_var(&b, k_var, nir_imm_int(&b, 0), 1);
   nir_store_var(&b, acc_var, nir_imm_float(&b, 0.0f), 1);

   nir_push_loop(&b);
   {
      nir_def *k = nir_load_var(&b, k_var);
      nir_push_if(&b, nir_ior(&b, nir_ige(&b, k, n_in), nir_ige_imm(&b, k, 16)));
      {
         nir_jump(&b, nir_jump_break);
      }
      nir_pop_if(&b, NULL);

      /* Direct loop-body pure ALU after header break: i2f32 + frcp must hoist on FS only. */
      nir_def *nf = nir_i2f32(&b, n_in);
      nir_def *inv_n = nir_frcp(&b, nf);
      nir_def *kf = nir_fadd_imm(&b, nir_i2f32(&b, k), 0.5f);
      /* Offset 256 (dword 64) exceeds the 64-dword inline push constant mask, so
       * descriptor lowering turns it into a reorderable load_global (then load_global_amd)
       * that must NOT hoist across the header break. */
      nir_def *bias = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 256), .base = 0, .range = 260);
      nir_def *term = nir_fadd(&b, nir_fmul(&b, kf, inv_n), bias);

      if (include_fs_non_alu_guards) {
         /* Reorderable memory load must stay inside the loop. */
         nir_def *mem_val = nir_load_global(&b, 1, 32, mem_addr, .access = ACCESS_CAN_REORDER, .align_mul = 4);
         term = nir_fadd(&b, term, mem_val);

         /* Explicit-LOD texture op with loop-invariant coords/handles must stay inside the loop. */
         nir_tex_instr *tex = nir_tex_instr_create(b.shader, 4);
         tex->op = nir_texop_txl;
         tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
         tex->dest_type = nir_type_float32;
         tex->coord_components = 2;
         nir_def *img_words[8];
         for (unsigned i = 0; i < 8; i++)
            img_words[i] = nir_imm_int(&b, i == 1 ? 0x100u : 0u);
         nir_def *img = nir_vec(&b, img_words, 8);
         nir_def *samp = nir_imm_ivec4(&b, 0, 0, 0, 0);
         tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, uv_in);
         tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_float(&b, 0.0f));
         tex->src[2] = nir_tex_src_for_ssa(nir_tex_src_texture_handle, img);
         tex->src[3] = nir_tex_src_for_ssa(nir_tex_src_sampler_handle, samp);
         nir_def_init(&tex->instr, &tex->def, 4, 32);
         nir_builder_instr_insert(&b, &tex->instr);
         term = nir_fadd(&b, term, nir_channel(&b, &tex->def, 0));

         /* Derivative and divergent subgroup op must stay inside the loop. */
         nir_def *deriv = nir_ddx(&b, nir_channel(&b, uv_in, 0));
         term = nir_fadd(&b, term, deriv);

         nir_def *sg = nir_read_first_invocation(&b, nir_channel(&b, uv_in, 1));
         term = nir_fadd(&b, term, sg);
      }

      nir_def *acc = nir_fadd(&b, nir_load_var(&b, acc_var), term);

      /* Pure ALU inside a nested if must NOT be hoisted. */
      nir_push_if(&b, nir_ieq_imm(&b, k, 3));
      {
         nir_def *nested_sq = nir_fsqrt(&b, base_f);
         nir_store_var(&b, acc_var, nir_fadd(&b, acc, nested_sq), 1);
      }
      nir_push_else(&b, NULL);
      {
         nir_store_var(&b, acc_var, acc, 1);
      }
      nir_pop_if(&b, NULL);

      nir_store_var(&b, k_var, nir_iadd_imm(&b, k, 1), 1);
   }
   nir_pop_loop(&b, NULL);

   nir_def *out_val = nir_load_var(&b, acc_var);
   if (stage == MESA_SHADER_FRAGMENT) {
      nir_store_output(&b, out_val, nir_imm_int(&b, 0),
                       .base = 0, .write_mask = 0x1,
                       .io_semantics = {
                          .location = FRAG_RESULT_DATA0,
                          .num_slots = 1,
                       });
   } else {
      nir_store_global(&b, out_val, nir_imm_int64(&b, 0x1000), .align_mul = 4);
   }
   NIR_PASS(_, b.shader, nir_lower_vars_to_ssa);
   nir_validate_shader(b.shader, "build_licm_header_break_shader");
   return b.shader;
}

static void
run_postprocess_stage(const struct radv_compiler_info *ci, mesa_shader_stage stage, nir_shader *nir)
{
   struct radv_graphics_state_key gfx_state;
   radv_graphics_state_key_init(ci, &gfx_state);

   struct radv_shader_stage st;
   memset(&st, 0, sizeof(st));
   st.stage = stage;
   st.next_stage = stage == MESA_SHADER_VERTEX ? MESA_SHADER_FRAGMENT : MESA_SHADER_NONE;
   st.nir = nir;
   if (stage == MESA_SHADER_FRAGMENT)
      st.nir->info.outputs_written = BITFIELD64_BIT(FRAG_RESULT_DATA0);
   else if (stage == MESA_SHADER_COMPUTE)
      st.nir->info.workgroup_size[0] = 64;

   radv_nir_shader_info_init(stage, st.next_stage, &st.info);
   radv_nir_shader_info_pass(ci, st.nir, &st.layout, &st.key, &gfx_state, false, &st.info);
   radv_declare_shader_args(ci, &gfx_state, &st, st.next_stage, NULL);
   radv_postprocess_nir(ci, &gfx_state, &st);
}

static void
test_radv_fs_licm_filter(const struct radv_compiler_info *ci)
{
   /* 1. Fragment shader: loop-direct pure ALU (i2f32 + frcp) hoists across header break,
    * while push_constant, memory load, texture, derivative, subgroup op, and nested-if ALU stay inside. */
   nir_shader *fs = build_licm_header_break_shader(
      MESA_SHADER_FRAGMENT, &ci->nir_options[MESA_SHADER_FRAGMENT], true);
   run_postprocess_stage(ci, MESA_SHADER_FRAGMENT, fs);

   nir_loop *fs_loop = find_first_loop(fs);
   CHECK(fs_loop != NULL);
   if (fs_loop) {
      CHECK(count_alu_op_inside_loop(fs_loop, nir_op_frcp) == 0u);
      CHECK(count_alu_op_before_loop(fs, fs_loop, nir_op_frcp) >= 1u);
      CHECK(count_alu_op_before_loop(fs, fs_loop, nir_op_i2f32) >= 1u);

      /* Nested-if pure ALU must not hoist. */
      CHECK(count_alu_op_inside_loop(fs_loop, nir_op_fsqrt) == 1u);
      CHECK(count_alu_op_before_loop(fs, fs_loop, nir_op_fsqrt) == 0u);

      /* Loop-direct non-inline push_constant and global memory load (both lowered to
       * load_global_amd by radv_postprocess_nir), plus texture, derivative, and subgroup op,
       * must remain inside the loop and never hoist before it. */
      CHECK(count_intrinsic_inside_loop(fs_loop, nir_intrinsic_load_global_amd) == 2u);
      CHECK(count_intrinsic_before_loop(fs, fs_loop, nir_intrinsic_load_global_amd) == 0u);
      CHECK(count_tex_inside_loop(fs_loop) == 1u);
      CHECK(count_tex_before_loop(fs, fs_loop) == 0u);
      CHECK(count_intrinsic_inside_loop(fs_loop, nir_intrinsic_ddx) == 1u);
      CHECK(count_intrinsic_before_loop(fs, fs_loop, nir_intrinsic_ddx) == 0u);
      CHECK(count_intrinsic_inside_loop(fs_loop, nir_intrinsic_read_first_invocation) == 1u);
      CHECK(count_intrinsic_before_loop(fs, fs_loop, nir_intrinsic_read_first_invocation) == 0u);
   }
   ralloc_free(fs);

   /* 2. Non-fragment stages (CS and VS) keep NULL LICM filter: frcp stays inside the loop. */
   const mesa_shader_stage non_fs_stages[] = {
      MESA_SHADER_COMPUTE,
      MESA_SHADER_VERTEX,
   };
   for (unsigned s = 0; s < ARRAY_SIZE(non_fs_stages); s++) {
      const mesa_shader_stage stage = non_fs_stages[s];
      nir_shader *sh = build_licm_header_break_shader(stage, &ci->nir_options[stage], false);
      run_postprocess_stage(ci, stage, sh);

      nir_loop *lp = find_first_loop(sh);
      CHECK(lp != NULL);
      if (lp) {
         CHECK(count_alu_op_inside_loop(lp, nir_op_frcp) >= 1u);
         CHECK(count_alu_op_before_loop(sh, lp, nir_op_frcp) == 0u);
      }
      ralloc_free(sh);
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
   test_radv_fs_licm_filter(&ci);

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
   fs = build_licm_header_break_shader(MESA_SHADER_FRAGMENT, opts, false);
   run_postprocess_stage(&ci, MESA_SHADER_FRAGMENT, fs);
   nir_loop *loop = find_first_loop(fs);
   CHECK(loop != NULL);
   if (loop) {
      CHECK(count_alu_op_inside_loop(loop, nir_op_frcp) >= 1u);
      CHECK(count_alu_op_before_loop(fs, loop, nir_op_frcp) == 0u);
   }
   ralloc_free(fs);

   glsl_type_singleton_decref();

   printf("radv_fs_peephole_licm_test: %u checks, %u failures\n", checks, failures);
   return failures ? 1 : 0;
}
