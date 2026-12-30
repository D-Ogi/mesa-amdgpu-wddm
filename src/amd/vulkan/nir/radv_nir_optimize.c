/*
 * Copyright © 2016 Red Hat.
 * Copyright © 2016 Bas Nieuwenhuizen
 *
 * based in part on anv driver which is:
 * Copyright © 2015 Intel Corporation
 *
 * Copyright © 2025 Valve Corporation
 * Copyright (c) 2026 D-Ogi
 *
 * SPDX-License-Identifier: MIT AND PolyForm-Noncommercial-1.0.0
 */

/* Shared with the offline dot4 tool. Keep Vulkan state outside this file. */
#include "radv_nir_optimize.h"
#include "common/nir/ac_nir.h"
#include "nir_builder.h"

nir_function_impl *
radv_get_rt_shader_entrypoint(nir_shader *shader)
{
   nir_foreach_function_impl (impl, shader)
      if (impl->function->is_entrypoint || impl->function->is_exported)
         return impl;
   return NULL;
}

static uint8_t
vectorize_vec2_16bit(const nir_instr *instr, const void *_)
{
   if (instr->type != nir_instr_type_alu)
      return 0;

   const nir_alu_instr *alu = nir_instr_as_alu(instr);
   switch (alu->op) {
   case nir_op_f2e4m3fn:
   case nir_op_f2e4m3fn_sat:
   case nir_op_f2e4m3fn_satfn:
   case nir_op_f2e5m2:
   case nir_op_f2e5m2_sat:
   case nir_op_e4m3fn2f:
   case nir_op_e5m22f:
      return 2;
   default:
      break;
   }

   const unsigned bit_size = alu->def.bit_size;
   if (bit_size == 16)
      return 2;
   else if (bit_size == 8)
      return 4;
   else
      return 1;
}

void
radv_optimize_nir(struct nir_shader *shader, bool optimize_conservatively)
{
   bool progress;

   NIR_PASS(_, shader, nir_lower_alu_width, vectorize_vec2_16bit, NULL);
   NIR_PASS(_, shader, nir_opt_fp_math_ctrl);

   struct set *skip = _mesa_pointer_set_create(NULL);
   do {
      progress = false;

      NIR_LOOP_PASS(progress, skip, shader, nir_split_array_vars, nir_var_function_temp);
      NIR_LOOP_PASS(progress, skip, shader, nir_shrink_vec_array_vars, nir_var_function_temp | nir_var_mem_shared);
      NIR_LOOP_PASS(progress, skip, shader, nir_opt_copy_prop_vars);
      NIR_LOOP_PASS(progress, skip, shader, nir_opt_dead_write_vars);

      NIR_LOOP_PASS(_, skip, shader, nir_lower_phis_to_scalar, ac_nir_lower_phis_to_scalar_cb, NULL);
      NIR_LOOP_PASS(progress, skip, shader, nir_opt_copy_prop);
      NIR_LOOP_PASS(progress, skip, shader, nir_opt_remove_phis);
      NIR_LOOP_PASS(progress, skip, shader, nir_opt_dce);
      NIR_LOOP_PASS(progress, skip, shader, nir_opt_dead_cf);
      bool opt_loop_progress = false;
      NIR_LOOP_PASS_NOT_IDEMPOTENT(opt_loop_progress, skip, shader, nir_opt_loop);
      if (opt_loop_progress) {
         progress = true;
         NIR_LOOP_PASS(progress, skip, shader, nir_opt_copy_prop);
         NIR_LOOP_PASS(progress, skip, shader, nir_opt_remove_phis);
         NIR_LOOP_PASS(progress, skip, shader, nir_opt_dce);
      }
      NIR_LOOP_PASS_NOT_IDEMPOTENT(progress, skip, shader, nir_opt_if, nir_opt_if_optimize_phi_true_false);
      NIR_LOOP_PASS(progress, skip, shader, nir_opt_cse);
      NIR_LOOP_PASS(progress, skip, shader, nir_opt_uub, &(nir_opt_uub_options){0});

      nir_opt_peephole_select_options peephole_select_options = {
         .limit = 8,
         .indirect_load_ok = true,
         .expensive_alu_ok = !shader->options->prefer_branch_for_expensive_alu,
         .discard_ok = true,
         .fsqrt_is_expensive = shader->options->prefer_branch_for_expensive_alu,
      };
      NIR_LOOP_PASS(progress, skip, shader, nir_opt_peephole_select, &peephole_select_options);
      NIR_LOOP_PASS(progress, skip, shader, nir_opt_constant_folding);
      NIR_LOOP_PASS(progress, skip, shader, nir_opt_intrinsics);
      NIR_LOOP_PASS_NOT_IDEMPOTENT(progress, skip, shader, nir_opt_algebraic);
      NIR_LOOP_PASS(progress, skip, shader, nir_opt_phi_to_bool);
      NIR_LOOP_PASS(progress, skip, shader, nir_opt_phi_precision);

      NIR_LOOP_PASS(progress, skip, shader, nir_opt_undef);

      if (shader->options->max_unroll_iterations) {
         bool unroll_progess = false;
         NIR_LOOP_PASS_NOT_IDEMPOTENT(unroll_progess, skip, shader, nir_opt_loop_unroll);
         /* Loop unrolling can add trivial phis for constants defined in the loop,
          * which can break all kinds of validation if they aren't removed immediately.
          */
         if (unroll_progess) {
            progress = true;
            NIR_LOOP_PASS(progress, skip, shader, nir_opt_remove_phis);
         }
      }
   } while (progress && !optimize_conservatively);
   _mesa_set_destroy(skip, NULL);

   NIR_PASS(progress, shader, nir_opt_shrink_vectors, true);
   NIR_PASS(progress, shader, nir_remove_dead_variables,
            nir_var_function_temp | nir_var_shader_in | nir_var_shader_out | nir_var_mem_shared, NULL);

   if (shader->info.stage == MESA_SHADER_FRAGMENT && shader->info.fs.uses_discard)
      NIR_PASS(progress, shader, nir_opt_move_discards_to_top);

   NIR_PASS(progress, shader, nir_opt_move, nir_move_load_ubo);

   /* radv_get_rt_shader_entrypoint returns the entrypoint for non-RT shaders too. */
   nir_function_impl *entrypoint = radv_get_rt_shader_entrypoint(shader);
   nir_shader_gather_info(shader, entrypoint);
}

void
radv_optimize_nir_algebraic_early(nir_shader *nir)
{
   bool progress = true;
   bool had_opt_fp_math_ctrl = false;
   while (progress) {
      progress = false;
      NIR_PASS(_, nir, nir_opt_copy_prop);
      NIR_PASS(_, nir, nir_opt_dce);
      NIR_PASS(_, nir, nir_opt_constant_folding);
      NIR_PASS(_, nir, nir_opt_cse);

      nir_opt_peephole_select_options peephole_select_options = {
         .limit = 8,
         .indirect_load_ok = true,
         .expensive_alu_ok = !nir->options->prefer_branch_for_expensive_alu,
         .discard_ok = true,
         .fsqrt_is_expensive = nir->options->prefer_branch_for_expensive_alu,
      };
      NIR_PASS(progress, nir, nir_opt_peephole_select, &peephole_select_options);
      NIR_PASS(_, nir, nir_opt_undef);
      NIR_PASS(_, nir, nir_opt_phi_to_bool);
      NIR_PASS(progress, nir, nir_opt_remove_phis);
      NIR_PASS(progress, nir, nir_opt_dead_cf);
      NIR_PASS(progress, nir, nir_opt_algebraic);

      if (!had_opt_fp_math_ctrl) {
         NIR_PASS(progress, nir, nir_opt_fp_math_ctrl);
         had_opt_fp_math_ctrl = true;
      }
   }
}

void
radv_optimize_nir_algebraic_late(nir_shader *nir)
{
   /* Invariant position doesn't cover generic VS outputs used
    * to compute position in later stages.
    */
   if (nir->info.stage != MESA_SHADER_VERTEX || nir->info.next_stage == MESA_SHADER_FRAGMENT)
      NIR_PASS(_, nir, nir_opt_reassociate_for_fma);

   /* Do late algebraic optimization to turn add(a,
    * neg(b)) back into subs, then the mandatory cleanup
    * after algebraic.  Note that it may produce fnegs,
    * and if so then we need to keep running to squash
    * fneg(fneg(a)).
    */
   bool more_late_algebraic = true;
   struct set *skip = _mesa_pointer_set_create(NULL);
   while (more_late_algebraic) {
      more_late_algebraic = false;
      NIR_LOOP_PASS_NOT_IDEMPOTENT(more_late_algebraic, skip, nir, nir_opt_algebraic_late);
      NIR_LOOP_PASS(_, skip, nir, nir_opt_constant_folding);
      NIR_LOOP_PASS(_, skip, nir, nir_opt_copy_prop);
      NIR_LOOP_PASS(_, skip, nir, nir_opt_dce);
      NIR_LOOP_PASS(_, skip, nir, nir_opt_cse);
   }
   _mesa_set_destroy(skip, NULL);

   NIR_PASS(_, nir, nir_opt_uadd_carry, 32 | 64);
}

void
radv_optimize_nir_algebraic(nir_shader *nir, bool opt_offsets, bool opt_mqsad, enum amd_gfx_level gfx_level)
{
   radv_optimize_nir_algebraic_early(nir);

   if (opt_offsets) {
      const nir_opt_offsets_options offset_options = {
         .uniform_max = 0,
         .buffer_max = ~0,
         .shared_max = UINT16_MAX,
         .shared_atomic_max = UINT16_MAX,
         .allow_offset_wrap_cb = ac_nir_allow_offset_wrap_cb,
         .cb_data = &gfx_level,
      };
      NIR_PASS(_, nir, nir_opt_offsets, &offset_options);
   }
   if (opt_mqsad)
      NIR_PASS(_, nir, nir_opt_mqsad);

   radv_optimize_nir_algebraic_late(nir);
}

void
radv_optimize_nir_defer_sdot(nir_shader *nir)
{
   if (nir->info.stage == MESA_SHADER_COMPUTE && !nir->options->has_sdot_4x8) {
      /* Keep each signed packed dot product as one instruction for one full
       * optimization round, so that the round can fuse it with the adds of
       * its accumulator and unroll and clean up the loops around it. Then
       * lower it in software with the real options. has_sdot_4x8 is true
       * only in a copy of the options for this round, so no hardware dot
       * product is selected and no capability changes.
       */
      const nir_shader_compiler_options *real_options = nir->options;
      nir_shader_compiler_options deferred_options = *real_options;
      deferred_options.has_sdot_4x8 = true;
      nir->options = &deferred_options;
      radv_optimize_nir(nir, false);
      nir->options = real_options;
   }
}

static bool
lower_sdot_4x8_mad3_instr(nir_builder *b, nir_alu_instr *alu, void *unused)
{
   if (alu->op != nir_op_sdot_4x8_iadd)
      return false;
   if (nir_src_is_const(alu->src[0].src) || nir_src_is_const(alu->src[1].src))
      return false;

   /* Each signed byte is in [-128, 127], so every byte product fits in
    * signed 24-bit arithmetic and the four-lane sum is in [-65024, 65536].
    * Add the 32-bit accumulator last with wrapping arithmetic.
    */
   b->cursor = nir_before_instr(&alu->instr);
   nir_def *a = nir_ssa_for_alu_src(b, alu, 0);
   nir_def *bv = nir_ssa_for_alu_src(b, alu, 1);
   nir_def *c = nir_ssa_for_alu_src(b, alu, 2);

   nir_def *r = nir_build_alu2(b, nir_op_imul24_relaxed, nir_extract_i8_imm(b, a, 0),
                               nir_extract_i8_imm(b, bv, 0));
   for (unsigned i = 1; i < 4; i++)
      r = nir_imad24_ir3(b, nir_extract_i8_imm(b, a, i), nir_extract_i8_imm(b, bv, i), r);
   r = nir_iadd(b, r, c);
   nir_def_replace(&alu->def, r);
   return true;
}

bool
radv_nir_lower_sdot_4x8_mad3(nir_shader *shader)
{
   if (shader->info.stage != MESA_SHADER_COMPUTE || shader->options->has_sdot_4x8 ||
       !shader->options->has_imad24_ir3)
      return false;

   return nir_shader_alu_pass(shader, lower_sdot_4x8_mad3_instr, nir_metadata_control_flow, NULL);
}
