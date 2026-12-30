/*
 * Copyright (c) 2026 D-Ogi
 * SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
 *
 * Offline / lab builds only. Each signed byte is in [-128,127] and the
 * four-term sum fits in a signed 32-bit value. Add the accumulator last
 * with wrapping arithmetic. Leave other opcodes and constant weights to NIR.
 */
#include "radv_nir_dot4_lab.h"
#include "radv_nir_optimize.h"
#include "nir_builder.h"

static bool
prepass_one(nir_builder *b, nir_alu_instr *alu, void *data)
{
   const bool two_chain = *(const bool *)data;
   if (alu->op != nir_op_sdot_4x8_iadd)
      return false;
   if (nir_src_is_const(alu->src[0].src) || nir_src_is_const(alu->src[1].src))
      return false;

   b->cursor = nir_before_instr(&alu->instr);
   nir_def *a = nir_ssa_for_alu_src(b, alu, 0);
   nir_def *bv = nir_ssa_for_alu_src(b, alu, 1);
   nir_def *c = nir_ssa_for_alu_src(b, alu, 2);
   nir_def *r;
   if (two_chain) {
      nir_def *r01 = nir_build_alu2(b, nir_op_imul24_relaxed, nir_extract_i8_imm(b, a, 0),
                                    nir_extract_i8_imm(b, bv, 0));
      r01 = nir_imad24_ir3(b, nir_extract_i8_imm(b, a, 1), nir_extract_i8_imm(b, bv, 1), r01);
      nir_def *r23 = nir_build_alu2(b, nir_op_imul24_relaxed, nir_extract_i8_imm(b, a, 2),
                                    nir_extract_i8_imm(b, bv, 2));
      r23 = nir_imad24_ir3(b, nir_extract_i8_imm(b, a, 3), nir_extract_i8_imm(b, bv, 3), r23);
      r = nir_iadd(b, r01, r23);
   } else {
      r = nir_build_alu2(b, nir_op_imul24_relaxed, nir_extract_i8_imm(b, a, 0),
                         nir_extract_i8_imm(b, bv, 0));
      for (unsigned i = 1; i < 4; i++)
         r = nir_imad24_ir3(b, nir_extract_i8_imm(b, a, i), nir_extract_i8_imm(b, bv, i), r);
   }
   r = nir_iadd(b, r, c);
   nir_def_replace(&alu->def, r);
   return true;
}

void
radv_nir_dot4_initial(nir_shader *s, enum radv_dot4_variant variant)
{
   if (s->info.stage != MESA_SHADER_COMPUTE || s->options->has_sdot_4x8 ||
       !s->options->has_imad24_ir3)
      variant = RADV_DOT4_DEFAULT;

   if (variant != RADV_DOT4_EARLY)
      radv_optimize_nir_defer_sdot(s);

   if (variant == RADV_DOT4_MAD3) {
      NIR_PASS(_, s, radv_nir_lower_sdot_4x8_mad3);
   } else if (variant == RADV_DOT4_TWOCHAIN) {
      bool two_chain = true;
      NIR_PASS(_, s, nir_shader_alu_pass, prepass_one, nir_metadata_control_flow, &two_chain);
   }
   radv_optimize_nir(s, false);
}
