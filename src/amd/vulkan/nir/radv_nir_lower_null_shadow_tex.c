/* SPDX-License-Identifier: MIT */
/* Lower shadow texture sampling (sample_c / gather4_c) so that a NULL image descriptor
 * evaluates SQ_IMG_SAMP_WORD0.DEPTH_COMPARE_FUNC(dref, 0.0f) instead of returning raw 0.0f.
 *
 * On AMD GPUs (GFX6-GFX12), a NULL image descriptor (all-zero SQ_IMG_RSRC) causes
 * image_sample_c* / image_gather4_c* to return 0.0 directly without running the sampler's
 * depth comparison function against 0.0. Direct3D 11/12 requires NULL SRVs (including SRVs
 * whose ResourceMinLODClamp exceeds the texture's mip range) to read 0.0 and still evaluate
 * ComparisonFunc(dref, 0.0) (e.g. ALWAYS -> 1.0, EQUAL(0, 0) -> 1.0, GREATER(ref > 0) -> 1.0).
 */

#include "amdgfxregs.h"
#include "nir_builder.h"
#include "radv_nir.h"
#include "util/u_dynarray.h"

static bool
is_shadow_sampling_op(nir_texop op)
{
   switch (op) {
   case nir_texop_tex:
   case nir_texop_txb:
   case nir_texop_txl:
   case nir_texop_txd:
   case nir_texop_tg4:
      return true;
   default:
      return false;
   }
}

static bool
is_eligible_shadow_tex(nir_tex_instr *tex)
{
   if (!tex->is_shadow || !is_shadow_sampling_op(tex->op))
      return false;

   nir_def *img_desc = nir_get_tex_src(tex, nir_tex_src_texture_handle);
   nir_def *samp_desc = nir_get_tex_src(tex, nir_tex_src_sampler_handle);
   nir_def *dref = nir_get_tex_src(tex, nir_tex_src_comparator);
   if (!img_desc || !samp_desc || !dref)
      return false;

   /* Expect lowered raw descriptors (uvec8 image resource, uvec4 sampler state). */
   if (img_desc->bit_size != 32 || img_desc->num_components < 4 || samp_desc->bit_size != 32)
      return false;

   return true;
}

static void
lower_null_shadow_tex_instr(nir_builder *b, nir_tex_instr *tex)
{
   nir_def *img_desc = nir_get_tex_src(tex, nir_tex_src_texture_handle);
   nir_def *samp_desc = nir_get_tex_src(tex, nir_tex_src_sampler_handle);
   nir_def *dref = nir_get_tex_src(tex, nir_tex_src_comparator);

   /* Every valid SQ_IMG_RSRC descriptor has non-zero format in word 1 and non-zero base
    * address in word 0; NULL descriptors are zero-filled. Compute the 1-bit predicate before
    * the texture fetch so img_desc does not need to stay live across the VMEM instruction.
    */
   b->cursor = nir_before_instr(&tex->instr);
   nir_def *is_null = nir_ieq_imm(b, nir_ior(b, nir_channel(b, img_desc, 0), nir_channel(b, img_desc, 1)), 0);

   /* SQ_IMG_SAMP_WORD0.DEPTH_COMPARE_FUNC is bits [14:12] across GFX6-GFX12:
    *   0 = NEVER        (000)   4 = GREATER      (100)
    *   1 = LESS         (001)   5 = NOTEQUAL     (101)
    *   2 = EQUAL        (010)   6 = GREATEREQUAL (110)
    *   3 = LESSEQUAL    (011)   7 = ALWAYS       (111)
    * Bit 0 = (dref < 0), Bit 1 = (dref == 0), Bit 2 = (dref > 0).
    * For NaN (unordered), only NOTEQUAL (5) and ALWAYS (7) return true: (func & 5) == 5.
    */
   static_assert(S_008F30_DEPTH_COMPARE_FUNC(1) == (1u << 12) &&
                 V_008F30_SQ_TEX_DEPTH_COMPARE_NEVER == 0 &&
                 V_008F30_SQ_TEX_DEPTH_COMPARE_LESS == 1 &&
                 V_008F30_SQ_TEX_DEPTH_COMPARE_EQUAL == 2 &&
                 V_008F30_SQ_TEX_DEPTH_COMPARE_LESSEQUAL == 3 &&
                 V_008F30_SQ_TEX_DEPTH_COMPARE_GREATER == 4 &&
                 V_008F30_SQ_TEX_DEPTH_COMPARE_NOTEQUAL == 5 &&
                 V_008F30_SQ_TEX_DEPTH_COMPARE_GREATEREQUAL == 6 &&
                 V_008F30_SQ_TEX_DEPTH_COMPARE_ALWAYS == 7,
                 "SQ_IMG_SAMP_WORD0.DEPTH_COMPARE_FUNC encoding mismatch");

   b->cursor = nir_after_instr(&tex->instr);
   nir_def *sparse_residency = NULL;

   /* Guard all NULL-descriptor compare ALU inside if (is_null). For uniform descriptors ACO
    * emits a single scalar branch skipping the entire block on every non-NULL shadow tap; for
    * divergent descriptors only lanes with a NULL image descriptor execute the fallback.
    */
   nir_push_if(b, is_null);

   nir_def *func = nir_ubfe_imm(b, nir_channel(b, samp_desc, 0), 12, 3);

   const unsigned old_fp_math_ctrl = b->fp_math_ctrl;
   b->fp_math_ctrl |= nir_fp_exact | nir_fp_preserve_nan | nir_fp_preserve_inf;

   nir_def *ref = dref->bit_size == 32 ? dref : nir_f2f32(b, dref);
   nir_def *zero = nir_imm_float(b, 0.0f);

   nir_def *is_lt = nir_flt(b, ref, zero);
   nir_def *is_eq = nir_feq(b, ref, zero);
   nir_def *is_gt = nir_flt(b, zero, ref);
   /* Bit-pattern NaN test (exp == 0xff && mantissa != 0) catches qNaN and sNaN even if
    * upstream producers lack preserve_nan or nir_opt_algebraic runs afterwards.
    */
   nir_def *is_unord = nir_ult(b, nir_imm_int(b, 0x7f800000u), nir_iand_imm(b, ref, 0x7fffffffu));

   b->fp_math_ctrl = old_fp_math_ctrl;

   nir_def *bit0 = nir_i2b(b, nir_iand_imm(b, func, 1));
   nir_def *bit1 = nir_i2b(b, nir_iand_imm(b, func, 2));
   nir_def *bit2 = nir_i2b(b, nir_iand_imm(b, func, 4));

   nir_def *cmp_ord = nir_ior(b, nir_ior(b, nir_iand(b, bit0, is_lt), nir_iand(b, bit1, is_eq)),
                              nir_iand(b, bit2, is_gt));
   nir_def *cmp_unord = nir_iand(b, is_unord, nir_iand(b, bit0, bit2));
   nir_def *cmp = nir_ior(b, cmp_ord, cmp_unord);

   nir_def *fallback_scalar = nir_b2fN(b, cmp, tex->def.bit_size);
   const unsigned total_comps = tex->def.num_components;
   const unsigned data_comps = tex->is_sparse ? total_comps - 1 : total_comps;

   nir_def *fallback;
   if (total_comps == 1) {
      fallback = fallback_scalar;
   } else {
      nir_def *comps[NIR_MAX_VEC_COMPONENTS];
      for (unsigned i = 0; i < data_comps; i++)
         comps[i] = fallback_scalar;
      if (tex->is_sparse) {
         sparse_residency = nir_channel(b, &tex->def, data_comps);
         comps[data_comps] = sparse_residency;
      }
      fallback = nir_vec(b, comps, total_comps);
   }

   nir_pop_if(b, NULL);

   nir_def *res = nir_if_phi(b, fallback, &tex->def);
   nir_instr *res_instr = nir_def_instr(res);
   nir_instr *sparse_instr = sparse_residency ? nir_def_instr(sparse_residency) : NULL;

   nir_foreach_use_including_if_safe (use_src, &tex->def) {
      if (!nir_src_is_if(use_src)) {
         nir_instr *use_instr = nir_src_use_instr(use_src);
         if (use_instr == res_instr || use_instr == sparse_instr)
            continue;
      }
      nir_src_rewrite(use_src, res);
   }
}

bool
radv_nir_lower_null_shadow_tex(nir_shader *shader)
{
   bool progress = false;

   nir_foreach_function_impl (impl, shader) {
      struct util_dynarray texs = UTIL_DYNARRAY_INIT;

      nir_foreach_block (block, impl) {
         nir_foreach_instr (instr, block) {
            if (instr->type == nir_instr_type_tex) {
               nir_tex_instr *tex = nir_instr_as_tex(instr);
               if (is_eligible_shadow_tex(tex))
                  util_dynarray_append(&texs, tex);
            }
         }
      }

      const bool impl_progress = util_dynarray_num_elements(&texs, nir_tex_instr *) > 0;
      if (impl_progress) {
         nir_builder b = nir_builder_create(impl);
         util_dynarray_foreach (&texs, nir_tex_instr *, tex_ptr)
            lower_null_shadow_tex_instr(&b, *tex_ptr);
      }

      util_dynarray_fini(&texs);
      nir_progress(impl_progress, impl, nir_metadata_none);
      progress |= impl_progress;
   }

   return progress;
}
