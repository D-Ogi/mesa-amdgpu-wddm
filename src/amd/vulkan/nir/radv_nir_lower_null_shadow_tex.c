/* Copyright (c) 2026 D-Ogi */
/* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 */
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
#include "util/hash_table.h"
#include "util/set.h"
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

static nir_def *
get_or_emit_is_null(struct hash_table *null_cache, nir_def *img_desc)
{
   struct hash_entry *entry = _mesa_hash_table_search(null_cache, img_desc);
   if (entry)
      return (nir_def *)entry->data;

   /* Every valid SQ_IMG_RSRC descriptor has non-zero format in word 1 and non-zero base
    * address in word 0; NULL descriptors are zero-filled. Hoist the 1-bit predicate right
    * after img_desc (and after any trailing phis when img_desc is itself a phi) so
    * multi-tap shadow loops check it once and img_desc does not need to stay live across
    * VMEM clauses.
    */
   nir_builder b = nir_builder_at(nir_after_instr_and_phis(nir_def_instr(img_desc)));
   nir_def *is_null = nir_ieq_imm(&b, nir_ior(&b, nir_channel(&b, img_desc, 0), nir_channel(&b, img_desc, 1)), 0);
   _mesa_hash_table_insert(null_cache, img_desc, is_null);
   return is_null;
}

struct fallback_cache_entry {
   nir_def *samp_desc;
   nir_def *dref;
   unsigned bit_size;
   nir_def *scalar;
};

static nir_def *
emit_fallback_scalar(nir_builder *b, struct util_dynarray *cache, nir_def *samp_desc, nir_def *dref, unsigned bit_size)
{
   util_dynarray_foreach (cache, struct fallback_cache_entry, e) {
      if (e->samp_desc == samp_desc && e->dref == dref && e->bit_size == bit_size)
         return e->scalar;
   }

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

   nir_def *scalar = nir_b2fN(b, cmp, bit_size);
   struct fallback_cache_entry entry = {
      .samp_desc = samp_desc,
      .dref = dref,
      .bit_size = bit_size,
      .scalar = scalar,
   };
   util_dynarray_append(cache, entry);
   return scalar;
}

static bool
instr_uses_any_def(nir_src *src, void *state)
{
   struct set *defs = state;
   return _mesa_set_search(defs, src->ssa) == NULL;
}

static void
lower_null_shadow_cluster(struct hash_table *null_cache, nir_tex_instr **texs, unsigned count)
{
   assert(count > 0);
   nir_tex_instr *last_tex = texs[count - 1];
   nir_def *img_desc = nir_get_tex_src(texs[0], nir_tex_src_texture_handle);
   nir_def *is_null = get_or_emit_is_null(null_cache, img_desc);

   nir_builder b = nir_builder_at(nir_after_instr(&last_tex->instr));

   nir_def **fallbacks = malloc(count * sizeof(nir_def *));
   nir_def **sparse_res = calloc(count, sizeof(nir_def *));
   struct util_dynarray scalar_cache = UTIL_DYNARRAY_INIT;

   /* Guard all NULL-descriptor compare ALU for the entire tap cluster inside a single
    * if (is_null) placed after the last shadow tap. All taps in the cluster stay back-to-back
    * in one basic block so ACO emits a single VMEM s_clause, and shared (samp_desc, dref)
    * fallback evaluations are emitted once per cluster.
    */
   nir_push_if(&b, is_null);

   for (unsigned i = 0; i < count; i++) {
      nir_tex_instr *tex = texs[i];
      nir_def *samp_desc = nir_get_tex_src(tex, nir_tex_src_sampler_handle);
      nir_def *dref = nir_get_tex_src(tex, nir_tex_src_comparator);
      nir_def *fallback_scalar = emit_fallback_scalar(&b, &scalar_cache, samp_desc, dref, tex->def.bit_size);

      const unsigned total_comps = tex->def.num_components;
      const unsigned data_comps = tex->is_sparse ? total_comps - 1 : total_comps;

      if (total_comps == 1) {
         fallbacks[i] = fallback_scalar;
      } else {
         nir_def *comps[NIR_MAX_VEC_COMPONENTS];
         for (unsigned c = 0; c < data_comps; c++)
            comps[c] = fallback_scalar;
         if (tex->is_sparse) {
            sparse_res[i] = nir_channel(&b, &tex->def, data_comps);
            comps[data_comps] = sparse_res[i];
         }
         fallbacks[i] = nir_vec(&b, comps, total_comps);
      }
   }

   nir_pop_if(&b, NULL);

   for (unsigned i = 0; i < count; i++) {
      nir_tex_instr *tex = texs[i];
      nir_def *res = nir_if_phi(&b, fallbacks[i], &tex->def);
      nir_instr *res_instr = nir_def_instr(res);
      nir_instr *sparse_instr = sparse_res[i] ? nir_def_instr(sparse_res[i]) : NULL;

      nir_foreach_use_including_if_safe (use_src, &tex->def) {
         if (!nir_src_is_if(use_src)) {
            nir_instr *use_instr = nir_src_use_instr(use_src);
            if (use_instr == res_instr || use_instr == sparse_instr)
               continue;
         }
         nir_src_rewrite(use_src, res);
      }
   }

   util_dynarray_fini(&scalar_cache);
   free(sparse_res);
   free(fallbacks);
}

static bool
lower_block_null_shadow_tex(struct hash_table *null_cache, nir_block *block)
{
   /* Partition all eligible shadow taps in this block into maximal same-img_desc clusters
    * where no instruction between the first and last tap of a cluster consumes a tap result
    * from the same cluster. Collect cluster slices before splitting the block with nir_push_if.
    */
   struct util_dynarray all_texs = UTIL_DYNARRAY_INIT;
   struct util_dynarray cluster_counts = UTIL_DYNARRAY_INIT;
   struct set *active_defs = _mesa_pointer_set_create(NULL);

   nir_def *cluster_img = NULL;
   unsigned cluster_len = 0;

   nir_foreach_instr (instr, block) {
      if (cluster_len > 0 && !nir_foreach_src(instr, instr_uses_any_def, active_defs)) {
         /* This instruction consumes a tap in the active cluster: flush cluster before it. */
         util_dynarray_append(&cluster_counts, cluster_len);
         _mesa_set_clear(active_defs, NULL);
         cluster_img = NULL;
         cluster_len = 0;
      }

      if (instr->type == nir_instr_type_tex) {
         nir_tex_instr *tex = nir_instr_as_tex(instr);
         if (is_eligible_shadow_tex(tex)) {
            nir_def *img_desc = nir_get_tex_src(tex, nir_tex_src_texture_handle);
            if (cluster_len > 0 && img_desc != cluster_img) {
               util_dynarray_append(&cluster_counts, cluster_len);
               _mesa_set_clear(active_defs, NULL);
               cluster_len = 0;
            }
            cluster_img = img_desc;
            util_dynarray_append(&all_texs, tex);
            _mesa_set_add(active_defs, &tex->def);
            cluster_len++;
         }
      }
   }

   if (cluster_len > 0)
      util_dynarray_append(&cluster_counts, cluster_len);

   const bool progress = util_dynarray_num_elements(&cluster_counts, unsigned) > 0;
   if (progress) {
      nir_tex_instr **texs = all_texs.data;
      unsigned offset = 0;
      util_dynarray_foreach (&cluster_counts, unsigned, count_ptr) {
         lower_null_shadow_cluster(null_cache, texs + offset, *count_ptr);
         offset += *count_ptr;
      }
   }

   _mesa_set_destroy(active_defs, NULL);
   util_dynarray_fini(&cluster_counts);
   util_dynarray_fini(&all_texs);
   return progress;
}

bool
radv_nir_lower_null_shadow_tex(nir_shader *shader)
{
   bool progress = false;

   nir_foreach_function_impl (impl, shader) {
      struct util_dynarray blocks = UTIL_DYNARRAY_INIT;
      nir_foreach_block (block, impl)
         util_dynarray_append(&blocks, block);

      struct hash_table *null_cache = _mesa_pointer_hash_table_create(NULL);
      bool impl_progress = false;

      util_dynarray_foreach (&blocks, nir_block *, block_ptr)
         impl_progress |= lower_block_null_shadow_tex(null_cache, *block_ptr);

      _mesa_hash_table_destroy(null_cache, NULL);
      util_dynarray_fini(&blocks);
      nir_progress(impl_progress, impl, nir_metadata_none);
      progress |= impl_progress;
   }

   return progress;
}
