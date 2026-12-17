/* SPDX-License-Identifier: MIT */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "amdgfxregs.h"
#include "nir.h"
#include "nir_builder.h"
#include "radv_nir.h"

static const nir_shader_compiler_options options = {0};
static unsigned checks;

#define CHECK(condition)                                                                                               \
   do {                                                                                                                \
      checks++;                                                                                                        \
      if (!(condition)) {                                                                                              \
         fprintf(stderr, "FAIL line %u: %s\n", __LINE__, #condition);                                                  \
         exit(1);                                                                                                      \
      }                                                                                                                \
   } while (0)

static bool
expected_compare(unsigned func, float dref)
{
   bool unord = isnan(dref);
   switch (func) {
   case V_008F30_SQ_TEX_DEPTH_COMPARE_NEVER:
      return false;
   case V_008F30_SQ_TEX_DEPTH_COMPARE_LESS:
      return !unord && dref < 0.0f;
   case V_008F30_SQ_TEX_DEPTH_COMPARE_EQUAL:
      return !unord && dref == 0.0f;
   case 3: /* LESSEQUAL */
      return !unord && dref <= 0.0f;
   case V_008F30_SQ_TEX_DEPTH_COMPARE_GREATER:
      return !unord && dref > 0.0f;
   case V_008F30_SQ_TEX_DEPTH_COMPARE_NOTEQUAL:
      return unord || dref != 0.0f;
   case 6: /* GREATEREQUAL */
      return !unord && dref >= 0.0f;
   case V_008F30_SQ_TEX_DEPTH_COMPARE_ALWAYS:
      return true;
   default:
      abort();
   }
}

static void
optimize(nir_shader *shader)
{
   bool progress;
   do {
      progress = nir_opt_constant_folding(shader);
      progress |= nir_opt_algebraic(shader);
      progress |= nir_opt_copy_prop(shader);
      progress |= nir_opt_dead_cf(shader);
      progress |= nir_opt_dce(shader);
   } while (progress);
   nir_validate_shader(shader, "null shadow tex test after optimization");
}

static nir_shader *
build_shadow_shader(nir_texop op, bool is_sparse, bool is_shadow, bool null_desc, unsigned cmp_func, float dref)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &options, "null_shadow_test");

   unsigned num_srcs = is_shadow ? 4 : 3;
   if (op == nir_texop_txl)
      num_srcs++;

   nir_tex_instr *tex = nir_tex_instr_create(b.shader, num_srcs);
   tex->op = op;
   tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
   tex->dest_type = nir_type_float32;
   tex->coord_components = 2;
   tex->is_shadow = is_shadow;
   tex->is_sparse = is_sparse;

   nir_def *img_words[8];
   for (unsigned i = 0; i < 8; i++)
      img_words[i] = nir_imm_int(&b, (!null_desc && i == 1) ? 0x100u : 0u);
   nir_def *img = nir_vec(&b, img_words, 8);
   nir_def *samp = nir_imm_ivec4(&b, S_008F30_DEPTH_COMPARE_FUNC(cmp_func), 0, 0, 0);

   unsigned idx = 0;
   tex->src[idx++] = nir_tex_src_for_ssa(nir_tex_src_coord, nir_imm_vec2(&b, 0.5f, 0.5f));
   if (is_shadow)
      tex->src[idx++] = nir_tex_src_for_ssa(nir_tex_src_comparator, nir_imm_float(&b, dref));
   if (op == nir_texop_txl)
      tex->src[idx++] = nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_float(&b, 0.0f));
   tex->src[idx++] = nir_tex_src_for_ssa(nir_tex_src_texture_handle, img);
   tex->src[idx++] = nir_tex_src_for_ssa(nir_tex_src_sampler_handle, samp);

   unsigned data_comps = (op == nir_texop_tg4 || !is_shadow) ? 4 : 1;
   unsigned total_comps = data_comps + (is_sparse ? 1 : 0);
   nir_def_init(&tex->instr, &tex->def, total_comps, 32);
   nir_builder_instr_insert(&b, &tex->instr);

   /* Store the data components (and residency component if sparse) to SSBO. */
   nir_store_ssbo(&b, &tex->def, nir_imm_int(&b, 0), nir_imm_int(&b, 0), .align_mul = 4,
                  .write_mask = (1u << total_comps) - 1u);
   return b.shader;
}

static nir_intrinsic_instr *
find_store_ssbo(nir_shader *shader)
{
   nir_foreach_function_impl (impl, shader) {
      nir_foreach_block (block, impl) {
         nir_foreach_instr (instr, block) {
            if (instr->type == nir_instr_type_intrinsic) {
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               if (intr->intrinsic == nir_intrinsic_store_ssbo)
                  return intr;
            }
         }
      }
   }
   return NULL;
}

static float
u2f(uint32_t u)
{
   float f;
   memcpy(&f, &u, sizeof(f));
   return f;
}

static void
test_null_shadow_eval(nir_texop op, bool is_sparse)
{
   const uint32_t dref_bits[] = {
      0xff800000u, /* -INF */
      0xbf800000u, /* -1.0f */
      0x80000000u, /* -0.0f */
      0x00000000u, /* +0.0f */
      0x3f000000u, /* +0.5f */
      0x3f800000u, /* +1.0f */
      0x7f800000u, /* +INF */
      0x7f800001u, /* +sNaN */
      0xff800001u, /* -sNaN */
      0x7fc00000u, /* +qNaN */
      0xffc00000u, /* -qNaN */
   };
   const unsigned data_comps = (op == nir_texop_tg4) ? 4 : 1;

   for (unsigned func = 0; func < 8; func++) {
      for (unsigned d = 0; d < ARRAY_SIZE(dref_bits); d++) {
         float dref = u2f(dref_bits[d]);
         nir_shader *shader = build_shadow_shader(op, is_sparse, true, true, func, dref);
         CHECK(radv_nir_lower_null_shadow_tex(shader));
         nir_validate_shader(shader, "after radv_nir_lower_null_shadow_tex");
         optimize(shader);

         nir_intrinsic_instr *store = find_store_ssbo(shader);
         CHECK(store != NULL);

         float exp = expected_compare(func, dref) ? 1.0f : 0.0f;
         if (!is_sparse) {
            /* With constant NULL descriptor and constant dref, the entire bcsel folds to constant exp! */
            CHECK(nir_src_is_const(store->src[0]));
            for (unsigned c = 0; c < data_comps; c++)
               CHECK(nir_src_comp_as_float(store->src[0], c) == exp);
         } else {
            /* Sparse: data components fold to exp, residency component comes from tex! */
            nir_scalar s0 = nir_scalar_resolved(store->src[0].ssa, 0);
            CHECK(nir_scalar_is_const(s0));
            CHECK(nir_scalar_as_float(s0) == exp);
            if (data_comps == 4) {
               for (unsigned c = 1; c < 4; c++) {
                  nir_scalar sc = nir_scalar_resolved(store->src[0].ssa, c);
                  CHECK(nir_scalar_is_const(sc));
                  CHECK(nir_scalar_as_float(sc) == exp);
               }
            }
            nir_scalar sres = nir_scalar_resolved(store->src[0].ssa, data_comps);
            CHECK(!nir_scalar_is_const(sres));
            CHECK(nir_def_instr(sres.def)->type == nir_instr_type_tex);
         }
         ralloc_free(shader);
      }
   }
}

static void
test_non_null_passthrough(void)
{
   nir_shader *shader = build_shadow_shader(nir_texop_tex, false, true, false, V_008F30_SQ_TEX_DEPTH_COMPARE_ALWAYS,
                                            0.5f);
   CHECK(radv_nir_lower_null_shadow_tex(shader));
   optimize(shader);

   nir_intrinsic_instr *store = find_store_ssbo(shader);
   CHECK(store != NULL);
   /* Valid descriptor -> bcsel(false, fallback, tex) folds straight back to tex! */
   CHECK(!nir_src_is_const(store->src[0]));
   CHECK(nir_def_instr(store->src[0].ssa)->type == nir_instr_type_tex);
   ralloc_free(shader);
}

static void
test_non_shadow_untouched(void)
{
   nir_shader *shader = build_shadow_shader(nir_texop_tex, false, false, true, V_008F30_SQ_TEX_DEPTH_COMPARE_ALWAYS,
                                            0.5f);
   CHECK(!radv_nir_lower_null_shadow_tex(shader));
   ralloc_free(shader);
}

static void
test_dynamic_dref_preserves_nan(void)
{
   /* Regression test for BD-489: nir_opt_algebraic must NOT fold is_unord to false when dref
    * is a dynamic SSA value (e.g., load_push_constant) and later evaluates with sNaN/qNaN.
    */
   const uint32_t dref_bits[] = {
      0x7f800001u, /* +sNaN */
      0xff800001u, /* -sNaN */
      0x7fc00000u, /* +qNaN */
      0xffc00000u, /* -qNaN */
      0x7f800000u, /* +INF */
      0xff800000u, /* -INF */
      0x80000000u, /* -0.0f */
      0x00000000u, /* +0.0f */
      0xbf800000u, /* -1.0f */
      0x3f000000u, /* +0.5f */
   };

   for (unsigned op_idx = 0; op_idx < 2; op_idx++) {
      nir_texop op = op_idx == 0 ? nir_texop_tex : nir_texop_tg4;
      unsigned data_comps = op == nir_texop_tg4 ? 4 : 1;

      for (unsigned func = 0; func < 8; func++) {
         nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &options, "dyn_dref_nan");
         nir_def *dyn_dref = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0), .base = 0, .range = 4);

         nir_tex_instr *tex = nir_tex_instr_create(b.shader, 4);
         tex->op = op;
         tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
         tex->dest_type = nir_type_float32;
         tex->coord_components = 2;
         tex->is_shadow = true;

         nir_def *img_words[8];
         for (unsigned i = 0; i < 8; i++)
            img_words[i] = nir_imm_int(&b, 0u);
         nir_def *img = nir_vec(&b, img_words, 8);
         nir_def *samp = nir_imm_ivec4(&b, S_008F30_DEPTH_COMPARE_FUNC(func), 0, 0, 0);

         tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, nir_imm_vec2(&b, 0.5f, 0.5f));
         tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_comparator, dyn_dref);
         tex->src[2] = nir_tex_src_for_ssa(nir_tex_src_texture_handle, img);
         tex->src[3] = nir_tex_src_for_ssa(nir_tex_src_sampler_handle, samp);
         nir_def_init(&tex->instr, &tex->def, data_comps, 32);
         nir_builder_instr_insert(&b, &tex->instr);

         nir_store_ssbo(&b, &tex->def, nir_imm_int(&b, 0), nir_imm_int(&b, 0), .align_mul = 4,
                        .write_mask = (1u << data_comps) - 1u);

         CHECK(radv_nir_lower_null_shadow_tex(b.shader));
         /* Run full algebraic + constant folding while dref is STILL dynamic! */
         optimize(b.shader);

         /* Now clone the post-algebraic shader for each concrete dref bit pattern and substitute
          * the dynamic load_push_constant with the constant bit pattern to verify exact evaluation.
          */
         for (unsigned d = 0; d < ARRAY_SIZE(dref_bits); d++) {
            nir_shader *clone = nir_shader_clone(NULL, b.shader);
            nir_function_impl *impl = nir_shader_get_entrypoint(clone);
            nir_builder cb = nir_builder_create(impl);
            nir_foreach_block (block, impl) {
               nir_foreach_instr_safe (instr, block) {
                  if (instr->type == nir_instr_type_intrinsic) {
                     nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
                     if (intr->intrinsic == nir_intrinsic_load_push_constant) {
                        cb.cursor = nir_before_instr(instr);
                        nir_def *imm = nir_imm_int(&cb, dref_bits[d]);
                        nir_def_replace(&intr->def, imm);
                     }
                  }
               }
            }
            optimize(clone);

            nir_intrinsic_instr *store = find_store_ssbo(clone);
            CHECK(store != NULL);
            CHECK(nir_src_is_const(store->src[0]));
            float exp = expected_compare(func, u2f(dref_bits[d])) ? 1.0f : 0.0f;
            for (unsigned c = 0; c < data_comps; c++)
               CHECK(nir_src_comp_as_float(store->src[0], c) == exp);

            ralloc_free(clone);
         }

         ralloc_free(b.shader);
      }
   }
}

static bool
block_contains_op(nir_block *block, nir_op op)
{
   nir_foreach_instr (instr, block) {
      if (instr->type == nir_instr_type_alu && nir_instr_as_alu(instr)->op == op)
         return true;
   }
   return false;
}

static bool
is_fallback_alu_op(nir_op op)
{
   return op == nir_op_ubfe || op == nir_op_flt || op == nir_op_feq || op == nir_op_b2f32;
}

static void
test_fallback_guarded_by_if(nir_texop op, bool is_sparse, unsigned num_taps)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &options, "null_shadow_if_guard");
   const unsigned data_comps = (op == nir_texop_tg4) ? 4 : 1;
   const unsigned total_comps = data_comps + (is_sparse ? 1 : 0);

   nir_def *dref = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0), .base = 0, .range = 4);
   nir_def *accum = NULL;

   for (unsigned t = 0; t < num_taps; t++) {
      nir_def *img = nir_load_ubo(&b, 8, 32, nir_imm_int(&b, 0), nir_imm_int(&b, t * 48),
                                  .align_mul = 32, .range_base = t * 48, .range = 32);
      nir_def *samp = nir_load_ubo(&b, 4, 32, nir_imm_int(&b, 0), nir_imm_int(&b, t * 48 + 32),
                                   .align_mul = 16, .range_base = t * 48 + 32, .range = 16);

      nir_tex_instr *tex = nir_tex_instr_create(b.shader, 4);
      tex->op = op;
      tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
      tex->dest_type = nir_type_float32;
      tex->coord_components = 2;
      tex->is_shadow = true;
      tex->is_sparse = is_sparse;
      tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, nir_imm_vec2(&b, 0.5f, 0.5f));
      tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_comparator, dref);
      tex->src[2] = nir_tex_src_for_ssa(nir_tex_src_texture_handle, img);
      tex->src[3] = nir_tex_src_for_ssa(nir_tex_src_sampler_handle, samp);
      nir_def_init(&tex->instr, &tex->def, total_comps, 32);
      nir_builder_instr_insert(&b, &tex->instr);

      accum = accum ? nir_fadd(&b, accum, &tex->def) : &tex->def;
   }

   nir_store_ssbo(&b, accum, nir_imm_int(&b, 0), nir_imm_int(&b, 0), .align_mul = 4,
                  .write_mask = (1u << total_comps) - 1u);

   CHECK(radv_nir_lower_null_shadow_tex(b.shader));
   nir_validate_shader(b.shader, "after guarded radv_nir_lower_null_shadow_tex");

   nir_function_impl *impl = nir_shader_get_entrypoint(b.shader);
   unsigned if_count = 0;
   unsigned tex_count = 0;
   unsigned outside_fallback_alu = 0;

   foreach_list_typed (nir_cf_node, node, node, &impl->body) {
      if (node->type == nir_cf_node_block) {
         nir_block *blk = nir_cf_node_as_block(node);
         nir_foreach_instr (instr, blk) {
            if (instr->type == nir_instr_type_tex)
               tex_count++;
            if (instr->type == nir_instr_type_alu && is_fallback_alu_op(nir_instr_as_alu(instr)->op))
               outside_fallback_alu++;
         }
      } else if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         if_count++;
         nir_block *then_blk = nir_if_first_then_block(nif);
         nir_block *else_blk = nir_if_first_else_block(nif);
         /* Empty else block (tex stays before the if; never duplicated). */
         CHECK(exec_list_is_empty(&else_blk->instr_list));
         /* All fallback compare ops live strictly inside the then block. */
         CHECK(block_contains_op(then_blk, nir_op_ubfe));
         CHECK(block_contains_op(then_blk, nir_op_flt));
         CHECK(block_contains_op(then_blk, nir_op_feq));
         CHECK(block_contains_op(then_blk, nir_op_b2f32));
         /* Merge block begins with a phi selecting fallback vs tex. */
         nir_block *after_blk = nir_cf_node_as_block(nir_cf_node_next(node));
         nir_instr *first_after = nir_block_first_instr(after_blk);
         CHECK(first_after && first_after->type == nir_instr_type_phi);
      }
   }

   CHECK(if_count == num_taps);
   CHECK(tex_count == num_taps);
   CHECK(outside_fallback_alu == 0);
   ralloc_free(b.shader);
}

int
main(void)
{
   test_null_shadow_eval(nir_texop_tex, false);
   test_null_shadow_eval(nir_texop_txl, false);
   test_null_shadow_eval(nir_texop_tg4, false);
   test_null_shadow_eval(nir_texop_tex, true);
   test_null_shadow_eval(nir_texop_tg4, true);
   test_dynamic_dref_preserves_nan();
   test_non_null_passthrough();
   test_non_shadow_untouched();
   test_fallback_guarded_by_if(nir_texop_tex, false, 1);
   test_fallback_guarded_by_if(nir_texop_tg4, false, 1);
   test_fallback_guarded_by_if(nir_texop_tex, true, 1);
   test_fallback_guarded_by_if(nir_texop_tex, false, 2);

   printf("radv_nir_null_shadow_tex_test: PASS (%u checks)\n", checks);
   return 0;
}
