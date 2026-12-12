/* SPDX-License-Identifier: MIT */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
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

static void
test_null_shadow_eval(nir_texop op, bool is_sparse)
{
   const float drefs[] = {-1.0f, -0.0f, +0.0f, 0.5f, 1.0f, NAN};
   const unsigned data_comps = (op == nir_texop_tg4) ? 4 : 1;

   for (unsigned func = 0; func < 8; func++) {
      for (unsigned d = 0; d < ARRAY_SIZE(drefs); d++) {
         nir_shader *shader = build_shadow_shader(op, is_sparse, true, true, func, drefs[d]);
         CHECK(radv_nir_lower_null_shadow_tex(shader));
         nir_validate_shader(shader, "after radv_nir_lower_null_shadow_tex");
         optimize(shader);

         nir_intrinsic_instr *store = find_store_ssbo(shader);
         CHECK(store != NULL);

         float exp = expected_compare(func, drefs[d]) ? 1.0f : 0.0f;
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

int
main(void)
{
   test_null_shadow_eval(nir_texop_tex, false);
   test_null_shadow_eval(nir_texop_txl, false);
   test_null_shadow_eval(nir_texop_tg4, false);
   test_null_shadow_eval(nir_texop_tex, true);
   test_null_shadow_eval(nir_texop_tg4, true);
   test_non_null_passthrough();
   test_non_shadow_untouched();

   printf("radv_nir_null_shadow_tex_test: PASS (%u checks)\n", checks);
   return 0;
}
