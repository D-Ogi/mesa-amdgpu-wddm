/* Copyright (c) 2026 D-Ogi */
/* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 */
#include <stdio.h>
#include <stdlib.h>
#include "nir.h"
#include "nir_builder.h"
#include "radv_nir.h"
#include "amdgfxregs.h"

static const nir_shader_compiler_options options = {0};
static unsigned checks;

#define CHECK(condition) do { \
   checks++; \
   if (!(condition)) { fprintf(stderr, "FAIL line %u: %s\n", __LINE__, #condition); exit(1); } \
} while (0)

struct sample_case {
   const char *name;
   unsigned min_filter, mag_filter;
   float lod;
   int bias256;
   unsigned min256, max256, image_min256, base_level;
   unsigned expected_filter;
   bool expected_trunc;
};

static nir_tex_instr *
create_sample(nir_builder *b, const struct sample_case *c, bool varying, bool sparse)
{
   nir_tex_instr *tex = nir_tex_instr_create(b->shader, 4);
   tex->op = nir_texop_txl;
   tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
   tex->dest_type = nir_type_float32;
   tex->coord_components = 2;
   tex->is_sparse = sparse;
   const unsigned trunc = c->min_filter == 0 && c->mag_filter == 0;
   nir_def *sampler = nir_imm_ivec4(b, S_008F30_TRUNC_COORD(trunc) | S_008F30_CLAMP_X(2),
                                   S_008F34_MIN_LOD_GFX6(c->min256) | S_008F34_MAX_LOD_GFX6(c->max256),
                                   S_008F38_XY_MIN_FILTER(c->min_filter) |
                                   S_008F38_XY_MAG_FILTER(c->mag_filter) |
                                   S_008F38_LOD_BIAS(c->bias256) | S_008F38_MIP_FILTER(2),
                                   S_008F3C_BORDER_COLOR_TYPE(1));
   nir_def *imgwords[8];
   for (unsigned i = 0; i < 8; i++)
      imgwords[i] = nir_imm_int(b, i == 1 ? S_00A004_MIN_LOD(c->image_min256) | 1 :
                                    i == 3 ? S_00A00C_BASE_LEVEL(c->base_level) |
                                             S_00A00C_LAST_LEVEL_GFX10(c->base_level) : 0);
   nir_def *image = nir_vec(b, imgwords, 8);
   nir_def *lod = varying ? nir_u2f32(b, nir_load_local_invocation_index(b)) : nir_imm_float(b, c->lod);
   tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, nir_imm_vec2(b, 0.49993896484375f, 0.5f));
   tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_lod, lod);
   tex->src[2] = nir_tex_src_for_ssa(nir_tex_src_sampler_handle, sampler);
   tex->src[3] = nir_tex_src_for_ssa(nir_tex_src_texture_handle, image);
   nir_def_init(&tex->instr, &tex->def, sparse ? 5 : 4, 32);
   nir_builder_instr_insert(b, &tex->instr);
   nir_def *value = sparse ? nir_vec2(b, nir_channel(b, &tex->def, 0), nir_channel(b, &tex->def, 4)) :
                            nir_channel(b, &tex->def, 0);
   nir_store_ssbo(b, value, nir_imm_int(b, 0), nir_imm_int(b, 0),
                  .align_mul = 4, .write_mask = sparse ? 3 : 1);
   return tex;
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
   nir_validate_shader(shader, "point rounding test after optimization");
}

static unsigned
count_cf_ifs_in_list(struct exec_list *cf_list, bool recursive)
{
   unsigned count = 0;
   foreach_list_typed (nir_cf_node, node, node, cf_list) {
      if (node->type == nir_cf_node_if) {
         count++;
         if (recursive) {
            nir_if *nif = nir_cf_node_as_if(node);
            count += count_cf_ifs_in_list(&nif->then_list, true);
            count += count_cf_ifs_in_list(&nif->else_list, true);
         }
      } else if (node->type == nir_cf_node_loop && recursive) {
         nir_loop *loop = nir_cf_node_as_loop(node);
         count += count_cf_ifs_in_list(&loop->body, true);
      }
   }
   return count;
}

static unsigned
count_tex_in_list(struct exec_list *cf_list)
{
   unsigned count = 0;
   foreach_list_typed (nir_cf_node, node, node, cf_list) {
      if (node->type == nir_cf_node_block) {
         nir_foreach_instr (instr, nir_cf_node_as_block(node)) {
            if (instr->type == nir_instr_type_tex)
               count++;
         }
      }
   }
   return count;
}

static unsigned
count_alu_op(nir_shader *shader, nir_op op)
{
   unsigned count = 0;
   nir_foreach_function_impl (impl, shader) {
      nir_foreach_block (block, impl) {
         nir_foreach_instr (instr, block) {
            if (instr->type == nir_instr_type_alu && nir_instr_as_alu(instr)->op == op)
               count++;
         }
      }
   }
   return count;
}

static bool
is_mixed_filters(unsigned min_filter, unsigned mag_filter)
{
   return (min_filter == V_008F38_SQ_TEX_XY_FILTER_POINT && mag_filter == V_008F38_SQ_TEX_XY_FILTER_BILINEAR) ||
          (min_filter == V_008F38_SQ_TEX_XY_FILTER_BILINEAR && mag_filter == V_008F38_SQ_TEX_XY_FILTER_POINT);
}

static void
test_constant(const struct sample_case *c, bool sparse)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &options, "%s", c->name);
   create_sample(&b, c, false, sparse);
   const bool expect_lowered = is_mixed_filters(c->min_filter, c->mag_filter);
   CHECK(radv_nir_lower_point_rounding(b.shader, GFX10) == expect_lowered);
   nir_validate_shader(b.shader, "point rounding test before optimization");
   CHECK(count_tex_in_list(&nir_shader_get_entrypoint(b.shader)->body) == 1);
   /* Constant samplers (both uniform and mixed) must emit zero CFG diamonds. */
   CHECK(count_cf_ifs_in_list(&nir_shader_get_entrypoint(b.shader)->body, true) == 0);
   optimize(b.shader);
   unsigned count = 0;
   nir_foreach_function_impl(impl, b.shader) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_tex)
               continue;
            nir_tex_instr *tex = nir_instr_as_tex(instr);
            count++;
            nir_src sampler = nir_src_for_ssa(nir_get_tex_src(tex, nir_tex_src_sampler_handle));
            CHECK(nir_src_is_const(sampler));
            if (G_008F38_XY_MIN_FILTER(nir_src_comp_as_uint(sampler, 2)) != c->expected_filter)
               nir_print_shader(b.shader, stderr);
            CHECK(G_008F38_XY_MIN_FILTER(nir_src_comp_as_uint(sampler, 2)) == c->expected_filter);
            CHECK(G_008F38_XY_MAG_FILTER(nir_src_comp_as_uint(sampler, 2)) == c->expected_filter);
            CHECK(G_008F30_TRUNC_COORD(nir_src_comp_as_uint(sampler, 0)) == c->expected_trunc);
            CHECK(G_008F30_CLAMP_X(nir_src_comp_as_uint(sampler, 0)) == 2);
            CHECK(G_008F38_MIP_FILTER(nir_src_comp_as_uint(sampler, 2)) == 2);
            CHECK(nir_src_comp_as_uint(sampler, 3) == S_008F3C_BORDER_COLOR_TYPE(1));
            CHECK(tex->is_sparse == sparse);
            nir_src coord = nir_src_for_ssa(nir_get_tex_src(tex, nir_tex_src_coord));
            CHECK(nir_src_comp_as_float(coord, 0) == 0.49993896484375f);
            CHECK(nir_src_comp_as_float(coord, 1) == 0.5f);
            nir_src lod = nir_src_for_ssa(nir_get_tex_src(tex, nir_tex_src_lod));
            CHECK(nir_src_as_float(lod) == c->lod);
         }
      }
   }
   CHECK(count == 1);
   ralloc_free(b.shader);
}

static void
test_varying(void)
{
   const struct sample_case c = {"varying LOD", 0, 1, 0, 0, 0, 4095, 0, 0, 0, true};
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &options, "varying LOD");
   nir_tex_instr *original = create_sample(&b, &c, true, true);
   nir_def *original_lod = nir_get_tex_src(original, nir_tex_src_lod);
   CHECK(!radv_nir_lower_point_rounding(b.shader, GFX11));
   CHECK(radv_nir_lower_point_rounding(b.shader, GFX10));
   optimize(b.shader);
   nir_divergence_analysis(b.shader);
   unsigned count = 0, point = 0, linear = 0;
   nir_foreach_function_impl(impl, b.shader) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_tex)
               continue;
            nir_tex_instr *tex = nir_instr_as_tex(instr);
            count++;
            nir_src sampler = nir_src_for_ssa(nir_get_tex_src(tex, nir_tex_src_sampler_handle));
            CHECK(nir_src_is_const(sampler));
            CHECK(!sampler.ssa->divergent);
            CHECK(nir_get_tex_src(tex, nir_tex_src_lod) == original_lod);
            CHECK(original_lod->divergent);
            CHECK(tex->is_sparse && tex->def.num_components == 5);
            unsigned filter = G_008F38_XY_MIN_FILTER(nir_src_comp_as_uint(sampler, 2));
            point += filter == 0;
            linear += filter == 1;
            CHECK(G_008F30_TRUNC_COORD(nir_src_comp_as_uint(sampler, 0)) == (filter == 0));
         }
      }
   }
   CHECK(count == 2 && point == 1 && linear == 1);
   ralloc_free(b.shader);
}

static void
test_implicit(bool biased, bool wqm, float raw_lod, float shader_bias, unsigned expected_filter, bool compute)
{
   /* Sampler bias is already included in QueryLod.y. A nonzero descriptor bias
    * makes the negative-raw-LOD control detect accidentally applying it twice.
    */
   const struct sample_case c = {"implicit LOD", 0, 1, 0, 512, 0, 4095, 0, 0, 0, true};
   nir_builder b = nir_builder_init_simple_shader(compute ? MESA_SHADER_COMPUTE : MESA_SHADER_FRAGMENT,
                                                  &options, "implicit LOD");
   if (compute) {
      b.shader->info.derivative_group = DERIVATIVE_GROUP_LINEAR;
      b.shader->info.workgroup_size[0] = 4;
   }
   nir_tex_instr *original = create_sample(&b, &c, false, false);
   original->op = biased ? nir_texop_txb : nir_texop_tex;
   nir_tex_instr_remove_src(original, nir_tex_instr_src_index(original, nir_tex_src_lod));
   b.cursor = nir_before_instr(&original->instr);
   if (biased)
      nir_tex_instr_add_src(original, nir_tex_src_bias, nir_imm_float(&b, shader_bias));
   nir_def *coord = nir_get_tex_src(original, nir_tex_src_coord);
   if (wqm) {
      coord = nir_strict_wqm_coord_amd(&b, coord, biased ? 4 : 0);
      nir_tex_instr_remove_src(original, nir_tex_instr_src_index(original, nir_tex_src_coord));
      original->coord_components = 0;
      nir_tex_instr_add_src(original, nir_tex_src_backend1, coord);
   }
   CHECK(radv_nir_lower_point_rounding(b.shader, GFX10));
   nir_validate_shader(b.shader, "implicit point rounding");
   unsigned queries = 0, samples = 0;
   nir_foreach_function_impl(impl, b.shader) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr_safe(instr, block) {
            if (instr->type != nir_instr_type_tex)
               continue;
            nir_tex_instr *tex = nir_instr_as_tex(instr);
            if (tex->op == nir_texop_lod) {
               queries++;
               nir_def *query_coord = nir_get_tex_src(tex, wqm ? nir_tex_src_backend1 : nir_tex_src_coord);
               if (wqm) {
                  nir_intrinsic_instr *query_wqm = nir_instr_as_intrinsic(nir_def_instr(query_coord));
                  nir_intrinsic_instr *sample_wqm = nir_instr_as_intrinsic(nir_def_instr(coord));
                  CHECK(nir_intrinsic_base(query_wqm) == 0);
                  CHECK(query_wqm->src[0].ssa == sample_wqm->src[0].ssa);
               } else {
                  CHECK(query_coord == coord);
               }
               CHECK(!nir_get_tex_src(tex, nir_tex_src_bias));
               CHECK(!tex->is_shadow && !tex->is_sparse);
               b.cursor = nir_before_instr(instr);
               nir_def_replace(&tex->def, nir_imm_vec2(&b, 0.0f, raw_lod));
            } else {
               samples++;
               CHECK(nir_get_tex_src(tex, wqm ? nir_tex_src_backend1 : nir_tex_src_coord) == coord);
               CHECK(tex->op == (biased ? nir_texop_txb : nir_texop_tex));
               if (biased) {
                  nir_src bias = nir_src_for_ssa(nir_get_tex_src(tex, nir_tex_src_bias));
                  CHECK(nir_src_as_float(bias) == shader_bias);
               }
            }
         }
      }
   }
   /* Constant mixed sampler emits only the point and linear samples (no dead else branch). */
   CHECK(queries == 1 && samples == 2);
   optimize(b.shader);
   samples = 0;
   nir_foreach_function_impl(impl, b.shader) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_tex)
               continue;
            samples++;
            nir_tex_instr *tex = nir_instr_as_tex(instr);
            nir_src sampler = nir_src_for_ssa(nir_get_tex_src(tex, nir_tex_src_sampler_handle));
            CHECK(nir_src_is_const(sampler));
            CHECK(G_008F38_XY_MIN_FILTER(nir_src_comp_as_uint(sampler, 2)) == expected_filter);
            CHECK(G_008F30_TRUNC_COORD(nir_src_comp_as_uint(sampler, 0)) == (expected_filter == 0));
         }
      }
   }
   CHECK(samples == 1);
   ralloc_free(b.shader);
}

static void
test_wqm_prefix(unsigned operands)
{
   const struct sample_case c = {"WQM prefix", 0, 1, 0, 0, 0, 4095, 0, 0, 0, true};
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, &options, "WQM prefix");
   nir_def *quad_coord = nir_load_frag_coord_xy(&b);
   const unsigned prefix = util_bitcount(operands) * 4;
   nir_def *sample_coord = nir_strict_wqm_coord_amd(&b, quad_coord, prefix);
   nir_instr *producer = nir_def_instr(sample_coord);
   /* Model a sample nested inside descriptor/control-flow lowering. The query
    * allocation must remain at the original dominating quad-valued producer.
    * This test retains the real query; it does not substitute a constant LOD.
    */
   nir_push_if(&b, nir_flt_imm(&b, nir_channel(&b, quad_coord, 0), 8.0f));
   nir_tex_instr *original = create_sample(&b, &c, false, false);
   original->op = operands & 1 ? nir_texop_txb : nir_texop_tex;
   nir_tex_instr_remove_src(original, nir_tex_instr_src_index(original, nir_tex_src_lod));
   nir_tex_instr_remove_src(original, nir_tex_instr_src_index(original, nir_tex_src_coord));
   original->coord_components = 0;
   nir_tex_instr_add_src(original, nir_tex_src_backend1, sample_coord);
   b.cursor = nir_before_instr(&original->instr);
   nir_def *bias = nir_imm_float(&b, 0.75f);
   nir_def *compare = nir_imm_float(&b, 0.375f);
   nir_def *offset = nir_imm_ivec2(&b, 1, -1);
   if (operands & 1)
      nir_tex_instr_add_src(original, nir_tex_src_bias, bias);
   if (operands & 2) {
      original->is_shadow = true;
      nir_tex_instr_add_src(original, nir_tex_src_comparator, compare);
   }
   if (operands & 4)
      nir_tex_instr_add_src(original, nir_tex_src_backend2, offset);
   nir_pop_if(&b, NULL);
   CHECK(radv_nir_lower_point_rounding(b.shader, GFX10));
   nir_validate_shader(b.shader, "WQM prefixes 0/4/8/12 retained query");
   nir_metadata_require(nir_shader_get_entrypoint(b.shader), nir_metadata_dominance);
   unsigned queries = 0, samples = 0;
   nir_foreach_function_impl(impl, b.shader) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_tex)
               continue;
            nir_tex_instr *tex = nir_instr_as_tex(instr);
            nir_def *coord = nir_get_tex_src(tex, nir_tex_src_backend1);
            nir_intrinsic_instr *wqm = nir_instr_as_intrinsic(nir_def_instr(coord));
            CHECK(wqm->src[0].ssa == quad_coord);
            if (tex->op == nir_texop_lod) {
               queries++;
               CHECK(nir_intrinsic_base(wqm) == 0);
               CHECK(wqm->instr.block == producer->block);
               CHECK(nir_block_dominates(wqm->instr.block, tex->instr.block));
               CHECK(wqm->instr.block != tex->instr.block);
               CHECK(!nir_get_tex_src(tex, nir_tex_src_bias));
               CHECK(!nir_get_tex_src(tex, nir_tex_src_comparator));
               CHECK(!nir_get_tex_src(tex, nir_tex_src_backend2));
               CHECK(!tex->is_shadow);
               CHECK((coord == sample_coord) == (prefix == 0));
            } else {
               samples++;
               CHECK(coord == sample_coord);
               CHECK(nir_intrinsic_base(wqm) == prefix);
               CHECK(nir_get_tex_src(tex, nir_tex_src_bias) == (operands & 1 ? bias : NULL));
               CHECK(nir_get_tex_src(tex, nir_tex_src_comparator) == (operands & 2 ? compare : NULL));
               CHECK(nir_get_tex_src(tex, nir_tex_src_backend2) == (operands & 4 ? offset : NULL));
               CHECK(tex->is_shadow == !!(operands & 2));
            }
         }
      }
   }
   /* Constant mixed sampler emits only the point and linear samples (no dead else branch). */
   CHECK(queries == 1 && samples == 2);
   ralloc_free(b.shader);
}

static void
test_gradient(float dx0, float dx1, float dy0, float dy1, int bias256,
              unsigned expected_filter, bool mixed, bool half)
{
   const struct sample_case c = {"gradient LOD", mixed ? 0 : 1, 1, 0,
                                 bias256, 0, 4095, 0, 0, 0, true};
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &options, "gradient LOD");
   nir_tex_instr *original = create_sample(&b, &c, false, true);
   original->op = nir_texop_txd;
   nir_tex_instr_remove_src(original, nir_tex_instr_src_index(original, nir_tex_src_lod));
   b.cursor = nir_before_instr(&original->instr);
   nir_def *dx = nir_imm_vec2(&b, dx0, dx1);
   nir_def *dy = nir_imm_vec2(&b, dy0, dy1);
   if (half) {
      dx = nir_f2f16(&b, dx);
      dy = nir_f2f16(&b, dy);
      nir_def *coord = nir_f2f16(&b, nir_get_tex_src(original, nir_tex_src_coord));
      nir_src_rewrite(&original->src[nir_tex_instr_src_index(original, nir_tex_src_coord)].src, coord);
   }
   nir_tex_instr_add_src(original, nir_tex_src_ddx, dx);
   nir_tex_instr_add_src(original, nir_tex_src_ddy, dy);
   nir_def *words[8];
   for (unsigned i = 0; i < 8; i++)
      words[i] = nir_imm_int(&b, i == 1 ? S_00A004_WIDTH_LO(3) | 1 :
                                i == 2 ? S_00A008_HEIGHT_GFX10(7) : 0);
   nir_src_rewrite(&original->src[nir_tex_instr_src_index(original, nir_tex_src_texture_handle)].src,
                   nir_vec(&b, words, 8));
   CHECK(radv_nir_lower_point_rounding(b.shader, GFX10) == mixed);
   nir_validate_shader(b.shader, "gradient point rounding");
   CHECK(count_tex_in_list(&nir_shader_get_entrypoint(b.shader)->body) == 1);
   nir_foreach_function_impl(impl, b.shader) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_tex) {
               nir_tex_instr *tex = nir_instr_as_tex(instr);
               CHECK(tex->op == nir_texop_txd);
               CHECK(nir_get_tex_src(tex, nir_tex_src_ddx) == dx);
               CHECK(nir_get_tex_src(tex, nir_tex_src_ddy) == dy);
               CHECK(nir_get_tex_src(tex, nir_tex_src_coord)->bit_size == (half ? 16 : 32));
            }
         }
      }
   }
   optimize(b.shader);
   unsigned samples = 0;
   nir_foreach_function_impl(impl, b.shader) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_tex)
               continue;
            samples++;
            nir_tex_instr *tex = nir_instr_as_tex(instr);
            nir_src sampler = nir_src_for_ssa(nir_get_tex_src(tex, nir_tex_src_sampler_handle));
            CHECK(nir_src_is_const(sampler));
            CHECK(G_008F38_XY_MIN_FILTER(nir_src_comp_as_uint(sampler, 2)) == expected_filter);
            CHECK(G_008F30_TRUNC_COORD(nir_src_comp_as_uint(sampler, 0)) == (expected_filter == 0));
            CHECK(tex->is_sparse && tex->def.num_components == 5);
            /* NIR's standard constant folding may turn all-zero gradients
             * into an explicit zero LOD, independently of this pass.
             */
            if (dx0 == 0 && dx1 == 0 && dy0 == 0 && dy1 == 0) {
               CHECK(tex->op == nir_texop_txl);
            } else {
               CHECK(tex->op == nir_texop_txd);
               if (!half) {
                  CHECK(nir_get_tex_src(tex, nir_tex_src_ddx) == dx);
                  CHECK(nir_get_tex_src(tex, nir_tex_src_ddy) == dy);
               } else {
                  CHECK(nir_get_tex_src(tex, nir_tex_src_ddx)->bit_size == 16);
                  CHECK(nir_get_tex_src(tex, nir_tex_src_ddy)->bit_size == 16);
               }
            }
            CHECK(G_008F38_LOD_BIAS(nir_src_comp_as_uint(sampler, 2)) == (unsigned)bias256);
         }
      }
   }
   CHECK(samples == 1);
   ralloc_free(b.shader);
}

static void
check_explicit_samples(nir_shader *shader, nir_def *coord, bool sparse, unsigned expected)
{
   nir_validate_shader(shader, "explicit filter decision");
   nir_function_impl *impl = nir_shader_get_entrypoint(shader);
   nir_metadata_require(impl, nir_metadata_divergence);
   unsigned samples = 0;
   nir_foreach_block (block, impl) {
      nir_foreach_instr (instr, block) {
         if (instr->type != nir_instr_type_tex)
            continue;
         nir_tex_instr *tex = nir_instr_as_tex(instr);
         const int idx = nir_tex_instr_src_index(tex, nir_tex_src_sampler_handle);
         CHECK(idx >= 0 && !nir_src_is_divergent(&tex->src[idx].src));
         CHECK(nir_get_tex_src(tex, nir_tex_src_coord) == coord);
         CHECK(tex->is_sparse == sparse);
         if (sparse)
            CHECK(tex->def.num_components == 5);
         samples++;
      }
   }
   CHECK(samples == expected);
}

static void
test_filter_sources(bool gradients, nir_tex_src_type varying)
{
   const struct sample_case c = {"filter sources", 1, 0, 0, 0, 0, 4095, 0, 0, 0, true};
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &options, "filter sources");
   nir_tex_instr *tex = create_sample(&b, &c, false, true);
   b.cursor = nir_before_instr(&tex->instr);
   nir_def *lane = nir_u2f32(&b, nir_load_local_invocation_index(&b));
   nir_def *uniform = nir_read_first_invocation(&b, lane);
   nir_def *coord = nir_vec2(&b, lane, lane);
   nir_src_rewrite(&tex->src[nir_tex_instr_src_index(tex, nir_tex_src_coord)].src, coord);
   tex->sampler_non_uniform = varying == nir_tex_src_sampler_handle;
   tex->texture_non_uniform = varying == nir_tex_src_texture_handle;
   if (gradients) {
      tex->op = nir_texop_txd;
      nir_tex_instr_remove_src(tex, nir_tex_instr_src_index(tex, nir_tex_src_lod));
      nir_def *grad = nir_vec2(&b, uniform, uniform);
      nir_tex_instr_add_src(tex, nir_tex_src_ddx, varying == nir_tex_src_ddx ? coord : grad);
      nir_tex_instr_add_src(tex, nir_tex_src_ddy, varying == nir_tex_src_ddy ? coord : grad);
      nir_tex_instr_add_src(tex, nir_tex_src_min_lod, varying == nir_tex_src_min_lod ? lane : uniform);
   } else {
      nir_src_rewrite(&tex->src[nir_tex_instr_src_index(tex, nir_tex_src_lod)].src,
                      varying == nir_tex_src_lod ? lane : uniform);
   }

   CHECK(radv_nir_lower_point_rounding(b.shader, GFX10_3));
   /* Choose a sampler only when the coordinates alone vary. */
   check_explicit_samples(b.shader, coord, true, varying == nir_tex_src_coord ? 1 : 2);
   ralloc_free(b.shader);
}

static nir_tex_instr *
emit_dynamic_txl(nir_builder *b, nir_def *coord, nir_def *lod, nir_def *sampler, nir_def *image)
{
   nir_tex_instr *tex = nir_tex_instr_create(b->shader, 4);
   tex->op = nir_texop_txl;
   tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
   tex->dest_type = nir_type_float32;
   tex->coord_components = 2;
   tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, coord);
   tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_lod, lod);
   tex->src[2] = nir_tex_src_for_ssa(nir_tex_src_sampler_handle, sampler);
   tex->src[3] = nir_tex_src_for_ssa(nir_tex_src_texture_handle, image);
   nir_def_init(&tex->instr, &tex->def, 4, 32);
   nir_builder_instr_insert(b, &tex->instr);
   return tex;
}

static void
test_dependent_lod(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &options, "dependent LOD");
   nir_def *sampler = nir_load_ubo(&b, 4, 32, nir_imm_int(&b, 0), nir_imm_int(&b, 0),
                                  .align_mul = 16, .range = 16);
   nir_def *image = nir_load_ubo(&b, 8, 32, nir_imm_int(&b, 0), nir_imm_int(&b, 32),
                                .align_mul = 32, .range_base = 32, .range = 32);
   nir_def *index = nir_load_local_invocation_index(&b);
   nir_def *lane = nir_u2f32(&b, index);
   nir_def *coord = nir_vec2(&b, lane, lane);
   nir_def *zero = nir_imm_float(&b, 0.0f);
   /* Even with both non_uniform flags clear, a varying image MinLOD must
    * not make the sampler handle divergent.
    */
   nir_def *different_views = nir_vector_insert_imm(&b, image, nir_imul_imm(&b, index, S_00A004_MIN_LOD(1)), 1);
   /* A varying shadow result feeds the next LOD directly. The first batch
    * will replace it with a new phi before the second batch is lowered.
    */
   nir_tex_instr *shadow = emit_dynamic_txl(&b, coord, zero, sampler, image);
   shadow->is_shadow = true;
   shadow->is_new_style_shadow = true;
   shadow->def.num_components = 1;
   nir_tex_instr_add_src(shadow, nir_tex_src_comparator, zero);
   nir_tex_instr *varying = emit_dynamic_txl(&b, coord, &shadow->def, sampler, image);
   nir_tex_instr *fixed = emit_dynamic_txl(&b, coord, zero, sampler, image);
   nir_tex_instr *views = emit_dynamic_txl(&b, coord, zero, sampler, different_views);
   nir_def *sum = nir_fadd(&b, nir_fadd(&b, &varying->def, &fixed->def), &views->def);
   nir_store_ssbo(&b, sum, nir_imm_int(&b, 0), nir_imm_int(&b, 0), .align_mul = 4, .write_mask = 0xf);

   CHECK(radv_nir_lower_point_rounding(b.shader, GFX10));
   /* One ordinary sample per lookup, then 1 + 2 + 1 + 2 in the mixed branches. */
   check_explicit_samples(b.shader, coord, false, 10);
   ralloc_free(b.shader);
}

static void
test_dynamic_batching_and_hoisting(void)
{
   /* 1. Four independent dynamic samples sharing one sampler + intervening descriptor loads/ALU,
    *    followed by one dependent sample -> 2 top-level ifs (batch of 4 + batch of 1) and 1
    *    hoisted sampler predicate across the entire shader. */
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, &options, "dyn_batch");
   nir_def *sampler = nir_load_ubo(&b, 4, 32, nir_imm_int(&b, 0), nir_imm_int(&b, 0),
                                   .align_mul = 16, .range_base = 0, .range = 16);
   nir_def *base_uv = nir_load_ubo(&b, 2, 32, nir_imm_int(&b, 0), nir_imm_int(&b, 16),
                                   .align_mul = 8, .range_base = 16, .range = 8);
   nir_def *sum = nir_imm_vec4(&b, 0.0f, 0.0f, 0.0f, 0.0f);
   nir_def *t0_def = NULL;
   for (unsigned i = 0; i < 4; i++) {
      nir_def *img = nir_load_ubo(&b, 8, 32, nir_imm_int(&b, 0), nir_imm_int(&b, 32 + i * 32),
                                  .align_mul = 32, .range_base = 32 + i * 32, .range = 32);
      nir_def *uv = nir_fadd_imm(&b, base_uv, (float)i * 0.25f);
      nir_tex_instr *t = emit_dynamic_txl(&b, uv, nir_imm_float(&b, 0.0f), sampler, img);
      if (i == 0)
         t0_def = &t->def;
      sum = nir_fadd(&b, sum, &t->def);
   }
   /* Dependent fetch consumes t0_def -> starts a second batch. */
   nir_def *dep_img = nir_load_ubo(&b, 8, 32, nir_imm_int(&b, 0), nir_imm_int(&b, 160),
                                   .align_mul = 32, .range_base = 160, .range = 32);
   nir_def *dep_uv = nir_trim_vector(&b, t0_def, 2);
   nir_tex_instr *t_dep = emit_dynamic_txl(&b, dep_uv, nir_imm_float(&b, 0.0f), sampler, dep_img);
   sum = nir_fadd(&b, sum, &t_dep->def);
   nir_store_ssbo(&b, sum, nir_imm_int(&b, 0), nir_imm_int(&b, 0), .align_mul = 4, .write_mask = 0xf);

   CHECK(radv_nir_lower_point_rounding(b.shader, GFX10));
   nir_validate_shader(b.shader, "dynamic batching");

   nir_function_impl *impl = nir_shader_get_entrypoint(b.shader);
   CHECK(count_cf_ifs_in_list(&impl->body, false) == 2);

   /* First top-level if must have all 4 fast-path tex ops back-to-back in then_list. */
   nir_if *first_if = NULL;
   foreach_list_typed (nir_cf_node, node, node, &impl->body) {
      if (node->type == nir_cf_node_if) {
         first_if = nir_cf_node_as_if(node);
         break;
      }
   }
   CHECK(first_if != NULL);
   CHECK(count_tex_in_list(&first_if->then_list) == 4);
   CHECK(count_tex_in_list(&first_if->else_list) == 4);
   CHECK(count_cf_ifs_in_list(&first_if->then_list, true) == 0);
   /* Single shared sampler -> no inner per-sampler ifs in the slow else_list either. */
   CHECK(count_cf_ifs_in_list(&first_if->else_list, true) == 0);
   /* Deduplicated predicate: only one ubfe/filter test for the sampler in the hot path
    * (the cold path still extracts filter/lod fields inside else_list). */
   nir_block *entry_block = nir_start_block(impl);
   unsigned entry_ubfe = 0;
   nir_foreach_instr (instr, entry_block) {
      if (instr->type == nir_instr_type_alu && nir_instr_as_alu(instr)->op == nir_op_ubfe)
         entry_ubfe++;
   }
   CHECK(entry_ubfe == 1);
   ralloc_free(b.shader);

   /* 2. Loop-invariant dynamic sampler: is_mixed predicate is hoisted outside the loop. */
   nir_builder lb = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &options, "loop_hoist");
   nir_def *loop_samp = nir_load_ubo(&lb, 4, 32, nir_imm_int(&lb, 0), nir_imm_int(&lb, 0),
                                     .align_mul = 16, .range_base = 0, .range = 16);
   nir_def *loop_img = nir_load_ubo(&lb, 8, 32, nir_imm_int(&lb, 0), nir_imm_int(&lb, 16),
                                    .align_mul = 32, .range_base = 16, .range = 32);
   nir_loop *loop = nir_push_loop(&lb);
   nir_tex_instr *lt = emit_dynamic_txl(&lb, nir_imm_vec2(&lb, 0.5f, 0.5f), nir_imm_float(&lb, 0.0f),
                                        loop_samp, loop_img);
   nir_store_ssbo(&lb, &lt->def, nir_imm_int(&lb, 0), nir_imm_int(&lb, 0), .align_mul = 4, .write_mask = 0xf);
   nir_jump(&lb, nir_jump_break);
   nir_pop_loop(&lb, loop);

   CHECK(radv_nir_lower_point_rounding(lb.shader, GFX10));
   nir_validate_shader(lb.shader, "loop hoist");

   nir_block *preheader = nir_start_block(nir_shader_get_entrypoint(lb.shader));
   unsigned preheader_ubfe = 0;
   nir_foreach_instr (instr, preheader) {
      if (instr->type == nir_instr_type_alu && nir_instr_as_alu(instr)->op == nir_op_ubfe)
         preheader_ubfe++;
   }
   CHECK(preheader_ubfe == 1);
   ralloc_free(lb.shader);

   /* 3. Two distinct dynamic samplers in one batch: one uniform linear, one mixed (min=point, mag=linear).
    *    Verify exact per-sampler selection when substituted with concrete descriptors! */
   nir_builder mb = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &options, "multi_samp_batch");
   nir_def *s_lin = nir_load_ubo(&mb, 4, 32, nir_imm_int(&mb, 0), nir_imm_int(&mb, 0),
                                 .align_mul = 16, .range_base = 0, .range = 16);
   nir_def *s_mix = nir_load_ubo(&mb, 4, 32, nir_imm_int(&mb, 0), nir_imm_int(&mb, 16),
                                 .align_mul = 16, .range_base = 16, .range = 16);
   nir_def *img_words[8];
   for (unsigned i = 0; i < 8; i++)
      img_words[i] = nir_imm_int(&mb, i == 1 ? 1 : 0);
   nir_def *c_img = nir_vec(&mb, img_words, 8);
   nir_tex_instr *t_a = emit_dynamic_txl(&mb, nir_imm_vec2(&mb, 0.25f, 0.25f), nir_imm_float(&mb, 1.0f), s_lin, c_img);
   nir_tex_instr *t_b = emit_dynamic_txl(&mb, nir_imm_vec2(&mb, 0.75f, 0.75f), nir_imm_float(&mb, 1.0f), s_mix, c_img);
   nir_store_ssbo(&mb, nir_fadd(&mb, &t_a->def, &t_b->def), nir_imm_int(&mb, 0), nir_imm_int(&mb, 0),
                  .align_mul = 4, .write_mask = 0xf);

   CHECK(radv_nir_lower_point_rounding(mb.shader, GFX10));
   nir_validate_shader(mb.shader, "multi sampler batch");
   CHECK(count_cf_ifs_in_list(&nir_shader_get_entrypoint(mb.shader)->body, false) == 1);

   /* Substitute s_lin = (LINEAR, LINEAR) and s_mix = (POINT, LINEAR) with LOD=1.0 (minifying -> POINT). */
   nir_builder sb = nir_builder_create(nir_shader_get_entrypoint(mb.shader));
   nir_foreach_block (block, nir_shader_get_entrypoint(mb.shader)) {
      nir_foreach_instr_safe (instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_load_ubo)
            continue;
         sb.cursor = nir_before_instr(instr);
         unsigned off = nir_src_as_uint(intr->src[1]);
         nir_def *imm =
            off == 0
               ? nir_imm_ivec4(&sb, S_008F30_TRUNC_COORD(0), S_008F34_MAX_LOD_GFX6(4095),
                               S_008F38_XY_MIN_FILTER(1) | S_008F38_XY_MAG_FILTER(1), 0)
               : nir_imm_ivec4(&sb, S_008F30_TRUNC_COORD(0), S_008F34_MAX_LOD_GFX6(4095),
                               S_008F38_XY_MIN_FILTER(0) | S_008F38_XY_MAG_FILTER(1), 0);
         nir_def_replace(&intr->def, imm);
      }
   }
   optimize(mb.shader);

   unsigned linear_count = 0, point_count = 0;
   nir_foreach_block (block, nir_shader_get_entrypoint(mb.shader)) {
      nir_foreach_instr (instr, block) {
         if (instr->type != nir_instr_type_tex)
            continue;
         nir_tex_instr *tex = nir_instr_as_tex(instr);
         nir_src s = nir_src_for_ssa(nir_get_tex_src(tex, nir_tex_src_sampler_handle));
         CHECK(nir_src_is_const(s));
         unsigned min_f = G_008F38_XY_MIN_FILTER(nir_src_comp_as_uint(s, 2));
         unsigned mag_f = G_008F38_XY_MAG_FILTER(nir_src_comp_as_uint(s, 2));
         unsigned trunc = G_008F30_TRUNC_COORD(nir_src_comp_as_uint(s, 0));
         CHECK(min_f == mag_f);
         if (min_f == 1) {
            CHECK(trunc == 0);
            linear_count++;
         } else {
            CHECK(min_f == 0 && trunc == 1);
            point_count++;
         }
      }
   }
   CHECK(linear_count == 1 && point_count == 1);
   ralloc_free(mb.shader);
}

int main(void)
{
   glsl_type_singleton_init_or_ref();
   const struct sample_case cases[] = {
      {"min point", 0, 1, 1, 0, 0, 4095, 0, 0, 0, true},
      {"mag linear", 0, 1, -1, 0, 0, 4095, 0, 0, 1, false},
      {"mag point", 1, 0, -1, 0, 0, 4095, 0, 0, 0, true},
      {"min linear", 1, 0, 1, 0, 0, 4095, 0, 0, 1, false},
      {"zero mag", 0, 1, 0, 0, 0, 4095, 0, 0, 1, false},
      {"positive bias", 0, 1, -1, 512, 0, 4095, 0, 0, 0, true},
      {"negative bias", 0, 1, 1, -512, 0, 4095, 0, 0, 1, false},
      {"sampler min", 0, 1, -1, 0, 256, 4095, 0, 0, 0, true},
      {"sampler max", 0, 1, 1, 0, 0, 0, 0, 0, 1, false},
      {"min overrides max", 0, 1, 1, 0, 256, 0, 0, 0, 0, true},
      {"image min relative", 0, 1, -1, 0, 0, 4095, 768, 2, 0, true},
      {"image min below base", 0, 1, -1, 0, 0, 4095, 256, 2, 1, false},
      {"point unchanged", 0, 0, 1, 0, 0, 4095, 0, 0, 0, true},
      {"linear unchanged", 1, 1, 1, 0, 0, 4095, 0, 0, 1, false},
      {"aniso unchanged", 3, 3, 1, 0, 0, 4095, 0, 0, 3, false},
   };
   for (unsigned i = 0; i < ARRAY_SIZE(cases); i++) {
      test_constant(&cases[i], false);
      test_constant(&cases[i], true);
   }
   test_varying();
   test_filter_sources(false, nir_tex_src_coord);
   test_filter_sources(false, nir_tex_src_lod);
   test_filter_sources(false, nir_tex_src_sampler_handle);
   test_filter_sources(false, nir_tex_src_texture_handle);
   test_filter_sources(true, nir_tex_src_coord);
   test_filter_sources(true, nir_tex_src_ddx);
   test_filter_sources(true, nir_tex_src_ddy);
   test_filter_sources(true, nir_tex_src_min_lod);
   test_dependent_lod();
   for (unsigned operands = 0; operands < 8; operands++)
      test_wqm_prefix(operands);
   for (unsigned wqm = 0; wqm < 2; wqm++) {
      test_implicit(false, wqm, 0.25f, 0.0f, 0, false);
      test_implicit(false, wqm, -1.0f, 0.0f, 1, false);
      test_implicit(true, wqm, -1.0f, 2.0f, 0, false);
      test_implicit(true, wqm, 1.0f, -2.0f, 1, false);
   }
   test_implicit(false, false, 0.25f, 0.0f, 0, true);
   test_implicit(true, false, -1.0f, 2.0f, 0, true);
   test_gradient(0.5f, 0, 0, 0.125f, 0, 0, true, false);
   test_gradient(0.125f, 0, 0, 0.0625f, 0, 1, true, false);
   test_gradient(0, 0, 0, 0, 0, 1, true, false);
   test_gradient(0.25f, 0, 0.25f, 0, 0, 1, true, false);
   test_gradient(0.125f, 0, 0, 0.0625f, 512, 0, true, false);
   test_gradient(0.5f, 0, 0, 0.125f, 512, 1, false, false);
   test_gradient(0.5f, 0, 0, 0.125f, 0, 0, true, true);
   test_dynamic_batching_and_hoisting();
   glsl_type_singleton_decref();
   printf("PASS point-rounding NIR: %u checks, %u constant cases, varying sparse LOD, implicit/bias WQM/compute, gradients32/16\n", checks,
          (unsigned)ARRAY_SIZE(cases) * 2);
   return 0;
}
