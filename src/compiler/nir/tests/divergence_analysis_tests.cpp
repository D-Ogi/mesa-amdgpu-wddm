/*
// Copyright (c) 2026 D-Ogi
 * SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
 */

#include "nir_test.h"

class nir_divergence_analysis_test : public nir_test {
protected:
   nir_divergence_analysis_test()
      : nir_test::nir_test("nir_divergence_analysis_test")
   {
      b->shader->info.workgroup_size[0] = 64;
      b->shader->info.workgroup_size[1] = 1;
      b->shader->info.workgroup_size[2] = 1;
   }

   static struct glsl_cmat_description accumulator_desc()
   {
      struct glsl_cmat_description desc = {};
      desc.rows = 16;
      desc.cols = 16;
      desc.element_type = GLSL_TYPE_FLOAT16;
      desc.scope = SCOPE_SUBGROUP;
      desc.use = GLSL_CMAT_USE_ACCUMULATOR;
      return desc;
   }
};

/* The length of a cooperative matrix depends only on its type. */
TEST_F(nir_divergence_analysis_test, cmat_length_is_uniform)
{
   nir_def *len = nir_cmat_length(b, .cmat_desc = accumulator_desc());

   nir_divergence_analysis(b->shader);

   EXPECT_FALSE(len->divergent);
}

/* Each invocation holds different elements of the matrix, so the row and
 * column of element i differ between invocations even when i is uniform.
 */
TEST_F(nir_divergence_analysis_test, cmat_get_coordinate_is_divergent)
{
   nir_def *coord = nir_cmat_get_coordinate(b, nir_imm_int(b, 0), .cmat_desc = accumulator_desc());

   nir_divergence_analysis(b->shader);

   EXPECT_TRUE(coord->divergent);
}
