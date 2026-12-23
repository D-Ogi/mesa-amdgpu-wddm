/* Copyright (c) 2026 D-Ogi */
/* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
 *
 * Host unit test for NGG culling clip/cull settings, pipeline-statistics
 * query gating (BD-459) and hosted bound queue limits (BD-458).
 *
 *   radv_nggc_clip_cull_test [--negative-control]
 */

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "radv_physical_device.h"
#include "radv_shader.h"

static unsigned checks;
static unsigned failures;
static bool negative_control;

static void
check_bool(const char *name, bool got, bool expected)
{
   const bool pass = (got == expected) != negative_control;

   ++checks;
   if (!pass)
      ++failures;
   printf("%s %s: got %d, expected %d\n", pass ? "PASS" : "FAIL", name, (int)got, (int)expected);
}

int
main(int argc, char **argv)
{
   if (argc > 1 && strcmp(argv[1], "--negative-control") == 0)
      negative_control = true;

   /* 1. radv_nggc_clip_cull_distances must not collide with any existing flag or precision byte. */
   const uint32_t existing_flags = radv_nggc_cull_face_negative_determinant |
                                   radv_nggc_cull_face_positive_determinant |
                                   radv_nggc_small_primitives;
   const uint32_t precision_mask = 0xffu << 24u;

   check_bool("clip_cull_bit_nonzero", radv_nggc_clip_cull_distances != 0u, true);
   check_bool("clip_cull_bit_no_flag_collision",
              (radv_nggc_clip_cull_distances & existing_flags) == 0u, true);
   check_bool("clip_cull_bit_no_precision_collision",
              (radv_nggc_clip_cull_distances & precision_mask) == 0u, true);

   /* 2. Hosted bound queue limits (BD-458). */
   check_bool("bound_general_queues_64", RADV_BC250_BOUND_GENERAL_QUEUES == 64, true);
   check_bool("bound_compute_queues_64", RADV_BC250_BOUND_COMPUTE_QUEUES == 64, true);

   /* 3. Pipeline-statistics query gating of NGG culling (BD-459). */
   check_bool("inactive_query_keeps_nggc_enabled",
              radv_nggc_disabled_for_pipeline_queries(0, 0), false);
   check_bool("active_query_disables_nggc",
              radv_nggc_disabled_for_pipeline_queries(1, 0), true);
   check_bool("nested_active_queries_disable_nggc",
              radv_nggc_disabled_for_pipeline_queries(2, 0), true);
   check_bool("inherited_clipping_invocations_disables_nggc",
              radv_nggc_disabled_for_pipeline_queries(
                 0, VK_QUERY_PIPELINE_STATISTIC_CLIPPING_INVOCATIONS_BIT),
              true);
   check_bool("inherited_clipping_primitives_disables_nggc",
              radv_nggc_disabled_for_pipeline_queries(
                 0, VK_QUERY_PIPELINE_STATISTIC_CLIPPING_PRIMITIVES_BIT),
              true);
   check_bool("inherited_unrelated_stat_keeps_nggc_enabled",
              radv_nggc_disabled_for_pipeline_queries(
                 0, VK_QUERY_PIPELINE_STATISTIC_FRAGMENT_SHADER_INVOCATIONS_BIT),
              false);

   printf("%s (%u checks, %u failures)\n", failures ? "FAILED" : "PASSED", checks, failures);
   return failures ? 1 : 0;
}
