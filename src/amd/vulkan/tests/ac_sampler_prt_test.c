/* Copyright (c) 2026 D-Ogi */
/* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 */
#include <stdio.h>
#include <string.h>

#include "ac_descriptors.h"
#include "sid.h"

static unsigned checks = 0;
static unsigned failures = 0;

static void
check(bool cond, const char *name)
{
   checks++;
   if (!cond) {
      fprintf(stderr, "FAIL: %s\n", name);
      failures++;
   }
}

int
main(void)
{
   struct ac_sampler_state state = {0};
   uint32_t desc[4];

   /* GFX8: bit 29 is DISABLE_LSB_CEIL (1) and bit 30 is FILTER_PREC_FIX (1). */
   memset(desc, 0, sizeof(desc));
   ac_build_sampler_descriptor(GFX8, &state, desc);
   check(G_008F38_DISABLE_LSB_CEIL(desc[2]) == 1, "GFX8 DISABLE_LSB_CEIL set");
   check(G_008F38_FILTER_PREC_FIX(desc[2]) == 1, "GFX8 FILTER_PREC_FIX set");

   /* GFX9: bit 29 is BLEND_ZERO_PRT_GFX9 (1) and bit 30 is FILTER_PREC_FIX (1). */
   memset(desc, 0, sizeof(desc));
   ac_build_sampler_descriptor(GFX9, &state, desc);
   check(G_008F38_BLEND_ZERO_PRT_GFX9(desc[2]) == 1, "GFX9 BLEND_ZERO_PRT_GFX9 set");
   check((desc[2] & (1u << 29)) != 0, "GFX9 bit 29 set");
   check(G_008F38_FILTER_PREC_FIX(desc[2]) == 1, "GFX9 FILTER_PREC_FIX set");

   /* GFX10 and GFX10.3: BLEND_ZERO_PRT_GFX10 (bit 30) = 1. */
   const enum amd_gfx_level gfx10_levels[] = {GFX10, GFX10_3};
   for (unsigned i = 0; i < ARRAY_SIZE(gfx10_levels); i++) {
      memset(desc, 0, sizeof(desc));
      ac_build_sampler_descriptor(gfx10_levels[i], &state, desc);
      check(G_008F38_BLEND_ZERO_PRT_GFX10(desc[2]) == 1, "GFX10/10.3 BLEND_ZERO_PRT_GFX10 set");
      check((desc[2] & (1u << 30)) != 0, "GFX10/10.3 bit 30 set");
   }

   /* GFX11 and GFX11.5: BLEND_PRT (bit 30) = 1. */
   const enum amd_gfx_level gfx11_levels[] = {GFX11, GFX11_5};
   for (unsigned i = 0; i < ARRAY_SIZE(gfx11_levels); i++) {
      memset(desc, 0, sizeof(desc));
      ac_build_sampler_descriptor(gfx11_levels[i], &state, desc);
      check(G_008F38_BLEND_PRT(desc[2]) == 1, "GFX11/11.5 BLEND_PRT set");
      check((desc[2] & (1u << 30)) != 0, "GFX11/11.5 bit 30 set");
   }

   /* GFX12, GFX12_1, GFX13: bits [30:31] are PERF_MIP_LO and must not be clobbered. */
   const enum amd_gfx_level gfx12_levels[] = {GFX12, GFX12_1, GFX13};
   for (unsigned i = 0; i < ARRAY_SIZE(gfx12_levels); i++) {
      state.max_aniso_ratio = 0; /* perf_mip = 0 -> PERF_MIP_LO = 0 */
      memset(desc, 0, sizeof(desc));
      ac_build_sampler_descriptor(gfx12_levels[i], &state, desc);
      check(G_008F38_PERF_MIP_LO(desc[2]) == 0, "GFX12+ PERF_MIP_LO == 0 when max_aniso_ratio == 0");

      state.max_aniso_ratio = 2; /* perf_mip = 8 -> PERF_MIP_LO = 0, PERF_MIP_HI = 2 */
      memset(desc, 0, sizeof(desc));
      ac_build_sampler_descriptor(gfx12_levels[i], &state, desc);
      check(G_008F38_PERF_MIP_LO(desc[2]) == 0, "GFX12+ PERF_MIP_LO == 0 when perf_mip == 8");
      check(G_008F3C_PERF_MIP_HI(desc[3]) == 2, "GFX12+ PERF_MIP_HI == 2 when perf_mip == 8");

      state.max_aniso_ratio = 4; /* perf_mip = 10 -> PERF_MIP_LO = 2, PERF_MIP_HI = 2 */
      memset(desc, 0, sizeof(desc));
      ac_build_sampler_descriptor(gfx12_levels[i], &state, desc);
      check(G_008F38_PERF_MIP_LO(desc[2]) == 2, "GFX12+ PERF_MIP_LO == 2 when perf_mip == 10");
      check(G_008F3C_PERF_MIP_HI(desc[3]) == 2, "GFX12+ PERF_MIP_HI == 2 when perf_mip == 10");
   }

   printf("ac_sampler_prt_test: %u checks, %u failures\n", checks, failures);
   return failures ? 1 : 0;
}
