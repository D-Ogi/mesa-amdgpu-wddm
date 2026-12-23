/* Copyright (c) 2026 D-Ogi */
/* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
 * Private hosted-driver contract for D3D target-independent rasterization.
 * This is not a Vulkan extension and is used only after the named query succeeds.
 */
#ifndef RADV_TIR_H
#define RADV_TIR_H

#define BC250_TIR_QUERY_NAME "bc250GetTargetIndependentRasterizationContract"
#define BC250_TIR_REVISION 1u
#define BC250_TIR_PGP_REVISION 2u
#define BC250_STRUCTURE_TYPE_TIR ((VkStructureType)0x7fbc2503)

struct bc250_tir_pipeline {
   VkStructureType sType;
   const void *pNext;
   uint32_t revision;
   uint32_t forced_samples;
   uint32_t output_samples;
   uint32_t output_mask;
};

typedef VkResult (VKAPI_PTR *PFN_bc250_tir_query)(VkPhysicalDevice physical_device,
                                               uint32_t revision, uint32_t structure_size);

static inline bool
bc250_tir_valid(const struct bc250_tir_pipeline *tir)
{
   if (!tir || (tir->revision != BC250_TIR_REVISION && tir->revision != BC250_TIR_PGP_REVISION) ||
       (tir->forced_samples != 1 && tir->forced_samples != 4 &&
        tir->forced_samples != 8 && tir->forced_samples != 16))
      return false;
   if (tir->output_samples != 1 && tir->output_samples != 2 &&
       tir->output_samples != 4 && tir->output_samples != 8)
      return false;
   return tir->forced_samples == 1 || tir->output_samples == 1;
}

/* Center samples are replicated for the forced-one broadcast path. */
static inline unsigned
bc250_tir_raster_samples(unsigned forced, unsigned output)
{
   return forced == 1 ? output : forced;
}

#define BC250_TIR_HAS_OVERRAST_HELPER 1

/* Select DB_EQAA.OVERRASTERIZATION_AMOUNT without ORing fields together.
 * Conservative rasterization always programs 4 (PAL gfx9MsaaState.cpp),
 * overriding the TIR or smooth-line log2(samples) amount. */
static inline unsigned
bc250_tir_overrasterization_amount(bool conservative, bool tir_overrast, bool smooth_line, unsigned log_samples)
{
   if (conservative)
      return 4u;
   if (tir_overrast || smooth_line)
      return log_samples;
   return 0u;
}

#endif
