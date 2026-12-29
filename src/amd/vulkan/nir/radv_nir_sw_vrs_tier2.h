/* SPDX-License-Identifier: MIT */
#pragma once

#include <vulkan/vulkan_core.h>
#include "nir/nir_builder.h"

/* Each axis is a log2 size. Vulkan puts X in bits 3:2 and Y in bits 1:0.
 * A 4x intermediate result must survive until the attachment combiner.
 */
/* Only the low nibble carries the rate. Treat a reserved axis as fine. */
static inline unsigned
radv_bc250_vrs_input(unsigned rate)
{
   return (rate & 3) == 3 || (rate & 12) == 12 ? 0 : rate & 15;
}

static inline nir_def *
radv_nir_bc250_vrs_input(nir_builder *b, nir_def *rate)
{
   nir_def *x_bad = nir_ieq_imm(b, nir_iand_imm(b, rate, 12), 12);
   nir_def *y_bad = nir_ieq_imm(b, nir_iand_imm(b, rate, 3), 3);
   return nir_bcsel(b, nir_ior(b, x_bad, y_bad), nir_imm_int(b, 0), nir_iand_imm(b, rate, 15));
}

static inline unsigned
radv_bc250_vrs_axis(unsigned op, unsigned a, unsigned b)
{
   switch (op) {
   case VK_FRAGMENT_SHADING_RATE_COMBINER_OP_KEEP_KHR: return a;
   case VK_FRAGMENT_SHADING_RATE_COMBINER_OP_REPLACE_KHR: return b;
   case VK_FRAGMENT_SHADING_RATE_COMBINER_OP_MIN_KHR: return MIN2(a, b);
   case VK_FRAGMENT_SHADING_RATE_COMBINER_OP_MAX_KHR: return MAX2(a, b);
   case VK_FRAGMENT_SHADING_RATE_COMBINER_OP_MUL_KHR: return MIN2(a + b, 2u);
   default: return 0;
   }
}

static inline unsigned
radv_bc250_vrs_combine(unsigned op, unsigned first, unsigned second)
{
   unsigned x = radv_bc250_vrs_axis(op, (first >> 2) & 3, (second >> 2) & 3);
   unsigned y = radv_bc250_vrs_axis(op, first & 3, second & 3);
   return (x << 2) | y;
}

static inline unsigned
radv_bc250_vrs_finish(unsigned rate, bool force_fine)
{
   return force_fine ? 0 : ((rate & 12) ? 4 : 0) | ((rate & 3) ? 1 : 0);
}

static inline nir_def *
radv_nir_bc250_vrs_axis(nir_builder *b, nir_def *op, nir_def *first, nir_def *second)
{
   nir_def *product = nir_umin(b, nir_iadd(b, first, second), nir_imm_int(b, 2));
   nir_def *value = nir_bcsel(b, nir_ieq_imm(b, op, VK_FRAGMENT_SHADING_RATE_COMBINER_OP_MUL_KHR),
                              product, nir_imm_int(b, 0));
   value = nir_bcsel(b, nir_ieq_imm(b, op, VK_FRAGMENT_SHADING_RATE_COMBINER_OP_MAX_KHR),
                     nir_umax(b, first, second), value);
   value = nir_bcsel(b, nir_ieq_imm(b, op, VK_FRAGMENT_SHADING_RATE_COMBINER_OP_MIN_KHR),
                     nir_umin(b, first, second), value);
   value = nir_bcsel(b, nir_ieq_imm(b, op, VK_FRAGMENT_SHADING_RATE_COMBINER_OP_REPLACE_KHR), second, value);
   return nir_bcsel(b, nir_ieq_imm(b, op, VK_FRAGMENT_SHADING_RATE_COMBINER_OP_KEEP_KHR), first, value);
}

static inline nir_def *
radv_nir_bc250_vrs_combine(nir_builder *b, nir_def *op, nir_def *first, nir_def *second)
{
   nir_def *x = radv_nir_bc250_vrs_axis(b, op, nir_iand_imm(b, nir_ushr_imm(b, first, 2), 3),
                                       nir_iand_imm(b, nir_ushr_imm(b, second, 2), 3));
   nir_def *y = radv_nir_bc250_vrs_axis(b, op, nir_iand_imm(b, first, 3), nir_iand_imm(b, second, 3));
   return nir_ior(b, nir_ishl_imm(b, x, 2), y);
}

static inline nir_def *
radv_nir_bc250_vrs_finish(nir_builder *b, nir_def *rate, nir_def *force_fine)
{
   nir_def *x = nir_umin(b, nir_ushr_imm(b, rate, 2), nir_imm_int(b, 1));
   nir_def *y = nir_umin(b, nir_iand_imm(b, rate, 3), nir_imm_int(b, 1));
   return nir_bcsel(b, force_fine, nir_imm_int(b, 0), nir_ior(b, nir_ishl_imm(b, x, 2), y));
}
