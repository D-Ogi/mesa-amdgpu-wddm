/* SPDX-License-Identifier: MIT */
#pragma once

#include "util/macros.h"
#include <assert.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <vulkan/vulkan_core.h>

/* State for the software VRS fragment shader only. The draw rate uses
 * Vulkan's bit positions. The Tier 1 PS_STATE encoding is different.
 */
struct radv_bc250_sw_vrs_state_buf {
   uint32_t control;
   uint32_t reserved[3];
   uint32_t image[8];
};

static_assert(sizeof(struct radv_bc250_sw_vrs_state_buf) == 48, "Unexpected VRS buffer size");
static_assert(offsetof(struct radv_bc250_sw_vrs_state_buf, image) == 16, "Unexpected image offset");

enum radv_bc250_vrs_control {
   RADV_BC250_VRS_DRAW_MASK = 15,
   RADV_BC250_VRS_OP0_SHIFT = 4,
   RADV_BC250_VRS_OP1_SHIFT = 7,
   RADV_BC250_VRS_OP_MASK = 7,
   RADV_BC250_VRS_PRIMITIVE = 1u << 10,
   RADV_BC250_VRS_IMAGE = 1u << 11,
   RADV_BC250_VRS_ARRAY = 1u << 12,
};

/* A missing source supplies 1x1. Preserve the operations even when a
 * source is absent. REPLACE and MIN can still change the result.
 */
static inline void
radv_bc250_vrs_set_state(struct radv_bc250_sw_vrs_state_buf *state, unsigned draw,
                         unsigned op0, unsigned op1, bool writes_rate,
                         const uint32_t *descriptor, bool array_image)
{
   assert(draw <= RADV_BC250_VRS_DRAW_MASK);
   assert(op0 <= VK_FRAGMENT_SHADING_RATE_COMBINER_OP_MUL_KHR);
   assert(op1 <= VK_FRAGMENT_SHADING_RATE_COMBINER_OP_MUL_KHR);

   memset(state, 0, sizeof(*state));
   state->control = draw | (op0 << RADV_BC250_VRS_OP0_SHIFT) | (op1 << RADV_BC250_VRS_OP1_SHIFT);
   if (writes_rate && op0 != VK_FRAGMENT_SHADING_RATE_COMBINER_OP_KEEP_KHR &&
       op1 != VK_FRAGMENT_SHADING_RATE_COMBINER_OP_REPLACE_KHR)
      state->control |= RADV_BC250_VRS_PRIMITIVE;
   if (descriptor && op1 != VK_FRAGMENT_SHADING_RATE_COMBINER_OP_KEEP_KHR) {
      state->control |= RADV_BC250_VRS_IMAGE;
      if (array_image)
         state->control |= RADV_BC250_VRS_ARRAY;
      memcpy(state->image, descriptor, sizeof(state->image));
   }
}

static inline unsigned
radv_bc250_vrs_input(unsigned rate)
{
   return (rate & 3) == 3 || (rate & 12) == 12 ? 0 : rate & 15;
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

/* Calculate from draw state only. The result selects the shader, never the
 * actual shading rate. The fragment shader reads the raw inputs separately.
 */
static inline bool
radv_bc250_vrs_may_be_coarse(unsigned draw, unsigned op0, unsigned op1, bool has_primitive,
                             bool has_attachment, bool force_fine)
{
   if (force_fine)
      return false;

   /* KEEP, REPLACE, MIN, MAX and MUL are monotone in each dimension.
    * 2x2 bounds each present input after the final 2x2 clamp.
    * A missing source supplies 1x1 even for REPLACE and MIN.
    */
   const unsigned first = radv_bc250_vrs_combine(op0, draw, has_primitive ? 5 : 0);
   return radv_bc250_vrs_combine(op1, first, has_attachment ? 5 : 0) != 0;
}
