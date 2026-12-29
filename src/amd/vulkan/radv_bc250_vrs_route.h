/* SPDX-License-Identifier: MIT */
#pragma once

#include <stdbool.h>
#include <stdint.h>

/* Zero is the original FS variant. The next value is a dedicated flat
 * input. Other keys name a varying semantic and a 32-bit component in an
 * existing FLAT_SHADE=1 parameter. The hardware export offset can change
 * at link time. Never use it as the identity of the input in the fragment
 * shader.
 */
enum {
   RADV_RATE_NONE = 0,
   RADV_RATE_DEDICATED = 1,
   RADV_RATE_PACKED = 2,
   RADV_RATE_LIMIT = RADV_RATE_PACKED + 64 * 4,
   RADV_RATE_UNRESOLVED = UINT16_MAX,
};

struct radv_rate_channel {
   uint8_t semantic;
   uint8_t written;
   uint8_t read;
   bool flat32;
};

static inline bool
radv_rate_is_packed(uint16_t route)
{
   return route >= RADV_RATE_PACKED && route < RADV_RATE_LIMIT;
}

static inline unsigned
radv_rate_packed_slot(uint16_t route)
{
   return (route - RADV_RATE_PACKED) / 4u;
}

static inline unsigned
radv_rate_packed_component(uint16_t route)
{
   return (route - RADV_RATE_PACKED) % 4u;
}

/* Placement priority on GFX10.1 (where FLAT_SHADE=0 rotates P0 away from
 * the provoking vertex):
 *   1. PACKED_FLAT32: free 32-bit channel in an existing FLAT_SHADE=1 PARAM.
 *   2. DEDICATED: new FLAT_SHADE=1 PARAM when both stages have < 32 PARAMs.
 *   3. RADV_RATE_UNRESOLVED: fail pipeline creation cleanly (never 1x1).
 *
 * The caller supplies only parameters shared by both stages. Eliminate
 * transform-feedback aliases, indirect addressing and half-precision
 * slots before marking a candidate as flat32.
 */
static inline uint16_t
radv_rate_select(bool writes, unsigned exports, unsigned inputs, const struct radv_rate_channel *channels,
                 unsigned count)
{
   if (!writes)
      return RADV_RATE_NONE;
   if (exports > 32 || inputs > 32)
      return RADV_RATE_UNRESOLVED;

   uint16_t best = RADV_RATE_UNRESOLVED;
   for (unsigned i = 0; i < count; ++i) {
      const struct radv_rate_channel *c = &channels[i];
      if (!c->flat32 || c->semantic >= 64 || !c->read || !c->written || ((c->written | c->read) & ~15u))
         continue;
      for (unsigned j = 0; j < 4; ++j) {
         if ((c->written | c->read) & (1u << j))
            continue;
         const uint16_t key = (uint16_t)(RADV_RATE_PACKED + 4 * c->semantic + j);
         if (key < best)
            best = key;
         break;
      }
   }
   if (best != RADV_RATE_UNRESOLVED)
      return best;

   if (exports < 32 && inputs < 32)
      return RADV_RATE_DEDICATED;

   return RADV_RATE_UNRESOLVED;
}
