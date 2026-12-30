/* Copyright (c) 2026 D-Ogi */
/* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 */
#ifndef RADV_BC250_ROUTE_H
#define RADV_BC250_ROUTE_H

#include <stdbool.h>

/* Shared by compiler admission and executable-plan restoration. Transport
 * and interface ownership checks are additional to route protection. A proven
 * empty output is exempt because neither vertices nor primitives are exported. */
static inline bool
radv_bc250_mesh_protected_route(bool safe_direct, bool ordered, bool split, bool expanded,
                                 unsigned merge_k, bool empty_output)
{
   return safe_direct || ordered || split || expanded || merge_k > 1 || empty_output;
}

/* Compute the next retry parameters for BC250 Mesh LDS fit after a refused attempt.
 * Escalates to RING_MS_SCRATCH VRAM staging when piece splitting stalls on an unsplittable
 * shader (e.g. LINES/POINTS or storage-read), when per-vertex staging alone exceeds 28 KiB
 * LDS, or when LDS-only splitting reaches max_split_pieces. Returns false when no retry
 * remains. */
static inline bool
radv_bc250_fit_retry_next(unsigned pieces, unsigned prev_min_pieces, bool prev_allow_scratch,
                          bool reclaimed, bool needs_scratch, unsigned max_split_pieces,
                          unsigned attempt, bool *next_reclaim, unsigned *next_min_pieces,
                          bool *next_allow_scratch)
{
   const unsigned clamped_pieces = pieces > 1 ? pieces : 1;
   const bool split_stalled = prev_min_pieces > clamped_pieces;
   if (split_stalled && prev_allow_scratch)
      return false;
   bool reclaim = true;
   bool allow_scratch = prev_allow_scratch;
   unsigned min_pieces = reclaimed ? clamped_pieces + 1 : clamped_pieces;
   if (!allow_scratch && (split_stalled || needs_scratch || min_pieces > max_split_pieces)) {
      allow_scratch = true;
      reclaim = true;
      min_pieces = 0;
   } else if (min_pieces > max_split_pieces) {
      return false;
   }
   if (attempt > 2 * max_split_pieces + 3)
      return false;
   *next_reclaim = reclaim;
   *next_min_pieces = min_pieces;
   *next_allow_scratch = allow_scratch;
   return true;
}

/* True when a Mesh shader without a fragment shader needs a synthetic empty FS
 * to run radv_bc250_expand_primitive_attributes() (split mesh, per-primitive
 * outputs such as ViewInstancing Layer/ViewportIndex, RADV_BC250_MESH_SPLIT_ANY,
 * or BC250 fail-closed mode where unexpanded non-AMD-route Mesh shaders would
 * otherwise fail closed). */
static inline bool
radv_bc250_mesh_needs_empty_fs(bool has_fs, bool split_mesh, bool needs_expansion,
                               bool split_any, bool mesh_fail_closed)
{
   return !has_fs && (split_mesh || needs_expansion || split_any || mesh_fail_closed);
}

#endif
