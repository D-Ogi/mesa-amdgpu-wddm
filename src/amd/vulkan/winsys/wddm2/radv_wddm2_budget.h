/*
 * Copyright 2026 D-Ogi
 *
 * SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
 *
 * Pure-C WDDM2 video memory budget and usage helpers for RADV.
 * Kept free of Windows and Mesa headers so host unit tests compile the exact
 * same arithmetic as the ICD.
 */

#ifndef RADV_WDDM2_BUDGET_H
#define RADV_WDDM2_BUDGET_H

#include <stdbool.h>
#include <stdint.h>

struct radv_wddm2_memory_info {
   uint64_t local_budget;
   uint64_t local_usage;
   uint64_t nonlocal_budget;
   uint64_t nonlocal_usage;
   uint64_t total_budget; /* saturating local_budget + nonlocal_budget when both queries succeed */
   bool local_valid;
   bool nonlocal_valid;
   bool local_budget_valid;    /* local_valid && (local_budget > 0 || local_usage > 0) */
   bool nonlocal_budget_valid; /* nonlocal_valid && (nonlocal_budget > 0 || nonlocal_usage > 0) */
   bool budget_valid;          /* local_valid && nonlocal_valid && (total_budget > 0 || total_usage > 0) */
};

static inline uint64_t
radv_wddm2_sat_add(uint64_t a, uint64_t b)
{
   return a > UINT64_MAX - b ? UINT64_MAX : a + b;
}

static inline uint64_t
radv_wddm2_sat_sub(uint64_t a, uint64_t b)
{
   return a > b ? a - b : 0;
}

static inline uint64_t
radv_wddm2_min_u64(uint64_t a, uint64_t b)
{
   return a < b ? a : b;
}

static inline uint64_t
radv_wddm2_align_down_u64(uint64_t value, uint64_t align)
{
   if (align == 0)
      return value;
   if ((align & (align - 1)) == 0)
      return value & ~(align - 1);
   return value - (value % align);
}

/* Exact floor((a * b) / d) using 128-bit intermediate math in pure C,
 * saturating to UINT64_MAX if the quotient exceeds 64 bits. */
static inline uint64_t
radv_wddm2_muldiv_u64(uint64_t a, uint64_t b, uint64_t d)
{
   if (d == 0 || a == 0 || b == 0)
      return 0;
   if (a <= UINT64_MAX / b)
      return (a * b) / d;

   uint64_t a_lo = (uint32_t)a;
   uint64_t a_hi = a >> 32;
   uint64_t b_lo = (uint32_t)b;
   uint64_t b_hi = b >> 32;

   uint64_t p0 = a_lo * b_lo;
   uint64_t p1 = a_lo * b_hi;
   uint64_t p2 = a_hi * b_lo;
   uint64_t p3 = a_hi * b_hi;

   uint64_t mid = (p0 >> 32) + (uint32_t)p1 + (uint32_t)p2;
   uint64_t lo = (p0 & 0xffffffffull) | (mid << 32);
   uint64_t hi = p3 + (p1 >> 32) + (p2 >> 32) + (mid >> 32);

   if (hi >= d)
      return UINT64_MAX;

   uint64_t q = 0;
   uint64_t rem = hi;
   for (unsigned i = 0; i < 64; i++) {
      uint64_t carry = rem >> 63;
      rem = (rem << 1) | (lo >> 63);
      lo <<= 1;
      q <<= 1;
      if (carry || rem >= d) {
         rem -= d;
         q |= 1u;
      }
   }
   return q;
}

/* Assemble an atomic snapshot from the two WDDM2 QueryVideoMemoryInfo calls
 * (LOCAL and NON_LOCAL). Zeroes *out first and never leaks partial totals when
 * either segment-group query fails.
 *
 * A zero OS budget with zero OS usage is treated as uninitialized/stubbed (so
 * callers fall back to VkMemoryHeap::size), whereas a zero OS budget with
 * non-zero usage is honored as genuine severe memory pressure / eviction. */
static inline void
radv_wddm2_memory_info_assemble(bool local_ok, uint64_t local_budget, uint64_t local_usage,
                                bool nonlocal_ok, uint64_t nonlocal_budget, uint64_t nonlocal_usage,
                                struct radv_wddm2_memory_info *out)
{
   out->local_budget = 0;
   out->local_usage = 0;
   out->nonlocal_budget = 0;
   out->nonlocal_usage = 0;
   out->total_budget = 0;
   out->local_valid = false;
   out->nonlocal_valid = false;
   out->local_budget_valid = false;
   out->nonlocal_budget_valid = false;
   out->budget_valid = false;

   if (local_ok) {
      out->local_budget = local_budget;
      out->local_usage = local_usage;
      out->local_valid = true;
      out->local_budget_valid = (local_budget > 0 || local_usage > 0);
   }
   if (nonlocal_ok) {
      out->nonlocal_budget = nonlocal_budget;
      out->nonlocal_usage = nonlocal_usage;
      out->nonlocal_valid = true;
      out->nonlocal_budget_valid = (nonlocal_budget > 0 || nonlocal_usage > 0);
   }
   if (local_ok && nonlocal_ok) {
      uint64_t total_budget = radv_wddm2_sat_add(local_budget, nonlocal_budget);
      uint64_t total_usage = radv_wddm2_sat_add(local_usage, nonlocal_usage);
      if (total_budget > 0 || total_usage > 0) {
         out->total_budget = total_budget;
         out->budget_valid = true;
      }
   }
}

/* Honor an OS budget when query_valid is true AND either the OS budget is
 * positive or the process has non-zero tracked usage (so genuine Budget == 0
 * eviction pressure is preserved, while an uninitialized 0/0 stub falls back
 * cleanly to heap_size). */
static inline bool
radv_wddm2_honor_os_budget(bool query_valid, uint64_t os_budget, uint64_t internal_usage,
                           uint64_t system_usage)
{
   return query_valid && (os_budget > 0 || internal_usage > 0 || system_usage > 0);
}

/* Compute VK_EXT_memory_budget for a unified APU heap on WDDM2.
 *
 * D3DKMT_QUERYVIDEOMEMORYINFO reports THIS process's OS-granted budget (already
 * accounting for other processes and including this process's current usage)
 * and THIS process's current usage across all graphics APIs.
 *
 * When this process stays within its OS budget, budget = cap - other_usage
 * matches the classic (cap - max(internal, system)) + internal formula.
 * When this process exceeds its OS budget (internal > cap - other_usage),
 * heapBudget stays capped at (cap - other_usage) so heapUsage > heapBudget
 * truthfully signals over-budget pressure to callers. */
static inline void
radv_wddm2_compute_apu_unified_budget(uint64_t heap_size, uint64_t total_internal_usage,
                                      uint64_t total_system_usage, bool query_valid,
                                      uint64_t os_total_budget, uint64_t *out_budget,
                                      uint64_t *out_usage)
{
   bool use_os = radv_wddm2_honor_os_budget(query_valid, os_total_budget, total_internal_usage,
                                            total_system_usage);
   uint64_t cap = use_os ? radv_wddm2_min_u64(heap_size, os_total_budget) : heap_size;
   uint64_t other_usage = radv_wddm2_sat_sub(total_system_usage, total_internal_usage);
   uint64_t budget = radv_wddm2_sat_sub(cap, other_usage);

   *out_budget = radv_wddm2_min_u64(heap_size, budget);
   *out_usage = total_internal_usage;
}

/* Compute VK_EXT_memory_budget for split APU heaps (VRAM_VIS + GTT) on WDDM2.
 *
 * Under or at OS budget: distribute remaining free headroom 2/3 to VRAM_VIS
 * (page-aligned) and 1/3 to GTT, spilling any surplus that exceeds a heap's
 * declared size into the partner heap up to its declared size.
 *
 * Over OS budget: distribute available budget proportionally to each heap's
 * current usage (clamped to heap size and usage) so heapBudget[vram] +
 * heapBudget[gtt] <= avail_total_budget, over-budget heaps report
 * heapUsage > heapBudget, and neither heap falsely advertises free headroom. */
static inline void
radv_wddm2_compute_apu_split_budget(uint64_t vram_vis_heap_size, uint64_t gtt_heap_size,
                                    uint64_t vram_vis_internal_usage, uint64_t gtt_internal_usage,
                                    uint64_t total_system_usage, uint64_t page_size,
                                    bool query_valid, uint64_t os_total_budget,
                                    uint64_t *out_vram_vis_budget, uint64_t *out_vram_vis_usage,
                                    uint64_t *out_gtt_budget, uint64_t *out_gtt_usage)
{
   uint64_t total_heap_size = radv_wddm2_sat_add(vram_vis_heap_size, gtt_heap_size);
   uint64_t total_internal_usage = radv_wddm2_sat_add(vram_vis_internal_usage, gtt_internal_usage);
   bool use_os = radv_wddm2_honor_os_budget(query_valid, os_total_budget, total_internal_usage,
                                            total_system_usage);
   uint64_t cap = use_os ? radv_wddm2_min_u64(total_heap_size, os_total_budget) : total_heap_size;
   uint64_t other_usage = radv_wddm2_sat_sub(total_system_usage, total_internal_usage);
   uint64_t avail_total = radv_wddm2_sat_sub(cap, other_usage);

   uint64_t vram_budget = 0;
   uint64_t gtt_budget = 0;

   if (total_internal_usage <= avail_total) {
      uint64_t total_free = avail_total - total_internal_usage;
      uint64_t vram_headroom = radv_wddm2_sat_sub(vram_vis_heap_size, vram_vis_internal_usage);
      uint64_t gtt_headroom = radv_wddm2_sat_sub(gtt_heap_size, gtt_internal_usage);

      uint64_t two_thirds = radv_wddm2_muldiv_u64(total_free, 2u, 3u);
      uint64_t vram_free = radv_wddm2_align_down_u64(radv_wddm2_min_u64(two_thirds, vram_headroom), page_size);
      uint64_t gtt_free = total_free - vram_free;

      if (gtt_free > gtt_headroom) {
         uint64_t spill = gtt_free - gtt_headroom;
         gtt_free = gtt_headroom;
         uint64_t vram_rem = radv_wddm2_sat_sub(vram_headroom, vram_free);
         uint64_t add_vram = radv_wddm2_align_down_u64(radv_wddm2_min_u64(spill, vram_rem), page_size);
         vram_free = radv_wddm2_sat_add(vram_free, add_vram);
      }

      vram_budget = radv_wddm2_min_u64(vram_vis_heap_size, radv_wddm2_sat_add(vram_vis_internal_usage, vram_free));
      gtt_budget = radv_wddm2_min_u64(gtt_heap_size, radv_wddm2_sat_add(gtt_internal_usage, gtt_free));
   } else {
      uint64_t vram_max = radv_wddm2_min_u64(vram_vis_heap_size, vram_vis_internal_usage);
      uint64_t gtt_max = radv_wddm2_min_u64(gtt_heap_size, gtt_internal_usage);

      uint64_t vram_share = radv_wddm2_muldiv_u64(avail_total, vram_vis_internal_usage, total_internal_usage);
      uint64_t gtt_share = avail_total - vram_share;

      if (vram_share > vram_max) {
         uint64_t spill = vram_share - vram_max;
         vram_share = vram_max;
         gtt_share = radv_wddm2_min_u64(gtt_max, radv_wddm2_sat_add(gtt_share, spill));
      } else if (gtt_share > gtt_max) {
         uint64_t spill = gtt_share - gtt_max;
         gtt_share = gtt_max;
         vram_share = radv_wddm2_min_u64(vram_max, radv_wddm2_sat_add(vram_share, spill));
      }

      vram_budget = radv_wddm2_min_u64(vram_max, vram_share);
      gtt_budget = radv_wddm2_min_u64(gtt_max, gtt_share);
   }

   *out_vram_vis_budget = vram_budget;
   *out_vram_vis_usage = vram_vis_internal_usage;
   *out_gtt_budget = gtt_budget;
   *out_gtt_usage = gtt_internal_usage;
}

/* Compute VK_EXT_memory_budget for a single discrete-GPU heap on WDDM2. */
static inline void
radv_wddm2_compute_dgpu_heap_budget(uint64_t heap_size, uint64_t internal_usage,
                                    uint64_t system_usage, bool query_valid,
                                    uint64_t os_heap_budget, uint64_t *out_budget,
                                    uint64_t *out_usage)
{
   bool use_os = radv_wddm2_honor_os_budget(query_valid, os_heap_budget, internal_usage, system_usage);
   uint64_t cap = use_os ? radv_wddm2_min_u64(heap_size, os_heap_budget) : heap_size;
   uint64_t other_usage = radv_wddm2_sat_sub(system_usage, internal_usage);
   uint64_t budget = radv_wddm2_sat_sub(cap, other_usage);

   *out_budget = radv_wddm2_min_u64(heap_size, budget);
   *out_usage = internal_usage;
}

/* Compute VK_EXT_memory_budget for a discrete GPU exposing both invisible VRAM
 * and visible-BAR VRAM heaps under WDDM2's single LOCAL segment group.
 * Avoids double-counting LOCAL usage across the two heaps while keeping
 * heapBudget[vram] + heapBudget[vram_vis] <= avail_local_budget. */
static inline void
radv_wddm2_compute_dgpu_dual_local_budget(uint64_t vram_heap_size, uint64_t vram_vis_heap_size,
                                          uint64_t vram_internal_usage, uint64_t vram_vis_internal_usage,
                                          uint64_t local_system_usage, bool query_valid,
                                          uint64_t os_local_budget,
                                          uint64_t *out_vram_budget, uint64_t *out_vram_usage,
                                          uint64_t *out_vram_vis_budget, uint64_t *out_vram_vis_usage)
{
   uint64_t total_local_size = radv_wddm2_sat_add(vram_heap_size, vram_vis_heap_size);
   uint64_t combined_internal = radv_wddm2_sat_add(vram_internal_usage, vram_vis_internal_usage);
   bool use_os = radv_wddm2_honor_os_budget(query_valid, os_local_budget, combined_internal,
                                            local_system_usage);
   uint64_t cap = use_os ? radv_wddm2_min_u64(total_local_size, os_local_budget) : total_local_size;
   uint64_t other_local = radv_wddm2_sat_sub(local_system_usage, combined_internal);
   uint64_t avail_local = radv_wddm2_sat_sub(cap, other_local);

   uint64_t vram_budget = 0;
   uint64_t vram_vis_budget = 0;

   if (combined_internal <= avail_local) {
      uint64_t total_free = avail_local - combined_internal;
      uint64_t vis_headroom = radv_wddm2_sat_sub(vram_vis_heap_size, vram_vis_internal_usage);
      uint64_t vram_headroom = radv_wddm2_sat_sub(vram_heap_size, vram_internal_usage);

      /* Give the smaller CPU-visible BAR heap its remaining headroom first (up to
       * total_free) so BAR allocations are not starved, then assign remaining free
       * local budget to main VRAM. */
      uint64_t vis_free = radv_wddm2_min_u64(vis_headroom, total_free);
      uint64_t vram_free = radv_wddm2_min_u64(vram_headroom, total_free - vis_free);

      vram_budget = radv_wddm2_min_u64(vram_heap_size, radv_wddm2_sat_add(vram_internal_usage, vram_free));
      vram_vis_budget = radv_wddm2_min_u64(vram_vis_heap_size, radv_wddm2_sat_add(vram_vis_internal_usage, vis_free));
   } else {
      uint64_t vram_max = radv_wddm2_min_u64(vram_heap_size, vram_internal_usage);
      uint64_t vis_max = radv_wddm2_min_u64(vram_vis_heap_size, vram_vis_internal_usage);

      uint64_t vram_share = radv_wddm2_muldiv_u64(avail_local, vram_internal_usage, combined_internal);
      uint64_t vis_share = avail_local - vram_share;

      if (vram_share > vram_max) {
         uint64_t spill = vram_share - vram_max;
         vram_share = vram_max;
         vis_share = radv_wddm2_min_u64(vis_max, radv_wddm2_sat_add(vis_share, spill));
      } else if (vis_share > vis_max) {
         uint64_t spill = vis_share - vis_max;
         vis_share = vis_max;
         vram_share = radv_wddm2_min_u64(vram_max, radv_wddm2_sat_add(vram_share, spill));
      }

      vram_budget = radv_wddm2_min_u64(vram_max, vram_share);
      vram_vis_budget = radv_wddm2_min_u64(vis_max, vis_share);
   }

   *out_vram_budget = vram_budget;
   *out_vram_usage = vram_internal_usage;
   *out_vram_vis_budget = vram_vis_budget;
   *out_vram_vis_usage = vram_vis_internal_usage;
}

#endif /* RADV_WDDM2_BUDGET_H */
