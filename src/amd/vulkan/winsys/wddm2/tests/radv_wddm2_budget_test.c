/*
 * Copyright 2026 D-Ogi
 *
 * SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
 *
 * Host unit tests for RADV WDDM2 VK_EXT_memory_budget arithmetic and snapshot
 * assembly (radv_wddm2_budget.h).
 */

#include <stdio.h>
#include <stdint.h>
#include <stdbool.h>

#include "winsys/wddm2/radv_wddm2_budget.h"

static unsigned g_checks = 0;
static unsigned g_failures = 0;

#define CHECK(expr)                                                              \
   do {                                                                          \
      g_checks++;                                                                \
      if (!(expr)) {                                                             \
         g_failures++;                                                           \
         fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #expr);         \
      }                                                                          \
   } while (0)

#define GIB(n) ((uint64_t)(n) * 1024ull * 1024ull * 1024ull)
#define MIB(n) ((uint64_t)(n) * 1024ull * 1024ull)

static void
test_saturating_and_muldiv(void)
{
   CHECK(radv_wddm2_sat_add(0, 0) == 0);
   CHECK(radv_wddm2_sat_add(UINT64_MAX, 1) == UINT64_MAX);
   CHECK(radv_wddm2_sat_add(UINT64_MAX - 5, 5) == UINT64_MAX);
   CHECK(radv_wddm2_sat_add(UINT64_MAX - 5, 6) == UINT64_MAX);
   CHECK(radv_wddm2_sat_add(UINT64_MAX / 2 + 10, UINT64_MAX / 2 + 10) == UINT64_MAX);

   CHECK(radv_wddm2_sat_sub(10, 3) == 7);
   CHECK(radv_wddm2_sat_sub(3, 10) == 0);
   CHECK(radv_wddm2_sat_sub(0, UINT64_MAX) == 0);

   CHECK(radv_wddm2_align_down_u64(4097, 4096) == 4096);
   CHECK(radv_wddm2_align_down_u64(4096, 4096) == 4096);
   CHECK(radv_wddm2_align_down_u64(4095, 4096) == 0);
   CHECK(radv_wddm2_align_down_u64(12345, 0) == 12345);
   CHECK(radv_wddm2_align_down_u64(100, 30) == 90);
   CHECK(radv_wddm2_align_down_u64(UINT64_MAX, 1ull << 63) == (1ull << 63));

   CHECK(radv_wddm2_muldiv_u64(0, 10, 3) == 0);
   CHECK(radv_wddm2_muldiv_u64(10, 0, 3) == 0);
   CHECK(radv_wddm2_muldiv_u64(10, 2, 0) == 0);
   CHECK(radv_wddm2_muldiv_u64(GIB(12), 2, 3) == GIB(8));
   /* Large values exceeding 64-bit product must not overflow.
    * 2^64 - 1 is divisible by 3, so (UINT64_MAX - 1) == 3k + 2 and floor(2*(3k+2)/3) == 2k + 1. */
   CHECK(radv_wddm2_muldiv_u64(UINT64_MAX, 2, 3) == (UINT64_MAX / 3) * 2);
   CHECK(radv_wddm2_muldiv_u64(UINT64_MAX - 1, 2, 3) == ((UINT64_MAX - 1) / 3) * 2 + 1);
   CHECK(radv_wddm2_muldiv_u64(UINT64_MAX, UINT64_MAX, UINT64_MAX) == UINT64_MAX);
   CHECK(radv_wddm2_muldiv_u64(UINT64_MAX, 2, 1) == UINT64_MAX);
   CHECK(radv_wddm2_muldiv_u64(GIB(10), GIB(8), GIB(12)) == (GIB(10) * 2) / 3);
   /* Long-division carry == 1 && rem < d path:
    * floor((2^64 - 1) * 2^63 / (2^63 + 1)) == 2^64 - 3. */
   CHECK(radv_wddm2_muldiv_u64(UINT64_MAX, 1ull << 63, (1ull << 63) + 1ull) == UINT64_MAX - 2ull);
   /* Exact hi == d saturation boundary: (2^32 * 2^32) / 1 = 2^64 -> saturates to UINT64_MAX. */
   CHECK(radv_wddm2_muldiv_u64(1ull << 32, 1ull << 32, 1ull) == UINT64_MAX);
}

static void
test_memory_info_assembly(void)
{
   struct radv_wddm2_memory_info info;

   /* Pre-poison struct to verify clean zeroing on failure paths. */
   info.local_budget = 0xdeadbeefull;
   info.local_usage = 0xdeadbeefull;
   info.nonlocal_budget = 0xdeadbeefull;
   info.nonlocal_usage = 0xdeadbeefull;
   info.total_budget = 0xdeadbeefull;
   info.local_valid = true;
   info.nonlocal_valid = true;
   info.local_budget_valid = true;
   info.nonlocal_budget_valid = true;
   info.budget_valid = true;

   /* Both queries succeed (normal APU case). */
   radv_wddm2_memory_info_assemble(true, GIB(8), GIB(2), true, GIB(4), GIB(1), &info);
   CHECK(info.local_valid && info.nonlocal_valid && info.budget_valid);
   CHECK(info.local_budget_valid && info.nonlocal_budget_valid);
   CHECK(info.local_budget == GIB(8) && info.local_usage == GIB(2));
   CHECK(info.nonlocal_budget == GIB(4) && info.nonlocal_usage == GIB(1));
   CHECK(info.total_budget == GIB(12));

   /* Overflowing local + nonlocal budget saturates cleanly instead of wrapping. */
   radv_wddm2_memory_info_assemble(true, UINT64_MAX - 10, 100, true, 100, 50, &info);
   CHECK(info.budget_valid);
   CHECK(info.total_budget == UINT64_MAX);

   /* Second query (NON_LOCAL) fails: total_budget stays 0 and budget_valid is false. */
   radv_wddm2_memory_info_assemble(true, GIB(8), GIB(2), false, GIB(4), GIB(1), &info);
   CHECK(info.local_valid && info.local_budget_valid && !info.nonlocal_valid && !info.nonlocal_budget_valid);
   CHECK(!info.budget_valid && info.total_budget == 0);
   CHECK(info.local_usage == GIB(2) && info.nonlocal_usage == 0 && info.nonlocal_budget == 0);

   /* First query (LOCAL) fails: total_budget stays 0 and budget_valid is false. */
   radv_wddm2_memory_info_assemble(false, GIB(8), GIB(2), true, GIB(4), GIB(1), &info);
   CHECK(!info.local_valid && !info.local_budget_valid && info.nonlocal_valid && info.nonlocal_budget_valid);
   CHECK(!info.budget_valid && info.total_budget == 0);
   CHECK(info.local_usage == 0 && info.nonlocal_usage == GIB(1));

   /* Uninitialized/stubbed 0 budget with 0 usage -> budget_valid false (fallback to heap size). */
   radv_wddm2_memory_info_assemble(true, 0, 0, true, 0, 0, &info);
   CHECK(info.local_valid && info.nonlocal_valid && !info.budget_valid);
   CHECK(!info.local_budget_valid && !info.nonlocal_budget_valid && info.total_budget == 0);

   /* Genuine severe pressure / eviction: Budget == 0 with CurrentUsage > 0 MUST be honored! */
   radv_wddm2_memory_info_assemble(true, 0, GIB(4), true, 0, 0, &info);
   CHECK(info.local_valid && info.nonlocal_valid && info.local_budget_valid && info.budget_valid);
   CHECK(info.total_budget == 0 && info.local_usage == GIB(4));

   /* One zero budget and one positive budget: valid total equals the positive budget. */
   radv_wddm2_memory_info_assemble(true, GIB(10), GIB(1), true, 0, 0, &info);
   CHECK(info.budget_valid && info.total_budget == GIB(10));
}

static void
test_apu_unified_budget(void)
{
   uint64_t budget = 0, usage = 0;

   /* Normal under-budget: OS gives 10 GiB on a 15 GiB declared heap, app uses 6 GiB. */
   radv_wddm2_compute_apu_unified_budget(GIB(15), GIB(6), GIB(6), true, GIB(10), &budget, &usage);
   CHECK(budget == GIB(10) && usage == GIB(6));

   /* Mixed graphics APIs in same process: 2 GiB non-Vulkan + 5 GiB Vulkan = 7 GiB system usage. */
   radv_wddm2_compute_apu_unified_budget(GIB(15), GIB(5), GIB(7), true, GIB(10), &budget, &usage);
   CHECK(budget == GIB(8) && usage == GIB(5));

   /* Over OS budget: 12 GiB used > 10 GiB OS budget -> heapUsage > heapBudget. */
   radv_wddm2_compute_apu_unified_budget(GIB(15), GIB(12), GIB(12), true, GIB(10), &budget, &usage);
   CHECK(budget == GIB(10) && usage == GIB(12) && usage > budget);

   /* Genuine Budget == 0 with non-zero usage (severe eviction pressure) -> budget 0, usage > 0. */
   radv_wddm2_compute_apu_unified_budget(GIB(15), GIB(3), GIB(3), true, 0, &budget, &usage);
   CHECK(budget == 0 && usage == GIB(3) && usage > budget);

   /* Uninitialized 0 budget + 0 usage -> falls back to heap size. */
   radv_wddm2_compute_apu_unified_budget(GIB(15), 0, 0, true, 0, &budget, &usage);
   CHECK(budget == GIB(15) && usage == 0);

   /* Over OS budget with non-Vulkan memory in same process: 11 GiB Vulkan, 13 GiB total OS usage. */
   radv_wddm2_compute_apu_unified_budget(GIB(15), GIB(11), GIB(13), true, GIB(10), &budget, &usage);
   CHECK(budget == GIB(8) && usage == GIB(11) && usage > budget);

   /* OS budget exceeds declared heap size: must clamp to VkMemoryHeap::size. */
   radv_wddm2_compute_apu_unified_budget(GIB(12), GIB(4), GIB(4), true, GIB(20), &budget, &usage);
   CHECK(budget == GIB(12) && usage == GIB(4));

   /* Fallback when OS budget query fails: falls back cleanly to heap size. */
   radv_wddm2_compute_apu_unified_budget(GIB(15), GIB(6), GIB(6), false, 0, &budget, &usage);
   CHECK(budget == GIB(15) && usage == GIB(6));

   /* Extreme non-Vulkan usage exceeding cap: budget saturates to 0 cleanly. */
   radv_wddm2_compute_apu_unified_budget(GIB(15), GIB(2), GIB(20), true, GIB(10), &budget, &usage);
   CHECK(budget == 0 && usage == GIB(2));
}

static void
test_apu_split_budget(void)
{
   uint64_t vram_b = 0, vram_u = 0, gtt_b = 0, gtt_u = 0;
   const uint64_t page = 4096ull;

   /* Normal under-budget: declared 10 GiB VRAM_VIS + 5 GiB GTT = 15 GiB, OS cap 10 GiB,
    * app uses 3 GiB VRAM_VIS + 1 GiB GTT = 4 GiB -> 6 GiB free (4 GiB VRAM_VIS, 2 GiB GTT). */
   radv_wddm2_compute_apu_split_budget(GIB(10), GIB(5), GIB(3), GIB(1), GIB(4), page,
                                       true, GIB(10), &vram_b, &vram_u, &gtt_b, &gtt_u);
   CHECK(vram_u == GIB(3) && gtt_u == GIB(1));
   CHECK(vram_b == GIB(7) && gtt_b == GIB(3));
   CHECK(vram_b + gtt_b == GIB(10));

   /* Over OS budget across both heaps: 8 GiB VRAM_VIS + 4 GiB GTT = 12 GiB > 10 GiB OS cap. */
   radv_wddm2_compute_apu_split_budget(GIB(10), GIB(5), GIB(8), GIB(4), GIB(12), page,
                                       true, GIB(10), &vram_b, &vram_u, &gtt_b, &gtt_u);
   CHECK(vram_u == GIB(8) && gtt_u == GIB(4));
   CHECK(vram_b < vram_u && gtt_b < gtt_u);
   CHECK(vram_b + gtt_b == GIB(10));
   CHECK(vram_b <= GIB(10) && gtt_b <= GIB(5));

   /* Over OS budget in VRAM_VIS only: GTT must NOT advertise bogus free space. */
   radv_wddm2_compute_apu_split_budget(GIB(10), GIB(5), GIB(12), 0, GIB(12), page,
                                       true, GIB(10), &vram_b, &vram_u, &gtt_b, &gtt_u);
   CHECK(vram_b == GIB(10) && vram_u == GIB(12));
   CHECK(gtt_b == 0 && gtt_u == 0);

   /* GTT heap full while free OS budget remains: surplus spills cleanly to VRAM_VIS. */
   radv_wddm2_compute_apu_split_budget(GIB(10), GIB(2), GIB(1), GIB(2), GIB(3), page,
                                       true, GIB(9), &vram_b, &vram_u, &gtt_b, &gtt_u);
   CHECK(gtt_b == GIB(2) && gtt_u == GIB(2));
   CHECK(vram_b == GIB(7) && vram_u == GIB(1));
   CHECK(vram_b + gtt_b == GIB(9));

   /* vram_vis_internal_usage > vram_vis_heap_size while total_internal_usage <= avail_total. */
   radv_wddm2_compute_apu_split_budget(GIB(6), GIB(6), GIB(7), GIB(1), GIB(8), page,
                                       true, GIB(10), &vram_b, &vram_u, &gtt_b, &gtt_u);
   CHECK(vram_b == GIB(6) && vram_u == GIB(7) && vram_u > vram_b);
   CHECK(gtt_b == GIB(3) && gtt_u == GIB(1));
   CHECK(vram_b + gtt_b <= GIB(10));

   /* Symmetric: gtt_internal_usage > gtt_heap_size while total_internal_usage <= avail_total. */
   radv_wddm2_compute_apu_split_budget(GIB(8), GIB(4), GIB(1), GIB(5), GIB(6), page,
                                       true, GIB(10), &vram_b, &vram_u, &gtt_b, &gtt_u);
   CHECK(gtt_b == GIB(4) && gtt_u == GIB(5) && gtt_u > gtt_b);
   CHECK(vram_b == GIB(5) && vram_u == GIB(1));
   CHECK(vram_b + gtt_b <= GIB(10));

   /* Over-budget gtt_share > gtt_max spill branch: GTT usage 10 GiB > 4 GiB heap_size, VRAM usage 2 GiB. */
   radv_wddm2_compute_apu_split_budget(GIB(8), GIB(4), GIB(2), GIB(10), GIB(12), page,
                                       true, GIB(9), &vram_b, &vram_u, &gtt_b, &gtt_u);
   CHECK(gtt_b == GIB(4) && gtt_u == GIB(10) && gtt_u > gtt_b);
   CHECK(vram_b == GIB(2) && vram_u == GIB(2));
   CHECK(vram_b + gtt_b <= GIB(9));

   /* Over-budget with other_usage > 0 and other_usage >= cap (avail_total == 0). */
   radv_wddm2_compute_apu_split_budget(GIB(10), GIB(5), GIB(6), GIB(4), GIB(13), page,
                                       true, GIB(10), &vram_b, &vram_u, &gtt_b, &gtt_u);
   CHECK(vram_b + gtt_b == GIB(7) && vram_b < vram_u && gtt_b < gtt_u);
   radv_wddm2_compute_apu_split_budget(GIB(10), GIB(5), GIB(6), GIB(4), GIB(25), page,
                                       true, GIB(10), &vram_b, &vram_u, &gtt_b, &gtt_u);
   CHECK(vram_b == 0 && gtt_b == 0 && vram_u == GIB(6) && gtt_u == GIB(4));

   /* Genuine Budget == 0 with non-zero usage -> both budgets 0, usage > budget. */
   radv_wddm2_compute_apu_split_budget(GIB(10), GIB(5), GIB(2), GIB(1), GIB(3), page,
                                       true, 0, &vram_b, &vram_u, &gtt_b, &gtt_u);
   CHECK(vram_b == 0 && gtt_b == 0 && vram_u == GIB(2) && gtt_u == GIB(1));

   /* Edge page_size values: 0, non-power-of-two, and larger than total_free. */
   radv_wddm2_compute_apu_split_budget(GIB(10), GIB(5), MIB(100), MIB(50), MIB(150), 0,
                                       true, MIB(1000) + 123, &vram_b, &vram_u, &gtt_b, &gtt_u);
   CHECK(vram_b + gtt_b == MIB(1000) + 123);
   radv_wddm2_compute_apu_split_budget(GIB(10), GIB(5), MIB(100), MIB(50), MIB(150), 3000ull,
                                       true, MIB(1000) + 123, &vram_b, &vram_u, &gtt_b, &gtt_u);
   CHECK((vram_b - vram_u) % 3000ull == 0 && vram_b + gtt_b == MIB(1000) + 123);
   radv_wddm2_compute_apu_split_budget(GIB(10), GIB(5), 0, 0, 0, MIB(64),
                                       true, MIB(10), &vram_b, &vram_u, &gtt_b, &gtt_u);
   CHECK(vram_b == 0 && gtt_b == MIB(10));

   /* UINT64_MAX saturation in vram_vis_internal + gtt_internal must not underflow. */
   radv_wddm2_compute_apu_split_budget(GIB(10), GIB(5), UINT64_MAX - 10, 100, UINT64_MAX, page,
                                       true, GIB(10), &vram_b, &vram_u, &gtt_b, &gtt_u);
   CHECK(vram_b <= GIB(10) && gtt_b <= GIB(5) && vram_b + gtt_b <= GIB(10));

   /* Fallback when OS query fails: uses full declared heap sizes (10 + 5 = 15 GiB). */
   radv_wddm2_compute_apu_split_budget(GIB(10), GIB(5), 0, 0, 0, page,
                                       false, 0, &vram_b, &vram_u, &gtt_b, &gtt_u);
   CHECK(vram_b == GIB(10) && gtt_b == GIB(5));

   /* Over-budget with heap-size clamp: VRAM_VIS usage 11 GiB > 8 GiB heap_size, GTT usage 1 GiB. */
   radv_wddm2_compute_apu_split_budget(GIB(8), GIB(5), GIB(11), GIB(1), GIB(12), page,
                                       true, GIB(10), &vram_b, &vram_u, &gtt_b, &gtt_u);
   CHECK(vram_b <= GIB(8) && gtt_b <= GIB(1));
   CHECK(vram_b + gtt_b <= GIB(10) && vram_u > vram_b);

   /* Non-page-aligned free headroom rounds down VRAM_VIS cleanly and keeps sum <= OS cap. */
   radv_wddm2_compute_apu_split_budget(GIB(10), GIB(5), MIB(100), MIB(50), MIB(150), page,
                                       true, MIB(1000) + 123, &vram_b, &vram_u, &gtt_b, &gtt_u);
   CHECK((vram_b - vram_u) % page == 0 && vram_b + gtt_b <= MIB(1000) + 123);
}

static void
test_dgpu_heap_budget(void)
{
   uint64_t budget = 0, usage = 0;

   /* Discrete GPU with 8 GiB VRAM, 7 GiB OS local budget, 4 GiB used. */
   radv_wddm2_compute_dgpu_heap_budget(GIB(8), GIB(4), GIB(4), true, GIB(7), &budget, &usage);
   CHECK(budget == GIB(7) && usage == GIB(4));

   /* Discrete GPU over local OS budget: 7.5 GiB used > 7 GiB budget -> usage > budget. */
   radv_wddm2_compute_dgpu_heap_budget(GIB(8), MIB(7680), MIB(7680), true, GIB(7), &budget, &usage);
   CHECK(budget == GIB(7) && usage == MIB(7680) && usage > budget);

   /* Discrete GPU with other_usage > 0, other_usage >= cap, and os_heap_budget > heap_size. */
   radv_wddm2_compute_dgpu_heap_budget(GIB(8), GIB(3), GIB(5), true, GIB(7), &budget, &usage);
   CHECK(budget == GIB(5) && usage == GIB(3));
   radv_wddm2_compute_dgpu_heap_budget(GIB(8), GIB(1), GIB(10), true, GIB(7), &budget, &usage);
   CHECK(budget == 0 && usage == GIB(1));
   radv_wddm2_compute_dgpu_heap_budget(GIB(8), GIB(2), GIB(2), true, GIB(16), &budget, &usage);
   CHECK(budget == GIB(8) && usage == GIB(2));

   /* Genuine Budget == 0 with non-zero usage vs uninitialized 0/0 stub vs query_valid == false. */
   radv_wddm2_compute_dgpu_heap_budget(GIB(8), GIB(3), GIB(3), true, 0, &budget, &usage);
   CHECK(budget == 0 && usage == GIB(3) && usage > budget);
   radv_wddm2_compute_dgpu_heap_budget(GIB(8), 0, 0, true, 0, &budget, &usage);
   CHECK(budget == GIB(8) && usage == 0);
   radv_wddm2_compute_dgpu_heap_budget(GIB(8), GIB(3), GIB(3), false, GIB(5), &budget, &usage);
   CHECK(budget == GIB(8) && usage == GIB(3));

   /* Non-ReBAR discrete GPU (8 GiB VRAM + 256 MiB BAR) under single LOCAL group:
    * 4 GiB in main VRAM and 16 MiB in BAR must NOT zero out BAR budget. */
   uint64_t vram_b = 0, vram_u = 0, vis_b = 0, vis_u = 0;
   radv_wddm2_compute_dgpu_dual_local_budget(GIB(8), MIB(256), GIB(4), MIB(16),
                                             GIB(4) + MIB(16), true, GIB(7),
                                             &vram_b, &vram_u, &vis_b, &vis_u);
   CHECK(vis_b == MIB(256) && vis_u == MIB(16));
   CHECK(vram_b == GIB(7) - MIB(256) && vram_u == GIB(4));
   CHECK(vram_b + vis_b == GIB(7));

   /* Non-ReBAR discrete GPU with other_local > 0 and other_local >= cap. */
   radv_wddm2_compute_dgpu_dual_local_budget(GIB(8), MIB(256), GIB(4), MIB(16),
                                             GIB(5) + MIB(16), true, GIB(7),
                                             &vram_b, &vram_u, &vis_b, &vis_u);
   CHECK(vram_b + vis_b == GIB(6) && vis_b == MIB(256));
   radv_wddm2_compute_dgpu_dual_local_budget(GIB(8), MIB(256), GIB(4), MIB(16),
                                             GIB(12), true, GIB(7),
                                             &vram_b, &vram_u, &vis_b, &vis_u);
   CHECK(vram_b == 0 && vis_b == 0 && vram_u == GIB(4) && vis_u == MIB(16));

   /* Non-ReBAR discrete GPU with total_free < vis_headroom. */
   radv_wddm2_compute_dgpu_dual_local_budget(GIB(8), MIB(256), GIB(6) + MIB(900), MIB(16),
                                             GIB(6) + MIB(916), true, GIB(7),
                                             &vram_b, &vram_u, &vis_b, &vis_u);
   CHECK(vis_b == MIB(16) + MIB(108) && vram_b == GIB(6) + MIB(900));
   CHECK(vram_b + vis_b == GIB(7));

   /* Non-ReBAR discrete GPU over LOCAL OS budget (both heaps pressure + spill branches). */
   radv_wddm2_compute_dgpu_dual_local_budget(GIB(8), MIB(256), MIB(7680), MIB(128),
                                             MIB(7808), true, GIB(7),
                                             &vram_b, &vram_u, &vis_b, &vis_u);
   CHECK(vram_b < vram_u && vis_b < vis_u && vram_b + vis_b <= GIB(7));
   /* Spill from vram_share > vram_max into vis_share: */
   radv_wddm2_compute_dgpu_dual_local_budget(GIB(6), MIB(256), GIB(9), MIB(200),
                                             GIB(9) + MIB(200), true, GIB(7),
                                             &vram_b, &vram_u, &vis_b, &vis_u);
   CHECK(vram_b == GIB(6) && vis_b == MIB(200) && vram_b + vis_b <= GIB(7));
   /* Spill from vis_share > vis_max into vram_share: */
   radv_wddm2_compute_dgpu_dual_local_budget(GIB(8), MIB(256), GIB(2), GIB(6),
                                             GIB(8), true, GIB(4),
                                             &vram_b, &vram_u, &vis_b, &vis_u);
   CHECK(vis_b == MIB(256) && vram_b == GIB(2) && vram_b + vis_b <= GIB(4));

   /* Non-ReBAR discrete GPU: vis_internal > vis_heap_size under avail_local & query_valid == false. */
   radv_wddm2_compute_dgpu_dual_local_budget(GIB(8), MIB(256), GIB(2), MIB(300),
                                             GIB(2) + MIB(300), true, GIB(7),
                                             &vram_b, &vram_u, &vis_b, &vis_u);
   CHECK(vis_b == MIB(256) && vis_u == MIB(300) && vis_u > vis_b);
   CHECK(vram_b <= GIB(8) && vram_b + vis_b <= GIB(7));
   radv_wddm2_compute_dgpu_dual_local_budget(GIB(8), MIB(256), GIB(1), MIB(16),
                                             GIB(1) + MIB(16), false, GIB(2),
                                             &vram_b, &vram_u, &vis_b, &vis_u);
   CHECK(vram_b == GIB(8) && vis_b == MIB(256));
}

int
main(void)
{
   test_saturating_and_muldiv();
   test_memory_info_assembly();
   test_apu_unified_budget();
   test_apu_split_budget();
   test_dgpu_heap_budget();

   printf("radv_wddm2_budget_test: %u checks, %u failures\n", g_checks, g_failures);
   return g_failures ? 1 : 0;
}
