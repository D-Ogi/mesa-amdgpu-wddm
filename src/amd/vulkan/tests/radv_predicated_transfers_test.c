/* Copyright (c) 2026 D-Ogi */
/* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
 *
 * Host unit tests (including negative controls) for BD-456 predicated transfer and resolve
 * contract helpers (radv_predicated_transfers.h).
 */
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "radv_predicated_transfers.h"

static unsigned checks, failures;

#define CHECK(cond, msg)                                                                                               \
   do {                                                                                                                \
      checks++;                                                                                                        \
      if (!(cond)) {                                                                                                   \
         failures++;                                                                                                   \
         printf("FAIL %s:%d: %s\n", __func__, __LINE__, msg);                                                          \
      } else {                                                                                                         \
         printf("PASS %s:%d: %s\n", __func__, __LINE__, msg);                                                          \
      }                                                                                                                \
   } while (0)

static void
test_contract_constants(void)
{
   CHECK(strcmp(BC250_PREDICATED_TRANSFERS_QUERY_NAME, "bc250GetPredicatedTransfersContract") == 0,
         "query name matches contract");
   CHECK(BC250_PREDICATED_TRANSFERS_REVISION == 1u, "revision is 1");
   CHECK(BC250_STRUCTURE_TYPE_PREDICATED_TRANSFERS == (VkStructureType)0x7fbc2505, "sType is 0x7fbc2505");
   CHECK(BC250_PREDICATED_TRANSFERS_ENABLE_BIT == 0x1u, "enable flag bit is 0x1");
   CHECK(sizeof(struct bc250_predicated_transfers_begin_info) == (sizeof(void *) == 8 ? 24 : 16),
         "begin_info ABI size matches architecture");
}

static void
test_opt_in_negative_controls(void)
{
   /* Default Vulkan CTS path: NULL pNext struct must keep predicate_transfers = false. */
   CHECK(!bc250_predicated_transfers_enabled(NULL), "NULL pNext disables predicated transfers (CTS negative control)");

   struct bc250_predicated_transfers_begin_info info = {
      .sType = BC250_STRUCTURE_TYPE_PREDICATED_TRANSFERS,
      .pNext = NULL,
      .revision = BC250_PREDICATED_TRANSFERS_REVISION,
      .flags = 0,
   };
   CHECK(!bc250_predicated_transfers_enabled(&info), "flags == 0 disables predicated transfers (negative control)");

   info.flags = 0x2u;
   CHECK(!bc250_predicated_transfers_enabled(&info), "unknown flag bit without ENABLE_BIT stays disabled");

   info.flags = BC250_PREDICATED_TRANSFERS_ENABLE_BIT;
   info.revision = 0;
   CHECK(!bc250_predicated_transfers_enabled(&info), "revision 0 rejected");

   info.revision = BC250_PREDICATED_TRANSFERS_REVISION + 1u;
   CHECK(!bc250_predicated_transfers_enabled(&info), "unsupported future revision rejected");

   info.revision = BC250_PREDICATED_TRANSFERS_REVISION;
   CHECK(bc250_predicated_transfers_enabled(&info), "valid revision + ENABLE_BIT enables predicated transfers");
}

static void
test_transfer_suspend_predicates(void)
{
   /* Standard Vulkan conditional rendering (predicate_transfers == false) ALWAYS suspends transfers. */
   CHECK(bc250_cond_render_should_suspend_transfer(false, false, false), "inactive CR suspends normally");
   CHECK(bc250_cond_render_should_suspend_transfer(true, false, false),
         "active standard Vulkan CR suspends transfers on GFX/compute (CTS negative control)");
   CHECK(bc250_cond_render_should_suspend_transfer(true, false, true),
         "active standard Vulkan CR suspends transfers on transfer queue");

   /* Opt-in predicated transfers on GFX/compute queues keep CR active. */
   CHECK(!bc250_cond_render_should_suspend_transfer(true, true, false),
         "active opt-in CR keeps transfers predicated on GFX/compute queues");

   /* Negative controls for opt-in mode: inactive CR or transfer (SDMA) queue still suspends. */
   CHECK(bc250_cond_render_should_suspend_transfer(false, true, false),
         "inactive/suspended CR with opt-in flag still takes suspend path");
   CHECK(bc250_cond_render_should_suspend_transfer(true, true, true),
         "transfer (SDMA) queue cannot predicate and must suspend even with opt-in");
}

static void
test_cp_dma_and_dst_fixup_predicates(void)
{
   /* CP DMA must be forbidden whenever CR is active and not suspended (BD-290 tail hazard). */
   CHECK(bc250_cond_render_copy_buffer_may_use_cp_dma(false, 0), "CP DMA allowed when CR inactive");
   CHECK(bc250_cond_render_copy_buffer_may_use_cp_dma(true, 1), "CP DMA allowed when CR suspended");
   CHECK(!bc250_cond_render_copy_buffer_may_use_cp_dma(true, 0),
         "CP DMA forbidden when CR active and unsuspended");

   /* Dst metadata fixup must force partial decompression whenever CR is active. */
   CHECK(!bc250_cond_render_copy_dst_needs_partial_fixup(false, false),
         "full-subresource copy with CR inactive keeps full-overwrite fast path (negative control)");
   CHECK(bc250_cond_render_copy_dst_needs_partial_fixup(false, true),
         "partial-subresource copy with CR inactive needs partial fixup");
   CHECK(bc250_cond_render_copy_dst_needs_partial_fixup(true, false),
         "full-subresource copy with active CR forces partial fixup (pre-copy decompress)");
   CHECK(bc250_cond_render_copy_dst_needs_partial_fixup(true, true),
         "partial-subresource copy with active CR keeps partial fixup");
}

int
main(void)
{
   test_contract_constants();
   test_opt_in_negative_controls();
   test_transfer_suspend_predicates();
   test_cp_dma_and_dst_fixup_predicates();

   printf("radv_predicated_transfers_test: %u checks, %u failures\n", checks, failures);
   return failures ? 1 : 0;
}
