/* Copyright (c) 2026 D-Ogi */
/* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
 * Private hosted-driver contract for D3D12 predicated transfer and resolve commands (BD-456).
 * This is not a Vulkan extension and is used only after the named query succeeds.
 *
 * When a caller chains struct bc250_predicated_transfers_begin_info with
 * BC250_PREDICATED_TRANSFERS_ENABLE_BIT onto VkConditionalRenderingBeginInfoEXT::pNext (or
 * VkConditionalRenderingBeginInfo2EXT::pNext), RADV keeps conditional rendering active across
 * buffer/image copy and image resolve commands on GFX and compute queues (GFX8-GFX12) instead of
 * suspending it. Standard Vulkan callers that omit this struct see no behavioral change.
 */
#ifndef RADV_PREDICATED_TRANSFERS_H
#define RADV_PREDICATED_TRANSFERS_H

#include <stdbool.h>
#include <stdint.h>
#include <vulkan/vulkan_core.h>

#define BC250_PREDICATED_TRANSFERS_QUERY_NAME "bc250GetPredicatedTransfersContract"
#define BC250_PREDICATED_TRANSFERS_REVISION 1u
#define BC250_STRUCTURE_TYPE_PREDICATED_TRANSFERS ((VkStructureType)0x7fbc2505)
#define BC250_PREDICATED_TRANSFERS_ENABLE_BIT 0x1u

struct bc250_predicated_transfers_begin_info {
   VkStructureType sType;
   const void *pNext;
   uint32_t revision;
   uint32_t flags;
};

typedef VkResult (VKAPI_PTR *PFN_bc250_predicated_transfers_query)(VkPhysicalDevice physical_device,
                                                                   uint32_t revision, uint32_t structure_size);

static inline bool
bc250_predicated_transfers_enabled(const struct bc250_predicated_transfers_begin_info *info)
{
   return info && info->revision == BC250_PREDICATED_TRANSFERS_REVISION &&
          (info->flags & BC250_PREDICATED_TRANSFERS_ENABLE_BIT) != 0;
}

static inline bool
bc250_cond_render_should_suspend_transfer(bool cond_render_enabled, bool predicate_transfers, bool is_transfer_queue)
{
   return !(cond_render_enabled && predicate_transfers && !is_transfer_queue);
}

static inline bool
bc250_cond_render_copy_buffer_may_use_cp_dma(bool cond_render_enabled, unsigned suspend_count)
{
   return !cond_render_enabled || suspend_count != 0;
}

static inline bool
bc250_cond_render_copy_dst_needs_partial_fixup(bool cond_render_enabled, bool region_is_partial)
{
   return cond_render_enabled || region_is_partial;
}

#endif /* RADV_PREDICATED_TRANSFERS_H */
