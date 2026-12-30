/* Copyright (c) 2026 D-Ogi */
/* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
 * Private hosted-driver contract: VRS provenance query for BC-250 / GFX10.1
 * software Variable Rate Shading Tier 1 vs native hardware VRS vs no-op stub.
 */
#ifndef RADV_BC250_VRS_H
#define RADV_BC250_VRS_H

#include <stdint.h>
#include <vulkan/vulkan_core.h>

#ifdef __cplusplus
extern "C" {
#endif

#define BC250_VRS_PROVENANCE_QUERY_NAME "bc250QueryVrsProvenance"

enum bc250_vrs_mode {
   BC250_VRS_MODE_NONE = 0,
   BC250_VRS_MODE_NATIVE_HW = 1,
   BC250_VRS_MODE_SOFTWARE_TIER1 = 2,
   BC250_VRS_MODE_NOOP_STUB = 3,
   BC250_VRS_MODE_SOFTWARE_TIER2 = 4,
};

typedef enum bc250_vrs_mode(VKAPI_PTR *PFN_bc250_query_vrs_provenance)(VkPhysicalDevice physical_device);

#ifdef __cplusplus
}
#endif

#endif /* RADV_BC250_VRS_H */
