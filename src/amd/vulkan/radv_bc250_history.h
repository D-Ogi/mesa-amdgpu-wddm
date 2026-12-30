/* Copyright (c) 2026 D-Ogi */
/* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
 * Private hosted-driver contract (BD-506): WDDM2 history buffer allocations and batched marker
 * submission annotations.
 *
 * This is not a Vulkan extension. The D3D12 shell and engine-ddi compose per-submission WDDM2
 * history buffers from D3D12-level timestamp queries and attach opaque marker annotations to a
 * single VkSubmitInfo2. Both endpoints share this header's names, revisions, sTypes, and layouts.
 *
 * Capability queries:
 *   bc250QueryHistoryBufferSupport(device, out)                 via vkGetDeviceProcAddr / vkGetInstanceProcAddr
 *   bc250QueryPhysicalDeviceHistoryBufferSupport(physdev, out)  via vkGetInstanceProcAddr (for pre-device GetCaps)
 *
 *   VK_SUCCESS                      out->supported is 1 when the winsys is hosted WDDM2 with the
 *                                   BC250 KMD contract and the GPU IP is GFX10+ (golden TSC matches
 *                                   CP timestamp domain; excludes GFX9 Raven/Raven2), else 0.
 *   VK_ERROR_INITIALIZATION_FAILED  a NULL argument, or out->revision or out->size mismatch.
 *
 * Memory allocation pNext (BC250_HISTORY_BUFFER_MEMORY_STYPE):
 *   Requests a cache-coherent GTT allocation tagged with BC250_UMD_A_HISTORY_BUFFER (BC2A v4).
 *   Refused if combined with external import/export, WSI/scanout, or non-host-visible memory types.
 *
 * Queue submission pNext (BC250_SUBMIT_MARKERS_STYPE):
 *   Attaches batched marker metadata and a history-buffer VkDeviceMemory to one VkSubmitInfo2.
 *   Never splits marker data across kernel submissions (R2/R3 refuse and count the annotation).
 */
#ifndef RADV_BC250_HISTORY_H
#define RADV_BC250_HISTORY_H

#include <stdint.h>
#include <vulkan/vulkan_core.h>
#include "util/bc250_host_bootstrap.h"

#define BC250_HISTORY_BUFFER_SUPPORT_QUERY_NAME "bc250QueryHistoryBufferSupport"
#define BC250_PHYSICAL_DEVICE_HISTORY_BUFFER_SUPPORT_QUERY_NAME "bc250QueryPhysicalDeviceHistoryBufferSupport"
#define BC250_HISTORY_BUFFER_SUPPORT_REVISION 1u

struct bc250_history_buffer_support {
   uint32_t revision;  /* in: 1 */
   uint32_t size;      /* in: sizeof(*this) */
   uint32_t supported; /* out: 1 if winsys/IP supports WDDM2 history buffers with calibrated CP timestamps (GFX10+ WDDM2), else 0 */
   uint32_t reserved;  /* out: 0 */
};

typedef VkResult (VKAPI_PTR *PFN_bc250_query_history_buffer_support)(VkDevice device,
                                                                     struct bc250_history_buffer_support *out);
typedef VkResult (VKAPI_PTR *PFN_bc250_query_physical_device_history_buffer_support)(
   VkPhysicalDevice physical_device, struct bc250_history_buffer_support *out);

#define BC250_HISTORY_BUFFER_MEMORY_STYPE 0x42434838u
#define BC250_HISTORY_BUFFER_MEMORY_VERSION 1u
struct bc250_history_buffer_memory_info {
   uint32_t sType;
   const void *pNext;
   uint32_t version;
   uint32_t size;
};

#define BC250_SUBMIT_MARKERS_STYPE 0x42434839u
#define BC250_SUBMIT_MARKERS_VERSION 1u
struct bc250_submit_markers_info {
   uint32_t sType;
   const void *pNext;
   uint32_t version;
   uint32_t size;
   uint32_t marker_log_type;
   uint32_t batched_marker_count;
   const struct bc250_host_submit_batched_marker *batched_markers;
   VkDeviceMemory history_memory;
   uint32_t *history_header_seq;
};

#endif
