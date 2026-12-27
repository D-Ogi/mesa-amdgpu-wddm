/* SPDX-License-Identifier: MIT
 * Private hosted-driver contract (Design B): per-VkQueue inter-submit pipeline sync.
 *
 * This is not a Vulkan extension. An embedder (such as the D3D12 engine) can query whether a
 * physical device supports winsys-level inter-submit pipeline sync and opt individual GFX or
 * COMPUTE VkQueues into it so the winsys emits a head WAIT_REG_MEM on the queue's GPU-written
 * progress fence before initial_preamble_cs, eliminating a separate barrier command buffer.
 *
 * Entrypoints:
 *   bc250QueryPipelineSyncSupport(physicalDevice, pSupported)
 *     Resolved via vk_icdGetInstanceProcAddr(VK_NULL_HANDLE, ...) /
 *     radv_GetInstanceProcAddr(VK_NULL_HANDLE, ...) ONLY (never via a non-NULL instance or
 *     vkGetDeviceProcAddr, so the Vulkan loader never passes a trampoline VkPhysicalDevice).
 *     VK_SUCCESS                      *pSupported is 1 when the winsys is WDDM2 with the BC250
 *                                     KMD contract, GPU progress fence writes are active, no IB
 *                                     dword cap is active, and the GPU generation is supported
 *                                     (GFX11-GFX11.5 by default; lab-only override for GFX10),
 *                                     else 0.
 *     VK_ERROR_INITIALIZATION_FAILED  physicalDevice or pSupported is NULL.
 *
 *   bc250SetQueuePipelineSync(queue, enable)
 *     Resolved via vkGetDeviceProcAddr or vk_icdGetInstanceProcAddr / radv_GetInstanceProcAddr.
 *     VK_SUCCESS                      updated the per-VkQueue inter-submit pipeline sync opt-in.
 *     VK_ERROR_INITIALIZATION_FAILED  queue is NULL or has no valid device/physical device.
 *     VK_ERROR_FEATURE_NOT_PRESENT    queue is not an unemulated GFX/COMPUTE queue or the device
 *                                     does not support inter-submit pipeline sync.
 */
#ifndef RADV_BC250_PIPELINE_SYNC_H
#define RADV_BC250_PIPELINE_SYNC_H

#include <stdint.h>
#include <vulkan/vulkan_core.h>

#ifdef __cplusplus
extern "C" {
#endif

#define BC250_PIPELINE_SYNC_SUPPORT_QUERY_NAME "bc250QueryPipelineSyncSupport"
#define BC250_SET_QUEUE_PIPELINE_SYNC_NAME     "bc250SetQueuePipelineSync"

typedef VkResult (VKAPI_PTR *PFN_bc250_query_pipeline_sync_support)(VkPhysicalDevice physical_device,
                                                                    uint32_t *pSupported);
typedef VkResult (VKAPI_PTR *PFN_bc250_set_queue_pipeline_sync)(VkQueue queue, VkBool32 enable);

#ifdef __cplusplus
}
#endif

#endif /* RADV_BC250_PIPELINE_SYNC_H */
