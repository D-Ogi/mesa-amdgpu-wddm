/* Copyright (c) 2026 D-Ogi */
/* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
 * Private hosted-driver contract (BD-500): GPU-general external suspend/resume of
 * pipeline-statistics queries around caller-owned internal meta dispatches/draws.
 */
#ifndef RADV_PIPELINE_QUERY_SUSPEND_H
#define RADV_PIPELINE_QUERY_SUSPEND_H

#include <stdint.h>
#include <vulkan/vulkan_core.h>

#ifdef __cplusplus
extern "C" {
#endif

#define BC250_PIPELINE_QUERY_SUSPEND_QUERY_NAME  "vkGetPipelineQuerySuspendProcsBC250"
#define BC250_PIPELINE_QUERY_SUSPEND_ABI_VERSION 1u

typedef void(VKAPI_PTR *PFN_bc250_cmd_set_pipeline_query_suspended)(VkCommandBuffer commandBuffer, VkBool32 suspended);

typedef struct Bc250PipelineQuerySuspendProcs {
   uint32_t abi_version;
   uint32_t reserved;
   PFN_bc250_cmd_set_pipeline_query_suspended cmd_set_pipeline_query_suspended;
} Bc250PipelineQuerySuspendProcs;

typedef VkBool32(VKAPI_PTR *PFN_bc250_get_pipeline_query_suspend_procs)(VkDevice device,
                                                                        Bc250PipelineQuerySuspendProcs *out_procs);

VKAPI_ATTR void VKAPI_CALL radv_bc250_cmd_set_pipeline_query_suspended(VkCommandBuffer commandBuffer,
                                                                       VkBool32 suspended);

VKAPI_ATTR VkBool32 VKAPI_CALL radv_bc250_get_pipeline_query_suspend_procs(VkDevice device,
                                                                           Bc250PipelineQuerySuspendProcs *out_procs);

#ifdef __cplusplus
}
#endif

#endif /* RADV_PIPELINE_QUERY_SUSPEND_H */
