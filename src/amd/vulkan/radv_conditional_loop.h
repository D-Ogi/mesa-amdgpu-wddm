/* Copyright (c) 2026 D-Ogi */
/* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 */
#ifndef RADV_CONDITIONAL_LOOP_H
#define RADV_CONDITIONAL_LOOP_H

#include <stdint.h>
#include <vulkan/vulkan_core.h>

#ifdef __cplusplus
extern "C" {
#endif

#define VK_AMDGPU_CONDITIONAL_LOOP_SPEC_VERSION   1u
#define VK_AMDGPU_CONDITIONAL_LOOP_EXTENSION_NAME "VK_AMDGPU_conditional_loop"

#define VK_AMDGPU_CMD_BEGIN_CONDITIONAL_LOOP_NAME "vkCmdBeginConditionalLoopAMDGPU"
#define VK_AMDGPU_CMD_END_CONDITIONAL_LOOP_NAME   "vkCmdEndConditionalLoopAMDGPU"

#define VK_AMDGPU_CONDITIONAL_LOOP_IB_HDR         0xC0023F00u /* PKT3(PKT3_INDIRECT_BUFFER, 2, 0) */
#define VK_AMDGPU_CONDITIONAL_LOOP_IB_CHAIN_VALID 0x00900000u /* S_3F3_CHAIN(1) | S_3F3_VALID(1) */

/*
 * Private RADV GPU-driven PM4 conditional loop extension.
 *
 * The recorded command stream stays strictly read-only. The loop body ends with a
 * constant CHAIN=1 INDIRECT_BUFFER jump to caller-owned writable memory at trailerVa:
 *   - trailerVa must be non-zero, 32-byte aligned (matching GFX/Compute 32-byte IB
 *     start alignment), and must not wrap the 64-bit address space over maxTrailerBytes.
 *   - maxTrailerBytes is the caller buffer capacity in bytes and must be >= 32 (8-dword
 *     IB, matching GFX/MEC 8-dw IB padding):
 *       offset  0..15: 4-dword PKT3_NOP prefix (written by RADV before loop entry)
 *       offset 16..31: 4-dword PKT3_INDIRECT_BUFFER(target_va, target_cdw | CHAIN | VALID)
 *
 * Caller precondition: trailerVa is a raw GPU virtual address; live writable buffer
 * backing, residency, and lifetime through command-buffer completion are owned by the
 * caller. RADV validates alignment, minimum capacity, and 64-bit range wrap, not BO
 * ownership.
 *
 * Before entering the loop body, RADV emits an unpredicated CP WRITE_DATA that seeds
 * trailerVa with CHAIN(exitVa, exitCdw). If VK_EXT_conditional_rendering predicates off
 * the loop body dispatches, the loop exits cleanly on iteration 0 without hanging.
 *
 * Secondary command execution (vkCmdExecuteCommands), render passes, nested loops, and
 * vkEndCommandBuffer are disallowed while a conditional loop is active.
 */
typedef void (VKAPI_PTR *PFN_vkCmdBeginConditionalLoopAMDGPU)(VkCommandBuffer commandBuffer,
                                                              VkDeviceAddress trailerVa,
                                                              uint32_t maxTrailerBytes);

typedef void (VKAPI_PTR *PFN_vkCmdEndConditionalLoopAMDGPU)(VkCommandBuffer commandBuffer,
                                                            VkDeviceAddress *pLoopVaOut,
                                                            uint32_t *pLoopCdwOut,
                                                            VkDeviceAddress *pExitVaOut,
                                                            uint32_t *pExitCdwOut);

#ifdef __cplusplus
}
#endif

#endif /* RADV_CONDITIONAL_LOOP_H */
