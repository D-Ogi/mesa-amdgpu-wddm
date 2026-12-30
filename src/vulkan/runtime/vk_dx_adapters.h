/* Copyright (c) 2026 D-Ogi */
/* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
 *
 * The DirectX adapters a Vulkan instance enumerates (BD-331).
 */
#ifndef VK_DX_ADAPTERS_H
#define VK_DX_ADAPTERS_H

#include "vk_dxgi.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Calls func for each adapter of the instance and stops at the first result
 * that is not VK_SUCCESS.
 *
 * bound_luid NULL: every adapter that DXGI lists (vk_dxgi_adapter_foreach).
 * bound_luid set: only that adapter, described through D3DKMT
 * (vk_d3dkmt_describe_adapter), with a NULL adapter object. DXGI is not used,
 * so a DXGI factory that fails or lists no adapter in this process does not
 * hide the adapter. When the LUID cannot be described, the error is returned
 * and func is not called.
 */
VkResult vk_dx_adapter_foreach(const LUID *bound_luid, vk_dxgi_adapter_cb func,
                               void *user_data);

/* Fills info for the adapter of luid from D3DKMT: OpenAdapterFromLuid,
 * the PCI ids of physical adapter 0, the segment sizes and the adapter type,
 * then CloseAdapter. Returns VK_ERROR_INITIALIZATION_FAILED when the adapter
 * does not open or has no PCI ids, and writes one line to the amdgpu-wddm log.
 */
VkResult vk_d3dkmt_describe_adapter(LUID luid, struct vk_dx_adapter_info *info);

/* Calls func for each adapter that D3DKMTEnumAdapters2 lists and that has
 * PCI ids, described as vk_d3dkmt_describe_adapter does, with a NULL adapter
 * object. Stops at the first result that is not VK_SUCCESS. No COM and no
 * DXGI: a caller that runs inside a D3D or DXGI call of the application (a
 * Vulkan instance that a translation layer creates) cannot re-enter DXGI
 * through it. Returns VK_ERROR_INITIALIZATION_FAILED, with one line in the
 * amdgpu-wddm log, when the enumeration fails.
 */
VkResult vk_d3dkmt_adapter_foreach(vk_dxgi_adapter_cb func, void *user_data);

#ifdef __cplusplus
}
#endif

#endif /* VK_DX_ADAPTERS_H */
