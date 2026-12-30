/* Copyright (c) 2026 D-Ogi */
/* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
 *
 * The DirectX adapters a Vulkan instance enumerates (BD-331).
 *
 * An instance whose embedder already chose the adapter (a D3D12 or D3D11
 * user-mode driver that hosts the Vulkan driver) must not depend on DXGI in
 * the application's process: a DXGI factory can fail there, or list no
 * adapter of this vendor because a hook or a filter changed it. Such an
 * instance is bound to the adapter LUID, and the adapter is described from
 * the kernel through D3DKMT. Other instances keep the DXGI enumeration.
 */
#include "vk_dx_adapters.h"

#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "util/amdgpu_wddm_stdio.h"
#include "vk_wddm2_dispatch_table.h"

static NTSTATUS
query_adapter(D3DKMT_HANDLE adapter, KMTQUERYADAPTERINFOTYPE type, void *data, UINT size)
{
   D3DKMT_QUERYADAPTERINFO query = {
      .hAdapter = adapter,
      .Type = type,
      .pPrivateDriverData = data,
      .PrivateDriverDataSize = size,
   };
   return WDDM2_DISPATCH(QueryAdapterInfo(&query));
}

/* Fills info for the open adapter of luid. Returns the status of the PCI id
 * query, the one answer an adapter must give; the other queries are optional.
 */
static NTSTATUS
describe_open_adapter(D3DKMT_HANDLE adapter, LUID luid, struct vk_dx_adapter_info *info)
{
   memset(info, 0, sizeof(*info));
   info->adapter_luid = luid;
   /* The PCI ids and the nodes of a single-GPU adapter are those of its
    * physical adapter 0; DXGI's enumeration index is not a physical index. */
   info->physical_adapter_index = 0;

   D3DKMT_QUERY_DEVICE_IDS ids = {
      .PhysicalAdapterIndex = 0,
   };
   NTSTATUS status = query_adapter(adapter, KMTQAITYPE_PHYSICALADAPTERDEVICEIDS, &ids, sizeof(ids));
   if (!NT_SUCCESS(status))
      return status;
   info->vendor_id = ids.DeviceIds.VendorID;
   info->device_id = ids.DeviceIds.DeviceID;
   /* DXGI_ADAPTER_DESC::SubSysId packs the subsystem id over the subsystem vendor id. */
   info->subsys_id = (ids.DeviceIds.SubSystemID << 16) | (ids.DeviceIds.SubVendorID & 0xffff);
   info->revision = ids.DeviceIds.RevisionID;

   D3DKMT_SEGMENTSIZEINFO segments = {0};
   if (NT_SUCCESS(query_adapter(adapter, KMTQAITYPE_GETSEGMENTSIZE, &segments, sizeof(segments)))) {
      info->dedicated_video_memory = segments.DedicatedVideoMemorySize;
      info->dedicated_system_memory = segments.DedicatedSystemMemorySize;
      info->shared_system_memory = segments.SharedSystemMemorySize;
   }

   D3DKMT_ADAPTERTYPE type = {0};
   if (NT_SUCCESS(query_adapter(adapter, KMTQAITYPE_ADAPTERTYPE, &type, sizeof(type))))
      info->is_warp = type.SoftwareDevice != 0;

   snprintf(info->description, sizeof(info->description), "PCI %04x:%04x", info->vendor_id, info->device_id);
   return status;
}

static void
close_adapter(D3DKMT_HANDLE adapter)
{
   D3DKMT_CLOSEADAPTER close = {
      .hAdapter = adapter,
   };
   WDDM2_DISPATCH(CloseAdapter(&close));
}

VkResult
vk_d3dkmt_describe_adapter(LUID luid, struct vk_dx_adapter_info *info)
{
   memset(info, 0, sizeof(*info));

   D3DKMT_OPENADAPTERFROMLUID open_adapter = {
      .AdapterLuid = luid,
   };
   NTSTATUS status = WDDM2_DISPATCH(OpenAdapterFromLuid(&open_adapter));
   if (!NT_SUCCESS(status)) {
      amdgpu_wddm_log("vk_dx: adapter LUID 0x%08" PRIx32 ":0x%08" PRIx32 ": OpenAdapterFromLuid 0x%08" PRIx32 "\n",
                      (uint32_t)luid.HighPart, (uint32_t)luid.LowPart, (uint32_t)status);
      return VK_ERROR_INITIALIZATION_FAILED;
   }

   status = describe_open_adapter(open_adapter.hAdapter, luid, info);
   close_adapter(open_adapter.hAdapter);
   if (!NT_SUCCESS(status)) {
      amdgpu_wddm_log("vk_dx: adapter LUID 0x%08" PRIx32 ":0x%08" PRIx32 ": no PCI ids 0x%08" PRIx32 "\n",
                      (uint32_t)luid.HighPart, (uint32_t)luid.LowPart, (uint32_t)status);
      return VK_ERROR_INITIALIZATION_FAILED;
   }
   return VK_SUCCESS;
}

VkResult
vk_d3dkmt_adapter_foreach(vk_dxgi_adapter_cb func, void *user_data)
{
   /* The count first, then the list. An adapter that arrives between the two
    * calls makes the second one fail with STATUS_BUFFER_TOO_SMALL; one retry
    * covers it, and a second failure is a failed enumeration. */
   D3DKMT_ENUMADAPTERS2 enum_adapters = {0};
   D3DKMT_ADAPTERINFO *adapters = NULL;
   NTSTATUS status = STATUS_SUCCESS;
   for (unsigned attempt = 0; attempt < 2; attempt++) {
      free(adapters);
      adapters = NULL;
      enum_adapters.NumAdapters = 0;
      enum_adapters.pAdapters = NULL;
      status = WDDM2_DISPATCH(EnumAdapters2(&enum_adapters));
      if (!NT_SUCCESS(status) || !enum_adapters.NumAdapters)
         break;
      adapters = calloc(enum_adapters.NumAdapters, sizeof(*adapters));
      if (!adapters)
         return VK_ERROR_OUT_OF_HOST_MEMORY;
      enum_adapters.pAdapters = adapters;
      status = WDDM2_DISPATCH(EnumAdapters2(&enum_adapters));
      if (status != STATUS_BUFFER_TOO_SMALL)
         break;
   }
   if (!NT_SUCCESS(status)) {
      free(adapters);
      amdgpu_wddm_log("vk_dx: EnumAdapters2 0x%08" PRIx32 "\n", (uint32_t)status);
      return VK_ERROR_INITIALIZATION_FAILED;
   }

   /* Every adapter the list opened is closed, also after func stopped the
    * walk. An adapter without PCI ids (not a PCI device) is not offered. */
   VkResult result = VK_SUCCESS;
   for (UINT i = 0; adapters && i < enum_adapters.NumAdapters; i++) {
      struct vk_dx_adapter_info info;
      if (result == VK_SUCCESS &&
          NT_SUCCESS(describe_open_adapter(adapters[i].hAdapter, adapters[i].AdapterLuid, &info)))
         result = func(&info, NULL, user_data);
      close_adapter(adapters[i].hAdapter);
   }
   free(adapters);
   return result;
}

VkResult
vk_dx_adapter_foreach(const LUID *bound_luid, vk_dxgi_adapter_cb func, void *user_data)
{
   if (!bound_luid)
      return vk_dxgi_adapter_foreach(func, user_data);

   struct vk_dx_adapter_info info;
   VkResult result = vk_d3dkmt_describe_adapter(*bound_luid, &info);
   if (result != VK_SUCCESS)
      return result;

   return func(&info, NULL, user_data);
}
