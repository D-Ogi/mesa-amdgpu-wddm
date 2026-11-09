/* SPDX-License-Identifier: MIT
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

   VkResult result = VK_SUCCESS;
   info->adapter_luid = luid;
   /* The PCI ids and the nodes of a single-GPU adapter are those of its
    * physical adapter 0; DXGI's enumeration index is not a physical index. */
   info->physical_adapter_index = 0;

   D3DKMT_QUERY_DEVICE_IDS ids = {
      .PhysicalAdapterIndex = 0,
   };
   status = query_adapter(open_adapter.hAdapter, KMTQAITYPE_PHYSICALADAPTERDEVICEIDS, &ids, sizeof(ids));
   if (NT_SUCCESS(status)) {
      info->vendor_id = ids.DeviceIds.VendorID;
      info->device_id = ids.DeviceIds.DeviceID;
      /* DXGI_ADAPTER_DESC::SubSysId packs the subsystem id over the subsystem vendor id. */
      info->subsys_id = (ids.DeviceIds.SubSystemID << 16) | (ids.DeviceIds.SubVendorID & 0xffff);
      info->revision = ids.DeviceIds.RevisionID;
   } else {
      amdgpu_wddm_log("vk_dx: adapter LUID 0x%08" PRIx32 ":0x%08" PRIx32 ": no PCI ids 0x%08" PRIx32 "\n",
                      (uint32_t)luid.HighPart, (uint32_t)luid.LowPart, (uint32_t)status);
      result = VK_ERROR_INITIALIZATION_FAILED;
   }

   if (result == VK_SUCCESS) {
      D3DKMT_SEGMENTSIZEINFO segments = {0};
      if (NT_SUCCESS(query_adapter(open_adapter.hAdapter, KMTQAITYPE_GETSEGMENTSIZE, &segments,
                                   sizeof(segments)))) {
         info->dedicated_video_memory = segments.DedicatedVideoMemorySize;
         info->dedicated_system_memory = segments.DedicatedSystemMemorySize;
         info->shared_system_memory = segments.SharedSystemMemorySize;
      }

      D3DKMT_ADAPTERTYPE type = {0};
      if (NT_SUCCESS(query_adapter(open_adapter.hAdapter, KMTQAITYPE_ADAPTERTYPE, &type, sizeof(type))))
         info->is_warp = type.SoftwareDevice != 0;

      snprintf(info->description, sizeof(info->description), "PCI %04x:%04x", info->vendor_id, info->device_id);
   }

   D3DKMT_CLOSEADAPTER close_adapter = {
      .hAdapter = open_adapter.hAdapter,
   };
   WDDM2_DISPATCH(CloseAdapter(&close_adapter));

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
