/*
 * Copyright © 2016 Red Hat.
 * Copyright © 2016 Bas Nieuwenhuizen
 *
 * based in part on anv driver which is:
 * Copyright © 2015 Intel Corporation
 *
 * SPDX-License-Identifier: MIT
 */

#include "radv_device_memory.h"
#include "tools/radv_debug.h"
#include "tools/radv_rmv.h"
#include "radv_android.h"
#include "radv_bc250_history.h"
#include "radv_buffer.h"
#include "radv_entrypoints.h"
#include "radv_host_import.h"
#include "radv_image.h"

#include "vk_debug_utils.h"
#include "vk_log.h"

void
radv_free_memory(struct radv_device *device, const VkAllocationCallbacks *pAllocator, struct radv_device_memory *mem)
{
   if (mem == NULL)
      return;

   if (mem->bo) {
      radv_va_validation_update_page(device, radv_buffer_get_va(mem->bo), mem->alloc_size, false);

      if (device->overallocation_disallowed) {
         mtx_lock(&device->overallocation_mutex);
         device->allocated_memory_size[mem->heap_index] -= mem->alloc_size;
         mtx_unlock(&device->overallocation_mutex);
      }

      device->ws->buffer_make_resident(device->ws, mem->bo, false);
      radv_bo_destroy(device, &mem->vk.base, mem->bo);
      mem->bo = NULL;
   }

   radv_rmv_log_resource_destroy(device, (uint64_t)radv_device_memory_to_handle(mem));
   vk_device_memory_destroy(&device->vk, pAllocator, &mem->vk);
}

VkResult
radv_alloc_memory(struct radv_device *device, const VkMemoryAllocateInfo *pAllocateInfo,
                  const VkAllocationCallbacks *pAllocator, VkDeviceMemory *pMem, bool is_internal)
{
   const struct radv_physical_device *pdev = radv_device_physical(device);
   struct radv_device_memory *mem;
   VkResult result;
   enum radeon_bo_domain domain;
   uint32_t flags = 0;

   assert(pAllocateInfo->sType == VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO);

   const VkImportMemoryFdInfoKHR *fd_import_info =
      vk_find_struct_const(pAllocateInfo->pNext, IMPORT_MEMORY_FD_INFO_KHR);
   const VkImportMemoryWin32HandleInfoKHR *win32_import_info =
      vk_find_struct_const(pAllocateInfo->pNext, IMPORT_MEMORY_WIN32_HANDLE_INFO_KHR);
   const VkMemoryDedicatedAllocateInfo *dedicate_info =
      vk_find_struct_const(pAllocateInfo->pNext, MEMORY_DEDICATED_ALLOCATE_INFO);
   const VkExportMemoryAllocateInfo *export_info =
      vk_find_struct_const(pAllocateInfo->pNext, EXPORT_MEMORY_ALLOCATE_INFO);
   const struct VkImportAndroidHardwareBufferInfoANDROID *ahb_import_info =
      vk_find_struct_const(pAllocateInfo->pNext, IMPORT_ANDROID_HARDWARE_BUFFER_INFO_ANDROID);

   const struct wsi_memory_allocate_info *wsi_info =
      vk_find_struct_const(pAllocateInfo->pNext, WSI_MEMORY_ALLOCATE_INFO_MESA);

   const struct bc250_history_buffer_memory_info *history_info = NULL;
   unsigned history_info_count = 0;
   for (const VkBaseInStructure *ext = (const VkBaseInStructure *)pAllocateInfo->pNext; ext; ext = ext->pNext) {
      if ((uint32_t)ext->sType == BC250_HISTORY_BUFFER_MEMORY_STYPE) {
         history_info = (const struct bc250_history_buffer_memory_info *)ext;
         history_info_count++;
      }
   }
   if (history_info_count > 1 ||
       (history_info &&
        (history_info->version != BC250_HISTORY_BUFFER_MEMORY_VERSION ||
         history_info->size != sizeof(*history_info)))) {
      return vk_error(device, VK_ERROR_INITIALIZATION_FAILED);
   }
   if (history_info &&
       (!device->ws->supports_wddm2_history_buffer || radv_device_physical(device)->info.gfx_level < GFX10))
      return vk_error(device, VK_ERROR_FEATURE_NOT_PRESENT);

   if (pAllocateInfo->allocationSize == 0 && !ahb_import_info &&
       !(export_info &&
         (export_info->handleTypes & VK_EXTERNAL_MEMORY_HANDLE_TYPE_ANDROID_HARDWARE_BUFFER_BIT_ANDROID))) {
      /* Apparently, this is allowed */
      *pMem = VK_NULL_HANDLE;
      return VK_SUCCESS;
   }

   mem = vk_device_memory_create(&device->vk, pAllocateInfo, pAllocator, sizeof(*mem));
   if (mem == NULL)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   if (dedicate_info) {
      mem->image = radv_image_from_handle(dedicate_info->image);
      mem->buffer = radv_buffer_from_handle(dedicate_info->buffer);
   } else {
      mem->image = NULL;
      mem->buffer = NULL;
   }

   if (wsi_info) {
      /* Even if the WSI is managing implicit-sync fencing on the dma-buf with
       * dma-buf fence import/export, RADEON_FLAG_IMPLICIT_SYNC also controls
       * whether other users of the BO (such as an X server using an
       * implicit-syncing GL driver for rendering) will respect the BO's
       * implicit sync.
       */
      if (wsi_info->implicit_sync || wsi_info->dma_buf_sync_file)
         flags |= RADEON_FLAG_IMPLICIT_SYNC;

      /* Mark the linear prime buffer (aka the destination of the prime blit
       * as uncached.
       */
      if (mem->buffer)
         flags |= RADEON_FLAG_GL2_BYPASS;
   }

   float priority_float = 0.5;
   const struct VkMemoryPriorityAllocateInfoEXT *priority_ext =
      vk_find_struct_const(pAllocateInfo->pNext, MEMORY_PRIORITY_ALLOCATE_INFO_EXT);
   if (priority_ext)
      priority_float = priority_ext->priority;

   uint64_t replay_address = 0;
   const VkMemoryOpaqueCaptureAddressAllocateInfo *replay_info =
      vk_find_struct_const(pAllocateInfo->pNext, MEMORY_OPAQUE_CAPTURE_ADDRESS_ALLOCATE_INFO);
   if (replay_info && replay_info->opaqueCaptureAddress)
      replay_address = replay_info->opaqueCaptureAddress;

   unsigned priority =
      MIN2(RADV_BO_PRIORITY_APPLICATION_MAX - 1, (int)(priority_float * RADV_BO_PRIORITY_APPLICATION_MAX));

   /* BD-038, BD-039: what may come with a host import, and no Win32 import in hosted mode. */
   struct radv_host_import_request host={0};
   result=radv_host_import_parse(pAllocateInfo,device->vk.bc250_host.dispatch!=NULL,&host);
   if (result!=VK_SUCCESS) { result=vk_errorf(device,result,"%s",host.refused); goto fail; }
   const struct bc250_host_import *host_import=host.import;
   if (history_info &&
       (host_import || mem->vk.ahardware_buffer || fd_import_info || win32_import_info || mem->vk.host_ptr ||
        mem->vk.export_handle_types || wsi_info)) {
      result = vk_error(device, VK_ERROR_FEATURE_NOT_PRESENT);
      goto fail;
   }
   if (host_import) {
      if (!device->ws->buffer_from_hosted) { result=VK_ERROR_INVALID_EXTERNAL_HANDLE; goto fail; }
      result=device->ws->buffer_from_hosted(device->ws,host_import->identity,host_import->allocation,
                                           host.flags,host_import->va,host_import->size,&mem->bo);
      if (result!=VK_SUCCESS) goto fail;
   } else if (mem->vk.ahardware_buffer) {
      result = radv_import_ahb_memory(device, mem, priority);
      if (result != VK_SUCCESS)
         goto fail;
   } else if (fd_import_info || win32_import_info) {
      if (fd_import_info) {
         assert(fd_import_info->handleType == VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT ||
                fd_import_info->handleType == VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT);
         flags |= pdev->memory_flags[pAllocateInfo->memoryTypeIndex];

         result = radv_bo_from_fd(device, fd_import_info->fd, flags, priority, mem, NULL);
         if (result != VK_SUCCESS) {
            goto fail;
         }

         /* TODO: Remove this in a few Mesa releases, once clients without modifiers support on GFX6-8
          * (Mesa < 26.3) are no longer common.
          */
         if (mem->image && mem->image->plane_count == 1 && !vk_format_is_depth_or_stencil(mem->image->vk.format) &&
             mem->image->vk.samples == 1 && mem->image->vk.tiling != VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT) {
            struct radeon_bo_metadata metadata;
            device->ws->buffer_get_metadata(device->ws, mem->bo, &metadata);

            struct radv_image_create_info create_info = {.no_metadata_planes = true, .bo_metadata = &metadata};

            /* This gives a basic ability to import radeonsi images
             * that don't have DCC. This is not guaranteed by any
             * spec and can be removed after we support modifiers. */
            result = radv_image_create_layout(device, create_info, NULL, NULL, mem->image);
            if (result != VK_SUCCESS) {
               goto fail;
            }
         }
      } else {
         assert(win32_import_info->handleType == VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_BIT_KHR ||
                win32_import_info->handleType == VK_EXTERNAL_MEMORY_HANDLE_TYPE_D3D12_RESOURCE_BIT_KHR);
         result = radv_bo_from_handle(device, win32_import_info->handle, priority, mem, NULL);
         if (result != VK_SUCCESS) {
            goto fail;
         }
         /* Vulkan Win32 import retains the payload, not ownership of the NT
          * handle. The importing application remains responsible for closing it.
          */

         /* A dedicated allocation names the image that aliases this resource, so the layout the
          * exporting side recorded for the allocation can be applied to it here, and the import
          * refused when the two cannot be made to agree.
          */
         if (mem->image && device->ws->buffer_get_metadata) {
            struct radeon_bo_metadata md;

            memset(&md, 0, sizeof(md));
            device->ws->buffer_get_metadata(device->ws, mem->bo, &md);
            /* A dedicated allocation holds this image alone, so the image starts at offset 0. */
            result = radv_image_apply_shared_layout(device, mem->image, &md, mem->bo->size, 0, "dedicated");
            if (result != VK_SUCCESS)
               goto fail;
         }

         /* An imported scan-out/primary surface (e.g. DXGI swapchain backbuffer in WSI Stage 1B)
          * must report its KMT allocation in D3DKMT_SUBMITCOMMAND::WrittenPrimaries[] whenever
          * Vulkan writes to it so WDDM2 VidSch / DWM synchronize flips against our copy submits.
          */
         if (mem->image &&
             (mem->image->planes[0].surface.flags & RADEON_SURF_SCANOUT) &&
             device->ws->buffer_mark_primary) {
            result = device->ws->buffer_mark_primary(device->ws, mem->bo);
            if (result != VK_SUCCESS)
               goto fail;
         }
      }
   } else if (mem->vk.host_ptr) {
      result = radv_bo_from_ptr(device, mem->vk.host_ptr, pAllocateInfo->allocationSize, priority, mem);
      if (result != VK_SUCCESS)
         goto fail;
   } else {
      uint64_t alloc_size = align64(pAllocateInfo->allocationSize, 4096);
      uint32_t heap_index;

      heap_index = pdev->memory_properties.memoryTypes[pAllocateInfo->memoryTypeIndex].heapIndex;
      domain = pdev->memory_domains[pAllocateInfo->memoryTypeIndex];
      flags |= pdev->memory_flags[pAllocateInfo->memoryTypeIndex];

      if (history_info) {
         const VkMemoryPropertyFlags mem_props =
            pdev->memory_properties.memoryTypes[pAllocateInfo->memoryTypeIndex].propertyFlags;
         if (!(mem_props & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) || (flags & RADEON_FLAG_NO_CPU_ACCESS)) {
            result = vk_error(device, VK_ERROR_FEATURE_NOT_PRESENT);
            goto fail;
         }
         domain = RADEON_DOMAIN_GTT;
         flags = (flags & ~(RADEON_FLAG_NO_CPU_ACCESS | RADEON_FLAG_GTT_WC)) | RADEON_FLAG_CPU_ACCESS |
                 RADEON_FLAG_NO_INTERPROCESS_SHARING | RADEON_FLAG_WDDM2_HISTORY_BUFFER;
      }

      if (mem->vk.export_handle_types) {
         /* Setting RADEON_FLAG_GTT_WC in case the bo is spilled to GTT.  This is important when the
          * foreign queue is the display engine of iGPU.  The carveout of iGPU can be tiny and the
          * kernel driver refuses to spill without the flag.
          *
          * This covers any external memory user, including WSI.
          */
         if (domain == RADEON_DOMAIN_VRAM)
            flags |= RADEON_FLAG_GTT_WC;
      } else {
         /* neither export nor import */
         flags |= RADEON_FLAG_NO_INTERPROCESS_SHARING | RADEON_FLAG_PREFER_LOCAL_BO;
      }

      if (mem->vk.alloc_flags & VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT)
         flags |= RADEON_FLAG_REPLAYABLE;

      /* Only apply the workaround for BOs created by the application, not by the driver. */
      if (pdev->drirc.debug.wait_for_vm_map_updates) {
         if (pdev->info.is_virtio) {
            fprintf(stderr, "radv: Waiting for VM MAP updates isn't supported on virtio.\n");
         } else {
            flags |= RADEON_FLAG_VM_UPDATE_WAIT;
         }
      }

      /* On GFX12, DCC is transparent to the userspace driver and PTE.DCC is
       * set per buffer allocation. Only VRAM can have DCC. When the kernel
       * moves a buffer from VRAM->GTT it decompresses. When the kernel moves
       * it from GTT->VRAM it recompresses but only if WRITE_COMPRESS_DISABLE=0
       * (see DCC tiling flags).
       */
      if (pdev->info.gfx_level >= GFX12 && pdev->info.gfx12_supports_dcc_write_compress_disable &&
          domain == RADEON_DOMAIN_VRAM && (flags & RADEON_FLAG_NO_CPU_ACCESS) && !radv_is_dcc_disabled(pdev) &&
          (!mem->image || mem->image->planes[0].surface.u.gfx9.gfx12_enable_dcc)) {
         flags |= RADEON_FLAG_GFX12_ALLOW_DCC;
      }

      if (device->overallocation_disallowed) {
         uint64_t total_size = pdev->memory_properties.memoryHeaps[heap_index].size;

         mtx_lock(&device->overallocation_mutex);
         if (device->allocated_memory_size[heap_index] + alloc_size > total_size) {
            mtx_unlock(&device->overallocation_mutex);
            result = VK_ERROR_OUT_OF_DEVICE_MEMORY;
            goto fail;
         }
         device->allocated_memory_size[heap_index] += alloc_size;
         mtx_unlock(&device->overallocation_mutex);
      }

      result = radv_bo_create_for_image(device, &mem->vk.base, alloc_size, pdev->info.max_alignment, domain, flags,
                                        priority, replay_address, is_internal, mem->image, &mem->bo);

      if (result != VK_SUCCESS) {
         if (device->overallocation_disallowed) {
            mtx_lock(&device->overallocation_mutex);
            device->allocated_memory_size[heap_index] -= alloc_size;
            mtx_unlock(&device->overallocation_mutex);
         }
         goto fail;
      }

      mem->heap_index = heap_index;
      mem->alloc_size = alloc_size;

      if (flags & RADEON_FLAG_GFX12_ALLOW_DCC) {
         if (mem->image) {
            /* Set BO metadata (including DCC tiling flags) for dedicated
             * allocations because compressed writes are enabled and the kernel
             * requires a DCC view for recompression.
             */
            if (!radv_image_bo_set_metadata(device, mem->image, mem->bo)) {
               result = VK_ERROR_OUT_OF_HOST_MEMORY;
               goto fail;
            }
         } else {
            /* Otherwise, disable compressed writes to prevent recompression
             * when the BO is moved back to VRAM because it's not yet possible
             * to set DCC tiling flags per range for suballocations. The only
             * problem is that we will loose DCC after migration but that
             * should happen rarely.
             */
            struct radeon_bo_metadata md = {0};

            /* dcc_write_compress_disable acts like dcc_data_format=0 but it's more explicit. */
            md.u.gfx12.dcc_write_compress_disable = true;

            if (!device->ws->buffer_set_metadata(device->ws, mem->bo, &md)) {
               result = VK_ERROR_OUT_OF_HOST_MEMORY;
               goto fail;
            }
         }
      }

      radv_va_validation_update_page(device, radv_buffer_get_va(mem->bo), alloc_size, true);
   }

   if (!wsi_info) {
      result = device->ws->buffer_make_resident(device->ws, mem->bo, true);
      if (result != VK_SUCCESS)
         goto fail;
   }

   *pMem = radv_device_memory_to_handle(mem);
   radv_rmv_log_heap_create(device, *pMem, is_internal, mem->vk.alloc_flags);

   vk_device_memory_report_emit(&device->vk, result, /* is_alloc */ true, mem->vk.import_handle_type != 0,
                                result == VK_SUCCESS ? mem->bo->obj_id : 0, result == VK_SUCCESS ? mem->bo->size : 0,
                                VK_OBJECT_TYPE_DEVICE_MEMORY, (uintptr_t)mem, mem->heap_index);

   if (fd_import_info)
      close(fd_import_info->fd);

   return VK_SUCCESS;

fail:
   vk_device_memory_report_emit(&device->vk, result, /* is_alloc */ true, mem->vk.import_handle_type != 0,
                                0 /* obj_id */, 0 /* obj_size */, VK_OBJECT_TYPE_DEVICE_MEMORY, (uintptr_t)mem,
                                mem->heap_index);
   radv_free_memory(device, pAllocator, mem);
   return result;
}

/* RADV_BC250_TRACE_MEM=1: log application memory allocations of 64 MiB or more and every failed
 * allocation to stderr (diagnostics for games that report running out of video memory). */
static bool
radv_bc250_trace_mem(void)
{
   static int enabled = -1;
   if (enabled < 0)
      enabled = BC250_ENV_BOOL(RADV_BC250_TRACE_MEM, false);
   return enabled;
}

VKAPI_ATTR VkResult VKAPI_CALL
radv_AllocateMemory(VkDevice _device, const VkMemoryAllocateInfo *pAllocateInfo,
                    const VkAllocationCallbacks *pAllocator, VkDeviceMemory *pMem)
{
   VK_FROM_HANDLE(radv_device, device, _device);
   VkResult result = radv_alloc_memory(device, pAllocateInfo, pAllocator, pMem, false);

   if (unlikely(radv_bc250_trace_mem()) &&
       (result != VK_SUCCESS || pAllocateInfo->allocationSize >= (64ull << 20))) {
      const struct radv_physical_device *pdev = radv_device_physical(device);
      const uint32_t type = pAllocateInfo->memoryTypeIndex;
      const bool valid_type = type < pdev->memory_properties.memoryTypeCount;
      const VkMemoryDedicatedAllocateInfo *dedicated =
         vk_find_struct_const(pAllocateInfo->pNext, MEMORY_DEDICATED_ALLOCATE_INFO);
      fprintf(stderr,
              "BC250 MEM alloc size=%.1fMiB type=%u heap=%d domain=0x%x flags=0x%x typeflags=0x%x dedicated=%s "
              "overalloc_disallowed=%d result=%d\n",
              pAllocateInfo->allocationSize / 1048576.0, type,
              valid_type ? (int)pdev->memory_properties.memoryTypes[type].heapIndex : -1,
              valid_type ? pdev->memory_domains[type] : 0, valid_type ? pdev->memory_flags[type] : 0,
              valid_type ? pdev->memory_properties.memoryTypes[type].propertyFlags : 0,
              dedicated ? (dedicated->image ? "image" : (dedicated->buffer ? "buffer" : "none")) : "none",
              device->overallocation_disallowed, result);
   }
   return result;
}

VKAPI_ATTR void VKAPI_CALL
radv_FreeMemory(VkDevice _device, VkDeviceMemory _mem, const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(radv_device, device, _device);
   VK_FROM_HANDLE(radv_device_memory, mem, _mem);

   if (mem)
      vk_device_memory_report_emit(&device->vk, VK_SUCCESS, /* is_alloc */ false, mem->vk.import_handle_type != 0,
                                   mem->bo->obj_id, mem->bo->size, VK_OBJECT_TYPE_DEVICE_MEMORY, (uintptr_t)mem,
                                   mem->heap_index);

   radv_free_memory(device, pAllocator, mem);
}

VKAPI_ATTR VkResult VKAPI_CALL
radv_MapMemory2(VkDevice _device, const VkMemoryMapInfo *pMemoryMapInfo, void **ppData)
{
   VK_FROM_HANDLE(radv_device, device, _device);
   VK_FROM_HANDLE(radv_device_memory, mem, pMemoryMapInfo->memory);
   void *fixed_address = NULL;
   bool use_fixed_address = false;

   if (pMemoryMapInfo->flags & VK_MEMORY_MAP_PLACED_BIT_EXT) {
      const VkMemoryMapPlacedInfoEXT *placed_info =
         vk_find_struct_const(pMemoryMapInfo->pNext, MEMORY_MAP_PLACED_INFO_EXT);
      if (placed_info) {
         fixed_address = placed_info->pPlacedAddress;
         use_fixed_address = true;
      }
   }

   if (mem->vk.host_ptr)
      *ppData = mem->vk.host_ptr;
   else
      *ppData = device->ws->buffer_map(device->ws, mem->bo, use_fixed_address, fixed_address);

   if (*ppData) {
      vk_rmv_log_cpu_map(&device->vk, radv_buffer_get_va(mem->bo), false);
      *ppData = (uint8_t *)*ppData + pMemoryMapInfo->offset;
      return VK_SUCCESS;
   }

   return vk_error(device, VK_ERROR_MEMORY_MAP_FAILED);
}

VKAPI_ATTR VkResult VKAPI_CALL
radv_UnmapMemory2(VkDevice _device, const VkMemoryUnmapInfo *pMemoryUnmapInfo)
{
   VK_FROM_HANDLE(radv_device, device, _device);
   VK_FROM_HANDLE(radv_device_memory, mem, pMemoryUnmapInfo->memory);

   vk_rmv_log_cpu_map(&device->vk, radv_buffer_get_va(mem->bo), true);
   if (mem->vk.host_ptr == NULL) {
      if (!device->ws->buffer_unmap(device->ws, mem->bo, (pMemoryUnmapInfo->flags & VK_MEMORY_UNMAP_RESERVE_BIT_EXT)))
         return vk_error(device, VK_ERROR_MEMORY_MAP_FAILED);
   }

   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
radv_FlushMappedMemoryRanges(VkDevice _device, uint32_t memoryRangeCount, const VkMappedMemoryRange *pMemoryRanges)
{
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
radv_InvalidateMappedMemoryRanges(VkDevice _device, uint32_t memoryRangeCount, const VkMappedMemoryRange *pMemoryRanges)
{
   return VK_SUCCESS;
}

VKAPI_ATTR uint64_t VKAPI_CALL
radv_GetDeviceMemoryOpaqueCaptureAddress(VkDevice device, const VkDeviceMemoryOpaqueCaptureAddressInfo *pInfo)
{
   VK_FROM_HANDLE(radv_device_memory, mem, pInfo->memory);
   return radv_buffer_get_va(mem->bo);
}

VKAPI_ATTR void VKAPI_CALL
radv_GetDeviceMemoryCommitment(VkDevice device, VkDeviceMemory memory, VkDeviceSize *pCommittedMemoryInBytes)
{
   *pCommittedMemoryInBytes = 0;
}
