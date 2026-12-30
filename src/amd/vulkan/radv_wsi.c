/*
 * Copyright © 2016 Red Hat
 * based on intel anv code:
 * Copyright © 2015 Intel Corporation
 *
 * SPDX-License-Identifier: MIT
 */
/* Changes for Nagi (amdgpu-wddm): Copyright (c) 2026 D-Ogi. PolyForm Noncommercial License 1.0.0, see NOTICE. */

#include "radv_wsi.h"
#include "util/os_time.h"
#include "radv_buffer.h"
#include "radv_buffer_view.h"
#include "radv_device.h"
#include "radv_device_memory.h"
#include "radv_entrypoints.h"
#include "radv_physical_device.h"
#include "radv_queue.h"
#include "radv_shader.h"

#include "tools/radv_debug.h"
#include "wsi_common.h"
#include "wsi_common_entrypoints.h"

static VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
radv_wsi_proc_addr(VkPhysicalDevice physicalDevice, const char *pName)
{
   VK_FROM_HANDLE(radv_physical_device, pdev, physicalDevice);
   const struct radv_instance *instance = radv_physical_device_instance(pdev);
   return vk_instance_get_proc_addr_unchecked(&instance->vk, pName);
}

static void
radv_wsi_set_memory_ownership(VkDevice _device, VkDeviceMemory _mem, VkBool32 ownership)
{
   VK_FROM_HANDLE(radv_device, device, _device);
   VK_FROM_HANDLE(radv_device_memory, mem, _mem);

   device->ws->buffer_make_resident(device->ws, mem->bo, ownership);
}

static struct vk_queue *
radv_wsi_get_prime_blit_queue(VkDevice _device)
{
   VK_FROM_HANDLE(radv_device, device, _device);
   struct radv_physical_device *pdev = radv_device_physical(device);
   const struct radv_instance *instance = radv_physical_device_instance(pdev);

   simple_mtx_lock(&device->blit_queue_mtx);

   if (device->private_sdma_queue != VK_NULL_HANDLE) {
      simple_mtx_unlock(&device->blit_queue_mtx);
      return &device->private_sdma_queue->vk;
   }

   if (pdev->info.gfx_level >= GFX9 && !RADV_DEBUG(instance, NO_DMA_BLIT)) {

      uint32_t queue_family_index = pdev->num_queues;
      for (uint32_t i = 0; i < pdev->num_queues; i++) {
         if (pdev->vk_queue_to_radv[i] == RADV_QUEUE_TRANSFER) {
            queue_family_index = i;
            break;
         }
      }

      if (queue_family_index == pdev->num_queues) {
         assert(pdev->num_queues < RADV_MAX_QUEUE_FAMILIES);
         pdev->vk_queue_to_radv[pdev->num_queues++] = RADV_QUEUE_TRANSFER;
      }

      const VkDeviceQueueCreateInfo queue_create = {
         .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
         .queueFamilyIndex = queue_family_index,
         .queueCount = 1,
      };

      device->private_sdma_queue =
         vk_zalloc(&device->vk.alloc, sizeof(struct radv_queue), 8, VK_SYSTEM_ALLOCATION_SCOPE_DEVICE);
      if (!device->private_sdma_queue) {
         simple_mtx_unlock(&device->blit_queue_mtx);
         return NULL;
      }

      VkResult result = radv_queue_init(device, device->private_sdma_queue, 0, &queue_create, NULL);
      if (result == VK_SUCCESS) {
         simple_mtx_unlock(&device->blit_queue_mtx);
         return &device->private_sdma_queue->vk;
      } else {
         vk_free(&device->vk.alloc, device->private_sdma_queue);
         device->private_sdma_queue = VK_NULL_HANDLE;
      }
   }

   simple_mtx_unlock(&device->blit_queue_mtx);
   return NULL;
}

VkResult
radv_init_wsi(struct radv_physical_device *pdev)
{
   const struct radv_instance *instance = radv_physical_device_instance(pdev);

   bool sw = false;

   VkResult result =
      wsi_device_init(&pdev->wsi_device, radv_physical_device_to_handle(pdev), radv_wsi_proc_addr, &instance->vk.alloc,
                      pdev->wsi_master_fd, &pdev->drirc.options, &(struct wsi_device_options){.sw_device = sw});
   if (result != VK_SUCCESS)
      return result;

   pdev->wsi_device.supports_modifiers = pdev->info.is_amdgpu;
   /* The BC-250 compute family does not present (vkGetPhysicalDeviceSurfaceSupportKHR
    * answers VK_FALSE): the present route is tested from the graphics family only. */
   if (pdev->info.has_bc250_compute_node) {
      for (uint32_t i = 0; i < pdev->num_queues; i++) {
         if (pdev->vk_queue_to_radv[i] == RADV_QUEUE_COMPUTE)
            pdev->wsi_device.queue_supports_blit &= ~BITFIELD64_BIT(i);
      }
   }
#ifndef _WIN32
   pdev->wsi_device.set_memory_ownership = radv_wsi_set_memory_ownership;
   pdev->wsi_device.get_blit_queue = radv_wsi_get_prime_blit_queue;
#endif

   for (uint32_t i = 0; i < ARRAY_SIZE(pdev->wsi_device.supports_protected); i++) {
      pdev->wsi_device.supports_protected[i] = radv_tmz_enabled(pdev);
   }

   wsi_device_setup_syncobj_fd(&pdev->wsi_device, pdev->wsi_syncobj_fd);

   if (pdev->ws && pdev->ws->init_wsi)
      pdev->ws->init_wsi(pdev->ws, &pdev->wsi_device);

   pdev->vk.wsi_device = &pdev->wsi_device;

   return VK_SUCCESS;
}

void
radv_finish_wsi(struct radv_physical_device *pdev)
{
   const struct radv_instance *instance = radv_physical_device_instance(pdev);

   if (!pdev->vk.wsi_device)
      return;

   pdev->vk.wsi_device = NULL;
   wsi_device_finish(&pdev->wsi_device, &instance->vk.alloc);
}

/* BC250_MESH_TIMER: count presents (frames) for the per-frame estimate, then the
 * common WSI present. Off: a plain call through. */
VKAPI_ATTR VkResult VKAPI_CALL
radv_QueuePresentKHR(VkQueue _queue, const VkPresentInfoKHR *pPresentInfo)
{
   VK_FROM_HANDLE(radv_queue, queue, _queue);
   struct radv_device *device = radv_queue_device(queue);
   if (unlikely(device->bc250_timer.enabled))
      radv_bc250_timer_present(device, queue);
   /* RADV_BC250_SUBMIT_PROFILE is not ported: its counters live in the amdgpu winsys and in
    * vk_queue/vk_sync, which this port leaves alone (radv_bc250.c). */
   return wsi_QueuePresentKHR(_queue, pPresentInfo);
}
