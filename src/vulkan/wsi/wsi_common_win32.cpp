/*
 * Copyright © 2015 Intel Corporation
 *
 * Permission is hereby granted, free of charge, to any person obtaining a
 * copy of this software and associated documentation files (the "Software"),
 * to deal in the Software without restriction, including without limitation
 * the rights to use, copy, modify, merge, publish, distribute, sublicense,
 * and/or sell copies of the Software, and to permit persons to whom the
 * Software is furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice (including the next
 * paragraph) shall be included in all copies or substantial portions of the
 * Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL
 * THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
 * FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS
 * IN THE SOFTWARE.
 */

#include <assert.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>

#include "util/cnd_monotonic.h"
#include "util/timespec.h"
#include "util/u_thread.h"
#include "vk_format.h"
#include "vk_instance.h"
#include "vk_physical_device.h"
#include "vk_util.h"
#include "wsi_common_entrypoints.h"
#include "wsi_common_private.h"

#include <dxgi1_4.h>
#include "util/u_win32_library.h"
#include <directx/d3d12.h>
#include <dxguids/dxguids.h>

#include <dcomp.h>
#include <dwmapi.h>

#if defined(__GNUC__)
#pragma GCC diagnostic ignored "-Wint-to-pointer-cast"      // warning: cast to pointer from integer of different size
#endif

struct wsi_win32;

struct wsi_win32 {
   struct wsi_interface                     base;

   struct wsi_device *wsi;

   const VkAllocationCallbacks *alloc;
   VkPhysicalDevice physical_device;
   struct {
      IDXGIFactory4 *factory;
      IDCompositionDevice *dcomp;
   } dxgi;
};

enum wsi_win32_image_state {
   WSI_IMAGE_IDLE,
   WSI_IMAGE_DRAWING,
   WSI_IMAGE_QUEUED,
};

struct wsi_win32_image {
   struct wsi_image base;
   enum wsi_win32_image_state state;
   struct wsi_win32_swapchain *chain;
   struct {
      ID3D12Resource *swapchain_res;
      ID3D12Resource *blit_res;
      ID3D12CommandAllocator *cmd_alloc;
      ID3D12GraphicsCommandList *cmd_list;
   } dxgi;
   struct {
      HBITMAP bmp;
      int bmp_row_pitch;
      void *ppvBits;
   } sw;
};

struct wsi_win32_surface {
   VkIcdSurfaceWin32 base;

   /* The first time a swapchain is created against this surface, a DComp
    * target/visual will be created for it and that swapchain will be bound.
    * When a new swapchain is created, we delay changing the visual's content
    * until that swapchain has completed its first present once, otherwise the
    * window will flash white. When the currently-bound swapchain is destroyed,
    * the visual's content is unset.
    */
   IDCompositionTarget *target;
   IDCompositionVisual *visual;
   struct wsi_win32_swapchain *current_swapchain;
};

struct wsi_win32_swapchain {
   struct wsi_swapchain         base;
   IDXGISwapChain3            *dxgi;
   struct wsi_win32           *wsi;
   wsi_win32_surface          *surface;
   uint32_t                   next_cpu_image;
   mtx_t                      acquire_mutex;
   struct u_cnd_monotonic     acquire_cond;
   uint64_t                     flip_sequence;
   uint64_t                     completed_present_id;
   VkResult                     status;
   VkExtent2D                 extent;
   HWND wnd;
   VkFormat format;
   bool retired;
   ID3D12Fence              **d3d12_blit_fences;
   /* The frame rate limit of the per-application settings (wsi_win32_present_policy.h): the
    * release time of the previous frame (QueryPerformanceCounter ticks) and the waitable timer
    * (NULL until the first wait, or when none could be made).
    */
   uint64_t                   limit_last;
   HANDLE                     limit_timer;
   bool                       limit_timer_tried;
   struct wsi_win32_image     images[0];
};

VKAPI_ATTR VkBool32 VKAPI_CALL
wsi_GetPhysicalDeviceWin32PresentationSupportKHR(VkPhysicalDevice physicalDevice,
                                                 uint32_t queueFamilyIndex)
{
   VK_FROM_HANDLE(vk_physical_device, pdevice, physicalDevice);
   struct wsi_device *wsi_device = pdevice->wsi_device;
   return (wsi_device->queue_supports_blit & BITFIELD64_BIT(queueFamilyIndex)) != 0;
}

VKAPI_ATTR VkResult VKAPI_CALL
wsi_CreateWin32SurfaceKHR(VkInstance _instance,
                          const VkWin32SurfaceCreateInfoKHR *pCreateInfo,
                          const VkAllocationCallbacks *pAllocator,
                          VkSurfaceKHR *pSurface)
{
   VK_FROM_HANDLE(vk_instance, instance, _instance);
   wsi_win32_surface *surface;

   assert(pCreateInfo->sType == VK_STRUCTURE_TYPE_WIN32_SURFACE_CREATE_INFO_KHR);

   surface = (wsi_win32_surface *)vk_zalloc2(&instance->alloc, pAllocator, sizeof(*surface), 8,
                        VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);

   if (surface == NULL)
      return VK_ERROR_OUT_OF_HOST_MEMORY;

   surface->base.base.platform = VK_ICD_WSI_PLATFORM_WIN32;

   surface->base.hinstance = pCreateInfo->hinstance;
   surface->base.hwnd = pCreateInfo->hwnd;

   *pSurface = VkIcdSurfaceBase_to_handle(&surface->base.base);

   return VK_SUCCESS;
}

void
wsi_win32_surface_destroy(VkIcdSurfaceBase *icd_surface, VkInstance _instance,
                          const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(vk_instance, instance, _instance);
   wsi_win32_surface *surface = (wsi_win32_surface *)icd_surface;
   if (surface->visual)
      surface->visual->Release();
   if (surface->target)
      surface->target->Release();
   vk_free2(&instance->alloc, pAllocator, icd_surface);
}

static VkResult
wsi_win32_surface_get_support(VkIcdSurfaceBase *surface,
                              struct wsi_device *wsi_device,
                              uint32_t queueFamilyIndex,
                              VkBool32* pSupported)
{
   *pSupported = true;

   return VK_SUCCESS;
}

static VkResult
wsi_win32_surface_get_capabilities(VkIcdSurfaceBase *surf,
                                   struct wsi_device *wsi_device,
                                   VkSurfaceCapabilities2KHR* caps)
{
   VkIcdSurfaceWin32 *surface = (VkIcdSurfaceWin32 *)surf;

   RECT win_rect;
   if (!GetClientRect(surface->hwnd, &win_rect))
      return VK_ERROR_SURFACE_LOST_KHR;

   caps->surfaceCapabilities.minImageCount = 1;

   if (!wsi_device->sw && wsi_device->win32.get_d3d12_command_queue) {
      /* DXGI doesn't support random presenting order (images need to
       * be presented in the order they were acquired), so we can't
       * expose more than two image per swapchain.
       */
      caps->surfaceCapabilities.minImageCount = caps->surfaceCapabilities.maxImageCount = 2;
   } else {
      caps->surfaceCapabilities.minImageCount = 1;
      /* Software callbacke, there is no real maximum */
      caps->surfaceCapabilities.maxImageCount = 0;
   }

   caps->surfaceCapabilities.currentExtent = {
      (uint32_t)win_rect.right - (uint32_t)win_rect.left,
      (uint32_t)win_rect.bottom - (uint32_t)win_rect.top
   };
   caps->surfaceCapabilities.minImageExtent =
      caps->surfaceCapabilities.currentExtent;
   caps->surfaceCapabilities.maxImageExtent =
      caps->surfaceCapabilities.currentExtent;

   caps->surfaceCapabilities.supportedTransforms = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR;
   caps->surfaceCapabilities.currentTransform = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR;
   caps->surfaceCapabilities.maxImageArrayLayers = 1;

   caps->surfaceCapabilities.supportedCompositeAlpha =
      VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
   if (!wsi_device->sw && wsi_device->win32.get_d3d12_command_queue)
      caps->surfaceCapabilities.supportedCompositeAlpha |=
         VK_COMPOSITE_ALPHA_PRE_MULTIPLIED_BIT_KHR |
         VK_COMPOSITE_ALPHA_POST_MULTIPLIED_BIT_KHR;

   VkImageUsageFlags image_usage = wsi_caps_get_image_usage();

   VK_FROM_HANDLE(vk_physical_device, pdevice, wsi_device->pdevice);
   if (pdevice->supported_extensions.EXT_attachment_feedback_loop_layout)
      image_usage |= VK_IMAGE_USAGE_ATTACHMENT_FEEDBACK_LOOP_BIT_EXT;

   VkImageUsageFlags2CreateInfoKHR *usage2 =
      vk_find_struct(caps->pNext, IMAGE_USAGE_FLAGS_2_CREATE_INFO_KHR);
   if (usage2) {
      usage2->usage = image_usage;
   } else {
      caps->surfaceCapabilities.supportedUsageFlags = image_usage;
   }

   return VK_SUCCESS;
}

static VkResult
wsi_win32_surface_get_capabilities2(VkIcdSurfaceBase *surface,
                                    struct wsi_device *wsi_device,
                                    const void *info_next,
                                    VkSurfaceCapabilities2KHR* caps)
{
   assert(caps->sType == VK_STRUCTURE_TYPE_SURFACE_CAPABILITIES_2_KHR);

   const VkSurfacePresentModeKHR *present_mode =
      (const VkSurfacePresentModeKHR *)vk_find_struct_const(info_next, SURFACE_PRESENT_MODE_KHR);

   VkResult result =
      wsi_win32_surface_get_capabilities(surface, wsi_device,
                                         caps);

   vk_foreach_struct(sType, ext, caps->pNext) {
      switch (sType) {
      case VK_STRUCTURE_TYPE_SURFACE_PROTECTED_CAPABILITIES_KHR: {
         VkSurfaceProtectedCapabilitiesKHR *protected_cap = (VkSurfaceProtectedCapabilitiesKHR *)ext;
         protected_cap->supportsProtected = VK_FALSE;
         break;
      }

      case VK_STRUCTURE_TYPE_SURFACE_PRESENT_SCALING_CAPABILITIES_KHR: {
         /* Unsupported. */
         VkSurfacePresentScalingCapabilitiesEXT *scaling =
            (VkSurfacePresentScalingCapabilitiesEXT *)ext;
         scaling->supportedPresentScaling = 0;
         scaling->supportedPresentGravityX = 0;
         scaling->supportedPresentGravityY = 0;
         scaling->minScaledImageExtent = caps->surfaceCapabilities.minImageExtent;
         scaling->maxScaledImageExtent = caps->surfaceCapabilities.maxImageExtent;
         break;
      }

      case VK_STRUCTURE_TYPE_SURFACE_PRESENT_MODE_COMPATIBILITY_KHR: {
         /* Unsupported, just report the input present mode. */
         VkSurfacePresentModeCompatibilityKHR *compat =
            (VkSurfacePresentModeCompatibilityKHR *)ext;
         if (compat->pPresentModes) {
            if (compat->presentModeCount) {
               assert(present_mode);
               compat->pPresentModes[0] = present_mode->presentMode;
               compat->presentModeCount = 1;
            }
         } else {
            if (!present_mode)
               wsi_common_vk_warn_once("Use of VkSurfacePresentModeCompatibilityKHR "
                                       "without a VkSurfacePresentModeKHR set. This is an "
                                       "application bug.\n");
            compat->presentModeCount = 1;
         }
         break;
      }

      case VK_STRUCTURE_TYPE_SURFACE_CAPABILITIES_PRESENT_ID_2_KHR: {
         VkSurfaceCapabilitiesPresentId2KHR *caps = (VkSurfaceCapabilitiesPresentId2KHR *)ext;
         caps->presentId2Supported = VK_TRUE;
         break;
      }
      case VK_STRUCTURE_TYPE_SURFACE_CAPABILITIES_PRESENT_WAIT_2_KHR: {
         VkSurfaceCapabilitiesPresentWait2KHR *caps = (VkSurfaceCapabilitiesPresentWait2KHR *)ext;
         caps->presentWait2Supported = VK_TRUE;
         break;
      }

      case VK_STRUCTURE_TYPE_PRESENT_TIMING_SURFACE_CAPABILITIES_EXT: {
         VkPresentTimingSurfaceCapabilitiesEXT *wait = (VkPresentTimingSurfaceCapabilitiesEXT *)ext;

         wait->presentStageQueries = 0;
         wait->presentTimingSupported = VK_FALSE;
         wait->presentAtAbsoluteTimeSupported = VK_FALSE;
         wait->presentAtRelativeTimeSupported = VK_FALSE;
         break;
      }

      case VK_STRUCTURE_TYPE_SWAPCHAIN_FLAGS_SURFACE_CAPABILITIES_EXT: {
         VkSwapchainFlagsSurfaceCapabilitiesEXT *surface_caps = (VkSwapchainFlagsSurfaceCapabilitiesEXT*)ext;
         VK_FROM_HANDLE(vk_physical_device, pdevice, wsi_device->pdevice);

         if (pdevice->supported_extensions.EXT_multisampled_render_to_swapchain)
            surface_caps->swapchainSupportedFlags |= VK_SWAPCHAIN_CREATE_MULTISAMPLED_RENDER_TO_SINGLE_SAMPLED_BIT_EXT;
         if (pdevice->supported_extensions.KHR_bind_memory2)
            surface_caps->swapchainSupportedFlags |= VK_SWAPCHAIN_CREATE_SPLIT_INSTANCE_BIND_REGIONS_BIT_KHR;
         if (pdevice->supported_extensions.KHR_present_id2)
            surface_caps->swapchainSupportedFlags |= VK_SWAPCHAIN_CREATE_PRESENT_ID_2_BIT_KHR;
         if (pdevice->supported_extensions.KHR_present_wait2)
            surface_caps->swapchainSupportedFlags |= VK_SWAPCHAIN_CREATE_PRESENT_WAIT_2_BIT_KHR;
         if (pdevice->supported_extensions.KHR_swapchain_mutable_format)
            surface_caps->swapchainSupportedFlags |= VK_SWAPCHAIN_CREATE_MUTABLE_FORMAT_BIT_KHR;
         if (pdevice->supported_extensions.EXT_present_timing)
            surface_caps->swapchainSupportedFlags |= VK_SWAPCHAIN_CREATE_PRESENT_TIMING_BIT_EXT;
         if (pdevice->supported_extensions.KHR_swapchain_maintenance1 ||
             pdevice->supported_extensions.EXT_swapchain_maintenance1)
            surface_caps->swapchainSupportedFlags |= VK_SWAPCHAIN_CREATE_DEFERRED_MEMORY_ALLOCATION_BIT_EXT;
      }
      break;

      default:
         /* Ignored */
         break;
      }
   }

   return result;
}


static const struct {
   VkFormat     format;
} available_surface_formats[] = {
   { VK_FORMAT_B8G8R8A8_UNORM },
   { VK_FORMAT_R8G8B8A8_UNORM },
   { VK_FORMAT_B8G8R8A8_SRGB },
};


static void
get_sorted_vk_formats(struct wsi_device *wsi_device, VkFormat *sorted_formats)
{
   for (unsigned i = 0; i < ARRAY_SIZE(available_surface_formats); i++)
      sorted_formats[i] = available_surface_formats[i].format;

   if (wsi_device->force_bgra8_unorm_first) {
      for (unsigned i = 0; i < ARRAY_SIZE(available_surface_formats); i++) {
         if (sorted_formats[i] == VK_FORMAT_B8G8R8A8_UNORM) {
            sorted_formats[i] = sorted_formats[0];
            sorted_formats[0] = VK_FORMAT_B8G8R8A8_UNORM;
            break;
         }
      }
   }
}

static VkResult
wsi_win32_surface_get_formats(VkIcdSurfaceBase *icd_surface,
                              struct wsi_device *wsi_device,
                              uint32_t* pSurfaceFormatCount,
                              VkSurfaceFormatKHR* pSurfaceFormats)
{
   VK_OUTARRAY_MAKE_TYPED(VkSurfaceFormatKHR, out, pSurfaceFormats, pSurfaceFormatCount);

   VkFormat sorted_formats[ARRAY_SIZE(available_surface_formats)];
   get_sorted_vk_formats(wsi_device, sorted_formats);

   for (unsigned i = 0; i < ARRAY_SIZE(sorted_formats); i++) {
      vk_outarray_append_typed(VkSurfaceFormatKHR, &out, f) {
         f->format = sorted_formats[i];
         f->colorSpace = VK_COLOR_SPACE_SRGB_NONLINEAR_KHR;
      }
   }

   return vk_outarray_status(&out);
}

static VkResult
wsi_win32_surface_get_formats2(VkIcdSurfaceBase *icd_surface,
                               struct wsi_device *wsi_device,
                               const void *info_next,
                               uint32_t* pSurfaceFormatCount,
                               VkSurfaceFormat2KHR* pSurfaceFormats)
{
   VK_OUTARRAY_MAKE_TYPED(VkSurfaceFormat2KHR, out, pSurfaceFormats, pSurfaceFormatCount);

   VkFormat sorted_formats[ARRAY_SIZE(available_surface_formats)];
   get_sorted_vk_formats(wsi_device, sorted_formats);

   for (unsigned i = 0; i < ARRAY_SIZE(sorted_formats); i++) {
      vk_outarray_append_typed(VkSurfaceFormat2KHR, &out, f) {
         assert(f->sType == VK_STRUCTURE_TYPE_SURFACE_FORMAT_2_KHR);
         f->surfaceFormat.format = sorted_formats[i];
         f->surfaceFormat.colorSpace = VK_COLOR_SPACE_SRGB_NONLINEAR_KHR;
      }
   }

   return vk_outarray_status(&out);
}

static const VkPresentModeKHR present_modes_gdi[] = {
   VK_PRESENT_MODE_FIFO_KHR,
};
static const VkPresentModeKHR present_modes_dxgi[] = {
   VK_PRESENT_MODE_IMMEDIATE_KHR,
   VK_PRESENT_MODE_MAILBOX_KHR,
   VK_PRESENT_MODE_FIFO_KHR,
};

static VkResult
wsi_win32_surface_get_present_modes(VkIcdSurfaceBase *surface,
                                    struct wsi_device *wsi_device,
                                    uint32_t* pPresentModeCount,
                                    VkPresentModeKHR* pPresentModes)
{
   const VkPresentModeKHR *array;
   size_t array_size;
   if (wsi_device->sw || !wsi_device->win32.get_d3d12_command_queue) {
      array = present_modes_gdi;
      array_size = ARRAY_SIZE(present_modes_gdi);
   } else {
      array = present_modes_dxgi;
      array_size = ARRAY_SIZE(present_modes_dxgi);
   }

   if (pPresentModes == NULL) {
      *pPresentModeCount = array_size;
      return VK_SUCCESS;
   }

   *pPresentModeCount = MIN2(*pPresentModeCount, array_size);
   typed_memcpy(pPresentModes, array, *pPresentModeCount);

   if (*pPresentModeCount < array_size)
      return VK_INCOMPLETE;
   else
      return VK_SUCCESS;
}

static VkResult
wsi_win32_surface_get_present_rectangles(VkIcdSurfaceBase *surface,
                                      struct wsi_device *wsi_device,
                                      uint32_t* pRectCount,
                                      VkRect2D* pRects)
{
   VK_OUTARRAY_MAKE_TYPED(VkRect2D, out, pRects, pRectCount);

   vk_outarray_append_typed(VkRect2D, &out, rect) {
      /* We don't know a size so just return the usual "I don't know." */
      *rect = {
         { 0, 0 },
         { UINT32_MAX, UINT32_MAX },
      };
   }

   return vk_outarray_status(&out);
}

static DXGI_FORMAT
convert_to_dxgi_format(VkFormat vk_format)
{
   /* Only two formats available in wsi_common_win32 */
   switch (vk_format) {
   case VK_FORMAT_B8G8R8A8_SRGB:
      return DXGI_FORMAT_B8G8R8A8_UNORM_SRGB;
   case VK_FORMAT_B8G8R8A8_UNORM:
      return DXGI_FORMAT_B8G8R8A8_UNORM;
   default:
      return DXGI_FORMAT_UNKNOWN;
   }
}

static VkResult
wsi_dxgi_create_d3d12_resource(struct wsi_win32_swapchain *chain,
                               struct wsi_win32_image *win32_image,
                               HANDLE *out_handle)
{
   struct wsi_device *wsi_device = chain->wsi->wsi;
   ID3D12Device *d3d12_device;
   HRESULT hr;

   D3D12_HEAP_PROPERTIES heap_props = {};
   heap_props.Type = D3D12_HEAP_TYPE_DEFAULT;
   heap_props.CPUPageProperty = D3D12_CPU_PAGE_PROPERTY_UNKNOWN;
   heap_props.MemoryPoolPreference = D3D12_MEMORY_POOL_UNKNOWN;
   heap_props.CreationNodeMask = 1;
   heap_props.VisibleNodeMask = 1;

   D3D12_RESOURCE_DESC desc = {};
   desc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
   desc.Alignment = 0;
   desc.Width = chain->extent.width;
   desc.Height = chain->extent.height;
   desc.DepthOrArraySize = 1;
   desc.MipLevels = 1;
   desc.Format = convert_to_dxgi_format(chain->base.image_info.create.format);
   desc.SampleDesc = {1, 0};
   desc.Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;
   desc.Flags = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;

   d3d12_device = (ID3D12Device *)wsi_device->win32.get_d3d12_device(chain->base.device);
   hr = d3d12_device->CreateCommittedResource(&heap_props,
                                              D3D12_HEAP_FLAG_SHARED,
                                              &desc,
                                              D3D12_RESOURCE_STATE_RENDER_TARGET,
                                              NULL,
                                              IID_PPV_ARGS(&win32_image->dxgi.blit_res));

   if (hr != S_OK)
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;

   if (out_handle) {
      hr = d3d12_device->CreateSharedHandle((ID3D12DeviceChild *)win32_image->dxgi.blit_res,
                                            NULL,
                                            GENERIC_ALL,
                                            NULL,
                                            out_handle);
      if (hr != S_OK) {
         win32_image->dxgi.blit_res->Release();
         return VK_ERROR_OUT_OF_DEVICE_MEMORY;
      }
   }

   return VK_SUCCESS;
}

static VkResult
wsi_dxgi_create_blit_context(struct wsi_win32_swapchain *chain,
                             struct wsi_win32_image *win32_image)
{
   struct wsi_device *wsi_device = chain->wsi->wsi;
   ID3D12Device *d3d12_device;
   ID3D12Resource *src = win32_image->dxgi.blit_res;
   ID3D12Resource *dst = win32_image->dxgi.swapchain_res;
   HRESULT hr;
   VkResult result;

   d3d12_device = (ID3D12Device *)wsi_device->win32.get_d3d12_device(chain->base.device);
   hr = d3d12_device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT,
                                             IID_PPV_ARGS(&win32_image->dxgi.cmd_alloc));
   if (FAILED(hr))
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;

   hr = d3d12_device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT,
                                        win32_image->dxgi.cmd_alloc, NULL,
                                        IID_PPV_ARGS(&win32_image->dxgi.cmd_list));
   if (FAILED(hr)) {
      win32_image->dxgi.cmd_alloc->Release();
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;
   }

   ID3D12GraphicsCommandList *cmd_list = win32_image->dxgi.cmd_list;
   D3D12_RESOURCE_BARRIER barrier = {};
   barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
   barrier.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;

   barrier.Transition.pResource = dst;
   barrier.Transition.StateBefore = D3D12_RESOURCE_STATE_PRESENT;
   barrier.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_DEST;
   cmd_list->ResourceBarrier(1, &barrier);

   barrier.Transition.pResource = src;
   barrier.Transition.StateBefore = D3D12_RESOURCE_STATE_RENDER_TARGET;
   barrier.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_SOURCE;
   cmd_list->ResourceBarrier(1, &barrier);

   cmd_list->CopyResource(dst, src);

   barrier.Transition.pResource = dst;
   barrier.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_DEST;
   barrier.Transition.StateAfter = D3D12_RESOURCE_STATE_PRESENT;
   cmd_list->ResourceBarrier(1, &barrier);

   barrier.Transition.pResource = src;
   barrier.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_SOURCE;
   barrier.Transition.StateAfter = D3D12_RESOURCE_STATE_RENDER_TARGET;
   cmd_list->ResourceBarrier(1, &barrier);

   cmd_list->Close();

   return VK_SUCCESS;
}

static void
wsi_dxgi_destroy_blit_context(struct wsi_win32_swapchain *chain,
                              struct wsi_win32_image *win32_image)
{
   if (win32_image->dxgi.cmd_list)
      win32_image->dxgi.cmd_list->Release();
   if (win32_image->dxgi.cmd_alloc)
      win32_image->dxgi.cmd_alloc->Release();
}

static VkResult
wsi_dxgi_finish_create_image(const struct wsi_swapchain *chain,
                             const struct wsi_image_info *info,
                             struct wsi_image *image)
{
   struct wsi_win32_swapchain *win32_chain =
      container_of(chain, struct wsi_win32_swapchain, base);
   struct wsi_win32_image *win32_image =
      container_of(image, struct wsi_win32_image, base);

   return wsi_dxgi_create_blit_context(win32_chain, win32_image);
}

static VkResult
wsi_dxgi_blit(struct wsi_swapchain *drv_chain, uint32_t image_index)
{
   struct wsi_win32_swapchain *chain = (struct wsi_win32_swapchain *)drv_chain;
   struct wsi_win32_image *win32_image = &chain->images[image_index];
   struct wsi_device *wsi_device = chain->wsi->wsi;

   ID3D12CommandQueue *queue = (ID3D12CommandQueue *)
      wsi_device->win32.get_d3d12_command_queue(chain->base.device);
   if (!queue)
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;

   uint64_t wait_value = chain->base.blit.timeline_values[image_index];
   queue->Wait(chain->d3d12_blit_fences[image_index], wait_value);

   ID3D12CommandList *cmd_lists[] = {(ID3D12CommandList *)win32_image->dxgi.cmd_list};
   queue->ExecuteCommandLists(1, cmd_lists);

   uint64_t signal_value = ++chain->base.blit.timeline_values[image_index];
   queue->Signal(chain->d3d12_blit_fences[image_index], signal_value);

   return VK_SUCCESS;
}

static VkResult
wsi_create_dxgi_image_mem(const struct wsi_swapchain *drv_chain,
                          const struct wsi_image_info *info,
                          struct wsi_image *image)
{
   struct wsi_win32_swapchain *chain = (struct wsi_win32_swapchain *)drv_chain;
   const struct wsi_device *wsi = chain->base.wsi;

   VkImportMemoryWin32HandleInfoKHR import_memory_info = {
      VK_STRUCTURE_TYPE_IMPORT_MEMORY_WIN32_HANDLE_INFO_KHR,
      NULL,
      VK_EXTERNAL_MEMORY_HANDLE_TYPE_D3D12_RESOURCE_BIT,
      NULL,
      NULL,
   };

   assert(chain->base.blit.type != WSI_SWAPCHAIN_BUFFER_BLIT);

   struct wsi_win32_image *win32_image =
      container_of(image, struct wsi_win32_image, base);
   uint32_t image_idx =
      ((uintptr_t)win32_image - (uintptr_t)chain->images) /
      sizeof(*win32_image);
   if (FAILED(chain->dxgi->GetBuffer(image_idx,
                                     IID_PPV_ARGS(&win32_image->dxgi.swapchain_res))))
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;

   if (wsi->win32.create_image_memory) {
      VkResult result =
         wsi->win32.create_image_memory(chain->base.device,
                                        win32_image->dxgi.swapchain_res,
                                        &chain->base.alloc,
                                        chain->base.blit.type == WSI_SWAPCHAIN_NO_BLIT ?
                                        &image->memory : &image->blit.memory);
      if (result != VK_SUCCESS)
         return result;

      if (chain->base.blit.type == WSI_SWAPCHAIN_NO_BLIT)
         return VK_SUCCESS;

      struct wsi_image_create_info blit_wsi = {
         VK_STRUCTURE_TYPE_WSI_IMAGE_CREATE_INFO_MESA,
         nullptr,
         info->wsi.scanout,
         false,
      };
      const VkImageUsageFlags2CreateInfoKHR blit_usage2 = {
         VK_STRUCTURE_TYPE_IMAGE_USAGE_FLAGS_2_CREATE_INFO_KHR,
         &blit_wsi,
         (info->usage2.usage & ~VK_IMAGE_USAGE_2_STORAGE_BIT_KHR) |
            VK_IMAGE_USAGE_2_TRANSFER_DST_BIT_KHR,
      };

      VkImageCreateInfo create = info->create;

      create.pNext = &blit_usage2;
      create.flags &= ~(VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT |
                        VK_IMAGE_CREATE_EXTENDED_USAGE_BIT);
      create.usage = (create.usage & ~VK_IMAGE_USAGE_STORAGE_BIT) |
                     VK_IMAGE_USAGE_TRANSFER_DST_BIT;
      if (chain->base.blit.queue) {
         create.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
         create.queueFamilyIndexCount = 0;
         create.pQueueFamilyIndices = nullptr;
      }
      create.initialLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;

      result = wsi->CreateImage(chain->base.device, &create,
                                &chain->base.alloc, &image->blit.image);
      if (result != VK_SUCCESS)
         return result;

      result = wsi->BindImageMemory(chain->base.device, image->blit.image,
                                    image->blit.memory, 0);
      if (result != VK_SUCCESS)
         return result;
   } else {
      VkResult result = wsi_dxgi_create_d3d12_resource(chain, win32_image,
                                                       &import_memory_info.handle);
      if (result != VK_SUCCESS)
         return result;
   }

   VkMemoryRequirements reqs;
   wsi->GetImageMemoryRequirements(chain->base.device, image->image, &reqs);

   VkMemoryDedicatedAllocateInfo memory_dedicated_info = {
      VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO,
      nullptr,
      image->image,
      VK_NULL_HANDLE,
   };
   VkMemoryAllocateInfo memory_info = {
      VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      &memory_dedicated_info,
      reqs.size,
      info->select_image_memory_type(wsi, reqs.memoryTypeBits),
   };

   if (!wsi->win32.create_image_memory)
      __vk_append_struct(&memory_info, &import_memory_info);

   return wsi->AllocateMemory(chain->base.device, &memory_info,
                              &chain->base.alloc, &image->memory);
}

enum wsi_swapchain_blit_type
wsi_dxgi_image_needs_blit(const struct wsi_device *wsi,
                          const struct wsi_dxgi_image_params *params,
                          VkDevice device)
{
   if (wsi->win32.requires_blits && wsi->win32.requires_blits(device))
      return WSI_SWAPCHAIN_IMAGE_BLIT;
   else if (params->storage_image)
      return WSI_SWAPCHAIN_IMAGE_BLIT;
   return WSI_SWAPCHAIN_NO_BLIT;
}

VkResult
wsi_dxgi_configure_image(const struct wsi_swapchain *chain,
                         const VkSwapchainCreateInfoKHR *pCreateInfo,
                         const struct wsi_dxgi_image_params *params,
                         struct wsi_image_info *info)
{
   const struct wsi_device *wsi = chain->wsi;
   VkResult result =
      wsi_configure_image(chain, pCreateInfo, 0, info);
   if (result != VK_SUCCESS)
      return result;

   info->image_type = WSI_IMAGE_TYPE_DXGI;
   info->create_mem = wsi_create_dxgi_image_mem;

   if (chain->blit.type != WSI_SWAPCHAIN_NO_BLIT) {
      wsi_configure_image_blit_image(chain, info);
      info->select_image_memory_type = wsi_select_device_memory_type;
      info->select_blit_dst_memory_type = wsi_select_device_memory_type;
      if (!wsi->win32.create_image_memory)
         info->finish_create = wsi_dxgi_finish_create_image;
   }

   return VK_SUCCESS;
}

static VkResult
wsi_win32_image_init(VkDevice device_h,
                     struct wsi_win32_swapchain *chain,
                     const VkSwapchainCreateInfoKHR *create_info,
                     const VkAllocationCallbacks *allocator,
                     struct wsi_win32_image *image)
{
   VkResult result = wsi_create_image(&chain->base, &chain->base.image_info,
                                      &image->base);
   if (result != VK_SUCCESS)
      return result;

   VkIcdSurfaceWin32 *win32_surface = (VkIcdSurfaceWin32 *)create_info->surface;
   chain->wnd = win32_surface->hwnd;
   image->chain = chain;

   if (chain->dxgi)
      return VK_SUCCESS;

   chain->chain_dc = GetDC(chain->wnd);
   image->sw.dc = CreateCompatibleDC(chain->chain_dc);
   HBITMAP bmp = NULL;

   BITMAPINFO info = { 0 };
   info.bmiHeader.biSize = sizeof(BITMAPINFOHEADER);
   info.bmiHeader.biWidth = create_info->imageExtent.width;
   info.bmiHeader.biHeight = -(LONG)create_info->imageExtent.height;
   info.bmiHeader.biPlanes = 1;
   info.bmiHeader.biBitCount = 32;
   info.bmiHeader.biCompression = BI_RGB;

   image->sw.bmp = CreateDIBSection(NULL, &info, DIB_RGB_COLORS,
                                    &image->sw.ppvBits, NULL, 0);
   if (!image->sw.bmp || !image->sw.ppvBits)
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   BITMAP header;
   if (GetObject(image->sw.bmp, sizeof(header), &header) != sizeof(header))
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   image->sw.bmp_row_pitch = header.bmWidthBytes;

   return VK_SUCCESS;
}

static void
wsi_win32_image_finish(struct wsi_win32_swapchain *chain,
                       const VkAllocationCallbacks *allocator,
                       struct wsi_win32_image *image)
{
   if (image->dxgi.swapchain_res)
      image->dxgi.swapchain_res->Release();

   if(image->sw.bmp)
      DeleteObject(image->sw.bmp);
   wsi_destroy_image(&chain->base, &image->base);
}

static VkResult
wsi_win32_swapchain_destroy(struct wsi_swapchain *drv_chain,
                            const VkAllocationCallbacks *allocator)
{
   struct wsi_win32_swapchain *chain =
      (struct wsi_win32_swapchain *) drv_chain;

   for (uint32_t i = 0; i < chain->base.image_count; i++)
      wsi_win32_image_finish(chain, allocator, &chain->images[i]);


   if (chain->surface->current_swapchain == chain)
      chain->surface->current_swapchain = NULL;

   if (chain->dxgi)
      chain->dxgi->Release();

   if (chain->d3d12_blit_fences) {
      for (uint32_t i = 0; i < chain->base.image_count; i++) {
         if (chain->d3d12_blit_fences[i])
            chain->d3d12_blit_fences[i]->Release();
      }
      vk_free(allocator, chain->d3d12_blit_fences);
   }

   if (chain->limit_timer)
      CloseHandle(chain->limit_timer);

   wsi_swapchain_finish(&chain->base);

   u_cnd_monotonic_destroy(&chain->acquire_cond);
   mtx_destroy(&chain->acquire_mutex);

   vk_free(allocator, chain);
   return VK_SUCCESS;
}

static struct wsi_image *
wsi_win32_get_wsi_image(struct wsi_swapchain *drv_chain,
                        uint32_t image_index)
{
   struct wsi_win32_swapchain *chain =
      (struct wsi_win32_swapchain *) drv_chain;

   return &chain->images[image_index].base;
}

static void
wsi_win32_set_image_idle(struct wsi_win32_swapchain *chain,
                         struct wsi_win32_image *image)
{
   if (!chain->dxgi)
      mtx_lock(&chain->acquire_mutex);

   image->state = WSI_IMAGE_IDLE;

   if (!chain->dxgi) {
      u_cnd_monotonic_broadcast(&chain->acquire_cond);
      mtx_unlock(&chain->acquire_mutex);
   }
}

static VkResult
wsi_win32_release_images(struct wsi_swapchain *drv_chain,
                         uint32_t count, const uint32_t *indices)
{
   struct wsi_win32_swapchain *chain =
      (struct wsi_win32_swapchain *)drv_chain;

   if (chain->status == VK_ERROR_SURFACE_LOST_KHR)
      return chain->status;

   for (uint32_t i = 0; i < count; i++) {
      uint32_t index = indices[i];
      assert(index < chain->base.image_count);
      assert(chain->images[index].state == WSI_IMAGE_DRAWING);
      wsi_win32_set_image_idle(chain, &chain->images[index]);
   }

   return VK_SUCCESS;
}

static bool
wsi_win32_find_idle_image(struct wsi_win32_swapchain *chain,
                          uint32_t *out_image_index)
{
   /* CPU presentation releases images immediately. Always starting at zero
    * can starve other idle images while Zink cycles presents for readback.
    * Rotate this path under acquire_mutex; preserve DXGI's selection order. */
   const uint32_t first = chain->dxgi ? 0 : chain->next_cpu_image;
   for (uint32_t n = 0; n < chain->base.image_count; n++) {
      const uint32_t i = (first + n) % chain->base.image_count;
      if (chain->images[i].state == WSI_IMAGE_IDLE) {
         *out_image_index = i;
         chain->images[i].state = WSI_IMAGE_DRAWING;
         if (!chain->dxgi)
            chain->next_cpu_image = (i + 1) % chain->base.image_count;
         return true;
      }
   }
   return false;
}

static VkResult
wsi_win32_acquire_idle_cpu_image_locked(struct wsi_win32_swapchain *chain,
                                        const VkAcquireNextImageInfoKHR *info,
                                        uint32_t *out_image_index)
{
   if (chain->retired)
      return VK_ERROR_OUT_OF_DATE_KHR;
   if (chain->status != VK_SUCCESS)
      return chain->status;
   if (wsi_win32_find_idle_image(chain, out_image_index))
      return VK_SUCCESS;

   if (info->timeout == 0)
      return VK_NOT_READY;

   const uint64_t abs_timeout = os_time_get_absolute_timeout(info->timeout);
   struct timespec abs_timespec;
   timespec_from_nsec(&abs_timespec, abs_timeout);
   do {
      int ret = u_cnd_monotonic_timedwait(
         &chain->acquire_cond, &chain->acquire_mutex, &abs_timespec);
      if (chain->retired)
         return VK_ERROR_OUT_OF_DATE_KHR;
      if (chain->status != VK_SUCCESS)
         return chain->status;
      if (ret == thrd_timedout)
         return VK_TIMEOUT;
      else if (ret != thrd_success)
         return VK_ERROR_OUT_OF_DATE_KHR;
   } while (!wsi_win32_find_idle_image(chain, out_image_index));

   return VK_SUCCESS;
}

static inline VkResult
wsi_win32_acquire_idle_cpu_image(struct wsi_win32_swapchain *chain,
                                 const VkAcquireNextImageInfoKHR *info,
                                 uint32_t *out_image_index)
{
   mtx_lock(&chain->acquire_mutex);
   VkResult result = wsi_win32_acquire_idle_cpu_image_locked(chain, info,
                                                             out_image_index);
   mtx_unlock(&chain->acquire_mutex);
   return result;
}

static VkResult
wsi_win32_acquire_next_image(struct wsi_swapchain *drv_chain,
                             const VkAcquireNextImageInfoKHR *info,
                             uint32_t *image_index)
{
   struct wsi_win32_swapchain *chain =
      (struct wsi_win32_swapchain *)drv_chain;

   /* acquire timeout has to be explicitly handled for sw wsi */
   if (!chain->dxgi)
      return wsi_win32_acquire_idle_cpu_image(chain, info, image_index);

   /* Bail early if the swapchain is broken */
   if (chain->status != VK_SUCCESS)
      return chain->status;

   if (wsi_win32_find_idle_image(chain, image_index))
      return VK_SUCCESS;

   assert(chain->dxgi);
   uint32_t index = chain->dxgi->GetCurrentBackBufferIndex();
   if (chain->images[index].state == WSI_IMAGE_DRAWING) {
      index = (index + 1) % chain->base.image_count;
      assert(chain->images[index].state == WSI_IMAGE_QUEUED);
   }
   if (chain->wsi->wsi->WaitForFences(chain->base.device, 1,
                                      &chain->base.fences[index],
                                      false, info->timeout) != VK_SUCCESS)
      return VK_TIMEOUT;

   *image_index = index;
   chain->images[index].state = WSI_IMAGE_DRAWING;
   return VK_SUCCESS;
}

#ifndef CREATE_WAITABLE_TIMER_HIGH_RESOLUTION
#define CREATE_WAITABLE_TIMER_HIGH_RESOLUTION 0x00000002 /* Windows 10 1803; older builds refuse it */
#endif

/* FrameRateLimit: before the present, wait until one interval of the limit has passed since the
 * previous frame of this chain. A high-resolution timer sleep to about 1 ms before the target, then
 * short yields, as the frame limiter of the D3D shells does.
 */
static void
wsi_win32_limit_frame_rate(struct wsi_win32_swapchain *chain)
{
   const uint32_t rate = chain->base.wsi->win32.present_settings.frame_rate_limit;
   LARGE_INTEGER frequency = {}, now = {};

   if (!rate)
      return;
   QueryPerformanceFrequency(&frequency);
   QueryPerformanceCounter(&now);
   if (frequency.QuadPart <= 0)
      return;
   if (!chain->limit_timer_tried) {
      chain->limit_timer_tried = true;
      chain->limit_timer = CreateWaitableTimerExW(NULL, NULL, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION,
                                                  TIMER_ALL_ACCESS);
      if (!chain->limit_timer)
         chain->limit_timer = CreateWaitableTimerExW(NULL, NULL, 0, TIMER_ALL_ACCESS);
   }
   const uint64_t freq = (uint64_t)frequency.QuadPart;
   const uint64_t target = wsi_win32_limiter_target((uint64_t)now.QuadPart, freq / rate,
                                                    &chain->limit_last);
   if (!target)
      return;
   for (;;) {
      QueryPerformanceCounter(&now);
      const uint64_t at = (uint64_t)now.QuadPart;
      if (at >= target)
         return;
      const uint64_t left = (target - at) * 10000000ull / freq; /* 100 ns units */
      if (left > 20000) {
         LARGE_INTEGER due = {};
         due.QuadPart = -(LONGLONG)(left - 10000);
         if (chain->limit_timer &&
             SetWaitableTimerEx(chain->limit_timer, &due, 0, NULL, NULL, NULL, 0))
            WaitForSingleObject(chain->limit_timer, 1);
         else
            Sleep(1);
      } else if (left > 2000) {
         Sleep(0);
      } else {
         YieldProcessor();
      }
   }
}

static VkResult
wsi_win32_queue_present_dxgi(struct wsi_win32_swapchain *chain,
                             struct wsi_win32_image *image,
                             const VkPresentRegionKHR *damage)
{
   uint32_t rect_count = damage ? damage->rectangleCount : 0;
   STACK_ARRAY(RECT, rects, rect_count);

   for (uint32_t r = 0; r < rect_count; r++) {
      rects[r].left = damage->pRectangles[r].offset.x;
      rects[r].top = damage->pRectangles[r].offset.y;
      rects[r].right = damage->pRectangles[r].offset.x + damage->pRectangles[r].extent.width;
      rects[r].bottom = damage->pRectangles[r].offset.y + damage->pRectangles[r].extent.height;
   }

   DXGI_PRESENT_PARAMETERS params = {
      rect_count,
      rects,
   };

   image->state = WSI_IMAGE_QUEUED;
   UINT sync_interval = chain->base.present_mode == VK_PRESENT_MODE_FIFO_KHR ? 1 : 0;
   UINT present_flags = chain->base.present_mode == VK_PRESENT_MODE_IMMEDIATE_KHR ?
      DXGI_PRESENT_ALLOW_TEARING : 0;

   HRESULT hres = chain->dxgi->Present1(sync_interval, present_flags, &params);
   switch (hres) {
   case DXGI_ERROR_DEVICE_REMOVED: return VK_ERROR_DEVICE_LOST;
   case E_OUTOFMEMORY: return VK_ERROR_OUT_OF_DEVICE_MEMORY;
   default:
      if (FAILED(hres))
         return VK_ERROR_OUT_OF_HOST_MEMORY;
      break;
   }

   if (chain->surface->current_swapchain != chain) {
      chain->surface->visual->SetContent(chain->dxgi);
      chain->wsi->dxgi.dcomp->Commit();
      chain->surface->current_swapchain = chain;
   }

   /* The common completion path publishes status under acquire_mutex. */
   return VK_SUCCESS;
}

/* DwmFlush is the completion boundary for this composed Win32 path, not
 * GPU submission or the return from BitBlt/Present1. Publish only afterwards.
 */
static VkResult
wsi_win32_complete_present(struct wsi_win32_swapchain *chain,
                           uint64_t present_id, VkResult result)
{
   mtx_lock(&chain->acquire_mutex);
   chain->status = result;
   if (result == VK_SUCCESS && present_id > chain->completed_present_id)
      chain->completed_present_id = present_id;
   u_cnd_monotonic_broadcast(&chain->acquire_cond);
   mtx_unlock(&chain->acquire_mutex);
   return result;
}

static VkResult
wsi_win32_wait_for_present(struct wsi_swapchain *base,
                           uint64_t present_id, uint64_t timeout)
{
   struct wsi_win32_swapchain *chain = (struct wsi_win32_swapchain *)base;
   const uint64_t deadline = os_time_get_absolute_timeout(timeout);
   struct timespec abs_time;
   timespec_from_nsec(&abs_time, deadline);

   /* Completion must also consume the application's present wait semaphores.
    * Share one absolute deadline with the presentation-engine wait below.
    */
   VkResult result = wsi_swapchain_wait_for_present_semaphore(base, present_id, timeout);
   if (result != VK_SUCCESS)
      return result;

   mtx_lock(&chain->acquire_mutex);
   while (chain->completed_present_id < present_id) {
      if (chain->status != VK_SUCCESS) {
         result = chain->status;
         break;
      }
      if (chain->retired) {
         result = VK_ERROR_OUT_OF_DATE_KHR;
         break;
      }
      if (!timeout) {
         result = VK_TIMEOUT;
         break;
      }
      int ret = u_cnd_monotonic_timedwait(&chain->acquire_cond,
                                         &chain->acquire_mutex, &abs_time);
      if (ret == thrd_timedout) {
         result = chain->completed_present_id >= present_id ? VK_SUCCESS : VK_TIMEOUT;
         break;
      }
      if (ret != thrd_success) {
         result = VK_ERROR_DEVICE_LOST;
         break;
      }
   }
   mtx_unlock(&chain->acquire_mutex);
   return result;
}

static VkResult
wsi_win32_queue_present(struct wsi_swapchain *drv_chain,
                        uint32_t image_index,
                        uint64_t present_id,
                        const VkPresentRegionKHR *damage)
{
   struct wsi_win32_swapchain *chain = (struct wsi_win32_swapchain *) drv_chain;
   assert(image_index < chain->base.image_count);
   struct wsi_win32_image *image = &chain->images[image_index];

   assert(image->state == WSI_IMAGE_DRAWING);

   /* The frame rate limit of the per-application settings, before the frame is handed on. */
   wsi_win32_limit_frame_rate(chain);

   if (chain->dxgi) {
      VkResult result = wsi_win32_queue_present_dxgi(chain, image, damage);
      if (result == VK_SUCCESS && present_id && FAILED(DwmFlush()))
         result = VK_ERROR_SURFACE_LOST_KHR;
      return wsi_win32_complete_present(chain, present_id, result);
   }

   RECT rect;
   VkResult result = VK_SUCCESS;
   if (!GetClientRect(chain->wnd, &rect))
      result = VK_ERROR_SURFACE_LOST_KHR;
   else if ((uint32_t)(rect.right - rect.left) != chain->extent.width ||
            (uint32_t)(rect.bottom - rect.top) != chain->extent.height)
      result = VK_ERROR_OUT_OF_DATE_KHR;
   if (result != VK_SUCCESS) {
      wsi_win32_set_image_idle(chain, image);
      return wsi_win32_complete_present(chain, present_id, result);
   }

   const uint8_t *ptr = (const uint8_t *)image->base.cpu_map;
   uint8_t *dptr = (uint8_t *)image->sw.ppvBits;
   for (unsigned h = 0; h < chain->extent.height; h++) {
      if (chain->format == VK_FORMAT_R8G8B8A8_UNORM) {
         for (unsigned x = 0; x < chain->extent.width; x++) {
            dptr[x * 4 + 0] = ptr[x * 4 + 2];
            dptr[x * 4 + 1] = ptr[x * 4 + 1];
            dptr[x * 4 + 2] = ptr[x * 4 + 0];
            dptr[x * 4 + 3] = ptr[x * 4 + 3];
         }
      } else {
         memcpy(dptr, ptr, chain->extent.width * 4);
      }
      dptr += image->sw.bmp_row_pitch;
      ptr += image->base.row_pitches[0];
   }

   HDC window_dc = GetDC(chain->wnd);
   HDC memory_dc = window_dc ? CreateCompatibleDC(window_dc) : NULL;
   HGDIOBJ previous = memory_dc ? SelectObject(memory_dc, image->sw.bmp) : NULL;
   if (!window_dc)
      result = VK_ERROR_SURFACE_LOST_KHR;
   else if (!memory_dc || !previous || previous == HGDI_ERROR)
      result = VK_ERROR_OUT_OF_HOST_MEMORY;
   else if (!BitBlt(window_dc, 0, 0, chain->extent.width, chain->extent.height,
                    memory_dc, 0, 0, SRCCOPY) || !GdiFlush())
      result = VK_ERROR_SURFACE_LOST_KHR;
   if (previous && previous != HGDI_ERROR)
      SelectObject(memory_dc, previous);
   if (memory_dc)
      DeleteDC(memory_dc);
   if (window_dc)
      ReleaseDC(chain->wnd, window_dc);
   /* This path offers FIFO only, and FIFO waits for DWM's next composition. VSync 0 of the
    * per-application settings skips that wait: the BitBlt (with GdiFlush) has already copied the
    * frame into the window's redirection surface, so the image is free, as IMMEDIATE does on the
    * GDI route of the x64 system ICD. MaxFrameLatency needs nothing here: each present copies a
    * finished frame before it returns, so one frame at most is ever queued.
    */
   const struct wsi_win32_present_settings *settings = &chain->base.wsi->win32.present_settings;
   const bool vsync_off = settings->vsync_set && !settings->vsync;
   if (result == VK_SUCCESS && !vsync_off && FAILED(DwmFlush()))
      result = VK_ERROR_SURFACE_LOST_KHR;

   wsi_win32_set_image_idle(chain, image);
   return wsi_win32_complete_present(chain, present_id, result);
}

static VkResult
wsi_win32_surface_create_swapchain_dxgi(
   wsi_win32_surface *surface,
   VkDevice device,
   struct wsi_win32 *wsi,
   const VkSwapchainCreateInfoKHR *create_info,
   struct wsi_win32_swapchain *chain)
{
   IDXGIFactory4 *factory = wsi->dxgi.factory;
   ID3D12CommandQueue *queue =
      (ID3D12CommandQueue *)wsi->wsi->win32.get_d3d12_command_queue(device);

   DXGI_ALPHA_MODE alpha_mode;
   switch (create_info->compositeAlpha) {
   case VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR:
      alpha_mode = DXGI_ALPHA_MODE_IGNORE;
      break;
   case VK_COMPOSITE_ALPHA_PRE_MULTIPLIED_BIT_KHR:
      alpha_mode = DXGI_ALPHA_MODE_PREMULTIPLIED;
      break;
   case VK_COMPOSITE_ALPHA_POST_MULTIPLIED_BIT_KHR:
      alpha_mode = DXGI_ALPHA_MODE_STRAIGHT;
      break;
   default:
      alpha_mode = DXGI_ALPHA_MODE_UNSPECIFIED;
      break;
   }

   DXGI_SWAP_CHAIN_DESC1 desc = {
      create_info->imageExtent.width,
      create_info->imageExtent.height,
      DXGI_FORMAT_B8G8R8A8_UNORM,
      create_info->imageArrayLayers > 1,  // Stereo
      { 1 },                              // SampleDesc
      0,                                  // Usage (filled in below)
      create_info->minImageCount,
      DXGI_SCALING_STRETCH,
      DXGI_SWAP_EFFECT_FLIP_SEQUENTIAL,
      alpha_mode,
      chain->base.present_mode == VK_PRESENT_MODE_IMMEDIATE_KHR ?
         DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING : 0u
   };

   const VkImageUsageFlags2KHR image_usage = vk_swapchain_usage_flags(create_info);

   if (image_usage & (VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT))
      desc.BufferUsage |= DXGI_USAGE_SHADER_INPUT;

   if (image_usage & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT)
      desc.BufferUsage |= DXGI_USAGE_RENDER_TARGET_OUTPUT;

   IDXGISwapChain1 *swapchain1;
   if (FAILED(factory->CreateSwapChainForComposition(queue, &desc, NULL, &swapchain1)) ||
       FAILED(swapchain1->QueryInterface(&chain->dxgi)))
      return VK_ERROR_INITIALIZATION_FAILED;

   swapchain1->Release();

   if (!surface->target &&
       FAILED(wsi->dxgi.dcomp->CreateTargetForHwnd(surface->base.hwnd, false, &surface->target)))
      return VK_ERROR_INITIALIZATION_FAILED;

   if (!surface->visual) {
      if (FAILED(wsi->dxgi.dcomp->CreateVisual(&surface->visual)) ||
          FAILED(surface->target->SetRoot(surface->visual)) ||
          FAILED(surface->visual->SetContent(chain->dxgi)) ||
          FAILED(wsi->dxgi.dcomp->Commit()))
         return VK_ERROR_INITIALIZATION_FAILED;

      surface->current_swapchain = chain;
   }

   ID3D12Device *d3d12_device = (ID3D12Device *)wsi->wsi->win32.get_d3d12_device(device);
   HRESULT hr;

   chain->d3d12_blit_fences = (ID3D12Fence**)vk_zalloc(&chain->base.alloc,
         create_info->minImageCount * sizeof(ID3D12Fence *),
         8, VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   for (unsigned i = 0; i < create_info->minImageCount; i++) {
      const VkSemaphoreTypeCreateInfo type_info = {
         VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO,
         NULL,
         VK_SEMAPHORE_TYPE_TIMELINE,
      };
      const VkExportSemaphoreCreateInfo export_info = {
         VK_STRUCTURE_TYPE_EXPORT_SEMAPHORE_CREATE_INFO,
         &type_info,
         VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_D3D12_FENCE_BIT,
      };
      const VkSemaphoreCreateInfo sem_info = {
         VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO,
         &export_info,
         0,
      };

      VkResult result = wsi->wsi->CreateSemaphore(device, &sem_info, &chain->base.alloc,
                                                  &chain->base.blit.semaphores[i]);
      if (result != VK_SUCCESS)
         return result;

      HANDLE handle = nullptr;
      const VkSemaphoreGetWin32HandleInfoKHR get_info = {
         VK_STRUCTURE_TYPE_SEMAPHORE_GET_WIN32_HANDLE_INFO_KHR,
         NULL,
         chain->base.blit.semaphores[i],
         VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_D3D12_FENCE_BIT,
      };
      wsi->wsi->GetSemaphoreWin32HandleKHR(device, &get_info, &handle);
      hr = d3d12_device->OpenSharedHandle(handle,
                                          IID_PPV_ARGS(&chain->d3d12_blit_fences[i]));
      CloseHandle(handle);
      if (FAILED(hr))
         return VK_ERROR_OUT_OF_DEVICE_MEMORY;
   }

   return VK_SUCCESS;
}

static VkResult
wsi_win32_surface_create_swapchain(
   VkIcdSurfaceBase *icd_surface,
   VkDevice device,
   struct wsi_device *wsi_device,
   const VkSwapchainCreateInfoKHR *create_info,
   const VkAllocationCallbacks *allocator,
   struct wsi_swapchain **swapchain_out)
{
   wsi_win32_surface *surface = (wsi_win32_surface *)icd_surface;
   struct wsi_win32 *wsi =
      (struct wsi_win32 *) wsi_device->wsi[VK_ICD_WSI_PLATFORM_WIN32];

   assert(create_info->sType == VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR);

   if (create_info->oldSwapchain) {
      struct wsi_win32_swapchain *old_chain =
         (struct wsi_win32_swapchain *)create_info->oldSwapchain;
      mtx_lock(&old_chain->acquire_mutex);
      old_chain->retired = true;
      u_cnd_monotonic_broadcast(&old_chain->acquire_cond);
      mtx_unlock(&old_chain->acquire_mutex);
   }

   const unsigned num_images = create_info->minImageCount;
   struct wsi_win32_swapchain *chain;
   size_t size = sizeof(*chain) + num_images * sizeof(chain->images[0]);

   chain = (wsi_win32_swapchain *)vk_zalloc(allocator, size,
                     8, VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);

   if (chain == NULL)
      return VK_ERROR_OUT_OF_HOST_MEMORY;

   int ret = mtx_init(&chain->acquire_mutex, mtx_plain);
   if (ret != thrd_success) {
      vk_free(allocator, chain);
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   }

   ret = u_cnd_monotonic_init(&chain->acquire_cond);
   if (ret != thrd_success) {
      mtx_destroy(&chain->acquire_mutex);
      vk_free(allocator, chain);
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   }

   const VkImageUsageFlags2KHR image_usage = vk_swapchain_usage_flags(create_info);

   struct wsi_dxgi_image_params dxgi_image_params = {
      { WSI_IMAGE_TYPE_DXGI },
   };
   dxgi_image_params.storage_image = (image_usage & VK_IMAGE_USAGE_STORAGE_BIT) != 0;

   struct wsi_cpu_image_params cpu_image_params = {
      { WSI_IMAGE_TYPE_CPU },
   };

   bool supports_dxgi = wsi->dxgi.factory &&
                        wsi->dxgi.dcomp &&
                        wsi->wsi->win32.get_d3d12_command_queue;
   struct wsi_base_image_params *image_params = supports_dxgi ?
      &dxgi_image_params.base : &cpu_image_params.base;

   VkResult result = wsi_swapchain_init(wsi_device, &chain->base, device, create_info,
                                        num_images, image_params, allocator);
   if (result != VK_SUCCESS) {
      u_cnd_monotonic_destroy(&chain->acquire_cond);
      mtx_destroy(&chain->acquire_mutex);
      vk_free(allocator, chain);
      return result;
   }

   chain->base.destroy = wsi_win32_swapchain_destroy;
   chain->base.get_wsi_image = wsi_win32_get_wsi_image;
   chain->base.acquire_next_image = wsi_win32_acquire_next_image;
   chain->base.release_images = wsi_win32_release_images;
   chain->base.queue_present = wsi_win32_queue_present;
   chain->base.wait_for_present = wsi_win32_wait_for_present;
   chain->base.wait_for_present2 = wsi_win32_wait_for_present;
   chain->base.present_mode = wsi_swapchain_get_present_mode(wsi_device, create_info);
   /* A VSync setting replaces the mode of a DXGI chain, which offers FIFO and IMMEDIATE; the GDI
    * path offers FIFO only and applies VSync 0 in its present (wsi_win32_queue_present).
    */
   if (image_params->image_type == WSI_IMAGE_TYPE_DXGI)
      chain->base.present_mode =
         wsi_win32_settings_present_mode(&wsi_device->win32.present_settings,
                                         chain->base.present_mode);
   chain->extent = create_info->imageExtent;
   chain->format = create_info->imageFormat;

   chain->wsi = wsi;
   chain->status = VK_SUCCESS;

   chain->surface = surface;

   if (image_params->image_type == WSI_IMAGE_TYPE_DXGI) {
      result = wsi_win32_surface_create_swapchain_dxgi(surface, device, wsi, create_info, chain);
      if (result != VK_SUCCESS)
         goto fail;
   }

   for (uint32_t image = 0; image < num_images; image++) {
      result = wsi_win32_image_init(device, chain,
                                    create_info, allocator,
                                    &chain->images[image]);
      if (result != VK_SUCCESS)
         goto fail;
   }

   *swapchain_out = &chain->base;

   return VK_SUCCESS;

fail:
   if (surface->visual) {
      surface->visual->SetContent(NULL);
      surface->current_swapchain = NULL;
      wsi->dxgi.dcomp->Commit();
   }
   wsi_win32_swapchain_destroy(&chain->base, allocator);
   return result;
}

static IDXGIFactory4 *
dxgi_get_factory(bool debug)
{
   HMODULE dxgi_mod = util_load_system_library(L"DXGI.DLL");
   if (!dxgi_mod) {
      return NULL;
   }

   typedef HRESULT(WINAPI *PFN_CREATE_DXGI_FACTORY2)(UINT flags, REFIID riid, void **ppFactory);
   PFN_CREATE_DXGI_FACTORY2 CreateDXGIFactory2;

   CreateDXGIFactory2 = (PFN_CREATE_DXGI_FACTORY2)GetProcAddress(dxgi_mod, "CreateDXGIFactory2");
   if (!CreateDXGIFactory2) {
      return NULL;
   }

   UINT flags = 0;
   if (debug)
      flags |= DXGI_CREATE_FACTORY_DEBUG;

   IDXGIFactory4 *factory;
   HRESULT hr = CreateDXGIFactory2(flags, IID_PPV_ARGS(&factory));
   if (FAILED(hr)) {
      return NULL;
   }

   return factory;
}

static IDCompositionDevice *
dcomp_get_device()
{
   HMODULE dcomp_mod = util_load_system_library(L"DComp.DLL");
   if (!dcomp_mod) {
      return NULL;
   }

   typedef HRESULT (STDAPICALLTYPE *PFN_DCOMP_CREATE_DEVICE)(IDXGIDevice *, REFIID, void **);
   PFN_DCOMP_CREATE_DEVICE DCompositionCreateDevice;

   DCompositionCreateDevice = (PFN_DCOMP_CREATE_DEVICE)GetProcAddress(dcomp_mod, "DCompositionCreateDevice");
   if (!DCompositionCreateDevice) {
      return NULL;
   }

   IDCompositionDevice *device;
   HRESULT hr = DCompositionCreateDevice(NULL, IID_PPV_ARGS(&device));
   if (FAILED(hr)) {
      return NULL;
   }

   return device;
}

VkResult
wsi_win32_init_wsi(struct wsi_device *wsi_device,
                   const VkAllocationCallbacks *alloc,
                   VkPhysicalDevice physical_device)
{
   struct wsi_win32 *wsi;
   VkResult result;

   wsi = (wsi_win32 *)vk_zalloc(alloc, sizeof(*wsi), 8,
                   VK_SYSTEM_ALLOCATION_SCOPE_INSTANCE);
   if (!wsi) {
      result = VK_ERROR_OUT_OF_HOST_MEMORY;
      goto fail;
   }

   wsi->physical_device = physical_device;
   wsi->alloc = alloc;
   wsi->wsi = wsi_device;

   if (!wsi_device->sw) {
      wsi->dxgi.factory = dxgi_get_factory(WSI_DEBUG & WSI_DEBUG_DXGI);
      if (!wsi->dxgi.factory) {
         wsi_device->sw = true;
         goto sw_fallback;
      }
      wsi->dxgi.dcomp = dcomp_get_device();
      if (!wsi->dxgi.dcomp) {
         wsi->dxgi.factory->Release();
         wsi->dxgi.factory = NULL;
         wsi_device->sw = true;
      }

      if (!wsi->wsi->win32.create_image_memory)
         wsi_device->blit = wsi_dxgi_blit;
   }

sw_fallback:
   wsi->base.get_support = wsi_win32_surface_get_support;
   wsi->base.get_capabilities2 = wsi_win32_surface_get_capabilities2;
   wsi->base.get_formats = wsi_win32_surface_get_formats;
   wsi->base.get_formats2 = wsi_win32_surface_get_formats2;
   wsi->base.get_present_modes = wsi_win32_surface_get_present_modes;
   wsi->base.get_present_rectangles = wsi_win32_surface_get_present_rectangles;
   wsi->base.create_swapchain = wsi_win32_surface_create_swapchain;

   wsi_device->wsi[VK_ICD_WSI_PLATFORM_WIN32] = &wsi->base;

   return VK_SUCCESS;

fail:
   wsi_device->wsi[VK_ICD_WSI_PLATFORM_WIN32] = NULL;

   return result;
}

void
wsi_win32_finish_wsi(struct wsi_device *wsi_device,
                  const VkAllocationCallbacks *alloc)
{
   struct wsi_win32 *wsi =
      (struct wsi_win32 *)wsi_device->wsi[VK_ICD_WSI_PLATFORM_WIN32];
   if (!wsi)
      return;

   if (wsi->dxgi.factory)
      wsi->dxgi.factory->Release();
   if (wsi->dxgi.dcomp)
      wsi->dxgi.dcomp->Release();

   vk_free(alloc, wsi);
}
