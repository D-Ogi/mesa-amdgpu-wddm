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
// Changes for Nagi (amdgpu-wddm): Copyright (c) 2026 D-Ogi. PolyForm Noncommercial License 1.0.0, see NOTICE.

#include <assert.h>
#include <stdlib.h>
#include <stdarg.h>
#include <stdio.h>
#include <string.h>

#include "util/cnd_monotonic.h"
#include "util/timespec.h"
#include "util/u_cpu_detect.h"
#include "util/u_thread.h"
#include "util/os_time.h"
#include <inttypes.h>
#include "vk_format.h"
#include "vk_instance.h"
#include "vk_physical_device.h"
#include "vk_util.h"
#include "wsi_common_entrypoints.h"
#include "wsi_common_private.h"
#include "wsi_win32_cpu_copy.h"
#include "wsi_win32_deadline.h"
#include "wsi_win32_formats.h"
#include "wsi_win32_iflip.h"
#include "wsi_win32_shared_fence.h"

#include <dxgi1_6.h>
#include "util/u_win32_library.h"
#include <directx/d3d12.h>
#include <dxguids/dxguids.h>

#include <dcomp.h>
#include <dwmapi.h>

#if defined(__GNUC__)
#pragma GCC diagnostic ignored "-Wint-to-pointer-cast"      // warning: cast to pointer from integer of different size
#endif

/* wsi_win32_iflip.h carries DXGI's and D3D12's numbers so that the rules compile in a host gate
 * without any Windows header. Held against the real enumerators here, once.
 */
static_assert((unsigned)DXGI_SCALING_STRETCH == WSI_IFLIP_SCALING_STRETCH, "DXGI_SCALING_STRETCH");
static_assert((unsigned)DXGI_SCALING_NONE == WSI_IFLIP_SCALING_NONE, "DXGI_SCALING_NONE");
static_assert((unsigned)DXGI_FORMAT_B8G8R8A8_UNORM == WSI_IFLIP_DXGI_B8G8R8A8_UNORM, "BGRA8");
static_assert((unsigned)DXGI_FORMAT_R8G8B8A8_UNORM == WSI_IFLIP_DXGI_R8G8B8A8_UNORM, "RGBA8");
static_assert((unsigned)DXGI_FORMAT_R10G10B10A2_UNORM == WSI_IFLIP_DXGI_R10G10B10A2_UNORM,
              "RGB10A2");

/* The switches are read once per process (definition below, next to the chain's own code). The
 * surface capabilities need them too, and they are asked for long before a chain exists.
 */
static const struct wsi_iflip_knobs *wsi_iflip_knobs_now(void);

struct wsi_win32_swapchain;
static void wsi_win32_gdi_worker_stop(struct wsi_win32_swapchain *chain);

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
   /* What the DXGI present route has shown and whether it is still allowed (wsi_win32_deadline.h).
    * Written by the first present that succeeds and by a wait of the route that expires.
    */
   struct wsi_win32_route_state route;
   /* The first D3D12 call of this instance's route that failed, with its HRESULT and the presenter's
    * removal reason read right after it (V2). Always on, written once, logged once.
    */
   struct wsi_win32_route_error error;
};

enum wsi_win32_image_state {
   WSI_IMAGE_IDLE,
   WSI_IMAGE_DRAWING,
   WSI_IMAGE_QUEUED,
};

/* M15.14. The window's geometry against its monitor's, in screen coordinates, as one read
 * (wsi_iflip_geometry_of). The client area is what the compositor shows, so that and not the window
 * rectangle is what has to be the output. The chain keeps the read its plan was made from, so that
 * the reason and the numbers on its log line always describe one window state: in the arms of this
 * round the client restyles its window from titled to borderless while it is creating chains, and a
 * second read taken for the log alone could disagree with the read that decided the plan
 * (review of r1).
 */
struct wsi_iflip_geometry {
   bool window_known, output_known, covers;
   uint32_t client_width, client_height, output_width, output_height;
   uint32_t style, ex_style;
   int32_t client_left, client_top, output_left, output_top;
};

struct wsi_win32_image {
   struct wsi_image base;
   bool base_initialized;
   enum wsi_win32_image_state state;
   /* M15.14: the chain's present serial at the moment this image was queued, so that the acquire
    * fallback can take the OLDEST queued image instead of stepping one place from the current back
    * buffer. Read only while the state is WSI_IMAGE_QUEUED.
    */
   uint64_t queued_serial;
   struct wsi_win32_swapchain *chain;
   /* WHICH value the presenter's D3D12 Signal was accepted for, which is what makes the value in
    * base.blit.timeline_values[this image] the presenter's and not the application's own pending
    * signal (wsi_win32_image_debt in wsi_win32_deadline.h). The retirement may host-signal a shared
    * blit timeline only for an image whose entry holds exactly the value the presenter promised.
    */
   struct wsi_win32_image_debt debt;
   struct {
      ID3D12Resource *swapchain_res;
      ID3D12Resource *blit_res;
      ID3D12CommandAllocator *cmd_alloc;
      /* M15.14: one closed copy list per back buffer of the chain, recorded once. The present
       * picks the list of the buffer DXGI is about to show (IDXGISwapChain3::
       * GetCurrentBackBufferIndex), so the acquire order and the back-buffer order need not be
       * the same number any more, which is what lets the chain have more buffers than two.
       * cmd_lists[b] copies THIS image into back buffer b.
       */
      ID3D12GraphicsCommandList *cmd_lists[WSI_IFLIP_BUFFERS_MAX];
      /* Stage 1B direct copy: pre-recorded Vulkan copy command buffers per (backbuffer, qf).
       * direct_copy_cmds[b] has wsi->queue_family_count entries and copies THIS OPTIMAL+DCC
       * app image into chain->images[b].base.blit.image (imported LINEAR DXGI backbuffer b).
       */
      VkCommandBuffer *direct_copy_cmds[WSI_IFLIP_BUFFERS_MAX];
      /* Stage 1B per-present handoff from prepare_present_blit to queue_present_dxgi. */
      uint32_t pending_backbuffer;
      uint64_t pending_signal_value;
      /* Stage 1B last presented backbuffer and its expected D3D12 present-done fence value. */
      uint32_t last_backbuffer;
      uint64_t last_present_done;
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
   /* The route of this chain. is_dxgi: the chain presents through a DXGI swap chain. dxgi holds that
    * swap chain until a newer chain on the same window takes it (detached). hwnd_target: the swap
    * chain belongs to the window (CreateSwapChainForHwnd); otherwise it is a composition swap chain
    * shown through the surface's DirectComposition visual.
    */
   bool is_dxgi;
   bool hwnd_target;
   bool detached;
   /* Stage 1B direct copy: app images stay OPTIMAL+DCC and vkCmdCopyImage copies directly into
    * imported linear DXGI backbuffers on the application's own Vulkan queue, synchronized with
    * d3d12_queue via shared ID3D12Fence timelines with zero D3D12 ExecuteCommandLists.
    */
   bool direct_copy;
   /* Indexed by DXGI backbuffer b (0..WSI_IFLIP_BUFFERS_MAX-1) when direct_copy is true:
    * direct_timeline_values[b]: highest timeline value ever submitted on F[b] (Vulkan or D3D12).
    * direct_present_done[b]: highest V+1 value accepted by d3d12_queue->Signal after Present1.
    */
   uint64_t direct_timeline_values[WSI_IFLIP_BUFFERS_MAX];
   uint64_t direct_present_done[WSI_IFLIP_BUFFERS_MAX];
   /* A bounded drain of the presenter's queue could not prove that the queue stopped referencing
    * this chain's resources (WSI_WIN32_FLUSH_UNPROVEN, V5). Nothing the queue may still name is
    * released while this is set: not the back buffers, not the copy command lists, not the imported
    * image memory, not the D3D12 resources, not the shared blit fences and not the DXGI chain. The
    * chain's own allocation is kept too, because every one of those references lives in it. It is a
    * deliberate leak of one swapchain, bounded by the route being retired at the same moment, and
    * the alternative is a release of memory a live GPU queue is reading.
    */
   bool resources_pinned;
   UINT swap_chain_flags;           /* DXGI_SWAP_CHAIN_FLAG_*, for ResizeBuffers on a steal */
   DXGI_FORMAT buffer_format;       /* the DXGI swap chain's buffer format */
   DXGI_COLOR_SPACE_TYPE color_space;
   /* The last present id handed to Present1. DXGI chains complete it in wait_for_present. */
   uint64_t                     submitted_present_id;
   const char                *route_reason;
   ID3D12Fence              **d3d12_blit_fences;
   /* The present this chain queued last. pending_present_value is the value wsi_dxgi_blit signalled
    * on d3d12_blit_fences[pending_present_image] after that copy; 0 means no present has been
    * queued. These two are diagnostic: the expired-acquire line prints them. What lifts the route's
    * deadlines is the ACQUIRED image's own timeline value and not this pair, because on a two-image
    * chain the last present always belongs to the other image (wsi_win32_deadline.h).
    */
   uint32_t                     pending_present_image;
   uint64_t                     pending_present_value;
   /* One bit per enum wsi_win32_present_stage: the stage lines this chain has already written. */
   uint32_t                     stage_log_bits;
   /* When the chain was created (os_time_get_nano): each stage line says how long after that it
    * came, so the time to the first present is in the log.
    */
   uint64_t                     created_ns;
   /* BC250_WSI_PRESENT_LOG=<file>: one CSV line per queued present with the
    * time spent in the CPU copy, BitBlt/Present1 and DwmFlush. Diagnostics
    * only; NULL unless the variable is set. */
   FILE                      *present_log;
   uint64_t                   present_log_lines;
   /* M15.14. The plan this chain was created with (wsi_win32_iflip.h), the reason as it stands
    * after DXGI answered about the buffers, the presents it has queued, and the two one-line
    * budgets: the WARN of a covering chain that cannot be scanned out, and the frame-statistics
    * sample. All diagnostic except buffer_count, which is the chain's image count.
    */
   struct wsi_iflip_plan      iflip;
   enum wsi_iflip_reason      iflip_reason;
   uint32_t                   iflip_presents;
   bool                       iflip_warned;
   /* The serial stamped on an image when it is queued (wsi_win32_image::queued_serial). It only
    * ever grows, and it is read under the same ownership as the image states.
    */
   uint64_t                   present_serial;
   /* One line per chain for the acquire that found every image held by the application: the route
    * log has no budget of its own, and an application may poll that acquire with timeout 0.
    */
   bool                       acquire_empty_logged;
   /* The one window read the plan was made from, kept for the chain's own log line. */
   struct wsi_iflip_geometry  iflip_geometry;
   /* The driver's reading of the scan-out plane's formats the plan was made from. */
   const char                *iflip_plane;
   bool                       iflip_plane_formats;
   /* The present overrides of the per-application graphics settings (wsi_win32_present_policy.h):
    * the release time of the previous frame of the frame rate limit (QueryPerformanceCounter ticks),
    * its waitable timer (NULL until the first wait, or when none could be made), the presents that
    * MaxFrameLatency may wait for, the event of that wait, and one-line budgets of their logs.
    */
   uint64_t                   limit_last;
   HANDLE                     limit_timer;
   bool                       limit_timer_tried;
   struct wsi_win32_latency   latency;
   HANDLE                     latency_event;
   bool                       latency_logged;
   /* GDI present worker thread that runs the CPU copy, BitBlt, GdiFlush and DwmFlush off
    * the application thread. The ring holds at most ARRAY_SIZE(ring) entries; poster blocks on
    * space_cond if full. */
   struct {
      thrd_t thread;
      bool alive;
      mtx_t mutex;
      struct u_cnd_monotonic cond;
      struct u_cnd_monotonic space_cond;
      bool stop;
      unsigned head, tail, count;
      struct {
         uint32_t image_index;
         uint64_t present_id;
         uint64_t t_enter;
      } ring[16];
      uint64_t frames_presented;
   } gdi_worker;
   struct wsi_win32_image     images[0];
};

static void
wsi_win32_present_log(struct wsi_win32_swapchain *chain, const char *path,
                      uint64_t present_id, uint64_t t_enter, uint64_t t_copy,
                      uint64_t t_blit, uint64_t t_done, VkResult result)
{
   if (!chain->present_log)
      return;
   fprintf(chain->present_log,
           "%p,%s,%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%d\n",
           (void *)chain, path, present_id, t_enter / 1000,
           (t_copy - t_enter) / 1000, (t_blit - t_copy) / 1000,
           (t_done - t_blit) / 1000, (int)result);
   chain->present_log_lines++;
   /* A lab arm is killed, not asked to quit, so a buffered row never reaches the file: the one row
    * the route's first present wrote on 2026-10-09 was lost exactly that way, and the arm reported
    * rows 0 for a present it had made. Flush at once while this chain is on a route that has not
    * proved itself, and for every one of the first 64 rows, whatever the path; after that the flush
    * is every 64 rows again, which is what a timedemo of thousands of frames wants.
    */
   if (chain->present_log_lines <= 64 ||
       (chain->is_dxgi && !wsi_win32_route_presented(&chain->wsi->route)) ||
       (chain->present_log_lines & 63) == 0)
      fflush(chain->present_log);
}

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
       *
       * M15.14: that holds while the Vulkan image IS back buffer i, which is the case for a
       * driver that renders straight into the buffer (win32.create_image_memory). This route
       * copies each image into the back buffer with its own D3D12 list, and it records one list
       * per (image, back buffer) pair (wsi_win32_iflip.h), so a present out of acquire order
       * still copies the acquired image into the buffer DXGI is about to show. Such a chain may
       * have up to WSI_IFLIP_BUFFERS_MAX buffers, which is the count the one configuration
       * measured to reach independent flip on this part used.
       *
       * The maximum follows the switches (wsi_iflip_caps_max_images): a swapchain may never have
       * fewer images than the application's own minImageCount, so this is the only place where
       * BC250_WSI_IFLIP=off and BC250_WSI_IFLIP_BUFFERS=2 can make a client ask for two again, and
       * therefore the only place where the b27 control arm really gets the b27 chain.
       */
      caps->surfaceCapabilities.minImageCount = 2;
      caps->surfaceCapabilities.maxImageCount =
         wsi_iflip_caps_max_images(wsi_iflip_knobs_now(),
                                   !wsi_device->win32.create_image_memory);
   } else {
      caps->surfaceCapabilities.minImageCount = 1;
      /* Bounded to the GDI worker ring depth to match in-flight queue capacity. */
      caps->surfaceCapabilities.maxImageCount =
         (uint32_t)ARRAY_SIZE(((struct wsi_win32_swapchain *)0)->gdi_worker.ring);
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
   /* A swap chain created for a window takes no alpha mode but IGNORE: only composition swap
    * chains blend with the desktop, and DXGI CreateSwapChainForComposition does not support
    * DXGI_ALPHA_MODE_STRAIGHT.
    */
   if (!wsi_device->sw && wsi_device->win32.get_d3d12_command_queue &&
       !wsi_device->win32.hwnd_target)
      caps->surfaceCapabilities.supportedCompositeAlpha |=
         VK_COMPOSITE_ALPHA_PRE_MULTIPLIED_BIT_KHR;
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


/* The surface format table and the listing rule are in wsi_win32_formats.h, host-tested. */
static const struct wsi_win32_format *
wsi_win32_find_format(VkFormat format)
{
   for (unsigned i = 0; i < ARRAY_SIZE(available_surface_formats); i++) {
      if (available_surface_formats[i].format == format)
         return &available_surface_formats[i];
   }
   return NULL;
}

static bool
wsi_win32_device_uses_dxgi(const struct wsi_device *wsi_device)
{
   return !wsi_device->sw && wsi_device->win32.get_d3d12_command_queue;
}

/* True when the output that shows most of the window runs in HDR (ST.2084, BT.2020). The HDR10
 * color space is only offered then, as other Windows drivers do; an application that asks for it
 * on an SDR output would get a swap chain that DXGI refuses to tag.
 */
static bool
wsi_win32_output_is_hdr(IDXGIFactory4 *factory, HWND hwnd)
{
   if (!factory)
      return false;
   HMONITOR monitor = MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST);
   bool hdr = false;
   IDXGIAdapter1 *adapter = NULL;
   for (UINT a = 0; !hdr && SUCCEEDED(factory->EnumAdapters1(a, &adapter)); a++) {
      IDXGIOutput *output = NULL;
      for (UINT o = 0; !hdr && SUCCEEDED(adapter->EnumOutputs(o, &output)); o++) {
         DXGI_OUTPUT_DESC desc;
         IDXGIOutput6 *output6 = NULL;
         if (SUCCEEDED(output->GetDesc(&desc)) && desc.Monitor == monitor &&
             SUCCEEDED(output->QueryInterface(IID_PPV_ARGS(&output6)))) {
            DXGI_OUTPUT_DESC1 desc1;
            if (SUCCEEDED(output6->GetDesc1(&desc1)))
               hdr = desc1.ColorSpace == DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020;
            output6->Release();
         }
         output->Release();
      }
      adapter->Release();
   }
   return hdr;
}

/* The (format, color space) pairs of a surface, in the order they are reported
 * (wsi_win32_surface_formats_of). Returns the count; out holds room for
 * WSI_WIN32_SURFACE_FORMATS_MAX. Every input is read again at each call.
 */
static unsigned
wsi_win32_list_surface_formats(VkIcdSurfaceBase *icd_surface, struct wsi_device *wsi_device,
                               struct wsi_win32_surface_format *out)
{
   /* The formats without a CPU path are offered only when this device can take the DXGI route
    * now. A driver that cannot make its D3D12 presenter says so here, before the application
    * picks a format, so that the swapchain can still fall back to CPU images.
    *
    * A route a deadline already retired counts as unavailable. Without that, an application that
    * was given its window back went on being offered a format with no CPU path, and the swapchain
    * it then created on that format answered VK_ERROR_INITIALIZATION_FAILED instead of taking CPU
    * images: the fallback the retired route exists for would not have been reachable.
    */
   const char *reason = NULL;
   struct wsi_win32 *win32 = (struct wsi_win32 *)wsi_device->wsi[VK_ICD_WSI_PLATFORM_WIN32];
   VK_FROM_HANDLE(vk_physical_device, pdevice, wsi_device->pdevice);
   struct wsi_win32_format_inputs in = {};
   in.dxgi = wsi_win32_device_uses_dxgi(wsi_device) &&
             (!win32 || wsi_win32_route_usable(&win32->route)) &&
             (!wsi_device->win32.route_allowed ||
              wsi_device->win32.route_allowed(wsi_device->pdevice, &reason));
   in.force_bgra8_unorm_first = wsi_device->force_bgra8_unorm_first;
   in.colorspace_ext = pdevice->instance->enabled_extensions.EXT_swapchain_colorspace;
   in.output_hdr = in.dxgi && in.colorspace_ext && win32 &&
                   wsi_win32_output_is_hdr(win32->dxgi.factory,
                                           ((VkIcdSurfaceWin32 *)icd_surface)->hwnd);
   /* The plane reading is asked by the rule itself, on the DXGI route only. */
   in.scanout_plane_formats = wsi_device->win32.scanout_plane_formats;
   in.pdevice = wsi_device->pdevice;
   return wsi_win32_surface_formats_of(&in, out);
}

static VkResult
wsi_win32_surface_get_formats(VkIcdSurfaceBase *icd_surface,
                              struct wsi_device *wsi_device,
                              uint32_t* pSurfaceFormatCount,
                              VkSurfaceFormatKHR* pSurfaceFormats)
{
   VK_OUTARRAY_MAKE_TYPED(VkSurfaceFormatKHR, out, pSurfaceFormats, pSurfaceFormatCount);

   struct wsi_win32_surface_format formats[WSI_WIN32_SURFACE_FORMATS_MAX];
   const unsigned count = wsi_win32_list_surface_formats(icd_surface, wsi_device, formats);

   for (unsigned i = 0; i < count; i++) {
      vk_outarray_append_typed(VkSurfaceFormatKHR, &out, f) {
         f->format = formats[i].format;
         f->colorSpace = formats[i].color_space;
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

   struct wsi_win32_surface_format formats[WSI_WIN32_SURFACE_FORMATS_MAX];
   const unsigned count = wsi_win32_list_surface_formats(icd_surface, wsi_device, formats);

   for (unsigned i = 0; i < count; i++) {
      vk_outarray_append_typed(VkSurfaceFormat2KHR, &out, f) {
         assert(f->sType == VK_STRUCTURE_TYPE_SURFACE_FORMAT_2_KHR);
         f->surfaceFormat.format = formats[i].format;
         f->surfaceFormat.colorSpace = formats[i].color_space;
      }
   }

   return vk_outarray_status(&out);
}

static DXGI_COLOR_SPACE_TYPE
wsi_win32_dxgi_color_space(VkColorSpaceKHR color_space)
{
   switch (color_space) {
   case VK_COLOR_SPACE_HDR10_ST2084_EXT:
      return DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020;
   case VK_COLOR_SPACE_EXTENDED_SRGB_LINEAR_EXT:
      return DXGI_COLOR_SPACE_RGB_FULL_G10_NONE_P709;
   default:
      return DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709;
   }
}

/* The GDI path composes through DWM. FIFO waits for the next composition
 * (DwmFlush) before the image is released; IMMEDIATE releases the image as
 * soon as the BitBlt into the redirection surface has completed, so an
 * application with vsync off (DXGI SyncInterval 0) is no longer quantised
 * to the compositor's 60 Hz. DWM still shows at most one frame per refresh.
 */
static const VkPresentModeKHR present_modes_gdi[] = {
   VK_PRESENT_MODE_FIFO_KHR,
   VK_PRESENT_MODE_IMMEDIATE_KHR,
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
   const struct wsi_win32_format *format = wsi_win32_find_format(vk_format);
   return format ? format->resource : DXGI_FORMAT_UNKNOWN;
}

static void
wsi_win32_route_log(struct wsi_win32_swapchain *chain, const char *fmt, ...)
{
   const struct wsi_device *wsi = chain->base.wsi;
   if (!wsi->win32.route_log)
      return;
   char line[256];
   va_list args;
   va_start(args, fmt);
   vsnprintf(line, sizeof(line), fmt, args);
   va_end(args);
   wsi->win32.route_log(chain->base.device, line);
}

/* One line per stage per chain, while the route has not proved itself, so that a freeze names the
 * call that did not return without a debugger on the machine. Silent for the GDI path and
 * for a route that has completed a present and an acquire.
 *
 * The gate is a bit per stage of this chain, not the route's presented flag: on 2026-10-09 the flag
 * went true when Present1 returned and silenced the acquire of the next frame, which is the call
 * that froze.
 */
static void
wsi_win32_stage_log(struct wsi_win32_swapchain *chain, enum wsi_win32_present_stage stage)
{
   if (!chain->is_dxgi || wsi_win32_route_presented(&chain->wsi->route))
      return;
   if (!wsi_win32_stage_first(&chain->stage_log_bits, stage))
      return;
   wsi_win32_route_log(chain, "chain %p: first present stage %s at %llu ms", (void *)chain,
                       wsi_win32_present_stage_name(stage),
                       (unsigned long long)((os_time_get_nano() - chain->created_ns) / 1000000u));
}

/* The presenter's removal reason, and whether it could be read at all.
 *
 * S_OK from ID3D12Device::GetDeviceRemovedReason means a live device, so "could not be read" and
 * "alive" must not come out as the same value: round 4 returned S_OK for a driver that gave the WSI
 * no get_d3d12_device hook, which reads as a live presenter on evidence nobody has. The answer is
 * therefore a bool and an out parameter (V1, wsi_win32_presenter_state in wsi_win32_deadline.h).
 */
static bool
wsi_win32_device_removed_reason(struct wsi_win32_swapchain *chain, HRESULT *out_reason)
{
   const struct wsi_device *wsi = chain->base.wsi;
   *out_reason = S_OK;
   if (!wsi->win32.get_d3d12_device)
      return false;
   ID3D12Device *device = (ID3D12Device *)wsi->win32.get_d3d12_device(chain->base.device);
   if (!device)
      return false;
   *out_reason = device->GetDeviceRemovedReason();
   return true;
}

/* What is established about the presenter, from the two readings there are. image is the image whose
 * shared blit fence is read for the UINT64_MAX removal sentinel, or UINT32_MAX for no fence reading.
 * The log line names the state and both readings, so a lab record says which of the three it was.
 */
static enum wsi_win32_presenter_state
wsi_win32_presenter_read(struct wsi_win32_swapchain *chain, uint32_t image)
{
   HRESULT reason = S_OK;
   const bool reason_read = wsi_win32_device_removed_reason(chain, &reason);
   bool fence_read = false;
   uint64_t fence_value = 0;

   if (image != WSI_WIN32_ROUTE_ERROR_NO_IMAGE && chain->d3d12_blit_fences &&
       image < chain->base.image_count && chain->d3d12_blit_fences[image]) {
      fence_value = chain->d3d12_blit_fences[image]->GetCompletedValue();
      fence_read = true;
   }

   const enum wsi_win32_presenter_state state =
      wsi_win32_presenter_state(reason_read, (uint32_t)reason, fence_read, fence_value);
   wsi_win32_route_log(chain, "chain %p: presenter %s: removed reason %s0x%08lx, blit fence of "
                       "image %u %s%" PRIu64, (void *)chain,
                       wsi_win32_presenter_state_name(state), reason_read ? "" : "unread ",
                       (unsigned long)reason, image, fence_read ? "" : "unread ", fence_value);
   return state;
}

/* The removal reason as a bare number, for the error ledger. 0 when it could not be read, which the
 * ledger's own line says.
 */
static uint32_t
wsi_win32_removed_reason_value(struct wsi_win32_swapchain *chain)
{
   HRESULT reason = S_OK;
   if (!wsi_win32_device_removed_reason(chain, &reason))
      return 0u;
   return (uint32_t)reason;
}

/* V2. One D3D12 call of the route failed. The first such call of the process is kept and logged with
 * its name, its HRESULT, the presenter's removal reason read immediately afterwards and the image it
 * was for; later ones are counted by nothing and written by nothing, because the first one caused
 * them. Always on: no switch, one line, and the budget is one record per process.
 */
static void
wsi_win32_route_failed(struct wsi_win32_swapchain *chain, const char *call, HRESULT hr,
                       uint32_t image)
{
   const uint32_t reason = wsi_win32_removed_reason_value(chain);
   if (!wsi_win32_route_note_error(&chain->wsi->error, call, (uint32_t)hr, reason, image))
      return;
   wsi_win32_route_log(chain, "chain %p: FIRST route failure: %s hr=0x%08lx image %u, presenter "
                       "removed reason 0x%08lx", (void *)chain, call, (unsigned long)hr, image,
                       (unsigned long)reason);
}

/* Releases the queue work a dead route left waiting on its shared blit timelines, as far as it can
 * PROVE it is allowed to.
 *
 * The rule and the reason are wsi_win32_route_retire_action in wsi_win32_deadline.h: the
 * application's second submission per presented image waits for the value only the presenter's D3D12
 * Signal can reach, and a presenter that is gone leaves that wait outstanding for the life of the
 * process. The application then freezes not in a call of ours but in its own recovery -
 * vkDeviceWaitIdle of a resize path, which has no timeout - and no deadline of this route reaches it.
 *
 * Every image of the chain is considered, not only the one whose wait expired: a two-image chain had
 * both presented, and the one that is not being acquired carries the same outstanding wait.
 *
 * What round 4b adds is the proof the signal needs (V1). A host signal of a timeline may only raise
 * it above its current value and must stay below any PENDING signal
 * (VUID-VkSemaphoreSignalInfo-value-03258/03259), and the application's own first submission signals
 * the value one below ours. So each image is released only when the presenter is proved REMOVED and
 * the semaphore reads exactly that one-below value; when it reads lower, the first submission is
 * still pending and this function waits for it, bounded, once, and asks again. An image it still
 * cannot release is reported as outstanding, and the caller answers the application VK_ERROR_DEVICE_LOST
 * instead of pretending a frame completed.
 *
 * What the review of round 4b adds is the second half of that proof. The semaphore reading "one
 * below the timeline value" only means the presenter owes one value when the timeline value IS the
 * presenter's; after a blit that failed it is the application's own pending signal, and signalling
 * past it is the very thing 03259 forbids. So each image is asked whether the presenter's Signal for
 * the value it carries was accepted (wsi_win32_image_debt, written in wsi_dxgi_blit), and an image
 * the presenter owes nothing for has nothing of ours outstanding behind it at all - the second
 * submission was never made.
 *
 * The question names the value, because the entry moves without the debt: wsi_common.c:2768
 * pre-increments it to W+1 for the application's next submission, and the clear of the debt lives
 * inside wsi_dxgi_blit, which wsi_common.c:2820-2821 skips when that submission fails. A debt
 * recorded for W read against an entry of W+1 answers "nothing owed" here, not "owed".
 *
 * Returns true when at least one image is left with an outstanding wait of ours.
 */
static bool
wsi_win32_retire_blit_waits(struct wsi_win32_swapchain *chain,
                            enum wsi_win32_presenter_state presenter)
{
   const struct wsi_device *wsi = chain->base.wsi;
   bool outstanding = false;

   if (!chain->is_dxgi || !chain->base.blit.semaphores || !chain->base.blit.timeline_values ||
       !wsi->SignalSemaphore || !wsi->GetSemaphoreCounterValue)
      return false;

   for (uint32_t i = 0; i < chain->base.image_count; i++) {
      const VkSemaphore semaphore = chain->base.blit.semaphores[i];
      const uint64_t want_present = chain->direct_copy
         ? (i < WSI_IFLIP_BUFFERS_MAX ? chain->direct_present_done[i] : 0)
         : chain->base.blit.timeline_values[i];
      /* Whether that value is the presenter's at all. A blit that failed left the application's own
       * pending value there, and nothing of ours waits for it. The question is asked about THIS
       * value: a debt recorded against an older one (the entry moves to W+1 for the application's
       * next submission before that submission is made, wsi_common.c:2768) is not a debt for it.
       */
      const bool owes = wsi_win32_image_debt_owed(&chain->images[i].debt, want_present);
      uint64_t want = 0, have = 0;

      if (semaphore == VK_NULL_HANDLE)
         continue;
      if (wsi->GetSemaphoreCounterValue(chain->base.device, semaphore, &have) != VK_SUCCESS) {
         outstanding = outstanding || (owes && want_present != 0);
         continue;
      }

      if (chain->direct_copy) {
         /* Stage 1B direct copy: Vulkan QueueSubmit2 signals are always odd (1, 3, 5, ...) and
          * D3D12 presenter Signals are always even (2, 4, 6, ...). When the presenter is proved
          * REMOVED and owes want_present, advance step-by-step from have to want_present:
          * - if have is even, bounded-wait for Vulkan's pending odd signal (have + 1) so we never
          *   signal past a pending Vulkan signal (VUID-VkSemaphoreSignalInfo-value-03259);
          * - if have is odd, host-signal the even presenter milestone (have + 1), unblocking any
          *   Vulkan QueueSubmit2 waiting on it (and strictly below its odd signal >= have + 3).
          */
         if (!want_present || have >= want_present || !owes)
            continue;
         if (presenter != WSI_WIN32_PRESENTER_REMOVED) {
            outstanding = true;
            wsi_win32_route_log(chain, "chain %p: backbuffer %u: direct-copy timeline NOT "
                                "signalled from CPU: presenter %s, semaphore %" PRIu64
                                ", owed %" PRIu64, (void *)chain, i,
                                wsi_win32_presenter_state_name(presenter), have, want_present);
            continue;
         }
         for (unsigned step = 0; step < 64u && have < want_present; step++) {
            if ((have & 1u) == 0u) {
               const uint64_t wait_value = have + 1u;
               if (!wsi->WaitSemaphores)
                  break;
               const VkSemaphoreWaitInfo wait_info = {
                  VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO,
                  NULL,
                  0,
                  1,
                  &semaphore,
                  &wait_value,
               };
               const VkResult waited = wsi->WaitSemaphores(chain->base.device, &wait_info,
                                                           WSI_WIN32_ROUTE_RETIRE_DEADLINE_NS);
               if (waited != VK_SUCCESS ||
                   wsi->GetSemaphoreCounterValue(chain->base.device, semaphore, &have) != VK_SUCCESS ||
                   have < wait_value) {
                  wsi_win32_route_log(chain, "chain %p: backbuffer %u: direct-copy retire wait "
                                      "for Vulkan signal %" PRIu64 " returned %d (have %" PRIu64 ")",
                                      (void *)chain, i, wait_value, (int)waited, have);
                  break;
               }
               continue;
            }
            const uint64_t next_even = have + 1u;
            const VkSemaphoreSignalInfo signal_info = {
               VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO,
               NULL,
               semaphore,
               next_even,
            };
            const VkResult result = wsi->SignalSemaphore(chain->base.device, &signal_info);
            wsi_win32_route_log(chain, "chain %p: backbuffer %u: direct-copy timeline signalled "
                                "from CPU, %" PRIu64 " -> %" PRIu64 " (%d)", (void *)chain, i,
                                have, next_even, (int)result);
            if (result != VK_SUCCESS)
               break;
            if (wsi->GetSemaphoreCounterValue(chain->base.device, semaphore, &have) != VK_SUCCESS)
               have = next_even;
         }
         if (have < want_present)
            outstanding = true;
         continue;
      }

      enum wsi_win32_retire_action action =
         wsi_win32_route_retire_action(presenter, owes, want_present, have, &want);

      /* The application's own signal of the value below ours has not completed yet. It runs on the
       * application's own device, which is not the one that died, so it is expected to be satisfied
       * at once or never. Wait for it once, inside a bound of its own, and read the semaphore again.
       */
      if (action == WSI_WIN32_RETIRE_REFUSE && presenter == WSI_WIN32_PRESENTER_REMOVED &&
          wsi->WaitSemaphores) {
         const uint64_t wait_value = wsi_win32_route_retire_wait_value(want_present, have);
         if (wait_value) {
            const VkSemaphoreWaitInfo wait_info = {
               VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO,
               NULL,
               0,
               1,
               &semaphore,
               &wait_value,
            };
            const VkResult waited = wsi->WaitSemaphores(chain->base.device, &wait_info,
                                                        WSI_WIN32_ROUTE_RETIRE_DEADLINE_NS);
            if (waited == VK_SUCCESS &&
                wsi->GetSemaphoreCounterValue(chain->base.device, semaphore, &have) == VK_SUCCESS)
               action = wsi_win32_route_retire_action(presenter, owes, want_present, have, &want);
            wsi_win32_route_log(chain, "chain %p: image %u: waited %" PRIu64 " ms for the "
                                "application's own signal %" PRIu64 " (%d), semaphore now %" PRIu64,
                                (void *)chain, i,
                                WSI_WIN32_ROUTE_RETIRE_DEADLINE_NS / 1000000ull, wait_value,
                                (int)waited, have);
         }
      }

      if (action == WSI_WIN32_RETIRE_NOTHING) {
         /* The aliased reading the review of round 4b caught: a value below the timeline value, and
          * the presenter owes nothing for it. Said once per image, so a lab record shows that the
          * host declined to signal because the blit failed and not because nothing was presented.
          */
         if (want_present && !owes && have < want_present)
            wsi_win32_route_log(chain, "chain %p: image %u: nothing of ours is outstanding: the "
                                "presenter accepted no signal for %" PRIu64 ", so that value is the "
                                "application's own pending signal (semaphore %" PRIu64 ")",
                                (void *)chain, i, want_present, have);
         continue;
      }

      if (action == WSI_WIN32_RETIRE_REFUSE) {
         outstanding = true;
         wsi_win32_route_log(chain, "chain %p: image %u: the shared blit timeline is NOT signalled "
                             "from the CPU: presenter %s, semaphore %" PRIu64 ", the presenter's "
                             "value %" PRIu64 ". Signalling it would pass a pending signal "
                             "(VUID-VkSemaphoreSignalInfo-value-03259)", (void *)chain, i,
                             wsi_win32_presenter_state_name(presenter), have, want_present);
         continue;
      }

      const VkSemaphoreSignalInfo signal_info = {
         VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO,
         NULL,
         semaphore,
         want,
      };
      const VkResult result = wsi->SignalSemaphore(chain->base.device, &signal_info);
      if (result != VK_SUCCESS)
         outstanding = true;
      wsi_win32_route_log(chain, "chain %p: image %u: the shared blit timeline signalled from the "
                          "CPU, %" PRIu64 " -> %" PRIu64 " (%d), so the submission the dead route "
                          "left waiting can complete", (void *)chain, i, have, want, (int)result);
   }

   return outstanding;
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

   if (hr != S_OK) {
      wsi_win32_route_failed(chain, "ID3D12Device::CreateCommittedResource", hr,
                             WSI_WIN32_ROUTE_ERROR_NO_IMAGE);
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;
   }

   if (out_handle) {
      hr = d3d12_device->CreateSharedHandle((ID3D12DeviceChild *)win32_image->dxgi.blit_res,
                                            NULL,
                                            GENERIC_ALL,
                                            NULL,
                                            out_handle);
      if (hr != S_OK) {
         wsi_win32_route_failed(chain, "ID3D12Device::CreateSharedHandle", hr,
                                WSI_WIN32_ROUTE_ERROR_NO_IMAGE);
         win32_image->dxgi.blit_res->Release();
         win32_image->dxgi.blit_res = NULL;
         return VK_ERROR_OUT_OF_DEVICE_MEMORY;
      }
   }

   return VK_SUCCESS;
}

/* The copy lists of one image and the allocator they record from. Called on every path that
 * cannot finish recording them, and by the release of the image's DXGI buffers.
 */
static void
wsi_win32_image_release_dxgi_lists(struct wsi_win32_image *image)
{
   for (unsigned buffer = 0; buffer < WSI_IFLIP_BUFFERS_MAX; buffer++) {
      if (image->dxgi.cmd_lists[buffer]) {
         image->dxgi.cmd_lists[buffer]->Release();
         image->dxgi.cmd_lists[buffer] = NULL;
      }
   }
   if (image->dxgi.cmd_alloc) {
      image->dxgi.cmd_alloc->Release();
      image->dxgi.cmd_alloc = NULL;
   }
}

static VkResult
wsi_dxgi_create_blit_context(struct wsi_win32_swapchain *chain,
                             struct wsi_win32_image *win32_image)
{
   struct wsi_device *wsi_device = chain->wsi->wsi;
   ID3D12Device *d3d12_device;
   ID3D12Resource *src = win32_image->dxgi.blit_res;
   const unsigned buffers = chain->iflip.buffer_count;
   HRESULT hr;

   /* M15.14: the destinations are the chain's back buffers, which are the swapchain_res of the
    * images, so every image of the chain must exist before this runs (wsi_dxgi_record_blits).
    */
   if (!src || !buffers || buffers > WSI_IFLIP_BUFFERS_MAX)
      return VK_ERROR_INITIALIZATION_FAILED;

   d3d12_device = (ID3D12Device *)wsi_device->win32.get_d3d12_device(chain->base.device);
   hr = d3d12_device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT,
                                             IID_PPV_ARGS(&win32_image->dxgi.cmd_alloc));
   if (FAILED(hr)) {
      wsi_win32_route_failed(chain, "ID3D12Device::CreateCommandAllocator", hr,
                             WSI_WIN32_ROUTE_ERROR_NO_IMAGE);
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;
   }

   /* One list per back buffer. They are recorded one after the other and closed, so only one of
    * them ever records from the allocator at a time, and none is ever reset: a closed list may be
    * executed again for the life of the chain.
    */
   for (unsigned buffer = 0; buffer < buffers; buffer++) {
      ID3D12Resource *dst = chain->images[buffer].dxgi.swapchain_res;

      if (!dst) {
         wsi_win32_route_log(chain, "chain %p: back buffer %u absent when the copy of image %u was "
                             "recorded", (void *)chain, buffer,
                             (unsigned)(win32_image - chain->images));
         wsi_win32_image_release_dxgi_lists(win32_image);
         return VK_ERROR_INITIALIZATION_FAILED;
      }

      hr = d3d12_device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT,
                                           win32_image->dxgi.cmd_alloc, NULL,
                                           IID_PPV_ARGS(&win32_image->dxgi.cmd_lists[buffer]));
      if (FAILED(hr)) {
         wsi_win32_route_failed(chain, "ID3D12Device::CreateCommandList", hr,
                                WSI_WIN32_ROUTE_ERROR_NO_IMAGE);
         /* The pointer goes with the reference: wsi_win32_image_release_dxgi_buffers releases
          * whatever is still in the image, so a released allocator left in place would be released
          * twice.
          */
         win32_image->dxgi.cmd_lists[buffer] = NULL;
         wsi_win32_image_release_dxgi_lists(win32_image);
         return VK_ERROR_OUT_OF_DEVICE_MEMORY;
      }

      ID3D12GraphicsCommandList *cmd_list = win32_image->dxgi.cmd_lists[buffer];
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

      /* V2. Close is where a recording error is reported (local sdk-api
       * nf-d3d12-id3d12graphicscommandlist-close.md:59-75), and round 4 dropped its HRESULT. A
       * list that did not close must never be executed: ExecuteCommandLists of an invalid list is
       * one of the documented reasons the runtime removes the device (:71-79), and that removal
       * would then be the thing a later timeout could not explain. The chain's creation fails
       * instead, which the caller turns into CPU images.
       */
      hr = cmd_list->Close();
      if (FAILED(hr)) {
         wsi_win32_route_failed(chain, "ID3D12GraphicsCommandList::Close", hr,
                                WSI_WIN32_ROUTE_ERROR_NO_IMAGE);
         wsi_win32_image_release_dxgi_lists(win32_image);
         return VK_ERROR_INITIALIZATION_FAILED;
      }
   }

   return VK_SUCCESS;
}

static void
wsi_win32_image_release_direct_copy_cmds(struct wsi_win32_image *image)
{
   struct wsi_win32_swapchain *chain = image->chain;
   const struct wsi_device *wsi = chain ? chain->base.wsi : NULL;

   for (unsigned buffer = 0; buffer < WSI_IFLIP_BUFFERS_MAX; buffer++) {
      VkCommandBuffer *cmds = image->dxgi.direct_copy_cmds[buffer];
      if (!cmds)
         continue;
      if (chain && wsi && chain->base.cmd_pools) {
         for (uint32_t qf = 0; qf < wsi->queue_family_count; qf++) {
            if (chain->base.cmd_pools[qf] && cmds[qf] != VK_NULL_HANDLE) {
               wsi->FreeCommandBuffers(chain->base.device, chain->base.cmd_pools[qf],
                                       1, &cmds[qf]);
            }
         }
      }
      if (chain)
         vk_free(&chain->base.alloc, cmds);
      image->dxgi.direct_copy_cmds[buffer] = NULL;
   }
}

static VkResult
wsi_dxgi_record_direct_copy(struct wsi_win32_swapchain *chain,
                            struct wsi_win32_image *src_image)
{
   const struct wsi_device *wsi = chain->base.wsi;
   const unsigned buffers = chain->iflip.buffer_count;
   const uint32_t qf_count = wsi->queue_family_count;

   if (!buffers || buffers > WSI_IFLIP_BUFFERS_MAX || !chain->base.cmd_pools || !qf_count)
      return VK_ERROR_INITIALIZATION_FAILED;

   for (unsigned buffer = 0; buffer < buffers; buffer++) {
      VkImage dst_image = chain->images[buffer].base.blit.image;
      if (dst_image == VK_NULL_HANDLE) {
         wsi_win32_image_release_direct_copy_cmds(src_image);
         return VK_ERROR_INITIALIZATION_FAILED;
      }

      VkCommandBuffer *cmds = (VkCommandBuffer *)vk_zalloc(
         &chain->base.alloc, sizeof(VkCommandBuffer) * qf_count, 8,
         VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
      if (!cmds) {
         wsi_win32_image_release_direct_copy_cmds(src_image);
         return VK_ERROR_OUT_OF_HOST_MEMORY;
      }
      src_image->dxgi.direct_copy_cmds[buffer] = cmds;

      for (uint32_t qf = 0; qf < qf_count; qf++) {
         if (!chain->base.cmd_pools[qf])
            continue;

         const VkCommandBufferAllocateInfo alloc_info = {
            VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
            NULL,
            chain->base.cmd_pools[qf],
            VK_COMMAND_BUFFER_LEVEL_PRIMARY,
            1,
         };
         VkCommandBuffer cmd = VK_NULL_HANDLE;
         VkResult result = wsi->AllocateCommandBuffers(chain->base.device, &alloc_info, &cmd);
         if (result != VK_SUCCESS) {
            wsi_win32_image_release_direct_copy_cmds(src_image);
            return result;
         }
         cmds[qf] = cmd;

         const VkCommandBufferBeginInfo begin_info = {
            VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            NULL,
            0,
            NULL,
         };
         result = wsi->BeginCommandBuffer(cmd, &begin_info);
         if (result != VK_SUCCESS) {
            wsi_win32_image_release_direct_copy_cmds(src_image);
            return result;
         }

         VkImageMemoryBarrier barriers[2] = {
            {
               VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
               NULL,
               0,
               VK_ACCESS_TRANSFER_READ_BIT,
               VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
               VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
               VK_QUEUE_FAMILY_IGNORED,
               VK_QUEUE_FAMILY_IGNORED,
               src_image->base.image,
               { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 },
            },
            {
               VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
               NULL,
               0,
               VK_ACCESS_TRANSFER_WRITE_BIT,
               VK_IMAGE_LAYOUT_UNDEFINED,
               VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
               VK_QUEUE_FAMILY_IGNORED,
               VK_QUEUE_FAMILY_IGNORED,
               dst_image,
               { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 },
            },
         };
         wsi->CmdPipelineBarrier(cmd,
                                 VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                                 VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 0, 0, NULL, 0, NULL, 2, barriers);

         const VkImageCopy region = {
            { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
            { 0, 0, 0 },
            { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
            { 0, 0, 0 },
            { chain->extent.width, chain->extent.height, 1 },
         };
         wsi->CmdCopyImage(cmd,
                           src_image->base.image,
                           VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                           dst_image,
                           VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                           1, &region);

         barriers[0].srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
         barriers[0].dstAccessMask = 0;
         barriers[0].oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
         barriers[0].newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
         barriers[1].srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
         barriers[1].dstAccessMask = 0;
         barriers[1].oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
         barriers[1].newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
         wsi->CmdPipelineBarrier(cmd,
                                 VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                                 0, 0, NULL, 0, NULL, 2, barriers);

         result = wsi->EndCommandBuffer(cmd);
         if (result != VK_SUCCESS) {
            wsi_win32_image_release_direct_copy_cmds(src_image);
            return result;
         }
      }
   }

   return VK_SUCCESS;
}

/* M15.14: the copies of every image into every back buffer, recorded once the whole chain exists.
 * Until this runs no image has a copy list, and wsi_dxgi_blit presents without one, so this pass
 * must come before the chain is handed to the application.
 */
static VkResult
wsi_dxgi_record_blits(struct wsi_win32_swapchain *chain)
{
   if (!chain->is_dxgi || chain->base.blit.type == WSI_SWAPCHAIN_NO_BLIT)
      return VK_SUCCESS;

   if (chain->direct_copy) {
      for (uint32_t image = 0; image < chain->base.image_count; image++) {
         VkResult result = wsi_dxgi_record_direct_copy(chain, &chain->images[image]);
         if (result != VK_SUCCESS)
            return result;
      }
      return VK_SUCCESS;
   }

   for (uint32_t image = 0; image < chain->base.image_count; image++) {
      if (!chain->images[image].dxgi.blit_res)
         continue;                   /* a driver that renders into the back buffer: no copy */
      VkResult result = wsi_dxgi_create_blit_context(chain, &chain->images[image]);
      if (result != VK_SUCCESS)
         return result;
   }
   return VK_SUCCESS;
}

static void
wsi_dxgi_destroy_blit_context(struct wsi_win32_swapchain *chain,
                              struct wsi_win32_image *win32_image)
{
   (void)chain;
   wsi_win32_image_release_dxgi_lists(win32_image);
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
   const struct wsi_device *wsi = chain->wsi;

   /* The Vulkan image aliases the D3D12 resource; the driver confirms that both describe the
    * memory the same way (for a linear image: the same row pitch) before the chain uses it.
    */
   if (wsi->win32.check_blit_image) {
      VkResult result = wsi->win32.check_blit_image(chain->device, image->image, image->memory);
      if (result != VK_SUCCESS)
         return result;
   }

   /* M15.14: the copy lists are recorded by wsi_dxgi_record_blits, after every image of the chain
    * has its back buffer. One image's copy now has a destination per back buffer, and the other
    * images' back buffers do not exist yet at this point.
    */
   (void)win32_chain;
   (void)win32_image;
   return VK_SUCCESS;
}

static VkResult
wsi_dxgi_blit(struct wsi_swapchain *drv_chain, uint32_t image_index)
{
   struct wsi_win32_swapchain *chain = (struct wsi_win32_swapchain *)drv_chain;
   struct wsi_win32_image *win32_image = &chain->images[image_index];
   struct wsi_device *wsi_device = chain->wsi->wsi;

   /* The presenter owes this image nothing until its Signal below is accepted. Everything that
    * returns from here on leaves the application's own pending value in timeline_values[image_index],
    * and the retirement must not read that as a value the presenter still has to reach
    * (VUID-VkSemaphoreSignalInfo-value-03259; wsi_win32_image_debt in wsi_win32_deadline.h). The
    * previous cycle's debt is not lost by this: the application acquired this image to get here, and
    * that acquire waited for the fence the previous cycle's second submission signals.
    */
   wsi_win32_image_debt_reset(&win32_image->debt);

   ID3D12CommandQueue *queue = (ID3D12CommandQueue *)
      wsi_device->win32.get_d3d12_command_queue(chain->base.device);
   if (!queue)
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;

   /* V2. Every HRESULT on this path is read, and a failure stops the enqueueing that depends on it.
    * Why it matters more here than anywhere else in the file: wsi_common_queue_present skips the
    * application's SECOND submission and the present itself when this function does not return
    * VK_SUCCESS (wsi_common.c:2831-2832, 2887-2888), so a reported failure leaves nothing waiting on
    * the shared timeline, while a swallowed one left the application waiting for a copy that was
    * never enqueued and the first diagnostic came two seconds later from a timeout that could name
    * nothing.
    *
    * The queue's Wait is GPU-side and returns before the GPU does anything (local sdk-api
    * nf-d3d12-id3d12commandqueue-wait.md:50), so its HRESULT is the only thing it tells us; the
    * acquire that waits for this copy is the bounded end of it (wsi_win32_deadline.h).
    */
   uint64_t wait_value = chain->base.blit.timeline_values[image_index];
   wsi_win32_stage_log(chain, WSI_WIN32_STAGE_FENCE_WAIT);
   HRESULT hr = queue->Wait(chain->d3d12_blit_fences[image_index], wait_value);
   if (FAILED(hr)) {
      wsi_win32_route_failed(chain, "ID3D12CommandQueue::Wait", hr, image_index);
      return VK_ERROR_DEVICE_LOST;
   }

   /* M15.14: the copy goes into the buffer DXGI is about to show, which need not be the image's
    * own index any more (wsi_win32_iflip.h). GetCurrentBackBufferIndex is the only thing that says
    * which buffer the next Present1 will show, and the list for that buffer was recorded at
    * creation. An index outside the chain's buffers would copy into nothing, so it fails the
    * present instead: the copy that did not happen is a frame of the previous content.
    */
   ID3D12GraphicsCommandList *copy = NULL;
   if (!chain->detached && chain->dxgi) {
      const UINT buffer = chain->dxgi->GetCurrentBackBufferIndex();
      const unsigned list = wsi_iflip_list_index(buffer, chain->iflip.buffer_count);

      if (list == WSI_IFLIP_LIST_NONE) {
         wsi_win32_route_log(chain, "chain %p: back buffer index %u outside the chain's %u buffers",
                             (void *)chain, (unsigned)buffer, chain->iflip.buffer_count);
         wsi_win32_route_failed(chain, "IDXGISwapChain3::GetCurrentBackBufferIndex", E_UNEXPECTED,
                                image_index);
         return VK_ERROR_DEVICE_LOST;
      }
      copy = win32_image->dxgi.cmd_lists[list];
   }

   /* A detached chain gave its DXGI buffers to a newer chain: keep the fence order, skip the copy. */
   if (copy) {
      ID3D12CommandList *cmd_lists[] = {(ID3D12CommandList *)copy};
      wsi_win32_stage_log(chain, WSI_WIN32_STAGE_EXECUTE);
      queue->ExecuteCommandLists(1, cmd_lists);
      /* ExecuteCommandLists returns void, and an invalid list or state transition is one of the
       * documented reasons the runtime removes the device (nf-d3d12-id3d12commandqueue-
       * executecommandlists.md:71-79). The removal reason read right here is the only thing that
       * names this call as the one that did it.
       */
      const uint32_t removed = wsi_win32_removed_reason_value(chain);
      if (removed) {
         wsi_win32_route_failed(chain, "ID3D12CommandQueue::ExecuteCommandLists",
                                (HRESULT)removed, image_index);
         return VK_ERROR_DEVICE_LOST;
      }
   }

   /* The timeline value is raised only for a Signal that was accepted. A Signal that failed with the
    * value already raised would leave the chain claiming the presenter owes a value nothing waits
    * for, and the retirement rule would then read an outstanding wait that does not exist.
    */
   const uint64_t signal_value = chain->base.blit.timeline_values[image_index] + 1;
   wsi_win32_stage_log(chain, WSI_WIN32_STAGE_SIGNAL);
   hr = queue->Signal(chain->d3d12_blit_fences[image_index], signal_value);
   if (FAILED(hr)) {
      wsi_win32_route_failed(chain, "ID3D12CommandQueue::Signal", hr, image_index);
      return VK_ERROR_DEVICE_LOST;
   }
   chain->base.blit.timeline_values[image_index] = signal_value;
   /* After the value, never before it, and with the value it was accepted for: a retirement that
    * saw the debt against the application's own value would host-signal past a pending signal,
    * which is the defect this order prevents, and a retirement that saw it against a value the
    * entry has since moved past would host-signal a value nobody promised, which is what naming the
    * value prevents.
    */
   wsi_win32_image_debt_note_signalled(&win32_image->debt, signal_value);

   return VK_SUCCESS;
}

/* Stage 1B direct copy: export DXGI backbuffer swapchain_res as an NT handle, import it into
 * Vulkan as a dedicated linear scanout image (image->blit.image / image->blit.memory), verify its
 * LB7A layout matches, and immediately close the NT handle. Any failure returns an error so the
 * caller can fall back cleanly to the D3D12 CopyResource path with zero leaks.
 */
static VkResult
wsi_dxgi_import_backbuffer(struct wsi_win32_swapchain *chain,
                           const struct wsi_image_info *info,
                           struct wsi_win32_image *win32_image,
                           uint32_t image_idx)
{
   const struct wsi_device *wsi = chain->base.wsi;
   struct wsi_image *image = &win32_image->base;
   ID3D12Device *d3d12_device =
      (ID3D12Device *)wsi->win32.get_d3d12_device(chain->base.device);

   if (!d3d12_device || !win32_image->dxgi.swapchain_res)
      return VK_ERROR_INITIALIZATION_FAILED;

   struct wsi_image_create_info blit_wsi = {
      VK_STRUCTURE_TYPE_WSI_IMAGE_CREATE_INFO_MESA,
      NULL,
      true,  /* scanout */
      false, /* blit_src */
   };
   VkExternalMemoryImageCreateInfo blit_ext_mem = {
      VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO,
      &blit_wsi,
      VK_EXTERNAL_MEMORY_HANDLE_TYPE_D3D12_RESOURCE_BIT,
   };
   const VkImageUsageFlags2CreateInfoKHR blit_usage2 = {
      VK_STRUCTURE_TYPE_IMAGE_USAGE_FLAGS_2_CREATE_INFO_KHR,
      &blit_ext_mem,
      VK_IMAGE_USAGE_2_TRANSFER_DST_BIT_KHR | VK_IMAGE_USAGE_2_COLOR_ATTACHMENT_BIT_KHR,
   };

   VkImageCreateInfo create = info->create;
   create.pNext = &blit_usage2;
   create.flags &= VK_IMAGE_CREATE_PROTECTED_BIT;
   create.tiling = VK_IMAGE_TILING_LINEAR;
   create.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
   create.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
   create.queueFamilyIndexCount = 0;
   create.pQueueFamilyIndices = NULL;
   create.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

   VkResult result = wsi->CreateImage(chain->base.device, &create,
                                      &chain->base.alloc, &image->blit.image);
   if (result != VK_SUCCESS)
      return result;

   HANDLE nt_handle = NULL;
   HRESULT hr = d3d12_device->CreateSharedHandle(
      (ID3D12DeviceChild *)win32_image->dxgi.swapchain_res,
      NULL, GENERIC_ALL, NULL, &nt_handle);
   if (FAILED(hr) || !nt_handle) {
      wsi_win32_route_log(chain, "chain %p: back buffer %u CreateSharedHandle failed hr=0x%08lx",
                          (void *)chain, image_idx, (unsigned long)hr);
      return VK_ERROR_INITIALIZATION_FAILED;
   }

   VkMemoryRequirements reqs;
   wsi->GetImageMemoryRequirements(chain->base.device, image->blit.image, &reqs);

   VkImportMemoryWin32HandleInfoKHR import_info = {
      VK_STRUCTURE_TYPE_IMPORT_MEMORY_WIN32_HANDLE_INFO_KHR,
      NULL,
      VK_EXTERNAL_MEMORY_HANDLE_TYPE_D3D12_RESOURCE_BIT,
      nt_handle,
      NULL,
   };
   VkMemoryDedicatedAllocateInfo dedicated_info = {
      VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO,
      &import_info,
      image->blit.image,
      VK_NULL_HANDLE,
   };
   VkMemoryAllocateInfo mem_info = {
      VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      &dedicated_info,
      reqs.size,
      info->select_blit_dst_memory_type(wsi, reqs.memoryTypeBits),
   };

   result = wsi->AllocateMemory(chain->base.device, &mem_info,
                                &chain->base.alloc, &image->blit.memory);
   /* Win32 import retains its own reference; close our NT handle immediately on both outcomes. */
   CloseHandle(nt_handle);
   if (result != VK_SUCCESS) {
      wsi_win32_route_log(chain, "chain %p: back buffer %u Vulkan D3D12_RESOURCE import failed (%d)",
                          (void *)chain, image_idx, (int)result);
      return result;
   }

   result = wsi->BindImageMemory(chain->base.device, image->blit.image, image->blit.memory, 0);
   if (result != VK_SUCCESS)
      return result;

   if (wsi->win32.check_blit_image) {
      result = wsi->win32.check_blit_image(chain->base.device, image->blit.image,
                                           image->blit.memory);
      if (result != VK_SUCCESS)
         return result;
   }

   /* Mark ONLY genuine scanout primary DXGI backbuffers (hwnd target, primary format admitted by
    * scanout plane, and ALLOW_DISPLAY heap) as WDDM2 primaries so Vulkan copy submits populate
    * D3DKMT_SUBMITCOMMAND::WrittenPrimaries[]. Non-primary allocations (composition chains,
    * scRGB FP16, stood-down formats, or legacy shared staging textures) must never enter
    * WrittenPrimaries (dxgkrnl returns STATUS_INVALID_PARAMETER 0xC000000D).
    */
   bool is_primary = chain->hwnd_target &&
      wsi_iflip_format_is_primary((uint32_t)chain->buffer_format, chain->iflip_plane_formats);
   if (is_primary) {
      D3D12_HEAP_PROPERTIES heap_props = {};
      D3D12_HEAP_FLAGS heap_flags = D3D12_HEAP_FLAG_NONE;
      if (SUCCEEDED(win32_image->dxgi.swapchain_res->GetHeapProperties(&heap_props, &heap_flags)))
         is_primary = (heap_flags & D3D12_HEAP_FLAG_ALLOW_DISPLAY) != 0;
   }
   if (is_primary && wsi->win32.mark_primary_memory) {
      result = wsi->win32.mark_primary_memory(chain->base.device, image->blit.memory);
      if (result != VK_SUCCESS)
         return result;
   }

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
   const HRESULT buffer_hr = chain->dxgi->GetBuffer(image_idx,
                                                    IID_PPV_ARGS(&win32_image->dxgi.swapchain_res));
   if (FAILED(buffer_hr)) {
      wsi_win32_route_failed(chain, "IDXGISwapChain::GetBuffer", buffer_hr, image_idx);
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;
   }

   if (chain->direct_copy) {
      VkResult result = wsi_dxgi_import_backbuffer(chain, info, win32_image, image_idx);
      if (result != VK_SUCCESS)
         return result;
   } else if (wsi->win32.create_image_memory) {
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

   if (!chain->direct_copy && !wsi->win32.create_image_memory)
      __vk_append_struct(&memory_info, &import_memory_info);

   const VkResult result = wsi->AllocateMemory(chain->base.device, &memory_info,
                                               &chain->base.alloc, &image->memory);

   /* V6. The NT handle wsi_dxgi_create_d3d12_resource made with CreateSharedHandle is OURS.
    * ref/Vulkan-Docs/chapters/memory.adoc:2466-2472: importing memory through
    * VkImportMemoryWin32HandleInfoKHR does not transfer ownership of the handle, and the application
    * must close it when it no longer needs it. RADV deliberately keeps the payload without consuming
    * the handle (radv_device_memory.c:198-205), so nothing below this line closes it either, and the
    * import path inherited from 2026-09-26 leaked one handle per swapchain image - every swapchain
    * recreation of a resizing or mode-switching game. The CloseHandle at the end of
    * wsi_win32_surface_create_swapchain_dxgi is a different handle: the exported SEMAPHORE.
    *
    * Closed on both outcomes. The imported VkDeviceMemory keeps the resource alive through its own
    * reference, and a failed import has nothing to keep the handle for.
    */
   if (import_memory_info.handle) {
      CloseHandle(import_memory_info.handle);
      import_memory_info.handle = NULL;
   }

   return result;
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
      if (params->direct_copy) {
         /* Stage 1B executes vkCmdCopyImage on the graphics/compute queue, not SDMA; keep
          * blit_src false so RADV preserves DCC on GPUs without SDMA compression (e.g. BC-250
          * GFX1013).
          */
         info->wsi.blit_src = false;
         info->finish_create = NULL;
      } else if (!wsi->win32.create_image_memory) {
         info->finish_create = wsi_dxgi_finish_create_image;
      }
   }

   /* Stage 1B direct copy keeps app images OPTIMAL+DCC and imports DXGI backbuffers as linear
    * blit destinations. Legacy D3D12 CopyResource path aliases a linear D3D12 shared resource.
    */
   if (!params->direct_copy && wsi->win32.linear_blit_image && !wsi->win32.create_image_memory)
      info->create.tiling = VK_IMAGE_TILING_LINEAR;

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

   image->base_initialized = true;
   VkIcdSurfaceWin32 *win32_surface = (VkIcdSurfaceWin32 *)create_info->surface;
   chain->wnd = win32_surface->hwnd;
   image->chain = chain;

   if (chain->is_dxgi)
      return VK_SUCCESS;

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

/* Waits until the D3D12 present queue has finished everything submitted so far: the copies of this
 * chain and of any chain that shares the queue. The caller needs this before it releases a back
 * buffer, a copy command list or the memory behind them.
 *
 * The wait has a deadline (WSI_WIN32_ROUTE_DEADLINE_NS). It was SetEventOnCompletion(1, NULL), which
 * blocks the calling thread with no deadline at all, and a queue whose own wait never completed then
 * froze the process with the GPU idle.
 *
 * V5: what this function ANSWERS is now the point of it. Round 4 returned void, and returned early
 * on a fence it could not create and on a Signal that failed, after which every caller released the
 * back buffers, the command lists, the imported memory and the D3D12 resources, or handed the DXGI
 * chain to a new swapchain and resized it. ref/win32-docs/desktop-src/direct3d12/binding-model.md:35
 * is the rule it broke: the application must make sure the GPU has finished referencing a resource
 * before it frees it, and a route marked dead is not a statement about a queue. So:
 *
 *   DRAINED  the drain fence reached 1: everything submitted before it has retired.
 *   REMOVED  the presenter's device is proved removed, which is the other state in which the queue
 *            will not read those objects again (see the enum's comment for what that assumes).
 *   UNPROVEN anything else - no fence, a failed Signal, an expired wait - and then the caller keeps
 *            every dependent object alive.
 *
 * On expiry the route is still retired, so the next swapchain of this instance takes CPU images. The
 * drain fence of an expired wait is not released either, because the queue's Signal of it is still
 * outstanding.
 */
static enum wsi_win32_flush_result
wsi_win32_flush_d3d12_queue(struct wsi_win32_swapchain *chain)
{
   const struct wsi_device *wsi = chain->base.wsi;
   if (!wsi->win32.get_d3d12_command_queue || !wsi->win32.get_d3d12_device)
      return WSI_WIN32_FLUSH_UNPROVEN;
   ID3D12CommandQueue *queue =
      (ID3D12CommandQueue *)wsi->win32.get_d3d12_command_queue(chain->base.device);
   ID3D12Device *device = (ID3D12Device *)wsi->win32.get_d3d12_device(chain->base.device);
   ID3D12Fence *fence = NULL;
   bool queue_keeps_fence = false;
   enum wsi_win32_flush_result result = WSI_WIN32_FLUSH_UNPROVEN;

   if (!queue || !device)
      return WSI_WIN32_FLUSH_UNPROVEN;

   HRESULT hr = device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence));
   if (FAILED(hr)) {
      wsi_win32_route_failed(chain, "ID3D12Device::CreateFence (queue drain)", hr,
                             WSI_WIN32_ROUTE_ERROR_NO_IMAGE);
      wsi_win32_route_log(chain, "chain %p: no drain fence (hr=0x%08lx): the queue's use of this "
                          "chain's resources is UNPROVEN", (void *)chain, (unsigned long)hr);
      return wsi_win32_presenter_read(chain, WSI_WIN32_ROUTE_ERROR_NO_IMAGE) ==
             WSI_WIN32_PRESENTER_REMOVED ? WSI_WIN32_FLUSH_REMOVED : WSI_WIN32_FLUSH_UNPROVEN;
   }

   hr = queue->Signal(fence, 1);
   if (FAILED(hr)) {
      wsi_win32_route_failed(chain, "ID3D12CommandQueue::Signal (queue drain)", hr,
                             WSI_WIN32_ROUTE_ERROR_NO_IMAGE);
      wsi_win32_route_log(chain, "chain %p: the drain Signal failed (hr=0x%08lx): the queue's use "
                          "of this chain's resources is UNPROVEN", (void *)chain,
                          (unsigned long)hr);
      result = wsi_win32_presenter_read(chain, WSI_WIN32_ROUTE_ERROR_NO_IMAGE) ==
               WSI_WIN32_PRESENTER_REMOVED ? WSI_WIN32_FLUSH_REMOVED : WSI_WIN32_FLUSH_UNPROVEN;
      fence->Release();
      return result;
   }

   const uint32_t deadline_ms = wsi_win32_wait_ms(WSI_WIN32_ROUTE_DEADLINE_NS);
   bool done = false;
   bool event_armed = false;
   HANDLE event = CreateEventW(NULL, FALSE, FALSE, NULL);
   if (event) {
      hr = fence->SetEventOnCompletion(1, event);
      if (FAILED(hr))
         wsi_win32_route_failed(chain, "ID3D12Fence::SetEventOnCompletion (queue drain)", hr,
                                WSI_WIN32_ROUTE_ERROR_NO_IMAGE);
      else
         event_armed = true;
   }
   if (event_armed) {
      done = WaitForSingleObject(event, deadline_ms) == WAIT_OBJECT_0;
   } else {
      /* No event to wait on: poll the fence to the same deadline instead of blocking. UINT64_MAX is
       * the removal sentinel and not a completed value, so it is not read as a drain.
       */
      const uint64_t end = os_time_get_nano() + WSI_WIN32_ROUTE_DEADLINE_NS;
      do {
         const uint64_t value = fence->GetCompletedValue();
         done = value != UINT64_MAX && value >= 1;
         if (done)
            break;
         Sleep(1);
      } while (os_time_get_nano() < end);
   }

   if (done) {
      result = WSI_WIN32_FLUSH_DRAINED;
   } else {
      const bool dead = wsi_win32_route_wait_expired(&chain->wsi->route);
      wsi_win32_route_log(chain, "chain %p: the D3D12 queue did not drain in %u ms%s",
                          (void *)chain, deadline_ms,
                          dead ? ", route off for this process (CPU images from now on)" : "");
      result = wsi_win32_presenter_read(chain, WSI_WIN32_ROUTE_ERROR_NO_IMAGE) ==
               WSI_WIN32_PRESENTER_REMOVED ? WSI_WIN32_FLUSH_REMOVED : WSI_WIN32_FLUSH_UNPROVEN;
      /* The Signal(fence, 1) is still outstanding: the queue may write this fence and signal the
       * armed event after this call returns, so keep both alive instead of dropping them here.
       * One fence/event per expiry is the price of not freeing objects the GPU scheduler still
       * names, and an expiry means the route is being abandoned anyway.
       */
      queue_keeps_fence = true;
   }
   if (event && (!event_armed || !queue_keeps_fence))
      CloseHandle(event);
   if (!queue_keeps_fence)
      fence->Release();

   wsi_win32_route_log(chain, "chain %p: queue drain %s", (void *)chain,
                       wsi_win32_flush_result_name(result));
   return result;
}

/* Bounded wait for any in-flight Stage 1B Vulkan copy submissions before destroying or
 * detaching imported DXGI backbuffers. Returns false if a queued image's fence did not retire.
 */
static bool
wsi_win32_drain_direct_copy_fences(struct wsi_win32_swapchain *chain)
{
   const struct wsi_device *wsi = chain->base.wsi;

   if (!chain->direct_copy || !chain->base.fences)
      return true;
   for (uint32_t i = 0; i < chain->base.image_count; i++) {
      if (chain->images[i].state != WSI_IMAGE_QUEUED ||
          chain->base.fences[i] == VK_NULL_HANDLE)
         continue;
      if (wsi->GetFenceStatus &&
          wsi->GetFenceStatus(chain->base.device, chain->base.fences[i]) == VK_SUCCESS)
         continue;
      VkResult res = wsi->WaitForFences(chain->base.device, 1, &chain->base.fences[i],
                                        true, WSI_WIN32_ROUTE_DEADLINE_NS);
      if (res != VK_SUCCESS) {
         wsi_win32_route_log(chain, "chain %p: direct-copy fence of image %u did not retire (%d)",
                             (void *)chain, i, (int)res);
         return false;
      }
   }
   return true;
}

/* Releases what ties an image to the DXGI swap chain's buffers: the back buffer, its D3D12 copy
 * command lists, and in Stage 1B direct-copy mode the pre-recorded Vulkan copy command buffers
 * and imported backbuffer VkImage/VkDeviceMemory. Both queues must be idle.
 */
static void
wsi_win32_image_release_dxgi_buffers(struct wsi_win32_image *image)
{
   wsi_win32_image_release_dxgi_lists(image);
   wsi_win32_image_release_direct_copy_cmds(image);
   if (image->chain && image->chain->direct_copy) {
      const struct wsi_device *wsi = image->chain->base.wsi;
      if (image->base.blit.image != VK_NULL_HANDLE) {
         wsi->DestroyImage(image->chain->base.device, image->base.blit.image,
                           &image->chain->base.alloc);
         image->base.blit.image = VK_NULL_HANDLE;
      }
      if (image->base.blit.memory != VK_NULL_HANDLE) {
         wsi->FreeMemory(image->chain->base.device, image->base.blit.memory,
                         &image->chain->base.alloc);
         image->base.blit.memory = VK_NULL_HANDLE;
      }
   }
   if (image->dxgi.swapchain_res) {
      image->dxgi.swapchain_res->Release();
      image->dxgi.swapchain_res = NULL;
   }
}

static void
wsi_win32_image_finish(struct wsi_win32_swapchain *chain,
                       const VkAllocationCallbacks *allocator,
                       struct wsi_win32_image *image)
{
   wsi_win32_image_release_dxgi_buffers(image);

   if(image->sw.bmp) {
      DeleteObject(image->sw.bmp);
      image->sw.bmp = NULL;
   }
   if (image->base_initialized) {
      wsi_destroy_image(&chain->base, &image->base);
      image->base_initialized = false;
   }

   /* The Vulkan memory that aliased it is gone; the D3D12 resource can go too. */
   if (image->dxgi.blit_res) {
      image->dxgi.blit_res->Release();
      image->dxgi.blit_res = NULL;
   }
}

static VkResult
wsi_win32_swapchain_destroy(struct wsi_swapchain *drv_chain,
                            const VkAllocationCallbacks *allocator)
{
   struct wsi_win32_swapchain *chain =
      (struct wsi_win32_swapchain *) drv_chain;

   wsi_win32_gdi_worker_stop(chain);

   /* V5. The drain decides what this teardown may touch. UNPROVEN means the presenter's queue may
    * still be reading this chain's back buffers, its copy command lists and the memory behind them,
    * and nothing below releases any of it: the chain and every reference in it are pinned and the
    * function returns. One leaked swapchain against a release of memory a live queue is reading.
    */
   enum wsi_win32_flush_result flushed =
      chain->is_dxgi ? wsi_win32_flush_d3d12_queue(chain) : WSI_WIN32_FLUSH_DRAINED;
   if (chain->direct_copy && flushed == WSI_WIN32_FLUSH_REMOVED) {
      /* Presenter is proved removed: retire any direct-copy presenter milestones BEFORE waiting on
       * Vulkan copy fences so blocked QueueSubmit2 calls unblock immediately instead of stalling.
       */
      (void)wsi_win32_retire_blit_waits(chain, WSI_WIN32_PRESENTER_REMOVED);
   }
   if (chain->direct_copy && wsi_win32_flush_releases(flushed) &&
       !wsi_win32_drain_direct_copy_fences(chain))
      flushed = WSI_WIN32_FLUSH_UNPROVEN;
   if (!wsi_win32_flush_releases(flushed)) {
      chain->resources_pinned = true;
      /* The application's own waits are still released where that is proved safe: they are waits on
       * the application's own device and they do not depend on this chain's D3D12 objects.
       */
      const enum wsi_win32_presenter_state presenter =
         wsi_win32_presenter_read(chain, WSI_WIN32_ROUTE_ERROR_NO_IMAGE);
      const bool outstanding = wsi_win32_retire_blit_waits(chain, presenter);
      if (chain->surface->current_swapchain == chain)
         chain->surface->current_swapchain = NULL;
      if (chain->present_log) {
         fclose(chain->present_log);
         chain->present_log = NULL;
      }
      wsi_win32_route_log(chain, "chain %p: destroyed with the queue's use of its resources %s: the "
                          "chain, its %u images, its D3D12 resources, its shared blit fences and its "
                          "swap chain are kept (work still outstanding: %s)", (void *)chain,
                          wsi_win32_flush_result_name(flushed), chain->base.image_count,
                          outstanding ? "yes" : "no");
      return VK_SUCCESS;
   }

   /* A dead route's chain is torn down with the application's second submission per presented image
    * still waiting on a shared blit timeline the presenter will never signal. Release those waits
    * before the semaphores they wait on are destroyed, so that the teardown does not leave a thread
    * of the application blocked for the life of the process. A route that is still alive is left
    * alone: the value is the GPU's to signal, and signalling it here would call a frame presented
    * before the copy ran. What proves the host may signal at all is the presenter's state, not the
    * route's flag (V1).
    */
   if (chain->is_dxgi && !wsi_win32_route_usable(&chain->wsi->route)) {
      const enum wsi_win32_presenter_state presenter =
         wsi_win32_presenter_read(chain, WSI_WIN32_ROUTE_ERROR_NO_IMAGE);
      if (wsi_win32_retire_blit_waits(chain, presenter))
         wsi_win32_route_log(chain, "chain %p: destroyed with a submission of this device still "
                             "waiting on a shared blit timeline: presenter %s", (void *)chain,
                             wsi_win32_presenter_state_name(presenter));
   }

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

   /* After the fences: a fence that still had this event to signal is gone. */
   if (chain->latency_event)
      CloseHandle(chain->latency_event);
   if (chain->limit_timer)
      CloseHandle(chain->limit_timer);

   if (chain->present_log) {
      fclose(chain->present_log);
      chain->present_log = NULL;
   }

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
   if (!chain->is_dxgi)
      mtx_lock(&chain->acquire_mutex);

   image->state = WSI_IMAGE_IDLE;

   if (!chain->is_dxgi) {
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
   const uint32_t first = chain->is_dxgi ? 0 : chain->next_cpu_image;
   for (uint32_t n = 0; n < chain->base.image_count; n++) {
      const uint32_t i = (first + n) % chain->base.image_count;
      if (chain->images[i].state == WSI_IMAGE_IDLE) {
         *out_image_index = i;
         chain->images[i].state = WSI_IMAGE_DRAWING;
         if (!chain->is_dxgi)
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
   if (!chain->is_dxgi)
      return wsi_win32_acquire_idle_cpu_image(chain, info, image_index);

   /* Bail early if the swapchain is broken */
   if (chain->status != VK_SUCCESS)
      return chain->status;
   if (chain->detached)
      return VK_ERROR_OUT_OF_DATE_KHR;

   if (wsi_win32_find_idle_image(chain, image_index))
      return VK_SUCCESS;

   assert(chain->dxgi);
   /* M15.14: the image to wait for is the OLDEST QUEUED image, and the answer when no image is
    * queued is "not ready", never an image the application already holds. The b27 rule took
    * GetCurrentBackBufferIndex as an image index and stepped one place when that image was being
    * drawn, with an assert that the next one was queued; that step is only provable at two images,
    * and the shipped build is NDEBUG. With three images and two legally acquired at once the step
    * could land on a second DRAWING image and hand it out with VK_SUCCESS (review of r1).
    *
    * A chain that renders into the back buffers keeps image index == back-buffer index, and for such
    * a chain the oldest queued image IS the buffer DXGI is about to show, so this rule does not
    * change that path either.
    */
   /* A DXGI chain's image count is its buffer count, which wsi_iflip_buffer_count clamps to
    * WSI_IFLIP_BUFFERS_MAX, so the bound below is the whole chain; the min() is there so that the
    * two arrays cannot be overrun if that ever stops being true.
    */
   unsigned char states[WSI_IFLIP_BUFFERS_MAX];
   uint64_t serials[WSI_IFLIP_BUFFERS_MAX];
   const unsigned count = chain->base.image_count < WSI_IFLIP_BUFFERS_MAX ?
      chain->base.image_count : WSI_IFLIP_BUFFERS_MAX;
   for (unsigned i = 0; i < count; i++) {
      states[i] = (unsigned char)(chain->images[i].state == WSI_IMAGE_QUEUED ?
                                  WSI_IFLIP_IMAGE_QUEUED :
                                  chain->images[i].state == WSI_IMAGE_DRAWING ?
                                  WSI_IFLIP_IMAGE_DRAWING : WSI_IFLIP_IMAGE_IDLE);
      serials[i] = chain->images[i].queued_serial;
   }
   const unsigned picked = wsi_iflip_pick_queued(states, serials, count);
   if (picked == WSI_IFLIP_IMAGE_NONE) {
      /* Every image is being drawn by the application: there is nothing to wait for, and waiting
       * for the application itself is not this function's business. VK_NOT_READY is the answer to a
       * poll, VK_TIMEOUT to a bounded wait.
       */
      if (!chain->acquire_empty_logged) {
         chain->acquire_empty_logged = true;
         wsi_win32_route_log(chain, "chain %p: acquire with no queued image: %u images, all held by "
                             "the application (said once)", (void *)chain, count);
      }
      return info->timeout ? VK_TIMEOUT : VK_NOT_READY;
   }
   uint32_t index = picked;
   /* The wait is bounded while the route has never completed a present: the image becomes free when
    * the D3D12 queue has copied it and signalled the shared fence, so an application that asks for
    * UINT64_MAX would otherwise wait here for ever if that copy never runs. On expiry the
    * route is retired for this instance and the swapchain goes out of date, which is the answer
    * that sends the application back through swapchain creation and onto CPU images.
    *
    * The presented flag is set below, after this wait has returned and the blit fence of the
    * present before it has completed.
    */
   wsi_win32_stage_log(chain, WSI_WIN32_STAGE_ACQUIRE);
   const bool presented = wsi_win32_route_presented(&chain->wsi->route);
   const uint64_t timeout = wsi_win32_acquire_timeout_ns(info->timeout, presented);
   const VkResult wait_res = chain->wsi->wsi->WaitForFences(chain->base.device, 1,
                                                            &chain->base.fences[index],
                                                            false, timeout);
   if (wait_res != VK_SUCCESS) {
      if (wait_res != VK_TIMEOUT)
         return wait_res;
      if (!wsi_win32_acquire_timeout_capped(info->timeout, presented))
         return VK_TIMEOUT;
      const bool dead = wsi_win32_route_wait_expired(&chain->wsi->route);
      wsi_win32_route_log(chain, "chain %p: image %u was still busy after %" PRIu64 " ms and the "
                          "route has never completed a present%s", (void *)chain, index,
                          timeout / 1000000ull,
                          dead ? ", route off for this process (CPU images from now on)" : "");
      /* Diagnostic snapshot written where the timeout happens without requiring a debugger.
       * want is the value the presenter's Signal of the copy should have
       * reached on this image's shared blit fence (one past the application's own signal), have is
       * where the fence really is, and the three cases decide between the candidates:
       *
       *   have <  want - 1   the application's own signal never reached the GPU: our submission
       *                      path, not the presenter (and the kernel driver's log says whether a
       *                      packet of that context is outstanding at all).
       *   have == want - 1   the application signalled and the presenter's Wait was satisfied, but
       *                      the Signal after ExecuteCommandLists did not retire: the copy or the
       *                      D3D12 queue behind it is stuck. This is the mutual-wait shape.
       *   have >= want       the copy completed and the fence is done, yet the Vulkan fence of the
       *                      image did not signal: the wait on our side is the defect.
       */
      const uint32_t fence_idx = chain->direct_copy ?
         chain->images[index].dxgi.last_backbuffer : index;
      if (chain->d3d12_blit_fences && chain->base.blit.timeline_values) {
         const uint64_t want = chain->direct_copy ?
            chain->images[index].dxgi.last_present_done :
            chain->base.blit.timeline_values[index];
         ID3D12Fence *fence = fence_idx < chain->base.image_count ?
            chain->d3d12_blit_fences[fence_idx] : NULL;
         wsi_win32_route_log(chain, "chain %p: image %u blit fence[%u] have %" PRIu64 " want %" PRIu64
                             ", queued present %u value %" PRIu64, (void *)chain, index, fence_idx,
                             fence ? fence->GetCompletedValue() : 0, want,
                             chain->pending_present_image, chain->pending_present_value);
      }
      /* have == UINT64_MAX above is the documented answer of GetCompletedValue for a REMOVED device
       * and not a fence value, which is the fourth case of the round-3 decision table and the one
       * the lab read. This reading says which of the three presenter states holds, and a timeout on
       * its own says none of them (V1).
       */
      const enum wsi_win32_presenter_state presenter = wsi_win32_presenter_read(chain, fence_idx);
      /* The route is retired; now retire the work it queued, as far as the presenter's state proves
       * the host may, or the application freezes in its own recovery instead
       * (wsi_win32_retire_blit_waits). What cannot be proved is reported, not forced.
       */
      const bool outstanding = wsi_win32_retire_blit_waits(chain, presenter);
      if (wsi_win32_route_report(outstanding) == WSI_WIN32_REPORT_DEVICE_LOST) {
         wsi_win32_route_log(chain, "chain %p: VK_ERROR_DEVICE_LOST: a submission of this device "
                             "waits on a shared blit timeline that only a presenter this round "
                             "could not prove removed (%s) can signal", (void *)chain,
                             wsi_win32_presenter_state_name(presenter));
         chain->status = VK_ERROR_DEVICE_LOST;
         return VK_ERROR_DEVICE_LOST;
      }
      return VK_ERROR_OUT_OF_DATE_KHR;
   }

   /* The wait returned. If the copy of THIS image also completed - its shared blit fence has reached
    * the value wsi_dxgi_blit signalled for it after ExecuteCommandLists - then the route has shown
    * one full present-acquire cycle and its deadlines are lifted, once, with a line that says what
    * proved it. Until then every acquire of this instance keeps the bounded deadline.
    *
    * The value to compare against is base.blit.timeline_values[index] and not the one the chain's
    * last present recorded. An image cannot be presented again before it is acquired, so at this
    * point timeline_values[index] is exactly the value the last blit of this image signalled, and it
    * is 0 for an image that was never presented. The chain's last present belongs to the OTHER image
    * of a two-image swapchain, so a route proved against it would stay one frame behind for ever and
    * might never lift the deadlines on a route that works.
    */
   if (!presented && chain->d3d12_blit_fences && chain->base.blit.timeline_values) {
      const uint32_t fence_idx = chain->direct_copy ?
         chain->images[index].dxgi.last_backbuffer : index;
      /* In Stage 1B direct copy, WaitForFences(fences[index]) proves Vulkan's vkCmdCopyImage
       * completed (2k - 1), which itself waited on frame k - 1's D3D12 Present1 Signal (2k - 2).
       * In VSync FIFO mode, frame k's D3D12 Signal (2k) is typically still queued when image index
       * is re-acquired, so comparing against 2k would never lift the 2s deadline. Reaching F[b] >= 2
       * (with done != UINT64_MAX) proves a full Vulkan Copy -> Signal(1) -> D3D12 Wait(1) ->
       * Present1 -> Signal(2) cycle completed.
       */
      const uint64_t want = chain->direct_copy ?
         (chain->images[index].dxgi.last_present_done >= 2u ? 2u : 0u) :
         chain->base.blit.timeline_values[index];
      ID3D12Fence *fence = fence_idx < chain->base.image_count ?
         chain->d3d12_blit_fences[fence_idx] : NULL;
      const uint64_t done = fence ? fence->GetCompletedValue() : 0;
      if (wsi_win32_route_note_acquired(&chain->wsi->route, want, done))
         wsi_win32_route_log(chain, "chain %p: route presented: blit fence %u of image %u reached %"
                             PRIu64 " (wanted %" PRIu64 ") and the acquire of that image returned; "
                             "deadlines off", (void *)chain, fence_idx, index, done, want);
   }

   *image_index = index;
   chain->images[index].state = WSI_IMAGE_DRAWING;
   return VK_SUCCESS;
}

/* M15.14, the running half of the self-check. The present statistics are a record and not a
 * verdict: DXGI_FRAME_STATISTICS says what the chain and the display did, never whether the
 * operating system composed the frame, and the verdict stays with the ETW witness
 * (tools/win/etw/etw-present-mode.py). The WARN is the bounded window the plan asked for: a chain
 * over the whole output that keeps presenting with a shape this route gave it and the display
 * cannot read says so once, with the clause that did it.
 */
static void
wsi_iflip_after_present(struct wsi_win32_swapchain *chain)
{
   if (!chain->is_dxgi || !chain->hwnd_target || !chain->dxgi)
      return;

   chain->iflip_presents++;

   if (chain->iflip_presents % WSI_IFLIP_STATS_EVERY == 0) {
      DXGI_FRAME_STATISTICS stats = {};
      const HRESULT hr = chain->dxgi->GetFrameStatistics(&stats);

      if (SUCCEEDED(hr))
         wsi_win32_route_log(chain, "chain %p: iflip stats at %u presents: present %u, present "
                             "refresh %u, sync refresh %u, qpc %lld", (void *)chain,
                             chain->iflip_presents, stats.PresentCount,
                             stats.PresentRefreshCount, stats.SyncRefreshCount,
                             (long long)stats.SyncQPCTime.QuadPart);
      else
         wsi_win32_route_log(chain, "chain %p: iflip stats at %u presents unavailable hr=0x%08lx",
                             (void *)chain, chain->iflip_presents, (unsigned long)hr);
   }

   if (!chain->iflip_warned && chain->iflip_presents >= WSI_IFLIP_WARN_PRESENTS &&
       wsi_iflip_reason_is_ours(chain->iflip_reason)) {
      chain->iflip_warned = true;
      /* This line reports a LOCAL eligibility result, not an observed presentation mode: the
       * reason enum it prints is this route's own verdict on the chain's shape, and nothing here
       * reads how the operating system presented the frames. Whether the frames were composed or
       * independently flipped is an ETW and display-counter predicate, measured outside this
       * process. Do not read this line as that measurement (combined-ICD review, R2).
       */
      wsi_win32_route_log(chain, "chain %p: WARN iflip: %u presents of a chain that covers the "
                          "output, and this route's own eligibility stands down on %s: by this "
                          "route's reading the chain is not eligible for an independent flip "
                          "(local verdict; the presentation mode itself is not read here)",
                          (void *)chain, chain->iflip_presents,
                          wsi_iflip_reason_text(chain->iflip_reason));
   }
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
            WaitForSingleObject(chain->limit_timer, wsi_win32_wait_ms((left - 10000) * 100ull));
         else
            Sleep(1);
      } else if (left > 2000) {
         Sleep(0);
      } else {
         YieldProcessor();
      }
   }
}

/* MaxFrameLatency on the DXGI route: after a present is queued, wait for the copy of the present
 * that many presents back to complete on the GPU, so that at most that many frames are queued ahead
 * of it. The bound of the wait is one second: a copy that never completes is the route's deadlines'
 * to report (wsi_win32_deadline.h), and this wait does not add a hang of its own. On the GDI route
 * every present copies a finished frame before it returns, so one frame at most is ever queued and
 * the limit holds without a wait.
 */
static void
wsi_win32_limit_frame_latency(struct wsi_win32_swapchain *chain, uint32_t image_index)
{
   const uint32_t latency = chain->base.wsi->win32.present_settings.max_frame_latency;
   uint32_t image = 0;
   uint64_t value = 0;

   if (!latency)
      return;
   if (!chain->d3d12_blit_fences || !chain->base.blit.timeline_values) {
      if (!chain->latency_logged) {
         chain->latency_logged = true;
         wsi_win32_route_log(chain, "chain %p: MaxFrameLatency=%u not applied: the chain has no "
                             "blit fences", (void *)chain, latency);
      }
      return;
   }
   const uint64_t push_val = chain->direct_copy
      ? (image_index < WSI_IFLIP_BUFFERS_MAX ? chain->direct_present_done[image_index] : 0)
      : chain->base.blit.timeline_values[image_index];
   wsi_win32_latency_push(&chain->latency, image_index, push_val);
   if (!wsi_win32_latency_target(&chain->latency, latency, &image, &value) ||
       image >= chain->base.image_count || !chain->d3d12_blit_fences[image])
      return;
   ID3D12Fence *fence = chain->d3d12_blit_fences[image];
   if (!chain->latency_event)
      chain->latency_event = CreateEventW(NULL, FALSE, FALSE, NULL);
   if (!chain->latency_event)
      return;
   /* The fence value is what decides; the event only wakes the thread. A signal left on the
    * auto-reset event by an earlier wait that gave up is read as a wake and checked again.
    */
   const ULONGLONG deadline = GetTickCount64() + 1000;
   while (fence->GetCompletedValue() < value) {
      const ULONGLONG at = GetTickCount64();
      if (at >= deadline) {
         if (!chain->latency_logged) {
            chain->latency_logged = true;
            wsi_win32_route_log(chain, "chain %p: MaxFrameLatency=%u: the copy of image %u (fence "
                                "value %" PRIu64 ") did not complete in 1 s; the present goes on",
                                (void *)chain, latency, image, value);
         }
         return;
      }
      if (FAILED(fence->SetEventOnCompletion(value, chain->latency_event)))
         return;
      WaitForSingleObject(chain->latency_event, (DWORD)(deadline - at));
   }
}

/* Stage 1B direct copy: called inside wsi_common_queue_present before the single Vulkan
 * QueueSubmit2. Picks the pre-recorded vkCmdCopyImage command buffer targeting DXGI's current
 * backbuffer b, plus the timeline wait on F[b] >= direct_present_done[b] (so we never overwrite
 * backbuffer b while DWM/Present1 is still consuming it) and the timeline signal F[b] = V (so
 * d3d12_queue->Wait(F[b], V) orders Present1 strictly after our Vulkan copy).
 */
static VkResult
wsi_win32_prepare_present_blit(struct wsi_swapchain *drv_chain,
                               uint32_t image_index,
                               uint32_t queue_family_index,
                               VkCommandBuffer *out_cmd_buffer,
                               VkSemaphoreSubmitInfo *out_wait_sem,
                               VkSemaphoreSubmitInfo *out_signal_sem)
{
   struct wsi_win32_swapchain *chain = (struct wsi_win32_swapchain *)drv_chain;
   struct wsi_win32_image *win32_image = &chain->images[image_index];

   *out_cmd_buffer = VK_NULL_HANDLE;
   memset(out_wait_sem, 0, sizeof(*out_wait_sem));
   memset(out_signal_sem, 0, sizeof(*out_signal_sem));

   if (!chain->direct_copy)
      return VK_SUCCESS;

   /* Detached chain: retire app wait semaphores and image fence normally; queue_present_dxgi
    * returns VK_ERROR_OUT_OF_DATE_KHR without touching DXGI.
    */
   if (chain->detached || !chain->dxgi) {
      win32_image->dxgi.pending_signal_value = 0;
      return VK_SUCCESS;
   }

   const UINT buffer = chain->dxgi->GetCurrentBackBufferIndex();
   const unsigned b = wsi_iflip_list_index(buffer, chain->iflip.buffer_count);
   if (b == WSI_IFLIP_LIST_NONE) {
      wsi_win32_route_log(chain, "chain %p: direct-copy back buffer index %u outside %u buffers",
                          (void *)chain, (unsigned)buffer, chain->iflip.buffer_count);
      wsi_win32_route_failed(chain, "IDXGISwapChain3::GetCurrentBackBufferIndex", E_UNEXPECTED,
                             image_index);
      return VK_ERROR_DEVICE_LOST;
   }

   if (queue_family_index >= chain->base.wsi->queue_family_count ||
       !win32_image->dxgi.direct_copy_cmds[b] ||
       win32_image->dxgi.direct_copy_cmds[b][queue_family_index] == VK_NULL_HANDLE ||
       !chain->base.blit.semaphores ||
       chain->base.blit.semaphores[b] == VK_NULL_HANDLE) {
      return VK_ERROR_DEVICE_LOST;
   }

   *out_cmd_buffer = win32_image->dxgi.direct_copy_cmds[b][queue_family_index];

   const uint64_t wait_val = chain->direct_present_done[b];
   if (wait_val > 0) {
      *out_wait_sem = (VkSemaphoreSubmitInfo){
         VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
         NULL,
         chain->base.blit.semaphores[b],
         wait_val,
         VK_PIPELINE_STAGE_2_TRANSFER_BIT,
         0,
      };
   }

   /* Keep Vulkan signals strictly odd (1, 3, 5, ...) and D3D12 presenter Signals strictly even
    * (2, 4, 6, ...), even if a prior Present1 failed without a D3D12 Signal, so dead-route
    * retirement can advance odd->even presenter milestones without ever passing a pending Vulkan
    * signal.
    */
   uint64_t signal_val = chain->direct_timeline_values[b] + 1;
   if ((signal_val & 1u) == 0u)
      signal_val++;
   *out_signal_sem = (VkSemaphoreSubmitInfo){
      VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
      NULL,
      chain->base.blit.semaphores[b],
      signal_val,
      VK_PIPELINE_STAGE_2_TRANSFER_BIT,
      0,
   };

   win32_image->dxgi.pending_backbuffer = b;
   win32_image->dxgi.pending_signal_value = signal_val;
   return VK_SUCCESS;
}

static VkResult
wsi_win32_queue_present_dxgi(struct wsi_win32_swapchain *chain,
                             uint32_t image_index,
                             struct wsi_win32_image *image,
                             const VkPresentRegionKHR *damage)
{
   /* FLIP_DISCARD takes no dirty rectangles, and the copy writes the whole buffer: damage is
    * accepted and not passed on.
    */
   (void)damage;
   DXGI_PRESENT_PARAMETERS params = {};

   if (chain->detached) {
      /* A newer chain owns the window's swap chain (oldSwapchain); this image cannot be shown. */
      wsi_win32_set_image_idle(chain, image);
      return VK_ERROR_OUT_OF_DATE_KHR;
   }

   image->state = WSI_IMAGE_QUEUED;
   /* M15.14: which queued image is the oldest, for the acquire fallback (wsi_iflip_pick_queued). */
   image->queued_serial = ++chain->present_serial;

   /* Stage 1B direct copy: our single Vulkan QueueSubmit2 just copied OPTIMAL+DCC image_index into
    * imported DXGI backbuffer b and signaled F[b] = signal_val. Enqueue GPU Wait(F[b], signal_val)
    * on d3d12_queue BEFORE Present1, and Signal(F[b], signal_val + 1) AFTER Present1 -- zero
    * ExecuteCommandLists, zero CopyResource, zero cross-context GPU drains.
    */
   ID3D12CommandQueue *direct_queue = NULL;
   uint32_t direct_b = 0;
   uint64_t direct_sig = 0;
   if (chain->direct_copy) {
      direct_b = image->dxgi.pending_backbuffer;
      direct_sig = image->dxgi.pending_signal_value;
      image->dxgi.pending_signal_value = 0;
      if (direct_sig != 0) {
         chain->direct_timeline_values[direct_b] = direct_sig;
         /* Do NOT reset chain->images[direct_b].debt here: direct_present_done[direct_b] from the
          * previous present may still be unretired while this Vulkan QueueSubmit2 waits on it.
          * debt advances atomically when d3d12_queue->Signal(done_val) below is accepted.
          */
         direct_queue = (ID3D12CommandQueue *)
            chain->wsi->wsi->win32.get_d3d12_command_queue(chain->base.device);
         if (!direct_queue || !chain->d3d12_blit_fences || !chain->d3d12_blit_fences[direct_b])
            return VK_ERROR_OUT_OF_DEVICE_MEMORY;
         wsi_win32_stage_log(chain, WSI_WIN32_STAGE_FENCE_WAIT);
         HRESULT wait_hr = direct_queue->Wait(chain->d3d12_blit_fences[direct_b], direct_sig);
         if (FAILED(wait_hr)) {
            wsi_win32_route_failed(chain, "ID3D12CommandQueue::Wait (direct copy)", wait_hr,
                                   direct_b);
            return VK_ERROR_DEVICE_LOST;
         }
      }
   }

   /* FIFO: one present per vertical blank. MAILBOX: interval 0, and the newest frame replaces a
    * queued one at composition or flip. IMMEDIATE: interval 0, and tearing only when this chain
    * carries ALLOW_TEARING, which its plan gave it (wsi_win32_set_present_mode); without the flag,
    * IMMEDIATE acts as MAILBOX.
    */
   UINT sync_interval = chain->base.present_mode == VK_PRESENT_MODE_FIFO_KHR ? 1 : 0;
   UINT present_flags = 0;
   if (chain->base.present_mode == VK_PRESENT_MODE_IMMEDIATE_KHR &&
       (chain->swap_chain_flags & DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING))
      present_flags |= DXGI_PRESENT_ALLOW_TEARING;

   wsi_win32_stage_log(chain, WSI_WIN32_STAGE_PRESENT);
   HRESULT hres = chain->dxgi->Present1(sync_interval, present_flags, &params);
   wsi_win32_stage_log(chain, WSI_WIN32_STAGE_DONE);
   if (FAILED(hres))
      wsi_win32_route_failed(chain, "IDXGISwapChain3::Present1", hres, image_index);
   switch (hres) {
   case DXGI_ERROR_DEVICE_REMOVED: return VK_ERROR_DEVICE_LOST;
   case DXGI_ERROR_DEVICE_RESET: return VK_ERROR_DEVICE_LOST;
   case E_OUTOFMEMORY: return VK_ERROR_OUT_OF_DEVICE_MEMORY;
   default:
      if (FAILED(hres)) {
         wsi_win32_route_log(chain, "Present1 failed hr=0x%08lx interval=%u flags=0x%x",
                             (unsigned long)hres, sync_interval, present_flags);
         return VK_ERROR_OUT_OF_HOST_MEMORY;
      }
      break;
   }

   if (chain->direct_copy && direct_sig != 0) {
      const uint64_t done_val = direct_sig + 1;
      wsi_win32_stage_log(chain, WSI_WIN32_STAGE_SIGNAL);
      HRESULT sig_hr = direct_queue->Signal(chain->d3d12_blit_fences[direct_b], done_val);
      if (FAILED(sig_hr)) {
         wsi_win32_route_failed(chain, "ID3D12CommandQueue::Signal (direct copy)", sig_hr,
                                direct_b);
         return VK_ERROR_DEVICE_LOST;
      }
      chain->direct_timeline_values[direct_b] = done_val;
      chain->direct_present_done[direct_b] = done_val;
      wsi_win32_image_debt_note_signalled(&chain->images[direct_b].debt, done_val);
      image->dxgi.last_backbuffer = direct_b;
      image->dxgi.last_present_done = done_val;
   }

   if (!chain->hwnd_target && chain->surface->current_swapchain != chain) {
      chain->surface->visual->SetContent(chain->dxgi);
      chain->wsi->dxgi.dcomp->Commit();
      chain->surface->current_swapchain = chain;
   }

   wsi_iflip_after_present(chain);
   wsi_win32_limit_frame_latency(chain, chain->direct_copy ? direct_b : image_index);

   /* Present1 took the frame. That is a QUEUED present and nothing more: neither the GPU copy this
    * route asked for before it nor the flip need have run, so the route is not proved here and the
    * deadlines stay on.
    * What is recorded is the fence value that will say this image's copy completed, for the
    * expired-acquire line to print. The proof of the route is read from the acquired image's own
    * timeline value, not from this pair.
    */
   chain->pending_present_image = chain->direct_copy ? direct_b : image_index;
   chain->pending_present_value = chain->direct_copy
      ? chain->direct_present_done[direct_b]
      : (chain->base.blit.timeline_values ? chain->base.blit.timeline_values[image_index] : 0);

   /* The common completion path publishes status under acquire_mutex. */
   return VK_SUCCESS;
}

/* A DXGI present is queued, not complete: record its id for wait_for_present. */
static VkResult
wsi_win32_submit_present(struct wsi_win32_swapchain *chain,
                         uint64_t present_id, VkResult result)
{
   mtx_lock(&chain->acquire_mutex);
   chain->status = result;
   if (result == VK_SUCCESS && present_id > chain->submitted_present_id)
      chain->submitted_present_id = present_id;
   u_cnd_monotonic_broadcast(&chain->acquire_cond);
   mtx_unlock(&chain->acquire_mutex);
   return result;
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
      /* DXGI: the present is queued. Wait here, not in queue_present, for the next composition
       * (DwmFlush), so that MAILBOX and IMMEDIATE never block in vkQueuePresentKHR. In
       * independent flip DwmFlush still returns once per vertical blank, so this stays a bound of
       * one refresh, not a measure of the flip. Present ids are monotonic: this completes them all.
       */
      if (chain->is_dxgi && chain->submitted_present_id >= present_id) {
         const uint64_t submitted = chain->submitted_present_id;
         mtx_unlock(&chain->acquire_mutex);
         const HRESULT hr = DwmFlush();
         mtx_lock(&chain->acquire_mutex);
         (void)hr; /* DWM off (a failure) leaves nothing to wait for */
         if (submitted > chain->completed_present_id)
            chain->completed_present_id = submitted;
         u_cnd_monotonic_broadcast(&chain->acquire_cond);
         continue;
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

/* Present one GDI frame on the worker thread. The fence was already waited for in
 * wsi_common.c (cpu_present), so cpu_map is stable. */
static VkResult
wsi_win32_gdi_present_one(struct wsi_win32_swapchain *chain,
                          uint32_t image_index, uint64_t present_id,
                          uint64_t t_enter)
{
   struct wsi_win32_image *image = &chain->images[image_index];
   VkResult result = VK_SUCCESS;

   RECT rect;
   if (!GetClientRect(chain->wnd, &rect))
      result = VK_ERROR_SURFACE_LOST_KHR;
   else if ((uint32_t)(rect.right - rect.left) != chain->extent.width ||
            (uint32_t)(rect.bottom - rect.top) != chain->extent.height)
      result = VK_ERROR_OUT_OF_DATE_KHR;
   if (result != VK_SUCCESS) {
      wsi_win32_set_image_idle(chain, image);
      return wsi_win32_complete_present(chain, present_id, result);
   }

   wsi_win32_copy_frame((uint8_t *)image->sw.ppvBits, (size_t)image->sw.bmp_row_pitch,
                        (const uint8_t *)image->base.cpu_map, image->base.row_pitches[0],
                        chain->extent.width, chain->extent.height,
                        wsi_win32_format_is_rgba8(chain->format),
                        util_get_cpu_caps()->has_ssse3);

   const uint64_t t_copy = chain->present_log ? os_time_get_nano() : 0;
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
   const uint64_t t_blit = chain->present_log ? os_time_get_nano() : 0;
   if (result == VK_SUCCESS &&
       chain->base.present_mode != VK_PRESENT_MODE_IMMEDIATE_KHR &&
       FAILED(DwmFlush()))
      result = VK_ERROR_SURFACE_LOST_KHR;
   if (chain->present_log)
      wsi_win32_present_log(chain, "gdi", present_id, t_enter, t_copy, t_blit,
                            os_time_get_nano(), result);

   if (result == VK_SUCCESS)
      chain->gdi_worker.frames_presented++;
   wsi_win32_set_image_idle(chain, image);
   return wsi_win32_complete_present(chain, present_id, result);
}

static int
wsi_win32_gdi_worker_main(void *data)
{
   struct wsi_win32_swapchain *chain = (struct wsi_win32_swapchain *)data;
   u_thread_setname("wsi-gdi-present");

   mtx_lock(&chain->gdi_worker.mutex);
   while (!chain->gdi_worker.stop || chain->gdi_worker.count > 0) {
      if (chain->gdi_worker.count == 0) {
         u_cnd_monotonic_wait(&chain->gdi_worker.cond, &chain->gdi_worker.mutex);
         continue;
      }
      unsigned idx = chain->gdi_worker.tail;
      uint32_t image_index = chain->gdi_worker.ring[idx].image_index;
      uint64_t present_id = chain->gdi_worker.ring[idx].present_id;
      uint64_t t_enter = chain->gdi_worker.ring[idx].t_enter;
      chain->gdi_worker.tail = (idx + 1) % ARRAY_SIZE(chain->gdi_worker.ring);
      chain->gdi_worker.count--;
      u_cnd_monotonic_signal(&chain->gdi_worker.space_cond);
      mtx_unlock(&chain->gdi_worker.mutex);

      (void)wsi_win32_gdi_present_one(chain, image_index, present_id, t_enter);

      mtx_lock(&chain->gdi_worker.mutex);
   }
   mtx_unlock(&chain->gdi_worker.mutex);
   return 0;
}

static bool
wsi_win32_gdi_worker_start(struct wsi_win32_swapchain *chain)
{
   chain->gdi_worker.alive = false;
   chain->gdi_worker.stop = false;
   chain->gdi_worker.head = 0;
   chain->gdi_worker.tail = 0;
   chain->gdi_worker.count = 0;
   chain->gdi_worker.frames_presented = 0;

   if (mtx_init(&chain->gdi_worker.mutex, mtx_plain) != thrd_success)
      return false;
   if (u_cnd_monotonic_init(&chain->gdi_worker.cond) != thrd_success) {
      mtx_destroy(&chain->gdi_worker.mutex);
      return false;
   }
   if (u_cnd_monotonic_init(&chain->gdi_worker.space_cond) != thrd_success) {
      u_cnd_monotonic_destroy(&chain->gdi_worker.cond);
      mtx_destroy(&chain->gdi_worker.mutex);
      return false;
   }
   if (thrd_create(&chain->gdi_worker.thread, wsi_win32_gdi_worker_main, chain) != thrd_success) {
      u_cnd_monotonic_destroy(&chain->gdi_worker.space_cond);
      u_cnd_monotonic_destroy(&chain->gdi_worker.cond);
      mtx_destroy(&chain->gdi_worker.mutex);
      return false;
   }
   chain->gdi_worker.alive = true;
   return true;
}

static void
wsi_win32_gdi_worker_stop(struct wsi_win32_swapchain *chain)
{
   if (!chain->gdi_worker.alive)
      return;
   mtx_lock(&chain->gdi_worker.mutex);
   chain->gdi_worker.stop = true;
   u_cnd_monotonic_broadcast(&chain->gdi_worker.cond);
   u_cnd_monotonic_broadcast(&chain->gdi_worker.space_cond);
   mtx_unlock(&chain->gdi_worker.mutex);
   thrd_join(chain->gdi_worker.thread, NULL);

#if defined(AMDGPU_WDDM_LAB_FLAVOUR)
   const char *stats_path = getenv("MESA_GDI_WORKER_STATS");
   if (stats_path) {
      FILE *f = fopen(stats_path, "w");
      if (f) {
         fprintf(f, "frames_presented %" PRIu64 "\n", chain->gdi_worker.frames_presented);
         fclose(f);
      }
   }
#endif

   u_cnd_monotonic_destroy(&chain->gdi_worker.space_cond);
   u_cnd_monotonic_destroy(&chain->gdi_worker.cond);
   mtx_destroy(&chain->gdi_worker.mutex);
   chain->gdi_worker.alive = false;
}

static void
wsi_win32_gdi_worker_post(struct wsi_win32_swapchain *chain,
                          uint32_t image_index, uint64_t present_id,
                          uint64_t t_enter)
{
   mtx_lock(&chain->gdi_worker.mutex);
   while (chain->gdi_worker.count >= ARRAY_SIZE(chain->gdi_worker.ring) &&
          !chain->gdi_worker.stop) {
      u_cnd_monotonic_wait(&chain->gdi_worker.space_cond, &chain->gdi_worker.mutex);
   }
   if (chain->gdi_worker.stop) {
      mtx_unlock(&chain->gdi_worker.mutex);
      return;
   }
   unsigned idx = chain->gdi_worker.head;
   chain->gdi_worker.ring[idx].image_index = image_index;
   chain->gdi_worker.ring[idx].present_id = present_id;
   chain->gdi_worker.ring[idx].t_enter = t_enter;
   chain->gdi_worker.head = (idx + 1) % ARRAY_SIZE(chain->gdi_worker.ring);
   chain->gdi_worker.count++;
   u_cnd_monotonic_signal(&chain->gdi_worker.cond);
   mtx_unlock(&chain->gdi_worker.mutex);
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

   /* The frame rate limit of the per-application settings, on both routes, before the frame is
    * handed on.
    */
   wsi_win32_limit_frame_rate(chain);

   const uint64_t t_enter = chain->present_log ? os_time_get_nano() : 0;

   if (chain->is_dxgi) {
      VkResult result = wsi_win32_queue_present_dxgi(chain, image_index, image, damage);
      const uint64_t t_blit = chain->present_log ? os_time_get_nano() : 0;
      /* copy_us is 0 on this path: the copy runs on the GPU (the D3D12 queue). dwmflush_us is 0
       * as well: completion waits in wait_for_present.
       */
      if (chain->present_log)
         wsi_win32_present_log(chain,
                               chain->direct_copy
                                  ? (chain->hwnd_target ? "dxgi-direct" : "dxgi-direct-composition")
                                  : (chain->hwnd_target ? "dxgi" : "dxgi-composition"),
                               present_id, t_enter, t_enter, t_blit, t_blit, result);
      return wsi_win32_submit_present(chain, present_id, result);
   }

   /* Post the GDI present to the worker thread. The image stays QUEUED (not IDLE) until the
    * worker completes the copy and BitBlt, so acquire blocks if all images are busy. The image count
    * serves as the queue depth. If the worker failed to start, fall back to the synchronous path.
    */
   if (chain->gdi_worker.alive) {
      mtx_lock(&chain->acquire_mutex);
      image->state = WSI_IMAGE_QUEUED;
      mtx_unlock(&chain->acquire_mutex);
      wsi_win32_gdi_worker_post(chain, image_index, present_id, t_enter);
      return VK_SUCCESS;
   }

   return wsi_win32_gdi_present_one(chain, image_index, present_id, t_enter);
}

static void
wsi_win32_set_present_mode(struct wsi_swapchain *drv_chain, VkPresentModeKHR mode)
{
   /* A DXGI chain carries DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING only when its plan gave it the flag,
    * which is when the chain may actually tear: the create-time present mode is IMMEDIATE, or
    * IMMEDIATE is one of the compatible present modes of a VK_KHR_swapchain_maintenance1 chain
    * (wsi_iflip_may_tear). The flag can only be given at creation, so a switch to IMMEDIATE on a
    * chain that was not created tearing-capable presents without tearing, which is MAILBOX
    * behaviour: interval 0 and no torn frame. Everything else about a mode switch is still only the
    * arguments of the next Present1. A VSync setting replaces the mode the application asks for here
    * too (wsi_win32_settings_present_mode).
    */
   drv_chain->present_mode =
      wsi_win32_settings_present_mode(&drv_chain->wsi->win32.present_settings, mode);
}

static void
wsi_win32_set_hdr_metadata(struct wsi_swapchain *drv_chain, const VkHdrMetadataEXT *metadata)
{
   struct wsi_win32_swapchain *chain = (struct wsi_win32_swapchain *)drv_chain;
   if (!chain->is_dxgi || chain->detached || !chain->dxgi || !metadata)
      return;

   IDXGISwapChain4 *swapchain4 = NULL;
   if (FAILED(chain->dxgi->QueryInterface(IID_PPV_ARGS(&swapchain4))))
      return;

   /* DXGI_HDR_METADATA_HDR10: chromaticities in units of 0.00002, luminance in nits (max) and in
    * units of 0.0001 nits (min), content and frame-average light levels in nits.
    */
   DXGI_HDR_METADATA_HDR10 hdr10 = {};
   hdr10.RedPrimary[0] = (UINT16)(metadata->displayPrimaryRed.x * 50000.0f);
   hdr10.RedPrimary[1] = (UINT16)(metadata->displayPrimaryRed.y * 50000.0f);
   hdr10.GreenPrimary[0] = (UINT16)(metadata->displayPrimaryGreen.x * 50000.0f);
   hdr10.GreenPrimary[1] = (UINT16)(metadata->displayPrimaryGreen.y * 50000.0f);
   hdr10.BluePrimary[0] = (UINT16)(metadata->displayPrimaryBlue.x * 50000.0f);
   hdr10.BluePrimary[1] = (UINT16)(metadata->displayPrimaryBlue.y * 50000.0f);
   hdr10.WhitePoint[0] = (UINT16)(metadata->whitePoint.x * 50000.0f);
   hdr10.WhitePoint[1] = (UINT16)(metadata->whitePoint.y * 50000.0f);
   hdr10.MaxMasteringLuminance = (UINT)metadata->maxLuminance;
   hdr10.MinMasteringLuminance = (UINT)(metadata->minLuminance * 10000.0f);
   hdr10.MaxContentLightLevel = (UINT16)metadata->maxContentLightLevel;
   hdr10.MaxFrameAverageLightLevel = (UINT16)metadata->maxFrameAverageLightLevel;

   HRESULT hr = swapchain4->SetHDRMetaData(DXGI_HDR_METADATA_TYPE_HDR10, sizeof(hdr10), &hdr10);
   if (FAILED(hr))
      wsi_win32_route_log(chain, "SetHDRMetaData failed hr=0x%08lx", (unsigned long)hr);
   swapchain4->Release();
}

/* Takes the window's DXGI swap chain from the chain this one replaces. Only one flip-model swap
 * chain may belong to a window, so a new swap chain for the same window can only be made after
 * the old one is gone. The old chain is detached: its back buffers and their copy command lists
 * are released (after the D3D12 queue is idle), it keeps its Vulkan images, fences and D3D12
 * resources until the application destroys it, and its presents return VK_ERROR_OUT_OF_DATE_KHR.
 */
static IDXGISwapChain3 *
wsi_win32_take_old_dxgi(struct wsi_win32_swapchain *old_chain, HWND hwnd)
{
   if (!old_chain || !old_chain->is_dxgi || !old_chain->hwnd_target || old_chain->detached ||
       !old_chain->dxgi || old_chain->wnd != hwnd)
      return NULL;

   /* V5. The steal releases the old chain's back buffers and copy command lists and then RESIZES the
    * swap chain under them. Both are forbidden while the presenter's queue cannot be proved to have
    * stopped referencing them, and a route that was retired is not that proof. The old chain keeps
    * everything, nothing is handed over, and the caller's chain fails to take the DXGI route: the
    * swapchain the application asked for then takes CPU images, which is the fallback this route has
    * for every other failure too.
    */
   enum wsi_win32_flush_result flushed = wsi_win32_flush_d3d12_queue(old_chain);
   if (old_chain->direct_copy && flushed == WSI_WIN32_FLUSH_REMOVED)
      (void)wsi_win32_retire_blit_waits(old_chain, WSI_WIN32_PRESENTER_REMOVED);
   if (old_chain->direct_copy && wsi_win32_flush_releases(flushed) &&
       !wsi_win32_drain_direct_copy_fences(old_chain))
      flushed = WSI_WIN32_FLUSH_UNPROVEN;
   if (!wsi_win32_flush_releases(flushed)) {
      old_chain->resources_pinned = true;
      wsi_win32_route_wait_expired(&old_chain->wsi->route);
      wsi_win32_route_log(old_chain, "chain %p: its swap chain is NOT handed to the new chain: the "
                          "queue's use of its buffers is %s, so they are neither released nor "
                          "resized", (void *)old_chain, wsi_win32_flush_result_name(flushed));
      return NULL;
   }

   for (uint32_t i = 0; i < old_chain->base.image_count; i++)
      wsi_win32_image_release_dxgi_buffers(&old_chain->images[i]);

   mtx_lock(&old_chain->acquire_mutex);
   IDXGISwapChain3 *dxgi = old_chain->dxgi;
   old_chain->dxgi = NULL;
   old_chain->detached = true;
   u_cnd_monotonic_broadcast(&old_chain->acquire_cond);
   mtx_unlock(&old_chain->acquire_mutex);
   return dxgi;
}

/* A successful OpenSharedHandle can yield a NON_MONITORED fence whose
 * completed value is UINT64_MAX while the device remains healthy. Such an object
 * cannot be a presenter dependency. Let the presenter's runtime create its fence
 * and import that payload into Vulkan instead. This changes only internal WSI
 * fences, not application semaphore export/import semantics.
 */
struct wsi_win32_blit_fence_ops {
   struct wsi_win32_swapchain *chain;
   struct wsi_device *wsi;
   VkDevice device;
   ID3D12Device *presenter;
   unsigned index;
   ID3D12Fence *fence = nullptr;
   HANDLE handle = nullptr;
   VkSemaphore timeline = VK_NULL_HANDLE;

   VkResult hr_result(HRESULT hr, const char *call) {
      if (SUCCEEDED(hr)) return VK_SUCCESS;
      wsi_win32_route_failed(chain, call, hr, index);
      return hr == E_OUTOFMEMORY ? VK_ERROR_OUT_OF_HOST_MEMORY : VK_ERROR_INITIALIZATION_FAILED;
   }
   VkResult invalid(const char *what) {
      wsi_win32_route_log(chain, "blit fence %u: %s", index, what);
      return VK_ERROR_INITIALIZATION_FAILED;
   }
   VkResult create_fence() {
      return hr_result(presenter->CreateFence(0, D3D12_FENCE_FLAG_SHARED, IID_PPV_ARGS(&fence)),
                       "ID3D12Device::CreateFence (shared blit fence)");
   }
   VkResult check_fence() {
      if (!fence) return invalid("CreateFence returned no object");
      const UINT64 value = fence->GetCompletedValue();
      if (value != 0) {
         wsi_win32_route_log(chain, "blit fence %u: initial D3D12 value 0x%016" PRIx64
                             ", device reason 0x%08lx; no work submitted", index,
                             (uint64_t)value, (unsigned long)presenter->GetDeviceRemovedReason());
         return VK_ERROR_INITIALIZATION_FAILED;
      }
      return VK_SUCCESS;
   }
   VkResult share_fence() {
      VkResult result = hr_result(presenter->CreateSharedHandle(fence, nullptr, GENERIC_ALL,
                                                               nullptr, &handle),
                                 "ID3D12Device::CreateSharedHandle (blit fence)");
      return result == VK_SUCCESS && !handle ? invalid("shared fence handle is null") : result;
   }
   VkResult create_timeline() {
      const VkSemaphoreTypeCreateInfo type = {
         VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO, nullptr, VK_SEMAPHORE_TYPE_TIMELINE, 0,
      };
      const VkSemaphoreCreateInfo info = {
         VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, &type, 0,
      };
      VkResult result = wsi->CreateSemaphore(device, &info, &chain->base.alloc, &timeline);
      return result == VK_SUCCESS && !timeline ? invalid("Vulkan timeline is null") : result;
   }
   VkResult import_fence() {
      const VkImportSemaphoreWin32HandleInfoKHR info = {
         VK_STRUCTURE_TYPE_IMPORT_SEMAPHORE_WIN32_HANDLE_INFO_KHR, nullptr,
         timeline, 0, VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_D3D12_FENCE_BIT, handle, nullptr,
      };
      VkResult result = wsi->ImportSemaphoreWin32HandleKHR(device, &info);
      if (result != VK_SUCCESS)
         wsi_win32_route_log(chain, "blit fence %u: permanent D3D12_FENCE import failed (%d)",
                             index, (int)result);
      return result;
   }
   void close_handle() {
      /* Win32 import retains its own reference on success. Application ownership
       * of the NT handle is unchanged on both success and failure. */
      if (handle) CloseHandle(handle);
      handle = nullptr;
   }
   VkResult check_timeline() {
      uint64_t value = UINT64_MAX;
      VkResult result = wsi->GetSemaphoreCounterValue(device, timeline, &value);
      if (result != VK_SUCCESS) return result;
      if (value != 0) return invalid("imported Vulkan timeline did not read initial zero");
      return check_fence();
   }
   void publish() {
      chain->base.blit.semaphores[index] = timeline;
      chain->d3d12_blit_fences[index] = fence;
      timeline = VK_NULL_HANDLE;
      fence = nullptr;
      wsi_win32_route_log(chain, "blit fence %u: D3D12-created, permanently imported, both values zero",
                          index);
   }
   void discard() {
      if (timeline) wsi->DestroySemaphore(device, timeline, &chain->base.alloc);
      if (fence) fence->Release();
      timeline = VK_NULL_HANDLE;
      fence = nullptr;
   }
};

/* M15.14. The switches, read once per process: a chain created later in the same process gets the
 * same shape, as every other switch of this route does.
 */
static const struct wsi_iflip_knobs *
wsi_iflip_knobs_now(void)
{
#if defined(AMDGPU_WDDM_LAB_FLAVOUR)
   static const struct wsi_iflip_knobs knobs =
      wsi_iflip_knobs_parse(getenv("BC250_WSI_IFLIP"), getenv("BC250_WSI_IFLIP_SCALING"),
                            getenv("BC250_WSI_IFLIP_TEARING"), getenv("BC250_WSI_IFLIP_BUFFERS"),
                            getenv("BC250_WSI_IFLIP_WINDOWHOOK"));
#else
   /* The release flavour reads no diagnostic variable: use the default unset configuration. */
   static const struct wsi_iflip_knobs knobs = wsi_iflip_knobs_parse(NULL, NULL, NULL, NULL, NULL);
#endif
   return &knobs;
}

/* Whether this chain may ever tear. The create-time present mode is the first answer; a chain that
 * the application may switch to IMMEDIATE without recreating it (VK_KHR_swapchain_maintenance1's
 * compatible present modes) is the second, because ALLOW_TEARING can only be given at creation.
 * The pNext chain is walked by hand: one sType compare is cheaper to read than a macro that has to
 * agree with a header's spelling of the same name.
 */
static bool
wsi_iflip_may_tear(const VkSwapchainCreateInfoKHR *create_info, VkPresentModeKHR mode)
{
   if (mode == VK_PRESENT_MODE_IMMEDIATE_KHR)
      return true;

   for (const VkBaseInStructure *ext = (const VkBaseInStructure *)create_info->pNext; ext;
        ext = ext->pNext) {
      if (ext->sType != VK_STRUCTURE_TYPE_SWAPCHAIN_PRESENT_MODES_CREATE_INFO_KHR)
         continue;
      const VkSwapchainPresentModesCreateInfoKHR *modes =
         (const VkSwapchainPresentModesCreateInfoKHR *)ext;
      for (uint32_t i = 0; i < modes->presentModeCount; i++) {
         if (modes->pPresentModes[i] == VK_PRESENT_MODE_IMMEDIATE_KHR)
            return true;
      }
   }
   return false;
}

static struct wsi_iflip_geometry
wsi_iflip_geometry_of(HWND hwnd)
{
   struct wsi_iflip_geometry geometry = {};
   RECT client = {};
   POINT origin = { 0, 0 };

   if (!hwnd)
      return geometry;
   geometry.style = (uint32_t)GetWindowLongW(hwnd, GWL_STYLE);
   geometry.ex_style = (uint32_t)GetWindowLongW(hwnd, GWL_EXSTYLE);
   if (GetClientRect(hwnd, &client) && ClientToScreen(hwnd, &origin)) {
      geometry.window_known = true;
      geometry.client_left = origin.x;
      geometry.client_top = origin.y;
      geometry.client_width = (uint32_t)(client.right - client.left);
      geometry.client_height = (uint32_t)(client.bottom - client.top);
   }

   MONITORINFO monitor = {};
   monitor.cbSize = sizeof(monitor);
   HMONITOR handle = MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST);
   if (handle && GetMonitorInfoW(handle, &monitor)) {
      geometry.output_known = true;
      geometry.output_left = monitor.rcMonitor.left;
      geometry.output_top = monitor.rcMonitor.top;
      geometry.output_width = (uint32_t)(monitor.rcMonitor.right - monitor.rcMonitor.left);
      geometry.output_height = (uint32_t)(monitor.rcMonitor.bottom - monitor.rcMonitor.top);
   }

   if (geometry.window_known && geometry.output_known) {
      geometry.covers =
         wsi_iflip_covers(geometry.client_left, geometry.client_top,
                          geometry.client_left + (int32_t)geometry.client_width,
                          geometry.client_top + (int32_t)geometry.client_height,
                          monitor.rcMonitor.left, monitor.rcMonitor.top, monitor.rcMonitor.right,
                          monitor.rcMonitor.bottom);
   }
   return geometry;
}

/* The inputs of the plan, for a chain that does not exist yet: the call site needs them before it
 * allocates the chain, because the buffer count is also the image count.
 */
static struct wsi_iflip_inputs
wsi_iflip_inputs_of(const struct wsi_device *wsi_device,
                    const VkSwapchainCreateInfoKHR *create_info,
                    const struct wsi_iflip_geometry *geometry_in, bool hwnd_target,
                    VkPresentModeKHR present_mode, uint32_t dxgi_format, bool system_tearing,
                    bool own_copy, bool plane_formats)
{
   const struct wsi_iflip_geometry geometry = *geometry_in;
   struct wsi_iflip_inputs in = {};

   in.hwnd_target = hwnd_target;
   in.output_known = geometry.output_known;
   in.covers_output = geometry.covers;
   in.alpha_ignore = hwnd_target ||
                     create_info->compositeAlpha == VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR ||
                     create_info->compositeAlpha == VK_COMPOSITE_ALPHA_INHERIT_BIT_KHR;
   in.may_tear = wsi_iflip_may_tear(create_info, present_mode);
   in.system_tearing = system_tearing;
   /* The route's own copy per present is what decouples the image index from the back-buffer
    * index. A driver that renders into the back buffer has no copy and keeps two buffers. The
    * answer comes from the thing that really decides whether the copy lists exist - the chain's
    * blit type (wsi_dxgi_image_needs_blit) - and not from a proxy that only happens to agree with
    * it for today's driver (review of r1).
    */
   in.own_copy = own_copy;
   in.plane_formats = plane_formats;
   in.dxgi_format = dxgi_format;
   in.extent_width = create_info->imageExtent.width;
   in.extent_height = create_info->imageExtent.height;
   in.client_width = geometry.client_width;
   in.client_height = geometry.client_height;
   in.output_width = geometry.output_width;
   in.output_height = geometry.output_height;
   in.min_image_count = create_info->minImageCount;
   return in;
}

/* Does the system offer tearing at all. Asked before the chain exists, because the answer is one
 * of the plan's inputs.
 */
static bool
wsi_iflip_system_tearing(IDXGIFactory4 *factory)
{
   IDXGIFactory5 *factory5 = NULL;
   BOOL tearing = FALSE;

   if (!factory || FAILED(factory->QueryInterface(IID_PPV_ARGS(&factory5))))
      return false;
   if (FAILED(factory5->CheckFeatureSupport(DXGI_FEATURE_PRESENT_ALLOW_TEARING, &tearing,
                                            sizeof(tearing))))
      tearing = FALSE;
   factory5->Release();
   return tearing != FALSE;
}

/* What the output says about hardware composition, which is the OS's own word on whether a plane
 * can be given to an application at all (IDXGIOutput6::CheckHardwareCompositionSupport). Recorded,
 * never acted on: this driver has no multiplane-overlay DDI, so the fullscreen and windowed flags
 * are expected to be clear and a DirectFlip of the whole output does not need them.
 */
static unsigned
wsi_iflip_composition_support(IDXGIFactory4 *factory, HWND hwnd)
{
   const HMONITOR monitor = MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST);
   unsigned flags = 0;
   bool found = false;

   if (!factory || !monitor)
      return 0;
   /* The window's own monitor, wherever it sits: the adapters are walked until the output whose
    * DXGI_OUTPUT_DESC names that monitor answers.
    */
   for (UINT a = 0; !found; a++) {
      IDXGIAdapter1 *adapter = NULL;
      if (FAILED(factory->EnumAdapters1(a, &adapter)))
         break;
      for (UINT o = 0; !found; o++) {
         IDXGIOutput *output = NULL;
         if (FAILED(adapter->EnumOutputs(o, &output)))
            break;
         IDXGIOutput6 *output6 = NULL;
         if (SUCCEEDED(output->QueryInterface(IID_PPV_ARGS(&output6)))) {
            DXGI_OUTPUT_DESC desc = {};
            UINT support = 0;
            if (SUCCEEDED(output6->GetDesc(&desc)) && desc.Monitor == monitor) {
               found = true;
               if (SUCCEEDED(output6->CheckHardwareCompositionSupport(&support)))
                  flags = support;
            }
            output6->Release();
         }
         output->Release();
      }
      adapter->Release();
   }
   return flags;
}

/* Whether DXGI made the chain's back buffers on a heap it may scan out from. This is the API side
 * of D3D12DDI_HEAP_FLAG_PRIMARY, which is what makes our D3D12 shell ask the kernel driver for a
 * scan-out primary, and therefore the one input of M15.14 that the WSI can read for itself. A
 * query that fails says nothing either way, and the line reports that.
 */
static bool
wsi_iflip_buffer_displayable(IDXGISwapChain3 *chain, bool *queried)
{
   ID3D12Resource *buffer = NULL;
   D3D12_HEAP_PROPERTIES properties = {};
   D3D12_HEAP_FLAGS flags = D3D12_HEAP_FLAG_NONE;

   *queried = false;
   if (!chain || FAILED(chain->GetBuffer(0, IID_PPV_ARGS(&buffer))))
      return false;
   const HRESULT hr = buffer->GetHeapProperties(&properties, &flags);
   buffer->Release();
   if (FAILED(hr))
      return false;
   *queried = true;
   return (flags & D3D12_HEAP_FLAG_ALLOW_DISPLAY) != 0;
}

static VkResult
wsi_win32_surface_create_swapchain_dxgi(
   wsi_win32_surface *surface,
   VkDevice device,
   struct wsi_win32 *wsi,
   const VkSwapchainCreateInfoKHR *create_info,
   struct wsi_win32_swapchain *chain,
   struct wsi_win32_swapchain *old_chain)
{
   IDXGIFactory4 *factory = wsi->dxgi.factory;
   ID3D12CommandQueue *queue =
      (ID3D12CommandQueue *)wsi->wsi->win32.get_d3d12_command_queue(device);
   const struct wsi_win32_format *format = wsi_win32_find_format(create_info->imageFormat);
   HWND hwnd = surface->base.hwnd;
   HRESULT hr;

   if (!factory || !queue || !format)
      return VK_ERROR_INITIALIZATION_FAILED;

   chain->buffer_format = format->buffer;
   chain->color_space = wsi_win32_dxgi_color_space(create_info->imageColorSpace);

   DXGI_ALPHA_MODE alpha_mode;
   switch (create_info->compositeAlpha) {
   case VK_COMPOSITE_ALPHA_PRE_MULTIPLIED_BIT_KHR:
      alpha_mode = DXGI_ALPHA_MODE_PREMULTIPLIED;
      break;
   default:
      alpha_mode = DXGI_ALPHA_MODE_IGNORE;
      break;
   }
   if (chain->hwnd_target)
      alpha_mode = DXGI_ALPHA_MODE_IGNORE;

   /* M15.14. Up to b27 ALLOW_TEARING went on every chain the system allowed it on, whatever the
    * present mode, so that the mode could change per present (VK_KHR_swapchain_maintenance1) and a
    * chain that takes over the window's swap chain kept its flags for ResizeBuffers. A FIFO chain
    * has no use for the flag, so the plan gives it only to a chain that may actually tear
    * (wsi_win32_iflip.h). The flag does not keep a chain from an independent flip: the
    * kernel driver declares FlipImmediateMmIo, and a tearing chain's flips are immediate. The
    * compatible present modes of a maintenance1 chain are part of that answer, so a mode switch
    * still needs no new chain.
    */
   const struct wsi_iflip_plan *plan = &chain->iflip;
   const struct wsi_iflip_knobs *knobs = wsi_iflip_knobs_now();
   UINT flags = plan->allow_tearing ? (UINT)DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING : 0u;
   chain->swap_chain_flags = flags;

   /* The buffers receive a GPU copy and are shown; RENDER_TARGET_OUTPUT is the usage the native
    * D3D12 games create theirs with, and the one the scan-out path of our D3D12 shell sees.
    */
   DXGI_SWAP_CHAIN_DESC1 desc = {};
   desc.Width = create_info->imageExtent.width;
   desc.Height = create_info->imageExtent.height;
   desc.Format = chain->buffer_format;
   desc.Stereo = FALSE;
   desc.SampleDesc.Count = 1;
   desc.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT;
   /* A driver that renders straight into the buffers (win32.create_image_memory) needs them
    * readable by shaders when the application samples the swapchain images.
    */
   if (vk_swapchain_usage_flags(create_info) &
       (VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT))
      desc.BufferUsage |= DXGI_USAGE_SHADER_INPUT;
   /* One back buffer per image of the swapchain: GetBuffer(i) is image i's own buffer, and the
    * copy of each image into each buffer is recorded once (wsi_dxgi_record_blits).
    */
   desc.BufferCount = plan->buffer_count;
   /* M15.14: a buffer that is the size of its presentation target needs no stretch on the way to
    * the plane, and DXGI_SCALING_NONE is what the one measured-good configuration asked for. A
    * chain whose buffers are smaller than the window keeps STRETCH, which is what it had.
    */
   desc.Scaling = (DXGI_SCALING)plan->scaling;
   desc.SwapEffect = DXGI_SWAP_EFFECT_FLIP_DISCARD;
   desc.AlphaMode = alpha_mode;
   desc.Flags = flags;

   bool reused = false;
   IDXGISwapChain3 *stolen = chain->hwnd_target ? wsi_win32_take_old_dxgi(old_chain, hwnd) : NULL;
   /* The old chain kept its swap chain because its queue could not be proved idle (V5). The window
    * already has a flip-model swap chain, so creating another one for it cannot succeed; say so here
    * instead of letting CreateSwapChainForHwnd answer DXGI_ERROR_INVALID_CALL. The caller takes CPU
    * images.
    */
   if (!stolen && chain->hwnd_target && old_chain && old_chain->resources_pinned &&
       old_chain->wnd == hwnd) {
      wsi_win32_route_log(chain, "chain %p: no DXGI route: the window's swap chain is pinned to "
                          "chain %p, whose presenter queue could not be proved idle",
                          (void *)chain, (void *)old_chain);
      return VK_ERROR_INITIALIZATION_FAILED;
   }
   if (stolen) {
      /* Scaling is part of the test (M15.14, review of r1): ResizeBuffers cannot change it, so a
       * chain created while the window was a different size would keep DXGI_SCALING_STRETCH while
       * the new plan asks for NONE, and the chain would then be reported as a shape it does not
       * have. A plan change therefore forces a new chain.
       */
      DXGI_SWAP_CHAIN_DESC1 old_desc = {};
      if (SUCCEEDED(stolen->GetDesc1(&old_desc)) && old_desc.Flags == desc.Flags &&
          old_desc.BufferCount == desc.BufferCount && old_desc.AlphaMode == desc.AlphaMode &&
          old_desc.Scaling == desc.Scaling &&
          old_desc.BufferUsage == desc.BufferUsage && old_desc.SwapEffect == desc.SwapEffect &&
          SUCCEEDED(hr = stolen->ResizeBuffers(desc.BufferCount, desc.Width, desc.Height,
                                               desc.Format, desc.Flags))) {
         chain->dxgi = stolen;
         reused = true;
      } else {
         /* Releasing the last reference frees the window for a new swap chain. */
         stolen->Release();
      }
   }

   if (!chain->dxgi) {
      IDXGISwapChain1 *swapchain1 = NULL;
      if (chain->hwnd_target)
         hr = factory->CreateSwapChainForHwnd(queue, hwnd, &desc, NULL, NULL, &swapchain1);
      else
         hr = factory->CreateSwapChainForComposition(queue, &desc, NULL, &swapchain1);
      if (FAILED(hr)) {
         wsi_win32_route_failed(chain, chain->hwnd_target ?
                                "IDXGIFactory2::CreateSwapChainForHwnd" :
                                "IDXGIFactory2::CreateSwapChainForComposition", hr,
                                WSI_WIN32_ROUTE_ERROR_NO_IMAGE);
         wsi_win32_route_log(chain, "%s failed hr=0x%08lx %ux%u format %u flags 0x%x",
                             chain->hwnd_target ? "CreateSwapChainForHwnd" :
                                                  "CreateSwapChainForComposition",
                             (unsigned long)hr, desc.Width, desc.Height, (unsigned)desc.Format,
                             desc.Flags);
         return VK_ERROR_INITIALIZATION_FAILED;
      }
      hr = swapchain1->QueryInterface(IID_PPV_ARGS(&chain->dxgi));
      swapchain1->Release();
      if (FAILED(hr))
         return VK_ERROR_INITIALIZATION_FAILED;
   }

   if (chain->hwnd_target) {
      /* Vulkan owns the window mode, so DXGI must not answer Alt+Enter, on every chain. Whether DXGI
       * may watch the message queue at all is M15.14's fourth input: up to b27 the route also passed
       * DXGI_MWA_NO_WINDOW_CHANGES, which the one measured-good configuration did not, and DXGI
       * learns a window's changes through that queue. The plan drops that flag only for a chain its
       * own rules found eligible, which is a chain that covers its output and asks for nothing that
       * forbids a flip; a windowed chain, a composition chain and the chains of a D3D11 or DXVK
       * front keep it, because the flag exists for an application that handles window changes
       * itself and a WSI layer under an unknowing application is not that application
       * (ref/sdk-api-docs nf-dxgi-idxgifactory-makewindowassociation.md:91).
       */
      factory->MakeWindowAssociation(hwnd, DXGI_MWA_NO_ALT_ENTER |
                                     (plan->window_changes ? 0u : DXGI_MWA_NO_WINDOW_CHANGES));
   }

   /* The color space is set on every chain, also to sRGB, so that a chain that takes over the
    * swap chain of an HDR chain does not keep its tag.
    */
   UINT support = 0;
   if (SUCCEEDED(chain->dxgi->CheckColorSpaceSupport(chain->color_space, &support)) &&
       (support & DXGI_SWAP_CHAIN_COLOR_SPACE_SUPPORT_FLAG_PRESENT)) {
      hr = chain->dxgi->SetColorSpace1(chain->color_space);
      if (FAILED(hr))
         wsi_win32_route_log(chain, "SetColorSpace1(%u) failed hr=0x%08lx",
                             (unsigned)chain->color_space, (unsigned long)hr);
   } else if (chain->color_space != DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709) {
      wsi_win32_route_log(chain, "color space %u not supported for presentation",
                          (unsigned)chain->color_space);
   }

   if (!chain->hwnd_target) {
      if (!surface->target &&
          FAILED(wsi->dxgi.dcomp->CreateTargetForHwnd(hwnd, false, &surface->target)))
         return VK_ERROR_INITIALIZATION_FAILED;

      if (!surface->visual) {
         if (FAILED(wsi->dxgi.dcomp->CreateVisual(&surface->visual)) ||
             FAILED(surface->target->SetRoot(surface->visual)) ||
             FAILED(surface->visual->SetContent(chain->dxgi)) ||
             FAILED(wsi->dxgi.dcomp->Commit()))
            return VK_ERROR_INITIALIZATION_FAILED;

         surface->current_swapchain = chain;
      }
   }

   ID3D12Device *d3d12_device = (ID3D12Device *)wsi->wsi->win32.get_d3d12_device(device);
   if (!d3d12_device)
      return VK_ERROR_INITIALIZATION_FAILED;

   /* One fence per image/backbuffer when using the device blit hook or Stage 1B direct copy. */
   if (chain->base.blit.use_device_hook || chain->direct_copy) {
      chain->d3d12_blit_fences = (ID3D12Fence**)vk_zalloc(&chain->base.alloc,
            chain->base.image_count * sizeof(ID3D12Fence *),
            8, VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
      if (!chain->d3d12_blit_fences)
         return VK_ERROR_OUT_OF_HOST_MEMORY;
      if (!d3d12_device || !wsi->wsi->ImportSemaphoreWin32HandleKHR ||
          !wsi->wsi->GetSemaphoreCounterValue)
         return VK_ERROR_FEATURE_NOT_PRESENT;
      for (unsigned i = 0; i < chain->base.image_count; i++) {
         wsi_win32_blit_fence_ops ops{chain, wsi->wsi, device, d3d12_device, i};
         VkResult result = wsi_win32_create_shared_fence(ops);
         if (result != VK_SUCCESS)
            return result;
      }
   }

   wsi_win32_route_log(chain, "chain %p: %s swap chain %ux%u format %u images %u flags 0x%x "
                       "color space %u copy=%s%s", (void *)chain,
                       chain->hwnd_target ? "window" : "composition", desc.Width, desc.Height,
                       (unsigned)desc.Format, desc.BufferCount, desc.Flags,
                       (unsigned)chain->color_space,
                       chain->direct_copy ? "vk-direct" : "d3d12-blit",
                       reused ? " (taken over from oldSwapchain)" : "");

   /* M15.14, the self-check of the chain: every eligibility input this route controls, what DXGI
    * answered about the chain it made (GetDesc1, so a reuse through ResizeBuffers is reported as
    * it stands and not as it was asked for), and whether the back buffers are on a heap the
    * display can read. Three lines, once per chain, whatever the route log's level: a chain is
    * created once per mode change, not per frame.
    */
   {
      /* The geometry is the one read the plan was made from, not a second read taken for the log:
       * the client of this round restyles its window while it creates chains, and two reads could
       * put the reason of one window state next to the numbers of another (review of r1).
       */
      const struct wsi_iflip_geometry geometry = chain->iflip_geometry;
      DXGI_SWAP_CHAIN_DESC1 got = {};
      const bool read_back = SUCCEEDED(chain->dxgi->GetDesc1(&got));
      bool queried = false;
      const bool displayable = wsi_iflip_buffer_displayable(chain->dxgi, &queried);
      const unsigned composition = chain->hwnd_target ?
         wsi_iflip_composition_support(factory, hwnd) : 0u;

      /* The reason comes from the chain as it stands, not from what was asked for. */
      struct wsi_iflip_got state = {};
      state.known = read_back;
      state.scaling = (unsigned)got.Scaling;
      state.buffer_count = got.BufferCount;
      state.allow_tearing = (got.Flags & DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING) != 0;
      state.heap_queried = queried;
      state.allow_display = displayable;
      chain->iflip_reason = wsi_iflip_chain_reason(plan, &state);

      wsi_win32_route_log(chain, "chain %p: iflip %s window style 0x%08x/0x%08x client %dx%d at "
                          "%d,%d output %ux%u at %d,%d covers %u", (void *)chain,
                          wsi_iflip_reason_text(chain->iflip_reason), geometry.style,
                          geometry.ex_style, (int)geometry.client_width,
                          (int)geometry.client_height, (int)geometry.client_left,
                          (int)geometry.client_top, geometry.output_width, geometry.output_height,
                          (int)geometry.output_left, (int)geometry.output_top,
                          geometry.covers ? 1u : 0u);
      wsi_win32_route_log(chain, "chain %p: iflip asked %ux%u fmt %u buffers %u scaling %u "
                          "tearing %u alpha %u hook %u; got %ux%u fmt %u buffers %u scaling %u "
                          "flags 0x%x%s", (void *)chain, desc.Width, desc.Height,
                          (unsigned)desc.Format, desc.BufferCount, (unsigned)desc.Scaling,
                          plan->allow_tearing ? 1u : 0u, (unsigned)desc.AlphaMode,
                          plan->window_changes ? 1u : 0u, got.Width, got.Height,
                          (unsigned)got.Format, got.BufferCount, (unsigned)got.Scaling, got.Flags,
                          read_back ? "" : " (GetDesc1 failed)");
      wsi_win32_route_log(chain, "chain %p: iflip displayable %s, hardware composition 0x%x, "
                          "switches shape %u scaling %u tearing %u buffers %u hook %u, plane %s",
                          (void *)chain,
                          !queried ? "unknown" : displayable ? "yes (ALLOW_DISPLAY)" : "NO",
                          composition, knobs->shape ? 1u : 0u, knobs->scaling_none ? 1u : 0u,
                          knobs->tearing_on_demand ? 1u : 0u, knobs->buffers,
                          knobs->window_hook ? 1u : 0u,
                          chain->iflip_plane ? chain->iflip_plane : "unknown");

      /* The one WARN of the creation: the chain covers the output and every input this route
       * controls is at its scan-out value, and the heap query of back buffer 0 came back without
       * ALLOW_DISPLAY. The line reports that reading and nothing more: the actual presentation
       * mode is established externally via ETW and display counters.
       */
      if (chain->iflip_reason == WSI_IFLIP_NOT_DISPLAYABLE) {
         chain->iflip_warned = true;
         wsi_win32_route_log(chain, "chain %p: WARN iflip: the chain covers the output and asks "
                             "for nothing that forbids a flip, and the heap of back buffer 0 reads "
                             "without ALLOW_DISPLAY (local readback; not a compositor verdict)",
                             (void *)chain);
      }

      /* The chain has more buffers than the flip model's minimum and no copy list of its own, so
       * the Vulkan image IS back buffer i and a present out of acquire order would show the wrong
       * buffer. Unreachable with today's driver (radv asks for blits on every device), and a line
       * rather than a refusal because the application's own minImageCount may not be shortened.
       */
      if (chain->base.blit.type == WSI_SWAPCHAIN_NO_BLIT &&
          desc.BufferCount > WSI_IFLIP_BUFFERS_MIN)
         wsi_win32_route_log(chain, "chain %p: WARN iflip: %u buffers and no copy of this route's "
                             "own: image index is back buffer index, so presents must stay in "
                             "acquire order", (void *)chain, desc.BufferCount);
   }
   return VK_SUCCESS;
}

/* The present mode of a new chain: the application's, unless a VSync setting replaces it. The plan
 * (whether the chain may tear) and the chain both take this mode.
 */
static VkPresentModeKHR
wsi_win32_chain_present_mode(struct wsi_device *wsi_device,
                             const VkSwapchainCreateInfoKHR *create_info)
{
   return wsi_win32_settings_present_mode(&wsi_device->win32.present_settings,
                                          wsi_swapchain_get_present_mode(wsi_device, create_info));
}

/* Creates one chain on the route given. On failure the chain is gone and *swapchain_out is unset. */
static VkResult
wsi_win32_create_chain(wsi_win32_surface *surface,
                       VkDevice device,
                       struct wsi_device *wsi_device,
                       const VkSwapchainCreateInfoKHR *create_info,
                       const VkAllocationCallbacks *allocator,
                       struct wsi_win32_swapchain *old_chain,
                       bool use_dxgi,
                       bool direct_copy,
                       const char *route_reason,
                       struct wsi_swapchain **swapchain_out)
{
   struct wsi_win32 *wsi =
      (struct wsi_win32 *) wsi_device->wsi[VK_ICD_WSI_PLATFORM_WIN32];

   /* M15.14: the plan is made before the chain is allocated, because the buffer count it decides
    * is also the number of images this chain has. A GDI chain keeps the application's own count:
    * there is no DXGI swap chain to have buffers, and nothing of this criterion applies to it.
    */
   const bool hwnd_target = use_dxgi && wsi_device->win32.hwnd_target;
   const struct wsi_iflip_knobs *knobs = wsi_iflip_knobs_now();
   const struct wsi_win32_format *plan_format = wsi_win32_find_format(create_info->imageFormat);
   const VkImageUsageFlags2KHR image_usage = vk_swapchain_usage_flags(create_info);

   struct wsi_dxgi_image_params dxgi_image_params = {
      { WSI_IMAGE_TYPE_DXGI },
   };
   dxgi_image_params.storage_image = (image_usage & VK_IMAGE_USAGE_STORAGE_BIT) != 0;
   dxgi_image_params.direct_copy = use_dxgi && direct_copy;

   /* Whether this chain will really have the route's own copy lists, which is what allows more
    * than two buffers: the blit type decides that (wsi_dxgi_record_blits returns at once for
    * WSI_SWAPCHAIN_NO_BLIT), and it is computable here, before the chain exists.
    */
   const bool own_copy = use_dxgi &&
      wsi_dxgi_image_needs_blit(wsi_device, &dxgi_image_params, device) != WSI_SWAPCHAIN_NO_BLIT;
   /* One window read, kept on the chain: the plan, the reason and the log line all come from it. */
   const struct wsi_iflip_geometry geometry = wsi_iflip_geometry_of(surface->base.hwnd);
   /* The plane's formats, read once for the chain like the window. */
   const char *plane_reading = "not-asked";
   const bool plane_formats = !use_dxgi || !wsi_device->win32.scanout_plane_formats ||
      wsi_device->win32.scanout_plane_formats(wsi_device->pdevice, &plane_reading);
   const struct wsi_iflip_inputs inputs =
      wsi_iflip_inputs_of(wsi_device, create_info, &geometry, hwnd_target,
                          wsi_win32_chain_present_mode(wsi_device, create_info),
                          plan_format ? (uint32_t)plan_format->buffer : 0u,
                          use_dxgi ? wsi_iflip_system_tearing(wsi->dxgi.factory) : false,
                          own_copy, plane_formats);
   const struct wsi_iflip_plan plan = wsi_iflip_plan_of(knobs, &inputs);

   const unsigned num_images = use_dxgi ? plan.buffer_count : create_info->minImageCount;
   struct wsi_win32_swapchain *chain;
   if (num_images > (SIZE_MAX - sizeof(*chain)) / sizeof(chain->images[0]))
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   size_t size = sizeof(*chain) + (size_t)num_images * sizeof(chain->images[0]);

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

   struct wsi_cpu_image_params cpu_image_params = {
      { WSI_IMAGE_TYPE_CPU },
   };

   struct wsi_base_image_params *image_params = use_dxgi ?
      &dxgi_image_params.base : &cpu_image_params.base;

   /* Set before wsi_swapchain_init: the image configuration reads them through the chain. */
   chain->is_dxgi = use_dxgi;
   chain->hwnd_target = hwnd_target;
   chain->direct_copy = dxgi_image_params.direct_copy;
   chain->iflip = plan;
   /* A GDI chain has no back buffers, and its image count is the application's own
    * (num_images above). buffer_count is the DXGI buffer count and the image count of a DXGI
    * chain only, so on the GDI path it is zero and can never be read as an image count
    * (review of r1).
    */
   if (!use_dxgi)
      chain->iflip.buffer_count = 0;
   chain->iflip_geometry = geometry;
   chain->iflip_plane = plane_reading;
   chain->iflip_plane_formats = plane_formats;
   chain->iflip_reason = plan.eligible ? WSI_IFLIP_ELIGIBLE : plan.reason;
   chain->iflip_presents = 0;
   chain->iflip_warned = false;
   chain->route_reason = route_reason;
   chain->wsi = wsi;
   chain->surface = surface;

   VkResult result = wsi_swapchain_init(wsi_device, &chain->base, device, create_info,
                                        num_images, image_params, allocator);
   if (result != VK_SUCCESS) {
      u_cnd_monotonic_destroy(&chain->acquire_cond);
      mtx_destroy(&chain->acquire_mutex);
      vk_free(allocator, chain);
      return result;
   }

   chain->base.present_mode = wsi_win32_chain_present_mode(wsi_device, create_info);

   chain->present_log = NULL;
   chain->present_log_lines = 0;
   chain->pending_present_image = 0;
   chain->pending_present_value = 0;
   chain->stage_log_bits = 0;
   chain->created_ns = os_time_get_nano();
#if defined(AMDGPU_WDDM_LAB_FLAVOUR)
   const char *present_log_path = getenv("BC250_WSI_PRESENT_LOG");
#else
   const char *present_log_path = NULL; /* no file that the environment names in a release build */
#endif
   if (present_log_path && present_log_path[0]) {
      chain->present_log = fopen(present_log_path, "a");
      if (chain->present_log) {
         fprintf(chain->present_log,
                 "# chain %p %ux%u format %u images %u path %s mode %u target %s reason %s\n"
                 "chain,path,present_id,enter_us,copy_us,blit_us,dwmflush_us,result\n",
                 (void *)chain, create_info->imageExtent.width,
                 create_info->imageExtent.height, (unsigned)create_info->imageFormat,
                 num_images, use_dxgi ? (chain->direct_copy ? "dxgi-direct" : "dxgi") : "gdi",
                 (unsigned)chain->base.present_mode,
                 !use_dxgi ? "gdi" : chain->hwnd_target ? "window" : "composition",
                 route_reason ? route_reason : "-");
         fflush(chain->present_log);
      }
   }

   chain->base.destroy = wsi_win32_swapchain_destroy;
   chain->base.get_wsi_image = wsi_win32_get_wsi_image;
   chain->base.acquire_next_image = wsi_win32_acquire_next_image;
   chain->base.release_images = wsi_win32_release_images;
   chain->base.queue_present = wsi_win32_queue_present;
   if (chain->direct_copy)
      chain->base.prepare_present_blit = wsi_win32_prepare_present_blit;
   chain->base.wait_for_present = wsi_win32_wait_for_present;
   chain->base.wait_for_present2 = wsi_win32_wait_for_present;
   chain->base.set_present_mode = wsi_win32_set_present_mode;
   if (use_dxgi)
      chain->base.set_hdr_metadata = wsi_win32_set_hdr_metadata;
   chain->extent = create_info->imageExtent;
   chain->format = create_info->imageFormat;
   chain->status = VK_SUCCESS;
   chain->wnd = surface->base.hwnd;

   if (use_dxgi) {
      result = wsi_win32_surface_create_swapchain_dxgi(surface, device, wsi, create_info, chain,
                                                       old_chain);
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

   /* Every image has its back buffer now, so the copies can be recorded: one per (image, back
    * buffer) pair (M15.14, wsi_win32_iflip.h).
    */
   if (use_dxgi) {
      result = wsi_dxgi_record_blits(chain);
      if (result != VK_SUCCESS)
         goto fail;
   }

   if (!use_dxgi)
      wsi_win32_gdi_worker_start(chain);

   /* The images and their D3D12 blit contexts exist. Before this line the chain was only the swap
    * chain; after it the next route line comes from the first present.
    */
   wsi_win32_stage_log(chain, WSI_WIN32_STAGE_IMAGES);

   *swapchain_out = &chain->base;

   return VK_SUCCESS;

fail:
   if (!chain->hwnd_target && surface->visual && surface->current_swapchain == chain) {
      surface->visual->SetContent(NULL);
      surface->current_swapchain = NULL;
      wsi->dxgi.dcomp->Commit();
   }
   wsi_win32_swapchain_destroy(&chain->base, allocator);
   return result;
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

   struct wsi_win32_swapchain *old_chain = NULL;
   if (create_info->oldSwapchain) {
      old_chain = (struct wsi_win32_swapchain *)create_info->oldSwapchain;
      mtx_lock(&old_chain->acquire_mutex);
      old_chain->retired = true;
      u_cnd_monotonic_broadcast(&old_chain->acquire_cond);
      mtx_unlock(&old_chain->acquire_mutex);
   }

   /* The route of this chain. The device offers DXGI when it gave the hooks; the driver may still
    * refuse it for this chain (route_allowed), and a DXGI chain that cannot be made falls back to
    * CPU images, unless its format has no CPU path.
    */
   const struct wsi_win32_format *format = wsi_win32_find_format(create_info->imageFormat);
   const bool dxgi_only = format && format->dxgi_only;
   const char *reason = "device";
   bool use_dxgi = wsi->dxgi.factory && wsi_win32_device_uses_dxgi(wsi_device) &&
                   (wsi_device->win32.hwnd_target || wsi->dxgi.dcomp);
   if (!wsi_win32_device_uses_dxgi(wsi_device))
      reason = "gdi-device";
   else if (!wsi->dxgi.factory)
      reason = "no-dxgi-factory";
   else if (!use_dxgi)
      reason = "no-dcomp";
   if (use_dxgi && wsi_device->win32.route_allowed &&
       !wsi_device->win32.route_allowed(wsi_device->pdevice, &reason))
      use_dxgi = false;
   /* A wait of the route expired before it had ever presented: this instance does not try the DXGI
    * route again (wsi_win32_deadline.h).
    */
   if (use_dxgi && !wsi_win32_route_usable(&wsi->route)) {
      use_dxgi = false;
      reason = "route-deadline";
   }
   if (use_dxgi && !format) {
      use_dxgi = false;
      reason = "format";
   }

   VkResult result = VK_ERROR_INITIALIZATION_FAILED;
   if (use_dxgi) {
      if (wsi_device->win32.direct_dxgi_copy) {
         result = wsi_win32_create_chain(surface, device, wsi_device, create_info, allocator,
                                         old_chain, true, true, "ok", swapchain_out);
         if (result == VK_SUCCESS)
            return result;
         if (result == VK_ERROR_OUT_OF_HOST_MEMORY || result == VK_ERROR_DEVICE_LOST)
            return result;
         if (wsi_device->win32.route_log) {
            char line[192];
            snprintf(line, sizeof(line),
                     "swapchain %ux%u format %u: direct DXGI copy setup failed (%d), "
                     "falling back to D3D12 CopyResource blit",
                     create_info->imageExtent.width, create_info->imageExtent.height,
                     (unsigned)create_info->imageFormat, (int)result);
            wsi_device->win32.route_log(device, line);
         }
      }
      result = wsi_win32_create_chain(surface, device, wsi_device, create_info, allocator,
                                      old_chain, true, false,
                                      wsi_device->win32.direct_dxgi_copy ? "direct-copy-fallback"
                                                                         : "ok",
                                      swapchain_out);
      if (result == VK_SUCCESS)
         return result;
      if (result == VK_ERROR_OUT_OF_HOST_MEMORY || result == VK_ERROR_DEVICE_LOST)
         return result;
      reason = "dxgi-create-failed";
   }

   if (wsi_win32_device_uses_dxgi(wsi_device) && wsi_device->win32.route_log) {
      char line[160];
      snprintf(line, sizeof(line), "swapchain %ux%u format %u: CPU images (GDI), reason %s%s",
               create_info->imageExtent.width, create_info->imageExtent.height,
               (unsigned)create_info->imageFormat, reason,
               dxgi_only ? ", format has no CPU path: refused" : "");
      wsi_device->win32.route_log(device, line);
   }
   if (dxgi_only || !format)
      return use_dxgi ? result : VK_ERROR_INITIALIZATION_FAILED;

   return wsi_win32_create_chain(surface, device, wsi_device, create_info, allocator,
                                 old_chain, false, false, reason, swapchain_out);
}

static IDXGIFactory4 *
dxgi_get_factory(bool debug, const char **failure, HRESULT *failure_hr)
{
   HMODULE dxgi_mod = util_load_system_library(L"DXGI.DLL");
   *failure = "dxgi-load";
   if (!dxgi_mod) {
      *failure_hr = HRESULT_FROM_WIN32(GetLastError());
      return NULL;
   }

   typedef HRESULT(WINAPI *PFN_CREATE_DXGI_FACTORY2)(UINT flags, REFIID riid, void **ppFactory);
   PFN_CREATE_DXGI_FACTORY2 CreateDXGIFactory2;

   CreateDXGIFactory2 = (PFN_CREATE_DXGI_FACTORY2)GetProcAddress(dxgi_mod, "CreateDXGIFactory2");
   if (!CreateDXGIFactory2) {
      *failure_hr = HRESULT_FROM_WIN32(GetLastError());
      return NULL;
   }

   UINT flags = 0;
   if (debug)
      flags |= DXGI_CREATE_FACTORY_DEBUG;

   IDXGIFactory4 *factory;
   HRESULT hr = CreateDXGIFactory2(flags, IID_PPV_ARGS(&factory));
   if (FAILED(hr)) {
      *failure = "dxgi-factory";
      *failure_hr = hr;
      return NULL;
   }

   return factory;
}

static IDCompositionDevice *
dcomp_get_device(const char **failure, HRESULT *failure_hr)
{
   HMODULE dcomp_mod = util_load_system_library(L"DComp.DLL");
   *failure = "dcomp-load";
   if (!dcomp_mod) {
      *failure_hr = HRESULT_FROM_WIN32(GetLastError());
      return NULL;
   }

   typedef HRESULT (STDAPICALLTYPE *PFN_DCOMP_CREATE_DEVICE)(IDXGIDevice *, REFIID, void **);
   PFN_DCOMP_CREATE_DEVICE DCompositionCreateDevice;

   DCompositionCreateDevice = (PFN_DCOMP_CREATE_DEVICE)GetProcAddress(dcomp_mod, "DCompositionCreateDevice");
   if (!DCompositionCreateDevice) {
      *failure_hr = HRESULT_FROM_WIN32(GetLastError());
      return NULL;
   }

   IDCompositionDevice *device;
   HRESULT hr = DCompositionCreateDevice(NULL, IID_PPV_ARGS(&device));
   if (FAILED(hr)) {
      *failure = "dcomp-device";
      *failure_hr = hr;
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
      const char *failure = NULL;
      HRESULT failure_hr = S_OK;
      wsi->dxgi.factory = dxgi_get_factory(WSI_DEBUG & WSI_DEBUG_DXGI, &failure, &failure_hr);
      if (!wsi->dxgi.factory) {
         wsi_device->win32.init_failure = failure;
         wsi_device->win32.init_hr = (long)failure_hr;
         wsi_device->sw = true;
         goto sw_fallback;
      }
      wsi->dxgi.dcomp = dcomp_get_device(&failure, &failure_hr);
      if (!wsi->dxgi.dcomp) {
         wsi_device->win32.init_failure = failure;
         wsi_device->win32.init_hr = (long)failure_hr;
         wsi->dxgi.factory->Release();
         wsi->dxgi.factory = NULL;
         wsi_device->sw = true;
         goto sw_fallback;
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
