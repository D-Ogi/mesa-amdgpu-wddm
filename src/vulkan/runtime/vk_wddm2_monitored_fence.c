/*
 * Copyright © 2021 Intel Corporation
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

#include "vk_wddm2_monitored_fence.h"

#include <assert.h>
#include <inttypes.h>
#include <stdlib.h>

#include "c11/threads.h"
#include "util/os_time.h"
#include "util/timespec.h"
#include "util/u_atomic.h"

#ifndef _WIN32
#include <poll.h>
#include <sys/eventfd.h>
#endif

/* Windows headers conflict with Wayland and XLib headers */
#undef VK_USE_PLATFORM_WAYLAND_KHR
#undef VK_USE_PLATFORM_XLIB_KHR
#undef VK_USE_PLATFORM_XLIB_XRANDR_EXT

#include "vk_async_event.h"
#include "vk_device.h"
#include "vk_wddm2_dispatch_table.h"
#include "vk_log.h"
#include "vk_queue.h"
#include "vk_util.h"

/* Windows headers need to be included dead last because they have lots of
 * #defines which may mess with other included headers.
 */
#include "d3dkmthk.h"

typedef struct _UNICODE_STRING {
  USHORT Length;
  USHORT MaximumLength;
  PWSTR  Buffer;
} UNICODE_STRING, *PUNICODE_STRING;

typedef struct _OBJECT_ATTRIBUTES {
  ULONG           Length;
  HANDLE          RootDirectory;
  PUNICODE_STRING ObjectName;
  ULONG           Attributes;
  PVOID           SecurityDescriptor;
  PVOID           SecurityQualityOfService;
} OBJECT_ATTRIBUTES;


static struct vk_wddm2_monitored_fence *
to_wddm2_monitored_fence(struct vk_sync *sync)
{
   assert(vk_sync_type_is_wddm2_monitored_fence(sync->type));
   return container_of(sync, struct vk_wddm2_monitored_fence, base);
}

static VkResult
NTSTATUS_to_VkResult(struct vk_device *device,
                     NTSTATUS status)
{
   switch (status) {
   case STATUS_SUCCESS:
      return VK_SUCCESS;
   case STATUS_NO_MEMORY:
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
   case STATUS_DEVICE_REMOVED:
      return vk_device_set_lost(device, "Received STATUS_DEVICE_REMOVED");
   default:
      return vk_errorf(device, VK_ERROR_UNKNOWN,
                       "Unknown NTSTATUS: 0x%x", status);
   }
}

static VkResult
vk_wddm2_monitored_fence_init(struct vk_device *device,
                              struct vk_sync *sync,
                              uint64_t initial_value)
{
   struct vk_wddm2_monitored_fence *fence = to_wddm2_monitored_fence(sync);
   NTSTATUS status;

   D3DKMT_CREATESYNCHRONIZATIONOBJECT2 create = {
      .hDevice = device->wddm2_handle,
      .Info = {
         .Type = D3DDDI_MONITORED_FENCE,
         .Flags = {
            .Shared = (sync->flags & VK_SYNC_IS_SHARED) != 0,
            .NtSecuritySharing = (sync->flags & VK_SYNC_IS_SHARED) != 0,
            /* This gets us 64-bit fences */
            .NoGPUAccess = false,
         },
         .MonitoredFence = {
            .InitialFenceValue = initial_value,
            .EngineAffinity = 1,
         },
      }
   };
   status = BC250_WDDM_CALL(&device->bc250_host, CreateSynchronizationObject2, &create);
   if (unlikely(!NT_SUCCESS(status)))
       return NTSTATUS_to_VkResult(device, status);

   fence->handle = create.hSyncObject;
   fence->value_map = create.Info.MonitoredFence.FenceValueCPUVirtualAddress;
   fence->pending_value = initial_value;
#ifdef _WIN32
   fence->shared_handle_imported = false;
   {
      if (!device->bc250_host.dispatch) {
      OBJECT_ATTRIBUTES oa = { sizeof(OBJECT_ATTRIBUTES) };
      WDDM2_DISPATCH(ShareObjects(
         1,
         &fence->handle,
         &oa,
         D3DDDI_SYNC_OBJECT_ALL_ACCESS,
         &fence->shared_handle
      ));
      }
   }
#endif

   return VK_SUCCESS;
}

static void
vk_wddm2_monitored_fence_finish(struct vk_device *device,
                                struct vk_sync *sync)
{
   struct vk_wddm2_monitored_fence *fence = to_wddm2_monitored_fence(sync);

#ifdef _WIN32
   if (fence->shared_handle) {
      ASSERTED BOOL ok = CloseHandle(fence->shared_handle);
      assert(ok);
   }
#endif

   const D3DKMT_DESTROYSYNCHRONIZATIONOBJECT destroy = {
      .hSyncObject = fence->handle,
   };
   ASSERTED NTSTATUS status = BC250_WDDM_CALL(&device->bc250_host, DestroySynchronizationObject, &destroy);
   assert(NT_SUCCESS(status));
}

static VkResult
vk_wddm2_monitored_fence_move(struct vk_device *device,
                               struct vk_sync *_dst,
                               struct vk_sync *_src)
{
   struct vk_wddm2_monitored_fence *dst = to_wddm2_monitored_fence(_dst);
   struct vk_wddm2_monitored_fence *src = to_wddm2_monitored_fence(_src);

   SWAP(dst->handle, src->handle);
   SWAP(dst->value_map, src->value_map);
   /* BD-200: the submitted value belongs to the payload. */
   SWAP(dst->pending_value, src->pending_value);
#ifdef _WIN32
   SWAP(dst->shared_handle, src->shared_handle);
   SWAP(dst->shared_handle_imported, src->shared_handle_imported);
#endif

   return VK_SUCCESS;
}

static VkResult
vk_wddm2_monitored_fence_signal(struct vk_device *device,
                                struct vk_sync *sync,
                                uint64_t value)
{
   struct vk_wddm2_monitored_fence *fence = to_wddm2_monitored_fence(sync);

   if (!bc250_host_fence_valid(&device->bc250_host,p_atomic_read(fence->value_map),"sync CPU signal",fence->handle))
      return vk_device_set_lost(device,"Hosted fence lost before signal");
   assert(value > p_atomic_read(fence->value_map));

   const D3DKMT_SIGNALSYNCHRONIZATIONOBJECTFROMCPU signal = {
      .hDevice = device->wddm2_handle,
      .ObjectCount = 1,
      .ObjectHandleArray = &fence->handle,
      .FenceValueArray = &value,
      .Flags = {
         .AllowFenceRewind = true,
      },
   };
   NTSTATUS status = BC250_WDDM_CALL(&device->bc250_host, SignalSynchronizationObjectFromCpu, &signal);
   if (unlikely(!NT_SUCCESS(status))) {
      return NTSTATUS_to_VkResult(device, status);
   }

   vk_wddm2_monitored_fence_note_submitted(fence, value);
   return VK_SUCCESS;
}

static VkResult
vk_wddm2_monitored_fence_get_value(struct vk_device *device,
                                   struct vk_sync *sync,
                                   uint64_t *value)
{
   struct vk_wddm2_monitored_fence *fence = to_wddm2_monitored_fence(sync);
   *value = p_atomic_read(fence->value_map);
   if (!bc250_host_fence_valid_fast(&device->bc250_host,*value,"sync value",fence->handle))
      return vk_device_set_lost(device,"Hosted fence value invalid");
   return VK_SUCCESS;
}

/* The time between two liveness checks of a CPU wait (BD-179). The host tests
 * shorten it; nothing else writes it. */
uint64_t vk_wddm2_monitored_fence_wait_slice_ns = 1000000000ull;

/* Read the fences of a wait: VK_SUCCESS when the wait is satisfied,
 * VK_NOT_READY when it is not, VK_ERROR_DEVICE_LOST when a fence reads the
 * lost-device value or the host reports the loss.
 */
static VkResult
vk_wddm2_monitored_fence_poll(struct vk_device *device,
                              uint32_t wait_count,
                              const struct vk_sync_wait *waits,
                              enum vk_sync_wait_flags wait_flags,
                              const char *site)
{
   uint32_t ready = 0;
   for (uint32_t i = 0; i < wait_count; i++) {
      struct vk_wddm2_monitored_fence *fence =
         to_wddm2_monitored_fence(waits[i].sync);

      uint64_t value=p_atomic_read(fence->value_map);
      if (!bc250_host_fence_valid_fast(&device->bc250_host,value,site,fence->handle))
         return vk_device_set_lost(device,"Hosted fence lost while polling");
      if (value >= waits[i].wait_value) ready++;
   }
   if (ready == wait_count || ((wait_flags & VK_SYNC_WAIT_ANY) && ready > 0))
      return VK_SUCCESS;
   return VK_NOT_READY;
}

/* Whether a CPU wait must stop after a slice that ended without its event.
 * A hosted device asks its host, which knows whether the adapter of the
 * device is still in the system (BD-179). A kernel device reads its
 * execution state. A query that fails for another reason than a removed
 * device is no evidence of a loss: the wait continues.
 */
static bool
vk_wddm2_wait_slice_device_lost(struct vk_device *device)
{
   if (device->bc250_host.dispatch)
      return bc250_host_check_status(&device->bc250_host) < 0;

   D3DKMT_GETDEVICESTATE get_state = {
      .hDevice = device->wddm2_handle,
      .StateType = D3DKMT_DEVICESTATE_EXECUTION,
   };
   NTSTATUS status = BC250_WDDM_CALL(&device->bc250_host, GetDeviceState, &get_state);
   if (!NT_SUCCESS(status))
      return status == STATUS_DEVICE_REMOVED;
   return get_state.ExecutionState != D3DKMT_DEVICEEXECUTION_ACTIVE;
}

/* BD-200: the wait for VK_SYNC_WAIT_PENDING, after vk_wddm2_check_device_status. */
static bool
vk_wddm2_monitored_fence_pending_known(uint32_t wait_count,
                                       const struct vk_sync_wait *waits);
static VkResult
vk_wddm2_monitored_fence_wait_pending(struct vk_device *device,
                                      uint32_t wait_count,
                                      const struct vk_sync_wait *waits,
                                      enum vk_sync_wait_flags wait_flags,
                                      uint64_t abs_timeout_ns);

static VkResult
vk_wddm2_monitored_fence_wait_many(struct vk_device *device,
                                   uint32_t wait_count,
                                   const struct vk_sync_wait *waits,
                                   enum vk_sync_wait_flags wait_flags,
                                   uint64_t abs_timeout_ns)
{
   VkResult result;
   NTSTATUS status;

   /* BD-200: VK_SYNC_WAIT_PENDING asks for the submission of the signal, not
    * for its completion (vk_sync.h). The threaded and on-demand submit modes
    * use it to hold a submission until its waits are in the kernel's hands;
    * a wait for completion there makes the CPU wait for the GPU on every
    * submission (Quake II RTX 64 fps against 73, the revert 3b660ba0). This
    * process knows every signal of a payload that no other process can
    * reach. For a payload that another process can signal, this process
    * cannot see the submission, so the wait below is for completion, which
    * implies it.
    */
   if ((wait_flags & VK_SYNC_WAIT_PENDING) &&
       vk_wddm2_monitored_fence_pending_known(wait_count, waits))
      return vk_wddm2_monitored_fence_wait_pending(device, wait_count, waits,
                                                   wait_flags, abs_timeout_ns);

   /* Quick poll all the fences ourselves.  We may not have to call into the
    * kernel at all.
    */
   result = vk_wddm2_monitored_fence_poll(device, wait_count, waits,
                                          wait_flags, "sync CPU wait: poll");
   if (result != VK_NOT_READY)
      return result;

   if (abs_timeout_ns == 0)
      return VK_TIMEOUT;

   uint64_t now_ns = os_time_get_nano();
   if (abs_timeout_ns <= now_ns)
      return VK_TIMEOUT;

   /* A NULL hAsyncEvent makes D3DKMT wait indefinitely. Always request
    * notification so finite Vulkan deadlines remain under our control.
    */
   HANDLE async_event = 0;
   result = vk_async_event_create(&async_event);
   if (unlikely(result != VK_SUCCESS))
      return result;

   STACK_ARRAY(D3DKMT_HANDLE, handles, wait_count);
   STACK_ARRAY(uint64_t, wait_values, wait_count);

   for (uint64_t i = 0; i < wait_count; i++) {
      handles[i] = to_wddm2_monitored_fence(waits[i].sync)->handle,
      wait_values[i] = waits[i].wait_value;
   }

   const D3DKMT_WAITFORSYNCHRONIZATIONOBJECTFROMCPU wait = {
      .hDevice = device->wddm2_handle,
      .ObjectCount = wait_count,
      .ObjectHandleArray = handles,
      .FenceValueArray = wait_values,
      .Flags = {
         .WaitAny = (wait_flags & VK_SYNC_WAIT_ANY) != 0,
      },
      .hAsyncEvent = async_event,
   };
   status = BC250_WDDM_CALL(&device->bc250_host, WaitForSynchronizationObjectFromCpu, &wait);

   STACK_ARRAY_FINISH(handles);
   STACK_ARRAY_FINISH(wait_values);

   if (unlikely(!NT_SUCCESS(status))) {
      result = NTSTATUS_to_VkResult(device, status);
      goto fail_close_event;
   }

   /* BD-179: wait in slices. The kernel does not set the event of a wait on
    * the fence of a stopped adapter: after a PnP restart of the display
    * device (pnputil /restart-device, a driver install) the fences of the old
    * device keep their last value, and a wait for a later value never ends.
    * In the dump of the hung explorer.exe (2026-11-02, tester.35) the
    * wallpaper's device release waited here with no bound for a graphics
    * fence that read 1, for value 2, while it held the composition lock of
    * the desktop window. So after each slice that ends without the event,
    * read the fences again and ask whether the device is lost. A slow fence
    * on a live device is no loss (K225): the wait then continues to the
    * caller's deadline.
    */
   for (;;) {
      now_ns = os_time_get_nano();
      if (now_ns >= abs_timeout_ns) {
         result = VK_TIMEOUT;
         break;
      }
      result = vk_async_event_wait(async_event,
                                   MIN2(abs_timeout_ns - now_ns,
                                        vk_wddm2_monitored_fence_wait_slice_ns));
      if (result != VK_TIMEOUT)
         break;
      result = vk_wddm2_monitored_fence_poll(device, wait_count, waits,
                                             wait_flags,
                                             "sync CPU wait: slice");
      if (result != VK_NOT_READY)
         break;
      if (vk_wddm2_wait_slice_device_lost(device)) {
         result = vk_device_set_lost(device,
            "Device lost during a fence wait (stopped adapter, BD-179)");
         break;
      }
      result = VK_TIMEOUT;
   }

   if (result == VK_SUCCESS) {
      for (uint32_t i=0;i<wait_count;++i) {
         struct vk_wddm2_monitored_fence *fence=to_wddm2_monitored_fence(waits[i].sync);
         if (!bc250_host_fence_valid_fast(&device->bc250_host,p_atomic_read(fence->value_map),"sync CPU wait: wake",
                                     fence->handle)) {
            result=vk_device_set_lost(device,"Hosted fence lost after wake");
            break;
         }
      }
      if (result==VK_SUCCESS) result=vk_wddm2_check_device_status(device);
   }

fail_close_event:
   vk_async_event_close(async_event);

   return result;
}

#ifdef _WIN32
static VkResult
vk_wddm2_monitored_fence_import_opaque_win32_handle(struct vk_device *device,
                                                    struct vk_sync *sync,
                                                    void *handle,
                                                   const wchar_t *name)
{
   struct vk_wddm2_monitored_fence *fence = to_wddm2_monitored_fence(sync);
   bool shared = (sync->flags & VK_SYNC_IS_SHARED) != 0;
   NTSTATUS status;
   
   assert(name == NULL);

   D3DKMT_OPENSYNCOBJECTFROMNTHANDLE2 open = {
      .hNtHandle = (HANDLE) handle,
      .hDevice = device->wddm2_handle,
      .Flags = {
         .Shared = shared,
         .NtSecuritySharing = shared,
         /* This gets us 64-bit fences */
         .NoGPUAccess = true,
      },
   };

   status = BC250_WDDM_CALL(&device->bc250_host, OpenSyncObjectFromNtHandle2, &open);
   if (unlikely(!NT_SUCCESS(status)))
      return NTSTATUS_to_VkResult(device, status);

   vk_wddm2_monitored_fence_finish(device, sync);

   fence->handle = open.hSyncObject;
   fence->shared_handle = handle;
   fence->value_map = open.MonitoredFence.FenceValueCPUVirtualAddress;
   fence->shared_handle_imported = true;

   return VK_SUCCESS;
}

static VkResult
vk_wddm2_monitored_fence_export_opaque_win32_handle(struct vk_device *device,
                                                    struct vk_sync *sync,
                                                    void **handle)
{
   struct vk_wddm2_monitored_fence *fence = to_wddm2_monitored_fence(sync);

   HANDLE process = GetCurrentProcess();
   BOOL ok = DuplicateHandle(process, (HANDLE)fence->shared_handle,
                             process, (HANDLE *)handle, 0,
                             false, DUPLICATE_SAME_ACCESS);
   if (!ok)
      return vk_errorf(device, VK_ERROR_UNKNOWN, "DuplicateHandle failed");

   return VK_SUCCESS;
}
#endif

const struct vk_sync_type vk_wddm2_monitored_fence_type = {
   .size = sizeof(struct vk_wddm2_monitored_fence),
   /* WAIT_BEFORE_SIGNAL is declared, so the runtime selects the NATIVE
    * timeline mode and the IMMEDIATE submit mode. Without it the runtime
    * selects ASSISTED mode, which needs a correct VK_SYNC_WAIT_PENDING (a
    * wait for the submission of the signal). wait_many ignores that flag and
    * waits for the fence value, so ASSISTED mode held each submission until
    * the GPU completed its waits: Quake II RTX lost 11 % of its frame rate
    * on the tester.36 candidate. The flag goes away again only together with
    * a correct WAIT_PENDING (BD-200). */
   .features = VK_SYNC_FEATURE_TIMELINE |
               VK_SYNC_FEATURE_GPU_WAIT |
               VK_SYNC_FEATURE_CPU_WAIT |
               VK_SYNC_FEATURE_CPU_SIGNAL |
               VK_SYNC_FEATURE_WAIT_ANY |
               VK_SYNC_FEATURE_WAIT_PENDING |
               VK_SYNC_FEATURE_WAIT_BEFORE_SIGNAL,
   .init = vk_wddm2_monitored_fence_init,
   .finish = vk_wddm2_monitored_fence_finish,
   .move = vk_wddm2_monitored_fence_move,
   .signal = vk_wddm2_monitored_fence_signal,
   .get_value = vk_wddm2_monitored_fence_get_value,
   .wait_many = vk_wddm2_monitored_fence_wait_many,
   .export_win32_handle = vk_wddm2_monitored_fence_export_opaque_win32_handle,
   .import_win32_handle = vk_wddm2_monitored_fence_import_opaque_win32_handle,
};

const struct vk_sync_type vk_wddm2_monitored_fence_hosted_type = {
   .size = sizeof(struct vk_wddm2_monitored_fence),
   /* WAIT_BEFORE_SIGNAL is declared: same reason as above. */
   .features = VK_SYNC_FEATURE_TIMELINE |
               VK_SYNC_FEATURE_GPU_WAIT |
               VK_SYNC_FEATURE_CPU_WAIT |
               VK_SYNC_FEATURE_CPU_SIGNAL |
               VK_SYNC_FEATURE_WAIT_ANY |
               VK_SYNC_FEATURE_WAIT_PENDING |
               VK_SYNC_FEATURE_WAIT_BEFORE_SIGNAL,
   .init = vk_wddm2_monitored_fence_init,
   .finish = vk_wddm2_monitored_fence_finish,
   .move = vk_wddm2_monitored_fence_move,
   .signal = vk_wddm2_monitored_fence_signal,
   .get_value = vk_wddm2_monitored_fence_get_value,
   .wait_many = vk_wddm2_monitored_fence_wait_many,
};

const struct vk_sync_type vk_wddm2_monitored_fence_hosted_bound_type = {
   .size = sizeof(struct vk_wddm2_monitored_fence),
   /* WAIT_BEFORE_SIGNAL is declared. A bound device submits each batch inside the host's call that made
    * it, so it needs the NATIVE timeline mode and the IMMEDIATE submit mode, and radv_CreateDevice refuses
    * a bound device in any other submit mode. The bound type must keep this flag even if the hosted type
    * loses it again. */
   .features = VK_SYNC_FEATURE_TIMELINE |
               VK_SYNC_FEATURE_GPU_WAIT |
               VK_SYNC_FEATURE_CPU_WAIT |
               VK_SYNC_FEATURE_CPU_SIGNAL |
               VK_SYNC_FEATURE_WAIT_ANY |
               VK_SYNC_FEATURE_WAIT_PENDING |
               VK_SYNC_FEATURE_WAIT_BEFORE_SIGNAL,
   .init = vk_wddm2_monitored_fence_init,
   .finish = vk_wddm2_monitored_fence_finish,
   .move = vk_wddm2_monitored_fence_move,
   .signal = vk_wddm2_monitored_fence_signal,
   .get_value = vk_wddm2_monitored_fence_get_value,
   .wait_many = vk_wddm2_monitored_fence_wait_many,
};

VkResult
vk_wddm2_check_device_status(struct vk_device *device)
{
   if (device->bc250_host.dispatch)
      return bc250_host_check_status(&device->bc250_host)<0 ?
         vk_device_set_lost(device,"Hosted runtime reports device loss") : VK_SUCCESS;
   NTSTATUS status;

   D3DKMT_GETDEVICESTATE get_state = {
      .hDevice = device->wddm2_handle,
      .StateType = D3DKMT_DEVICESTATE_EXECUTION,
   };
   status = BC250_WDDM_CALL(&device->bc250_host, GetDeviceState, &get_state);
   if (unlikely(!NT_SUCCESS(status))) {
      return vk_errorf(device, VK_ERROR_UNKNOWN,
                       "D3DKMTGetDeviceState failed");
   }

   switch (get_state.ExecutionState) {
   case D3DKMT_DEVICEEXECUTION_ACTIVE:
      return VK_SUCCESS;
   case D3DKMT_DEVICEEXECUTION_RESET:
      return vk_device_set_lost(device, "Device was reset");
   case D3DKMT_DEVICEEXECUTION_HUNG:
      return vk_device_set_lost(device, "Device is hung");
   case D3DKMT_DEVICEEXECUTION_STOPPED:
      return vk_device_set_lost(device, "Device is stopped");
   case D3DKMT_DEVICEEXECUTION_ERROR_OUTOFMEMORY:
      return vk_device_set_lost(device, "Device ran out of memory");
   case D3DKMT_DEVICEEXECUTION_ERROR_DMAFAULT:
      return vk_device_set_lost(device, "Device DMA fault");
   case D3DKMT_DEVICEEXECUTION_ERROR_DMAPAGEFAULT:
      get_state.StateType = D3DKMT_DEVICESTATE_PAGE_FAULT;
      status = BC250_WDDM_CALL(&device->bc250_host, GetDeviceState, &get_state);
      if (unlikely(!NT_SUCCESS(status))) {
         return vk_errorf(device, VK_ERROR_UNKNOWN,
                          "D3DKMTGetDeviceState failed");
      }
      D3DKMT_DEVICEPAGEFAULT_STATE fault = get_state.PageFaultState;

      if (fault.FaultedVirtualAddress) {
         return vk_device_set_lost(device, "Device page fault at 0x%"PRIx64,
                                   fault.FaultedVirtualAddress);
      }

      return vk_device_set_lost(device, "Unknown device page fault");
   default:
      return vk_device_set_lost(device, "Unknown device error");
   }
}

/* BD-200: VK_SYNC_WAIT_PENDING.
 *
 * A wait for pending is a wait for some thread of this process to hand a
 * signal of at least the wait value to the kernel. Every such hand-over goes
 * through vk_wddm2_monitored_fence_note_submitted: the CPU signal above, the
 * GPU signal of vk_wddm2_monitored_fence_gpu_signal_many below and the GPU
 * signal of the winsys submit. It raises the fence's pending value and wakes
 * every pending wait of the process, which sleep on one condition variable.
 * A wake lets each wait read its own fences again, so a wake for another
 * fence costs a read, not a lost wake.
 */
static once_flag vk_wddm2_pending_once = ONCE_FLAG_INIT;
static mtx_t vk_wddm2_pending_mtx;
static cnd_t vk_wddm2_pending_cnd;
/* Active VK_SYNC_WAIT_PENDING waiters inside the wait loop; avoids taking the
 * process-wide pending mutex and calling cnd_broadcast on every submit/signal
 * when no thread is waiting for pending submissions. */
static int32_t vk_wddm2_pending_waiters = 0;

static inline int32_t
vk_wddm2_load_seq_cst_i32(const int32_t *ptr)
{
#if defined(__clang__) || defined(__GNUC__)
   return __atomic_load_n(ptr, __ATOMIC_SEQ_CST);
#else
   return (int32_t)InterlockedCompareExchange((volatile LONG *)ptr, 0, 0);
#endif
}

static inline int32_t
vk_wddm2_inc_seq_cst_i32(int32_t *ptr)
{
#if defined(__clang__) || defined(__GNUC__)
   return __atomic_add_fetch(ptr, 1, __ATOMIC_SEQ_CST);
#else
   return (int32_t)InterlockedIncrement((volatile LONG *)ptr);
#endif
}

static inline int32_t
vk_wddm2_dec_seq_cst_i32(int32_t *ptr)
{
#if defined(__clang__) || defined(__GNUC__)
   return __atomic_sub_fetch(ptr, 1, __ATOMIC_SEQ_CST);
#else
   return (int32_t)InterlockedDecrement((volatile LONG *)ptr);
#endif
}

static inline uint64_t
vk_wddm2_load_seq_cst_u64(const uint64_t *ptr)
{
#if defined(__clang__) || defined(__GNUC__)
   return __atomic_load_n(ptr, __ATOMIC_SEQ_CST);
#else
   return (uint64_t)InterlockedCompareExchange64((volatile LONG64 *)ptr, 0, 0);
#endif
}

static inline uint64_t
vk_wddm2_cmpxchg_seq_cst_u64(uint64_t *ptr, uint64_t expected, uint64_t desired)
{
#if defined(__clang__) || defined(__GNUC__)
   uint64_t cur = expected;
   __atomic_compare_exchange_n(ptr, &cur, desired, false, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST);
   return cur;
#else
   return (uint64_t)InterlockedCompareExchange64((volatile LONG64 *)ptr, (LONG64)desired, (LONG64)expected);
#endif
}

/* In a shared library, atexit handlers run when the library is unloaded. The
 * pending lock is a CRITICAL_SECTION on Windows: if it is not deleted before
 * the ICD is unloaded, Application Verifier stops with LOCK_IN_UNLOADED_DLL
 * (0x201). No device of this module exists at that time, so no wait uses it.
 */
static void
vk_wddm2_pending_fini(void)
{
   cnd_destroy(&vk_wddm2_pending_cnd);
   mtx_destroy(&vk_wddm2_pending_mtx);
}

static void
vk_wddm2_pending_init(void)
{
   mtx_init(&vk_wddm2_pending_mtx, mtx_plain);
   cnd_init(&vk_wddm2_pending_cnd);
   atexit(vk_wddm2_pending_fini);
}

void
vk_wddm2_monitored_fence_note_submitted(struct vk_wddm2_monitored_fence *fence, uint64_t value)
{
   bool raised = false;
   uint64_t old = vk_wddm2_load_seq_cst_u64(&fence->pending_value);
   while (old < value) {
      const uint64_t seen = vk_wddm2_cmpxchg_seq_cst_u64(&fence->pending_value, old, value);
      if (seen == old) {
         raised = true;
         break;
      }
      old = seen;
   }
   if (!raised)
      return;

   /* Dekker pairing: vk_wddm2_cmpxchg_seq_cst_u64 above is a seq_cst RMW on
    * pending_value, followed by a seq_cst load of vk_wddm2_pending_waiters. A
    * waiter executes vk_wddm2_inc_seq_cst_i32 on vk_wddm2_pending_waiters under
    * vk_wddm2_pending_mtx before polling pending_value with a seq_cst load, so
    * a waiter either observes the new value or we observe waiters > 0 and
    * broadcast under the lock. */
   if (vk_wddm2_load_seq_cst_i32(&vk_wddm2_pending_waiters) == 0)
      return;

   call_once(&vk_wddm2_pending_once, vk_wddm2_pending_init);
   mtx_lock(&vk_wddm2_pending_mtx);
   if (vk_wddm2_load_seq_cst_i32(&vk_wddm2_pending_waiters) > 0)
      cnd_broadcast(&vk_wddm2_pending_cnd);
   mtx_unlock(&vk_wddm2_pending_mtx);
}

/* Whether this process sees every signal of these payloads: none can be
 * exported or was imported, so no other process can signal it. */
static bool
vk_wddm2_monitored_fence_pending_known(uint32_t wait_count,
                                       const struct vk_sync_wait *waits)
{
   for (uint32_t i = 0; i < wait_count; i++) {
      if (p_atomic_read(&waits[i].sync->flags) &
          (VK_SYNC_IS_SHAREABLE | VK_SYNC_IS_SHARED))
         return false;
#ifdef _WIN32
      if (to_wddm2_monitored_fence(waits[i].sync)->shared_handle_imported)
         return false;
#endif
   }
   return true;
}

/* VK_SUCCESS when the waits are pending (or complete), VK_NOT_READY when not,
 * VK_ERROR_DEVICE_LOST when a fence reads the lost-device value. Marks
 * nothing lost itself: it runs under the pending lock. */
static VkResult
vk_wddm2_monitored_fence_poll_pending(struct vk_device *device,
                                      uint32_t wait_count,
                                      const struct vk_sync_wait *waits,
                                      enum vk_sync_wait_flags wait_flags)
{
   uint32_t ready = 0;
   for (uint32_t i = 0; i < wait_count; i++) {
      struct vk_wddm2_monitored_fence *fence =
         to_wddm2_monitored_fence(waits[i].sync);

      const uint64_t value = p_atomic_read(fence->value_map);
      if (!bc250_host_fence_valid_fast(&device->bc250_host, value, "sync CPU wait: pending", fence->handle))
         return VK_ERROR_DEVICE_LOST;
      const uint64_t pending = vk_wddm2_load_seq_cst_u64(&fence->pending_value);
      if (MAX2(value, pending) >= waits[i].wait_value)
         ready++;
   }
   if (ready == wait_count || ((wait_flags & VK_SYNC_WAIT_ANY) && ready > 0))
      return VK_SUCCESS;
   return VK_NOT_READY;
}

static VkResult
vk_wddm2_monitored_fence_wait_pending(struct vk_device *device,
                                      uint32_t wait_count,
                                      const struct vk_sync_wait *waits,
                                      enum vk_sync_wait_flags wait_flags,
                                      uint64_t abs_timeout_ns)
{
   VkResult result = vk_wddm2_monitored_fence_poll_pending(device, wait_count,
                                                           waits, wait_flags);
   if (result == VK_ERROR_DEVICE_LOST)
      return vk_device_set_lost(device, "Hosted fence lost while polling");
   if (result != VK_NOT_READY)
      return result;
   if (abs_timeout_ns == 0)
      return VK_TIMEOUT;

   call_once(&vk_wddm2_pending_once, vk_wddm2_pending_init);
   mtx_lock(&vk_wddm2_pending_mtx);
   vk_wddm2_inc_seq_cst_i32(&vk_wddm2_pending_waiters);
   bool lost = false;
   /* BD-179: once per slice ask whether the device is lost: on a stopped
    * adapter nothing submits. The check runs at the end of each slice also
    * while submissions to other fences wake the wait. */
   uint64_t check_ns = os_time_get_nano() + vk_wddm2_monitored_fence_wait_slice_ns;
   for (;;) {
      result = vk_wddm2_monitored_fence_poll_pending(device, wait_count,
                                                     waits, wait_flags);
      if (result != VK_NOT_READY)
         break;

      const uint64_t now_ns = os_time_get_nano();
      if (now_ns >= abs_timeout_ns) {
         result = VK_TIMEOUT;
         break;
      }
      if (now_ns >= check_ns) {
         mtx_unlock(&vk_wddm2_pending_mtx);
         lost = vk_wddm2_wait_slice_device_lost(device);
         mtx_lock(&vk_wddm2_pending_mtx);
         if (lost)
            break;
         check_ns = now_ns + vk_wddm2_monitored_fence_wait_slice_ns;
         continue;
      }

      struct timespec deadline;
      timespec_get(&deadline, TIME_UTC);
      timespec_add_nsec(&deadline, &deadline,
                        MIN2(abs_timeout_ns, check_ns) - now_ns);
      if (cnd_timedwait(&vk_wddm2_pending_cnd, &vk_wddm2_pending_mtx,
                        &deadline) == thrd_error) {
         result = VK_ERROR_UNKNOWN;
         break;
      }
   }
   vk_wddm2_dec_seq_cst_i32(&vk_wddm2_pending_waiters);
   mtx_unlock(&vk_wddm2_pending_mtx);

   if (lost)
      return vk_device_set_lost(device,
         "Device lost during a pending wait (stopped adapter, BD-179)");
   if (result == VK_ERROR_DEVICE_LOST)
      return vk_device_set_lost(device, "Hosted fence lost while polling");
   if (result == VK_ERROR_UNKNOWN)
      return vk_errorf(device, VK_ERROR_UNKNOWN, "cnd_timedwait failed");
   return result;
}

VkResult
vk_wddm2_monitored_fence_gpu_wait_many(struct vk_queue *queue,
                                       uint32_t context_handle,
                                       uint32_t wait_count,
                                       const struct vk_sync_wait *waits)
{
   if (wait_count == 0)
      return VK_SUCCESS;

   STACK_ARRAY(D3DKMT_HANDLE, handles, wait_count);
   STACK_ARRAY(uint64_t, wait_values, wait_count);

   for (uint32_t i = 0; i < wait_count; i++) {
      handles[i] = to_wddm2_monitored_fence(waits[i].sync)->handle;
      wait_values[i] = waits[i].wait_value;
   }

   const D3DKMT_WAITFORSYNCHRONIZATIONOBJECTFROMGPU gpu_wait = {
      .hContext = context_handle,
      .ObjectCount = wait_count,
      .ObjectHandleArray = handles,
      .MonitoredFenceValueArray = wait_values,
   };
   NTSTATUS status = BC250_WDDM_CALL(&queue->base.device->bc250_host, WaitForSynchronizationObjectFromGpu, &gpu_wait);

   STACK_ARRAY_FINISH(handles);
   STACK_ARRAY_FINISH(wait_values);

   if (unlikely(!NT_SUCCESS(status))) {
      return vk_queue_set_lost(queue,
         "D3DKMTWaitForSynchronizationObjectFromGpu failed");
   }

   return VK_SUCCESS;
}

VkResult
vk_wddm2_monitored_fence_gpu_signal_many(struct vk_queue *queue,
                                         uint32_t context_handle,
                                         uint32_t signal_count,
                                         const struct vk_sync_signal *signals)
{
   if (signal_count == 0)
      return VK_SUCCESS;

   STACK_ARRAY(D3DKMT_HANDLE, handles, signal_count);
   STACK_ARRAY(uint64_t, signal_values, signal_count);

   for (uint32_t i = 0; i < signal_count; i++) {
      struct vk_wddm2_monitored_fence *fence =
         to_wddm2_monitored_fence(signals[i].sync);

      if (!bc250_host_fence_valid_fast(&queue->base.device->bc250_host,p_atomic_read(fence->value_map),"sync GPU signal",
                                  fence->handle)) {
         STACK_ARRAY_FINISH(handles);
         STACK_ARRAY_FINISH(signal_values);
         return vk_queue_set_lost(queue,"Hosted fence lost before GPU signal");
      }
      assert(signals[i].signal_value > p_atomic_read(fence->value_map));

      handles[i] = fence->handle;
      signal_values[i] = signals[i].signal_value;
   }

   const D3DKMT_SIGNALSYNCHRONIZATIONOBJECTFROMGPU gpu_signal = {
      .hContext = context_handle,
      .ObjectCount = signal_count,
      .ObjectHandleArray = handles,
      .MonitoredFenceValueArray = signal_values,
   };
   NTSTATUS status = BC250_WDDM_CALL(&queue->base.device->bc250_host, SignalSynchronizationObjectFromGpu, &gpu_signal);

   STACK_ARRAY_FINISH(handles);
   STACK_ARRAY_FINISH(signal_values);

   if (unlikely(!NT_SUCCESS(status))) {
      return vk_queue_set_lost(queue,
         "D3DKMTSignalSynchronizationObjectFromGpu failed");
   }

   for (uint32_t i = 0; i < signal_count; i++) {
      vk_wddm2_monitored_fence_note_submitted(to_wddm2_monitored_fence(signals[i].sync),
                                              signals[i].signal_value);
   }

   return VK_SUCCESS;
}
