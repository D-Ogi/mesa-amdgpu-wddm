/*
 * Copyright © 2026 Microsoft Corporation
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

#include "vk_async_event.h"

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>

#include "util/macros.h"
#include "util/os_time.h"

#ifndef _WIN32
#include <errno.h>
#include <poll.h>
#include <sys/eventfd.h>
#include <unistd.h>
#else
#include <stdbool.h>
#include <windows.h>

struct vk_async_event_tls {
   HANDLE event;
   bool in_use;
   bool signaled;
};

static INIT_ONCE vk_async_event_fls_once = INIT_ONCE_STATIC_INIT;
static volatile LONG vk_async_event_fls_index = (LONG)FLS_OUT_OF_INDEXES;

static inline DWORD
vk_async_event_load_fls_index(void)
{
#if defined(__clang__) || defined(__GNUC__)
   return (DWORD)__atomic_load_n(&vk_async_event_fls_index, __ATOMIC_ACQUIRE);
#else
   return (DWORD)ReadAcquire(&vk_async_event_fls_index);
#endif
}

static VOID WINAPI
vk_async_event_fls_dtor(PVOID data)
{
   struct vk_async_event_tls *tls = (struct vk_async_event_tls *)data;
   if (!tls)
      return;
   if (tls->event)
      CloseHandle(tls->event);
   free(tls);
}

/* Determine at runtime whether this object is linked into a DLL rather than
 * the process EXE (libvulkan_util is a static library linked into both).
 */
static bool
vk_async_event_in_dll(void)
{
   HMODULE self = NULL;
   if (!GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
                              GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                           (LPCSTR)&vk_async_event_fls_dtor, &self))
      return true;
   return self != GetModuleHandleA(NULL);
}

/* Free the FLS slot on DLL unload so Windows invokes the destructor for any
 * remaining threads and unregisters the callback before this module unmaps.
 * Only registered when running inside a DLL: in an EXE the module never unmaps
 * before process exit, and calling FlsFree during EXE atexit() could free TLS
 * while sibling threads are still running.
 */
static void
vk_async_event_fls_fini(void)
{
   const DWORD idx = (DWORD)InterlockedExchange(&vk_async_event_fls_index, (LONG)FLS_OUT_OF_INDEXES);
   if (idx != FLS_OUT_OF_INDEXES)
      FlsFree(idx);
}

static BOOL WINAPI
vk_async_event_fls_init(PINIT_ONCE once, PVOID param, PVOID *context)
{
   (void)once;
   (void)param;
   (void)context;
   const DWORD idx = FlsAlloc(vk_async_event_fls_dtor);
   if (idx == FLS_OUT_OF_INDEXES)
      return TRUE;
   if (vk_async_event_in_dll()) {
      /* Register cleanup before publishing the FLS index; if atexit() fails,
       * free the slot immediately so no dangling callback can outlive FreeLibrary.
       */
      if (atexit(vk_async_event_fls_fini) != 0) {
         FlsFree(idx);
         return TRUE;
      }
   }
   InterlockedExchange(&vk_async_event_fls_index, (LONG)idx);
   return TRUE;
}
#endif

VkResult
vk_async_event_create(HANDLE *event_out)
{
#ifdef _WIN32
   InitOnceExecuteOnce(&vk_async_event_fls_once, vk_async_event_fls_init, NULL, NULL);
   const DWORD fls = vk_async_event_load_fls_index();
   if (fls != FLS_OUT_OF_INDEXES) {
      struct vk_async_event_tls *tls = (struct vk_async_event_tls *)FlsGetValue(fls);
      if (!tls) {
         tls = (struct vk_async_event_tls *)calloc(1, sizeof(*tls));
         if (tls && !FlsSetValue(fls, tls)) {
            free(tls);
            tls = NULL;
         }
      }
      if (tls && !tls->in_use) {
         /* A cached auto-reset event is only retained after WaitForSingleObject
          * consumed WAIT_OBJECT_0 and atomically reset it, so it is already
          * non-signaled and needs no ResetEvent() syscall before reuse.
          */
         if (!tls->event)
            tls->event = CreateEventA(NULL, FALSE, FALSE, NULL);
         if (tls->event) {
            tls->in_use = true;
            tls->signaled = false;
            *event_out = tls->event;
            return VK_SUCCESS;
         }
      }
   }

   HANDLE event = CreateEventA(NULL, FALSE, FALSE, NULL);
   if (event == NULL)
      return VK_ERROR_OUT_OF_HOST_MEMORY;
#else
   int event = eventfd(0, EFD_CLOEXEC);
   if (event < 0)
      return VK_ERROR_OUT_OF_HOST_MEMORY;
#endif

   *event_out = (HANDLE)(intptr_t)event;

   return VK_SUCCESS;
}

VkResult
vk_async_event_wait(HANDLE event, uint64_t abs_timeout_ns)
{
#ifdef _WIN32
   /* Clear signaled state on entry so a subsequent wait on the same event that
    * times out or fails cannot inherit an earlier WAIT_OBJECT_0 and mistakenly
    * return an armed handle to the FLS cache on close.
    */
   const DWORD entry_fls = vk_async_event_load_fls_index();
   if (entry_fls != FLS_OUT_OF_INDEXES) {
      struct vk_async_event_tls *tls = (struct vk_async_event_tls *)FlsGetValue(entry_fls);
      if (tls && tls->event == event)
         tls->signaled = false;
   }
#endif

   /* We loop because poll() can return early due to an interrupt. */
   do {
#ifdef _WIN32
      DWORD timeout_ms = INFINITE;
#else
      int timeout_ms = -1;
#endif

      if (abs_timeout_ns != OS_TIMEOUT_INFINITE) {
         const uint64_t now_ns = os_time_get_nano();
         const uint64_t rel_timeout_ns =
            abs_timeout_ns > now_ns ? abs_timeout_ns - now_ns : 0;

         /* Round up without overflowing */
         const uint64_t rel_timeout_ms =
            rel_timeout_ns / 1000000 + (rel_timeout_ns % 1000000 != 0);
         timeout_ms = MIN2(rel_timeout_ms, INT32_MAX);
      }

#ifdef _WIN32
      const DWORD ret = WaitForSingleObject(event, timeout_ms);
      if (ret == WAIT_OBJECT_0) {
         const DWORD fls = vk_async_event_load_fls_index();
         if (fls != FLS_OUT_OF_INDEXES) {
            struct vk_async_event_tls *tls = (struct vk_async_event_tls *)FlsGetValue(fls);
            if (tls && tls->event == event)
               tls->signaled = true;
         }
         return VK_SUCCESS;
      } else if (ret != WAIT_TIMEOUT) {
         return VK_ERROR_UNKNOWN;
      }
#else
      struct pollfd event_poll = {
         .fd = (intptr_t)event,
         .events = POLLIN,
      };
      const int ret = poll(&event_poll, 1, timeout_ms);
      if (ret > 0) {
         assert(event_poll.revents & POLLIN);
         return VK_SUCCESS;
      } else if (ret < 0 && errno != EINTR && errno != EAGAIN) {
         return VK_ERROR_UNKNOWN;
      }
#endif
   } while (os_time_get_nano() < abs_timeout_ns);

   return VK_TIMEOUT;
}

void
vk_async_event_close(HANDLE event)
{
#ifdef _WIN32
   if (!event)
      return;
   const DWORD fls = vk_async_event_load_fls_index();
   if (fls != FLS_OUT_OF_INDEXES) {
      struct vk_async_event_tls *tls = (struct vk_async_event_tls *)FlsGetValue(fls);
      if (tls && tls->event == event) {
         tls->in_use = false;
         if (tls->signaled) {
            tls->signaled = false;
            return;
         }
         /* The wait did not consume WAIT_OBJECT_0 (timeout, failure, or early
          * slice completion). A kernel wait packet may still hold a reference
          * to this event and signal it asynchronously later, so discard it
          * instead of reusing it for a subsequent wait.
          */
         tls->event = NULL;
         CloseHandle(event);
         return;
      }
   }
   CloseHandle(event);
#else
   close((intptr_t)event);
#endif
}
