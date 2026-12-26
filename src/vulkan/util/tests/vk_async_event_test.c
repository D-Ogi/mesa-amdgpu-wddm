/* SPDX-License-Identifier: MIT
 *
 * Host unit test for the Windows FLS thread-local event cache in
 * vk_async_event.c: verifies handle reuse without ResetEvent, nested fallback
 * to one-shot handles, timeout/unconsumed handle discard, and zero handle
 * leaks across thread exits.
 */

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>

#include "util/os_time.h"
#include "vk_async_event.h"

static volatile LONG checks, failures;

#define CHECK(c)                                                                       \
   do {                                                                                \
      InterlockedIncrement(&checks);                                                   \
      if (!(c)) {                                                                      \
         InterlockedIncrement(&failures);                                              \
         printf("FAIL line %u: %s\n", __LINE__, #c);                                   \
      }                                                                                \
   } while (0)

static DWORD WINAPI
worker_proc(LPVOID arg)
{
   (void)arg;
   HANDLE h1 = NULL, h2 = NULL;
   CHECK(vk_async_event_create(&h1) == VK_SUCCESS && h1 != NULL);
   CHECK(WaitForSingleObject(h1, 0) == WAIT_TIMEOUT);
   CHECK(SetEvent(h1) != 0);
   CHECK(vk_async_event_wait(h1, OS_TIMEOUT_INFINITE) == VK_SUCCESS);
   vk_async_event_close(h1);

   /* Second wait on same thread must reuse the exact cached auto-reset handle
    * and observe it already non-signaled (consumed by WaitForSingleObject).
    */
   CHECK(vk_async_event_create(&h2) == VK_SUCCESS && h2 == h1);
   CHECK(WaitForSingleObject(h2, 0) == WAIT_TIMEOUT);
   CHECK(SetEvent(h2) != 0);
   CHECK(vk_async_event_wait(h2, OS_TIMEOUT_INFINITE) == VK_SUCCESS);
   vk_async_event_close(h2);
   return 0;
}

int
main(void)
{
   HANDLE e1 = NULL, e2 = NULL, e3 = NULL, e4 = NULL;

   /* 1. Healthy create -> signal -> wait -> close reuses cached handle. */
   CHECK(vk_async_event_create(&e1) == VK_SUCCESS && e1 != NULL);
   CHECK(SetEvent(e1) != 0);
   CHECK(vk_async_event_wait(e1, OS_TIMEOUT_INFINITE) == VK_SUCCESS);
   vk_async_event_close(e1);

   CHECK(vk_async_event_create(&e2) == VK_SUCCESS && e2 == e1);
   CHECK(WaitForSingleObject(e2, 0) == WAIT_TIMEOUT);

   /* 2. Nested create on same thread falls back to distinct one-shot handle. */
   CHECK(vk_async_event_create(&e3) == VK_SUCCESS && e3 != NULL && e3 != e2);
   CHECK(SetEvent(e3) != 0);
   CHECK(vk_async_event_wait(e3, OS_TIMEOUT_INFINITE) == VK_SUCCESS);
   vk_async_event_close(e3);

   /* 3. Timeout/unconsumed close discards handle so stale kernel signals
    * cannot wake a subsequent wait on the same thread.
    */
   CHECK(vk_async_event_wait(e2, (uint64_t)os_time_get_nano() + 2000000ull) == VK_TIMEOUT);
   vk_async_event_close(e2);

   CHECK(vk_async_event_create(&e4) == VK_SUCCESS && e4 != NULL);
   CHECK(WaitForSingleObject(e4, 0) == WAIT_TIMEOUT);
   CHECK(SetEvent(e4) != 0);
   CHECK(vk_async_event_wait(e4, OS_TIMEOUT_INFINITE) == VK_SUCCESS);
   vk_async_event_close(e4);

   /* 3b. A second wait on the same event that times out after an earlier
    * WAIT_OBJECT_0 must clear tls->signaled and discard the handle on close
    * (handle count drops by 1 instead of staying cached).
    */
   HANDLE e5 = NULL, e6 = NULL;
   CHECK(vk_async_event_create(&e5) == VK_SUCCESS && e5 == e4);
   CHECK(SetEvent(e5) != 0);
   CHECK(vk_async_event_wait(e5, OS_TIMEOUT_INFINITE) == VK_SUCCESS);
   CHECK(vk_async_event_wait(e5, (uint64_t)os_time_get_nano() + 2000000ull) == VK_TIMEOUT);
   DWORD hc_before_discard = 0, hc_after_discard = 0;
   CHECK(GetProcessHandleCount(GetCurrentProcess(), &hc_before_discard) != 0);
   vk_async_event_close(e5);
   CHECK(GetProcessHandleCount(GetCurrentProcess(), &hc_after_discard) != 0);
   CHECK(hc_after_discard + 1 == hc_before_discard);

   CHECK(vk_async_event_create(&e6) == VK_SUCCESS && e6 != NULL);
   CHECK(WaitForSingleObject(e6, 0) == WAIT_TIMEOUT);
   CHECK(SetEvent(e6) != 0);
   CHECK(vk_async_event_wait(e6, OS_TIMEOUT_INFINITE) == VK_SUCCESS);
   vk_async_event_close(e6);

   /* 4. Thread-exit FLS destructor closes cached handles with zero leaks. */
   DWORD handles_before = 0, handles_after = 0;
   CHECK(GetProcessHandleCount(GetCurrentProcess(), &handles_before) != 0);
   for (int i = 0; i < 64; i++) {
      HANDLE th = CreateThread(NULL, 0, worker_proc, NULL, 0, NULL);
      CHECK(th != NULL);
      if (th) {
         CHECK(WaitForSingleObject(th, 10000) == WAIT_OBJECT_0);
         CloseHandle(th);
      }
   }
   CHECK(GetProcessHandleCount(GetCurrentProcess(), &handles_after) != 0);
   CHECK(handles_after <= handles_before + 2);

   printf("vk_async_event_test: %ld checks, %ld failures (handles before=%lu after=%lu)\n",
          (long)checks, (long)failures, (unsigned long)handles_before, (unsigned long)handles_after);
   return failures != 0 ? 1 : 0;
}
