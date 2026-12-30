/* SPDX-License-Identifier: MIT */

/* Helper DLL for radv_wddm2_dll_detach_test.
 * Compiled twice: once without /ENTRY:mesa_win32_dll_entry (unpatched control)
 * and once with mesa_win32_dll_entry (fixed). Including os_misc.c directly gives
 * deterministic access to the real static options_tbl_mtx and options_tbl_fini
 * without modifying src/util/.
 */
#include "util/os_misc.c"
#include "util/u_queue.h"

#include <windows.h>

static struct util_queue g_test_queue;
static volatile int *g_freelibrary_sentinel;
static volatile LONG *g_detach_shared_flag;
static volatile LONG *g_freelib_dllmain_flag;

BOOL WINAPI DllMain(HINSTANCE inst, DWORD reason, LPVOID reserved);
__declspec(dllexport) void helper_hold_options_tbl_mtx_forever(HANDLE ready_evt);
__declspec(dllexport) void helper_hold_u_queue_finish_lock_forever(HANDLE ready_evt);
__declspec(dllexport) int helper_exercise_freelibrary_cleanup(volatile int *sentinel_ptr);
__declspec(dllexport) int helper_sanity_check(void);
__declspec(dllexport) int helper_register_detach_shared_flag(const char *mapping_name);
__declspec(dllexport) void helper_set_freelib_dllmain_flag(volatile LONG *flag_ptr);

/* Lock-free, CRT-free DllMain mirroring libgallium_wgl's stw_on_process_detach(true)
 * contract on DLL_PROCESS_DETACH with reserved != NULL. */
BOOL WINAPI
DllMain(HINSTANCE inst, DWORD reason, LPVOID reserved)
{
   (void)inst;
   if (reason == DLL_PROCESS_DETACH) {
      if (reserved != NULL) {
         volatile LONG *p = (volatile LONG *)InterlockedCompareExchangePointer(
            (PVOID volatile *)&g_detach_shared_flag, NULL, NULL);
         if (p)
            InterlockedExchange(p, 1);
      } else {
         volatile LONG *p = (volatile LONG *)InterlockedCompareExchangePointer(
            (PVOID volatile *)&g_freelib_dllmain_flag, NULL, NULL);
         if (p)
            InterlockedExchange(p, 1);
      }
   }
   return TRUE;
}

static void
sentinel_atexit(void)
{
   if (g_freelibrary_sentinel)
      *g_freelibrary_sentinel = 1;
}

static void
noop_job_execute(void *job, void *gdata, int thread_index)
{
   (void)job;
   (void)gdata;
   (void)thread_index;
}

__declspec(dllexport) int
helper_register_detach_shared_flag(const char *mapping_name)
{
   if (!mapping_name || !mapping_name[0])
      return 0;
   HANDLE h = OpenFileMappingA(FILE_MAP_ALL_ACCESS, FALSE, mapping_name);
   if (!h)
      return 0;
   volatile LONG *view = (volatile LONG *)MapViewOfFile(h, FILE_MAP_ALL_ACCESS, 0, 0, sizeof(LONG));
   CloseHandle(h);
   if (!view)
      return 0;
   InterlockedExchangePointer((PVOID volatile *)&g_detach_shared_flag, (PVOID)view);
   return 1;
}

__declspec(dllexport) void
helper_set_freelib_dllmain_flag(volatile LONG *flag_ptr)
{
   InterlockedExchangePointer((PVOID volatile *)&g_freelib_dllmain_flag, (PVOID)flag_ptr);
}

__declspec(dllexport) void
helper_hold_options_tbl_mtx_forever(HANDLE ready_evt)
{
   /* Populate options_tbl so real options_tbl_fini is registered with atexit(). */
   (void)os_get_option_cached("MESA_DLL_DETACH_TEST_OPT");
   /* Hold the real options_tbl_mtx indefinitely while main calls ExitProcess(0). */
   simple_mtx_lock(&options_tbl_mtx);
   SetEvent(ready_evt);
   Sleep(INFINITE);
}

__declspec(dllexport) void
helper_hold_u_queue_finish_lock_forever(HANDLE ready_evt)
{
   /* Initialize a real util_queue so u_queue.c registers its real atexit_handler(). */
   if (!util_queue_init(&g_test_queue, "detach_test", 8, 1, 0, NULL))
      return;
   /* Hold the real finish_lock indefinitely while main calls ExitProcess(0). */
   simple_mtx_lock(&g_test_queue.finish_lock);
   SetEvent(ready_evt);
   Sleep(INFINITE);
}

__declspec(dllexport) int
helper_exercise_freelibrary_cleanup(volatile int *sentinel_ptr)
{
   g_freelibrary_sentinel = sentinel_ptr;
   if (atexit(sentinel_atexit) != 0)
      return 0;

   (void)os_get_option_cached("MESA_DLL_DETACH_FREELIB_OPT");

   struct util_queue q;
   if (!util_queue_init(&q, "freelib_q", 4, 1, 0, NULL))
      return 0;

   struct util_queue_fence fence;
   int dummy_job = 1;
   util_queue_fence_init(&fence);
   util_queue_add_job(&q, &dummy_job, &fence, noop_job_execute, NULL, 0);
   util_queue_fence_wait(&fence);
   util_queue_fence_destroy(&fence);
   util_queue_finish(&q);
   util_queue_destroy(&q);
   return 1;
}

__declspec(dllexport) int
helper_sanity_check(void)
{
   return os_get_option_cached("MESA_DLL_DETACH_NONEXISTENT_SANITY_KEY") == NULL ? 1 : 2;
}
