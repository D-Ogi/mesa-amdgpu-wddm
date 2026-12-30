/* SPDX-License-Identifier: MIT */

#include <windows.h>

extern BOOL WINAPI _DllMainCRTStartup(HINSTANCE inst, DWORD reason, LPVOID reserved);
BOOL WINAPI mesa_win32_dll_entry(HINSTANCE inst, DWORD reason, LPVOID reserved);

/* On process exit (DLL_PROCESS_DETACH with reserved != NULL), the Windows
 * loader has already terminated all other threads while holding the loader
 * lock. Running _DllMainCRTStartup here invokes CRT atexit() handlers (such
 * as Mesa's options_tbl_fini and util_queue atexit_handler) that acquire
 * locks potentially held by terminated threads, deadlocking process exit.
 * The OS reclaims all process resources immediately on exit, so skip CRT
 * teardown when reserved != NULL while preserving normal _DllMainCRTStartup
 * cleanup on explicit FreeLibrary (reserved == NULL).
 */
__declspec(safebuffers) BOOL WINAPI
mesa_win32_dll_entry(HINSTANCE inst, DWORD reason, LPVOID reserved)
{
   if (reason == DLL_PROCESS_DETACH && reserved != NULL)
      return TRUE;

   return _DllMainCRTStartup(inst, reason, reserved);
}
