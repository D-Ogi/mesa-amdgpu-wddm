/* SPDX-License-Identifier: MIT */

#include <windows.h>

extern BOOL WINAPI DllMain(HINSTANCE inst, DWORD reason, LPVOID reserved);
extern BOOL WINAPI _DllMainCRTStartup(HINSTANCE inst, DWORD reason, LPVOID reserved);
BOOL WINAPI mesa_win32_dll_entry(HINSTANCE inst, DWORD reason, LPVOID reserved);

/* On process exit (DLL_PROCESS_DETACH with reserved != NULL), the Windows
 * loader has already terminated all other threads while holding the loader
 * lock. Running _DllMainCRTStartup here invokes CRT atexit() handlers (such
 * as Mesa's options_tbl_fini and util_queue atexit_handler) and static C++
 * destructors that acquire locks potentially held by terminated threads,
 * deadlocking process exit.
 *
 * DllMain itself must still run on process exit so DLLs such as libgallium_wgl
 * can execute lock-free detach state invalidation (stw_on_process_detach(true)
 * sets stw_dev = NULL before opengl32.dll detaches and calls DrvReleaseContext
 * or DrvDeleteContext under the loader lock). DLLs without a custom DllMain
 * resolve to the static CRT's trivial return-TRUE stub.
 *
 * Contract: any DLL linking libmesa_win32_dll_entry must keep its
 * DllMain(DLL_PROCESS_DETACH, reserved != NULL) path strictly lock-free and
 * CRT-free. Explicit FreeLibrary (reserved == NULL) runs full
 * _DllMainCRTStartup teardown as normal.
 */
__declspec(safebuffers) BOOL WINAPI
mesa_win32_dll_entry(HINSTANCE inst, DWORD reason, LPVOID reserved)
{
   if (reason == DLL_PROCESS_DETACH && reserved != NULL) {
      DllMain(inst, reason, reserved);
      return TRUE;
   }

   return _DllMainCRTStartup(inst, reason, reserved);
}
