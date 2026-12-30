/*
 * Copyright (c) 2026 D-Ogi
 * SPDX-License-Identifier: MIT
 *
 * Minimal opengl32.dll teardown-order simulator for Windows WGL ICD detach tests.
 *
 * In real OpenGL applications on Windows, opengl32.dll is loaded before the WGL
 * ICD DLL, so during ExitProcess() -> LdrShutdownProcess() the WGL ICD detaches
 * first and opengl32.dll detaches afterwards, calling DrvReleaseContext and
 * DrvDeleteContext on any contexts left alive at exit.
 *
 * The test loads this DLL before libgallium_wgl.dll so Windows detaches
 * libgallium_wgl.dll first and then invokes this DLL's DllMain(DLL_PROCESS_DETACH,
 * reserved != NULL), which calls DrvReleaseContext and DrvDeleteContext on the
 * live context just like opengl32.dll.
 */
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <stdint.h>

typedef void *(__cdecl *PFN_stw_get_device)(void);
typedef BOOL (APIENTRY *PFN_DrvReleaseContext)(ULONG);
typedef BOOL (APIENTRY *PFN_DrvDeleteContext)(ULONG);

struct wgl_detach_sim_state {
   volatile LONG sim_detach_ran;
   volatile LONG stw_dev_was_null;
   volatile LONG release_ret;
   volatile LONG delete_ret;
};

static volatile LONG g_armed = 0;
static ULONG g_dhglrc = 0;
static PFN_stw_get_device g_stw_get_device = NULL;
static PFN_DrvReleaseContext g_drv_release = NULL;
static PFN_DrvDeleteContext g_drv_delete = NULL;
static struct wgl_detach_sim_state *g_state = NULL;

__declspec(dllexport) void
wgl_sim_arm(ULONG dhglrc,
            PFN_stw_get_device p_stw_get_device,
            PFN_DrvReleaseContext p_drv_release,
            PFN_DrvDeleteContext p_drv_delete,
            struct wgl_detach_sim_state *state);

__declspec(dllexport) void
wgl_sim_arm(ULONG dhglrc,
            PFN_stw_get_device p_stw_get_device,
            PFN_DrvReleaseContext p_drv_release,
            PFN_DrvDeleteContext p_drv_delete,
            struct wgl_detach_sim_state *state)
{
   g_dhglrc = dhglrc;
   g_stw_get_device = p_stw_get_device;
   g_drv_release = p_drv_release;
   g_drv_delete = p_drv_delete;
   g_state = state;
   InterlockedExchange(&g_armed, 1);
}

BOOL WINAPI
DllMain(HINSTANCE inst, DWORD reason, LPVOID reserved);

BOOL WINAPI
DllMain(HINSTANCE inst, DWORD reason, LPVOID reserved)
{
   (void)inst;
   if (reason == DLL_PROCESS_DETACH && reserved != NULL) {
      if (InterlockedCompareExchange(&g_armed, 0, 0) != 0 && g_state != NULL) {
         InterlockedExchange(&g_state->sim_detach_ran, 1);
         if (g_stw_get_device != NULL) {
            InterlockedExchange(&g_state->stw_dev_was_null,
                                g_stw_get_device() == NULL ? 1 : 0);
         }
         if (g_drv_release != NULL) {
            BOOL rel = g_drv_release(g_dhglrc);
            InterlockedExchange(&g_state->release_ret, rel ? 1 : 0);
         }
         if (g_drv_delete != NULL) {
            BOOL del = g_drv_delete(g_dhglrc);
            InterlockedExchange(&g_state->delete_ret, del ? 1 : 0);
         }
      }
   }
   return TRUE;
}
