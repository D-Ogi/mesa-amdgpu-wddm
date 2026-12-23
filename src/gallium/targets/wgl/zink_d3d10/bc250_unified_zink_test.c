/*
 * Copyright (c) 2026 D-Ogi
 * SPDX-License-Identifier: MIT
 *
 * Host verification test for the unified Zink WGL + D3D10 DLL (bc250d3d_zink.dll / bc250d3d_zink32.dll).
 * Verifies:
 *  1. All 104 expected exports (51 WGL/OpenGL ICD + 53 D3D10/DWM UMD) are present.
 *  2. Loading the DLL does NOT initialize WGL (stw_get_device() == NULL).
 *  3. DrvValidateVersion, teardown/unbind calls (DrvDeleteContext, DrvReleaseContext,
 *     DrvCopyContext, DrvShareLists, DrvSwapBuffers, DrvSetContext(hdc, 0, NULL) with a real HDC),
 *     and OpenAdapter10_2 probe leave WGL uninitialized (stw_get_device() == NULL).
 *  4. FreeLibrary while uninitialized succeeds cleanly.
 *  5. Reloading and invoking a state-dependent WGL entry point (DrvSetCallbackProcs) lazily
 *     initializes WGL once (stw_get_device() != NULL) and DrvGetProcAddress resolves WGL procs.
 *  6. FreeLibrary after lazy initialization cleans up without error.
 */
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

typedef void *(__cdecl *PFN_stw_get_device)(void);
typedef BOOL(APIENTRY *PFN_DrvValidateVersion)(ULONG);
typedef BOOL(APIENTRY *PFN_DrvDeleteContext)(ULONG_PTR);
typedef BOOL(APIENTRY *PFN_DrvReleaseContext)(ULONG_PTR);
typedef BOOL(APIENTRY *PFN_DrvCopyContext)(ULONG_PTR, ULONG_PTR, UINT);
typedef BOOL(APIENTRY *PFN_DrvShareLists)(ULONG_PTR, ULONG_PTR);
typedef BOOL(APIENTRY *PFN_DrvSwapBuffers)(HDC);
typedef void *(APIENTRY *PFN_DrvSetContext)(HDC, ULONG_PTR, void *);
typedef void(APIENTRY *PFN_DrvSetCallbackProcs)(INT, PROC *);
typedef PROC(APIENTRY *PFN_DrvGetProcAddress)(LPCSTR);
typedef HRESULT(APIENTRY *PFN_OpenAdapter10_2)(void *);

static const char *const kRequiredExports[] = {
   /* 51 WGL / OpenGL ICD exports */
   "DrvCopyContext", "DrvCreateContext", "DrvCreateLayerContext", "DrvDeleteContext",
   "DrvDescribeLayerPlane", "DrvDescribePixelFormat", "DrvGetLayerPaletteEntries",
   "DrvGetProcAddress", "DrvPresentBuffers", "DrvRealizeLayerPalette", "DrvReleaseContext",
   "DrvSetCallbackProcs", "DrvSetContext", "DrvSetLayerPaletteEntries", "DrvSetPixelFormat",
   "DrvShareLists", "DrvSwapBuffers", "DrvSwapLayerBuffers", "DrvValidateVersion",
   "st_context_flush", "st_context_teximage", "st_screen_destroy",
   "stw_get_device", "stw_init_screen", "stw_get_current_context", "stw_get_current_dc",
   "stw_pixelformat_choose", "stw_pixelformat_get", "stw_pixelformat_get_info",
   "stw_override_opengl32_entry_points", "stw_create_context_attribs", "stw_destroy_context",
   "stw_unbind_context", "stw_current_context", "stw_make_current",
   "stw_framebuffer_create", "stw_framebuffer_release_locked", "stw_framebuffer_unlock",
   "stw_framebuffer_swap_locked", "stw_get_framebuffer_resource", "stw_pbuffer_create",
   "stw_create_image_from_texture", "stw_create_image_from_renderbuffer",
   "stw_destroy_image", "stw_translate_image", "stw_get_config_xml",
   "stw_interop_query_device_info", "stw_interop_export_object", "stw_interop_flush_objects",
   "_mesa_glapi_get_proc_address", "_mesa_glapi_get_dispatch",
   /* 53 Hosted Zink D3D10 WDDM UMD exports */
   "OpenAdapter10", "OpenAdapter10_2", "Bc250PresentMultiplaneOverlay", "Bc250ClearView",
   "D3DKMTAcquireKeyedMutex", "D3DKMTCloseAdapter", "D3DKMTConfigureSharedResource",
   "D3DKMTCreateAllocation2", "D3DKMTCreateAllocation", "D3DKMTCreateContext",
   "D3DKMTCreateDevice", "D3DKMTCreateKeyedMutex", "D3DKMTCreateSynchronizationObject2",
   "D3DKMTCreateSynchronizationObject", "D3DKMTDestroyAllocation", "D3DKMTDestroyContext",
   "D3DKMTDestroyDevice", "D3DKMTDestroyKeyedMutex", "D3DKMTDestroySynchronizationObject",
   "D3DKMTEscape", "D3DKMTGetContextSchedulingPriority", "D3DKMTGetDeviceState",
   "D3DKMTGetDisplayModeList", "D3DKMTGetMultisampleMethodList", "D3DKMTGetRuntimeData",
   "D3DKMTGetSharedPrimaryHandle", "D3DKMTLock", "D3DKMTOpenAdapterFromDeviceName",
   "D3DKMTOpenAdapterFromGdiDisplayName", "D3DKMTOpenKeyedMutex", "D3DKMTOpenResource2",
   "D3DKMTOpenResource", "D3DKMTOpenSynchronizationObject", "D3DKMTPresent",
   "D3DKMTQueryAdapterInfo", "D3DKMTQueryAllocationResidency", "D3DKMTQueryResourceInfo",
   "D3DKMTReleaseKeyedMutex", "D3DKMTRender", "D3DKMTSetAllocationPriority",
   "D3DKMTSetContextSchedulingPriority", "D3DKMTSetDisplayMode",
   "D3DKMTSetDisplayPrivateDriverFormat", "D3DKMTSetGammaRamp",
   "D3DKMTSetVidPnSourceOwner", "D3DKMTSharedPrimaryLockNotification",
   "D3DKMTSharedPrimaryUnLockNotification", "D3DKMTSignalSynchronizationObject2",
   "D3DKMTSignalSynchronizationObject", "D3DKMTUnlock",
   "D3DKMTWaitForSynchronizationObject2", "D3DKMTWaitForSynchronizationObject",
   "D3DKMTWaitForVerticalBlankEvent",
};

static int g_failures = 0;

#define CHECK(cond, msg)                                                           \
   do {                                                                            \
      if (!(cond)) {                                                               \
         fprintf(stderr, "FAIL (line %d): %s\n", __LINE__, (msg));                 \
         g_failures++;                                                             \
      }                                                                            \
   } while (0)

int
main(int argc, char **argv)
{
   if (argc < 2) {
      fprintf(stderr, "usage: %s <path-to-bc250d3d_zink.dll>\n", argv[0]);
      return 2;
   }

   const char *dll_path = argv[1];
   HMODULE mod = LoadLibraryA(dll_path);
   if (!mod) {
      fprintf(stderr, "FAIL: LoadLibraryA(%s) failed: err=%lu\n", dll_path, GetLastError());
      return 1;
   }

   /* 1. Verify all 104 exports resolve. */
   const size_t n_exports = sizeof(kRequiredExports) / sizeof(kRequiredExports[0]);
   CHECK(n_exports == 104, "expected 104 exports (51 WGL + 53 D3D10)");
   size_t resolved = 0;
   for (size_t i = 0; i < n_exports; ++i) {
      if (GetProcAddress(mod, kRequiredExports[i]) != NULL) {
         resolved++;
      } else {
         fprintf(stderr, "FAIL: missing export %s\n", kRequiredExports[i]);
         g_failures++;
      }
   }

   PFN_stw_get_device p_stw_get_device = (PFN_stw_get_device)GetProcAddress(mod, "stw_get_device");
   PFN_DrvValidateVersion p_DrvValidateVersion = (PFN_DrvValidateVersion)GetProcAddress(mod, "DrvValidateVersion");
   PFN_DrvDeleteContext p_DrvDeleteContext = (PFN_DrvDeleteContext)GetProcAddress(mod, "DrvDeleteContext");
   PFN_DrvReleaseContext p_DrvReleaseContext = (PFN_DrvReleaseContext)GetProcAddress(mod, "DrvReleaseContext");
   PFN_DrvCopyContext p_DrvCopyContext = (PFN_DrvCopyContext)GetProcAddress(mod, "DrvCopyContext");
   PFN_DrvShareLists p_DrvShareLists = (PFN_DrvShareLists)GetProcAddress(mod, "DrvShareLists");
   PFN_DrvSwapBuffers p_DrvSwapBuffers = (PFN_DrvSwapBuffers)GetProcAddress(mod, "DrvSwapBuffers");
   PFN_DrvSetContext p_DrvSetContext = (PFN_DrvSetContext)GetProcAddress(mod, "DrvSetContext");
   PFN_DrvSetCallbackProcs p_DrvSetCallbackProcs = (PFN_DrvSetCallbackProcs)GetProcAddress(mod, "DrvSetCallbackProcs");
   PFN_DrvGetProcAddress p_DrvGetProcAddress = (PFN_DrvGetProcAddress)GetProcAddress(mod, "DrvGetProcAddress");
   PFN_OpenAdapter10_2 p_OpenAdapter10_2 = (PFN_OpenAdapter10_2)GetProcAddress(mod, "OpenAdapter10_2");

   CHECK(p_stw_get_device && p_DrvValidateVersion && p_DrvDeleteContext && p_DrvReleaseContext &&
            p_DrvCopyContext && p_DrvShareLists && p_DrvSwapBuffers && p_DrvSetContext &&
            p_DrvSetCallbackProcs && p_DrvGetProcAddress && p_OpenAdapter10_2,
         "core test entry points resolved");

   if (g_failures == 0) {
      /* 2. DLL_PROCESS_ATTACH must NOT initialize WGL. */
      CHECK(p_stw_get_device() == NULL, "WGL must remain uninitialized after LoadLibrary");

      /* 3. DrvValidateVersion must succeed without initializing WGL. */
      CHECK(p_DrvValidateVersion(1) == TRUE, "DrvValidateVersion(1) returns TRUE");
      CHECK(p_stw_get_device() == NULL, "DrvValidateVersion must not initialize WGL");

      /* 4. Teardown and unbind entry points must fail safely and never initialize WGL. */
      HDC screen_dc = GetDC(NULL);
      CHECK(p_DrvDeleteContext(1) == FALSE, "DrvDeleteContext fails when uninitialized");
      CHECK(p_DrvReleaseContext(1) == FALSE, "DrvReleaseContext fails when uninitialized");
      CHECK(p_DrvCopyContext(1, 2, 0) == FALSE, "DrvCopyContext fails when uninitialized");
      CHECK(p_DrvShareLists(1, 2) == FALSE, "DrvShareLists fails when uninitialized");
      CHECK(p_DrvSwapBuffers(screen_dc) == FALSE, "DrvSwapBuffers fails when uninitialized");
      CHECK(p_DrvSetContext(screen_dc, 0, NULL) == NULL, "DrvSetContext(hdc, 0) fails cleanly when uninitialized");
      if (screen_dc)
         ReleaseDC(NULL, screen_dc);
      CHECK(p_stw_get_device() == NULL, "teardown/unbind calls must not initialize WGL");

      /* 5. Pure D3D10 entry point probe must not touch WGL. */
      unsigned char fake_open_adapter[256] = {0};
      HRESULT hr = p_OpenAdapter10_2(fake_open_adapter);
      CHECK(FAILED(hr), "OpenAdapter10_2 rejects zeroed D3D10DDIARG_OPENADAPTER");
      CHECK(p_stw_get_device() == NULL, "OpenAdapter10_2 must not initialize WGL");
   }

   /* 6. Unload while never initialized. */
   CHECK(FreeLibrary(mod) == TRUE, "FreeLibrary while WGL uninitialized");

   /* 7. Reload and verify lazy WGL initialization on first state-dependent WGL entry point. */
   mod = LoadLibraryA(dll_path);
   CHECK(mod != NULL, "second LoadLibraryA succeeds");
   if (mod) {
      p_stw_get_device = (PFN_stw_get_device)GetProcAddress(mod, "stw_get_device");
      p_DrvSetCallbackProcs = (PFN_DrvSetCallbackProcs)GetProcAddress(mod, "DrvSetCallbackProcs");
      p_DrvGetProcAddress = (PFN_DrvGetProcAddress)GetProcAddress(mod, "DrvGetProcAddress");
      CHECK(p_stw_get_device() == NULL, "reloaded DLL starts with WGL uninitialized");
      p_DrvSetCallbackProcs(0, NULL);
      void *dev1 = p_stw_get_device();
      CHECK(dev1 != NULL, "DrvSetCallbackProcs lazily initializes WGL");
      p_DrvSetCallbackProcs(0, NULL);
      CHECK(p_stw_get_device() == dev1, "subsequent DrvSetCallbackProcs reuses same stw_device");
      CHECK(p_DrvGetProcAddress("wglGetExtensionsStringARB") != NULL,
            "DrvGetProcAddress resolves wglGetExtensionsStringARB after lazy init");
      CHECK(FreeLibrary(mod) == TRUE, "FreeLibrary after lazy WGL init succeeds");
   }

   printf("unified_zink_test: arch=%zu-bit exports=%zu/%zu failures=%d\n",
          sizeof(void *) * 8u, resolved, n_exports, g_failures);
   return g_failures ? 1 : 0;
}
