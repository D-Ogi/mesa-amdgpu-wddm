/*
 * Copyright (c) 2026 D-Ogi
 * SPDX-License-Identifier: MIT
 *
 * Headless Windows process-exit detach test for libgallium_wgl.
 *
 * Verifies that when a process with an initialized stw_dev and a live OpenGL
 * context calls ExitProcess(0):
 *  1. libgallium_wgl's custom PE entry point still invokes wgl.c:DllMain on
 *     DLL_PROCESS_DETACH (reserved != NULL), running stw_on_process_detach(true)
 *     to clear stw_dev lock-free before opengl32.dll detaches.
 *  2. When opengl32.dll (simulated by wgl_opengl32_sim.dll loaded prior to
 *     libgallium_wgl.dll) detaches afterwards and calls DrvReleaseContext and
 *     DrvDeleteContext on the live context -- even when another thread was
 *     terminated in place while holding ctx->Shared->Mutex (simple_mtx_t) --
 *     both return FALSE immediately instead of deadlocking under the loader
 *     lock inside _mesa_free_context_data().
 *  3. Explicit FreeLibrary (reserved == NULL) after creating and destroying a
 *     live OpenGL context still performs full WGL and CRT teardown cleanly.
 */
#include "state_tracker/st_context.h"
#include "util/simple_mtx.h"

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <GL/gl.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "stw_device.h"
#include "stw_context.h"

#define CHILD_TIMEOUT_MS 3000u

typedef struct stw_device *(__cdecl *PFN_stw_get_device)(void);
typedef struct stw_context *(__cdecl *PFN_stw_current_context)(void);
typedef BOOL (APIENTRY *PFN_DrvValidateVersion)(ULONG);
typedef LONG (APIENTRY *PFN_DrvDescribePixelFormat)(HDC, INT, ULONG, PIXELFORMATDESCRIPTOR *);
typedef BOOL (APIENTRY *PFN_DrvSetPixelFormat)(HDC, LONG);
typedef DHGLRC (APIENTRY *PFN_DrvCreateContext)(HDC);
typedef PGLCLTPROCTABLE (APIENTRY *PFN_DrvSetContext)(HDC, DHGLRC, PFN_SETPROCTABLE);
typedef BOOL (APIENTRY *PFN_DrvReleaseContext)(DHGLRC);
typedef BOOL (APIENTRY *PFN_DrvDeleteContext)(DHGLRC);

struct wgl_detach_sim_state {
   volatile LONG sim_detach_ran;
   volatile LONG stw_dev_was_null;
   volatile LONG release_ret;
   volatile LONG delete_ret;
};

typedef void (*PFN_wgl_sim_arm)(DHGLRC dhglrc,
                                PFN_stw_get_device p_stw_get_device,
                                PFN_DrvReleaseContext p_drv_release,
                                PFN_DrvDeleteContext p_drv_delete,
                                struct wgl_detach_sim_state *state);

struct shared_mtx_worker_arg {
   simple_mtx_t *mtx;
   HANDLE locked_event;
};

static DWORD WINAPI
shared_mtx_worker(LPVOID param)
{
   struct shared_mtx_worker_arg *arg = (struct shared_mtx_worker_arg *)param;
   simple_mtx_lock(arg->mtx);
   SetEvent(arg->locked_event);
   Sleep(INFINITE);
   return 0;
}

static HWND
create_hidden_window(void)
{
   static const char kClassName[] = "MesaWglDetachTestHiddenWnd";
   WNDCLASSA wc;
   memset(&wc, 0, sizeof(wc));
   wc.style = CS_OWNDC;
   wc.lpfnWndProc = DefWindowProcA;
   wc.hInstance = GetModuleHandleA(NULL);
   wc.lpszClassName = kClassName;
   RegisterClassA(&wc);

   /* Deliberately omit WS_VISIBLE and never call ShowWindow: headless test. */
   return CreateWindowExA(0, kClassName, "", WS_OVERLAPPED,
                          0, 0, 64, 64, NULL, NULL, wc.hInstance, NULL);
}

struct wgl_procs {
   PFN_stw_get_device stw_get_device;
   PFN_stw_current_context stw_current_context;
   PFN_DrvValidateVersion DrvValidateVersion;
   PFN_DrvDescribePixelFormat DrvDescribePixelFormat;
   PFN_DrvSetPixelFormat DrvSetPixelFormat;
   PFN_DrvCreateContext DrvCreateContext;
   PFN_DrvSetContext DrvSetContext;
   PFN_DrvReleaseContext DrvReleaseContext;
   PFN_DrvDeleteContext DrvDeleteContext;
};

static bool
load_wgl_procs(HMODULE wgl, struct wgl_procs *p)
{
   p->stw_get_device = (PFN_stw_get_device)GetProcAddress(wgl, "stw_get_device");
   p->stw_current_context =
      (PFN_stw_current_context)GetProcAddress(wgl, "stw_current_context");
   p->DrvValidateVersion = (PFN_DrvValidateVersion)GetProcAddress(wgl, "DrvValidateVersion");
   p->DrvDescribePixelFormat =
      (PFN_DrvDescribePixelFormat)GetProcAddress(wgl, "DrvDescribePixelFormat");
   p->DrvSetPixelFormat = (PFN_DrvSetPixelFormat)GetProcAddress(wgl, "DrvSetPixelFormat");
   p->DrvCreateContext = (PFN_DrvCreateContext)GetProcAddress(wgl, "DrvCreateContext");
   p->DrvSetContext = (PFN_DrvSetContext)GetProcAddress(wgl, "DrvSetContext");
   p->DrvReleaseContext = (PFN_DrvReleaseContext)GetProcAddress(wgl, "DrvReleaseContext");
   p->DrvDeleteContext = (PFN_DrvDeleteContext)GetProcAddress(wgl, "DrvDeleteContext");
   return p->stw_get_device && p->stw_current_context && p->DrvValidateVersion &&
          p->DrvDescribePixelFormat && p->DrvSetPixelFormat && p->DrvCreateContext &&
          p->DrvSetContext && p->DrvReleaseContext && p->DrvDeleteContext;
}

static int
setup_live_gl_context(const struct wgl_procs *p, HDC hdc, DHGLRC *out_rc)
{
   if (!p->DrvValidateVersion(1))
      return 12;

   PIXELFORMATDESCRIPTOR pfd;
   memset(&pfd, 0, sizeof(pfd));
   LONG count = p->DrvDescribePixelFormat(hdc, 1, sizeof(pfd), &pfd);
   if (count <= 0)
      return 13;

   if (!p->DrvSetPixelFormat(hdc, 1))
      return 14;

   DHGLRC rc = p->DrvCreateContext(hdc);
   if (!rc)
      return 15;

   PGLCLTPROCTABLE pt = p->DrvSetContext(hdc, rc, NULL);
   if (!pt || !pt->glDispatchTable.glClearColor || !pt->glDispatchTable.glClear ||
       !pt->glDispatchTable.glGetString)
      return 16;

   if (p->stw_get_device() == NULL)
      return 17;

   /* Issue real GL calls on the live context to confirm softpipe is active. */
   const GLubyte *renderer = pt->glDispatchTable.glGetString(GL_RENDERER);
   if (!renderer || strstr((const char *)renderer, "softpipe") == NULL)
      return 18;

   pt->glDispatchTable.glClearColor(0.25f, 0.5f, 0.75f, 1.0f);
   pt->glDispatchTable.glClear(GL_COLOR_BUFFER_BIT);
   if (pt->glDispatchTable.glFinish)
      pt->glDispatchTable.glFinish();

   *out_rc = rc;
   return 0;
}

static int
run_child(const char *mode, const char *wgl_path, const char *sim_path, const char *map_name)
{
   HANDLE map = OpenFileMappingA(FILE_MAP_ALL_ACCESS, FALSE, map_name);
   if (!map)
      return 10;
   struct wgl_detach_sim_state *state =
      (struct wgl_detach_sim_state *)MapViewOfFile(map, FILE_MAP_ALL_ACCESS, 0, 0,
                                                   sizeof(*state));
   if (!state)
      return 11;

   HWND hwnd = create_hidden_window();
   if (!hwnd)
      return 19;
   HDC hdc = GetDC(hwnd);
   if (!hdc)
      return 20;

   /* Load opengl32 simulator BEFORE libgallium_wgl so LdrShutdownProcess detaches
    * libgallium_wgl first and the simulator second, matching real opengl32.dll. */
   HMODULE sim = LoadLibraryA(sim_path);
   if (!sim)
      return 21;
   PFN_wgl_sim_arm sim_arm = (PFN_wgl_sim_arm)GetProcAddress(sim, "wgl_sim_arm");
   if (!sim_arm)
      return 22;

   HMODULE wgl = LoadLibraryA(wgl_path);
   if (!wgl)
      return 23;

   struct wgl_procs p;
   if (!load_wgl_procs(wgl, &p))
      return 24;

   DHGLRC rc = 0;
   int rc_err = setup_live_gl_context(&p, hdc, &rc);
   if (rc_err != 0)
      return rc_err;

   sim_arm(rc, p.stw_get_device, p.DrvReleaseContext, p.DrvDeleteContext, state);

   if (strcmp(mode, "orphaned_shared_mtx") == 0) {
      /* Simulate another thread killed in place by ExitProcess while holding
       * ctx->Shared->Mutex (simple_mtx_t / WaitOnAddress, e.g. mid-glGenTextures
       * or shared resource update). If libgallium_wgl skipped wgl.c:DllMain on
       * process exit, stw_dev stays non-NULL and DrvDeleteContext ->
       * _mesa_free_context_data() deadlocks on WaitOnAddress under loader lock. */
      struct stw_context *stw_ctx = p.stw_current_context();
      if (!stw_ctx || !stw_ctx->st || !stw_ctx->st->ctx || !stw_ctx->st->ctx->Shared)
         return 25;
      struct shared_mtx_worker_arg arg;
      arg.mtx = &stw_ctx->st->ctx->Shared->Mutex;
      arg.locked_event = CreateEventA(NULL, TRUE, FALSE, NULL);
      if (!arg.locked_event)
         return 25;
      HANDLE th = CreateThread(NULL, 0, shared_mtx_worker, &arg, 0, NULL);
      if (!th)
         return 26;
      if (WaitForSingleObject(arg.locked_event, 2000) != WAIT_OBJECT_0)
         return 27;
   } else if (strcmp(mode, "live_ctx_exit") != 0) {
      return 28;
   }

   /* Deliberately leave the OpenGL context alive and call ExitProcess(0). */
   ExitProcess(0);
}

static bool
spawn_child_case(const char *self_exe,
                 const char *mode,
                 const char *wgl_path,
                 const char *sim_path)
{
   char map_name[128];
   snprintf(map_name, sizeof(map_name), "Local\\mesa_wgl_detach_%lu_%s",
            (unsigned long)GetCurrentProcessId(), mode);

   HANDLE map = CreateFileMappingA(INVALID_HANDLE_VALUE, NULL, PAGE_READWRITE, 0,
                                   (DWORD)sizeof(struct wgl_detach_sim_state), map_name);
   if (!map) {
      fprintf(stderr, "FAIL [%s]: CreateFileMappingA failed (err=%lu)\n",
              mode, (unsigned long)GetLastError());
      return false;
   }
   struct wgl_detach_sim_state *state =
      (struct wgl_detach_sim_state *)MapViewOfFile(map, FILE_MAP_ALL_ACCESS, 0, 0,
                                                   sizeof(*state));
   if (!state) {
      fprintf(stderr, "FAIL [%s]: MapViewOfFile failed (err=%lu)\n",
              mode, (unsigned long)GetLastError());
      CloseHandle(map);
      return false;
   }
   memset((void *)state, 0, sizeof(*state));

   char cmd[2048];
   snprintf(cmd, sizeof(cmd), "\"%s\" --child %s \"%s\" \"%s\" %s",
            self_exe, mode, wgl_path, sim_path, map_name);

   STARTUPINFOA si;
   PROCESS_INFORMATION pi;
   memset(&si, 0, sizeof(si));
   memset(&pi, 0, sizeof(pi));
   si.cb = sizeof(si);

   ULONGLONG t0 = GetTickCount64();
   if (!CreateProcessA(NULL, cmd, NULL, NULL, FALSE, CREATE_NO_WINDOW,
                       NULL, NULL, &si, &pi)) {
      fprintf(stderr, "FAIL [%s]: CreateProcessA failed (err=%lu)\n",
              mode, (unsigned long)GetLastError());
      UnmapViewOfFile((void *)state);
      CloseHandle(map);
      return false;
   }

   DWORD wait = WaitForSingleObject(pi.hProcess, CHILD_TIMEOUT_MS);
   ULONGLONG elapsed = GetTickCount64() - t0;
   bool ok = false;

   if (wait == WAIT_TIMEOUT) {
      TerminateProcess(pi.hProcess, 99);
      WaitForSingleObject(pi.hProcess, 2000);
      fprintf(stderr,
              "FAIL [%s]: child HUNG (WAIT_TIMEOUT after %llu ms; sim_ran=%ld stw_null=%ld rel=%ld del=%ld)\n",
              mode, (unsigned long long)elapsed,
              (long)state->sim_detach_ran, (long)state->stw_dev_was_null,
              (long)state->release_ret, (long)state->delete_ret);
   } else if (wait == WAIT_OBJECT_0) {
      DWORD ec = 0;
      GetExitCodeProcess(pi.hProcess, &ec);
      if (ec == 0 && state->sim_detach_ran == 1 && state->stw_dev_was_null == 1 &&
          state->release_ret == 0 && state->delete_ret == 0) {
         printf("PASS [%s]: clean exit in %llu ms (sim_ran=%ld stw_null=%ld rel=%ld del=%ld)\n",
                mode, (unsigned long long)elapsed,
                (long)state->sim_detach_ran, (long)state->stw_dev_was_null,
                (long)state->release_ret, (long)state->delete_ret);
         ok = true;
      } else {
         fprintf(stderr,
                 "FAIL [%s]: exit=%lu in %llu ms (sim_ran=%ld stw_null=%ld rel=%ld del=%ld)\n",
                 mode, (unsigned long)ec, (unsigned long long)elapsed,
                 (long)state->sim_detach_ran, (long)state->stw_dev_was_null,
                 (long)state->release_ret, (long)state->delete_ret);
      }
   } else {
      fprintf(stderr, "FAIL [%s]: WaitForSingleObject returned %lu\n",
              mode, (unsigned long)wait);
   }

   CloseHandle(pi.hThread);
   CloseHandle(pi.hProcess);
   UnmapViewOfFile((void *)state);
   CloseHandle(map);
   return ok;
}

static bool
run_freelibrary_cycles(const char *wgl_path)
{
   HWND hwnd = create_hidden_window();
   if (!hwnd) {
      fprintf(stderr, "FAIL [freelibrary]: create_hidden_window failed\n");
      return false;
   }
   HDC hdc = GetDC(hwnd);
   if (!hdc) {
      DestroyWindow(hwnd);
      fprintf(stderr, "FAIL [freelibrary]: GetDC failed\n");
      return false;
   }

   bool ok = true;
   for (int iter = 0; iter < 2; iter++) {
      HMODULE wgl = LoadLibraryA(wgl_path);
      if (!wgl) {
         fprintf(stderr, "FAIL [freelibrary iter %d]: LoadLibraryA failed (err=%lu)\n",
                 iter, (unsigned long)GetLastError());
         ok = false;
         break;
      }
      struct wgl_procs p;
      if (!load_wgl_procs(wgl, &p)) {
         fprintf(stderr, "FAIL [freelibrary iter %d]: missing WGL exports\n", iter);
         FreeLibrary(wgl);
         ok = false;
         break;
      }
      DHGLRC rc = 0;
      int rc_err = setup_live_gl_context(&p, hdc, &rc);
      if (rc_err != 0) {
         fprintf(stderr, "FAIL [freelibrary iter %d]: setup_live_gl_context err=%d\n",
                 iter, rc_err);
         FreeLibrary(wgl);
         ok = false;
         break;
      }
      BOOL rel = p.DrvReleaseContext(rc);
      BOOL del = p.DrvDeleteContext(rc);
      BOOL freed = FreeLibrary(wgl);
      if (!rel || !del || !freed) {
         fprintf(stderr, "FAIL [freelibrary iter %d]: rel=%d del=%d freed=%d\n",
                 iter, (int)rel, (int)del, (int)freed);
         ok = false;
         break;
      }
   }

   ReleaseDC(hwnd, hdc);
   DestroyWindow(hwnd);
   if (ok)
      printf("PASS [freelibrary]: 2x live GL context + clean FreeLibrary teardown succeeded\n");
   return ok;
}

int
main(int argc, char **argv)
{
   if (argc == 6 && strcmp(argv[1], "--child") == 0)
      return run_child(argv[2], argv[3], argv[4], argv[5]);

   if (argc != 3) {
      fprintf(stderr, "usage: %s <libgallium_wgl.dll> <wgl_opengl32_sim.dll>\n", argv[0]);
      return 2;
   }

   char self_exe[MAX_PATH];
   if (!GetModuleFileNameA(NULL, self_exe, sizeof(self_exe))) {
      fprintf(stderr, "GetModuleFileNameA failed (err=%lu)\n",
              (unsigned long)GetLastError());
      return 2;
   }

   const char *wgl_path = argv[1];
   const char *sim_path = argv[2];
   int failures = 0;

   if (!spawn_child_case(self_exe, "orphaned_shared_mtx", wgl_path, sim_path))
      failures++;
   if (!spawn_child_case(self_exe, "live_ctx_exit", wgl_path, sim_path))
      failures++;
   if (!run_freelibrary_cycles(wgl_path))
      failures++;

   printf("wgl_dll_detach_test: %s (failures=%d)\n",
          failures == 0 ? "ALL PASSED" : "FAILED", failures);
   return failures == 0 ? 0 : 1;
}
