/* SPDX-License-Identifier: MIT */

/* Headless Windows child-process regression test for DLL_PROCESS_DETACH
 * process-exit deadlock avoidance via /ENTRY:mesa_win32_dll_entry.
 */
#include <windows.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <vulkan/vulkan.h>

typedef void (*pfn_hold_forever)(HANDLE ready_evt);
typedef int (*pfn_exercise_freelib)(volatile int *sentinel_ptr);
typedef int (*pfn_sanity_check)(void);
typedef int (*pfn_register_shared_flag)(const char *mapping_name);
typedef void (*pfn_set_freelib_dllmain_flag)(volatile LONG *flag_ptr);
typedef PFN_vkVoidFunction(VKAPI_PTR *pfn_icd_gipa)(VkInstance, const char *);

struct worker_args {
   pfn_hold_forever fn;
   HANDLE ready_evt;
};

static DWORD WINAPI
worker_thread_proc(LPVOID param)
{
   struct worker_args *a = (struct worker_args *)param;
   a->fn(a->ready_evt);
   return 0;
}

static int
verify_symbols_present(HMODULE mod, const char *symbols_csv)
{
   if (!symbols_csv || !symbols_csv[0])
      return 1;
   char buf[1024];
   snprintf(buf, sizeof(buf), "%s", symbols_csv);
   char *p = buf;
   while (*p) {
      char *comma = strchr(p, ',');
      if (comma)
         *comma = '\0';
      if (*p && GetProcAddress(mod, p) == NULL) {
         fprintf(stderr, "missing export symbol %s\n", p);
         return 0;
      }
      if (!comma)
         break;
      p = comma + 1;
   }
   return 1;
}

static int
run_child_mode(const char *mode, const char *dll_path, const char *extra_arg)
{
   HMODULE mod = LoadLibraryA(dll_path);
   if (!mod) {
      fprintf(stderr, "child: LoadLibraryA(%s) failed (err=%lu)\n", dll_path, (unsigned long)GetLastError());
      return 10;
   }

   if (strcmp(mode, "generic") == 0) {
      if (!verify_symbols_present(mod, extra_arg))
         return 19;
      /* Intentionally exit without FreeLibrary to exercise DLL_PROCESS_DETACH with lpvReserved != NULL. */
      ExitProcess(0);
   }

   if (strcmp(mode, "radv") == 0) {
      pfn_icd_gipa gipa = (pfn_icd_gipa)GetProcAddress(mod, "vk_icdGetInstanceProcAddr");
      if (!gipa) {
         fprintf(stderr, "child: missing vk_icdGetInstanceProcAddr\n");
         return 11;
      }
      PFN_vkEnumerateInstanceExtensionProperties enum_ext =
         (PFN_vkEnumerateInstanceExtensionProperties)gipa(VK_NULL_HANDLE, "vkEnumerateInstanceExtensionProperties");
      if (!enum_ext) {
         fprintf(stderr, "child: missing vkEnumerateInstanceExtensionProperties\n");
         return 12;
      }
      uint32_t count = 0;
      VkResult res = enum_ext(NULL, &count, NULL);
      if (res != VK_SUCCESS || count == 0) {
         fprintf(stderr, "child: vkEnumerateInstanceExtensionProperties failed (res=%d count=%u)\n", (int)res, count);
         return 13;
      }
      /* Intentionally exit without FreeLibrary to exercise DLL_PROCESS_DETACH with lpvReserved != NULL. */
      ExitProcess(0);
   }

   if (strcmp(mode, "dllmain") == 0) {
      pfn_register_shared_flag reg =
         (pfn_register_shared_flag)GetProcAddress(mod, "helper_register_detach_shared_flag");
      pfn_hold_forever hold = (pfn_hold_forever)GetProcAddress(mod, "helper_hold_options_tbl_mtx_forever");
      if (!reg || !hold || !extra_arg || !reg(extra_arg)) {
         fprintf(stderr, "child: dllmain setup failed\n");
         return 20;
      }
      HANDLE ready_evt = CreateEventW(NULL, TRUE, FALSE, NULL);
      if (!ready_evt)
         return 21;
      struct worker_args args = {
         .fn = hold,
         .ready_evt = ready_evt,
      };
      HANDLE th = CreateThread(NULL, 0, worker_thread_proc, &args, 0, NULL);
      if (!th)
         return 22;
      if (WaitForSingleObject(ready_evt, 5000) != WAIT_OBJECT_0)
         return 23;
      /* Worker holds options_tbl_mtx while ExitProcess(0) triggers DLL_PROCESS_DETACH
       * with lpvReserved != NULL: DllMain MUST set shared_flag=1 while CRT atexit is skipped. */
      ExitProcess(0);
   }

   const char *sym = NULL;
   if (strcmp(mode, "options") == 0)
      sym = "helper_hold_options_tbl_mtx_forever";
   else if (strcmp(mode, "uqueue") == 0)
      sym = "helper_hold_u_queue_finish_lock_forever";
   else {
      fprintf(stderr, "child: unknown mode %s\n", mode);
      return 14;
   }

   pfn_hold_forever fn = (pfn_hold_forever)GetProcAddress(mod, sym);
   if (!fn) {
      fprintf(stderr, "child: GetProcAddress(%s) failed\n", sym);
      return 15;
   }

   HANDLE ready_evt = CreateEventW(NULL, TRUE, FALSE, NULL);
   if (!ready_evt)
      return 16;

   struct worker_args args = {
      .fn = fn,
      .ready_evt = ready_evt,
   };
   HANDLE th = CreateThread(NULL, 0, worker_thread_proc, &args, 0, NULL);
   if (!th)
      return 17;

   DWORD w = WaitForSingleObject(ready_evt, 5000);
   if (w != WAIT_OBJECT_0) {
      fprintf(stderr, "child: worker did not signal ready (w=%lu)\n", (unsigned long)w);
      return 18;
   }

   /* Worker thread is now sleeping indefinitely while holding the Mesa lock.
    * ExitProcess(0) triggers DLL_PROCESS_DETACH with lpvReserved != NULL. */
   ExitProcess(0);
}

static int
spawn_and_wait(const char *self_exe, const char *mode, const char *dll_path, const char *extra_arg,
               DWORD timeout_ms, DWORD *out_wait, DWORD *out_exit_code, ULONGLONG *out_elapsed_ms)
{
   char cmdline[2048];
   int n;
   if (extra_arg && extra_arg[0])
      n = snprintf(cmdline, sizeof(cmdline), "\"%s\" --child %s \"%s\" \"%s\"", self_exe, mode, dll_path, extra_arg);
   else
      n = snprintf(cmdline, sizeof(cmdline), "\"%s\" --child %s \"%s\"", self_exe, mode, dll_path);
   if (n < 0 || (size_t)n >= sizeof(cmdline))
      return 0;

   STARTUPINFOA si;
   PROCESS_INFORMATION pi;
   memset(&si, 0, sizeof(si));
   memset(&pi, 0, sizeof(pi));
   si.cb = sizeof(si);

   ULONGLONG t0 = GetTickCount64();
   if (!CreateProcessA(self_exe, cmdline, NULL, NULL, FALSE, CREATE_NO_WINDOW, NULL, NULL, &si, &pi)) {
      fprintf(stderr, "CreateProcessA failed (err=%lu)\n", (unsigned long)GetLastError());
      return 0;
   }

   DWORD w = WaitForSingleObject(pi.hProcess, timeout_ms);
   ULONGLONG elapsed = GetTickCount64() - t0;
   DWORD ec = 0xFFFFFFFFu;
   if (w == WAIT_OBJECT_0) {
      GetExitCodeProcess(pi.hProcess, &ec);
   } else {
      TerminateProcess(pi.hProcess, 124);
      WaitForSingleObject(pi.hProcess, 2000);
   }
   CloseHandle(pi.hThread);
   CloseHandle(pi.hProcess);

   *out_wait = w;
   *out_exit_code = ec;
   *out_elapsed_ms = elapsed;
   return 1;
}

static void
dirname_of(const char *path, char *out, size_t out_cap)
{
   const char *slash1 = strrchr(path, '\\');
   const char *slash2 = strrchr(path, '/');
   const char *slash = slash1 > slash2 ? slash1 : slash2;
   if (!slash) {
      snprintf(out, out_cap, ".");
      return;
   }
   size_t len = (size_t)(slash - path);
   if (len >= out_cap)
      len = out_cap - 1;
   memcpy(out, path, len);
   out[len] = '\0';
}

static int
file_exists(const char *path)
{
   DWORD attr = GetFileAttributesA(path);
   return attr != INVALID_FILE_ATTRIBUTES && !(attr & FILE_ATTRIBUTE_DIRECTORY);
}

int
main(int argc, char **argv)
{
   setvbuf(stdout, NULL, _IONBF, 0);
   if ((argc == 4 || argc == 5) && strcmp(argv[1], "--child") == 0)
      return run_child_mode(argv[2], argv[3], argc == 5 ? argv[4] : NULL);

   int verify_red = 0;
   const char *radv_override = NULL;
   const char *generic_dll = NULL;
   const char *generic_syms = NULL;
   DWORD timeout_ms = 10000;
   for (int i = 1; i < argc; i++) {
      if (strcmp(argv[i], "--verify-red") == 0) {
         verify_red = 1;
      } else if (strcmp(argv[i], "--radv") == 0 && i + 1 < argc) {
         radv_override = argv[++i];
      } else if (strcmp(argv[i], "--dll") == 0 && i + 1 < argc) {
         generic_dll = argv[++i];
      } else if (strcmp(argv[i], "--symbol") == 0 && i + 1 < argc) {
         generic_syms = argv[++i];
      } else if (strcmp(argv[i], "--timeout-ms") == 0 && i + 1 < argc) {
         timeout_ms = (DWORD)strtoul(argv[++i], NULL, 10);
      } else {
         fprintf(stderr, "usage: %s [--verify-red] [--radv <dll>] [--dll <dll> --symbol <csv>] [--timeout-ms <ms>]\n",
                 argv[0]);
         return 2;
      }
   }

   char self_exe[MAX_PATH];
   DWORD len = GetModuleFileNameA(NULL, self_exe, sizeof(self_exe));
   if (len == 0 || len >= sizeof(self_exe)) {
      fprintf(stderr, "GetModuleFileNameA failed\n");
      return 1;
   }

   char dir[MAX_PATH];
   dirname_of(self_exe, dir, sizeof(dir));

   char fixed_dll[MAX_PATH + 64];
   char unpatched_dll[MAX_PATH + 64];
   char radv_dll[MAX_PATH + 64];
   snprintf(fixed_dll, sizeof(fixed_dll), "%s\\radv_wddm2_dll_detach_fixed.dll", dir);
   snprintf(unpatched_dll, sizeof(unpatched_dll), "%s\\radv_wddm2_dll_detach_unpatched.dll", dir);
   if (radv_override)
      snprintf(radv_dll, sizeof(radv_dll), "%s", radv_override);
   else
      snprintf(radv_dll, sizeof(radv_dll), "%s\\vulkan_radeon.dll", dir);

   int failures = 0;
   int checks = 0;

   if (generic_dll) {
      for (int cycle = 0; cycle < 3; cycle++) {
         checks++;
         HMODULE mod = LoadLibraryA(generic_dll);
         int ok = mod != NULL && verify_symbols_present(mod, generic_syms);
         DWORD err = ok ? 0 : GetLastError();
         BOOL freed = mod ? FreeLibrary(mod) : FALSE;
         if (ok && !freed)
            err = GetLastError();
         if (ok && freed) {
            printf("PASS [dll freelib cycle %d] %s loaded, symbols verified (%s), FreeLibrary clean\n",
                   cycle, generic_dll, generic_syms ? generic_syms : "none");
         } else {
            fprintf(stderr, "FAIL [dll freelib cycle %d] %s ok=%d freed=%d err=%lu\n",
                    cycle, generic_dll, ok, (int)freed, (unsigned long)err);
            failures++;
         }
      }
      checks++;
      DWORD w = 0, ec = 0;
      ULONGLONG ms = 0;
      if (spawn_and_wait(self_exe, "generic", generic_dll, generic_syms, timeout_ms, &w, &ec, &ms) &&
          w == WAIT_OBJECT_0 && ec == 0 && ms < 2000) {
         printf("PASS [dll child exit] %s exited cleanly in %llu ms (ec=0)\n", generic_dll, (unsigned long long)ms);
      } else {
         fprintf(stderr, "FAIL [dll child exit] %s wait=%lu ec=%lu elapsed=%llu ms\n",
                 generic_dll, (unsigned long)w, (unsigned long)ec, (unsigned long long)ms);
         failures++;
      }
      if (failures) {
         fprintf(stderr, "radv_wddm2_dll_detach_test (--dll): %d/%d checks FAILED\n", failures, checks);
         return 1;
      }
      printf("radv_wddm2_dll_detach_test (--dll): %d/%d checks PASSED\n", checks, checks);
      return 0;
   }

   if (verify_red) {
      /* RED control proof: unpatched DLL without /ENTRY:mesa_win32_dll_entry MUST hang until timeout. */
      const char *modes[2] = {"options", "uqueue"};
      for (int i = 0; i < 2; i++) {
         DWORD w = 0, ec = 0;
         ULONGLONG ms = 0;
         checks++;
         if (!spawn_and_wait(self_exe, modes[i], unpatched_dll, NULL, timeout_ms, &w, &ec, &ms)) {
            failures++;
            continue;
         }
         if (w == WAIT_TIMEOUT) {
            printf("RED_CONFIRMED [%s] unpatched DLL hung for %llu ms (WAIT_TIMEOUT, terminated cleanly)\n",
                   modes[i], (unsigned long long)ms);
         } else {
            fprintf(stderr, "UNEXPECTED [%s] unpatched DLL did not hang: wait=%lu ec=%lu elapsed=%llu ms\n",
                    modes[i], (unsigned long)w, (unsigned long)ec, (unsigned long long)ms);
            failures++;
         }
      }
      printf("radv_wddm2_dll_detach_test (--verify-red): %d/%d RED proofs %s\n",
             checks - failures, checks, failures ? "FAILED" : "CONFIRMED");
      return failures ? 1 : 0;
   }

   /* 1 & 2. Fixed DLL must exit cleanly (< 2s) when worker thread holds options_tbl_mtx or u_queue finish_lock. */
   const char *modes[2] = {"options", "uqueue"};
   for (int i = 0; i < 2; i++) {
      DWORD w = 0, ec = 0;
      ULONGLONG ms = 0;
      checks++;
      if (!spawn_and_wait(self_exe, modes[i], fixed_dll, NULL, timeout_ms, &w, &ec, &ms)) {
         failures++;
         continue;
      }
      if (w == WAIT_OBJECT_0 && ec == 0 && ms < 2000) {
         printf("PASS [%s] fixed DLL exited cleanly in %llu ms (ec=0)\n", modes[i], (unsigned long long)ms);
      } else {
         fprintf(stderr, "FAIL [%s] fixed DLL wait=%lu ec=%lu elapsed=%llu ms\n",
                 modes[i], (unsigned long)w, (unsigned long)ec, (unsigned long long)ms);
         failures++;
      }
   }

   /* 3. Process-exit DllMain contract: DllMain(DLL_PROCESS_DETACH, reserved != NULL) MUST run
    *    while CRT atexit() (options_tbl_mtx) is still bypassed (no deadlock). */
   {
      checks++;
      char map_name[128];
      snprintf(map_name, sizeof(map_name), "Local\\mesa_dll_detach_flag_%lu_%llu",
               (unsigned long)GetCurrentProcessId(), (unsigned long long)GetTickCount64());
      HANDLE hmap = CreateFileMappingA(INVALID_HANDLE_VALUE, NULL, PAGE_READWRITE, 0, sizeof(LONG), map_name);
      volatile LONG *shared_flag = hmap ? (volatile LONG *)MapViewOfFile(hmap, FILE_MAP_ALL_ACCESS, 0, 0, sizeof(LONG)) : NULL;
      if (!hmap || !shared_flag) {
         fprintf(stderr, "FAIL [dllmain] CreateFileMappingA/MapViewOfFile failed (err=%lu)\n",
                 (unsigned long)GetLastError());
         failures++;
      } else {
         *shared_flag = 0;
         DWORD w = 0, ec = 0;
         ULONGLONG ms = 0;
         int spawned = spawn_and_wait(self_exe, "dllmain", fixed_dll, map_name, timeout_ms, &w, &ec, &ms);
         LONG observed = InterlockedCompareExchange(shared_flag, 0, 0);
         if (spawned && w == WAIT_OBJECT_0 && ec == 0 && ms < 2000 && observed == 1) {
            printf("PASS [dllmain] process-exit DllMain ran (shared_flag=%ld) and skipped CRT atexit in %llu ms (ec=0)\n",
                   (long)observed, (unsigned long long)ms);
         } else {
            fprintf(stderr, "FAIL [dllmain] wait=%lu ec=%lu elapsed=%llu ms shared_flag=%ld (expected 1)\n",
                    (unsigned long)w, (unsigned long)ec, (unsigned long long)ms, (long)observed);
            failures++;
         }
         UnmapViewOfFile((LPCVOID)shared_flag);
         CloseHandle(hmap);
      }
   }

   /* 4. FreeLibrary (lpvReserved == NULL) positive control: 3x LoadLibrary/FreeLibrary cycles. */
   for (int cycle = 0; cycle < 3; cycle++) {
      volatile int sentinel = 0;
      volatile LONG dllmain_flag = 0;
      checks++;
      HMODULE mod = LoadLibraryA(fixed_dll);
      if (!mod) {
         fprintf(stderr, "FAIL [freelib cycle %d] LoadLibraryA failed (err=%lu)\n", cycle, (unsigned long)GetLastError());
         failures++;
         continue;
      }
      pfn_sanity_check sanity = (pfn_sanity_check)GetProcAddress(mod, "helper_sanity_check");
      pfn_exercise_freelib exercise = (pfn_exercise_freelib)GetProcAddress(mod, "helper_exercise_freelibrary_cleanup");
      pfn_set_freelib_dllmain_flag set_dm =
         (pfn_set_freelib_dllmain_flag)GetProcAddress(mod, "helper_set_freelib_dllmain_flag");
      if (set_dm)
         set_dm(&dllmain_flag);
      int ok = sanity && exercise && set_dm && sanity() == 1 && exercise(&sentinel) == 1 &&
               sentinel == 0 && dllmain_flag == 0;
      BOOL freed = FreeLibrary(mod);
      if (ok && freed && sentinel == 1 && dllmain_flag == 1) {
         printf("PASS [freelib cycle %d] FreeLibrary ran DllMain (flag=1) and CRT atexit cleanup (sentinel=1)\n", cycle);
      } else {
         fprintf(stderr, "FAIL [freelib cycle %d] ok=%d freed=%d sentinel=%d dllmain_flag=%ld\n",
                 cycle, ok, (int)freed, sentinel, (long)dllmain_flag);
         failures++;
      }
   }

   /* 5. Real vulkan_radeon.dll smoke check: in-process FreeLibrary + child process ExitProcess(0). */
   if (file_exists(radv_dll)) {
      checks++;
      HMODULE mod = LoadLibraryA(radv_dll);
      int inproc_ok = 0;
      uint32_t ext_count = 0;
      if (mod) {
         pfn_icd_gipa gipa = (pfn_icd_gipa)GetProcAddress(mod, "vk_icdGetInstanceProcAddr");
         if (gipa) {
            PFN_vkEnumerateInstanceExtensionProperties enum_ext =
               (PFN_vkEnumerateInstanceExtensionProperties)gipa(VK_NULL_HANDLE,
                                                                "vkEnumerateInstanceExtensionProperties");
            if (enum_ext && enum_ext(NULL, &ext_count, NULL) == VK_SUCCESS && ext_count > 0)
               inproc_ok = 1;
         }
         if (!FreeLibrary(mod))
            inproc_ok = 0;
      }
      if (inproc_ok) {
         printf("PASS [radv in-process] loaded %s, %u instance extensions, FreeLibrary clean\n",
                radv_dll, ext_count);
      } else {
         fprintf(stderr, "FAIL [radv in-process] failed on %s\n", radv_dll);
         failures++;
      }

      checks++;
      DWORD w = 0, ec = 0;
      ULONGLONG ms = 0;
      if (spawn_and_wait(self_exe, "radv", radv_dll, NULL, timeout_ms, &w, &ec, &ms) &&
          w == WAIT_OBJECT_0 && ec == 0 && ms < 2000) {
         printf("PASS [radv child exit] %s exited cleanly in %llu ms (ec=0)\n", radv_dll, (unsigned long long)ms);
      } else {
         fprintf(stderr, "FAIL [radv child exit] %s wait=%lu ec=%lu elapsed=%llu ms\n",
                 radv_dll, (unsigned long)w, (unsigned long)ec, (unsigned long long)ms);
         failures++;
      }
   } else {
      fprintf(stderr, "FAIL [radv] %s not found\n", radv_dll);
      checks++;
      failures++;
   }

   if (failures) {
      fprintf(stderr, "radv_wddm2_dll_detach_test: %d/%d checks FAILED\n", failures, checks);
      return 1;
   }
   printf("radv_wddm2_dll_detach_test: %d/%d checks PASSED\n", checks, checks);
   return 0;
}
