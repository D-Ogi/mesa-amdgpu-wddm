/* SPDX-License-Identifier: MIT
 *
 * Host test of the generated WDDM2 dispatch table loader:
 * - Full gdi32.dll set (including D3DKMTEscape): win32u.dll is never opened.
 * - Single missing export in gdi32.dll for each of the four WinPE-verified
 *   functions (EnumAdapters2, CloseAdapter, QueryAdapterInfo, Escape): falls
 *   back to win32u.dll NtGdiDdDDI<Name>, while all other functions keep gdi32.
 * - Missing non-WinPE export in gdi32.dll (e.g. CreateDevice, SubmitCommand):
 *   never falls back to win32u.dll; uses *_not_supported (STATUS_NOT_SUPPORTED).
 * - Missing gdi32.dll or empty gdi32.dll with win32u.dll present: resolves
 *   strictly the four WinPE-verified NtGdiDdDDI* exports and stubs the rest.
 * - Both gdi32.dll and win32u.dll missing (or missing from both): opens
 *   win32u.dll at most once and falls back to *_not_supported everywhere.
 * - Timing switch on: vk_wddm2_dispatch_table_get() wraps win32u-resolved
 *   Escape with timed_Escape and forwards status and class "query".
 */
#include <stdarg.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "vk_wddm2_dispatch_table.h"
#include "vk_wddm2_call_timing.h"
#include "util/u_dl.h"

#define GDI32_STATUS_BASE  ((NTSTATUS)0x01000000L)
#define WIN32U_STATUS_BASE ((NTSTATUS)0x02000000L)

#define GDI32_ENUM_STATUS   (GDI32_STATUS_BASE + 1)
#define GDI32_CLOSE_STATUS  (GDI32_STATUS_BASE + 2)
#define GDI32_QUERY_STATUS  (GDI32_STATUS_BASE + 3)
#define GDI32_ESCAPE_STATUS (GDI32_STATUS_BASE + 4)
#define GDI32_CREATE_STATUS (GDI32_STATUS_BASE + 5)
#define GDI32_SUBMIT_STATUS (GDI32_STATUS_BASE + 6)
#define GDI32_OTHER_STATUS  (GDI32_STATUS_BASE + 99)

#define WIN32U_ENUM_STATUS   (WIN32U_STATUS_BASE + 1)
#define WIN32U_CLOSE_STATUS  (WIN32U_STATUS_BASE + 2)
#define WIN32U_QUERY_STATUS  (WIN32U_STATUS_BASE + 3)
#define WIN32U_ESCAPE_STATUS (WIN32U_STATUS_BASE + 4)

static struct util_dl_library *const FAKE_GDI32 = (struct util_dl_library *)(uintptr_t)0x11110000u;
static struct util_dl_library *const FAKE_WIN32U = (struct util_dl_library *)(uintptr_t)0x22220000u;

static struct {
   bool has_gdi32;
   bool gdi32_empty;
   bool has_win32u;
   const char *missing_gdi32;
   const char *missing_win32u;
   int gdi32_opens;
   int win32u_opens;
   int unknown_opens;
   int gdi32_queries;
   int win32u_queries;
   int unexpected_win32u_queries;
   bool timing_enabled;
   int timing_end_calls;
   char last_timed_call[64];
   char last_timed_class[32];
   int32_t last_timed_status;
   char log_buf[4096];
} mock;

static void
reset_mock(bool has_gdi32, bool gdi32_empty, bool has_win32u,
           const char *missing_gdi32, const char *missing_win32u)
{
   memset(&mock, 0, sizeof(mock));
   mock.has_gdi32 = has_gdi32;
   mock.gdi32_empty = gdi32_empty;
   mock.has_win32u = has_win32u;
   mock.missing_gdi32 = missing_gdi32;
   mock.missing_win32u = missing_win32u;
}

/* ---- Log & timing mocks ---- */
int
amdgpu_wddm_log(const char *format, ...)
{
   size_t used = strlen(mock.log_buf);
   va_list args;
   va_start(args, format);
   int n = vsnprintf(mock.log_buf + used, sizeof(mock.log_buf) - used, format, args);
   va_end(args);
   return n;
}

bool
vk_wddm2_call_timing_enabled(void)
{
   return mock.timing_enabled;
}

void
vk_wddm2_call_timing_end(const char *call, const char *call_class,
                         int64_t start_qpc, int64_t end_qpc, int32_t status)
{
   (void)start_qpc;
   (void)end_qpc;
   mock.timing_end_calls++;
   snprintf(mock.last_timed_call, sizeof(mock.last_timed_call), "%s", call ? call : "");
   snprintf(mock.last_timed_class, sizeof(mock.last_timed_class), "%s", call_class ? call_class : "");
   mock.last_timed_status = status;
}

/* ---- Distinct mock D3DKMT / NtGdiDdDDI stubs ---- */
static NTSTATUS APIENTRY fake_gdi32_enum(CONST D3DKMT_ENUMADAPTERS2 *a) { (void)a; return GDI32_ENUM_STATUS; }
static NTSTATUS APIENTRY fake_gdi32_close(CONST D3DKMT_CLOSEADAPTER *a) { (void)a; return GDI32_CLOSE_STATUS; }
static NTSTATUS APIENTRY fake_gdi32_query(CONST D3DKMT_QUERYADAPTERINFO *a) { (void)a; return GDI32_QUERY_STATUS; }
static NTSTATUS APIENTRY fake_gdi32_escape(CONST D3DKMT_ESCAPE *a) { (void)a; return GDI32_ESCAPE_STATUS; }
static NTSTATUS APIENTRY fake_gdi32_create(D3DKMT_CREATEDEVICE *a) { (void)a; return GDI32_CREATE_STATUS; }
static NTSTATUS APIENTRY fake_gdi32_submit(CONST D3DKMT_SUBMITCOMMAND *a) { (void)a; return GDI32_SUBMIT_STATUS; }
static NTSTATUS APIENTRY fake_gdi32_other(const void *a) { (void)a; return GDI32_OTHER_STATUS; }

static NTSTATUS APIENTRY fake_win32u_enum(CONST D3DKMT_ENUMADAPTERS2 *a) { (void)a; return WIN32U_ENUM_STATUS; }
static NTSTATUS APIENTRY fake_win32u_close(CONST D3DKMT_CLOSEADAPTER *a) { (void)a; return WIN32U_CLOSE_STATUS; }
static NTSTATUS APIENTRY fake_win32u_query(CONST D3DKMT_QUERYADAPTERINFO *a) { (void)a; return WIN32U_QUERY_STATUS; }
static NTSTATUS APIENTRY fake_win32u_escape(CONST D3DKMT_ESCAPE *a) { (void)a; return WIN32U_ESCAPE_STATUS; }

/* ---- Mock util_dl_* ---- */
struct util_dl_library *
util_dl_open(const char *filename)
{
   if (filename && strcmp(filename, "gdi32.dll") == 0) {
      mock.gdi32_opens++;
      return mock.has_gdi32 ? FAKE_GDI32 : NULL;
   }
   if (filename && strcmp(filename, "win32u.dll") == 0) {
      mock.win32u_opens++;
      return mock.has_win32u ? FAKE_WIN32U : NULL;
   }
   mock.unknown_opens++;
   return NULL;
}

util_dl_proc
util_dl_get_proc_address(struct util_dl_library *library, const char *procname)
{
   if (!library || !procname)
      return NULL;

   if (library == FAKE_GDI32) {
      mock.gdi32_queries++;
      if (mock.gdi32_empty)
         return NULL;
      if (mock.missing_gdi32 && strcmp(procname, mock.missing_gdi32) == 0)
         return NULL;
      if (strcmp(procname, "D3DKMTEnumAdapters2") == 0)
         return (util_dl_proc)fake_gdi32_enum;
      if (strcmp(procname, "D3DKMTCloseAdapter") == 0)
         return (util_dl_proc)fake_gdi32_close;
      if (strcmp(procname, "D3DKMTQueryAdapterInfo") == 0)
         return (util_dl_proc)fake_gdi32_query;
      if (strcmp(procname, "D3DKMTEscape") == 0)
         return (util_dl_proc)fake_gdi32_escape;
      if (strcmp(procname, "D3DKMTCreateDevice") == 0)
         return (util_dl_proc)fake_gdi32_create;
      if (strcmp(procname, "D3DKMTSubmitCommand") == 0)
         return (util_dl_proc)fake_gdi32_submit;
      if (strncmp(procname, "D3DKMT", 6) == 0)
         return (util_dl_proc)fake_gdi32_other;
      return NULL;
   }

   if (library == FAKE_WIN32U) {
      mock.win32u_queries++;
      if (mock.missing_win32u && strcmp(procname, mock.missing_win32u) == 0)
         return NULL;
      if (strcmp(procname, "NtGdiDdDDIEnumAdapters2") == 0)
         return (util_dl_proc)fake_win32u_enum;
      if (strcmp(procname, "NtGdiDdDDICloseAdapter") == 0)
         return (util_dl_proc)fake_win32u_close;
      if (strcmp(procname, "NtGdiDdDDIQueryAdapterInfo") == 0)
         return (util_dl_proc)fake_win32u_query;
      if (strcmp(procname, "NtGdiDdDDIEscape") == 0)
         return (util_dl_proc)fake_win32u_escape;
      /* Any other lookup on win32u.dll violates the WinPE allowlist! */
      mock.unexpected_win32u_queries++;
      return NULL;
   }

   return NULL;
}

static int failures = 0;

#define CHECK(cond, name) do { \
   if (cond) { \
      printf("PASS %s\n", (name)); \
   } else { \
      printf("FAIL %s (line %d)\n", (name), __LINE__); \
      failures++; \
   } \
} while (0)

int
main(void)
{
   struct vk_wddm2_dispatch_table t;
   D3DKMT_ENUMADAPTERS2 ea = {0};
   D3DKMT_CLOSEADAPTER ca = {0};
   D3DKMT_QUERYADAPTERINFO qa = {0};
   D3DKMT_ESCAPE esc = {0};
   D3DKMT_CREATEDEVICE cd = {0};
   D3DKMT_SUBMITCOMMAND sc = {0};

   /* 0. Defensive NULL dst check */
   reset_mock(true, false, true, NULL, NULL);
   vk_wddm2_dispatch_table_load(NULL);
   CHECK(mock.gdi32_opens == 0 && mock.win32u_opens == 0, "null_dst_noop");

   /* 1. Full gdi32.dll set: all resolved from gdi32, win32u never opened */
   reset_mock(true, false, true, NULL, NULL);
   memset(&t, 0, sizeof(t));
   vk_wddm2_dispatch_table_load(&t);
   CHECK(mock.gdi32_opens == 1 && mock.win32u_opens == 0 && mock.unknown_opens == 0 &&
         mock.unexpected_win32u_queries == 0 &&
         t.EnumAdapters2(&ea) == GDI32_ENUM_STATUS &&
         t.CloseAdapter(&ca) == GDI32_CLOSE_STATUS &&
         t.QueryAdapterInfo(&qa) == GDI32_QUERY_STATUS &&
         t.Escape(&esc) == GDI32_ESCAPE_STATUS &&
         t.CreateDevice(&cd) == GDI32_CREATE_STATUS &&
         t.SubmitCommand(&sc) == GDI32_SUBMIT_STATUS,
         "full_gdi32_skips_win32u");

   /* 2. Single missing WinPE export in gdi32.dll: each of the 4 falls back individually */
   const struct {
      const char *missing;
      const char *label;
      NTSTATUS expect_enum, expect_close, expect_query, expect_escape;
   } single_cases[] = {
      { "D3DKMTEnumAdapters2", "single_missing_EnumAdapters2",
        WIN32U_ENUM_STATUS, GDI32_CLOSE_STATUS, GDI32_QUERY_STATUS, GDI32_ESCAPE_STATUS },
      { "D3DKMTCloseAdapter", "single_missing_CloseAdapter",
        GDI32_ENUM_STATUS, WIN32U_CLOSE_STATUS, GDI32_QUERY_STATUS, GDI32_ESCAPE_STATUS },
      { "D3DKMTQueryAdapterInfo", "single_missing_QueryAdapterInfo",
        GDI32_ENUM_STATUS, GDI32_CLOSE_STATUS, WIN32U_QUERY_STATUS, GDI32_ESCAPE_STATUS },
      { "D3DKMTEscape", "single_missing_Escape",
        GDI32_ENUM_STATUS, GDI32_CLOSE_STATUS, GDI32_QUERY_STATUS, WIN32U_ESCAPE_STATUS },
   };
   for (size_t i = 0; i < sizeof(single_cases) / sizeof(single_cases[0]); i++) {
      reset_mock(true, false, true, single_cases[i].missing, NULL);
      memset(&t, 0, sizeof(t));
      vk_wddm2_dispatch_table_load(&t);
      CHECK(mock.gdi32_opens == 1 && mock.win32u_opens == 1 &&
            mock.win32u_queries == 1 && mock.unexpected_win32u_queries == 0 &&
            t.EnumAdapters2(&ea) == single_cases[i].expect_enum &&
            t.CloseAdapter(&ca) == single_cases[i].expect_close &&
            t.QueryAdapterInfo(&qa) == single_cases[i].expect_query &&
            t.Escape(&esc) == single_cases[i].expect_escape &&
            t.CreateDevice(&cd) == GDI32_CREATE_STATUS &&
            t.SubmitCommand(&sc) == GDI32_SUBMIT_STATUS,
            single_cases[i].label);
   }

   /* 3. Missing non-WinPE export in gdi32.dll: must NOT touch win32u.dll */
   reset_mock(true, false, true, "D3DKMTCreateDevice", NULL);
   memset(&t, 0, sizeof(t));
   vk_wddm2_dispatch_table_load(&t);
   CHECK(mock.gdi32_opens == 1 && mock.win32u_opens == 0 && mock.win32u_queries == 0 &&
         t.CreateDevice(&cd) == STATUS_NOT_SUPPORTED &&
         t.Escape(&esc) == GDI32_ESCAPE_STATUS &&
         t.SubmitCommand(&sc) == GDI32_SUBMIT_STATUS,
         "non_winpe_missing_never_opens_win32u");

   /* 4. gdi32.dll fails to open, win32u.dll present (minimal WinPE) */
   reset_mock(false, false, true, NULL, NULL);
   memset(&t, 0, sizeof(t));
   vk_wddm2_dispatch_table_load(&t);
   CHECK(mock.gdi32_opens == 1 && mock.win32u_opens == 1 &&
         mock.win32u_queries == 4 && mock.unexpected_win32u_queries == 0 &&
         t.EnumAdapters2(&ea) == WIN32U_ENUM_STATUS &&
         t.CloseAdapter(&ca) == WIN32U_CLOSE_STATUS &&
         t.QueryAdapterInfo(&qa) == WIN32U_QUERY_STATUS &&
         t.Escape(&esc) == WIN32U_ESCAPE_STATUS &&
         t.CreateDevice(&cd) == STATUS_NOT_SUPPORTED &&
         t.SubmitCommand(&sc) == STATUS_NOT_SUPPORTED,
         "missing_gdi32_uses_win32u_only_for_winpe_four");

   /* 5. gdi32.dll opens with 0 D3DKMT exports (WinPE stub gdi32), win32u present */
   reset_mock(true, true, true, NULL, NULL);
   memset(&t, 0, sizeof(t));
   vk_wddm2_dispatch_table_load(&t);
   CHECK(mock.gdi32_opens == 1 && mock.win32u_opens == 1 &&
         mock.win32u_queries == 4 && mock.unexpected_win32u_queries == 0 &&
         t.EnumAdapters2(&ea) == WIN32U_ENUM_STATUS &&
         t.CloseAdapter(&ca) == WIN32U_CLOSE_STATUS &&
         t.QueryAdapterInfo(&qa) == WIN32U_QUERY_STATUS &&
         t.Escape(&esc) == WIN32U_ESCAPE_STATUS &&
         t.CreateDevice(&cd) == STATUS_NOT_SUPPORTED &&
         t.SubmitCommand(&sc) == STATUS_NOT_SUPPORTED,
         "empty_gdi32_uses_win32u_only_for_winpe_four");

   /* 6. Single export missing from BOTH gdi32 and win32u */
   reset_mock(true, false, true, "D3DKMTEscape", "NtGdiDdDDIEscape");
   memset(&t, 0, sizeof(t));
   vk_wddm2_dispatch_table_load(&t);
   CHECK(mock.gdi32_opens == 1 && mock.win32u_opens == 1 &&
         mock.win32u_queries == 1 && mock.unexpected_win32u_queries == 0 &&
         t.Escape(&esc) == STATUS_NOT_SUPPORTED &&
         t.EnumAdapters2(&ea) == GDI32_ENUM_STATUS &&
         t.CloseAdapter(&ca) == GDI32_CLOSE_STATUS &&
         t.QueryAdapterInfo(&qa) == GDI32_QUERY_STATUS,
         "missing_in_both_falls_back_to_not_supported");

   /* 7. Both gdi32.dll and win32u.dll fail to open: opens win32u once, all return STATUS_NOT_SUPPORTED */
   reset_mock(false, false, false, NULL, NULL);
   memset(&t, 0, sizeof(t));
   vk_wddm2_dispatch_table_load(&t);
   {
      bool logs_ok = true;
#ifdef _MSC_VER
      logs_ok = (strstr(mock.log_buf, "Failed to load DXCore") != NULL &&
                 strstr(mock.log_buf, "Failed to load win32u") != NULL);
#endif
      CHECK(mock.gdi32_opens == 1 && mock.win32u_opens == 1 &&
            mock.win32u_queries == 0 && mock.unexpected_win32u_queries == 0 &&
            logs_ok &&
            t.EnumAdapters2(&ea) == STATUS_NOT_SUPPORTED &&
            t.CloseAdapter(&ca) == STATUS_NOT_SUPPORTED &&
            t.QueryAdapterInfo(&qa) == STATUS_NOT_SUPPORTED &&
            t.Escape(&esc) == STATUS_NOT_SUPPORTED &&
            t.CreateDevice(&cd) == STATUS_NOT_SUPPORTED &&
            t.SubmitCommand(&sc) == STATUS_NOT_SUPPORTED,
            "both_dlls_missing_opens_once_and_stubs_all");
   }

   /* 8. Singleton vk_wddm2_dispatch_table_get() with timing ON over win32u Escape */
   reset_mock(false, false, true, NULL, NULL);
   mock.timing_enabled = true;
   struct vk_wddm2_dispatch_table *gt = vk_wddm2_dispatch_table_get();
   NTSTATUS esc_rc = gt->Escape(&esc);
   NTSTATUS cd_rc = gt->CreateDevice(&cd);
   CHECK(esc_rc == WIN32U_ESCAPE_STATUS &&
         cd_rc == STATUS_NOT_SUPPORTED &&
         mock.timing_end_calls == 2 &&
         strcmp(mock.last_timed_call, "CreateDevice") == 0 &&
         strcmp(mock.last_timed_class, "adapter") == 0 &&
         mock.last_timed_status == STATUS_NOT_SUPPORTED,
         "timed_singleton_wraps_win32u_and_stubs");
   mock.timing_end_calls = 0;
   esc_rc = gt->Escape(&esc);
   CHECK(esc_rc == WIN32U_ESCAPE_STATUS &&
         mock.timing_end_calls == 1 &&
         strcmp(mock.last_timed_call, "Escape") == 0 &&
         strcmp(mock.last_timed_class, "query") == 0 &&
         mock.last_timed_status == WIN32U_ESCAPE_STATUS,
         "timed_escape_reports_query_class_and_win32u_status");

   printf("WDDM2_DISPATCH_TABLE_SUMMARY: fails=%d\n", failures);
   return failures ? 1 : 0;
}
