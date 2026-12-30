/* Copyright (c) 2026 D-Ogi */
/* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
 *
 * Host test of vk_dx_adapters.c (BD-331): the adapters a Vulkan instance
 * enumerates when its embedder bound it to one adapter LUID, and when not.
 *
 * Mocked: D3DKMT (dx_adapters_mock/vk_wddm2_dispatch_table.h), the DXGI
 * enumeration vk_dxgi_adapter_foreach (fails, lists nothing, or lists one
 * adapter) and the amdgpu-wddm log. The kmt_enum_* cases test
 * vk_d3dkmt_adapter_foreach, the board probe of an unbound RADV instance
 * (radv_bc250_present): D3DKMTEnumAdapters2, never DXGI. Real: vk_dx_adapters.c, the SDK's
 * d3dkmthk.h. The callback stands for vk_instance.c's try_add_dxgi_physical_device:
 * it records what it was given.
 *
 * With -DDX_ADAPTERS_BASELINE the unit gets the enumeration of the code before
 * BD-331 (every instance enumerates through DXGI) instead of vk_dx_adapters.c,
 * and the bound cases fail: the negative control.
 */
#include <stdarg.h>
#include <stdio.h>
#include <string.h>

#include "vk_dx_adapters.h"
#include "vk_wddm2_dispatch_table.h"

/* ---- the amdgpu-wddm log ---------------------------------------------- */

static char log_text[4096];

int
amdgpu_wddm_log(const char *format, ...)
{
   size_t used = strlen(log_text);
   va_list args;
   va_start(args, format);
   int n = vsnprintf(log_text + used, sizeof(log_text) - used, format, args);
   va_end(args);
   return n;
}

FILE *
amdgpu_wddm_stdio(int fd)
{
   return __acrt_iob_func(fd);
}

int
amdgpu_wddm_stdio_puts(const char *text)
{
   return fputs(text, __acrt_iob_func(1));
}

int
amdgpu_wddm_stdio_putchar(int c)
{
   return fputc(c, __acrt_iob_func(1));
}

FILE *
amdgpu_wddm_log_stream(void)
{
   return __acrt_iob_func(2);
}

/* ---- the mock kernel --------------------------------------------------- */

#define KNOWN_ADAPTER ((D3DKMT_HANDLE)0x40000040)

/* The adapters D3DKMTEnumAdapters2 lists: handles of their own, each opened by the enumeration. */
#define LISTED_MAX 3
#define LISTED_HANDLE(i) ((D3DKMT_HANDLE)(0x40000100 + 0x40 * (i)))

enum enum_mode { ENUM_FAILS, ENUM_LISTS, ENUM_GROWS_ONCE };

static struct {
   LUID luid;           /* the one adapter OpenAdapterFromLuid knows */
   D3DKMT_DEVICE_IDS ids;
   bool ids_fail;
   bool software;
   int opens, closes, queries, bad_index, bad_handle;
   /* EnumAdapters2 */
   enum enum_mode enum_mode;
   unsigned listed;
   LUID listed_luid[LISTED_MAX];
   D3DKMT_DEVICE_IDS listed_ids[LISTED_MAX];
   bool listed_ids_fail[LISTED_MAX];
   int enum_calls, listed_open[LISTED_MAX];
} kmt;

static int
listed_index(D3DKMT_HANDLE handle)
{
   for (unsigned i = 0; i < kmt.listed; i++) {
      if (handle == LISTED_HANDLE(i))
         return (int)i;
   }
   return -1;
}

NTSTATUS APIENTRY
mock_EnumAdapters2(D3DKMT_ENUMADAPTERS2 *arg)
{
   kmt.enum_calls++;
   if (kmt.enum_mode == ENUM_FAILS)
      return STATUS_INVALID_PARAMETER;
   unsigned count = kmt.listed;
   /* ENUM_GROWS_ONCE: an adapter arrives after the count and before the list, once. */
   if (kmt.enum_mode == ENUM_GROWS_ONCE && kmt.enum_calls == 2)
      count++;
   if (!arg->pAdapters) {
      arg->NumAdapters = count;
      return STATUS_SUCCESS;
   }
   if (arg->NumAdapters < count) {
      arg->NumAdapters = count;
      return STATUS_BUFFER_TOO_SMALL;
   }
   for (unsigned i = 0; i < kmt.listed; i++) {
      arg->pAdapters[i].hAdapter = LISTED_HANDLE(i);
      arg->pAdapters[i].AdapterLuid = kmt.listed_luid[i];
      arg->pAdapters[i].NumOfSources = 1;
      kmt.listed_open[i]++;
   }
   arg->NumAdapters = kmt.listed;
   return STATUS_SUCCESS;
}

NTSTATUS APIENTRY
mock_OpenAdapterFromLuid(D3DKMT_OPENADAPTERFROMLUID *arg)
{
   if (arg->AdapterLuid.LowPart != kmt.luid.LowPart || arg->AdapterLuid.HighPart != kmt.luid.HighPart)
      return STATUS_INVALID_PARAMETER;
   kmt.opens++;
   arg->hAdapter = KNOWN_ADAPTER;
   return STATUS_SUCCESS;
}

NTSTATUS APIENTRY
mock_QueryAdapterInfo(const D3DKMT_QUERYADAPTERINFO *arg)
{
   kmt.queries++;
   const int listed = listed_index(arg->hAdapter);
   if (arg->hAdapter != KNOWN_ADAPTER && (listed < 0 || kmt.listed_open[listed] <= 0)) {
      kmt.bad_handle++;
      return STATUS_INVALID_PARAMETER;
   }
   switch (arg->Type) {
   case KMTQAITYPE_PHYSICALADAPTERDEVICEIDS: {
      D3DKMT_QUERY_DEVICE_IDS *q = arg->pPrivateDriverData;
      if (arg->PrivateDriverDataSize != sizeof(*q))
         return STATUS_INVALID_PARAMETER;
      if (q->PhysicalAdapterIndex != 0) {
         kmt.bad_index++;
         return STATUS_INVALID_PARAMETER;
      }
      if (listed >= 0 ? kmt.listed_ids_fail[listed] : kmt.ids_fail)
         return STATUS_NOT_SUPPORTED;
      q->DeviceIds = listed >= 0 ? kmt.listed_ids[listed] : kmt.ids;
      return STATUS_SUCCESS;
   }
   case KMTQAITYPE_GETSEGMENTSIZE: {
      D3DKMT_SEGMENTSIZEINFO *s = arg->pPrivateDriverData;
      s->DedicatedVideoMemorySize = 512ull << 20;
      s->DedicatedSystemMemorySize = 0;
      s->SharedSystemMemorySize = 8ull << 30;
      return STATUS_SUCCESS;
   }
   case KMTQAITYPE_ADAPTERTYPE: {
      D3DKMT_ADAPTERTYPE *t = arg->pPrivateDriverData;
      t->Value = 0;
      t->RenderSupported = 1;
      t->SoftwareDevice = kmt.software;
      return STATUS_SUCCESS;
   }
   default:
      return STATUS_NOT_SUPPORTED;
   }
}

NTSTATUS APIENTRY
mock_CloseAdapter(const D3DKMT_CLOSEADAPTER *arg)
{
   const int listed = listed_index(arg->hAdapter);
   if (listed >= 0 && kmt.listed_open[listed] > 0)
      kmt.listed_open[listed]--;
   else if (arg->hAdapter != KNOWN_ADAPTER)
      kmt.bad_handle++;
   kmt.closes++;
   return STATUS_SUCCESS;
}

/* ---- the mock DXGI enumeration ----------------------------------------- */

enum dxgi_mode { DXGI_FAILS, DXGI_EMPTY, DXGI_ONE_ADAPTER };
static enum dxgi_mode dxgi_mode;
static int dxgi_calls;
static int dxgi_object;

VkResult
vk_dxgi_adapter_foreach(vk_dxgi_adapter_cb func, void *user_data)
{
   dxgi_calls++;
   switch (dxgi_mode) {
   case DXGI_FAILS:
      return VK_ERROR_INITIALIZATION_FAILED; /* CreateDXGIFactory2 failed */
   case DXGI_EMPTY:
      return VK_SUCCESS;
   case DXGI_ONE_ADAPTER: {
      struct vk_dx_adapter_info info = {0};
      info.adapter_luid.LowPart = 0x777;
      info.vendor_id = 0x1002;
      info.device_id = 0x1234;
      info.physical_adapter_index = 3;
      return func(&info, &dxgi_object, user_data);
   }
   }
   return VK_ERROR_UNKNOWN;
}

#ifdef DX_ADAPTERS_BASELINE
/* Before BD-331: the bound LUID did not exist and DXGI listed the adapters. */
VkResult
vk_dx_adapter_foreach(const LUID *bound_luid, vk_dxgi_adapter_cb func, void *user_data)
{
   (void)bound_luid;
   return vk_dxgi_adapter_foreach(func, user_data);
}

/* Before the radv_bc250_present fix: the board probe of an unbound instance listed the adapters through DXGI. */
VkResult
vk_d3dkmt_adapter_foreach(vk_dxgi_adapter_cb func, void *user_data)
{
   return vk_dxgi_adapter_foreach(func, user_data);
}
#endif

/* ---- the callback ------------------------------------------------------ */

static struct {
   int calls;
   struct vk_dx_adapter_info last;
   void *last_adapter;
   VkResult answer;
} cb;

static VkResult
record(const struct vk_dx_adapter_info *info, void *adapter, void *user_data)
{
   (void)user_data;
   cb.calls++;
   cb.last = *info;
   cb.last_adapter = adapter;
   return cb.answer;
}

/* ---- cases ------------------------------------------------------------- */

static int failures;

#define CHECK(cond)                                                                                \
   do {                                                                                            \
      if (!(cond)) {                                                                               \
         printf("  FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                                 \
         failures++;                                                                               \
      }                                                                                            \
   } while (0)

static const LUID host_luid = {.LowPart = 0x0001a2b3, .HighPart = 0x7};

static void
reset(enum dxgi_mode mode)
{
   memset(&kmt, 0, sizeof(kmt));
   memset(&cb, 0, sizeof(cb));
   log_text[0] = 0;
   dxgi_mode = mode;
   dxgi_calls = 0;
   kmt.luid = host_luid;
   kmt.ids.VendorID = 0x1002;
   kmt.ids.DeviceID = 0x13fe;
   kmt.ids.SubVendorID = 0x1849;
   kmt.ids.SubSystemID = 0x5a1b;
   kmt.ids.RevisionID = 0xc1;
   cb.answer = VK_SUCCESS;
}

static void
expect_bound_adapter(void)
{
   CHECK(cb.calls == 1);
   CHECK(cb.last.adapter_luid.LowPart == host_luid.LowPart && cb.last.adapter_luid.HighPart == host_luid.HighPart);
   CHECK(cb.last.vendor_id == 0x1002 && cb.last.device_id == 0x13fe);
   CHECK(cb.last.subsys_id == 0x5a1b1849);
   CHECK(cb.last.revision == 0xc1);
   CHECK(cb.last.physical_adapter_index == 0);
   CHECK(cb.last.shared_system_memory == (8ull << 30) && cb.last.dedicated_video_memory == (512ull << 20));
   CHECK(!cb.last.is_warp);
   CHECK(cb.last_adapter == NULL);
   CHECK(dxgi_calls == 0);
   CHECK(kmt.opens == 1 && kmt.closes == 1 && kmt.bad_index == 0 && kmt.bad_handle == 0);
}

static void
bound_dxgi_fails(void)
{
   reset(DXGI_FAILS);
   VkResult r = vk_dx_adapter_foreach(&host_luid, record, NULL);
   CHECK(r == VK_SUCCESS);
   expect_bound_adapter();
}

static void
bound_dxgi_empty(void)
{
   reset(DXGI_EMPTY);
   VkResult r = vk_dx_adapter_foreach(&host_luid, record, NULL);
   CHECK(r == VK_SUCCESS);
   expect_bound_adapter();
}

static void
bound_dxgi_lists_other(void)
{
   /* DXGI would list another adapter: a bound instance never sees it. */
   reset(DXGI_ONE_ADAPTER);
   VkResult r = vk_dx_adapter_foreach(&host_luid, record, NULL);
   CHECK(r == VK_SUCCESS);
   expect_bound_adapter();
}

static void
bound_other_vendor_is_passed_on(void)
{
   /* The vendor decision belongs to the driver's try_create_for_dx. */
   reset(DXGI_FAILS);
   kmt.ids.VendorID = 0x8086;
   VkResult r = vk_dx_adapter_foreach(&host_luid, record, NULL);
   CHECK(r == VK_SUCCESS);
   CHECK(cb.calls == 1 && cb.last.vendor_id == 0x8086);
   CHECK(dxgi_calls == 0);
}

static void
bound_unknown_luid(void)
{
   reset(DXGI_ONE_ADAPTER);
   const LUID other = {.LowPart = 0x99, .HighPart = 0};
   VkResult r = vk_dx_adapter_foreach(&other, record, NULL);
   CHECK(r == VK_ERROR_INITIALIZATION_FAILED);
   CHECK(cb.calls == 0);
   CHECK(dxgi_calls == 0);
   CHECK(kmt.opens == 0 && kmt.closes == 0);
   CHECK(strstr(log_text, "0x00000000:0x00000099") && strstr(log_text, "OpenAdapterFromLuid 0xc000000d"));
}

static void
bound_no_device_ids(void)
{
   reset(DXGI_EMPTY);
   kmt.ids_fail = true;
   VkResult r = vk_dx_adapter_foreach(&host_luid, record, NULL);
   CHECK(r == VK_ERROR_INITIALIZATION_FAILED);
   CHECK(cb.calls == 0);
   CHECK(kmt.opens == 1 && kmt.closes == 1);
   CHECK(strstr(log_text, "no PCI ids 0xc00000bb") != NULL);
}

static void
bound_software_adapter(void)
{
   reset(DXGI_FAILS);
   kmt.software = true;
   VkResult r = vk_dx_adapter_foreach(&host_luid, record, NULL);
   CHECK(r == VK_SUCCESS);
   CHECK(cb.calls == 1 && cb.last.is_warp);
}

static void
bound_callback_error_is_returned(void)
{
   reset(DXGI_FAILS);
   cb.answer = VK_ERROR_OUT_OF_HOST_MEMORY;
   VkResult r = vk_dx_adapter_foreach(&host_luid, record, NULL);
   CHECK(r == VK_ERROR_OUT_OF_HOST_MEMORY);
   CHECK(kmt.opens == 1 && kmt.closes == 1);
}

static void
unbound_dxgi_fails(void)
{
   /* A plain Vulkan application keeps the DXGI enumeration and its failure. */
   reset(DXGI_FAILS);
   VkResult r = vk_dx_adapter_foreach(NULL, record, NULL);
   CHECK(r == VK_ERROR_INITIALIZATION_FAILED);
   CHECK(dxgi_calls == 1 && cb.calls == 0 && kmt.opens == 0);
}

static void
unbound_dxgi_lists(void)
{
   reset(DXGI_ONE_ADAPTER);
   VkResult r = vk_dx_adapter_foreach(NULL, record, NULL);
   CHECK(r == VK_SUCCESS);
   CHECK(dxgi_calls == 1 && cb.calls == 1 && cb.last_adapter == &dxgi_object);
   CHECK(cb.last.adapter_luid.LowPart == 0x777 && cb.last.physical_adapter_index == 3);
   CHECK(kmt.opens == 0);
}

/* ---- the D3DKMT enumeration (radv_bc250_present of an unbound instance) -- */

static unsigned bc250_seen;

static VkResult
probe_bc250(const struct vk_dx_adapter_info *info, void *adapter, void *user_data)
{
   (void)user_data;
   record(info, adapter, NULL);
   if (info->vendor_id == 0x1002 && (info->device_id == 0x13fe || info->device_id == 0x143f))
      bc250_seen++;
   return cb.answer;
}

static void
list_two(void)
{
   kmt.enum_mode = ENUM_LISTS;
   kmt.listed = 2;
   kmt.listed_luid[0] = (LUID){.LowPart = 0x51, .HighPart = 0};
   kmt.listed_ids[0] = (D3DKMT_DEVICE_IDS){.VendorID = 0x8086, .DeviceID = 0x4680};
   kmt.listed_luid[1] = host_luid;
   kmt.listed_ids[1] = (D3DKMT_DEVICE_IDS){.VendorID = 0x1002, .DeviceID = 0x13fe, .RevisionID = 0xc1};
   bc250_seen = 0;
}

static bool
all_listed_closed(void)
{
   for (unsigned i = 0; i < LISTED_MAX; i++) {
      if (kmt.listed_open[i])
         return false;
   }
   return kmt.bad_handle == 0;
}

static void
kmt_enum_finds_board_dxgi_fails(void)
{
   /* DXGI fails in this process: the probe still finds the board, and never asks DXGI. */
   reset(DXGI_FAILS);
   list_two();
   VkResult r = vk_d3dkmt_adapter_foreach(probe_bc250, NULL);
   CHECK(r == VK_SUCCESS);
   CHECK(bc250_seen == 1 && cb.calls == 2);
   CHECK(cb.last.adapter_luid.LowPart == host_luid.LowPart && cb.last.physical_adapter_index == 0);
   CHECK(cb.last_adapter == NULL);
   CHECK(dxgi_calls == 0 && all_listed_closed() && kmt.closes == 2);
}

static void
kmt_enum_finds_board_dxgi_lists_other(void)
{
   reset(DXGI_ONE_ADAPTER);
   list_two();
   VkResult r = vk_d3dkmt_adapter_foreach(probe_bc250, NULL);
   CHECK(r == VK_SUCCESS && bc250_seen == 1 && dxgi_calls == 0 && all_listed_closed());
}

static void
kmt_enum_fails(void)
{
   reset(DXGI_ONE_ADAPTER);
   list_two();
   kmt.enum_mode = ENUM_FAILS;
   VkResult r = vk_d3dkmt_adapter_foreach(probe_bc250, NULL);
   CHECK(r == VK_ERROR_INITIALIZATION_FAILED);
   CHECK(cb.calls == 0 && dxgi_calls == 0 && kmt.closes == 0);
   CHECK(strstr(log_text, "EnumAdapters2 0xc000000d") != NULL);
}

static void
kmt_enum_empty(void)
{
   reset(DXGI_ONE_ADAPTER);
   kmt.enum_mode = ENUM_LISTS;
   VkResult r = vk_d3dkmt_adapter_foreach(probe_bc250, NULL);
   CHECK(r == VK_SUCCESS && cb.calls == 0 && dxgi_calls == 0 && kmt.closes == 0);
}

static void
kmt_enum_skips_adapter_without_ids(void)
{
   /* An adapter without PCI ids is not offered, and its handle is closed. */
   reset(DXGI_FAILS);
   list_two();
   kmt.listed_ids_fail[0] = true;
   VkResult r = vk_d3dkmt_adapter_foreach(probe_bc250, NULL);
   CHECK(r == VK_SUCCESS && cb.calls == 1 && bc250_seen == 1);
   CHECK(all_listed_closed() && kmt.closes == 2 && dxgi_calls == 0);
}

static void
kmt_enum_stop_closes_rest(void)
{
   /* The callback stops the walk at the first adapter: every listed handle is still closed. */
   reset(DXGI_FAILS);
   list_two();
   cb.answer = VK_ERROR_OUT_OF_HOST_MEMORY;
   VkResult r = vk_d3dkmt_adapter_foreach(probe_bc250, NULL);
   CHECK(r == VK_ERROR_OUT_OF_HOST_MEMORY && cb.calls == 1);
   CHECK(all_listed_closed() && kmt.closes == 2);
}

static void
kmt_enum_grows_once(void)
{
   /* An adapter arrives between the count and the list: one retry, then the list. */
   reset(DXGI_FAILS);
   list_two();
   kmt.enum_mode = ENUM_GROWS_ONCE;
   VkResult r = vk_d3dkmt_adapter_foreach(probe_bc250, NULL);
   CHECK(r == VK_SUCCESS && bc250_seen == 1 && kmt.enum_calls == 4);
   CHECK(all_listed_closed() && dxgi_calls == 0);
}

int
main(void)
{
   static const struct {
      const char *name;
      void (*run)(void);
   } cases[] = {
      {"bound_dxgi_fails", bound_dxgi_fails},
      {"bound_dxgi_empty", bound_dxgi_empty},
      {"bound_dxgi_lists_other", bound_dxgi_lists_other},
      {"bound_other_vendor_is_passed_on", bound_other_vendor_is_passed_on},
      {"bound_unknown_luid", bound_unknown_luid},
      {"bound_no_device_ids", bound_no_device_ids},
      {"bound_software_adapter", bound_software_adapter},
      {"bound_callback_error_is_returned", bound_callback_error_is_returned},
      {"unbound_dxgi_fails", unbound_dxgi_fails},
      {"unbound_dxgi_lists", unbound_dxgi_lists},
      {"kmt_enum_finds_board_dxgi_fails", kmt_enum_finds_board_dxgi_fails},
      {"kmt_enum_finds_board_dxgi_lists_other", kmt_enum_finds_board_dxgi_lists_other},
      {"kmt_enum_fails", kmt_enum_fails},
      {"kmt_enum_empty", kmt_enum_empty},
      {"kmt_enum_skips_adapter_without_ids", kmt_enum_skips_adapter_without_ids},
      {"kmt_enum_stop_closes_rest", kmt_enum_stop_closes_rest},
      {"kmt_enum_grows_once", kmt_enum_grows_once},
   };
   int failed_cases = 0;
   for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
      int before = failures;
      cases[i].run();
      bool ok = failures == before;
      failed_cases += !ok;
      printf("%s %s\n", ok ? "PASS" : "FAIL", cases[i].name);
   }
   printf("%d of %d cases failed\n", failed_cases, (int)(sizeof(cases) / sizeof(cases[0])));
   return failed_cases ? 1 : 0;
}
