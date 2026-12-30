/* Copyright (c) 2026 D-Ogi */
/* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
 *
 * Timing of the D3DKMT calls of the WDDM2 dispatch table (BD-226).
 * vk_wddm2_call_timing.h describes the line.
 */
#include "vk_wddm2_call_timing.h"

#include <inttypes.h>
#include <stdio.h>
#include <string.h>

#include "c11/threads.h"
#include "util/amdgpu_wddm_stdio.h"
#include "util/u_call_once.h"

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif

bool
vk_wddm2_call_timing_wanted(const char *env_value, bool lab_flavour)
{
   if (env_value && !strcmp(env_value, "0"))
      return false;
   if (env_value && !strcmp(env_value, "1"))
      return true;
   return lab_flavour;
}

bool
vk_wddm2_call_is_slow(int64_t ticks, int64_t frequency)
{
   return frequency > 0 && ticks * 1000 >= (int64_t)VK_WDDM2_SLOW_CALL_MS * frequency;
}

bool
vk_wddm2_slow_call_admit(struct vk_wddm2_slow_call_limiter *limiter, int64_t now_qpc, int64_t frequency,
                         uint32_t *suppressed)
{
   if (now_qpc - limiter->window_start >= frequency || now_qpc < limiter->window_start) {
      limiter->window_start = now_qpc;
      limiter->lines = 0;
   }
   if (limiter->lines >= VK_WDDM2_SLOW_CALL_LINES_PER_SECOND) {
      limiter->suppressed++;
      return false;
   }
   limiter->lines++;
   *suppressed = limiter->suppressed;
   limiter->suppressed = 0;
   return true;
}

int
vk_wddm2_format_slow_call(char *buffer, size_t size, const struct vk_wddm2_slow_call *call, uint32_t suppressed)
{
   const int64_t tenths = call->frequency > 0 ? call->ticks * 10000 / call->frequency : 0;
   int length = snprintf(buffer, size,
                         "amdgpu_wddm_radv wddm-call: qpc=%" PRId64 " tid=%" PRIu32 " class=%s call=D3DKMT%s "
                         "ms=%" PRId64 ".%" PRId64 " status=0x%08" PRIx32,
                         call->start_qpc, call->tid, call->call_class, call->call, tenths / 10, tenths % 10,
                         (uint32_t)call->status);
   if (length >= 0 && (size_t)length < size && suppressed)
      length += snprintf(buffer + length, size - (size_t)length, " suppressed=%" PRIu32, suppressed);
   if (length >= 0 && (size_t)length < size)
      length += snprintf(buffer + length, size - (size_t)length, "\n");
   return length;
}

#ifdef _WIN32
static mtx_t limiter_lock;
static struct vk_wddm2_slow_call_limiter limiter;
static int64_t qpc_frequency;
static util_once_flag timing_once = UTIL_ONCE_FLAG_INIT;

bool
vk_wddm2_call_timing_enabled(void)
{
#ifdef AMDGPU_WDDM_LAB_FLAVOUR
   const bool lab_flavour = true;
#else
   const bool lab_flavour = false;
#endif
   /* GetEnvironmentVariableA, not getenv: the CRT marks getenv deprecated. */
   char buffer[8];
   const DWORD length = GetEnvironmentVariableA(VK_WDDM2_CALL_TIMING_ENV, buffer, sizeof(buffer));
   const char *value = length > 0 && length < sizeof(buffer) ? buffer : NULL;
   const bool on = vk_wddm2_call_timing_wanted(value, lab_flavour);
   if (on)
      amdgpu_wddm_log("amdgpu_wddm_radv wddm-call: timing on (%s), lines for calls of %d ms or more\n",
                      value && !strcmp(value, "1") ? VK_WDDM2_CALL_TIMING_ENV "=1" : "lab flavour",
                      VK_WDDM2_SLOW_CALL_MS);
   return on;
}

static void
timing_init(void)
{
   LARGE_INTEGER frequency;
   QueryPerformanceFrequency(&frequency);
   qpc_frequency = frequency.QuadPart;
   mtx_init(&limiter_lock, mtx_plain);
}

void
vk_wddm2_call_timing_end(const char *call, const char *call_class, int64_t start_qpc, int64_t end_qpc,
                         int32_t status)
{
   util_call_once(&timing_once, timing_init);
   const int64_t ticks = end_qpc - start_qpc;
   if (!vk_wddm2_call_is_slow(ticks, qpc_frequency))
      return;

   uint32_t suppressed = 0;
   mtx_lock(&limiter_lock);
   const bool admitted = vk_wddm2_slow_call_admit(&limiter, end_qpc, qpc_frequency, &suppressed);
   mtx_unlock(&limiter_lock);
   if (!admitted)
      return;

   const struct vk_wddm2_slow_call slow = {
      .call = call,
      .call_class = call_class,
      .start_qpc = start_qpc,
      .ticks = ticks,
      .frequency = qpc_frequency,
      .tid = GetCurrentThreadId(),
      .status = status,
   };
   char line[256];
   if (vk_wddm2_format_slow_call(line, sizeof(line), &slow, suppressed) > 0)
      amdgpu_wddm_log("%s", line);
}
#else
bool
vk_wddm2_call_timing_enabled(void)
{
   return false;
}

void
vk_wddm2_call_timing_end(const char *call, const char *call_class, int64_t start_qpc, int64_t end_qpc,
                         int32_t status)
{
   (void)call;
   (void)call_class;
   (void)start_qpc;
   (void)end_qpc;
   (void)status;
}
#endif
