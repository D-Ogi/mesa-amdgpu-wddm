/* Copyright (c) 2026 D-Ogi */
/* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
 *
 * Host test of vk_wddm2_call_timing.c (BD-226): the threshold, the line and
 * the limit of lines per second. The counter values are inputs, not
 * measurements. run_wddm_call_timing.py also renders the dispatch table
 * generator and compiles its output, so every table entry is a timed thunk.
 */
#include <stdio.h>
#include <string.h>

#include "vk_wddm2_call_timing.h"

static int failures;

#define CHECK(cond)                                                                                \
   do {                                                                                            \
      if (!(cond)) {                                                                               \
         printf("  FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                                 \
         failures++;                                                                               \
      }                                                                                            \
   } while (0)

#define FREQ 10000000ll /* 10 MHz, the counter of the lab's Windows */

static void
threshold(void)
{
   CHECK(!vk_wddm2_call_is_slow(FREQ / 100 - 1, FREQ)); /* 9.9999 ms */
   CHECK(vk_wddm2_call_is_slow(FREQ / 100, FREQ));      /* 10 ms */
   CHECK(vk_wddm2_call_is_slow(FREQ, FREQ));
   CHECK(!vk_wddm2_call_is_slow(FREQ, 0));               /* no frequency, no line */
   CHECK(!vk_wddm2_call_is_slow(0, FREQ));
}

static void
line(void)
{
   const struct vk_wddm2_slow_call call = {
      .call = "Lock2",
      .call_class = "map",
      .start_qpc = 1839291698,
      .ticks = 9876543, /* 987.6543 ms */
      .frequency = FREQ,
      .tid = 7820,
      .status = (int32_t)0xC00002B6,
   };
   char text[256];
   int n = vk_wddm2_format_slow_call(text, sizeof(text), &call, 0);
   CHECK(n > 0 && (size_t)n == strlen(text));
   CHECK(!strcmp(text, "amdgpu_wddm_radv wddm-call: qpc=1839291698 tid=7820 class=map call=D3DKMTLock2 ms=987.6 "
                       "status=0xc00002b6\n"));
   n = vk_wddm2_format_slow_call(text, sizeof(text), &call, 3);
   CHECK(n > 0 && strstr(text, " status=0xc00002b6 suppressed=3\n") != NULL);
   char small[16];
   n = vk_wddm2_format_slow_call(small, sizeof(small), &call, 3);
   CHECK(n > (int)sizeof(small) && strlen(small) == sizeof(small) - 1); /* truncated, terminated */
}

static void
switch_(void)
{
   /* No variable: the flavour decides. */
   CHECK(vk_wddm2_call_timing_wanted(NULL, true));
   CHECK(!vk_wddm2_call_timing_wanted(NULL, false));
   /* "0" and "1" decide in both flavours. */
   CHECK(!vk_wddm2_call_timing_wanted("0", true));
   CHECK(vk_wddm2_call_timing_wanted("1", false));
   CHECK(vk_wddm2_call_timing_wanted("1", true));
   CHECK(!vk_wddm2_call_timing_wanted("0", false));
   /* Another value does not turn the release flavour on or the lab flavour off. */
   CHECK(!vk_wddm2_call_timing_wanted("", false));
   CHECK(!vk_wddm2_call_timing_wanted("yes", false));
   CHECK(vk_wddm2_call_timing_wanted("10", true));
   CHECK(vk_wddm2_call_timing_wanted("off", true));
}

static void
limit(void)
{
   struct vk_wddm2_slow_call_limiter limiter = {0};
   uint32_t suppressed = 99;
   const int64_t t0 = 5 * FREQ;
   int admitted = 0;
   for (int i = 0; i < VK_WDDM2_SLOW_CALL_LINES_PER_SECOND + 5; i++)
      admitted += vk_wddm2_slow_call_admit(&limiter, t0 + i, FREQ, &suppressed);
   CHECK(admitted == VK_WDDM2_SLOW_CALL_LINES_PER_SECOND);
   CHECK(limiter.suppressed == 5);
   /* Still inside the same second: refused. */
   CHECK(!vk_wddm2_slow_call_admit(&limiter, t0 + FREQ - 1, FREQ, &suppressed));
   CHECK(limiter.suppressed == 6);
   /* The next second: admitted, and the line counts the six lines left out. */
   CHECK(vk_wddm2_slow_call_admit(&limiter, t0 + FREQ, FREQ, &suppressed));
   CHECK(suppressed == 6 && limiter.suppressed == 0);
   CHECK(vk_wddm2_slow_call_admit(&limiter, t0 + FREQ + 1, FREQ, &suppressed));
   CHECK(suppressed == 0);
   /* A counter that goes back (another thread's start value) opens a new window. */
   CHECK(vk_wddm2_slow_call_admit(&limiter, t0, FREQ, &suppressed));
}

int
main(void)
{
   static const struct {
      const char *name;
      void (*run)(void);
   } cases[] = {
      {"threshold", threshold},
      {"line", line},
      {"limit", limit},
      {"switch", switch_},
   };
   int failed = 0;
   for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
      int before = failures;
      cases[i].run();
      failed += failures != before;
      printf("%s %s\n", failures == before ? "PASS" : "FAIL", cases[i].name);
   }
   printf("%d of %d cases failed\n", failed, (int)(sizeof(cases) / sizeof(cases[0])));
   return failed ? 1 : 0;
}
