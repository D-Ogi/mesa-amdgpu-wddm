/* Copyright (c) 2026 D-Ogi */
/* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
 *
 * Timing of the D3DKMT calls of the WDDM2 dispatch table (BD-226).
 *
 * When the timing is on, every entry of vk_wddm2_dispatch_table is a thunk
 * that reads the performance counter before and after the kernel call. When
 * it is off, the table holds the kernel functions themselves: no thunk and no
 * counter read. The switch is read once, when the table is built. A call of
 * VK_WDDM2_SLOW_CALL_MS or more writes one line to the amdgpu-wddm log with
 * the counter value at the start of the call, the thread, the class and the
 * name of the call, its duration and its status. A stall of a thread inside
 * the driver can so be put on the clock and given a cause. The lines are
 * limited per second; the next line counts the lines left out.
 */
#ifndef VK_WDDM2_CALL_TIMING_H
#define VK_WDDM2_CALL_TIMING_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* The switch: "0" turns the timing off, "1" turns it on. Without the
 * variable, or with another value, the lab flavour times the calls and the
 * release flavour does not. */
#define VK_WDDM2_CALL_TIMING_ENV "AMDGPU_WDDM_CALL_TIMING"

#define VK_WDDM2_SLOW_CALL_MS 10
/* At most this many lines in one second of the performance counter. */
#define VK_WDDM2_SLOW_CALL_LINES_PER_SECOND 20

struct vk_wddm2_slow_call {
   const char *call;       /* the D3DKMT function without its prefix, for example "Lock2" */
   const char *call_class; /* query, adapter, allocation, va, residency, map, submit, sync, wait */
   int64_t start_qpc;
   int64_t ticks;          /* duration in performance counter ticks */
   int64_t frequency;      /* performance counter ticks per second */
   uint32_t tid;
   int32_t status;         /* NTSTATUS */
};

struct vk_wddm2_slow_call_limiter {
   int64_t window_start;
   uint32_t lines;
   uint32_t suppressed;
};

/* The decision of the switch for the value of VK_WDDM2_CALL_TIMING_ENV
 * (NULL when it is not set) in a build of the given flavour. */
bool vk_wddm2_call_timing_wanted(const char *env_value, bool lab_flavour);

/* Reads the switch for this process and, when the timing is on, writes one
 * line that says so and why. The dispatch table calls it once. */
bool vk_wddm2_call_timing_enabled(void);

/* True when a call of ticks at frequency is slow enough to report. */
bool vk_wddm2_call_is_slow(int64_t ticks, int64_t frequency);

/* Decides whether the call that ends at now_qpc gets a line. When it does,
 * *suppressed is the number of lines left out since the last line. */
bool vk_wddm2_slow_call_admit(struct vk_wddm2_slow_call_limiter *limiter, int64_t now_qpc, int64_t frequency,
                              uint32_t *suppressed);

/* Writes the line of one slow call; returns what snprintf returns. */
int vk_wddm2_format_slow_call(char *buffer, size_t size, const struct vk_wddm2_slow_call *call, uint32_t suppressed);

/* The dispatch table's thunks call this after each kernel call. */
void vk_wddm2_call_timing_end(const char *call, const char *call_class, int64_t start_qpc, int64_t end_qpc,
                              int32_t status);

#ifdef __cplusplus
}
#endif

#endif /* VK_WDDM2_CALL_TIMING_H */
