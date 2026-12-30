/*
 * Copyright © 2016 Red Hat.
 * Copyright © 2016 Bas Nieuwenhuizen
 * based on amdgpu winsys.
 * Copyright © 2011 Marek Olšák <maraeo@gmail.com>
 * Copyright © 2015 Advanced Micro Devices, Inc.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a
 * copy of this software and associated documentation files (the "Software"),
 * to deal in the Software without restriction, including without limitation
 * the rights to use, copy, modify, merge, publish, distribute, sublicense,
 * and/or sell copies of the Software, and to permit persons to whom the
 * Software is furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice (including the next
 * paragraph) shall be included in all copies or substantial portions of the
 * Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL
 * THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
 * FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS
 * IN THE SOFTWARE.
 */
/* Copyright (c) 2026 D-Ogi */
/* SPDX-License-Identifier: MIT AND PolyForm-Noncommercial-1.0.0 */

#ifndef RADV_WDDM2_WINSYS_H
#define RADV_WDDM2_WINSYS_H

#include "util/list.h"
#include "util/u_atomic.h"
#include "util/bc250_host_bootstrap.h"
#include "util/simple_mtx.h"
#include "util/vma.h"
#include "vk_wddm2_dispatch_table.h"
#include "ac_gpu_info.h"
#include "radv_winsys_bo.h"
#include "radv_radeon_winsys.h"
#include "vk_sync_binary.h"

struct vk_sync_type;

/* The witness's BO classes (radv_wddm2_bo.c), from the creation priority and flags. */
#define RADV_WDDM2_BO_CLASSES 8
/* In-flight destroys the witness logs one by one, with their stacks. */
#define RADV_WDDM2_WITNESS_LINES 64

/* deferred.assume_used and deferred.assume_refused exist (BD-200): the host tests read them. */
#define RADV_WDDM2_HAS_ASSUME_COUNTS 1

/* Bounded userspace reuse cache for transient internal WDDM2 BOs.
 * Keep conservative 32-bit WoW64 limits so persistent Lock2 CPU mappings never starve 2-4 GiB user VA. */
#define RADV_WDDM2_BO_CACHE_MIN_SHIFT 12u
#if defined(_WIN64) || INTPTR_MAX == INT64_MAX
#define RADV_WDDM2_BO_CACHE_MAX_SHIFT 22u
#define RADV_WDDM2_BO_CACHE_MAX_BYTES (96ull << 20)
#define RADV_WDDM2_BO_CACHE_MAX_COUNT 192u
#define RADV_WDDM2_BO_CACHE_MAX_AGE_NS 8000000000ull
#else
#define RADV_WDDM2_BO_CACHE_MAX_SHIFT 21u
#define RADV_WDDM2_BO_CACHE_MAX_BYTES (32ull << 20)
#define RADV_WDDM2_BO_CACHE_MAX_COUNT 64u
#define RADV_WDDM2_BO_CACHE_MAX_AGE_NS 2000000000ull
#endif
#define RADV_WDDM2_BO_CACHE_BUCKETS   (RADV_WDDM2_BO_CACHE_MAX_SHIFT - RADV_WDDM2_BO_CACHE_MIN_SHIFT + 1u)
#define RADV_WDDM2_BO_CACHE_MAX_WAITS 4u
#define RADV_WDDM2_BO_CACHE_TRIM_INTERVAL_NS 1000000000ull
#define RADV_WDDM2_SUBMIT_DRAIN_MAX_BOS 4u
#define RADV_WDDM2_SUBMIT_DRAIN_MAX_CACHE_PURGES 4u
#define RADV_WDDM2_SUBMIT_DRAIN_PRESSURE_BYTES (128ull << 20)
#define RADV_WDDM2_SUBMIT_DRAIN_PRESSURE_VA_BYTES (256ull << 20)

struct radv_wddm2_winsys {
   struct radeon_winsys base;

   /* Live physical BO bytes, partitioned like the amdgpu winsys. */
   uint64_t allocated_vram;
   uint64_t allocated_vram_vis;
   uint64_t allocated_gtt;

   /* BD-226: the last placement answer of radv_wddm2_cs_domain and when it was taken (os_time_get_nano).
    * Inside RADV_WDDM2_CS_DOMAIN_RECHECK_NS the answer is reused; after it, every caller that finds the
    * answer old queries the local budget, so threads that do so at the same time each query once. Atomic. */
   uint64_t cs_domain_checked_ns;
   uint32_t cs_domain_vram;
   /* BD-226: command buffer BOs that VRAM refused and GTT was asked for (radv_wddm2_bo_create_placed), and the
    * refused DestroyAllocation2 calls of a failed create, whose allocations stay on the refused list. Counts
    * only: the create that saw the refusal stops its own retries (struct radv_wddm2_create_outcome). Atomic. */
   uint64_t cs_vram_fallbacks;
   uint32_t create_cleanup_failures;

   uint32_t refcount;
   const void *cache_key;
   bool cache_hosted;
   struct bc250_host host;
   bool adapter_query;

   /* Atomic, sticky for this KMT device/host identity, never for another winsys.
    * Allocation entrypoints cannot return VK_ERROR_DEVICE_LOST, so the device
    * status hook consumes this observation independently of their VkResult. */
   int allocation_device_removed;

   struct radeon_info gpu_info;

   bool debug_all_bos;
   bool debug_log_bos;
   bool chain_ib;
   bool dump_ibs;
   bool bc250_trace_submits; /* optional hot-path diagnostic output */
   /* BD-096: the D3DDDI_MAKERESIDENT_FLAGS.Value of the MakeResident calls of this winsys, from the memory
    * overflow policy (radv_wddm2_mem_overflow.h), read once at winsys creation. The application's
    * allocations take the policy; the driver's own allocations (RADEON_FLAG_INTERNAL) keep MustSucceed. */
   unsigned make_resident_flags;
   unsigned make_resident_flags_internal;
   bool bc250; /* caps blob was ours; allocate/context/submit use the BC2* contract */
   bool bc250_multi_ib_submit; /* KMD advertises BC250_CAPS_F_MULTI_IB_SUBMIT (1..16 IBs in BC2S) */
   /* GFX11+ BC250/Phoenix: opt into BC250_S_NO_MEM_SYNC on BC2S submits when GL2_BYPASS and
    * writable 32-bit internal CPU upload BOs are routed to MTYPE_UC GTT and the ring runs an
    * IP-matching initial_preamble_cs (AC_BARRIER_INV_L2). */
   bool bc250_no_mem_sync;
   /* bc250 submission of several IBs: false (the default) writes IB2 calls into the gather
    * slot, true copies every IB into it (BC250_IB_NOCOPY=0, or BC250_IB_DWORDS set). */
   bool bc250_gather_copy;
   unsigned long bc250_ib_dwords_cap; /* BC250_IB_DWORDS, read once; 0 when unset */
   /* Submissions whose IB1 holds a copied IB although the IB2 calls are on. */
   uint64_t bc250_inline_submits;
   /* The submit path (radv_wddm2_cs.c), both read once at creation (radv_wddm2_bo_init_functions):
    * BC250_GATHER_SLOTS, the gather ring of each queue (4..BC250_GATHER_SLOTS_MAX, 16 by default),
    * and BC250_SUBMIT_COALESCE: merge the progress signal into the application's signal call of the
    * same submission, and leave out GPU waits the CPU already sees complete (both by default). */
   /* The host's copy of the knobs it decided, taken at creation; present is 0 without a policy. */
   struct bc250_host_policy_values bc250_policy;
   unsigned bc250_gather_slots;
   bool bc250_merge_signals;
   bool bc250_drop_waits;
   /* BC250_PROGRESS_FENCE (read with the knobs above): true ("gpu", the default) lets each queue's IB1
    * write its progress value with a RELEASE_MEM to the fence's FenceValueGPUVirtualAddress, so the
    * progress fence takes no kernel signal; false ("kernel") signals it through the kernel, as before.
    * A queue without a usable GPU address, or with BC250_IB_DWORDS set, uses the kernel for its life. */
   bool bc250_progress_gpu;
   /* Counters of the submit path for the periodic summary, since creation; atomic. */
   struct {
      uint64_t submits;           /* bc250 submissions with an IB */
      uint64_t progress_separate; /* progress signals in a call of their own */
      uint64_t progress_merged;   /* progress signals carried by the application's signal call */
      uint64_t progress_gpu;      /* progress values written by the IB1's RELEASE_MEM: no kernel signal */
      uint64_t kernel_queues;     /* queues bound with the GPU write asked for but signalled by the kernel */
      /* R6 (BD-201): repair signals of a published progress value whose submission or signal failed, and
       * those that could not be sent, which leave that value unproven for ever. */
      uint64_t progress_repairs, progress_repairs_failed;
      uint64_t signal_calls;      /* application signal calls (signal-only submissions too) */
      uint64_t signal_objects;    /* application fences in them */
      uint64_t wait_objects;      /* application waits handed to the winsys */
      uint64_t wait_dropped;      /* of them, complete on the CPU's read: no GPU wait */
      uint64_t wait_calls;        /* WaitForSynchronizationObjectFromGpu calls made */
      uint64_t wait_skipped;      /* calls left out, every wait of the submission being complete */
      uint64_t gather_busy;       /* gather slots whose job had not retired at their reuse (BD-254) */
      uint64_t gather_spares;     /* of them, the BO kept as a spare until its job retires */
      uint64_t gather_dropped;    /* of them, the BO released at once because the spares were full */
      uint64_t markers_submitted; /* annotated submissions dispatched via BC250_HOST_SubmitCommandEx (BD-506) */
      uint64_t markers_refused;   /* annotated submissions whose marker annotation was refused by R3 (BD-506) */
      /* BD-564: submissions above the IB_SIZE field sent as several IB1s, the parts of their plans (also the
       * parts after a part that the kernel refused), and those refused before the kernel saw a part: no
       * split at command buffer boundaries fits, the parts are more than the gather slots, or the gather BO
       * of a part could not be made. */
      uint64_t splits, split_parts, split_refused;
   } submit_stats;

   uint32_t adapter_h;
   LUID adapter_luid;
   uint32_t device_h;
   uint32_t paging_queue_h;
   uint32_t paging_fence_h;
   const volatile uint64_t *paging_fence_cpu_va;
   uint64_t paging_fence_target; /* atomic max paging fence pending GPU wait */

   /* Real zero backing for the low SMEM view, shared for the winsys lifetime. */
   struct {
      simple_mtx_t lock;
      struct radeon_winsys_bo *bo;
   } null_prt;
   /* R1-c: the three util_vma heaps and their mutex are gone with radv_wddm2_bo_va_alloc and _va_free.
    * Nothing called them: every range comes from the OS, through MapGpuVirtualAddress for an allocation
    * (a REPLAYABLE BO included, at the address the application asks for) or through
    * ReserveGpuVirtualAddress for a virtual BO. The RADV_WDDM2_*_HEAP_START constants stay: they are
    * the MinimumAddress and MaximumAddress of those calls. */

   struct radv_winsys_bo_list global_bo_list;
   struct radv_winsys_bo_log bo_log;
   /* Atomic count of live borrowed scan-out/primary BOs (BC250_HOST_IMPORT_PRIMARY). */
   uint32_t host_primary_count;

   /* Live borrowed scan-out/primary BOs keyed by (handle, monotonic primary_id) (BD-613).
    * Lets descriptor sets reference primaries by value without raw BO pointers or ABA reuse. */
   struct {
      simple_mtx_t lock;
      uint64_t next_id;
      struct {
         uint32_t handle;
         uint64_t primary_id;
      } *entries;
      uint32_t count;
      uint32_t cap;
   } active_primaries;

   /* Deferred destruction (radv_wddm2_bo.c): a destroyed BO keeps its allocation, its VA and its
    * residency until every queue's work that was in flight at the destroy has retired, as the amdgpu
    * kernel keeps a freed BO until its fences signal. BC250_DEFERRED_DESTROY=0 turns it off. All
    * fields below the lock are guarded by it; count is also read without it as a hint, enabled,
    * witness and cap_bytes are set once at creation. */
   struct {
      simple_mtx_t lock;
      bool enabled;
      /* The witness: destroys of BOs whose last submission had not retired, by class
       * (BC250_DEFERRED_WITNESS=0 turns it off). */
      bool witness;
      /* R7: a cap never forces a release; it only reports. Held bytes above this write a line, at most
       * one per doubling of cap_reports; nothing is waited for and nothing is released early. 0: no
       * cap, no line. */
      uint64_t cap_bytes;
      uint64_t cap_reports;      /* times the held bytes were found over the cap */
      uint64_t report_cap_reports;
      uint32_t next_serial;      /* the last tracker serial handed out */
      uint64_t released;         /* held BOs destroyed since the winsys was created */
      uint64_t oom_waits;        /* CPU waits for the oldest held range after a failed allocation */
      uint64_t sweeps;           /* create-time sweeps: an allocation or a VA reservation that failed */
      uint64_t destroys[RADV_WDDM2_BO_CLASSES];  /* the witness: every non-borrowed destroy */
      uint64_t held_by_class[RADV_WDDM2_BO_CLASSES];
      uint64_t in_flight[RADV_WDDM2_BO_CLASSES]; /* its last submission had not retired */
      uint64_t destroys_total, in_flight_total, in_flight_32bit, in_flight_bytes;
      uint64_t report_destroys, report_in_flight;
      uint32_t in_flight_logged; /* in-flight lines written, at most RADV_WDDM2_WITNESS_LINES */
      uint64_t stale_names;      /* BOs named by a submission after their destroy; atomic */
      uint32_t stale_logged;     /* atomic */
      /* Destroyed BO structs wait here, oldest first, before reuse: a stale pointer in a command
       * stream's BO set then names a BO struct, never freed memory. */
      simple_mtx_t pool_lock;
      struct list_head pool;
      uint32_t pool_count;
      struct list_head trackers; /* struct radv_wddm2_tracker: one per queue with a progress fence */
      /* BD-212: a queue that went while a value it published had not retired leaves its tracker
       * listed, with the fence and value page its queue keeps, until the value retires: a destroy in
       * between still records a wait for that work. abandoned counts them now (atomic, so a drain
       * point looks without the lock), reaped counts those released. */
      uint32_t abandoned;
      uint64_t reaped;
      struct list_head entries;  /* struct radv_wddm2_deferred_bo, oldest first */
      uint32_t count;            /* BOs held now */
      uint64_t bytes;            /* their size */
      /* R7/G4: the VA ranges those held BOs keep, and the ranges given up unfreed (R2/R5). */
      uint64_t held_va_bytes;
      uint64_t held_va_32bit;
      uint64_t leaked_va_bytes;
      uint64_t leaked_ranges;
      uint64_t total;            /* BOs deferred since the winsys was created */
      uint64_t total_bytes;
      uint64_t immediate;        /* destroys that found nothing in flight */
      uint64_t queued_held;      /* BD-200: buffer_destroy_queued BOs held for work in flight */
      uint64_t queued_unheld;    /* BD-200: of those, the ones with no entry, destroyed with flags 0 */
      uint32_t assume_refused;   /* BD-200: AssumeNotInUse destroys the host refused (then flags 0) */
      uint32_t assume_used;      /* BD-200: destroys the host took with AssumeNotInUse */
      uint32_t peak_count;
      uint64_t peak_bytes;
      uint64_t max_hold_ns;      /* longest time a BO was held */
      uint32_t report_count;     /* the next count, bytes or hold that prints a line */
      uint64_t report_bytes;
      uint64_t report_hold_ns;
      uint64_t report_total;     /* the next total that prints a progress line (a killed process prints no summary) */
      uint64_t retries;          /* allocations retried after waiting for held BOs */
      uint64_t borrowed;         /* host imports destroyed: the host's, never held or witnessed; atomic */
      /* BD-045: owned BOs whose CPU lock the host would not release at destroy. They keep the lock, the
       * VA, the allocation and the byte charge; the drain points retry them (radv_wddm2_bo.c). */
      struct list_head locked;   /* struct radv_wddm2_bo, through pool_link */
      uint32_t locked_count;     /* atomic */
      uint64_t locked_bytes;
      uint64_t locked_next_ns;   /* the next retry */
      uint64_t locked_interval_ns;
      uint64_t unlock_failed;    /* Unlock2 calls that failed; atomic */
      /* A FreeGpuVirtualAddress the host or the OS refused, of a range only this driver frees
       * (radv_wddm2_bo_owns_va). The range is still the ICD's, so the BO is kept whole, through
       * pool_link, and the drain points and teardown retry the free; teardown leaks and counts what is
       * still refused then (radv_wddm2_bo.c). va_refused_bytes is the address space those BOs still own. */
      struct list_head va_refused; /* struct radv_wddm2_bo, through pool_link */
      uint32_t va_refused_count;   /* atomic */
      uint64_t va_refused_bytes;
      uint64_t va_refused_total;   /* refusals seen, retries included */
      uint64_t va_refused_retries; /* destroys a retry made */
      uint64_t va_refused_next_ns; /* the next retry */
      /* R7: a DestroyAllocation2 the host or the OS refused. The allocation is still the ICD's, so it
       * is counted and the drain points and teardown retry it, through pool_link; nothing is ever
       * written down as "no allocations held". */
      struct list_head refused;  /* struct radv_wddm2_bo, through pool_link */
      uint32_t refused_count;    /* atomic */
      uint64_t refused_bytes;
      uint64_t refused_total;    /* refusals seen, retries included */
      uint64_t refused_retries;  /* DestroyAllocation2 calls a retry made */
      uint64_t refused_next_ns;  /* the next retry */
   } deferred;

   /* Bounded userspace BO reuse cache for transient internal BOs (CS, upload, scratch, fence).
    * Lock order: bo_cache.lock ALWAYS before deferred.lock; never call WDDM host ops under either lock. */
   struct {
      simple_mtx_t lock;
      struct list_head buckets[RADV_WDDM2_BO_CACHE_BUCKETS];
      uint32_t count;     /* atomic hint + authoritative under bo_cache.lock */
      uint64_t bytes;     /* under bo_cache.lock */
      int32_t disabled;   /* atomic: set if host does not support BC250_HOST_RETAG_ALLOCATION */
      uint64_t max_age_ns;
      uint64_t trim_interval_ns;
      uint64_t trim_next_ns;          /* atomic deadline for periodic age-trim in deferred_drain */
      uint64_t trim_gate_tick_ms;     /* atomic coarse GetTickCount64() pre-gate deadline */
      uint64_t trim_gate_for_next_ns; /* atomic trim_next_ns token guarded by trim_gate_tick_ms */
      uint64_t hits, misses, inserts, evictions, purges;
   } bo_cache;

   /* The periodic summary (radv_wddm2_bo.c): every BC250_DEFERRED_SUMMARY_S seconds (30 by default, 0
    * off) a submission writes the deferred-destroy and submit-path counters to the log, each line only
    * when its counters changed since the last one. next_ns is the deadline, 0 when off; atomic. */
   struct {
      simple_mtx_t lock;   /* the writer's: one summary at a time, and the snapshots below */
      uint64_t interval_ns;
      uint64_t next_ns;
      uint64_t gate_tick_ms;     /* atomic coarse GetTickCount64() pre-gate deadline */
      uint64_t gate_for_next_ns; /* atomic next_ns token guarded by gate_tick_ms */
      uint64_t start_ns;
      uint32_t lines;      /* summaries written */
      /* The counters of the last lines written, in the order radv_wddm2_bo.c collects them. */
      uint64_t deferred_snapshot[64];
      uint64_t submit_snapshot[24];
   } summary;

   /* BC250_DRAW_STATS=1: the RADV_DRAW_STATS counters of every command buffer ended since the winsys was
    * created (atomic), written as the draw: and sync: summary lines (radv_wddm2_bo.c); snapshot is the
    * last lines'. */
   struct {
      uint64_t totals[RADV_DRAW_STAT_COUNT];
      uint64_t snapshot[RADV_DRAW_STAT_COUNT];
   } draw_stats;

   struct vk_sync_binary_type sync_binary_type;
   const struct vk_sync_type *sync_types[3];
   /* A hosted winsys only: the sync types of a device whose queues the host binds. */
   struct vk_sync_binary_type bound_sync_binary_type;
   const struct vk_sync_type *bound_sync_types[3];
   struct {
      void *d3d12_device;
      void *d3d12_queue;
      /* BC-250 present route (radv_wddm2_wsi_route.h). The lock serialises the lazy creation of
       * the D3D12 device and queue; a zeroed SRWLOCK is a valid unlocked lock. */
      void *lock; /* SRWLOCK, kept as a pointer-sized field to stay free of windows.h here */
      int route;
      bool d3d12_tried;
      const char *d3d12_failure; /* why the D3D12 device or queue could not be made, or NULL */
   } wsi;
#ifdef AMDGPU_WDDM_LAB_FLAVOUR
   /* Lab-only (BD-613): once-per-site deduplication table for primary BOs touched via
    * radv_cs_add_buffer without a corresponding write mark. */
   struct {
      simple_mtx_t lock;
      const char *sites[64];
      uint32_t num_sites;
      uint32_t omitted_logged;
   } omitted_primaries;
#endif
};

static inline struct radv_wddm2_winsys *
radv_wddm2_winsys(struct radeon_winsys *base)
{
   return (struct radv_wddm2_winsys *)base;
}

/* Per-IP IB chaining policy for WDDM2 command streams (BD-577 + Perf Wave 2).
 * ws->chain_ib defaults to true (upstream removed RADV_DEBUG_NO_IB_CHAINING).
 * On BC-250, COMPUTE runs on MEC (no IB2 on any AMD GPU) and chains IB1s natively.
 * GFX chains IB1s natively whenever KMD advertises native multi-IB BC2S submission
 * (and neither gather-copy nor ib-dwords debug clamp forces the legacy single-IB gather),
 * collapsing multi-chunk graphics command buffers to a single BC2S ring entry; legacy
 * single-IB KMDs keep GFX chaining off so chunks remain IB2-callable from the gather slot.
 * Non-BC-250 WDDM2 adapters chain on both GFX and COMPUTE. */
static inline bool
radv_wddm2_ip_chain_ib(const struct radv_wddm2_winsys *ws, enum amd_ip_type ip_type)
{
   if (!ws->chain_ib)
      return false;
   if (ws->bc250 && ip_type == AMD_IP_GFX &&
       (!ws->bc250_multi_ib_submit || ws->bc250_gather_copy || ws->bc250_ib_dwords_cap))
      return false;
   return ip_type == AMD_IP_GFX || ip_type == AMD_IP_COMPUTE;
}

/* Maximum number of unretired Node 0 GFX submissions allowed ahead of a Node 2 ACE
 * gang submission before injecting a kernel WaitForSynchronizationObjectFromGpu on
 * GFX progress. Within this window, ace_pre_cs already waits in hardware via
 * WAIT_MEM_PREEMPTABLE on gang_sem_bo (radv_queue.c), avoiding a PASSIVE-level VidSch
 * wakeup bubble on double/triple-buffered frames while still capping Node 2 TDR
 * exposure when Node 0 has a deep queue ahead of the gang submission. */
#define RADV_WDDM2_GANG_MAX_GFX_IN_FLIGHT 4u

static inline bool
radv_wddm2_gang_gfx_wait_target(uint64_t gfx_wait_value, uint64_t gfx_seen, uint64_t *wait_target_out)
{
   if (gfx_wait_value <= gfx_seen || (gfx_wait_value - gfx_seen) <= RADV_WDDM2_GANG_MAX_GFX_IN_FLIGHT)
      return false;
   if (wait_target_out)
      *wait_target_out = gfx_wait_value - RADV_WDDM2_GANG_MAX_GFX_IN_FLIGHT;
   return true;
}

#endif /* RADV_WDDM2_WINSYS_H */
