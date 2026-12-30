/*
 * Copyright © 2020 Valve Corporation
 *
 * based on amdgpu winsys.
 * Copyright © 2016 Red Hat.
 * Copyright © 2016 Bas Nieuwenhuizen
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

#ifndef RADV_WDDM2_BO_H
#define RADV_WDDM2_BO_H

#include "radv_wddm2_winsys.h"
#include "util/os_time.h"
#include "util/simple_mtx.h"
#if defined(_WIN32) && defined(_MSC_VER)
#include <intrin.h>
#endif

#define RADV_WDDM2_HEAP_START         0x0000000200000000ull
#define RADV_WDDM2_32BIT_HEAP_START    0x0000000100000000ull
/* Both sparse views must stay below the GFX10 canonical-address hole (bit 47).
 * Ordinary, imported and capture/replay allocations all keep control bit 46 clear.
 * Linux reference: amdgpu_kms.c AMDGPU_INFO_DEV_INFO VA limits; E33 high-VA controls.
 */
#define RADV_WDDM2_PRT_CONTROL_BIT    46
#define RADV_WDDM2_PRT_CONTROL_MASK   (1ull << RADV_WDDM2_PRT_CONTROL_BIT)
#define RADV_WDDM2_REPLAY_HEAP_START   (1ull << 45)

struct radv_wddm2_bo {
   struct radeon_winsys_bo base;
   struct radv_wddm2_winsys *ws;

   /* Original requested domain before any GFX11 MTYPE_UC GTT placement redirect, used by
    * radv_wddm2_bo_account() so VK_EXT_memory_budget charges and uncharges the exact same
    * requested heap (0 falls back to base.initial_domain for imported/borrowed BOs). */
   enum radeon_bo_domain account_domain;
   enum radeon_bo_flag flags;

   /* Entire OS reservation; base.va may be an aligned interior address. */
   uint64_t reserved_va;
   uint64_t reserved_size;
   uint64_t sparse_high_va;
   bool emulate_sparse_residency;
   bool borrowed;
   /* A borrowed allocation whose host answers Lock2 and Unlock2 (BC250_HOST_IMPORT_CPU_MAP). */
   bool host_mappable;
   /* A borrowed scan-out/primary allocation to report in D3DKMT_SUBMITCOMMAND.WrittenPrimaries. */
   bool host_primary;
   /* A WDDM2 HistoryBuffer allocation created with BC250_A_HISTORY_BUFFER (BD-506). */
   bool is_history_buffer;

   simple_mtx_t map_lock;
   void *map;
   uint32_t map_count;
   uint32_t handle;
   uint32_t resource_handle; /* nonzero for an opened shared WDDM resource */
   uint64_t paging_fence;    /* pending map/residency fence on ws->paging_fence_h */

   struct radeon_bo_metadata md;

   /* Deferred destruction and its witness (radv_wddm2_bo.c). A submission stamps every BO it names
    * with its queue's tracker serial and the progress value it signals; a destroy reads the stamp. */
   uint64_t last_use_value;
   uint32_t last_use_serial;  /* 0: no submission named the BO */
   uint8_t priority;          /* the RADV priority at creation, for the witness's class */
   bool destroyed;            /* buffer_destroy ran: the struct is held or waits in the pool */
   bool lock_kept;            /* destroy_now kept it: Unlock2 failed on it at least once (BD-045) */
   bool lock_failed;          /* Lock2 failed on this BO: never insert into userspace bo_cache */
   /* R2/R5: this BO owns a GPU VA range (radv_wddm2_bo_owns_va) that was given up without being freed,
    * because no proof of retirement was ever established for it (teardown, or no entry at the destroy).
    * ws->deferred.leaked_ranges counts it. */
   bool va_leaked;
   /* The range is no longer this driver's to free: freed already, or leaked. A destroy retried after a
    * refused DestroyAllocation2 must not free it twice. */
   bool va_gone;
   /* Each own range on its own (radv_wddm2_bo_destroy_now): a FreeGpuVirtualAddress that was refused
    * leaves its flag clear, so a retry frees only what is still this driver's, and va_gone is set once
    * every range is freed. va_freed is the main range (reserved_va, or base.va), sparse_high_freed the
    * high PRT view at sparse_high_va. */
   bool va_freed;
   bool sparse_high_freed;
   /* BD-200: buffer_destroy_queued destroyed this BO, so it is held like an R2 BO until the progress
    * values captured at the destroy retire. assume_not_in_use: those values retired, so its
    * DestroyAllocation2 sets AssumeNotInUse and does not wait for work queued later. */
   bool hold_queued;
   bool assume_not_in_use;
   /* Userspace BO reuse cache metadata (populated only while cached == true). */
   uint32_t phys_alignment;
   uint32_t cache_flags;
   uint64_t cache_entered_ns;
   struct radv_wddm2_tracker *cache_wait_trackers[RADV_WDDM2_BO_CACHE_MAX_WAITS];
   uint64_t cache_wait_values[RADV_WDDM2_BO_CACHE_MAX_WAITS];
   uint8_t cache_wait_count;
   bool cached;
   struct list_head pool_link; /* ws->deferred.pool, ws->bo_cache.buckets[], ws->deferred.locked,
                                * ws->deferred.va_refused, or ws->deferred.refused */
};

static inline struct radv_wddm2_bo *
radv_wddm2_bo(struct radeon_winsys_bo *bo)
{
   return (struct radv_wddm2_bo *)bo;
}

struct radv_wddm2_queue;
void radv_wddm2_sparse_groups_clear(struct radv_wddm2_queue *queue);

/* The progress of one queue as deferred destruction sees it (radv_wddm2_bo.c). The queue's
 * submitter publishes, before each submission, the progress value that submission will signal;
 * a destroyed BO then waits for the value published on every queue at the time of its destroy.
 */
struct radv_wddm2_tracker {
   struct list_head link;       /* ws->deferred.trackers */
   const uint64_t *value_map;   /* the queue's progress fence; NULL once the queue's work retired */
   uint64_t published;          /* the largest value submitted or being submitted; atomic */
   uint32_t refs;               /* the queue while attached, each held BO that waits on it, each CPU waiter */
   uint32_t waiters;            /* CPU waits on the fence now: a retired detach waits for them */
   uint32_t fence;              /* the progress fence's handle, for CPU waits */
   uint32_t serial;             /* unique in the winsys, never 0: the witness's stamp names the queue by it */
   uint32_t context;            /* for the lines only */
   bool attached;
   /* BD-212: the queue went while a value it published had not retired. The tracker stays listed with
    * its fence and value page (the queue that could not retire keeps both), holds the reference the
    * queue had, and is reaped at a drain point once the value retires. A destroy between the two still
    * finds it and records a wait for it, which is the point. */
   bool abandoned;
   /* R4: every value this queue published was proved complete before its value page went. The tracker
    * answers every later question from this alone; it is set nowhere else. */
   bool retired_done;
};

struct radv_wddm2_tracker *radv_wddm2_tracker_attach(struct radv_wddm2_winsys *ws, uint32_t fence,
                                                     const uint64_t *value_map, uint32_t context);
/* retired: every value the queue signalled has retired, and its fence may go after this call.
 * Otherwise the fence stays with the device and held BOs keep waiting on it. */
void radv_wddm2_tracker_detach(struct radv_wddm2_winsys *ws, struct radv_wddm2_tracker *tracker, bool retired);

static inline void
radv_wddm2_tracker_publish(struct radv_wddm2_tracker *tracker, uint64_t value)
{
   if (tracker)
      p_atomic_set(&tracker->published, value);
}

/* The witness stamp of one BO a submission names. stale counts BOs already destroyed (a submission
 * that names freed memory); first keeps the first of them. */
static inline void
radv_wddm2_witness_stamp(struct radv_wddm2_bo *bo, uint32_t serial, uint64_t value, uint32_t *stale,
                         struct radv_wddm2_bo **first)
{
   if (unlikely(bo->destroyed) && !(*stale)++)
      *first = bo;
   bo->last_use_value = value;
   bo->last_use_serial = serial;
}

/* Counts stale BOs a submission on context named and logs the first few (radv_wddm2_cs.c). */
void radv_wddm2_witness_stale(struct radv_wddm2_winsys *ws, struct radv_wddm2_bo *first, uint32_t stale,
                              uint32_t context);

/* A bounded CPU wait for value on a progress fence (radv_wddm2_cs.c); false if it failed or timed out. */
bool radv_wddm2_fence_wait_value(struct radv_wddm2_winsys *ws, uint32_t fence, const uint64_t *value_map,
                                 uint64_t value);

/* Coarse GetTickCount64() pre-gate for periodic nanosecond deadlines (bo_cache age-trim and
 * periodic summary). Avoids per-submit / per-destroy QueryPerformanceCounter calls while the
 * deadline is well in the future, yet preserves exact QPC expiry (conservative 20 ms margin)
 * and immediately bypasses the gate whenever a test mutates the underlying *_next_ns deadline.
 *
 * Require 64-bit atomic load/store support: active on all x64 builds and all clang/GCC builds
 * (including x86-32 via USE_GCC_ATOMIC_BUILTINS); MSVC x86-32 falls back directly to QPC to
 * avoid torn 64-bit loads/stores. */
#if defined(_WIN32) && (defined(_WIN64) || defined(USE_GCC_ATOMIC_BUILTINS))
#define RADV_WDDM2_HAS_COARSE_GATE 1
#else
#define RADV_WDDM2_HAS_COARSE_GATE 0
#endif
#define RADV_WDDM2_COARSE_GATE_MARGIN_MS 20ull

static inline uint64_t
radv_wddm2_coarse_tick_ms(void)
{
#if RADV_WDDM2_HAS_COARSE_GATE
   return (uint64_t)GetTickCount64();
#else
   return 0;
#endif
}

static inline uint64_t
radv_wddm2_coarse_gate_deadline_ms(uint64_t base_tick_ms, uint64_t interval_ns)
{
#if RADV_WDDM2_HAS_COARSE_GATE
   const uint64_t interval_ms = interval_ns / 1000000ull;
   if (interval_ms <= RADV_WDDM2_COARSE_GATE_MARGIN_MS)
      return 0;
   return base_tick_ms + (interval_ms - RADV_WDDM2_COARSE_GATE_MARGIN_MS);
#else
   (void)base_tick_ms;
   (void)interval_ns;
   return 0;
#endif
}

/* Caller must hold the owning mutex (ws->bo_cache.lock or ws->summary.lock) so concurrent writers
 * never interleave gate updates. Re-checks *next_ns_ptr == expected_next under the lock so a stale
 * writer never overwrites a newer deadline or a test mutation. base_tick_ms must be sampled at or
 * before the QPC timestamp used to compute expected_next so gate_ms never overshoots expected_next. */
static inline void
radv_wddm2_coarse_gate_arm_locked(uint64_t *next_ns_ptr, uint64_t expected_next, uint64_t base_tick_ms,
                                  uint64_t interval_ns, uint64_t *gate_for_next_ns, uint64_t *gate_tick_ms)
{
#if RADV_WDDM2_HAS_COARSE_GATE
   uint64_t gate_ms;
   if (p_atomic_read(next_ns_ptr) != expected_next)
      return;
   gate_ms = radv_wddm2_coarse_gate_deadline_ms(base_tick_ms, interval_ns);
   if (!expected_next || !gate_ms) {
      p_atomic_set(gate_for_next_ns, 0);
      MemoryBarrier();
      p_atomic_set(gate_tick_ms, 0);
      return;
   }
   /* Disarm token before updating gate_tick_ms so a concurrent reader never pairs an old token
    * with a new deadline (or vice versa). */
   p_atomic_set(gate_for_next_ns, 0);
   MemoryBarrier();
   p_atomic_set(gate_tick_ms, gate_ms);
   MemoryBarrier();
   p_atomic_set(gate_for_next_ns, expected_next);
#else
   (void)next_ns_ptr;
   (void)expected_next;
   (void)base_tick_ms;
   (void)interval_ns;
   (void)gate_for_next_ns;
   (void)gate_tick_ms;
#endif
}

static inline bool
radv_wddm2_coarse_gate_skip(uint64_t next, uint64_t *gate_for_next_ns, uint64_t *gate_tick_ms)
{
#if RADV_WDDM2_HAS_COARSE_GATE
   uint64_t gate_ms;
   if (!next)
      return false;
   /* Seqlock-style before/after token check prevents TOCTOU pairing of an old token with a
    * concurrently updated gate_tick_ms. On x86/x64 TSO, load-load ordering is hardware-guaranteed
    * and p_atomic_read() (acquire under GCC/clang atomics) prevents compiler reordering without
    * paying two LOCK-prefixed full fences on every hot submit / BO destroy. */
   if (p_atomic_read(gate_for_next_ns) != next)
      return false;
#if defined(_M_X64) || defined(_M_IX86) || defined(__x86_64__) || defined(__i386__)
   _ReadBarrier();
   gate_ms = p_atomic_read(gate_tick_ms);
   _ReadBarrier();
#else
   MemoryBarrier();
   gate_ms = p_atomic_read(gate_tick_ms);
   MemoryBarrier();
#endif
   if (p_atomic_read(gate_for_next_ns) != next)
      return false;
   return (uint64_t)GetTickCount64() < gate_ms;
#else
   (void)next;
   (void)gate_for_next_ns;
   (void)gate_tick_ms;
   return false;
#endif
}

static inline bool
radv_wddm2_bo_cache_trim_due(struct radv_wddm2_winsys *ws)
{
   uint64_t next;
   if (!p_atomic_read(&ws->bo_cache.count))
      return false;
   next = p_atomic_read(&ws->bo_cache.trim_next_ns);
   return !radv_wddm2_coarse_gate_skip(next, &ws->bo_cache.trim_gate_for_next_ns, &ws->bo_cache.trim_gate_tick_ms);
}

/* Destroys the held BOs whose waits retired. Makes no host call when none did. */
void radv_wddm2_deferred_drain(struct radv_wddm2_winsys *ws);
void radv_wddm2_deferred_drain_budgeted_slow(struct radv_wddm2_winsys *ws, unsigned max_bo_destroys,
                                             unsigned max_cache_purges);

static inline void
radv_wddm2_deferred_drain_budgeted(struct radv_wddm2_winsys *ws, unsigned max_bo_destroys,
                                   unsigned max_cache_purges)
{
   if (likely(!p_atomic_read(&ws->deferred.count) && !p_atomic_read(&ws->deferred.abandoned) &&
              !p_atomic_read(&ws->deferred.locked_count) && !p_atomic_read(&ws->deferred.va_refused_count) &&
              !p_atomic_read(&ws->deferred.refused_count) && !radv_wddm2_bo_cache_trim_due(ws)))
      return;
   radv_wddm2_deferred_drain_budgeted_slow(ws, max_bo_destroys, max_cache_purges);
}
/* Teardown: CPU-waits for every held BO's work, destroys every held BO (one whose wait failed too) and
 * writes the finish lines. */
void radv_wddm2_deferred_finish(struct radv_wddm2_winsys *ws);
/* Frees the BO structs the pool keeps; after radv_wddm2_deferred_finish. */
void radv_wddm2_bo_pool_finish(struct radv_wddm2_winsys *ws);

/* BD-201: while this counter is positive, that many allocations of a deferred-destroy entry fail, and
 * each failure decrements it. Only the winsys host tests write it; the driver never does, and no knob
 * reaches it. It is here so that a test can prove that the destroy path needs no allocation. */
extern int32_t radv_wddm2_deferred_entry_fail;

/* The periodic summary (radv_wddm2_bo.c). due is the deadline the caller read; final writes both lines
 * now, whatever changed (teardown). */
void radv_wddm2_summary_write(struct radv_wddm2_winsys *ws, uint64_t now, uint64_t due, bool final);
void radv_wddm2_summary_tick_due(struct radv_wddm2_winsys *ws, uint64_t due);

/* At every submission: check whether the periodic summary is enabled, and use a coarse GetTickCount64()
 * pre-gate (radv_wddm2_bo.c) to skip QueryPerformanceCounter until the period approaches or a test
 * mutates summary.next_ns directly. */
static inline void
radv_wddm2_summary_tick(struct radv_wddm2_winsys *ws)
{
   const uint64_t due = p_atomic_read(&ws->summary.next_ns);
   if (!due || radv_wddm2_coarse_gate_skip(due, &ws->summary.gate_for_next_ns, &ws->summary.gate_tick_ms))
      return;
   radv_wddm2_summary_tick_due(ws, due);
}

/* Returns true iff a borrowed primary BO with exact (handle, primary_id) is still live. */
bool radv_wddm2_primary_is_active(struct radv_wddm2_winsys *ws, uint32_t handle, uint64_t primary_id);

/* On GFX11+ BC250/Phoenix APUs, Phoenix KMD maps all system/GTT leaf PTEs as MTYPE_UC
 * (hardware GL2 bypass + SNOOPED) in the same physical LPDDR5X DRAM as VRAM, while Segment 1
 * VRAM keeps MTYPE_NC (GL2-cached). When ws->bc250_no_mem_sync is active, route GL2_BYPASS BOs
 * (CS IB1/IB2, gang_sem_bo, VkEvent, DEVICE_COHERENT_AMD, border_color_data.bo, tma_bo,
 * shadow_regs_ib, trace_bo, prime blit) and writable 32-bit internal CPU upload/trap BOs to GTT
 * so CP fetches and uncached/coherent CPU accesses never observe stale GL2 lines when KMD elides
 * per-submit MEM_SYNC.
 *
 * Kept in MTYPE_NC VRAM (full 2 MiB GL2 cache + 2 MiB/1 GiB LargePages):
 * - DEVICE_LOCAL-only allocations (render targets, textures, depth, static geometry, BVH),
 * - Non-GL2_BYPASS application DEVICE_LOCAL | HOST_VISIBLE ("ReBAR") allocations (dynamic UBOs,
 *   bone matrices, dynamic vertex/constant buffers: full 2 MiB GL2 caching on hot GPU reads),
 * - GPU-active rings and one-shot init BOs (task_rings_bo, ge_rings_bo, descriptor_bo, scratch),
 * - Dynamically CPU-written shader arenas (radv_shader.c arena->bo), descriptor pools
 *   (radv_descriptor_pool.c pool->bo), and DGC IES tables (radv_dgc.c set->bo).
 *
 * COHERENCE CONTRACT: non-GL2_BYPASS ReBAR BOs, arena->bo, pool->bo, and set->bo remain in
 * MTYPE_NC VRAM strictly because bc250_prepare_submit() only sets BC250_S_NO_MEM_SYNC when the
 * submission runs an IP-matching initial_preamble_cs (which emits AC_BARRIER_INV_L2 - plus
 * AC_BARRIER_PFP_SYNC_ME on GFX11 GENERAL queues so CP PFP waits for GL2_INV before indirect-draw
 * or predication reads - before shaders/TC/SQC execute). GPU-to-CPU readback coherence is backed
 * by radv_barrier_tracked() (VK_PIPELINE_STAGE_2_HOST_BIT forcing AC_BARRIER_INV_L2 -> GL2_WB |
 * GL2_INV on GFX11) plus KMD's end-of-submit gfx_v11_0_ring_emit_fence (RELEASE_MEM GCR_GL2_WB).
 * Non-DEVICE_LOCAL HOST_VISIBLE Vulkan memory types already request RADEON_DOMAIN_GTT directly.
 * Any future preamble-elision work must either invalidate GL2 or move those BOs first.
 *
 * BC-250 (GFX10), non-bc250 adapters, and ws->bc250_no_mem_sync == false (RADV_BC250_NO_MEM_SYNC=0
 * in lab builds) are untouched for exact 1:1 Wave 2 vs Wave 3 A/B comparison. */
static inline bool
radv_wddm2_bo_needs_uc_gtt(const struct radv_wddm2_winsys *ws, enum radeon_bo_domain initial_domain,
                           enum radeon_bo_flag flags, unsigned priority)
{
   if (!ws->bc250 || ws->gpu_info.gfx_level < GFX11 || !ws->bc250_no_mem_sync)
      return false;
   if (initial_domain == RADEON_DOMAIN_GTT || (flags & (RADEON_FLAG_VIRTUAL | RADEON_FLAG_ENCRYPTED)))
      return false;
   if (flags & RADEON_FLAG_GL2_BYPASS)
      return true;
   if (flags & RADEON_FLAG_NO_CPU_ACCESS)
      return false;
   if (!(flags & RADEON_FLAG_CPU_ACCESS))
      return false;
   if (!(flags & RADEON_FLAG_INTERNAL))
      return false;
   /* Note: RADV_BO_PRIORITY_SCRATCH == _SHADER == _CS (31) and RADV_BO_PRIORITY_FENCE ==
    * _DESCRIPTOR == _UPLOAD_BUFFER (30). CS IB BOs, border_color_data.bo, shadow_regs_ib, and
    * tma_bo carry RADEON_FLAG_GL2_BYPASS (handled above); also route writable 32-bit internal
    * CPU BOs (e.g. RADV_SUBALLOCATOR_CPU_UPLOAD or tma_bo) to MTYPE_UC GTT while keeping
    * non-32-bit task_rings_bo and READ_ONLY descriptor_bo / null_prt.bo in MTYPE_NC VRAM. */
   return (flags & RADEON_FLAG_32BIT) && !(flags & RADEON_FLAG_READ_ONLY);
}

void radv_wddm2_bo_init_functions(struct radv_wddm2_winsys *ws);

#endif /* RADV_WDDM2_BO_H */
