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

#ifndef RADV_WDDM2_CS_H
#define RADV_WDDM2_CS_H

#include "radv_wddm2_winsys.h"
#include "util/bc250_host_bootstrap.h"
#include "radv_radeon_winsys.h"

#include <stdint.h>
#include "util/u_dynarray.h"

struct set;
struct radv_wddm2_bo;

/* Matches D3DDDI_MAX_WRITTEN_PRIMARIES (D3DKMT_SUBMITCOMMAND::WrittenPrimaries[16]). */
#define RADV_WDDM2_CS_MAX_PRIMARIES 16u
/* Direct-mapped BO cache in front of cs->buffers when the deferred-destruction witness is active. */
#define RADV_WDDM2_CS_RECENT_BOS 256u

#ifdef AMDGPU_WDDM_LAB_FLAVOUR
#define RADV_WDDM2_CS_MAX_TOUCHED_PRIMARIES 32u

struct radv_wddm2_primary_touch {
   uint32_t handle;
   const char *site;
};
#endif

#ifdef RADV_WINSYS_CS_H
struct radv_wddm2_cs {
   struct radv_winsys_cs base;
   struct set *buffers; /* NULL unless ws->deferred.witness is active */
   uint32_t written_primaries[RADV_WDDM2_CS_MAX_PRIMARIES];
   uint8_t num_written_primaries;
   struct radv_wddm2_bo **recent; /* RADV_WDDM2_CS_RECENT_BOS slots when buffers != NULL */
#ifdef AMDGPU_WDDM_LAB_FLAVOUR
   struct radv_wddm2_primary_touch touched_primaries[RADV_WDDM2_CS_MAX_TOUCHED_PRIMARIES];
   uint8_t num_touched_primaries;
#endif
};
#endif

struct vk_wddm2_fence {
   uint32_t handle;
   uint64_t wait_value;
   uint64_t *value_map;
};

/* The gather ring of a queue: ws->bc250_gather_slots slots in use (BC250_GATHER_SLOTS, 16 by default,
 * 4 to BC250_GATHER_SLOTS_MAX), the array sized for the largest. */
#define BC250_GATHER_SLOTS_MIN     4u
#define BC250_GATHER_SLOTS_DEFAULT 16u
#define BC250_GATHER_SLOTS_MAX     32u
/* BD-254: gather BOs whose job had not retired when their slot came round again, kept until it has
 * (radv_wddm2_gather_replace_busy). Past this many per queue, such a BO is released at once instead. */
#define BC250_GATHER_SPARES_MAX 64u
_Static_assert(BC250_GATHER_SLOTS_MIN == BC250_HOST_POLICY_GATHER_SLOTS_MIN &&
                  BC250_GATHER_SLOTS_MAX == BC250_HOST_POLICY_GATHER_SLOTS_MAX,
               "the host policy contract and the winsys agree on the gather-slot range");
struct bc250_gather_slot {
   struct radeon_winsys_bo *bo;
   uint8_t *map;
   uint64_t retire_value;
};

struct bc250_submit_ib; /* radv_wddm2_cs.c */

struct radv_wddm2_queue {
   enum amd_ip_type hw_ip;
   uint32_t context_h;
   uint32_t handle;
   uint32_t queue_id; /* KMD identifier */
   struct vk_wddm2_fence vm_fence;
   struct util_dynarray sparse_ops;
   bool sparse_batch_active;
   /* Each queue owns its packed IB and an unconditional retirement fence. The packed IB
    * is the IB1 the KMD launches: IB2 calls of the submitted IBs, or their copies. */
   struct radv_wddm2_winsys *bc250_ws;
   struct bc250_gather_slot bc250_gather[BC250_GATHER_SLOTS_MAX];
   unsigned bc250_gather_index;
   /* The largest gather IB1 of this queue so far, in dwords (BD-288: logged at each new maximum). */
   uint64_t bc250_gather_max_dw;
   struct bc250_gather_slot bc250_gather_spare[BC250_GATHER_SPARES_MAX];
   unsigned bc250_gather_spare_count;
   bool bc250_submit_failed;
   /* Set when radv_wddm2_progress_repair queued a kernel signal on bc250_progress after a failed
    * submit: a pipeline-sync queue must not emit WAIT_REG_MEM(EQUAL) against a repaired fence. */
   bool bc250_progress_repaired;
   /* Lazy open failed before any submission. Release can still retry a failed destroy. */
   bool bc250_init_failed;
   struct bc250_submit_ib *bc250_ibs;
   unsigned bc250_ib_capacity;
   struct vk_wddm2_fence bc250_progress;
   /* Nonzero: the GPU writes bc250_progress (BC250_PROGRESS_FENCE=gpu), this is its
    * FenceValueGPUVirtualAddress, and every IB1 of the queue ends with that write; the kernel never
    * signals this fence. Zero: the kernel signals it after each IB1. Fixed from the bind to the release,
    * so that one fence never takes both writers. */
   uint64_t bc250_progress_va;
   /* The largest bc250_progress value read at a submit: the invariant check of
    * radv_wddm2_cs_submit (a progress read never goes back). Zeroed with the queue. */
   uint64_t bc250_last_observed;
   /* The progress tracker of deferred destruction, while bc250_progress exists (radv_wddm2_bo.h). */
   struct radv_wddm2_tracker *bc250_tracker;
   /* context_h came from the embedder's queue (BC250_HOST_CREATE_QUEUE_CONTEXT)
    * and goes back through it, with the cookie it was bound with: NULL for
    * the engine's internal queue. */
   bool bc250_queue_context;
   void *bc250_queue_cookie;
   /* Largest ws->paging_fence_target this queue has already observed retired or waited on via GPU. */
   uint64_t synced_paging_fence;
};

struct radv_wddm2_ctx {
   struct radv_wddm2_winsys *ws;

   /* Hosted queue binding (draft). A bindable context belongs to one
    * VkQueue and holds kernel objects only while bound; unbound, it makes
    * no host call at all. Binding fills per_ip[bound_ip] only: GFX for a
    * GENERAL queue, COMPUTE (node 2) for a COMPUTE queue. */
   bool bindable;
   bool bound;
   /* A bind or unbind could not release everything: per_ip[bound_ip]
    * still owns what it names, the context is never bound again, and its
    * destruction makes no host call. unretired: its work did not retire. */
   bool kept;
   bool unretired;
   enum amd_ip_type bound_ip;
   enum radeon_ctx_priority priority;

   struct radv_wddm2_queue ace_queue;

   struct {
      struct radv_wddm2_queue queue;
      struct vk_wddm2_fence last_submission;
   } per_ip[AMD_NUM_IP_TYPES];
};

static inline struct radv_wddm2_ctx *
radv_wddm2_ctx(struct radeon_winsys_ctx *base)
{
   return (struct radv_wddm2_ctx *)base;
}

/* Outside the embedder's bind scope a bindable context reaches no host. */
static inline bool
radv_wddm2_ctx_unbound(const struct radv_wddm2_ctx *ctx)
{
   return ctx->bindable && !ctx->bound;
}

VkResult radv_wddm2_ensure_compute_context(struct radv_wddm2_ctx *ctx);
VkResult radv_wddm2_cs_submit_internal(struct radeon_winsys_ctx *_ctx,
                                       const struct radv_winsys_submit_info *submit,
                                       uint32_t wait_count, const struct vk_sync_wait *waits,
                                       uint32_t signal_count, const struct vk_sync_signal *signals,
                                       bool signal_empty_wait);

void radv_wddm2_cs_init_functions(struct radv_wddm2_winsys *ws);

struct radv_wddm2_bo;
/* The deferred-destruction witness's stamp of every BO one command stream names (radv_wddm2_bo.c). */
void radv_wddm2_witness_cs(struct ac_cmdbuf *cs, uint32_t serial, uint64_t value, uint32_t *stale,
                           struct radv_wddm2_bo **first);

#endif /* RADV_WDDM2_CS_H */
