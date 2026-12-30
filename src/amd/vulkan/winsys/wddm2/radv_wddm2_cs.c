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

#include "radv_winsys_cs.h"
#include "radv_wddm2_cs.h"
#include "sid.h"
#include "radv_wddm2_bc250.h"
#include "util/amdgpu_wddm_stdio.h"
#include "radv_wddm2_bo.h"
#include "radv_wddm2_cs_placement.h"
#include "radv_wddm2_winsys_public.h"
#include "vk_async_event.h"
#include "vk_util.h"
#include "vk_wddm2_monitored_fence.h"
#include "util/macros.h"
#include "util/set.h"
#include "util/u_memory.h"
#include <stdlib.h>
#include "ac_debug.h"
#include "radv_cs.h"

#include "amd/common/sid.h"

/* Xlib headers conflict with DXGI headers */
#ifdef Status
#undef Status
#endif

/* Windows headers need to be included dead last because they have lots of
 * #defines which may mess with other included headers.
 */

#ifdef _WIN32
#include <windows.h>
#include <immintrin.h>
#else
#include "wsl/winadapter.h"
#endif

#include <assert.h>
#include <d3dkmthk.h>
#include <stdarg.h>

/* One IB of a bc250 submission, in submission order. calls_ib2 is the flag of the
 * command stream it came from: such an IB runs at IB1 level, copied into the gather slot.
 * chains_out mirrors ib.chains_out: such an IB ends with a CHAIN=1 tail-jump, so nothing
 * in the same IB1 may follow it (BD-577). */
struct bc250_submit_ib {
   struct radv_winsys_ib ib;
   bool calls_ib2;
   bool chains_out;
};

/* amdgpu-wddm fence-lifetime checks. The CPU reuses a gather slot, and the embedder
 * retires memory, on the strength of bc250_progress: a read of it never goes back and
 * never passes the last value this queue signalled on it (wait_value, stored after the
 * signal call of the same thread; submits on one queue are externally serialized). A
 * violation is printed, and with AMDGPU_WDDM_DDI_TRACE=2 (the embedder's failures-only
 * debugger mode) also sent to the debugger, at most 256 lines; nothing else changes.
 */
static bool
radv_wddm2_debugger_lines(void)
{
#if defined(AMDGPU_WDDM_LAB_FLAVOUR)
   static int mode = -1; /* benign race: every thread computes the same value */
   if (mode < 0) {
      const char *value = getenv("AMDGPU_WDDM_DDI_TRACE");
      mode = value && !strcmp(value, "2");
   }
   return mode == 1;
#else
   /* The release flavour reads no diagnostic variable (BD-167): no debugger lines, as with it unset. */
   return false;
#endif
}

/* amdgpu-wddm: the private driver data of a submission, as hex, on the amdgpu-wddm log stream, only with
 * AMDGPU_WDDM_LOG_PDD=1. Only the submission path of a device without the BC-250 caps blob (ws->bc250 false) builds
 * that data. There, without the gate, any AMDGPU_WDDM_LOG file, the control app's timed game log among them, took a
 * line per 32 bytes of it on every submission. */
static bool
radv_wddm2_pdd_lines(void)
{
#if defined(AMDGPU_WDDM_LAB_FLAVOUR)
   static int mode = -1; /* benign race: every thread computes the same value */
   if (mode < 0) {
      const char *value = getenv("AMDGPU_WDDM_LOG_PDD");
      mode = value && !strcmp(value, "1");
   }
   return mode == 1;
#else
   /* The release flavour reads no diagnostic variable (BD-167): no dump, as with it unset. */
   return false;
#endif
}

static int32_t radv_wddm2_invariant_budget = 256;

static void
radv_wddm2_invariant(const char *format, ...)
{
   char text[512];
   va_list args;
   va_start(args, format);
   vsnprintf(text, sizeof(text), format, args);
   va_end(args);
   amdgpu_wddm_log("bc250: invariant: %s\n", text);
#ifdef _WIN32
   if (radv_wddm2_debugger_lines() && p_atomic_dec_return(&radv_wddm2_invariant_budget) >= 0) {
      char line[600];
      LARGE_INTEGER now;
      QueryPerformanceCounter(&now);
      snprintf(line, sizeof(line), "amdgpu_wddm_radv invariant: %s qpc=%lld thread=%lu\n", text,
               (long long)now.QuadPart, (unsigned long)GetCurrentThreadId());
      OutputDebugStringA(line);
   }
#endif
}

/* A line that has to be seen, such as a fallback of the IB submission: stderr with
 * AMDGPU_WDDM_LOG=stderr (or its file), and with AMDGPU_WDDM_DDI_TRACE=2 also the debugger (a
 * game's stderr is not captured), at most 256 debugger lines per process. */
static int32_t radv_wddm2_notice_budget = 256;

static void
radv_wddm2_notice(const char *format, ...)
{
   char text[512];
   va_list args;
   va_start(args, format);
   vsnprintf(text, sizeof(text), format, args);
   va_end(args);
   amdgpu_wddm_log("bc250: %s\n", text);
#ifdef _WIN32
   if (radv_wddm2_debugger_lines() && p_atomic_dec_return(&radv_wddm2_notice_budget) >= 0) {
      char line[600];
      snprintf(line, sizeof(line), "amdgpu_wddm_radv: %s thread=%lu\n", text, (unsigned long)GetCurrentThreadId());
      OutputDebugStringA(line);
   }
#endif
}

static void
radv_wddm2_check_progress(struct radv_wddm2_queue *queue, uint64_t observed, const char *where)
{
   if (observed == UINT64_MAX) /* the lost-device value, reported by bc250_host_fence_valid */
      return;
   if (observed < queue->bc250_last_observed)
      radv_wddm2_invariant("progress fence of context 0x%x went back from %" PRIu64 " to %" PRIu64 " (%s)",
                           queue->context_h, queue->bc250_last_observed, observed, where);
   else
      queue->bc250_last_observed = observed;
   if (observed > queue->bc250_progress.wait_value)
      radv_wddm2_invariant("progress fence of context 0x%x reads %" PRIu64 " beyond its last signal %" PRIu64
                           " (%s)", queue->context_h, observed, queue->bc250_progress.wait_value, where);
}

struct PACKED create_context_private_data {
   uint32_t header_size;
   uint32_t flags;
   uint32_t reserved[11];
   uint32_t version;
   uint32_t dw13;
   uint32_t dw14;
   uint32_t section_size;
   uint32_t reserved2[89];
};
static_assert(sizeof(struct create_context_private_data) == 0x40 + 0x168, "This struct has no holes");

struct PACKED create_queue_private_data {
   uint32_t header_size;
   uint32_t reserved[3];
   uint32_t flags;
   uint32_t queue_id;
   uint32_t parent_queue_id;
   uint32_t reserved2[9];
};
static_assert(sizeof(struct create_queue_private_data) == 0x40, "This struct has no holes");

struct submit_pdd_writer {
   uint32_t num_entries;
   uint8_t *buffer;
   unsigned buffer_size;
   unsigned offset;
   uint8_t inline_data[256];
};

struct submit_pdd_header {
   uint32_t version;
   uint32_t num_entries;
};

struct submit_pdd_entry {
   uint32_t type;
   uint32_t size;
};

struct submit_pdd_gfx_ib {
   struct submit_pdd_entry base;
   uint32_t len;
   uint32_t flags;
   uint32_t _dw_2;
   uint32_t ip_type;
   uint32_t addr_lo;
   uint32_t addr_hi;
   uint32_t _dw_5;
   uint32_t _dw_7;
   uint32_t _dw_8;
   uint32_t _dw_9;
   uint32_t _dw_a;
   uint32_t _dw_b;
   uint32_t _dw_c;
   uint32_t _dw_d;
};
static_assert(sizeof(struct submit_pdd_gfx_ib) == 64, "This struct has no holes");

struct submit_pdd_gang_queue {
   struct submit_pdd_entry base;
   uint32_t always_1;
   uint32_t queue_id;
   uint32_t num_ibs;
   uint32_t _dw3;
};

struct submit_pdd_gang_ib {
   uint32_t len;
   uint32_t flags;
   uint32_t addr_lo;
   uint32_t addr_hi;
};

enum submit_pdd_entry_type {
   SUBMIT_PDD_ENTRY_GFX_IB = 0,
   SUBMIT_PDD_ENTRY_GANG_QUEUE = 6,
};

static void
submit_pdd_writer_init(struct submit_pdd_writer *writer)
{
   writer->num_entries = 0;
   writer->buffer = writer->inline_data;
   writer->buffer_size = sizeof(writer->inline_data);
   writer->offset = sizeof(struct submit_pdd_header);
}

static void
submit_pdd_writer_finalize(struct submit_pdd_writer *writer)
{
   struct submit_pdd_header *header = (struct submit_pdd_header *)writer->buffer;
   header->version = 0x9;
   header->num_entries = writer->num_entries;
}

static void
submit_pdd_writer_destroy(struct submit_pdd_writer *writer)
{
   if (writer->buffer != writer->inline_data)
      free(writer->buffer);
}

static void *
submit_pdd_writer_reserve(struct submit_pdd_writer *writer, unsigned size)
{
   if (writer->offset + size > writer->buffer_size) {
      uint8_t *old_buffer = writer->buffer;
      writer->buffer_size = MAX2(writer->buffer_size * 2, writer->offset + size);
      writer->buffer = malloc(writer->buffer_size);
      if (!writer->buffer)
         return NULL;
      memcpy(writer->buffer, old_buffer, writer->offset);
      if (old_buffer != writer->inline_data)
         free(old_buffer);
   }
   void *ptr = writer->buffer + writer->offset;
   memset(ptr, 0, size);
   writer->offset += size;
   return ptr;
}

static bool vk_wddm2_fence_wait(struct radv_wddm2_winsys *ws, struct vk_wddm2_fence *fence);

/* Whether the queue's work retired: a bounded CPU wait for its last
 * submission and its last mapping update. A lost device, a failed or
 * timed-out wait and a submission the queue could not track leave the
 * answer unknown, and unknown is not retired.
 */
static bool
radv_wddm2_queue_retired(struct radv_wddm2_queue *queue)
{
   if (queue->bc250_submit_failed)
      return false;
   if (queue->bc250_progress.handle && queue->bc250_progress.wait_value &&
       !vk_wddm2_fence_wait(queue->bc250_ws, &queue->bc250_progress))
      return false;
   if (queue->vm_fence.handle && queue->vm_fence.value_map && queue->vm_fence.wait_value &&
       !vk_wddm2_fence_wait(queue->bc250_ws, &queue->vm_fence))
      return false;
   return true;
}

/* Whether the queue still owns a kernel object. */
static bool
radv_wddm2_queue_holds(const struct radv_wddm2_queue *queue)
{
   bool holds = queue->bc250_progress.handle || queue->vm_fence.handle || queue->context_h || queue->handle;
   for (unsigned i = 0; i < BC250_GATHER_SLOTS_MAX; i++)
      holds |= queue->bc250_gather[i].bo != NULL;
   holds |= queue->bc250_gather_spare_count != 0;
   return holds;
}

/* A fence stays with the queue, handle and all, if the host fails to
 * destroy it. */
static void
radv_wddm2_release_sync(struct radv_wddm2_winsys *ws, uint32_t *handle)
{
   if (!*handle)
      return;
   D3DKMT_DESTROYSYNCHRONIZATIONOBJECT destroy = {
      .hSyncObject = *handle,
   };
   if (NT_SUCCESS(BC250_WDDM_CALL(&ws->host, DestroySynchronizationObject, &destroy)))
      *handle = 0;
}

/* Releases the queue's kernel objects, once its work retired, in this
 * order: the progress fence, the gather BOs, the companion fence, the
 * context, the hardware queue. A context from the embedder's queue goes
 * back through BC250_HOST_DESTROY_QUEUE_CONTEXT with its cookie, and only
 * while the bind or unbind of that queue runs (in_scope); out of scope it
 * is abandoned to the embedder's queue. Work that did not retire keeps
 * everything, since the GPU may still use any of it. An object the host
 * fails to destroy stays too, and its handle with it. Only CPU memory goes
 * either way. Returns false when the queue still owns anything; *retired,
 * if given, tells whether its work retired.
 */
static bool
radv_wddm2_queue_release(struct radv_wddm2_queue *queue, bool in_scope, bool *retired)
{
   struct radv_wddm2_winsys *ws = queue->bc250_ws;
   radv_wddm2_sparse_groups_clear(queue);
   util_dynarray_fini(&queue->sparse_ops);
   free(queue->bc250_ibs);
   queue->bc250_ibs = NULL;
   queue->bc250_ib_capacity = 0;

   const bool work_retired = radv_wddm2_queue_retired(queue);
   if (retired)
      *retired = work_retired;
   if (!work_retired)
      return false;

   /* Every value of the progress fence retired: held BOs stop waiting on it before it goes. */
   radv_wddm2_tracker_detach(ws, queue->bc250_tracker, true);
   queue->bc250_tracker = NULL;
   radv_wddm2_release_sync(ws, &queue->bc250_progress.handle);
   for (unsigned i = 0; i < BC250_GATHER_SLOTS_MAX; i++) {
      /* buffer_destroy reports no status. */
      if (queue->bc250_gather[i].bo)
         ws->base.buffer_destroy(&ws->base, queue->bc250_gather[i].bo);
      queue->bc250_gather[i].bo = NULL;
      queue->bc250_gather[i].map = NULL;
   }
   for (unsigned i = 0; i < queue->bc250_gather_spare_count; i++)
      ws->base.buffer_destroy(&ws->base, queue->bc250_gather_spare[i].bo);
   queue->bc250_gather_spare_count = 0;
   radv_wddm2_release_sync(ws, &queue->vm_fence.handle);
   if (queue->context_h && (in_scope || !queue->bc250_queue_context || !queue->bc250_queue_cookie)) {
      D3DKMT_DESTROYCONTEXT context_destroy = {
         .hContext = queue->context_h,
      };
      NTSTATUS status;
      if (queue->bc250_queue_context) {
         struct bc250_host_queue_context args = {
            .queue = queue->bc250_queue_cookie,
            .arguments = &context_destroy,
         };
         status = ws->host.dispatch(ws->host.userdata, BC250_HOST_DESTROY_QUEUE_CONTEXT, &args);
      } else {
         status = BC250_WDDM_CALL(&ws->host, DestroyContext, &context_destroy);
      }
      if (NT_SUCCESS(status)) {
         queue->context_h = 0;
         queue->bc250_queue_context = false;
         queue->bc250_queue_cookie = NULL;
      }
   }
   if (queue->handle) {
      D3DKMT_DESTROYHWQUEUE queue_destroy = {
         .hHwQueue = queue->handle,
      };
      if (NT_SUCCESS(BC250_WDDM_CALL(&ws->host, DestroyHwQueue, &queue_destroy)))
         queue->handle = 0;
   }
   return !radv_wddm2_queue_holds(queue);
}

/* BC250_PROGRESS_FENCE=gpu: the address the queue's IB1s write their progress value to, or 0 when
 * the kernel signals the fence instead. The write is a 64-bit RELEASE_MEM (8-byte aligned, a 48-bit
 * GFX10/GFX11 address; bc250_gfx_emit_fence and Linux gfx_v11_0_ring_emit_fence emit the identical
 * packet on both GFX and COMPUTE rings, while GFX12 changed GCR_CNTL and stays on the kernel signal).
 * BC250_IB_DWORDS may cut the IB1 short of its end, and with it the write, so it keeps the kernel signal.
 * The choice holds for the queue's life: a fence written by both the GPU and the kernel could see a kernel
 * signal of an older value land after a newer GPU write. The fence is the queue's own, created without
 * Shared or NtSecuritySharing, so every waiter is in this process, where dxgkrnl's scan at each DMA buffer
 * completion wakes it (context-monitoring.md); the application's fences, imported and shared ones
 * among them, stay with the kernel signal. */
static uint64_t
radv_wddm2_progress_gpu_va(struct radv_wddm2_winsys *ws, enum amd_ip_type hw_ip, uint32_t context, uint64_t va)
{
   const char *why;
   if (!ws->bc250_progress_gpu)
      return 0;
   if (hw_ip != AMD_IP_GFX && hw_ip != AMD_IP_COMPUTE)
      why = "RELEASE_MEM progress write is GFX/COMPUTE only";
   else if (ws->gpu_info.gfx_level < GFX10 || ws->gpu_info.gfx_level > GFX11_5)
      why = "GFX10/GFX11 RELEASE_MEM packet unsupported on this GPU generation";
   else if (ws->bc250_ib_dwords_cap) /* BC250_IB_DWORDS: only a lab build sets it */
      why = "the IB dword cap may cut the write off";
   else if (!va)
      why = "no FenceValueGPUVirtualAddress";
   else if (va & 7)
      why = "the address is not 8-byte aligned";
   else if (va >> 48)
      why = "the address is beyond 48 bits";
   else
      return va;
   /* The first 16 such queues, then every power of two: the periodic summary counts them all. */
   const uint64_t count = p_atomic_inc_return(&ws->submit_stats.kernel_queues);
   if (count <= 16 || util_is_power_of_two_or_zero64(count))
      radv_wddm2_notice("progress fence of context 0x%x is signalled by the kernel: %s (0x%" PRIx64 "); %" PRIu64
                        " such queues so far", context, why, va, count);
   return 0;
}

/* With queue_context set, the context comes from the embedder's queue
 * named by cookie; everything else is created the same way.
 */
static VkResult
radv_wddm2_queue_init(struct radv_wddm2_ctx *ctx, enum amd_ip_type hw_ip, struct radv_wddm2_queue *parent,
                      struct radv_wddm2_queue *queue, bool queue_context, void *cookie)
{
   struct radv_wddm2_winsys *ws = ctx->ws;
   NTSTATUS status;
   uint32_t node;

   queue->hw_ip = hw_ip;
   util_dynarray_init(&queue->sparse_ops, NULL);

   /* amdgpu-wddm BD-256: only a lab build lets the environment move a queue to another engine node. The
    * release flavour always uses the default nodes: 0 for graphics, 2 for compute. */
   switch (hw_ip) {
   case AMD_IP_GFX:
#ifdef AMDGPU_WDDM_LAB_FLAVOUR
      node = debug_get_num_option("RADV_DXGI_3D_NODE", 0);
#else
      node = 0;
#endif
      break;
   case AMD_IP_COMPUTE:
#ifdef AMDGPU_WDDM_LAB_FLAVOUR
      node = debug_get_num_option("RADV_DXGI_COMPUTE_NODE", 2);
#else
      node = 2;
#endif
      break;
   case AMD_IP_VCN_ENC:
      if (!ws->bc250)
         return VK_SUCCESS;
      node = BC250_VCN_NODE;
      break;
   default:
      /* Not supported */
      return VK_SUCCESS;
   }

   struct create_context_private_data create_context_data = {
      .header_size = 0x40,
      .flags = 0x100000,
      .dw13 = 0x200000,
      .section_size = 0x168,
   };
   struct bc250_context_blob bc250_ctx = {0};
   void *private_data = &create_context_data;
   UINT private_size = sizeof(create_context_data);

   if (ws->bc250) {
      /* GFX on node 0, COMPUTE on node 2 (has_bc250_compute_node), and VCN
       * unified on node 3 when the caps offer VCN (BC25 v4). Node 1 is not a
       * UMD queue. */
      if (hw_ip != AMD_IP_GFX && hw_ip != AMD_IP_COMPUTE && hw_ip != AMD_IP_VCN_ENC)
         return VK_SUCCESS;
      /* A gang ACE queue (parent set) is a hardware queue under the GFX context, and
       * bc250kmd has no hardware-queue DDIs: no context for it. */
      if (hw_ip == AMD_IP_COMPUTE && (parent || !ws->gpu_info.ip[AMD_IP_COMPUTE].num_queues))
         return VK_SUCCESS;
      if (hw_ip == AMD_IP_VCN_ENC && (parent || !ws->gpu_info.ip[AMD_IP_VCN_ENC].num_queues))
         return VK_SUCCESS;
      if (hw_ip == AMD_IP_VCN_ENC) {
         node = BC250_VCN_NODE;
         bc250_ctx.ip_type = BC250_IP_VCN_UNIFIED;
      } else if (hw_ip == AMD_IP_COMPUTE) {
         node = BC250_COMPUTE_NODE;
         bc250_ctx.ip_type = BC250_IP_COMPUTE;
      } else {
         node = 0;
         bc250_ctx.ip_type = BC250_IP_GFX;
      }
      bc250_ctx.magic = BC250_CONTEXT_MAGIC;
      bc250_ctx.version = 2;
      bc250_ctx.size = sizeof(bc250_ctx);
      _Static_assert(sizeof(bc250_ctx) == 80, "BC2C versions 2 and 3 are 80 bytes");
      bc250_ctx.node_ordinal = node;
      /* The host compares the entire v2 request at bind. Only standalone
       * COMPUTE opts in. A graphics gang uses the same IP and node for
       * its ACE partner, but a different queue slot. */
      if (!queue_context && hw_ip == AMD_IP_COMPUTE && queue == &ctx->per_ip[AMD_IP_COMPUTE].queue &&
          ws->gpu_info.family == CHIP_GFX1013 && ws->gpu_info.pci_id == 0x13fe &&
          ws->gpu_info.has_bc250_compute_node) {
         bc250_ctx.version = BC250_CONTEXT_VERSION_COMPUTE;
         bc250_ctx.flags = BC250_C_COMPUTE;
      }
      private_data = &bc250_ctx;
      private_size = sizeof(bc250_ctx);
   } else if (hw_ip == AMD_IP_GFX) {
      create_context_data.flags |= 0x40000;
      create_context_data.version = 9;
   }

   D3DKMT_CREATECONTEXTVIRTUAL create_context = {
      .hDevice = ws->device_h,
      .NodeOrdinal = node,
      .EngineAffinity = 1, // TODO
      .Flags = {
         .HwQueueSupported = !ws->bc250,
      },
      .pPrivateDriverData = private_data,
      .PrivateDriverDataSize = private_size,
      .ClientHint = D3DKMT_CLIENTHINT_VULKAN,
   };

   if (queue_context) {
      struct bc250_host_queue_context args = {
         .queue = cookie,
         .arguments = &create_context,
      };
      status = ws->host.dispatch(ws->host.userdata, BC250_HOST_CREATE_QUEUE_CONTEXT, &args);
   } else {
      status = BC250_WDDM_CALL(&ws->host, CreateContextVirtual, &create_context);
   }
   if (!NT_SUCCESS(status) || !create_context.hContext) {
      amdgpu_wddm_log("Create context failed 0x%X for IP %i and device 0x%x\n", status, hw_ip, ws->device_h);
      return VK_ERROR_INITIALIZATION_FAILED;
   }
   queue->context_h = create_context.hContext;
   queue->bc250_queue_context = queue_context;
   queue->bc250_queue_cookie = cookie;
   queue->bc250_ws = ws;

   /* bc250kmd has no hardware-queue DDIs. SubmitCommand is the packet path. */
   if (ws->bc250) {
      D3DKMT_CREATESYNCHRONIZATIONOBJECT2 create_progress = {
         .hDevice = ws->device_h,
         .Info = {
            .Type = D3DDDI_MONITORED_FENCE,
            .MonitoredFence = { .InitialFenceValue = 0, .EngineAffinity = 1 },
         },
      };
      queue->bc250_ws = ws;
      status = BC250_WDDM_CALL(&ws->host, CreateSynchronizationObject2, &create_progress);
      if (!NT_SUCCESS(status))
         goto failed;
      queue->bc250_progress.handle = create_progress.hSyncObject;
      queue->bc250_progress.value_map = create_progress.Info.MonitoredFence.FenceValueCPUVirtualAddress;
      if (hw_ip == AMD_IP_VCN_ENC && (!queue->bc250_progress.handle || !queue->bc250_progress.value_map))
         goto failed;
      queue->bc250_progress_va = radv_wddm2_progress_gpu_va(
         ws, hw_ip, queue->context_h, create_progress.Info.MonitoredFence.FenceValueGPUVirtualAddress);
      /* Deferred destruction waits on this fence from now on (radv_wddm2_bo.c). */
      queue->bc250_tracker = radv_wddm2_tracker_attach(ws, queue->bc250_progress.handle,
                                                       queue->bc250_progress.value_map, queue->context_h);
      /* BD-201: an untracked queue publishes nothing, so no destroy would ever wait for its work and
       * every BO it uses would be evicted and lose its VA under running work. A queue that cannot be
       * tracked is not bound: here the failure is still reportable, at a destroy it is not. */
      if (!queue->bc250_tracker && queue->bc250_progress.value_map &&
          (ws->deferred.enabled || ws->deferred.witness))
         goto failed_no_memory;
      /* Packet submission also needs a distinct companion-paging fence.
       * The render progress fence protects CPU-repacked IBs and cannot share
       * ownership with UpdateGpuVirtualAddress increments. */
      create_progress.hSyncObject = 0;
      create_progress.Info.MonitoredFence.FenceValueCPUVirtualAddress = NULL;
      create_progress.Info.MonitoredFence.FenceValueGPUVirtualAddress = 0;
      status = BC250_WDDM_CALL(&ws->host, CreateSynchronizationObject2, &create_progress);
      if (!NT_SUCCESS(status))
         goto failed;
      queue->vm_fence.handle = create_progress.hSyncObject;
      queue->vm_fence.value_map = create_progress.Info.MonitoredFence.FenceValueCPUVirtualAddress;
      if (hw_ip == AMD_IP_VCN_ENC && (!queue->vm_fence.handle || !queue->vm_fence.value_map))
         goto failed;
      return VK_SUCCESS;
   }

   if (hw_ip == AMD_IP_GFX || hw_ip == AMD_IP_COMPUTE) {
      struct create_queue_private_data create_queue_pdd = {
         .header_size = sizeof(struct create_queue_private_data),
         .flags = 0x21000,
      };

      if (parent) {
         create_queue_pdd.flags |= 0x80000;
         create_queue_pdd.parent_queue_id = parent->queue_id;
      }

      D3DKMT_CREATEHWQUEUE create_queue = {
         .hHwContext = queue->context_h,
         .pPrivateDriverData = &create_queue_pdd,
         .PrivateDriverDataSize = sizeof(create_queue_pdd),
      };
      status = BC250_WDDM_CALL(&ws->host, CreateHwQueue, &create_queue);
      if (!NT_SUCCESS(status)) {
         amdgpu_wddm_log("Create queue failed 0x%X for IP %i and device 0x%x\n", status, hw_ip, ws->device_h);
         goto failed;
      }
      queue->handle = create_queue.hHwQueue;
      queue->queue_id = create_queue_pdd.queue_id;

      D3DKMT_CREATESYNCHRONIZATIONOBJECT2 create_sync = {
         .hDevice = ws->device_h,
         .Info = {
            .Type = D3DDDI_MONITORED_FENCE,
            .MonitoredFence = {
               .EngineAffinity = 1,
            },
         }
      };
      status = BC250_WDDM_CALL(&ws->host, CreateSynchronizationObject2, &create_sync);
      if (unlikely(!NT_SUCCESS(status))) {
         amdgpu_wddm_log("CreateSynchronizationObject2 failed with NTSTATUS 0x%x\n", status);
         goto failed;
      }
      queue->vm_fence.handle = create_sync.hSyncObject;
   }

   return VK_SUCCESS;

failed_no_memory:
   /* Nothing was submitted either: the same release, a code the caller can act on. */
   radv_wddm2_queue_release(queue, queue_context, NULL);
   return VK_ERROR_OUT_OF_HOST_MEMORY;

failed:
   /* Nothing was submitted: release what was created, within the call. */
   radv_wddm2_queue_release(queue, queue_context, NULL);
   return VK_ERROR_INITIALIZATION_FAILED;
}

static VkResult
radv_wddm2_ctx_create(struct radeon_winsys *_ws, enum radeon_ctx_priority priority,
                      struct radeon_winsys_ctx **rctx)
{
   VkResult result;
   struct radv_wddm2_winsys *ws = radv_wddm2_winsys(_ws);

   if (priority < RADEON_CTX_PRIORITY_LOW || priority > RADEON_CTX_PRIORITY_HIGH)
      return VK_ERROR_NOT_PERMITTED;

   struct radv_wddm2_ctx *ctx = CALLOC_STRUCT(radv_wddm2_ctx);
   if (!ctx)
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   ctx->ws = ws;
   ctx->priority = priority;

   for (uint32_t ip = 0; ip < AMD_NUM_IP_TYPES; ip++) {
      /* bc250: the node 2 (COMPUTE) and node 3 (VCN unified) contexts come with
       * their first submission (radv_wddm2_cs_submit). A device that never uses
       * those families holds no node 2 / node 3 context, so 3D apps and DWM never
       * wake VCN, and a closed or faulted node cannot fail a GFX-only device. */
      if (ws->bc250 && (ip == AMD_IP_COMPUTE || ip == AMD_IP_VCN_ENC)) {
         ctx->per_ip[ip].queue.hw_ip = ip;
         ctx->per_ip[ip].queue.bc250_ws = ws;
         util_dynarray_init(&ctx->per_ip[ip].queue.sparse_ops, NULL);
         continue;
      }
      result = radv_wddm2_queue_init(ctx, ip, NULL, &ctx->per_ip[ip].queue, false, NULL);
      if (result != VK_SUCCESS)
         goto fail_contexts;
   }
   ctx->ace_queue.hw_ip = AMD_IP_COMPUTE;
   ctx->ace_queue.bc250_ws = ws;
   util_dynarray_init(&ctx->ace_queue.sparse_ops, NULL);

   *rctx = (struct radeon_winsys_ctx *)ctx;
   return VK_SUCCESS;

fail_contexts:
   for (uint32_t ip = 0; ip < AMD_NUM_IP_TYPES; ip++)
      radv_wddm2_queue_release(&ctx->per_ip[ip].queue, false, NULL);

   FREE(ctx);
   return result;
}

/* An unbound queue: no kernel object and no state of an earlier bind, so
 * that the next bind starts its fences and gather slots from zero.
 */
static void
radv_wddm2_queue_reset_unbound(struct radv_wddm2_winsys *ws, enum amd_ip_type hw_ip,
                               struct radv_wddm2_queue *queue)
{
   /* Only a released queue gets here, and its release detached the tracker; never lose one. */
   radv_wddm2_tracker_detach(ws, queue->bc250_tracker, false);
   memset(queue, 0, sizeof(*queue));
   queue->hw_ip = hw_ip;
   queue->bc250_ws = ws;
   util_dynarray_init(&queue->sparse_ops, NULL);
}

/* The context of one runtime-bound VkQueue. It starts with no kernel
 * object, so creating and destroying it unbound never reaches the host.
 */
static VkResult
radv_wddm2_ctx_create_bindable(struct radeon_winsys *_ws, enum radeon_ctx_priority priority,
                               struct radeon_winsys_ctx **rctx)
{
   struct radv_wddm2_winsys *ws = radv_wddm2_winsys(_ws);

   if (!ws->bc250 || !ws->host.dispatch)
      return VK_ERROR_FEATURE_NOT_PRESENT;
   if (priority < RADEON_CTX_PRIORITY_LOW || priority > RADEON_CTX_PRIORITY_HIGH)
      return VK_ERROR_NOT_PERMITTED;

   struct radv_wddm2_ctx *ctx = CALLOC_STRUCT(radv_wddm2_ctx);
   if (!ctx)
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   ctx->ws = ws;
   ctx->bindable = true;
   ctx->priority = priority;

   for (uint32_t ip = 0; ip < AMD_NUM_IP_TYPES; ip++)
      radv_wddm2_queue_reset_unbound(ws, ip, &ctx->per_ip[ip].queue);
   radv_wddm2_queue_reset_unbound(ws, AMD_IP_COMPUTE, &ctx->ace_queue);

   *rctx = (struct radeon_winsys_ctx *)ctx;
   return VK_SUCCESS;
}

/* Called inside the embedder's bind of the queue that cookie names (NULL
 * for the engine's internal queue). The context comes from that queue,
 * the progress and companion fences from the device. On failure whatever
 * was created is released within this call, the context through the same
 * cookie, and the context can be bound again, unless the host failed to
 * destroy something: then the context keeps it and is never bound again.
 */
static VkResult
radv_wddm2_ctx_bind(struct radeon_winsys_ctx *rwctx, enum amd_ip_type ip, void *cookie)
{
   struct radv_wddm2_ctx *ctx = radv_wddm2_ctx(rwctx);
   struct radv_wddm2_winsys *ws = ctx->ws;

   if (!ctx->bindable || ctx->bound || ctx->kept)
      return VK_ERROR_INITIALIZATION_FAILED;
   /* GFX on node 0, or COMPUTE on node 2 when the COMPUTE IP was kept
    * (ac_fill_hw_ip_info): radv_wddm2_queue_init makes no context for any
    * other IP. A COMPUTE queue exists only then (radv_compute_queue_enabled). */
   if (ip != AMD_IP_GFX && (ip != AMD_IP_COMPUTE || !ws->gpu_info.ip[AMD_IP_COMPUTE].num_queues))
      return VK_ERROR_INITIALIZATION_FAILED;
   /* A lost device gets no new context. */
   if (bc250_host_check_status(&ws->host) < 0)
      return VK_ERROR_DEVICE_LOST;

   struct radv_wddm2_queue *queue = &ctx->per_ip[ip].queue;
   radv_wddm2_queue_reset_unbound(ws, ip, queue);
   memset(&ctx->per_ip[ip].last_submission, 0, sizeof(ctx->per_ip[ip].last_submission));
   ctx->bound_ip = ip;

   VkResult result = radv_wddm2_queue_init(ctx, ip, NULL, queue, true, cookie);
   if (result != VK_SUCCESS) {
      if (radv_wddm2_queue_holds(queue))
         ctx->kept = true;
      else
         radv_wddm2_queue_reset_unbound(ws, ip, queue);
      return result;
   }

   ctx->bound = true;
   return VK_SUCCESS;
}

/* Called inside the embedder's unbind, once the queue is idle for the
 * engine. Once the queue's work retired its objects are released within
 * this call, and no host call names the context or the cookie afterwards.
 * Otherwise the context keeps what it could not release and is never bound
 * again: VK_ERROR_DEVICE_LOST when the work did not retire (everything
 * kept), VK_ERROR_UNKNOWN when the host failed to destroy an object.
 */
static VkResult
radv_wddm2_ctx_unbind(struct radeon_winsys_ctx *rwctx)
{
   struct radv_wddm2_ctx *ctx = radv_wddm2_ctx(rwctx);
   struct radv_wddm2_winsys *ws = ctx->ws;
   const enum amd_ip_type ip = ctx->bound_ip;
   struct radv_wddm2_queue *queue = &ctx->per_ip[ip].queue;

   if (!ctx->bindable || !ctx->bound)
      return VK_ERROR_INITIALIZATION_FAILED;

   bool ace_retired = true;
   bool ace_released = true;
   if (radv_wddm2_queue_holds(&ctx->ace_queue)) {
      ace_released = radv_wddm2_queue_release(&ctx->ace_queue, true, &ace_retired);
      if (ace_released)
         radv_wddm2_queue_reset_unbound(ws, AMD_IP_COMPUTE, &ctx->ace_queue);
   }

   bool retired;
   const bool released = radv_wddm2_queue_release(queue, true, &retired);
   ctx->bound = false;
   memset(&ctx->per_ip[ip].last_submission, 0, sizeof(ctx->per_ip[ip].last_submission));

   if (released && ace_released) {
      radv_wddm2_queue_reset_unbound(ws, ip, queue);
      return VK_SUCCESS;
   }
   if (released)
      radv_wddm2_queue_reset_unbound(ws, ip, queue);
   ctx->kept = true;
   ctx->unretired = !retired || !ace_retired;
   return (retired && ace_retired) ? VK_ERROR_UNKNOWN : VK_ERROR_DEVICE_LOST;
}

static void
radv_wddm2_ctx_destroy(struct radeon_winsys_ctx *rwctx)
{
   struct radv_wddm2_ctx *ctx = radv_wddm2_ctx(rwctx);
   bool abandoned = false;

   /* What an unbind or a failed bind kept is left to the device: that
    * call has returned, and the context makes no host call for it. Still
    * bound, the embedder's queue may be gone already, so its context is
    * left to it rather than destroyed through a cookie that may be stale;
    * the device's fences and gather BOs go if the queue's work retired and
    * are kept otherwise.
    */
   for (uint32_t ip = 0; ip < AMD_NUM_IP_TYPES; ip++)
      abandoned |= ctx->kept || !radv_wddm2_queue_release(&ctx->per_ip[ip].queue, false, NULL);
   abandoned |= ctx->kept || !radv_wddm2_queue_release(&ctx->ace_queue, false, NULL);

   /* A queue whose work did not retire keeps its progress fence with the device: held BOs keep
    * waiting on it, through the tracker, after the queue's memory is gone. */
   for (uint32_t ip = 0; ip < AMD_NUM_IP_TYPES; ip++)
      radv_wddm2_tracker_detach(ctx->ws, ctx->per_ip[ip].queue.bc250_tracker, false);
   radv_wddm2_tracker_detach(ctx->ws, ctx->ace_queue.bc250_tracker, false);

   if (abandoned)
      amdgpu_wddm_log("radv/wddm2: queue destroyed %s, its kernel objects are left to the device\n",
              ctx->bound ? "while bound" : "after a failed release");

   FREE(ctx);
}

/* The bounds of a CPU wait for one of the queue's own fences. The host tests
 * shorten them; nothing else writes them. */
uint64_t radv_wddm2_fence_wait_slice_ns = 1000000000ull;   /* 1 s between liveness checks */
uint64_t radv_wddm2_fence_wait_total_ns = 120000000000ull; /* 120 s: well past a TDR and its reset */

/* Whether the kernel device can still complete work. A hosted device has no
 * kernel device of its own: the host status and the fences tell its state,
 * and the host does not answer GetDeviceState. An unanswered query is no
 * evidence of a loss. */
static bool
radv_wddm2_device_executing(struct radv_wddm2_winsys *ws)
{
   if (ws->host.dispatch)
      return true;
   D3DKMT_GETDEVICESTATE get_state = {
      .hDevice = ws->device_h,
      .StateType = D3DKMT_DEVICESTATE_EXECUTION,
   };
   NTSTATUS status = BC250_WDDM_CALL(&ws->host, GetDeviceState, &get_state);
   return !NT_SUCCESS(status) || get_state.ExecutionState == D3DKMT_DEVICEEXECUTION_ACTIVE;
}

static bool
vk_wddm2_fence_wait(struct radv_wddm2_winsys *ws, struct vk_wddm2_fence *fence)
{
   VkResult result;
   NTSTATUS status;
   HANDLE async_event = 0;

   /* Quick poll all the fences ourselves.  We may not have to call into the
    * kernel at all.
    */
   uint64_t observed=p_atomic_read(fence->value_map);
   if (!bc250_host_fence_valid_fast(&ws->host,observed,"winsys fence wait: poll",fence->handle)) return false;
   if (observed >= fence->wait_value) return true;

   result = vk_async_event_create(&async_event);
   if (unlikely(result != VK_SUCCESS))
      return false;

   const D3DKMT_WAITFORSYNCHRONIZATIONOBJECTFROMCPU wait = {
      .hDevice = ws->device_h,
      .ObjectCount = 1,
      .ObjectHandleArray = &fence->handle,
      .FenceValueArray = &fence->wait_value,
      .hAsyncEvent = async_event,
   };
   status = BC250_WDDM_CALL(&ws->host, WaitForSynchronizationObjectFromCpu, &wait);

   if (unlikely(!NT_SUCCESS(status))) {
      vk_async_event_close(async_event);
      amdgpu_wddm_log("fence wait failed: 0x%X\n", status);
      return false;
   }

   /* A wait that runs past one slice is not a device loss. When another
    * device hangs the engine, the work of this device waits behind it until
    * the scheduler resets the engine and resubmits the render packets of the
    * other devices with new fence ids. Only the device of the hung packet
    * goes into the error state ("TDR changes in Windows 8", engine reset).
    * That takes TdrDelay and the reset: 14.6 s in lab trial D1 of KMD
    * 0.7.216.17 with TdrDelay 10, which a single 10 s wait turned into a
    * lost DWM device (K225). So wait in slices and stop early only when the
    * device is lost: the fence reads UINT64_MAX, the host reports the loss,
    * or the kernel device is not in the ACTIVE execution state.
    */
   uint64_t waited_ns = 0;
   const uint64_t slice_ns = MAX2(radv_wddm2_fence_wait_slice_ns, 1000000ull);
   const uint64_t total_ns = MAX2(radv_wddm2_fence_wait_total_ns, slice_ns);
   bool lost = false;
   for (;;) {
      const uint64_t step_ns = MIN2(slice_ns, total_ns - waited_ns);
      result = vk_async_event_wait(async_event, os_time_get_absolute_timeout(step_ns));
      if (result != VK_TIMEOUT)
         break;
      waited_ns += step_ns;
      observed = p_atomic_read(fence->value_map);
      if (!bc250_host_fence_valid(&ws->host, observed, "winsys fence wait: slice", fence->handle) ||
          observed == UINT64_MAX ||
          !radv_wddm2_device_executing(ws)) {
         lost = true;
         break;
      }
      if (observed >= fence->wait_value) {
         result = VK_SUCCESS;
         break;
      }
      if (waited_ns >= total_ns)
         break;
      if (waited_ns == slice_ns)
         amdgpu_wddm_log("radv/wddm2: fence %u value %" PRIu64 " pending after %" PRIu64
                         " ms, device active: waiting on\n",
                 fence->handle, fence->wait_value, waited_ns / 1000000);
   }
   vk_async_event_close(async_event);
   if (result != VK_SUCCESS)
      amdgpu_wddm_log("async wait event: 0x%x after %" PRIu64 " ms%s\n", result, waited_ns / 1000000,
              lost ? ", device lost" : "");
   else if (waited_ns >= slice_ns)
      amdgpu_wddm_log("radv/wddm2: fence %u value %" PRIu64 " completed after %" PRIu64 " ms of wait\n",
              fence->handle, fence->wait_value, waited_ns / 1000000);

   /* R4: the execution state is read, not assumed. Before this, the structure was filled and its
    * ExecutionState tested without any GetDeviceState call, so the field was whatever the initialiser
    * left and the page-fault report below was dead code. A hosted device has no kernel device of its
    * own and answers no device-state query, so there is nothing to read there. */
   D3DKMT_GETDEVICESTATE get_state = {
      .hDevice = ws->device_h,
      .StateType = D3DKMT_DEVICESTATE_EXECUTION,
   };
   if (!ws->host.dispatch) {
      status = BC250_WDDM_CALL(&ws->host, GetDeviceState, &get_state);
      if (!NT_SUCCESS(status))
         get_state.ExecutionState = D3DKMT_DEVICEEXECUTION_ACTIVE;
   }

   if (get_state.ExecutionState == D3DKMT_DEVICEEXECUTION_ERROR_DMAPAGEFAULT) {
      get_state.StateType = D3DKMT_DEVICESTATE_PAGE_FAULT;
      status = BC250_WDDM_CALL(&ws->host, GetDeviceState, &get_state);
      D3DKMT_DEVICEPAGEFAULT_STATE fault = get_state.PageFaultState;

      amdgpu_wddm_log("faulted VA: 0x%" PRIx64 ", error: 0x%x (vendor specific: %i), flags: %i, stage: %i\n",
             fault.FaultedVirtualAddress, fault.FaultErrorCode.GeneralErrorCode,
             fault.FaultErrorCode.DeviceSpecificCode, fault.PageFaultFlags, fault.FaultedPipelineStage);
      return false;
   }

   return result == VK_SUCCESS &&
          bc250_host_fence_valid_fast(&ws->host,p_atomic_read(fence->value_map),"winsys fence wait: end",fence->handle);
}

bool
radv_wddm2_fence_wait_value(struct radv_wddm2_winsys *ws, uint32_t fence, const uint64_t *value_map, uint64_t value)
{
   struct vk_wddm2_fence wait = {
      .handle = fence,
      .wait_value = value,
      .value_map = (uint64_t *)value_map,
   };
   return vk_wddm2_fence_wait(ws, &wait);
}

static bool
radv_wddm2_ctx_wait_idle(struct radeon_winsys_ctx *rwctx, enum amd_ip_type ip_type, int ring_index)
{
   struct radv_wddm2_ctx *ctx = radv_wddm2_ctx(rwctx);
   bool ret = true;

   /* Nothing of an unbound context is in flight, unless its unbind could
    * not retire its work. */
   if (radv_wddm2_ctx_unbound(ctx))
      return !ctx->unretired;

   struct radv_wddm2_queue *queue = &ctx->per_ip[ip_type].queue;
   if (ctx->ws->bc250 &&
       (queue->bc250_submit_failed || (ip_type == AMD_IP_GFX && ctx->ace_queue.bc250_submit_failed)))
      return false;

   if (ctx->per_ip[ip_type].last_submission.handle)
      ret = vk_wddm2_fence_wait(ctx->ws, &ctx->per_ip[ip_type].last_submission);

   /* A submission without application signals leaves last_submission behind; the queue's progress
    * fence follows every accepted IB. On GFX, a gang submit also runs on the companion ACE queue. */
   if (ret && queue->bc250_progress.handle && queue->bc250_progress.wait_value)
      ret = vk_wddm2_fence_wait(ctx->ws, &queue->bc250_progress);
   if (ret && ctx->ws->bc250 && queue->vm_fence.handle && queue->vm_fence.value_map &&
       queue->vm_fence.wait_value)
      ret = vk_wddm2_fence_wait(ctx->ws, &queue->vm_fence);
   if (ret && ip_type == AMD_IP_GFX && ctx->ace_queue.bc250_progress.handle &&
       ctx->ace_queue.bc250_progress.wait_value)
      ret = vk_wddm2_fence_wait(ctx->ws, &ctx->ace_queue.bc250_progress);

   /* An idle point: BOs held for this queue's work can go now. */
   if (ret)
      radv_wddm2_deferred_drain(ctx->ws);
   return ret;
}

static inline struct radv_wddm2_cs *
radv_wddm2_cs(struct ac_cmdbuf *base)
{
   return (struct radv_wddm2_cs *)base;
}

static inline unsigned
radv_wddm2_cs_recent_slot(const struct radv_wddm2_bo *bo)
{
   const uintptr_t p = (uintptr_t)bo >> 4;
   return (unsigned)(p ^ (p >> 8)) & (RADV_WDDM2_CS_RECENT_BOS - 1u);
}

static inline void
radv_wddm2_cs_add_primary(struct radv_wddm2_cs *cs, uint32_t handle)
{
   if (!handle || cs->num_written_primaries >= RADV_WDDM2_CS_MAX_PRIMARIES)
      return;
   for (unsigned i = 0; i < cs->num_written_primaries; i++) {
      if (cs->written_primaries[i] == handle)
         return;
   }
   cs->written_primaries[cs->num_written_primaries++] = handle;
}

static inline void
radv_wddm2_cs_merge_primaries(struct radv_wddm2_cs *dst, const struct radv_wddm2_cs *src)
{
   const unsigned n_prim = MIN2((unsigned)src->num_written_primaries, RADV_WDDM2_CS_MAX_PRIMARIES);
   for (unsigned i = 0; i < n_prim; i++)
      radv_wddm2_cs_add_primary(dst, src->written_primaries[i]);
}

#ifdef AMDGPU_WDDM_LAB_FLAVOUR
static inline void
radv_wddm2_cs_add_touched_primary(struct radv_wddm2_cs *cs, uint32_t handle, const char *site)
{
   if (!handle || !site || cs->num_touched_primaries >= RADV_WDDM2_CS_MAX_TOUCHED_PRIMARIES)
      return;
   for (unsigned i = 0; i < cs->num_touched_primaries; i++) {
      if (cs->touched_primaries[i].handle == handle &&
          (cs->touched_primaries[i].site == site ||
           strcmp(cs->touched_primaries[i].site, site) == 0))
         return;
   }
   cs->touched_primaries[cs->num_touched_primaries].handle = handle;
   cs->touched_primaries[cs->num_touched_primaries].site = site;
   cs->num_touched_primaries++;
}

static inline void
radv_wddm2_cs_merge_touched_primaries(struct radv_wddm2_cs *dst, const struct radv_wddm2_cs *src)
{
   if (!dst->base.ws || !src->base.ws)
      return;
   const unsigned n = MIN2((unsigned)src->num_touched_primaries, RADV_WDDM2_CS_MAX_TOUCHED_PRIMARIES);
   for (unsigned i = 0; i < n; i++)
      radv_wddm2_cs_add_touched_primary(dst, src->touched_primaries[i].handle, src->touched_primaries[i].site);
}
#endif

/* BD-226: the command buffers, the command buffer upload BO and the small BOs radv_cmd_buffer.c asks for with
 * this domain are preferred in the local segment while the last budget query saw the heuristic headroom
 * (radv_wddm2_cs_placement.h: a soft preference, nothing is reserved), and go to GTT otherwise, as before. The
 * answer is kept for RADV_WDDM2_CS_DOMAIN_RECHECK_NS. */
static enum radeon_bo_domain
radv_wddm2_cs_domain(const struct radeon_winsys *_ws)
{
   struct radv_wddm2_winsys *ws = radv_wddm2_winsys((struct radeon_winsys *)_ws);

   if (!ws->gpu_info.all_vram_visible ||
       radv_wddm2_cs_use_uc_gtt(ws->bc250, ws->gpu_info.gfx_level >= GFX11, ws->bc250_no_mem_sync))
      return RADEON_DOMAIN_GTT;
   const uint64_t now = os_time_get_nano();
   const uint64_t checked = p_atomic_read(&ws->cs_domain_checked_ns);
   if (checked && now - checked < RADV_WDDM2_CS_DOMAIN_RECHECK_NS)
      return p_atomic_read(&ws->cs_domain_vram) ? RADEON_DOMAIN_VRAM : RADEON_DOMAIN_GTT;

   uint64_t budget, usage;
   const bool queried = radv_wddm2_query_local(&ws->base, &budget, &usage);
   const bool vram = radv_wddm2_cs_vram_fits(true, queried, budget, usage);
   p_atomic_set(&ws->cs_domain_vram, vram ? 1u : 0u);
   p_atomic_set(&ws->cs_domain_checked_ns, now);
   return vram ? RADEON_DOMAIN_VRAM : RADEON_DOMAIN_GTT;
}

static bool
radv_wddm2_cs_needs_cpu_read(const struct radeon_winsys *_ws, enum amd_ip_type ip_type, UNUSED bool is_secondary)
{
   const struct radv_wddm2_winsys *ws = radv_wddm2_winsys((struct radeon_winsys *)_ws);
   if (!ws->bc250 || ip_type == AMD_IP_VCN_ENC)
      return false;
   /* Legacy single-IB BC2S gather-copies every AMD_IP_COMPUTE CS (and every CS when bc250_gather_copy is set),
    * and capped multi-IB BC2S still gather-copies when bc250_ib_dwords_cap is active. Native multi-IB BC2S
    * chunks arbitrary IB counts directly without CPU readback, so compute CS BOs use fast cs_domain VRAM. */
   return ws->bc250_gather_copy ||
          (ip_type == AMD_IP_COMPUTE && (!ws->bc250_multi_ib_submit || ws->bc250_ib_dwords_cap != 0));
}

static struct ac_cmdbuf *
radv_wddm2_cs_create(struct radeon_winsys *rws, enum amd_ip_type ip_type, bool is_secondary)
{
   struct radv_wddm2_winsys *ws = radv_wddm2_winsys(rws);
   struct radv_wddm2_cs *cs;

   cs = calloc(1, sizeof(struct radv_wddm2_cs));
   if (!cs)
      return NULL;

   if (ws->deferred.witness) {
      cs->buffers = _mesa_pointer_set_create(NULL);
      cs->recent = calloc(RADV_WDDM2_CS_RECENT_BOS, sizeof(*cs->recent));
      if (!cs->buffers || !cs->recent) {
         if (cs->buffers)
            _mesa_set_destroy(cs->buffers, NULL);
         free(cs->recent);
         free(cs);
         return NULL;
      }
   }

   VkResult result =
      radv_winsys_cs_init(&cs->base, rws, ip_type, is_secondary, radv_wddm2_ip_chain_ib(ws, ip_type));
   if (result != VK_SUCCESS) {
      if (cs->buffers)
         _mesa_set_destroy(cs->buffers, NULL);
      free(cs->recent);
      free(cs);
      return NULL;
   }

   if (cs->buffers)
      _mesa_set_add(cs->buffers, radv_wddm2_bo(cs->base.ib_buffer));

   return &cs->base.base;
}

static unsigned
radv_wddm2_cs_num_ibs(UNUSED const struct radv_wddm2_cs *cs)
{
   return 1;
}

static uint32_t
radv_wddm2_cs_translate_ip_type(enum amd_ip_type ip_type)
{
   return (ip_type == AMD_IP_SDMA) ? 0 : 1;
}

static void
radv_wddm2_cs_destroy(struct ac_cmdbuf *_cs)
{
   struct radv_wddm2_cs *cs = radv_wddm2_cs(_cs);

   radv_winsys_cs_destroy(&cs->base);
   if (cs->buffers)
      _mesa_set_destroy(cs->buffers, NULL);
   free(cs->recent);

   FREE(cs);
}

/* BD-200: the command stream of a replaced queue preamble, which submissions queued before this call can
 * still read. Its IB BOs are held until that work retires (radv_wddm2_bo_destroy_queued); nothing here
 * waits. */
static void
radv_wddm2_cs_destroy_queued(struct ac_cmdbuf *_cs)
{
   struct radv_wddm2_cs *cs = radv_wddm2_cs(_cs);

   radv_winsys_cs_release(&cs->base, true);
   if (cs->buffers)
      _mesa_set_destroy(cs->buffers, NULL);
   free(cs->recent);

   FREE(cs);
}

static void
radv_wddm2_cs_reset(struct ac_cmdbuf *_cs)
{
   struct radv_wddm2_cs *cs = radv_wddm2_cs(_cs);

   radv_winsys_cs_reset(&cs->base);
   cs->num_written_primaries = 0;
#ifdef AMDGPU_WDDM_LAB_FLAVOUR
   cs->num_touched_primaries = 0;
#endif
   if (cs->buffers) {
      _mesa_set_clear(cs->buffers, NULL);
      if (cs->recent)
         memset(cs->recent, 0, RADV_WDDM2_CS_RECENT_BOS * sizeof(*cs->recent));
   }
}

static void
radv_wddm2_cs_mark_written_primary(struct ac_cmdbuf *_cs, struct radeon_winsys_bo *_bo)
{
   struct radv_wddm2_cs *cs = radv_wddm2_cs(_cs);
   struct radv_wddm2_bo *bo = radv_wddm2_bo(_bo);

   if (bo && bo->host_primary && bo->base.handle)
      radv_wddm2_cs_add_primary(cs, bo->base.handle);
}

static void
radv_wddm2_cs_mark_written_primary_id(struct ac_cmdbuf *_cs, uint32_t handle, uint64_t primary_id)
{
   struct radv_wddm2_cs *cs = radv_wddm2_cs(_cs);

   if (!cs->base.ws || !handle || !primary_id)
      return;

   struct radv_wddm2_winsys *ws = radv_wddm2_winsys(cs->base.ws);
   if (radv_wddm2_primary_is_active(ws, handle, primary_id))
      radv_wddm2_cs_add_primary(cs, handle);
}

#ifdef AMDGPU_WDDM_LAB_FLAVOUR
static void
radv_wddm2_cs_note_primary_touch(struct ac_cmdbuf *_cs, struct radeon_winsys_bo *_bo, const char *site)
{
   struct radv_wddm2_cs *cs = radv_wddm2_cs(_cs);
   struct radv_wddm2_bo *bo = radv_wddm2_bo(_bo);

   if (cs->base.ws && bo && bo->host_primary && bo->base.handle && site)
      radv_wddm2_cs_add_touched_primary(cs, bo->base.handle, site);
}
#endif

static void
radv_wddm2_cs_add_buffer(struct ac_cmdbuf *_cs, struct radeon_winsys_bo *_bo)
{
   struct radv_wddm2_cs *cs = radv_wddm2_cs(_cs);
   struct radv_wddm2_bo *bo = radv_wddm2_bo(_bo);

   if (likely(!cs->buffers))
      return;

   if (cs->recent) {
      struct radv_wddm2_bo **slot = &cs->recent[radv_wddm2_cs_recent_slot(bo)];

      if (*slot == bo)
         return;
      _mesa_set_add(cs->buffers, bo);
      *slot = bo;
   } else {
      _mesa_set_add(cs->buffers, bo);
   }
}

static void
radv_wddm2_cs_merge_secondary_state(struct radv_wddm2_cs *parent, struct radv_wddm2_cs *child)
{
   /* Propagate explicitly marked written primaries. Never sweep child->buffers. */
   radv_wddm2_cs_merge_primaries(parent, child);
#ifdef AMDGPU_WDDM_LAB_FLAVOUR
   radv_wddm2_cs_merge_touched_primaries(parent, child);
#endif

   /* For the deferred-destruction witness the primary's submission names the secondary's BOs, its
    * command BOs too (an IB2 call reads them), as the amdgpu winsys's BO list does. */
   if (child->buffers && parent->buffers) {
      struct radv_wddm2_winsys *ws = radv_wddm2_winsys(parent->base.ws);
      if (ws->deferred.witness) {
         set_foreach (child->buffers, entry)
            _mesa_set_add(parent->buffers, entry->key);
         for (unsigned i = 0; i < child->base.num_ib_buffers; i++) {
            if (child->base.ib_buffers[i].bo)
               _mesa_set_add(parent->buffers, radv_wddm2_bo(child->base.ib_buffers[i].bo));
         }
      }
   }
}

static void
radv_wddm2_cs_execute_secondary(struct ac_cmdbuf *_parent, struct ac_cmdbuf *_child,
                                bool allow_ib2)
{
   struct radv_wddm2_cs *parent = radv_wddm2_cs(_parent), *child = radv_wddm2_cs(_child);
   radv_winsys_cs_execute_secondary(&parent->base, &child->base, allow_ib2);
   radv_wddm2_cs_merge_secondary_state(parent, child);
}

static bool
radv_wddm2_cs_execute_secondary_patched(struct ac_cmdbuf *_parent, struct ac_cmdbuf *_child,
                                        struct radv_winsys_cs_patch *patches, unsigned num_patches,
                                        bool rebase_only)
{
   struct radv_wddm2_cs *parent = radv_wddm2_cs(_parent), *child = radv_wddm2_cs(_child);
   if (!radv_winsys_cs_execute_secondary_patched(&parent->base, &child->base, patches, num_patches, rebase_only))
      return false;
   radv_wddm2_cs_merge_secondary_state(parent, child);
   return true;
}

/* The deferred-destruction witness (radv_wddm2_bo.c): every BO a submission names takes the serial
 * of the queue's tracker and the progress value the submission signals. A command stream names its
 * BO set and its command BOs. */
void
radv_wddm2_witness_cs(struct ac_cmdbuf *base, uint32_t serial, uint64_t value, uint32_t *stale,
                      struct radv_wddm2_bo **first)
{
   for (struct radv_winsys_cs *cur = radv_winsys_cs(base); cur; cur = cur->chained_to) {
      struct radv_wddm2_cs *cs = radv_wddm2_cs(&cur->base);
      if (cs->buffers) {
         set_foreach (cs->buffers, entry)
            radv_wddm2_witness_stamp((struct radv_wddm2_bo *)entry->key, serial, value, stale, first);
      }
      for (unsigned i = 0; i < cs->base.num_ib_buffers; i++) {
         if (cs->base.ib_buffers[i].bo)
            radv_wddm2_witness_stamp(radv_wddm2_bo(cs->base.ib_buffers[i].bo), serial, value, stale, first);
      }
      if (cs->base.ib_buffer)
         radv_wddm2_witness_stamp(radv_wddm2_bo(cs->base.ib_buffer), serial, value, stale, first);
   }
}

static void
radv_wddm2_witness_array(struct ac_cmdbuf **array, unsigned count, uint32_t serial, uint64_t value,
                         uint32_t *stale, struct radv_wddm2_bo **first)
{
   for (unsigned i = 0; i < count; i++)
      radv_wddm2_witness_cs(array[i], serial, value, stale, first);
}

static void
radv_wddm2_witness_submit(struct radv_wddm2_winsys *ws, struct radv_wddm2_queue *queue,
                          const struct radv_winsys_submit_info *submit, uint64_t value)
{
   const uint32_t serial = queue->bc250_tracker->serial;
   uint32_t stale = 0;
   struct radv_wddm2_bo *first = NULL;
   radv_wddm2_witness_array(submit->cs_array, submit->cs_count, serial, value, &stale, &first);
   radv_wddm2_witness_array(submit->initial_preamble_cs, submit->initial_preamble_count, serial, value, &stale,
                            &first);
   radv_wddm2_witness_array(submit->continue_preamble_cs, submit->continue_preamble_count, serial, value, &stale,
                            &first);
   radv_wddm2_witness_array(submit->postamble_cs, submit->postamble_count, serial, value, &stale, &first);
   if (submit->bc250_markers && submit->bc250_markers->history_bo)
      radv_wddm2_witness_stamp(radv_wddm2_bo(submit->bc250_markers->history_bo), serial, value, &stale, &first);
   if (unlikely(stale))
      radv_wddm2_witness_stale(ws, first, stale, queue->context_h);
}

/* Add every buffer the child references to the parent's list, and no commands. The BC250 index
 * route records its own command stream beside the main one and chains that IB itself
 * (radv_bc250.c, radv_bc250_idx_batch_close); the parent's submission must still carry the
 * child's buffers, because only the submitted stream's list is made resident. */
static void
radv_wddm2_cs_merge_buffers(struct ac_cmdbuf *_parent, struct ac_cmdbuf *_child)
{
   struct radv_wddm2_cs *parent = radv_wddm2_cs(_parent);
   struct radv_wddm2_cs *child = radv_wddm2_cs(_child);

   radv_wddm2_cs_merge_primaries(parent, child);
#ifdef AMDGPU_WDDM_LAB_FLAVOUR
   radv_wddm2_cs_merge_touched_primaries(parent, child);
#endif
   if (child->buffers && parent->buffers) {
      set_foreach (child->buffers, entry)
         _mesa_set_add(parent->buffers, entry->key);
   }
}

static void
radv_wddm2_get_cpu_addr(void *_cs, uint64_t addr, struct ac_addr_info *info)
{
   struct radv_wddm2_cs *cs = radv_wddm2_cs(_cs);
   struct radv_wddm2_winsys *ws = radv_wddm2_winsys(cs->base.ws);

   memset(info, 0, sizeof(struct ac_addr_info));

   if (ws->debug_log_bos) {
      bool destroyed = false;

      if (radv_winsys_bo_log_find(&ws->bo_log, addr, &destroyed))
         info->use_after_free = destroyed;
   }

   if (info->use_after_free)
      return;

   info->valid = !ws->debug_all_bos;

   bool step_slow = false;
   for (struct radv_winsys_cs *cur = &cs->base, *slow = &cs->base; cur; cur = cur->chained_to) {
      if (radv_winsys_cs_get_cpu_addr(cur, addr, &info->cpu_addr)) {
         info->valid = true;
         return;
      }
      if (step_slow) {
         slow = slow->chained_to;
         if (cur->chained_to == slow)
            break;
      }
      step_slow = !step_slow;
   }

   if (radv_winsys_bo_list_get_cpu_addr(&ws->global_bo_list, &ws->base, addr, &info->cpu_addr)) {
      info->valid = true;
      return;
   }
}

#define WRITE_STRUCT(pdd, type, item) \
   for (struct submit_pdd_##type *item = submit_pdd_writer_reserve(pdd, sizeof(struct submit_pdd_##type)); \
        item != NULL; \
        item = NULL)

#define WRITE_ENTRY(pdd, TYPE, typ, entry) \
   for (struct submit_pdd_##typ *entry = submit_pdd_writer_reserve(pdd, sizeof(struct submit_pdd_##typ)); \
        entry != NULL && \
        (((struct submit_pdd_entry *) entry)->size = sizeof(struct submit_pdd_##typ)); \
        ((struct submit_pdd_entry *) entry)->type = SUBMIT_PDD_ENTRY_##TYPE, \
        (pdd)->num_entries++, \
        entry = NULL)

static void
radv_wddm2_submit_add_cs(struct radv_wddm2_ctx *ctx, struct submit_pdd_writer *pdd,
                         struct radv_winsys_cs *cs, enum radv_cs_dump_type type, bool is_gang,
                         struct radv_winsys_ib *first)
{
   const unsigned num_ib_buffers = cs->chain_ib ? MIN2(cs->num_ib_buffers, 1u) : cs->num_ib_buffers;
   uint32_t flags = 0;

   if (type == RADV_CS_DUMP_TYPE_PREAMBLE_IBS)
      flags = 0xc;
   else if (type == RADV_CS_DUMP_TYPE_POSTAMBLE_IBS)
      flags = 0x104;

   if (ctx->ws->dump_ibs)
      ctx->ws->base.cs_dump(&cs->base, stderr, NULL, 0, type);

   for (unsigned i = 0; i < num_ib_buffers; i++) {
      struct radv_winsys_ib ib = cs->ib_buffers[i];
      if (ib.chained_from_prev)
         continue;

      if (first->va == 0)
         *first = ib;

      if (is_gang) {
         WRITE_STRUCT(pdd, gang_ib, gang_ib) {
            gang_ib->len = ib.cdw * 4;
            gang_ib->flags = flags;
            gang_ib->addr_lo = ib.va;
            gang_ib->addr_hi = ib.va >> 32;
         }
      } else {
         WRITE_ENTRY(pdd, GFX_IB, gfx_ib, entry) {
            amdgpu_wddm_log("Adding IB with VA 0x%" PRIx64 " and length %u bytes\n", ib.va, ib.cdw * 4);
            entry->len = ib.cdw * 4;
            entry->flags = flags;
            entry->ip_type = radv_wddm2_cs_translate_ip_type(cs->hw_ip);
            entry->addr_lo = ib.va;
            entry->addr_hi = ib.va >> 32;
         }
      }
   }
}

static unsigned
radv_wddm2_count_submitted_ibs(const struct radv_winsys_submit_info *submit, unsigned hw_ip)
{
   unsigned num_ibs = 0;

   for (unsigned i = 0; i < submit->initial_preamble_count; i++) {
      struct radv_winsys_cs *cs = radv_winsys_cs(submit->initial_preamble_cs[i]);
      if (cs->hw_ip == hw_ip)
         num_ibs += radv_winsys_cs_num_entry_ibs(cs);
   }

   for (unsigned i = 0; i < submit->cs_count; i++) {
      struct radv_winsys_cs *cs = radv_winsys_cs(submit->cs_array[i]);
      if (cs->hw_ip == hw_ip)
         num_ibs += radv_winsys_cs_num_entry_ibs(cs);
   }

   for (unsigned i = 0; i < submit->postamble_count; i++) {
      struct radv_winsys_cs *cs = radv_winsys_cs(submit->postamble_cs[i]);
      if (cs->hw_ip == hw_ip)
         num_ibs += radv_winsys_cs_num_entry_ibs(cs);
   }

   return num_ibs;
}

static void
radv_wddm2_cs_submit_add_ibs(struct radv_wddm2_ctx *ctx, struct submit_pdd_writer *pdd,
                             const struct radv_winsys_submit_info *submit, unsigned hw_ip,
                             struct radv_winsys_ib *first_ib)
{
   for (unsigned i = 0; i < submit->initial_preamble_count; i++) {
      struct radv_winsys_cs *cs = radv_winsys_cs(submit->initial_preamble_cs[i]);
      assert(cs->num_ib_buffers == 1);

      if (cs->hw_ip != hw_ip)
         continue;

      radv_wddm2_submit_add_cs(ctx, pdd, cs, RADV_CS_DUMP_TYPE_PREAMBLE_IBS,
                               submit->is_gang, first_ib);
   }

   for (unsigned i = 0; i < submit->cs_count; i++) {
      struct radv_winsys_cs *cs = radv_winsys_cs(submit->cs_array[i]);

      if (cs->hw_ip != hw_ip)
         continue;

      radv_wddm2_submit_add_cs(ctx, pdd, cs, RADV_CS_DUMP_TYPE_MAIN_IBS,
                               submit->is_gang, first_ib);
   }

   for (unsigned i = 0; i < submit->postamble_count; i++) {
      struct radv_winsys_cs *cs = radv_winsys_cs(submit->postamble_cs[i]);
      assert(cs->num_ib_buffers == 1);

      if (cs->hw_ip != hw_ip)
         continue;

      radv_wddm2_submit_add_cs(ctx, pdd, cs, RADV_CS_DUMP_TYPE_POSTAMBLE_IBS,
                               submit->is_gang, first_ib);
   }
}

static void
radv_wddm2_submit_add_queue(struct radv_wddm2_ctx *ctx, struct submit_pdd_writer *pdd,
                             const struct radv_winsys_submit_info *submit, struct radv_wddm2_queue *queue,
                             struct radv_winsys_ib *first_ib)
{
   WRITE_ENTRY(pdd, GANG_QUEUE, gang_queue, entry) {
      entry->num_ibs = radv_wddm2_count_submitted_ibs(submit, queue->hw_ip);
      entry->base.size += entry->num_ibs * sizeof(struct submit_pdd_gang_ib);
      entry->always_1 = 1;
      entry->queue_id = queue->queue_id;
   }

   radv_wddm2_cs_submit_add_ibs(ctx, pdd, submit, queue->hw_ip, first_ib);
}

/* Top-level entry IBs of a CS: skips chunks reached via CHAIN=1 from an earlier chunk. */
static unsigned
bc250_cs_ibs(const struct radv_winsys_cs *cs)
{
   return radv_winsys_cs_num_entry_ibs(cs);
}

/* Appends entry IBs of cs to out[0..out_cap-1] while *n < out_cap, and always advances *n by the
 * total number of entry IBs in cs. Returns false only on uint32 overflow. When *n <= out_cap after
 * a complete pass, out[0..*n-1] already holds every entry IB in a single pass. */
static bool
bc250_collect_cs(struct radv_winsys_cs *cs, struct bc250_submit_ib *out, unsigned *n, unsigned out_cap)
{
   const unsigned limit = cs->chain_ib ? MIN2(cs->num_ib_buffers, 1u) : cs->num_ib_buffers;
   unsigned cur = *n;
   for (unsigned i = 0; i < limit; i++) {
      if (cs->ib_buffers[i].chained_from_prev)
         continue;
      if (cur == UINT_MAX) {
         amdgpu_wddm_log("bc250: gather IB count overflow\n");
         return false;
      }
      if (out && cur < out_cap) {
         out[cur].ib = cs->ib_buffers[i];
         out[cur].calls_ib2 = cs->calls_ib2;
         out[cur].chains_out = cs->ib_buffers[i].chains_out;
      }
      cur++;
   }
   *n = cur;
   return true;
}

static bool
bc250_collect_array(struct ac_cmdbuf **arr, unsigned count, enum amd_ip_type hw_ip,
                    struct bc250_submit_ib *out, unsigned *n, unsigned out_cap)
{
   unsigned i;
   for (i = 0; i < count; i++) {
      struct radv_winsys_cs *cs = radv_winsys_cs(arr[i]);
      if (cs->hw_ip != hw_ip)
         continue;
      if (!bc250_collect_cs(cs, out, n, out_cap))
         return false;
   }
   return true;
}

static bool
bc250_collect_continue_array(struct ac_cmdbuf **arr, unsigned count, enum amd_ip_type hw_ip,
                             bool skip_gang_wait, struct bc250_submit_ib *out, unsigned *n, unsigned out_cap)
{
   unsigned i;
   for (i = 0; i < count; i++) {
      struct radv_winsys_cs *cs = radv_winsys_cs(arr[i]);
      if (cs->hw_ip != hw_ip)
         continue;
      if (skip_gang_wait && cs->is_gang_wait_preamble)
         continue;
      if (!bc250_collect_cs(cs, out, n, out_cap))
         return false;
   }
   return true;
}

static unsigned
bc250_first_ip_cs(const struct radv_winsys_submit_info *submit, enum amd_ip_type hw_ip)
{
   for (unsigned i = 0; i < submit->cs_count; i++) {
      if (radv_winsys_cs(submit->cs_array[i])->hw_ip == hw_ip)
         return i;
   }
   return submit->cs_count;
}

static unsigned
bc250_preamble_ibs(const struct radv_winsys_submit_info *submit, enum amd_ip_type hw_ip)
{
   unsigned count = 0;
   for (unsigned p = 0; p < submit->initial_preamble_count; p++) {
      struct radv_winsys_cs *pre = radv_winsys_cs(submit->initial_preamble_cs[p]);
      if (pre->hw_ip == hw_ip)
         count += bc250_cs_ibs(pre);
   }
   return count;
}

static bool
bc250_collect_submit(const struct radv_winsys_submit_info *submit, enum amd_ip_type hw_ip,
                     struct bc250_submit_ib *ibs, unsigned *n, unsigned out_cap)
{
   /* Match amdgpu winsys (radv_amdgpu_cs.c): initial preamble once at the start of the
    * submission, then every CS of hw_ip in order, then postamble once at the end.
    * continue_preamble_cs belongs strictly at kernel SubmitCommand split boundaries
    * (multi-batch BC2S batch_num > 0 or bc250_plan_parts part k > 0), never between CSs
    * packed into the same kernel submit.
    */
   bool collected_preamble = false;
   for (unsigned i = 0; i < submit->cs_count; i++) {
      struct radv_winsys_cs *cs = radv_winsys_cs(submit->cs_array[i]);
      if (cs->hw_ip != hw_ip)
         continue;
      if (!collected_preamble) {
         collected_preamble = true;
         if (!bc250_collect_array(submit->initial_preamble_cs, submit->initial_preamble_count, hw_ip, ibs, n,
                                  out_cap))
            return false;
      }
      if (!bc250_collect_cs(cs, ibs, n, out_cap))
         return false;
   }
   if (!bc250_collect_array(submit->postamble_cs, submit->postamble_count, hw_ip, ibs, n, out_cap))
      return false;
   return true;
}

static void
bc250_dump_cs_array(struct radv_wddm2_winsys *ws, struct ac_cmdbuf **arr, unsigned count,
                    enum amd_ip_type hw_ip, enum radv_cs_dump_type type)
{
   for (unsigned i = 0; i < count; i++) {
      struct radv_winsys_cs *cs = radv_winsys_cs(arr[i]);
      if (!cs || cs->hw_ip != hw_ip || !cs->num_ib_buffers)
         continue;
      ws->base.cs_dump(&cs->base, stderr, NULL, 0, type);
   }
}

/* Dump the IBs of one hardware IP on the BC-250 native submit path when RADV_DEBUG=dumpibs is
 * active, matching radv_wddm2_cs_submit_add_ibs and bc250_collect_submit order (initial preamble,
 * main command streams, postamble). */
static void
bc250_dump_submit_ibs(struct radv_wddm2_winsys *ws, const struct radv_winsys_submit_info *submit,
                      enum amd_ip_type hw_ip)
{
   if (!ws->base.cs_dump)
      return;
   if (hw_ip != AMD_IP_GFX && hw_ip != AMD_IP_COMPUTE && hw_ip != AMD_IP_SDMA &&
       hw_ip != AMD_IP_VCN_DEC && hw_ip != AMD_IP_VCN_ENC)
      return;

   bool dumped_preamble = false;
   for (unsigned i = 0; i < submit->cs_count; i++) {
      struct radv_winsys_cs *cs = radv_winsys_cs(submit->cs_array[i]);
      if (!cs || cs->hw_ip != hw_ip)
         continue;
      if (!dumped_preamble) {
         dumped_preamble = true;
         bc250_dump_cs_array(ws, submit->initial_preamble_cs, submit->initial_preamble_count,
                             hw_ip, RADV_CS_DUMP_TYPE_PREAMBLE_IBS);
      }
      if (cs->num_ib_buffers)
         ws->base.cs_dump(&cs->base, stderr, NULL, 0, RADV_CS_DUMP_TYPE_MAIN_IBS);
   }
   bc250_dump_cs_array(ws, submit->postamble_cs, submit->postamble_count,
                       hw_ip, RADV_CS_DUMP_TYPE_POSTAMBLE_IBS);
}

/* BD-564: the IBs that bc250_collect_submit puts in for CS i of hw_ip (initial preamble
 * before the first CS of hw_ip only): the unit that a split never cuts. Callers precompute
 * first_ip and preamble_ibs once per submission to keep multi-CS batching O(N). */
static unsigned
bc250_unit_ibs(const struct radv_winsys_submit_info *submit, enum amd_ip_type hw_ip, unsigned first_ip,
               unsigned preamble_ibs, unsigned i)
{
   struct radv_winsys_cs *cs = radv_winsys_cs(submit->cs_array[i]);
   if (cs->hw_ip != hw_ip)
      return 0;
   return bc250_cs_ibs(cs) + (i == first_ip ? preamble_ibs : 0u);
}

/* Whether every dword of the IB lies inside its BO. The checks subtract, so that no sum can wrap. An
 * IB that starts below its BO is refused too, not clamped to the start of the BO (BD-599): the gather
 * copy read the start of the BO for such an IB before, and the CP would read it as well.
 *
 * This is the one place that holds the rule. Every submit path asks it before the CP sees the IB: the
 * gather path through bc250_ib_bytes, the native multi-IB path for each BC2S entry, and the single-IB
 * direct path, which hands ib.va to the KMD as the IB1.
 */
static bool
bc250_ib_in_bo(const struct radv_winsys_ib *ib)
{
   if (!ib->bo || ib->va < ib->bo->va)
      return false;
   const uint64_t off = ib->va - ib->bo->va;
   return off <= ib->bo->size && (uint64_t)ib->cdw * 4 <= ib->bo->size - off;
}

/* Whether the CP may run this IB as an IB2 called from the gather slot: it calls no IB2
 * itself (there is no third level), and its address and size fit IB_BASE (dword aligned)
 * and IB_SIZE. The caller checked that the IB lies inside its BO (bc250_ib_in_bo).
 */
static bool
bc250_ib2_callable(const struct bc250_submit_ib *s)
{
   return !s->calls_ib2 && !s->chains_out && (s->ib.va & 3) == 0 && s->ib.cdw <= G_3F3_IB_SIZE(UINT32_MAX);
}

/* The CS BO bytes of one IB, NULL if the IB is not inside a mapped BO. */
static const uint8_t *
bc250_ib_bytes(struct radv_wddm2_winsys *ws, const struct radv_winsys_ib *ib)
{
   if (!bc250_ib_in_bo(ib))
      return NULL;
   const uint8_t *src = ws->base.buffer_map(&ws->base, ib->bo, false, NULL);
   return src ? src + (ib->va - ib->bo->va) : NULL;
}

/* The progress write that ends an IB1 with BC250_PROGRESS_FENCE=gpu: a RELEASE_MEM of the 64-bit value to
 * the progress fence's FenceValueGPUVirtualAddress, bit for bit the KMD's own ring fence
 * (driver/shim/bc250_gfx.c:1544-1561, gfx_v10_0_ring_emit_fence and gfx_v11_0_ring_emit_fence upstream
 * using nvd.h on both GFX and COMPUTE rings): event
 * CACHE_FLUSH_AND_INV_TS at index 5 (end of pipe, after every earlier draw and dispatch of the queue),
 * GLM write-back and invalidate, GL2 write-back, SEQ 1, cache policy 3 (bypass), then DATA_SEL 2 (the
 * 64-bit value), INT_SEL 0 (no interrupt) and DST_SEL 0 (memory). The lab's positive control
 * (tools/win/monfence, run A0 on KMD 184) wrote this packet to that address: the CPU mapping read the
 * value 64 us after the write, WaitForSynchronizationObjectFromCpu woke, and a second context's GPU wait
 * on it released. dxgkrnl wakes the waiters of a GPU-written fence when a DMA buffer of the process
 * completes (context-monitoring.md: "Dxgkrnl goes through the list of fence objects with pending waits");
 * the KMD's ring fence follows this IB1, so that scan runs after the write. Eight dwords, a multiple of
 * the GFX IB padding. */
#define BC250_PROGRESS_WRITE_DW 8u
#define BC250_PROGRESS_RM_DW1                                                                               \
   (EVENT_TYPE(V_028A90_CACHE_FLUSH_AND_INV_TS_EVENT) | EVENT_INDEX(5) | S_491_GLM_WB(1) | S_491_GLM_INV(1) | \
    S_491_GL2_WB(1) | S_491_SEQ(1) | (3u << 25) /* CACHE_POLICY, no gfx10 macro */)
#define BC250_PROGRESS_RM_DW2                                                                               \
   (EOP_DST_SEL(EOP_DST_SEL_MEM) | EOP_INT_SEL(EOP_INT_SEL_NONE) | EOP_DATA_SEL(EOP_DATA_SEL_VALUE_64BIT))
_Static_assert(BC250_PROGRESS_RM_DW1 == 0x06603514u, "the KMD fence's RELEASE_MEM dword 1 (monfence_packets.h)");
_Static_assert(BC250_PROGRESS_RM_DW2 == 0x40000000u, "DATA_SEL 2, INT_SEL 0, DST_SEL 0");

static void
bc250_emit_progress_write(uint8_t *dst, uint64_t va, uint64_t value)
{
   const uint32_t packet[BC250_PROGRESS_WRITE_DW] = {
      PKT3(PKT3_RELEASE_MEM, 6, 0),
      BC250_PROGRESS_RM_DW1,
      BC250_PROGRESS_RM_DW2,
      (uint32_t)va,
      (uint32_t)(va >> 32),
      (uint32_t)value,
      (uint32_t)(value >> 32),
      0, /* INT_CTXID */
   };
   memcpy(dst, packet, sizeof(packet));
}

/* Inter-submit pipeline sync head wait (Design B): 7-DW PKT3_WAIT_REG_MEM polling the low 32 bits
 * of queue->bc250_progress_va with FUNCTION=EQUAL (wrap-safe across 2^32 submissions; NEVER GEQUAL
 * on 32-bit values) and CACHE_POLICY=BYPASS (bits 26:25 = 3, per cp_pm4_table_data_gfx11.json).
 * On GFX (AMD_IP_GFX), ENGINE_SEL=PFP (WAIT_REG_MEM_PFP, bit 8) stalls the Prefetch Parser before
 * initial_preamble_cs. On COMPUTE (AMD_IP_COMPUTE / MEC), ENGINE_SEL=ME (bit 8 = 0).
 * In BC250_SUBMIT_MULTI_IB, padded to 8 DW (32 B) with PKT3_NOP_PAD at offset 0 of the same 4 KiB
 * gather slot that carries the 8-DW tail RELEASE_MEM progress write at offset 32 (0 extra slots). */
#define BC250_HEAD_WAIT_DW 7u
#define BC250_HEAD_WAIT_GFX_DW1 \
   (WAIT_REG_MEM_MEM_SPACE(1) | WAIT_REG_MEM_EQUAL | WAIT_REG_MEM_PFP | (3u << 25))
#define BC250_HEAD_WAIT_COMPUTE_DW1 \
   (WAIT_REG_MEM_MEM_SPACE(1) | WAIT_REG_MEM_EQUAL | (3u << 25))
_Static_assert(BC250_HEAD_WAIT_GFX_DW1 == 0x06000113u,
               "GFX WAIT_REG_MEM: MEM_SPACE=1, OP=0, FUNC=EQUAL(3), ENGINE=PFP(1), CACHE_POLICY=BYPASS(3)");
_Static_assert(BC250_HEAD_WAIT_COMPUTE_DW1 == 0x06000013u,
               "COMPUTE WAIT_REG_MEM: MEM_SPACE=1, OP=0, FUNC=EQUAL(3), ENGINE=ME(0), CACHE_POLICY=BYPASS(3)");

static uint8_t *
bc250_emit_head_wait(uint8_t *dst, enum amd_ip_type hw_ip, uint64_t va, uint64_t pending_value)
{
   const uint32_t dw1 = hw_ip == AMD_IP_GFX ? BC250_HEAD_WAIT_GFX_DW1 : BC250_HEAD_WAIT_COMPUTE_DW1;
   const uint32_t packet[BC250_HEAD_WAIT_DW] = {
      PKT3(PKT3_WAIT_REG_MEM, 5, 0),
      dw1,
      (uint32_t)va,
      (uint32_t)(va >> 32),
      (uint32_t)pending_value, /* low 32 bits, wrap-safe with WAIT_REG_MEM_EQUAL */
      0xFFFFFFFFu,
      4u, /* poll interval */
   };
   memcpy(dst, packet, sizeof(packet));
   return dst + sizeof(packet);
}

/* One IB1 on the gfx ring: the KMD runs the single IB of a BC2S blob (driver/kmd/umd_blob.c,
 * single_ib) and puts its own frame and fence around it on the ring. A submission of several
 * IBs is packed into a gather BO of the queue. By default the gather BO holds one IB2 call
 * (INDIRECT_BUFFER without CHAIN, the form RADV uses for secondaries) per IB, and the CP reads
 * the command streams where RADV recorded them; an IB whose stream calls an IB2 itself is
 * copied into the gather BO instead and runs at IB1 level. BC250_IB_NOCOPY=0 copies every IB,
 * the previous behaviour.
 *
 * The IB2 calls leave the command streams in use until this submission retires. That holds
 * as for any Vulkan submission: a command buffer stays pending until the application's
 * signal, which is queued after this IB1 on the same context. A replaced queue preamble is
 * destroyed with no queue wait (radv_update_preamble_cs, BD-254): its stream's IB buffers are
 * ordinary BOs, released with DestroyAllocation2 and flags 0, which VidMm defers until this
 * submission, handed to the OS before that destroy, has finished (R1 of BD-201).
 *
 * progress_value (BC250_PROGRESS_FENCE=gpu, nonzero) ends the IB1 with the write of that value to
 * the queue's progress fence (bc250_emit_progress_write). Every submission then goes through the
 * gather slot, a single IB and an empty submission too: the stream is called as an IB2 (or copied
 * when it calls one itself), then the padding, then the write as the IB1's last packet. 0 keeps the
 * IB1 as before.
 *
 * The IB1 of a submission holds at most the IB_SIZE field of INDIRECT_BUFFER, 0xFFFFF dwords. Above it the
 * submission goes to the kernel as several IB1s, one SubmitCommand each, split where a CS starts, as the
 * amdgpu winsys splits a submission into several kernel submissions (BD-564, bc250_submit_split). At or
 * below it nothing changes: one IB1, one slot, one SubmitCommand.
 */
static void
bc250_append_written_primary(D3DKMT_SUBMITCOMMAND *cmd, uint32_t handle, unsigned max_primaries)
{
   if (!handle || cmd->NumPrimaries >= max_primaries)
      return;
   for (unsigned j = 0; j < cmd->NumPrimaries; j++) {
      if (cmd->WrittenPrimaries[j] == handle)
         return;
   }
   cmd->WrittenPrimaries[cmd->NumPrimaries++] = handle;
}

static void
bc250_collect_written_primaries(const struct radv_winsys_submit_info *submit, D3DKMT_SUBMITCOMMAND *cmd)
{
   const unsigned max_primaries = (unsigned)ARRAY_SIZE(cmd->WrittenPrimaries);
   _Static_assert(ARRAY_SIZE(cmd->WrittenPrimaries) == RADV_WDDM2_CS_MAX_PRIMARIES,
                  "radv_wddm2_cs::written_primaries matches D3DKMT_SUBMITCOMMAND::WrittenPrimaries");
   for (unsigned i = 0; i < submit->cs_count && cmd->NumPrimaries < max_primaries; i++) {
      for (const struct radv_winsys_cs *cur = radv_winsys_cs(submit->cs_array[i]);
           cur && cmd->NumPrimaries < max_primaries; cur = cur->chained_to) {
         const struct radv_wddm2_cs *cs = (const struct radv_wddm2_cs *)cur;
         const unsigned n_prim = MIN2((unsigned)cs->num_written_primaries, RADV_WDDM2_CS_MAX_PRIMARIES);
         for (unsigned p = 0; p < n_prim && cmd->NumPrimaries < max_primaries; p++)
            bc250_append_written_primary(cmd, cs->written_primaries[p], max_primaries);
      }
   }
}

#ifdef AMDGPU_WDDM_LAB_FLAVOUR
static void
bc250_log_omitted_primaries(struct radv_wddm2_winsys *ws, const struct radv_winsys_submit_info *submit,
                            const D3DKMT_SUBMITCOMMAND *cmd)
{
   for (unsigned i = 0; i < submit->cs_count; i++) {
      for (const struct radv_winsys_cs *cur = radv_winsys_cs(submit->cs_array[i]); cur; cur = cur->chained_to) {
         /* Only real radv_wddm2_cs streams (cs->base.ws != NULL) carry touched_primaries[]. */
         if (!cur->ws)
            continue;
         const struct radv_wddm2_cs *cs = (const struct radv_wddm2_cs *)cur;
         const unsigned n_touched =
            MIN2((unsigned)cs->num_touched_primaries, RADV_WDDM2_CS_MAX_TOUCHED_PRIMARIES);
         for (unsigned t = 0; t < n_touched; t++) {
            const uint32_t handle = cs->touched_primaries[t].handle;
            const char *site = cs->touched_primaries[t].site;
            if (!handle || !site)
               continue;
            bool is_written = false;
            for (unsigned w = 0; w < cmd->NumPrimaries && w < ARRAY_SIZE(cmd->WrittenPrimaries); w++) {
               if (cmd->WrittenPrimaries[w] == handle) {
                  is_written = true;
                  break;
               }
            }
            if (is_written)
               continue;

            bool should_log = false;
            simple_mtx_lock(&ws->omitted_primaries.lock);
            bool seen = false;
            for (unsigned s = 0; s < ws->omitted_primaries.num_sites; s++) {
               if (ws->omitted_primaries.sites[s] == site ||
                   strcmp(ws->omitted_primaries.sites[s], site) == 0) {
                  seen = true;
                  break;
               }
            }
            if (!seen && ws->omitted_primaries.num_sites < ARRAY_SIZE(ws->omitted_primaries.sites)) {
               ws->omitted_primaries.sites[ws->omitted_primaries.num_sites++] = site;
               ws->omitted_primaries.omitted_logged++;
               should_log = true;
            }
            simple_mtx_unlock(&ws->omitted_primaries.lock);

            if (should_log) {
               amdgpu_wddm_log("radv/wddm2: primary touched without write mark at %s "
                               "(omitted from WrittenPrimaries)\n",
                               site);
            }
         }
      }
   }
}
#endif

static void
radv_wddm2_note_markers_refused(struct radv_wddm2_winsys *ws, const char *reason)
{
   const uint64_t n = p_atomic_inc_return(&ws->submit_stats.markers_refused);
   if (n <= 16 || util_is_power_of_two_or_zero64(n))
      amdgpu_wddm_log("bc250: submit markers refused (R3): reason=%s count=%" PRIu64 "\n", reason, n);
}

/* Whether IB s goes into the IB1 as its copy, not as an IB2 call. */
static bool
bc250_ib_copied(const struct bc250_submit_ib *s, bool copy_all)
{
   return copy_all || !bc250_ib2_callable(s);
}

/* What a run of IBs adds to an IB1: dwords, IB2 calls, copies, and the copies that call an IB2 themselves. */
struct bc250_share {
   uint64_t dw;
   unsigned calls, copies, nested;
};

/* Adds IB s to share: its copy, a four-dword IB2 call, or nothing (an empty IB that is not copied), counted
 * as the IB1 loop of radv_wddm2_bc250_submit counts it. The caller checked that the IB lies inside its BO. */
static void
bc250_share_add(struct bc250_share *share, const struct bc250_submit_ib *s, bool copy_all)
{
   if (!copy_all && !s->ib.cdw)
      return;
   if (bc250_ib_copied(s, copy_all)) {
      share->dw += s->ib.cdw;
      share->copies++;
      share->nested += s->calls_ib2;
   } else {
      share->dw += 4;
      share->calls++;
   }
}

/* An IB1 of body dwords with its padding. The IB1 ends on the IB padding of the GFX queue, as every RADV IB
 * does, when it calls IB2s or ends with the progress write (padded): copied IBs are already padded, four-dword
 * calls may leave half a unit (the progress write is 8 dwords). */
static uint64_t
bc250_ib1_padded(uint64_t body, bool padded, uint32_t pad_mask, unsigned *pad)
{
   const unsigned p = padded ? (unsigned)((pad_mask + 1u - (body & pad_mask)) & pad_mask) : 0;
   if (pad)
      *pad = p;
   return body + p;
}

/* Writes the IBs [first, end) of the collection at dst, each as its copy or as an IB2 call (bc250_ib_share),
 * and returns the end of what it wrote. */
static uint8_t *
bc250_emit_ibs(struct radv_wddm2_winsys *ws, const struct bc250_submit_ib *ibs, unsigned first, unsigned end,
               bool copy_all, uint8_t *dst)
{
   for (unsigned i = first; i < end; i++) {
      const struct radv_winsys_ib *ib = &ibs[i].ib;
      if (!copy_all && !ib->cdw)
         continue;
      if (bc250_ib_copied(&ibs[i], copy_all)) {
         /* Checked by the caller; the mapping is the BO's persistent one. */
         memcpy(dst, bc250_ib_bytes(ws, ib), ib->cdw * 4);
         dst += ib->cdw * 4;
      } else {
         /* IB2: header, IB_BASE_LO, IB_BASE_HI, IB_SIZE. No CHAIN and no VMID, as RADV's
          * IB2 for secondaries (radv_winsys_cs_emit_secondary_ib2); the CP runs it at the
          * IB1's VMID, which the KMD put on the ring. */
         const uint32_t packet[4] = {
            PKT3(PKT3_INDIRECT_BUFFER, 2, 0),
            (uint32_t)ib->va,
            (uint32_t)(ib->va >> 32),
            S_3F3_IB_SIZE(ib->cdw),
         };
         memcpy(dst, packet, sizeof(packet));
         dst += sizeof(packet);
      }
   }
   return dst;
}

/* Emits pad dwords of NOP padding at dst and returns the end of what it wrote. */
static uint8_t *
bc250_emit_nops(uint8_t *dst, unsigned pad)
{
   if (pad == 1) {
      const uint32_t nop = PKT3_NOP_PAD;
      memcpy(dst, &nop, 4);
   } else if (pad > 1) {
      const uint32_t nop = PKT3(PKT3_NOP, pad - 2, 0);
      memcpy(dst, &nop, 4);
      memset(dst + 4, 0, (pad - 1) * 4);
   }
   return dst + pad * 4u;
}

/* Emits [first, end) where ibs[end - 1] ends with a CHAIN=1 tail-jump. Any required alignment
 * padding is emitted before ibs[end - 1] so CHAIN=1 is always the final 4 dwords of the IB1. */
static uint8_t *
bc250_emit_chained_ibs(struct radv_wddm2_winsys *ws, const struct bc250_submit_ib *ibs, unsigned first,
                       unsigned end, bool copy_all, unsigned pad, uint8_t *dst)
{
   assert(end > first && ibs[end - 1].chains_out);
   dst = bc250_emit_ibs(ws, ibs, first, end - 1, copy_all, dst);
   dst = bc250_emit_nops(dst, pad);
   return bc250_emit_ibs(ws, ibs, end - 1, end, copy_all, dst);
}

/* Ends the IB1 at dst: pad dwords of padding, then the write of progress_value when it is nonzero. */
static void
bc250_emit_tail(const struct radv_wddm2_queue *queue, uint8_t *dst, unsigned pad, uint64_t progress_value)
{
   dst = bc250_emit_nops(dst, pad);
   /* The last packet of the IB1, after every call, copy and the padding: the work of the whole
    * submission precedes the write, and once the CP has parsed it there is nothing left to fetch from
    * this slot or from the streams it called. A progress value seen on the CPU therefore also means
    * the CP is done with the slot's bytes, which the slot's reuse relies on, as it did on the kernel
    * signal queued after the IB1. */
   if (progress_value)
      bc250_emit_progress_write(dst, queue->bc250_progress_va, progress_value);
}

/* The gather BO of slot holds at least bytes: the BO it has, or a new one in its place. */
static NTSTATUS
bc250_gather_reserve(struct radv_wddm2_winsys *ws, struct bc250_gather_slot *slot, uint32_t bytes, unsigned n,
                     unsigned calls, unsigned copies)
{
   if (slot->bo && slot->bo->size >= bytes)
      return STATUS_SUCCESS;
   struct radeon_winsys_bo *replacement = NULL;
   uint64_t capacity = align64(bytes, 4096);
   VkResult result = ws->base.buffer_create(&ws->base, capacity, 4096, RADEON_DOMAIN_GTT,
                                            RADEON_FLAG_CPU_ACCESS | RADEON_FLAG_NO_INTERPROCESS_SHARING |
                                               RADEON_FLAG_INTERNAL,
                                            0, 0, NULL, &replacement);
   if (result != VK_SUCCESS)
      return STATUS_NO_MEMORY;
   uint8_t *mapping = ws->base.buffer_map(&ws->base, replacement, false, NULL);
   if (!mapping) {
      ws->base.buffer_destroy(&ws->base, replacement);
      return STATUS_NO_MEMORY;
   }
   if (slot->bo)
      ws->base.buffer_destroy(&ws->base, slot->bo);
   slot->bo = replacement;
   slot->map = mapping;
   amdgpu_wddm_log("bc250: gather capacity=%" PRIu64 " bytes required=%u ibs=%u calls=%u copies=%u\n",
                   capacity, bytes, n, calls, copies);
   return STATUS_SUCCESS;
}

/* BD-288: the measured size of the largest IB1 against the field. One line per new maximum. */
static void
bc250_gather_max(struct radv_wddm2_queue *queue, uint64_t dw, unsigned n, unsigned calls, unsigned copies,
                 unsigned nested)
{
   if (dw <= queue->bc250_gather_max_dw)
      return;
   queue->bc250_gather_max_dw = dw;
   amdgpu_wddm_log("bc250: gather max=%" PRIu64 " dwords of %u ibs=%u calls=%u copies=%u nested=%u\n", dw,
                   G_3F3_IB_SIZE(UINT32_MAX), n, calls, copies, nested);
}

struct bc250_ib_entry {
   uint64_t va;
   uint32_t bytes;
};

/* One SubmitCommand carrying 1..BC250_SUBMIT_MAX_IBS IB1 entries in its BC2S blob, on the queue's
 * context. primaries is the submission whose written primaries the call names: for a split or
 * multi-batch submission, both the first part (so host bridges and dxgkrnl serialize incoming
 * present waits before part 0 writes the backbuffer) and the final part (so dxgkrnl records the
 * end of the whole submission as the latest writer for outgoing presents) name them, while
 * intermediate parts pass NULL. When no_mem_sync is true (GFX11+ ws->bc250 with an IP-matching
 * initial_preamble_cs that emits AC_BARRIER_INV_L2 and MTYPE_UC GTT placement active), sets
 * BC250_S_NO_MEM_SYNC (0x4): pre-Wave-3 KMDs did not inspect flags and always emitted MEM_SYNC
 * (backward-safe), while Wave-3 Phoenix KMD validates flags against UMD_BLOB_S_KNOWN_MASK == 0x7
 * and elides per-submit GL2 MEM_SYNC on same-VMID/same-context submits. When markers is non-NULL
 * (BD-506), dispatches via BC250_HOST_SubmitCommandEx. */
static NTSTATUS
bc250_submit_ibs(struct radv_wddm2_winsys *ws, struct radv_wddm2_queue *queue,
                 const struct bc250_ib_entry *entries, unsigned num_ibs, unsigned n, bool no_mem_sync,
                 const struct radv_winsys_submit_info *primaries,
                 const struct radv_winsys_submit_markers *markers, uint32_t history_handle)
{
   struct bc250_submit_blob blob;
   D3DKMT_SUBMITCOMMAND cmd;
   if (!entries || num_ibs == 0 || num_ibs > BC250_SUBMIT_MAX_IBS)
      return STATUS_INVALID_PARAMETER;
   _Static_assert(offsetof(struct bc250_submit_blob, magic) == 0, "BC2S magic at offset 0");
   _Static_assert(offsetof(struct bc250_submit_blob, version) == 4, "BC2S version at offset 4");
   _Static_assert(offsetof(struct bc250_submit_blob, size) == 8, "BC2S size at offset 8");
   _Static_assert(offsetof(struct bc250_submit_blob, flags) == 12, "BC2S flags at offset 12");
   _Static_assert(offsetof(struct bc250_submit_blob, ip_type) == 16, "BC2S ip_type at offset 16");
   _Static_assert(offsetof(struct bc250_submit_blob, num_ibs) == 20, "BC2S num_ibs at offset 20");
   _Static_assert(offsetof(struct bc250_submit_blob, fence_va) == 24, "BC2S fence_va at offset 24");
   _Static_assert(offsetof(struct bc250_submit_blob, fence_value) == 32, "BC2S fence_value at offset 32");
   _Static_assert(offsetof(struct bc250_submit_blob, ib) == 40, "BC2S prefix is 40 bytes with no holes");
   _Static_assert(sizeof(struct bc250_ib_blob) == 32, "BC2S ib is 32 bytes with no holes");
   _Static_assert(sizeof(struct bc250_submit_blob) == 40u + BC250_SUBMIT_MAX_IBS * sizeof(struct bc250_ib_blob),
                  "BC2S blob has no padding holes");
   _Static_assert(ARRAY_SIZE(blob.ib) == BC250_SUBMIT_MAX_IBS, "BC2S ib array matches max");

   /* Populate only the exact blob_size bytes passed to KMD in PrivateDriverDataSize (all header and
    * active ib[0..num_ibs-1] fields explicitly written; no padding holes exist per asserts above). */
   uint32_t ip_type;
   if (queue->hw_ip == AMD_IP_VCN_ENC)
      ip_type = BC250_IP_VCN_UNIFIED;
   else if (queue->hw_ip == AMD_IP_COMPUTE)
      ip_type = BC250_IP_COMPUTE;
   else
      ip_type = BC250_IP_GFX;
   const uint32_t blob_size = (uint32_t)(40u + num_ibs * sizeof(struct bc250_ib_blob));
   blob.magic = BC250_SUBMIT_MAGIC;
   blob.version = 1;
   blob.size = blob_size;
   blob.flags = no_mem_sync ? BC250_S_NO_MEM_SYNC : 0u;
   /* bc250kmd runs a BC2S blob only on the node of its IP: GFX on node 0, COMPUTE on node 2,
    * VCN unified on node 3. */
   blob.ip_type = ip_type;
   blob.num_ibs = num_ibs;
   blob.fence_va = 0;
   blob.fence_value = 0;
   for (unsigned i = 0; i < num_ibs; i++) {
      blob.ib[i].va_start = entries[i].va;
      blob.ib[i].ib_bytes = entries[i].bytes;
      blob.ib[i].ip_type = ip_type;
      blob.ib[i].ip_instance = 0;
      blob.ib[i].ring = 0;
      blob.ib[i].ib_flags = 0;
      blob.ib[i].reserved = 0;
   }

   memset(&cmd, 0, sizeof(cmd));
   cmd.Commands = entries[0].va;
   cmd.CommandLength = entries[0].bytes;
   cmd.pPrivateDriverData = &blob;
   cmd.PrivateDriverDataSize = blob.size;
   cmd.BroadcastContextCount = 1;
   cmd.BroadcastContext[0] = queue->context_h;
   if (primaries && p_atomic_read(&ws->host_primary_count) > 0) {
      bc250_collect_written_primaries(primaries, &cmd);
#ifdef AMDGPU_WDDM_LAB_FLAVOUR
      bc250_log_omitted_primaries(ws, primaries, &cmd);
#endif
   }
   /* Write-combined stores sit in the WC buffers until a fence. The syscall drains them
    * too; this one makes the order obvious.
    */
   _mm_sfence();
   NTSTATUS status;
   if (markers) {
      struct bc250_host_submit_ex ex;
      memset(&ex, 0, sizeof(ex));
      ex.version = BC250_HOST_SUBMIT_EX_VERSION;
      ex.size = sizeof(ex);
      ex.submit = &cmd;
      ex.batched_markers = markers->batched_markers;
      ex.history_buffers = history_handle ? &history_handle : NULL;
      ex.history_header_seq = markers->history_header_seq;
      ex.marker_log_type = markers->marker_log_type;
      ex.batched_marker_count = markers->batched_marker_count;
      ex.history_buffer_count = history_handle ? 1u : 0u;
      ex.reserved = 0u;
      status = ws->host.dispatch(ws->host.userdata, BC250_HOST_SubmitCommandEx, &ex);
      if (NT_SUCCESS(status))
         p_atomic_inc(&ws->submit_stats.markers_submitted);
      else
         amdgpu_wddm_log("bc250: SubmitCommandEx 0x%X (%u/%u ibs, %u bytes)\n", status, num_ibs, n, entries[0].bytes);
   } else {
      status = BC250_WDDM_CALL(&ws->host, SubmitCommand, &cmd);
      if (!NT_SUCCESS(status))
         amdgpu_wddm_log("bc250: SubmitCommand 0x%X (%u/%u ibs, %u bytes)\n", status, num_ibs, n, entries[0].bytes);
   }
   return status;
}

static NTSTATUS
bc250_submit_ib1(struct radv_wddm2_winsys *ws, struct radv_wddm2_queue *queue, uint64_t va, uint32_t bytes,
                 unsigned n, bool no_mem_sync, const struct radv_winsys_submit_info *primaries,
                 const struct radv_winsys_submit_markers *markers, uint32_t history_handle)
{
   const struct bc250_ib_entry entry = {.va = va, .bytes = bytes};
   return bc250_submit_ibs(ws, queue, &entry, 1u, n, no_mem_sync, primaries, markers, history_handle);
}

/* BC250_TRACE_SUBMITS: the IB1 that SubmitCommand took and its first dwords (dw, NULL if not mapped); for a
 * gather IB1, what it holds, and the slices of the preamble and the main CS when it is their copy. */
static void
bc250_trace_ib1(uint64_t va, uint32_t bytes, unsigned n, const uint32_t *dw, bool direct, unsigned calls,
                unsigned copies, bool with_write)
{
   amdgpu_wddm_log("bc250: SubmitCommand ib 0x%" PRIx64 " %u bytes (from %u) %08x %08x %08x %08x\n",
           va, bytes, n,
           dw ? dw[0] : 0, dw && bytes >= 8 ? dw[1] : 0,
           dw && bytes >= 12 ? dw[2] : 0, dw && bytes >= 16 ? dw[3] : 0);
   if (!direct)
      amdgpu_wddm_log("bc250: IB1 holds %u IB2 calls and %u copied IBs%s\n", calls, copies,
              with_write ? " and the progress write" : "");
   /* Slices of the unclamped preamble and the main CS, when the IB1 is their copy. 163 is
    * the first ACQUIRE_MEM, 176 the main IB, 216 the dispatch. */
   if (calls)
      dw = NULL;
   if (dw && bytes >= 176u * 4u) {
      amdgpu_wddm_log("bc250: IB +158 %08x %08x %08x %08x %08x %08x %08x %08x\n",
              dw[158], dw[159], dw[160], dw[161], dw[162], dw[163], dw[164], dw[165]);
      amdgpu_wddm_log("bc250: IB +166 %08x %08x %08x %08x %08x %08x %08x %08x\n",
              dw[166], dw[167], dw[168], dw[169], dw[170], dw[171], dw[172], dw[173]);
      amdgpu_wddm_log("bc250: IB +174 %08x %08x\n", dw[174], dw[175]);
   }
   if (dw && bytes >= 216u * 4u) {
      amdgpu_wddm_log("bc250: IB +176 %08x %08x %08x %08x %08x %08x %08x %08x\n",
              dw[176], dw[177], dw[178], dw[179], dw[180], dw[181], dw[182], dw[183]);
      amdgpu_wddm_log("bc250: IB +184 %08x %08x %08x %08x %08x %08x %08x %08x\n",
              dw[184], dw[185], dw[186], dw[187], dw[188], dw[189], dw[190], dw[191]);
      amdgpu_wddm_log("bc250: IB +192 %08x %08x %08x %08x %08x %08x %08x %08x\n",
              dw[192], dw[193], dw[194], dw[195], dw[196], dw[197], dw[198], dw[199]);
      amdgpu_wddm_log("bc250: IB +200 %08x %08x %08x %08x %08x %08x %08x %08x\n",
              dw[200], dw[201], dw[202], dw[203], dw[204], dw[205], dw[206], dw[207]);
      amdgpu_wddm_log("bc250: IB +208 %08x %08x %08x %08x %08x %08x %08x %08x\n",
              dw[208], dw[209], dw[210], dw[211], dw[212], dw[213], dw[214], dw[215]);
   }
   if (dw && bytes >= 240u * 4u) {
      amdgpu_wddm_log("bc250: IB +216 %08x %08x %08x %08x %08x %08x %08x %08x\n",
              dw[216], dw[217], dw[218], dw[219], dw[220], dw[221], dw[222], dw[223]);
      amdgpu_wddm_log("bc250: IB +224 %08x %08x %08x %08x %08x %08x %08x %08x\n",
              dw[224], dw[225], dw[226], dw[227], dw[228], dw[229], dw[230], dw[231]);
      amdgpu_wddm_log("bc250: IB +232 %08x %08x %08x %08x %08x %08x %08x %08x\n",
              dw[232], dw[233], dw[234], dw[235], dw[236], dw[237], dw[238], dw[239]);
   }
}

/* BD-564: the lines of a split, 16 per process. The 17th says that only the counters (submit_stats splits,
 * split_parts, split_refused) go on. A refused split always writes its line: it loses the device, and the line
 * says why. */
#define BC250_SPLIT_LINES 16u
static uint32_t bc250_split_lines;

static bool
bc250_split_line(void)
{
   const uint32_t line = p_atomic_inc_return(&bc250_split_lines);
   if (line == BC250_SPLIT_LINES + 1)
      amdgpu_wddm_log("bc250: %u split lines written: from now on only the counters splits, split_parts and "
                      "split_refused count them\n",
                      BC250_SPLIT_LINES);
   return line <= BC250_SPLIT_LINES;
}

/* The end of the split line. A split never clamps its parts to BC250_IB_DWORDS (each part is a whole IB1 below
 * the IB_SIZE field), and with the knob set the line says so. Only the lab flavour reads the knob, and only the
 * lab flavour may hold its name: the flavour gate refuses BC250_IB_DWORDS in a release binary (BD-167,
 * tools/quality/flavour_gate.json in bc250-win). */
static const char *
bc250_split_cap_note(const struct radv_wddm2_winsys *ws)
{
#if defined(AMDGPU_WDDM_LAB_FLAVOUR)
   return ws->bc250_ib_dwords_cap ? ", BC250_IB_DWORDS not applied" : "";
#else
   (void)ws;
   return "";
#endif
}

/* BD-564 / BD-577: one IB1 of a split submission. It holds optional continue_preamble IBs (when
 * has_cont_preamble is true, on any split part k > 0 starting a new kernel SubmitCommand), then
 * the IBs [first, end) of the collection, optionally the postamble IBs (when has_postamble is
 * true), its padding (pad dwords) and, when has_progress is true, the progress write: share.dw
 * dwords in all. When chains_out is true, the last IB in [first, end) ends with a CHAIN=1
 * tail-jump, so has_postamble and has_progress are always false and any pad dwords are emitted
 * before that final IB. */
struct bc250_part {
   unsigned first, end, pad;
   bool chains_out;
   bool has_head_wait;
   bool has_cont_preamble;
   bool has_postamble;
   bool has_progress;
   struct bc250_share share;
};

static void
bc250_push_part(struct bc250_part *parts, unsigned *k, bool *last_chains_out, const struct bc250_part *p)
{
   if (*k < BC250_GATHER_SLOTS_MAX)
      parts[*k] = *p;
   (*k)++;
   *last_chains_out = p->chains_out;
}

/* BD-564 / BD-577: plan the IB1 parts of a submission that either exceeds the IB_SIZE field or
 * contains a chains_out IB (CHAIN=1 tail-jump) followed by further IBs, postamble, or a GPU
 * progress write. Non-chaining CS units are kept atomic (BD-564: initial_preamble_cs precedes CS 0
 * in ibs[]; every subsequent part k > 0 prepends cont_ibs at its kernel SubmitCommand boundary).
 * Whenever a unit contains a chains_out IB, a part closes immediately after that IB with no
 * postamble and no progress write, because MEC/CP CHAIN=1 never returns to the originating IB1;
 * any subsequent user part (next CS or mid-CS continuation) prepends cont_ibs, and if the last CS
 * part chains out and a postamble or GPU progress write is needed, a final tail part carries them.
 * Returns the part count and *post_first, or 0 on refusal. */
static unsigned
bc250_plan_parts(struct radv_wddm2_winsys *ws, const struct radv_wddm2_queue *queue,
                 const struct radv_winsys_submit_info *submit, const struct bc250_submit_ib *ibs, unsigned n,
                 const struct bc250_submit_ib *cont_ibs, unsigned cont_n, bool copy_all, bool gpu_progress,
                 bool has_head_wait, uint64_t total, struct bc250_part *parts, unsigned *post_first)
{
   const uint64_t limit = G_3F3_IB_SIZE(UINT32_MAX);
   const bool padded = !copy_all || gpu_progress;
   const uint32_t pad_mask = ws->gpu_info.ip[queue->hw_ip].ib_pad_dw_mask;
   const uint64_t write_dw = gpu_progress ? BC250_PROGRESS_WRITE_DW : 0;
   const uint64_t head_dw = has_head_wait ? BC250_HEAD_WAIT_DW : 0;
   const unsigned first_ip = bc250_first_ip_cs(submit, queue->hw_ip);
   const unsigned preamble_ibs = bc250_preamble_ibs(submit, queue->hw_ip);
   unsigned post = 0;
   for (unsigned c = 0; c < submit->cs_count; c++)
      post += bc250_unit_ibs(submit, queue->hw_ip, first_ip, preamble_ibs, c);
   struct bc250_share cont_share = {0};
   bool cont_valid = true;
   for (unsigned i = 0; i < cont_n; i++) {
      if (cont_ibs[i].chains_out || !bc250_ib_bytes(ws, &cont_ibs[i].ib)) {
         cont_valid = false;
         break;
      }
      bc250_share_add(&cont_share, &cont_ibs[i], copy_all);
   }
   struct bc250_share tail = {0};
   bool tail_chains_out = false;
   for (unsigned i = post; i < n; i++) {
      bc250_share_add(&tail, &ibs[i], copy_all);
      tail_chains_out |= ibs[i].chains_out;
   }
   const uint64_t tail_dw = tail_chains_out ? 0 : tail.dw;
   unsigned k = 0, at = 0;
   bool last_chains_out = false;
   struct bc250_part part = {0};
   for (unsigned c = 0; c < submit->cs_count; c++) {
      const unsigned end = at + bc250_unit_ibs(submit, queue->hw_ip, first_ip, preamble_ibs, c);
      if (end == at)
         continue;
      bool unit_has_chain = false;
      for (unsigned i = at; i < end; i++) {
         if (ibs[i].chains_out) {
            unit_has_chain = true;
            break;
         }
      }

      if (!unit_has_chain) {
         struct bc250_share unit = {0};
         for (unsigned i = at; i < end; i++)
            bc250_share_add(&unit, &ibs[i], copy_all);
         if (at > part.first &&
             bc250_ib1_padded(part.share.dw + unit.dw + tail_dw + write_dw, padded || part.has_head_wait, pad_mask,
                              NULL) > limit) {
            part.end = at;
            bc250_push_part(parts, &k, &last_chains_out, &part);
            part = (struct bc250_part){.first = at};
         }
         /* Any split part after Part 0 starts a new kernel SubmitCommand and needs continue_preamble_cs. */
         const bool needs_cont = at == part.first && k > 0 && cont_n > 0;
         const bool needs_head = at == part.first && k == 0 && head_dw > 0;
         if (needs_cont && !cont_valid)
            return 0;
         const uint64_t prefix_dw = (needs_cont ? cont_share.dw : 0) + (needs_head ? head_dw : 0);
         if (at == part.first) {
            const uint64_t alone =
               bc250_ib1_padded(prefix_dw + unit.dw + tail_dw + write_dw, padded || needs_head, pad_mask, NULL);
            if (alone > limit) {
               amdgpu_wddm_log("bc250: CS %u of %u needs an IB1 of %" PRIu64 " dwords, above the IB_SIZE field (%" PRIu64
                               "): a split at CS boundaries cannot help\n",
                               c + 1, submit->cs_count, alone, limit);
               return 0;
            }
         }
         if (needs_head) {
            part.has_head_wait = true;
            part.share.dw += head_dw;
         }
         if (needs_cont) {
            part.has_cont_preamble = true;
            part.share.dw += cont_share.dw;
            part.share.calls += cont_share.calls;
            part.share.copies += cont_share.copies;
            part.share.nested += cont_share.nested;
         }
         part.share.dw += unit.dw;
         part.share.calls += unit.calls;
         part.share.copies += unit.copies;
         part.share.nested += unit.nested;
      } else {
         unsigned seg_start = at;
         while (seg_start < end) {
            unsigned seg_end = seg_start;
            bool seg_chains_out = false;
            struct bc250_share seg = {0};
            while (seg_end < end) {
               bc250_share_add(&seg, &ibs[seg_end], copy_all);
               const bool ch = ibs[seg_end].chains_out;
               seg_end++;
               if (ch) {
                  seg_chains_out = true;
                  break;
               }
            }
            const uint64_t suffix_dw = seg_chains_out ? 0 : (tail_dw + write_dw);
            const bool seg_padded_cur = seg_chains_out ? (!copy_all || part.has_head_wait) : (padded || part.has_head_wait);
            if (seg_start > part.first &&
                bc250_ib1_padded(part.share.dw + seg.dw + suffix_dw, seg_padded_cur, pad_mask, NULL) > limit) {
               part.end = seg_start;
               bc250_push_part(parts, &k, &last_chains_out, &part);
               part = (struct bc250_part){.first = seg_start};
            }
            /* Any split part after Part 0 (whether a new CS after an earlier split/chains_out or a mid-CS
             * continuation after a chains_out IB) runs in a new kernel SubmitCommand and needs continue_preamble_cs. */
            const bool needs_cont = seg_start == part.first && k > 0 && cont_n > 0;
            const bool needs_head = seg_start == part.first && k == 0 && head_dw > 0;
            if (needs_cont && !cont_valid)
               return 0;
            const uint64_t prefix_dw = (needs_cont ? cont_share.dw : 0) + (needs_head ? head_dw : 0);
            if (seg_start == part.first) {
               const bool seg_padded = seg_chains_out ? (!copy_all || needs_head) : (padded || needs_head);
               const uint64_t alone = bc250_ib1_padded(prefix_dw + seg.dw + suffix_dw, seg_padded, pad_mask, NULL);
               if (alone > limit) {
                  amdgpu_wddm_log("bc250: CS %u of %u needs an IB1 of %" PRIu64 " dwords, above the IB_SIZE field (%" PRIu64
                                  "): a split at CS boundaries cannot help\n",
                                  c + 1, submit->cs_count, alone, limit);
                  return 0;
               }
            }
            if (needs_head) {
               part.has_head_wait = true;
               part.share.dw += head_dw;
            }
            if (needs_cont) {
               part.has_cont_preamble = true;
               part.share.dw += cont_share.dw;
               part.share.calls += cont_share.calls;
               part.share.copies += cont_share.copies;
               part.share.nested += cont_share.nested;
            }
            part.share.dw += seg.dw;
            part.share.calls += seg.calls;
            part.share.copies += seg.copies;
            part.share.nested += seg.nested;
            seg_start = seg_end;
            if (seg_chains_out) {
               part.end = seg_end;
               part.chains_out = true;
               bc250_push_part(parts, &k, &last_chains_out, &part);
               part = (struct bc250_part){.first = seg_end};
            }
         }
      }
      at = end;
   }
   if (at > part.first) {
      part.end = at;
      bc250_push_part(parts, &k, &last_chains_out, &part);
   }
   if (!tail_chains_out) {
      if ((k == 0 || last_chains_out) && (tail.dw > 0 || gpu_progress)) {
         const bool needs_head = k == 0 && head_dw > 0;
         const uint64_t tail_only =
            bc250_ib1_padded((needs_head ? head_dw : 0) + tail.dw + write_dw, padded || needs_head, pad_mask, NULL);
         if (tail_only > limit) {
            amdgpu_wddm_log("bc250: postamble needs an IB1 of %" PRIu64 " dwords, above the IB_SIZE field (%" PRIu64
                            ")\n",
                            tail_only, limit);
            return 0;
         }
         const struct bc250_part tail_part = {
            .first = post,
            .end = post,
            .has_head_wait = needs_head,
            .share = { .dw = needs_head ? head_dw : 0 },
         };
         bc250_push_part(parts, &k, &last_chains_out, &tail_part);
      }
   } else {
      unsigned seg_start = post;
      while (seg_start < n) {
         unsigned seg_end = seg_start;
         bool seg_chains_out = false;
         const bool needs_head = k == 0 && head_dw > 0;
         struct bc250_share seg = { .dw = needs_head ? head_dw : 0 };
         while (seg_end < n) {
            struct bc250_share next = {0};
            bc250_share_add(&next, &ibs[seg_end], copy_all);
            const bool ch = ibs[seg_end].chains_out;
            const uint64_t next_suffix = (!ch && seg_end + 1 == n) ? write_dw : 0;
            const bool next_padded = ch ? (!copy_all || needs_head) : (padded || needs_head);
            if (seg_end > seg_start &&
                bc250_ib1_padded(seg.dw + next.dw + next_suffix, next_padded, pad_mask, NULL) > limit)
               break;
            seg.dw += next.dw;
            seg.calls += next.calls;
            seg.copies += next.copies;
            seg.nested += next.nested;
            seg_end++;
            if (ch) {
               seg_chains_out = true;
               break;
            }
         }
         const uint64_t suffix_dw = (!seg_chains_out && seg_end == n) ? write_dw : 0;
         const bool seg_padded = seg_chains_out ? (!copy_all || needs_head) : (padded || needs_head);
         const uint64_t alone = bc250_ib1_padded(seg.dw + suffix_dw, seg_padded, pad_mask, NULL);
         if (alone > limit) {
            amdgpu_wddm_log("bc250: postamble needs an IB1 of %" PRIu64 " dwords, above the IB_SIZE field (%" PRIu64
                            ")\n",
                            alone, limit);
            return 0;
         }
         const struct bc250_part post_part = {
            .first = seg_start,
            .end = seg_end,
            .chains_out = seg_chains_out,
            .has_head_wait = needs_head,
            .share = seg,
         };
         bc250_push_part(parts, &k, &last_chains_out, &post_part);
         seg_start = seg_end;
      }
      if (last_chains_out && gpu_progress) {
         const struct bc250_part prog_part = {
            .first = n,
            .end = n,
         };
         bc250_push_part(parts, &k, &last_chains_out, &prog_part);
      }
   }
   if (!k)
      return 0;
   if (k > ws->bc250_gather_slots) {
      amdgpu_wddm_log("bc250: a split of %" PRIu64 " dwords needs %u gather slots, the ring has %u\n", total, k,
                      ws->bc250_gather_slots);
      return 0;
   }
   for (unsigned j = 0; j < k; j++) {
      struct bc250_share *share = &parts[j].share;
      parts[j].has_postamble = !parts[j].chains_out && !tail_chains_out && post < n &&
                               (!submit->is_gang || j == k - 1);
      parts[j].has_progress = !parts[j].chains_out && j == k - 1 && gpu_progress;
      const uint64_t body =
         share->dw + (parts[j].has_postamble ? tail.dw : 0) + (parts[j].has_progress ? write_dw : 0);
      const bool part_padded =
         parts[j].chains_out ? (!copy_all || parts[j].has_head_wait) : (padded || parts[j].has_head_wait);
      share->dw = bc250_ib1_padded(body, part_padded, pad_mask, &parts[j].pad);
      if (parts[j].has_postamble) {
         share->calls += tail.calls;
         share->copies += tail.copies;
         share->nested += tail.nested;
      }
      if (!share->dw || share->dw > limit)
         return 0;
   }
   *post_first = post;
   return k;
}

static void radv_wddm2_gather_replace_busy(struct radv_wddm2_winsys *ws, struct radv_wddm2_queue *queue,
                                           struct bc250_gather_slot *slot, uint64_t observed);

/* BD-564 / BD-577: a submission whose one IB1 would exceed IB_SIZE or cross a CHAIN=1 tail-jump boundary goes
 * to the kernel as several IB1s, one SubmitCommand each, in order, on the queue's context: the parts of
 * bc250_plan_parts. Each part takes a gather slot: part 0 the slot the caller retired, part j the j-th after it.
 * Everything the host can refuse before the kernel is done for every part first: the plan, each slot retired
 * (or replaced, as the caller does for part 0), each gather BO big enough and written. A refusal there submits
 * nothing. The progress write is the last packet of the last part only, and only the last part names the written
 * primaries: in-order execution on the context makes the end of the last part the end of all. The caller's
 * waits come before part 0 and its signals after the last part, as for one IB1. *slots_used is the number of
 * parts the kernel accepted: all of them on success, those before the refusal on a failure of SubmitCommand. */
enum bc250_submit_kind {
   BC250_SUBMIT_EMPTY = 0,
   BC250_SUBMIT_MULTI_IB,
   BC250_SUBMIT_SINGLE_IB1,
   BC250_SUBMIT_SPLIT_GATHER,
};

struct bc250_prepared_submit {
   enum bc250_submit_kind kind;
   struct radv_wddm2_queue *queue;
   const struct radv_winsys_submit_info *submit;
   const struct radv_winsys_submit_info *primaries_submit;
   const struct radv_winsys_submit_markers *markers;
   uint32_t history_handle;
   bool use_markers;
   bool no_mem_sync;
   uint64_t progress_value;
   bool gpu_progress;
   uint64_t head_wait_value;
   bool has_head_wait;
   unsigned n;
   struct bc250_submit_ib local_ibs[16];
   struct bc250_submit_ib *ibs;
   /* BC250_SUBMIT_MULTI_IB */
   unsigned non_empty;
   unsigned batch_max;
   bool multi_batch;
   struct bc250_ib_entry cont_entries[BC250_SUBMIT_MAX_IBS];
   unsigned cont_count;
   struct bc250_ib_entry head_wait_entry;
   struct bc250_ib_entry progress_entry;
   /* BC250_SUBMIT_SINGLE_IB1 */
   uint64_t va;
   uint32_t bytes;
   bool direct;
   unsigned calls, copies, nested;
   uint64_t copied_dw;
   bool copy_all;
   const uint32_t *trace_dw;
   /* BC250_SUBMIT_SPLIT_GATHER */
   struct bc250_part parts[BC250_GATHER_SLOTS_MAX];
   struct bc250_gather_slot *split_slots[BC250_GATHER_SLOTS_MAX];
   unsigned split_k;
   unsigned split_post;
   unsigned split_cont_n;
   bool attach_markers_part0;
   uint64_t total_dw;
   char split_sizes[16 * BC250_GATHER_SLOTS_MAX];
};

/* BD-564 / BD-577: prepare a split submission into gather slots with zero kernel SubmitCommand calls. */
static NTSTATUS
bc250_prepare_split(struct radv_wddm2_winsys *ws, struct bc250_prepared_submit *prep, uint64_t observed)
{
   struct radv_wddm2_queue *queue = prep->queue;
   const struct radv_winsys_submit_info *submit = prep->submit;
   const struct bc250_submit_ib *ibs = prep->ibs;
   const unsigned n = prep->n;
   const bool copy_all = prep->copy_all;
   const uint64_t progress_value = prep->progress_value;
   const struct radv_winsys_submit_markers *markers = prep->use_markers ? prep->markers : NULL;
   struct bc250_submit_ib local_cont[8];
   struct bc250_submit_ib *cont_ibs = local_cont;
   unsigned cont_n = 0;
   NTSTATUS status = STATUS_SUCCESS;

   if (submit->continue_preamble_count > 0) {
      if (!bc250_collect_continue_array(submit->continue_preamble_cs, submit->continue_preamble_count, queue->hw_ip,
                                        submit->is_gang, local_cont, &cont_n, ARRAY_SIZE(local_cont))) {
         if (markers)
            radv_wddm2_note_markers_refused(ws, "split-submit");
         p_atomic_inc(&ws->submit_stats.split_refused);
         return STATUS_INVALID_PARAMETER;
      }
      if (cont_n > ARRAY_SIZE(local_cont)) {
         const unsigned cont_req = cont_n;
         cont_ibs = malloc((size_t)cont_req * sizeof(*cont_ibs));
         if (!cont_ibs) {
            if (markers)
               radv_wddm2_note_markers_refused(ws, "split-submit");
            p_atomic_inc(&ws->submit_stats.split_refused);
            return STATUS_NO_MEMORY;
         }
         cont_n = 0;
         if (!bc250_collect_continue_array(submit->continue_preamble_cs, submit->continue_preamble_count, queue->hw_ip,
                                           submit->is_gang, cont_ibs, &cont_n, cont_req)) {
            free(cont_ibs);
            if (markers)
               radv_wddm2_note_markers_refused(ws, "split-submit");
            p_atomic_inc(&ws->submit_stats.split_refused);
            return STATUS_INVALID_PARAMETER;
         }
      }
   }

   unsigned post = n;
   const unsigned k = bc250_plan_parts(ws, queue, submit, ibs, n, cont_ibs, cont_n, copy_all,
                                       progress_value != 0, prep->has_head_wait, prep->total_dw, prep->parts, &post);
   if (!k) {
      if (markers)
         radv_wddm2_note_markers_refused(ws, "split-submit");
      p_atomic_inc(&ws->submit_stats.split_refused);
      status = STATUS_INVALID_PARAMETER;
      goto done;
   }
   /* BD-506 Refusal Rule R3: attach markers to Part 0 only when Part 0 executes all user commands and
    * Part 1 is purely an internal progress-write tail (single chains_out compute CB + GPU progress).
    * Any split across multiple user/postamble parts refuses markers cleanly. */
   const bool attach_markers_part0 = markers != NULL && k == 2 && prep->parts[0].end > prep->parts[0].first &&
                                     prep->parts[0].end <= post && prep->parts[1].first == prep->parts[1].end &&
                                     !prep->parts[1].has_postamble && prep->parts[1].has_progress;
   if (markers && !attach_markers_part0) {
      radv_wddm2_note_markers_refused(ws, "split-submit");
      prep->use_markers = false;
      prep->markers = NULL;
      prep->history_handle = 0u;
   }
   prep->attach_markers_part0 = attach_markers_part0;
   for (unsigned j = 0; j < k; j++) {
      const struct bc250_share *share = &prep->parts[j].share;
      const unsigned part_ibs = (prep->parts[j].has_cont_preamble ? cont_n : 0) +
                                (prep->parts[j].end - prep->parts[j].first) +
                                (prep->parts[j].has_postamble ? (n - post) : 0);
      prep->split_slots[j] = &queue->bc250_gather[(queue->bc250_gather_index + j) % ws->bc250_gather_slots];
      /* The CPU overwrites this slot's IB next: its job must have retired, or the slot takes another BO. */
      if (j && prep->split_slots[j]->retire_value && observed < prep->split_slots[j]->retire_value)
         radv_wddm2_gather_replace_busy(ws, queue, prep->split_slots[j], observed);
      status = bc250_gather_reserve(ws, prep->split_slots[j], (uint32_t)(share->dw * 4), part_ibs, share->calls,
                                    share->copies);
      if (!NT_SUCCESS(status)) {
         p_atomic_inc(&ws->submit_stats.split_refused);
         goto done;
      }
   }
   prep->split_sizes[0] = '\0';
   int used = 0;
   for (unsigned j = 0; j < k; j++) {
      const struct bc250_share *share = &prep->parts[j].share;
      const unsigned part_ibs = (prep->parts[j].has_cont_preamble ? cont_n : 0) +
                                (prep->parts[j].end - prep->parts[j].first) +
                                (prep->parts[j].has_postamble ? (n - post) : 0);
      uint8_t *dst = prep->split_slots[j]->map;
      if (prep->parts[j].has_head_wait)
         dst = bc250_emit_head_wait(dst, queue->hw_ip, queue->bc250_progress_va, prep->head_wait_value);
      if (prep->parts[j].has_cont_preamble)
         dst = bc250_emit_ibs(ws, cont_ibs, 0, cont_n, copy_all, dst);
      if (prep->parts[j].chains_out) {
         bc250_emit_chained_ibs(ws, ibs, prep->parts[j].first, prep->parts[j].end, copy_all, prep->parts[j].pad, dst);
      } else {
         dst = bc250_emit_ibs(ws, ibs, prep->parts[j].first, prep->parts[j].end, copy_all, dst);
         if (prep->parts[j].has_postamble)
            dst = bc250_emit_ibs(ws, ibs, post, n, copy_all, dst);
         bc250_emit_tail(queue, dst, prep->parts[j].pad, prep->parts[j].has_progress ? progress_value : 0);
      }
      bc250_gather_max(queue, share->dw, part_ibs, share->calls, share->copies, share->nested);
      if (used >= 0 && (size_t)used < sizeof(prep->split_sizes))
         used += snprintf(prep->split_sizes + used, sizeof(prep->split_sizes) - used, "%s%" PRIu64, j ? "/" : "",
                          share->dw);
   }
   prep->kind = BC250_SUBMIT_SPLIT_GATHER;
   prep->split_k = k;
   prep->split_post = post;
   prep->split_cont_n = cont_n;
   status = STATUS_SUCCESS;
done:
   if (cont_ibs != local_cont)
      free(cont_ibs);
   return status;
}

/* The IB2 fallback of a submission that calls IB2s: copies of its n IBs went into its IB1 instead of calls (an
 * IB that calls an IB2 itself, nested of them, or one outside IB_BASE/IB_SIZE), copied_dw dwords. Counted in
 * bc250_inline_submits, with a notice for the first 16 and then for each power of two. bc250_commit_submit
 * notes it once its IB1 is written, or once the kernel has accepted every part of a split. */
static void
bc250_note_fallback(struct radv_wddm2_winsys *ws, bool copy_all, unsigned copies, unsigned n, unsigned nested,
                    uint64_t copied_dw)
{
   if (copy_all || !copies)
      return;
   const uint64_t count = p_atomic_inc_return(&ws->bc250_inline_submits);
   if (count <= 16 || util_is_power_of_two_or_zero64(count))
      radv_wddm2_notice("IB2 fallback: %u of %u IBs copied into the IB1 (%u call an IB2 themselves, %u"
                        " outside IB_BASE/IB_SIZE), %" PRIu64 " dwords; %" PRIu64 " such submissions so far",
                        copies, n, nested, copies - nested, copied_dw, count);
}

/* Phase 1 (prepare): validate every IB, reserve and populate any gather slot BOs, with zero kernel
 * SubmitCommand calls. A failure here leaves both rings untouched. */
static NTSTATUS
bc250_prepare_submit(struct radv_wddm2_ctx *ctx, struct radv_wddm2_queue *queue,
                     const struct radv_winsys_submit_info *submit, uint64_t progress_value,
                     uint64_t head_wait_value, uint64_t observed, struct bc250_prepared_submit *prep)
{
   struct radv_wddm2_winsys *ws = ctx->ws;
   unsigned i;
   NTSTATUS status;

   /* Initialize only the common header fields (avoid ~3 KiB memset per submit; each kind branch
    * populates every field read by bc250_commit_submit / bc250_prepare_split). */
   prep->kind = BC250_SUBMIT_EMPTY;
   prep->queue = queue;
   prep->submit = submit;
   prep->markers = NULL;
   prep->history_handle = 0u;
   prep->use_markers = false;
   prep->progress_value = progress_value;
   prep->gpu_progress = progress_value != 0;
   prep->head_wait_value = head_wait_value;
   prep->has_head_wait = head_wait_value != 0;
   prep->head_wait_entry = (struct bc250_ib_entry){0};
   prep->progress_entry = (struct bc250_ib_entry){0};
   prep->n = 0;
   prep->ibs = prep->local_ibs;

   if (queue->hw_ip == AMD_IP_VCN_ENC && (progress_value != 0 || head_wait_value != 0))
      return STATUS_INVALID_PARAMETER;

   const bool is_gang_ace = submit->is_gang && queue->hw_ip == AMD_IP_COMPUTE;
   prep->primaries_submit = is_gang_ace ? NULL : submit;
   /* Non-GL2_BYPASS application ReBAR BOs (DEVICE_LOCAL | HOST_VISIBLE), shader arenas
    * (radv_shader.c arena->bo), descriptor pools (radv_descriptor_pool.c pool->bo), and DGC IES
    * tables (radv_dgc.c set->bo) stay in MTYPE_NC VRAM for full 2 MiB GL2 caching and rely on
    * initial_preamble_cs emitting AC_BARRIER_INV_L2 before shaders/TC/SQC run. Only opt into
    * BC250_S_NO_MEM_SYNC when this ring actually carries an IP-matching initial_preamble_cs
    * (never on radv_queue_internal_submit() where initial_preamble_count == 0 or gang-wait-only
    * preambles, and never on VCN unified queues). */
   bool has_ip_initial_preamble = false;
   for (unsigned p = 0; p < submit->initial_preamble_count; p++) {
      const struct radv_winsys_cs *pre = radv_winsys_cs(submit->initial_preamble_cs[p]);
      if (pre && pre->hw_ip == queue->hw_ip && !pre->is_gang_wait_preamble) {
         has_ip_initial_preamble = true;
         break;
      }
   }
   prep->no_mem_sync = queue->hw_ip != AMD_IP_VCN_ENC && ws->bc250_no_mem_sync && has_ip_initial_preamble;

   /* Single-pass collection into stack-local local_ibs[16]; only overflow (>16 IBs) grows
    * queue->bc250_ibs and runs a second pass. */
   if (!bc250_collect_submit(submit, queue->hw_ip, prep->local_ibs, &prep->n, ARRAY_SIZE(prep->local_ibs)))
      return STATUS_INVALID_PARAMETER;
   if (prep->n > ARRAY_SIZE(prep->local_ibs)) {
      const unsigned required = prep->n;
      if (required > queue->bc250_ib_capacity) {
         size_t capacity = MAX2((size_t)required, (size_t)queue->bc250_ib_capacity * 2);
         if (capacity > UINT_MAX || capacity > SIZE_MAX / sizeof(*prep->ibs))
            return STATUS_NO_MEMORY;
         void *replacement = realloc(queue->bc250_ibs, capacity * sizeof(*prep->ibs));
         if (!replacement)
            return STATUS_NO_MEMORY;
         queue->bc250_ibs = replacement;
         queue->bc250_ib_capacity = (unsigned)capacity;
         amdgpu_wddm_log("bc250: IB collection capacity=%u required=%u\n",
                 queue->bc250_ib_capacity, required);
      }
      prep->ibs = queue->bc250_ibs;
      prep->n = 0;
      if (!bc250_collect_submit(submit, queue->hw_ip, prep->ibs, &prep->n, required))
         return STATUS_INVALID_PARAMETER;
      assert(prep->n == required);
   }
   const unsigned n = prep->n;
   const struct bc250_submit_ib *ibs = prep->ibs;
   if (n == 0 && !prep->gpu_progress) {
      if (!is_gang_ace && submit->bc250_markers)
         radv_wddm2_note_markers_refused(ws, "empty-ib");
      prep->kind = BC250_SUBMIT_EMPTY;
      return STATUS_SUCCESS;
   }

   /* Validate optional BD-506 marker annotation (Refusal Rule R3); leader ring only. */
   prep->markers = is_gang_ace ? NULL : submit->bc250_markers;
   if (prep->markers) {
      if (!ws->host.dispatch) {
         radv_wddm2_note_markers_refused(ws, "no-host-dispatch");
      } else if (prep->markers->history_bo) {
         struct radv_wddm2_bo *hbo = radv_wddm2_bo(prep->markers->history_bo);
         if (!hbo->is_history_buffer || !hbo->base.handle) {
            radv_wddm2_note_markers_refused(ws, "invalid-history-bo");
         } else {
            prep->history_handle = hbo->base.handle;
            prep->use_markers = true;
         }
      } else if (prep->markers->marker_log_type == 0u) {
         prep->use_markers = true;
      } else {
         radv_wddm2_note_markers_refused(ws, "missing-history-bo");
      }
   }

   /* Native multi-IB BC2S fast path: when KMD advertises BC250_CAPS_F_MULTI_IB_SUBMIT, submit all
    * non-empty IBs directly on the hardware ring in native BC2S batches of up to 16 entries with zero
    * IB2 gather indirection and zero CPU CS copies. Even CHAIN=1 compute/GFX IBs return cleanly to the
    * ring before the next BC2S entry executes, and > 15 IBs chunk into consecutive native batches
    * using 0 gather slots for non-final batches and at most 1 gather slot for the final progress tail.
    * Gang submits stay on this path too: intra-submission continuation batches exclude
    * gang_wait_preamble_cs and postamble_cs sits only at [post, n) (final batch).
    * VCN unified queues (AMD_IP_VCN_ENC) ALWAYS take native BC2S multi-IB so no PM4 IB2 gather or
    * PM4 NOP padding is ever emitted into a VCN command stream. */
   const bool use_multi_ib =
      queue->hw_ip == AMD_IP_VCN_ENC ||
      (ws->bc250_multi_ib_submit && !ws->bc250_gather_copy && !ws->bc250_ib_dwords_cap);
   if (use_multi_ib) {
      prep->cont_count = 0;
      unsigned non_empty = 0;
      for (i = 0; i < n; i++) {
         const struct radv_winsys_ib *ib = &ibs[i].ib;
         if (!ib->cdw)
            continue;
         if (ib->cdw > G_3F3_IB_SIZE(UINT32_MAX)) {
            if (prep->use_markers)
               radv_wddm2_note_markers_refused(ws, "ib1-oversize");
            amdgpu_wddm_log("bc250: multi-IB entry %u exceeds IB_SIZE field: %u dwords\n", i, ib->cdw);
            return STATUS_INVALID_PARAMETER;
         }
         if (ib->va == 0 || (ib->va & 3ull) != 0 || !bc250_ib_in_bo(ib)) {
            amdgpu_wddm_log("bc250: multi-IB entry %u invalid (bo=%p va=0x%" PRIx64 " cdw=%u)\n", i,
                            (const void *)ib->bo, ib->va, ib->cdw);
            return STATUS_INVALID_PARAMETER;
         }
         non_empty++;
      }
      if (non_empty == 0 && !prep->gpu_progress) {
         if (prep->use_markers)
            radv_wddm2_note_markers_refused(ws, "empty-ib");
         amdgpu_wddm_log("bc250: multi-IB submission has 0 non-empty IBs\n");
         return STATUS_INVALID_PARAMETER;
      }

      unsigned batch_max = ws->bc250_multi_ib_submit ? BC250_SUBMIT_MAX_IBS : 1u;
      if (submit->ip_type == AMD_IP_VCN_ENC) {
         const unsigned limit = ws->gpu_info.max_submitted_ibs[AMD_IP_VCN_ENC];
         if (!limit || limit > BC250_SUBMIT_MAX_IBS)
            return STATUS_INVALID_PARAMETER;
         batch_max = MIN2(batch_max, limit);
      }
      const unsigned extra_ibs = (prep->has_head_wait ? 1u : 0u) + (prep->gpu_progress ? 1u : 0u);
      const bool multi_batch = (non_empty + extra_ibs) > batch_max;
      prep->batch_max = batch_max;
      if (multi_batch) {
         if (prep->use_markers) {
            radv_wddm2_note_markers_refused(ws, "split-submit");
            prep->use_markers = false;
         }
         if (submit->continue_preamble_count > 0) {
            struct bc250_submit_ib local_cont[BC250_SUBMIT_MAX_IBS];
            struct bc250_submit_ib *cont_ibs = local_cont;
            unsigned cont_n = 0;
            bool ok = bc250_collect_continue_array(submit->continue_preamble_cs, submit->continue_preamble_count,
                                                   queue->hw_ip, submit->is_gang, local_cont, &cont_n,
                                                   ARRAY_SIZE(local_cont));
            if (ok && cont_n > ARRAY_SIZE(local_cont)) {
               const unsigned cont_req = cont_n;
               cont_ibs = malloc((size_t)cont_req * sizeof(*cont_ibs));
               if (!cont_ibs) {
                  p_atomic_inc(&ws->submit_stats.split_refused);
                  return STATUS_NO_MEMORY;
               }
               cont_n = 0;
               ok = bc250_collect_continue_array(submit->continue_preamble_cs, submit->continue_preamble_count,
                                                 queue->hw_ip, submit->is_gang, cont_ibs, &cont_n, cont_req);
            }
            if (ok) {
               for (unsigned ci = 0; ci < cont_n; ci++) {
                  const struct radv_winsys_ib *cib = &cont_ibs[ci].ib;
                  if (!cib->cdw)
                     continue;
                  if (cib->cdw > G_3F3_IB_SIZE(UINT32_MAX) || cib->va == 0 || (cib->va & 3ull) != 0 ||
                      !bc250_ib_in_bo(cib) || prep->cont_count >= batch_max - 1u) {
                     if (cont_ibs != local_cont)
                        free(cont_ibs);
                     p_atomic_inc(&ws->submit_stats.split_refused);
                     return STATUS_INVALID_PARAMETER;
                  }
                  prep->cont_entries[prep->cont_count].va = cib->va;
                  prep->cont_entries[prep->cont_count].bytes = cib->cdw * 4u;
                  prep->cont_count++;
               }
            }
            if (cont_ibs != local_cont)
               free(cont_ibs);
            if (!ok) {
               p_atomic_inc(&ws->submit_stats.split_refused);
               return STATUS_INVALID_PARAMETER;
            }
         }
      }

      if (prep->has_head_wait || prep->gpu_progress) {
         const uint32_t pad_mask = ws->gpu_info.ip[queue->hw_ip].ib_pad_dw_mask;
         unsigned head_pad = 0, tail_pad = 0;
         const uint64_t head_dw =
            prep->has_head_wait ? bc250_ib1_padded(BC250_HEAD_WAIT_DW, true, pad_mask, &head_pad) : 0;
         const uint64_t tail_dw =
            prep->gpu_progress ? bc250_ib1_padded(BC250_PROGRESS_WRITE_DW, true, pad_mask, &tail_pad) : 0;
         struct bc250_gather_slot *slot = &queue->bc250_gather[queue->bc250_gather_index];
         status = bc250_gather_reserve(ws, slot, (uint32_t)((head_dw + tail_dw) * 4u),
                                       (prep->has_head_wait ? 1u : 0u) + (prep->gpu_progress ? 1u : 0u), 0u, 0u);
         if (!NT_SUCCESS(status)) {
            if (multi_batch)
               p_atomic_inc(&ws->submit_stats.split_refused);
            return status;
         }
         if (prep->has_head_wait) {
            uint8_t *dst = bc250_emit_head_wait(slot->map, queue->hw_ip, queue->bc250_progress_va, head_wait_value);
            bc250_emit_nops(dst, head_pad);
            prep->head_wait_entry.va = slot->bo->va;
            prep->head_wait_entry.bytes = (uint32_t)(head_dw * 4u);
         }
         if (prep->gpu_progress) {
            bc250_emit_tail(queue, slot->map + head_dw * 4u, tail_pad, progress_value);
            prep->progress_entry.va = slot->bo->va + head_dw * 4u;
            prep->progress_entry.bytes = (uint32_t)(tail_dw * 4u);
         }
      }

      prep->kind = BC250_SUBMIT_MULTI_IB;
      prep->non_empty = non_empty;
      prep->multi_batch = multi_batch;
      return STATUS_SUCCESS;
   }

   prep->calls = 0;
   prep->copies = 0;
   prep->nested = 0;
   prep->copied_dw = 0;
   prep->copy_all = false;
   prep->trace_dw = NULL;
   prep->total_dw = 0;
   prep->direct = n == 1 && !prep->gpu_progress && !prep->has_head_wait;
   if (prep->direct) {
      if (ibs[0].ib.cdw == 0 || ibs[0].ib.cdw > G_3F3_IB_SIZE(UINT32_MAX)) {
         if (prep->use_markers) {
            radv_wddm2_note_markers_refused(ws, "ib1-oversize");
            prep->use_markers = false;
         }
         amdgpu_wddm_log("bc250: direct IB exceeds IB_SIZE field: %u dwords\n", ibs[0].ib.cdw);
         return STATUS_INVALID_PARAMETER;
      }
      if (!bc250_ib_in_bo(&ibs[0].ib)) {
         if (prep->use_markers)
            radv_wddm2_note_markers_refused(ws, "ib-outside-bo");
         amdgpu_wddm_log("bc250: direct IB outside its BO (bo=%p va=0x%" PRIx64 " cdw=%u)\n",
                         (const void *)ibs[0].ib.bo, ibs[0].ib.va, ibs[0].ib.cdw);
         return STATUS_INVALID_PARAMETER;
      }
      prep->va = ibs[0].ib.va;
      prep->bytes = ibs[0].ib.cdw * 4;
   } else {
      prep->copy_all = ws->bc250_gather_copy || queue->hw_ip == AMD_IP_COMPUTE;
      unsigned pad = 0;
      bool need_chain_split = false;
      for (i = 0; i < n; i++) {
         const struct radv_winsys_ib *ib = &ibs[i].ib;
         if (!bc250_ib_bytes(ws, ib))
            return STATUS_INVALID_PARAMETER;
         if (ibs[i].chains_out && (i + 1 < n || prep->gpu_progress))
            need_chain_split = true;
         if (!prep->copy_all && !ib->cdw)
            continue;
         if (bc250_ib_copied(&ibs[i], prep->copy_all)) {
            prep->copied_dw += ib->cdw;
            prep->copies++;
            prep->nested += ibs[i].calls_ib2;
         } else {
            prep->calls++;
         }
      }
      const uint64_t head_wait_dw = prep->has_head_wait ? BC250_HEAD_WAIT_DW : 0;
      prep->total_dw = bc250_ib1_padded(
         head_wait_dw + prep->copied_dw + 4ull * prep->calls + (prep->gpu_progress ? BC250_PROGRESS_WRITE_DW : 0),
         !prep->copy_all || prep->gpu_progress || prep->has_head_wait, ws->gpu_info.ip[queue->hw_ip].ib_pad_dw_mask,
         &pad);
      if (prep->total_dw > G_3F3_IB_SIZE(UINT32_MAX) || need_chain_split)
         return bc250_prepare_split(ws, prep, observed);
      if (prep->total_dw == 0) {
         if (prep->use_markers) {
            radv_wddm2_note_markers_refused(ws, "empty-ib");
            prep->use_markers = false;
         }
         amdgpu_wddm_log("bc250: a gather IB1 of 0 dwords: the submission has no IB to call or copy\n");
         return STATUS_INVALID_PARAMETER;
      }
      bc250_gather_max(queue, prep->total_dw, n, prep->calls, prep->copies, prep->nested);
      prep->bytes = (uint32_t)(prep->total_dw * 4);
      struct bc250_gather_slot *slot = &queue->bc250_gather[queue->bc250_gather_index];
      status = bc250_gather_reserve(ws, slot, prep->bytes, n, prep->calls, prep->copies);
      if (!NT_SUCCESS(status))
         return status;
      uint8_t *dst = slot->map;
      if (prep->has_head_wait)
         dst = bc250_emit_head_wait(dst, queue->hw_ip, queue->bc250_progress_va, head_wait_value);
      if (n > 0 && ibs[n - 1].chains_out) {
         assert(!progress_value);
         bc250_emit_chained_ibs(ws, ibs, 0, n, prep->copy_all, pad, dst);
      } else {
         bc250_emit_tail(queue, bc250_emit_ibs(ws, ibs, 0, n, prep->copy_all, dst), pad, progress_value);
      }
      prep->va = slot->bo->va;
      prep->trace_dw = (const uint32_t *)slot->map;
   }

   {
      const unsigned long cap = ws->bc250_ib_dwords_cap;
      if (!prep->gpu_progress && cap > 0 && cap < 0x100000ul && cap * 4ul < prep->bytes) {
         amdgpu_wddm_log("bc250: IB clamped to %lu dwords (%u were ready)\n", cap, prep->bytes / 4u);
         prep->bytes = (uint32_t)(cap * 4ul);
      }
   }

   prep->kind = BC250_SUBMIT_SINGLE_IB1;
   return STATUS_SUCCESS;
}

/* Phase 2 (commit): hand a prepared submission to the kernel via SubmitCommand / SubmitCommandEx. */
static NTSTATUS
bc250_commit_submit(struct radv_wddm2_winsys *ws, const struct bc250_prepared_submit *prep, unsigned *slots_used)
{
   struct radv_wddm2_queue *queue = prep->queue;
   const struct radv_winsys_submit_info *submit = prep->submit;
   const struct bc250_submit_ib *ibs = prep->ibs;
   const unsigned n = prep->n;
   NTSTATUS status;

   *slots_used = 0;

   if (prep->kind == BC250_SUBMIT_EMPTY) {
      *slots_used = 1;
      return STATUS_SUCCESS;
   }

   if (prep->kind == BC250_SUBMIT_MULTI_IB) {
      const unsigned batch_max = prep->batch_max ? prep->batch_max : (ws->bc250_multi_ib_submit ? BC250_SUBMIT_MAX_IBS : 1u);
      if (!prep->multi_batch) {
         struct bc250_ib_entry entries[BC250_SUBMIT_MAX_IBS];
         unsigned entry_count = 0;
         if (prep->has_head_wait) {
            assert(entry_count < batch_max);
            entries[entry_count++] = prep->head_wait_entry;
         }
         for (unsigned idx = 0; idx < n; idx++) {
            const struct radv_winsys_ib *ib = &ibs[idx].ib;
            if (!ib->cdw)
               continue;
            assert(entry_count < batch_max);
            entries[entry_count].va = ib->va;
            entries[entry_count].bytes = ib->cdw * 4u;
            entry_count++;
         }
         if (prep->gpu_progress) {
            assert(entry_count < batch_max);
            entries[entry_count++] = prep->progress_entry;
         }
         status = bc250_submit_ibs(ws, queue, entries, entry_count, n, prep->no_mem_sync, prep->primaries_submit,
                                   prep->use_markers ? prep->markers : NULL,
                                   prep->use_markers ? prep->history_handle : 0u);
         if (!NT_SUCCESS(status))
            return status;
         if (ws->bc250_trace_submits) {
            bc250_trace_ib1(entries[0].va, entries[0].bytes, entry_count, NULL, true, 0, 0, prep->gpu_progress);
            for (unsigned e = 0; e < entry_count; e++)
               amdgpu_wddm_log("bc250: multi-IB[%u/%u] va=0x%" PRIx64 " %u bytes%s\n", e, entry_count, entries[e].va,
                               entries[e].bytes,
                               (prep->has_head_wait && e == 0u) ? " (head-wait)"
                               : (prep->gpu_progress && e + 1u == entry_count) ? " (progress)"
                                                                               : "");
         }
         *slots_used = (prep->gpu_progress || prep->has_head_wait) ? 1u : 0u;
         return STATUS_SUCCESS;
      }

      const unsigned first_ip = bc250_first_ip_cs(submit, queue->hw_ip);
      const unsigned preamble_ibs = bc250_preamble_ibs(submit, queue->hw_ip);
      unsigned post = 0;
      for (unsigned c = 0; c < submit->cs_count; c++)
         post += bc250_unit_ibs(submit, queue->hw_ip, first_ip, preamble_ibs, c);
      unsigned idx = 0;
      unsigned cs_idx = 0;
      unsigned unit_start = 0;
      unsigned unit_end = submit->cs_count > 0 ? bc250_unit_ibs(submit, queue->hw_ip, first_ip, preamble_ibs, 0) : 0;
      unsigned remaining = prep->non_empty;
      unsigned batch_num = 0;
      bool emitted_progress = !prep->gpu_progress;
      while (remaining > 0 || !emitted_progress) {
         struct bc250_ib_entry entries[BC250_SUBMIT_MAX_IBS];
         unsigned entry_count = 0;
         while (idx < n && !ibs[idx].ib.cdw) {
            idx++;
            while (cs_idx < submit->cs_count && idx >= unit_end) {
               cs_idx++;
               unit_start = unit_end;
               if (cs_idx < submit->cs_count)
                  unit_end += bc250_unit_ibs(submit, queue->hw_ip, first_ip, preamble_ibs, cs_idx);
            }
         }
         /* Prepend head WAIT_REG_MEM strictly on batch 0 before initial_preamble_cs. */
         const bool batch_has_head_wait = (batch_num == 0 && prep->has_head_wait);
         if (batch_has_head_wait)
            entries[entry_count++] = prep->head_wait_entry;
         /* Prepend continue_preamble_cs only when a continuation batch carries user CS work (idx < post),
          * never for a postamble-only or progress-only trailing batch. */
         if (batch_num > 0 && idx < post && remaining > 0) {
            for (unsigned ci = 0; ci < prep->cont_count; ci++)
               entries[entry_count++] = prep->cont_entries[ci];
         }
         const unsigned batch_base = entry_count;
         while (idx < n && entry_count < batch_max) {
            while (cs_idx < submit->cs_count && idx >= unit_end) {
               cs_idx++;
               unit_start = unit_end;
               if (cs_idx < submit->cs_count)
                  unit_end += bc250_unit_ibs(submit, queue->hw_ip, first_ip, preamble_ibs, cs_idx);
            }
            if (!ibs[idx].ib.cdw) {
               idx++;
               continue;
            }
            /* Keep a multi-chunk CS unit whole across batches when it fits in a fresh batch
             * (matching radv_amdgpu_cs.c), avoiding mid-CS CLEAR_STATE under RADV_DEBUG=noibchaining. */
            if (idx < post && idx == unit_start && entry_count > batch_base) {
               unsigned unit_ne = 0;
               for (unsigned u = unit_start; u < unit_end; u++) {
                  if (ibs[u].ib.cdw)
                     unit_ne++;
               }
               if (unit_ne <= batch_max - prep->cont_count &&
                   entry_count + unit_ne > batch_max)
                  break;
            }
            const struct radv_winsys_ib *ib = &ibs[idx++].ib;
            entries[entry_count].va = ib->va;
            entries[entry_count].bytes = ib->cdw * 4u;
            entry_count++;
            remaining--;
         }
         bool batch_has_progress = false;
         if (remaining == 0 && !emitted_progress && entry_count < batch_max) {
            entries[entry_count++] = prep->progress_entry;
            emitted_progress = true;
            batch_has_progress = true;
         }
         const bool is_final = (remaining == 0 && emitted_progress);
         status = bc250_submit_ibs(ws, queue, entries, entry_count, entry_count,
                                   prep->no_mem_sync, (batch_num == 0 || is_final) ? prep->primaries_submit : NULL,
                                   NULL, 0u);
         if (!NT_SUCCESS(status)) {
            if (batch_num > 0 && prep->has_head_wait)
               *slots_used = 1u;
            return status;
         }
         if (ws->bc250_trace_submits) {
            bc250_trace_ib1(entries[0].va, entries[0].bytes, entry_count, NULL, true, 0, 0, batch_has_progress);
            for (unsigned e = 0; e < entry_count; e++)
               amdgpu_wddm_log("bc250: multi-IB[%u/%u] va=0x%" PRIx64 " %u bytes%s\n", e, entry_count, entries[e].va,
                               entries[e].bytes,
                               (batch_has_head_wait && e == 0u) ? " (head-wait)"
                               : (batch_has_progress && e + 1u == entry_count) ? " (progress)"
                                                                               : "");
         }
         batch_num++;
      }
      p_atomic_inc(&ws->submit_stats.splits);
      p_atomic_add(&ws->submit_stats.split_parts, (uint64_t)batch_num);
      *slots_used = (prep->gpu_progress || prep->has_head_wait) ? 1u : 0u;
      return STATUS_SUCCESS;
   }

   if (prep->kind == BC250_SUBMIT_SPLIT_GATHER) {
      const unsigned k = prep->split_k;
      p_atomic_inc(&ws->submit_stats.splits);
      p_atomic_add(&ws->submit_stats.split_parts, (uint64_t)k);
      if (bc250_split_line())
         amdgpu_wddm_log("bc250: submission of %" PRIu64 " dwords split into %u parts (%s) on ip %u%s\n",
                         prep->total_dw, k, prep->split_sizes, (unsigned)queue->hw_ip, bc250_split_cap_note(ws));
      for (unsigned j = 0; j < k; j++) {
         const uint32_t bytes = (uint32_t)(prep->parts[j].share.dw * 4);
         const unsigned part_ibs = (prep->parts[j].has_cont_preamble ? prep->split_cont_n : 0) +
                                   (prep->parts[j].end - prep->parts[j].first) +
                                   (prep->parts[j].has_postamble ? (n - prep->split_post) : 0);
         const struct radv_winsys_submit_markers *part_markers =
            (prep->attach_markers_part0 && j == 0 && prep->use_markers) ? prep->markers : NULL;
         const uint32_t part_history = part_markers ? prep->history_handle : 0u;
         status = bc250_submit_ib1(ws, queue, prep->split_slots[j]->bo->va, bytes, part_ibs, prep->no_mem_sync,
                                   (j == 0 || j == k - 1) ? prep->primaries_submit : NULL, part_markers, part_history);
         if (!NT_SUCCESS(status)) {
            amdgpu_wddm_log("bc250: part %u of %u refused 0x%X after %u accepted\n", j + 1, k, (unsigned)status, j);
            *slots_used = j;
            return status;
         }
         if (ws->bc250_trace_submits)
            bc250_trace_ib1(prep->split_slots[j]->bo->va, bytes, part_ibs, (const uint32_t *)prep->split_slots[j]->map,
                            false, prep->parts[j].share.calls, prep->parts[j].share.copies,
                            prep->parts[j].has_progress && prep->progress_value);
      }
      *slots_used = k;
      bc250_note_fallback(ws, prep->copy_all, prep->copies, n, prep->nested, prep->copied_dw);
      return STATUS_SUCCESS;
   }

   if (!prep->direct)
      bc250_note_fallback(ws, prep->copy_all, prep->copies, n, prep->nested, prep->copied_dw);
   status = bc250_submit_ib1(ws, queue, prep->va, prep->bytes, n, prep->no_mem_sync, prep->primaries_submit,
                             prep->use_markers ? prep->markers : NULL, prep->history_handle);
   if (!NT_SUCCESS(status))
      return status;
   *slots_used = 1;
   if (ws->bc250_trace_submits) {
      const uint32_t *trace_dw = prep->trace_dw;
      if (prep->direct && ibs[0].ib.bo)
         trace_dw = (const uint32_t *)((uint8_t *)ws->base.buffer_map(&ws->base, ibs[0].ib.bo, false, NULL) +
                                       (ibs[0].ib.va - ibs[0].ib.bo->va));
      else if (prep->direct)
         trace_dw = (const uint32_t *)queue->bc250_gather[queue->bc250_gather_index].map;
      bc250_trace_ib1(prep->va, prep->bytes, n, trace_dw, prep->direct, prep->calls, prep->copies, prep->gpu_progress);
   }
   return status;
}

#ifndef D3DDDI_MAX_OBJECT_SIGNALED
#define D3DDDI_MAX_OBJECT_SIGNALED 32
#endif

/* The slots count slots of the gather ring from the queue's index on hold IB1s that the kernel accepted: none
 * of them is written again before the progress value value has retired. */
static void
radv_wddm2_gather_retire(struct radv_wddm2_winsys *ws, struct radv_wddm2_queue *queue, unsigned slots,
                         uint64_t value)
{
   for (unsigned j = 0; j < slots; j++)
      queue->bc250_gather[(queue->bc250_gather_index + j) % ws->bc250_gather_slots].retire_value = value;
}

/* The progress value next_value was signalled after the IB1s that used the slots slots from the queue's index
 * on (one, or the parts of a split), in a call of its own or with the application's signals, or the last of
 * them ends with its GPU write: the slots retire with it, it is the queue's last signal, the embedder learns
 * it, and the next submission takes the slot after them. A failed publication leaves the queue unable to track
 * its work: it never reuses a slot again. */
static VkResult
radv_wddm2_progress_signalled(struct radv_wddm2_winsys *ws, struct radv_wddm2_queue *queue, unsigned slots,
                              uint64_t next_value)
{
   radv_wddm2_gather_retire(ws, queue, slots, next_value);
   queue->bc250_progress.wait_value = next_value;
   if (ws->host.dispatch) {
      struct bc250_host_progress progress = {queue->context_h, queue->bc250_progress.handle, next_value,
                                             queue->bc250_progress.value_map};
      if (ws->host.dispatch(ws->host.userdata, BC250_HOST_PUBLISH_PROGRESS, &progress) < 0) {
         queue->bc250_submit_failed = true;
         return VK_ERROR_DEVICE_LOST;
      }
   }
   queue->bc250_gather_index = (queue->bc250_gather_index + slots) % ws->bc250_gather_slots;
   return VK_SUCCESS;
}

/* R6 (BD-201, DESIGN.md 6.4): the repair signal. The progress value is published before the submit, so
 * that a destroy racing with this submission counts it (that bullet stands: the publication stays where
 * it is). The price is that a submission which then fails leaves a published value nothing will ever
 * write, and every BO holding its own range against that value would wait for it for ever. The queue
 * therefore signals the same value, on the same context, once more. Execution on a context is in order,
 * so when that signal completes every submission the context accepted earlier is done, which is what the
 * value was published to mean.
 *
 * No value is ever marked complete artificially. If the repair signal cannot be sent either, the value
 * stays unproven: proof could then only come from the device state (R4), and the ranges held against it
 * are leaked and counted at teardown (R5) rather than freed under work that may still run. */
static void
radv_wddm2_progress_repair(struct radv_wddm2_winsys *ws, struct radv_wddm2_queue *queue, uint64_t value)
{
   if (!value || !queue->bc250_progress.handle)
      return;
   queue->bc250_progress_repaired = true;
   NTSTATUS status;
   if (queue->handle) {
      const D3DKMT_SUBMITSIGNALSYNCOBJECTSTOHWQUEUE repair = {
         .BroadcastHwQueueCount = 1,
         .BroadcastHwQueueArray = &queue->handle,
         .ObjectCount = 1,
         .ObjectHandleArray = &queue->bc250_progress.handle,
         .FenceValueArray = &value,
      };
      status = BC250_WDDM_CALL(&ws->host, SubmitSignalSyncObjectsToHwQueue, &repair);
   } else if (queue->context_h) {
      const D3DKMT_SIGNALSYNCHRONIZATIONOBJECTFROMGPU2 repair = {
         .ObjectCount = 1,
         .ObjectHandleArray = &queue->bc250_progress.handle,
         .BroadcastContextCount = 1,
         .BroadcastContextArray = &queue->context_h,
         .MonitoredFenceValueArray = &value,
      };
      status = BC250_WDDM_CALL(&ws->host, SignalSynchronizationObjectFromGpu2, &repair);
   } else {
      status = STATUS_INVALID_HANDLE;
   }
   if (NT_SUCCESS(status)) {
      p_atomic_inc(&ws->submit_stats.progress_repairs);
      amdgpu_wddm_log("bc250: repair signal of progress %" PRIu64 " queued on context 0x%x after a failed "
                      "submission\n",
                      value, queue->context_h);
   } else {
      p_atomic_inc(&ws->submit_stats.progress_repairs_failed);
      amdgpu_wddm_log("bc250: the repair signal of progress %" PRIu64 " on context 0x%x failed 0x%X: that value "
                      "stays unproven\n",
                      value, queue->context_h, (unsigned)status);
   }
}

/* BD-254: the slot's gather BO is still in use, by a job that has not retired (observed is below the slot's
 * retirement value). A CPU wait for that job here would run inside vkQueueSubmit, behind GPU work that may
 * wait for a fence the application signals only in a later submission of this thread: the wait could then
 * never end. So the slot takes a free BO instead: a spare whose job has retired, or else none, and the
 * submission creates a new one. The busy BO goes to the spares until its job retires. When the spares are
 * full, the busy BO is released at once: it is an ordinary BO, so VidMm defers its destruction until the
 * commands queued before the destroy finish (R1 of BD-201), and its job was queued before this. Nothing here
 * waits. */
static void
radv_wddm2_gather_replace_busy(struct radv_wddm2_winsys *ws, struct radv_wddm2_queue *queue,
                               struct bc250_gather_slot *slot, uint64_t observed)
{
   p_atomic_inc(&ws->submit_stats.gather_busy);
   if (!slot->bo) {
      /* A direct submission used no gather BO: there is nothing to keep. */
      slot->retire_value = 0;
      return;
   }
   for (unsigned i = 0; i < queue->bc250_gather_spare_count; i++) {
      struct bc250_gather_slot *spare = &queue->bc250_gather_spare[i];
      if (spare->retire_value <= observed) {
         const struct bc250_gather_slot busy = *slot;
         *slot = *spare;
         *spare = busy;
         return;
      }
   }
   if (queue->bc250_gather_spare_count < BC250_GATHER_SPARES_MAX) {
      queue->bc250_gather_spare[queue->bc250_gather_spare_count++] = *slot;
      p_atomic_inc(&ws->submit_stats.gather_spares);
   } else {
      ws->base.buffer_destroy(&ws->base, slot->bo);
      p_atomic_inc(&ws->submit_stats.gather_dropped);
   }
   slot->bo = NULL;
   slot->map = NULL;
   slot->retire_value = 0;
}

/* A sparse bind can precede the first IB. Both operations run under
 * the same queue synchronization. Only a standalone queue can open a
 * device context here. A hosted queue must use its bound context. */
VkResult
radv_wddm2_ensure_compute_context(struct radv_wddm2_ctx *ctx)
{
   struct radv_wddm2_queue *queue = &ctx->per_ip[AMD_IP_COMPUTE].queue;
   if (queue->bc250_init_failed || queue->bc250_submit_failed)
      return VK_ERROR_DEVICE_LOST;
   if (ctx->bindable && (!ctx->bound || ctx->bound_ip != AMD_IP_COMPUTE || !queue->context_h))
      return VK_ERROR_DEVICE_LOST;
   if (queue->context_h)
      return VK_SUCCESS;

   if (radv_wddm2_queue_init(ctx, AMD_IP_COMPUTE, NULL, queue, false, NULL) != VK_SUCCESS || !queue->context_h) {
      /* Keep a failed destroy visible to teardown. Retry only a clean refusal. */
      if (radv_wddm2_queue_holds(queue))
         queue->bc250_init_failed = true;
      else
         radv_wddm2_queue_reset_unbound(ctx->ws, AMD_IP_COMPUTE, queue);
      amdgpu_wddm_log("bc250: no context on the compute node: the compute queue is lost\n");
      return VK_ERROR_DEVICE_LOST;
   }
   amdgpu_wddm_log("bc250: compute queue context 0x%x on node %u\n", queue->context_h, BC250_COMPUTE_NODE);
   return VK_SUCCESS;
}

static VkResult
radv_wddm2_signal_wait_boundary(struct radv_wddm2_winsys *ws, struct radv_wddm2_queue *queue)
{
   if (!queue->vm_fence.handle || !queue->vm_fence.value_map ||
       queue->vm_fence.wait_value >= UINT64_MAX - 1) {
      queue->bc250_submit_failed = true;
      return VK_ERROR_DEVICE_LOST;
   }
   const uint64_t next = queue->vm_fence.wait_value + 1;
   NTSTATUS status;
   if (queue->handle) {
      const D3DKMT_SUBMITSIGNALSYNCOBJECTSTOHWQUEUE signal = {
         .BroadcastHwQueueCount = 1,
         .BroadcastHwQueueArray = &queue->handle,
         .ObjectCount = 1,
         .ObjectHandleArray = &queue->vm_fence.handle,
         .FenceValueArray = &next,
      };
      status = BC250_WDDM_CALL(&ws->host, SubmitSignalSyncObjectsToHwQueue, &signal);
   } else {
      const D3DKMT_SIGNALSYNCHRONIZATIONOBJECTFROMGPU2 signal = {
         .BroadcastContextCount = 1,
         .BroadcastContextArray = &queue->context_h,
         .ObjectCount = 1,
         .ObjectHandleArray = &queue->vm_fence.handle,
         .MonitoredFenceValueArray = &next,
      };
      status = BC250_WDDM_CALL(&ws->host, SignalSynchronizationObjectFromGpu2, &signal);
   }
   if (!NT_SUCCESS(status)) {
      amdgpu_wddm_log("bc250: wait boundary signal refused: NTSTATUS=0x%X, value %" PRIu64 "\n",
                      (unsigned)status, next);
      queue->bc250_submit_failed = true;
      return VK_ERROR_DEVICE_LOST;
   }
   queue->vm_fence.wait_value = next;
   return VK_SUCCESS;
}

static VkResult
radv_wddm2_wait_abort(struct radv_wddm2_queue *queue, bool queued_wait,
                      struct radv_wddm2_queue *ace_queue, bool ace_queued_wait)
{
   if (queued_wait)
      queue->bc250_submit_failed = true;
   if (ace_queued_wait)
      ace_queue->bc250_submit_failed = true;
   return VK_ERROR_DEVICE_LOST;
}

VkResult
radv_wddm2_cs_submit_internal(struct radeon_winsys_ctx *_ctx,
                              const struct radv_winsys_submit_info *submit,
                              uint32_t wait_count, const struct vk_sync_wait *waits,
                              uint32_t signal_count, const struct vk_sync_signal *signals,
                              bool signal_empty_wait)
{
   struct radv_wddm2_ctx *ctx = radv_wddm2_ctx(_ctx);
   struct radv_wddm2_winsys *ws = ctx->ws;
   struct radv_wddm2_queue *queue = &ctx->per_ip[submit->ip_type].queue;
   struct radv_wddm2_queue *ace_queue = &ctx->ace_queue;
   NTSTATUS status;

   if (radv_wddm2_ctx_unbound(ctx))
      return VK_ERROR_VALIDATION_FAILED;
   /* A bound queue has the one context of its bind (radv_wddm2_ctx_bind), on the IP of its family.
    * Work of another IP has no context there and is lost with no host call. */
   if (ctx->bindable && submit->ip_type != ctx->bound_ip)
      return VK_ERROR_DEVICE_LOST;

   if (ws->bc250 && submit->ip_type == AMD_IP_COMPUTE &&
       radv_wddm2_ensure_compute_context(ctx) != VK_SUCCESS)
      return VK_ERROR_DEVICE_LOST;

   if (ws->bc250 && submit->ip_type == AMD_IP_VCN_ENC) {
      if (queue->bc250_init_failed || queue->bc250_submit_failed)
         return VK_ERROR_DEVICE_LOST;
      if (!queue->context_h) {
         if (radv_wddm2_queue_init(ctx, AMD_IP_VCN_ENC, NULL, queue, false, NULL) != VK_SUCCESS ||
             !queue->context_h) {
            /* The init path releases partial objects before any work. A failed
             * destroy keeps its handle for teardown. Do not retry on this queue. */
            if (!radv_wddm2_queue_holds(queue))
               radv_wddm2_queue_reset_unbound(ws, AMD_IP_VCN_ENC, queue);
            queue->bc250_init_failed = true;
            return VK_ERROR_DEVICE_LOST;
         }
         amdgpu_wddm_log("bc250: VCN queue context 0x%x on node %u\n", queue->context_h, BC250_VCN_NODE);
      }
   }

   if (ws->bc250 && queue->bc250_submit_failed)
      return VK_ERROR_DEVICE_LOST;

   /* Destroy a bounded slice of retired BOs and expired cache entries per submit so render/submit
    * threads do not stall on unbounded DestroyAllocation2 bursts (full drain runs on pressure/OOM/teardown). */
   radv_wddm2_deferred_drain_budgeted(ws, RADV_WDDM2_SUBMIT_DRAIN_MAX_BOS, RADV_WDDM2_SUBMIT_DRAIN_MAX_CACHE_PURGES);
   /* The periodic summary: one clock read, the lines only once the period has passed. */
   radv_wddm2_summary_tick(ws);

   assert(queue->context_h != 0 && "Unsupported IP type");

   const bool bc250_gang = ws->bc250 && submit->is_gang && submit->cs_count > 0;
   if (bc250_gang) {
      if (submit->ip_type != AMD_IP_GFX || !ws->gpu_info.ip[AMD_IP_COMPUTE].num_queues ||
          ace_queue->bc250_submit_failed)
         return VK_ERROR_DEVICE_LOST;
      if (!ace_queue->context_h) {
         if (radv_wddm2_queue_init(ctx, AMD_IP_COMPUTE, NULL, ace_queue, ctx->bindable, NULL) != VK_SUCCESS ||
             !ace_queue->context_h || !ace_queue->bc250_progress.value_map) {
            if (radv_wddm2_queue_holds(ace_queue)) {
               ace_queue->bc250_submit_failed = true;
               if (ctx->bindable)
                  ctx->kept = true;
            } else {
               radv_wddm2_queue_reset_unbound(ws, AMD_IP_COMPUTE, ace_queue);
            }
            amdgpu_wddm_log("bc250: no context on the compute node: gang submit lost\n");
            return VK_ERROR_DEVICE_LOST;
         }
         amdgpu_wddm_log("bc250: gang ACE context 0x%x on node %u\n", ace_queue->context_h, BC250_COMPUTE_NODE);
      }
      if (ace_queue->bc250_submit_failed || !ace_queue->bc250_progress.value_map)
         return VK_ERROR_DEVICE_LOST;
   } else if (!ws->bc250 && submit->is_gang && ace_queue->handle == 0) {
      assert(submit->ip_type == AMD_IP_GFX);
      radv_wddm2_queue_init(ctx, AMD_IP_COMPUTE, queue, ace_queue, false, NULL);
      if (ace_queue->handle == 0)
         return VK_ERROR_DEVICE_LOST;
   }

   const uint64_t paging_target = p_atomic_read(&ws->paging_fence_target);
   bool need_paging_wait = false;
   if (ws->paging_fence_h && paging_target > queue->synced_paging_fence) {
      if (ws->paging_fence_cpu_va) {
         const uint64_t seen = p_atomic_read(ws->paging_fence_cpu_va);
         if (seen != UINT64_MAX && seen >= paging_target)
            queue->synced_paging_fence = seen;
         else
            need_paging_wait = true;
      } else {
         need_paging_wait = true;
      }
   }

   bool ace_need_paging_wait = false;
   bool ace_need_gfx_wait = false;
   uint64_t ace_gfx_wait_val = 0;
   if (bc250_gang) {
      if (ws->paging_fence_h && paging_target > ace_queue->synced_paging_fence) {
         if (ws->paging_fence_cpu_va) {
            const uint64_t seen = p_atomic_read(ws->paging_fence_cpu_va);
            if (seen != UINT64_MAX && seen >= paging_target)
               ace_queue->synced_paging_fence = seen;
            else
               ace_need_paging_wait = true;
         } else {
            ace_need_paging_wait = true;
         }
      }
      /* Bound Node 2 ACE lead over unretired Node 0 GFX submissions: within the window, ace_pre_cs
       * already waits in hardware (WAIT_MEM_PREEMPTABLE on gang_sem_bo) for leader_pre_cs without
       * stalling Node 2 on a PASSIVE-level VidSch fence wakeup. Only inject a kernel GFX wait when
       * more than RADV_WDDM2_GANG_MAX_GFX_IN_FLIGHT GFX submissions are unretired so Node 2's TDR
       * timer cannot start far ahead of Node 0. */
      if (queue->bc250_progress.handle && queue->bc250_progress.wait_value) {
         const uint64_t gfx_seen = p_atomic_read(queue->bc250_progress.value_map);
         if (!bc250_host_fence_valid_fast(&ws->host, gfx_seen, "gang gfx progress before wait",
                                          queue->bc250_progress.handle))
            return VK_ERROR_DEVICE_LOST;
         if (radv_wddm2_gang_gfx_wait_target(queue->bc250_progress.wait_value, gfx_seen, &ace_gfx_wait_val))
            ace_need_gfx_wait = true;
      }
   }

   bool queued_wait = false;
   bool ace_queued_wait = false;
   if (wait_count > 0 || need_paging_wait || ace_need_paging_wait || ace_need_gfx_wait) {
      const uint32_t max_waits = wait_count + (need_paging_wait || ace_need_paging_wait ? 1u : 0u) +
                                 (ace_need_gfx_wait ? 1u : 0u);
      STACK_ARRAY(D3DKMT_HANDLE, handles, max_waits);
      STACK_ARRAY(uint64_t, values, max_waits);

      /* BC250_SUBMIT_COALESCE: a wait whose value the fence's CPU mapping already shows needs no GPU
       * wait. The value of a monitored fence of this winsys only grows (a timeline: no reset, and a CPU
       * signal asserts a larger value), so the GPU would pass that wait at once. A wait the CPU does
       * not see complete is queued as before, whichever queue signals it, and so is a fence that
       * reads the lost-device value: the kernel reports that. */
      const bool drop = ws->bc250 && ws->bc250_drop_waits && !queue->handle;
      uint32_t app_count = 0;
      for (uint32_t i = 0; i < wait_count; i++) {
         struct vk_wddm2_monitored_fence *fence = vk_sync_as_wddm2_monitored_fence(waits[i].sync);
         if (drop && fence->value_map) {
            const uint64_t seen = p_atomic_read(fence->value_map);
            if (seen != UINT64_MAX && seen >= waits[i].wait_value)
               continue;
         }
         handles[app_count] = fence->handle;
         values[app_count] = waits[i].wait_value;
         app_count++;
      }
      uint32_t count = app_count;
      if (need_paging_wait) {
         handles[count] = ws->paging_fence_h;
         values[count] = paging_target;
         count++;
      }
      if (count && ws->bc250 && submit->cs_count == 0 && signal_empty_wait &&
          (!queue->vm_fence.handle || !queue->vm_fence.value_map ||
           queue->vm_fence.wait_value >= UINT64_MAX - 1)) {
         STACK_ARRAY_FINISH(handles);
         STACK_ARRAY_FINISH(values);
         return VK_ERROR_DEVICE_LOST;
      }

      if (ws->bc250 && wait_count > 0) {
         p_atomic_add(&ws->submit_stats.wait_objects, (uint64_t)wait_count);
         if (app_count < wait_count)
            p_atomic_add(&ws->submit_stats.wait_dropped, (uint64_t)(wait_count - app_count));
         p_atomic_inc(count ? &ws->submit_stats.wait_calls : &ws->submit_stats.wait_skipped);
      }

      status = STATUS_SUCCESS;
      if (count && queue->handle) {
         D3DKMT_SUBMITWAITFORSYNCOBJECTSTOHWQUEUE wait = {
            .hHwQueue = queue->handle,
            .ObjectCount = count,
            .ObjectHandleArray = handles,
            .FenceValueArray = values,
         };
         status = BC250_WDDM_CALL(&ws->host, SubmitWaitForSyncObjectsToHwQueue, &wait);
      } else if (count) {
         D3DKMT_WAITFORSYNCHRONIZATIONOBJECTFROMGPU wait = {
            .hContext = queue->context_h,
            .ObjectCount = count,
            .ObjectHandleArray = handles,
            .MonitoredFenceValueArray = values,
         };
         status = BC250_WDDM_CALL(&ws->host, WaitForSynchronizationObjectFromGpu, &wait);
      }

      if (NT_SUCCESS(status)) {
         if (count)
            queued_wait = true;
         if (need_paging_wait)
            queue->synced_paging_fence = paging_target;
      }

      /* Queue the same app waits + paging/prior-GFX fences on Node 2 ACE so dxgkrnl holds both
       * contexts until dependencies are ready and never starts Node 2's TDR timer early. */
      if (NT_SUCCESS(status) && bc250_gang) {
         uint32_t ace_count = app_count;
         if (ace_need_paging_wait) {
            handles[ace_count] = ws->paging_fence_h;
            values[ace_count] = paging_target;
            ace_count++;
         }
         if (ace_need_gfx_wait) {
            handles[ace_count] = queue->bc250_progress.handle;
            values[ace_count] = ace_gfx_wait_val;
            ace_count++;
         }
         if (ace_count) {
            p_atomic_add(&ws->submit_stats.wait_objects, (uint64_t)ace_count);
            p_atomic_inc(&ws->submit_stats.wait_calls);
            D3DKMT_WAITFORSYNCHRONIZATIONOBJECTFROMGPU ace_wait = {
               .hContext = ace_queue->context_h,
               .ObjectCount = ace_count,
               .ObjectHandleArray = handles,
               .MonitoredFenceValueArray = values,
            };
            status = BC250_WDDM_CALL(&ws->host, WaitForSynchronizationObjectFromGpu, &ace_wait);
            if (NT_SUCCESS(status)) {
               ace_queued_wait = true;
               if (ace_need_paging_wait)
                  ace_queue->synced_paging_fence = paging_target;
            }
         }
      }

      STACK_ARRAY_FINISH(handles);
      STACK_ARRAY_FINISH(values);

      if (!NT_SUCCESS(status)) {
         amdgpu_wddm_log("bc250: GPU wait refused: NTSTATUS=0x%X, %u fences, ip %u\n", (unsigned)status,
                         count, (unsigned)submit->ip_type);
         if (ws->bc250 && queued_wait)
            queue->bc250_submit_failed = true;
         return VK_ERROR_DEVICE_LOST;
      }
   }

   if (ws->bc250 && submit->cs_count == 0 && queued_wait && signal_empty_wait) {
      const VkResult boundary_res = radv_wddm2_signal_wait_boundary(ws, queue);
      if (boundary_res != VK_SUCCESS)
         return boundary_res;
   }

   bool merge_progress = false;
   uint64_t next_value = 0;
   unsigned slots_used = 0;
   if (submit->cs_count == 0 && ctx->ws->bc250 && submit->bc250_markers)
      radv_wddm2_note_markers_refused(ws, "empty-submit");
   if (submit->cs_count > 0 && ctx->ws->bc250) {
      /* Independent of application signals: the slot being reused must have retired, not the immediately
       * preceding job; CP consumption alone never permits CPU reuse. The CPU mapping of the progress fence
       * tells, with no wait: a slot whose job has not retired takes another BO
       * (radv_wddm2_gather_replace_busy, BD-254), so the ring does not bound how far this thread runs ahead
       * of the GPU. The KMD bounds its own ring apart from it (seven completion records, a polling wait in
       * its SubmitCommand DDI, which dxgkrnl calls). */
      struct bc250_gather_slot *slot = &queue->bc250_gather[queue->bc250_gather_index];
      uint64_t pending_value = queue->bc250_progress.wait_value;
      uint64_t observed = p_atomic_read(queue->bc250_progress.value_map);
      if (!bc250_host_fence_valid_fast(&ws->host,observed,"progress fence before submit",queue->bc250_progress.handle))
         return radv_wddm2_wait_abort(queue, queued_wait, ace_queue, ace_queued_wait);
      radv_wddm2_check_progress(queue, observed, "before submit");
      if (queue->bc250_submit_failed)
         return radv_wddm2_wait_abort(queue, queued_wait, ace_queue, ace_queued_wait);
      const bool want_pipeline_sync =
         submit->bc250_pipeline_sync && (queue->hw_ip == AMD_IP_GFX || queue->hw_ip == AMD_IP_COMPUTE);
      if (want_pipeline_sync && queue->bc250_progress_repaired)
         return radv_wddm2_wait_abort(queue, queued_wait, ace_queue, ace_queued_wait);
      if (ctx->ws->bc250_trace_submits || pending_value == 0)
         amdgpu_wddm_log("bc250: progress before submit previous=%" PRIu64 " observed=%" PRIu64
                         " slot=%u retire=%" PRIu64 " waits=%u signals=%u\n",
                         pending_value, observed, queue->bc250_gather_index,
                         slot->retire_value, wait_count, signal_count);
      if (queue->bc250_progress.wait_value >= UINT64_MAX - 1)
         return radv_wddm2_wait_abort(queue, queued_wait, ace_queue, ace_queued_wait);

      uint64_t ace_observed = 0;
      uint64_t ace_next_value = 0;
      unsigned ace_slots_used = 0;
      if (bc250_gang) {
         if (ace_queue->bc250_submit_failed || !ace_queue->bc250_progress.value_map)
            return radv_wddm2_wait_abort(queue, queued_wait, ace_queue, ace_queued_wait);
         struct bc250_gather_slot *ace_slot = &ace_queue->bc250_gather[ace_queue->bc250_gather_index];
         ace_observed = p_atomic_read(ace_queue->bc250_progress.value_map);
         if (!bc250_host_fence_valid_fast(&ws->host, ace_observed, "gang ACE progress fence before submit",
                                          ace_queue->bc250_progress.handle))
            return radv_wddm2_wait_abort(queue, queued_wait, ace_queue, ace_queued_wait);
         radv_wddm2_check_progress(ace_queue, ace_observed, "gang ACE before submit");
         if (ace_queue->bc250_submit_failed || ace_queue->bc250_progress.wait_value >= UINT64_MAX - 1)
            return radv_wddm2_wait_abort(queue, queued_wait, ace_queue, ace_queued_wait);
         if (ace_slot->retire_value && ace_observed < ace_slot->retire_value)
            radv_wddm2_gather_replace_busy(ws, ace_queue, ace_slot, ace_observed);
         ace_next_value = ace_queue->bc250_progress.wait_value + 1;
      }

      /* The CPU overwrites this slot's IB next: its job must have retired, or the slot takes another BO. */
      if (slot->retire_value && observed < slot->retire_value)
         radv_wddm2_gather_replace_busy(ws, queue, slot, observed);
      /* The progress value of this submission: one more than the last, never the lost-device value
       * UINT64_MAX (checked before anything names it). At one submission per microsecond the 64-bit
       * count lasts 584,000 years: it never wraps, and a value the queue read never goes back
       * (radv_wddm2_check_progress). */
      next_value = queue->bc250_progress.wait_value + 1;
      const bool gpu_progress = queue->bc250_progress_va != 0;
      const bool ace_gpu_progress = bc250_gang && ace_queue->bc250_progress_va != 0;
      /* Per-queue inter-submit pipeline sync (Design B): elided (0 DW) when pending_value == 0
       * or observed >= pending_value; otherwise waits on this queue's prior GPU submission via head
       * WAIT_REG_MEM on bc250_progress_va (or defensive WDDM GPU wait if bc250_progress_va == 0).
       * Never touches cross-queue waits[] already queued above. */
      const bool need_pipeline_sync = want_pipeline_sync && pending_value > 0 && observed < pending_value;
      const uint64_t head_wait_value = (need_pipeline_sync && gpu_progress) ? pending_value : 0;
      const bool need_kernel_pipeline_sync = need_pipeline_sync && !gpu_progress;

      /* Phase 1: prepare both rings completely before issuing any kernel SubmitCommand so a UMD
       * validation or gather-BO allocation failure on either ring never leaves a half-submitted gang
       * hanging Node 0 (shared with Desktop/DWM). */
      struct bc250_prepared_submit gfx_prep;
      struct bc250_prepared_submit ace_prep;
      status = bc250_prepare_submit(ctx, queue, submit, gpu_progress ? next_value : 0, head_wait_value, observed,
                                    &gfx_prep);
      if (!NT_SUCCESS(status)) {
         amdgpu_wddm_log("bc250: native submit prepare failed NTSTATUS=0x%X cs_count=%u\n", status, submit->cs_count);
         return radv_wddm2_wait_abort(queue, queued_wait, ace_queue, ace_queued_wait);
      }
      if (bc250_gang) {
         status = bc250_prepare_submit(ctx, ace_queue, submit, ace_gpu_progress ? ace_next_value : 0, 0, ace_observed,
                                       &ace_prep);
         if (!NT_SUCCESS(status)) {
            amdgpu_wddm_log("bc250: gang ACE prepare failed NTSTATUS=0x%X cs_count=%u\n", status, submit->cs_count);
            return radv_wddm2_wait_abort(queue, queued_wait, ace_queue, ace_queued_wait);
         }
      }

      if (need_kernel_pipeline_sync) {
         if (!queue->bc250_progress.handle)
            return radv_wddm2_wait_abort(queue, queued_wait, ace_queue, ace_queued_wait);
         D3DKMT_WAITFORSYNCHRONIZATIONOBJECTFROMGPU sync_wait = {
            .hContext = queue->context_h,
            .ObjectCount = 1,
            .ObjectHandleArray = &queue->bc250_progress.handle,
            .MonitoredFenceValueArray = &pending_value,
         };
         status = BC250_WDDM_CALL(&ws->host, WaitForSynchronizationObjectFromGpu, &sync_wait);
         if (!NT_SUCCESS(status)) {
            amdgpu_wddm_log("bc250: pipeline-sync fallback GPU wait refused: NTSTATUS=0x%X, value %" PRIu64 "\n",
                            (unsigned)status, pending_value);
            return radv_wddm2_wait_abort(queue, queued_wait, ace_queue, ace_queued_wait);
         }
      }

      /* Published before either IB reaches the kernel: a BO destroyed from now on, on any thread,
       * waits for this submission. */
      radv_wddm2_tracker_publish(queue->bc250_tracker, next_value);
      if (ws->deferred.witness && queue->bc250_tracker)
         radv_wddm2_witness_submit(ws, queue, submit, next_value);
      if (bc250_gang) {
         radv_wddm2_tracker_publish(ace_queue->bc250_tracker, ace_next_value);
         if (ws->deferred.witness && ace_queue->bc250_tracker)
            radv_wddm2_witness_submit(ws, ace_queue, submit, ace_next_value);
      }

      /* Dump source CSs in prepare order (GFX then ACE on gang submits) before Phase 2 commits
       * rings to the kernel in ACE -> GFX order. */
      if (unlikely(ws->dump_ibs)) {
         bc250_dump_submit_ibs(ws, submit, queue->hw_ip);
         if (bc250_gang)
            bc250_dump_submit_ibs(ws, submit, ace_queue->hw_ip);
      }

      /* Phase 2: commit ACE (Node 2, preemptable wait on gang_sem_bo) and GFX (Node 0, shared with
       * Desktop/DWM) back-to-back FIRST, before any progress signal or publish calls, so an ACE
       * kernel refusal never touches Node 0, both rings launch with minimum inter-ring latency, and
       * a signal/publish failure never strands an already-committed ACE ring waiting for GFX. */
      if (bc250_gang) {
         status = bc250_commit_submit(ws, &ace_prep, &ace_slots_used);
         if (!NT_SUCCESS(status)) {
            amdgpu_wddm_log("bc250: gang ACE submit failed NTSTATUS=0x%X cs_count=%u\n", status, submit->cs_count);
            radv_wddm2_gather_retire(ws, ace_queue, ace_slots_used, ace_next_value);
            ace_queue->bc250_submit_failed = true;
            if (queued_wait)
               queue->bc250_submit_failed = true;
            radv_wddm2_progress_repair(ws, ace_queue, ace_next_value);
            radv_wddm2_progress_repair(ws, queue, next_value);
            return VK_ERROR_DEVICE_LOST;
         }
         p_atomic_inc(&ws->submit_stats.submits);
      }

      status = bc250_commit_submit(ws, &gfx_prep, &slots_used);
      if (!NT_SUCCESS(status)) {
         amdgpu_wddm_log("bc250: native submit failed NTSTATUS=0x%X cs_count=%u\n", status, submit->cs_count);
         if (queued_wait)
            queue->bc250_submit_failed = true;
         /* BD-564: the parts of a split that the kernel accepted before the refusal hold their slots until
          * next_value retires, which the repair signal below gives, after them on the context. */
         radv_wddm2_gather_retire(ws, queue, slots_used, next_value);
         /* R6, the rejected submit: the IB1 that carries the write or signal of next_value was never
          * accepted, so nothing will write next_value, which is already published. The repair signal gives
          * that value a writer. */
         radv_wddm2_progress_repair(ws, queue, next_value);
         if (bc250_gang) {
            radv_wddm2_gather_retire(ws, ace_queue, ace_slots_used, ace_next_value);
            ace_queue->bc250_submit_failed = true;
            radv_wddm2_progress_repair(ws, ace_queue, ace_next_value);
         }
         return VK_ERROR_DEVICE_LOST;
      }
      p_atomic_inc(&ws->submit_stats.submits);

      /* Phase 3: both rings are committed; now signal/publish ACE progress before GFX progress. */
      if (bc250_gang) {
         if (ace_gpu_progress) {
            p_atomic_inc(&ws->submit_stats.progress_gpu);
            const VkResult ace_res = radv_wddm2_progress_signalled(ws, ace_queue, ace_slots_used, ace_next_value);
            if (ace_res != VK_SUCCESS) {
               radv_wddm2_gather_retire(ws, ace_queue, ace_slots_used, ace_next_value);
               ace_queue->bc250_submit_failed = true;
               radv_wddm2_progress_repair(ws, ace_queue, ace_next_value);
               radv_wddm2_gather_retire(ws, queue, slots_used, next_value);
               queue->bc250_submit_failed = true;
               radv_wddm2_progress_repair(ws, queue, next_value);
               return ace_res;
            }
         } else {
            D3DKMT_SIGNALSYNCHRONIZATIONOBJECTFROMGPU2 ace_signal = {
               .ObjectCount = 1,
               .ObjectHandleArray = &ace_queue->bc250_progress.handle,
               .BroadcastContextCount = 1,
               .BroadcastContextArray = &ace_queue->context_h,
               .MonitoredFenceValueArray = &ace_next_value,
            };
            status = BC250_WDDM_CALL(&ws->host, SignalSynchronizationObjectFromGpu2, &ace_signal);
            if (!NT_SUCCESS(status)) {
               amdgpu_wddm_log("bc250: gang ACE progress signal refused: NTSTATUS=0x%X, value %" PRIu64 "\n",
                               (unsigned)status, ace_next_value);
               radv_wddm2_gather_retire(ws, ace_queue, ace_slots_used, ace_next_value);
               ace_queue->bc250_submit_failed = true;
               radv_wddm2_progress_repair(ws, ace_queue, ace_next_value);
               radv_wddm2_gather_retire(ws, queue, slots_used, next_value);
               queue->bc250_submit_failed = true;
               radv_wddm2_progress_repair(ws, queue, next_value);
               return VK_ERROR_DEVICE_LOST;
            }
            p_atomic_inc(&ws->submit_stats.progress_separate);
            const VkResult ace_res = radv_wddm2_progress_signalled(ws, ace_queue, ace_slots_used, ace_next_value);
            if (ace_res != VK_SUCCESS) {
               radv_wddm2_gather_retire(ws, ace_queue, ace_slots_used, ace_next_value);
               ace_queue->bc250_submit_failed = true;
               radv_wddm2_progress_repair(ws, ace_queue, ace_next_value);
               radv_wddm2_gather_retire(ws, queue, slots_used, next_value);
               queue->bc250_submit_failed = true;
               radv_wddm2_progress_repair(ws, queue, next_value);
               return ace_res;
            }
         }
      }
      /* Ordering, BC250_PROGRESS_FENCE=gpu. The write is the IB1's last packet, an end-of-pipe
       * RELEASE_MEM; the KMD's ring fence, the same packet to its own fence page, follows the IB1 on the
       * ring, and end-of-pipe writes land in the order the CP issues them (Linux amdgpu_ib_schedule relies
       * on the same order: a job's user fence, then its ring fence). dxgkrnl signals the application's fences
       * of the call below only on that DMA buffer's completion, which the KMD reports from its ring
       * fence. Hence the invariant: an application fence of submission k reads its value only once
       * the progress fence reads at least k, so nothing that waited for the application's fence finds
       * a slot, a held BO or the embedder's record of k unretired. The reverse order is not promised
       * and not needed: progress may read k shortly before the application's fences of k, when all the
       * work of k is done and written back (CACHE_FLUSH_AND_INV_TS, GL2 write-back) and the CP has
       * fetched the last dword of the IB1. The application's fences keep their kernel call, imported
       * and shared ones included; only the progress fence, which the queue created unshared, moves. */
      if (gpu_progress) {
         p_atomic_inc(&ws->submit_stats.progress_gpu);
         /* R6 does not need a repair signal here or at the two calls below. The writer of next_value is
          * already in place when this runs: the IB1's own RELEASE_MEM packet with gpu_progress, and the
          * accepted signal call in the other two. What radv_wddm2_progress_signalled can fail at is the
          * host's record of the value (BC250_HOST_PUBLISH_PROGRESS), which no release decision reads. */
         const VkResult result = radv_wddm2_progress_signalled(ws, queue, slots_used, next_value);
         if (result != VK_SUCCESS)
            return result;
      }
      /* BC250_SUBMIT_COALESCE (kernel mode): the application's signals of this submission follow the IB
       * on the same context, and their call carries the progress value too. Every object of one signal
       * call is signalled at the same point of the context's queue, after the IB, so the slot, the
       * queue's last value, the embedder's record and every BO held behind next_value (published above)
       * see it retire when the IB has, as with a call of its own. Without application signals, or with
       * coalescing off, the progress value gets its own call, as before. */
      merge_progress = !gpu_progress && ws->bc250_merge_signals && signal_count > 0 &&
                       signal_count < D3DDDI_MAX_OBJECT_SIGNALED && !queue->handle;
      if (!gpu_progress && !merge_progress) {
         D3DKMT_SIGNALSYNCHRONIZATIONOBJECTFROMGPU2 progress_signal = {
            .ObjectCount = 1,
            .ObjectHandleArray = &queue->bc250_progress.handle,
            .BroadcastContextCount = 1,
            .BroadcastContextArray = &queue->context_h,
            .MonitoredFenceValueArray = &next_value,
         };
         status = BC250_WDDM_CALL(&ws->host, SignalSynchronizationObjectFromGpu2, &progress_signal);
         if (!NT_SUCCESS(status)) {
            amdgpu_wddm_log("bc250: progress signal refused: NTSTATUS=0x%X, value %" PRIu64 "\n", (unsigned)status,
                            next_value);
            queue->bc250_submit_failed = true; // accepted IB has no retirement value: never reuse its slot
            /* R6, the accepted work whose signal failed: the same signal once more. In-order execution
             * makes its completion proof that this IB is done too. */
            radv_wddm2_progress_repair(ws, queue, next_value);
            return VK_ERROR_DEVICE_LOST;
         }
         p_atomic_inc(&ws->submit_stats.progress_separate);
         const VkResult result = radv_wddm2_progress_signalled(ws, queue, slots_used, next_value);
         if (result != VK_SUCCESS)
            return result;
      }
   } else if (submit->cs_count > 0) {
      struct radv_winsys_ib first_ib = {};
      struct submit_pdd_writer pdd;

      submit_pdd_writer_init(&pdd);
      if (submit->is_gang) {
         radv_wddm2_submit_add_queue(ctx, &pdd, submit, queue, &first_ib);
         radv_wddm2_submit_add_queue(ctx, &pdd, submit, ace_queue, &first_ib);
      } else {
         radv_wddm2_cs_submit_add_ibs(ctx, &pdd, submit, submit->ip_type, &first_ib);
      }
      submit_pdd_writer_finalize(&pdd);

      if (radv_wddm2_pdd_lines()) {
         FILE *pdd_log = amdgpu_wddm_log_stream();
         if (pdd_log)
            print_hex_data(pdd_log, pdd.buffer, pdd.offset);
      }

      if (queue->handle) {
         static uint32_t submit_count = 0;
         submit_count++;
         D3DKMT_SUBMITCOMMANDTOHWQUEUE wddm2_submit = {
            .hHwQueue = queue->handle,
            .HwQueueProgressFenceId = submit_count,
            .CommandBuffer = first_ib.va,
            .CommandLength = first_ib.cdw * 4,
            .pPrivateDriverData = pdd.buffer,
            .PrivateDriverDataSize = pdd.offset,
         };
         status = BC250_WDDM_CALL(&ws->host, SubmitCommandToHwQueue, &wddm2_submit);
      } else {
         D3DKMT_SUBMITCOMMAND wddm2_submit = {
            .Commands = first_ib.va,
            .CommandLength = first_ib.cdw * 4,
            .pPrivateDriverData = pdd.buffer,
            .PrivateDriverDataSize = pdd.offset,
            .BroadcastContextCount = 1,
            .BroadcastContext[0] = queue->context_h,
         };
         status = BC250_WDDM_CALL(&ws->host, SubmitCommand, &wddm2_submit);          
      }
      if (!NT_SUCCESS(status)) {
         amdgpu_wddm_log("SubmitCommand: VK_ERROR_DEVICE_LOST\n");
         return VK_ERROR_DEVICE_LOST;
      }
   }

   if (signal_count > 0) {
      const uint32_t count = signal_count + (merge_progress ? 1u : 0u);
      STACK_ARRAY(D3DKMT_HANDLE, handles, count);
      STACK_ARRAY(uint64_t, values, count);

      for (uint32_t i = 0; i < signal_count; i++) {
         handles[i] = vk_sync_as_wddm2_monitored_fence(signals[i].sync)->handle;
         values[i] = signals[i].signal_value;
      }
      if (merge_progress) {
         /* Last, so the application's fences keep their places. */
         handles[signal_count] = queue->bc250_progress.handle;
         values[signal_count] = next_value;
      }

      if (queue->handle) {
         D3DKMT_SUBMITSIGNALSYNCOBJECTSTOHWQUEUE signal = {
            .Flags = {
               .AllowFenceRewind = 1,
            },
            .BroadcastHwQueueCount = 1,
            .BroadcastHwQueueArray = &queue->handle,
            .ObjectCount = signal_count,
            .ObjectHandleArray = handles,
            .FenceValueArray = values,
         };
         status = BC250_WDDM_CALL(&ws->host, SubmitSignalSyncObjectsToHwQueue, &signal);
      } else {
         /* The GPU signal of a value can come after a signal of a larger value to the same fence:
          * a queue that waits for a value and then signals the next one is submitted first
          * (wait-before-signal across two queues, legal on a Vulkan timeline). The flag lets the
          * kernel queue a value behind one already queued (d3dukmdt.h, D3DDDICB_SIGNALFLAGS). The
          * wait keeps the order on the GPU, so the value of the fence still only grows. The
          * hardware-queue path above and the CPU signal (vk_wddm2_monitored_fence.c) set it too. */
         D3DKMT_SIGNALSYNCHRONIZATIONOBJECTFROMGPU2 signal = {
            .Flags = {
               .AllowFenceRewind = 1,
            },
            .ObjectCount = count,
            .ObjectHandleArray = handles,
            .BroadcastContextCount = 1,
            .BroadcastContextArray = &queue->context_h,
            .MonitoredFenceValueArray = values,
         };
         status = BC250_WDDM_CALL(&ws->host, SignalSynchronizationObjectFromGpu2, &signal);
      }

      STACK_ARRAY_FINISH(handles);
      STACK_ARRAY_FINISH(values);

      if (ws->bc250) {
         p_atomic_inc(&ws->submit_stats.signal_calls);
         p_atomic_add(&ws->submit_stats.signal_objects, (uint64_t)signal_count);
      }
      if (!NT_SUCCESS(status)) {
         amdgpu_wddm_log("bc250: GPU signal refused: NTSTATUS=0x%X, %u fences, ip %u\n", (unsigned)status,
                         count, (unsigned)submit->ip_type);
         if (merge_progress) {
            queue->bc250_submit_failed = true; // accepted IB has no retirement value: never reuse its slot
            /* R6: the progress value rode in this call, so it was not signalled either. */
            radv_wddm2_progress_repair(ws, queue, next_value);
         }
         return VK_ERROR_DEVICE_LOST;
      }
      if (merge_progress) {
         p_atomic_inc(&ws->submit_stats.progress_merged);
         const VkResult result = radv_wddm2_progress_signalled(ws, queue, slots_used, next_value);
         if (result != VK_SUCCESS)
            return result;
      }

      /* BD-200: the kernel has the signals now, which is what VK_SYNC_WAIT_PENDING waits for. */
      for (uint32_t i = 0; i < signal_count; i++)
         vk_wddm2_monitored_fence_note_submitted(vk_sync_as_wddm2_monitored_fence(signals[i].sync),
                                                 signals[i].signal_value);

      struct vk_wddm2_monitored_fence *fence = vk_sync_as_wddm2_monitored_fence(signals[0].sync);
      ctx->per_ip[submit->ip_type].last_submission.handle = fence->handle;
      ctx->per_ip[submit->ip_type].last_submission.wait_value = signals[0].signal_value;
      ctx->per_ip[submit->ip_type].last_submission.value_map = fence->value_map;
   }   

   return VK_SUCCESS;
}

static VkResult
radv_wddm2_cs_submit(struct radeon_winsys_ctx *_ctx,
                     const struct radv_winsys_submit_info *submit,
                     uint32_t wait_count, const struct vk_sync_wait *waits,
                     uint32_t signal_count, const struct vk_sync_signal *signals)
{
   return radv_wddm2_cs_submit_internal(_ctx, submit, wait_count, waits, signal_count, signals, true);
}

/* The CS was written through a write-combined mapping on this thread. With IB2 calls the
 * CP reads it where it is, and another thread may submit it: drain this core's write-
 * combining buffers before the stream leaves the recording thread. The submit's own sfence
 * drains the submitting core only. */
static VkResult
radv_wddm2_cs_finalize(struct ac_cmdbuf *_cs)
{
   VkResult result = radv_winsys_cs_finalize(_cs);
   _mm_sfence();
   return result;
}

static bool
radv_wddm2_wait_is_signaled(struct radeon_winsys *rws, const struct vk_sync_wait *wait)
{
   struct radv_wddm2_winsys *ws = radv_wddm2_winsys(rws);
   if (!ws->bc250 || !ws->bc250_drop_waits || !wait || !wait->sync)
      return false;
   struct vk_wddm2_monitored_fence *fence = vk_sync_as_wddm2_monitored_fence(wait->sync);
   if (!fence || !fence->value_map)
      return false;
   const uint64_t seen = p_atomic_read(fence->value_map);
   return seen != UINT64_MAX && seen >= wait->wait_value;
}

static bool
radv_wddm2_supports_queue_pipeline_sync(const struct radeon_winsys *_ws, enum amd_gfx_level gfx_level)
{
   const struct radv_wddm2_winsys *ws = radv_wddm2_winsys((struct radeon_winsys *)_ws);
   if (!ws->bc250 || !ws->bc250_progress_gpu || ws->bc250_ib_dwords_cap)
      return false;
   if (gfx_level >= GFX11 && gfx_level <= GFX11_5)
      return true;
#if defined(AMDGPU_WDDM_LAB_FLAVOUR)
   if (gfx_level >= GFX10 && gfx_level <= GFX10_3) {
      const char *gfx10 = BC250_GETENV(BC250_PIPELINE_SYNC_GFX10);
      return gfx10 && !strcmp(gfx10, "1");
   }
#endif
   return false;
}

void
radv_wddm2_cs_init_functions(struct radv_wddm2_winsys *ws)
{
   if (ws->bc250) {
#if defined(AMDGPU_WDDM_LAB_FLAVOUR)
      const char *nocopy = BC250_GETENV(BC250_IB_NOCOPY);
      const char *cap = BC250_GETENV(BC250_IB_DWORDS);
      ws->bc250_ib_dwords_cap = cap && cap[0] ? strtoul(cap, NULL, 0) : 0;
      ws->bc250_gather_copy = (nocopy && !strcmp(nocopy, "0")) || ws->bc250_ib_dwords_cap;
      if (!ws->adapter_query) {
         if (!ws->bc250_gather_copy)
            radv_wddm2_notice(ws->bc250_multi_ib_submit
                                 ? "IB submission: native multi-IB BC2S (chunked)"
                                   " (BC250_IB_NOCOPY=0 copies every IB)"
                                 : "IB submission: IB2 calls from the gather slot (BC250_IB_NOCOPY=0 copies every IB)");
         else if (nocopy && !strcmp(nocopy, "0"))
            radv_wddm2_notice("IB submission fallback: every IB copied into the gather slot (BC250_IB_NOCOPY=0)");
         else
            radv_wddm2_notice("IB submission fallback: every IB copied into the gather slot (BC250_IB_DWORDS=%lu"
                              " clamps the copied stream)", ws->bc250_ib_dwords_cap);
      }
#else
      /* The release flavour reads no diagnostic variable (BD-167): IB2 calls and no cap, as with both unset. */
      ws->bc250_ib_dwords_cap = 0;
      ws->bc250_gather_copy = false;
      if (!ws->adapter_query)
         radv_wddm2_notice(ws->bc250_multi_ib_submit
                              ? "IB submission: native multi-IB BC2S (chunked)"
                              : "IB submission: IB2 calls from the gather slot");
#endif
   }

   ws->base.ctx_create = radv_wddm2_ctx_create;
   ws->base.ctx_destroy = radv_wddm2_ctx_destroy;
   if (ws->bc250 && ws->host.dispatch) {
      ws->base.ctx_create_bindable = radv_wddm2_ctx_create_bindable;
      ws->base.ctx_bind = radv_wddm2_ctx_bind;
      ws->base.ctx_unbind = radv_wddm2_ctx_unbind;
   }
   ws->base.ctx_wait_idle = radv_wddm2_ctx_wait_idle;
   ws->base.cs_domain = radv_wddm2_cs_domain;
   ws->base.cs_needs_cpu_read = radv_wddm2_cs_needs_cpu_read;
   ws->base.cs_create = radv_wddm2_cs_create;
   ws->base.cs_finalize = radv_wddm2_cs_finalize;
   ws->base.cs_reset = radv_wddm2_cs_reset;
   ws->base.cs_chain = radv_winsys_cs_chain;
   ws->base.cs_unchain = radv_winsys_cs_unchain;
   ws->base.cs_destroy = radv_wddm2_cs_destroy;
   ws->base.cs_destroy_queued = radv_wddm2_cs_destroy_queued;
   ws->base.cs_grow = radv_winsys_cs_grow;
   ws->base.cs_set_last_cp_dma_header = radv_winsys_cs_set_last_cp_dma_header;
   ws->base.cs_get_last_cp_dma_header = radv_winsys_cs_get_last_cp_dma_header;
   ws->base.cs_reset = radv_wddm2_cs_reset;
   ws->base.cs_add_buffer = ws->deferred.witness ? radv_wddm2_cs_add_buffer : NULL;
   ws->base.cs_mark_written_primary = radv_wddm2_cs_mark_written_primary;
   ws->base.cs_mark_written_primary_id = radv_wddm2_cs_mark_written_primary_id;
#ifdef AMDGPU_WDDM_LAB_FLAVOUR
   simple_mtx_init(&ws->omitted_primaries.lock, mtx_plain);
   ws->base.cs_note_primary_touch = radv_wddm2_cs_note_primary_touch;
#endif
   ws->base.cs_submit = radv_wddm2_cs_submit;
   ws->base.wait_is_signaled = radv_wddm2_wait_is_signaled;
   ws->base.supports_queue_pipeline_sync = radv_wddm2_supports_queue_pipeline_sync;
   ws->base.cs_execute_secondary = radv_wddm2_cs_execute_secondary;
   ws->base.cs_current_ib_index = radv_winsys_cs_current_ib_index;
   ws->base.cs_execute_secondary_patched = radv_wddm2_cs_execute_secondary_patched;
   ws->base.cs_merge_buffers = radv_wddm2_cs_merge_buffers;
   ws->base.cs_execute_ib = radv_winsys_cs_execute_ib;
   ws->base.cs_chain_dgc_ib = radv_winsys_cs_chain_dgc_ib;
   ws->base.cs_begin_conditional_loop = radv_winsys_cs_begin_conditional_loop;
   ws->base.cs_end_conditional_loop = radv_winsys_cs_end_conditional_loop;
   ws->base.cs_dump = radv_winsys_cs_dump;
   ws->base.cs_get_cpu_addr = radv_wddm2_get_cpu_addr;
   ws->base.cs_annotate = radv_winsys_cs_annotate;
   ws->base.cs_pad = radv_winsys_cs_pad;
}
