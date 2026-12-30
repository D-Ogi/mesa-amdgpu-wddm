/* Copyright (c) 2026 D-Ogi */
/* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
 *
 * Tests of runtime-bound queue contexts in the hosted BC250 winsys
 * (radv_wddm2_cs.c and radv_wddm2_bo.c, linked as compiled for
 * vulkan_radeon.dll). A scripted host dispatch stands in for the embedder:
 * it hands out contexts, fences and allocations, records every call with its
 * thread and bind scope, and fails a chosen call on request.
 *
 * Every test also checks the contract as a whole: queue-scoped operations
 * only inside the embedder's bind or unbind of that queue and with its
 * cookie, every call on the test's thread, no call naming a destroyed
 * context or fence, no device-level context.
 *
 * Scope: the tests call the winsys hooks (ctx_create_bindable, ctx_bind,
 * ctx_unbind, cs_submit, the sparse hooks, ctx_destroy, and for host
 * imports buffer_from_hosted, buffer_map, buffer_destroy, buffer_from_handle) directly, and the
 * allocate-chain parser of radv_host_import.h. They do
 * not cover the instance chain parser (radv_instance.c), the public bind
 * and unbind entries with their queue lock (radv_queue.c) or the queue
 * count admission of vkCreateDevice (radv_device.c).
 *
 * Built outside meson: compiled with the compile command of radv_wddm2_cs.c
 * and linked against the radv_wddm2_cs.c and radv_wddm2_bo.c objects and
 * the vulkan_util, amd_common, mesa_util and mesa_util_c11 libraries.
 *
 * The compute cases are for the compute queue family on node 2, which an unbound (not runtime-bound)
 * device uses: the first COMPUTE submission makes a device-level node 2 context, with a BC2C of
 * ip_type COMPUTE and node 2, and every IB of a COMPUTE submission is copied into the IB1. A bound
 * COMPUTE queue already has its own context. A bound GENERAL queue rejects COMPUTE work.
 *
 * Usage: radv_wddm2_queue_binding_test [test], no argument runs all.
 */
#undef VK_USE_PLATFORM_WAYLAND_KHR
#undef VK_USE_PLATFORM_XLIB_KHR
#undef VK_USE_PLATFORM_XLIB_XRANDR_EXT

#include "winsys/common/radv_winsys_cs.h"
#include "winsys/wddm2/radv_wddm2_bc250.h"
#include "winsys/wddm2/radv_wddm2_bo.h"
#include "winsys/wddm2/radv_wddm2_cs.h"
#include "winsys/wddm2/radv_wddm2_winsys.h"
#include "amd/common/sid.h"
#include "vk_wddm2_monitored_fence.h"
#include "util/bc250_host_bootstrap.h"
#include "radv_host_import.h"
#include "util/macros.h"
#include "util/u_math.h"
#include "util/set.h"

#ifdef Status
#undef Status
#endif
#include <windows.h>
#include "d3dkmthk.h"

#include <fcntl.h>
#include <inttypes.h>
#include <io.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

/* The winsys objects reference these; the tests provide them. BC250_WDDM_CALL
 * never takes the native path while host.dispatch is set. */
struct vk_wddm2_dispatch_table;
struct vk_wddm2_dispatch_table *
vk_wddm2_dispatch_table_get(void)
{
   fprintf(stderr, "native dispatch table requested: test setup error\n");
   abort();
}

/* Only the submission path of other WDDM drivers dumps its private data. */
void
print_hex_data(FILE *fp, const void *data, uint32_t size)
{
   fprintf(stderr, "non-BC250 submission path reached: test setup error\n");
   abort();
}

/* BD-226: the local budget query of radv_wddm2_winsys.c, which these tests do not link. It answers what
 * local_query holds and counts its calls; by default it fails, so radv_wddm2_cs_domain answers GTT. */
static struct {
   bool ok;
   uint64_t budget, usage;
   unsigned calls;
} local_query;

bool radv_wddm2_query_local(struct radeon_winsys *ws, uint64_t *budget, uint64_t *usage);

bool
radv_wddm2_query_local(struct radeon_winsys *ws, uint64_t *budget, uint64_t *usage)
{
   (void)ws;
   local_query.calls++;
   *budget = local_query.budget;
   *usage = local_query.usage;
   return local_query.ok;
}

/* The application fences of the tests carry this type. */
const struct vk_sync_type vk_wddm2_monitored_fence_type = {0};
const struct vk_sync_type vk_wddm2_monitored_fence_hosted_type = {0};
const struct vk_sync_type vk_wddm2_monitored_fence_hosted_bound_type = {0};

void
vk_wddm2_monitored_fence_note_submitted(struct vk_wddm2_monitored_fence *fence, uint64_t value)
{
   (void)fence;
   (void)value;
}

#define HOST_FAIL        ((int32_t)0xC0000001) /* STATUS_UNSUCCESSFUL */
#define HOST_UNEXPECTED  ((int32_t)0xC0000002) /* STATUS_NOT_IMPLEMENTED */
#define DEVICE_H         0x20u
#define PAGING_QUEUE_H   0x30u
#define PAGING_FENCE_H   0x34u
#define MAX_OBJ          256
#define MAX_EV           4096
#define LOCK_BYTES       (256 * 1024)
/* Lock2 memory of an allocation above LOCK_BYTES: its BC2A size, up to this bound (the BD-564 split tests
 * map command and gather BOs of 2 and 4 MiB). */
#define LOCK_BYTES_MAX   (16 * 1024 * 1024)

struct obj {
   uint32_t handle;
   bool live;
   bool app;          /* syncs: an application fence of the test;
                       * allocations: the host's own, imported by the test */
   void *cookie;      /* contexts: the cookie they were created with */
   uint64_t value;    /* syncs: what the fence's CPU mapping shows */
   uint64_t gpu_va;   /* syncs: the FenceValueGPUVirtualAddress the host gave (h.gpu_va_mode) */
   uint64_t queued;   /* syncs: the largest value a GPU signal queued */
   void *mem;         /* allocations: Lock2 memory */
   bool locked;       /* allocations: a Lock2 the host has not seen unlocked */
   uint64_t bytes;    /* allocations: the alloc_size of their BC2A blob, 0 without one */
};

struct event {
   uint32_t op;
   uint32_t context;  /* the context the call names, 0 if none */
   uint32_t sync;     /* the first fence it names, 0 if none */
   uint64_t value;
   void *cookie;
   bool in_scope;
   /* GPU signals and waits: every fence the call names, the first EV_OBJS of them with their values. */
   uint32_t n_objs;
   uint32_t objs[4];
   uint64_t vals[4];
   /* SubmitCommand of a watched queue: the value its IB1's RELEASE_MEM writes, 0 if none. */
   uint64_t progress_write;
   /* SubmitCommand: the NumPrimaries it names, WrittenPrimaries[0] (0 if none), and its CommandLength. */
   unsigned primaries;
   uint32_t primary0;
   uint32_t bytes;
   /* FreeGpuVirtualAddress: what the host answered (its value is the BaseAddress). */
   int32_t status;
};
#define EV_OBJS 4u

/* The fake GPU of BC250_PROGRESS_FENCE=gpu: the 64-bit RELEASE_MEM writes of the IB1s of the queues a test
 * watches, read from the gather slot at SubmitCommand and applied, in submission order, when the test runs
 * the GPU (gpu_run) or the CPU waits for such a fence. */
#define MAX_WRITES 4096
struct gpu_write {
   uint64_t va, value;
};

static struct {
   struct obj contexts[MAX_OBJ], syncs[MAX_OBJ], allocs[MAX_OBJ];
   unsigned n_contexts, n_syncs, n_allocs;
   struct event ev[MAX_EV];
   unsigned n_ev;
   uint64_t next_va;

   /* The fail_nth call of fail_op fails, and the fail_more calls after it. */
   uint32_t fail_op;
   unsigned fail_nth, fail_seen, fail_more;
   int32_t fail_status; /* zero keeps HOST_FAIL for the existing cases */
   bool remove_on_destroy; /* a second failure while cleaning up a failed create */
   unsigned refuse_destroy; /* the next refuse_destroy DestroyAllocation2 calls fail with HOST_FAIL (BD-226) */
   /* FreeGpuVirtualAddress refuses the next fail_va_left[i] frees of the range at fail_va[i], with
    * fail_va_status[i] (zero: HOST_FAIL). The range stays reserved then. */
   uint64_t fail_va[2];
   unsigned fail_va_left[2];
   int32_t fail_va_status[2];

   /* The event log starts over when full (the cost loops) instead of aborting. */
   bool recycle;

   int32_t status;       /* CHECK_STATUS; negative: the device is lost */

   /* The embedder's bind or unbind that is running, set by the tests. */
   bool in_scope;
   void *scope_cookie;
   DWORD thread;

   unsigned queue_op_out_of_scope, cookie_mismatch, wrong_thread;
   unsigned dead_context, dead_sync, device_contexts, unexpected;
   /* GPU signal calls with AllowFenceRewind, and GPU signals refused for their order. */
   unsigned rewind_signals, refused_signals;
   /* A DestroyAllocation2 of a locked allocation: refused, as the D3D12 shell's HostedDispatch refuses it. */
   unsigned locked_destroy;

   /* The last SubmitCommand: its IB, its context, its written primaries and its BC2S blob. */
   uint64_t submit_va;
   uint32_t submit_bytes, submit_context;
   UINT submit_num_primaries;
   D3DKMT_HANDLE submit_primaries[16];
   /* The device-level CreateContextVirtual calls (the compute cases): the node and the BC2C blob of
    * each context made. A node in refuse_nodes is refused; context_calls counts those calls too. */
   struct bc250_context_blob last_context;
   uint32_t ctx_node[8], ctx_blob_ip[8], ctx_blob_node[8];
   unsigned context_calls, contexts_made, refuse_nodes;
   /* The last CREATE_QUEUE_CONTEXT (a bind): its node and its BC2C blob. */
   uint32_t qctx_node, qctx_blob_ip, qctx_blob_node;
   struct bc250_submit_blob submit_blob;
   uint8_t submit_pdd[512];
   uint32_t submit_pdd_size;

   /* The FenceValueGPUVirtualAddress of the fences the host creates: 0 none (the default: the tests of
    * version 2 run the kernel signal, a host without GPU addresses), 1 a valid one, 2 one off its 8-byte
    * alignment, 3 one beyond 48 bits. */
   unsigned gpu_va_mode;
   uint64_t paging_fence_value; /* returned by MapGpuVirtualAddress / MakeResident when nonzero */
   const struct radv_wddm2_queue *watch[4];
   unsigned n_watch;
   struct gpu_write writes[MAX_WRITES];
   unsigned n_writes, n_done;
   unsigned rm_packets;  /* RELEASE_MEM packets in the watched IB1s */
   unsigned rm_not_last; /* of them, not the IB1's last packet */
   unsigned rm_bad;      /* not the KMD fence's packet, a malformed IB1, or a write to no fence */

   /* A held CPU wait (the innocent-wait tests): the kernel wait is accepted
    * but not completed, and the test's GPU thread acts on it later. */
   bool hold_cpu_wait;
   struct obj *held_sync;
   uint64_t held_value;
   HANDLE held_event, held_armed;
} h;

static unsigned checks, failures;
static const char *current;

static void
check(bool ok, const char *fmt, ...)
{
   va_list ap;
   checks++;
   if (!ok)
      failures++;
   printf("%s %-16s ", ok ? "PASS" : "FAIL", current);
   va_start(ap, fmt);
   vprintf(fmt, ap);
   va_end(ap);
   printf("\n");
}

/* BD-167: the release flavour reads no BC250_* knob and writes no deferred destroy log (BC250_DEFERRED_LOG).
 * A check on that log counts only in a lab-flavour build; a release build prints it as SKIP, and
 * radv-queue-tests.py counts the skips. A test that needs a knob starts with LAB_FLAVOUR_ONLY(). */
static unsigned skipped;

static void
check_log(bool ok, const char *fmt, ...)
{
   va_list ap;
#if defined(AMDGPU_WDDM_LAB_FLAVOUR)
   checks++;
   if (!ok)
      failures++;
   printf("%s %-16s ", ok ? "PASS" : "FAIL", current);
#else
   (void)ok;
   skipped++;
   printf("SKIP %-16s release flavour, no deferred destroy log: ", current);
#endif
   va_start(ap, fmt);
   vprintf(fmt, ap);
   va_end(ap);
   printf("\n");
}

#if defined(AMDGPU_WDDM_LAB_FLAVOUR)
#define LAB_FLAVOUR_ONLY() ((void)0)
#else
#define LAB_FLAVOUR_ONLY()                                                                                         \
   do {                                                                                                             \
      skipped++;                                                                                                    \
      printf("SKIP %-16s release flavour: the test sets a BC250_* knob, which only a lab build reads\n", current); \
      return;                                                                                                      \
   } while (0)
#endif

static struct obj *
find(struct obj *arr, unsigned n, uint32_t handle)
{
   for (unsigned i = 0; i < n; i++) {
      if (arr[i].handle == handle)
         return &arr[i];
   }
   return NULL;
}

static struct obj *
new_obj(struct obj *arr, unsigned *n, uint32_t base)
{
   if (*n >= MAX_OBJ)
      abort();
   struct obj *o = &arr[(*n)++];
   memset(o, 0, sizeof(*o));
   o->handle = base + *n;
   o->live = true;
   return o;
}

static unsigned
live(struct obj *arr, unsigned n, bool app)
{
   unsigned count = 0;
   for (unsigned i = 0; i < n; i++)
      count += arr[i].live && arr[i].app == app;
   return count;
}

static void
record(uint32_t op, uint32_t context, uint32_t sync, uint64_t value, void *cookie)
{
   if (h.n_ev >= MAX_EV) {
      if (!h.recycle)
         abort();
      h.n_ev = 0;
   }
   h.ev[h.n_ev++] = (struct event){op, context, sync, value, cookie, h.in_scope};
}

/* The fences of the GPU signal or wait just recorded. */
static void
record_objs(uint32_t count, const D3DKMT_HANDLE *handles, const uint64_t *values)
{
   struct event *e = &h.ev[h.n_ev - 1];
   e->n_objs = count;
   for (uint32_t i = 0; i < count && i < EV_OBJS; i++) {
      e->objs[i] = handles[i];
      e->vals[i] = values[i];
   }
}

static void
use_context(uint32_t handle)
{
   struct obj *o = find(h.contexts, h.n_contexts, handle);
   if (!o || !o->live)
      h.dead_context++;
}

static void
use_sync(uint32_t handle)
{
   if (handle == PAGING_FENCE_H)
      return;
   struct obj *o = find(h.syncs, h.n_syncs, handle);
   if (!o || !o->live)
      h.dead_sync++;
}

static void
queue_scope(const struct bc250_host_queue_context *q)
{
   if (!h.in_scope || q->queue != h.scope_cookie)
      h.queue_op_out_of_scope++;
}

/* The RELEASE_MEM writes of an IB1 in the gather slot of a watched queue; the value of the last, 0 if none. */
static uint64_t
gpu_take_writes(uint64_t va, uint32_t bytes)
{
   for (unsigned w = 0; w < h.n_watch; w++) {
      const struct radv_wddm2_queue *q = h.watch[w];
      for (unsigned s = 0; s < BC250_GATHER_SLOTS_MAX; s++) {
         if (!q->bc250_gather[s].bo || q->bc250_gather[s].bo->va != va)
            continue;
         const uint32_t *dw = (const uint32_t *)q->bc250_gather[s].map;
         const unsigned n = bytes / 4;
         uint64_t last = 0;
         for (unsigned i = 0; i < n;) {
            const uint32_t hdr = dw[i];
            unsigned len;
            if (hdr == 0xFFFF1000u /* PKT3_NOP_PAD */ || (hdr >> 30) == 2)
               len = 1;
            else if ((hdr >> 30) == 3)
               len = ((hdr >> 16) & 0x3FFF) + 2;
            else {
               h.rm_bad++;
               return last;
            }
            if ((hdr >> 30) == 3 && hdr != 0xFFFF1000u && ((hdr >> 8) & 0xFF) == 0x49) {
               h.rm_packets++;
               if (i + len != n)
                  h.rm_not_last++;
               if (hdr != 0xC0064900u || i + 8 > n || dw[i + 1] != 0x06603514u || dw[i + 2] != 0x40000000u ||
                   dw[i + 7]) {
                  h.rm_bad++;
               } else {
                  if (h.n_writes >= MAX_WRITES) {
                     if (!h.recycle)
                        abort();
                     h.n_writes = h.n_done = 0;
                  }
                  last = dw[i + 5] | (uint64_t)dw[i + 6] << 32;
                  h.writes[h.n_writes++] = (struct gpu_write){dw[i + 3] | (uint64_t)dw[i + 4] << 32, last};
               }
            }
            i += len;
         }
         return last;
      }
   }
   return 0;
}

/* The GPU runs the next count writes, in submission order; returns how many it ran. */
static unsigned
gpu_run(unsigned count)
{
   unsigned done = 0;
   while (h.n_done < h.n_writes && done < count) {
      const struct gpu_write *w = &h.writes[h.n_done++];
      struct obj *o = NULL;
      for (unsigned i = 0; i < h.n_syncs && !o; i++) {
         if (h.syncs[i].live && h.syncs[i].gpu_va && h.syncs[i].gpu_va == w->va)
            o = &h.syncs[i];
      }
      if (o)
         o->value = w->value;
      else
         h.rm_bad++;
      done++;
   }
   return done;
}

static int32_t
fake_dispatch(void *userdata, uint32_t op, void *arg)
{
   (void)userdata;
   if (GetCurrentThreadId() != h.thread)
      h.wrong_thread++;
   if (h.remove_on_destroy && op == BC250_HOST_DestroyAllocation2) {
      record(op, 0, 0, 0, NULL);
      return STATUS_DEVICE_REMOVED;
   }
   if (h.refuse_destroy && op == BC250_HOST_DestroyAllocation2) {
      h.refuse_destroy--;
      record(op, 0, 0, 0, NULL);
      return HOST_FAIL;
   }
   if (h.fail_op == op && ++h.fail_seen >= h.fail_nth && h.fail_seen <= h.fail_nth + h.fail_more) {
      record(op, 0, 0, 0, NULL);
      return h.fail_status ? h.fail_status : HOST_FAIL;
   }

   switch (op) {
   case BC250_HOST_CHECK_STATUS:
      record(op, 0, 0, 0, NULL);
      return h.status;
   case BC250_HOST_REPORT_LOST:
      record(op, 0, 0, 0, NULL);
      return 0;
   case BC250_HOST_PUBLISH_PROGRESS: {
      const struct bc250_host_progress *p = arg;
      use_context(p->context);
      use_sync(p->sync);
      record(op, p->context, p->sync, p->value, NULL);
      return 0;
   }
   case BC250_HOST_CREATE_QUEUE_CONTEXT: {
      const struct bc250_host_queue_context *q = arg;
      D3DKMT_CREATECONTEXTVIRTUAL *c = q->arguments;
      queue_scope(q);
      if (c->hDevice != DEVICE_H || c->PrivateDriverDataSize != 80)
         h.unexpected++;
      const struct bc250_context_blob *b = c->pPrivateDriverData;
      const bool blob_ok = b && c->PrivateDriverDataSize >= sizeof(*b) && b->magic == BC250_CONTEXT_MAGIC;
      if (blob_ok)
         h.last_context = *b;
      h.qctx_node = c->NodeOrdinal;
      h.qctx_blob_ip = blob_ok ? b->ip_type : UINT32_MAX;
      h.qctx_blob_node = blob_ok ? b->node_ordinal : UINT32_MAX;
      struct obj *o = new_obj(h.contexts, &h.n_contexts, 0x1000);
      o->cookie = q->queue;
      c->hContext = o->handle;
      record(op, o->handle, 0, 0, q->queue);
      return 0;
   }
   case BC250_HOST_DESTROY_QUEUE_CONTEXT: {
      const struct bc250_host_queue_context *q = arg;
      const D3DKMT_DESTROYCONTEXT *d = q->arguments;
      queue_scope(q);
      struct obj *o = find(h.contexts, h.n_contexts, d->hContext);
      if (!o || !o->live)
         h.dead_context++;
      else if (o->cookie != q->queue)
         h.cookie_mismatch++;
      if (o)
         o->live = false;
      record(op, d->hContext, 0, 0, q->queue);
      return 0;
   }
   case BC250_HOST_CreateContextVirtual: {
      D3DKMT_CREATECONTEXTVIRTUAL *c = arg;
      const struct bc250_context_blob *b = c->pPrivateDriverData;
      if (b && c->PrivateDriverDataSize == sizeof(*b))
         h.last_context = *b;
      h.device_contexts++;
      h.context_calls++;
      if (c->NodeOrdinal < 32 && (h.refuse_nodes & (1u << c->NodeOrdinal))) {
         record(op, 0, 0, 0, NULL);
         return HOST_FAIL;
      }
      if (h.contexts_made < ARRAY_SIZE(h.ctx_node)) {
         const bool blob_ok = b && c->PrivateDriverDataSize >= sizeof(*b) && b->magic == BC250_CONTEXT_MAGIC;
         h.ctx_node[h.contexts_made] = c->NodeOrdinal;
         h.ctx_blob_ip[h.contexts_made] = blob_ok ? b->ip_type : UINT32_MAX;
         h.ctx_blob_node[h.contexts_made] = blob_ok ? b->node_ordinal : UINT32_MAX;
      }
      h.contexts_made++;
      c->hContext = new_obj(h.contexts, &h.n_contexts, 0x1000)->handle;
      record(op, c->hContext, 0, 0, NULL);
      return 0;
   }
   case BC250_HOST_DestroyContext: {
      const D3DKMT_DESTROYCONTEXT *d = arg;
      h.device_contexts++;
      struct obj *o = find(h.contexts, h.n_contexts, d->hContext);
      if (!o || !o->live)
         h.dead_context++;
      else
         o->live = false;
      record(op, d->hContext, 0, 0, NULL);
      return 0;
   }
   case BC250_HOST_CreateSynchronizationObject2: {
      D3DKMT_CREATESYNCHRONIZATIONOBJECT2 *c = arg;
      struct obj *o = new_obj(h.syncs, &h.n_syncs, 0x2000);
      if (c->hDevice != DEVICE_H || c->Info.Type != D3DDDI_MONITORED_FENCE)
         h.unexpected++;
      if (c->Info.Flags.Shared || c->Info.Flags.NtSecuritySharing)
         h.unexpected++; /* the queue's fences are its own */
      c->hSyncObject = o->handle;
      c->Info.MonitoredFence.FenceValueCPUVirtualAddress = &o->value;
      static const uint64_t va_base[4] = {0, 0x7F0000000000ull, 0x7F0000000004ull, 0x1000000000000ull};
      o->gpu_va = h.gpu_va_mode < 4 && h.gpu_va_mode ? va_base[h.gpu_va_mode] + (uint64_t)o->handle * 0x100 : 0;
      c->Info.MonitoredFence.FenceValueGPUVirtualAddress = o->gpu_va;
      record(op, 0, o->handle, 0, NULL);
      return 0;
   }
   case BC250_HOST_DestroySynchronizationObject: {
      const D3DKMT_DESTROYSYNCHRONIZATIONOBJECT *d = arg;
      use_sync(d->hSyncObject);
      struct obj *o = find(h.syncs, h.n_syncs, d->hSyncObject);
      if (o)
         o->live = false;
      record(op, 0, d->hSyncObject, 0, NULL);
      return 0;
   }
   case BC250_HOST_WaitForSynchronizationObjectFromCpu: {
      const D3DKMT_WAITFORSYNCHRONIZATIONOBJECTFROMCPU *w = arg;
      /* Held: the work waits behind another device's hang. The GPU thread
       * of the test decides what happens to it (gpu_thread). */
      if (h.hold_cpu_wait && w->ObjectCount == 1 && w->hAsyncEvent) {
         use_sync(w->ObjectHandleArray[0]);
         h.held_sync = find(h.syncs, h.n_syncs, w->ObjectHandleArray[0]);
         h.held_value = w->FenceValueArray[0];
         h.held_event = w->hAsyncEvent;
         record(op, 0, w->ObjectHandleArray[0], w->FenceValueArray[0], NULL);
         SetEvent(h.held_armed);
         return 0;
      }
      /* The GPU completes what the CPU waits for, and nothing earlier: a fence the GPU writes through
       * the IB1s the fake GPU took gets its writes run in order up to the value. */
      for (unsigned i = 0; i < w->ObjectCount; i++) {
         use_sync(w->ObjectHandleArray[i]);
         struct obj *o = find(h.syncs, h.n_syncs, w->ObjectHandleArray[i]);
         while (o && o->gpu_va && o->value < w->FenceValueArray[i] && h.n_done < h.n_writes)
            gpu_run(1);
         if (o && o->value < w->FenceValueArray[i])
            o->value = w->FenceValueArray[i];
      }
      record(op, 0, w->ObjectCount ? w->ObjectHandleArray[0] : 0,
             w->ObjectCount ? w->FenceValueArray[0] : 0, NULL);
      if (w->hAsyncEvent)
         SetEvent(w->hAsyncEvent);
      return 0;
   }
   case BC250_HOST_WaitForSynchronizationObjectFromGpu: {
      const D3DKMT_WAITFORSYNCHRONIZATIONOBJECTFROMGPU *w = arg;
      use_context(w->hContext);
      for (unsigned i = 0; i < w->ObjectCount; i++)
         use_sync(w->ObjectHandleArray[i]);
      if (!w->ObjectCount)
         h.unexpected++;
      record(op, w->hContext, w->ObjectHandleArray[0], w->MonitoredFenceValueArray[0], NULL);
      record_objs(w->ObjectCount, w->ObjectHandleArray, w->MonitoredFenceValueArray);
      return 0;
   }
   case BC250_HOST_SignalSynchronizationObjectFromGpu2: {
      const D3DKMT_SIGNALSYNCHRONIZATIONOBJECTFROMGPU2 *s = arg;
      for (unsigned i = 0; i < s->BroadcastContextCount; i++)
         use_context(s->BroadcastContextArray[i]);
      for (unsigned i = 0; i < s->ObjectCount; i++)
         use_sync(s->ObjectHandleArray[i]);
      if (!s->ObjectCount)
         h.unexpected++;
      /* A value behind a larger value already queued to the same fence is refused without
       * AllowFenceRewind, which is the order that the kernel can refuse. */
      for (unsigned i = 0; i < s->ObjectCount; i++) {
         const struct obj *o = find(h.syncs, h.n_syncs, s->ObjectHandleArray[i]);
         if (o && s->MonitoredFenceValueArray[i] < o->queued && !s->Flags.AllowFenceRewind) {
            h.refused_signals++;
            return (int32_t)0xC000000D; /* STATUS_INVALID_PARAMETER */
         }
      }
      if (s->Flags.AllowFenceRewind)
         h.rewind_signals++;
      for (unsigned i = 0; i < s->ObjectCount; i++) {
         struct obj *o = find(h.syncs, h.n_syncs, s->ObjectHandleArray[i]);
         if (o && s->MonitoredFenceValueArray[i] > o->queued)
            o->queued = s->MonitoredFenceValueArray[i];
      }
      record(op, s->BroadcastContextArray[0], s->ObjectHandleArray[0], s->MonitoredFenceValueArray[0], NULL);
      record_objs(s->ObjectCount, s->ObjectHandleArray, s->MonitoredFenceValueArray);
      return 0;
   }
   case BC250_HOST_SubmitCommandEx:
   case BC250_HOST_SubmitCommand: {
      const D3DKMT_SUBMITCOMMAND *c =
         op == BC250_HOST_SubmitCommandEx ? ((const struct bc250_host_submit_ex *)arg)->submit : arg;
      for (unsigned i = 0; i < c->BroadcastContextCount; i++)
         use_context(c->BroadcastContext[i]);
      h.submit_va = c->Commands;
      h.submit_bytes = c->CommandLength;
      h.submit_context = c->BroadcastContextCount ? c->BroadcastContext[0] : 0;
      h.submit_num_primaries = c->NumPrimaries;
      memset(h.submit_primaries, 0, sizeof(h.submit_primaries));
      for (UINT pi = 0; pi < c->NumPrimaries && pi < ARRAY_SIZE(h.submit_primaries); pi++)
         h.submit_primaries[pi] = c->WrittenPrimaries[pi];
      memset(&h.submit_blob, 0, sizeof(h.submit_blob));
      memset(h.submit_pdd, 0, sizeof(h.submit_pdd));
      h.submit_pdd_size = c->PrivateDriverDataSize;
      if (c->pPrivateDriverData) {
         memcpy(&h.submit_blob, c->pPrivateDriverData, MIN2(c->PrivateDriverDataSize, sizeof(h.submit_blob)));
         memcpy(h.submit_pdd, c->pPrivateDriverData, MIN2(c->PrivateDriverDataSize, sizeof(h.submit_pdd)));
      }
      uint64_t write = 0;
      if (h.submit_blob.magic == BC250_SUBMIT_MAGIC && h.submit_blob.num_ibs >= 1u &&
          h.submit_blob.num_ibs <= BC250_SUBMIT_MAX_IBS) {
         for (unsigned bi = 0; bi < h.submit_blob.num_ibs; bi++) {
            const uint64_t w = gpu_take_writes(h.submit_blob.ib[bi].va_start, h.submit_blob.ib[bi].ib_bytes);
            if (w)
               write = w;
         }
      } else {
         write = gpu_take_writes(c->Commands, c->CommandLength);
      }
      record(op, c->BroadcastContext[0], 0, c->Commands, NULL);
      h.ev[h.n_ev - 1].progress_write = write;
      h.ev[h.n_ev - 1].primaries = c->NumPrimaries;
      h.ev[h.n_ev - 1].primary0 = c->NumPrimaries ? c->WrittenPrimaries[0] : 0u;
      h.ev[h.n_ev - 1].bytes = c->CommandLength;
      return 0;
   }
   case BC250_HOST_UpdateGpuVirtualAddress: {
      const D3DKMT_UPDATEGPUVIRTUALADDRESS *u = arg;
      use_context(u->hContext);
      use_sync(u->hFenceObject);
      record(op, u->hContext, u->hFenceObject, u->FenceValue, NULL);
      return 0;
   }
   case BC250_HOST_CreateAllocation2: {
      D3DKMT_CREATEALLOCATION *c = arg;
      struct obj *o = new_obj(h.allocs, &h.n_allocs, 0x3000);
      c->pAllocationInfo2[0].hAllocation = o->handle;
      struct bc250_alloc_blob blob;
      if (c->pAllocationInfo2[0].pPrivateDriverData &&
          c->pAllocationInfo2[0].PrivateDriverDataSize >= sizeof(blob)) {
         memcpy(&blob, c->pAllocationInfo2[0].pPrivateDriverData, sizeof(blob));
         if (blob.magic == BC250_ALLOC_MAGIC)
            o->bytes = blob.alloc_size;
      }
      record(op, 0, 0, o->handle, NULL);
      return 0;
   }
   case BC250_HOST_DestroyAllocation2: {
      const D3DKMT_DESTROYALLOCATION2 *d = arg;
      for (unsigned i = 0; i < d->AllocationCount; i++) {
         struct obj *o = find(h.allocs, h.n_allocs, d->phAllocationList[i]);
         if (!o || !o->live) {
            h.unexpected++;
            continue;
         }
         if (o->locked) {
            h.locked_destroy++;
            record(op, 0, 0, o->handle, NULL);
            return HOST_FAIL;
         }
         o->live = false;
         free(o->mem);
         o->mem = NULL;
         record(op, 0, 0, o->handle, NULL);
      }
      return 0;
   }
   case BC250_HOST_ReserveGpuVirtualAddress: {
      D3DDDI_RESERVEGPUVIRTUALADDRESS *r = arg;
      if (r->BaseAddress) {
         r->VirtualAddress = r->BaseAddress;
      } else {
         h.next_va = MAX2(align64(h.next_va, 65536), align64(r->MinimumAddress, 65536));
         r->VirtualAddress = h.next_va;
         h.next_va += align64(r->Size, 65536);
      }
      record(op, 0, 0, r->VirtualAddress, NULL);
      return 0;
   }
   case BC250_HOST_MapGpuVirtualAddress: {
      D3DDDI_MAPGPUVIRTUALADDRESS *m = arg;
      if (m->BaseAddress) {
         m->VirtualAddress = m->BaseAddress;
      } else {
         h.next_va = MAX2(align64(h.next_va, 65536), align64(m->MinimumAddress, 65536));
         m->VirtualAddress = h.next_va;
         h.next_va += align64(m->SizeInPages * 4096ull, 65536);
      }
      m->PagingFenceValue = h.paging_fence_value;
      record(op, 0, 0, m->VirtualAddress, NULL);
      return 0;
   }
   case BC250_HOST_MakeResident: {
      D3DDDI_MAKERESIDENT *r = arg;
      r->PagingFenceValue = h.paging_fence_value;
      record(op, 0, 0, 0, NULL);
      return 0;
   }
   case BC250_HOST_Lock2: {
      D3DKMT_LOCK2 *l = arg;
      struct obj *o = find(h.allocs, h.n_allocs, l->hAllocation);
      if (!o || !o->live) {
         h.unexpected++;
         return HOST_FAIL;
      }
      if (o->locked)
         h.unexpected++; /* the ICD keeps one lock per allocation */
      o->locked = true;
      if (!o->mem)
         o->mem = calloc(1, (size_t)MAX2((uint64_t)LOCK_BYTES, MIN2(o->bytes, (uint64_t)LOCK_BYTES_MAX)));
      l->pData = o->mem;
      record(op, 0, 0, o->handle, NULL);
      return 0;
   }
   case BC250_HOST_Unlock2: {
      const D3DKMT_UNLOCK2 *u = arg;
      struct obj *o = find(h.allocs, h.n_allocs, u->hAllocation);
      if (!o || !o->live || !o->locked)
         h.unexpected++; /* an Unlock2 without its Lock2 */
      if (o)
         o->locked = false;
      record(op, 0, 0, u->hAllocation, NULL);
      return 0;
   }
   case BC250_HOST_FreeGpuVirtualAddress: {
      const D3DKMT_FREEGPUVIRTUALADDRESS *f = arg;
      record(op, 0, 0, f->BaseAddress, NULL);
      for (unsigned i = 0; i < ARRAY_SIZE(h.fail_va); i++) {
         if (h.fail_va_left[i] && f->BaseAddress == h.fail_va[i]) {
            h.fail_va_left[i]--;
            h.ev[h.n_ev - 1].status = h.fail_va_status[i] ? h.fail_va_status[i] : HOST_FAIL;
            return h.ev[h.n_ev - 1].status;
         }
      }
      return 0;
   }
   case BC250_HOST_Evict:
   case BC250_HOST_GetDeviceState:
      record(op, 0, 0, 0, NULL);
      return 0;
#ifdef BC250_HOST_RETAG_ALLOCATION
   case BC250_HOST_RETAG_ALLOCATION: {
      const struct bc250_host_retag *rt = arg;
      if (!rt || rt->sType != BC250_HOST_RETAG_STYPE || rt->size != sizeof(*rt)) {
         h.unexpected++;
         return HOST_FAIL;
      }
      if (rt->action == BC250_HOST_RETAG_PROBE) {
         if (rt->handle != 0) {
            h.unexpected++;
            return HOST_FAIL;
         }
         record(op, 0, 0, rt->action, NULL);
         return 0;
      }
      if (!rt->handle || (rt->action != BC250_HOST_RETAG_RELEASE && rt->action != BC250_HOST_RETAG_ACQUIRE)) {
         h.unexpected++;
         return HOST_FAIL;
      }
      struct obj *o = find(h.allocs, h.n_allocs, rt->handle);
      if (!o || !o->live) {
         h.unexpected++;
         return HOST_FAIL;
      }
      record(op, 0, rt->handle, rt->action, NULL);
      return 0;
   }
#endif
   default:
      h.unexpected++;
      record(op, 0, 0, 0, NULL);
      return HOST_UNEXPECTED;
   }
}

/* The host's policy for the next make_ws, as radv_wddm2_winsys_create would have copied it in;
 * NULL is a host that chained none. */
static const struct bc250_host_policy_values *ws_policy;

static struct radv_wddm2_winsys *
make_ws(void)
{
   memset(&h, 0, sizeof(h));
   h.thread = GetCurrentThreadId();

   struct radv_wddm2_winsys *ws = calloc(1, sizeof(*ws));
   ws->bc250 = true;
   if (ws_policy)
      ws->bc250_policy = *ws_policy;
   ws->host.sType = BC250_HOST_STYPE;
   ws->host.version = BC250_HOST_VERSION;
   ws->host.size = sizeof(ws->host);
   ws->host.identity = (void *)(uintptr_t)0x1;
   ws->host.userdata = &h;
   ws->host.dispatch = fake_dispatch;
   ws->adapter_h = 0x10;
   ws->device_h = DEVICE_H;
   ws->paging_queue_h = PAGING_QUEUE_H;
   ws->paging_fence_h = PAGING_FENCE_H;
   ws->gpu_info.gfx_level = GFX10;
   ws->gpu_info.pte_fragment_size = 0x200000;
   ws->gpu_info.gart_page_size = 4096;
   radv_wddm2_bo_init_functions(ws);
   radv_wddm2_cs_init_functions(ws);
   return ws;
}

/* The embedder's bind and unbind of the queue that cookie names; bind_ip for a queue of the family of
 * that IP, bind for a GENERAL queue. */
static VkResult
bind_ip(struct radv_wddm2_winsys *ws, struct radeon_winsys_ctx *ctx, enum amd_ip_type ip, void *cookie)
{
   h.in_scope = true;
   h.scope_cookie = cookie;
   VkResult result = ws->base.ctx_bind(ctx, ip, cookie);
   h.in_scope = false;
   h.scope_cookie = NULL;
   return result;
}

static VkResult
bind(struct radv_wddm2_winsys *ws, struct radeon_winsys_ctx *ctx, void *cookie)
{
   return bind_ip(ws, ctx, AMD_IP_GFX, cookie);
}

static VkResult
unbind(struct radv_wddm2_winsys *ws, struct radeon_winsys_ctx *ctx, void *cookie)
{
   h.in_scope = true;
   h.scope_cookie = cookie;
   VkResult result = ws->base.ctx_unbind(ctx);
   h.in_scope = false;
   h.scope_cookie = NULL;
   return result;
}

static struct radeon_winsys_ctx *
new_ctx(struct radv_wddm2_winsys *ws)
{
   struct radeon_winsys_ctx *ctx = NULL;
   if (!ws->base.ctx_create_bindable ||
       ws->base.ctx_create_bindable(&ws->base, RADEON_CTX_PRIORITY_MEDIUM, &ctx) != VK_SUCCESS) {
      fprintf(stderr, "ctx_create_bindable failed\n");
      exit(2);
   }
   return ctx;
}

static struct radv_wddm2_queue *
gfx(struct radeon_winsys_ctx *ctx)
{
   return &radv_wddm2_ctx(ctx)->per_ip[AMD_IP_GFX].queue;
}

static void
app_fence(struct vk_wddm2_monitored_fence *fence)
{
   memset(fence, 0, sizeof(*fence));
   fence->base.type = &vk_wddm2_monitored_fence_type;
   struct obj *o = new_obj(h.syncs, &h.n_syncs, 0x2000);
   o->app = true;
   fence->handle = o->handle;
   fence->value_map = &o->value;
}

/* An allocation the host owns and hands over through bc250_host_import. */
static struct obj *
host_alloc(void)
{
   struct obj *o = new_obj(h.allocs, &h.n_allocs, 0x3000);
   o->app = true;
   return o;
}

/* Laid out as radv_wddm2_cs: the stream, its BO set (none unless a test makes one),
 * and its inline written_primaries array. */
struct fake_cs {
   struct radv_winsys_cs cs;
   struct set *buffers;
   uint32_t written_primaries[RADV_WDDM2_CS_MAX_PRIMARIES];
   uint8_t num_written_primaries;
   struct radv_winsys_ib ib;
   /* BD-599: the BO of a stream whose test names none. Every submit path refuses an IB that is not
    * inside a BO, as RADV never records one: radv_winsys_cs_add_ib_buffer takes the stream's own
    * command BO. A test that cares about the BO contents passes a mapped one instead. */
   struct radv_wddm2_bo ib_bo;
};
_Static_assert(offsetof(struct fake_cs, buffers) == offsetof(struct radv_wddm2_cs, buffers) &&
               offsetof(struct fake_cs, written_primaries) == offsetof(struct radv_wddm2_cs, written_primaries) &&
               offsetof(struct fake_cs, num_written_primaries) == offsetof(struct radv_wddm2_cs, num_written_primaries),
               "fake_cs prefix must match radv_wddm2_cs");

static struct ac_cmdbuf *
fake_cs(struct fake_cs *f, struct radeon_winsys_bo *bo, uint64_t va, unsigned cdw)
{
   memset(f, 0, sizeof(*f));
   if (!bo) {
      /* A BO that holds exactly this IB, so that the stream passes bc250_ib_in_bo. It is never mapped
       * and never named to the host: only the submit paths read its address and size. */
      f->ib_bo.base.va = va;
      f->ib_bo.base.size = (uint64_t)cdw * 4;
      bo = &f->ib_bo.base;
   }
   f->ib.bo = bo;
   f->ib.va = va;
   f->ib.cdw = cdw;
   f->cs.ib_buffers = &f->ib;
   f->cs.num_ib_buffers = 1;
   f->cs.hw_ip = AMD_IP_GFX;
   return &f->cs.base;
}

static VkResult
submit_ip(struct radv_wddm2_winsys *ws, struct radeon_winsys_ctx *ctx, enum amd_ip_type ip, unsigned cs_count,
          struct ac_cmdbuf **cs, uint32_t wait_count, const struct vk_sync_wait *waits, uint32_t signal_count,
          const struct vk_sync_signal *signals)
{
   for (unsigned i = 0; i < cs_count; i++)
      radv_winsys_cs(cs[i])->hw_ip = ip;
   const struct radv_winsys_submit_info info = {
      .ip_type = ip,
      .cs_count = cs_count,
      .cs_array = cs,
   };
   return ws->base.cs_submit(ctx, &info, wait_count, waits, signal_count, signals);
}

static VkResult
submit(struct radv_wddm2_winsys *ws, struct radeon_winsys_ctx *ctx, unsigned cs_count, struct ac_cmdbuf **cs,
       uint32_t wait_count, const struct vk_sync_wait *waits, uint32_t signal_count,
       const struct vk_sync_signal *signals)
{
   const struct radv_winsys_submit_info info = {
      .ip_type = AMD_IP_GFX,
      .cs_count = cs_count,
      .cs_array = cs,
   };
   return ws->base.cs_submit(ctx, &info, wait_count, waits, signal_count, signals);
}

static VkResult
submit_one(struct radv_wddm2_winsys *ws, struct radeon_winsys_ctx *ctx)
{
   struct fake_cs f;
   struct ac_cmdbuf *cs = fake_cs(&f, NULL, 0x100000, 8);
   return submit(ws, ctx, 1, &cs, 0, NULL, 0, NULL);
}

static unsigned
count_op(unsigned from, uint32_t op)
{
   unsigned n = 0;
   for (unsigned i = from; i < h.n_ev; i++)
      n += h.ev[i].op == op;
   return n;
}

static int
find_op(unsigned from, uint32_t op, uint32_t sync)
{
   for (unsigned i = from; i < h.n_ev; i++) {
      if (h.ev[i].op == op && (!sync || h.ev[i].sync == sync))
         return (int)i;
   }
   return -1;
}

/* Every call since from that names a context names this one. */
static bool
names_only(unsigned from, uint32_t context)
{
   for (unsigned i = from; i < h.n_ev; i++) {
      if (h.ev[i].context && h.ev[i].context != context)
         return false;
   }
   return true;
}

static bool
names_sync(unsigned from, uint32_t sync)
{
   for (unsigned i = from; i < h.n_ev; i++) {
      if (h.ev[i].sync == sync)
         return true;
   }
   return false;
}

static bool
event_is(int index, uint32_t op, uint32_t context, uint32_t sync, uint64_t value)
{
   if (index < 0)
      return false;
   const struct event *e = &h.ev[index];
   return e->op == op && e->context == context && e->sync == sync && e->value == value;
}

/* The GPU signal or wait at index names fence with value. */
static bool
event_names(int index, uint32_t fence, uint64_t value)
{
   if (index < 0)
      return false;
   const struct event *e = &h.ev[index];
   for (uint32_t i = 0; i < e->n_objs && i < EV_OBJS; i++) {
      if (e->objs[i] == fence && e->vals[i] == value)
         return true;
   }
   return false;
}

/* The first GPU signal or wait since from that names fence at any position. */
static int
find_naming(unsigned from, uint32_t op, uint32_t fence)
{
   for (unsigned i = from; i < h.n_ev; i++) {
      if (h.ev[i].op != op)
         continue;
      for (uint32_t k = 0; k < h.ev[i].n_objs && k < EV_OBJS; k++) {
         if (h.ev[i].objs[k] == fence)
            return (int)i;
      }
   }
   return -1;
}

static void
contract(void)
{
   check(!h.queue_op_out_of_scope, "queue-scoped calls only inside the bind or unbind of their cookie (%u outside)",
         h.queue_op_out_of_scope);
   check(!h.cookie_mismatch, "every context goes back through the cookie it came from (%u mismatches)",
         h.cookie_mismatch);
   check(!h.wrong_thread, "every call on the calling thread (%u on others)", h.wrong_thread);
   check(!h.dead_context && !h.dead_sync, "no call names a destroyed context or fence (%u, %u)", h.dead_context,
         h.dead_sync);
   check(!h.device_contexts, "no device-level context (%u calls)", h.device_contexts);
   check(!h.unexpected, "no unexpected host call (%u)", h.unexpected);
   check(!h.locked_destroy, "no allocation destroyed while locked (%u)", h.locked_destroy);
}

static void
test_bind_failure(void)
{
   static const struct {
      uint32_t op;
      unsigned nth;
      const char *name;
      unsigned destroyed_contexts;
   } steps[] = {
      {BC250_HOST_CREATE_QUEUE_CONTEXT, 1, "context", 0},
      {BC250_HOST_CreateSynchronizationObject2, 1, "progress fence", 1},
      {BC250_HOST_CreateSynchronizationObject2, 2, "companion fence", 1},
   };
   void *const cookie = (void *)(uintptr_t)0xA0;

   for (unsigned i = 0; i < ARRAY_SIZE(steps); i++) {
      struct radv_wddm2_winsys *ws = make_ws();
      struct radeon_winsys_ctx *ctx = new_ctx(ws);
      h.fail_op = steps[i].op;
      h.fail_nth = steps[i].nth;

      VkResult result = bind(ws, ctx, cookie);
      check(result != VK_SUCCESS, "%s failure fails the bind (%d)", steps[i].name, result);
      check(!live(h.contexts, h.n_contexts, false) && !live(h.syncs, h.n_syncs, false),
            "%s failure leaves no context or fence (%u, %u live)", steps[i].name,
            live(h.contexts, h.n_contexts, false), live(h.syncs, h.n_syncs, false));
      check(count_op(0, BC250_HOST_DESTROY_QUEUE_CONTEXT) == steps[i].destroyed_contexts,
            "%s failure destroys the context it created, within the bind (%u)", steps[i].name,
            count_op(0, BC250_HOST_DESTROY_QUEUE_CONTEXT));

      unsigned mark = h.n_ev;
      check(submit_one(ws, ctx) == VK_ERROR_VALIDATION_FAILED && h.n_ev == mark,
            "after a failed bind the queue refuses to submit, with no host call");

      h.fail_op = 0;
      result = bind(ws, ctx, cookie);
      check(result == VK_SUCCESS && live(h.contexts, h.n_contexts, false) == 1 &&
               live(h.syncs, h.n_syncs, false) == 2,
            "a retry binds: one context, two fences (%d)", result);
      check(unbind(ws, ctx, cookie) == VK_SUCCESS && !live(h.contexts, h.n_contexts, false) &&
               !live(h.syncs, h.n_syncs, false),
            "unbind after the retry releases everything");
      mark = h.n_ev;
      ws->base.ctx_destroy(ctx);
      check(h.n_ev == mark, "destroying the unbound context makes no host call");
      contract();
   }

   /* A lost device and a second bind are refused before creating anything. */
   struct radv_wddm2_winsys *ws = make_ws();
   struct radeon_winsys_ctx *ctx = new_ctx(ws);
   h.status = -1;
   VkResult result = bind(ws, ctx, cookie);
   check(result == VK_ERROR_DEVICE_LOST && !count_op(0, BC250_HOST_CREATE_QUEUE_CONTEXT) &&
            !count_op(0, BC250_HOST_CreateSynchronizationObject2),
         "a lost device is refused before any creation (%d)", result);
   h.status = 0;
   check(bind(ws, ctx, cookie) == VK_SUCCESS, "the same queue binds once the device is back");
   unsigned mark = h.n_ev;
   check(bind(ws, ctx, cookie) != VK_SUCCESS && h.n_ev == mark, "a bound queue refuses a second bind, no host call");
   check(unbind(ws, ctx, cookie) == VK_SUCCESS, "unbind");
   mark = h.n_ev;
   check(unbind(ws, ctx, cookie) != VK_SUCCESS && h.n_ev == mark, "an unbound queue refuses unbind, no host call");
   ws->base.ctx_destroy(ctx);
   contract();
}

static void
test_second_queue(void)
{
   void *const cookie_a = (void *)(uintptr_t)0xA0, *const cookie_b = (void *)(uintptr_t)0xB0;
   struct radv_wddm2_winsys *ws = make_ws();
   struct radeon_winsys_ctx *a = new_ctx(ws), *b = new_ctx(ws);

   check(bind(ws, a, cookie_a) == VK_SUCCESS && bind(ws, b, cookie_b) == VK_SUCCESS, "both queues bind");
   struct radv_wddm2_queue *qa = gfx(a), *qb = gfx(b);
   check(qa->context_h && qb->context_h && qa->context_h != qb->context_h, "each queue has its own context (%x, %x)",
         qa->context_h, qb->context_h);
   const uint32_t fences[4] = {qa->bc250_progress.handle, qa->vm_fence.handle, qb->bc250_progress.handle,
                               qb->vm_fence.handle};
   bool distinct = true;
   for (unsigned i = 0; i < 4; i++) {
      distinct &= fences[i] != 0;
      for (unsigned j = 0; j < i; j++)
         distinct &= fences[i] != fences[j];
   }
   check(distinct, "each queue has its own progress and companion fences (%x %x %x %x)", fences[0], fences[1],
         fences[2], fences[3]);
   check(find(h.contexts, h.n_contexts, qa->context_h)->cookie == cookie_a &&
            find(h.contexts, h.n_contexts, qb->context_h)->cookie == cookie_b,
         "each context was created through its own queue's cookie");
   check(live(h.contexts, h.n_contexts, false) == 2 && live(h.syncs, h.n_syncs, false) == 4,
         "two queues hold two contexts and four fences, no more");

   check(unbind(ws, a, cookie_a) == VK_SUCCESS && unbind(ws, b, cookie_b) == VK_SUCCESS, "both unbind");
   ws->base.ctx_destroy(a);
   ws->base.ctx_destroy(b);
   check(!live(h.contexts, h.n_contexts, false) && !live(h.syncs, h.n_syncs, false), "nothing left");
   contract();
}

/* BC250_SUBMIT_COALESCE=0: the sequence before coalescing, a progress signal of its own after every IB
 * (test_submit_coalesce has the default). */
static void
test_signal_wait(void)
{
   LAB_FLAVOUR_ONLY();
   void *const cookie_a = (void *)(uintptr_t)0xA0, *const cookie_b = (void *)(uintptr_t)0xB0;
   _putenv_s("BC250_SUBMIT_COALESCE", "0");
   struct radv_wddm2_winsys *ws = make_ws();
   _putenv_s("BC250_SUBMIT_COALESCE", "");
   check(!ws->bc250_merge_signals && !ws->bc250_drop_waits, "BC250_SUBMIT_COALESCE=0: no merge, no dropped wait");
   const unsigned slots = ws->bc250_gather_slots;
   struct radeon_winsys_ctx *a = new_ctx(ws), *b = new_ctx(ws);
   bind(ws, a, cookie_a);
   bind(ws, b, cookie_b);
   struct radv_wddm2_queue *qa = gfx(a), *qb = gfx(b);
   struct vk_wddm2_monitored_fence f1, f2;
   app_fence(&f1);
   app_fence(&f2);
   struct fake_cs fc;
   struct ac_cmdbuf *cs = fake_cs(&fc, NULL, 0x100000, 8);

   /* A signals f1. */
   unsigned mark = h.n_ev;
   const struct vk_sync_signal signal1 = {.sync = &f1.base, .signal_value = 1};
   check(submit(ws, a, 1, &cs, 0, NULL, 1, &signal1) == VK_SUCCESS, "A submits and signals f1");
   int sub = find_op(mark, BC250_HOST_SubmitCommand, 0);
   int prog = find_op(mark, BC250_HOST_SignalSynchronizationObjectFromGpu2, qa->bc250_progress.handle);
   int pub = find_op(mark, BC250_HOST_PUBLISH_PROGRESS, 0);
   int sig = find_op(mark, BC250_HOST_SignalSynchronizationObjectFromGpu2, f1.handle);
   check(event_is(sub, BC250_HOST_SubmitCommand, qa->context_h, 0, 0x100000), "A's IB goes to A's context");
   check(event_is(prog, BC250_HOST_SignalSynchronizationObjectFromGpu2, qa->context_h, qa->bc250_progress.handle, 1),
         "A's progress fence 1 is signalled on A's context");
   check(event_is(pub, BC250_HOST_PUBLISH_PROGRESS, qa->context_h, qa->bc250_progress.handle, 1),
         "A's progress is published with A's context and fence");
   check(event_is(sig, BC250_HOST_SignalSynchronizationObjectFromGpu2, qa->context_h, f1.handle, 1),
         "f1 is signalled on A's context");
   check(sub < prog && prog < sig, "order: IB, progress, application signal");
   check(names_only(mark, qa->context_h) && !names_sync(mark, qb->bc250_progress.handle) &&
            !names_sync(mark, qb->vm_fence.handle),
         "A's submission names nothing of B");

   /* B waits for f1 and signals f2. */
   mark = h.n_ev;
   const struct vk_sync_wait wait1 = {.sync = &f1.base, .wait_value = 1};
   const struct vk_sync_signal signal2 = {.sync = &f2.base, .signal_value = 1};
   check(submit(ws, b, 1, &cs, 1, &wait1, 1, &signal2) == VK_SUCCESS, "B waits for f1, submits, signals f2");
   int wait = find_op(mark, BC250_HOST_WaitForSynchronizationObjectFromGpu, 0);
   sub = find_op(mark, BC250_HOST_SubmitCommand, 0);
   prog = find_op(mark, BC250_HOST_SignalSynchronizationObjectFromGpu2, qb->bc250_progress.handle);
   sig = find_op(mark, BC250_HOST_SignalSynchronizationObjectFromGpu2, f2.handle);
   check(event_is(wait, BC250_HOST_WaitForSynchronizationObjectFromGpu, qb->context_h, f1.handle, 1),
         "B's context waits for f1 on the GPU");
   check(event_is(sub, BC250_HOST_SubmitCommand, qb->context_h, 0, 0x100000), "B's IB goes to B's context");
   check(event_is(prog, BC250_HOST_SignalSynchronizationObjectFromGpu2, qb->context_h, qb->bc250_progress.handle, 1),
         "B's progress starts at 1 on its own fence");
   check(event_is(sig, BC250_HOST_SignalSynchronizationObjectFromGpu2, qb->context_h, f2.handle, 1),
         "f2 is signalled on B's context");
   check(wait < sub && sub < prog && prog < sig, "order: wait, IB, progress, application signal");
   check(names_only(mark, qb->context_h) && !names_sync(mark, qa->bc250_progress.handle) &&
            !names_sync(mark, qa->vm_fence.handle),
         "B's submission names nothing of A");
   check(!count_op(0, BC250_HOST_WaitForSynchronizationObjectFromCpu), "no CPU wait so far");

   /* Off, a wait the CPU already sees complete still reaches the GPU. */
   *f1.value_map = 1;
   mark = h.n_ev;
   check(submit(ws, b, 1, &cs, 1, &wait1, 0, NULL) == VK_SUCCESS &&
            event_is(find_op(mark, BC250_HOST_WaitForSynchronizationObjectFromGpu, 0),
                     BC250_HOST_WaitForSynchronizationObjectFromGpu, qb->context_h, f1.handle, 1),
         "off, B's wait for a complete f1 still goes to the GPU");
   check(ws->submit_stats.progress_separate == 3 && !ws->submit_stats.progress_merged &&
            ws->submit_stats.wait_calls == 2 && !ws->submit_stats.wait_dropped,
         "counted: 3 progress signals of their own, none merged, 2 wait calls, none dropped");

   /* Gather slots retire on the queue's own progress fence. The fake GPU
    * completes nothing on its own, so A's first slot comes round again
    * before A's value 1 retires. It holds no BO (one IB is the IB1
    * itself), so nothing is kept and nothing waits (BD-254). */
   for (unsigned i = 1; i < slots; i++)
      submit_one(ws, a);
   check(!count_op(0, BC250_HOST_WaitForSynchronizationObjectFromCpu), "A's first %u submissions need no CPU wait",
         slots);
   mark = h.n_ev;
   check(submit_one(ws, a) == VK_SUCCESS, "A's submission %u", slots + 1);
   check(!count_op(mark, BC250_HOST_WaitForSynchronizationObjectFromCpu) && !qa->bc250_gather_spare_count &&
            qa->bc250_gather[0].retire_value == slots + 1 && ws->submit_stats.gather_busy == 1,
         "A's busy first slot needs no CPU wait and keeps no spare; it retires on %u now", slots + 1);
   check(names_only(mark, qa->context_h) && !names_sync(mark, qb->bc250_progress.handle),
         "A's slot reuse never waits on B");
   mark = h.n_ev;
   for (unsigned i = 2; i < slots; i++)
      submit_one(ws, b);
   check(!count_op(mark, BC250_HOST_WaitForSynchronizationObjectFromCpu),
         "B's slots are its own: %u submissions, no CPU wait", slots - 2);
   check(qa->bc250_progress.wait_value == slots + 1 && qb->bc250_progress.wait_value == slots,
         "progress values count per queue (A %llu, B %llu)", (unsigned long long)qa->bc250_progress.wait_value,
         (unsigned long long)qb->bc250_progress.wait_value);

   unbind(ws, a, cookie_a);
   unbind(ws, b, cookie_b);
   ws->base.ctx_destroy(a);
   ws->base.ctx_destroy(b);
   contract();
}

static void
test_gather_teardown(void)
{
   void *const cookie_a = (void *)(uintptr_t)0xA0, *const cookie_b = (void *)(uintptr_t)0xB0;
   struct radv_wddm2_winsys *ws = make_ws();
   struct radeon_winsys_ctx *a = new_ctx(ws), *b = new_ctx(ws);
   bind(ws, a, cookie_a);
   bind(ws, b, cookie_b);
   struct radv_wddm2_queue *qa = gfx(a), *qb = gfx(b);
   const uint32_t a_context = qa->context_h, a_progress = qa->bc250_progress.handle, a_vm = qa->vm_fence.handle;

   /* Two command streams are packed into a gather BO of A's. */
   struct radeon_winsys_bo *src[2] = {NULL, NULL};
   for (unsigned i = 0; i < 2; i++)
      ws->base.buffer_create(&ws->base, 4096, 4096, RADEON_DOMAIN_GTT,
                             RADEON_FLAG_CPU_ACCESS | RADEON_FLAG_NO_INTERPROCESS_SHARING, 0, 0, NULL, &src[i]);
   check(src[0] && src[1], "two command BOs");
   const unsigned allocs_before = live(h.allocs, h.n_allocs, false);
   struct fake_cs f0, f1;
   struct ac_cmdbuf *cs[2] = {fake_cs(&f0, src[0], src[0]->va, 16), fake_cs(&f1, src[1], src[1]->va, 16)};
   check(submit(ws, a, 2, cs, 0, NULL, 0, NULL) == VK_SUCCESS, "A submits two command streams");
   check(live(h.allocs, h.n_allocs, false) == allocs_before + 1 && qa->bc250_gather[0].bo,
         "A owns one gather BO");
   const uint32_t gather = qa->bc250_gather[0].bo->handle;

   /* Unbind: wait for A's last submission, then progress fence, gather
    * BOs, companion fence, context, all inside the unbind. */
   unsigned mark = h.n_ev;
   check(unbind(ws, a, cookie_a) == VK_SUCCESS, "A unbinds");
   int wait = find_op(mark, BC250_HOST_WaitForSynchronizationObjectFromCpu, 0);
   int progress = find_op(mark, BC250_HOST_DestroySynchronizationObject, a_progress);
   int bo = -1;
   for (unsigned i = mark; i < h.n_ev; i++) {
      if (h.ev[i].op == BC250_HOST_DestroyAllocation2 && h.ev[i].value == gather)
         bo = (int)i;
   }
   int vm = find_op(mark, BC250_HOST_DestroySynchronizationObject, a_vm);
   int context = find_op(mark, BC250_HOST_DESTROY_QUEUE_CONTEXT, 0);
   check(event_is(wait, BC250_HOST_WaitForSynchronizationObjectFromCpu, 0, a_progress, 1),
         "unbind first waits for A's last submission (progress 1)");
   check(wait < progress && progress < bo && bo < vm && vm < context,
         "then releases progress fence, gather BO, companion fence, context (%d %d %d %d %d)", wait, progress, bo,
         vm, context);
   check(context >= 0 && h.ev[context].context == a_context && h.ev[context].cookie == cookie_a &&
            h.ev[context].in_scope,
         "A's context goes back through A's cookie, inside the unbind");
   check(live(h.allocs, h.n_allocs, false) == allocs_before && live(h.syncs, h.n_syncs, false) == 2 &&
            live(h.contexts, h.n_contexts, false) == 1,
         "only B's context and fences remain");

   /* Nothing names A again. */
   mark = h.n_ev;
   check(submit_one(ws, a) == VK_ERROR_VALIDATION_FAILED, "A refuses to submit after unbind");
   check(ws->base.buffer_virtual_bind_begin(&ws->base, a, AMD_IP_GFX) == VK_ERROR_VALIDATION_FAILED,
         "A refuses a sparse transaction after unbind");
   check(ws->base.ctx_wait_idle(a, AMD_IP_GFX, 0), "A is idle after unbind");
   ws->base.ctx_destroy(a);
   check(h.n_ev == mark, "after unbind A makes no host call at all");

   /* B is untouched. */
   mark = h.n_ev;
   check(submit_one(ws, b) == VK_SUCCESS && names_only(mark, qb->context_h), "B still submits on its own context");

   unbind(ws, b, cookie_b);
   ws->base.ctx_destroy(b);
   for (unsigned i = 0; i < 2; i++)
      ws->base.buffer_destroy(&ws->base, src[i]);
   check(!live(h.contexts, h.n_contexts, false) && !live(h.syncs, h.n_syncs, false) &&
            !live(h.allocs, h.n_allocs, false),
         "nothing left");
   contract();
}

static void
test_device_loss(void)
{
   void *const cookie = (void *)(uintptr_t)0xC0;
   struct radv_wddm2_winsys *ws = make_ws();
   struct radeon_winsys_ctx *c = new_ctx(ws);
   bind(ws, c, cookie);
   const uint32_t context = gfx(c)->context_h;
   const uint32_t progress = gfx(c)->bc250_progress.handle, vm = gfx(c)->vm_fence.handle;
   check(submit_one(ws, c) == VK_SUCCESS, "C submits once; its progress 1 is pending");

   h.status = -1;
   unsigned mark = h.n_ev;
   VkResult result = unbind(ws, c, cookie);
   check(result == VK_ERROR_DEVICE_LOST, "unbind on a lost device reports the unretired submission (%d)", result);
   check(!count_op(mark, BC250_HOST_WaitForSynchronizationObjectFromCpu), "no CPU wait on a lost device");
   check(!count_op(mark, BC250_HOST_DestroySynchronizationObject) && !count_op(mark, BC250_HOST_DestroyAllocation2) &&
            !count_op(mark, BC250_HOST_DESTROY_QUEUE_CONTEXT),
         "a lost device is not retirement: nothing is destroyed");
   check(gfx(c)->context_h == context && gfx(c)->bc250_progress.handle == progress && gfx(c)->vm_fence.handle == vm,
         "the queue keeps its context and both fences");
   check(find(h.contexts, h.n_contexts, context)->live && live(h.syncs, h.n_syncs, false) == 2, "and they stay live");
   check(!ws->base.ctx_wait_idle(c, AMD_IP_GFX, 0), "the unbound queue does not report idle");

   h.status = 0;
   mark = h.n_ev;
   check(bind(ws, c, cookie) != VK_SUCCESS && h.n_ev == mark,
         "the queue is not bound again, even once the device is back, with no host call");
   check(submit_one(ws, c) == VK_ERROR_VALIDATION_FAILED && h.n_ev == mark, "and refuses to submit");
   ws->base.ctx_destroy(c);
   check(h.n_ev == mark, "destroying it makes no host call: what it kept is left to the device");
   contract();
}

static void
test_abandon(void)
{
   void *const cookie = (void *)(uintptr_t)0xD0;
   struct radv_wddm2_winsys *ws = make_ws();
   struct radeon_winsys_ctx *d = new_ctx(ws);
   bind(ws, d, cookie);
   const uint32_t context = gfx(d)->context_h;
   submit_one(ws, d);

   /* vkDestroyDevice with the queue still bound: the context stays with the
    * embedder's queue, the device's fences go. */
   unsigned mark = h.n_ev;
   ws->base.ctx_destroy(d);
   bool cookie_used = false;
   for (unsigned i = mark; i < h.n_ev; i++)
      cookie_used |= h.ev[i].cookie != NULL;
   check(!count_op(mark, BC250_HOST_DESTROY_QUEUE_CONTEXT) && !cookie_used,
         "destroy while bound never calls through the cookie");
   check(count_op(mark, BC250_HOST_DestroySynchronizationObject) == 2 && !live(h.syncs, h.n_syncs, false),
         "its fences are released");
   check(find(h.contexts, h.n_contexts, context)->live, "its context is left to the embedder's queue");
   contract();
}

static void
test_outside_scope(void)
{
   void *const cookie = (void *)(uintptr_t)0xE0;
   struct radv_wddm2_winsys *ws = make_ws();
   struct radeon_winsys_ctx *e = new_ctx(ws);
   struct vk_wddm2_monitored_fence f;
   app_fence(&f);
   const struct vk_sync_wait wait = {.sync = &f.base, .wait_value = 1};
   const struct vk_sync_signal signal = {.sync = &f.base, .signal_value = 2};
   struct fake_cs fc;
   struct ac_cmdbuf *cs = fake_cs(&fc, NULL, 0x100000, 8);

   unsigned mark = h.n_ev;
   check(submit(ws, e, 1, &cs, 1, &wait, 1, &signal) == VK_ERROR_VALIDATION_FAILED,
         "a queue never bound refuses a submission");
   check(submit(ws, e, 0, NULL, 0, NULL, 1, &signal) == VK_ERROR_VALIDATION_FAILED,
         "and a signal-only submission");
   check(ws->base.buffer_virtual_bind_begin(&ws->base, e, AMD_IP_GFX) == VK_ERROR_VALIDATION_FAILED,
         "and a sparse transaction");
   check(ws->base.ctx_wait_idle(e, AMD_IP_GFX, 0), "and is idle");
   check(h.n_ev == mark, "none of that reaches the host");

   check(bind(ws, e, cookie) == VK_SUCCESS && submit(ws, e, 1, &cs, 0, NULL, 1, &signal) == VK_SUCCESS,
         "bound, it submits");
   check(unbind(ws, e, cookie) == VK_SUCCESS, "unbind");
   mark = h.n_ev;
   check(submit(ws, e, 1, &cs, 1, &wait, 1, &signal) == VK_ERROR_VALIDATION_FAILED && h.n_ev == mark,
         "after unbind it refuses again, with no host call");

   /* Nothing arrives after the calls returned: the winsys submits nothing
    * asynchronously. */
   mark = h.n_ev;
   Sleep(100);
   check(h.n_ev == mark, "no host call after the last call returned (100 ms)");
   ws->base.ctx_destroy(e);
   contract();
}

static void
test_internal_queue(void)
{
   void *const cookie_a = (void *)(uintptr_t)0xA0;
   struct radv_wddm2_winsys *ws = make_ws();
   struct radeon_winsys_ctx *internal = new_ctx(ws), *a = new_ctx(ws);

   check(bind(ws, internal, NULL) == VK_SUCCESS, "the internal queue binds with a NULL cookie");
   check(bind(ws, a, cookie_a) == VK_SUCCESS, "an application queue binds");
   const uint32_t internal_context = gfx(internal)->context_h, a_context = gfx(a)->context_h;
   check(find(h.contexts, h.n_contexts, internal_context)->cookie == NULL &&
            find(h.contexts, h.n_contexts, a_context)->cookie == cookie_a,
         "the internal context comes from the NULL cookie, the other from its own");

   unsigned mark = h.n_ev;
   check(unbind(ws, a, cookie_a) == VK_SUCCESS, "the application queue unbinds");
   int destroy = find_op(mark, BC250_HOST_DESTROY_QUEUE_CONTEXT, 0);
   check(event_is(destroy, BC250_HOST_DESTROY_QUEUE_CONTEXT, a_context, 0, 0) && h.ev[destroy].cookie == cookie_a &&
            count_op(mark, BC250_HOST_DESTROY_QUEUE_CONTEXT) == 1,
         "only its context goes, through its cookie");
   check(find(h.contexts, h.n_contexts, internal_context)->live, "the internal context lives on");
   mark = h.n_ev;
   check(submit_one(ws, internal) == VK_SUCCESS && names_only(mark, internal_context),
         "the internal queue still submits on its own context");

   mark = h.n_ev;
   check(unbind(ws, internal, NULL) == VK_SUCCESS, "the internal queue unbinds last");
   destroy = find_op(mark, BC250_HOST_DESTROY_QUEUE_CONTEXT, 0);
   check(event_is(destroy, BC250_HOST_DESTROY_QUEUE_CONTEXT, internal_context, 0, 0) &&
            h.ev[destroy].cookie == NULL,
         "its context goes back through the NULL cookie");
   ws->base.ctx_destroy(internal);
   ws->base.ctx_destroy(a);
   check(!live(h.contexts, h.n_contexts, false) && !live(h.syncs, h.n_syncs, false), "nothing left");
   contract();
}

static void
test_sparse(void)
{
   void *const cookie_a = (void *)(uintptr_t)0xA0, *const cookie_b = (void *)(uintptr_t)0xB0;
   struct radv_wddm2_winsys *ws = make_ws();
   struct radeon_winsys_ctx *a = new_ctx(ws), *b = new_ctx(ws);
   bind(ws, a, cookie_a);
   bind(ws, b, cookie_b);
   struct radv_wddm2_queue *qa = gfx(a), *qb = gfx(b);

   struct radeon_winsys_bo *parent = NULL, *memory = NULL;
   ws->base.buffer_create(&ws->base, 65536, 65536, RADEON_DOMAIN_VRAM, RADEON_FLAG_VIRTUAL, 0, 0, NULL, &parent);
   ws->base.buffer_create(&ws->base, 65536, 65536, RADEON_DOMAIN_VRAM, RADEON_FLAG_NO_INTERPROCESS_SHARING, 0, 0,
                          NULL, &memory);
   check(parent && memory, "a sparse buffer and its memory");

   unsigned mark = h.n_ev;
   check(ws->base.buffer_virtual_bind_begin(&ws->base, b, AMD_IP_GFX) == VK_SUCCESS &&
            ws->base.buffer_virtual_bind(&ws->base, b, AMD_IP_GFX, parent, 0, 65536, memory, 0) == VK_SUCCESS &&
            ws->base.buffer_virtual_bind_end(&ws->base, b, AMD_IP_GFX, 0, 0, NULL, true) == VK_SUCCESS,
         "B binds sparse memory");
   int boundary = find_op(mark, BC250_HOST_SignalSynchronizationObjectFromGpu2, 0);
   int update = find_op(mark, BC250_HOST_UpdateGpuVirtualAddress, 0);
   int wait = find_op(mark, BC250_HOST_WaitForSynchronizationObjectFromGpu, 0);
   check(event_is(boundary, BC250_HOST_SignalSynchronizationObjectFromGpu2, qb->context_h, qb->vm_fence.handle, 1),
         "the boundary is signalled on B's context with B's companion fence");
   check(event_is(update, BC250_HOST_UpdateGpuVirtualAddress, qb->context_h, qb->vm_fence.handle, 1),
         "the mapping update runs on B's context and B's companion fence");
   check(event_is(wait, BC250_HOST_WaitForSynchronizationObjectFromGpu, qb->context_h, qb->vm_fence.handle, 2),
         "B's context waits for the update before later work");
   check(names_only(mark, qb->context_h) && !names_sync(mark, qa->vm_fence.handle) &&
            !names_sync(mark, qa->bc250_progress.handle),
         "nothing of A takes part");
   check(qa->vm_fence.wait_value == 0 && qb->vm_fence.wait_value == 2, "only B's companion fence advanced");

   unbind(ws, a, cookie_a);
   unbind(ws, b, cookie_b);
   ws->base.ctx_destroy(a);
   ws->base.ctx_destroy(b);
   ws->base.buffer_destroy(&ws->base, parent);
   ws->base.buffer_destroy(&ws->base, memory);
   contract();
}

static void
test_rebind(void)
{
   void *const cookie_a = (void *)(uintptr_t)0xA0, *const cookie_b = (void *)(uintptr_t)0xB0;
   struct radv_wddm2_winsys *ws = make_ws();
   struct radeon_winsys_ctx *q = new_ctx(ws);

   /* The first user wraps the gather slots, so the queue ends with a
    * gather BO, retirement values and a progress value of its own. */
   check(bind(ws, q, cookie_a) == VK_SUCCESS, "the queue binds for its first user");
   const uint32_t old_context = gfx(q)->context_h;
   const uint32_t old_progress = gfx(q)->bc250_progress.handle, old_vm = gfx(q)->vm_fence.handle;
   struct radeon_winsys_bo *src[2] = {NULL, NULL};
   for (unsigned i = 0; i < 2; i++)
      ws->base.buffer_create(&ws->base, 4096, 4096, RADEON_DOMAIN_GTT,
                             RADEON_FLAG_CPU_ACCESS | RADEON_FLAG_NO_INTERPROCESS_SHARING, 0, 0, NULL, &src[i]);
   struct fake_cs f0, f1;
   struct ac_cmdbuf *cs[2] = {fake_cs(&f0, src[0], src[0]->va, 16), fake_cs(&f1, src[1], src[1]->va, 16)};
   check(submit(ws, q, 2, cs, 0, NULL, 0, NULL) == VK_SUCCESS, "the first user packs a gather BO");
   for (unsigned i = 1; i <= ws->bc250_gather_slots; i++)
      submit_one(ws, q);
   unsigned reuse_waits = 0;
   for (unsigned i = 0; i < h.n_ev; i++)
      reuse_waits += h.ev[i].op == BC250_HOST_WaitForSynchronizationObjectFromCpu && h.ev[i].sync == old_progress;
   check(!reuse_waits && gfx(q)->bc250_progress.wait_value == ws->bc250_gather_slots + 1 &&
            gfx(q)->bc250_gather_spare_count == 1,
         "and wraps the gather slots (%llu submissions, no reuse wait, the busy gather BO kept as a spare)",
         (unsigned long long)gfx(q)->bc250_progress.wait_value);
   check(unbind(ws, q, cookie_a) == VK_SUCCESS && live(h.allocs, h.n_allocs, false) == 2,
         "unbind releases the gather BO with the rest");

   /* V7: the engine may hand the same VkQueue to another D3D12 queue. */
   check(bind(ws, q, cookie_b) == VK_SUCCESS, "the same queue binds for another user");
   struct radv_wddm2_queue *g = gfx(q);
   check(g->context_h && g->context_h != old_context &&
            find(h.contexts, h.n_contexts, g->context_h)->cookie == cookie_b,
         "with a new context, created through the new cookie");
   check(g->bc250_progress.handle != old_progress && g->vm_fence.handle != old_vm &&
            !g->bc250_progress.wait_value && !g->vm_fence.wait_value && !g->bc250_gather_index,
         "new fences, and no fence value or gather slot of the first user");
   unsigned mark = h.n_ev;
   check(submit_one(ws, q) == VK_SUCCESS, "the new user submits");
   check(!count_op(mark, BC250_HOST_WaitForSynchronizationObjectFromCpu),
         "its first submission waits for nothing of the first user");
   check(event_is(find_op(mark, BC250_HOST_SignalSynchronizationObjectFromGpu2, g->bc250_progress.handle),
                  BC250_HOST_SignalSynchronizationObjectFromGpu2, g->context_h, g->bc250_progress.handle, 1),
         "its progress starts at 1 on its own fence");
   check(names_only(mark, g->context_h) && !names_sync(mark, old_progress) && !names_sync(mark, old_vm),
         "nothing names the first user's context or fences");

   check(unbind(ws, q, cookie_b) == VK_SUCCESS, "unbind");
   ws->base.ctx_destroy(q);
   for (unsigned i = 0; i < 2; i++)
      ws->base.buffer_destroy(&ws->base, src[i]);
   check(!live(h.contexts, h.n_contexts, false) && !live(h.syncs, h.n_syncs, false) &&
            !live(h.allocs, h.n_allocs, false),
         "nothing left");
   contract();
}

/* The two reproducers of review 606, with their checks unchanged. Each
 * also checks that the queue keeping objects is not bound again and that
 * destroying it makes no host call. */
static void
test_review_wait_failure(void)
{
   void *cookie = (void *)(uintptr_t)0xAA;
   struct radv_wddm2_winsys *ws = make_ws();
   struct radeon_winsys_ctx *ctx = new_ctx(ws);
   check(bind(ws, ctx, cookie) == VK_SUCCESS, "bind positive control");
   check(submit_one(ws, ctx) == VK_SUCCESS, "pending work positive control");
   h.fail_op = BC250_HOST_WaitForSynchronizationObjectFromCpu;
   h.fail_nth = 1;
   unsigned mark = h.n_ev;
   check(unbind(ws, ctx, cookie) == VK_ERROR_DEVICE_LOST, "failed wait reports loss");
   check(h.fail_seen == 1, "wait failure was injected");
   check(!count_op(mark, BC250_HOST_DestroySynchronizationObject),
         "unretired work retains fences until terminal ownership handoff");
   check(gfx(ctx)->bc250_progress.handle != 0,
         "unretired progress ownership is retained");

   h.fail_op = 0;
   mark = h.n_ev;
   check(bind(ws, ctx, cookie) != VK_SUCCESS && h.n_ev == mark, "the queue is not bound again, no host call");
   ws->base.ctx_destroy(ctx);
   check(h.n_ev == mark, "destroying it makes no host call");
   contract();
}

static void
test_review_destroy_failure(void)
{
   void *cookie = (void *)(uintptr_t)0xBB;
   struct radv_wddm2_winsys *ws = make_ws();
   struct radeon_winsys_ctx *ctx = new_ctx(ws);
   check(bind(ws, ctx, cookie) == VK_SUCCESS, "bind positive control");
   uint32_t context = gfx(ctx)->context_h;
   h.fail_op = BC250_HOST_DESTROY_QUEUE_CONTEXT;
   h.fail_nth = 1;
   VkResult result = unbind(ws, ctx, cookie);
   check(h.fail_seen == 1 && find(h.contexts, h.n_contexts, context)->live,
         "destroy failure leaves host context live");
   check(result != VK_SUCCESS, "failed context destruction must not report success (result=%d)", result);
   check(gfx(ctx)->context_h == context,
         "failed context destruction retains ownership pending explicit handoff");

   h.fail_op = 0;
   unsigned mark = h.n_ev;
   check(bind(ws, ctx, cookie) != VK_SUCCESS && h.n_ev == mark, "the queue is not bound again, no host call");
   ws->base.ctx_destroy(ctx);
   check(h.n_ev == mark, "destroying it makes no host call, through the cookie or otherwise");
   contract();
}

/* Allocations imported from the host: mapped only with
 * BC250_HOST_IMPORT_CPU_MAP, through the host's Lock2 and Unlock2, and
 * never released by the ICD. */
static void
test_hosted_map(void)
{
   struct radv_wddm2_winsys *ws = make_ws();
   void *const identity = ws->host.identity;
   const uint64_t va = 0x800000000ull, size = 65536;
   const uint64_t vram_vis = ws->allocated_vram_vis;

   /* Without the flag the ICD never maps it. */
   struct obj *plain = host_alloc();
   struct radeon_winsys_bo *bo = NULL;
   unsigned mark = h.n_ev;
   check(ws->base.buffer_from_hosted(&ws->base, identity, plain->handle, 0, va, size, &bo) == VK_SUCCESS && bo &&
            h.n_ev == mark,
         "an import without flags succeeds, no host call");
   check(ws->base.buffer_map(&ws->base, bo, false, NULL) == NULL && h.n_ev == mark,
         "and is not mapped, with no host call");
   ws->base.buffer_destroy(&ws->base, bo);
   check(h.n_ev == mark && plain->live, "destroying it makes no host call; the allocation stays the host's");

   /* With it, the first map locks the host's allocation, once. */
   struct obj *mappable = host_alloc();
   bo = NULL;
   mark = h.n_ev;
   check(ws->base.buffer_from_hosted(&ws->base, identity, mappable->handle, BC250_HOST_IMPORT_CPU_MAP, va, size,
                                     &bo) == VK_SUCCESS && bo && h.n_ev == mark,
         "an import with BC250_HOST_IMPORT_CPU_MAP succeeds, no host call");
   void *ptr = ws->base.buffer_map(&ws->base, bo, false, NULL);
   check(ptr && ptr == mappable->mem, "the map returns the host's pData");
   check(h.n_ev == mark + 1 && event_is((int)mark, BC250_HOST_Lock2, 0, 0, mappable->handle),
         "through exactly one Lock2 of the imported allocation (calls: %u)", h.n_ev - mark);
   mark = h.n_ev;
   check(ws->base.buffer_map(&ws->base, bo, false, NULL) == ptr && h.n_ev == mark,
         "a second map returns the same pointer, no host call");

   /* Destroy unlocks it and gives nothing else back: the host owns it. */
   mark = h.n_ev;
   ws->base.buffer_destroy(&ws->base, bo);
   check(h.n_ev == mark + 1 && event_is((int)mark, BC250_HOST_Unlock2, 0, 0, mappable->handle),
         "destroying it makes exactly one Unlock2 of the allocation (calls: %u)", h.n_ev - mark);
   check(!count_op(mark, BC250_HOST_Evict) && !count_op(mark, BC250_HOST_FreeGpuVirtualAddress) &&
            !count_op(mark, BC250_HOST_DestroyAllocation2) && mappable->live,
         "no evict, VA free or allocation destroy; the allocation stays the host's");

   /* An unknown flag bit is refused before anything is made. */
   bo = NULL;
   mark = h.n_ev;
   check(ws->base.buffer_from_hosted(&ws->base, identity, plain->handle, 0x80000000u, va, size, &bo) ==
               VK_ERROR_INVALID_EXTERNAL_HANDLE &&
            !bo && h.n_ev == mark,
         "an unknown flag bit is refused, no BO, no host call");
   check(ws->allocated_vram_vis == vram_vis, "the imports leave no byte charge behind");

   /* BC250_HOST_IMPORT_PRIMARY marks a scan-out primary BO that SubmitCommand lists in WrittenPrimaries. */
   struct obj *primary = host_alloc();
   bo = NULL;
   mark = h.n_ev;
   check(ws->base.buffer_from_hosted(&ws->base, identity, primary->handle, BC250_HOST_IMPORT_PRIMARY, va, size,
                                     &bo) == VK_SUCCESS && bo && h.n_ev == mark,
         "an import with BC250_HOST_IMPORT_PRIMARY succeeds, no host call");
   check(ws->base.buffer_map(&ws->base, bo, false, NULL) == NULL && h.n_ev == mark,
         "BC250_HOST_IMPORT_PRIMARY alone does not allow CPU mapping");
   {
      struct radeon_winsys_ctx *ctx = new_ctx(ws);
      void *const cookie = (void *)(uintptr_t)0xC0;
      check(bind(ws, ctx, cookie) == VK_SUCCESS, "bind for WrittenPrimaries test");
      struct fake_cs f;
      struct ac_cmdbuf *cs = fake_cs(&f, NULL, 0x100000, 8);
      f.buffers = _mesa_pointer_set_create(NULL);
      _mesa_set_add(f.buffers, radv_wddm2_bo(bo));
      check(submit(ws, ctx, 1, &cs, 0, NULL, 0, NULL) == VK_SUCCESS, "submit referencing primary BO succeeds");
      check(h.submit_num_primaries == 0,
            "cs->buffers reference alone does not add primary to WrittenPrimaries (count=%u)",
            h.submit_num_primaries);
      ws->base.cs_mark_written_primary(cs, bo);
      check(submit(ws, ctx, 1, &cs, 0, NULL, 0, NULL) == VK_SUCCESS, "submit writing primary BO succeeds");
      check(h.submit_num_primaries == 1 && h.submit_primaries[0] == primary->handle,
            "SubmitCommand reports marked primary handle in WrittenPrimaries (count=%u, handle=%u vs %u)",
            h.submit_num_primaries, h.submit_primaries[0], primary->handle);
      _mesa_set_destroy(f.buffers, NULL);
      check(ws->base.ctx_wait_idle(ctx, AMD_IP_GFX, 0), "WrittenPrimaries queue goes idle");
      check(unbind(ws, ctx, cookie) == VK_SUCCESS, "unbind for WrittenPrimaries test");
      ws->base.ctx_destroy(ctx);
   }
   ws->base.buffer_destroy(&ws->base, bo);
   check(p_atomic_read(&ws->host_primary_count) == 0, "destroying primary BO decrements host_primary_count to 0");
   contract();
}

/* Deferred destruction (radv_wddm2_bo.c), R v2. A BO whose GPU VA range this driver owns keeps that
 * range until the progress values every queue had published at its destroy are reached: a virtual BO's
 * reservations, and a REPLAYABLE BO's address, which capture/replay needs back at the destroy and which
 * no allocation destroy frees early enough for that. Those are the BOs the queue holds now, so the tests
 * of the hold use one (radv_wddm2_bo_owns_va). An ordinary BO is released at its destroy, through the OS
 * (plain_bo below). The fake GPU completes nothing on its own, so the tests retire a value by writing
 * the fence's CPU mapping, or by a CPU wait. */
static struct radeon_winsys_bo *
held_bo(struct radv_wddm2_winsys *ws)
{
   struct radeon_winsys_bo *bo = NULL;
   ws->base.buffer_create(&ws->base, 4096, 4096, RADEON_DOMAIN_GTT,
                          RADEON_FLAG_CPU_ACCESS | RADEON_FLAG_NO_INTERPROCESS_SHARING | RADEON_FLAG_REPLAYABLE, 0, 0,
                          NULL, &bo);
   if (!bo) {
      fprintf(stderr, "buffer_create failed\n");
      exit(2);
   }
   return bo;
}

/* An ordinary internal BO: the R1 class, which owns no range of its own. */
static struct radeon_winsys_bo *
plain_bo(struct radv_wddm2_winsys *ws)
{
   struct radeon_winsys_bo *bo = NULL;
   ws->base.buffer_create(&ws->base, 4096, 4096, RADEON_DOMAIN_GTT,
                          RADEON_FLAG_CPU_ACCESS | RADEON_FLAG_NO_INTERPROCESS_SHARING, 0, 0, NULL, &bo);
   if (!bo) {
      fprintf(stderr, "buffer_create failed\n");
      exit(2);
   }
   return bo;
}

static bool
alloc_live(uint32_t handle)
{
   struct obj *o = find(h.allocs, h.n_allocs, handle);
   return o && o->live;
}

static int
find_destroy(unsigned from, uint32_t handle)
{
   for (unsigned i = from; i < h.n_ev; i++) {
      if (h.ev[i].op == BC250_HOST_DestroyAllocation2 && h.ev[i].value == handle)
         return (int)i;
   }
   return -1;
}

static void
retire(uint32_t progress, uint64_t value)
{
   find(h.syncs, h.n_syncs, progress)->value = value;
}

static void
test_deferred_destroy(void)
{
   void *const cookie_a = (void *)(uintptr_t)0xA0, *const cookie_b = (void *)(uintptr_t)0xB0;
   struct radv_wddm2_winsys *ws = make_ws();
   check(ws->deferred.enabled, "deferred destruction is on by default");
   struct radeon_winsys_ctx *a = new_ctx(ws), *b = new_ctx(ws);
   bind(ws, a, cookie_a);
   struct radv_wddm2_queue *qa = gfx(a);
   const uint32_t a_progress = qa->bc250_progress.handle;
   check(qa->bc250_tracker != NULL, "a bound queue's progress is tracked");

   /* Nothing submitted: a destroy is immediate. */
   struct radeon_winsys_bo *early = held_bo(ws);
   const uint32_t early_h = early->handle;
   unsigned mark = h.n_ev;
   ws->base.buffer_destroy(&ws->base, early);
   check(!alloc_live(early_h) && find_destroy(mark, early_h) >= 0 && !ws->deferred.count &&
            ws->deferred.immediate == 1,
         "with nothing in flight a destroy is immediate");

   /* R1 (BD-201): an ordinary BO owns no range of its own, so its destroy is immediate even with work in
    * flight. What goes to the OS is DestroyAllocation2 with flags 0, and nothing else: VidMm defers that
    * destruction until the commands queued before it finish, and frees the API-allocated range with it.
    * An Evict or a FreeGpuVirtualAddress here would be the BD-201 breach. The destroy also makes no
    * allocation of its own: radv_wddm2_deferred_entry_fail is still armed afterwards. */
   check(submit_one(ws, a) == VK_SUCCESS, "A submits; its progress 1 is in flight");
   struct radeon_winsys_bo *p = plain_bo(ws);
   const uint32_t p_h = p->handle;
   mark = h.n_ev;
   radv_wddm2_deferred_entry_fail = 1;
   ws->base.buffer_destroy(&ws->base, p);
   check(radv_wddm2_deferred_entry_fail == 1, "an ordinary BO's destroy allocates no entry");
   radv_wddm2_deferred_entry_fail = 0;
   check(!alloc_live(p_h) && find_destroy(mark, p_h) >= 0 && !ws->deferred.count,
         "and releases it at once although A's 1 is in flight");
   check(!count_op(mark, BC250_HOST_Evict) && !count_op(mark, BC250_HOST_FreeGpuVirtualAddress) &&
            !count_op(mark, BC250_HOST_WaitForSynchronizationObjectFromCpu) &&
            event_is(find_destroy(mark, p_h), BC250_HOST_DestroyAllocation2, 0, 0, p_h),
         "through DestroyAllocation2 alone: no Evict, no VA free, no wait");

   /* A BO with a range of its own, and A's progress 1 in flight: the destroy holds it. */
   struct radeon_winsys_bo *x = held_bo(ws);
   const uint32_t x_h = x->handle;
   mark = h.n_ev;
   ws->base.buffer_destroy(&ws->base, x);
   check(h.n_ev == mark, "destroying a BO with a submission in flight makes no host call");
   check(alloc_live(x_h) && ws->deferred.count == 1 && ws->deferred.bytes == 4096,
         "its allocation stays live, held (%u BOs, %llu bytes)", ws->deferred.count,
         (unsigned long long)ws->deferred.bytes);

   mark = h.n_ev;
   check(submit_one(ws, a) == VK_SUCCESS && alloc_live(x_h) && find_destroy(mark, x_h) < 0 &&
            !count_op(mark, BC250_HOST_Evict) && !count_op(mark, BC250_HOST_FreeGpuVirtualAddress),
         "a later submission leaves it held while progress 1 has not retired");

   retire(a_progress, 1);
   mark = h.n_ev;
   check(submit_one(ws, a) == VK_SUCCESS, "A submits once progress 1 retired");
   const int free_va = find_op(mark, BC250_HOST_FreeGpuVirtualAddress, 0);
   const int destroy = find_destroy(mark, x_h);
   const int sub = find_op(mark, BC250_HOST_SubmitCommand, 0);
   check(!alloc_live(x_h) && destroy >= 0 && !ws->deferred.count, "then it is destroyed, at that submission");
   check(free_va >= 0 && free_va < destroy && destroy < sub && !count_op(mark, BC250_HOST_Evict),
         "its own VA free, then the allocation destroy, both before the IB goes out, and no Evict ever (%d %d %d)",
         free_va, destroy, sub);

   /* Two queues busy: a BO waits for both. */
   bind(ws, b, cookie_b);
   struct radv_wddm2_queue *qb = gfx(b);
   const uint32_t b_progress = qb->bc250_progress.handle, b_context = qb->context_h;
   check(submit_one(ws, b) == VK_SUCCESS, "B submits; its progress 1 is in flight, A's 2 and 3 too");
   struct radeon_winsys_bo *y = held_bo(ws);
   const uint32_t y_h = y->handle;
   ws->base.buffer_destroy(&ws->base, y);
   check(alloc_live(y_h) && ws->deferred.count == 1, "a BO destroyed with both queues busy is held");
   retire(a_progress, 3);
   check(ws->base.ctx_wait_idle(a, AMD_IP_GFX, 0) && alloc_live(y_h) && ws->deferred.count == 1,
         "A idle is not enough: it also waits for B");
   mark = h.n_ev;
   check(ws->base.ctx_wait_idle(b, AMD_IP_GFX, 0), "B waits idle (the CPU wait completes its progress 1)");
   check(!alloc_live(y_h) && find_destroy(mark, y_h) >= 0 && !ws->deferred.count,
         "then it is destroyed, at B's idle point");

   /* A host import is the host's: never held. */
   check(submit_one(ws, a) == VK_SUCCESS, "A submits; its progress 4 is in flight");
   struct obj *imported = host_alloc();
   struct radeon_winsys_bo *import = NULL;
   ws->base.buffer_from_hosted(&ws->base, ws->host.identity, imported->handle, 0, 0x800000000ull, 65536, &import);
   const uint64_t total = ws->deferred.total;
   mark = h.n_ev;
   ws->base.buffer_destroy(&ws->base, import);
   check(import && h.n_ev == mark && imported->live && ws->deferred.total == total && !ws->deferred.count,
         "a host import is destroyed at once, no host call, never held");

   /* R4 (DESIGN.md 6.4): UINT64_MAX in a progress value proves nothing. It is not documented as a loss
    * marker (native-gpu-fence-objects.md:46 is MonitoredValue, another field), so reading it is no proof
    * that the work completed and no proof that it never will. The range stays held; it is released only
    * when the captured value is really reached. */
   struct radeon_winsys_bo *z = held_bo(ws);
   const uint32_t z_h = z->handle;
   ws->base.buffer_destroy(&ws->base, z);
   check(alloc_live(z_h) && ws->deferred.count == 1, "held behind A's progress 4");
   retire(a_progress, UINT64_MAX);
   mark = h.n_ev;
   radv_wddm2_deferred_drain(ws);
   check(alloc_live(z_h) && ws->deferred.count == 1 && !count_op(mark, BC250_HOST_FreeGpuVirtualAddress),
         "a progress fence reading UINT64_MAX releases nothing: it is not proof");
   retire(a_progress, 4);
   mark = h.n_ev;
   radv_wddm2_deferred_drain(ws);
   check(!alloc_live(z_h) && !ws->deferred.count && find_destroy(mark, z_h) >= 0,
         "the value itself releases it");

   /* A queue destroyed with its work in flight leaves its fence to the device; held BOs keep waiting on it. */
   check(submit_one(ws, b) == VK_SUCCESS, "B submits; its progress 2 is in flight");
   struct radeon_winsys_bo *u = held_bo(ws);
   const uint32_t u_h = u->handle;
   ws->base.buffer_destroy(&ws->base, u);
   check(alloc_live(u_h) && ws->deferred.count == 1, "held behind B's progress 2 (A is idle)");
   h.status = -1;
   check(unbind(ws, b, cookie_b) == VK_ERROR_DEVICE_LOST, "B's unbind on a lost device keeps everything");
   mark = h.n_ev;
   ws->base.ctx_destroy(b);
   h.status = 0;
   check(h.n_ev == mark && find(h.syncs, h.n_syncs, b_progress)->live,
         "destroying B makes no host call; its progress fence stays with the device");
   radv_wddm2_deferred_drain(ws);
   check(alloc_live(u_h) && ws->deferred.count == 1, "the BO still waits on B's fence after B is gone");
   retire(b_progress, 2);
   mark = h.n_ev;
   radv_wddm2_deferred_drain(ws);
   check(!alloc_live(u_h) && find_destroy(mark, u_h) >= 0 && !ws->deferred.count && !names_sync(mark, b_progress),
         "once it retires the BO goes, and nothing names B's fence");

   /* Teardown: a CPU wait for the held BO's work, then its release. */
   check(submit_one(ws, a) == VK_SUCCESS, "A submits; its progress 5 is in flight");
   struct radeon_winsys_bo *t = held_bo(ws);
   const uint32_t t_h = t->handle;
   ws->base.buffer_destroy(&ws->base, t);
   mark = h.n_ev;
   radv_wddm2_deferred_finish(ws);
   const int tw = find_op(mark, BC250_HOST_WaitForSynchronizationObjectFromCpu, 0);
   check(event_is(tw, BC250_HOST_WaitForSynchronizationObjectFromCpu, 0, a_progress, 5) &&
            tw < find_destroy(mark, t_h) && !alloc_live(t_h) && !ws->deferred.count && !ws->deferred.leaked_ranges,
         "teardown CPU-waits for A's progress 5, then destroys the BO (%llu ranges leaked)",
         (unsigned long long)ws->deferred.leaked_ranges);
   check(ws->deferred.total == 5 && ws->deferred.peak_count == 1 && ws->deferred.peak_bytes == 4096,
         "counters: %llu held, peak %u BOs, %llu bytes", (unsigned long long)ws->deferred.total,
         ws->deferred.peak_count, (unsigned long long)ws->deferred.peak_bytes);

   retire(a_progress, 5);
   check(unbind(ws, a, cookie_a) == VK_SUCCESS, "A unbinds");
   ws->base.ctx_destroy(a);
   check(live(h.contexts, h.n_contexts, false) == 1 && find(h.contexts, h.n_contexts, b_context)->live &&
            !live(h.allocs, h.n_allocs, false) && !ws->deferred.count,
         "nothing left but what B's abandoned unbind kept (%u contexts, %u allocations live)",
         live(h.contexts, h.n_contexts, false), live(h.allocs, h.n_allocs, false));
   contract();

#if defined(AMDGPU_WDDM_LAB_FLAVOUR)
   /* BC250_DEFERRED_DESTROY=0: destroyed at once, as before. */
   _putenv_s("BC250_DEFERRED_DESTROY", "0");
   ws = make_ws();
   _putenv_s("BC250_DEFERRED_DESTROY", "");
   check(!ws->deferred.enabled, "BC250_DEFERRED_DESTROY=0 turns it off");
   struct radeon_winsys_ctx *c = new_ctx(ws);
   bind(ws, c, cookie_a);
   check(gfx(c)->bc250_tracker != NULL, "the witness still tracks the queue");
   check(submit_one(ws, c) == VK_SUCCESS, "C submits; its progress 1 is in flight");
   struct radeon_winsys_bo *v = held_bo(ws);
   const uint32_t v_h = v->handle;
   mark = h.n_ev;
   ws->base.buffer_destroy(&ws->base, v);
   check(!alloc_live(v_h) && find_destroy(mark, v_h) >= 0 && !ws->deferred.total,
         "off, a destroy with work in flight is immediate");
   unbind(ws, c, cookie_a);
   ws->base.ctx_destroy(c);
   contract();
#endif
}

/* A bc250 submission of several IBs (radv_wddm2_bc250_submit): the KMD runs one IB1, which by
 * default calls each command stream as an IB2 from the gather BO, in submission order; a stream
 * that calls an IB2 itself (or lies outside IB_BASE) is copied there instead, an empty one is
 * skipped, and the IB1 ends on the GFX padding. BC250_IB_NOCOPY=0 copies every stream. */

#define IB2_HEADER 0xC0023F00u /* PKT3(PKT3_INDIRECT_BUFFER, 2, 0) */
#define NOP_4DW    0xC0021000u /* PKT3(PKT3_NOP, 2, 0): a header and three dwords */
#define NOP_1DW    0xFFFF1000u /* PKT3_NOP_PAD */

static struct radeon_info *
test_query_info(struct radeon_winsys *rws)
{
   return &radv_wddm2_winsys(rws)->gpu_info;
}

static void
clear_ib_env(void)
{
   _putenv_s("BC250_IB_NOCOPY", "");
   _putenv_s("BC250_IB_DWORDS", "");
}

/* make_ws with the GFX IB rules of the lab's caps (ac_fill_hw_ip_info): IBs padded to 8 dwords,
 * IB BOs aligned to 256 bytes. The environment is read here, as at winsys creation. */
static struct radv_wddm2_winsys *
make_ib_ws(void)
{
   struct radv_wddm2_winsys *ws = make_ws();
   ws->base.query_info = test_query_info;
   ws->gpu_info.ip[AMD_IP_GFX].ib_pad_dw_mask = 7;
   ws->gpu_info.ip[AMD_IP_GFX].ib_alignment = 256;
   return ws;
}

/* The IB1 of the last submission, in the queue's gather BO it was packed into. */
static const uint32_t *
last_ib1(const struct radv_wddm2_queue *q)
{
   for (unsigned i = 0; i < BC250_GATHER_SLOTS_MAX; i++) {
      if (q->bc250_gather[i].bo && q->bc250_gather[i].bo->va == h.submit_va)
         return (const uint32_t *)q->bc250_gather[i].map;
   }
   return NULL;
}

static bool
is_ib2_call(const uint32_t *dw, uint64_t va, uint32_t cdw)
{
   return dw && dw[0] == IB2_HEADER && dw[1] == (uint32_t)va && dw[2] == (uint32_t)(va >> 32) && dw[3] == cdw;
}

/* The IB address of the last blob. Read by offset: MSVC's stdarg.h defines va_start as an
 * object-like macro, which renames the member where it is spelled after that include. */
static uint64_t
blob_ib_va(void)
{
   uint64_t va;
   _Static_assert(offsetof(struct bc250_ib_blob, ib_bytes) == 8, "va_start is the first 8 bytes");
   memcpy(&va, &h.submit_blob.ib[0], sizeof(va));
   return va;
}

/* The last submission ran one IB1 of dwords dwords from a gather BO, and its blob says so. */
static bool
one_ib1(const struct radv_wddm2_queue *q, unsigned dwords)
{
   return last_ib1(q) && h.submit_bytes == dwords * 4 && h.submit_blob.magic == BC250_SUBMIT_MAGIC &&
          h.submit_blob.num_ibs == 1 && blob_ib_va() == h.submit_va && h.submit_blob.ib[0].ib_bytes == dwords * 4;
}

/* BD-564: the split counters of the winsys are these. */
static bool
split_counts(const struct radv_wddm2_winsys *ws, uint64_t splits, uint64_t parts, uint64_t refused)
{
   return ws->submit_stats.splits == splits && ws->submit_stats.split_parts == parts &&
          ws->submit_stats.split_refused == refused;
}

/* Command BOs with known contents: dword j of BO i is 0xA0000000 | i << 16 | j. */
static bool
pattern_bos(struct radv_wddm2_winsys *ws, unsigned count, struct radeon_winsys_bo **bo, uint32_t **map)
{
   for (unsigned i = 0; i < count; i++) {
      bo[i] = NULL;
      map[i] = NULL;
      ws->base.buffer_create(&ws->base, 4096, 4096, RADEON_DOMAIN_GTT,
                             RADEON_FLAG_CPU_ACCESS | RADEON_FLAG_NO_INTERPROCESS_SHARING, 0, 0, NULL, &bo[i]);
      if (!bo[i] || !(map[i] = ws->base.buffer_map(&ws->base, bo[i], false, NULL)))
         return false;
      for (unsigned j = 0; j < 1024; j++)
         map[i][j] = 0xA0000000u | (i << 16) | j;
   }
   return true;
}

static void
test_ib2_calls(void)
{
   void *const cookie = (void *)(uintptr_t)0xD0;
   clear_ib_env();
   struct radv_wddm2_winsys *ws = make_ib_ws();
   check(!ws->bc250_gather_copy && !ws->bc250_ib_dwords_cap, "without BC250_IB_NOCOPY the IB2 calls are on");
   struct radeon_winsys_ctx *c = new_ctx(ws);
   check(bind(ws, c, cookie) == VK_SUCCESS, "the queue binds");
   struct radv_wddm2_queue *q = gfx(c);

   struct radeon_winsys_bo *bo[3];
   uint32_t *map[3];
   if (!pattern_bos(ws, 3, bo, map)) {
      check(false, "three mapped command BOs");
      return;
   }
   /* b starts 256 bytes into its BO, as a later IB of a command buffer may. */
   const uint64_t va_a = bo[0]->va, va_b = bo[1]->va + 256, va_n = bo[2]->va;
   struct fake_cs fa, fb, fn, fe;
   struct ac_cmdbuf *cs[4];

   /* Two plain streams: two IB2 calls, nothing copied. */
   cs[0] = fake_cs(&fa, bo[0], va_a, 16);
   cs[1] = fake_cs(&fb, bo[1], va_b, 24);
   check(submit(ws, c, 2, cs, 0, NULL, 0, NULL) == VK_SUCCESS, "two plain streams submit");
   const uint32_t *ib1 = last_ib1(q);
   check(one_ib1(q, 8), "one IB1 of 8 dwords from a gather BO, its blob names it (%u bytes)", h.submit_bytes);
   check(is_ib2_call(ib1, va_a, 16) && is_ib2_call(ib1 + 4, va_b, 24),
         "an IB2 call of each stream in submission order, at its own address and size");
   check(ws->bc250_inline_submits == 0, "no stream copied");

   /* A stream that calls an IB2 itself runs at IB1 level: copied between the two calls. */
   cs[0] = fake_cs(&fa, bo[0], va_a, 16);
   cs[1] = fake_cs(&fn, bo[2], va_n, 8);
   fn.cs.calls_ib2 = true;
   cs[2] = fake_cs(&fb, bo[1], va_b, 24);
   check(submit(ws, c, 3, cs, 0, NULL, 0, NULL) == VK_SUCCESS, "a stream calling an IB2 between two plain ones");
   ib1 = last_ib1(q);
   check(one_ib1(q, 16) && is_ib2_call(ib1, va_a, 16) && !memcmp(ib1 + 4, map[2], 8 * 4) &&
            is_ib2_call(ib1 + 12, va_b, 24),
         "the IB1 calls the first, holds the 8 dwords of the second and calls the third");
   check(ws->bc250_inline_submits == 1, "the copy is counted (and reported on stderr)");

   /* Three calls are 12 dwords: a 4-dword NOP pads the IB1 to 16. */
   cs[0] = fake_cs(&fa, bo[0], va_a, 16);
   cs[1] = fake_cs(&fb, bo[1], va_b, 24);
   cs[2] = fake_cs(&fn, bo[2], va_n, 8);
   check(submit(ws, c, 3, cs, 0, NULL, 0, NULL) == VK_SUCCESS, "three plain streams submit");
   ib1 = last_ib1(q);
   check(one_ib1(q, 16) && is_ib2_call(ib1 + 8, va_n, 8) && ib1[12] == NOP_4DW && !ib1[13] && !ib1[14] && !ib1[15],
         "three calls, then PKT3 NOP 0x%08x and three zero dwords to the 8-dword padding", ib1 ? ib1[12] : 0);

   /* A 3-dword copy and a call are 7 dwords: a 1-dword NOP pads them. */
   cs[0] = fake_cs(&fn, bo[2], va_n, 3);
   fn.cs.calls_ib2 = true;
   cs[1] = fake_cs(&fa, bo[0], va_a, 16);
   check(submit(ws, c, 2, cs, 0, NULL, 0, NULL) == VK_SUCCESS, "a 3-dword copy and a call submit");
   ib1 = last_ib1(q);
   check(one_ib1(q, 8) && !memcmp(ib1, map[2], 3 * 4) && is_ib2_call(ib1 + 3, va_a, 16) && ib1[7] == NOP_1DW,
         "the copy, the call and PKT3_NOP_PAD");

   /* An empty stream is skipped; a stream at an address that is not dword aligned is copied. */
   cs[0] = fake_cs(&fa, bo[0], va_a, 16);
   cs[1] = fake_cs(&fe, bo[2], va_n, 0);
   cs[2] = fake_cs(&fb, bo[1], va_b, 24);
   check(submit(ws, c, 3, cs, 0, NULL, 0, NULL) == VK_SUCCESS, "a stream, an empty one, a stream");
   ib1 = last_ib1(q);
   check(one_ib1(q, 8) && is_ib2_call(ib1, va_a, 16) && is_ib2_call(ib1 + 4, va_b, 24), "the empty one is not called");
   cs[0] = fake_cs(&fn, bo[2], va_n + 2, 4);
   cs[1] = fake_cs(&fa, bo[0], va_a, 16);
   check(submit(ws, c, 2, cs, 0, NULL, 0, NULL) == VK_SUCCESS, "a stream at an unaligned address and a stream");
   ib1 = last_ib1(q);
   check(one_ib1(q, 8) && !memcmp(ib1, (const uint8_t *)map[2] + 2, 4 * 4) && is_ib2_call(ib1 + 4, va_a, 16),
         "the unaligned one is copied, the other called");
   check(ws->bc250_inline_submits == 3, "three submissions with a copy so far (%" PRIu64 ")", ws->bc250_inline_submits);

   /* One stream alone is the IB1 itself, as before: no gather BO, nothing written. */
   cs[0] = fake_cs(&fa, bo[0], va_a, 16);
   check(submit(ws, c, 1, cs, 0, NULL, 0, NULL) == VK_SUCCESS && h.submit_va == va_a && h.submit_bytes == 64 &&
            blob_ib_va() == va_a,
         "a single stream is launched where it is");

   /* Real streams: the winsys marks the one that calls an IB2, and a reset clears the mark. */
   struct ac_cmdbuf *plain = ws->base.cs_create(&ws->base, AMD_IP_GFX, false);
   struct ac_cmdbuf *caller = ws->base.cs_create(&ws->base, AMD_IP_GFX, false);
   struct ac_cmdbuf *child = ws->base.cs_create(&ws->base, AMD_IP_GFX, true);
   struct ac_cmdbuf *parent_ib2 = ws->base.cs_create(&ws->base, AMD_IP_GFX, false);
   struct ac_cmdbuf *parent_copy = ws->base.cs_create(&ws->base, AMD_IP_GFX, false);
   if (!plain || !caller || !child || !parent_ib2 || !parent_copy) {
      check(false, "five real GFX streams");
      return;
   }
   /* What radv_cs_check_space does before RADV writes packets. */
   plain->reserved_dw = child->reserved_dw = caller->reserved_dw = 16;
   for (unsigned i = 0; i < 3; i++) {
      plain->buf[plain->cdw++] = NOP_1DW;
      child->buf[child->cdw++] = NOP_1DW;
   }
   ws->base.cs_execute_ib(caller, NULL, va_a, 16, false);
   check(radv_winsys_cs(caller)->calls_ib2 && !radv_winsys_cs(plain)->calls_ib2,
         "cs_execute_ib marks its stream, a plain one stays unmarked");
   ws->base.cs_finalize(plain);
   ws->base.cs_finalize(caller);
   ws->base.cs_finalize(child);
   ws->base.cs_execute_secondary(parent_ib2, child, true);
   ws->base.cs_execute_secondary(parent_copy, child, false);
   check(radv_winsys_cs(parent_ib2)->calls_ib2 && !radv_winsys_cs(parent_copy)->calls_ib2 &&
            parent_copy->cdw == 8,
         "a secondary run as an IB2 marks its primary; copied (8 dwords), an unmarked secondary does not");
   ws->base.cs_reset(parent_copy);
   ws->base.cs_execute_secondary(parent_copy, caller, false);
   check(radv_winsys_cs(parent_copy)->calls_ib2 && parent_copy->cdw == 8 && parent_copy->buf[0] == IB2_HEADER,
         "a copied secondary passes its IB2 call on to its primary");

   const struct radv_winsys_ib pib = radv_winsys_cs(plain)->ib_buffers[0];
   cs[0] = plain;
   cs[1] = caller;
   check(radv_winsys_cs(plain)->num_ib_buffers == 1 && radv_winsys_cs(caller)->num_ib_buffers == 1 &&
            pib.cdw == 8 && radv_winsys_cs(caller)->ib_buffers[0].cdw == 8,
         "both finalized to one IB of 8 dwords");
   check(submit(ws, c, 2, cs, 0, NULL, 0, NULL) == VK_SUCCESS, "the two real streams submit");
   ib1 = last_ib1(q);
   check(one_ib1(q, 16) && is_ib2_call(ib1, pib.va, 8) && is_ib2_call(ib1 + 4, va_a, 16) && ib1[12] == NOP_4DW,
         "the plain one is called; the caller is copied, its IB2 call of a now at IB1 level");
   ws->base.cs_reset(caller);
   check(!radv_winsys_cs(caller)->calls_ib2, "a reset clears the mark");
   check(split_counts(ws, 0, 0, 0), "BD-564: below the IB_SIZE field no submission splits (0, 0, 0)");

   ws->base.cs_destroy(plain);
   ws->base.cs_destroy(caller);
   ws->base.cs_destroy(child);
   ws->base.cs_destroy(parent_ib2);
   ws->base.cs_destroy(parent_copy);
   check(unbind(ws, c, cookie) == VK_SUCCESS, "the queue unbinds");
   ws->base.ctx_destroy(c);
   for (unsigned i = 0; i < 3; i++)
      ws->base.buffer_destroy(&ws->base, bo[i]);
   radv_wddm2_deferred_finish(ws);
   check(!live(h.contexts, h.n_contexts, false) && !live(h.syncs, h.n_syncs, false) &&
            !live(h.allocs, h.n_allocs, false),
         "nothing left");
   contract();
}

static void
test_ib2_fallback(void)
{
   LAB_FLAVOUR_ONLY();
   void *const cookie = (void *)(uintptr_t)0xE0;
   struct radv_wddm2_winsys *ws;

   clear_ib_env();
   _putenv_s("BC250_IB_DWORDS", "4096");
   ws = make_ib_ws();
   check(ws->bc250_gather_copy && ws->bc250_ib_dwords_cap == 4096, "BC250_IB_DWORDS selects the gather copy");
   clear_ib_env();
   _putenv_s("BC250_IB_NOCOPY", "1");
   ws = make_ib_ws();
   check(!ws->bc250_gather_copy, "BC250_IB_NOCOPY=1 keeps the IB2 calls");

   clear_ib_env();
   _putenv_s("BC250_IB_NOCOPY", "0");
   ws = make_ib_ws();
   check(ws->bc250_gather_copy, "BC250_IB_NOCOPY=0 selects the gather copy");
   struct radeon_winsys_ctx *c = new_ctx(ws);
   check(bind(ws, c, cookie) == VK_SUCCESS, "the queue binds");
   struct radv_wddm2_queue *q = gfx(c);
   struct radeon_winsys_bo *bo[2];
   uint32_t *map[2];
   if (!pattern_bos(ws, 2, bo, map)) {
      check(false, "two mapped command BOs");
      clear_ib_env();
      return;
   }
   const uint64_t va_a = bo[0]->va, va_b = bo[1]->va + 256;
   struct fake_cs fa, fb;
   struct ac_cmdbuf *cs[2] = {fake_cs(&fa, bo[0], va_a, 16), fake_cs(&fb, bo[1], va_b, 24)};
   check(submit(ws, c, 2, cs, 0, NULL, 0, NULL) == VK_SUCCESS, "two plain streams submit");
   const uint32_t *ib1 = last_ib1(q);
   check(one_ib1(q, 40) && !memcmp(ib1, map[0], 16 * 4) && !memcmp(ib1 + 16, (const uint8_t *)map[1] + 256, 24 * 4),
         "the IB1 is the copy of both streams, 40 dwords, as before (%u bytes)", h.submit_bytes);
   check(ws->bc250_inline_submits == 0, "the full copy is not counted as an IB2 fallback");

   check(unbind(ws, c, cookie) == VK_SUCCESS, "the queue unbinds");
   ws->base.ctx_destroy(c);
   for (unsigned i = 0; i < 2; i++)
      ws->base.buffer_destroy(&ws->base, bo[i]);
   clear_ib_env();
   contract();
}

/* BD-599: every submit path refuses an IB that is not inside its BO, before the kernel sees it. The
 * direct path of one stream hands the IB to the KMD as the IB1; the gather path calls it as an IB2 or
 * copies it. Both ask bc250_ib_in_bo. An IB that starts below its BO is refused, not clamped to offset
 * zero: the gather copy read the start of the BO for such an IB before (BD-207 review R1).
 *
 * Each case makes its own streams on the same queue. A refusal loses the submission
 * (VK_ERROR_DEVICE_LOST) and the queue goes on, as for any refused submission (R6, the repair signal). */
static void
test_ib_in_bo(void)
{
   void *const cookie = (void *)(uintptr_t)0xF0;
   clear_ib_env();
   struct radv_wddm2_winsys *ws = make_ib_ws();
   struct radeon_winsys_ctx *c = new_ctx(ws);
   check(bind(ws, c, cookie) == VK_SUCCESS, "the queue binds");
   struct radv_wddm2_queue *q = gfx(c);

   struct radeon_winsys_bo *bo[2];
   uint32_t *map[2];
   if (!pattern_bos(ws, 2, bo, map)) {
      check(false, "two mapped command BOs");
      return;
   }
   const uint64_t base = bo[0]->va, size = bo[0]->size;
   const uint64_t last8 = base + size - 32;
   struct fake_cs fa, fb;
   struct ac_cmdbuf *cs[2];

   /* The address of each case counts from the start or from the end of the BO. */
   static const struct {
      bool from_end;
      int64_t offset;
      unsigned cdw;
      const char *what;
   } outside[] = {
      {false, -4, 8, "starts 4 bytes below its BO"},
      {true, 0, 8, "starts at the end of its BO"},
      {true, -4, 2, "has its last dword past the end of its BO"},
   };
   for (unsigned i = 0; i < ARRAY_SIZE(outside); i++) {
      const uint64_t va = (outside[i].from_end ? base + size : base) + outside[i].offset;
      const unsigned mark = h.n_ev;
      cs[0] = fake_cs(&fa, bo[0], va, outside[i].cdw);
      check(submit(ws, c, 1, cs, 0, NULL, 0, NULL) == VK_ERROR_DEVICE_LOST &&
               count_op(mark, BC250_HOST_SubmitCommand) == 0,
            "a direct IB that %s is refused before the kernel", outside[i].what);
   }

   /* The gather path, where the copy clamped an IB below its BO to the start of the BO. */
   const unsigned mark = h.n_ev;
   cs[0] = fake_cs(&fa, bo[0], base - 4, 8);
   cs[1] = fake_cs(&fb, bo[1], bo[1]->va, 8);
   check(submit(ws, c, 2, cs, 0, NULL, 0, NULL) == VK_ERROR_DEVICE_LOST &&
            count_op(mark, BC250_HOST_SubmitCommand) == 0,
         "a gathered IB that starts 4 bytes below its BO is refused, not read from the start of the BO");

   /* The positive control: the last eight dwords of the BO go through on both paths. */
   cs[0] = fake_cs(&fa, bo[0], last8, 8);
   check(submit(ws, c, 1, cs, 0, NULL, 0, NULL) == VK_SUCCESS && h.submit_va == last8 && h.submit_bytes == 32,
         "a direct IB of the last 8 dwords of its BO is accepted where it is");
   cs[0] = fake_cs(&fa, bo[0], last8, 8);
   cs[1] = fake_cs(&fb, bo[1], bo[1]->va, 8);
   check(submit(ws, c, 2, cs, 0, NULL, 0, NULL) == VK_SUCCESS && one_ib1(q, 8) &&
            is_ib2_call(last_ib1(q), last8, 8),
         "the same IB is called from the gather slot");

   check(unbind(ws, c, cookie) == VK_SUCCESS, "the queue unbinds");
   ws->base.ctx_destroy(c);
   for (unsigned i = 0; i < 2; i++)
      ws->base.buffer_destroy(&ws->base, bo[i]);
   radv_wddm2_deferred_finish(ws);
   contract();
}

/* Retire-deferred destroy beyond test_deferred_destroy: the cap of held bytes, an allocation that fails
 * for want of device memory, teardown, the witness, the configuration file and the costs. The fake
 * GPU completes a value when the CPU waits for it (WaitForSynchronizationObjectFromCpu). The log of the
 * test process is BC250_DEFERRED_LOG (queue_tests_deferred.py sets it). */

#define PLAIN_FLAGS  (RADEON_FLAG_CPU_ACCESS | RADEON_FLAG_NO_INTERPROCESS_SHARING)
/* The R2 class, which deferred destruction holds: see held_bo. */
#define HELD_FLAGS   (PLAIN_FLAGS | RADEON_FLAG_REPLAYABLE)
#define UPLOAD_FLAGS (RADEON_FLAG_CPU_ACCESS | RADEON_FLAG_NO_INTERPROCESS_SHARING | RADEON_FLAG_32BIT | RADEON_FLAG_GTT_WC)
#define CMD_FLAGS                                                                                                   \
   (RADEON_FLAG_CPU_ACCESS | RADEON_FLAG_NO_INTERPROCESS_SHARING | RADEON_FLAG_READ_ONLY | RADEON_FLAG_GL2_BYPASS |  \
    RADEON_FLAG_GTT_WC)

/* The witness's classes, as radv_wddm2_bo.c numbers them. */
enum { C_VIRTUAL, C_COMMAND_STREAM, C_SHADER_RING, C_CPU_UPLOAD, C_DESCRIPTOR_POOL, C_QUERY_POOL, C_APPLICATION, C_OTHER };

static void
clear_deferred_env(void)
{
   _putenv_s("BC250_DEFERRED_DESTROY", "");
   _putenv_s("BC250_DEFERRED_WITNESS", "");
   _putenv_s("BC250_DEFERRED_CAP_MB", "");
   _putenv_s("BC250_DEFERRED_SUMMARY_S", "");
   _putenv_s("BC250_SUBMIT_COALESCE", "");
   _putenv_s("BC250_GATHER_SLOTS", "");
   _putenv_s("BC250_PROGRESS_FENCE", "");
}

static struct radeon_winsys_bo *
sized_bo(struct radv_wddm2_winsys *ws, uint64_t size, enum radeon_bo_flag flags, unsigned priority)
{
   struct radeon_winsys_bo *bo = NULL;
   ws->base.buffer_create(&ws->base, size, 4096, RADEON_DOMAIN_GTT, flags, priority, 0, NULL, &bo);
   if (!bo) {
      fprintf(stderr, "buffer_create failed\n");
      exit(2);
   }
   return bo;
}

static void
fail_calls(uint32_t op, unsigned count)
{
   h.fail_op = op;
   h.fail_seen = 0;
   h.fail_nth = 1;
   h.fail_more = count - 1;
}

static void
no_failures(void)
{
   h.fail_op = 0;
   h.fail_more = 0;
   h.fail_status = 0;
   h.remove_on_destroy = false;
   h.refuse_destroy = 0;
   memset(h.fail_va_left, 0, sizeof(h.fail_va_left));
}

static bool
cpu_wait_is(int index, uint32_t fence, uint64_t value)
{
   return event_is(index, BC250_HOST_WaitForSynchronizationObjectFromCpu, 0, fence, value);
}

static const char *
log_file(void)
{
   static char expanded[512];
   const char *path = getenv("BC250_DEFERRED_LOG");
   if (!path || !*path)
      return "deferred-test.log";
   /* The ICD expands %p in the name to the process id; a test that reads the log back does the same. */
   const char *mark = strstr(path, "%p");
   if (!mark)
      return path;
   if (!expanded[0])
      snprintf(expanded, sizeof(expanded), "%.*s%lu%s", (int)(mark - path), path,
               (unsigned long)GetCurrentProcessId(), mark + 2);
   return expanded;
}

static char log_text[1 << 20];

static long
log_mark(void)
{
   FILE *f = fopen(log_file(), "rb");
   if (!f)
      return 0;
   fseek(f, 0, SEEK_END);
   const long n = ftell(f);
   fclose(f);
   return n;
}

/* The lines of the file at path since mark that hold needle: how many, and the first one in out. */
static unsigned
file_lines(const char *path, long mark, const char *needle, char *out, size_t size)
{
   unsigned n = 0;
   if (out)
      out[0] = 0;
   log_text[0] = 0;
   FILE *f = fopen(path, "rb");
   if (f) {
      fseek(f, mark, SEEK_SET);
      log_text[fread(log_text, 1, sizeof(log_text) - 1, f)] = 0;
      fclose(f);
   }
   for (const char *line = log_text; *line;) {
      const char *end = strchr(line, '\n');
      const size_t len = end ? (size_t)(end - line) : strlen(line);
      /* A line of a text mode stream (stderr) ends in "\r\n"; the copy keeps neither. */
      const size_t keep = len && line[len - 1] == '\r' ? len - 1 : len;
      char copy[4096];
      snprintf(copy, sizeof(copy), "%.*s", (int)MIN2(keep, sizeof(copy) - 1), line);
      if (strstr(copy, needle)) {
         if (!n && out)
            snprintf(out, size, "%s", copy);
         n++;
      }
      line += len + (end ? 1 : 0);
   }
   return n;
}

/* The lines of the deferred destroy log since mark that hold needle. */
static unsigned
log_lines(long mark, const char *needle, char *out, size_t size)
{
   return file_lines(log_file(), mark, needle, out, size);
}

/* The winsys lines of this program (amdgpu_wddm_log) do not go to the deferred destroy log. The program is its own
 * module, so u_amdgpu_wddm_stdio.c writes them with _write on the C runtime's stderr (file descriptor 2), in both
 * flavours. stderr_begin points descriptor 2 at a file beside the deferred destroy log until stderr_end puts it
 * back; stderr_lines then reads what the calls between the two wrote. */
static int stderr_saved = -1;

static const char *
stderr_file(void)
{
   static char path[600];
   if (!path[0])
      snprintf(path, sizeof(path), "%s.stderr", log_file());
   return path;
}

static bool
stderr_begin(void)
{
   fflush(stderr);
   const int fd = _open(stderr_file(), _O_CREAT | _O_TRUNC | _O_WRONLY | _O_BINARY, _S_IREAD | _S_IWRITE);
   if (fd < 0)
      return false;
   stderr_saved = _dup(2);
   const bool ok = stderr_saved >= 0 && _dup2(fd, 2) == 0;
   _close(fd);
   if (!ok && stderr_saved >= 0) {
      _close(stderr_saved);
      stderr_saved = -1;
   }
   return ok;
}

static void
stderr_end(void)
{
   if (stderr_saved < 0)
      return;
   fflush(stderr);
   _dup2(stderr_saved, 2);
   _close(stderr_saved);
   stderr_saved = -1;
}

/* The lines that the calls between stderr_begin and stderr_end wrote and that hold needle. */
static unsigned
stderr_lines(const char *needle, char *out, size_t size)
{
   return file_lines(stderr_file(), 0, needle, out, size);
}

static bool
has(const char *line, const char *needle)
{
   return strstr(line, needle) != NULL;
}

static void
test_deferred_cap(void)
{
   void *const cookie_a = (void *)(uintptr_t)0xA0, *const cookie_b = (void *)(uintptr_t)0xB0;
   const uint64_t half = 512 * 1024, three_quarters = 768 * 1024;
   clear_deferred_env();
   struct radv_wddm2_winsys *ws = make_ws();
   /* A 1 MiB cap, as BC250_DEFERRED_CAP_MB=1 gives one in a lab build (test_deferred_policy reads the knob). */
   ws->deferred.cap_bytes = 1ull << 20;
   check(ws->deferred.enabled, "deferred destruction on, a 1 MiB cap");
   struct radeon_winsys_ctx *a = new_ctx(ws), *b = new_ctx(ws);
   bind(ws, a, cookie_a);
   const uint32_t a_progress = gfx(a)->bc250_progress.handle;

   /* A creation releases held BOs whose work retired before it allocates. */
   struct radeon_winsys_bo *r = sized_bo(ws, 4096, HELD_FLAGS, 0);
   const uint32_t r_h = r->handle;
   submit_one(ws, a);
   ws->base.buffer_destroy(&ws->base, r);
   retire(a_progress, 1);
   unsigned mark = h.n_ev;
   struct radeon_winsys_bo *r2 = sized_bo(ws, 4096, PLAIN_FLAGS, 0);
   check(!alloc_live(r_h) && find_destroy(mark, r_h) >= 0 &&
            find_destroy(mark, r_h) < find_op(mark, BC250_HOST_CreateAllocation2, 0) && !ws->deferred.count,
         "a creation first releases the held BO whose work retired");
   ws->base.buffer_destroy(&ws->base, r2);

   /* R7: a cap never forces a release; it only reports. Three 512 KiB BOs destroyed with their work in
    * flight put 1.5 MiB over the 1 MiB cap, and the cap changes nothing: no CPU wait, no release, no
    * figure moved. Waiting here would be a destroy-path wait for GPU completion, which is what R v2
    * removes; the held bytes belong to ranges no proof has reached yet. */
   struct radeon_winsys_bo *bo[3];
   uint32_t hd[3];
   for (unsigned i = 0; i < 3; i++) {
      bo[i] = sized_bo(ws, half, HELD_FLAGS, 0);
      hd[i] = bo[i]->handle;
   }
   const uint64_t gtt = ws->allocated_gtt;
   mark = h.n_ev;
   for (unsigned i = 0; i < 2; i++) {
      submit_one(ws, a); /* A's progress 2, 3 */
      ws->base.buffer_destroy(&ws->base, bo[i]);
   }
   check(ws->deferred.count == 2 && ws->deferred.bytes == 1ull << 20 && alloc_live(hd[0]) && alloc_live(hd[1]) &&
            !count_op(mark, BC250_HOST_WaitForSynchronizationObjectFromCpu),
         "two 512 KiB BOs held: 1 MiB, at the cap, no CPU wait");
   check(ws->allocated_gtt == gtt, "held BOs stay in the byte accounting (%llu bytes)",
         (unsigned long long)ws->allocated_gtt);
   check(ws->deferred.held_va_bytes == 2ull * half,
         "and the ranges they hold are counted too (%llu bytes)", (unsigned long long)ws->deferred.held_va_bytes);

   submit_one(ws, a); /* A's progress 4 */
   long lm = log_mark();
   mark = h.n_ev;
   ws->base.buffer_destroy(&ws->base, bo[2]);
   char line[4096];
   check(!count_op(mark, BC250_HOST_WaitForSynchronizationObjectFromCpu) && !count_op(mark, BC250_HOST_Evict) &&
            !count_op(mark, BC250_HOST_FreeGpuVirtualAddress) && !count_op(mark, BC250_HOST_DestroyAllocation2),
         "over the cap: no CPU wait and no release at all");
   check(alloc_live(hd[0]) && alloc_live(hd[1]) && alloc_live(hd[2]) && ws->deferred.count == 3 &&
            ws->deferred.bytes == 3ull * half && ws->allocated_gtt == gtt,
         "all three stay held, 1.5 MiB, still in the accounting");
   check(ws->deferred.cap_reports == 1, "one cap report, counted (%llu)",
         (unsigned long long)ws->deferred.cap_reports);
   check_log(log_lines(lm, "deferred destroy: cap: 1 MiB held over the 1 MiB cap", line, sizeof(line)) == 1 &&
                has(line, "nothing is released early"),
             "and logged: %.160s", line);
   retire(a_progress, 4);
   mark = h.n_ev;
   radv_wddm2_deferred_drain(ws);
   check(!ws->deferred.count && !ws->deferred.bytes && !ws->deferred.held_va_bytes && !alloc_live(hd[0]) &&
            !alloc_live(hd[1]) && !alloc_live(hd[2]) && count_op(mark, BC250_HOST_FreeGpuVirtualAddress) == 3,
         "the values themselves release all three, with their ranges");

   /* Two queues busy: a held BO waits for both, and a cap report says so without touching anything. */
   bind(ws, b, cookie_b);
   const uint32_t b_progress = gfx(b)->bc250_progress.handle;
   struct radeon_winsys_bo *c1 = sized_bo(ws, half, HELD_FLAGS, 0), *c2 = sized_bo(ws, three_quarters, HELD_FLAGS, 0);
   const uint32_t c1_h = c1->handle, c2_h = c2->handle;
   submit_one(ws, a); /* A's 5 */
   submit_one(ws, b); /* B's 1 */
   ws->base.buffer_destroy(&ws->base, c1);
   mark = h.n_ev;
   ws->base.buffer_destroy(&ws->base, c2);
   check(!count_op(mark, BC250_HOST_WaitForSynchronizationObjectFromCpu) && alloc_live(c1_h) && alloc_live(c2_h) &&
            ws->deferred.count == 2 && ws->deferred.cap_reports == 2,
         "1.25 MiB over the cap with two queues busy: still only a report");
   retire(a_progress, 5);
   mark = h.n_ev;
   radv_wddm2_deferred_drain(ws);
   check(alloc_live(c1_h) && alloc_live(c2_h) && ws->deferred.count == 2,
         "A's 5 alone is not enough: both BOs also wait for B's 1");
   retire(b_progress, 1);
   radv_wddm2_deferred_drain(ws);
   check(!alloc_live(c1_h) && !alloc_live(c2_h) && !ws->deferred.count, "both go once B's 1 is reached too");

   check(unbind(ws, a, cookie_a) == VK_SUCCESS && unbind(ws, b, cookie_b) == VK_SUCCESS, "both queues unbind");
   ws->base.ctx_destroy(a);
   ws->base.ctx_destroy(b);
   check(!live(h.contexts, h.n_contexts, false) && !live(h.syncs, h.n_syncs, false), "no context or fence left");
   contract();
}

static void
test_deferred_oom(void)
{
   void *const cookie = (void *)(uintptr_t)0xA0;
   clear_deferred_env();
   struct radv_wddm2_winsys *ws = make_ws();
   struct radeon_winsys_ctx *a = new_ctx(ws);
   bind(ws, a, cookie);
   const uint32_t a_progress = gfx(a)->bc250_progress.handle;
   struct radeon_winsys_bo *b0 = sized_bo(ws, 65536, HELD_FLAGS, 0), *b1 = sized_bo(ws, 65536, HELD_FLAGS, 0);
   const uint32_t b0_h = b0->handle, b1_h = b1->handle;
   submit_one(ws, a); /* A's 1 */
   ws->base.buffer_destroy(&ws->base, b0);
   submit_one(ws, a); /* A's 2 */
   ws->base.buffer_destroy(&ws->base, b1);
   check(ws->deferred.count == 2, "two BOs held, behind A's 1 and A's 2");

   /* The next two allocations fail: each time the CPU waits for the oldest held BO and tries again. */
   fail_calls(BC250_HOST_CreateAllocation2, 2);
   const long lm = log_mark();
   unsigned mark = h.n_ev;
   struct radeon_winsys_bo *nb = NULL;
   VkResult result = ws->base.buffer_create(&ws->base, 4096, 4096, RADEON_DOMAIN_GTT, PLAIN_FLAGS, 0, 0, NULL, &nb);
   no_failures();
   const int w1 = find_op(mark, BC250_HOST_WaitForSynchronizationObjectFromCpu, 0);
   const int w2 = w1 >= 0 ? find_op(w1 + 1, BC250_HOST_WaitForSynchronizationObjectFromCpu, 0) : -1;
   const int d0 = find_destroy(mark, b0_h), d1 = find_destroy(mark, b1_h);
   check(result == VK_SUCCESS && nb && count_op(mark, BC250_HOST_CreateAllocation2) == 3,
         "the allocation succeeds at its third try (%d)", result);
   check(cpu_wait_is(w1, a_progress, 1) && w1 < d0 && cpu_wait_is(w2, a_progress, 2) && d0 < w2 && w2 < d1,
         "wait for A's 1, release the oldest, fail again, wait for A's 2, release the other (%d %d %d %d)", w1, d0, w2,
         d1);
   char line[4096];
   check(ws->deferred.retries == 1 && ws->deferred.sweeps == 1 && ws->deferred.oom_waits == 2 && !ws->deferred.count,
         "counted, the sweep included");
   check_log(log_lines(lm, "create failed with 2 BOs holding", line, sizeof(line)) == 1 && has(line, "2 CPU waits") &&
                has(line, "the retry succeeded"),
             "and logged: %.160s", line);

   /* Nothing held: the failure is returned at once, with no wait. */
   fail_calls(BC250_HOST_CreateAllocation2, 1);
   mark = h.n_ev;
   struct radeon_winsys_bo *fb = NULL;
   result = ws->base.buffer_create(&ws->base, 4096, 4096, RADEON_DOMAIN_GTT, PLAIN_FLAGS, 0, 0, NULL, &fb);
   no_failures();
   check(result == VK_ERROR_OUT_OF_DEVICE_MEMORY && !fb &&
            !count_op(mark, BC250_HOST_WaitForSynchronizationObjectFromCpu) && ws->deferred.retries == 1,
         "with nothing held a failed allocation fails at once");

   ws->base.buffer_destroy(&ws->base, nb);
   check(unbind(ws, a, cookie) == VK_SUCCESS, "the queue unbinds");
   ws->base.ctx_destroy(a);
   check(!live(h.allocs, h.n_allocs, false), "no allocation left");
   contract();
}

/* BD-201, R2 (DESIGN.md 6.1 and 6.4): the destroy path may not depend on an allocation of its own. An
 * ordinary BO needs none at all, so the only destroy that can want one is a BO with a range of its own,
 * whose entry records the values captured at the destroy. radv_wddm2_deferred_entry_fail forces that
 * allocation to fail, as host memory pressure would.
 *
 * What the destroy may not do then is free the range: FreeGpuVirtualAddress lets a new range take the
 * address at once (d3dkmthk.md:12632), under the work still running. It also may not wait for the GPU,
 * because a free may never wait. With no entry nothing can ever prove the range idle, so the range is
 * given up unfreed and counted, and the allocation goes to the OS, which defers its destruction itself.
 * The mocked host records every call, so the absence of the VA free and of any wait is the proof. */
static void
test_deferred_no_entry(void)
{
   void *const cookie = (void *)(uintptr_t)0xA0;
   clear_deferred_env();
   struct radv_wddm2_winsys *ws = make_ws();
   struct radeon_winsys_ctx *a = new_ctx(ws);
   bind(ws, a, cookie);
   struct radv_wddm2_queue *qa = gfx(a);
   const uint32_t a_progress = qa->bc250_progress.handle;
   char line[4096];

   /* An ordinary BO: the destroy never asks for an entry, whatever is in flight. */
   struct radeon_winsys_bo *p0 = sized_bo(ws, 65536, PLAIN_FLAGS, 0);
   const uint32_t p0_h = p0->handle;
   check(submit_one(ws, a) == VK_SUCCESS && qa->bc250_tracker->published == 1 && *qa->bc250_progress.value_map == 0,
         "A submits: its progress fence published 1, completed 0");
   unsigned mark = h.n_ev;
   radv_wddm2_deferred_entry_fail = 1;
   ws->base.buffer_destroy(&ws->base, p0);
   check(radv_wddm2_deferred_entry_fail == 1, "an ordinary BO's destroy asks for no entry");
   check(!alloc_live(p0_h) && find_destroy(mark, p0_h) >= 0 && !count_op(mark, BC250_HOST_Evict) &&
            !count_op(mark, BC250_HOST_FreeGpuVirtualAddress) &&
            !count_op(mark, BC250_HOST_WaitForSynchronizationObjectFromCpu),
         "and releases it through DestroyAllocation2 alone");

   /* A BO with a range of its own, A's published 1 not reached, and the entry allocation fails: the
    * range is leaked, counted and logged; nothing is freed early and nothing is waited for. */
   struct radeon_winsys_bo *b0 = sized_bo(ws, 65536, HELD_FLAGS, 0);
   const uint32_t b0_h = b0->handle;
   long lm = log_mark();
   mark = h.n_ev;
   ws->base.buffer_destroy(&ws->base, b0);
   check(radv_wddm2_deferred_entry_fail == 0, "the destroy of a BO with its own range made one entry allocation, "
                                              "and it failed");
   check(!count_op(mark, BC250_HOST_WaitForSynchronizationObjectFromCpu) && !count_op(mark, BC250_HOST_Evict) &&
            !count_op(mark, BC250_HOST_FreeGpuVirtualAddress),
         "no CPU wait, no Evict and no VA free");
   check(!alloc_live(b0_h) && find_destroy(mark, b0_h) >= 0 && !ws->deferred.count,
         "the allocation goes to the OS, which defers it; nothing is held");
   check(ws->deferred.leaked_ranges == 1 && ws->deferred.leaked_va_bytes == 65536,
         "the range is counted as leaked (%llu ranges, %llu bytes)",
         (unsigned long long)ws->deferred.leaked_ranges, (unsigned long long)ws->deferred.leaked_va_bytes);
   check_log(log_lines(lm, "no memory to hold a 65536-byte BO's own", line, sizeof(line)) == 1 &&
                has(line, "leaked, not freed"),
             "and logged: %.200s", line);

   /* Every published value reached: the same failure frees the range at once, because the proof is
    * there without an entry. */
   retire(a_progress, 1);
   struct radeon_winsys_bo *b1 = sized_bo(ws, 65536, HELD_FLAGS, 0);
   const uint32_t b1_h = b1->handle;
   mark = h.n_ev;
   radv_wddm2_deferred_entry_fail = 1;
   ws->base.buffer_destroy(&ws->base, b1);
   check(!radv_wddm2_deferred_entry_fail && !alloc_live(b1_h) &&
            count_op(mark, BC250_HOST_FreeGpuVirtualAddress) == 1 &&
            !count_op(mark, BC250_HOST_WaitForSynchronizationObjectFromCpu) && ws->deferred.leaked_ranges == 1,
         "with nothing in flight the range is freed at once, no wait, nothing leaked");

   /* And with an entry the same BO is held, which is the ordinary R2 path. */
   struct radeon_winsys_bo *b2 = sized_bo(ws, 65536, HELD_FLAGS, 0);
   const uint32_t b2_h = b2->handle;
   check(submit_one(ws, a) == VK_SUCCESS, "A submits; its progress 2 is in flight");
   mark = h.n_ev;
   ws->base.buffer_destroy(&ws->base, b2);
   check(alloc_live(b2_h) && ws->deferred.count == 1 && ws->deferred.held_va_bytes == 65536 &&
            !count_op(mark, BC250_HOST_FreeGpuVirtualAddress) && ws->deferred.leaked_ranges == 1,
         "it is held, with its range counted and nothing leaked");
   retire(a_progress, 2);
   mark = h.n_ev;
   radv_wddm2_deferred_drain(ws);
   check(!alloc_live(b2_h) && count_op(mark, BC250_HOST_FreeGpuVirtualAddress) == 1 && !ws->deferred.count &&
            !ws->deferred.held_va_bytes && ws->deferred.leaked_ranges == 1,
         "once A's 2 is reached the drain frees the range and the allocation");

   check(unbind(ws, a, cookie) == VK_SUCCESS, "the queue unbinds");
   ws->base.ctx_destroy(a);
   check(!live(h.allocs, h.n_allocs, false), "no allocation left");
   contract();
}

/* R7: a DestroyAllocation2 the host refuses leaves the allocation with the ICD. It is counted, kept on a
 * list threaded through the BO's own link, and retried at the drain points: nothing is ever written down
 * as released while the ICD still holds it. */
static void
test_deferred_refused(void)
{
   void *const cookie = (void *)(uintptr_t)0xA0;
   clear_deferred_env();
   struct radv_wddm2_winsys *ws = make_ws();
   struct radeon_winsys_ctx *a = new_ctx(ws);
   bind(ws, a, cookie);
   char line[4096];

   struct radeon_winsys_bo *b0 = sized_bo(ws, 65536, PLAIN_FLAGS, 0);
   const uint32_t b0_h = b0->handle;
   const uint64_t gtt = ws->allocated_gtt;
   long lm = log_mark();
   unsigned mark = h.n_ev;
   fail_calls(BC250_HOST_DestroyAllocation2, 1);
   ws->base.buffer_destroy(&ws->base, b0);
   no_failures();
   check(alloc_live(b0_h) && count_op(mark, BC250_HOST_DestroyAllocation2) == 1 && ws->deferred.refused_count == 1 &&
            ws->deferred.refused_bytes == 65536 && ws->deferred.refused_total == 1,
         "a refused destroy keeps the allocation, counted (%u kept)", ws->deferred.refused_count);
   check(ws->allocated_gtt == gtt, "and keeps its byte charge (%llu)", (unsigned long long)ws->allocated_gtt);
   check_log(log_lines(lm, "DestroyAllocation2 refused a 65536-byte allocation", line, sizeof(line)) == 1,
             "and logged: %.160s", line);

   /* The retry interval has not passed, so a drain leaves it alone; the teardown retry is unconditional. */
   mark = h.n_ev;
   radv_wddm2_deferred_drain(ws);
   check(alloc_live(b0_h) && ws->deferred.refused_count == 1 && find_destroy(mark, b0_h) < 0,
         "a drain inside the retry interval leaves it kept (live=%d kept=%u destroy=%d)", (int)alloc_live(b0_h),
         ws->deferred.refused_count, find_destroy(mark, b0_h));
   ws->deferred.refused_next_ns = 0;
   mark = h.n_ev;
   radv_wddm2_deferred_drain(ws);
   check(!alloc_live(b0_h) && find_destroy(mark, b0_h) >= 0 && !ws->deferred.refused_count &&
            !ws->deferred.refused_bytes && ws->deferred.refused_retries == 1,
         "the next drain retries it and the allocation goes (live=%d kept=%u destroy=%d bytes=%llu retries=%llu)",
         (int)alloc_live(b0_h), ws->deferred.refused_count, find_destroy(mark, b0_h),
         (unsigned long long)ws->deferred.refused_bytes, (unsigned long long)ws->deferred.refused_retries);
   check(ws->allocated_gtt == gtt - 65536, "its bytes leave the accounting then");

   /* Refused to the last: teardown says so and gives up only the struct. */
   struct radeon_winsys_bo *b1 = sized_bo(ws, 65536, PLAIN_FLAGS, 0);
   const uint32_t b1_h = b1->handle;
   fail_calls(BC250_HOST_DestroyAllocation2, 8);
   ws->base.buffer_destroy(&ws->base, b1);
   lm = log_mark();
   radv_wddm2_deferred_finish(ws);
   no_failures();
   check(alloc_live(b1_h) && !ws->deferred.refused_count && ws->deferred.refused_total >= 2,
         "teardown retries it once more and leaves it to the device");
   check_log(log_lines(lm, "still refused at teardown", NULL, 0) == 1, "and logged");

   check(unbind(ws, a, cookie) == VK_SUCCESS, "the queue unbinds");
   ws->base.ctx_destroy(a);
   contract();
}

/* The FreeGpuVirtualAddress calls since from that name va: every one, or only those the host accepted. */
static unsigned
va_frees(unsigned from, uint64_t va, bool accepted)
{
   unsigned n = 0;
   for (unsigned i = from; i < h.n_ev; i++)
      n += h.ev[i].op == BC250_HOST_FreeGpuVirtualAddress && h.ev[i].value == va && (!accepted || !h.ev[i].status);
   return n;
}

/* The next count frees of the range at va are refused with status (zero: HOST_FAIL). */
static void
refuse_va(unsigned slot, uint64_t va, unsigned count, int32_t status)
{
   h.fail_va[slot] = va;
   h.fail_va_left[slot] = count;
   h.fail_va_status[slot] = status;
}

static bool
bo_listed(struct list_head *list, struct radeon_winsys_bo *bo)
{
   list_for_each_entry (struct radv_wddm2_bo, b, list, pool_link) {
      if (&b->base == bo)
         return true;
   }
   return false;
}

/* A sparse BO with its high PRT view (radv_wddm2_init_sparse_alias): two ranges of its own, each with its
 * own FreeGpuVirtualAddress at the destroy. */
static struct radeon_winsys_bo *
sparse_bo(struct radv_wddm2_winsys *ws)
{
   struct radeon_winsys_bo *bo = NULL;
   ws->base.buffer_create(&ws->base, 65536, 65536, RADEON_DOMAIN_VRAM,
                          RADEON_FLAG_VIRTUAL | RADEON_FLAG_EMULATE_SPARSE_RESIDENCY, 0, 0, NULL, &bo);
   if (!bo) {
      fprintf(stderr, "buffer_create failed\n");
      exit(2);
   }
   return bo;
}

/* A FreeGpuVirtualAddress the host refuses leaves the range with the ICD: the call "releases a range",
 * and a failure says nothing of it was released (d3dkmthk.md:12613, :12621-12628). Each own range is freed
 * on its own and written down as freed only when its own free succeeded. The BO is kept whole, on a list
 * threaded through its own link: no DestroyAllocation2 follows while a range is kept, so a REPLAYABLE BO's
 * range cannot go with its allocation and be freed a second time by the retry. The drain points retry it,
 * and teardown leaks and counts what is still refused. The first refused call of a destroy is the one
 * logged. The mocked host records the BaseAddress and the answer of every free, so a range freed twice,
 * or a free that was skipped, shows in the counts below. */
static void
test_va_refused(void)
{
   void *const cookie = (void *)(uintptr_t)0xA0;
   clear_deferred_env();
   struct radv_wddm2_winsys *ws = make_ws();
   struct radeon_winsys_ctx *a = new_ctx(ws);
   bind(ws, a, cookie);
   const uint32_t a_progress = gfx(a)->bc250_progress.handle;
   char line[4096];
   /* The winsys's own null PRT BO is 8 MiB, zero-filled through Lock2, more than the mock's Lock2 memory
    * holds: the sparse BOs below alias a 64 KiB one instead. */
   simple_mtx_init(&ws->null_prt.lock, mtx_plain);
   ws->null_prt.bo = sized_bo(ws, 65536, PLAIN_FLAGS, 0);
   const uint64_t gtt = ws->allocated_gtt;

   /* The high view's free alone is refused. The main range is still freed, the BO is kept with the high
    * view's 64 KiB, and the log names the high view's call and status. */
   struct radeon_winsys_bo *s0 = sparse_bo(ws);
   struct radv_wddm2_bo *s0b = radv_wddm2_bo(s0);
   const uint64_t s0_low = s0b->reserved_va, s0_high = s0b->sparse_high_va;
   check(s0_low && s0_high == (s0_low | RADV_WDDM2_PRT_CONTROL_MASK), "a sparse BO with a high view (0x%llx, 0x%llx)",
         (unsigned long long)s0_low, (unsigned long long)s0_high);
   long lm = log_mark();
   unsigned mark = h.n_ev;
   refuse_va(0, s0_high, 1, 0);
   ws->base.buffer_destroy(&ws->base, s0);
   check(va_frees(mark, s0_high, false) == 1 && !va_frees(mark, s0_high, true) && va_frees(mark, s0_low, true) == 1,
         "the high view's free is refused; the main range's is made and goes through");
   check(bo_listed(&ws->deferred.va_refused, s0) && !bo_listed(&ws->deferred.pool, s0) && !s0b->va_gone && s0b->va_freed &&
            !s0b->sparse_high_freed && ws->deferred.va_refused_count == 1 && ws->deferred.va_refused_bytes == 65536 &&
            ws->deferred.va_refused_total == 1,
         "the BO is kept whole with the high view's range (%u kept, %llu bytes)", ws->deferred.va_refused_count,
         (unsigned long long)ws->deferred.va_refused_bytes);
   check_log(log_lines(lm, "FreeGpuVirtualAddress of the sparse high view refused (0xc0000001)", line, sizeof(line)) == 1 &&
                has(line, "65536-byte BO") && has(line, " 64 KiB of own address space"),
             "and logged with the call and its status, although the free after it succeeded: %.220s", line);
   lm = log_mark();
   radv_wddm2_summary_write(ws, os_time_get_nano(), 0, true);
   check_log(log_lines(lm, "deferred: held=", line, sizeof(line)) == 1 &&
                has(line, " va_refused=1 va_refused_kib=64 va_refusals=1 va_refused_retries=0 "),
             "the periodic line counts the kept BO: %.120s", strstr(line, "va_refused=") ? strstr(line, "va_refused=") : line);

   /* Inside the retry interval a drain makes no host call; past it, the drain frees the high view, and
    * only it. A virtual BO has no allocation, so nothing else is called. */
   mark = h.n_ev;
   radv_wddm2_deferred_drain(ws);
   check(h.n_ev == mark && ws->deferred.va_refused_count == 1, "a drain inside the retry interval makes no host call");
   ws->deferred.va_refused_next_ns = 0;
   mark = h.n_ev;
   radv_wddm2_deferred_drain(ws);
   check(va_frees(mark, s0_high, true) == 1 && !va_frees(mark, s0_low, false) &&
            !count_op(mark, BC250_HOST_DestroyAllocation2),
         "past it the drain frees the high view once and never the main range again");
   check(bo_listed(&ws->deferred.pool, s0) && !ws->deferred.va_refused_count && !ws->deferred.va_refused_bytes &&
            ws->deferred.va_refused_retries == 1 && !ws->deferred.leaked_ranges,
         "the struct goes back to the pool and the kept counts are zero (retries %llu)",
         (unsigned long long)ws->deferred.va_refused_retries);

   /* The main range's free alone is refused: the high view is freed, the BO is kept with the main range. */
   struct radeon_winsys_bo *s1 = sparse_bo(ws);
   struct radv_wddm2_bo *s1b = radv_wddm2_bo(s1);
   const uint64_t s1_low = s1b->reserved_va, s1_high = s1b->sparse_high_va;
   lm = log_mark();
   mark = h.n_ev;
   refuse_va(0, s1_low, 1, 0);
   ws->base.buffer_destroy(&ws->base, s1);
   check(va_frees(mark, s1_high, true) == 1 && va_frees(mark, s1_low, false) == 1 && !va_frees(mark, s1_low, true) &&
            bo_listed(&ws->deferred.va_refused, s1) && s1b->sparse_high_freed && !s1b->va_freed &&
            ws->deferred.va_refused_bytes == 65536,
         "the main range's free alone is refused: the high view is freed, the BO kept with the main range");
   check_log(log_lines(lm, "FreeGpuVirtualAddress of the range refused (0xc0000001)", NULL, 0) == 1,
             "and logged with its call");
   ws->deferred.va_refused_next_ns = 0;
   mark = h.n_ev;
   radv_wddm2_deferred_drain(ws);
   check(va_frees(mark, s1_low, true) == 1 && !va_frees(mark, s1_high, false) && bo_listed(&ws->deferred.pool, s1) &&
            !ws->deferred.va_refused_count && !ws->deferred.va_refused_bytes && ws->deferred.va_refused_retries == 2,
         "the retry frees the main range once and not the high view again");

   /* Both refused, with different statuses: the first one is what the log keeps. */
   struct radeon_winsys_bo *s2 = sparse_bo(ws);
   struct radv_wddm2_bo *s2b = radv_wddm2_bo(s2);
   const uint64_t s2_low = s2b->reserved_va, s2_high = s2b->sparse_high_va;
   lm = log_mark();
   mark = h.n_ev;
   refuse_va(0, s2_high, 1, STATUS_NO_MEMORY);
   refuse_va(1, s2_low, 1, 0);
   ws->base.buffer_destroy(&ws->base, s2);
   check(va_frees(mark, s2_high, false) == 1 && va_frees(mark, s2_low, false) == 1 && !va_frees(mark, s2_high, true) &&
            !va_frees(mark, s2_low, true) && ws->deferred.va_refused_bytes == 131072,
         "both frees are refused: both ranges are kept (%llu bytes)", (unsigned long long)ws->deferred.va_refused_bytes);
   check_log(log_lines(lm, "FreeGpuVirtualAddress of the sparse high view refused (0xc0000017)", NULL, 0) == 1 &&
                !log_lines(lm, "FreeGpuVirtualAddress of the range refused", NULL, 0),
             "the log keeps the first refusal, not the later one");
   ws->deferred.va_refused_next_ns = 0;
   mark = h.n_ev;
   radv_wddm2_deferred_drain(ws);
   check(va_frees(mark, s2_high, true) == 1 && va_frees(mark, s2_low, true) == 1 && va_frees(mark, s2_high, false) == 1 &&
            va_frees(mark, s2_low, false) == 1 && bo_listed(&ws->deferred.pool, s2) && !ws->deferred.va_refused_count,
         "the retry frees each range once");

   /* A REPLAYABLE BO whose range is refused keeps its allocation as well: no DestroyAllocation2 while its
    * range is kept, so the OS cannot free the range with the allocation before the retry does. */
   struct radeon_winsys_bo *r0 = sized_bo(ws, 65536, HELD_FLAGS, 0);
   const uint32_t r0_h = r0->handle;
   const uint64_t r0_va = r0->va, charged = ws->allocated_gtt;
   mark = h.n_ev;
   refuse_va(0, r0_va, 1, 0);
   ws->base.buffer_destroy(&ws->base, r0);
   check(va_frees(mark, r0_va, false) == 1 && !count_op(mark, BC250_HOST_DestroyAllocation2) && alloc_live(r0_h) &&
            ws->allocated_gtt == charged && bo_listed(&ws->deferred.va_refused, r0),
         "a REPLAYABLE BO's refused free: no DestroyAllocation2, the allocation live and still charged");
   ws->deferred.va_refused_next_ns = 0;
   mark = h.n_ev;
   radv_wddm2_deferred_drain(ws);
   const int r0_free = find_op(mark, BC250_HOST_FreeGpuVirtualAddress, 0);
   check(va_frees(mark, r0_va, true) == 1 && r0_free >= 0 && r0_free < find_destroy(mark, r0_h) && !alloc_live(r0_h) &&
            ws->allocated_gtt == charged - 65536 && bo_listed(&ws->deferred.pool, r0),
         "the retry frees the range, then destroys the allocation; the byte charge goes");

   /* DestroyAllocation2 alone is refused (R7): the range is freed once, the wrapper stays with its handle. */
   struct radeon_winsys_bo *r1 = sized_bo(ws, 65536, HELD_FLAGS, 0);
   const uint32_t r1_h = r1->handle;
   const uint64_t r1_va = r1->va;
   lm = log_mark();
   mark = h.n_ev;
   fail_calls(BC250_HOST_DestroyAllocation2, 1);
   ws->base.buffer_destroy(&ws->base, r1);
   no_failures();
   check(va_frees(mark, r1_va, true) == 1 && count_op(mark, BC250_HOST_DestroyAllocation2) == 1 && alloc_live(r1_h) &&
            bo_listed(&ws->deferred.refused, r1) && !bo_listed(&ws->deferred.pool, r1) && r1->handle == r1_h &&
            ws->deferred.refused_count == 1 && !ws->deferred.va_refused_count,
         "a refused DestroyAllocation2 alone: the range is freed, the BO stays on the R7 list with its handle");
   check_log(log_lines(lm, "DestroyAllocation2 refused a 65536-byte allocation (0xc0000001)", NULL, 0) == 1,
             "and logged with its status");
   ws->deferred.refused_next_ns = 0;
   mark = h.n_ev;
   radv_wddm2_deferred_drain(ws);
   check(!va_frees(mark, r1_va, false) && find_destroy(mark, r1_h) >= 0 && !alloc_live(r1_h) &&
            bo_listed(&ws->deferred.pool, r1) && !ws->deferred.refused_count && !ws->deferred.refused_bytes,
         "the R7 retry destroys the allocation and does not free the range again");

   /* Both refused: the destroy is not even tried while the range is kept; the retry frees the range and
    * then meets the refused destroy, and the BO moves to the R7 list; the next retry ends it. */
   struct radeon_winsys_bo *r2 = sized_bo(ws, 65536, HELD_FLAGS, 0);
   const uint32_t r2_h = r2->handle;
   const uint64_t r2_va = r2->va;
   mark = h.n_ev;
   refuse_va(0, r2_va, 1, 0);
   fail_calls(BC250_HOST_DestroyAllocation2, 1);
   ws->base.buffer_destroy(&ws->base, r2);
   check(va_frees(mark, r2_va, false) == 1 && !count_op(mark, BC250_HOST_DestroyAllocation2) &&
            bo_listed(&ws->deferred.va_refused, r2) && ws->deferred.va_refused_count == 1,
         "the free is refused and no destroy is tried");
   ws->deferred.va_refused_next_ns = 0;
   mark = h.n_ev;
   radv_wddm2_deferred_drain(ws);
   check(va_frees(mark, r2_va, true) == 1 && count_op(mark, BC250_HOST_DestroyAllocation2) == 1 && alloc_live(r2_h) &&
            bo_listed(&ws->deferred.refused, r2) && !ws->deferred.va_refused_count && !ws->deferred.va_refused_bytes &&
            ws->deferred.refused_count == 1 && ws->deferred.refused_bytes == 65536,
         "the retry frees the range; its destroy is refused and the BO moves to the R7 list");
   no_failures();
   ws->deferred.refused_next_ns = 0;
   mark = h.n_ev;
   radv_wddm2_deferred_drain(ws);
   check(!va_frees(mark, r2_va, false) && find_destroy(mark, r2_h) >= 0 && !alloc_live(r2_h) &&
            bo_listed(&ws->deferred.pool, r2),
         "the R7 retry destroys it; the range is not freed twice");

   /* R2 accounting: a held range whose free is refused when its work retires leaves the held count and
    * enters the kept one, and leaves that once it is freed. */
   struct radeon_winsys_bo *r3 = sized_bo(ws, 65536, HELD_FLAGS, 0);
   const uint32_t r3_h = r3->handle;
   const uint64_t r3_va = r3->va;
   check(submit_one(ws, a) == VK_SUCCESS, "A submits; its progress 1 is in flight");
   ws->base.buffer_destroy(&ws->base, r3);
   check(alloc_live(r3_h) && ws->deferred.count == 1 && ws->deferred.held_va_bytes == 65536,
         "the BO is held behind A's 1, its range counted as held");
   refuse_va(0, r3_va, 1, 0);
   retire(a_progress, 1);
   mark = h.n_ev;
   radv_wddm2_deferred_drain(ws);
   check(va_frees(mark, r3_va, false) == 1 && !ws->deferred.count && !ws->deferred.held_va_bytes &&
            ws->deferred.va_refused_bytes == 65536 && bo_listed(&ws->deferred.va_refused, r3) && alloc_live(r3_h),
         "A's 1 reached, the free is refused: the range moves from the held count to the kept one");
   ws->deferred.va_refused_next_ns = 0;
   mark = h.n_ev;
   radv_wddm2_deferred_drain(ws);
   check(va_frees(mark, r3_va, true) == 1 && !alloc_live(r3_h) && !ws->deferred.va_refused_bytes &&
            !ws->deferred.held_va_bytes && !ws->deferred.leaked_ranges && !ws->deferred.refused_count &&
            ws->allocated_gtt == gtt,
         "the retry frees it: every count is zero and the byte charge is where it started");
   struct radeon_winsys_bo *null_bo = ws->null_prt.bo;
   ws->null_prt.bo = NULL;
   ws->base.buffer_destroy(&ws->base, null_bo);

   /* A host import is the host's: no free and no destroy, whatever the host would refuse. */
   struct obj *imported = host_alloc();
   struct radeon_winsys_bo *import = NULL;
   ws->base.buffer_from_hosted(&ws->base, ws->host.identity, imported->handle, 0, 0x800000000ull, 65536, &import);
   refuse_va(0, 0x800000000ull, 1, 0);
   fail_calls(BC250_HOST_DestroyAllocation2, 1);
   mark = h.n_ev;
   ws->base.buffer_destroy(&ws->base, import);
   check(import && h.n_ev == mark && imported->live && !ws->deferred.va_refused_count && !ws->deferred.refused_count,
         "a host import: no host call, nothing kept");
   no_failures();

   /* Teardown, in the order of a destroy: a BO the host keeps locked is unlocked, its range is refused,
    * and with a BO kept by a refused free before it, both ranges are tried once more, refused again,
    * leaked and counted; their allocation destroys, refused too, go with the device. No struct is left
    * on a list. */
   struct radeon_winsys_bo *r4 = sized_bo(ws, 65536, HELD_FLAGS, 0), *r5 = sized_bo(ws, 65536, HELD_FLAGS, 0);
   const uint32_t r4_h = r4->handle, r5_h = r5->handle;
   const uint64_t r4_va = r4->va, r5_va = r5->va;
   refuse_va(0, r4_va, 100, 0);
   ws->base.buffer_destroy(&ws->base, r4);
   check(ws->base.buffer_map(&ws->base, r5, false, NULL) != NULL, "a BO mapped");
   h.fail_op = BC250_HOST_Unlock2;
   h.fail_nth = 1;
   h.fail_seen = 0;
   h.fail_more = 1000;
   mark = h.n_ev;
   ws->base.buffer_destroy(&ws->base, r5);
   check(bo_listed(&ws->deferred.va_refused, r4) && bo_listed(&ws->deferred.locked, r5) &&
            !va_frees(mark, r5_va, false) && ws->deferred.va_refused_count == 1 && ws->deferred.locked_count == 1,
         "one BO kept by a refused free, one by a refused Unlock2, whose range is not freed then");
   fail_calls(BC250_HOST_DestroyAllocation2, 100);
   refuse_va(1, r5_va, 100, 0);
   lm = log_mark();
   mark = h.n_ev;
   radv_wddm2_deferred_finish(ws);
   check(count_op(mark, BC250_HOST_Unlock2) == 1 && !ws->deferred.locked_count, "teardown unlocks the locked BO");
   check(va_frees(mark, r4_va, false) == 1 && va_frees(mark, r5_va, false) == 2 && !va_frees(mark, r4_va, true) &&
            !va_frees(mark, r5_va, true),
         "and tries each refused range once more; all refused (%u, %u)", va_frees(mark, r4_va, false),
         va_frees(mark, r5_va, false));
   check(ws->deferred.leaked_ranges == 2 && ws->deferred.leaked_va_bytes == 131072 && !ws->deferred.va_refused_count &&
            !ws->deferred.va_refused_bytes,
         "both ranges are leaked and counted once (%llu ranges, %llu bytes)",
         (unsigned long long)ws->deferred.leaked_ranges, (unsigned long long)ws->deferred.leaked_va_bytes);
   check(count_op(mark, BC250_HOST_DestroyAllocation2) == 4 && alloc_live(r4_h) && alloc_live(r5_h) &&
            !ws->deferred.refused_count && !ws->deferred.refused_bytes && bo_listed(&ws->deferred.pool, r4) &&
            bo_listed(&ws->deferred.pool, r5),
         "the destroys after them are refused at the leak and at R7's last retry, and go with the device; "
         "no struct is left on a list (%u destroys, %u kept)",
         count_op(mark, BC250_HOST_DestroyAllocation2), ws->deferred.refused_count);
   check_log(log_lines(lm, "still refused a FreeGpuVirtualAddress at teardown", line, sizeof(line)) == 1 &&
                has(line, "2 BOs (128 KiB"),
             "the leak is logged: %.200s", line);
   check_log(log_lines(lm, "still refused at teardown", line, sizeof(line)) == 1 && has(line, "2 allocations"),
             "and the allocations left to the device: %.160s", line);
   no_failures();

   check(unbind(ws, a, cookie) == VK_SUCCESS, "the queue unbinds");
   ws->base.ctx_destroy(a);
   contract();
}

/* The real allocation path must distinguish a removed KMT device from memory
 * pressure before deferred BOs are waited for. The raw status is injected by
 * the host, not by replacing the mapping or the retry loop under test. */
static void
test_allocation_status(void)
{
   const uint32_t ops[] = {BC250_HOST_CreateAllocation2, BC250_HOST_MapGpuVirtualAddress,
                          BC250_HOST_MakeResident};
   const int32_t statuses[] = {STATUS_DEVICE_REMOVED, STATUS_NO_MEMORY, HOST_FAIL};
   for (unsigned op = 0; op < ARRAY_SIZE(ops); op++) {
      for (unsigned st = 0; st < ARRAY_SIZE(statuses); st++) {
         clear_deferred_env();
         struct radv_wddm2_winsys *ws = make_ws();
         fail_calls(ops[op], 1);
         h.fail_status = statuses[st];
         struct radeon_winsys_bo *bo = (void *)(uintptr_t)1;
         const VkResult result = ws->base.buffer_create(&ws->base, 4096, 4096,
            RADEON_DOMAIN_GTT, PLAIN_FLAGS, 0, 0, NULL, &bo);
         no_failures();
         const bool removed = statuses[st] == STATUS_DEVICE_REMOVED;
         check(result == (removed ? VK_ERROR_UNKNOWN : VK_ERROR_OUT_OF_DEVICE_MEMORY) && !bo,
               "op %u status 0x%x returns admitted create failure %d, no BO", ops[op], statuses[st], result);
         check(ws->base.device_is_lost(&ws->base) == removed,
               "only exact removed status latches loss (op %u status 0x%x)", ops[op], statuses[st]);
         check(!live(h.allocs, h.n_allocs, false), "failed creation releases its allocation (op %u)", ops[op]);
         const unsigned mark = h.n_ev;
         const VkResult next = ws->base.buffer_create(&ws->base, 4096, 4096,
            RADEON_DOMAIN_GTT, PLAIN_FLAGS, 0, 0, NULL, &bo);
         check(removed ? next == VK_ERROR_UNKNOWN && !bo && h.n_ev == mark : next == VK_SUCCESS && bo,
               "loss stays terminal; nonterminal failure permits next allocation");
         if (bo)
            ws->base.buffer_destroy(&ws->base, bo);
         contract();
         radv_wddm2_deferred_finish(ws);
         radv_wddm2_bo_pool_finish(ws);
         free(ws);
      }
   }
}

static void
test_allocation_cleanup_removed(void)
{
   clear_deferred_env();
   struct radv_wddm2_winsys *ws = make_ws();
   fail_calls(BC250_HOST_MapGpuVirtualAddress, 1);
   h.remove_on_destroy = true;
   struct radeon_winsys_bo *bo = (void *)(uintptr_t)1;
   const unsigned mark = h.n_ev;
   const VkResult result = ws->base.buffer_create(&ws->base, 4096, 4096,
      RADEON_DOMAIN_GTT, PLAIN_FLAGS, 0, 0, NULL, &bo);
   no_failures();
   check(result == VK_ERROR_UNKNOWN && !bo && ws->base.device_is_lost(&ws->base),
         "removal first reported in cleanup is terminal, not the earlier OOM result");
   check(count_op(mark, BC250_HOST_DestroyAllocation2) == 1 &&
            live(h.allocs, h.n_allocs, false) == 1,
         "failed destruction is attempted once, never treated as a released allocation");
   const unsigned next_mark = h.n_ev;
   check(ws->base.buffer_create(&ws->base, 4096, 4096, RADEON_DOMAIN_GTT,
                               PLAIN_FLAGS, 0, 0, NULL, &bo) == VK_ERROR_UNKNOWN &&
            !bo && h.n_ev == next_mark && !ws->deferred.retries,
         "no allocation or deferred retry after cleanup observed removal");
   contract();
   radv_wddm2_deferred_finish(ws);
   radv_wddm2_bo_pool_finish(ws);
   free(ws);
   /* The failed KMT destroy left that host allocation to device teardown.
    * A following make_ws resets the fake device; do not invent a release. */
}

/* BD-226: a command stream or upload BO that VRAM refuses (allocation, residency, CPU lock) is asked once more
 * as the GTT BO of before, after the failed attempt released what it held. An application BO, a refused cleanup
 * and a removed device get no second attempt. */
static void
test_cs_vram_fallback(void)
{
   clear_deferred_env();
   struct radv_wddm2_winsys *ws = make_ws();
   struct radeon_winsys_bo *bo = NULL;
   unsigned mark;
   VkResult result;

   /* The allocation refused. */
   fail_calls(BC250_HOST_CreateAllocation2, 1);
   mark = h.n_ev;
   result = ws->base.buffer_create(&ws->base, 1 << 20, 4096, RADEON_DOMAIN_VRAM, CMD_FLAGS, RADV_BO_PRIORITY_CS, 0,
                                   NULL, &bo);
   no_failures();
   check(result == VK_SUCCESS && bo && bo->initial_domain == RADEON_DOMAIN_GTT &&
            count_op(mark, BC250_HOST_CreateAllocation2) == 2 && ws->cs_vram_fallbacks == 1,
         "a refused VRAM command stream BO is created in GTT (%d)", result);
   ws->base.buffer_destroy(&ws->base, bo);

   /* Residency refused: the VRAM allocation is destroyed before the GTT one is made. */
   fail_calls(BC250_HOST_MakeResident, 1);
   mark = h.n_ev;
   bo = NULL;
   result = ws->base.buffer_create(&ws->base, 65536, 4096, RADEON_DOMAIN_VRAM, UPLOAD_FLAGS,
                                   RADV_BO_PRIORITY_UPLOAD_BUFFER, 0, NULL, &bo);
   no_failures();
   const int c1 = find_op(mark, BC250_HOST_CreateAllocation2, 0);
   const int d1 = find_op(mark, BC250_HOST_DestroyAllocation2, 0);
   const int c2 = c1 >= 0 ? find_op(c1 + 1, BC250_HOST_CreateAllocation2, 0) : -1;
   check(result == VK_SUCCESS && bo && bo->initial_domain == RADEON_DOMAIN_GTT && d1 > c1 && c2 > d1 &&
            ws->cs_vram_fallbacks == 2,
         "refused residency: destroy, then the GTT upload BO (%d %d %d)", c1, d1, c2);
   ws->base.buffer_destroy(&ws->base, bo);

   /* The CPU lock refused: the VRAM BO is released at once and the GTT BO comes back mapped. */
   fail_calls(BC250_HOST_Lock2, 1);
   mark = h.n_ev;
   bo = NULL;
   result = ws->base.buffer_create(&ws->base, 65536, 4096, RADEON_DOMAIN_VRAM, CMD_FLAGS, RADV_BO_PRIORITY_CS, 0,
                                   NULL, &bo);
   no_failures();
   check(result == VK_SUCCESS && bo && bo->initial_domain == RADEON_DOMAIN_GTT &&
            count_op(mark, BC250_HOST_DestroyAllocation2) == 1 && ws->cs_vram_fallbacks == 3 &&
            ws->base.buffer_map(&ws->base, bo, false, NULL),
         "a refused CPU lock: released, then a mapped GTT BO");
   ws->base.buffer_destroy(&ws->base, bo);

   /* A VRAM BO that succeeds stays in VRAM and is mapped already. */
   mark = h.n_ev;
   bo = NULL;
   result = ws->base.buffer_create(&ws->base, 65536, 4096, RADEON_DOMAIN_VRAM, CMD_FLAGS, RADV_BO_PRIORITY_CS, 0,
                                   NULL, &bo);
   check(result == VK_SUCCESS && bo && bo->initial_domain == RADEON_DOMAIN_VRAM &&
            count_op(mark, BC250_HOST_Lock2) == 1 && ws->cs_vram_fallbacks == 3,
         "a VRAM command stream BO that succeeds stays in VRAM, locked once");
   ws->base.buffer_destroy(&ws->base, bo);

   /* An application BO is not moved by the driver. */
   fail_calls(BC250_HOST_CreateAllocation2, 1);
   mark = h.n_ev;
   bo = NULL;
   result = ws->base.buffer_create(&ws->base, 65536, 4096, RADEON_DOMAIN_VRAM, PLAIN_FLAGS | RADEON_FLAG_GTT_WC, 0, 0,
                                   NULL, &bo);
   no_failures();
   check(result == VK_ERROR_OUT_OF_DEVICE_MEMORY && !bo && count_op(mark, BC250_HOST_CreateAllocation2) == 1 &&
            ws->cs_vram_fallbacks == 3,
         "an application VRAM BO gets no second attempt");

   /* A refused cleanup: the VA map fails and the destroy of the failed create is refused. */
   fail_calls(BC250_HOST_MapGpuVirtualAddress, 1);
   h.refuse_destroy = 1;
   mark = h.n_ev;
   bo = NULL;
   result = ws->base.buffer_create(&ws->base, 65536, 4096, RADEON_DOMAIN_VRAM, CMD_FLAGS, RADV_BO_PRIORITY_CS, 0,
                                   NULL, &bo);
   no_failures();
   check(result == VK_ERROR_OUT_OF_DEVICE_MEMORY && !bo && count_op(mark, BC250_HOST_CreateAllocation2) == 1 &&
            ws->create_cleanup_failures == 1 && ws->cs_vram_fallbacks == 3,
         "a refused cleanup stops the GTT attempt");
   contract();
   radv_wddm2_deferred_finish(ws);
   radv_wddm2_bo_pool_finish(ws);
   free(ws);

   /* A removed device: the cleanup reports the removal, and nothing is asked again. */
   clear_deferred_env();
   ws = make_ws();
   fail_calls(BC250_HOST_MapGpuVirtualAddress, 1);
   h.remove_on_destroy = true;
   mark = h.n_ev;
   bo = NULL;
   result = ws->base.buffer_create(&ws->base, 65536, 4096, RADEON_DOMAIN_VRAM, CMD_FLAGS, RADV_BO_PRIORITY_CS, 0,
                                   NULL, &bo);
   no_failures();
   check(result == VK_ERROR_UNKNOWN && !bo && count_op(mark, BC250_HOST_CreateAllocation2) == 1 &&
            !ws->cs_vram_fallbacks && ws->base.device_is_lost(&ws->base),
         "a removed device gets no GTT attempt");
   contract();
   radv_wddm2_deferred_finish(ws);
   radv_wddm2_bo_pool_finish(ws);
   free(ws);
}

#ifndef STATUS_GRAPHICS_GPU_EXCEPTION_ON_DEVICE
#define STATUS_GRAPHICS_GPU_EXCEPTION_ON_DEVICE ((int32_t)0xC01E0200)
#endif

/* BD-226: a status that ends the device stays terminal on the VRAM command buffer path. A removal
 * that the CPU lock or its cleanup reports is latched and returned as the allocation contract admits
 * (VK_ERROR_UNKNOWN). The error state of the device, and a device that the host reports lost, keep the
 * allocation result. None of them gets a GTT attempt; a recoverable status still does. */
static void
test_cs_vram_terminal(void)
{
   struct radv_wddm2_winsys *ws;
   struct radeon_winsys_bo *bo;
   unsigned mark;
   VkResult result;

   /* The CPU lock reports a removed device. */
   clear_deferred_env();
   ws = make_ws();
   fail_calls(BC250_HOST_Lock2, 1);
   h.fail_status = STATUS_DEVICE_REMOVED;
   mark = h.n_ev;
   bo = NULL;
   result = ws->base.buffer_create(&ws->base, 65536, 4096, RADEON_DOMAIN_VRAM, CMD_FLAGS, RADV_BO_PRIORITY_CS, 0,
                                   NULL, &bo);
   no_failures();
   check(result == VK_ERROR_UNKNOWN && !bo && ws->base.device_is_lost(&ws->base) &&
            count_op(mark, BC250_HOST_CreateAllocation2) == 1 && !ws->cs_vram_fallbacks,
         "a removal from Lock2 is latched, with no GTT attempt (result %d, %u creates, %llu fallbacks, lost %d)",
         result, count_op(mark, BC250_HOST_CreateAllocation2), (unsigned long long)ws->cs_vram_fallbacks,
         (int)ws->base.device_is_lost(&ws->base));
   check(count_op(mark, BC250_HOST_DestroyAllocation2) == 1 && !live(h.allocs, h.n_allocs, false) &&
            !ws->deferred.refused_count,
         "the VRAM allocation is destroyed once");
   mark = h.n_ev;
   bo = NULL;
   result = ws->base.buffer_create(&ws->base, 4096, 4096, RADEON_DOMAIN_GTT, PLAIN_FLAGS, 0, 0, NULL, &bo);
   check(result == VK_ERROR_UNKNOWN && !bo && h.n_ev == mark, "the loss stays: the next create calls no host function");
   contract();
   radv_wddm2_deferred_finish(ws);
   radv_wddm2_bo_pool_finish(ws);
   free(ws);

   /* The CPU lock fails with a recoverable status, and its cleanup reports a removed device. */
   clear_deferred_env();
   ws = make_ws();
   fail_calls(BC250_HOST_Lock2, 1);
   h.remove_on_destroy = true;
   mark = h.n_ev;
   bo = NULL;
   result = ws->base.buffer_create(&ws->base, 65536, 4096, RADEON_DOMAIN_VRAM, CMD_FLAGS, RADV_BO_PRIORITY_CS, 0,
                                   NULL, &bo);
   no_failures();
   check(result == VK_ERROR_UNKNOWN && !bo && ws->base.device_is_lost(&ws->base) &&
            count_op(mark, BC250_HOST_CreateAllocation2) == 1 && !ws->cs_vram_fallbacks,
         "a removal from the cleanup of a failed lock is latched, with no GTT attempt (result %d, %u creates, "
         "%llu fallbacks, lost %d)",
         result, count_op(mark, BC250_HOST_CreateAllocation2), (unsigned long long)ws->cs_vram_fallbacks,
         (int)ws->base.device_is_lost(&ws->base));
   check(ws->deferred.refused_count == 1 && live(h.allocs, h.n_allocs, false) == 1,
         "the allocation that the cleanup could not destroy stays with the ICD (%u kept)", ws->deferred.refused_count);
   contract();
   radv_wddm2_deferred_finish(ws);
   radv_wddm2_bo_pool_finish(ws);
   free(ws);

   /* The device in its error state, as the CPU lock and as the residency report it. */
   clear_deferred_env();
   ws = make_ws();
   const uint32_t ops[] = {BC250_HOST_Lock2, BC250_HOST_MakeResident};
   for (unsigned i = 0; i < ARRAY_SIZE(ops); i++) {
      fail_calls(ops[i], 1);
      h.fail_status = STATUS_GRAPHICS_GPU_EXCEPTION_ON_DEVICE;
      mark = h.n_ev;
      bo = NULL;
      result = ws->base.buffer_create(&ws->base, 65536, 4096, RADEON_DOMAIN_VRAM, CMD_FLAGS, RADV_BO_PRIORITY_CS, 0,
                                      NULL, &bo);
      no_failures();
      check(result == VK_ERROR_OUT_OF_DEVICE_MEMORY && !bo && !ws->base.device_is_lost(&ws->base) &&
               count_op(mark, BC250_HOST_CreateAllocation2) == 1 && !ws->cs_vram_fallbacks &&
               !live(h.allocs, h.n_allocs, false),
            "op %u: the error state keeps the allocation result, with no GTT attempt (result %d, %u creates, "
            "%llu fallbacks)",
            ops[i], result, count_op(mark, BC250_HOST_CreateAllocation2), (unsigned long long)ws->cs_vram_fallbacks);
   }

   /* The host reports the device lost, and the allocation is refused with a recoverable status. */
   h.status = -1;
   fail_calls(BC250_HOST_CreateAllocation2, 1);
   mark = h.n_ev;
   bo = NULL;
   result = ws->base.buffer_create(&ws->base, 65536, 4096, RADEON_DOMAIN_VRAM, CMD_FLAGS, RADV_BO_PRIORITY_CS, 0,
                                   NULL, &bo);
   no_failures();
   h.status = 0;
   check(result == VK_ERROR_OUT_OF_DEVICE_MEMORY && !bo && count_op(mark, BC250_HOST_CreateAllocation2) == 1 &&
            count_op(mark, BC250_HOST_CHECK_STATUS) == 1 && !ws->cs_vram_fallbacks,
         "a device the host reports lost gets no GTT attempt (result %d, %u creates, %llu fallbacks)", result,
         count_op(mark, BC250_HOST_CreateAllocation2), (unsigned long long)ws->cs_vram_fallbacks);

   /* The control: a recoverable Lock2 status still gets its GTT attempt. */
   fail_calls(BC250_HOST_Lock2, 1);
   h.fail_status = STATUS_NO_MEMORY;
   mark = h.n_ev;
   bo = NULL;
   result = ws->base.buffer_create(&ws->base, 65536, 4096, RADEON_DOMAIN_VRAM, CMD_FLAGS, RADV_BO_PRIORITY_CS, 0,
                                   NULL, &bo);
   no_failures();
   check(result == VK_SUCCESS && bo && bo->initial_domain == RADEON_DOMAIN_GTT &&
            count_op(mark, BC250_HOST_CreateAllocation2) == 2 && ws->cs_vram_fallbacks == 1 &&
            !ws->base.device_is_lost(&ws->base),
         "a recoverable Lock2 status still gets the GTT BO (result %d)", result);
   if (bo)
      ws->base.buffer_destroy(&ws->base, bo);
   check(!live(h.allocs, h.n_allocs, false), "no allocation left");
   contract();
   radv_wddm2_deferred_finish(ws);
   radv_wddm2_bo_pool_finish(ws);
   free(ws);
}

/* BD-226: a failed VRAM command stream BO whose cleanup is refused, while deferred destruction holds a BO whose
 * work has not retired. The failure is the VA map or the residency of the create, or the CPU lock after it. The
 * request is not asked again in either domain: no CPU wait for the held BO and no second allocation, also after
 * the held BO's work retires. The refused allocation stays with the ICD, charged, on the refused list. When the
 * retry interval passes, the drain destroys it with one successful DestroyAllocation2, its struct goes to the
 * pool once, and teardown destroys nothing twice. */
static unsigned
pool_entries(struct radv_wddm2_winsys *ws, const struct radv_wddm2_bo *bo)
{
   unsigned n = 0;
   list_for_each_entry (struct radv_wddm2_bo, b, &ws->deferred.pool, pool_link)
      n += b == bo;
   return n;
}

static unsigned
destroys_of(unsigned from, uint32_t handle)
{
   unsigned n = 0;
   for (unsigned i = from; i < h.n_ev; i++)
      n += h.ev[i].op == BC250_HOST_DestroyAllocation2 && h.ev[i].value == handle;
   return n;
}

static void
test_cs_vram_cleanup_held(void)
{
   static const struct {
      uint32_t op;
      const char *name;
   } steps[] = {
      {BC250_HOST_MapGpuVirtualAddress, "VA map"},
      {BC250_HOST_MakeResident, "residency"},
      {BC250_HOST_Lock2, "CPU lock"},
   };
   void *const cookie = (void *)(uintptr_t)0xA0;

   for (unsigned s = 0; s < ARRAY_SIZE(steps); s++) {
      clear_deferred_env();
      struct radv_wddm2_winsys *ws = make_ws();
      struct radeon_winsys_ctx *a = new_ctx(ws);
      bind(ws, a, cookie);
      const uint32_t a_progress = gfx(a)->bc250_progress.handle;
      struct radeon_winsys_bo *b0 = sized_bo(ws, 65536, HELD_FLAGS, 0);
      const uint32_t b0_h = b0->handle;
      submit_one(ws, a); /* A's 1 */
      ws->base.buffer_destroy(&ws->base, b0);
      check(ws->deferred.count == 1 && alloc_live(b0_h), "%s: a BO is held behind A's 1", steps[s].name);

      const uint64_t vram = ws->allocated_vram + ws->allocated_vram_vis;
      const unsigned start = h.n_ev;
      fail_calls(steps[s].op, 1);
      h.refuse_destroy = 1;
      struct radeon_winsys_bo *bo = NULL;
      VkResult result = ws->base.buffer_create(&ws->base, 65536, 4096, RADEON_DOMAIN_VRAM, CMD_FLAGS,
                                               RADV_BO_PRIORITY_CS, 0, NULL, &bo);
      no_failures();
      const int c1 = find_op(start, BC250_HOST_CreateAllocation2, 0);
      const uint32_t failed_h = c1 >= 0 ? (uint32_t)h.ev[c1].value : 0;
      check(result == VK_ERROR_OUT_OF_DEVICE_MEMORY && !bo && count_op(start, BC250_HOST_CreateAllocation2) == 1 &&
               !ws->cs_vram_fallbacks,
            "%s and a refused cleanup: one allocation, none again in either domain (result %d, %u creates, "
            "%llu fallbacks)",
            steps[s].name, result, count_op(start, BC250_HOST_CreateAllocation2),
            (unsigned long long)ws->cs_vram_fallbacks);
      check(find_op(start, BC250_HOST_WaitForSynchronizationObjectFromCpu, a_progress) < 0 && alloc_live(b0_h) &&
               ws->deferred.count == 1 && !ws->deferred.oom_waits && !ws->deferred.retries,
            "%s: no CPU wait for the held BO, which stays held (%u held, %llu waits)", steps[s].name,
            ws->deferred.count, (unsigned long long)ws->deferred.oom_waits);
      struct radv_wddm2_bo *kept = ws->deferred.refused_count
                                      ? list_last_entry(&ws->deferred.refused, struct radv_wddm2_bo, pool_link)
                                      : NULL;
      check(failed_h && alloc_live(failed_h) && kept && kept->base.handle == failed_h &&
               ws->deferred.refused_count == 1 && ws->deferred.refused_bytes == 65536 &&
               ws->allocated_vram + ws->allocated_vram_vis == vram + 65536 && !pool_entries(ws, kept),
            "%s: the failed attempt keeps its record, kept and charged (%u kept, %llu bytes)", steps[s].name,
            ws->deferred.refused_count, (unsigned long long)ws->deferred.refused_bytes);

      retire(a_progress, 1);
      unsigned mark = h.n_ev;
      radv_wddm2_deferred_drain(ws);
      check(!alloc_live(b0_h) && !ws->deferred.count && alloc_live(failed_h) && !destroys_of(mark, failed_h) &&
               !count_op(mark, BC250_HOST_CreateAllocation2),
            "%s: A's 1 retires; the held BO goes, nothing is created, the refused one waits for its interval",
            steps[s].name);
      ws->deferred.refused_next_ns = 0;
      mark = h.n_ev;
      radv_wddm2_deferred_drain(ws);
      check(!alloc_live(failed_h) && destroys_of(start, failed_h) == 1 &&
               count_op(mark, BC250_HOST_DestroyAllocation2) == 1 && !count_op(mark, BC250_HOST_CreateAllocation2) &&
               !ws->deferred.refused_count && !ws->deferred.refused_bytes && ws->deferred.refused_retries == 1 &&
               ws->allocated_vram + ws->allocated_vram_vis == vram && pool_entries(ws, kept) == 1,
            "%s: one successful destroy of the refused allocation, its struct pooled once, its bytes gone",
            steps[s].name);

      mark = h.n_ev;
      bo = NULL;
      result = ws->base.buffer_create(&ws->base, 65536, 4096, RADEON_DOMAIN_VRAM, CMD_FLAGS, RADV_BO_PRIORITY_CS, 0,
                                      NULL, &bo);
      check(result == VK_SUCCESS && bo && bo->initial_domain == RADEON_DOMAIN_VRAM &&
               count_op(mark, BC250_HOST_CreateAllocation2) == 1,
            "%s: the next command stream BO is created in VRAM", steps[s].name);
      if (bo)
         ws->base.buffer_destroy(&ws->base, bo);
      check(unbind(ws, a, cookie) == VK_SUCCESS, "the queue unbinds");
      ws->base.ctx_destroy(a);
      radv_wddm2_deferred_finish(ws);
      check(!live(h.allocs, h.n_allocs, false) && destroys_of(start, failed_h) == 1 && pool_entries(ws, kept) == 1,
            "%s: after teardown no allocation is left and nothing was destroyed twice", steps[s].name);
      contract();
      radv_wddm2_bo_pool_finish(ws);
      free(ws);
   }
}

/* BD-226: the IB path of a command stream (cs_create, radv_winsys_cs_bo_create). With the budget headroom the
 * IB of a primary stream is placed in VRAM and locked once. A secondary stream that cannot always use IB2 keeps
 * GTT without RADEON_FLAG_GTT_WC (avoid_vram), whatever the budget says. A recoverable residency failure gives
 * the stream a GTT IB; a removal from the CPU lock fails the stream and latches the loss. */
static struct radeon_winsys_bo *
cs_ib(struct ac_cmdbuf *cs)
{
   return ((struct radv_winsys_cs *)cs)->ib_buffer;
}

static void
test_cs_vram_caller(void)
{
   clear_ib_env();
   clear_deferred_env();
   struct radv_wddm2_winsys *ws = make_ib_ws();
   ws->gpu_info.gfx_level = GFX10;
   ws->gpu_info.all_vram_visible = true;
   memset(&local_query, 0, sizeof(local_query));
   local_query.ok = true;
   local_query.budget = 8ull << 30;
   local_query.usage = 1ull << 30;

   unsigned mark = h.n_ev;
   struct ac_cmdbuf *cs = ws->base.cs_create(&ws->base, AMD_IP_GFX, false);
   check(cs && cs_ib(cs) && cs_ib(cs)->initial_domain == RADEON_DOMAIN_VRAM && count_op(mark, BC250_HOST_Lock2) == 1 &&
            ((struct radv_winsys_cs *)cs)->ib_mapped,
         "a primary stream's IB is placed in VRAM and locked once");
   if (cs)
      ws->base.cs_destroy(cs);

   /* A secondary stream on a queue without IB2: GTT and no write combining, as before. */
   mark = h.n_ev;
   cs = ws->base.cs_create(&ws->base, AMD_IP_COMPUTE, true);
   check(cs && cs_ib(cs) && cs_ib(cs)->initial_domain == RADEON_DOMAIN_GTT &&
            !(radv_wddm2_bo(cs_ib(cs))->flags & RADEON_FLAG_GTT_WC) && !ws->cs_vram_fallbacks,
         "a compute secondary stream keeps a GTT IB without write combining (avoid_vram)");
   if (cs)
      ws->base.cs_destroy(cs);
   /* Under uncapped multi-IB BC2S, primary compute CS uses VRAM + GTT_WC while secondary compute CS
    * stays in cached WB GTT (no IB2 on compute). */
   ws->bc250_multi_ib_submit = true;
   ws->bc250_ib_dwords_cap = 0;
   ws->bc250_gather_copy = false;
   cs = ws->base.cs_create(&ws->base, AMD_IP_COMPUTE, false);
   check(cs && cs_ib(cs) && cs_ib(cs)->initial_domain == RADEON_DOMAIN_VRAM &&
            (radv_wddm2_bo(cs_ib(cs))->flags & RADEON_FLAG_GTT_WC) && !ws->cs_vram_fallbacks,
         "a primary compute stream uses VRAM + WC under uncapped multi-IB BC2S");
   if (cs)
      ws->base.cs_destroy(cs);
   cs = ws->base.cs_create(&ws->base, AMD_IP_COMPUTE, true);
   check(cs && cs_ib(cs) && cs_ib(cs)->initial_domain == RADEON_DOMAIN_GTT &&
            !(radv_wddm2_bo(cs_ib(cs))->flags & RADEON_FLAG_GTT_WC) && !ws->cs_vram_fallbacks,
         "a secondary compute stream stays in cached WB GTT even under uncapped multi-IB BC2S");
   if (cs)
      ws->base.cs_destroy(cs);
   ws->bc250_multi_ib_submit = false;
   ws->gpu_info.gfx_level = GFX7;
   cs = ws->base.cs_create(&ws->base, AMD_IP_GFX, true);
   check(cs && cs_ib(cs) && cs_ib(cs)->initial_domain == RADEON_DOMAIN_GTT &&
            !(radv_wddm2_bo(cs_ib(cs))->flags & RADEON_FLAG_GTT_WC),
         "a graphics secondary stream before GFX8 keeps a GTT IB (avoid_vram)");
   if (cs)
      ws->base.cs_destroy(cs);
   ws->gpu_info.gfx_level = GFX10;
   cs = ws->base.cs_create(&ws->base, AMD_IP_GFX, true);
   check(cs && cs_ib(cs) && cs_ib(cs)->initial_domain == RADEON_DOMAIN_VRAM,
         "a graphics secondary stream that can use IB2 follows the placement");
   if (cs)
      ws->base.cs_destroy(cs);

   /* A recoverable residency failure on a fresh allocation: purge & pause BO cache so
    * CreateAllocation2/MakeResident/Lock2 failure paths are exercised directly. */
   radv_wddm2_deferred_finish(ws);
   p_atomic_set(&ws->bo_cache.disabled, 1);
   fail_calls(BC250_HOST_MakeResident, 1);
   mark = h.n_ev;
   cs = ws->base.cs_create(&ws->base, AMD_IP_GFX, false);
   no_failures();
   check(cs && cs_ib(cs) && cs_ib(cs)->initial_domain == RADEON_DOMAIN_GTT && ws->cs_vram_fallbacks == 1 &&
            count_op(mark, BC250_HOST_CreateAllocation2) == 2 && ((struct radv_winsys_cs *)cs)->ib_mapped,
         "a refused VRAM residency gives the stream a mapped GTT IB (%llu fallbacks)",
         (unsigned long long)ws->cs_vram_fallbacks);
   if (cs)
      ws->base.cs_destroy(cs);

   /* The CPU lock reports a removed device: the stream fails, the loss is latched, nothing is retried. */
   fail_calls(BC250_HOST_Lock2, 1);
   h.fail_status = STATUS_DEVICE_REMOVED;
   mark = h.n_ev;
   cs = ws->base.cs_create(&ws->base, AMD_IP_GFX, false);
   no_failures();
   check(!cs && ws->base.device_is_lost(&ws->base) && count_op(mark, BC250_HOST_CreateAllocation2) == 1 &&
            ws->cs_vram_fallbacks == 1,
         "a removal from the IB's CPU lock fails the stream, latched, with no GTT attempt (%u creates)",
         count_op(mark, BC250_HOST_CreateAllocation2));
   if (cs)
      ws->base.cs_destroy(cs);
   check(!live(h.allocs, h.n_allocs, false), "no allocation left");
   memset(&local_query, 0, sizeof(local_query));
   contract();
   radv_wddm2_deferred_finish(ws);
   radv_wddm2_bo_pool_finish(ws);
   free(ws);
}

/* BD-226: radv_wddm2_cs_domain asks the local budget only when all VRAM is CPU-visible, keeps its answer for
 * RADV_WDDM2_CS_DOMAIN_RECHECK_NS, and answers GTT when the query fails or the reserve is not left. */
static void
test_cs_domain(void)
{
   clear_deferred_env();
   struct radv_wddm2_winsys *ws = make_ws();
   memset(&local_query, 0, sizeof(local_query));

   ws->gpu_info.all_vram_visible = false;
   local_query.ok = true;
   local_query.budget = 8ull << 30;
   local_query.usage = 1ull << 30;
   check(ws->base.cs_domain(&ws->base) == RADEON_DOMAIN_GTT && !local_query.calls,
         "part of the VRAM invisible to the CPU: GTT, no budget query");

   ws->gpu_info.all_vram_visible = true;
   check(ws->base.cs_domain(&ws->base) == RADEON_DOMAIN_VRAM && local_query.calls == 1,
         "room below the budget: VRAM");
   local_query.usage = 8ull << 30;
   check(ws->base.cs_domain(&ws->base) == RADEON_DOMAIN_VRAM && local_query.calls == 1,
         "the answer is kept inside the recheck interval");

   p_atomic_set(&ws->cs_domain_checked_ns, 0);
   check(ws->base.cs_domain(&ws->base) == RADEON_DOMAIN_GTT && local_query.calls == 2,
         "the reserve not left: GTT");
   p_atomic_set(&ws->cs_domain_checked_ns, 0);
   local_query.ok = false;
   local_query.usage = 0;
   check(ws->base.cs_domain(&ws->base) == RADEON_DOMAIN_GTT && local_query.calls == 3, "a failed query: GTT");

   memset(&local_query, 0, sizeof(local_query));
   contract();
   radv_wddm2_deferred_finish(ws);
   radv_wddm2_bo_pool_finish(ws);
   free(ws);
}

static void
test_cs_needs_cpu_read(void)
{
   clear_deferred_env();
   struct radv_wddm2_winsys *ws = make_ws();
   check(ws->base.cs_needs_cpu_read != NULL, "cs_needs_cpu_read hook is populated");
   check(!ws->base.cs_needs_cpu_read(&ws->base, AMD_IP_GFX, false),
         "primary GFX CS stays in BD-226 VRAM/USWC when gather_copy is off");
   ws->bc250_multi_ib_submit = true;
   ws->bc250_ib_dwords_cap = 0;
   check(!ws->base.cs_needs_cpu_read(&ws->base, AMD_IP_COMPUTE, false),
         "primary COMPUTE CS stays in fast cs_domain VRAM under uncapped multi-IB BC2S");
   check(!ws->base.cs_needs_cpu_read(&ws->base, AMD_IP_COMPUTE, true),
         "secondary COMPUTE CS hook returns false under uncapped multi-IB (avoid_vram guards GTT)");
   ws->bc250_gather_copy = true;
   check(ws->base.cs_needs_cpu_read(&ws->base, AMD_IP_COMPUTE, false),
         "primary COMPUTE CS forces cached WB GTT when bc250_gather_copy is on even with multi-IB");
   check(ws->base.cs_needs_cpu_read(&ws->base, AMD_IP_GFX, false),
         "primary GFX CS avoids USWC readback when bc250_gather_copy is on");
   ws->bc250_gather_copy = false;
   ws->bc250_ib_dwords_cap = 4096;
   check(ws->base.cs_needs_cpu_read(&ws->base, AMD_IP_COMPUTE, false),
         "primary COMPUTE CS uses cached WB GTT when bc250_ib_dwords_cap is active");
   ws->bc250_ib_dwords_cap = 0;
   ws->bc250_multi_ib_submit = false;
   check(ws->base.cs_needs_cpu_read(&ws->base, AMD_IP_COMPUTE, false),
         "legacy single-IB COMPUTE CS avoids USWC readback via cached WB GTT");
   ws->bc250_gather_copy = true;
   ws->bc250 = false;
   check(!ws->base.cs_needs_cpu_read(&ws->base, AMD_IP_COMPUTE, false),
         "non-bc250 winsys does not force cached GTT");
   contract();
   radv_wddm2_deferred_finish(ws);
   radv_wddm2_bo_pool_finish(ws);
   free(ws);
}

static void
test_async_paging_fence(void)
{
   void *const cookie = (void *)(uintptr_t)0xA1;
   clear_deferred_env();
   struct radv_wddm2_winsys *ws = make_ws();
   volatile uint64_t paging_completed = 0;
   ws->paging_fence_cpu_va = &paging_completed;
   struct radeon_winsys_ctx *ctx = new_ctx(ws);
   bind(ws, ctx, cookie);

   /* Creating a BO with a pending paging fence must NOT block CPU on WaitForSynchronizationObjectFromCpu. */
   h.paging_fence_value = 7;
   const unsigned m0 = h.n_ev;
   struct radeon_winsys_bo *bo = sized_bo(ws, 65536, RADEON_FLAG_NO_CPU_ACCESS, 0);
   check(count_op(m0, BC250_HOST_WaitForSynchronizationObjectFromCpu) == 0,
         "BO create defers pending paging fence off CPU");
   check(p_atomic_read(&ws->paging_fence_target) == 7, "winsys tracks pending paging fence target 7");

   /* First submit while paging_completed < 7 emits ONE GPU wait on PAGING_FENCE_H == 7 before SubmitCommand. */
   const unsigned m1 = h.n_ev;
   check(submit_one(ws, ctx) == VK_SUCCESS, "first submit orders behind paging fence");
   const int w1 = find_naming(m1, BC250_HOST_WaitForSynchronizationObjectFromGpu, PAGING_FENCE_H);
   const int s1 = find_op(m1, BC250_HOST_SubmitCommand, 0);
   check(w1 >= 0 && w1 < s1 && event_names(w1, PAGING_FENCE_H, 7),
         "first submit waits on PAGING_FENCE_H=7 on GPU before SubmitCommand");

   /* Second submit with no newer paging fence skips the GPU wait entirely. */
   const unsigned m2 = h.n_ev;
   check(submit_one(ws, ctx) == VK_SUCCESS, "second submit succeeds");
   check(find_naming(m2, BC250_HOST_WaitForSynchronizationObjectFromGpu, PAGING_FENCE_H) < 0,
         "second submit skips redundant GPU paging wait");

   /* New BO with fence 11, then CPU VA advances to 11 before submit: zero GPU wait emitted! */
   h.paging_fence_value = 11;
   struct radeon_winsys_bo *bo2 = sized_bo(ws, 65536, RADEON_FLAG_CPU_ACCESS, 0);
   paging_completed = 11;
   const unsigned m3 = h.n_ev;
   check(submit_one(ws, ctx) == VK_SUCCESS, "submit after CPU VA retired skips GPU wait");
   check(find_naming(m3, BC250_HOST_WaitForSynchronizationObjectFromGpu, PAGING_FENCE_H) < 0,
         "retired paging fence CPU VA avoids GPU wait kernel call");

   /* CPU Lock2 on a BO whose paging fence is NOT yet retired waits on CPU before Lock2. */
   h.paging_fence_value = 15;
   struct radeon_winsys_bo *bo3 = sized_bo(ws, 65536, RADEON_FLAG_CPU_ACCESS, 0);
   const unsigned m4 = h.n_ev;
   void *ptr = ws->base.buffer_map(&ws->base, bo3, false, NULL);
   check(ptr != NULL, "Lock2 succeeds after CPU paging wait");
   const int cpuw = find_op(m4, BC250_HOST_WaitForSynchronizationObjectFromCpu, 0);
   const int lockop = find_op(m4, BC250_HOST_Lock2, 0);
   check(cpuw >= 0 && lockop > cpuw, "Lock2 waits on pending paging fence on CPU before Lock2");
   ws->base.buffer_unmap(&ws->base, bo3, false);

   h.paging_fence_value = 0;
   paging_completed = 15;
   ws->base.buffer_destroy(&ws->base, bo3);
   ws->base.buffer_destroy(&ws->base, bo2);
   ws->base.buffer_destroy(&ws->base, bo);
   check(unbind(ws, ctx, cookie) == VK_SUCCESS, "unbind cleanly");
   ws->base.ctx_destroy(ctx);
   radv_wddm2_deferred_finish(ws);
   radv_wddm2_bo_pool_finish(ws);
   contract();
   free(ws);
}

static void
test_deferred_removed(void)
{
   void *const cookie = (void *)(uintptr_t)0xA0;
   clear_deferred_env();
   struct radv_wddm2_winsys *ws = make_ws();
   struct radeon_winsys_ctx *a = new_ctx(ws);
   bind(ws, a, cookie);
   struct radeon_winsys_bo *held = sized_bo(ws, 65536, HELD_FLAGS, 0);
   submit_one(ws, a);
   ws->base.buffer_destroy(&ws->base, held);
   check(ws->deferred.count == 1, "one unretired BO held before allocation");
   fail_calls(BC250_HOST_CreateAllocation2, 1);
   h.fail_status = STATUS_DEVICE_REMOVED;
   unsigned mark = h.n_ev;
   struct radeon_winsys_bo *bo = NULL;
   VkResult result = ws->base.buffer_create(&ws->base, 4096, 4096,
      RADEON_DOMAIN_GTT, PLAIN_FLAGS, 0, 0, NULL, &bo);
   no_failures();
   check(result == VK_ERROR_UNKNOWN && !bo && ws->base.device_is_lost(&ws->base),
         "removal is a terminal create error, with loss preserved");
   check(count_op(mark, BC250_HOST_CreateAllocation2) == 1 &&
            !count_op(mark, BC250_HOST_WaitForSynchronizationObjectFromCpu) &&
            !ws->deferred.retries && !ws->deferred.oom_waits && ws->deferred.count == 1,
         "removed device does not wait, retry or retire the held BO");
   mark = h.n_ev;
   result = ws->base.buffer_create(&ws->base, 4096, 4096,
      RADEON_DOMAIN_GTT, PLAIN_FLAGS, 0, 0, NULL, &bo);
   check(result == VK_ERROR_UNKNOWN && !bo && h.n_ev == mark,
         "later allocation cannot clear the first loss or call KMT");
   retire(gfx(a)->bc250_progress.handle, 1);
   radv_wddm2_deferred_drain(ws);
   check(unbind(ws, a, cookie) == VK_SUCCESS, "teardown can still unbind");
   ws->base.ctx_destroy(a);
   check(!live(h.allocs, h.n_allocs, false), "the held allocation is released after actual retirement");
   contract();
   struct radv_wddm2_winsys *other = make_ws();
   check(ws->base.device_is_lost(&ws->base) && !other->base.device_is_lost(&other->base),
         "loss belongs to one winsys, not a process-global state");
   radv_wddm2_deferred_finish(ws);
   radv_wddm2_bo_pool_finish(ws);
   free(ws);
   radv_wddm2_deferred_finish(other);
   radv_wddm2_bo_pool_finish(other);
   free(other);
}

static void
test_deferred_teardown(void)
{
   void *const cookie_a = (void *)(uintptr_t)0xA0, *const cookie_b = (void *)(uintptr_t)0xB0;
   clear_deferred_env();
   struct radv_wddm2_winsys *ws = make_ws();
   struct radeon_winsys_ctx *a = new_ctx(ws), *b = new_ctx(ws);
   bind(ws, a, cookie_a);
   bind(ws, b, cookie_b);
   const uint32_t a_progress = gfx(a)->bc250_progress.handle, b_progress = gfx(b)->bc250_progress.handle;
   struct radeon_winsys_bo *t1 = held_bo(ws), *t2 = held_bo(ws), *t3 = held_bo(ws);
   const uint32_t t1_h = t1->handle, t2_h = t2->handle, t3_h = t3->handle;
   submit_one(ws, a); /* A's 1 */
   submit_one(ws, b); /* B's 1 */
   ws->base.buffer_destroy(&ws->base, t1);
   submit_one(ws, a); /* A's 2 */
   ws->base.buffer_destroy(&ws->base, t2);
   check(ws->deferred.count == 2, "two BOs held: behind A's 1 and B's 1, and behind A's 2 and B's 1");

   long lm = log_mark();
   unsigned mark = h.n_ev;
   radv_wddm2_deferred_finish(ws);
   const int wa1 = find_op(mark, BC250_HOST_WaitForSynchronizationObjectFromCpu, a_progress);
   const int wb1 = find_op(mark, BC250_HOST_WaitForSynchronizationObjectFromCpu, b_progress);
   const int wa2 = wa1 >= 0 ? find_op(wa1 + 1, BC250_HOST_WaitForSynchronizationObjectFromCpu, a_progress) : -1;
   check(cpu_wait_is(wa1, a_progress, 1) && cpu_wait_is(wb1, b_progress, 1) && cpu_wait_is(wa2, a_progress, 2) &&
            count_op(mark, BC250_HOST_WaitForSynchronizationObjectFromCpu) == 3,
         "teardown CPU-waits for A's 1 and B's 1 (the oldest), then A's 2");
   check(!alloc_live(t1_h) && !alloc_live(t2_h) && find_destroy(mark, t1_h) < wa2 && wa2 < find_destroy(mark, t2_h) &&
            !ws->deferred.count && !ws->deferred.leaked_ranges,
         "each released after its wait, no range leaked");
   char line[4096];
   check_log(log_lines(lm, "summary: 2 BOs held", line, sizeof(line)) == 1 && has(line, "teardown: 2 CPU waits"),
             "the summary line: %.200s", line);
   check_log(log_lines(lm, "witness finish destroys=2 ", line, sizeof(line)) == 1, "the witness's finish line: %.200s",
             line);

   /* R5: a failed wait is not proof, at teardown no more than anywhere else (owner criterion 2). The
    * allocation still goes to the OS, which defers its destruction; the range that was never proved idle
    * is leaked and counted instead of being freed under work that may still run. */
   submit_one(ws, a); /* A's 3 */
   ws->base.buffer_destroy(&ws->base, t3);
   lm = log_mark();
   mark = h.n_ev;
   fail_calls(BC250_HOST_WaitForSynchronizationObjectFromCpu, 1);
   radv_wddm2_deferred_finish(ws);
   no_failures();
   check(!alloc_live(t3_h) && find_destroy(mark, t3_h) >= 0 && !ws->deferred.count &&
            ws->deferred.leaked_ranges == 1 && ws->deferred.leaked_va_bytes == 4096 &&
            !count_op(mark, BC250_HOST_FreeGpuVirtualAddress),
         "a failed teardown wait: the allocation goes, the range is leaked, not freed (%llu ranges)",
         (unsigned long long)ws->deferred.leaked_ranges);
   check_log(log_lines(lm, "still held after 0 CPU waits", line, sizeof(line)) == 1 && has(line, "a wait failed") &&
                has(line, "leaked, not freed"),
             "and logged: %.200s", line);
   retire(a_progress, 3);
   check(unbind(ws, a, cookie_a) == VK_SUCCESS && unbind(ws, b, cookie_b) == VK_SUCCESS, "both queues unbind");
   ws->base.ctx_destroy(a);
   ws->base.ctx_destroy(b);
   check(!live(h.allocs, h.n_allocs, false) && !live(h.syncs, h.n_syncs, false), "nothing left");
   contract();
}

static void
test_deferred_witness(void)
{
   LAB_FLAVOUR_ONLY();
   void *const cookie_a = (void *)(uintptr_t)0xA0, *const cookie_b = (void *)(uintptr_t)0xB0;
   clear_ib_env();
   clear_deferred_env();
   struct radv_wddm2_winsys *ws = make_ib_ws();
   check(ws->deferred.enabled && ws->deferred.witness, "deferred destruction and its witness are on by default");
   struct radeon_winsys_ctx *a = new_ctx(ws), *b = new_ctx(ws);
   bind(ws, a, cookie_a);
   struct radv_wddm2_queue *qa = gfx(a);
   const uint32_t a_progress = qa->bc250_progress.handle, serial_a = qa->bc250_tracker->serial;

   struct radeon_winsys_bo *up = sized_bo(ws, 65536, UPLOAD_FLAGS, RADV_BO_PRIORITY_UPLOAD_BUFFER);
   struct radeon_winsys_bo *app = sized_bo(ws, 4096, PLAIN_FLAGS, 5);
   struct radeon_winsys_bo *query = sized_bo(ws, 4096, PLAIN_FLAGS, RADV_BO_PRIORITY_QUERY_POOL);
   struct radeon_winsys_bo *unnamed = sized_bo(ws, 4096, PLAIN_FLAGS, 7);
   struct radeon_winsys_bo *cmd = sized_bo(ws, 4096, CMD_FLAGS, RADV_BO_PRIORITY_CS);
   const uint32_t up_h = up->handle, app_h = app->handle;
   struct fake_cs f;
   struct ac_cmdbuf *cs = fake_cs(&f, cmd, cmd->va, 8);
   f.buffers = _mesa_pointer_set_create(NULL);
   _mesa_set_add(f.buffers, up);
   _mesa_set_add(f.buffers, app);
   _mesa_set_add(f.buffers, query);
   check(submit(ws, a, 1, &cs, 0, NULL, 0, NULL) == VK_SUCCESS, "A submits a stream that names three BOs; progress 1");
   check(radv_wddm2_bo(up)->last_use_serial == serial_a && radv_wddm2_bo(up)->last_use_value == 1 &&
            radv_wddm2_bo(cmd)->last_use_serial == serial_a && !radv_wddm2_bo(unnamed)->last_use_serial,
         "the submission stamps the BOs of the set and the command BO with A and progress 1, no other");

   long lm = log_mark();
   ws->base.buffer_destroy(&ws->base, up);
   char line[4096];
   /* R1: an ordinary BO is released at its destroy, so it is not held and its allocation is gone, while
    * the witness still reports it destroyed in flight. That is what the witness is for: it needs no
    * fault and no hold to say that the driver gave a BO back while its work was still running. */
   check(ws->deferred.in_flight[C_CPU_UPLOAD] == 1 && ws->deferred.in_flight_32bit == 1 &&
            !ws->deferred.held_by_class[C_CPU_UPLOAD] && !alloc_live(up_h),
         "the upload BO is destroyed in flight: counted as cpu-upload and 32-bit, and released at once");
   check(log_lines(lm, "witness in flight #1 ", line, sizeof(line)) == 1 && has(line, "class=cpu-upload size=65536 ") &&
            has(line, "flags=0x143(GTT_WC|CPU_ACCESS|NO_INTERPROCESS_SHARING|32BIT)") && has(line, "prio=30 ") &&
            has(line, "32bit=yes ") && has(line, "last_use=1 completed=0 published=1 held=no ") &&
            /* The module name is the harness's: build-radv-queue-tests.ps1 links queue-test.exe. */
            has(line, ".exe+0x"),
         "its line names the class, size, flags, priority, the values and the destroy stack: %.200s", line);

   ws->base.buffer_destroy(&ws->base, unnamed);
   check(ws->deferred.in_flight_total == 1 && !ws->deferred.held_by_class[C_APPLICATION] &&
            ws->deferred.destroys[C_APPLICATION] == 1 && !ws->deferred.in_flight[C_APPLICATION],
         "a BO no submission named: released although A is busy, and not in flight");
   ws->base.buffer_destroy(&ws->base, cmd);
   check(ws->deferred.in_flight[C_COMMAND_STREAM] == 1, "the command BO the IB1 runs: in flight, command-stream");

   retire(a_progress, 1);
   unsigned mark = h.n_ev;
   ws->base.buffer_destroy(&ws->base, app);
   check(!alloc_live(app_h) && find_destroy(mark, app_h) >= 0 && ws->deferred.in_flight_total == 2 &&
            ws->deferred.destroys[C_APPLICATION] == 2,
         "once A's 1 retired a named BO is not in flight, and nothing holds it");

   /* The last submission names the queue: query, named on A's 1 (retired), then on B's 1. */
   bind(ws, b, cookie_b);
   struct radv_wddm2_queue *qb = gfx(b);
   struct fake_cs fq;
   struct ac_cmdbuf *qcs = fake_cs(&fq, NULL, 0x100000, 8);
   fq.buffers = _mesa_pointer_set_create(NULL);
   _mesa_set_add(fq.buffers, query);
   check(submit(ws, b, 1, &qcs, 0, NULL, 0, NULL) == VK_SUCCESS, "B submits a stream that names the query BO");
   lm = log_mark();
   ws->base.buffer_destroy(&ws->base, query);
   char context[32];
   snprintf(context, sizeof(context), "context=0x%x ", qb->context_h);
   check(ws->deferred.in_flight[C_QUERY_POOL] == 1 && log_lines(lm, "witness in flight #3 ", line, sizeof(line)) == 1 &&
            has(line, "class=query-pool ") && has(line, context) && has(line, "held=no "),
         "in flight on B, its last queue: %.160s", line);

   /* A stale name: a submission that names a destroyed BO (released: its struct waits in the pool). */
   struct fake_cs fs;
   struct ac_cmdbuf *scs = fake_cs(&fs, NULL, 0x100000, 8);
   fs.buffers = _mesa_pointer_set_create(NULL);
   _mesa_set_add(fs.buffers, up);
   lm = log_mark();
   check(submit(ws, a, 1, &scs, 0, NULL, 0, NULL) == VK_SUCCESS, "A submits a stream that still names the upload BO");
   check(ws->deferred.stale_names == 1 && log_lines(lm, "witness stale name: ", line, sizeof(line)) == 1 &&
            has(line, "names 1 destroyed BOs (1 so far)") && has(line, "class=cpu-upload size=65536 "),
         "counted and logged: %.160s", line);

   /* A secondary's BOs, its command BO too, reach the primary's set. */
   struct radeon_winsys_bo *sec = sized_bo(ws, 4096, PLAIN_FLAGS, 3);
   struct ac_cmdbuf *parent = ws->base.cs_create(&ws->base, AMD_IP_GFX, false);
   struct ac_cmdbuf *child = ws->base.cs_create(&ws->base, AMD_IP_GFX, true);
   child->reserved_dw = 16;
   for (unsigned i = 0; i < 3; i++)
      child->buf[child->cdw++] = NOP_1DW;
   radv_cs_add_buffer(&ws->base, child, sec);
   ws->base.cs_finalize(child);
   ws->base.cs_execute_secondary(parent, child, true);
   ws->base.cs_finalize(parent);
   struct radeon_winsys_bo *child_ib = radv_winsys_cs(child)->ib_buffers[0].bo;
   check(submit(ws, a, 1, &parent, 0, NULL, 0, NULL) == VK_SUCCESS, "A submits the primary only");
   const uint64_t a_value = qa->bc250_progress.wait_value;
   check(radv_wddm2_bo(sec)->last_use_serial == serial_a && radv_wddm2_bo(sec)->last_use_value == a_value &&
            child_ib && radv_wddm2_bo(child_ib)->last_use_value == a_value,
         "the secondary's BO and its command BO carry A's stamp");
   ws->base.buffer_destroy(&ws->base, sec);
   check(ws->deferred.in_flight[C_APPLICATION] == 1, "destroying the secondary's BO counts in flight");
   retire(a_progress, a_value);
   retire(qb->bc250_progress.handle, 1);
   ws->base.cs_destroy(parent);
   ws->base.cs_destroy(child);

   /* Destroyed: up, unnamed, cmd, app, query, sec, and the two streams' command BOs (all retired). */
   lm = log_mark();
   radv_wddm2_deferred_finish(ws);
   /* R1: the held column of every class is zero, because none of these BOs owns a range of its own. The
    * in-flight column is what the witness says, and it is unchanged. */
   check(log_lines(lm, "witness finish destroys=8 ", line, sizeof(line)) == 1 && has(line, " in_flight=4 ") &&
            has(line, " in_flight_32bit=1 ") && has(line, " stale_names=1 ") && has(line, "cpu-upload:1/0/1 ") &&
            has(line, "command-stream:3/0/1 ") && has(line, "query-pool:1/0/1 ") && has(line, "application:3/0/1 "),
         "the finish line: %.400s", line);
   check(unbind(ws, a, cookie_a) == VK_SUCCESS && unbind(ws, b, cookie_b) == VK_SUCCESS, "both queues unbind");
   ws->base.ctx_destroy(a);
   ws->base.ctx_destroy(b);
   _mesa_set_destroy(f.buffers, NULL);
   _mesa_set_destroy(fq.buffers, NULL);
   _mesa_set_destroy(fs.buffers, NULL);
   contract();

   /* Deferred destruction off, the witness on: an in-flight destroy is counted and destroyed at once. */
   _putenv_s("BC250_DEFERRED_DESTROY", "0");
   ws = make_ws();
   clear_deferred_env();
   struct radeon_winsys_ctx *c = new_ctx(ws);
   bind(ws, c, cookie_a);
   check(!ws->deferred.enabled && ws->deferred.witness && gfx(c)->bc250_tracker, "off, the witness still tracks the queue");
   struct radeon_winsys_bo *x = held_bo(ws);
   const uint32_t x_h = x->handle;
   struct fake_cs fx;
   struct ac_cmdbuf *xcs = fake_cs(&fx, NULL, 0x100000, 8);
   fx.buffers = _mesa_pointer_set_create(NULL);
   _mesa_set_add(fx.buffers, x);
   submit(ws, c, 1, &xcs, 0, NULL, 0, NULL);
   lm = log_mark();
   mark = h.n_ev;
   ws->base.buffer_destroy(&ws->base, x);
   check(!alloc_live(x_h) && find_destroy(mark, x_h) >= 0 && ws->deferred.in_flight_total == 1 &&
            !ws->deferred.held_by_class[C_APPLICATION] && log_lines(lm, "held=no ", NULL, 0) == 1,
         "counted in flight, destroyed at once, logged held=no");
   unbind(ws, c, cookie_a);
   ws->base.ctx_destroy(c);
   _mesa_set_destroy(fx.buffers, NULL);
   contract();

   /* Both off: no queue is tracked. */
   _putenv_s("BC250_DEFERRED_DESTROY", "0");
   _putenv_s("BC250_DEFERRED_WITNESS", "0");
   ws = make_ws();
   clear_deferred_env();
   c = new_ctx(ws);
   bind(ws, c, cookie_a);
   check(!ws->deferred.enabled && !ws->deferred.witness && !gfx(c)->bc250_tracker, "both off: no tracker");
   unbind(ws, c, cookie_a);
   ws->base.ctx_destroy(c);
   contract();
}

/* The knobs with no file: the environment alone, and the host's policy over it. */
static void
test_deferred_policy(void)
{
   LAB_FLAVOUR_ONLY();
   char line[4096];
   clear_deferred_env();

   long lm = log_mark();
   struct radv_wddm2_winsys *ws = make_ws();
   check(ws->deferred.enabled && ws->deferred.witness && ws->deferred.cap_bytes == 512ull << 20 &&
            log_lines(lm, "deferred destroy: header version=4 ", line, sizeof(line)) == 1 &&
            has(line, "destroy=on(default) witness=on(default) cap_mb=512(default) ") &&
            has(line, " policy=absent/00 ") &&
            has(line, " summary_s=30(default) coalesce=on(default) gather_slots=16(default) progress_fence=gpu(default)"),
         "no file and no policy: the compiled defaults, and the header says so: %.300s", line);
   check(ws->bc250_gather_slots == 16 && ws->bc250_merge_signals && ws->bc250_drop_waits && ws->bc250_progress_gpu &&
            ws->summary.interval_ns == 30000000000ull && ws->summary.next_ns == ws->summary.start_ns + 30000000000ull,
         "defaults: 16 slots, both coalescings, a summary every 30 s from creation");

   /* The environment, key by key, for a host that named nothing. */
   _putenv_s("BC250_DEFERRED_CAP_MB", "7");
   _putenv_s("BC250_DEFERRED_WITNESS", "0");
   lm = log_mark();
   ws = make_ws();
   check(ws->deferred.cap_bytes == 7ull << 20 && !ws->deferred.witness &&
            log_lines(lm, "cap_mb=7(env)", NULL, 0) == 1 && log_lines(lm, "witness=off(env)", NULL, 0) == 1,
         "the environment sets a knob the host did not name");
   _putenv_s("BC250_DEFERRED_CAP_MB", "lots");
   lm = log_mark();
   ws = make_ws();
   check(ws->deferred.cap_bytes == 512ull << 20 && log_lines(lm, "cap_mb=512(invalid, default)", NULL, 0) == 1,
         "an invalid cap: the default, 512 MiB");
   _putenv_s("BC250_DEFERRED_CAP_MB", "0");
   ws = make_ws();
   check(!ws->deferred.cap_bytes, "BC250_DEFERRED_CAP_MB=0: no cap");
   clear_deferred_env();

   _putenv_s("BC250_GATHER_SLOTS", "4");
   _putenv_s("BC250_SUBMIT_COALESCE", "waits");
   _putenv_s("BC250_DEFERRED_SUMMARY_S", "0");
   lm = log_mark();
   ws = make_ws();
   check(ws->bc250_gather_slots == 4 && !ws->bc250_merge_signals && ws->bc250_drop_waits && !ws->summary.next_ns &&
            log_lines(lm, " summary_s=0(env) coalesce=waits(env) gather_slots=4(env)", NULL, 0) == 1,
         "the environment: 4 slots, waits only, no summary");
   static const char *const bad_slots[] = {"3", "33", "16x", "-4"};
   bool all_default = true;
   for (unsigned i = 0; i < ARRAY_SIZE(bad_slots); i++) {
      _putenv_s("BC250_GATHER_SLOTS", bad_slots[i]);
      lm = log_mark();
      ws = make_ws();
      all_default &= ws->bc250_gather_slots == 16 && log_lines(lm, "gather_slots=16(invalid, default)", NULL, 0) == 1;
   }
   check(all_default, "BC250_GATHER_SLOTS 3, 33, 16x and -4: invalid, 16");
   _putenv_s("BC250_SUBMIT_COALESCE", "yes");
   _putenv_s("BC250_DEFERRED_SUMMARY_S", "soon");
   _putenv_s("BC250_PROGRESS_FENCE", "fast");
   lm = log_mark();
   ws = make_ws();
   check(ws->bc250_merge_signals && ws->bc250_drop_waits && ws->summary.interval_ns == 30000000000ull &&
            ws->bc250_progress_gpu &&
            log_lines(lm, " summary_s=30(invalid, default) coalesce=on(invalid, default)", NULL, 0) == 1 &&
            log_lines(lm, " progress_fence=gpu(invalid, default)", NULL, 0) == 1,
         "an invalid coalescing, period or progress fence: the defaults");
   clear_deferred_env();

   /* A host that names a knob owns it: the environment is not asked, and the header says host. */
   static const struct bc250_host_policy_values named = {
      .present = 1,
      .specified = BC250_HOST_POLICY_HAS_COALESCE | BC250_HOST_POLICY_HAS_GATHER_SLOTS |
                   BC250_HOST_POLICY_HAS_PROGRESS_GPU | BC250_HOST_POLICY_HAS_DEFERRED_DESTROY,
      .coalesce = BC250_HOST_POLICY_COALESCE_SIGNALS,
      .gather_slots = 24,
      .progress_gpu = 0,
      .deferred_destroy = 0,
   };
   _putenv_s("BC250_SUBMIT_COALESCE", "0");
   _putenv_s("BC250_GATHER_SLOTS", "8");
   _putenv_s("BC250_PROGRESS_FENCE", "gpu");
   _putenv_s("BC250_DEFERRED_DESTROY", "1");
   ws_policy = &named;
   lm = log_mark();
   ws = make_ws();
   check(ws->bc250_merge_signals && !ws->bc250_drop_waits && ws->bc250_gather_slots == 24 &&
            !ws->bc250_progress_gpu && !ws->deferred.enabled,
         "the host's four values stand although the environment says otherwise for every one of them");
   check(log_lines(lm, "deferred destroy: header version=4 ", line, sizeof(line)) == 1 &&
            has(line, "destroy=off(host) ") && has(line, " policy=host/0f ") &&
            has(line, " coalesce=signals(host) gather_slots=24(host) progress_fence=kernel(host)"),
         "the header names the host for each: %.300s", line);
   check(ws->deferred.witness && log_lines(lm, "witness=on(default)", NULL, 0) == 1,
         "a knob the host did not name is untouched by the policy");

   /* A host that names nothing (a version 1 policy, or a version 2 with specified 0) leaves the
    * environment in charge, which is what every trial before this change measured. */
   static const struct bc250_host_policy_values silent = {.present = 1};
   ws_policy = &silent;
   lm = log_mark();
   ws = make_ws();
   check(ws->bc250_gather_slots == 8 && !ws->bc250_merge_signals && !ws->bc250_drop_waits &&
            ws->bc250_progress_gpu && ws->deferred.enabled &&
            log_lines(lm, " policy=host/00 ", NULL, 0) == 1 &&
            log_lines(lm, "gather_slots=8(env)", NULL, 0) == 1,
         "a policy that names no knob: the environment, as before, and policy=host/00 in the header");
   ws_policy = NULL;
   clear_deferred_env();
   contract();
}

/* The costs, on this host's CPU (not the lab's), printed as INFO lines: the witness's stamp per BO a
 * submission names, a whole submission with the witness on and off, and a destroy in each of its
 * paths. */
static void
test_deferred_cost(void)
{
   LAB_FLAVOUR_ONLY();
   void *const cookie = (void *)(uintptr_t)0xA0;
   LARGE_INTEGER frequency, t0, t1;
   QueryPerformanceFrequency(&frequency);
   const double ns_per_tick = 1e9 / (double)frequency.QuadPart;
   clear_ib_env();
   clear_deferred_env();

   /* The stamp walk of one stream: its set (n BOs and its own command BO) and its command BOs. */
   struct radv_wddm2_winsys *ws = make_ib_ws();
   const unsigned sizes[3] = {16, 256, 4096};
   struct radv_wddm2_bo *bos = calloc(4096, sizeof(*bos));
   for (unsigned s = 0; s < 3; s++) {
      struct ac_cmdbuf *cs = ws->base.cs_create(&ws->base, AMD_IP_GFX, false);
      for (unsigned i = 0; i < sizes[s]; i++)
         radv_cs_add_buffer(&ws->base, cs, &bos[i].base);
      const unsigned named = sizes[s] + 1;
      const unsigned passes = 4000000 / named;
      uint32_t stale = 0;
      struct radv_wddm2_bo *first = NULL;
      for (unsigned i = 0; i < 1000; i++)
         radv_wddm2_witness_cs(cs, 1, i, &stale, &first);
      QueryPerformanceCounter(&t0);
      for (unsigned i = 0; i < passes; i++)
         radv_wddm2_witness_cs(cs, 1, i, &stale, &first);
      QueryPerformanceCounter(&t1);
      const double ns = (double)(t1.QuadPart - t0.QuadPart) * ns_per_tick;
      printf("INFO stamp cost: %u BOs named, %u passes, %.2f ns per BO, %.1f ns per stream\n", named, passes,
             ns / ((double)passes * named), ns / passes);
      check(!stale && bos[0].last_use_serial == 1, "%u BOs: stamped, none stale", named);
      ws->base.cs_destroy(cs);
   }
   free(bos);

   /* A whole submission (fake host calls included) of a stream naming 256 BOs, witness on and off. */
   double submit_ns[2];
   for (unsigned pass = 0; pass < 2; pass++) {
      if (pass)
         _putenv_s("BC250_DEFERRED_WITNESS", "0");
      ws = make_ib_ws();
      clear_deferred_env();
      h.recycle = true;
      struct radeon_winsys_ctx *c = new_ctx(ws);
      bind(ws, c, cookie);
      struct radv_wddm2_bo *many = calloc(256, sizeof(*many));
      struct fake_cs f;
      struct ac_cmdbuf *cs = fake_cs(&f, NULL, 0x100000, 8);
      f.buffers = _mesa_pointer_set_create(NULL);
      for (unsigned i = 0; i < 256; i++)
         _mesa_set_add(f.buffers, &many[i]);
      const uint32_t progress = gfx(c)->bc250_progress.handle;
      enum { N = 20000 };
      for (unsigned i = 0; i < 1000; i++)
         submit(ws, c, 1, &cs, 0, NULL, 0, NULL);
      QueryPerformanceCounter(&t0);
      for (unsigned i = 0; i < N; i++)
         submit(ws, c, 1, &cs, 0, NULL, 0, NULL);
      QueryPerformanceCounter(&t1);
      submit_ns[pass] = (double)(t1.QuadPart - t0.QuadPart) * ns_per_tick / N;
      check(pass ? !many[0].last_use_serial : many[0].last_use_value == gfx(c)->bc250_progress.wait_value,
            "witness %s: %s", pass ? "off" : "on", pass ? "nothing stamped" : "every submission stamps");
      retire(progress, gfx(c)->bc250_progress.wait_value);
      h.recycle = false;
      h.n_ev = 0;
      unbind(ws, c, cookie);
      ws->base.ctx_destroy(c);
      _mesa_set_destroy(f.buffers, NULL);
      free(many);
   }
   printf("INFO submission cost (fake host included), a stream naming 256 BOs: %.0f ns with the witness, %.0f ns "
          "without, %.1f ns per BO\n",
          submit_ns[0], submit_ns[1], (submit_ns[0] - submit_ns[1]) / 256.0);

   /* The destroy, in its four shapes: a BO with a range of its own held while a queue is busy and the BO
    * is not named (R2), the same held and in flight (named; destroys 65..200 without the 64 logged ones
    * and the powers of two, which write a line), an ordinary BO released at once (R1, the path of nearly
    * every destroy), and with the hold and the witness off. Each winsys after the other: make_ws resets
    * the fake host. */
   enum { NQ = 200 };
   static const char *const names[4] = {"held, its own range", "held, in flight", "immediate (R1)", "both off"};
   double cost[4] = {0}, drain_held_ns = 0, drain_empty_ns = 0;
   unsigned n_cost[4] = {0};
   bool counted[4] = {false};
   struct radeon_winsys_bo *qb[NQ];
   for (unsigned pass = 0; pass < 4; pass++) {
      if (pass == 3) {
         _putenv_s("BC250_DEFERRED_DESTROY", "0");
         _putenv_s("BC250_DEFERRED_WITNESS", "0");
      }
      struct radv_wddm2_winsys *w = make_ib_ws();
      clear_deferred_env();
      struct radeon_winsys_ctx *c = new_ctx(w);
      bind(w, c, cookie);
      for (unsigned i = 0; i < NQ; i++)
         qb[i] = sized_bo(w, 4096, pass < 2 ? HELD_FLAGS : PLAIN_FLAGS, 0);
      struct fake_cs f;
      struct ac_cmdbuf *cs = fake_cs(&f, NULL, 0x100000, 8);
      f.buffers = _mesa_pointer_set_create(NULL);
      if (pass == 1) {
         for (unsigned i = 0; i < NQ; i++)
            _mesa_set_add(f.buffers, qb[i]);
      }
      if (pass != 2)
         submit(w, c, 1, &cs, 0, NULL, 0, NULL);
      for (unsigned i = 0; i < NQ; i++) {
         QueryPerformanceCounter(&t0);
         w->base.buffer_destroy(&w->base, qb[i]);
         QueryPerformanceCounter(&t1);
         if (i + 1 > 64 && !util_is_power_of_two_nonzero64(i + 1)) {
            cost[pass] += (double)(t1.QuadPart - t0.QuadPart) * ns_per_tick;
            n_cost[pass]++;
         }
      }
      if (pass == 0) {
         /* The drain of every submission, creation and destroy: NQ BOs held, none retired. */
         QueryPerformanceCounter(&t0);
         for (unsigned i = 0; i < 100000; i++)
            radv_wddm2_deferred_drain(w);
         QueryPerformanceCounter(&t1);
         drain_held_ns = (double)(t1.QuadPart - t0.QuadPart) * ns_per_tick / 100000;
      }
      counted[pass] = pass == 0   ? w->deferred.count == NQ && !w->deferred.in_flight_total
                      : pass == 1 ? w->deferred.count == NQ && w->deferred.in_flight_total == NQ
                      : pass == 2 ? !w->deferred.count && w->deferred.immediate == NQ
                                  : !w->deferred.count && !w->deferred.destroys_total;
      retire(gfx(c)->bc250_progress.handle, gfx(c)->bc250_progress.wait_value);
      radv_wddm2_deferred_drain(w);
      if (pass == 0) {
         QueryPerformanceCounter(&t0);
         for (unsigned i = 0; i < 100000; i++)
            radv_wddm2_deferred_drain(w);
         QueryPerformanceCounter(&t1);
         drain_empty_ns = (double)(t1.QuadPart - t0.QuadPart) * ns_per_tick / 100000;
      }
      unbind(w, c, cookie);
      w->base.ctx_destroy(c);
      _mesa_set_destroy(f.buffers, NULL);
   }
   for (unsigned pass = 0; pass < 4; pass++)
      printf("INFO destroy cost, %s: %.2f us (%u destroys, the fake host's calls included)\n", names[pass],
             cost[pass] / 1000.0 / n_cost[pass], n_cost[pass]);
   printf("INFO drain cost: %.1f ns with %u BOs held and none retired, %.1f ns with none held\n", drain_held_ns, NQ,
          drain_empty_ns);
   check(counted[0] && counted[1] && counted[2] && counted[3], "each pass took its path for all %u destroys", NQ);
   contract();
}

/* BC250_SUBMIT_COALESCE, on by default: the progress value rides on the application's signal call of the
 * same submission, and a wait the CPU already sees complete is left out (test_signal_wait has it off). */
static void
test_submit_coalesce(void)
{
   void *const cookie_a = (void *)(uintptr_t)0xA0, *const cookie_b = (void *)(uintptr_t)0xB0;
   const uint32_t SIGNAL = BC250_HOST_SignalSynchronizationObjectFromGpu2;
   const uint32_t GPU_WAIT = BC250_HOST_WaitForSynchronizationObjectFromGpu;
   clear_ib_env();
   clear_deferred_env();
   struct radv_wddm2_winsys *ws = make_ws();
   check(ws->bc250_merge_signals && ws->bc250_drop_waits, "coalescing is on by default");
   struct radeon_winsys_ctx *a = new_ctx(ws), *b = new_ctx(ws);
   bind(ws, a, cookie_a);
   bind(ws, b, cookie_b);
   struct radv_wddm2_queue *qa = gfx(a), *qb = gfx(b);
   const uint32_t a_progress = qa->bc250_progress.handle, b_progress = qb->bc250_progress.handle;
   struct vk_wddm2_monitored_fence f1, f2, f3;
   app_fence(&f1);
   app_fence(&f2);
   app_fence(&f3);
   f3.shared_handle = (HANDLE)(uintptr_t)0x77; /* imported: opened from a shared handle */
   struct fake_cs fc;
   struct ac_cmdbuf *cs = fake_cs(&fc, NULL, 0x100000, 8);

   /* A signals f1: one call carries f1 = 1 and A's progress 1. */
   unsigned mark = h.n_ev;
   const struct vk_sync_signal signal1 = {.sync = &f1.base, .signal_value = 1};
   check(submit(ws, a, 1, &cs, 0, NULL, 1, &signal1) == VK_SUCCESS, "A submits and signals f1");
   int sub = find_op(mark, BC250_HOST_SubmitCommand, 0);
   int sig = find_op(mark, SIGNAL, 0);
   int pub = find_op(mark, BC250_HOST_PUBLISH_PROGRESS, 0);
   check(count_op(mark, SIGNAL) == 1, "one signal call (%u)", count_op(mark, SIGNAL));
   check(sig >= 0 && event_is(sig, SIGNAL, qa->context_h, f1.handle, 1) && h.ev[sig].n_objs == 2 &&
            h.ev[sig].objs[1] == a_progress && h.ev[sig].vals[1] == 1,
         "on A's context: f1 = 1 first, A's progress 1 last");
   check(sub < sig && sig < pub && event_is(pub, BC250_HOST_PUBLISH_PROGRESS, qa->context_h, a_progress, 1),
         "order: IB, the signal call, then the publication of progress 1");
   check(qa->bc250_progress.wait_value == 1 && qa->bc250_gather[0].retire_value == 1 && qa->bc250_gather_index == 1,
         "A's last value is 1, slot 0 retires with it, slot 1 is next");
   check(radv_wddm2_ctx(a)->per_ip[AMD_IP_GFX].last_submission.handle == f1.handle &&
            radv_wddm2_ctx(a)->per_ip[AMD_IP_GFX].last_submission.wait_value == 1,
         "the context's last submission is still the application's f1 = 1");

   /* B waits for f1, not complete: queued. It signals f2 and f3: B's progress after both. */
   mark = h.n_ev;
   const struct vk_sync_wait wait1 = {.sync = &f1.base, .wait_value = 1};
   const struct vk_sync_signal signals23[2] = {{.sync = &f2.base, .signal_value = 1}, {.sync = &f3.base, .signal_value = 5}};
   check(submit(ws, b, 1, &cs, 1, &wait1, 2, signals23) == VK_SUCCESS, "B waits for f1, submits, signals f2 and f3");
   int wait = find_op(mark, GPU_WAIT, 0);
   sub = find_op(mark, BC250_HOST_SubmitCommand, 0);
   sig = find_op(mark, SIGNAL, 0);
   check(wait >= 0 && event_is(wait, GPU_WAIT, qb->context_h, f1.handle, 1) && h.ev[wait].n_objs == 1,
         "f1 is not complete: B's context waits for it on the GPU");
   check(sig >= 0 && count_op(mark, SIGNAL) == 1 && h.ev[sig].n_objs == 3 && h.ev[sig].objs[0] == f2.handle &&
            h.ev[sig].vals[0] == 1 && h.ev[sig].objs[1] == f3.handle && h.ev[sig].vals[1] == 5 &&
            h.ev[sig].objs[2] == b_progress && h.ev[sig].vals[2] == 1,
         "one call: f2 = 1, the imported f3 = 5, in their order and unchanged, then B's progress 1");
   check(wait < sub && sub < sig, "order: wait, IB, signal call");
   check(names_only(mark, qb->context_h) && !names_sync(mark, a_progress) && find_naming(mark, SIGNAL, a_progress) < 0,
         "B's submission names nothing of A");

   /* f1 is complete on the CPU's read: the next wait for it is left out, and with it the call. */
   *f1.value_map = 1;
   mark = h.n_ev;
   check(submit(ws, b, 1, &cs, 1, &wait1, 0, NULL) == VK_SUCCESS && !count_op(mark, GPU_WAIT),
         "a wait for complete f1: no GPU wait call");
   check(event_is(find_op(mark, SIGNAL, b_progress), SIGNAL, qb->context_h, b_progress, 2) && count_op(mark, SIGNAL) == 1,
         "without application signals B's progress 2 gets its own call, as before");

   /* Two waits, one complete: the call names only the other. */
   const struct vk_sync_wait waits12[2] = {{.sync = &f1.base, .wait_value = 1}, {.sync = &f2.base, .wait_value = 1}};
   mark = h.n_ev;
   check(submit(ws, a, 1, &cs, 2, waits12, 0, NULL) == VK_SUCCESS, "A waits for f1 (complete) and f2 (not)");
   wait = find_op(mark, GPU_WAIT, 0);
   check(wait >= 0 && event_is(wait, GPU_WAIT, qa->context_h, f2.handle, 1) && h.ev[wait].n_objs == 1 &&
            count_op(mark, GPU_WAIT) == 1,
         "one wait call, for f2 alone");

   /* A later value than the CPU sees is waited for; so is a fence reading the lost-device value. */
   const struct vk_sync_wait wait1_2 = {.sync = &f1.base, .wait_value = 2};
   mark = h.n_ev;
   check(submit(ws, b, 1, &cs, 1, &wait1_2, 0, NULL) == VK_SUCCESS &&
            event_is(find_op(mark, GPU_WAIT, 0), GPU_WAIT, qb->context_h, f1.handle, 2),
         "f1 reads 1: a wait for 2 goes to the GPU");
   *f3.value_map = UINT64_MAX;
   const struct vk_sync_wait wait3 = {.sync = &f3.base, .wait_value = 5};
   mark = h.n_ev;
   check(submit(ws, b, 1, &cs, 1, &wait3, 0, NULL) == VK_SUCCESS &&
            event_is(find_op(mark, GPU_WAIT, 0), GPU_WAIT, qb->context_h, f3.handle, 5),
         "a fence reading UINT64_MAX: the wait goes to the kernel, which reports the loss");
   *f3.value_map = 0;

   /* A submission without an IB signals the application's fence alone. */
   const struct vk_sync_signal signal2_2 = {.sync = &f2.base, .signal_value = 2};
   mark = h.n_ev;
   check(submit(ws, a, 0, NULL, 0, NULL, 1, &signal2_2) == VK_SUCCESS, "A signals f2 = 2 without an IB");
   sig = find_op(mark, SIGNAL, 0);
   check(sig >= 0 && count_op(mark, SIGNAL) == 1 && event_is(sig, SIGNAL, qa->context_h, f2.handle, 2) &&
            h.ev[sig].n_objs == 1 && qa->bc250_progress.wait_value == 2,
         "one call naming f2 alone; A's progress stays at 2");

   check(ws->submit_stats.submits == 6 && ws->submit_stats.progress_merged == 2 &&
            ws->submit_stats.progress_separate == 4 && ws->submit_stats.signal_calls == 3 &&
            ws->submit_stats.signal_objects == 4,
         "counted: 6 submissions, 2 progress values merged, 4 on their own, 3 signal calls of 4 fences");
   check(ws->submit_stats.wait_objects == 6 && ws->submit_stats.wait_dropped == 2 &&
            ws->submit_stats.wait_calls == 4 && ws->submit_stats.wait_skipped == 1,
         "counted: 6 waits, 2 left out, 4 calls, 1 call left out");

   /* One call names at most D3DDDI_MAX_OBJECT_SIGNALED (32) fences: 31 application fences take the
    * progress value along, 32 leave it a call of its own. */
   struct vk_wddm2_monitored_fence many[32];
   struct vk_sync_signal many_signals[32];
   for (unsigned i = 0; i < 32; i++) {
      app_fence(&many[i]);
      many_signals[i] = (struct vk_sync_signal){.sync = &many[i].base, .signal_value = 1};
   }
   mark = h.n_ev;
   check(submit(ws, a, 1, &cs, 0, NULL, 31, many_signals) == VK_SUCCESS, "A signals 31 fences");
   sig = find_op(mark, SIGNAL, 0);
   check(sig >= 0 && count_op(mark, SIGNAL) == 1 && h.ev[sig].n_objs == 32 && h.ev[sig].objs[0] == many[0].handle,
         "one call of 32 fences, the progress value last");
   for (unsigned i = 0; i < 32; i++)
      many_signals[i].signal_value = 2;
   mark = h.n_ev;
   check(submit(ws, a, 1, &cs, 0, NULL, 32, many_signals) == VK_SUCCESS, "A signals 32 fences");
   const int own = find_op(mark, SIGNAL, a_progress), apps = find_op(mark, SIGNAL, many[0].handle);
   check(count_op(mark, SIGNAL) == 2 && event_is(own, SIGNAL, qa->context_h, a_progress, 4) && own < apps &&
            h.ev[apps].n_objs == 32,
         "two calls: A's progress 4 on its own, then the 32 application fences");

   check(unbind(ws, a, cookie_a) == VK_SUCCESS && unbind(ws, b, cookie_b) == VK_SUCCESS, "both queues unbind");
   ws->base.ctx_destroy(a);
   ws->base.ctx_destroy(b);
   contract();

#if defined(AMDGPU_WDDM_LAB_FLAVOUR)
   /* "signals" merges the progress value and queues every wait; "waits" the other way round. */
   static const char *const modes[2] = {"signals", "waits"};
   for (unsigned m = 0; m < 2; m++) {
      _putenv_s("BC250_SUBMIT_COALESCE", modes[m]);
      ws = make_ws();
      clear_deferred_env();
      struct radeon_winsys_ctx *c = new_ctx(ws);
      bind(ws, c, cookie_a);
      struct vk_wddm2_monitored_fence done, out;
      app_fence(&done);
      app_fence(&out);
      *done.value_map = 3;
      const struct vk_sync_wait wd = {.sync = &done.base, .wait_value = 3};
      const struct vk_sync_signal so = {.sync = &out.base, .signal_value = 1};
      mark = h.n_ev;
      submit(ws, c, 1, &cs, 1, &wd, 1, &so);
      const bool merged = count_op(mark, SIGNAL) == 1 && event_names(find_op(mark, SIGNAL, 0), gfx(c)->bc250_progress.handle, 1);
      const bool waited = count_op(mark, GPU_WAIT) == 1;
      check(m == 0 ? merged && waited : !merged && count_op(mark, SIGNAL) == 2 && !waited,
            "BC250_SUBMIT_COALESCE=%s: %s", modes[m],
            m == 0 ? "one signal call with the progress value, the complete wait queued"
                   : "the progress value in a call of its own, the complete wait left out");
      unbind(ws, c, cookie_a);
      ws->base.ctx_destroy(c);
      contract();
   }
#endif
}

/* Deferred destruction behind a merged progress value: a held BO waits for the value the application's
 * signal call carries, and the hold, the cap's CPU wait, teardown's CPU wait and the gather slots all see
 * that value retire. */
static void
test_coalesce_hold(void)
{
   void *const cookie_a = (void *)(uintptr_t)0xA0, *const cookie_b = (void *)(uintptr_t)0xB0;
   const uint32_t SIGNAL = BC250_HOST_SignalSynchronizationObjectFromGpu2;
   const uint32_t CPU_WAIT = BC250_HOST_WaitForSynchronizationObjectFromCpu;
   clear_ib_env();
   clear_deferred_env();
   struct radv_wddm2_winsys *ws = make_ws();
   ws->deferred.cap_bytes = 1ull << 20; /* as BC250_DEFERRED_CAP_MB=1 in a lab build */
   check(ws->bc250_merge_signals && ws->deferred.enabled, "coalescing on, deferred destruction on, a 1 MiB cap");
   struct radeon_winsys_ctx *a = new_ctx(ws);
   bind(ws, a, cookie_a);
   struct radv_wddm2_queue *qa = gfx(a);
   const uint32_t a_progress = qa->bc250_progress.handle;
   struct vk_wddm2_monitored_fence f;
   app_fence(&f);
   struct fake_cs fc;
   struct ac_cmdbuf *cs = fake_cs(&fc, NULL, 0x100000, 8);

   /* A signals f = 1; its progress 1 rides on that call only. A BO destroyed now is held behind it. */
   struct radeon_winsys_bo *x = held_bo(ws);
   const uint32_t x_h = x->handle;
   unsigned mark = h.n_ev;
   const struct vk_sync_signal s1 = {.sync = &f.base, .signal_value = 1};
   check(submit(ws, a, 1, &cs, 0, NULL, 1, &s1) == VK_SUCCESS, "A submits and signals f = 1");
   int sig = find_naming(mark, SIGNAL, a_progress);
   check(sig >= 0 && event_names(sig, a_progress, 1) && event_names(sig, f.handle, 1) && count_op(mark, SIGNAL) == 1,
         "A's progress 1 is signalled by the application's signal call, and by nothing else");
   ws->base.buffer_destroy(&ws->base, x);
   check(alloc_live(x_h) && ws->deferred.count == 1 && qa->bc250_tracker->published == 1,
         "a BO destroyed now is held (A published 1)");
   *f.value_map = 1;
   radv_wddm2_deferred_drain(ws);
   check(alloc_live(x_h) && ws->deferred.count == 1, "f reads 1 but A's progress does not: still held");
   retire(a_progress, 1);
   mark = h.n_ev;
   radv_wddm2_deferred_drain(ws);
   check(!alloc_live(x_h) && find_destroy(mark, x_h) >= 0 && !ws->deferred.count,
         "A's progress reads the merged value 1: released");

   /* The cap over a merged value: 1.25 MiB held, and nothing released for it (R7). The merged value is
    * still what releases them, once it is reached. */
   struct radeon_winsys_bo *c1 = sized_bo(ws, 512 * 1024, HELD_FLAGS, 0), *c2 = sized_bo(ws, 768 * 1024, HELD_FLAGS, 0);
   const uint32_t c1_h = c1->handle, c2_h = c2->handle;
   const struct vk_sync_signal s2 = {.sync = &f.base, .signal_value = 2};
   mark = h.n_ev;
   check(submit(ws, a, 1, &cs, 0, NULL, 1, &s2) == VK_SUCCESS, "A signals f = 2");
   sig = find_naming(mark, SIGNAL, a_progress);
   check(sig >= 0 && event_names(sig, a_progress, 2) && count_op(mark, SIGNAL) == 1, "with A's progress 2 in the same call");
   ws->base.buffer_destroy(&ws->base, c1);
   mark = h.n_ev;
   ws->base.buffer_destroy(&ws->base, c2);
   check(!count_op(mark, CPU_WAIT) && alloc_live(c1_h) && alloc_live(c2_h) && ws->deferred.count == 2 &&
            ws->deferred.cap_reports == 1,
         "over the cap: no CPU wait, nothing released, one report");
   retire(a_progress, 2);
   mark = h.n_ev;
   radv_wddm2_deferred_drain(ws);
   check(!alloc_live(c1_h) && !alloc_live(c2_h) && !ws->deferred.count,
         "A's progress reading the merged value 2 releases both");

   /* Teardown: the CPU waits for the merged value 3. */
   struct radeon_winsys_bo *t = held_bo(ws);
   const uint32_t t_h = t->handle;
   const struct vk_sync_signal s3 = {.sync = &f.base, .signal_value = 3};
   mark = h.n_ev;
   check(submit(ws, a, 1, &cs, 0, NULL, 1, &s3) == VK_SUCCESS &&
            event_names(find_naming(mark, SIGNAL, a_progress), a_progress, 3) && count_op(mark, SIGNAL) == 1,
         "A signals f = 3 and its progress 3 in one call");
   ws->base.buffer_destroy(&ws->base, t);
   mark = h.n_ev;
   radv_wddm2_deferred_finish(ws);
   const int tw = find_op(mark, CPU_WAIT, 0);
   check(cpu_wait_is(tw, a_progress, 3) && tw < find_destroy(mark, t_h) && !alloc_live(t_h) &&
            !ws->deferred.leaked_ranges,
         "teardown CPU-waits for the merged value 3, then releases the BO, no range leaked");

   /* The gather slots retire on merged values: B's slot 0 is reused after B's progress 1, merged. */
   struct radeon_winsys_ctx *b = new_ctx(ws);
   bind(ws, b, cookie_b);
   struct radv_wddm2_queue *qb = gfx(b);
   const uint32_t b_progress = qb->bc250_progress.handle;
   struct vk_wddm2_monitored_fence g;
   app_fence(&g);
   bool all_merged = true;
   const unsigned fill = h.n_ev;
   for (unsigned i = 1; i <= ws->bc250_gather_slots; i++) {
      const struct vk_sync_signal si = {.sync = &g.base, .signal_value = i};
      mark = h.n_ev;
      submit(ws, b, 1, &cs, 0, NULL, 1, &si);
      all_merged &= count_op(mark, SIGNAL) == 1 && event_names(find_naming(mark, SIGNAL, b_progress), b_progress, i);
   }
   check(all_merged && !count_op(fill, CPU_WAIT) && qb->bc250_gather[0].retire_value == 1 &&
            qb->bc250_gather_index == 0,
         "B fills its %u slots, each submission one signal call with its progress value", ws->bc250_gather_slots);
   const struct vk_sync_signal sn = {.sync = &g.base, .signal_value = ws->bc250_gather_slots + 1};
   mark = h.n_ev;
   check(submit(ws, b, 1, &cs, 0, NULL, 1, &sn) == VK_SUCCESS, "B's next submission");
   check(find_op(mark, CPU_WAIT, b_progress) < 0 && ws->submit_stats.gather_busy >= 1 &&
            qb->bc250_gather[0].retire_value == ws->bc250_gather_slots + 1,
         "slot 0 comes round before B's merged progress 1 retires: no CPU wait (BD-254), it retires on %u now",
         ws->bc250_gather_slots + 1);

   retire(b_progress, qb->bc250_progress.wait_value);
   check(unbind(ws, a, cookie_a) == VK_SUCCESS && unbind(ws, b, cookie_b) == VK_SUCCESS, "both queues unbind");
   ws->base.ctx_destroy(a);
   ws->base.ctx_destroy(b);
   check(!live(h.allocs, h.n_allocs, false) && !ws->deferred.count, "nothing held, no allocation left");
   contract();

#ifdef NDEBUG
   /* A failed merged call: the accepted IB has no retirement value, so the queue stops. */
   ws = make_ws();
   struct radeon_winsys_ctx *c = new_ctx(ws);
   bind(ws, c, cookie_a);
   struct radv_wddm2_queue *qc = gfx(c);
   struct vk_wddm2_monitored_fence k;
   app_fence(&k);
   const struct vk_sync_signal sk = {.sync = &k.base, .signal_value = 1};
   fail_calls(SIGNAL, 1);
   const VkResult failed = submit(ws, c, 1, &cs, 0, NULL, 1, &sk);
   no_failures();
   check(failed == VK_ERROR_DEVICE_LOST && qc->bc250_submit_failed && !qc->bc250_progress.wait_value &&
            !qc->bc250_gather[0].retire_value && !qc->bc250_gather_index,
         "the call fails: device lost, no retirement value recorded, the slot not advanced");
   mark = h.n_ev;
   check(submit_one(ws, c) == VK_ERROR_DEVICE_LOST && !count_op(mark, BC250_HOST_SubmitCommand),
         "the queue refuses further work, no IB goes out");
   check(unbind(ws, c, cookie_a) == VK_ERROR_DEVICE_LOST, "its unbind keeps everything (its work cannot retire)");
   ws->base.ctx_destroy(c);
#endif
}

/* BC250_GATHER_SLOTS: a queue keeps that many gather BOs in its ring, and packs a submission of several IBs
 * into any of its slots. A slot that comes round again before its job retires takes another BO, with no CPU
 * wait (BD-254, test_gather_busy_no_wait). */
static void
test_gather_slots(void)
{
   LAB_FLAVOUR_ONLY();
   void *const cookie = (void *)(uintptr_t)0xA0;
   const uint32_t CPU_WAIT = BC250_HOST_WaitForSynchronizationObjectFromCpu;
   static const char *const values[3] = {"4", "", "32"};
   static const unsigned counts[3] = {4, 16, 32};
   for (unsigned k = 0; k < 3; k++) {
      clear_ib_env();
      clear_deferred_env();
      _putenv_s("BC250_GATHER_SLOTS", values[k]);
      struct radv_wddm2_winsys *ws = make_ib_ws();
      clear_deferred_env();
      const unsigned n = counts[k];
      check(ws->bc250_gather_slots == n, "BC250_GATHER_SLOTS=%s: %u slots", values[k][0] ? values[k] : "(unset)", n);
      struct radeon_winsys_ctx *c = new_ctx(ws);
      bind(ws, c, cookie);
      struct radv_wddm2_queue *q = gfx(c);
      const uint32_t progress = q->bc250_progress.handle;
      struct radeon_winsys_bo *bo[2];
      uint32_t *map[2];
      if (!pattern_bos(ws, 2, bo, map)) {
         check(false, "two mapped command BOs");
         return;
      }
      for (unsigned i = 0; i + 1 < n; i++)
         submit_one(ws, c);
      /* The last slot before the wrap packs two IBs: a gather BO there, beyond the 7 of before. */
      struct fake_cs fa, fb;
      struct ac_cmdbuf *two[2] = {fake_cs(&fa, bo[0], bo[0]->va, 16), fake_cs(&fb, bo[1], bo[1]->va, 16)};
      check(submit(ws, c, 2, two, 0, NULL, 0, NULL) == VK_SUCCESS && q->bc250_gather[n - 1].bo &&
               last_ib1(q) == (const uint32_t *)q->bc250_gather[n - 1].map && is_ib2_call(last_ib1(q), bo[0]->va, 16),
            "%u slots: submission %u packs its two IBs into slot %u", n, n, n - 1);
      /* The allocations' paging-fence waits aside, nothing waits on the CPU. */
      check(find_op(0, CPU_WAIT, progress) < 0 && !ws->submit_stats.gather_busy && !q->bc250_gather_index &&
               q->bc250_progress.wait_value == n,
            "%u submissions in flight, no CPU wait for progress, the ring wrapped", n);
      unsigned mark = h.n_ev;
      check(submit_one(ws, c) == VK_SUCCESS, "submission %u", n + 1);
      check(find_op(mark, CPU_WAIT, progress) < 0 && ws->submit_stats.gather_busy == 1 &&
               q->bc250_gather_index == 1 && q->bc250_gather[0].retire_value == n + 1,
            "slot 0 comes round before progress 1: no CPU wait for progress, counted busy");
      retire(progress, q->bc250_progress.wait_value);
      check(unbind(ws, c, cookie) == VK_SUCCESS, "the queue unbinds");
      ws->base.ctx_destroy(c);
      for (unsigned i = 0; i < 2; i++)
         ws->base.buffer_destroy(&ws->base, bo[i]);
      check(!live(h.allocs, h.n_allocs, false) && !live(h.syncs, h.n_syncs, false),
            "the unbind released the gather BO of slot %u with the rest", n - 1);
      contract();
   }
}

/* BD-254: a submission never waits on the CPU for its gather slot. More submissions than slots and spares
 * together are queued behind a GPU wait for an application fence that nothing has signalled yet, as a game
 * queues work behind a wait whose signal comes in a later submission of the same thread. A busy slot takes
 * a new BO, the busy one waits among the queue's spares, and once the spares are full it is released at
 * once (R1: the OS defers it behind the queued work). After some of the work retires, a busy slot takes a
 * retired spare and creates nothing. */
static void
test_gather_busy_no_wait(void)
{
   void *const cookie = (void *)(uintptr_t)0xA4;
   const uint32_t CPU_WAIT = BC250_HOST_WaitForSynchronizationObjectFromCpu;
   clear_ib_env();
   clear_deferred_env();
   struct radv_wddm2_winsys *ws = make_ib_ws();
   const unsigned slots = ws->bc250_gather_slots, spares = BC250_GATHER_SPARES_MAX, dropped = 20;
   const unsigned total = slots + spares + dropped;
   struct radeon_winsys_ctx *c = new_ctx(ws);
   bind(ws, c, cookie);
   struct radv_wddm2_queue *q = gfx(c);
   const uint32_t progress = q->bc250_progress.handle;
   struct radeon_winsys_bo *bo[2];
   uint32_t *map[2];
   if (!pattern_bos(ws, 2, bo, map)) {
      check(false, "two mapped command BOs");
      return;
   }
   /* Two IBs: every submission is packed into a gather BO. */
   struct fake_cs fa, fb;
   struct ac_cmdbuf *two[2] = {fake_cs(&fa, bo[0], bo[0]->va, 16), fake_cs(&fb, bo[1], bo[1]->va, 16)};
   struct vk_wddm2_monitored_fence f;
   app_fence(&f);
   const struct vk_sync_wait wait = {.sync = &f.base, .wait_value = 1};

   unsigned mark = h.n_ev;
   bool all_ok = submit(ws, c, 2, two, 1, &wait, 0, NULL) == VK_SUCCESS;
   for (unsigned i = 1; i < total; i++)
      all_ok &= submit(ws, c, 2, two, 0, NULL, 0, NULL) == VK_SUCCESS;
   check(all_ok && count_op(mark, BC250_HOST_SubmitCommand) == total && q->bc250_progress.wait_value == total,
         "%u submissions behind an unsignalled GPU wait all go out (%u slots, %u spares)", total, slots, spares);
   check(event_is(find_op(mark, BC250_HOST_WaitForSynchronizationObjectFromGpu, f.handle),
                  BC250_HOST_WaitForSynchronizationObjectFromGpu, q->context_h, f.handle, 1) &&
            !*f.value_map && !find(h.syncs, h.n_syncs, progress)->value,
         "the first waits for the application fence on the GPU, which nothing signals: no work retires");
   unsigned cpu_waits = 0;
   bool paging_only = true;
   for (unsigned i = mark; i < h.n_ev; i++) {
      if (h.ev[i].op == CPU_WAIT) {
         cpu_waits++;
         paging_only &= h.ev[i].sync == ws->paging_fence_h;
      }
   }
   check(paging_only && find_op(mark, CPU_WAIT, progress) < 0 && find_op(mark, CPU_WAIT, f.handle) < 0,
         "no CPU wait for the queue's progress or the application fence (%u waits, each for the paging fence of "
         "a new gather BO)",
         cpu_waits);
   check(q->bc250_gather_spare_count == spares && q->bc250_gather_spare[0].retire_value == 1 &&
            q->bc250_gather_spare[spares - 1].retire_value == spares,
         "the first %u busy BOs wait among the spares, for progress 1 to %u", spares, spares);
   check(ws->submit_stats.gather_busy == total - slots && ws->submit_stats.gather_spares == spares &&
            ws->submit_stats.gather_dropped == dropped,
         "counted: %u busy slots, %u spares, %u released at once", total - slots, spares, dropped);
   check(count_op(mark, BC250_HOST_DestroyAllocation2) == dropped && !count_op(mark, BC250_HOST_Evict) &&
            !count_op(mark, BC250_HOST_FreeGpuVirtualAddress),
         "the %u busy BOs past the spares go to DestroyAllocation2 at once, with no Evict and no VA free", dropped);

   /* Progress 10 retires: the next busy slot takes a retired spare and allocates nothing. */
   retire(progress, 10);
   mark = h.n_ev;
   check(submit(ws, c, 2, two, 0, NULL, 0, NULL) == VK_SUCCESS && !count_op(mark, BC250_HOST_CreateAllocation2) &&
            !count_op(mark, CPU_WAIT) && q->bc250_gather_spare_count == spares &&
            ws->submit_stats.gather_busy == total - slots + 1 && ws->submit_stats.gather_spares == spares &&
            ws->submit_stats.gather_dropped == dropped,
         "after progress 10, a busy slot swaps with a retired spare: no allocation, no CPU wait");

   *f.value_map = 1;
   retire(progress, q->bc250_progress.wait_value);
   check(unbind(ws, c, cookie) == VK_SUCCESS && live(h.allocs, h.n_allocs, false) == 2,
         "the unbind releases every gather BO and spare");
   ws->base.ctx_destroy(c);
   for (unsigned i = 0; i < 2; i++)
      ws->base.buffer_destroy(&ws->base, bo[i]);
   check(!live(h.allocs, h.n_allocs, false) && !live(h.syncs, h.n_syncs, false), "nothing left");
   contract();
}

/* Makes the next submission or tick write the periodic summary, and restarts the summary clock: the lines print
 * whole seconds since summary.start_ns, and the checks expect t=0s also on a slow or loaded host. */
static void
summary_due_now(struct radv_wddm2_winsys *ws)
{
   ws->summary.start_ns = os_time_get_nano();
   ws->summary.next_ns = 1;
}

/* The periodic summary: two lines when the period has passed, each only when its counters changed, both
 * again at teardown. The tests force the deadline (summary.next_ns = 1) instead of sleeping, but once. */
static void
test_summary(void)
{
   LAB_FLAVOUR_ONLY();
   void *const cookie = (void *)(uintptr_t)0xA0;
   clear_ib_env();
   clear_deferred_env();
   struct radv_wddm2_winsys *ws = make_ws();
   check(ws->summary.interval_ns == 30000000000ull && ws->summary.next_ns == ws->summary.start_ns + 30000000000ull,
         "a summary every 30 s, the first due 30 s after creation");
   struct radeon_winsys_ctx *a = new_ctx(ws);
   bind(ws, a, cookie);
   const uint32_t a_progress = gfx(a)->bc250_progress.handle;
   long lm = log_mark();
   for (unsigned i = 0; i < 4; i++)
      submit_one(ws, a);
   check(!log_lines(lm, "periodic ", NULL, 0) && !ws->summary.lines, "not due: no line");

   /* A held BO and a host import. */
   struct radeon_winsys_bo *x = held_bo(ws);
   ws->base.buffer_destroy(&ws->base, x);
   struct obj *imported = host_alloc();
   struct radeon_winsys_bo *import = NULL;
   ws->base.buffer_from_hosted(&ws->base, ws->host.identity, imported->handle, 0, 0x800000000ull, 65536, &import);
   ws->base.buffer_destroy(&ws->base, import);
   check(ws->deferred.count == 1 && ws->deferred.borrowed == 1, "one BO held, one host import destroyed");

   /* The deadline passes: the next submission writes both lines first. */
   summary_due_now(ws);
   lm = log_mark();
   submit_one(ws, a);
   char line[4096];
   check(log_lines(lm, "deferred destroy: periodic #1 t=", NULL, 0) == 2 && ws->summary.lines == 1,
         "the next submission writes two lines, #1");
   check(log_lines(lm, "periodic #1 t=0s deferred: ", line, sizeof(line)) == 1 &&
            has(line, " held=1 held_kib=4 held_va_kib=4 held_va_32bit=0 peak=1 peak_kib=4 held_total=1 ") &&
            has(line, " leaked_ranges=0 leaked_va_kib=0 locked=0 locked_kib=0 refused=0 refused_kib=0 ") &&
            has(line, " refusals=0 refused_retries=0 destroys=1 borrowed=1 ") &&
            has(line, " in_flight=0 in_flight_32bit=0 ") && has(line, " stale_names=0 cap_reports=0 ") &&
            has(line, " retries=0 ") && has(line, " sweeps=0 ") &&
            has(line, "classes(destroyed/held/in_flight)=virtual:0/0/0 "),
         "the deferred line, with everything the ICD holds now (G4): %.500s", line);
   check(log_lines(lm, "periodic #1 t=0s submit: submits=4 progress_separate=4 progress_merged=0 ", line,
                   sizeof(line)) == 1 &&
            has(line, " gather_slots=16 gather_busy=0 gather_spares=0 gather_dropped=0 ") &&
            has(line, " coalesce=on progress_fence=gpu progress_gpu=0 kernel_queues=1 progress_repairs=0"
                      " progress_repairs_failed=0"),
         "the submit line, before this submission counts (the fake host gives no GPU address: one queue on the "
         "kernel signal): %.400s",
         line);
   const uint64_t now = os_time_get_nano();
   check(ws->summary.next_ns > now && ws->summary.next_ns <= now + 30000000000ull,
         "the next one is due a period after this one");

   /* Only the submission counters changed: their line alone. */
   summary_due_now(ws);
   lm = log_mark();
   submit_one(ws, a);
   check(log_lines(lm, "periodic #2 ", NULL, 0) == 1 && log_lines(lm, "periodic #2 t=0s submit: submits=5 ", NULL, 0) == 1,
         "only the submit counters changed: one line, #2");
   summary_due_now(ws);
   radv_wddm2_summary_tick(ws);
   summary_due_now(ws);
   lm = log_mark();
   radv_wddm2_summary_tick(ws);
   check(!log_lines(lm, "periodic", NULL, 0) && ws->summary.lines == 3, "a tick with nothing changed writes nothing");

   /* A tick that lost the race for its deadline does nothing. */
   const uint64_t next = ws->summary.next_ns;
   submit_one(ws, a);
   lm = log_mark();
   radv_wddm2_summary_write(ws, os_time_get_nano(), next - 1, false);
   check(!log_lines(lm, "periodic", NULL, 0) && ws->summary.next_ns == next, "another thread's deadline: no line");

   /* Teardown: both lines, final. */
   retire(a_progress, gfx(a)->bc250_progress.wait_value);
   check(unbind(ws, a, cookie) == VK_SUCCESS, "the queue unbinds");
   ws->base.ctx_destroy(a);
   lm = log_mark();
   radv_wddm2_deferred_finish(ws);
   /* The final lines name the seconds since creation, and deferred_finish can take a second on a loaded host. */
   check(log_lines(lm, "periodic final t=", NULL, 0) == 2 &&
            log_lines(lm, "s deferred: held=0 held_kib=0 held_va_kib=0 held_va_32bit=0 peak=1 ",
                      line, sizeof(line)) == 1 &&
            has(line, " released=1 ") && has(line, " borrowed=1 "),
         "teardown writes both lines, final: %.300s", line);
   check(log_lines(lm, "summary: 1 BOs held", line, sizeof(line)) == 1 && has(line, "; 1 host imports destroyed, never held"),
         "and the teardown summary counts the host imports: %.300s", line);
   contract();

   /* BC250_DEFERRED_SUMMARY_S=0: never. */
   _putenv_s("BC250_DEFERRED_SUMMARY_S", "0");
   ws = make_ws();
   clear_deferred_env();
   a = new_ctx(ws);
   bind(ws, a, cookie);
   lm = log_mark();
   submit_one(ws, a);
   radv_wddm2_summary_tick(ws);
   retire(gfx(a)->bc250_progress.handle, gfx(a)->bc250_progress.wait_value);
   unbind(ws, a, cookie);
   ws->base.ctx_destroy(a);
   radv_wddm2_deferred_finish(ws);
   check(!ws->summary.next_ns && !log_lines(lm, "periodic", NULL, 0), "BC250_DEFERRED_SUMMARY_S=0: no line, not even at teardown");
   contract();

   /* A period of 1 s on the real clock. */
   _putenv_s("BC250_DEFERRED_SUMMARY_S", "1");
   ws = make_ws();
   clear_deferred_env();
   a = new_ctx(ws);
   bind(ws, a, cookie);
   submit_one(ws, a);
   Sleep(1100);
   lm = log_mark();
   submit_one(ws, a);
   check(log_lines(lm, "s submit: submits=1 ", line, sizeof(line)) == 1 && has(line, "periodic #1 t=") &&
            !has(line, "periodic #1 t=0s"),
         "BC250_DEFERRED_SUMMARY_S=1: the first submission after 1.1 s writes #1");
   retire(gfx(a)->bc250_progress.handle, gfx(a)->bc250_progress.wait_value);
   unbind(ws, a, cookie);
   ws->base.ctx_destroy(a);
   contract();
}

/* The costs of this change on this host's CPU, printed as INFO lines: the summary tick when not due, a
 * submission with one application signal merged and not, one with one complete wait left out and not.
 * The fake host's calls cost a function call; on the lab each call left out is a D3DKMT call. */
static void
test_submit_cost(void)
{
   LAB_FLAVOUR_ONLY();
   void *const cookie = (void *)(uintptr_t)0xA0;
   LARGE_INTEGER frequency, t0, t1;
   QueryPerformanceFrequency(&frequency);
   const double ns_per_tick = 1e9 / (double)frequency.QuadPart;
   clear_ib_env();
   clear_deferred_env();

   struct radv_wddm2_winsys *ws = make_ws();
   enum { TICKS = 10000000 };
   for (unsigned i = 0; i < 100000; i++)
      radv_wddm2_summary_tick(ws);
   QueryPerformanceCounter(&t0);
   for (unsigned i = 0; i < TICKS; i++)
      radv_wddm2_summary_tick(ws);
   QueryPerformanceCounter(&t1);
   const double tick_ns = (double)(t1.QuadPart - t0.QuadPart) * ns_per_tick / TICKS;
   printf("INFO summary tick, not due: %.1f ns (one clock read)\n", tick_ns);
   check(!ws->summary.lines, "%u ticks before the deadline write nothing", TICKS);

   /* Each pass: N submissions of one IB; the CPU retires every value at once, so no slot waits. */
   enum { N = 20000 };
   static const char *const modes[2] = {"1", "0"};
   double signal_ns[2], wait_ns[2];
   uint64_t calls[2][2];
   for (unsigned pass = 0; pass < 2; pass++) {
      _putenv_s("BC250_SUBMIT_COALESCE", modes[pass]);
      ws = make_ws();
      clear_deferred_env();
      h.recycle = true;
      struct radeon_winsys_ctx *c = new_ctx(ws);
      bind(ws, c, cookie);
      struct radv_wddm2_queue *q = gfx(c);
      uint64_t *const progress = &find(h.syncs, h.n_syncs, q->bc250_progress.handle)->value;
      struct vk_wddm2_monitored_fence app, done;
      app_fence(&app);
      app_fence(&done);
      *done.value_map = 1;
      struct fake_cs fc;
      struct ac_cmdbuf *cs = fake_cs(&fc, NULL, 0x100000, 8);
      uint64_t value = 0;
      struct vk_sync_signal s = {.sync = &app.base};
      for (unsigned i = 0; i < 1000; i++) {
         s.signal_value = ++value;
         submit(ws, c, 1, &cs, 0, NULL, 1, &s);
         *progress = q->bc250_progress.wait_value;
      }
      const uint64_t merged0 = ws->submit_stats.progress_merged, separate0 = ws->submit_stats.progress_separate;
      QueryPerformanceCounter(&t0);
      for (unsigned i = 0; i < N; i++) {
         s.signal_value = ++value;
         submit(ws, c, 1, &cs, 0, NULL, 1, &s);
         *progress = q->bc250_progress.wait_value;
      }
      QueryPerformanceCounter(&t1);
      signal_ns[pass] = (double)(t1.QuadPart - t0.QuadPart) * ns_per_tick / N;
      calls[pass][0] = ws->submit_stats.progress_merged - merged0;
      calls[pass][1] = ws->submit_stats.progress_separate - separate0;

      const struct vk_sync_wait w = {.sync = &done.base, .wait_value = 1};
      const uint64_t dropped0 = ws->submit_stats.wait_dropped, calls0 = ws->submit_stats.wait_calls;
      QueryPerformanceCounter(&t0);
      for (unsigned i = 0; i < N; i++) {
         submit(ws, c, 1, &cs, 1, &w, 0, NULL);
         *progress = q->bc250_progress.wait_value;
      }
      QueryPerformanceCounter(&t1);
      wait_ns[pass] = (double)(t1.QuadPart - t0.QuadPart) * ns_per_tick / N;
      check(pass ? ws->submit_stats.wait_calls - calls0 == N && ws->submit_stats.wait_dropped == dropped0
                 : ws->submit_stats.wait_dropped - dropped0 == N && ws->submit_stats.wait_calls == calls0,
            "coalescing %s: %s", pass ? "off" : "on", pass ? "every complete wait queued" : "every complete wait left out");
      h.recycle = false;
      h.n_ev = 0;
      unbind(ws, c, cookie);
      ws->base.ctx_destroy(c);
   }
   clear_deferred_env();
   check(calls[0][0] == N && !calls[0][1] && !calls[1][0] && calls[1][1] == N,
         "on: %llu merged, off: %llu progress signals of their own", (unsigned long long)calls[0][0],
         (unsigned long long)calls[1][1]);
   printf("INFO submission with one application signal (fake host included): %.0f ns merged (1 signal call), %.0f ns "
          "separate (2 calls)\n",
          signal_ns[0], signal_ns[1]);
   printf("INFO submission with one complete wait (fake host included): %.0f ns left out (no wait call), %.0f ns "
          "queued (1 call)\n",
          wait_ns[0], wait_ns[1]);
   contract();
}

/* BC250_PROGRESS_FENCE=gpu, the default of version 3: each IB1 of a queue whose progress fence has a usable
 * FenceValueGPUVirtualAddress ends with the GPU's write of its progress value, the kernel never signals that
 * fence, and the application's fences keep their kernel call. The fake host gives the address with
 * h.gpu_va_mode = 1; the fake GPU runs the writes it took from the watched queues' IB1s (gpu_run), and a CPU
 * wait for such a fence runs them up to the value waited for. */

#define RM_HEADER 0xC0064900u /* PKT3(PKT3_RELEASE_MEM, 6, 0) */

/* The 8 dwords at dw are the write of value to va, bit for bit the KMD's ring fence packet. */
static bool
is_progress_write(const uint32_t *dw, uint64_t va, uint64_t value)
{
   return dw && dw[0] == RM_HEADER && dw[1] == 0x06603514u && dw[2] == 0x40000000u && dw[3] == (uint32_t)va &&
          dw[4] == (uint32_t)(va >> 32) && dw[5] == (uint32_t)value && dw[6] == (uint32_t)(value >> 32) && !dw[7];
}

/* make_ib_ws whose host gives each fence a GPU address of the given h.gpu_va_mode. */
static struct radv_wddm2_winsys *
make_gpu_ws(unsigned mode)
{
   struct radv_wddm2_winsys *ws = make_ib_ws();
   h.gpu_va_mode = mode;
   return ws;
}

static void
watch(const struct radv_wddm2_queue *q)
{
   h.watch[h.n_watch++] = q;
}

static uint64_t
fence_va(uint32_t handle)
{
   const struct obj *o = find(h.syncs, h.n_syncs, handle);
   return o ? o->gpu_va : 0;
}

static uint64_t
fence_value(uint32_t handle)
{
   const struct obj *o = find(h.syncs, h.n_syncs, handle);
   return o ? o->value : 0;
}

/* The invariant on the calls since from: every application signal call of q's context comes after the
 * SubmitCommand of an IB1 whose last packet writes the progress value published between the two, and no
 * kernel call names q's progress fence. calls: the application calls seen. */
static bool
signals_behind_writes(unsigned from, const struct radv_wddm2_queue *q, unsigned *calls)
{
   const uint32_t SIGNAL = BC250_HOST_SignalSynchronizationObjectFromGpu2;
   uint64_t written = 0, published = 0;
   bool ok = true;
   *calls = 0;
   for (unsigned i = from; i < h.n_ev; i++) {
      const struct event *e = &h.ev[i];
      if (e->op == BC250_HOST_SubmitCommand && e->context == q->context_h) {
         written = e->progress_write;
         published = 0;
      } else if (e->op == BC250_HOST_PUBLISH_PROGRESS && e->context == q->context_h) {
         published = e->value;
      } else if (e->op == SIGNAL && e->context == q->context_h) {
         (*calls)++;
         ok &= written && published == written;
      }
   }
   return ok && find_naming(from, SIGNAL, q->bc250_progress.handle) < 0;
}

static void
test_progress_gpu(void)
{
   void *const cookie = (void *)(uintptr_t)0xA0;
   const uint32_t SIGNAL = BC250_HOST_SignalSynchronizationObjectFromGpu2;
   const uint32_t SUBMIT = BC250_HOST_SubmitCommand, PUBLISH = BC250_HOST_PUBLISH_PROGRESS;
   clear_ib_env();
   clear_deferred_env();
   struct radv_wddm2_winsys *ws = make_gpu_ws(1);
   check(ws->bc250_progress_gpu && ws->bc250_merge_signals && !ws->bc250_gather_copy,
         "by default the GPU writes the progress fence (coalescing and IB2 calls on too)");
   struct radeon_winsys_ctx *c = new_ctx(ws);
   check(bind(ws, c, cookie) == VK_SUCCESS, "the queue binds");
   struct radv_wddm2_queue *q = gfx(c);
   const uint32_t progress = q->bc250_progress.handle;
   uint64_t va = fence_va(progress);
   check(va && q->bc250_progress_va == va && !ws->submit_stats.kernel_queues,
         "the queue keeps its fence's FenceValueGPUVirtualAddress 0x%" PRIx64 "; no queue on the kernel signal", va);
   watch(q);
   struct radeon_winsys_bo *bo[3];
   uint32_t *map[3];
   if (!pattern_bos(ws, 3, bo, map)) {
      check(false, "three mapped command BOs");
      return;
   }
   struct fake_cs fa, fb, fn;
   struct ac_cmdbuf *cs[2];

   /* One plain stream, no application signal: the IB1 calls it, pads, then writes progress 1. */
   unsigned mark = h.n_ev;
   cs[0] = fake_cs(&fa, bo[0], bo[0]->va, 16);
   check(submit(ws, c, 1, cs, 0, NULL, 0, NULL) == VK_SUCCESS, "one stream, no application signal");
   const uint32_t *ib1 = last_ib1(q);
   check(one_ib1(q, 16) && is_ib2_call(ib1, bo[0]->va, 16) && ib1[4] == NOP_4DW && !ib1[5] && !ib1[6] && !ib1[7] &&
            is_progress_write(ib1 + 8, va, 1),
         "an IB1 of 16 dwords in the gather slot: the IB2 call, the 4-dword NOP, then RELEASE_MEM %08x %08x %08x of "
         "progress 1 to the fence's GPU address, last",
         ib1 ? ib1[8] : 0, ib1 ? ib1[9] : 0, ib1 ? ib1[10] : 0);
   check(!count_op(mark, SIGNAL), "no kernel signal call at all (%u)", count_op(mark, SIGNAL));
   int sub = find_op(mark, SUBMIT, 0), pub = find_op(mark, PUBLISH, 0);
   check(sub >= 0 && sub < pub && event_is(pub, PUBLISH, q->context_h, progress, 1) && h.ev[sub].progress_write == 1,
         "order: the IB1, then the publication of progress 1");
   check(q->bc250_progress.wait_value == 1 && q->bc250_gather[0].retire_value == 1 && q->bc250_gather_index == 1 &&
            q->bc250_tracker->published == 1,
         "1 is the queue's last value, slot 0's retirement value and the tracker's published value");
   check(fence_value(progress) == 0 && gpu_run(1) == 1 && fence_value(progress) == 1,
         "the fence reads 0 until the GPU runs the IB1, then 1");

   /* Two streams and two application signals, one imported: one kernel call names just those two. */
   struct vk_wddm2_monitored_fence f1, f2, f3;
   app_fence(&f1);
   app_fence(&f2);
   app_fence(&f3);
   f2.shared_handle = (HANDLE)(uintptr_t)0x77; /* imported: opened from a shared handle */
   const struct vk_sync_signal s12[2] = {{.sync = &f1.base, .signal_value = 1}, {.sync = &f2.base, .signal_value = 5}};
   mark = h.n_ev;
   cs[0] = fake_cs(&fa, bo[0], bo[0]->va, 16);
   cs[1] = fake_cs(&fb, bo[1], bo[1]->va + 256, 24);
   check(submit(ws, c, 2, cs, 0, NULL, 2, s12) == VK_SUCCESS, "two streams, two application signals (f2 imported)");
   ib1 = last_ib1(q);
   check(one_ib1(q, 16) && is_ib2_call(ib1, bo[0]->va, 16) && is_ib2_call(ib1 + 4, bo[1]->va + 256, 24) &&
            is_progress_write(ib1 + 8, va, 2),
         "an IB1 of 16 dwords: two calls, then the write of progress 2 (no padding needed)");
   int sig = find_op(mark, SIGNAL, 0);
   check(count_op(mark, SIGNAL) == 1 && sig >= 0 && h.ev[sig].n_objs == 2 && h.ev[sig].objs[0] == f1.handle &&
            event_names(sig, f1.handle, 1) && event_names(sig, f2.handle, 5) && h.ev[sig].context == q->context_h,
         "one kernel call on the queue's context: f1 = 1, then the imported f2 = 5, nothing else");
   check(find_op(mark, SUBMIT, 0) < find_op(mark, PUBLISH, 0) && find_op(mark, PUBLISH, 0) < sig,
         "order: the IB1 that writes 2, the publication of 2, the application's call");
   check(radv_wddm2_ctx(c)->per_ip[AMD_IP_GFX].last_submission.handle == f1.handle &&
            radv_wddm2_ctx(c)->per_ip[AMD_IP_GFX].last_submission.wait_value == 1,
         "the context's last submission is the application's f1 = 1");

   /* 32 application signals: one call of 32, the most one call names (no room needed for progress). */
   struct vk_wddm2_monitored_fence many[32];
   struct vk_sync_signal many_signals[32];
   for (unsigned i = 0; i < 32; i++) {
      app_fence(&many[i]);
      many_signals[i] = (struct vk_sync_signal){.sync = &many[i].base, .signal_value = 1};
   }
   mark = h.n_ev;
   cs[0] = fake_cs(&fa, bo[0], bo[0]->va, 16);
   check(submit(ws, c, 1, cs, 0, NULL, 32, many_signals) == VK_SUCCESS, "one stream, 32 application signals");
   sig = find_op(mark, SIGNAL, 0);
   check(count_op(mark, SIGNAL) == 1 && sig >= 0 && h.ev[sig].n_objs == 32 && is_progress_write(last_ib1(q) + 8, va, 3),
         "one call of the 32 application fences; progress 3 in the IB1");

   /* A stream that calls an IB2 itself is copied, the write after it. */
   cs[0] = fake_cs(&fn, bo[2], bo[2]->va, 8);
   fn.cs.calls_ib2 = true;
   const uint64_t inline0 = ws->bc250_inline_submits;
   check(submit(ws, c, 1, cs, 0, NULL, 0, NULL) == VK_SUCCESS, "one stream that calls an IB2");
   ib1 = last_ib1(q);
   check(one_ib1(q, 16) && !memcmp(ib1, map[2], 8 * 4) && is_progress_write(ib1 + 8, va, 4) &&
            ws->bc250_inline_submits == inline0 + 1,
         "an IB1 of 16 dwords: its 8 dwords copied, then the write of progress 4; the copy counted");

   /* An empty stream, and a stream with no IB: the IB1 is the write alone. */
   cs[0] = fake_cs(&fn, bo[2], bo[2]->va, 0);
   check(submit(ws, c, 1, cs, 0, NULL, 0, NULL) == VK_SUCCESS && one_ib1(q, 8) && is_progress_write(last_ib1(q), va, 5),
         "an empty stream: the IB1 is the write of progress 5 alone, 8 dwords");
   cs[0] = fake_cs(&fn, bo[2], bo[2]->va, 8);
   fn.cs.num_ib_buffers = 0;
   check(submit(ws, c, 1, cs, 0, NULL, 0, NULL) == VK_SUCCESS && one_ib1(q, 8) && is_progress_write(last_ib1(q), va, 6),
         "a stream without an IB: the write of progress 6 alone");

   /* A submission without a stream signals the application's fence alone: no IB1, no write. */
   const struct vk_sync_signal s3 = {.sync = &f3.base, .signal_value = 1};
   mark = h.n_ev;
   check(submit(ws, c, 0, NULL, 0, NULL, 1, &s3) == VK_SUCCESS && !count_op(mark, SUBMIT) && count_op(mark, SIGNAL) == 1 &&
            event_is(find_op(mark, SIGNAL, 0), SIGNAL, q->context_h, f3.handle, 1) &&
            h.ev[find_op(mark, SIGNAL, 0)].n_objs == 1 && q->bc250_progress.wait_value == 6,
         "a submission without a stream: one call naming f3 alone, progress stays at 6");

   /* The trace of a packed IB1 names the write. */
   ws->bc250_trace_submits = true;
   cs[0] = fake_cs(&fa, bo[0], bo[0]->va, 16);
   check(submit(ws, c, 1, cs, 0, NULL, 0, NULL) == VK_SUCCESS && is_progress_write(last_ib1(q) + 8, va, 7),
         "with BC250_TRACE_SUBMITS the submission is the same (progress 7)");
   ws->bc250_trace_submits = false;

   /* The fake GPU: the writes land in submission order, each the IB1's last packet, the KMD's packet. */
   bool all_to_progress = true;
   for (unsigned i = 0; i < h.n_writes; i++)
      all_to_progress &= h.writes[i].va == va && h.writes[i].value == i + 1;
   check(gpu_run(64) == 6 && fence_value(progress) == 7 && h.rm_packets == 7 && !h.rm_not_last && !h.rm_bad &&
            all_to_progress,
         "7 IB1s, 7 RELEASE_MEM packets of 1..7 to the progress fence, each last, none malformed; it reads 7");
   unsigned calls = 0;
   check(signals_behind_writes(0, q, &calls) && calls == 3,
         "each of the %u application calls comes after the IB1 that writes, and the publication of, the progress "
         "value its work retires with; no call names the progress fence",
         calls);
   check(ws->submit_stats.submits == 7 && ws->submit_stats.progress_gpu == 7 && !ws->submit_stats.progress_merged &&
            !ws->submit_stats.progress_separate && ws->submit_stats.signal_calls == 3 &&
            ws->submit_stats.signal_objects == 35,
         "counted: 7 submissions, 7 values written by the GPU, none signalled by the kernel, 3 calls of 35 fences");

   /* The summary's submit line. */
   summary_due_now(ws);
   const long lm = log_mark();
   cs[0] = fake_cs(&fa, bo[0], bo[0]->va, 16);
   submit(ws, c, 1, cs, 0, NULL, 0, NULL);
   char line[4096];
   check_log(log_lines(lm, "submit: submits=7 progress_separate=0 progress_merged=0 signal_calls=3 signal_objects=35 ",
                       line, sizeof(line)) == 1 &&
                has(line, " coalesce=on progress_fence=gpu progress_gpu=7 kernel_queues=0") &&
                has(line, " splits=0 split_parts=0 split_refused=0"),
             "the summary's submit line: %.400s", line);
   check(split_counts(ws, 0, 0, 0), "BD-564: below the IB_SIZE field no submission splits (0, 0, 0)");

   gpu_run(64);
   check(unbind(ws, c, cookie) == VK_SUCCESS, "the queue unbinds, its work retired");
   ws->base.ctx_destroy(c);
   for (unsigned i = 0; i < 3; i++)
      ws->base.buffer_destroy(&ws->base, bo[i]);
   check(!live(h.contexts, h.n_contexts, false) && !live(h.syncs, h.n_syncs, false) && !live(h.allocs, h.n_allocs, false),
         "nothing left");
   contract();

#if defined(AMDGPU_WDDM_LAB_FLAVOUR)
   /* BC250_IB_NOCOPY=0: the IB1 copies the streams, the write after them. */
   _putenv_s("BC250_IB_NOCOPY", "0");
   ws = make_gpu_ws(1);
   clear_ib_env();
   check(ws->bc250_gather_copy && ws->bc250_progress_gpu, "BC250_IB_NOCOPY=0 with the GPU write");
   c = new_ctx(ws);
   bind(ws, c, cookie);
   q = gfx(c);
   va = fence_va(q->bc250_progress.handle);
   watch(q);
   if (!pattern_bos(ws, 2, bo, map)) {
      check(false, "two mapped command BOs");
      return;
   }
   cs[0] = fake_cs(&fa, bo[0], bo[0]->va, 16);
   cs[1] = fake_cs(&fb, bo[1], bo[1]->va + 256, 24);
   check(submit(ws, c, 2, cs, 0, NULL, 0, NULL) == VK_SUCCESS, "two streams");
   ib1 = last_ib1(q);
   check(one_ib1(q, 48) && !memcmp(ib1, map[0], 16 * 4) && !memcmp(ib1 + 16, (const uint8_t *)map[1] + 256, 24 * 4) &&
            is_progress_write(ib1 + 40, va, 1),
         "an IB1 of 48 dwords: both streams copied, then the write of progress 1");
   check(submit(ws, c, 1, cs, 0, NULL, 0, NULL) == VK_SUCCESS && one_ib1(q, 24) && !memcmp(last_ib1(q), map[0], 16 * 4) &&
            is_progress_write(last_ib1(q) + 16, va, 2),
         "one stream: copied too (24 dwords), then the write of progress 2");
   gpu_run(64);
   check(fence_value(q->bc250_progress.handle) == 2 && !h.rm_not_last && !h.rm_bad, "the GPU wrote 2, last in each IB1");
   unbind(ws, c, cookie);
   ws->base.ctx_destroy(c);
   for (unsigned i = 0; i < 2; i++)
      ws->base.buffer_destroy(&ws->base, bo[i]);
   contract();
#endif
}

/* The waits that use the progress value with the GPU writing it: a held BO, the cap, teardown, a gather slot's
 * reuse and the idle wait all wait for the GPU's write, and no kernel call ever names the fence. */
static void
test_progress_gpu_hold(void)
{
   void *const cookie_a = (void *)(uintptr_t)0xA0, *const cookie_b = (void *)(uintptr_t)0xB0;
   const uint32_t SIGNAL = BC250_HOST_SignalSynchronizationObjectFromGpu2;
   const uint32_t CPU_WAIT = BC250_HOST_WaitForSynchronizationObjectFromCpu;
   clear_ib_env();
   clear_deferred_env();
   struct radv_wddm2_winsys *ws = make_gpu_ws(1);
   ws->deferred.cap_bytes = 1ull << 20; /* as BC250_DEFERRED_CAP_MB=1 in a lab build */
   check(ws->bc250_progress_gpu && ws->deferred.enabled, "the GPU write, deferred destruction, a 1 MiB cap");
   struct radeon_winsys_ctx *a = new_ctx(ws);
   bind(ws, a, cookie_a);
   struct radv_wddm2_queue *qa = gfx(a);
   const uint32_t a_progress = qa->bc250_progress.handle;
   watch(qa);
   struct radeon_winsys_bo *bo[1];
   uint32_t *map[1];
   if (!pattern_bos(ws, 1, bo, map)) {
      check(false, "a mapped command BO");
      return;
   }
   struct fake_cs fc;
   struct ac_cmdbuf *cs = fake_cs(&fc, bo[0], bo[0]->va, 16);
   struct vk_wddm2_monitored_fence f;
   app_fence(&f);

   /* A BO destroyed behind progress 1 is held until the progress fence reads 1. */
   struct radeon_winsys_bo *x = held_bo(ws);
   const uint32_t x_h = x->handle;
   const struct vk_sync_signal s1 = {.sync = &f.base, .signal_value = 1};
   check(submit(ws, a, 1, &cs, 0, NULL, 1, &s1) == VK_SUCCESS, "A submits and signals f = 1");
   ws->base.buffer_destroy(&ws->base, x);
   check(alloc_live(x_h) && ws->deferred.count == 1 && qa->bc250_tracker->published == 1,
         "a BO destroyed now is held (A published 1)");
   *f.value_map = 1;
   radv_wddm2_deferred_drain(ws);
   check(alloc_live(x_h) && ws->deferred.count == 1,
         "f reads 1, the progress fence 0: still held (the hold reads the progress fence alone)");
   gpu_run(1);
   unsigned mark = h.n_ev;
   radv_wddm2_deferred_drain(ws);
   check(!alloc_live(x_h) && find_destroy(mark, x_h) >= 0 && !ws->deferred.count,
         "the GPU's write of 1 releases it");

   /* The cap with the GPU writing the progress value: 1.25 MiB held, and still nothing released for the
    * cap's sake (R7). The GPU's own write is what releases them. */
   struct radeon_winsys_bo *c1 = sized_bo(ws, 512 * 1024, HELD_FLAGS, 0), *c2 = sized_bo(ws, 768 * 1024, HELD_FLAGS, 0);
   const uint32_t c1_h = c1->handle, c2_h = c2->handle;
   const struct vk_sync_signal s2 = {.sync = &f.base, .signal_value = 2};
   check(submit(ws, a, 1, &cs, 0, NULL, 1, &s2) == VK_SUCCESS, "A signals f = 2");
   ws->base.buffer_destroy(&ws->base, c1);
   mark = h.n_ev;
   ws->base.buffer_destroy(&ws->base, c2);
   check(!count_op(mark, CPU_WAIT) && alloc_live(c1_h) && alloc_live(c2_h) && ws->deferred.count == 2 &&
            ws->deferred.cap_reports == 1,
         "over the cap: no CPU wait, nothing released, one report");
   gpu_run(2);
   mark = h.n_ev;
   radv_wddm2_deferred_drain(ws);
   check(!alloc_live(c1_h) && !alloc_live(c2_h) && !ws->deferred.count && fence_value(a_progress) == 2,
         "the GPU's write of 2 releases both");

   /* Teardown: the CPU waits for progress 3. */
   struct radeon_winsys_bo *t = held_bo(ws);
   const uint32_t t_h = t->handle;
   const struct vk_sync_signal s3 = {.sync = &f.base, .signal_value = 3};
   check(submit(ws, a, 1, &cs, 0, NULL, 1, &s3) == VK_SUCCESS, "A signals f = 3");
   ws->base.buffer_destroy(&ws->base, t);
   mark = h.n_ev;
   radv_wddm2_deferred_finish(ws);
   const int tw = find_op(mark, CPU_WAIT, 0);
   check(cpu_wait_is(tw, a_progress, 3) && tw < find_destroy(mark, t_h) && !alloc_live(t_h) &&
            !ws->deferred.leaked_ranges && fence_value(a_progress) == 3,
         "teardown CPU-waits for the GPU's write of 3, then releases the BO, no range leaked");

   /* The gather slots: B fills its 16 with no CPU wait; slot 0 comes round before the write of 1 and takes
    * another BO, with no CPU wait either (BD-254). */
   struct radeon_winsys_ctx *b = new_ctx(ws);
   bind(ws, b, cookie_b);
   struct radv_wddm2_queue *qb = gfx(b);
   const uint32_t b_progress = qb->bc250_progress.handle;
   const uint64_t b_va = fence_va(b_progress);
   watch(qb);
   const unsigned fill = h.n_ev;
   for (unsigned i = 0; i < ws->bc250_gather_slots; i++)
      submit(ws, b, 1, &cs, 0, NULL, 0, NULL);
   const uint32_t *slot0 = (const uint32_t *)qb->bc250_gather[0].map;
   /* The gather BOs' allocations wait for the paging fence; nothing waits for progress. */
   check(find_op(fill, CPU_WAIT, b_progress) < 0 && !count_op(fill, SIGNAL) && !qb->bc250_gather_index &&
            qb->bc250_progress.wait_value == ws->bc250_gather_slots && !fence_value(b_progress) &&
            is_progress_write(slot0 + 8, b_va, 1),
         "B fills its %u slots: no CPU wait, no kernel signal, the GPU ran none, slot 0 still writes 1",
         ws->bc250_gather_slots);
   mark = h.n_ev;
   check(submit(ws, b, 1, &cs, 0, NULL, 0, NULL) == VK_SUCCESS, "B's next submission");
   check(find_op(mark, CPU_WAIT, b_progress) < 0 && find_op(mark, BC250_HOST_SubmitCommand, 0) >= 0 &&
            ws->submit_stats.gather_busy == 1 && !fence_value(b_progress) && qb->bc250_gather_spare_count == 1 &&
            (const uint32_t *)qb->bc250_gather_spare[0].map == slot0 && qb->bc250_gather_spare[0].retire_value == 1,
         "slot 0 comes round before B's progress 1: no CPU wait for progress, the GPU ran nothing, and the busy BO "
         "waits among the spares for 1");
   check(is_progress_write(slot0 + 8, b_va, 1) &&
            is_progress_write((const uint32_t *)qb->bc250_gather[0].map + 8, b_va, ws->bc250_gather_slots + 1) &&
            qb->bc250_gather[0].retire_value == ws->bc250_gather_slots + 1,
         "the busy BO still writes 1; slot 0's new BO holds the IB1 that writes %u", ws->bc250_gather_slots + 1);

   /* The idle wait: the application's last fence, then progress. */
   struct vk_wddm2_monitored_fence g;
   app_fence(&g);
   const struct vk_sync_signal sg = {.sync = &g.base, .signal_value = 1};
   check(submit(ws, b, 1, &cs, 0, NULL, 1, &sg) == VK_SUCCESS, "B signals g = 1");
   const uint64_t last = qb->bc250_progress.wait_value;
   mark = h.n_ev;
   check(ws->base.ctx_wait_idle(b, AMD_IP_GFX, 0), "B waits idle");
   const int wg = find_op(mark, CPU_WAIT, g.handle), wp = find_op(mark, CPU_WAIT, b_progress);
   check(cpu_wait_is(wg, g.handle, 1) && cpu_wait_is(wp, b_progress, last) && wg < wp && fence_value(b_progress) == last,
         "the idle wait: g = 1, then B's progress %" PRIu64 ", which the GPU wrote", last);

   unsigned calls = 0;
   check(signals_behind_writes(0, qa, &calls) && calls == 3 && signals_behind_writes(0, qb, &calls) && calls == 1,
         "every application call comes after its IB1's write and publication; no kernel call names either progress fence");
   check(!h.rm_not_last && !h.rm_bad && ws->submit_stats.progress_gpu == ws->submit_stats.submits &&
            !ws->submit_stats.progress_merged && !ws->submit_stats.progress_separate,
         "every value written by the GPU (%" PRIu64 "), none by the kernel", ws->submit_stats.progress_gpu);
   check(unbind(ws, a, cookie_a) == VK_SUCCESS && unbind(ws, b, cookie_b) == VK_SUCCESS, "both queues unbind");
   ws->base.ctx_destroy(a);
   ws->base.ctx_destroy(b);
   ws->base.buffer_destroy(&ws->base, bo[0]);
   check(!live(h.allocs, h.n_allocs, false) && !ws->deferred.count, "nothing held, no allocation left");
   contract();
}

/* Five submissions of every shape on c's queue (one stream, one with an application signal, two streams,
 * one with a signal again, two with a signal). With gpu each IB1 ends with the write of its value and no
 * kernel call names the progress fence; without, no IB1 holds a RELEASE_MEM, each value is in a kernel
 * call, and a single stream is launched where it is. */
static bool
mixed_submissions(struct radv_wddm2_winsys *ws, struct radeon_winsys_ctx *c, struct radeon_winsys_bo *const *bo, bool gpu)
{
   const uint32_t SIGNAL = BC250_HOST_SignalSynchronizationObjectFromGpu2;
   struct radv_wddm2_queue *q = gfx(c);
   const uint32_t progress = q->bc250_progress.handle;
   struct vk_wddm2_monitored_fence f;
   app_fence(&f);
   struct fake_cs fa, fb;
   struct ac_cmdbuf *cs[2];
   bool ok = true;
   for (unsigned k = 0; k < 5; k++) {
      const unsigned rm0 = h.rm_packets, mark = h.n_ev;
      const unsigned n = k == 2 || k == 4 ? 2 : 1;
      const bool signals = k == 1 || k == 3 || k == 4;
      cs[0] = fake_cs(&fa, bo[0], bo[0]->va, 16);
      cs[1] = fake_cs(&fb, bo[1], bo[1]->va, 16);
      const struct vk_sync_signal s = {.sync = &f.base, .signal_value = k + 1};
      if (submit(ws, c, n, cs, 0, NULL, signals ? 1 : 0, &s) != VK_SUCCESS)
         return false;
      const uint64_t value = q->bc250_progress.wait_value;
      const int sub = find_op(mark, BC250_HOST_SubmitCommand, 0);
      const int own = find_naming(mark, SIGNAL, progress);
      if (gpu)
         ok &= sub >= 0 && h.ev[sub].progress_write == value && own < 0 && h.rm_packets == rm0 + 1 &&
               count_op(mark, SIGNAL) == (signals ? 1u : 0u);
      else
         ok &= sub >= 0 && h.rm_packets == rm0 && own >= 0 && event_names(own, progress, value) &&
               (n == 2 || h.ev[sub].value == bo[0]->va);
   }
   return ok && !h.rm_bad;
}

static void
test_progress_gpu_fallback(void)
{
   void *const cookie = (void *)(uintptr_t)0xA0;
   struct radeon_winsys_bo *bo[2];
   uint32_t *map[2];
   clear_ib_env();
   clear_deferred_env();
   struct radv_wddm2_winsys *ws;
   struct radeon_winsys_ctx *c;

#if defined(AMDGPU_WDDM_LAB_FLAVOUR)
   /* BC250_PROGRESS_FENCE=kernel: the kernel signals the fence, as version 2 did, though the host gives an
    * address; a choice of the knob is not a fallback. */
   _putenv_s("BC250_PROGRESS_FENCE", "kernel");
   long lm = log_mark();
   ws = make_gpu_ws(1);
   clear_deferred_env();
   check(!ws->bc250_progress_gpu && log_lines(lm, " progress_fence=kernel(env)", NULL, 0) == 1,
         "BC250_PROGRESS_FENCE=kernel, and the header says so");
   c = new_ctx(ws);
   bind(ws, c, cookie);
   watch(gfx(c));
   check(!gfx(c)->bc250_progress_va && fence_va(gfx(c)->bc250_progress.handle) && !ws->submit_stats.kernel_queues,
         "the queue leaves the address unused; no fallback counted");
   if (!pattern_bos(ws, 2, bo, map)) {
      check(false, "two mapped command BOs");
      return;
   }
   check(mixed_submissions(ws, c, bo, false), "five submissions of every shape: the kernel signals each value, no write");
   check(ws->submit_stats.progress_merged == 3 && ws->submit_stats.progress_separate == 2 && !ws->submit_stats.progress_gpu,
         "3 values merged into the application's call, 2 in calls of their own, as version 2");
   retire(gfx(c)->bc250_progress.handle, gfx(c)->bc250_progress.wait_value);
   unbind(ws, c, cookie);
   ws->base.ctx_destroy(c);
   for (unsigned i = 0; i < 2; i++)
      ws->base.buffer_destroy(&ws->base, bo[i]);
   contract();
#endif

   /* No usable address, or BC250_IB_DWORDS (it may cut the write off): that queue keeps the kernel signal for
    * its life, counted as a fallback. */
   static const struct {
      unsigned mode;
      const char *ib_dwords;
      const char *what;
   } cases[] = {
      {0, NULL, "no FenceValueGPUVirtualAddress"},
      {2, NULL, "an address off its 8-byte alignment"},
      {3, NULL, "an address beyond 48 bits"},
#if defined(AMDGPU_WDDM_LAB_FLAVOUR)
      {1, "4096", "BC250_IB_DWORDS=4096"},
#endif
   };
   for (unsigned k = 0; k < ARRAY_SIZE(cases); k++) {
      clear_ib_env();
      if (cases[k].ib_dwords)
         _putenv_s("BC250_IB_DWORDS", cases[k].ib_dwords);
      ws = make_gpu_ws(cases[k].mode);
      clear_ib_env();
      c = new_ctx(ws);
      bind(ws, c, cookie);
      struct radv_wddm2_queue *q = gfx(c);
      watch(q);
      if (!pattern_bos(ws, 2, bo, map)) {
         check(false, "two mapped command BOs");
         return;
      }
      check(ws->bc250_progress_gpu && !q->bc250_progress_va && ws->submit_stats.kernel_queues == 1,
            "%s: the GPU write asked for, the queue on the kernel signal, one fallback counted", cases[k].what);
      check(mixed_submissions(ws, c, bo, false), "%s: every value signalled by the kernel, no write in any IB1",
            cases[k].what);
      retire(q->bc250_progress.handle, q->bc250_progress.wait_value);
      unbind(ws, c, cookie);
      ws->base.ctx_destroy(c);
      for (unsigned i = 0; i < 2; i++)
         ws->base.buffer_destroy(&ws->base, bo[i]);
      contract();
   }

   /* Per-IP guard: BC250_PROGRESS_RM_DW1 is a GFX10..GFX11_5 GFX/COMPUTE RELEASE_MEM packet. Unsupported
    * generations (GFX9, GFX12, CLASS_UNKNOWN) and non-GFX/COMPUTE IPs fall back to kernel signals,
    * while GFX10_3, GFX11, and GFX11_5 retain the GPU write on both GFX and COMPUTE queues. */
   {
      static const struct {
         enum amd_gfx_level level;
         const char *name;
      } ip_fallbacks[] = {
         {CLASS_UNKNOWN, "CLASS_UNKNOWN"},
         {GFX9, "GFX9"},
         {GFX12, "GFX12"},
      };
      for (unsigned k = 0; k < ARRAY_SIZE(ip_fallbacks); k++) {
         ws = make_gpu_ws(1);
         ws->gpu_info.gfx_level = ip_fallbacks[k].level;
         c = new_ctx(ws);
         bind(ws, c, cookie);
         struct radv_wddm2_queue *q = gfx(c);
         watch(q);
         if (!pattern_bos(ws, 2, bo, map)) {
            check(false, "two mapped command BOs");
            return;
         }
         check(ws->bc250_progress_gpu && !q->bc250_progress_va && ws->submit_stats.kernel_queues == 1,
               "%s: GFX10/GFX11 RELEASE_MEM refused, queue falls back to kernel signal", ip_fallbacks[k].name);
         check(mixed_submissions(ws, c, bo, false), "%s: every value signalled by the kernel, no write in any IB1",
               ip_fallbacks[k].name);
         retire(q->bc250_progress.handle, q->bc250_progress.wait_value);
         unbind(ws, c, cookie);
         ws->base.ctx_destroy(c);
         for (unsigned i = 0; i < 2; i++)
            ws->base.buffer_destroy(&ws->base, bo[i]);
         contract();
      }
      static const struct {
         enum amd_gfx_level level;
         const char *name;
      } ip_supported[] = {
         {GFX10_3, "GFX10_3"},
         {GFX11, "GFX11"},
         {GFX11_5, "GFX11_5"},
      };
      for (unsigned k = 0; k < ARRAY_SIZE(ip_supported); k++) {
         ws = make_gpu_ws(1);
         ws->gpu_info.gfx_level = ip_supported[k].level;
         ws->gpu_info.ip[AMD_IP_COMPUTE].num_queues = 1;
         c = new_ctx(ws);
         bind(ws, c, cookie);
         struct radv_wddm2_queue *qg = gfx(c);
         check(qg->bc250_progress_va && qg->bc250_progress_va == fence_va(qg->bc250_progress.handle) &&
               !ws->submit_stats.kernel_queues,
               "%s GFX queue keeps GPU progress write", ip_supported[k].name);
         void *const cookie_c = (void *)(uintptr_t)(0xA1u + k);
         struct radeon_winsys_ctx *c2 = new_ctx(ws);
         check(bind_ip(ws, c2, AMD_IP_COMPUTE, cookie_c) == VK_SUCCESS, "%s COMPUTE bind", ip_supported[k].name);
         struct radv_wddm2_queue *qc = &radv_wddm2_ctx(c2)->per_ip[AMD_IP_COMPUTE].queue;
         check(qc->bc250_progress_va && qc->bc250_progress_va == fence_va(qc->bc250_progress.handle) &&
               !ws->submit_stats.kernel_queues,
               "%s COMPUTE queue keeps GPU progress write", ip_supported[k].name);
         unbind(ws, c2, cookie_c);
         ws->base.ctx_destroy(c2);
         unbind(ws, c, cookie);
         ws->base.ctx_destroy(c);
         contract();
      }
   }

   /* The mode is fixed per binding: a queue on the GPU write keeps it through submissions of every shape,
    * and a rebind takes the new fence's address and starts its values over at 1. */
   ws = make_gpu_ws(1);
   c = new_ctx(ws);
   bind(ws, c, cookie);
   struct radv_wddm2_queue *q = gfx(c);
   watch(q);
   if (!pattern_bos(ws, 2, bo, map)) {
      check(false, "two mapped command BOs");
      return;
   }
   const uint64_t old_va = q->bc250_progress_va;
   check(old_va && mixed_submissions(ws, c, bo, true) && mixed_submissions(ws, c, bo, true),
         "ten submissions of every shape: each IB1 ends with the write, the kernel never names the fence");
   gpu_run(64);
   check(unbind(ws, c, cookie) == VK_SUCCESS && !q->bc250_progress_va, "the unbind clears the queue, address included");
   check(bind(ws, c, cookie) == VK_SUCCESS && q->bc250_progress_va && q->bc250_progress_va != old_va &&
            q->bc250_progress_va == fence_va(q->bc250_progress.handle),
         "the rebind takes the new fence's address");
   struct fake_cs fa;
   struct ac_cmdbuf *cs = fake_cs(&fa, bo[0], bo[0]->va, 16);
   check(submit(ws, c, 1, &cs, 0, NULL, 0, NULL) == VK_SUCCESS && is_progress_write(last_ib1(q) + 8, q->bc250_progress_va, 1),
         "its first IB1 writes 1 to the new address");
   gpu_run(64);
   check(fence_value(q->bc250_progress.handle) == 1 && !h.rm_bad, "the new fence reads 1");
   unbind(ws, c, cookie);
   ws->base.ctx_destroy(c);
   for (unsigned i = 0; i < 2; i++)
      ws->base.buffer_destroy(&ws->base, bo[i]);
   contract();
}

/* What the GPU write changes when things go wrong: an IB1 that never completes, the lost device's UINT64_MAX,
 * a refused SubmitCommand, a failed application call or publication, and the end of the 64-bit count. */
static void
test_progress_gpu_loss(void)
{
   void *const cookie = (void *)(uintptr_t)0xA0;
   const uint32_t SUBMIT = BC250_HOST_SubmitCommand, PUBLISH = BC250_HOST_PUBLISH_PROGRESS;
   const uint32_t CPU_WAIT = BC250_HOST_WaitForSynchronizationObjectFromCpu;
   clear_ib_env();
   clear_deferred_env();
   struct radv_wddm2_winsys *ws = make_gpu_ws(1);
   struct radeon_winsys_ctx *a = new_ctx(ws);
   bind(ws, a, cookie);
   struct radv_wddm2_queue *qa = gfx(a);
   const uint32_t a_progress = qa->bc250_progress.handle;
   const uint64_t va = qa->bc250_progress_va;
   watch(qa);
   struct radeon_winsys_bo *bo[1];
   uint32_t *map[1];
   if (!pattern_bos(ws, 1, bo, map)) {
      check(false, "a mapped command BO");
      return;
   }
   struct fake_cs fc;
   struct ac_cmdbuf *cs = fake_cs(&fc, bo[0], bo[0]->va, 16);

   /* The IB1s never complete (a hung GPU): no value is ever written. Slot 0 comes round again before its job
    * retires: the submission takes another BO and goes out, with no CPU wait (BD-254), and the busy BO keeps
    * its IB1 among the spares. */
   struct radeon_winsys_bo *x = held_bo(ws);
   const uint32_t x_h = x->handle;
   for (unsigned i = 0; i < ws->bc250_gather_slots; i++)
      submit(ws, a, 1, &cs, 0, NULL, 0, NULL);
   ws->base.buffer_destroy(&ws->base, x);
   const uint32_t *slot0 = (const uint32_t *)qa->bc250_gather[0].map;
   unsigned mark = h.n_ev;
   VkResult r = submit(ws, a, 1, &cs, 0, NULL, 0, NULL);
   check(r == VK_SUCCESS && find_op(mark, CPU_WAIT, a_progress) < 0 && count_op(mark, SUBMIT) == 1 &&
            count_op(mark, PUBLISH) == 1 && qa->bc250_progress.wait_value == ws->bc250_gather_slots + 1 &&
            qa->bc250_gather_index == 1 && qa->bc250_gather_spare_count == 1 &&
            qa->bc250_gather_spare[0].retire_value == 1 && is_progress_write(slot0 + 8, va, 1),
         "slot 0 busy on a hung GPU: no CPU wait, the IB1 goes out from a new BO, the busy one kept with its "
         "write of 1");
   radv_wddm2_deferred_drain(ws);
   check(alloc_live(x_h) && ws->deferred.count == 1, "a BO destroyed meanwhile stays held: nothing was written");
   mark = h.n_ev;
   fail_calls(CPU_WAIT, 1);
   radv_wddm2_deferred_finish(ws);
   no_failures();
   check(!alloc_live(x_h) && !ws->deferred.count && ws->deferred.leaked_ranges == 1 &&
            !count_op(mark, BC250_HOST_FreeGpuVirtualAddress),
         "teardown's failed wait gives the allocation to the OS and leaks the range, counted");

   /* The KMD's refusal of an IB1 (its 500 ms ring bound, WddmFailSubmission) or a TDR ends in the device's
    * removal, and dxgkrnl's UINT64_MAX in every fence. R4: that value is not documented as a loss marker
    * and is no proof of completion, so the held range stays held; the submission is still refused and the
    * loss still reported, which is what a lost device really tells this driver. */
   struct radeon_winsys_bo *y = held_bo(ws);
   const uint32_t y_h = y->handle;
   ws->base.buffer_destroy(&ws->base, y);
   check(alloc_live(y_h) && ws->deferred.count == 1, "another BO held behind the unwritten values");
   retire(a_progress, UINT64_MAX);
   mark = h.n_ev;
   check(submit(ws, a, 1, &cs, 0, NULL, 0, NULL) == VK_ERROR_DEVICE_LOST && !count_op(mark, SUBMIT) &&
            count_op(mark, BC250_HOST_REPORT_LOST) >= 1,
         "a progress fence reading UINT64_MAX: the next submission is refused, the loss reported, nothing goes out");
   mark = h.n_ev;
   radv_wddm2_deferred_drain(ws);
   check(alloc_live(y_h) && ws->deferred.count == 1 && !count_op(mark, BC250_HOST_FreeGpuVirtualAddress),
         "and it releases nothing: UINT64_MAX retires no value");
   check(unbind(ws, a, cookie) == VK_ERROR_DEVICE_LOST, "the unbind of the lost queue keeps its objects");
   ws->base.ctx_destroy(a);

   /* A refused SubmitCommand: the value is not consumed; the next submission writes it. */
   ws = make_gpu_ws(1);
   a = new_ctx(ws);
   bind(ws, a, cookie);
   qa = gfx(a);
   watch(qa);
   if (!pattern_bos(ws, 1, bo, map)) {
      check(false, "a mapped command BO");
      return;
   }
   cs = fake_cs(&fc, bo[0], bo[0]->va, 16);
   check(submit(ws, a, 1, &cs, 0, NULL, 0, NULL) == VK_SUCCESS, "progress 1");
   mark = h.n_ev;
   fail_calls(SUBMIT, 1);
   r = submit(ws, a, 1, &cs, 0, NULL, 0, NULL);
   no_failures();
   check(r == VK_ERROR_DEVICE_LOST && !count_op(mark, PUBLISH) && qa->bc250_progress.wait_value == 1 &&
            qa->bc250_gather_index == 1 && ws->submit_stats.progress_gpu == 1 && qa->bc250_tracker->published == 2,
         "a refused IB1 loses the device: 2 not published to the embedder, slot 1 not advanced, the tracker holds 2");
   mark = h.n_ev;
   check(submit(ws, a, 1, &cs, 0, NULL, 0, NULL) == VK_SUCCESS && h.ev[find_op(mark, SUBMIT, 0)].progress_write == 2 &&
            qa->bc250_progress.wait_value == 2 && qa->bc250_gather[1].retire_value == 2,
         "the next submission writes 2 from slot 1");

#ifdef NDEBUG
   /* The application's call fails after an accepted IB1: device lost, but the GPU writes the value anyway,
    * so the queue keeps track of its work (version 2's merged call had to stop the queue). */
   struct vk_wddm2_monitored_fence k;
   app_fence(&k);
   const struct vk_sync_signal sk = {.sync = &k.base, .signal_value = 1};
   mark = h.n_ev;
   fail_calls(BC250_HOST_SignalSynchronizationObjectFromGpu2, 1);
   r = submit(ws, a, 1, &cs, 0, NULL, 1, &sk);
   no_failures();
   check(r == VK_ERROR_DEVICE_LOST && !qa->bc250_submit_failed && qa->bc250_progress.wait_value == 3 &&
            qa->bc250_gather[2].retire_value == 3 && qa->bc250_gather_index == 3 &&
            event_is(find_op(mark, PUBLISH, 0), PUBLISH, qa->context_h, qa->bc250_progress.handle, 3),
         "the application's call fails: device lost, progress 3 published and slot 2 retiring with it");
   check(submit(ws, a, 1, &cs, 0, NULL, 0, NULL) == VK_SUCCESS && qa->bc250_progress.wait_value == 4,
         "the queue still submits (progress 4)");

   /* The embedder's publication fails: the queue stops, as in version 2. */
   mark = h.n_ev;
   fail_calls(PUBLISH, 1);
   r = submit(ws, a, 1, &cs, 0, NULL, 0, NULL);
   no_failures();
   check(r == VK_ERROR_DEVICE_LOST && qa->bc250_submit_failed, "a failed publication of 5: device lost, the queue stops");
   mark = h.n_ev;
   check(submit(ws, a, 1, &cs, 0, NULL, 0, NULL) == VK_ERROR_DEVICE_LOST && !count_op(mark, SUBMIT),
         "it refuses further work, no IB1 goes out");
   check(unbind(ws, a, cookie) == VK_ERROR_DEVICE_LOST, "its unbind keeps everything (its work cannot be tracked)");
   ws->base.ctx_destroy(a);
#endif

   /* The end of the count: UINT64_MAX is the lost device's value and is never written. */
   ws = make_gpu_ws(1);
   a = new_ctx(ws);
   bind(ws, a, cookie);
   qa = gfx(a);
   watch(qa);
   if (!pattern_bos(ws, 1, bo, map)) {
      check(false, "a mapped command BO");
      return;
   }
   cs = fake_cs(&fc, bo[0], bo[0]->va, 16);
   qa->bc250_progress.wait_value = UINT64_MAX - 2;
   retire(qa->bc250_progress.handle, UINT64_MAX - 2);
   mark = h.n_ev;
   check(submit(ws, a, 1, &cs, 0, NULL, 0, NULL) == VK_SUCCESS && h.ev[find_op(mark, SUBMIT, 0)].progress_write == UINT64_MAX - 1 &&
            is_progress_write(last_ib1(qa) + 8, qa->bc250_progress_va, UINT64_MAX - 1),
         "the last value, UINT64_MAX - 1, is written (data 0xFFFFFFFE 0xFFFFFFFF)");
   gpu_run(64);
   const uint64_t published = qa->bc250_tracker->published;
   mark = h.n_ev;
   check(submit(ws, a, 1, &cs, 0, NULL, 0, NULL) == VK_ERROR_DEVICE_LOST && !count_op(mark, SUBMIT) &&
            !count_op(mark, PUBLISH) && qa->bc250_tracker->published == published && qa->bc250_progress.wait_value == UINT64_MAX - 1,
         "the next would be UINT64_MAX: refused before the tracker, the slot or the kernel hear of it");
   check(unbind(ws, a, cookie) == VK_SUCCESS, "the queue unbinds, its last value retired");
   ws->base.ctx_destroy(a);
   ws->base.buffer_destroy(&ws->base, bo[0]);
   contract();
}

/* The costs on this host's CPU, as INFO lines: a submission of one stream and of two, with no application
 * signal and with two (the LOW profile of session 225: about two application fences per submission), the
 * progress fence written by the GPU and signalled by the kernel; with the host calls each one makes. */
static void
test_progress_gpu_cost(void)
{
   LAB_FLAVOUR_ONLY();
   void *const cookie = (void *)(uintptr_t)0xA0;
   LARGE_INTEGER frequency, t0, t1;
   QueryPerformanceFrequency(&frequency);
   const double ns_per_tick = 1e9 / (double)frequency.QuadPart;
   clear_ib_env();
   clear_deferred_env();
   enum { N = 20000 };
   static const char *const shapes[4] = {"1 stream, no signal", "1 stream, 2 signals", "2 streams, no signal",
                                         "2 streams, 2 signals"};
   double ns[2][4];
   double calls[2][4];
   bool no_split = true;
   for (unsigned mode = 0; mode < 2; mode++) {
      _putenv_s("BC250_PROGRESS_FENCE", mode ? "kernel" : "gpu");
      struct radv_wddm2_winsys *ws = make_gpu_ws(1);
      clear_deferred_env();
      h.recycle = true;
      struct radeon_winsys_ctx *c = new_ctx(ws);
      bind(ws, c, cookie);
      struct radv_wddm2_queue *q = gfx(c);
      uint64_t *const progress = &find(h.syncs, h.n_syncs, q->bc250_progress.handle)->value;
      struct radeon_winsys_bo *bo[2];
      uint32_t *map[2];
      if (!pattern_bos(ws, 2, bo, map)) {
         check(false, "two mapped command BOs");
         return;
      }
      struct fake_cs fa, fb;
      struct ac_cmdbuf *cs[2] = {fake_cs(&fa, bo[0], bo[0]->va, 16), fake_cs(&fb, bo[1], bo[1]->va, 16)};
      struct vk_wddm2_monitored_fence f1, f2;
      app_fence(&f1);
      app_fence(&f2);
      uint64_t value = 0;
      for (unsigned shape = 0; shape < 4; shape++) {
         const unsigned n = shape >= 2 ? 2 : 1, signals = shape & 1 ? 2 : 0;
         struct vk_sync_signal s[2] = {{.sync = &f1.base}, {.sync = &f2.base}};
         for (unsigned i = 0; i < 1000; i++) {
            s[0].signal_value = s[1].signal_value = ++value;
            submit(ws, c, n, cs, 0, NULL, signals, s);
            *progress = q->bc250_progress.wait_value;
         }
         const uint64_t sig0 = ws->submit_stats.signal_calls, sep0 = ws->submit_stats.progress_separate;
         QueryPerformanceCounter(&t0);
         for (unsigned i = 0; i < N; i++) {
            s[0].signal_value = s[1].signal_value = ++value;
            submit(ws, c, n, cs, 0, NULL, signals, s);
            *progress = q->bc250_progress.wait_value;
         }
         QueryPerformanceCounter(&t1);
         ns[mode][shape] = (double)(t1.QuadPart - t0.QuadPart) * ns_per_tick / N;
         /* SubmitCommand, the application's call, a progress call of its own. */
         calls[mode][shape] = 1.0 + (double)(ws->submit_stats.signal_calls - sig0 + ws->submit_stats.progress_separate - sep0) / N;
      }
      no_split &= split_counts(ws, 0, 0, 0);
      h.recycle = false;
      h.n_ev = 0;
      unbind(ws, c, cookie);
      ws->base.ctx_destroy(c);
      for (unsigned i = 0; i < 2; i++)
         ws->base.buffer_destroy(&ws->base, bo[i]);
   }
   clear_deferred_env();
   for (unsigned shape = 0; shape < 4; shape++)
      printf("INFO submission, %s (fake host included): %.0f ns and %.0f kernel calls with the GPU write, %.0f ns and "
             "%.0f calls with the kernel signal\n",
             shapes[shape], ns[0][shape], calls[0][shape], ns[1][shape], calls[1][shape]);
   check(calls[0][0] == 1.0 && calls[0][1] == 2.0 && calls[0][2] == 1.0 && calls[0][3] == 2.0,
         "GPU write: SubmitCommand alone without application signals, plus one call with them");
   check(calls[1][0] == 2.0 && calls[1][1] == 2.0 && calls[1][2] == 2.0 && calls[1][3] == 2.0,
         "kernel signal: always SubmitCommand and one signal call (the progress value merged or on its own)");
   check(no_split, "BD-564: no submission of the cost loops splits, so each is one SubmitCommand");
   contract();
}

/* cs_add_buffer's recent-BO cache in front of the stream's BO set: whatever the order of the adds, repeats and
 * slot collisions, the witness stamps every BO added since the stream's last reset and no other; the cost of a
 * repeated add, the case of every vertex, index and copy buffer bind, is printed as an INFO line. */
static void
test_cs_add_buffer(void)
{
   clear_ib_env();
   clear_deferred_env();
   struct radv_wddm2_winsys *ws = make_ib_ws();
   enum { NB = 4096 };
   struct radv_wddm2_bo *bos = calloc(NB, sizeof(*bos));
   struct ac_cmdbuf *cs = ws->base.cs_create(&ws->base, AMD_IP_GFX, false);
   uint32_t stale = 0;
   struct radv_wddm2_bo *first = NULL;

   /* Every BO twice, then every eighth BO again after BOs that share its cache slot (4096 BOs, 256 slots). */
   for (unsigned pass = 0; pass < 2; pass++)
      for (unsigned i = 0; i < NB; i++)
         radv_cs_add_buffer(&ws->base, cs, &bos[i].base);
   for (unsigned i = 0; i < NB; i += 8)
      radv_cs_add_buffer(&ws->base, cs, &bos[i].base);
   radv_wddm2_witness_cs(cs, 1, 5, &stale, &first);
   unsigned stamped = 0;
   for (unsigned i = 0; i < NB; i++)
      stamped += bos[i].last_use_serial == 1 && bos[i].last_use_value == 5;
#if defined(AMDGPU_WDDM_LAB_FLAVOUR)
   check(ws->base.cs_add_buffer != NULL && stamped == NB && !stale,
         "%u of %u BOs added, repeated and colliding are stamped", stamped, NB);

   /* A reset empties the set and the cache: only the BOs added after it are named. The first eight were in the
    * cache before the reset; a cache that survived it would skip their insert. */
   ws->base.cs_reset(cs);
   for (unsigned i = 0; i < 8; i++)
      radv_cs_add_buffer(&ws->base, cs, &bos[i].base);
   radv_cs_add_buffer(&ws->base, cs, &bos[NB - 1].base);
   radv_wddm2_witness_cs(cs, 1, 6, &stale, &first);
   unsigned renamed = 0, kept = 0;
   for (unsigned i = 0; i < NB; i++) {
      if (i < 8 || i == NB - 1)
         renamed += bos[i].last_use_value == 6;
      else
         kept += bos[i].last_use_value == 5;
   }
   check(renamed == 9 && kept == NB - 9, "after a reset: the %u BOs added again are stamped, %u others keep "
                                         "their value (expected 9 and %u)", renamed, kept, NB - 9);
#else
   check(!ws->deferred.witness && !ws->base.cs_add_buffer && !((struct radv_wddm2_cs *)cs)->buffers &&
            !((struct radv_wddm2_cs *)cs)->recent && stamped == 0 && !stale,
         "release flavour leaves cs_add_buffer NULL and skips per-CS BO set and recent cache (%u stamped)", stamped);
   ws->base.cs_reset(cs);
#endif

   /* The cost of a repeated add: eight BOs bound in turn, as a draw loop rebinds its vertex and index buffers. */
   LARGE_INTEGER frequency, t0, t1;
   QueryPerformanceFrequency(&frequency);
   enum { N = 4000000 };
   QueryPerformanceCounter(&t0);
   for (unsigned i = 0; i < N; i++)
      radv_cs_add_buffer(&ws->base, cs, &bos[i & 7].base);
   QueryPerformanceCounter(&t1);
   const double hit_ns = (double)(t1.QuadPart - t0.QuadPart) * 1e9 / (double)frequency.QuadPart / N;
   /* What each of those adds was before the cache: the set insert of a BO the set holds, in a set of NB BOs. */
   struct set *reference = _mesa_pointer_set_create(NULL);
   for (unsigned i = 0; i < NB; i++)
      _mesa_set_add(reference, &bos[i]);
   QueryPerformanceCounter(&t0);
   for (unsigned i = 0; i < N; i++)
      _mesa_set_add(reference, &bos[i & 7]);
   QueryPerformanceCounter(&t1);
   const double set_ns = (double)(t1.QuadPart - t0.QuadPart) * 1e9 / (double)frequency.QuadPart / N;
   _mesa_set_destroy(reference, NULL);
   printf("INFO cs_add_buffer of a BO already in the stream: %.2f ns per add; the set insert alone: %.2f ns\n",
          hit_ns, set_ns);
   ws->base.cs_destroy(cs);
   free(bos);
   contract();
}

#if defined(AMDGPU_WDDM_LAB_FLAVOUR)

/* BC250_DRAW_STATS: off by default (no draw_stats_add, no line); with =1, every command buffer's counters add
 * up and the summary writes them as its draw, sync and track lines (RADV_DRAW_STATS_DRAW, RADV_DRAW_STATS_SYNC,
 * RADV_DRAW_STATS_TRACK), by name in RADV_DRAW_STATS order, only when they changed, and again at teardown. */
static void
test_draw_stats(void)
{
   clear_ib_env();
   clear_deferred_env();
   _putenv_s("BC250_DRAW_STATS", "");
   long lm = log_mark();
   struct radv_wddm2_winsys *ws = make_ws();
   check(!ws->base.draw_stats_add && !log_lines(lm, "draw stats on", NULL, 0), "unset: no counting, no line");
   _putenv_s("BC250_DRAW_STATS", "2");
   ws = make_ws();
   check(!ws->base.draw_stats_add, "only 1 turns it on");

   _putenv_s("BC250_DRAW_STATS", "1");
   lm = log_mark();
   ws = make_ws();
   _putenv_s("BC250_DRAW_STATS", "");
   check(ws->base.draw_stats_add && log_lines(lm, "draw stats on (env)", NULL, 0) == 1, "=1: counting, one line");

   /* Two command buffers: counts i + 1, then 1 each, except the last counter. */
   uint32_t counts[RADV_DRAW_STAT_COUNT];
   for (unsigned i = 0; i < RADV_DRAW_STAT_COUNT; i++)
      counts[i] = i + 1;
   ws->base.draw_stats_add(&ws->base, counts);
   for (unsigned i = 0; i < RADV_DRAW_STAT_COUNT; i++)
      counts[i] = i + 1 < RADV_DRAW_STAT_COUNT;
   ws->base.draw_stats_add(&ws->base, counts);

   summary_due_now(ws);
   lm = log_mark();
   radv_wddm2_summary_tick(ws);
   static const char *const names[] = {
#define TEST_DRAW_STAT_NAME(name) #name,
      RADV_DRAW_STATS(TEST_DRAW_STAT_NAME)
#undef TEST_DRAW_STAT_NAME
   };
   char line[4096], expected[2048], expected_sync[2048], expected_track[2048];
   size_t len = 0;
   for (unsigned i = 0; i < RADV_DRAW_STAT_SYNC_FIRST; i++)
      len += snprintf(expected + len, sizeof(expected) - len, " %s=%u", names[i], i + 1 + (i + 1 < RADV_DRAW_STAT_COUNT));
   check(log_lines(lm, "periodic #1 t=0s draw:", line, sizeof(line)) == 1 && has(line, expected) &&
            has(line, "draw: cmdbufs=2 passes=3 ") && !has(line, " fl_emits="),
         "the draw line names every draw counter with its sum: %.300s", line);
   len = 0;
   for (unsigned i = RADV_DRAW_STAT_SYNC_FIRST; i < RADV_DRAW_STAT_TRACK_FIRST; i++)
      len += snprintf(expected_sync + len, sizeof(expected_sync) - len, " %s=%u", names[i],
                      i + 1 + (i + 1 < RADV_DRAW_STAT_COUNT));
   check(log_lines(lm, "periodic #1 t=0s sync:", line, sizeof(line)) == 1 && has(line, expected_sync) &&
            has(line, "sync: fl_emits=") && !has(line, " cmdbufs=") && !has(line, " rw_vs_none="),
         "the sync line names every synchronization counter with its sum: %.300s", line);
   len = 0;
   for (unsigned i = RADV_DRAW_STAT_TRACK_FIRST; i < RADV_DRAW_STAT_COUNT; i++)
      len += snprintf(expected_track + len, sizeof(expected_track) - len, " %s=%u", names[i],
                      i + 1 + (i + 1 < RADV_DRAW_STAT_COUNT));
   check(log_lines(lm, "periodic #1 t=0s track:", line, sizeof(line)) == 1 && has(line, expected_track) &&
            has(line, "track: rw_vs_none=") && !has(line, " fl_emits="),
         "the track line names every tracking counter with its sum: %.300s", line);
   check(!log_lines(lm, "periodic #1 t=0s deferred:", NULL, 0) && !log_lines(lm, "periodic #1 t=0s submit:", NULL, 0),
         "nothing else changed: the draw, sync and track lines alone");

   summary_due_now(ws);
   lm = log_mark();
   radv_wddm2_summary_tick(ws);
   check(!log_lines(lm, "periodic", NULL, 0), "unchanged: no line");

   lm = log_mark();
   radv_wddm2_deferred_finish(ws);
   check(log_lines(lm, "periodic final t=", NULL, 0) >= 3 && log_lines(lm, "s draw: cmdbufs=2 passes=3 ", NULL, 0) == 1 &&
            log_lines(lm, "s sync: fl_emits=", NULL, 0) == 1 &&
            log_lines(lm, "s track: rw_vs_none=", NULL, 0) == 1,
         "teardown writes them again, final");
   contract();
}
#else /* !AMDGPU_WDDM_LAB_FLAVOUR */

/* The release flavour compiles no counters at all, so BC250_DRAW_STATS can turn nothing on: the winsys
 * offers no draw_stats_add hook and the summary writes no line about counting. */
static void
test_draw_stats(void)
{
   clear_ib_env();
   clear_deferred_env();
   _putenv_s("BC250_DRAW_STATS", "1");
   long lm = log_mark();
   struct radv_wddm2_winsys *ws = make_ws();
   check(!ws->base.draw_stats_add && !log_lines(lm, "draw stats on", NULL, 0),
         "release flavour: =1 turns on no counting and writes no line");
   _putenv_s("BC250_DRAW_STATS", "");
   contract();
}

#endif /* AMDGPU_WDDM_LAB_FLAVOUR */

#if defined(AMDGPU_WDDM_LAB_FLAVOUR)

/* BC250_BARRIER_TRACK: on unless 0 (anything else keeps the default), and one log line says which. */
static void
test_barrier_track(void)
{
   clear_ib_env();
   clear_deferred_env();
   _putenv_s("BC250_BARRIER_TRACK", "");
   long lm = log_mark();
   struct radv_wddm2_winsys *ws = make_ws();
   check(ws->base.barrier_track && log_lines(lm, "barrier tracking on (default)", NULL, 0) == 1,
         "unset: on, one line");

   _putenv_s("BC250_BARRIER_TRACK", "0");
   lm = log_mark();
   ws = make_ws();
   check(!ws->base.barrier_track && log_lines(lm, "barrier tracking off (env)", NULL, 0) == 1, "=0: off");

   _putenv_s("BC250_BARRIER_TRACK", "2");
   lm = log_mark();
   ws = make_ws();
   check(ws->base.barrier_track && log_lines(lm, "barrier tracking on (invalid, default)", NULL, 0) == 1,
         "=2: invalid, the default");
   _putenv_s("BC250_BARRIER_TRACK", "");
   contract();
}
#else /* !AMDGPU_WDDM_LAB_FLAVOUR */

/* The release flavour reads no diagnostic variable: the tracking is on, BC250_BARRIER_TRACK cannot turn it
 * off, and the summary line says the value is the default. */
static void
test_barrier_track(void)
{
   clear_ib_env();
   clear_deferred_env();
   _putenv_s("BC250_BARRIER_TRACK", "0");
   long lm = log_mark();
   struct radv_wddm2_winsys *ws = make_ws();
   check(ws->base.barrier_track, "release flavour: =0 does not turn the tracking off");
   check_log(log_lines(lm, "barrier tracking on (default)", NULL, 0) == 1, "the line says default");
   _putenv_s("BC250_BARRIER_TRACK", "");
   contract();
}

#endif /* AMDGPU_WDDM_LAB_FLAVOUR */

/* BD-045: a CPU lock belongs to whoever releases the allocation. The fake host keeps one lock per allocation
 * (a second Lock2 or an Unlock2 without one is unexpected) and refuses to destroy a locked allocation, as the
 * D3D12 shell's HostedDispatch does. */
static void
test_lock_ownership(void)
{
   clear_deferred_env();
   struct radv_wddm2_winsys *ws = make_ws();

   /* Map, unmap, map again: Lock2, Unlock2, Lock2; destroy unlocks before anything else. */
   struct radeon_winsys_bo *bo = held_bo(ws);
   const uint32_t bo_h = bo->handle;
   unsigned mark = h.n_ev;
   void *ptr = ws->base.buffer_map(&ws->base, bo, false, NULL);
   ws->base.buffer_unmap(&ws->base, bo, false);
   void *again = ws->base.buffer_map(&ws->base, bo, false, NULL);
   check(ptr && again && h.n_ev == mark + 3 && event_is((int)mark, BC250_HOST_Lock2, 0, 0, bo_h) &&
            event_is((int)mark + 1, BC250_HOST_Unlock2, 0, 0, bo_h) &&
            event_is((int)mark + 2, BC250_HOST_Lock2, 0, 0, bo_h),
         "map, unmap, map: Lock2, Unlock2, Lock2 (calls: %u)", h.n_ev - mark);
   mark = h.n_ev;
   ws->base.buffer_destroy(&ws->base, bo);
   const int unlock = find_op(mark, BC250_HOST_Unlock2, 0);
   check(event_is(unlock, BC250_HOST_Unlock2, 0, 0, bo_h) && unlock < find_destroy(mark, bo_h) && !alloc_live(bo_h),
         "destroy unlocks first, then destroys the allocation");

   /* A failed Lock2 maps nothing, and nothing unlocks it later. */
   bo = held_bo(ws);
   const uint32_t nolock_h = bo->handle;
   h.fail_op = BC250_HOST_Lock2;
   h.fail_nth = 1;
   h.fail_seen = h.fail_more = 0;
   check(ws->base.buffer_map(&ws->base, bo, false, NULL) == NULL && h.fail_seen == 1, "a failed Lock2 maps nothing");
   h.fail_op = 0;
   mark = h.n_ev;
   ws->base.buffer_unmap(&ws->base, bo, false);
   ws->base.buffer_destroy(&ws->base, bo);
   check(!count_op(mark, BC250_HOST_Unlock2) && !alloc_live(nolock_h),
         "neither unmap nor destroy unlocks it (%u Unlock2), and the allocation goes", count_op(mark, BC250_HOST_Unlock2));

   /* A failed Unlock2 at unmap keeps the lock and the pointer: the next map makes no host call, and destroy
    * unlocks it. */
   bo = held_bo(ws);
   const uint32_t kept_h = bo->handle;
   ptr = ws->base.buffer_map(&ws->base, bo, false, NULL);
   h.fail_op = BC250_HOST_Unlock2;
   h.fail_nth = 1;
   h.fail_seen = h.fail_more = 0;
   ws->base.buffer_unmap(&ws->base, bo, false);
   h.fail_op = 0;
   check(h.fail_seen == 1 && find(h.allocs, h.n_allocs, kept_h)->locked, "the unmap's Unlock2 failed; the host holds the lock");
   mark = h.n_ev;
   check(ws->base.buffer_map(&ws->base, bo, false, NULL) == ptr && h.n_ev == mark,
         "the next map returns the same pointer, no host call");
   ws->base.buffer_destroy(&ws->base, bo);
   check(count_op(mark, BC250_HOST_Unlock2) == 1 && !alloc_live(kept_h), "destroy unlocks it once, then the allocation goes");
   contract();
}

/* BD-045: an owned BO whose Unlock2 fails at destroy keeps its lock, VA, allocation and byte charge, and the
 * drain points retry it, at most once per interval; teardown tries once more and leaves the rest to the host. */
static void
test_lock_kept(void)
{
   clear_deferred_env();
   struct radv_wddm2_winsys *ws = make_ws();
   const uint64_t gtt = ws->allocated_gtt;
   struct radeon_winsys_bo *bo = held_bo(ws);
   const uint32_t bo_h = bo->handle;
   const uint64_t charged = ws->allocated_gtt;
   check(charged > gtt && ws->base.buffer_map(&ws->base, bo, false, NULL) != NULL, "charged and mapped");

   long log = log_mark();
   h.fail_op = BC250_HOST_Unlock2;
   h.fail_nth = 1;
   h.fail_seen = 0;
   h.fail_more = 1000;
   unsigned mark = h.n_ev;
   ws->base.buffer_destroy(&ws->base, bo);
   check(count_op(mark, BC250_HOST_Unlock2) == 1 && !count_op(mark, BC250_HOST_Evict) &&
            !count_op(mark, BC250_HOST_FreeGpuVirtualAddress) && !count_op(mark, BC250_HOST_DestroyAllocation2),
         "a failed Unlock2 at destroy: no evict, VA free or allocation destroy follows");
   check(alloc_live(bo_h) && find(h.allocs, h.n_allocs, bo_h)->locked && ws->allocated_gtt == charged &&
            ws->deferred.locked_count == 1,
         "the BO is kept: allocation live and locked, still charged, one kept (%u)", ws->deferred.locked_count);
   check_log(log_lines(log, "kept: its allocation stays CPU-locked", NULL, 0) == 1, "one log line says so");

   /* Within the interval a drain makes no host call. */
   mark = h.n_ev;
   radv_wddm2_deferred_drain(ws);
   check(h.n_ev == mark, "a drain within the retry interval makes no host call");

   /* Past it, the drain retries; the fault holds, so it is kept again, with no second log line. */
   ws->deferred.locked_interval_ns = 0;
   ws->deferred.locked_next_ns = 0;
   mark = h.n_ev;
   radv_wddm2_deferred_drain(ws);
   check(count_op(mark, BC250_HOST_Unlock2) == 1 && !count_op(mark, BC250_HOST_DestroyAllocation2) &&
            alloc_live(bo_h) && ws->deferred.locked_count == 1,
         "the drain retries the Unlock2 once; it fails, the BO stays kept");
   check_log(log_lines(log, "kept: its allocation stays CPU-locked", NULL, 0) == 1, "still one log line");

   /* Once the host unlocks, the next drain releases everything. */
   h.fail_op = 0;
   mark = h.n_ev;
   radv_wddm2_deferred_drain(ws);
   const int unlock = find_op(mark, BC250_HOST_Unlock2, 0);
   check(unlock >= 0 && count_op(mark, BC250_HOST_FreeGpuVirtualAddress) == 1 && unlock < find_destroy(mark, bo_h) &&
            !alloc_live(bo_h) && ws->allocated_gtt == gtt && ws->deferred.locked_count == 0,
         "the next drain unlocks, frees the VA and destroys the allocation; the byte charge goes");

   /* At teardown the fault still holds: one more try, then the BO is left to the host. */
   bo = held_bo(ws);
   const uint32_t left_h = bo->handle;
   ws->base.buffer_map(&ws->base, bo, false, NULL);
   h.fail_op = BC250_HOST_Unlock2;
   h.fail_nth = 1;
   h.fail_seen = 0;
   ws->base.buffer_destroy(&ws->base, bo);
   ws->deferred.locked_interval_ns = 1000000000000ull;
   log = log_mark();
   mark = h.n_ev;
   radv_wddm2_deferred_finish(ws);
   check(count_op(mark, BC250_HOST_Unlock2) == 1 && !count_op(mark, BC250_HOST_DestroyAllocation2) && alloc_live(left_h) &&
            ws->deferred.locked_count == 0,
         "teardown tries the unlock once more, whatever the interval, and destroys nothing");
   check_log(log_lines(log, "still CPU-locked at teardown", NULL, 0) == 1, "and says what it left to the host");
   h.fail_op = 0;
   find(h.allocs, h.n_allocs, left_h)->locked = false; /* the host releases it with the device */
   contract();
}

/* BD-045: a host import whose Unlock2 fails at destroy: the lock passes to the host with its allocation. */
static void
test_lock_borrowed(void)
{
   clear_deferred_env();
   struct radv_wddm2_winsys *ws = make_ws();
   struct obj *mappable = host_alloc();
   struct radeon_winsys_bo *bo = NULL;
   check(ws->base.buffer_from_hosted(&ws->base, ws->host.identity, mappable->handle, BC250_HOST_IMPORT_CPU_MAP,
                                     0x800000000ull, 65536, &bo) == VK_SUCCESS && bo,
         "a mappable import");
   check(ws->base.buffer_map(&ws->base, bo, false, NULL) == mappable->mem, "mapped through the host's Lock2");
   h.fail_op = BC250_HOST_Unlock2;
   h.fail_nth = 1;
   h.fail_seen = 0;
   h.fail_more = 1000;
   const unsigned mark = h.n_ev;
   ws->base.buffer_destroy(&ws->base, bo);
   check(h.n_ev == mark + 1 && h.ev[mark].op == BC250_HOST_Unlock2,
         "destroy makes exactly one Unlock2 (calls: %u)", h.n_ev - mark);
   check(mappable->live && mappable->locked && ws->deferred.locked_count == 0,
         "it fails: the allocation and its lock stay the host's, the ICD keeps nothing");
   h.fail_op = 0;
   mappable->locked = false; /* the host's to release */
   contract();
}

/* BD-039: what vkAllocateMemory accepts around a host import (radv_host_import.h, the parser radv_alloc_memory
 * calls). The chains of the three real callers pass; every other import, an export with a handle type, a
 * capture address other than the VA, a second import block or a short import is refused. BD-038: in hosted
 * mode a Win32 memory import is refused with or without a host import. */
static VkResult
parse_chain(const void *chain, uint64_t size, bool hosted, struct radv_host_import_request *req)
{
   const VkMemoryAllocateInfo info = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .pNext = chain,
      .allocationSize = size,
      .memoryTypeIndex = 0,
   };
   req->import = (const void *)(uintptr_t)1; /* the parser must write every field */
   req->flags = 0xdead;
   req->refused = "unset";
   return radv_host_import_parse(&info, hosted, req);
}

static void
test_host_import_chain(void)
{
   struct radv_host_import_request req;
   const uint64_t va = 0x800000000ull, size = 65536;

   /* D3D12 shell, heap-import.cpp: VkMemoryAllocateFlagsInfo (DEVICE_ADDRESS) -> flags-sType import with CPU_MAP. */
   struct bc250_host_import d3d12 = {.sType = BC250_HOST_IMPORT_FLAGS_STYPE, .identity = (void *)0x10,
                                     .allocation = 7, .flags = BC250_HOST_IMPORT_CPU_MAP, .va = va, .size = size};
   VkMemoryAllocateFlagsInfo address = {.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO, .pNext = &d3d12,
                                        .flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT};
   check(parse_chain(&address, size, true, &req) == VK_SUCCESS && req.import == &d3d12 &&
            req.flags == BC250_HOST_IMPORT_CPU_MAP && !req.refused,
         "D3D12 shell heap import (address flags, CPU_MAP) accepted with its flags");

   /* DXVK shell, runtime-image-memory.cpp: plain-sType import -> dedicated image; the flags bytes are not read. */
   VkMemoryDedicatedAllocateInfo dedicated = {.sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO,
                                              .image = (VkImage)(uintptr_t)0x20};
   struct bc250_host_import dxvk = {.sType = BC250_HOST_IMPORT_STYPE, .pNext = &dedicated,
                                    .identity = (void *)0x10, .allocation = 8, .flags = 0xffffffffu,
                                    .va = va, .size = size};
   check(parse_chain(&dxvk, size, true, &req) == VK_SUCCESS && req.import == &dxvk && req.flags == 0,
         "DXVK shell image import (plain sType, dedicated) accepted, flags 0");

   /* zink hosted (E34 runtime-import): import -> export with no handle type -> dedicated -> priority. */
   VkMemoryPriorityAllocateInfoEXT priority = {.sType = VK_STRUCTURE_TYPE_MEMORY_PRIORITY_ALLOCATE_INFO_EXT,
                                               .priority = 0.5f};
   VkMemoryDedicatedAllocateInfo zink_dedicated = {.sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO,
                                                   .pNext = &priority, .image = (VkImage)(uintptr_t)0x30};
   VkExportMemoryAllocateInfo no_export = {.sType = VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO,
                                           .pNext = &zink_dedicated, .handleTypes = 0};
   struct bc250_host_import zink = {.sType = BC250_HOST_IMPORT_STYPE, .pNext = &no_export,
                                    .identity = (void *)0x10, .allocation = 9, .va = va, .size = size};
   check(parse_chain(&zink, size, true, &req) == VK_SUCCESS && req.import == &zink,
         "zink hosted import (export of no handle type, dedicated, priority) accepted");

   /* An allocation larger than the import, and the same import smaller than asked. */
   check(parse_chain(&address, size / 2, true, &req) == VK_SUCCESS && req.import == &d3d12,
         "an import larger than allocationSize accepted");
   check(parse_chain(&address, size * 2, true, &req) == VK_ERROR_INVALID_EXTERNAL_HANDLE && !req.import &&
            req.refused,
         "an import smaller than allocationSize refused");

   /* Without a host: refused (the instance carries none). */
   check(parse_chain(&address, size, false, &req) == VK_ERROR_INVALID_EXTERNAL_HANDLE && !req.import,
         "a host import on a device without a host refused");

   /* Two import blocks, of either sType. */
   struct bc250_host_import second = d3d12;
   second.sType = BC250_HOST_IMPORT_STYPE;
   second.pNext = NULL;
   struct bc250_host_import first = d3d12;
   first.pNext = &second;
   check(parse_chain(&first, size, true, &req) == VK_ERROR_INVALID_EXTERNAL_HANDLE, "both import sTypes refused");
   second.sType = BC250_HOST_IMPORT_FLAGS_STYPE;
   check(parse_chain(&first, size, true, &req) == VK_ERROR_INVALID_EXTERNAL_HANDLE, "two flags-sType imports refused");

   /* Any other import with a handle type. */
   struct bc250_host_import tail = d3d12;
   tail.pNext = NULL;
#ifdef VK_USE_PLATFORM_WIN32_KHR
   VkImportMemoryWin32HandleInfoKHR win32 = {.sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_WIN32_HANDLE_INFO_KHR,
                                             .pNext = &tail,
                                             .handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_BIT,
                                             .handle = (HANDLE)(uintptr_t)0x44};
   check(parse_chain(&win32, size, true, &req) == VK_ERROR_INVALID_EXTERNAL_HANDLE,
         "host import with a Win32 import refused");
   win32.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_D3D12_RESOURCE_BIT;
   check(parse_chain(&win32, size, true, &req) == VK_ERROR_INVALID_EXTERNAL_HANDLE,
         "host import with a D3D12 resource import refused");
   win32.handleType = 0;
   check(parse_chain(&win32, size, true, &req) == VK_SUCCESS && req.import == &tail,
         "a Win32 import block of no handle type imports nothing: accepted");
#else
   check(false, "the test is built without VK_USE_PLATFORM_WIN32_KHR");
#endif
   VkImportMemoryFdInfoKHR fd = {.sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR, .pNext = &tail,
                                 .handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT, .fd = 3};
   check(parse_chain(&fd, size, true, &req) == VK_ERROR_INVALID_EXTERNAL_HANDLE, "host import with an fd import refused");
   static char page[4096];
   VkImportMemoryHostPointerInfoEXT pointer = {.sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT,
                                               .pNext = &tail,
                                               .handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT,
                                               .pHostPointer = page};
   check(parse_chain(&pointer, size, true, &req) == VK_ERROR_INVALID_EXTERNAL_HANDLE,
         "host import with a host pointer import refused");
   VkBaseInStructure ahb = {.sType = VK_STRUCTURE_TYPE_IMPORT_ANDROID_HARDWARE_BUFFER_INFO_ANDROID,
                            .pNext = (const void *)&tail};
   check(parse_chain(&ahb, size, true, &req) == VK_ERROR_INVALID_EXTERNAL_HANDLE,
         "host import with an Android hardware buffer import refused");

   /* An export with a handle type. */
   VkExportMemoryAllocateInfo export = {.sType = VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO, .pNext = &tail,
                                        .handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_BIT};
   check(parse_chain(&export, size, true, &req) == VK_ERROR_INVALID_EXTERNAL_HANDLE,
         "host import with an export refused");

   /* An opaque capture address: only the import's own VA. */
   VkMemoryOpaqueCaptureAddressAllocateInfo capture = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_OPAQUE_CAPTURE_ADDRESS_ALLOCATE_INFO, .pNext = &tail,
      .opaqueCaptureAddress = va + 65536};
   check(parse_chain(&capture, size, true, &req) == VK_ERROR_INVALID_EXTERNAL_HANDLE,
         "host import with a capture address other than its VA refused");
   capture.opaqueCaptureAddress = va;
   check(parse_chain(&capture, size, true, &req) == VK_SUCCESS && req.import == &tail,
         "host import with its own VA as capture address accepted");
   capture.opaqueCaptureAddress = 0;
   check(parse_chain(&capture, size, true, &req) == VK_SUCCESS && req.import == &tail,
         "host import with capture address 0 accepted");

   /* No host import at all. */
   check(parse_chain(NULL, size, true, &req) == VK_SUCCESS && !req.import && !req.refused,
         "a plain allocation: no import");
   check(parse_chain(&export, size, false, &req) == VK_ERROR_INVALID_EXTERNAL_HANDLE,
         "the export chain still names a host import: refused without a host");
#ifdef VK_USE_PLATFORM_WIN32_KHR
   VkImportMemoryWin32HandleInfoKHR plain_win32 = {.sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_WIN32_HANDLE_INFO_KHR,
                                                   .handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_BIT,
                                                   .handle = (HANDLE)(uintptr_t)0x44};
   check(parse_chain(&plain_win32, size, true, &req) == VK_ERROR_INVALID_EXTERNAL_HANDLE && req.refused,
         "hosted: a Win32 import without a host import refused (BD-038)");
   check(parse_chain(&plain_win32, size, false, &req) == VK_SUCCESS && !req.import,
         "not hosted: a Win32 import is left to radv_alloc_memory as before");
   VkExportMemoryAllocateInfo plain_export = {.sType = VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO,
                                              .handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_BIT};
   check(parse_chain(&plain_export, size, true, &req) == VK_SUCCESS && !req.import,
         "hosted: an export without a host import is not the parser's to refuse");
#endif
}

/* BD-038: a hosted winsys refuses an NT-handle memory import before any host call: the host has no
 * QueryResourceInfoFromNtHandle or OpenResourceFromNtHandle. */
static void
test_hosted_nt_import(void)
{
   clear_deferred_env();
   struct radv_wddm2_winsys *ws = make_ws();
   struct radeon_winsys_bo *bo = (struct radeon_winsys_bo *)(uintptr_t)1;
   uint64_t size = 77;
   const unsigned mark = h.n_ev;
   check(ws->base.buffer_from_handle(&ws->base, (void *)(uintptr_t)0x44, 0, &bo, &size) ==
               VK_ERROR_INVALID_EXTERNAL_HANDLE &&
            bo == NULL && h.n_ev == mark,
         "hosted NT-handle import refused, no BO, no host call (calls: %u)", h.n_ev - mark);
   contract();
}

/* The innocent-wait tests (K225, lab trial D1 of KMD 0.7.216.17). Another
 * device hangs the engine; this queue's work waits behind it, and the
 * engine reset resubmits it. The queue's idle wait waits on the CPU for
 * that work, longer than one wait slice. (Until BD-254 a submission's slot
 * reuse waited too; no submission waits on the CPU any more.)
 *
 * A GPU thread of the test plays the scheduler. It waits until the winsys
 * has made its kernel wait, sleeps, and then completes the work, loses the
 * device, writes UINT64_MAX into the fence, or does nothing. It never calls
 * the host dispatch, so the one-thread rule of contract() still holds.
 *
 * BC250_TEST_OLD_BOUND=1 is the negative control: it sets the total bound
 * to one slice, the behaviour before K225 (one bounded wait, then a loss).
 * innocent_wait must FAIL under it. */
extern uint64_t radv_wddm2_fence_wait_slice_ns;
extern uint64_t radv_wddm2_fence_wait_total_ns;

enum gpu_action { GPU_COMPLETE, GPU_LOSE, GPU_FENCE_MAX, GPU_NOTHING };

static struct {
   enum gpu_action action;
   DWORD delay_ms;
} gpu;

static DWORD WINAPI
gpu_thread(void *arg)
{
   (void)arg;
   if (WaitForSingleObject(h.held_armed, 10000) != WAIT_OBJECT_0)
      return 1;
   Sleep(gpu.delay_ms);
   switch (gpu.action) {
   case GPU_COMPLETE:
      InterlockedExchange64((volatile LONG64 *)&h.held_sync->value, (LONG64)h.held_value);
      SetEvent(h.held_event);
      break;
   case GPU_LOSE:
      InterlockedExchange((volatile LONG *)&h.status, -1);
      break;
   case GPU_FENCE_MAX:
      InterlockedExchange64((volatile LONG64 *)&h.held_sync->value, (LONG64)-1);
      break;
   case GPU_NOTHING:
      break;
   }
   return 0;
}

/* One submission, then the queue's idle wait (radv_wddm2_ctx_wait_idle) for
 * its progress value 1, with that CPU wait held. Returns whether the idle
 * wait succeeded and its time in ms. */
static bool
held_idle(struct radv_wddm2_winsys *ws, struct radeon_winsys_ctx *c, enum gpu_action action, DWORD delay_ms,
          uint64_t slice_ms, uint64_t total_ms, unsigned *mark, double *elapsed_ms)
{
   submit_one(ws, c);
   radv_wddm2_fence_wait_slice_ns = slice_ms * 1000000ull;
   radv_wddm2_fence_wait_total_ns = total_ms * 1000000ull;
   const char *old = getenv("BC250_TEST_OLD_BOUND");
   if (old && *old == '1') {
      radv_wddm2_fence_wait_total_ns = radv_wddm2_fence_wait_slice_ns;
      printf("NOTE %-16s negative control: total bound = one slice (%llu ms)\n", current,
             (unsigned long long)slice_ms);
   }
   gpu.action = action;
   gpu.delay_ms = delay_ms;
   h.held_armed = CreateEventA(NULL, TRUE, FALSE, NULL);
   h.hold_cpu_wait = true;
   HANDLE t = CreateThread(NULL, 0, gpu_thread, NULL, 0, NULL);
   LARGE_INTEGER f, t0, t1;
   QueryPerformanceFrequency(&f);
   *mark = h.n_ev;
   QueryPerformanceCounter(&t0);
   const bool result = ws->base.ctx_wait_idle(c, AMD_IP_GFX, 0);
   QueryPerformanceCounter(&t1);
   h.hold_cpu_wait = false;
   if (gpu.action == GPU_NOTHING || !result)
      SetEvent(h.held_armed); /* a GPU thread that never saw the wait ends too */
   WaitForSingleObject(t, INFINITE);
   CloseHandle(t);
   CloseHandle(h.held_armed);
   h.held_armed = NULL;
   *elapsed_ms = (double)(t1.QuadPart - t0.QuadPart) * 1000.0 / (double)f.QuadPart;
   return result;
}

static void
restore_bounds(void)
{
   radv_wddm2_fence_wait_slice_ns = 1000000000ull;
   radv_wddm2_fence_wait_total_ns = 120000000000ull;
}

static void
test_innocent_wait(void)
{
   clear_deferred_env();
   void *const cookie = (void *)(uintptr_t)0xD0;
   struct radv_wddm2_winsys *ws = make_ws();
   struct radeon_winsys_ctx *c = new_ctx(ws);
   bind(ws, c, cookie);
   unsigned mark;
   double ms;
   /* The work completes after about 15 slices, as DWM's did after 14.6 s
    * behind a 10 s wait in trial D1. */
   const bool result = held_idle(ws, c, GPU_COMPLETE, 300, 20, 5000, &mark, &ms);
   check(result, "the idle wait outlives about 15 wait slices and succeeds (%.0f ms)", ms);
   check(ms >= 280.0, "it waited for the work (%.0f ms, completes at 300)", ms);
   check(count_op(mark, BC250_HOST_WaitForSynchronizationObjectFromCpu) == 1,
         "one kernel wait, waited on again per slice and not issued again (%u)",
         count_op(mark, BC250_HOST_WaitForSynchronizationObjectFromCpu));
   check(count_op(mark, BC250_HOST_CHECK_STATUS) >= 5, "the device state is checked between slices (%u checks)",
         count_op(mark, BC250_HOST_CHECK_STATUS));
   check(!count_op(mark, BC250_HOST_REPORT_LOST) && !count_op(mark, BC250_HOST_GetDeviceState),
         "no loss is reported and the hosted device is not asked for GetDeviceState");
   check(gfx(c)->bc250_progress.wait_value == 1 &&
            find(h.syncs, h.n_syncs, gfx(c)->bc250_progress.handle)->value == 1,
         "the queue's progress value 1 retired");
   restore_bounds();
   check(unbind(ws, c, cookie) == VK_SUCCESS, "the queue unbinds: its work retired");
   ws->base.ctx_destroy(c);
   check(!live(h.contexts, h.n_contexts, false) && !live(h.syncs, h.n_syncs, false), "nothing left");
   contract();
}

static void
test_lost_during_wait(void)
{
   static const struct {
      enum gpu_action action;
      const char *what;
   } cases[] = {
      {GPU_LOSE, "the host reports the loss"},
      {GPU_FENCE_MAX, "the fence reads UINT64_MAX"},
   };
   clear_deferred_env();
   for (unsigned i = 0; i < ARRAY_SIZE(cases); i++) {
      void *const cookie = (void *)(uintptr_t)0xE0;
      struct radv_wddm2_winsys *ws = make_ws();
      struct radeon_winsys_ctx *c = new_ctx(ws);
      bind(ws, c, cookie);
      unsigned mark;
      double ms;
      const bool result = held_idle(ws, c, cases[i].action, 100, 20, 5000, &mark, &ms);
      check(!result, "%s during the wait: the idle wait fails", cases[i].what);
      check(ms < 1000.0, "at the next slice, not at the total bound (%.0f ms, bound 5000)", ms);
      check(cases[i].action != GPU_FENCE_MAX || count_op(mark, BC250_HOST_REPORT_LOST) >= 1,
            "a UINT64_MAX fence is reported to the host");
      restore_bounds();
      check(unbind(ws, c, cookie) == VK_ERROR_DEVICE_LOST, "unbind reports the unretired work");
      InterlockedExchange((volatile LONG *)&h.status, 0);
      ws->base.ctx_destroy(c);
      contract();
   }
}

static void
test_wait_bound(void)
{
   clear_deferred_env();
   void *const cookie = (void *)(uintptr_t)0xF0;
   struct radv_wddm2_winsys *ws = make_ws();
   struct radeon_winsys_ctx *c = new_ctx(ws);
   bind(ws, c, cookie);
   unsigned mark;
   double ms;
   const bool result = held_idle(ws, c, GPU_NOTHING, 0, 20, 300, &mark, &ms);
   check(!result, "work that never completes on a live device ends the idle wait at the total bound");
   check(ms >= 280.0 && ms < 2000.0, "after the total bound (%.0f ms, bound 300)", ms);
   restore_bounds();
   /* The held wait is gone; the fake GPU completes the unbind's wait. */
   check(unbind(ws, c, cookie) == VK_SUCCESS, "the queue still unbinds once its work retires");
   ws->base.ctx_destroy(c);
   contract();
}

/* BD-149: a stream whose first IB cannot be had. After a PnP stop or a TDR every call of the IB's allocation
 * fails (pfnAllocateCb returns D3DDDIERR_DEVICEREMOVED, and so do the calls after it), and radv_create_cmd_buffer
 * gets a NULL stream. cs_create must return NULL, leave no allocation behind and destroy each allocation once.
 * A Lock2 that failed after the allocation succeeded destroyed the IB BO twice: in radv_winsys_cs_get_new_ib and
 * again in the error path of radv_winsys_cs_init. The other two steps are the controls. */
static void
test_cs_create_failure(void)
{
   static const struct {
      uint32_t op;
      const char *name;
      unsigned created;
   } steps[] = {
      {BC250_HOST_CreateAllocation2, "CreateAllocation2", 0},
      {BC250_HOST_MapGpuVirtualAddress, "MapGpuVirtualAddress", 1},
      {BC250_HOST_Lock2, "Lock2", 1},
   };

   clear_ib_env();
   for (unsigned i = 0; i < ARRAY_SIZE(steps); i++) {
      struct radv_wddm2_winsys *ws = make_ib_ws();
      h.fail_op = steps[i].op;
      h.fail_nth = 1;
      struct ac_cmdbuf *cs = ws->base.cs_create(&ws->base, AMD_IP_GFX, false);
      h.fail_op = 0;
      check(h.fail_seen == 1 && !cs, "a failed %s fails the stream (%u failed calls, stream %p)", steps[i].name,
            h.fail_seen, (void *)cs);
      const unsigned destroys = count_op(0, BC250_HOST_DestroyAllocation2);
      check(h.n_allocs == steps[i].created && destroys == steps[i].created && !live(h.allocs, h.n_allocs, false),
            "after a failed %s: %u allocations made, %u destroyed, none left (made %u, %u destroy calls)",
            steps[i].name, steps[i].created, steps[i].created, h.n_allocs, destroys);
      contract();
      if (cs)
         ws->base.cs_destroy(cs);
   }

   /* Control: a fresh winsys makes its stream when the host answers. */
   struct radv_wddm2_winsys *ws = make_ib_ws();
   struct ac_cmdbuf *cs = ws->base.cs_create(&ws->base, AMD_IP_GFX, false);
   check(cs && h.n_allocs == 1 && live(h.allocs, h.n_allocs, false) == 1, "without a failure the stream has its IB");
   if (cs)
      ws->base.cs_destroy(cs);
   radv_wddm2_deferred_finish(ws);
   check(!live(h.allocs, h.n_allocs, false), "and its destroy releases it");
   contract();
}

/* BD-167: an installed driver runs with the values of an unset environment. A lab build reads the knobs, so it
 * makes the winsys with every knob unset; a release build reads none, so it makes it with every knob set to a
 * value other than its default. Both must give the same winsys: the defaults. */
static void
test_flavour_defaults(void)
{
   static const char *const knobs[][2] = {
      {"BC250_DEFERRED_DESTROY", "0"}, {"BC250_DEFERRED_WITNESS", "0"}, {"BC250_DEFERRED_CAP_MB", "1"},
      {"BC250_DEFERRED_SUMMARY_S", "0"}, {"BC250_SUBMIT_COALESCE", "0"}, {"BC250_GATHER_SLOTS", "4"},
      {"BC250_PROGRESS_FENCE", "kernel"}, {"BC250_IB_NOCOPY", "0"}, {"BC250_IB_DWORDS", "4096"},
      {"BC250_DRAW_STATS", "1"}, {"BC250_BARRIER_TRACK", "0"},
   };
#if defined(AMDGPU_WDDM_LAB_FLAVOUR)
   const char *const how = "lab flavour, every knob unset";
   const bool set = false;
#else
   const char *const how = "release flavour, every knob set";
   const bool set = true;
#endif
   for (unsigned i = 0; i < ARRAY_SIZE(knobs); i++)
      _putenv_s(knobs[i][0], set ? knobs[i][1] : "");
   struct radv_wddm2_winsys *ws = make_ib_ws();
   for (unsigned i = 0; i < ARRAY_SIZE(knobs); i++)
      _putenv_s(knobs[i][0], "");
#if defined(AMDGPU_WDDM_LAB_FLAVOUR)
   check(ws->deferred.enabled && ws->deferred.witness && ws->deferred.cap_bytes == 512ull << 20,
         "%s: deferred destruction on, its witness on, a 512 MiB cap", how);
#else
   check(ws->deferred.enabled && !ws->deferred.witness && ws->deferred.cap_bytes == 512ull << 20,
         "%s: deferred destruction on, its witness off, a 512 MiB cap", how);
#endif
   check(ws->summary.interval_ns == 30ull * 1000000000ull && ws->summary.next_ns, "%s: a summary every 30 s", how);
   check(ws->bc250_merge_signals && ws->bc250_drop_waits, "%s: coalescing on", how);
   check(ws->bc250_gather_slots == BC250_GATHER_SLOTS_DEFAULT, "%s: %u gather slots", how, ws->bc250_gather_slots);
   check(ws->bc250_progress_gpu, "%s: the GPU writes the progress value", how);
   check(!ws->bc250_gather_copy && !ws->bc250_ib_dwords_cap, "%s: IB2 calls, no IB cap", how);
   check(!ws->base.draw_stats_add && ws->base.barrier_track, "%s: no draw counting, barrier tracking on", how);
   contract();
}

/* The caps of a board whose KMD offers node 2: one COMPUTE queue with the IB rules of the GFX queue
 * (ac_fill_hw_ip_info). */
static struct radv_wddm2_winsys *
with_compute(struct radv_wddm2_winsys *ws)
{
   ws->gpu_info.ip[AMD_IP_COMPUTE].num_queues = 1;
   ws->gpu_info.ip[AMD_IP_COMPUTE].ib_pad_dw_mask = 7;
   ws->gpu_info.ip[AMD_IP_COMPUTE].ib_alignment = 256;
   return ws;
}

/* make_ib_ws with no IB knob and the caps of with_compute. */
static struct radv_wddm2_winsys *
make_compute_ws(void)
{
   clear_ib_env();
   return with_compute(make_ib_ws());
}

/* An unbound device context: ctx_create, as RADV makes device->hw_ctx outside an embedder. */
static struct radeon_winsys_ctx *
device_ctx(struct radv_wddm2_winsys *ws)
{
   struct radeon_winsys_ctx *ctx = NULL;
   if (ws->base.ctx_create(&ws->base, RADEON_CTX_PRIORITY_MEDIUM, &ctx) != VK_SUCCESS || !ctx) {
      fprintf(stderr, "ctx_create failed\n");
      exit(2);
   }
   return ctx;
}

static struct radv_wddm2_queue *
compute(struct radeon_winsys_ctx *ctx)
{
   return &radv_wddm2_ctx(ctx)->per_ip[AMD_IP_COMPUTE].queue;
}

/* The end of a compute case: the host saw every call on its thread, no destroyed object named and
 * nothing unexpected, and the destroyed device context left no context or fence. */
static void
compute_end(struct radv_wddm2_winsys *ws, struct radeon_winsys_ctx *ctx, unsigned n_bo, struct radeon_winsys_bo **bo)
{
   ws->base.ctx_destroy(ctx);
   for (unsigned i = 0; i < n_bo; i++)
      ws->base.buffer_destroy(&ws->base, bo[i]);
   check(!h.wrong_thread && !h.dead_context && !h.dead_sync && !h.unexpected,
         "every call on its thread, no destroyed object named, nothing unexpected (%u, %u, %u, %u)", h.wrong_thread,
         h.dead_context, h.dead_sync, h.unexpected);
   check(!live(h.contexts, h.n_contexts, false) && !live(h.syncs, h.n_syncs, false),
         "ctx_destroy leaves no context or fence (%u, %u live)", live(h.contexts, h.n_contexts, false),
         live(h.syncs, h.n_syncs, false));
}

static VkResult
submit_compute_one(struct radv_wddm2_winsys *ws, struct radeon_winsys_ctx *ctx)
{
   struct fake_cs f;
   struct ac_cmdbuf *cs = fake_cs(&f, NULL, 0x100000, 8);
   return submit_ip(ws, ctx, AMD_IP_COMPUTE, 1, &cs, 0, NULL, 0, NULL);
}

static void
check_context_intent(uint32_t ip, bool compute)
{
   const struct bc250_context_blob expected = {
      .magic = BC250_CONTEXT_MAGIC,
      .version = compute ? 3 : 2,
      .size = 80,
      .flags = compute ? 4 : 0,
      .ip_type = ip,
      .node_ordinal = ip == BC250_IP_COMPUTE ? BC250_COMPUTE_NODE : 0,
   };
   check(!memcmp(&expected, &h.last_context, sizeof(expected)), "BC2C IP %u compute intent %u", ip, (unsigned)compute);
}

static void
test_compute_intent(void)
{
   static const struct {
      enum radeon_family family;
      uint32_t pci_id;
      bool node, marked;
   } cases[] = {
      {CHIP_GFX1013, 0x13fe, true, true},
      {CHIP_GFX1013, 0x13fe, false, false},
      {CHIP_GFX1013, 0x15bf, true, false},
      {CHIP_PHOENIX, 0x13fe, true, false},
      {CHIP_PHOENIX, 0x15bf, true, false},
   };
   for (unsigned i = 0; i < ARRAY_SIZE(cases); ++i) {
      struct radv_wddm2_winsys *ws = make_compute_ws();
      ws->gpu_info.family = cases[i].family;
      ws->gpu_info.pci_id = cases[i].pci_id;
      ws->gpu_info.has_bc250_compute_node = cases[i].node;

      void *cookie = (void *)(uintptr_t)0xe8;
      struct radeon_winsys_ctx *bound = new_ctx(ws);
      check(bind(ws, bound, cookie) == VK_SUCCESS, "bind GENERAL");
      check_context_intent(BC250_IP_GFX, false);
      check(unbind(ws, bound, cookie) == VK_SUCCESS, "unbind GENERAL");
      check(bind_ip(ws, bound, AMD_IP_COMPUTE, cookie) == VK_SUCCESS, "bind COMPUTE");
      check_context_intent(BC250_IP_COMPUTE, false);
      check(unbind(ws, bound, cookie) == VK_SUCCESS, "unbind COMPUTE");
      ws->base.ctx_destroy(bound);
      contract();

      struct radeon_winsys_ctx *c = device_ctx(ws);
      check_context_intent(BC250_IP_GFX, false);
      check(!compute(c)->context_h, "COMPUTE still lazy");
      check(submit_compute_one(ws, c) == VK_SUCCESS, "first COMPUTE submit");
      check_context_intent(BC250_IP_COMPUTE, cases[i].marked);

      /* Inspect the gang partner at context creation. Refuse it before any gang work. */
      struct fake_cs f;
      struct ac_cmdbuf *cs = fake_cs(&f, NULL, 0x100000, 8);
      const struct radv_winsys_submit_info gang = {
         .ip_type = AMD_IP_GFX,
         .is_gang = true,
         .cs_count = 1,
         .cs_array = &cs,
      };
      h.refuse_nodes = 1u << BC250_COMPUTE_NODE;
      memset(&h.last_context, 0, sizeof(h.last_context));
      check(ws->base.cs_submit(c, &gang, 0, NULL, 0, NULL) == VK_ERROR_DEVICE_LOST, "refuse the gang partner");
      check_context_intent(BC250_IP_COMPUTE, false);
      compute_end(ws, c, 0, NULL);
   }
}

/* The first COMPUTE submission of an unbound device makes the node 2 context; the IBs of COMPUTE
 * submissions are copied into the IB1, while GFX streams are called as IB2. */
static void
test_compute_unbound(void)
{
   struct radv_wddm2_winsys *ws = make_compute_ws();
   check(!ws->bc250_gather_copy, "without BC250_IB_NOCOPY the GFX IB2 calls are on");
   struct radeon_winsys_ctx *c = device_ctx(ws);
   check(h.contexts_made == 1 && h.ctx_node[0] == 0 && h.ctx_blob_ip[0] == BC250_IP_GFX && h.ctx_blob_node[0] == 0,
         "ctx_create makes one context: node 0, BC2C GFX node 0 (%u)", h.contexts_made);
   check(!compute(c)->context_h, "no node 2 context before the first COMPUTE submission");

   struct radeon_winsys_bo *bo[2];
   uint32_t *map[2];
   if (!pattern_bos(ws, 2, bo, map)) {
      check(false, "two mapped command BOs");
      return;
   }
   struct fake_cs fa, fb;
   struct ac_cmdbuf *cs[2];

   cs[0] = fake_cs(&fa, bo[0], bo[0]->va, 16);
   check(submit_ip(ws, c, AMD_IP_COMPUTE, 1, cs, 0, NULL, 0, NULL) == VK_SUCCESS,
         "the first COMPUTE submission is accepted");
   check(h.contexts_made == 2 && h.ctx_node[1] == BC250_COMPUTE_NODE && h.ctx_blob_ip[1] == BC250_IP_COMPUTE &&
            h.ctx_blob_node[1] == BC250_COMPUTE_NODE,
         "it makes the node 2 context: NodeOrdinal %u, BC2C ip_type %u node %u", h.ctx_node[1], h.ctx_blob_ip[1],
         h.ctx_blob_node[1]);
   const uint32_t compute_h = compute(c)->context_h;
   check(compute_h && compute_h != gfx(c)->context_h && h.submit_context == compute_h,
         "the submission goes to the node 2 context (0x%x)", h.submit_context);
   check(h.submit_blob.ip_type == BC250_IP_COMPUTE && h.submit_blob.ib[0].ip_type == BC250_IP_COMPUTE &&
            h.submit_va == bo[0]->va && h.submit_bytes == 64,
         "one IB runs where it is, with a BC2S blob of COMPUTE (%u, IB %u)", h.submit_blob.ip_type,
         h.submit_blob.ib[0].ip_type);

   cs[0] = fake_cs(&fa, bo[0], bo[0]->va, 16);
   cs[1] = fake_cs(&fb, bo[1], bo[1]->va + 256, 24);
   check(submit_ip(ws, c, AMD_IP_COMPUTE, 2, cs, 0, NULL, 0, NULL) == VK_SUCCESS && h.contexts_made == 2 &&
            h.submit_context == compute_h,
         "two COMPUTE streams go to the same context");
   const uint32_t *ib1 = last_ib1(compute(c));
   check(one_ib1(compute(c), 40) && !memcmp(ib1, map[0], 16 * 4) && !memcmp(ib1 + 16, map[1] + 64, 24 * 4),
         "one IB1 of 40 dwords in a gather BO of the compute queue: both streams copied, no IB2 call (%u bytes)",
         h.submit_bytes);
   check(h.submit_blob.ip_type == BC250_IP_COMPUTE, "its BC2S blob names COMPUTE");

   cs[0] = fake_cs(&fa, bo[0], bo[0]->va, 16);
   cs[1] = fake_cs(&fb, bo[1], bo[1]->va + 256, 24);
   check(submit(ws, c, 2, cs, 0, NULL, 0, NULL) == VK_SUCCESS && h.submit_context == gfx(c)->context_h &&
            h.submit_blob.ip_type == BC250_IP_GFX,
         "two GFX streams go to node 0 with a BC2S blob of GFX");
   ib1 = last_ib1(gfx(c));
   check(one_ib1(gfx(c), 8) && is_ib2_call(ib1, bo[0]->va, 16) && is_ib2_call(ib1 + 4, bo[1]->va + 256, 24),
         "the GFX IB1 calls both streams as IB2");
   compute_end(ws, c, 2, bo);
}

/* Wait-before-signal across two queues on one timeline (legal in Vulkan), on an unbound device:
 * the COMPUTE queue waits for 4 and signals 5, and only then does the GFX queue signal 4. The GFX
 * signal is queued behind 5, so every application signal call carries AllowFenceRewind. The GFX
 * queue then waits for 5 and signals 6. */
static void
test_compute_wait_before_signal(void)
{
   struct radv_wddm2_winsys *ws = make_compute_ws();
   struct radeon_winsys_ctx *c = device_ctx(ws);
   struct vk_wddm2_monitored_fence timeline, probe;
   app_fence(&timeline);
   app_fence(&probe);

   /* The model of the fake host: without the flag, a value behind a queued one is refused. */
   uint64_t five = 5, four = 4;
   D3DKMT_SIGNALSYNCHRONIZATIONOBJECTFROMGPU2 raw = {
      .ObjectCount = 1,
      .ObjectHandleArray = &probe.handle,
      .BroadcastContextCount = 1,
      .BroadcastContextArray = &gfx(c)->context_h,
      .MonitoredFenceValueArray = &five,
   };
   check(fake_dispatch(&h, BC250_HOST_SignalSynchronizationObjectFromGpu2, &raw) == 0, "the model: 5 is queued");
   raw.MonitoredFenceValueArray = &four;
   check(fake_dispatch(&h, BC250_HOST_SignalSynchronizationObjectFromGpu2, &raw) != 0 && h.refused_signals == 1,
         "the model: 4 behind 5 without AllowFenceRewind is refused");
   h.refused_signals = 0;
   h.rewind_signals = 0;

   struct radeon_winsys_bo *bo[1];
   uint32_t *map[1];
   if (!pattern_bos(ws, 1, bo, map)) {
      check(false, "a mapped command BO");
      return;
   }
   struct fake_cs fb, fa, fc;
   struct ac_cmdbuf *cs_b = fake_cs(&fb, bo[0], bo[0]->va, 16);
   struct ac_cmdbuf *cs_a = fake_cs(&fa, NULL, 0x100000, 8);
   struct ac_cmdbuf *cs_c = fake_cs(&fc, NULL, 0x100000, 8);
   const struct vk_sync_wait wait4 = {.sync = &timeline.base, .wait_value = 4};
   const struct vk_sync_wait wait5 = {.sync = &timeline.base, .wait_value = 5};
   const struct vk_sync_signal signal4 = {.sync = &timeline.base, .signal_value = 4};
   const struct vk_sync_signal signal5 = {.sync = &timeline.base, .signal_value = 5};
   const struct vk_sync_signal signal6 = {.sync = &timeline.base, .signal_value = 6};

   unsigned mark = h.n_ev;
   check(submit_ip(ws, c, AMD_IP_COMPUTE, 1, &cs_b, 1, &wait4, 1, &signal5) == VK_SUCCESS,
         "COMPUTE B waits for 4 and signals 5");
   check(event_is(find_op(mark, BC250_HOST_WaitForSynchronizationObjectFromGpu, 0),
                  BC250_HOST_WaitForSynchronizationObjectFromGpu, compute(c)->context_h, timeline.handle, 4),
         "the node 2 context waits for 4 on the GPU");
   check(submit_ip(ws, c, AMD_IP_GFX, 1, &cs_a, 0, NULL, 1, &signal4) == VK_SUCCESS,
         "GFX A: the signal of 4, queued behind 5, is accepted");
   check(submit_ip(ws, c, AMD_IP_GFX, 1, &cs_c, 1, &wait5, 1, &signal6) == VK_SUCCESS,
         "GFX C waits for 5 and signals 6");
   check(h.rewind_signals == 3 && !h.refused_signals,
         "the three application signal calls carry AllowFenceRewind (%u, %u refused)", h.rewind_signals,
         h.refused_signals);
   compute_end(ws, c, 1, bo);
}

/* A mapped command BO of dwords dwords (at most LOCK_BYTES_MAX / 4, what the fake Lock2 buffer holds; tag below
 * 16): dword j is 0xB0000000 | tag << 24 | j. */
static uint32_t *
big_pattern_bo(struct radv_wddm2_winsys *ws, unsigned dwords, unsigned tag, struct radeon_winsys_bo **bo)
{
   uint32_t *map = NULL;
   *bo = NULL;
   ws->base.buffer_create(&ws->base, (uint64_t)dwords * 4, 4096, RADEON_DOMAIN_GTT,
                          RADEON_FLAG_CPU_ACCESS | RADEON_FLAG_NO_INTERPROCESS_SHARING, 0, 0, NULL, bo);
   if (!*bo || !(map = ws->base.buffer_map(&ws->base, *bo, false, NULL)))
      return NULL;
   for (unsigned j = 0; j < dwords; j++)
      map[j] = 0xB0000000u | (tag << 24) | j;
   return map;
}

/* The IB1 at the address that a SubmitCommand named, in the gather slot of the queue that holds it. */
static const uint32_t *
ib1_at(const struct radv_wddm2_queue *q, uint64_t va)
{
   for (unsigned i = 0; i < BC250_GATHER_SLOTS_MAX; i++) {
      if (q->bc250_gather[i].bo && q->bc250_gather[i].bo->va == va)
         return (const uint32_t *)q->bc250_gather[i].map;
   }
   return NULL;
}

/* A stream of several IBs, as RADV records a long one: radv_winsys_cs_grow caps each IB at the IB_SIZE field in
 * bytes, and without chaining (BC-250) the stream goes on in the next IB. Laid out as fake_cs. */
struct fake_cs_n {
   struct radv_winsys_cs cs;
   struct set *buffers;
   uint32_t written_primaries[RADV_WDDM2_CS_MAX_PRIMARIES];
   uint8_t num_written_primaries;
   struct radv_wddm2_bo **recent;
   struct radv_winsys_ib ib[8];
};
_Static_assert(offsetof(struct fake_cs_n, buffers) == offsetof(struct radv_wddm2_cs, buffers),
               "fake_cs_n::buffers matches radv_wddm2_cs");
_Static_assert(offsetof(struct fake_cs_n, written_primaries) == offsetof(struct radv_wddm2_cs, written_primaries),
               "fake_cs_n::written_primaries matches radv_wddm2_cs");
_Static_assert(offsetof(struct fake_cs_n, num_written_primaries) == offsetof(struct radv_wddm2_cs, num_written_primaries),
               "fake_cs_n::num_written_primaries matches radv_wddm2_cs");

/* count IBs of cdw[i] dwords, one after the other from the start of bo. */
static struct ac_cmdbuf *
fake_cs_n(struct fake_cs_n *f, struct radeon_winsys_bo *bo, unsigned count, const unsigned *cdw)
{
   memset(f, 0, sizeof(*f));
   uint64_t va = bo->va;
   for (unsigned i = 0; i < count && i < ARRAY_SIZE(f->ib); i++) {
      f->ib[i].bo = bo;
      f->ib[i].va = va;
      f->ib[i].cdw = cdw[i];
      va += (uint64_t)cdw[i] * 4;
   }
   f->cs.ib_buffers = f->ib;
   f->cs.num_ib_buffers = MIN2(count, ARRAY_SIZE(f->ib));
   f->cs.hw_ip = AMD_IP_GFX;
   return &f->cs.base;
}

/* The SubmitCommand calls since mark: how many, and the first two (-1 where there is none). */
static unsigned
two_submits(unsigned mark, int *first, int *second)
{
   *first = find_op(mark, BC250_HOST_SubmitCommand, 0);
   *second = *first >= 0 ? find_op(*first + 1, BC250_HOST_SubmitCommand, 0) : -1;
   return count_op(mark, BC250_HOST_SubmitCommand);
}

/* Collect up to cap SubmitCommand event indices since mark (-1 where absent); returns total count. */
static unsigned
collect_submits(unsigned mark, int *out, unsigned cap)
{
   unsigned pos = mark;
   for (unsigned i = 0; i < cap; i++)
      out[i] = -1;
   for (unsigned i = 0; i < cap; i++) {
      int idx = find_op(pos, BC250_HOST_SubmitCommand, 0);
      if (idx < 0)
         break;
      out[i] = idx;
      pos = (unsigned)idx + 1u;
   }
   return count_op(mark, BC250_HOST_SubmitCommand);
}

/* The IB1 that the SubmitCommand at index ran, in q's gather ring; NULL if index < 0. */
static const uint32_t *
part_ib1(const struct radv_wddm2_queue *q, int index)
{
   return index >= 0 ? ib1_at(q, h.ev[index].value) : NULL;
}

/* BD-564: a COMPUTE submission copies every IB into its IB1 (the compute ring runs no IB2), so the IB1 is the
 * sum of the streams. At exactly the IB_SIZE field, 0xFFFFF dwords, it is one kernel submission. One dword over,
 * the winsys splits it at the CS boundary into two kernel submissions on the same context, in order, each the
 * copy of one stream (contract (a) and (f)). The two IB1s take two gather slots, which retire with the one
 * progress value of the submission; the kernel signal of that value follows the last part. Before the split the
 * winsys refused it ("gather exceeds IB_SIZE field") and the application lost its device. */
static void
test_split_compute_limit(void)
{
   const unsigned half = 0x80000;
   const uint32_t SIGNAL = BC250_HOST_SignalSynchronizationObjectFromGpu2;
   struct radv_wddm2_winsys *ws = make_compute_ws();
   struct radeon_winsys_ctx *c = device_ctx(ws);
   struct radeon_winsys_bo *bo[3];
   const uint32_t *map[3];
   map[0] = big_pattern_bo(ws, half, 1, &bo[0]);
   map[1] = big_pattern_bo(ws, half, 2, &bo[1]);
   map[2] = big_pattern_bo(ws, 64, 3, &bo[2]);
   if (!map[0] || !map[1] || !map[2]) {
      check(false, "three mapped command BOs");
      return;
   }
   struct fake_cs fa, fb, fc;
   struct ac_cmdbuf *cs[3];

   /* The positive control: 0x80000 + 0x7FFFF dwords, the largest IB1, is one kernel submission. */
   cs[0] = fake_cs(&fa, bo[0], bo[0]->va, half);
   cs[1] = fake_cs(&fb, bo[1], bo[1]->va, half - 1);
   unsigned mark = h.n_ev;
   const VkResult control = submit_ip(ws, c, AMD_IP_COMPUTE, 2, cs, 0, NULL, 0, NULL);
   const unsigned control_submits = count_op(mark, BC250_HOST_SubmitCommand);
   check(control == VK_SUCCESS && control_submits == 1 && one_ib1(compute(c), 0xFFFFF),
         "0x80000 + 0x7FFFF dwords on COMPUTE: one IB1 of 0xFFFFF dwords (result %d, %u SubmitCommand, %u bytes)",
         control, control_submits, h.submit_bytes);
   const uint32_t *ib1 = last_ib1(compute(c));
   check(ib1 && !memcmp(ib1, map[0], half * 4) && !memcmp(ib1 + half, map[1], (half - 1) * 4),
         "both streams are copied whole, in order");
   check(split_counts(ws, 0, 0, 0), "no split: splits, split_parts and split_refused stay 0");

   /* One dword over: 0x80000 + 0x80000 dwords. */
   struct radv_wddm2_queue *q = compute(c);
   const unsigned slots = ws->bc250_gather_slots, index = q->bc250_gather_index;
   const uint64_t value = q->bc250_progress.wait_value + 1;
   cs[0] = fake_cs(&fa, bo[0], bo[0]->va, half);
   cs[1] = fake_cs(&fb, bo[1], bo[1]->va, half);
   mark = h.n_ev;
   const bool captured = stderr_begin();
   const VkResult result = submit_ip(ws, c, AMD_IP_COMPUTE, 2, cs, 0, NULL, 0, NULL);
   stderr_end();
   check(result == VK_SUCCESS,
         "BD-564: 0x80000 + 0x80000 dwords on COMPUTE, one dword over IB_SIZE, is accepted (result %d)", result);
   char line[512], want[160];
   snprintf(want, sizeof(want), "bc250: submission of 1048576 dwords split into 2 parts (524288/524288) on ip %u",
            (unsigned)AMD_IP_COMPUTE);
   const unsigned split_lines = stderr_lines("split into", line, sizeof(line));
   check(captured && split_lines == 1 && has(line, want) && !has(line, "not applied") &&
            !stderr_lines("gather exceeds", NULL, 0),
         "the log line of the split, once: \"%s\" (%u lines)", line, split_lines);
   int first, second;
   const unsigned submits = two_submits(mark, &first, &second);
   check(submits == 2 && second > first && h.ev[first].context == q->context_h && h.ev[second].context == q->context_h,
         "it becomes two kernel submissions, in order, on the node 2 context (%u SubmitCommand)", submits);
   const uint32_t *part1 = part_ib1(q, first), *part2 = part_ib1(q, second);
   check(part1 && part2 && part1 != part2 && h.ev[first].bytes == half * 4 && h.ev[second].bytes == half * 4 &&
            !memcmp(part1, map[0], half * 4) && !memcmp(part2, map[1], half * 4),
         "part 1 is the copy of the first stream and part 2 the copy of the second, 0x80000 dwords each");
   check(split_counts(ws, 1, 2, 0), "counted: 1 split, 2 parts, 0 refused (%" PRIu64 ", %" PRIu64 ", %" PRIu64 ")",
         ws->submit_stats.splits, ws->submit_stats.split_parts, ws->submit_stats.split_refused);
   check(q->bc250_gather_index == (index + 2) % slots && q->bc250_gather[index].retire_value == value &&
            q->bc250_gather[(index + 1) % slots].retire_value == value && q->bc250_progress.wait_value == value,
         "the parts take two gather slots, which retire with the one progress value %" PRIu64 " of the submission",
         value);
   const int progress = find_naming(mark, SIGNAL, q->bc250_progress.handle);
   check(progress > second && second >= 0 && event_names(progress, q->bc250_progress.handle, value),
         "the kernel signal of progress %" PRIu64 " follows the last part, and no earlier call names it", value);

   /* A part may fill the field: 0x80000 + 0x7FFFF + 8 dwords is a part of 0xFFFFF dwords, then one of 8. */
   cs[0] = fake_cs(&fa, bo[0], bo[0]->va, half);
   cs[1] = fake_cs(&fb, bo[1], bo[1]->va, half - 1);
   cs[2] = fake_cs(&fc, bo[2], bo[2]->va, 8);
   mark = h.n_ev;
   const VkResult full = submit_ip(ws, c, AMD_IP_COMPUTE, 3, cs, 0, NULL, 0, NULL);
   const unsigned full_submits = two_submits(mark, &first, &second);
   part1 = part_ib1(q, first);
   part2 = part_ib1(q, second);
   check(full == VK_SUCCESS && full_submits == 2 && part1 && part2 && h.ev[first].bytes == 0xFFFFF * 4 &&
            h.ev[second].bytes == 8 * 4 && !memcmp(part1, map[0], half * 4) &&
            !memcmp(part1 + half, map[1], (half - 1) * 4) &&
            !memcmp(part2, map[2], 8 * 4) && split_counts(ws, 2, 4, 0),
         "0x80000 + 0x7FFFF + 8 dwords: part 1 fills the field with the first two streams, part 2 is the last 8 "
         "dwords (result %d, %u SubmitCommand)",
         full, full_submits);
   compute_end(ws, c, 3, bo);
}

/* BD-564, contract (d) and (f) for one CS: a split cuts only where a CS starts, never inside one, where the
 * state of an IB carries over to the next. A CS of five IBs of 0x33333 dwords, 0xFFFFF in all, is one IB1. With
 * one dword more it cannot go: the submission fails before the kernel sees any of it and before any signal. No
 * SubmitCommand, no signal of the application's fence, no publication, the gather slot not taken, split_refused
 * counted. Preparation failed before the tracker could publish a new value. */
static void
test_split_single_cs(void)
{
   const unsigned fifth = 0x33333;
   const uint32_t SIGNAL = BC250_HOST_SignalSynchronizationObjectFromGpu2;
   struct radv_wddm2_winsys *ws = make_compute_ws();
   struct radeon_winsys_ctx *c = device_ctx(ws);
   struct radeon_winsys_bo *bo[1];
   const uint32_t *map = big_pattern_bo(ws, 0x100000, 1, &bo[0]);
   if (!map) {
      check(false, "a mapped command BO of 0x100000 dwords");
      return;
   }
   struct vk_wddm2_monitored_fence f1;
   app_fence(&f1);
   const struct vk_sync_signal signal1 = {.sync = &f1.base, .signal_value = 1};
   struct fake_cs_n f;
   unsigned cdw[5] = {fifth, fifth, fifth, fifth, fifth};
   struct ac_cmdbuf *cs = fake_cs_n(&f, bo[0], 5, cdw);

   unsigned mark = h.n_ev;
   const VkResult control = submit_ip(ws, c, AMD_IP_COMPUTE, 1, &cs, 0, NULL, 1, &signal1);
   struct radv_wddm2_queue *q = compute(c);
   check(control == VK_SUCCESS && count_op(mark, BC250_HOST_SubmitCommand) == 1 && one_ib1(q, 0xFFFFF) &&
            !memcmp(last_ib1(q), map, 0xFFFFF * 4) && split_counts(ws, 0, 0, 0),
         "one CS of five IBs, 0xFFFFF dwords: one IB1, the five copies in order, no split (result %d)", control);

   const unsigned index = q->bc250_gather_index;
   const uint64_t last = q->bc250_progress.wait_value, retire = q->bc250_gather[index].retire_value;
   const struct vk_sync_signal signal2 = {.sync = &f1.base, .signal_value = 2};
   cdw[4] = fifth + 1;
   cs = fake_cs_n(&f, bo[0], 5, cdw);
   mark = h.n_ev;
   const bool captured = stderr_begin();
   const VkResult result = submit_ip(ws, c, AMD_IP_COMPUTE, 1, &cs, 0, NULL, 1, &signal2);
   stderr_end();
   check(result == VK_ERROR_DEVICE_LOST && !count_op(mark, BC250_HOST_SubmitCommand) && split_counts(ws, 0, 0, 1),
         "one dword more: device lost, no SubmitCommand, split_refused 1 (result %d, %u SubmitCommand)", result,
         count_op(mark, BC250_HOST_SubmitCommand));
   char line[512];
   const unsigned refusals = stderr_lines("bc250: CS ", line, sizeof(line));
   check(captured && refusals == 1 &&
            has(line, "bc250: CS 1 of 1 needs an IB1 of 1048576 dwords, above the IB_SIZE field (1048575): a split at "
                      "CS boundaries cannot help") &&
            !stderr_lines("split into", NULL, 0) && !stderr_lines("gather exceeds", NULL, 0),
         "the refusal line names the CS, its IB1 and the field, once; no split line (%u lines: %s)", refusals, line);
   check(find_naming(mark, SIGNAL, f1.handle) < 0 && find_op(mark, BC250_HOST_PUBLISH_PROGRESS, 0) < 0 &&
            q->bc250_progress.wait_value == last,
         "no signal of the application's fence, no publication; the queue's last value stays %" PRIu64, last);
   check(!count_op(mark, SIGNAL) && !q->bc250_progress_repaired && q->bc250_tracker &&
            q->bc250_tracker->published == last,
         "prepare failed before publication: the tracker stays at %" PRIu64 " and no signal repairs it", last);
   check(q->bc250_gather_index == index && q->bc250_gather[index].retire_value == retire,
         "the gather slot is not taken: the ring index and the slot's retirement value stay");
   compute_end(ws, c, 1, bo);
}

/* BD-564, contract (b), (e) and (f) with the GPU's progress write (BC250_PROGRESS_FENCE=gpu, the default): the
 * IB1 ends with the 8-dword write, padded to 8 dwords. 0xFFFF0 dwords of streams make an IB1 of 0xFFFF8, the
 * largest: one IB1, word for word the copies and then the write. 8 dwords more need 0x100000: two parts, and
 * the write, the end of the whole submission, goes only into the last one. The application's wait comes before
 * the first part; the publication of progress and the application's signal come after the last. */
static void
test_split_gpu_write(void)
{
   const unsigned half = 0x80000;
   const uint32_t SIGNAL = BC250_HOST_SignalSynchronizationObjectFromGpu2;
   struct radv_wddm2_winsys *ws = make_compute_ws();
   h.gpu_va_mode = 1;
   struct radeon_winsys_ctx *c = device_ctx(ws);
   struct radv_wddm2_queue *q = compute(c);
   watch(q);
   struct radeon_winsys_bo *bo[3];
   const uint32_t *map[2];
   map[0] = big_pattern_bo(ws, half, 1, &bo[0]);
   map[1] = big_pattern_bo(ws, half, 2, &bo[1]);
   if (!map[0] || !map[1] || !big_pattern_bo(ws, 64, 3, &bo[2])) {
      check(false, "three mapped command BOs");
      return;
   }
   struct fake_cs fa, fb;
   struct ac_cmdbuf *cs[2];

   /* A first submission makes the node 2 context and its progress fence, with a GPU address. */
   cs[0] = fake_cs(&fa, bo[2], bo[2]->va, 64);
   const VkResult made = submit_ip(ws, c, AMD_IP_COMPUTE, 1, cs, 0, NULL, 0, NULL);
   const uint64_t va = q->bc250_progress_va;
   check(made == VK_SUCCESS && va && va == fence_va(q->bc250_progress.handle),
         "the COMPUTE queue's IB1s write its progress fence (GPU address 0x%" PRIx64 ")", va);

   /* 0x80000 + 0x7FFF0 dwords: one IB1 of 0xFFFF8, the copies, then the write. */
   uint64_t value = q->bc250_progress.wait_value + 1;
   cs[0] = fake_cs(&fa, bo[0], bo[0]->va, half);
   cs[1] = fake_cs(&fb, bo[1], bo[1]->va, half - 16);
   unsigned mark = h.n_ev;
   VkResult result = submit_ip(ws, c, AMD_IP_COMPUTE, 2, cs, 0, NULL, 0, NULL);
   const uint32_t *ib1 = last_ib1(q);
   check(result == VK_SUCCESS && count_op(mark, BC250_HOST_SubmitCommand) == 1 && one_ib1(q, 0xFFFF8) &&
            !memcmp(ib1, map[0], half * 4) && !memcmp(ib1 + half, map[1], (half - 16) * 4) &&
            is_progress_write(ib1 + 0xFFFF0, va, value) && split_counts(ws, 0, 0, 0),
         "0x80000 + 0x7FFF0 dwords: one IB1 of 0xFFFF8 dwords, the two copies, then the write of progress %" PRIu64
         " (%u bytes), no split",
         value, h.submit_bytes);

   /* 8 dwords more, 0x80000 + 0x7FFF8: with the write, an IB1 of 0x100000. */
   struct vk_wddm2_monitored_fence w, f1;
   app_fence(&w);
   app_fence(&f1);
   const struct vk_sync_wait wait3 = {.sync = &w.base, .wait_value = 3};
   const struct vk_sync_signal signal1 = {.sync = &f1.base, .signal_value = 1};
   value = q->bc250_progress.wait_value + 1;
   cs[0] = fake_cs(&fa, bo[0], bo[0]->va, half);
   cs[1] = fake_cs(&fb, bo[1], bo[1]->va, half - 8);
   mark = h.n_ev;
   const unsigned rm_not_last = h.rm_not_last, rm_bad = h.rm_bad;
   result = submit_ip(ws, c, AMD_IP_COMPUTE, 2, cs, 1, &wait3, 1, &signal1);
   int first, second;
   const unsigned submits = two_submits(mark, &first, &second);
   check(result == VK_SUCCESS && submits == 2 && second > first && split_counts(ws, 1, 2, 0),
         "8 dwords more, 0x80000 + 0x7FFF8: two parts, counted (result %d, %u SubmitCommand)", result, submits);
   const uint32_t *part1 = part_ib1(q, first), *part2 = part_ib1(q, second);
   check(part1 && h.ev[first].bytes == half * 4 && !memcmp(part1, map[0], half * 4) && !h.ev[first].progress_write,
         "part 1: the copy of the first stream, 0x80000 dwords, and no progress write");
   check(part2 && h.ev[second].bytes == half * 4 && !memcmp(part2, map[1], (half - 8) * 4) &&
            is_progress_write(part2 + half - 8, va, value) && h.ev[second].progress_write == value,
         "part 2: the copy of the second stream, then the write of progress %" PRIu64 " as its last packet", value);
   check(h.rm_not_last == rm_not_last && h.rm_bad == rm_bad,
         "the fake GPU finds each progress write last in its IB1, and well formed");
   const int wait = find_naming(mark, BC250_HOST_WaitForSynchronizationObjectFromGpu, w.handle);
   const int publish = find_op(mark, BC250_HOST_PUBLISH_PROGRESS, 0);
   const int signal = find_naming(mark, SIGNAL, f1.handle);
   check(wait >= 0 && wait < first && event_names(wait, w.handle, 3) &&
            find_op(first, BC250_HOST_WaitForSynchronizationObjectFromGpu, 0) < 0,
         "the application's wait for 3 comes before part 1, and no GPU wait comes after it");
   check(second >= 0 && publish > second && signal > publish && event_names(signal, f1.handle, 1) &&
            count_op(mark, SIGNAL) == 1 && find_naming(mark, SIGNAL, q->bc250_progress.handle) < 0,
         "after part 2: the publication of progress %" PRIu64 ", then the one signal call, f1 = 1", value);
   unsigned calls = 0;
   check(signals_behind_writes(mark, q, &calls) && calls == 1,
         "the application's signal follows the IB1 that writes the published progress value (%u calls)", calls);
   check(fence_value(q->bc250_progress.handle) < value && gpu_run(8) && fence_value(q->bc250_progress.handle) == value,
         "the progress fence reads %" PRIu64 " once the fake GPU has run the writes", value);
   compute_end(ws, c, 3, bo);
}

/* BD-564, contract (c): each part is an IB1 the CP can run on its own. RADV puts the initial preamble before
 * the first stream, the continue preamble before each later one and the postamble after the last
 * (radv_queue_submit_normal). A part starts where a CS starts, with the preamble of that CS, and every part
 * ends with the postamble, as every kernel submission of the amdgpu winsys does. */
static void
test_split_preambles(void)
{
   const unsigned half = 0x80000;
   struct radv_wddm2_winsys *ws = make_compute_ws();
   struct radeon_winsys_ctx *c = device_ctx(ws);
   struct radeon_winsys_bo *bo[3];
   const uint32_t *map[3];
   map[0] = big_pattern_bo(ws, half, 1, &bo[0]);
   map[1] = big_pattern_bo(ws, half, 2, &bo[1]);
   map[2] = big_pattern_bo(ws, 1024, 3, &bo[2]);
   if (!map[0] || !map[1] || !map[2]) {
      check(false, "three mapped command BOs");
      return;
   }
   struct fake_cs fa, fb, fi, fc, fp;
   struct ac_cmdbuf *cs[2] = {fake_cs(&fa, bo[0], bo[0]->va, half), fake_cs(&fb, bo[1], bo[1]->va, half)};
   struct ac_cmdbuf *initial = fake_cs(&fi, bo[2], bo[2]->va, 16);
   struct ac_cmdbuf *cont = fake_cs(&fc, bo[2], bo[2]->va + 256, 24);
   struct ac_cmdbuf *post = fake_cs(&fp, bo[2], bo[2]->va + 512, 8);
   struct ac_cmdbuf *all[] = {cs[0], cs[1], initial, cont, post};
   for (unsigned i = 0; i < ARRAY_SIZE(all); i++)
      radv_winsys_cs(all[i])->hw_ip = AMD_IP_COMPUTE;
   const struct radv_winsys_submit_info info = {
      .ip_type = AMD_IP_COMPUTE,
      .cs_count = 2,
      .cs_array = cs,
      .initial_preamble_count = 1,
      .initial_preamble_cs = &initial,
      .continue_preamble_count = 1,
      .continue_preamble_cs = &cont,
      .postamble_count = 1,
      .postamble_cs = &post,
   };
   const unsigned mark = h.n_ev;
   const VkResult result = ws->base.cs_submit(c, &info, 0, NULL, 0, NULL);
   struct radv_wddm2_queue *q = compute(c);
   int first, second;
   const unsigned submits = two_submits(mark, &first, &second);
   check(result == VK_SUCCESS && submits == 2 && second > first && split_counts(ws, 1, 2, 0),
         "16 + 0x80000 + 24 + 0x80000 + 8 dwords with the preambles and the postamble: two parts (result %d, %u "
         "SubmitCommand)",
         result, submits);
   const uint32_t *part1 = part_ib1(q, first), *part2 = part_ib1(q, second);
   check(part1 && h.ev[first].bytes == (16 + half + 8) * 4 && !memcmp(part1, map[2], 16 * 4) &&
            !memcmp(part1 + 16, map[0], half * 4) && !memcmp(part1 + 16 + half, map[2] + 128, 8 * 4),
         "part 1: the initial preamble, the first stream, the postamble");
   check(part2 && h.ev[second].bytes == (24 + half + 8) * 4 && !memcmp(part2, map[2] + 64, 24 * 4) &&
            !memcmp(part2 + 24, map[1], half * 4) && !memcmp(part2 + 24 + half, map[2] + 128, 8 * 4),
         "part 2: the continue preamble, the second stream, the postamble");
   compute_end(ws, c, 3, bo);
}

/* BD-564 on the GFX queue: a stream that calls an IB2 itself is copied into the IB1 (the CP has no third level),
 * the others are called. Two copied streams of 0x80000 dwords and a called one need an IB1 above the field:
 * part 1 is the first copy; part 2 the second copy, the IB2 call of the third stream and a 4-dword NOP to the
 * padding of 8 dwords of the GFX queue. */
static void
test_split_gfx_nested(void)
{
   const unsigned half = 0x80000;
   clear_ib_env();
   struct radv_wddm2_winsys *ws = make_ib_ws();
   struct radeon_winsys_ctx *c = device_ctx(ws);
   struct radeon_winsys_bo *bo[3];
   const uint32_t *map[2];
   map[0] = big_pattern_bo(ws, half, 1, &bo[0]);
   map[1] = big_pattern_bo(ws, half, 2, &bo[1]);
   if (!map[0] || !map[1] || !big_pattern_bo(ws, 64, 3, &bo[2])) {
      check(false, "three mapped command BOs");
      return;
   }
   struct fake_cs fa, fb, fn;
   struct ac_cmdbuf *cs[3] = {fake_cs(&fa, bo[0], bo[0]->va, half), fake_cs(&fb, bo[1], bo[1]->va, half),
                              fake_cs(&fn, bo[2], bo[2]->va, 16)};
   fa.cs.calls_ib2 = fb.cs.calls_ib2 = true;
   const unsigned mark = h.n_ev;
   const VkResult result = submit(ws, c, 3, cs, 0, NULL, 0, NULL);
   struct radv_wddm2_queue *q = gfx(c);
   int first, second;
   const unsigned submits = two_submits(mark, &first, &second);
   check(result == VK_SUCCESS && submits == 2 && second > first && h.ev[first].context == q->context_h &&
            h.ev[second].context == q->context_h && split_counts(ws, 1, 2, 0),
         "two nested streams of 0x80000 dwords and a plain one on GFX: two parts on the GFX context (result %d, %u "
         "SubmitCommand)",
         result, submits);
   const uint32_t *part1 = part_ib1(q, first), *part2 = part_ib1(q, second);
   check(part1 && h.ev[first].bytes == half * 4 && !memcmp(part1, map[0], half * 4),
         "part 1: the copy of the first nested stream, 0x80000 dwords");
   check(part2 && h.ev[second].bytes == (half + 8) * 4 && !memcmp(part2, map[1], half * 4) &&
            is_ib2_call(part2 + half, bo[2]->va, 16) && part2[half + 4] == NOP_4DW && !part2[half + 5] &&
            !part2[half + 6] && !part2[half + 7],
         "part 2: the copy of the second, the IB2 call of the plain stream, the 4-dword NOP: 0x80008 dwords");
   check(ws->bc250_inline_submits == 1, "the split submission is counted once as an IB2 fallback (%" PRIu64 ")",
         ws->bc250_inline_submits);
   compute_end(ws, c, 3, bo);
}

/* BD-564 with a busy ring (BD-254): a part after the first can find its slot still in use by a job that has not
 * retired. That slot takes another BO, as the caller does for the first part, and the CPU does not wait for the
 * progress fence (the CPU waits of the two new BOs are their own): the busy IB1 stays as it is until its job
 * retires. Fifteen submissions, none retired, leave the queue at slot 15 of 16; a split of two parts then takes
 * slot 15 and slot 0, whose IB1 still holds the write of progress 1. */
static void
test_split_busy_slot(void)
{
   const unsigned half = 0x80000;
   struct radv_wddm2_winsys *ws = make_compute_ws();
   h.gpu_va_mode = 1;
   struct radeon_winsys_ctx *c = device_ctx(ws);
   struct radv_wddm2_queue *q = compute(c);
   watch(q);
   struct radeon_winsys_bo *bo[3];
   if (!big_pattern_bo(ws, half, 1, &bo[0]) || !big_pattern_bo(ws, half, 2, &bo[1]) ||
       !big_pattern_bo(ws, 64, 3, &bo[2])) {
      check(false, "three mapped command BOs");
      return;
   }
   struct fake_cs fa, fb;
   struct ac_cmdbuf *cs[2];
   const unsigned slots = ws->bc250_gather_slots;
   bool accepted = true;
   for (unsigned i = 0; i + 1 < slots; i++) {
      cs[0] = fake_cs(&fa, bo[2], bo[2]->va, 64);
      accepted &= submit_ip(ws, c, AMD_IP_COMPUTE, 1, cs, 0, NULL, 0, NULL) == VK_SUCCESS;
   }
   const struct bc250_gather_slot old = q->bc250_gather[0];
   check(accepted && q->bc250_gather_index == slots - 1 && old.bo && old.map && old.retire_value == 1 &&
            !fence_value(q->bc250_progress.handle),
         "%u submissions, none retired: the queue is at slot %u, slot 0 holds the IB1 of progress 1", slots - 1,
         q->bc250_gather_index);
   if (!old.bo || !old.map)
      return;
   uint32_t before[72];
   memcpy(before, old.map, sizeof(before));
   const uint64_t busy = ws->submit_stats.gather_busy, spares = ws->submit_stats.gather_spares;

   cs[0] = fake_cs(&fa, bo[0], bo[0]->va, half);
   cs[1] = fake_cs(&fb, bo[1], bo[1]->va, half);
   const unsigned mark = h.n_ev;
   const VkResult result = submit_ip(ws, c, AMD_IP_COMPUTE, 2, cs, 0, NULL, 0, NULL);
   int first, second;
   const unsigned submits = two_submits(mark, &first, &second);
   check(result == VK_SUCCESS && submits == 2 && split_counts(ws, 1, 2, 0) &&
            find_op(mark, BC250_HOST_WaitForSynchronizationObjectFromCpu, q->bc250_progress.handle) < 0,
         "a split of two parts, with no CPU wait for progress (result %d, %u SubmitCommand)", result, submits);
   check(ws->submit_stats.gather_busy == busy + 1 && ws->submit_stats.gather_spares == spares + 1 && second >= 0 &&
            h.ev[second].value != old.bo->va && q->bc250_gather[0].bo != old.bo,
         "part 2 finds slot 0 busy: the slot takes a new BO and the busy one goes to the spares (%" PRIu64
         " busy, %" PRIu64 " spares)",
         ws->submit_stats.gather_busy - busy, ws->submit_stats.gather_spares - spares);
   check(!memcmp(old.map, before, sizeof(before)), "the IB1 of progress 1 is untouched");
   check(gpu_run(64) && fence_value(q->bc250_progress.handle) == q->bc250_progress.wait_value,
         "the fake GPU runs every write, up to progress %" PRIu64, q->bc250_progress.wait_value);
   compute_end(ws, c, 3, bo);
   check(!live(h.allocs, h.n_allocs, false), "no gather BO and no spare is left (%u live)",
         live(h.allocs, h.n_allocs, false));
}

/* Three COMPUTE streams of 0x80000 dwords, a split into three parts, behind a first submission that made the
 * node 2 context. The caller checks what follows. */
static struct radv_wddm2_queue *
three_part_setup(struct radv_wddm2_winsys *ws, struct radeon_winsys_ctx *c, struct radeon_winsys_bo **bo,
                 struct fake_cs *f, struct ac_cmdbuf **cs)
{
   for (unsigned i = 0; i < 3; i++) {
      if (!big_pattern_bo(ws, 0x80000, i + 1, &bo[i]))
         return NULL;
      cs[i] = fake_cs(&f[i], bo[i], bo[i]->va, 0x80000);
   }
   check(submit_compute_one(ws, c) == VK_SUCCESS, "a first COMPUTE submission makes the node 2 context");
   return compute(c);
}

/* BD-564, contract (d): the kernel refuses part 2 of 3. Part 1 runs; nothing signals: no application signal,
 * no publication of the progress value, the queue's last value stays. The failure comes back before any signal
 * (VK_ERROR_DEVICE_LOST), never a half-signalled submission. The slot of part 1 waits for the progress value of
 * the submission, which the repair signal (R6) gives after part 1 on the context. */
static void
test_split_kmd_refuses(void)
{
   const uint32_t SIGNAL = BC250_HOST_SignalSynchronizationObjectFromGpu2;
   struct radv_wddm2_winsys *ws = make_compute_ws();
   struct radeon_winsys_ctx *c = device_ctx(ws);
   struct radeon_winsys_bo *bo[3];
   struct fake_cs f[3];
   struct ac_cmdbuf *cs[3];
   struct radv_wddm2_queue *q = three_part_setup(ws, c, bo, f, cs);
   if (!q) {
      check(false, "three mapped command BOs of 0x80000 dwords");
      return;
   }
   struct vk_wddm2_monitored_fence f1;
   app_fence(&f1);
   const struct vk_sync_signal signal1 = {.sync = &f1.base, .signal_value = 1};
   const unsigned slots = ws->bc250_gather_slots, index = q->bc250_gather_index;
   const uint64_t last = q->bc250_progress.wait_value, value = last + 1;
   const uint64_t retire2 = q->bc250_gather[(index + 1) % slots].retire_value;

   h.fail_op = BC250_HOST_SubmitCommand;
   h.fail_seen = 0;
   h.fail_nth = 2;
   h.fail_more = 0;
   const unsigned mark = h.n_ev;
   const bool captured = stderr_begin();
   const VkResult result = submit_ip(ws, c, AMD_IP_COMPUTE, 3, cs, 0, NULL, 1, &signal1);
   stderr_end();
   no_failures();
   char line[512];
   const unsigned refused_lines = stderr_lines(" refused 0x", line, sizeof(line));
   check(captured && refused_lines == 1 && has(line, "bc250: part 2 of 3 refused 0x") && has(line, " after 1 accepted"),
         "the log line names the refused part and the accepted parts, once (%u lines: %s)", refused_lines, line);
   int first, second;
   const unsigned submits = two_submits(mark, &first, &second);
   check(result == VK_ERROR_DEVICE_LOST && submits == 2 && second > first && h.ev[first].value &&
            !h.ev[second].value,
         "the kernel accepts part 1 and refuses part 2: device lost, part 3 never goes (result %d, %u SubmitCommand)",
         result, submits);
   check(find_naming(mark, SIGNAL, f1.handle) < 0 && find_op(mark, BC250_HOST_PUBLISH_PROGRESS, 0) < 0 &&
            q->bc250_progress.wait_value == last,
         "no signal of the application's fence, no publication; the queue's last value stays %" PRIu64, last);
   const int repair = find_naming(mark, SIGNAL, q->bc250_progress.handle);
   check(count_op(mark, SIGNAL) == 1 && repair > second && event_names(repair, q->bc250_progress.handle, value) &&
            h.ev[repair].context == q->context_h,
         "the one signal call, after the refusal, is the repair of progress %" PRIu64 " on the node 2 context", value);
   check(q->bc250_gather_index == index && q->bc250_gather[index].retire_value == value &&
            q->bc250_gather[(index + 1) % slots].retire_value == retire2,
         "the slot of the accepted part 1 retires with %" PRIu64 ", the slot of part 2 is not taken, the ring index "
         "stays",
         value);
   check(split_counts(ws, 1, 3, 0), "counted as a split of 3 parts, not as refused (%" PRIu64 ", %" PRIu64 ", %" PRIu64
         ")", ws->submit_stats.splits, ws->submit_stats.split_parts, ws->submit_stats.split_refused);
   compute_end(ws, c, 3, bo);
}

/* BD-564, contract (d) before the kernel: everything the winsys can refuse is done for every part before the
 * first SubmitCommand. Here the gather BO of part 2 cannot be made: no part goes, nothing signals, split_refused
 * counts it, and no slot is taken. */
static void
test_split_slot_refused(void)
{
   const uint32_t SIGNAL = BC250_HOST_SignalSynchronizationObjectFromGpu2;
   struct radv_wddm2_winsys *ws = make_compute_ws();
   struct radeon_winsys_ctx *c = device_ctx(ws);
   struct radeon_winsys_bo *bo[3];
   struct fake_cs f[3];
   struct ac_cmdbuf *cs[3];
   struct radv_wddm2_queue *q = three_part_setup(ws, c, bo, f, cs);
   if (!q) {
      check(false, "three mapped command BOs of 0x80000 dwords");
      return;
   }
   struct vk_wddm2_monitored_fence f1;
   app_fence(&f1);
   const struct vk_sync_signal signal1 = {.sync = &f1.base, .signal_value = 1};
   const unsigned index = q->bc250_gather_index;
   const uint64_t last = q->bc250_progress.wait_value;
   const uint64_t retire = q->bc250_gather[index].retire_value;

   h.fail_op = BC250_HOST_CreateAllocation2;
   h.fail_seen = 0;
   h.fail_nth = 2;
   h.fail_more = 0;
   const unsigned mark = h.n_ev;
   const VkResult result = submit_ip(ws, c, AMD_IP_COMPUTE, 3, cs, 0, NULL, 1, &signal1);
   const unsigned made = h.fail_seen;
   no_failures();
   check(result == VK_ERROR_DEVICE_LOST && made == 2 && !count_op(mark, BC250_HOST_SubmitCommand) &&
            split_counts(ws, 0, 0, 1),
         "the gather BO of part 2 is refused: device lost, no part reached the kernel, split_refused 1 (result %d, %u "
         "CreateAllocation2, %u SubmitCommand)",
         result, made, count_op(mark, BC250_HOST_SubmitCommand));
   check(find_naming(mark, SIGNAL, f1.handle) < 0 && find_op(mark, BC250_HOST_PUBLISH_PROGRESS, 0) < 0 &&
            q->bc250_progress.wait_value == last,
         "no signal of the application's fence, no publication; the queue's last value stays %" PRIu64, last);
   check(!count_op(mark, SIGNAL) && !q->bc250_progress_repaired && q->bc250_tracker &&
            q->bc250_tracker->published == last,
         "prepare failed before publication: the tracker stays at %" PRIu64 " and no signal repairs it", last);
   check(q->bc250_gather_index == index && q->bc250_gather[index].retire_value == retire,
         "no slot is taken: the ring index and the retirement value of its slot stay");
   compute_end(ws, c, 3, bo);
}

/* BD-564 + split-gather part-0 contract: part 0 and the final part name WrittenPrimaries (part 0 so host
 * bridges and dxgkrnl serialize incoming present waits before part 0 writes the primary; the final part so
 * dxgkrnl records the end of the whole submission as the latest writer), while middle parts pass none. */
static void
test_split_primaries(void)
{
   const unsigned half = 0x80000;
   struct radv_wddm2_winsys *ws = make_compute_ws();
   struct radeon_winsys_ctx *c = device_ctx(ws);
   struct radeon_winsys_bo *bo[3];
   if (!big_pattern_bo(ws, half, 1, &bo[0]) || !big_pattern_bo(ws, half, 2, &bo[1]) ||
       !big_pattern_bo(ws, half, 3, &bo[2])) {
      check(false, "three mapped command BOs of 0x80000 dwords");
      return;
   }
   struct obj *primary = host_alloc();
   struct radeon_winsys_bo *pbo = NULL;
   check(ws->base.buffer_from_hosted(&ws->base, ws->host.identity, primary->handle, BC250_HOST_IMPORT_PRIMARY,
                                     0x800000000ull, 65536, &pbo) == VK_SUCCESS &&
            pbo,
         "a scan-out primary is imported");
   if (!pbo)
      return;
   struct fake_cs fa, fb, fc;
   struct ac_cmdbuf *cs[3] = {
      fake_cs(&fa, bo[0], bo[0]->va, half),
      fake_cs(&fb, bo[1], bo[1]->va, half),
      fake_cs(&fc, bo[2], bo[2]->va, half),
   };
   fa.buffers = _mesa_pointer_set_create(NULL);
   _mesa_set_add(fa.buffers, radv_wddm2_bo(pbo));

   /* Negative control: referencing pbo without cs_mark_written_primary produces 0 primaries on all 3 parts. */
   const unsigned neg_mark = h.n_ev;
   const VkResult neg_res = submit_ip(ws, c, AMD_IP_COMPUTE, 3, cs, 0, NULL, 0, NULL);
   int neg_p[3];
   const unsigned neg_submits = collect_submits(neg_mark, neg_p, 3);
   check(neg_res == VK_SUCCESS && neg_submits == 3 && neg_p[0] >= 0 && neg_p[1] > neg_p[0] &&
            neg_p[2] > neg_p[1] && h.ev[neg_p[0]].primaries == 0 && h.ev[neg_p[1]].primaries == 0 &&
            h.ev[neg_p[2]].primaries == 0,
         "split gather negative control: unmarked primary yields 0 primaries on all 3 parts (%u, %u, %u)",
         neg_p[0] >= 0 ? h.ev[neg_p[0]].primaries : 0, neg_p[1] >= 0 ? h.ev[neg_p[1]].primaries : 0,
         neg_p[2] >= 0 ? h.ev[neg_p[2]].primaries : 0);

   /* Positive: cs_mark_written_primary on cs[0] -> part 0 and final part (part 2) name it; middle part 1 does not. */
   ws->base.cs_mark_written_primary(cs[0], pbo);
   const unsigned mark = h.n_ev;
   const VkResult result = submit_ip(ws, c, AMD_IP_COMPUTE, 3, cs, 0, NULL, 0, NULL);
   int p[3];
   const unsigned submits = collect_submits(mark, p, 3);
   check(result == VK_SUCCESS && submits == 3 && p[0] >= 0 && p[1] > p[0] && p[2] > p[1] &&
            h.ev[p[0]].primaries == 1 && h.ev[p[0]].primary0 == primary->handle &&
            h.ev[p[1]].primaries == 0 && h.ev[p[1]].primary0 == 0u &&
            h.ev[p[2]].primaries == 1 && h.ev[p[2]].primary0 == primary->handle &&
            h.submit_num_primaries == 1 && h.submit_primaries[0] == primary->handle,
         "3-part split gather: part 0 and part 2 name primary 0x%x, middle part 1 passes none (%u/%u/%u)",
         primary->handle, p[0] >= 0 ? h.ev[p[0]].primaries : 0, p[1] >= 0 ? h.ev[p[1]].primaries : 0,
         p[2] >= 0 ? h.ev[p[2]].primaries : 0);
   _mesa_set_destroy(fa.buffers, NULL);
   ws->base.buffer_destroy(&ws->base, pbo);
   compute_end(ws, c, 3, bo);
}

/* BD-564: a split takes one gather slot per part, all of them before the first part goes. With
 * BC250_GATHER_SLOTS=4, four parts fit; a submission that needs five cannot go: no SubmitCommand, no gather BO
 * made, split_refused counts it. */
static void
test_split_slots_exceeded(void)
{
   LAB_FLAVOUR_ONLY();
   clear_deferred_env();
   _putenv_s("BC250_GATHER_SLOTS", "4");
   struct radv_wddm2_winsys *ws = make_compute_ws();
   _putenv_s("BC250_GATHER_SLOTS", "");
   check(ws->bc250_gather_slots == 4, "BC250_GATHER_SLOTS=4: a ring of 4 slots (%u)", ws->bc250_gather_slots);
   struct radeon_winsys_ctx *c = device_ctx(ws);
   struct radeon_winsys_bo *bo[5];
   struct fake_cs f[5];
   struct ac_cmdbuf *cs[5];
   for (unsigned i = 0; i < 5; i++) {
      if (!big_pattern_bo(ws, 0x80000, i + 1, &bo[i])) {
         check(false, "five mapped command BOs of 0x80000 dwords");
         return;
      }
   }
   check(submit_compute_one(ws, c) == VK_SUCCESS, "a first COMPUTE submission makes the node 2 context");
   struct radv_wddm2_queue *q = compute(c);
   const unsigned index = q->bc250_gather_index;

   for (unsigned i = 0; i < 5; i++)
      cs[i] = fake_cs(&f[i], bo[i], bo[i]->va, 0x80000);
   unsigned mark = h.n_ev;
   const bool captured = stderr_begin();
   VkResult result = submit_ip(ws, c, AMD_IP_COMPUTE, 5, cs, 0, NULL, 0, NULL);
   stderr_end();
   check(result == VK_ERROR_DEVICE_LOST && !count_op(mark, BC250_HOST_SubmitCommand) &&
            !count_op(mark, BC250_HOST_CreateAllocation2) && split_counts(ws, 0, 0, 1) &&
            q->bc250_gather_index == index,
         "five parts on a ring of four: device lost, no SubmitCommand, no gather BO, split_refused 1 (result %d)",
         result);
   char line[512];
   const unsigned refusals = stderr_lines("gather slots", line, sizeof(line));
   check(captured && refusals == 1 &&
            has(line, "bc250: a split of 2621440 dwords needs 5 gather slots, the ring has 4") &&
            !stderr_lines("split into", NULL, 0),
         "the refusal line names the total, the parts and the ring, once; no split line (%u lines: %s)", refusals,
         line);

   for (unsigned i = 0; i < 4; i++)
      cs[i] = fake_cs(&f[i], bo[i], bo[i]->va, 0x80000);
   mark = h.n_ev;
   result = submit_ip(ws, c, AMD_IP_COMPUTE, 4, cs, 0, NULL, 0, NULL);
   check(result == VK_SUCCESS && count_op(mark, BC250_HOST_SubmitCommand) == 4 && split_counts(ws, 1, 4, 1) &&
            q->bc250_gather_index == index,
         "four parts fit the ring of four: four SubmitCommand, the ring index goes round to %u (result %d)",
         q->bc250_gather_index, result);
   compute_end(ws, c, 5, bo);
}

/* BD-564: the slot bound in both flavours, with the default ring of BC250_GATHER_SLOTS_DEFAULT (16) slots and no
 * knob. Sixteen streams of 0x80000 dwords are sixteen parts and fit; seventeen cannot go. Thirty-three are more
 * parts than the plan array holds (BC250_GATHER_SLOTS_MAX, 32): the plan still counts them all, and the refusal
 * names 33. A refused split makes no SubmitCommand and no gather BO, and split_refused counts it. */
static void
test_split_slots_default(void)
{
   enum { STREAMS = 33 };
   clear_deferred_env();
   struct radv_wddm2_winsys *ws = make_compute_ws();
   check(ws->bc250_gather_slots == BC250_GATHER_SLOTS_DEFAULT, "no BC250_GATHER_SLOTS: a ring of %u slots (%u)",
         BC250_GATHER_SLOTS_DEFAULT, ws->bc250_gather_slots);
   struct radeon_winsys_ctx *c = device_ctx(ws);
   struct radeon_winsys_bo *bo[1];
   if (!big_pattern_bo(ws, 0x80000, 1, &bo[0])) {
      check(false, "a mapped command BO of 0x80000 dwords");
      return;
   }
   check(submit_compute_one(ws, c) == VK_SUCCESS, "a first COMPUTE submission makes the node 2 context");
   struct radv_wddm2_queue *q = compute(c);
   const unsigned index = q->bc250_gather_index;
   struct fake_cs f[STREAMS];
   struct ac_cmdbuf *cs[STREAMS];
   for (unsigned i = 0; i < STREAMS; i++)
      cs[i] = fake_cs(&f[i], bo[0], bo[0]->va, 0x80000);

   /* The positive control: as many parts as slots. */
   unsigned mark = h.n_ev;
   VkResult result = submit_ip(ws, c, AMD_IP_COMPUTE, BC250_GATHER_SLOTS_DEFAULT, cs, 0, NULL, 0, NULL);
   check(result == VK_SUCCESS && count_op(mark, BC250_HOST_SubmitCommand) == BC250_GATHER_SLOTS_DEFAULT &&
            split_counts(ws, 1, BC250_GATHER_SLOTS_DEFAULT, 0) && q->bc250_gather_index == index,
         "%u parts fit the ring of %u: one SubmitCommand each, the ring index goes round (result %d)",
         BC250_GATHER_SLOTS_DEFAULT, BC250_GATHER_SLOTS_DEFAULT, result);

   const unsigned counts[2] = {BC250_GATHER_SLOTS_DEFAULT + 1, STREAMS};
   for (unsigned t = 0; t < 2; t++) {
      mark = h.n_ev;
      const bool captured = stderr_begin();
      result = submit_ip(ws, c, AMD_IP_COMPUTE, counts[t], cs, 0, NULL, 0, NULL);
      stderr_end();
      check(result == VK_ERROR_DEVICE_LOST && !count_op(mark, BC250_HOST_SubmitCommand) &&
               !count_op(mark, BC250_HOST_CreateAllocation2) &&
               split_counts(ws, 1, BC250_GATHER_SLOTS_DEFAULT, t + 1) && q->bc250_gather_index == index,
            "%u parts on the ring of %u: device lost, no SubmitCommand, no gather BO, split_refused %u (result %d)",
            counts[t], BC250_GATHER_SLOTS_DEFAULT, t + 1, result);
      char line[512], want[128];
      snprintf(want, sizeof(want), "bc250: a split of %u dwords needs %u gather slots, the ring has %u",
               counts[t] * 0x80000u, counts[t], BC250_GATHER_SLOTS_DEFAULT);
      const unsigned refusals = stderr_lines("gather slots", line, sizeof(line));
      check(captured && refusals == 1 && has(line, want) && !stderr_lines("split into", NULL, 0),
            "the refusal line, once: \"%s\" (%u lines: %s)", want, refusals, line);
   }
   compute_end(ws, c, 1, bo);
}

/* BD-564: BC250_IB_DWORDS (a lab knob) clamps the IB that the CP runs on the one-IB1 path. A split does not
 * clamp its parts: each part is a whole IB1 below the IB_SIZE field. With the knob set, the split line says so
 * once, with the end ", BC250_IB_DWORDS not applied", and no "IB clamped" line comes. The release flavour reads
 * no knob, and its binary must not hold the name (the flavour gate of bc250-win). */
static void
test_split_cap_note(void)
{
   LAB_FLAVOUR_ONLY();
   const unsigned half = 0x80000;
   clear_deferred_env();
   clear_ib_env();
   _putenv_s("BC250_IB_DWORDS", "4096");
   struct radv_wddm2_winsys *ws = with_compute(make_ib_ws());
   clear_ib_env();
   check(ws->bc250_ib_dwords_cap == 4096, "BC250_IB_DWORDS=4096 sets the cap (%lu)", ws->bc250_ib_dwords_cap);
   struct radeon_winsys_ctx *c = device_ctx(ws);
   struct radeon_winsys_bo *bo[2];
   const uint32_t *map[2];
   map[0] = big_pattern_bo(ws, half, 1, &bo[0]);
   map[1] = big_pattern_bo(ws, half, 2, &bo[1]);
   if (!map[0] || !map[1]) {
      check(false, "two mapped command BOs");
      return;
   }
   struct fake_cs fa, fb;
   struct ac_cmdbuf *cs[2];
   cs[0] = fake_cs(&fa, bo[0], bo[0]->va, half);
   cs[1] = fake_cs(&fb, bo[1], bo[1]->va, half);
   const unsigned mark = h.n_ev;
   const bool captured = stderr_begin();
   const VkResult result = submit_ip(ws, c, AMD_IP_COMPUTE, 2, cs, 0, NULL, 0, NULL);
   stderr_end();
   char line[512], want[160];
   snprintf(want, sizeof(want),
            "bc250: submission of 1048576 dwords split into 2 parts (524288/524288) on ip %u, BC250_IB_DWORDS not "
            "applied",
            (unsigned)AMD_IP_COMPUTE);
   const unsigned split_lines = stderr_lines("split into", line, sizeof(line));
   check(result == VK_SUCCESS && captured && split_lines == 1 && has(line, want) &&
            !stderr_lines("IB clamped", NULL, 0),
         "the split line ends with the note, once, and no IB is clamped: \"%s\" (%u lines, result %d)", line,
         split_lines, result);
   int first, second;
   const unsigned submits = two_submits(mark, &first, &second);
   const struct radv_wddm2_queue *q = compute(c);
   const uint32_t *part1 = part_ib1(q, first), *part2 = part_ib1(q, second);
   check(submits == 2 && part1 && part2 && h.ev[first].bytes == half * 4 && h.ev[second].bytes == half * 4 &&
            !memcmp(part1, map[0], half * 4) && !memcmp(part2, map[1], half * 4),
         "both parts go whole, 0x80000 dwords each, not 4096 (%u SubmitCommand)", submits);
   compute_end(ws, c, 2, bo);
}

/* bc250kmd refuses the node 2 context: the COMPUTE submission is lost, nothing is left behind, a
 * later COMPUTE submission tries again, and the GFX queue continues. */
static void
test_compute_refused(void)
{
   struct radv_wddm2_winsys *ws = make_compute_ws();
   struct radeon_winsys_ctx *c = device_ctx(ws);
   h.refuse_nodes = 1u << BC250_COMPUTE_NODE;
   const unsigned syncs = live(h.syncs, h.n_syncs, false);
   check(submit_compute_one(ws, c) == VK_ERROR_DEVICE_LOST,
         "a refused node 2 context loses the COMPUTE submission");
   check(h.context_calls == 2 && h.contexts_made == 1 && !compute(c)->context_h &&
            live(h.syncs, h.n_syncs, false) == syncs && find_op(0, BC250_HOST_SubmitCommand, 0) < 0,
         "one refused call, no context, no fence and no SubmitCommand (%u calls)", h.context_calls);
   check(submit_compute_one(ws, c) == VK_ERROR_DEVICE_LOST && h.context_calls == 3,
         "a later COMPUTE submission asks again (%u calls)", h.context_calls);
   check(submit_one(ws, c) == VK_SUCCESS && h.submit_context == gfx(c)->context_h, "the GFX queue continues");
   compute_end(ws, c, 0, NULL);
}

static struct radv_wddm2_winsys *
sparse_compute_ws(bool phoenix)
{
   struct radv_wddm2_winsys *ws = make_compute_ws();
   ws->gpu_info.family = phoenix ? CHIP_PHOENIX : CHIP_GFX1013;
   ws->gpu_info.gfx_level = phoenix ? GFX11 : GFX10;
   ws->gpu_info.pci_id = phoenix ? 0x15bf : 0x13fe;
   ws->gpu_info.has_bc250_compute_node = true;
   return ws;
}

static VkResult
sparse_map_ip(struct radv_wddm2_winsys *ws, struct radeon_winsys_ctx *ctx, enum amd_ip_type ip_type,
              struct radeon_winsys_bo **bo, const struct vk_sync_wait *wait)
{
   VkResult result = ws->base.buffer_virtual_bind_begin(&ws->base, ctx, ip_type);
   if (result != VK_SUCCESS)
      return result;
   for (unsigned i = 0; i < 2; i++) {
      result = ws->base.buffer_virtual_bind(&ws->base, ctx, ip_type, bo[i], 0, 65536, bo[2], 0);
      if (result != VK_SUCCESS)
         break;
   }
   VkResult end = ws->base.buffer_virtual_bind_end(&ws->base, ctx, ip_type, 0, wait ? 1 : 0, wait,
                                                   result == VK_SUCCESS);
   return result == VK_SUCCESS ? end : result;
}

static VkResult
compute_map(struct radv_wddm2_winsys *ws, struct radeon_winsys_ctx *ctx, struct radeon_winsys_bo **bo,
            const struct vk_sync_wait *wait)
{
   return sparse_map_ip(ws, ctx, AMD_IP_COMPUTE, bo, wait);
}

static void
compute_buffers(struct radv_wddm2_winsys *ws, struct radeon_winsys_bo **bo)
{
   for (unsigned i = 0; i < 3; i++) {
      if (ws->base.buffer_create(&ws->base, 65536, 65536, RADEON_DOMAIN_VRAM,
                                 i == 2 ? RADEON_FLAG_NO_INTERPROCESS_SHARING : RADEON_FLAG_VIRTUAL,
                                 0, 0, NULL, &bo[i]) != VK_SUCCESS || !bo[i])
         exit(2);
   }
}

static void
compute_sparse_first(bool phoenix)
{
   struct radv_wddm2_winsys *ws = sparse_compute_ws(phoenix);
   struct radeon_winsys_ctx *c = device_ctx(ws);
   struct radeon_winsys_bo *bo[3];
   compute_buffers(ws, bo);
   const unsigned mark = h.n_ev;
   const unsigned syncs = live(h.syncs, h.n_syncs, false);
   h.refuse_nodes = 1u << BC250_COMPUTE_NODE;
   check(compute_map(ws, c, bo, NULL) == VK_ERROR_DEVICE_LOST && h.context_calls == 2 &&
            !compute(c)->context_h && live(h.syncs, h.n_syncs, false) == syncs,
         "first map tries node 2 and reports refusal without a partial context");
   check(!count_op(mark, BC250_HOST_UpdateGpuVirtualAddress) &&
            !count_op(mark, BC250_HOST_SignalSynchronizationObjectFromGpu2) &&
            !count_op(mark, BC250_HOST_WaitForSynchronizationObjectFromGpu) &&
            !count_op(mark, BC250_HOST_SubmitCommand), "refusal queues no work, signal or wait");
   compute_end(ws, c, 3, bo);

   ws = sparse_compute_ws(phoenix);
   c = device_ctx(ws);
   compute_buffers(ws, bo);
   check(!compute(c)->context_h && compute_map(ws, c, bo, NULL) == VK_SUCCESS &&
            compute(c)->context_h && compute(c)->vm_fence.wait_value == 3,
         "a map can be the first COMPUTE operation");
   check_context_intent(BC250_IP_COMPUTE, !phoenix);
   const uint32_t node = compute(c)->context_h;
   check(submit_compute_one(ws, c) == VK_SUCCESS && node && h.submit_context == node && h.context_calls == 2,
         "the next IB reuses the same node 2 context");
   compute_end(ws, c, 3, bo);
}

static void
compute_sparse_bound(bool phoenix)
{
   void *const ca = (void *)(uintptr_t)0xA0, *const cb = (void *)(uintptr_t)0xB0;
   struct radv_wddm2_winsys *ws = sparse_compute_ws(phoenix);
   struct radeon_winsys_ctx *a = new_ctx(ws), *b = new_ctx(ws);
   struct radeon_winsys_bo *bo[3];
   compute_buffers(ws, bo);
   check(bind_ip(ws, a, AMD_IP_COMPUTE, ca) == VK_SUCCESS && bind_ip(ws, b, AMD_IP_COMPUTE, cb) == VK_SUCCESS,
         "two bound COMPUTE queues");
   check_context_intent(BC250_IP_COMPUTE, false);
   struct radv_wddm2_queue *qa = compute(a), *qb = compute(b);
   const uint32_t ctx = qb->context_h, vm = qb->vm_fence.handle;
   struct vk_wddm2_monitored_fence before, after;
   app_fence(&before);
   app_fence(&after);
   const struct vk_sync_wait app_wait = {.sync = &before.base, .wait_value = 1};
   const struct vk_sync_signal done = {.sync = &after.base, .signal_value = 1};
   unsigned mark = h.n_ev;
   check(compute_map(ws, b, bo, &app_wait) == VK_SUCCESS, "map two reservations on B");
   check(submit_ip(ws, b, AMD_IP_COMPUTE, 0, NULL, 0, NULL, 1, &done) == VK_SUCCESS,
         "queue the application signal after the map");
   int incoming = find_op(mark, BC250_HOST_WaitForSynchronizationObjectFromGpu, before.handle);
   int outgoing = find_op(mark, BC250_HOST_SignalSynchronizationObjectFromGpu2, after.handle);
   int edge = find_op(mark, BC250_HOST_SignalSynchronizationObjectFromGpu2, vm);
   int first = find_op(mark, BC250_HOST_UpdateGpuVirtualAddress, vm);
   int next = find_op(first + 1, BC250_HOST_UpdateGpuVirtualAddress, vm);
   int wait = find_op(mark, BC250_HOST_WaitForSynchronizationObjectFromGpu, vm);
   check(edge >= 0 && edge < first && first < next && next < wait &&
            event_is(edge, BC250_HOST_SignalSynchronizationObjectFromGpu2, ctx, vm, 1) &&
            event_is(first, BC250_HOST_UpdateGpuVirtualAddress, ctx, vm, 1) &&
            event_is(next, BC250_HOST_UpdateGpuVirtualAddress, ctx, vm, 2) &&
            event_is(wait, BC250_HOST_WaitForSynchronizationObjectFromGpu, ctx, vm, 3),
         "B signals 1, maps 1 and 2, then waits for 3");
   check(incoming >= 0 && incoming < edge && wait < outgoing &&
            !count_op(mark, BC250_HOST_WaitForSynchronizationObjectFromCpu),
         "the application wait precedes the boundary and the signal follows the VM wait, all on the GPU");
   check(names_only(mark, ctx) && qa->vm_fence.wait_value == 0 && qb->vm_fence.wait_value == 3 &&
            !names_sync(mark, qa->vm_fence.handle) && !count_op(mark, BC250_HOST_CREATE_QUEUE_CONTEXT),
         "no new context and no dependency on A");
   const struct vk_sync_signal start = {.sync = &before.base, .signal_value = 1};
   check(submit_ip(ws, a, AMD_IP_COMPUTE, 0, NULL, 0, NULL, 1, &start) == VK_SUCCESS,
         "A can queue the signal after B queued its wait");
   /* Isolate the VM wait from the application fence in the scripted host. */
   *after.value_map = 1;
   fail_calls(BC250_HOST_WaitForSynchronizationObjectFromCpu, 1);
   check(!ws->base.ctx_wait_idle(b, AMD_IP_COMPUTE, 0) && h.fail_seen == 1,
         "an idle query must account for the outstanding VM fence");
   h.fail_op = 0;
   check(ws->base.ctx_wait_idle(b, AMD_IP_COMPUTE, 0), "idle after the mapping retired");
   check(compute_map(ws, a, bo, NULL) == VK_SUCCESS && qa->vm_fence.wait_value == 3 &&
            compute_map(ws, b, bo, NULL) == VK_SUCCESS && qb->vm_fence.wait_value == 6, "independent VM timelines");
   check(unbind(ws, b, cb) == VK_SUCCESS && bind_ip(ws, b, AMD_IP_COMPUTE, cb) == VK_SUCCESS &&
            qb->context_h != ctx && qb->vm_fence.handle != vm && !qb->vm_fence.wait_value,
         "a fresh bind has a fresh timeline");
   check(unbind(ws, a, ca) == VK_SUCCESS && unbind(ws, b, cb) == VK_SUCCESS, "both queues unbind");
   ws->base.ctx_destroy(a);
   ws->base.ctx_destroy(b);
   for (unsigned i = 0; i < 3; i++)
      ws->base.buffer_destroy(&ws->base, bo[i]);
   contract();
}

static void
compute_sparse_failure(bool phoenix)
{
   void *const cookie = (void *)(uintptr_t)0xB0;
   const uint32_t ops[] = {BC250_HOST_UpdateGpuVirtualAddress, BC250_HOST_WaitForSynchronizationObjectFromGpu};
   for (unsigned i = 0; i < 2; i++) {
      struct radv_wddm2_winsys *ws = sparse_compute_ws(phoenix);
      struct radeon_winsys_ctx *c = new_ctx(ws);
      struct radeon_winsys_bo *bo[3];
      compute_buffers(ws, bo);
      check(bind_ip(ws, c, AMD_IP_COMPUTE, cookie) == VK_SUCCESS, "bind before partial failure");
      fail_calls(ops[i], 1);
      h.fail_nth = i ? 1 : 2;
      check(compute_map(ws, c, bo, NULL) == VK_ERROR_DEVICE_LOST && h.fail_seen == h.fail_nth &&
               !compute(c)->vm_fence.wait_value, "a partial map cannot publish completion");
      h.fail_op = 0;
      const unsigned mark = h.n_ev;
      struct vk_wddm2_monitored_fence after;
      app_fence(&after);
      const struct vk_sync_signal done = {.sync = &after.base, .signal_value = 1};
      check(submit_ip(ws, c, AMD_IP_COMPUTE, 0, NULL, 0, NULL, 1, &done) == VK_ERROR_DEVICE_LOST && h.n_ev == mark,
            "a failed queue cannot publish an application signal");
      check(!ws->base.ctx_wait_idle(c, AMD_IP_COMPUTE, 0) && compute_map(ws, c, bo, NULL) == VK_ERROR_DEVICE_LOST &&
               h.n_ev == mark, "no idle or further mapping after an uncertain result");
      check(unbind(ws, c, cookie) == VK_ERROR_DEVICE_LOST && bind_ip(ws, c, AMD_IP_COMPUTE, cookie) != VK_SUCCESS,
            "the context cannot be recycled");
      ws->base.ctx_destroy(c);
      check(h.n_ev == mark, "keep all potentially live objects");
      contract();
   }
}

static void
compute_sparse_boundary_failure(bool phoenix)
{
   void *const cb = (void *)(uintptr_t)0xB0;

   /* Subcase A: GPU wait accepted, then VM boundary signal refused. */
   {
      struct radv_wddm2_winsys *ws = sparse_compute_ws(phoenix);
      struct radeon_winsys_ctx *b = new_ctx(ws);
      struct radeon_winsys_bo *bo[3];
      compute_buffers(ws, bo);
      check(bind_ip(ws, b, AMD_IP_COMPUTE, cb) == VK_SUCCESS, "bind B for boundary signal failure");
      struct vk_wddm2_monitored_fence missing;
      app_fence(&missing);
      const struct vk_sync_wait wait = {.sync = &missing.base, .wait_value = 1};
      unsigned mark = h.n_ev;
      fail_calls(BC250_HOST_SignalSynchronizationObjectFromGpu2, 1);
      check(compute_map(ws, b, bo, &wait) == VK_ERROR_DEVICE_LOST && h.fail_seen == 1 &&
               find_op(mark, BC250_HOST_WaitForSynchronizationObjectFromGpu, missing.handle) >= 0,
            "boundary signal refusal after accepted wait returns device lost");
      no_failures();
      mark = h.n_ev;
      check(!ws->base.ctx_wait_idle(b, AMD_IP_COMPUTE, 0),
            "queue with accepted wait and refused boundary signal is not idle");
      check(unbind(ws, b, cb) == VK_ERROR_DEVICE_LOST && bind_ip(ws, b, AMD_IP_COMPUTE, cb) != VK_SUCCESS,
            "unbind keeps context after refused boundary signal");
      ws->base.ctx_destroy(b);
      check(h.n_ev == mark, "ctx_destroy issues no host calls after boundary signal refusal");
      contract();
   }

   /* Subcase B: vm_fence overflow and UINT64_MAX sentinel refused before queuing any GPU wait. */
   const uint64_t near_max[] = {UINT64_MAX - 3, UINT64_MAX - 2};
   for (unsigned i = 0; i < ARRAY_SIZE(near_max); i++) {
      struct radv_wddm2_winsys *ws = sparse_compute_ws(phoenix);
      struct radeon_winsys_ctx *b = new_ctx(ws);
      struct radeon_winsys_bo *bo[3];
      compute_buffers(ws, bo);
      check(bind_ip(ws, b, AMD_IP_COMPUTE, cb) == VK_SUCCESS, "bind B for vm_fence overflow check");
      compute(b)->vm_fence.wait_value = near_max[i];
      struct vk_wddm2_monitored_fence missing;
      app_fence(&missing);
      const struct vk_sync_wait wait = {.sync = &missing.base, .wait_value = 1};
      const unsigned mark = h.n_ev;
      check(compute_map(ws, b, bo, &wait) == VK_ERROR_DEVICE_LOST &&
               !count_op(mark, BC250_HOST_WaitForSynchronizationObjectFromGpu) &&
               !count_op(mark, BC250_HOST_SignalSynchronizationObjectFromGpu2) &&
               compute(b)->vm_fence.wait_value == near_max[i],
            "vm_fence overflow or UINT64_MAX sentinel refused before queuing GPU wait");
      compute(b)->vm_fence.wait_value = 0;
      check(unbind(ws, b, cb) == VK_SUCCESS, "queue cleanly unbinds after pre-wait overflow refusal");
      ws->base.ctx_destroy(b);
      for (unsigned j = 0; j < 3; j++)
         ws->base.buffer_destroy(&ws->base, bo[j]);
      contract();
   }

   /* Subcase C: teardown when CPU wait for accepted VM work fails at unbind. */
   {
      void *const cookie = (void *)(uintptr_t)0xA0;
      struct radv_wddm2_winsys *ws = sparse_compute_ws(phoenix);
      struct radeon_winsys_ctx *c = new_ctx(ws);
      struct radeon_winsys_bo *bo[3];
      compute_buffers(ws, bo);
      check(bind_ip(ws, c, AMD_IP_COMPUTE, cookie) == VK_SUCCESS, "bind C for unretired VM teardown");
      check(compute_map(ws, c, bo, NULL) == VK_SUCCESS && compute(c)->vm_fence.wait_value == 3,
            "accepted VM work before failed CPU wait");
      const uint32_t vm = compute(c)->vm_fence.handle;
      const unsigned mark = h.n_ev;
      fail_calls(BC250_HOST_WaitForSynchronizationObjectFromCpu, 1);
      check(unbind(ws, c, cookie) == VK_ERROR_DEVICE_LOST && h.fail_seen == 1,
            "unretired VM work returns device lost at unbind");
      check(compute(c)->vm_fence.handle == vm && !count_op(mark, BC250_HOST_DestroySynchronizationObject),
            "unretired mapping retains its VM fence");
      no_failures();
      const unsigned end = h.n_ev;
      check(bind_ip(ws, c, AMD_IP_COMPUTE, cookie) != VK_SUCCESS, "rebind refused after unretired VM work");
      ws->base.ctx_destroy(c);
      check(h.n_ev == end, "no host calls on destruction after failed VM retirement");
      contract();
   }

   /* Subcase D: GFX bc250_submit_failed rejects later empty submit. */
   {
      void *const cg = (void *)(uintptr_t)0xC0;
      struct radv_wddm2_winsys *ws = sparse_compute_ws(phoenix);
      struct radeon_winsys_ctx *g = new_ctx(ws);
      struct radeon_winsys_bo *bo[3];
      compute_buffers(ws, bo);
      check(bind_ip(ws, g, AMD_IP_GFX, cg) == VK_SUCCESS, "bind GFX for boundary failure");
      struct vk_wddm2_monitored_fence missing, after;
      app_fence(&missing);
      app_fence(&after);
      const struct vk_sync_wait wait = {.sync = &missing.base, .wait_value = 1};
      const struct vk_sync_signal done = {.sync = &after.base, .signal_value = 1};
      fail_calls(BC250_HOST_SignalSynchronizationObjectFromGpu2, 1);
      check(sparse_map_ip(ws, g, AMD_IP_GFX, bo, &wait) == VK_ERROR_DEVICE_LOST && h.fail_seen == 1,
            "GFX boundary signal refusal returns device lost");
      no_failures();
      const unsigned mark = h.n_ev;
      check(submit_ip(ws, g, AMD_IP_GFX, 0, NULL, 0, NULL, 1, &done) == VK_ERROR_DEVICE_LOST && h.n_ev == mark,
            "GFX bc250_submit_failed rejects later empty submit with no host calls");
      check(!ws->base.ctx_wait_idle(g, AMD_IP_GFX, 0) && unbind(ws, g, cg) == VK_ERROR_DEVICE_LOST,
            "failed GFX queue reports not idle and refuses clean unbind");
      ws->base.ctx_destroy(g);
      check(h.n_ev == mark, "failed GFX queue keeps all objects on destroy");
      contract();
   }
}

static void
compute_sparse_wait_only(bool phoenix)
{
   void *const ca = (void *)(uintptr_t)0xA0, *const cb = (void *)(uintptr_t)0xB0;

   /* Subcase A: pure wait empty submit tracks accepted GPU wait via vm_fence. */
   {
      struct radv_wddm2_winsys *ws = sparse_compute_ws(phoenix);
      struct radeon_winsys_ctx *a = new_ctx(ws), *b = new_ctx(ws);
      struct radeon_winsys_bo *bo[3];
      compute_buffers(ws, bo);
      check(bind_ip(ws, a, AMD_IP_COMPUTE, ca) == VK_SUCCESS && bind_ip(ws, b, AMD_IP_COMPUTE, cb) == VK_SUCCESS,
            "bind A and B for wait-only pending test");
      struct vk_wddm2_monitored_fence missing;
      app_fence(&missing);
      const struct vk_sync_wait wait = {.sync = &missing.base, .wait_value = 1};
      const uint32_t vm_a = compute(a)->vm_fence.handle;
      unsigned mark = h.n_ev;
      check(submit_ip(ws, a, AMD_IP_COMPUTE, 0, NULL, 1, &wait, 0, NULL) == VK_SUCCESS,
            "A accepts pure wait empty submit");
      const int w = find_op(mark, BC250_HOST_WaitForSynchronizationObjectFromGpu, missing.handle);
      const int s = find_op(mark, BC250_HOST_SignalSynchronizationObjectFromGpu2, vm_a);
      check(w >= 0 && s > w &&
               event_is(s, BC250_HOST_SignalSynchronizationObjectFromGpu2, compute(a)->context_h, vm_a, 1) &&
               compute(a)->vm_fence.wait_value == 1,
            "pure wait empty submit signals queue vm_fence 1 after the wait");
      struct vk_wddm2_monitored_fence ready;
      app_fence(&ready);
      *ready.value_map = 1;
      const struct vk_sync_wait done = {.sync = &ready.base, .wait_value = 1};
      mark = h.n_ev;
      check(ws->bc250_drop_waits && submit_ip(ws, a, AMD_IP_COMPUTE, 0, NULL, 1, &done, 0, NULL) == VK_SUCCESS &&
               !count_op(mark, BC250_HOST_WaitForSynchronizationObjectFromGpu) &&
               !count_op(mark, BC250_HOST_SignalSynchronizationObjectFromGpu2) &&
               compute(a)->vm_fence.wait_value == 1,
            "filtered wait after real wait adds no boundary and preserves vm_fence 1");
      fail_calls(BC250_HOST_UpdateGpuVirtualAddress, 1);
      check(compute_map(ws, b, bo, NULL) == VK_ERROR_DEVICE_LOST, "B mapping refused");
      no_failures();
      /* Simulate missing signal withheld on A's waited fence. */
      fail_calls(BC250_HOST_WaitForSynchronizationObjectFromCpu, 2);
      check(!ws->base.ctx_wait_idle(a, AMD_IP_COMPUTE, 0) && h.fail_seen == 1,
            "A with unretired pure wait is not idle");
      check(unbind(ws, a, ca) == VK_ERROR_DEVICE_LOST && h.fail_seen == 2,
            "A with unretired pure wait refuses unbind");
      no_failures();
      check(!ws->base.ctx_wait_idle(b, AMD_IP_COMPUTE, 0) && unbind(ws, b, cb) == VK_ERROR_DEVICE_LOST,
            "B fails closed after UpdateGpuVirtualAddress failure");
      check(compute(a)->vm_fence.handle == vm_a && bind_ip(ws, a, AMD_IP_COMPUTE, ca) != VK_SUCCESS,
            "A retains its VM fence and rejects rebind");
      mark = h.n_ev;
      ws->base.ctx_destroy(a);
      ws->base.ctx_destroy(b);
      check(h.n_ev == mark, "ctx_destroy issues no host calls for unretired A and failed B");
      contract();
   }

   /* Subcase B: wait-only empty submit retires cleanly once waited fence completes. */
   {
      struct radv_wddm2_winsys *ws = sparse_compute_ws(phoenix);
      struct radeon_winsys_ctx *a = new_ctx(ws);
      check(bind_ip(ws, a, AMD_IP_COMPUTE, ca) == VK_SUCCESS, "bind A for wait-only clean retire");
      struct vk_wddm2_monitored_fence ready;
      app_fence(&ready);
      const struct vk_sync_wait wait = {.sync = &ready.base, .wait_value = 1};
      check(submit_ip(ws, a, AMD_IP_COMPUTE, 0, NULL, 1, &wait, 0, NULL) == VK_SUCCESS &&
               compute(a)->vm_fence.wait_value == 1,
            "wait-only submit records vm_fence 1");
      const unsigned mark = h.n_ev;
      check(ws->base.ctx_wait_idle(a, AMD_IP_COMPUTE, 0) &&
               find_op(mark, BC250_HOST_WaitForSynchronizationObjectFromCpu, compute(a)->vm_fence.handle) >= 0,
            "ctx_wait_idle waits on vm_fence and retires wait-only submit");
      check(unbind(ws, a, ca) == VK_SUCCESS, "clean unbind after wait-only retirement");
      ws->base.ctx_destroy(a);
      contract();
   }

   /* Subcase C: filtered (already-signaled) wait must NOT signal vm_fence. */
   {
      struct radv_wddm2_winsys *ws = sparse_compute_ws(phoenix);
      struct radeon_winsys_ctx *a = new_ctx(ws);
      check(ws->bc250_drop_waits && bind_ip(ws, a, AMD_IP_COMPUTE, ca) == VK_SUCCESS,
            "bind A with bc250_drop_waits enabled");
      struct vk_wddm2_monitored_fence already;
      app_fence(&already);
      *already.value_map = 1;
      const struct vk_sync_wait done_wait = {.sync = &already.base, .wait_value = 1};
      unsigned mark = h.n_ev;
      check(submit_ip(ws, a, AMD_IP_COMPUTE, 0, NULL, 1, &done_wait, 0, NULL) == VK_SUCCESS &&
               !count_op(mark, BC250_HOST_WaitForSynchronizationObjectFromGpu) &&
               !count_op(mark, BC250_HOST_SignalSynchronizationObjectFromGpu2) &&
               !compute(a)->vm_fence.wait_value,
            "filtered wait queues neither GPU wait nor vm_fence boundary signal");
      mark = h.n_ev;
      check(ws->base.ctx_wait_idle(a, AMD_IP_COMPUTE, 0) &&
               !count_op(mark, BC250_HOST_WaitForSynchronizationObjectFromCpu),
            "filtered wait leaves queue immediately idle with no CPU wait");
      check(unbind(ws, a, ca) == VK_SUCCESS, "clean unbind after filtered wait");
      ws->base.ctx_destroy(a);
      contract();
   }

   /* Subcase D: wait-only empty submit boundary signal refusal and vm_fence overflow. */
   {
      struct radv_wddm2_winsys *ws = sparse_compute_ws(phoenix);
      struct radeon_winsys_ctx *a = new_ctx(ws);
      check(bind_ip(ws, a, AMD_IP_COMPUTE, ca) == VK_SUCCESS, "bind A for wait-only signal failure");
      struct vk_wddm2_monitored_fence missing;
      app_fence(&missing);
      const struct vk_sync_wait wait = {.sync = &missing.base, .wait_value = 1};
      fail_calls(BC250_HOST_SignalSynchronizationObjectFromGpu2, 1);
      check(submit_ip(ws, a, AMD_IP_COMPUTE, 0, NULL, 1, &wait, 0, NULL) == VK_ERROR_DEVICE_LOST &&
               h.fail_seen == 1 && compute(a)->bc250_submit_failed,
            "refused wait-only boundary signal loses device and marks queue failed");
      no_failures();
      const unsigned mark = h.n_ev;
      check(!ws->base.ctx_wait_idle(a, AMD_IP_COMPUTE, 0) && unbind(ws, a, ca) == VK_ERROR_DEVICE_LOST,
            "queue after refused wait-only boundary signal is not idle and refuses unbind");
      ws->base.ctx_destroy(a);
      check(h.n_ev == mark, "ctx_destroy makes no host calls after wait-only signal failure");
      contract();
   }
   {
      struct radv_wddm2_winsys *ws = sparse_compute_ws(phoenix);
      struct radeon_winsys_ctx *a = new_ctx(ws);
      check(bind_ip(ws, a, AMD_IP_COMPUTE, ca) == VK_SUCCESS, "bind A for wait-only overflow");
      compute(a)->vm_fence.wait_value = UINT64_MAX - 1;
      struct vk_wddm2_monitored_fence missing;
      app_fence(&missing);
      const struct vk_sync_wait wait = {.sync = &missing.base, .wait_value = 1};
      const unsigned mark = h.n_ev;
      check(submit_ip(ws, a, AMD_IP_COMPUTE, 0, NULL, 1, &wait, 0, NULL) == VK_ERROR_DEVICE_LOST &&
               !count_op(mark, BC250_HOST_WaitForSynchronizationObjectFromGpu) &&
               !count_op(mark, BC250_HOST_SignalSynchronizationObjectFromGpu2),
            "exhausted vm_fence refuses wait-only empty submit before queuing GPU wait");
      compute(a)->vm_fence.wait_value = 0;
      check(unbind(ws, a, ca) == VK_SUCCESS, "clean unbind after wait-only pre-wait overflow refusal");
      ws->base.ctx_destroy(a);
      contract();
   }

   /* Subcase E: empty virtual_bind_end (count == 0) with wait_count == 1 signals vm_fence once. */
   {
      struct radv_wddm2_winsys *ws = sparse_compute_ws(phoenix);
      struct radeon_winsys_ctx *a = new_ctx(ws);
      check(bind_ip(ws, a, AMD_IP_COMPUTE, ca) == VK_SUCCESS, "bind A for empty virtual_bind_end wait");
      struct vk_wddm2_monitored_fence missing;
      app_fence(&missing);
      const struct vk_sync_wait wait = {.sync = &missing.base, .wait_value = 1};
      const uint32_t vm_a = compute(a)->vm_fence.handle;
      const unsigned mark = h.n_ev;
      check(ws->base.buffer_virtual_bind_begin(&ws->base, a, AMD_IP_COMPUTE) == VK_SUCCESS &&
               ws->base.buffer_virtual_bind_end(&ws->base, a, AMD_IP_COMPUTE, 0, 1, &wait, true) == VK_SUCCESS,
            "empty virtual_bind_end with wait succeeds");
      const int w = find_op(mark, BC250_HOST_WaitForSynchronizationObjectFromGpu, missing.handle);
      const int s = find_op(mark, BC250_HOST_SignalSynchronizationObjectFromGpu2, vm_a);
      check(w >= 0 && s > w && count_op(mark, BC250_HOST_SignalSynchronizationObjectFromGpu2) == 1 &&
               event_is(s, BC250_HOST_SignalSynchronizationObjectFromGpu2, compute(a)->context_h, vm_a, 1) &&
               compute(a)->vm_fence.wait_value == 1,
            "empty virtual_bind_end queues wait then one vm_fence boundary signal");
      check(unbind(ws, a, ca) == VK_SUCCESS, "clean unbind after empty virtual_bind_end wait");
      ws->base.ctx_destroy(a);
      contract();
   }

   /* Subcase F: wait + app signal empty submit still tracks retirement on queue-owned vm_fence. */
   {
      struct radv_wddm2_winsys *ws = sparse_compute_ws(phoenix);
      struct radeon_winsys_ctx *a = new_ctx(ws);
      check(bind_ip(ws, a, AMD_IP_COMPUTE, ca) == VK_SUCCESS, "bind A for wait+signal empty submit");
      struct vk_wddm2_monitored_fence missing, after;
      app_fence(&missing);
      app_fence(&after);
      const struct vk_sync_wait wait = {.sync = &missing.base, .wait_value = 1};
      const struct vk_sync_signal done = {.sync = &after.base, .signal_value = 1};
      const uint32_t vm_a = compute(a)->vm_fence.handle;
      const unsigned mark = h.n_ev;
      check(submit_ip(ws, a, AMD_IP_COMPUTE, 0, NULL, 1, &wait, 1, &done) == VK_SUCCESS &&
               compute(a)->vm_fence.wait_value == 1,
            "wait+signal empty submit signals vm_fence 1");
      const int waited = find_op(mark, BC250_HOST_WaitForSynchronizationObjectFromGpu, missing.handle);
      const int signaled = find_op(mark, BC250_HOST_SignalSynchronizationObjectFromGpu2, vm_a);
      const int app = find_op(mark, BC250_HOST_SignalSynchronizationObjectFromGpu2, after.handle);
      check(waited >= 0 && signaled > waited && app > signaled &&
               event_is(signaled, BC250_HOST_SignalSynchronizationObjectFromGpu2, compute(a)->context_h, vm_a, 1),
            "vm_fence boundary follows the wait on wait+signal empty submit");
      /* Even if the application fence reads complete externally, queue-owned vm_fence still gates idle/unbind. */
      *after.value_map = 1;
      fail_calls(BC250_HOST_WaitForSynchronizationObjectFromCpu, 2);
      check(!ws->base.ctx_wait_idle(a, AMD_IP_COMPUTE, 0) && h.fail_seen == 1,
            "ctx_wait_idle waits on queue vm_fence even if app fence reads complete");
      check(unbind(ws, a, ca) == VK_ERROR_DEVICE_LOST && h.fail_seen == 2,
            "unbind waits on queue vm_fence even if app fence reads complete");
      no_failures();
      ws->base.ctx_destroy(a);
      contract();
   }
}

static void
test_compute_sparse_first(void)
{
   compute_sparse_first(false);
   compute_sparse_first(true);
}

static void
test_compute_sparse_bound(void)
{
   compute_sparse_bound(false);
   compute_sparse_bound(true);
}

static void
test_compute_sparse_failure(void)
{
   compute_sparse_failure(false);
   compute_sparse_failure(true);
}

static void
test_compute_sparse_boundary_failure(void)
{
   compute_sparse_boundary_failure(false);
   compute_sparse_boundary_failure(true);
}

static void
test_compute_sparse_wait_only(void)
{
   compute_sparse_wait_only(false);
   compute_sparse_wait_only(true);
}

/* A bound GENERAL queue has no compute context: a COMPUTE submission there is lost with no host call.
 * A bound COMPUTE queue (the D3D12 compute and copy queues) gets its context from the embedder's
 * queue: BC2C COMPUTE on node 2 through the queue's cookie. Its COMPUTE work goes there, copied into
 * the IB1, and GFX work on it is lost with no host call. Without the COMPUTE IP the bind is refused
 * with no host call. */
static void
test_compute_bound(void)
{
   void *const cookie = (void *)(uintptr_t)0xE0;
   struct radv_wddm2_winsys *ws = make_compute_ws();
   struct radeon_winsys_ctx *c = new_ctx(ws);
   check(bind(ws, c, cookie) == VK_SUCCESS && h.qctx_node == 0 && h.qctx_blob_ip == BC250_IP_GFX,
         "the GENERAL queue binds a GFX context on node 0 (%u, %u)", h.qctx_node, h.qctx_blob_ip);
   unsigned mark = h.n_ev;
   check(submit_compute_one(ws, c) == VK_ERROR_DEVICE_LOST && h.n_ev == mark,
         "a COMPUTE submission on a bound GENERAL queue is lost, with no host call");
   check(unbind(ws, c, cookie) == VK_SUCCESS, "the queue unbinds");
   ws->base.ctx_destroy(c);

   void *const ccookie = (void *)(uintptr_t)0xE8;
   struct radeon_winsys_ctx *cc = new_ctx(ws);
   mark = h.n_ev;
   check(bind_ip(ws, cc, AMD_IP_COMPUTE, ccookie) == VK_SUCCESS, "the COMPUTE queue binds");
   const int create = find_op(mark, BC250_HOST_CREATE_QUEUE_CONTEXT, 0);
   check(create >= 0 && h.ev[create].cookie == ccookie && h.qctx_node == BC250_COMPUTE_NODE &&
            h.qctx_blob_ip == BC250_IP_COMPUTE && h.qctx_blob_node == BC250_COMPUTE_NODE,
         "through its cookie, a context of NodeOrdinal %u, BC2C ip_type %u node %u", h.qctx_node, h.qctx_blob_ip,
         h.qctx_blob_node);
   const uint32_t compute_h = compute(cc)->context_h;
   check(compute_h && !gfx(cc)->context_h, "the bind fills the COMPUTE queue only");
   check(!count_op(mark, BC250_HOST_CreateContextVirtual), "no device-level context");

   struct radeon_winsys_bo *bo[2];
   uint32_t *map[2];
   if (!pattern_bos(ws, 2, bo, map)) {
      check(false, "two mapped command BOs");
      return;
   }
   struct fake_cs fa, fb;
   struct ac_cmdbuf *cs[2];
   cs[0] = fake_cs(&fa, bo[0], bo[0]->va, 16);
   cs[1] = fake_cs(&fb, bo[1], bo[1]->va + 256, 24);
   check(submit_ip(ws, cc, AMD_IP_COMPUTE, 2, cs, 0, NULL, 0, NULL) == VK_SUCCESS && h.submit_context == compute_h &&
            h.submit_blob.ip_type == BC250_IP_COMPUTE && h.submit_blob.ib[0].ip_type == BC250_IP_COMPUTE,
         "COMPUTE work goes to the bound node 2 context with a BC2S blob of COMPUTE (0x%x)", h.submit_context);
   const uint32_t *ib1 = last_ib1(compute(cc));
   check(one_ib1(compute(cc), 40) && !memcmp(ib1, map[0], 16 * 4) && !memcmp(ib1 + 16, map[1] + 64, 24 * 4),
         "both streams copied into one IB1 of 40 dwords");
   mark = h.n_ev;
   check(submit_one(ws, cc) == VK_ERROR_DEVICE_LOST && h.n_ev == mark,
         "GFX work on a bound COMPUTE queue is lost, with no host call");
   check(ws->base.ctx_wait_idle(cc, AMD_IP_COMPUTE, 0), "the COMPUTE queue goes idle");
   check(unbind(ws, cc, ccookie) == VK_SUCCESS && !compute(cc)->context_h, "the COMPUTE queue unbinds");
   const int destroy = find_op(mark, BC250_HOST_DESTROY_QUEUE_CONTEXT, 0);
   check(destroy >= 0 && h.ev[destroy].cookie == ccookie && h.ev[destroy].context == compute_h,
         "the unbind destroys the node 2 context through the same cookie");
   check(!live(h.contexts, h.n_contexts, false), "no context is left");
   ws->base.ctx_destroy(cc);
   for (unsigned i = 0; i < 2; i++)
      ws->base.buffer_destroy(&ws->base, bo[i]);

   struct radeon_winsys_ctx *cn = new_ctx(ws);
   ws->gpu_info.ip[AMD_IP_COMPUTE].num_queues = 0;
   mark = h.n_ev;
   check(bind_ip(ws, cn, AMD_IP_COMPUTE, ccookie) == VK_ERROR_INITIALIZATION_FAILED && h.n_ev == mark,
         "without the COMPUTE IP (RADV_BC250_ACE_QUEUES=0) a COMPUTE bind is refused, with no host call");
   check(bind_ip(ws, cn, AMD_IP_SDMA, ccookie) == VK_ERROR_INITIALIZATION_FAILED && h.n_ev == mark,
         "a bind of another IP is refused, with no host call");
   check(bind(ws, cn, ccookie) == VK_SUCCESS && unbind(ws, cn, ccookie) == VK_SUCCESS,
         "the same context still binds as a GENERAL queue");
   ws->base.ctx_destroy(cn);
   contract();
}

/* BD-254: radv_update_preamble_cs destroys a replaced queue preamble with no queue wait when the winsys
 * sets destroy_defers_to_queued_work. This test is that claim, on what a replacement destroys: a real
 * preamble stream and an ordinary scratch BO that the stream names, while the submission that runs them
 * waits on the GPU for a value that nothing has signalled yet. That submission cannot finish before the
 * application submits again, so a CPU wait for it in the destroy path would never end. The claim must
 * hold with the deferred hold on and off: the hold is for the ranges this driver owns, and these BOs own
 * none. */
static void
test_preamble_destroy_defers(void)
{
   static const struct bc250_host_policy_values hold_off = {
      .present = 1,
      .specified = BC250_HOST_POLICY_HAS_DEFERRED_DESTROY,
      .deferred_destroy = 0,
   };
   void *const cookie = (void *)(uintptr_t)0xA0;
   clear_deferred_env();
   clear_ib_env();

   for (unsigned pass = 0; pass < 2; pass++) {
      const char *hold = pass ? "off" : "on";
      ws_policy = pass ? &hold_off : NULL;
      /* cs_create reads the IB rules through query_info. */
      struct radv_wddm2_winsys *ws = make_ib_ws();
      ws_policy = NULL;
      check(ws->deferred.enabled == !pass, "the deferred hold is %s", hold);
      check(ws->base.destroy_defers_to_queued_work, "hold %s: the winsys says a destroy waits for queued work",
            hold);
      struct radeon_winsys_ctx *a = new_ctx(ws);
      check(bind(ws, a, cookie) == VK_SUCCESS, "the queue binds");
      struct radv_wddm2_queue *q = gfx(a);

      /* Test the direct OS-deferral DestroyAllocation2 path without BO reuse caching intercepting cs_destroy. */
      p_atomic_set(&ws->bo_cache.disabled, 1);

      struct ac_cmdbuf *preamble = ws->base.cs_create(&ws->base, AMD_IP_GFX, false);
      if (!preamble) {
         check(false, "a real GFX stream");
         return;
      }
      struct radeon_winsys_bo *scratch = plain_bo(ws);
      const uint32_t scratch_h = scratch->handle;
      preamble->reserved_dw = 16;
      for (unsigned i = 0; i < 3; i++)
         preamble->buf[preamble->cdw++] = NOP_1DW;
      radv_cs_add_buffer(&ws->base, preamble, scratch);
      ws->base.cs_finalize(preamble);
      const struct radv_winsys_cs *pcs = radv_winsys_cs(preamble);
      uint32_t ib_h[4];
      unsigned ibs = 0;
      if (pcs->ib_buffer)
         ib_h[ibs++] = pcs->ib_buffer->handle;
      for (unsigned i = 0; i < pcs->num_ib_buffers && ibs < ARRAY_SIZE(ib_h); i++) {
         if (pcs->ib_buffers[i].bo && pcs->ib_buffers[i].bo != pcs->ib_buffer)
            ib_h[ibs++] = pcs->ib_buffers[i].bo->handle;
      }
      check(ibs >= 1, "hold %s: the stream has %u IB buffer(s)", hold, ibs);

      /* The submission waits on the GPU for 2 of a fence that nothing has signalled, as a D3D12 queue Wait
       * for a value that a later ExecuteCommandLists signals. */
      struct vk_wddm2_monitored_fence timeline;
      app_fence(&timeline);
      const struct vk_sync_wait wait2 = {.sync = &timeline.base, .wait_value = 2};
      const struct vk_sync_signal signal3 = {.sync = &timeline.base, .signal_value = 3};
      unsigned mark = h.n_ev;
      check(submit(ws, a, 1, &preamble, 1, &wait2, 1, &signal3) == VK_SUCCESS,
            "hold %s: the preamble's submission waits for 2 and signals 3", hold);
      check(event_is(find_op(mark, BC250_HOST_WaitForSynchronizationObjectFromGpu, 0),
                     BC250_HOST_WaitForSynchronizationObjectFromGpu, q->context_h, timeline.handle, 2),
            "hold %s: the wait is on the GPU, not in the submit", hold);
      check(q->bc250_progress.wait_value && *q->bc250_progress.value_map < q->bc250_progress.wait_value,
            "hold %s: its progress value %llu is in flight (completed %llu)", hold,
            (unsigned long long)q->bc250_progress.wait_value, (unsigned long long)*q->bc250_progress.value_map);

      /* The replacement: the old scratch, then the old stream with its IB buffers. */
      mark = h.n_ev;
      ws->base.buffer_destroy(&ws->base, scratch);
      ws->base.cs_destroy(preamble);
      check(!count_op(mark, BC250_HOST_WaitForSynchronizationObjectFromCpu),
            "hold %s: the destroy makes no CPU wait for the queue", hold);
      check(!count_op(mark, BC250_HOST_Evict) && !count_op(mark, BC250_HOST_FreeGpuVirtualAddress),
            "hold %s: and no Evict and no VA free under the queued work", hold);
      bool released = !alloc_live(scratch_h) && event_is(find_destroy(mark, scratch_h),
                                                         BC250_HOST_DestroyAllocation2, 0, 0, scratch_h);
      for (unsigned i = 0; i < ibs; i++)
         released &= !alloc_live(ib_h[i]) &&
                     event_is(find_destroy(mark, ib_h[i]), BC250_HOST_DestroyAllocation2, 0, 0, ib_h[i]);
      check(released && !ws->deferred.count,
            "hold %s: the scratch and the stream's IB buffers go to DestroyAllocation2 at once, nothing held", hold);
      check(*q->bc250_progress.value_map < q->bc250_progress.wait_value,
            "hold %s: while the submission that names them is still in flight", hold);

      /* The application's later signal, and the queue goes idle. */
      retire(timeline.handle, 2);
      retire(q->bc250_progress.handle, q->bc250_progress.wait_value);
      check(unbind(ws, a, cookie) == VK_SUCCESS, "hold %s: the queue unbinds", hold);
      ws->base.ctx_destroy(a);
      check(!live(h.allocs, h.n_allocs, false), "hold %s: no allocation left (%u live)", hold,
            live(h.allocs, h.n_allocs, false));
      contract();
   }
}

/* BD-577: strict PM4 packet walker for compute-queue DGC verification. Walks every Type-2 and Type-3 packet
 * in dw[0..cdw-1], verifying exact packet boundaries (no packet spans past cdw). Extracts any PKT3_WRITE_DATA
 * targeting trailer_va (verifying DW1 control word and 4-dw payload), rejects any mid-IB CHAIN=1 packet, and
 * checks whether the final packet is PKT3_INDIRECT_BUFFER with CHAIN|VALID. */
struct dgc_ib_check {
   bool well_formed;
   bool found_write_data;
   uint32_t trailer_pkt[4];
   bool ends_with_chain;
   bool has_mid_chain;
   uint64_t chain_va;
   uint32_t chain_cdw;
   bool has_release_mem;
};

static struct dgc_ib_check
inspect_pm4_ib(const uint32_t *dw, unsigned cdw, uint64_t trailer_va)
{
   struct dgc_ib_check out;
   memset(&out, 0, sizeof(out));
   if (!dw || !cdw)
      return out;
   unsigned i = 0;
   while (i < cdw) {
      const uint32_t hdr = dw[i];
      unsigned len;
      if (hdr == PKT3_NOP_PAD || (hdr >> 30) == 2) {
         len = 1;
      } else if ((hdr >> 30) == 3) {
         len = ((hdr >> 16) & 0x3FFFu) + 2u;
      } else {
         return out;
      }
      if (i + len > cdw)
         return out;
      if ((hdr >> 30) == 3 && hdr != PKT3_NOP_PAD) {
         const uint32_t op = (hdr >> 8) & 0xFFu;
         if (op == PKT3_WRITE_DATA && len == 8) {
            const uint32_t want_dw1 =
               S_371_DST_SEL(V_371_MEMORY) | S_371_WR_CONFIRM(1) | S_371_ENGINE_SEL(V_371_MICRO_ENGINE);
            const uint64_t dst_va = (uint64_t)dw[i + 2] | ((uint64_t)dw[i + 3] << 32);
            if (dst_va == trailer_va) {
               if (dw[i + 1] != want_dw1)
                  return out;
               out.found_write_data = true;
               memcpy(out.trailer_pkt, dw + i + 4, sizeof(out.trailer_pkt));
            }
         } else if (op == PKT3_INDIRECT_BUFFER && len == 4) {
            const uint32_t ctrl = dw[i + 3];
            if (ctrl & S_3F3_CHAIN(1)) {
               if (i + len != cdw) {
                  out.has_mid_chain = true;
                  return out;
               }
               if ((ctrl & (S_3F3_CHAIN(1) | S_3F3_VALID(1))) == (S_3F3_CHAIN(1) | S_3F3_VALID(1))) {
                  out.ends_with_chain = true;
                  out.chain_va = (uint64_t)dw[i + 1] | ((uint64_t)dw[i + 2] << 32);
                  out.chain_cdw = G_3F3_IB_SIZE(ctrl);
               }
            }
         } else if (op == PKT3_RELEASE_MEM) {
            out.has_release_mem = true;
         }
      }
      i += len;
   }
   out.well_formed = (i == cdw);
   return out;
}

static struct radv_wddm2_winsys *
make_compute_dgc_ws(bool chain_ib)
{
   struct radv_wddm2_winsys *ws = make_compute_ws();
   ws->chain_ib = chain_ib;
   ws->gpu_info.gfx_level = GFX10;
   ws->gpu_info.family = CHIP_GFX1013;
   ws->gpu_info.can_chain_ib2 = true;
   return ws;
}

static void
emit_nop_pads(struct ac_cmdbuf *cs, unsigned count)
{
   cs->reserved_dw = MAX2(cs->reserved_dw, cs->cdw + count + 64u);
   for (unsigned i = 0; i < count; i++)
      cs->buf[cs->cdw++] = PKT3_NOP_PAD;
}

/* BD-577: per-IP IB chaining policy (radv_wddm2_ip_chain_ib) across BC-250, non-BC-250 WDDM2,
 * and RADV_DEBUG=noibchaining (ws->chain_ib == false). */
static void
test_ip_chain_ib_policy(void)
{
   struct radv_wddm2_winsys *ws = make_compute_dgc_ws(true);
   ws->bc250_multi_ib_submit = false;
   check(!radv_wddm2_ip_chain_ib(ws, AMD_IP_GFX) && radv_wddm2_ip_chain_ib(ws, AMD_IP_COMPUTE) &&
            !radv_wddm2_ip_chain_ib(ws, AMD_IP_SDMA),
         "BC-250 without multi-IB and chain_ib=true: GFX false (IB2 gather), COMPUTE true (MEC IB1 chain), SDMA false");

   struct ac_cmdbuf *gfx_cs = ws->base.cs_create(&ws->base, AMD_IP_GFX, false);
   struct ac_cmdbuf *comp_cs = ws->base.cs_create(&ws->base, AMD_IP_COMPUTE, false);
   check(gfx_cs && comp_cs && !radv_winsys_cs(gfx_cs)->chain_ib && radv_winsys_cs(comp_cs)->chain_ib,
         "cs_create applies per-IP chaining on BC-250 legacy KMD (GFX=%d COMPUTE=%d)",
         gfx_cs ? (int)radv_winsys_cs(gfx_cs)->chain_ib : -1,
         comp_cs ? (int)radv_winsys_cs(comp_cs)->chain_ib : -1);
   if (gfx_cs)
      ws->base.cs_destroy(gfx_cs);
   if (comp_cs)
      ws->base.cs_destroy(comp_cs);

   ws->bc250_multi_ib_submit = true;
   ws->bc250_gather_copy = false;
   ws->bc250_ib_dwords_cap = 0;
   check(radv_wddm2_ip_chain_ib(ws, AMD_IP_GFX) && radv_wddm2_ip_chain_ib(ws, AMD_IP_COMPUTE) &&
            !radv_wddm2_ip_chain_ib(ws, AMD_IP_SDMA),
         "BC-250 with multi-IB enabled: GFX chains natively too, COMPUTE true, SDMA false");
   gfx_cs = ws->base.cs_create(&ws->base, AMD_IP_GFX, false);
   check(gfx_cs && radv_winsys_cs(gfx_cs)->chain_ib,
         "cs_create enables GFX CHAIN=1 when bc250_multi_ib_submit=true");
   if (gfx_cs)
      ws->base.cs_destroy(gfx_cs);
   ws->bc250_gather_copy = true;
   check(!radv_wddm2_ip_chain_ib(ws, AMD_IP_GFX),
         "BC-250 with bc250_gather_copy=true forces GFX chain_ib off");
   ws->bc250_gather_copy = false;
   ws->bc250_ib_dwords_cap = 16;
   check(!radv_wddm2_ip_chain_ib(ws, AMD_IP_GFX),
         "BC-250 with bc250_ib_dwords_cap!=0 forces GFX chain_ib off");
   ws->bc250_ib_dwords_cap = 0;
   ws->bc250_multi_ib_submit = false;

   ws->chain_ib = false;
   check(!radv_wddm2_ip_chain_ib(ws, AMD_IP_GFX) && !radv_wddm2_ip_chain_ib(ws, AMD_IP_COMPUTE),
         "BC-250 with RADV_DEBUG=noibchaining (chain_ib=false): both GFX and COMPUTE false");
   comp_cs = ws->base.cs_create(&ws->base, AMD_IP_COMPUTE, false);
   check(comp_cs && !radv_winsys_cs(comp_cs)->chain_ib, "cs_create respects chain_ib=false on COMPUTE");
   if (comp_cs)
      ws->base.cs_destroy(comp_cs);

   ws->bc250 = false;
   ws->chain_ib = true;
   check(radv_wddm2_ip_chain_ib(ws, AMD_IP_GFX) && radv_wddm2_ip_chain_ib(ws, AMD_IP_COMPUTE) &&
            !radv_wddm2_ip_chain_ib(ws, AMD_IP_SDMA),
         "non-BC-250 WDDM2 with chain_ib=true: both GFX and COMPUTE true, SDMA false");
   ws->chain_ib = false;
   check(!radv_wddm2_ip_chain_ib(ws, AMD_IP_GFX) && !radv_wddm2_ip_chain_ib(ws, AMD_IP_COMPUTE),
         "non-BC-250 WDDM2 with chain_ib=false: both false");

   ws->bc250 = true;
   radv_wddm2_deferred_finish(ws);
   check(!live(h.allocs, h.n_allocs, false), "no BO leaked (%u live)", live(h.allocs, h.n_allocs, false));
   contract();
}

/* BD-577 Layer 1: cs_chain_dgc_ib on AMD_IP_COMPUTE across all 8 cdw % 8 alignments under both
 * chain_ib=true and chain_ib=false, with both empty (cdw == 0) and non-empty post-DGC continuation
 * chunks. Verifies well-formed PM4 packets, intact WRITE_DATA, non-zero trailer IB_SIZE, exact
 * trailing CHAIN=1 packet, and chains_out / chained_from_prev metadata. */
static void
test_compute_dgc_chain_alignments(void)
{
   const uint64_t dgc_va = 0x500000000ull;
   const uint32_t dgc_cdw = 64u;
   const uint64_t trailer_va = 0x500001000ull;
   const unsigned post_cases[2] = {0u, 3u};

   for (unsigned mode = 0; mode < 2; mode++) {
      const bool chain_ib = mode != 0;
      struct radv_wddm2_winsys *ws = make_compute_dgc_ws(chain_ib);
      bool all_ok = true;
      for (unsigned align_dw = 0; align_dw < 8; align_dw++) {
         for (unsigned pc = 0; pc < 2; pc++) {
            const unsigned post_dw = post_cases[pc];
            struct ac_cmdbuf *cs = ws->base.cs_create(&ws->base, AMD_IP_COMPUTE, false);
            if (!cs) {
               all_ok = false;
               continue;
            }
            struct radv_winsys_cs *wcs = radv_winsys_cs(cs);
            emit_nop_pads(cs, align_dw);
            ws->base.cs_chain_dgc_ib(cs, dgc_va, dgc_cdw, trailer_va, false);
            if (post_dw)
               emit_nop_pads(cs, post_dw);
            const VkResult fin = ws->base.cs_finalize(cs);

            const bool meta_ok = fin == VK_SUCCESS && wcs->chain_ib == chain_ib && wcs->num_ib_buffers == 2 &&
                                 wcs->ib_size_ptr == NULL && !wcs->next_ib_chained &&
                                 radv_winsys_cs_num_entry_ibs(wcs) == 1 && !wcs->ib_buffers[0].chained_from_prev &&
                                 wcs->ib_buffers[0].chains_out && wcs->ib_buffers[1].chained_from_prev &&
                                 !wcs->ib_buffers[1].chains_out && wcs->ib_buffers[0].cdw > 0 &&
                                 (wcs->ib_buffers[0].cdw % 8) == 0 && wcs->ib_buffers[1].cdw > 0 &&
                                 (wcs->ib_buffers[1].cdw % 8) == 0;

            const uint32_t *c0 =
               (const uint32_t *)ws->base.buffer_map(&ws->base, wcs->ib_buffers[0].bo, false, NULL);
            const uint32_t *c1 =
               (const uint32_t *)ws->base.buffer_map(&ws->base, wcs->ib_buffers[1].bo, false, NULL);
            const struct dgc_ib_check p0 = inspect_pm4_ib(c0, wcs->ib_buffers[0].cdw, trailer_va);
            const struct dgc_ib_check p1 = inspect_pm4_ib(c1, wcs->ib_buffers[1].cdw, 0);
            const uint64_t back_va =
               (uint64_t)p0.trailer_pkt[1] | ((uint64_t)p0.trailer_pkt[2] << 32);
            const uint32_t back_ctrl = p0.trailer_pkt[3];
            const bool back_ok =
               p0.well_formed && p0.found_write_data &&
               p0.trailer_pkt[0] == PKT3(PKT3_INDIRECT_BUFFER, 2, 0) && back_va == wcs->ib_buffers[1].va &&
               (back_ctrl & (S_3F3_CHAIN(1) | S_3F3_VALID(1))) == (S_3F3_CHAIN(1) | S_3F3_VALID(1)) &&
               G_3F3_IB_SIZE(back_ctrl) == wcs->ib_buffers[1].cdw && G_3F3_IB_SIZE(back_ctrl) > 0 &&
               p0.ends_with_chain && p0.chain_va == dgc_va && p0.chain_cdw == dgc_cdw && p1.well_formed &&
               !p1.ends_with_chain;

            if (!meta_ok || !back_ok) {
               check(false,
                     "chain_ib=%d align=%u post_dw=%u failed (fin=%d num=%u c0_cdw=%u c1_cdw=%u p0_ok=%d wd=%d "
                     "chain=%d back_sz=%u p1_ok=%d)",
                     (int)chain_ib, align_dw, post_dw, fin, wcs->num_ib_buffers, wcs->ib_buffers[0].cdw,
                     wcs->ib_buffers[1].cdw, (int)p0.well_formed, (int)p0.found_write_data,
                     (int)p0.ends_with_chain, G_3F3_IB_SIZE(back_ctrl), (int)p1.well_formed);
               all_ok = false;
            }
            ws->base.cs_destroy(cs);
         }
      }
      check(all_ok, "chain_ib=%d: all 8 cdw%%8 alignments x empty/non-empty post-DGC chunk pass PM4 and size checks",
            (int)chain_ib);
      radv_wddm2_deferred_finish(ws);
      check(!live(h.allocs, h.n_allocs, false), "chain_ib=%d: no BO leaked (%u live)", (int)chain_ib,
            live(h.allocs, h.n_allocs, false));
      contract();
   }
}

/* BD-577 Layer 1: cs_reset after cs_chain_dgc_ib (both before and after cs_finalize) under both
 * chain_ib=true and chain_ib=false clears ib_size_ptr and next_ib_chained without leaving a dangling
 * pointer into the destroyed chunk 0 BO. */
static void
test_compute_dgc_reset(void)
{
   const uint64_t dgc_va = 0x510000000ull;
   const uint64_t trailer_va = 0x510001000ull;

   for (unsigned mode = 0; mode < 2; mode++) {
      const bool chain_ib = mode != 0;
      struct radv_wddm2_winsys *ws = make_compute_dgc_ws(chain_ib);
      struct ac_cmdbuf *cs = ws->base.cs_create(&ws->base, AMD_IP_COMPUTE, false);
      check(cs != NULL, "chain_ib=%d: compute CS created", (int)chain_ib);
      if (!cs)
         return;
      struct radv_winsys_cs *wcs = radv_winsys_cs(cs);

      /* Case 1: reset mid-recording (before cs_finalize) while ib_size_ptr points into chunk 0. */
      emit_nop_pads(cs, 5);
      ws->base.cs_chain_dgc_ib(cs, dgc_va, 32u, trailer_va, false);
      check(wcs->ib_size_ptr != NULL && wcs->next_ib_chained && wcs->num_ib_buffers == 1,
            "chain_ib=%d: mid-recording DGC sets ib_size_ptr and next_ib_chained", (int)chain_ib);
      ws->base.cs_reset(cs);
      check(wcs->ib_size_ptr == (chain_ib ? &wcs->chain_ib_size : NULL) && !wcs->next_ib_chained &&
               wcs->num_ib_buffers == 0 && !wcs->calls_ib2 && wcs->chained_to == NULL,
            "chain_ib=%d: cs_reset before finalize resets ib_size_ptr and clears chain state", (int)chain_ib);

      emit_nop_pads(cs, 4);
      check(ws->base.cs_finalize(cs) == VK_SUCCESS && wcs->num_ib_buffers == 1 && !wcs->ib_buffers[0].chains_out &&
               !wcs->ib_buffers[0].chained_from_prev && wcs->ib_size_ptr == NULL,
            "chain_ib=%d: re-recorded CS after mid-recording reset finalizes cleanly", (int)chain_ib);

      /* Case 2: reset after a finalized DGC CS. */
      ws->base.cs_reset(cs);
      emit_nop_pads(cs, 2);
      ws->base.cs_chain_dgc_ib(cs, dgc_va, 32u, trailer_va, false);
      check(ws->base.cs_finalize(cs) == VK_SUCCESS && wcs->num_ib_buffers == 2,
            "chain_ib=%d: DGC CS finalized with 2 chunks", (int)chain_ib);
      ws->base.cs_reset(cs);
      check(wcs->ib_size_ptr == (chain_ib ? &wcs->chain_ib_size : NULL) && !wcs->next_ib_chained &&
               wcs->num_ib_buffers == 0 && !wcs->calls_ib2,
            "chain_ib=%d: cs_reset after finalize clears DGC state cleanly", (int)chain_ib);
      emit_nop_pads(cs, 6);
      check(ws->base.cs_finalize(cs) == VK_SUCCESS && wcs->num_ib_buffers == 1 && !wcs->ib_buffers[0].chains_out &&
               !wcs->ib_buffers[0].chained_from_prev,
            "chain_ib=%d: re-recorded CS after post-finalize reset is a clean non-chaining IB", (int)chain_ib);

      ws->base.cs_destroy(cs);
      radv_wddm2_deferred_finish(ws);
      check(!live(h.allocs, h.n_allocs, false), "chain_ib=%d: no BO leaked (%u live)", (int)chain_ib,
            live(h.allocs, h.n_allocs, false));
      contract();
   }
}

/* BD-577 Layer 2: compute-queue DGC submissions on BC-250 with BC250_PROGRESS_FENCE=gpu under both
 * chain_ib=true (default) and chain_ib=false (RADV_DEBUG=noibchaining). Covers single DGC, multiple
 * DGC calls in one CB, multi-CB submit with preambles and postamble, SIMULTANEOUS_USE_BIT immutability,
 * and inter-CS chaining (cs_chain / cs_unchain). */
static void
test_compute_dgc_submit_gpu_progress(void)
{
   const uint64_t dgc1_va = 0x520000000ull, dgc1_trailer = 0x520001000ull;
   const uint64_t dgc2_va = 0x530000000ull, dgc2_trailer = 0x530001000ull;

   for (unsigned mode = 0; mode < 2; mode++) {
      const bool chain_ib = mode != 0;
      struct radv_wddm2_winsys *ws = make_compute_dgc_ws(chain_ib);
      h.gpu_va_mode = 1;
      struct radeon_winsys_ctx *c = device_ctx(ws);
      struct radv_wddm2_queue *q = compute(c);
      watch(q);

      /* 1. Single compute DGC CB (with empty post-DGC chunk) + BC250_PROGRESS_FENCE=gpu. */
      struct ac_cmdbuf *cb_single = ws->base.cs_create(&ws->base, AMD_IP_COMPUTE, false);
      check(cb_single != NULL, "chain_ib=%d: single DGC CB created", (int)chain_ib);
      if (!cb_single)
         return;
      emit_nop_pads(cb_single, 3);
      ws->base.cs_chain_dgc_ib(cb_single, dgc1_va, 48u, dgc1_trailer, false);
      check(ws->base.cs_finalize(cb_single) == VK_SUCCESS, "chain_ib=%d: single DGC CB finalized", (int)chain_ib);

      struct radv_winsys_cs *wcs1 = radv_winsys_cs(cb_single);
      const uint32_t *c0_src =
         (const uint32_t *)ws->base.buffer_map(&ws->base, wcs1->ib_buffers[0].bo, false, NULL);
      const uint32_t *c1_src =
         (const uint32_t *)ws->base.buffer_map(&ws->base, wcs1->ib_buffers[1].bo, false, NULL);
      const unsigned c0_bytes = wcs1->ib_buffers[0].cdw * 4u;
      const unsigned c1_bytes = wcs1->ib_buffers[1].cdw * 4u;
      uint32_t *c0_snap = malloc(c0_bytes);
      uint32_t *c1_snap = malloc(c1_bytes);
      memcpy(c0_snap, c0_src, c0_bytes);
      memcpy(c1_snap, c1_src, c1_bytes);

      unsigned mark = h.n_ev;
      const unsigned rm_not_last = h.rm_not_last, rm_bad = h.rm_bad;
      VkResult res = submit_ip(ws, c, AMD_IP_COMPUTE, 1, &cb_single, 0, NULL, 0, NULL);
      int first = -1, second = -1;
      unsigned submits = two_submits(mark, &first, &second);
      const uint64_t prog_va = q->bc250_progress_va;
      const uint64_t val1 = q->bc250_progress.wait_value;
      check(res == VK_SUCCESS && submits == 2 && second > first && prog_va != 0 && val1 == 1 &&
               q->bc250_gather_index == 2 && q->bc250_gather[0].retire_value == val1 &&
               q->bc250_gather[1].retire_value == val1,
            "chain_ib=%d: single DGC + gpu_progress splits into 2 IB1s, advancing 2 slots (res=%d submits=%u)",
            (int)chain_ib, res, submits);
      const uint32_t *p0 = part_ib1(q, first), *p1 = part_ib1(q, second);
      const struct dgc_ib_check p0_chk = inspect_pm4_ib(p0, h.ev[first].bytes / 4u, dgc1_trailer);
      check(p0 && h.ev[first].bytes == c0_bytes && !memcmp(p0, c0_snap, c0_bytes) && !h.ev[first].progress_write &&
               p0_chk.well_formed && p0_chk.found_write_data && p0_chk.ends_with_chain &&
               p0_chk.chain_va == dgc1_va && p0_chk.chain_cdw == 48u && !p0_chk.has_release_mem &&
               G_3F3_IB_SIZE(p0_chk.trailer_pkt[3]) == wcs1->ib_buffers[1].cdw &&
               G_3F3_IB_SIZE(p0_chk.trailer_pkt[3]) > 0,
            "chain_ib=%d: Part 0 holds chunk 0 ending with CHAIN->DGC and valid non-zero back-chain, no RELEASE_MEM",
            (int)chain_ib);
      check(p1 && h.ev[second].bytes == 8u * 4u && is_progress_write(p1, prog_va, val1) &&
               h.ev[second].progress_write == val1 && h.rm_not_last == rm_not_last && h.rm_bad == rm_bad,
            "chain_ib=%d: Part 1 is the 8-dw progress-write tail (value=%" PRIu64 ")", (int)chain_ib, val1);
      check(gpu_run(8) && fence_value(q->bc250_progress.handle) == val1,
            "chain_ib=%d: fake GPU writes progress %" PRIu64, (int)chain_ib, val1);

      /* SIMULTANEOUS_USE_BIT / CB reuse: submit cb_single a second time and verify CS BOs are never mutated. */
      mark = h.n_ev;
      res = submit_ip(ws, c, AMD_IP_COMPUTE, 1, &cb_single, 0, NULL, 0, NULL);
      submits = two_submits(mark, &first, &second);
      check(res == VK_SUCCESS && submits == 2 && !memcmp(c0_src, c0_snap, c0_bytes) &&
               !memcmp(c1_src, c1_snap, c1_bytes),
            "chain_ib=%d: SIMULTANEOUS_USE_BIT reuse leaves chunk 0 and chunk 1 BO bytes unchanged", (int)chain_ib);
      check(gpu_run(8) && fence_value(q->bc250_progress.handle) == q->bc250_progress.wait_value,
            "chain_ib=%d: reused DGC submit advances progress fence", (int)chain_ib);
      free(c0_snap);
      free(c1_snap);

      /* 2. Multiple DGC calls inside ONE compute CB (chunk 0 -> DGC1 -> chunk 1 -> DGC2 -> chunk 2). */
      struct ac_cmdbuf *cb_multi_dgc = ws->base.cs_create(&ws->base, AMD_IP_COMPUTE, false);
      emit_nop_pads(cb_multi_dgc, 1);
      ws->base.cs_chain_dgc_ib(cb_multi_dgc, dgc1_va, 32u, dgc1_trailer, false);
      emit_nop_pads(cb_multi_dgc, 5);
      ws->base.cs_chain_dgc_ib(cb_multi_dgc, dgc2_va, 64u, dgc2_trailer, false);
      emit_nop_pads(cb_multi_dgc, 2);
      check(ws->base.cs_finalize(cb_multi_dgc) == VK_SUCCESS, "chain_ib=%d: multi-DGC CB finalized", (int)chain_ib);
      struct radv_winsys_cs *wm = radv_winsys_cs(cb_multi_dgc);
      check(wm->num_ib_buffers == 3 && radv_winsys_cs_num_entry_ibs(wm) == 1 && !wm->ib_buffers[0].chained_from_prev &&
               wm->ib_buffers[0].chains_out && wm->ib_buffers[1].chained_from_prev && wm->ib_buffers[1].chains_out &&
               wm->ib_buffers[2].chained_from_prev && !wm->ib_buffers[2].chains_out,
            "chain_ib=%d: 2 DGC calls produce 3 chunks with 1 entry IB and exact chain metadata", (int)chain_ib);
      const uint32_t *mc1 =
         (const uint32_t *)ws->base.buffer_map(&ws->base, wm->ib_buffers[1].bo, false, NULL);
      const struct dgc_ib_check m1_chk = inspect_pm4_ib(mc1, wm->ib_buffers[1].cdw, dgc2_trailer);
      check(m1_chk.well_formed && m1_chk.found_write_data && m1_chk.ends_with_chain && m1_chk.chain_va == dgc2_va &&
               m1_chk.chain_cdw == 64u &&
               ((uint64_t)m1_chk.trailer_pkt[1] | ((uint64_t)m1_chk.trailer_pkt[2] << 32)) == wm->ib_buffers[2].va &&
               G_3F3_IB_SIZE(m1_chk.trailer_pkt[3]) == wm->ib_buffers[2].cdw && wm->ib_buffers[2].cdw > 0,
            "chain_ib=%d: chunk 1 chains to DGC2 and patches trailer2 back to chunk 2 (size=%u)", (int)chain_ib,
            wm->ib_buffers[2].cdw);

      mark = h.n_ev;
      res = submit_ip(ws, c, AMD_IP_COMPUTE, 1, &cb_multi_dgc, 0, NULL, 0, NULL);
      submits = two_submits(mark, &first, &second);
      check(res == VK_SUCCESS && submits == 2 && h.ev[first].bytes == wm->ib_buffers[0].cdw * 4u &&
               h.ev[second].bytes == 8u * 4u && h.ev[second].progress_write == q->bc250_progress.wait_value,
            "chain_ib=%d: multi-DGC CB submits only chunk 0 in Part 0 and progress write in Part 1", (int)chain_ib);
      check(gpu_run(8) && fence_value(q->bc250_progress.handle) == q->bc250_progress.wait_value,
            "chain_ib=%d: multi-DGC progress write lands", (int)chain_ib);

      /* 3. Multi-CB submit with initial preamble, continue preamble, and postamble:
       *    [init_pre][cb_single (DGC)] + [cont_pre][cb_plain] + [postamble] + progress write. */
      struct ac_cmdbuf *init_pre = ws->base.cs_create(&ws->base, AMD_IP_COMPUTE, false);
      struct ac_cmdbuf *cont_pre = ws->base.cs_create(&ws->base, AMD_IP_COMPUTE, false);
      struct ac_cmdbuf *post_cs = ws->base.cs_create(&ws->base, AMD_IP_COMPUTE, false);
      struct ac_cmdbuf *cb_plain = ws->base.cs_create(&ws->base, AMD_IP_COMPUTE, false);
      emit_nop_pads(init_pre, 8);
      emit_nop_pads(cont_pre, 8);
      emit_nop_pads(post_cs, 8);
      emit_nop_pads(cb_plain, 8);
      check(ws->base.cs_finalize(init_pre) == VK_SUCCESS && ws->base.cs_finalize(cont_pre) == VK_SUCCESS &&
               ws->base.cs_finalize(post_cs) == VK_SUCCESS && ws->base.cs_finalize(cb_plain) == VK_SUCCESS,
            "chain_ib=%d: preambles, postamble, and plain CB finalized", (int)chain_ib);

      struct ac_cmdbuf *pair_a[2] = {cb_single, cb_plain};
      const struct radv_winsys_submit_info multi_a = {
         .ip_type = AMD_IP_COMPUTE,
         .cs_count = 2,
         .cs_array = pair_a,
         .initial_preamble_count = 1,
         .initial_preamble_cs = &init_pre,
         .continue_preamble_count = 1,
         .continue_preamble_cs = &cont_pre,
         .postamble_count = 1,
         .postamble_cs = &post_cs,
      };
      mark = h.n_ev;
      res = ws->base.cs_submit(c, &multi_a, 0, NULL, 0, NULL);
      submits = two_submits(mark, &first, &second);
      const unsigned init_dw = radv_winsys_cs(init_pre)->ib_buffers[0].cdw;
      const unsigned cont_dw = radv_winsys_cs(cont_pre)->ib_buffers[0].cdw;
      const unsigned post_dw = radv_winsys_cs(post_cs)->ib_buffers[0].cdw;
      const unsigned plain_dw = radv_winsys_cs(cb_plain)->ib_buffers[0].cdw;
      p0 = part_ib1(q, first);
      p1 = part_ib1(q, second);
      check(res == VK_SUCCESS && submits == 2 && p0 && p1 &&
               h.ev[first].bytes == (init_dw + wcs1->ib_buffers[0].cdw) * 4u && !h.ev[first].progress_write &&
               h.ev[second].bytes == (cont_dw + plain_dw + post_dw + 8u) * 4u &&
               h.ev[second].progress_write == q->bc250_progress.wait_value &&
               is_progress_write(p1 + cont_dw + plain_dw + post_dw, prog_va, q->bc250_progress.wait_value),
            "chain_ib=%d: [DGC, plain] + pre/post splits into Part 0=[init_pre, DGC.c0] and Part "
            "1=[cont_pre, plain, post, progress]",
            (int)chain_ib);
      check(gpu_run(8) && fence_value(q->bc250_progress.handle) == q->bc250_progress.wait_value,
            "chain_ib=%d: [DGC, plain] progress write lands", (int)chain_ib);

      /* Reverse order: [plain, DGC] + preambles + postamble + gpu_progress ->
       * Part 0 = [init_pre, plain, DGC.c0] (no redundant continue_preamble inside one kernel submit),
       * Part 1 = [post, progress]. */
      struct ac_cmdbuf *pair_b[2] = {cb_plain, cb_single};
      const struct radv_winsys_submit_info multi_b = {
         .ip_type = AMD_IP_COMPUTE,
         .cs_count = 2,
         .cs_array = pair_b,
         .initial_preamble_count = 1,
         .initial_preamble_cs = &init_pre,
         .continue_preamble_count = 1,
         .continue_preamble_cs = &cont_pre,
         .postamble_count = 1,
         .postamble_cs = &post_cs,
      };
      mark = h.n_ev;
      res = ws->base.cs_submit(c, &multi_b, 0, NULL, 0, NULL);
      submits = two_submits(mark, &first, &second);
      p0 = part_ib1(q, first);
      p1 = part_ib1(q, second);
      check(res == VK_SUCCESS && submits == 2 && p0 && p1 &&
               h.ev[first].bytes == (init_dw + plain_dw + wcs1->ib_buffers[0].cdw) * 4u &&
               !h.ev[first].progress_write && h.ev[second].bytes == (post_dw + 8u) * 4u &&
               h.ev[second].progress_write == q->bc250_progress.wait_value &&
               is_progress_write(p1 + post_dw, prog_va, q->bc250_progress.wait_value),
            "chain_ib=%d: [plain, DGC] + pre/post packs Part 0=[init_pre, plain, DGC.c0] and Part "
            "1=[post, progress]",
            (int)chain_ib);
      check(gpu_run(8) && fence_value(q->bc250_progress.handle) == q->bc250_progress.wait_value,
            "chain_ib=%d: [plain, DGC] progress write lands", (int)chain_ib);

      /* 4. Inter-CS chaining (cs_chain / cs_unchain) when chain_ib=true: self-chain refusal,
       *    CB_a -> CB_b with postamble + gpu_progress, post-unchain resubmission as a single non-split IB1,
       *    and multi-chunk DGC CB chaining in both directions (cb_single -> cb_b and cb_b -> cb_single). */
      if (chain_ib) {
         struct ac_cmdbuf *cb_b = ws->base.cs_create(&ws->base, AMD_IP_COMPUTE, false);
         emit_nop_pads(cb_b, 8);
         check(ws->base.cs_finalize(cb_b) == VK_SUCCESS, "chain_ib=1: cb_b finalized");
         check(!ws->base.cs_chain(cb_plain, cb_plain, false) && !radv_winsys_cs(cb_plain)->ib_buffers[0].chains_out &&
                  radv_winsys_cs(cb_plain)->chained_to == NULL,
               "chain_ib=1: self-chain cs_chain(cb_plain, cb_plain) is rejected");
         check(ws->base.cs_chain(cb_plain, cb_b, false) && radv_winsys_cs(cb_plain)->ib_buffers[0].chains_out &&
                  radv_winsys_cs(cb_plain)->chained_to == radv_winsys_cs(cb_b),
               "chain_ib=1: cs_chain sets chains_out on the last IB buffer of cb_plain");
         const struct radv_winsys_submit_info chained_info = {
            .ip_type = AMD_IP_COMPUTE,
            .cs_count = 1,
            .cs_array = &cb_plain,
            .postamble_count = 1,
            .postamble_cs = &post_cs,
         };
         mark = h.n_ev;
         res = ws->base.cs_submit(c, &chained_info, 0, NULL, 0, NULL);
         submits = two_submits(mark, &first, &second);
         p0 = part_ib1(q, first);
         p1 = part_ib1(q, second);
         const struct dgc_ib_check ch_chk = inspect_pm4_ib(p0, h.ev[first].bytes / 4u, 0);
         check(res == VK_SUCCESS && submits == 2 && p0 && p1 && ch_chk.well_formed && ch_chk.ends_with_chain &&
                  ch_chk.chain_va == radv_winsys_cs(cb_b)->ib_buffers[0].va &&
                  ch_chk.chain_cdw == radv_winsys_cs(cb_b)->ib_buffers[0].cdw &&
                  h.ev[second].bytes == (post_dw + 8u) * 4u &&
                  h.ev[second].progress_write == q->bc250_progress.wait_value,
               "chain_ib=1: chained [cb_plain -> cb_b] puts cb_plain in Part 0 and [post, progress] in Part 1");
         check(gpu_run(8) && fence_value(q->bc250_progress.handle) == q->bc250_progress.wait_value,
               "chain_ib=1: chained CS progress write lands");

         ws->base.cs_unchain(cb_plain);
         check(!radv_winsys_cs(cb_plain)->ib_buffers[0].chains_out && radv_winsys_cs(cb_plain)->chained_to == NULL &&
                  cb_plain->buf[cb_plain->cdw - 4] == PKT3(PKT3_NOP, 2, 0),
               "chain_ib=1: cs_unchain clears chains_out, chained_to, and restores PKT3(PKT3_NOP, 2, 0)");

         /* Resubmit cb_plain after cs_unchain: single non-split IB1 with valid NOP PM4 + postamble + progress. */
         mark = h.n_ev;
         res = ws->base.cs_submit(c, &chained_info, 0, NULL, 0, NULL);
         submits = two_submits(mark, &first, &second);
         p0 = part_ib1(q, first);
         const struct dgc_ib_check unch_chk = inspect_pm4_ib(p0, h.ev[first].bytes / 4u, 0);
         check(res == VK_SUCCESS && submits == 1 && second < 0 && p0 &&
                  h.ev[first].bytes == (plain_dw + post_dw + 8u) * 4u && unch_chk.well_formed &&
                  !unch_chk.ends_with_chain && unch_chk.has_release_mem &&
                  is_progress_write(p0 + plain_dw + post_dw, prog_va, q->bc250_progress.wait_value),
               "chain_ib=1: resubmitting unchained cb_plain runs in 1 non-split IB1 with valid NOP PM4");
         check(gpu_run(8) && fence_value(q->bc250_progress.handle) == q->bc250_progress.wait_value,
               "chain_ib=1: unchained cb_plain progress write lands");

         /* Multi-chunk DGC CB -> plain CB (cb_single -> cb_b): chunk 1 chains to cb_b, chunk 0 still chains to DGC. */
         check(ws->base.cs_chain(cb_single, cb_b, false) && wcs1->ib_buffers[0].chains_out &&
                  wcs1->ib_buffers[1].chains_out && wcs1->chained_to == radv_winsys_cs(cb_b),
               "chain_ib=1: cs_chain(cb_single, cb_b) marks chunk 1 chains_out while keeping chunk 0 chains_out");
         const struct dgc_ib_check dgc_c1_ch =
            inspect_pm4_ib((const uint32_t *)ws->base.buffer_map(&ws->base, wcs1->ib_buffers[1].bo, false, NULL),
                           wcs1->ib_buffers[1].cdw, 0);
         check(dgc_c1_ch.well_formed && dgc_c1_ch.ends_with_chain &&
                  dgc_c1_ch.chain_va == radv_winsys_cs(cb_b)->ib_buffers[0].va &&
                  dgc_c1_ch.chain_cdw == radv_winsys_cs(cb_b)->ib_buffers[0].cdw,
               "chain_ib=1: cb_single chunk 1 ends with CHAIN -> cb_b");
         const struct radv_winsys_submit_info dgc_ch_info = {
            .ip_type = AMD_IP_COMPUTE,
            .cs_count = 1,
            .cs_array = &cb_single,
            .postamble_count = 1,
            .postamble_cs = &post_cs,
         };
         mark = h.n_ev;
         res = ws->base.cs_submit(c, &dgc_ch_info, 0, NULL, 0, NULL);
         submits = two_submits(mark, &first, &second);
         check(res == VK_SUCCESS && submits == 2 && h.ev[first].bytes == wcs1->ib_buffers[0].cdw * 4u &&
                  h.ev[second].bytes == (post_dw + 8u) * 4u,
               "chain_ib=1: [cb_single -> cb_b] submits chunk 0 in Part 0 and [post, progress] in Part 1");
         check(gpu_run(8) && fence_value(q->bc250_progress.handle) == q->bc250_progress.wait_value,
               "chain_ib=1: [cb_single -> cb_b] progress write lands");
         ws->base.cs_unchain(cb_single);
         check(wcs1->ib_buffers[0].chains_out && !wcs1->ib_buffers[1].chains_out && wcs1->chained_to == NULL &&
                  cb_single->buf[cb_single->cdw - 4] == PKT3(PKT3_NOP, 2, 0),
               "chain_ib=1: cs_unchain(cb_single) clears chunk 1 chains_out while preserving chunk 0 DGC chains_out");

         /* Plain CB -> multi-chunk DGC CB (cb_b -> cb_single): cb_b jumps to cb_single chunk 0 VA/cdw. */
         check(ws->base.cs_chain(cb_b, cb_single, false) && radv_winsys_cs(cb_b)->ib_buffers[0].chains_out &&
                  radv_winsys_cs(cb_b)->chained_to == wcs1,
               "chain_ib=1: cs_chain(cb_b, cb_single) chains plain CB into DGC CB");
         mark = h.n_ev;
         res = submit_ip(ws, c, AMD_IP_COMPUTE, 1, &cb_b, 0, NULL, 0, NULL);
         submits = two_submits(mark, &first, &second);
         p0 = part_ib1(q, first);
         const struct dgc_ib_check b_to_dgc = inspect_pm4_ib(p0, h.ev[first].bytes / 4u, 0);
         check(res == VK_SUCCESS && submits == 2 && p0 && b_to_dgc.well_formed && b_to_dgc.ends_with_chain &&
                  b_to_dgc.chain_va == wcs1->ib_buffers[0].va && b_to_dgc.chain_cdw == wcs1->ib_buffers[0].cdw &&
                  h.ev[second].bytes == 8u * 4u,
               "chain_ib=1: [cb_b -> cb_single] chains to cb_single chunk 0 in Part 0 and writes progress in Part 1");
         check(gpu_run(8) && fence_value(q->bc250_progress.handle) == q->bc250_progress.wait_value,
               "chain_ib=1: [cb_b -> cb_single] progress write lands");
         ws->base.cs_unchain(cb_b);
         check(!radv_winsys_cs(cb_b)->ib_buffers[0].chains_out && radv_winsys_cs(cb_b)->chained_to == NULL,
               "chain_ib=1: cs_unchain(cb_b) restores non-chaining state");
         ws->base.cs_destroy(cb_b);
      }

      ws->base.cs_destroy(cb_single);
      ws->base.cs_destroy(cb_multi_dgc);
      ws->base.cs_destroy(init_pre);
      ws->base.cs_destroy(cont_pre);
      ws->base.cs_destroy(post_cs);
      ws->base.cs_destroy(cb_plain);
      compute_end(ws, c, 0, NULL);
      radv_wddm2_deferred_finish(ws);
      check(!live(h.allocs, h.n_allocs, false), "chain_ib=%d: no BO leaked (%u live)", (int)chain_ib,
            live(h.allocs, h.n_allocs, false));
   }
}

/* BD-577 edge case: cs_grow interaction with cs_chain_dgc_ib under both chain_ib=false and chain_ib=true.
 * 1) chain_ib=false (RADV_DEBUG=noibchaining): cs_grow after cs_chain_dgc_ib produces 3 chunks: chunk 0
 *    (entry, chains_out -> DGC -> chunk 1), chunk 1 (chained_from_prev), chunk 2 (new top-level entry).
 *    Part 0 runs [init_pre][chunk 0]; the mid-CS continuation Part 1 prepends continue_preamble_cs before
 *    chunk 2 + postamble + GPU progress write.
 * 2) chain_ib=false: cs_grow BEFORE cs_chain_dgc_ib packs [chunk 0][chunk 1 (chains_out)] into Part 0 and
 *    progress write into Part 1.
 * 3) chain_ib=true: cs_grow BEFORE and AFTER cs_chain_dgc_ib chains all 4 chunks from chunk 0 (1 entry IB),
 *    patching every IB_SIZE along the chain cleanly. */
static void
test_compute_dgc_noibchaining_grow(void)
{
   const uint64_t dgc_va = 0x540000000ull;
   const uint64_t trailer_va = 0x540001000ull;

   struct radv_wddm2_winsys *ws = make_compute_dgc_ws(false);
   h.gpu_va_mode = 1;
   struct radeon_winsys_ctx *c = device_ctx(ws);
   struct radv_wddm2_queue *q = compute(c);
   watch(q);

   struct ac_cmdbuf *init_pre = ws->base.cs_create(&ws->base, AMD_IP_COMPUTE, false);
   struct ac_cmdbuf *cont_pre = ws->base.cs_create(&ws->base, AMD_IP_COMPUTE, false);
   struct ac_cmdbuf *post_cs = ws->base.cs_create(&ws->base, AMD_IP_COMPUTE, false);
   emit_nop_pads(init_pre, 8);
   emit_nop_pads(cont_pre, 16);
   emit_nop_pads(post_cs, 8);
   check(ws->base.cs_finalize(init_pre) == VK_SUCCESS && ws->base.cs_finalize(cont_pre) == VK_SUCCESS &&
            ws->base.cs_finalize(post_cs) == VK_SUCCESS,
         "noibchaining preambles and postamble finalized");

   /* 1. chain_ib=false: cs_grow AFTER cs_chain_dgc_ib -> mid-CS continuation prepends continue_preamble_cs. */
   struct ac_cmdbuf *cs = ws->base.cs_create(&ws->base, AMD_IP_COMPUTE, false);
   check(cs != NULL, "noibchaining compute CS created");
   if (!cs)
      return;
   emit_nop_pads(cs, 4);
   ws->base.cs_chain_dgc_ib(cs, dgc_va, 40u, trailer_va, false);
   emit_nop_pads(cs, 6);
   ws->base.cs_grow(cs, 16);
   emit_nop_pads(cs, 8);
   check(ws->base.cs_finalize(cs) == VK_SUCCESS, "CS with cs_grow after cs_chain_dgc_ib finalized");

   struct radv_winsys_cs *wcs = radv_winsys_cs(cs);
   check(wcs->num_ib_buffers == 3 && radv_winsys_cs_num_entry_ibs(wcs) == 2 &&
            !wcs->ib_buffers[0].chained_from_prev && wcs->ib_buffers[0].chains_out &&
            wcs->ib_buffers[1].chained_from_prev && !wcs->ib_buffers[1].chains_out &&
            !wcs->ib_buffers[2].chained_from_prev && !wcs->ib_buffers[2].chains_out,
         "3 chunks: chunk 0 (entry, chains_out), chunk 1 (chained_from_prev), chunk 2 (entry, !chains_out)");

   const struct radv_winsys_submit_info info = {
      .ip_type = AMD_IP_COMPUTE,
      .cs_count = 1,
      .cs_array = &cs,
      .initial_preamble_count = 1,
      .initial_preamble_cs = &init_pre,
      .continue_preamble_count = 1,
      .continue_preamble_cs = &cont_pre,
      .postamble_count = 1,
      .postamble_cs = &post_cs,
   };
   unsigned mark = h.n_ev;
   VkResult res = ws->base.cs_submit(c, &info, 0, NULL, 0, NULL);
   int first = -1, second = -1;
   unsigned submits = two_submits(mark, &first, &second);
   const uint32_t *p0 = part_ib1(q, first), *p1 = part_ib1(q, second);
   const unsigned init_dw = radv_winsys_cs(init_pre)->ib_buffers[0].cdw;
   const unsigned cont_dw = radv_winsys_cs(cont_pre)->ib_buffers[0].cdw;
   const unsigned post_dw = radv_winsys_cs(post_cs)->ib_buffers[0].cdw;
   const uint32_t *init_src =
      (const uint32_t *)ws->base.buffer_map(&ws->base, radv_winsys_cs(init_pre)->ib_buffers[0].bo, false, NULL);
   const uint32_t *cont_src =
      (const uint32_t *)ws->base.buffer_map(&ws->base, radv_winsys_cs(cont_pre)->ib_buffers[0].bo, false, NULL);
   const uint32_t *post_src =
      (const uint32_t *)ws->base.buffer_map(&ws->base, radv_winsys_cs(post_cs)->ib_buffers[0].bo, false, NULL);
   const uint32_t *c0_src =
      (const uint32_t *)ws->base.buffer_map(&ws->base, wcs->ib_buffers[0].bo, false, NULL);
   const uint32_t *c2_src =
      (const uint32_t *)ws->base.buffer_map(&ws->base, wcs->ib_buffers[2].bo, false, NULL);
   check(res == VK_SUCCESS && submits == 2 && p0 && p1 &&
            h.ev[first].bytes == (init_dw + wcs->ib_buffers[0].cdw) * 4u && !h.ev[first].progress_write &&
            !memcmp(p0, init_src, init_dw * 4u) && !memcmp(p0 + init_dw, c0_src, wcs->ib_buffers[0].cdw * 4u) &&
            h.ev[second].bytes == (cont_dw + wcs->ib_buffers[2].cdw + post_dw + 8u) * 4u &&
            !memcmp(p1, cont_src, cont_dw * 4u) &&
            !memcmp(p1 + cont_dw, c2_src, wcs->ib_buffers[2].cdw * 4u) &&
            !memcmp(p1 + cont_dw + wcs->ib_buffers[2].cdw, post_src, post_dw * 4u) &&
            is_progress_write(p1 + cont_dw + wcs->ib_buffers[2].cdw + post_dw, q->bc250_progress_va,
                              q->bc250_progress.wait_value),
         "Part 0=[init_pre, chunk 0]; mid-CS continuation Part 1=[cont_pre, chunk 2, post, progress]");
   check(gpu_run(8) && fence_value(q->bc250_progress.handle) == q->bc250_progress.wait_value,
         "fake GPU completes continuation progress write");
   ws->base.cs_destroy(cs);

   /* 2. chain_ib=false: cs_grow BEFORE cs_chain_dgc_ib -> [chunk 0, chunk 1 (chains_out)] in Part 0. */
   struct ac_cmdbuf *cs_pre = ws->base.cs_create(&ws->base, AMD_IP_COMPUTE, false);
   emit_nop_pads(cs_pre, 8);
   ws->base.cs_grow(cs_pre, 16);
   emit_nop_pads(cs_pre, 3);
   ws->base.cs_chain_dgc_ib(cs_pre, dgc_va, 40u, trailer_va, false);
   emit_nop_pads(cs_pre, 2);
   check(ws->base.cs_finalize(cs_pre) == VK_SUCCESS, "noibchaining CS with cs_grow before DGC finalized");
   struct radv_winsys_cs *wpre = radv_winsys_cs(cs_pre);
   check(wpre->num_ib_buffers == 3 && radv_winsys_cs_num_entry_ibs(wpre) == 2 &&
            !wpre->ib_buffers[0].chained_from_prev && !wpre->ib_buffers[0].chains_out &&
            !wpre->ib_buffers[1].chained_from_prev && wpre->ib_buffers[1].chains_out &&
            wpre->ib_buffers[2].chained_from_prev && !wpre->ib_buffers[2].chains_out,
         "noibchaining grow-before-DGC: chunk 0 + chunk 1 are entries, chunk 2 is chained_from_prev");
   mark = h.n_ev;
   res = submit_ip(ws, c, AMD_IP_COMPUTE, 1, &cs_pre, 0, NULL, 0, NULL);
   submits = two_submits(mark, &first, &second);
   p0 = part_ib1(q, first);
   const struct dgc_ib_check pre_chk = inspect_pm4_ib(p0, h.ev[first].bytes / 4u, trailer_va);
   check(res == VK_SUCCESS && submits == 2 && p0 &&
            h.ev[first].bytes == (wpre->ib_buffers[0].cdw + wpre->ib_buffers[1].cdw) * 4u &&
            pre_chk.well_formed && pre_chk.found_write_data && pre_chk.ends_with_chain &&
            h.ev[second].bytes == 8u * 4u,
         "noibchaining grow-before-DGC packs [chunk 0, chunk 1] in Part 0 and [progress] in Part 1");
   check(gpu_run(8) && fence_value(q->bc250_progress.handle) == q->bc250_progress.wait_value,
         "grow-before-DGC progress write lands");
   ws->base.cs_destroy(cs_pre);

   /* 3. chain_ib=true: cs_grow BEFORE and AFTER cs_chain_dgc_ib -> 4 chunks chained from chunk 0 (1 entry). */
   ws->chain_ib = true;
   struct ac_cmdbuf *cs_ch = ws->base.cs_create(&ws->base, AMD_IP_COMPUTE, false);
   emit_nop_pads(cs_ch, 5);
   ws->base.cs_grow(cs_ch, 16);
   emit_nop_pads(cs_ch, 3);
   ws->base.cs_chain_dgc_ib(cs_ch, dgc_va, 40u, trailer_va, false);
   emit_nop_pads(cs_ch, 4);
   ws->base.cs_grow(cs_ch, 16);
   emit_nop_pads(cs_ch, 2);
   check(ws->base.cs_finalize(cs_ch) == VK_SUCCESS, "chain_ib=1 CS with grow before and after DGC finalized");
   struct radv_winsys_cs *wch = radv_winsys_cs(cs_ch);
   check(wch->num_ib_buffers == 4 && radv_winsys_cs_num_entry_ibs(wch) == 1 &&
            !wch->ib_buffers[0].chained_from_prev && wch->ib_buffers[0].chains_out &&
            wch->ib_buffers[1].chained_from_prev && wch->ib_buffers[1].chains_out &&
            wch->ib_buffers[2].chained_from_prev && wch->ib_buffers[2].chains_out &&
            wch->ib_buffers[3].chained_from_prev && !wch->ib_buffers[3].chains_out,
         "chain_ib=1 grow-before+after-DGC: 4 chunks chained linearly from 1 entry IB");
   const uint32_t *ch0 = (const uint32_t *)ws->base.buffer_map(&ws->base, wch->ib_buffers[0].bo, false, NULL);
   const uint32_t *ch1 = (const uint32_t *)ws->base.buffer_map(&ws->base, wch->ib_buffers[1].bo, false, NULL);
   const uint32_t *ch2 = (const uint32_t *)ws->base.buffer_map(&ws->base, wch->ib_buffers[2].bo, false, NULL);
   const uint32_t *ch3 = (const uint32_t *)ws->base.buffer_map(&ws->base, wch->ib_buffers[3].bo, false, NULL);
   const struct dgc_ib_check k0 = inspect_pm4_ib(ch0, wch->ib_buffers[0].cdw, 0);
   const struct dgc_ib_check k1 = inspect_pm4_ib(ch1, wch->ib_buffers[1].cdw, trailer_va);
   const struct dgc_ib_check k2 = inspect_pm4_ib(ch2, wch->ib_buffers[2].cdw, 0);
   const struct dgc_ib_check k3 = inspect_pm4_ib(ch3, wch->ib_buffers[3].cdw, 0);
   check(k0.well_formed && k0.ends_with_chain && k0.chain_va == wch->ib_buffers[1].va &&
            k0.chain_cdw == wch->ib_buffers[1].cdw && k1.well_formed && k1.found_write_data &&
            k1.ends_with_chain && k1.chain_va == dgc_va && k1.chain_cdw == 40u &&
            ((uint64_t)k1.trailer_pkt[1] | ((uint64_t)k1.trailer_pkt[2] << 32)) == wch->ib_buffers[2].va &&
            G_3F3_IB_SIZE(k1.trailer_pkt[3]) == wch->ib_buffers[2].cdw &&
            k2.well_formed && k2.ends_with_chain && k2.chain_va == wch->ib_buffers[3].va &&
            k2.chain_cdw == wch->ib_buffers[3].cdw && k3.well_formed && !k3.ends_with_chain,
         "chain_ib=1: every hop (chunk 0 -> chunk 1 -> DGC -> chunk 2 -> chunk 3) has exact VA and non-zero IB_SIZE");
   mark = h.n_ev;
   res = submit_ip(ws, c, AMD_IP_COMPUTE, 1, &cs_ch, 0, NULL, 0, NULL);
   submits = two_submits(mark, &first, &second);
   check(res == VK_SUCCESS && submits == 2 && h.ev[first].bytes == wch->ib_buffers[0].cdw * 4u &&
            h.ev[second].bytes == 8u * 4u,
         "chain_ib=1 grow-before+after-DGC submits only chunk 0 in Part 0 and [progress] in Part 1");
   check(gpu_run(8) && fence_value(q->bc250_progress.handle) == q->bc250_progress.wait_value,
         "chain_ib=1 grow-before+after-DGC progress write lands");

   ws->base.cs_destroy(cs_ch);
   ws->base.cs_destroy(init_pre);
   ws->base.cs_destroy(cont_pre);
   ws->base.cs_destroy(post_cs);
   compute_end(ws, c, 0, NULL);
   radv_wddm2_deferred_finish(ws);
   check(!live(h.allocs, h.n_allocs, false), "no BO leaked (%u live)", live(h.allocs, h.n_allocs, false));
}

/* BD-577 OOM safety: bo_create and Lock2 failures during cs_chain_dgc_ib and cs_grow restore the last IB
 * safely, never crash in cs_finalize / emit / cs_reset / cs_destroy, and leak zero BOs. */
static void
test_compute_dgc_oom(void)
{
   const uint64_t dgc_va = 0x550000000ull;
   const uint64_t trailer_va = 0x550001000ull;

   for (unsigned mode = 0; mode < 2; mode++) {
      const bool chain_ib = mode != 0;
      struct radv_wddm2_winsys *ws = make_compute_dgc_ws(chain_ib);
      /* Exercise fresh CreateAllocation2 and Lock2 OOM paths directly without BO cache hits. */
      p_atomic_set(&ws->bo_cache.disabled, 1);

      /* 1. cs_chain_dgc_ib with CreateAllocation2 failure -> emit -> cs_finalize -> cs_reset -> re-record. */
      struct ac_cmdbuf *cs = ws->base.cs_create(&ws->base, AMD_IP_COMPUTE, false);
      check(cs != NULL, "chain_ib=%d: CS created for DGC alloc-fail test", (int)chain_ib);
      if (!cs)
         return;
      struct radv_winsys_cs *wcs = radv_winsys_cs(cs);
      const unsigned orig_max_dw = cs->max_dw;
      emit_nop_pads(cs, 3);
      h.fail_op = BC250_HOST_CreateAllocation2;
      h.fail_seen = 0;
      h.fail_nth = 1;
      h.fail_more = 0;
      ws->base.cs_chain_dgc_ib(cs, dgc_va, 32u, trailer_va, false);
      no_failures();
      check(wcs->status != VK_SUCCESS && wcs->ib_buffer != NULL && cs->buf != NULL && cs->max_dw == orig_max_dw,
            "chain_ib=%d: DGC alloc OOM restores last IB and keeps valid buf/max_dw", (int)chain_ib);
      /* Emitting after OOM must stay in bounds, and cs_finalize must return error without NULL deref. */
      emit_nop_pads(cs, 4);
      check(ws->base.cs_finalize(cs) != VK_SUCCESS, "chain_ib=%d: cs_finalize after DGC alloc OOM returns error",
            (int)chain_ib);
      ws->base.cs_reset(cs);
      emit_nop_pads(cs, 4);
      check(ws->base.cs_finalize(cs) == VK_SUCCESS && wcs->num_ib_buffers == 1 && !wcs->ib_buffers[0].chains_out,
            "chain_ib=%d: cs_reset recovers cleanly after DGC alloc OOM", (int)chain_ib);
      /* Double cs_finalize (cs->ib_buffer == NULL) returns error cleanly instead of crashing. */
      check(ws->base.cs_finalize(cs) == VK_ERROR_OUT_OF_DEVICE_MEMORY,
            "chain_ib=%d: second cs_finalize with NULL ib_buffer returns error cleanly", (int)chain_ib);
      ws->base.cs_destroy(cs);

      /* 2. cs_chain_dgc_ib with Lock2 (buffer_map) failure -> cs_finalize -> cs_reset -> re-record. */
      cs = ws->base.cs_create(&ws->base, AMD_IP_COMPUTE, false);
      wcs = radv_winsys_cs(cs);
      emit_nop_pads(cs, 5);
      h.fail_op = BC250_HOST_Lock2;
      h.fail_seen = 0;
      h.fail_nth = 1;
      h.fail_more = 0;
      ws->base.cs_chain_dgc_ib(cs, dgc_va, 32u, trailer_va, false);
      no_failures();
      check(wcs->status == VK_ERROR_OUT_OF_DEVICE_MEMORY && wcs->ib_buffer != NULL && cs->buf != NULL &&
               wcs->ib_mapped != NULL,
            "chain_ib=%d: DGC Lock2 failure destroys unmapped BO and restores last IB", (int)chain_ib);
      check(ws->base.cs_finalize(cs) == VK_ERROR_OUT_OF_DEVICE_MEMORY,
            "chain_ib=%d: cs_finalize after DGC Lock2 failure returns error cleanly", (int)chain_ib);
      ws->base.cs_reset(cs);
      emit_nop_pads(cs, 4);
      check(ws->base.cs_finalize(cs) == VK_SUCCESS && wcs->num_ib_buffers == 1,
            "chain_ib=%d: cs_reset recovers cleanly after DGC Lock2 failure", (int)chain_ib);
      ws->base.cs_destroy(cs);

      /* 3. cs_grow with CreateAllocation2 failure and Lock2 failure -> emit -> cs_finalize -> cs_destroy. */
      for (unsigned fail_kind = 0; fail_kind < 2; fail_kind++) {
         cs = ws->base.cs_create(&ws->base, AMD_IP_COMPUTE, false);
         wcs = radv_winsys_cs(cs);
         const unsigned saved_max_dw = cs->max_dw;
         uint32_t *const saved_buf = cs->buf;
         emit_nop_pads(cs, 4);
         h.fail_op = fail_kind ? BC250_HOST_Lock2 : BC250_HOST_CreateAllocation2;
         h.fail_seen = 0;
         h.fail_nth = 1;
         h.fail_more = 0;
         ws->base.cs_grow(cs, 16);
         no_failures();
         check(wcs->status == VK_ERROR_OUT_OF_DEVICE_MEMORY && wcs->ib_buffer != NULL && cs->buf == saved_buf &&
                  cs->max_dw == saved_max_dw && cs->cdw == 0 && cs->reserved_dw == 0,
               "chain_ib=%d fail=%u: cs_grow failure returns early with restored buf/max_dw", (int)chain_ib,
               fail_kind);
         emit_nop_pads(cs, 4);
         check(ws->base.cs_finalize(cs) == VK_ERROR_OUT_OF_DEVICE_MEMORY,
               "chain_ib=%d fail=%u: cs_finalize after cs_grow failure returns error cleanly", (int)chain_ib,
               fail_kind);
         ws->base.cs_destroy(cs);
      }

      radv_wddm2_deferred_finish(ws);
      check(!live(h.allocs, h.n_allocs, false), "chain_ib=%d: OOM paths leak 0 BOs (%u live)", (int)chain_ib,
            live(h.allocs, h.n_allocs, false));
      contract();
   }
}

/* BD-577: inter-CS chaining (cs_chain) propagates BO witness stamps (radv_wddm2_witness_cs) and
 * WrittenPrimaries (bc250_collect_written_primaries) from the chained target CS even though only the
 * head CS is passed in submit->cs_array. */
static void
test_compute_chain_witness_primaries(void)
{
   struct radv_wddm2_winsys *ws = make_compute_dgc_ws(true);
   h.gpu_va_mode = 1;
#if defined(AMDGPU_WDDM_LAB_FLAVOUR)
   check(ws->deferred.witness, "lab flavour: deferred-destroy witness is enabled");
#else
   check(!ws->deferred.witness, "release flavour: deferred-destroy witness is disabled");
#endif
   struct radeon_winsys_ctx *c = device_ctx(ws);
   struct radv_wddm2_queue *q = compute(c);
   watch(q);

   struct radeon_winsys_bo *target_bo = plain_bo(ws);
   struct obj *primary = host_alloc();
   struct radeon_winsys_bo *pbo = NULL;
   check(target_bo && ws->base.buffer_from_hosted(&ws->base, ws->host.identity, primary->handle,
                                                  BC250_HOST_IMPORT_PRIMARY, 0x800000000ull, 65536, &pbo) ==
                         VK_SUCCESS && pbo,
         "target BO and scan-out primary created");
   if (!target_bo || !pbo)
      return;

   struct ac_cmdbuf *cb_a = ws->base.cs_create(&ws->base, AMD_IP_COMPUTE, false);
   struct ac_cmdbuf *cb_b = ws->base.cs_create(&ws->base, AMD_IP_COMPUTE, false);
   emit_nop_pads(cb_a, 8);
   emit_nop_pads(cb_b, 8);
   /* Add target_bo and scan-out primary ONLY to cb_b, NOT cb_a. */
   radv_cs_add_buffer(&ws->base, cb_b, target_bo);
   radv_cs_add_buffer(&ws->base, cb_b, pbo);
   check(((struct radv_wddm2_cs *)cb_b)->num_written_primaries == 0,
         "cs_add_buffer alone does not mark host_primary as written");
   ws->base.cs_mark_written_primary(cb_b, pbo);
   check(ws->base.cs_finalize(cb_a) == VK_SUCCESS && ws->base.cs_finalize(cb_b) == VK_SUCCESS,
         "cb_a and cb_b finalized");
   check(ws->base.cs_chain(cb_a, cb_b, false), "cb_a chained to cb_b");

   const unsigned mark = h.n_ev;
   const VkResult res = submit_ip(ws, c, AMD_IP_COMPUTE, 1, &cb_a, 0, NULL, 0, NULL);
   int first = -1, second = -1;
   const unsigned submits = two_submits(mark, &first, &second);
   const uint64_t val = q->bc250_progress.wait_value;
   const uint32_t serial = q->bc250_tracker ? q->bc250_tracker->serial : 0;
   struct radv_wddm2_bo *tbo = radv_wddm2_bo(target_bo);
   struct radv_wddm2_bo *b_ib_bo = radv_wddm2_bo(radv_winsys_cs(cb_b)->ib_buffers[0].bo);
   check(res == VK_SUCCESS && submits == 2 && val == 1 && serial != 0,
         "chained [cb_a -> cb_b] submitted in 2 parts (res=%d submits=%u)", res, submits);
#if defined(AMDGPU_WDDM_LAB_FLAVOUR)
   check(tbo->last_use_serial == serial && tbo->last_use_value == val &&
            b_ib_bo->last_use_serial == serial && b_ib_bo->last_use_value == val,
         "witness stamps target_bo and cb_b IB BO through chained_to (serial=%u/%u val=%" PRIu64 "/%" PRIu64 ")",
         tbo->last_use_serial, serial, tbo->last_use_value, val);
#else
   check(!tbo->last_use_serial && !b_ib_bo->last_use_serial,
         "release flavour skips per-BO witness stamping on chained_to targets");
#endif
   check(h.ev[first].primaries == 1 && h.ev[first].primary0 == primary->handle &&
            h.ev[second].primaries == 1 && h.ev[second].primary0 == primary->handle &&
            h.submit_num_primaries == 1 && h.submit_primaries[0] == primary->handle,
         "WrittenPrimaries collects host_primary from chained_to target cb_b on part 0 and final part");
   check(gpu_run(8) && fence_value(q->bc250_progress.handle) == val, "fake GPU completes progress write");

   ws->base.cs_unchain(cb_a);
   ws->base.cs_destroy(cb_a);
   ws->base.cs_destroy(cb_b);
   ws->base.buffer_destroy(&ws->base, pbo);
   ws->base.buffer_destroy(&ws->base, target_bo);
   compute_end(ws, c, 0, NULL);
   radv_wddm2_deferred_finish(ws);
   check(!live(h.allocs, h.n_allocs, false), "no BO leaked (%u live)", live(h.allocs, h.n_allocs, false));
}

/* BD-577 comprehensive edge cases:
 * 1) Pre-chain alignment padding under !copy_all (GFX IB2 call + chains_out IB): padding precedes the
 *    chains_out IB so CHAIN=1 is strictly the final 4 dwords (both !gpu_progress and gpu_progress).
 * 2) Combined oversize (> 0xFFFFF dwords) + chains_out split.
 * 3) gpu_progress == false (BC250_PROGRESS_FENCE=kernel) with compute DGC: direct single IB,
 *    [init_pre, DGC] single gather IB1, and [DGC, postamble] 2-part split.
 * 4) tail_chains_out == true (postamble IB with chains_out).
 * 5) Non-BC-250 WDDM2 (ws->bc250 == false) PDD walkers (radv_wddm2_submit_add_cs and
 *    radv_wddm2_count_submitted_ibs) skipping chained_from_prev under chain_ib=false. */
static void
test_compute_dgc_edge_cases(void)
{
   const uint64_t dgc_va = 0x560000000ull;
   const uint64_t trailer_va = 0x560001000ull;

   /* 1. !copy_all pre-chain alignment padding: 1 IB2 call (4 dw) + 16-dw chains_out IB -> 4-dw NOP pad
    *    emitted BEFORE the chains_out IB so total is 24 dw (8-dw aligned) and CHAIN=1 is strictly last. */
   {
      struct radv_wddm2_winsys *ws = make_compute_dgc_ws(false);
      struct radeon_winsys_ctx *c = device_ctx(ws);
      struct radv_wddm2_queue *gq = gfx(c);
      struct radeon_winsys_bo *bo[2];
      uint32_t *map[2];
      if (!pattern_bos(ws, 2, bo, map)) {
         check(false, "two mapped BOs for pre-chain pad test");
         return;
      }
      /* Build a valid 16-dw PM4 IB ending with CHAIN=1 in bo[1]. */
      for (unsigned i = 0; i < 12; i++)
         map[1][i] = PKT3_NOP_PAD;
      map[1][12] = PKT3(PKT3_INDIRECT_BUFFER, 2, 0);
      map[1][13] = (uint32_t)dgc_va;
      map[1][14] = (uint32_t)(dgc_va >> 32);
      map[1][15] = S_3F3_CHAIN(1) | S_3F3_VALID(1) | 32u;

      struct fake_cs fp, fc;
      struct ac_cmdbuf *pair[2] = {fake_cs(&fp, bo[0], bo[0]->va, 16), fake_cs(&fc, bo[1], bo[1]->va, 16)};
      fc.ib.chains_out = true;

      /* (a) !gpu_progress (single gather IB1): 4-dw IB2 call + 4-dw NOP pad + 16-dw chains_out IB = 24 dw. */
      unsigned mark = h.n_ev;
      VkResult res = submit(ws, c, 2, pair, 0, NULL, 0, NULL);
      int first = -1, second = -1;
      unsigned submits = two_submits(mark, &first, &second);
      const uint32_t *ib1 = part_ib1(gq, first);
      const struct dgc_ib_check chk_a = inspect_pm4_ib(ib1, h.ev[first].bytes / 4u, 0);
      check(res == VK_SUCCESS && submits == 1 && ib1 && h.ev[first].bytes == 24u * 4u &&
               is_ib2_call(ib1, bo[0]->va, 16) && ib1[4] == NOP_4DW && !memcmp(ib1 + 8, map[1], 16u * 4u) &&
               chk_a.well_formed && !chk_a.has_mid_chain && chk_a.ends_with_chain && chk_a.chain_va == dgc_va,
            "!copy_all !gpu_progress: 4-dw pad precedes chains_out IB, CHAIN=1 is strictly the final 4 dwords");

      /* (b) gpu_progress == true (split into 2 parts): Part 0 puts 4-dw pad BEFORE chains_out IB, Part 1 progress. */
      h.gpu_va_mode = 1;
      struct radeon_winsys_ctx *c2 = device_ctx(ws);
      struct radv_wddm2_queue *gq2 = gfx(c2);
      watch(gq2);
      mark = h.n_ev;
      res = submit(ws, c2, 2, pair, 0, NULL, 0, NULL);
      submits = two_submits(mark, &first, &second);
      const uint32_t *p0 = part_ib1(gq2, first), *p1 = part_ib1(gq2, second);
      const struct dgc_ib_check chk_b = inspect_pm4_ib(p0, h.ev[first].bytes / 4u, 0);
      check(res == VK_SUCCESS && submits == 2 && p0 && p1 && h.ev[first].bytes == 24u * 4u &&
               is_ib2_call(p0, bo[0]->va, 16) && p0[4] == NOP_4DW && !memcmp(p0 + 8, map[1], 16u * 4u) &&
               chk_b.well_formed && !chk_b.has_mid_chain && chk_b.ends_with_chain &&
               h.ev[second].bytes == 8u * 4u &&
               is_progress_write(p1, gq2->bc250_progress_va, gq2->bc250_progress.wait_value),
            "!copy_all gpu_progress: Part 0 puts 4-dw pad before chains_out IB, Part 1 writes progress");
      check(gpu_run(8) && fence_value(gq2->bc250_progress.handle) == gq2->bc250_progress.wait_value,
            "!copy_all gpu_progress write lands");
      ws->base.ctx_destroy(c2);
      compute_end(ws, c, 2, bo);
   }

   /* 2. Combined oversize (> 0xFFFFF dwords) + chains_out split with postamble + gpu_progress. */
   {
      const unsigned half = 0x80000u;
      struct radv_wddm2_winsys *ws = make_compute_dgc_ws(true);
      h.gpu_va_mode = 1;
      struct radeon_winsys_ctx *c = device_ctx(ws);
      struct radv_wddm2_queue *q = compute(c);
      watch(q);
      struct radeon_winsys_bo *bo[3];
      uint32_t *m0 = big_pattern_bo(ws, half, 1, &bo[0]);
      uint32_t *m1 = big_pattern_bo(ws, half, 2, &bo[1]);
      uint32_t *m2 = big_pattern_bo(ws, 16, 3, &bo[2]);
      check(m0 && m1 && m2, "three BOs for combined oversize + chains_out test");
      if (!m0 || !m1 || !m2)
         return;
      for (unsigned i = 0; i < 8; i++)
         m2[i] = PKT3_NOP_PAD;
      struct fake_cs f0, f1, fp;
      struct ac_cmdbuf *pair[2] = {fake_cs(&f0, bo[0], bo[0]->va, half), fake_cs(&f1, bo[1], bo[1]->va, half)};
      struct ac_cmdbuf *post_cs = fake_cs(&fp, bo[2], bo[2]->va, 8);
      f0.cs.hw_ip = f1.cs.hw_ip = fp.cs.hw_ip = AMD_IP_COMPUTE;
      f1.ib.chains_out = true;
      const struct radv_winsys_submit_info info = {
         .ip_type = AMD_IP_COMPUTE,
         .cs_count = 2,
         .cs_array = pair,
         .postamble_count = 1,
         .postamble_cs = &post_cs,
      };
      const unsigned mark = h.n_ev;
      const VkResult res = ws->base.cs_submit(c, &info, 0, NULL, 0, NULL);
      const unsigned submits = count_op(mark, BC250_HOST_SubmitCommand);
      const int s0 = find_op(mark, BC250_HOST_SubmitCommand, 0);
      const int s1 = s0 >= 0 ? find_op(s0 + 1, BC250_HOST_SubmitCommand, 0) : -1;
      const int s2 = s1 >= 0 ? find_op(s1 + 1, BC250_HOST_SubmitCommand, 0) : -1;
      const uint32_t *p0 = part_ib1(q, s0), *p1 = part_ib1(q, s1), *p2 = part_ib1(q, s2);
      check(res == VK_SUCCESS && submits == 3 && p0 && p1 && p2 &&
               h.ev[s0].bytes == (half + 8u) * 4u && !h.ev[s0].progress_write &&
               h.ev[s1].bytes == half * 4u && !h.ev[s1].progress_write &&
               h.ev[s2].bytes == 16u * 4u &&
               is_progress_write(p2 + 8, q->bc250_progress_va, q->bc250_progress.wait_value),
            "oversize + chains_out splits into 3 parts: [CB0+post], [CB1(chains_out)], [post+progress]");
      check(gpu_run(8) && fence_value(q->bc250_progress.handle) == q->bc250_progress.wait_value,
            "oversize + chains_out progress write lands");
      compute_end(ws, c, 3, bo);
   }

   /* 3. gpu_progress == false (kernel progress signal) with compute DGC: direct single IB,
    *    [init_pre, DGC] single gather IB1, and [DGC, postamble] 2-part split. */
   {
      struct radv_wddm2_winsys *ws = make_compute_dgc_ws(true);
      h.gpu_va_mode = 0; /* kernel signal */
      struct radeon_winsys_ctx *c = device_ctx(ws);
      struct radv_wddm2_queue *q = compute(c);
      struct ac_cmdbuf *dgc = ws->base.cs_create(&ws->base, AMD_IP_COMPUTE, false);
      struct ac_cmdbuf *pre = ws->base.cs_create(&ws->base, AMD_IP_COMPUTE, false);
      struct ac_cmdbuf *post = ws->base.cs_create(&ws->base, AMD_IP_COMPUTE, false);
      emit_nop_pads(dgc, 2);
      ws->base.cs_chain_dgc_ib(dgc, dgc_va, 32u, trailer_va, false);
      emit_nop_pads(pre, 8);
      emit_nop_pads(post, 8);
      check(ws->base.cs_finalize(dgc) == VK_SUCCESS && ws->base.cs_finalize(pre) == VK_SUCCESS &&
               ws->base.cs_finalize(post) == VK_SUCCESS,
            "kernel-progress DGC streams finalized");
      struct radv_winsys_cs *wdgc = radv_winsys_cs(dgc);

      /* (a) Direct path: n == 1 && !gpu_progress submits chunk 0 VA directly with 0 splits. */
      unsigned mark = h.n_ev;
      VkResult res = submit_ip(ws, c, AMD_IP_COMPUTE, 1, &dgc, 0, NULL, 0, NULL);
      check(res == VK_SUCCESS && count_op(mark, BC250_HOST_SubmitCommand) == 1 && !q->bc250_progress_va &&
               h.submit_va == wdgc->ib_buffers[0].va && h.submit_bytes == wdgc->ib_buffers[0].cdw * 4u &&
               split_counts(ws, 0, 0, 0),
            "kernel-progress single DGC takes direct path (VA=chunk0, 0 splits)");

      /* (b) [init_pre, DGC] without postamble: nothing follows DGC, so 1 gather IB1 and 0 splits. */
      const struct radv_winsys_submit_info pre_info = {
         .ip_type = AMD_IP_COMPUTE,
         .cs_count = 1,
         .cs_array = &dgc,
         .initial_preamble_count = 1,
         .initial_preamble_cs = &pre,
      };
      mark = h.n_ev;
      res = ws->base.cs_submit(c, &pre_info, 0, NULL, 0, NULL);
      const unsigned pre_dw = radv_winsys_cs(pre)->ib_buffers[0].cdw;
      check(res == VK_SUCCESS && count_op(mark, BC250_HOST_SubmitCommand) == 1 &&
               h.submit_bytes == (pre_dw + wdgc->ib_buffers[0].cdw) * 4u && split_counts(ws, 0, 0, 0),
            "kernel-progress [init_pre, DGC] runs in 1 gather IB1 with 0 splits");

      /* (c) [DGC, postamble]: splits into Part 0=[chunk 0], Part 1=[postamble] (no progress write). */
      const struct radv_winsys_submit_info post_info = {
         .ip_type = AMD_IP_COMPUTE,
         .cs_count = 1,
         .cs_array = &dgc,
         .postamble_count = 1,
         .postamble_cs = &post,
      };
      mark = h.n_ev;
      res = ws->base.cs_submit(c, &post_info, 0, NULL, 0, NULL);
      int first = -1, second = -1;
      const unsigned submits = two_submits(mark, &first, &second);
      const unsigned post_dw = radv_winsys_cs(post)->ib_buffers[0].cdw;
      check(res == VK_SUCCESS && submits == 2 && h.ev[first].bytes == wdgc->ib_buffers[0].cdw * 4u &&
               h.ev[second].bytes == post_dw * 4u && split_counts(ws, 1, 2, 0),
            "kernel-progress [DGC, postamble] splits into Part 0=[chunk 0] and Part 1=[postamble]");

      ws->base.cs_destroy(dgc);
      ws->base.cs_destroy(pre);
      ws->base.cs_destroy(post);
      compute_end(ws, c, 0, NULL);
   }

   /* 4. tail_chains_out == true: postamble IB has chains_out == true -> 3 parts [CB0], [post(chains_out)], [progress]. */
   {
      struct radv_wddm2_winsys *ws = make_compute_dgc_ws(true);
      h.gpu_va_mode = 1;
      struct radeon_winsys_ctx *c = device_ctx(ws);
      struct radv_wddm2_queue *q = compute(c);
      watch(q);
      struct ac_cmdbuf *cb0 = ws->base.cs_create(&ws->base, AMD_IP_COMPUTE, false);
      struct ac_cmdbuf *post_dgc = ws->base.cs_create(&ws->base, AMD_IP_COMPUTE, false);
      emit_nop_pads(cb0, 8);
      emit_nop_pads(post_dgc, 2);
      ws->base.cs_chain_dgc_ib(post_dgc, dgc_va, 32u, trailer_va, false);
      check(ws->base.cs_finalize(cb0) == VK_SUCCESS && ws->base.cs_finalize(post_dgc) == VK_SUCCESS,
            "tail_chains_out CB0 and chaining postamble finalized");
      const struct radv_winsys_submit_info info = {
         .ip_type = AMD_IP_COMPUTE,
         .cs_count = 1,
         .cs_array = &cb0,
         .postamble_count = 1,
         .postamble_cs = &post_dgc,
      };
      const unsigned mark = h.n_ev;
      const VkResult res = ws->base.cs_submit(c, &info, 0, NULL, 0, NULL);
      const unsigned submits = count_op(mark, BC250_HOST_SubmitCommand);
      const int s0 = find_op(mark, BC250_HOST_SubmitCommand, 0);
      const int s1 = s0 >= 0 ? find_op(s0 + 1, BC250_HOST_SubmitCommand, 0) : -1;
      const int s2 = s1 >= 0 ? find_op(s1 + 1, BC250_HOST_SubmitCommand, 0) : -1;
      const uint32_t *p1 = part_ib1(q, s1), *p2 = part_ib1(q, s2);
      const struct dgc_ib_check p1_chk = inspect_pm4_ib(p1, h.ev[s1].bytes / 4u, trailer_va);
      check(res == VK_SUCCESS && submits == 3 && p1 && p2 &&
               h.ev[s0].bytes == radv_winsys_cs(cb0)->ib_buffers[0].cdw * 4u &&
               h.ev[s1].bytes == radv_winsys_cs(post_dgc)->ib_buffers[0].cdw * 4u && p1_chk.well_formed &&
               p1_chk.ends_with_chain && h.ev[s2].bytes == 8u * 4u &&
               is_progress_write(p2, q->bc250_progress_va, q->bc250_progress.wait_value),
            "tail_chains_out=true emits [CB0], [post(chains_out)], [progress]");
      check(gpu_run(8) && fence_value(q->bc250_progress.handle) == q->bc250_progress.wait_value,
            "tail_chains_out progress write lands");
      ws->base.cs_destroy(cb0);
      ws->base.cs_destroy(post_dgc);
      compute_end(ws, c, 0, NULL);
   }

   /* 5. Non-BC-250 WDDM2 (ws->bc250 == false) PDD walkers under chain_ib=false: both radv_wddm2_submit_add_cs
    *    (non-gang) and radv_wddm2_count_submitted_ibs + radv_wddm2_submit_add_cs (gang) skip chained_from_prev. */
   {
      struct radv_wddm2_winsys *ws = make_compute_dgc_ws(false);
      struct radeon_winsys_ctx *c = device_ctx(ws);
      /* Initialize the node 2 compute context first so queue->context_h is non-zero. */
      check(submit_compute_one(ws, c) == VK_SUCCESS, "bootstrap compute context for non-BC-250 PDD test");
      struct ac_cmdbuf *cs = ws->base.cs_create(&ws->base, AMD_IP_COMPUTE, false);
      emit_nop_pads(cs, 4);
      ws->base.cs_chain_dgc_ib(cs, dgc_va, 32u, trailer_va, false);
      emit_nop_pads(cs, 4);
      ws->base.cs_grow(cs, 16);
      emit_nop_pads(cs, 4);
      check(ws->base.cs_finalize(cs) == VK_SUCCESS, "non-BC-250 DGC+grow CS finalized (3 chunks, 2 entries)");
      struct radv_winsys_cs *wcs = radv_winsys_cs(cs);

      /* (a) Non-gang PDD submission: expects header.num_entries == 2 (chunk 0 and chunk 2; chunk 1 skipped). */
      ws->bc250 = false;
      unsigned mark = h.n_ev;
      VkResult res = submit_ip(ws, c, AMD_IP_COMPUTE, 1, &cs, 0, NULL, 0, NULL);
      const uint32_t *pdd = (const uint32_t *)h.submit_pdd;
      /* Layout: header {version=9, num_entries}, followed by 64-byte submit_pdd_gfx_ib entries. */
      const uint32_t e0_len = pdd[2 + 2];
      const uint64_t e0_va = (uint64_t)pdd[2 + 6] | ((uint64_t)pdd[2 + 7] << 32);
      const uint32_t e1_len = pdd[2 + 16 + 2];
      const uint64_t e1_va = (uint64_t)pdd[2 + 16 + 6] | ((uint64_t)pdd[2 + 16 + 7] << 32);
      check(res == VK_SUCCESS && count_op(mark, BC250_HOST_SubmitCommand) == 1 && h.submit_pdd_size == 8u + 2u * 64u &&
               pdd[0] == 9u && pdd[1] == 2u && e0_va == wcs->ib_buffers[0].va &&
               e0_len == wcs->ib_buffers[0].cdw * 4u && e1_va == wcs->ib_buffers[2].va &&
               e1_len == wcs->ib_buffers[2].cdw * 4u,
            "non-BC-250 non-gang PDD submits 2 entries (chunk 0 + chunk 2) and skips chained_from_prev chunk 1");

      /* (b) Gang PDD submission: exercises radv_wddm2_count_submitted_ibs (ace queue num_ibs == 2). */
      struct ac_cmdbuf *gfx_cs = ws->base.cs_create(&ws->base, AMD_IP_GFX, false);
      emit_nop_pads(gfx_cs, 8);
      check(ws->base.cs_finalize(gfx_cs) == VK_SUCCESS, "non-BC-250 GFX leader CS finalized");
      struct radv_wddm2_ctx *wctx = radv_wddm2_ctx(c);
      wctx->ace_queue.hw_ip = AMD_IP_COMPUTE;
      wctx->ace_queue.handle = 0x777u; /* avoids CreateHwQueue; leader queue->handle stays 0 -> SubmitCommand */
      struct ac_cmdbuf *gang_arr[2] = {cs, gfx_cs};
      const struct radv_winsys_submit_info gang_info = {
         .ip_type = AMD_IP_GFX,
         .is_gang = true,
         .cs_count = 2,
         .cs_array = gang_arr,
      };
      mark = h.n_ev;
      res = ws->base.cs_submit(c, &gang_info, 0, NULL, 0, NULL);
      wctx->ace_queue.handle = 0;
      ws->bc250 = true;
      /* Layout: header(8) + gfx gang_queue(24) + 1 gang_ib(16) + ace gang_queue(24) + 2 gang_ibs(32) = 104 bytes. */
      const uint32_t gfx_num_ibs = pdd[2 + 4];
      const uint32_t ace_off = 2u + 6u + 4u; /* after header + gfx_queue + 1 gfx_ib */
      const uint32_t ace_num_ibs = pdd[ace_off + 4];
      const uint64_t ace_va0 = (uint64_t)pdd[ace_off + 6 + 2] | ((uint64_t)pdd[ace_off + 6 + 3] << 32);
      const uint64_t ace_va1 = (uint64_t)pdd[ace_off + 10 + 2] | ((uint64_t)pdd[ace_off + 10 + 3] << 32);
      check(res == VK_SUCCESS && count_op(mark, BC250_HOST_SubmitCommand) == 1 && h.submit_pdd_size == 104u &&
               pdd[0] == 9u && pdd[1] == 2u && gfx_num_ibs == 1u && ace_num_ibs == 2u &&
               ace_va0 == wcs->ib_buffers[0].va && ace_va1 == wcs->ib_buffers[2].va,
            "non-BC-250 gang PDD counts ace num_ibs=2 (chunk 0 + chunk 2), skipping chained_from_prev chunk 1");

      ws->base.cs_destroy(gfx_cs);
      ws->base.cs_destroy(cs);
      compute_end(ws, c, 0, NULL);
   }
}

static void
test_bc250_multi_ib_submit(void)
{
   void *const cookie = (void *)(uintptr_t)0xB5;
   clear_ib_env();
   clear_deferred_env();

   /* (a) Backward compatibility: without BC250_CAPS_F_MULTI_IB_SUBMIT, multi-IB falls back to 1 gather IB1. */
   struct radv_wddm2_winsys *ws = make_gpu_ws(1);
   check(!ws->bc250_multi_ib_submit, "default mock caps without MULTI_IB_SUBMIT flag keeps multi-IB off");
   struct radeon_winsys_ctx *c = new_ctx(ws);
   bind(ws, c, cookie);
   struct radv_wddm2_queue *q = gfx(c);
   watch(q);
   struct radeon_winsys_bo *bo[3];
   uint32_t *map[3];
   if (!pattern_bos(ws, 3, bo, map)) {
      check(false, "three mapped BOs for multi-IB test");
      return;
   }
   struct fake_cs f0, f1, f2;
   struct ac_cmdbuf *cs3[3] = {
      fake_cs(&f0, bo[0], bo[0]->va, 16),
      fake_cs(&f1, bo[1], bo[1]->va, 24),
      fake_cs(&f2, bo[2], bo[2]->va, 32),
   };
   check(submit(ws, c, 3, cs3, 0, NULL, 0, NULL) == VK_SUCCESS && h.submit_blob.num_ibs == 1,
         "legacy KMD packs 3 GFX IBs into 1 gather IB1");
   check(gpu_run(1) == 1 && fence_value(q->bc250_progress.handle) == 1, "legacy gather progress runs on GPU");

   /* (b) With multi-IB enabled and GPU progress: 3 direct user IBs + 1 tiny progress tail IB = 4 BC2S entries. */
   ws->bc250_multi_ib_submit = true;
   f1.cs.calls_ib2 = true; /* even an IB calling IB2 stays zero-copy on the ring */
   const uint64_t inline0 = ws->bc250_inline_submits;
   unsigned mark = h.n_ev;
   check(submit(ws, c, 3, cs3, 0, NULL, 0, NULL) == VK_SUCCESS, "multi-IB 3 GFX IBs + GPU progress succeeds");
   const unsigned prog_slot = (q->bc250_gather_index + ws->bc250_gather_slots - 1) % ws->bc250_gather_slots;
   check(count_op(mark, BC250_HOST_SubmitCommand) == 1 && h.submit_blob.magic == BC250_SUBMIT_MAGIC &&
            h.submit_blob.num_ibs == 4u && h.submit_blob.size == 40u + 4u * 32u &&
            h.submit_blob.ib[0].va_start == bo[0]->va && h.submit_blob.ib[0].ib_bytes == 16u * 4u &&
            h.submit_blob.ib[1].va_start == bo[1]->va && h.submit_blob.ib[1].ib_bytes == 24u * 4u &&
            h.submit_blob.ib[2].va_start == bo[2]->va && h.submit_blob.ib[2].ib_bytes == 32u * 4u &&
            h.submit_blob.ib[3].va_start == q->bc250_gather[prog_slot].bo->va &&
            is_progress_write((const uint32_t *)q->bc250_gather[prog_slot].map, q->bc250_progress_va, 2) &&
            ws->bc250_inline_submits == inline0,
         "multi-IB GFX + GPU progress emits 3 direct IBs + 1 valid progress tail IB with 0 inline fallbacks");
   check(gpu_run(1) == 1 && fence_value(q->bc250_progress.handle) == 2 && !h.rm_bad && !h.rm_not_last,
         "multi-IB GFX progress tail IB executes on GPU and advances monitored fence");

   /* (c) With multi-IB enabled and kernel progress (no GPU progress): 3 direct user IBs, 0 gather slot advancement,
    *     0 gather BO allocation, and 0 gather_busy even across >gather_slots submits. */
   const uint64_t saved_va = q->bc250_progress_va;
   q->bc250_progress_va = 0;
   const unsigned slot_before = q->bc250_gather_index;
   const struct radeon_winsys_bo *cached_bo = q->bc250_gather[slot_before].bo;
   const uint64_t busy_before = ws->submit_stats.gather_busy;
   check(submit(ws, c, 3, cs3, 0, NULL, 0, NULL) == VK_SUCCESS, "multi-IB 3 GFX IBs without GPU progress succeeds");
   check(h.submit_blob.num_ibs == 3u && h.submit_blob.size == 40u + 3u * 32u &&
            h.submit_blob.ib[0].va_start == bo[0]->va && h.submit_blob.ib[2].va_start == bo[2]->va &&
            q->bc250_gather_index == slot_before && q->bc250_gather[slot_before].bo == cached_bo &&
            ws->submit_stats.gather_busy == busy_before,
         "multi-IB without GPU progress leaves gather slot index and BO untouched with 0 gather_busy");

   /* (c2) Exact 16-IB boundary without GPU progress fits natively (num_ibs == 16). */
   struct fake_cs fmany[16];
   struct ac_cmdbuf *cs16[16];
   for (unsigned i = 0; i < 16; i++)
      cs16[i] = fake_cs(&fmany[i], bo[i % 3], bo[i % 3]->va + (i / 3) * 128u, 16);
   check(submit(ws, c, 16, cs16, 0, NULL, 0, NULL) == VK_SUCCESS && h.submit_blob.num_ibs == 16u &&
            h.submit_blob.size == 40u + 16u * 32u && q->bc250_gather_index == slot_before,
         "16 user IBs without GPU progress fits natively in 16 BC2S entries without touching gather slots");
   q->bc250_progress_va = saved_va;
   retire(q->bc250_progress.handle, q->bc250_progress.wait_value);

   /* (d) Exact 15 user IBs + GPU progress fits in 1 native BC2S batch (num_ibs == 16);
    *     16 user IBs + GPU progress chunks into 2 native BC2S batches (16 user IBs, then 1 progress tail). */
   check(submit(ws, c, 15, cs16, 0, NULL, 0, NULL) == VK_SUCCESS && h.submit_blob.num_ibs == 16u &&
            h.submit_blob.size == 40u + 16u * 32u,
         "15 user IBs + GPU progress fits natively in exactly 16 BC2S entries");
   check(gpu_run(1) == 1 && fence_value(q->bc250_progress.handle) == q->bc250_progress.wait_value,
         "15+progress multi-IB advances GPU progress fence");
   mark = h.n_ev;
   check(submit(ws, c, 16, cs16, 0, NULL, 0, NULL) == VK_SUCCESS &&
            count_op(mark, BC250_HOST_SubmitCommand) == 2 && h.submit_blob.num_ibs == 1u,
         "16 user IBs + GPU progress (17 > 16) chunks cleanly into 2 native BC2S batches");
   check(gpu_run(1) == 1 && fence_value(q->bc250_progress.handle) == q->bc250_progress.wait_value,
         "16+progress multi-batch native multi-IB advances GPU progress fence");

   /* (e) Zero-length IB skipping, all-empty with/without GPU progress, and bc250_gather_copy / cap fallbacks. */
   struct fake_cs fe0, fe1, fe2;
   struct ac_cmdbuf *cs_skip[3] = {
      fake_cs(&fe0, bo[0], bo[0]->va, 16),
      fake_cs(&fe1, bo[1], bo[1]->va, 0),
      fake_cs(&fe2, bo[2], bo[2]->va, 24),
   };
   check(submit(ws, c, 3, cs_skip, 0, NULL, 0, NULL) == VK_SUCCESS && h.submit_blob.num_ibs == 3u &&
            h.submit_blob.ib[0].va_start == bo[0]->va && h.submit_blob.ib[1].va_start == bo[2]->va,
         "multi-IB skips zero-length IB and emits 2 user IBs + progress tail");
   gpu_run(1);

   struct ac_cmdbuf *cs_empty[1] = {fake_cs(&fe1, bo[1], bo[1]->va, 0)};
   check(submit(ws, c, 1, cs_empty, 0, NULL, 0, NULL) == VK_SUCCESS && h.submit_blob.num_ibs == 1u,
         "multi-IB all-empty with GPU progress emits 1 progress tail IB");
   check(gpu_run(1) == 1 && fence_value(q->bc250_progress.handle) == q->bc250_progress.wait_value,
         "all-empty multi-IB progress tail advances GPU progress fence");

   q->bc250_progress_va = 0;
   mark = h.n_ev;
   check(submit(ws, c, 1, cs_empty, 0, NULL, 0, NULL) == VK_ERROR_DEVICE_LOST &&
            count_op(mark, BC250_HOST_SubmitCommand) == 0,
         "multi-IB all-empty without GPU progress is refused without submitting");
   q->bc250_progress_va = saved_va;

   ws->bc250_gather_copy = true;
   check(submit(ws, c, 3, cs3, 0, NULL, 0, NULL) == VK_SUCCESS && h.submit_blob.num_ibs == 1u,
         "bc250_gather_copy forces legacy gather copy path (num_ibs == 1)");
   gpu_run(1);
   ws->bc250_gather_copy = false;

   ws->bc250_ib_dwords_cap = 1024;
   check(submit(ws, c, 3, cs3, 0, NULL, 0, NULL) == VK_SUCCESS && h.submit_blob.num_ibs == 1u,
         "bc250_ib_dwords_cap != 0 bypasses multi-IB fast path (num_ibs == 1)");
   gpu_run(1);
   ws->bc250_ib_dwords_cap = 0;

   /* (f) BD-506 markers (BC250_HOST_SubmitCommandEx) work on the native multi-IB path. */
   struct radv_wddm2_bo *hbo = radv_wddm2_bo(bo[0]);
   const bool saved_hist = hbo->is_history_buffer;
   const uint32_t saved_handle = hbo->base.handle;
   hbo->is_history_buffer = true;
   if (!hbo->base.handle)
      hbo->base.handle = 0x5061u;
   const uint64_t markers0 = ws->submit_stats.markers_submitted;
   uint32_t hist_seq = 7u;
   struct radv_winsys_submit_markers mk = {
      .history_bo = bo[0],
      .marker_log_type = 1u,
      .history_header_seq = &hist_seq,
   };
   struct radv_winsys_submit_info minfo = {
      .ip_type = AMD_IP_GFX,
      .cs_array = cs3,
      .cs_count = 3,
      .bc250_markers = &mk,
   };
   mark = h.n_ev;
   check(ws->base.cs_submit(c, &minfo, 0, NULL, 0, NULL) == VK_SUCCESS &&
            count_op(mark, BC250_HOST_SubmitCommandEx) == 1 && count_op(mark, BC250_HOST_SubmitCommand) == 0 &&
            h.submit_blob.num_ibs == 4u && ws->submit_stats.markers_submitted == markers0 + 1u,
         "multi-IB with BD-506 history buffer markers dispatches BC250_HOST_SubmitCommandEx with 4 BC2S entries");
   check(gpu_run(1) == 1 && fence_value(q->bc250_progress.handle) == q->bc250_progress.wait_value,
         "multi-IB SubmitCommandEx progress tail advances GPU progress fence");
   hbo->is_history_buffer = saved_hist;
   hbo->base.handle = saved_handle;

   /* (f2) Validation edge cases: oversize, NULL BO, zero VA, unaligned VA, under-range VA, out-of-bounds length. */
   struct fake_cs fbad;
   struct ac_cmdbuf *csbad[1];
   const struct {
      struct radeon_winsys_bo *b;
      uint64_t va;
      uint32_t cdw;
      const char *desc;
   } bad_cases[] = {
      {bo[0], bo[0]->va, 0x100000u, "oversize IB (>0xFFFFF dwords)"},
      {NULL, bo[0]->va, 16u, "NULL IB BO"},
      {bo[0], 0u, 16u, "zero IB VA"},
      {bo[0], bo[0]->va + 2u, 16u, "unaligned IB VA"},
      {bo[0], bo[0]->va - 4u, 16u, "IB VA below BO start"},
      {bo[0], bo[0]->va + bo[0]->size - 8u, 16u, "IB length past BO end"},
   };
   for (unsigned bi = 0; bi < ARRAY_SIZE(bad_cases); bi++) {
      csbad[0] = fake_cs(&fbad, bad_cases[bi].b, bad_cases[bi].va, bad_cases[bi].cdw);
      /* fake_cs stands a BO in for a stream that names none (BD-599); this case wants none. */
      fbad.ib.bo = bad_cases[bi].b;
      mark = h.n_ev;
      check(submit(ws, c, 1, csbad, 0, NULL, 0, NULL) == VK_ERROR_DEVICE_LOST &&
               count_op(mark, BC250_HOST_SubmitCommand) == 0,
            "multi-IB refuses %s without calling SubmitCommand", bad_cases[bi].desc);
   }

   for (unsigned i = 0; i < 3; i++)
      ws->base.buffer_destroy(&ws->base, bo[i]);
   retire(q->bc250_progress.handle, q->bc250_progress.wait_value);
   unbind(ws, c, cookie);
   ws->base.ctx_destroy(c);
   radv_wddm2_deferred_finish(ws);
   radv_wddm2_bo_pool_finish(ws);
   free(ws);

   /* (g) Compute queue multi-IB including chains_out: 1 SubmitCommand (no split!) with all IBs + GPU progress tail. */
   struct radv_wddm2_winsys *cws = make_compute_dgc_ws(false);
   h.gpu_va_mode = 1;
   cws->bc250_multi_ib_submit = true;
   struct radeon_winsys_ctx *cc = device_ctx(cws);
   struct radv_wddm2_queue *cq = compute(cc);
   watch(cq);
   struct radeon_winsys_bo *cbo[2];
   uint32_t *cmap[2];
   if (!pattern_bos(cws, 2, cbo, cmap)) {
      check(false, "two compute BOs for multi-IB test");
      return;
   }
   struct fake_cs cf0, cf1;
   struct ac_cmdbuf *ccs[2] = {
      fake_cs(&cf0, cbo[0], cbo[0]->va, 16),
      fake_cs(&cf1, cbo[1], cbo[1]->va, 24),
   };
   cf0.cs.ib_buffers[0].chains_out = true;
   const uint64_t splits0 = cws->submit_stats.splits;
   mark = h.n_ev;
   check(submit_ip(cws, cc, AMD_IP_COMPUTE, 2, ccs, 0, NULL, 0, NULL) == VK_SUCCESS,
         "compute multi-IB with chains_out succeeds");
   const unsigned cprog_slot = (cq->bc250_gather_index + cws->bc250_gather_slots - 1) % cws->bc250_gather_slots;
   check(cq->bc250_progress_va != 0 && count_op(mark, BC250_HOST_SubmitCommand) == 1 &&
            h.submit_blob.ip_type == BC250_IP_COMPUTE && h.submit_blob.num_ibs == 3u &&
            h.submit_blob.ib[0].va_start == cbo[0]->va && h.submit_blob.ib[1].va_start == cbo[1]->va &&
            h.submit_blob.ib[2].va_start == cq->bc250_gather[cprog_slot].bo->va &&
            is_progress_write((const uint32_t *)cq->bc250_gather[cprog_slot].map, cq->bc250_progress_va, 1) &&
            cws->submit_stats.splits == splits0,
         "compute multi-IB submits chains_out + second CS + GPU progress in 1 SubmitCommand with 0 splits");
   check(gpu_run(1) == 1 && fence_value(cq->bc250_progress.handle) == 1 && !h.rm_bad && !h.rm_not_last,
         "compute multi-IB progress tail executes on GPU and advances monitored fence");
   retire(cq->bc250_progress.handle, cq->bc250_progress.wait_value);
   compute_end(cws, cc, 2, cbo);
}

/* Perf Wave 2: release mode skips per-CS _mesa_set allocations and tracks WrittenPrimaries inline
 * across direct add_buffer, execute_secondary, cs_merge_buffers, reset, and multi-IB submission. */
static void
test_inline_written_primaries(void)
{
   clear_ib_env();
   clear_deferred_env();
   struct radv_wddm2_winsys *ws = make_ib_ws();
   ws->deferred.witness = false;
   ws->base.cs_add_buffer = NULL;
   ws->bc250_multi_ib_submit = true;

   struct ac_cmdbuf *primary_cs = ws->base.cs_create(&ws->base, AMD_IP_GFX, false);
   struct ac_cmdbuf *secondary_cs = ws->base.cs_create(&ws->base, AMD_IP_GFX, true);
   struct ac_cmdbuf *merge_cs = ws->base.cs_create(&ws->base, AMD_IP_GFX, false);
   check(primary_cs && secondary_cs && merge_cs, "release-mode CS created");
   check(((struct radv_wddm2_cs *)primary_cs)->buffers == NULL &&
            ((struct radv_wddm2_cs *)secondary_cs)->buffers == NULL,
         "release mode (witness=false) leaves cs->buffers NULL");

   struct radv_wddm2_bo normal_bo = {0};
   normal_bo.base.handle = 0x1111u;
   normal_bo.host_primary = false;

   struct radv_wddm2_bo p1 = {0}, p2 = {0}, p3 = {0};
   p1.base.handle = 0x5001u;
   p1.base.is_primary = true;
   p1.host_primary = true;
   p2.base.handle = 0x5002u;
   p2.base.is_primary = true;
   p2.host_primary = true;
   p3.base.handle = 0x5003u;
   p3.base.is_primary = true;
   p3.host_primary = true;
   p_atomic_set(&ws->host_primary_count, 3);

   radv_cs_add_buffer(&ws->base, primary_cs, &normal_bo.base);
   radv_cs_add_buffer(&ws->base, primary_cs, &p1.base);
   check(((struct radv_wddm2_cs *)primary_cs)->num_written_primaries == 0,
         "cs_add_buffer alone leaves inline written_primaries empty (BD-613)");

   ws->base.cs_mark_written_primary(primary_cs, &normal_bo.base);
   ws->base.cs_mark_written_primary(primary_cs, &p1.base);
   ws->base.cs_mark_written_primary(primary_cs, &p1.base); /* duplicate */
   check(((struct radv_wddm2_cs *)primary_cs)->num_written_primaries == 1 &&
            ((struct radv_wddm2_cs *)primary_cs)->written_primaries[0] == 0x5001u,
         "cs_mark_written_primary tracks host_primary inline and deduplicates");

   ws->base.cs_mark_written_primary(secondary_cs, &p2.base);
   secondary_cs->buf[secondary_cs->cdw++] = PKT3_NOP_PAD;
   check(ws->base.cs_finalize(secondary_cs) == VK_SUCCESS, "secondary finalized");
   ws->base.cs_execute_secondary(primary_cs, secondary_cs, true);
   check(((struct radv_wddm2_cs *)primary_cs)->num_written_primaries == 2 &&
            ((struct radv_wddm2_cs *)primary_cs)->written_primaries[1] == 0x5002u,
         "execute_secondary propagates inline written_primaries without cs->buffers");

   ws->base.cs_mark_written_primary(merge_cs, &p3.base);
   ws->base.cs_merge_buffers(primary_cs, merge_cs);
   check(((struct radv_wddm2_cs *)primary_cs)->num_written_primaries == 3 &&
            ((struct radv_wddm2_cs *)primary_cs)->written_primaries[2] == 0x5003u,
         "cs_merge_buffers propagates inline written_primaries without cs->buffers");

   primary_cs->buf[primary_cs->cdw++] = PKT3_NOP_PAD;
   check(ws->base.cs_finalize(primary_cs) == VK_SUCCESS, "primary finalized");

   struct radeon_winsys_ctx *ctx = new_ctx(ws);
   void *const cookie = (void *)(uintptr_t)0x9999;
   h.gpu_va_mode = 1;
   check(ctx != NULL, "ctx created");
   check(bind(ws, ctx, cookie) == VK_SUCCESS, "ctx bound");
   watch(gfx(ctx));

   h.submit_num_primaries = 0;
   memset(h.submit_primaries, 0, sizeof(h.submit_primaries));
   struct ac_cmdbuf *arr[1] = {primary_cs};
   check(submit_ip(ws, ctx, AMD_IP_GFX, 1, arr, 0, NULL, 0, NULL) == VK_SUCCESS,
         "multi-IB GFX submit with inline primaries succeeds");
   check(h.submit_num_primaries == 3 &&
            h.submit_primaries[0] == 0x5001u &&
            h.submit_primaries[1] == 0x5002u &&
            h.submit_primaries[2] == 0x5003u,
         "Submitted WrittenPrimaries received all 3 inline handles (%u: 0x%x 0x%x 0x%x)",
         h.submit_num_primaries, h.submit_primaries[0],
         h.submit_primaries[1], h.submit_primaries[2]);

   ws->base.cs_reset(primary_cs);
   check(((struct radv_wddm2_cs *)primary_cs)->num_written_primaries == 0,
         "cs_reset clears inline written_primaries");

   /* Cap at RADV_WDDM2_CS_MAX_PRIMARIES (16). */
   for (uint32_t k = 0; k < 20; k++) {
      struct radv_wddm2_bo pk = {0};
      pk.base.handle = 0x6000u + k;
      pk.base.is_primary = true;
      pk.host_primary = true;
      ws->base.cs_mark_written_primary(primary_cs, &pk.base);
   }
   check(((struct radv_wddm2_cs *)primary_cs)->num_written_primaries == RADV_WDDM2_CS_MAX_PRIMARIES,
         "inline written_primaries saturates cleanly at %u", RADV_WDDM2_CS_MAX_PRIMARIES);

   /* Perf Wave 2: GFX CHAIN=1 multi-chunk primary (cs_grow) + multi-chunk secondary (allow_ib2 true/false)
    * + inter-CS cs_chain(cb_a, cb_b) with cs->buffers == NULL, plus > 15 simultaneous-use multi-chunk GFX CSs
    * under bc250_gather_slots == 8 with continue_preamble_cs and R3 marker refusal. */
   ws->chain_ib = true;
   ws->gpu_info.can_chain_ib2 = true;
   ws->bc250_gather_slots = 8;

   struct ac_cmdbuf *gfx_a = ws->base.cs_create(&ws->base, AMD_IP_GFX, false);
   struct ac_cmdbuf *gfx_b = ws->base.cs_create(&ws->base, AMD_IP_GFX, false);
   struct ac_cmdbuf *sec_ib2 = ws->base.cs_create(&ws->base, AMD_IP_GFX, true);
   struct ac_cmdbuf *sec_copy = ws->base.cs_create(&ws->base, AMD_IP_GFX, true);
   check(gfx_a && gfx_b && sec_ib2 && sec_copy &&
            radv_winsys_cs(gfx_a)->chain_ib && radv_winsys_cs(sec_ib2)->chain_ib &&
            ((struct radv_wddm2_cs *)gfx_a)->buffers == NULL,
         "GFX CHAIN=1 creates chained primary/secondary CSs with cs->buffers == NULL");

   struct radv_wddm2_bo p_sec_ib2 = {0}, p_sec_copy = {0}, p_chain_b = {0};
   p_sec_ib2.base.handle = 0x7001u;
   p_sec_ib2.base.is_primary = true;
   p_sec_ib2.host_primary = true;
   p_sec_copy.base.handle = 0x7002u;
   p_sec_copy.base.is_primary = true;
   p_sec_copy.host_primary = true;
   p_chain_b.base.handle = 0x7003u;
   p_chain_b.base.is_primary = true;
   p_chain_b.host_primary = true;

   /* Multi-chunk secondary with allow_ib2 == true and multi-chunk secondary with allow_ib2 == false. */
   emit_nop_pads(sec_ib2, 8);
   ws->base.cs_grow(sec_ib2, 8);
   emit_nop_pads(sec_ib2, 8);
   ws->base.cs_mark_written_primary(sec_ib2, &p_sec_ib2.base);
   check(ws->base.cs_finalize(sec_ib2) == VK_SUCCESS && radv_winsys_cs(sec_ib2)->num_ib_buffers >= 2,
         "multi-chunk GFX CHAIN=1 secondary (allow_ib2=true) finalized");

   emit_nop_pads(sec_copy, 8);
   ws->base.cs_grow(sec_copy, 8);
   emit_nop_pads(sec_copy, 8);
   ws->base.cs_mark_written_primary(sec_copy, &p_sec_copy.base);
   check(ws->base.cs_finalize(sec_copy) == VK_SUCCESS && radv_winsys_cs(sec_copy)->num_ib_buffers >= 2,
         "multi-chunk GFX CHAIN=1 secondary (allow_ib2=false) finalized");

   emit_nop_pads(gfx_a, 8);
   ws->base.cs_grow(gfx_a, 8);
   emit_nop_pads(gfx_a, 8);
   ws->base.cs_execute_secondary(gfx_a, sec_ib2, true);
   ws->base.cs_execute_secondary(gfx_a, sec_copy, false);
   check(ws->base.cs_finalize(gfx_a) == VK_SUCCESS && radv_winsys_cs(gfx_a)->num_ib_buffers >= 2 &&
            radv_winsys_cs(gfx_a)->ib_buffers[0].chains_out,
         "multi-chunk GFX CHAIN=1 primary chains out across cs_grow");

   emit_nop_pads(gfx_b, 8);
   ws->base.cs_mark_written_primary(gfx_b, &p_chain_b.base);
   check(ws->base.cs_finalize(gfx_b) == VK_SUCCESS, "chained target gfx_b finalized");
   check(ws->base.cs_chain(gfx_a, gfx_b, false), "gfx_a chained to gfx_b");

   h.submit_num_primaries = 0;
   memset(h.submit_primaries, 0, sizeof(h.submit_primaries));
   struct ac_cmdbuf *chain_arr[1] = {gfx_a};
   check(submit_ip(ws, ctx, AMD_IP_GFX, 1, chain_arr, 0, NULL, 0, NULL) == VK_SUCCESS,
         "GFX CHAIN=1 multi-chunk + inter-CS chained submit succeeds");
   check(h.submit_num_primaries == 3 &&
            h.submit_primaries[0] == 0x7001u &&
            h.submit_primaries[1] == 0x7002u &&
            h.submit_primaries[2] == 0x7003u,
         "GFX CHAIN=1 WrittenPrimaries collects sec_ib2, sec_copy and chained_to gfx_b (%u)",
         h.submit_num_primaries);
   ws->base.cs_unchain(gfx_a);

   /* 20 simultaneous-use multi-chunk GFX CSs (> 15, chains_out == true) + continue_preamble + gpu_progress + markers
    * under bc250_gather_slots == 8: must batch natively into 2 BC2S submits without VK_ERROR_DEVICE_LOST! */
   struct ac_cmdbuf *sim20[20];
   for (unsigned s = 0; s < 20; s++) {
      sim20[s] = ws->base.cs_create(&ws->base, AMD_IP_GFX, false);
      emit_nop_pads(sim20[s], 8);
      ws->base.cs_grow(sim20[s], 8);
      emit_nop_pads(sim20[s], 8);
      if (s == 19)
         ws->base.cs_mark_written_primary(sim20[s], &p1.base);
      check(ws->base.cs_finalize(sim20[s]) == VK_SUCCESS && radv_winsys_cs(sim20[s])->ib_buffers[0].chains_out,
            "sim20[%u] multi-chunk GFX chains_out", s);
   }
   struct ac_cmdbuf *cont_pre = ws->base.cs_create(&ws->base, AMD_IP_GFX, false);
   emit_nop_pads(cont_pre, 8);
   check(ws->base.cs_finalize(cont_pre) == VK_SUCCESS, "continue_preamble finalized");

   uint32_t mb_seq = 1u;
   struct radv_winsys_submit_markers mb_mk = {
      .history_bo = NULL,
      .marker_log_type = 0u,
      .history_header_seq = &mb_seq,
   };
   struct radv_winsys_submit_info mb_info = {
      .ip_type = AMD_IP_GFX,
      .cs_array = sim20,
      .cs_count = 20,
      .continue_preamble_cs = &cont_pre,
      .continue_preamble_count = 1,
      .bc250_markers = &mb_mk,
   };
   /* (1) 20 simultaneous-use multi-chunk GFX CSs without continue_preamble -> exact 2 submits (16 + 5). */
   struct radv_winsys_submit_info mb2_info = {
      .ip_type = AMD_IP_GFX,
      .cs_array = sim20,
      .cs_count = 20,
      .bc250_markers = &mb_mk,
   };
   const uint64_t ref0 = ws->submit_stats.markers_refused;
   const unsigned mb2_mark = h.n_ev;
   h.submit_num_primaries = 0;
   memset(h.submit_primaries, 0, sizeof(h.submit_primaries));
   check(ws->base.cs_submit(ctx, &mb2_info, 0, NULL, 0, NULL) == VK_SUCCESS,
         "20 multi-chunk chains_out GFX CSs + gpu_progress succeeds under 8 gather slots");
   int mb2_first = -1, mb2_second = -1;
   const unsigned mb2_submits = two_submits(mb2_mark, &mb2_first, &mb2_second);
   /* Batch 0: 16 user IBs. Batch 1: 4 user IBs + 1 progress tail = 5 IBs.
    * Both batch 0 and the final batch carry WrittenPrimaries. */
   check(mb2_submits == 2 && h.submit_blob.num_ibs == 5u &&
            h.ev[mb2_first].primaries == 1 && h.ev[mb2_first].primary0 == 0x5001u &&
            h.ev[mb2_second].primaries == 1 && h.ev[mb2_second].primary0 == 0x5001u &&
            h.submit_num_primaries == 1 && h.submit_primaries[0] == 0x5001u &&
            ws->submit_stats.markers_refused == ref0 + 1u,
         "20-CS multi-IB batches into 2 submits (final=5 IBs, primaries on batch 0 and final, R3 marker refused)");

   /* (2) Same 20 CSs with continue_preamble (20 collected IBs, cont_pre only on batch_num > 0) ->
    * 2 submits (Batch 0: 16 user IBs; Batch 1: 1 cont_pre + 4 user IBs + 1 progress = 6 IBs). */
   const uint64_t ref1 = ws->submit_stats.markers_refused;
   const unsigned mb_mark = h.n_ev;
   h.submit_num_primaries = 0;
   memset(h.submit_primaries, 0, sizeof(h.submit_primaries));
   check(ws->base.cs_submit(ctx, &mb_info, 0, NULL, 0, NULL) == VK_SUCCESS,
         "20 multi-chunk chains_out GFX CSs + continue_preamble + gpu_progress succeeds under 8 gather slots");
   int mb_first = -1, mb_second = -1;
   const unsigned mb_submits = two_submits(mb_mark, &mb_first, &mb_second);
   const uint64_t cont_va = radv_winsys_cs(cont_pre)->ib_buffers[0].va;
   check(mb_submits == 2 && h.submit_blob.num_ibs == 6u && h.submit_blob.ib[0].va_start == cont_va &&
            h.ev[mb_first].primaries == 1 && h.ev[mb_first].primary0 == 0x5001u &&
            h.ev[mb_second].primaries == 1 && h.ev[mb_second].primary0 == 0x5001u &&
            h.submit_num_primaries == 1 && h.submit_primaries[0] == 0x5001u &&
            ws->submit_stats.markers_refused == ref1 + 1u,
         "20-CS + continue_preamble multi-IB batches into 2 submits (final=6 IBs starting with cont_pre, "
         "primaries on batch 0 and final, R3 refused)");

   /* (3) 34 multi-chunk chains_out GFX CSs -> 3 batches (16 + 16 + 3 with progress):
    * verify batch 0 and final batch (batch 2) carry WrittenPrimaries while middle batch 1 passes NULL,
    * plus negative control with no marked written primary (0/0/0). */
   struct ac_cmdbuf *sim34[34];
   for (unsigned s = 0; s < 34; s++) {
      sim34[s] = ws->base.cs_create(&ws->base, AMD_IP_GFX, false);
      emit_nop_pads(sim34[s], 8);
      ws->base.cs_grow(sim34[s], 8);
      emit_nop_pads(sim34[s], 8);
      check(ws->base.cs_finalize(sim34[s]) == VK_SUCCESS && radv_winsys_cs(sim34[s])->ib_buffers[0].chains_out,
            "sim34[%u] multi-chunk GFX chains_out", s);
   }
   struct radv_winsys_submit_info mb3_info = {
      .ip_type = AMD_IP_GFX,
      .cs_array = sim34,
      .cs_count = 34,
   };
   const unsigned mb3_neg_mark = h.n_ev;
   check(ws->base.cs_submit(ctx, &mb3_info, 0, NULL, 0, NULL) == VK_SUCCESS,
         "34-CS multi-IB negative control succeeds");
   int mb3_neg[3];
   const unsigned mb3_neg_submits = collect_submits(mb3_neg_mark, mb3_neg, 3);
   check(mb3_neg_submits == 3 && mb3_neg[0] >= 0 && mb3_neg[1] > mb3_neg[0] && mb3_neg[2] > mb3_neg[1] &&
            h.ev[mb3_neg[0]].primaries == 0 && h.ev[mb3_neg[1]].primaries == 0 && h.ev[mb3_neg[2]].primaries == 0,
         "34-CS 3-batch multi-IB negative control: 0 primaries on all 3 batches (%u/%u/%u)",
         mb3_neg[0] >= 0 ? h.ev[mb3_neg[0]].primaries : 0, mb3_neg[1] >= 0 ? h.ev[mb3_neg[1]].primaries : 0,
         mb3_neg[2] >= 0 ? h.ev[mb3_neg[2]].primaries : 0);

   ws->base.cs_mark_written_primary(sim34[33], &p1.base);
   const unsigned mb3_pos_mark = h.n_ev;
   check(ws->base.cs_submit(ctx, &mb3_info, 0, NULL, 0, NULL) == VK_SUCCESS,
         "34-CS multi-IB with written primary succeeds");
   int mb3_pos[3];
   const unsigned mb3_pos_submits = collect_submits(mb3_pos_mark, mb3_pos, 3);
   check(mb3_pos_submits == 3 && mb3_pos[0] >= 0 && mb3_pos[1] > mb3_pos[0] && mb3_pos[2] > mb3_pos[1] &&
            h.ev[mb3_pos[0]].primaries == 1 && h.ev[mb3_pos[0]].primary0 == 0x5001u &&
            h.ev[mb3_pos[1]].primaries == 0 && h.ev[mb3_pos[1]].primary0 == 0u &&
            h.ev[mb3_pos[2]].primaries == 1 && h.ev[mb3_pos[2]].primary0 == 0x5001u &&
            h.submit_blob.num_ibs == 3u,
         "34-CS 3-batch multi-IB: batch 0 and final batch 2 carry 0x5001, middle batch 1 passes none (%u/%u/%u)",
         mb3_pos[0] >= 0 ? h.ev[mb3_pos[0]].primaries : 0, mb3_pos[1] >= 0 ? h.ev[mb3_pos[1]].primaries : 0,
         mb3_pos[2] >= 0 ? h.ev[mb3_pos[2]].primaries : 0);

   check(ws->base.ctx_wait_idle(ctx, AMD_IP_GFX, 0), "queue idle");
   check(unbind(ws, ctx, cookie) == VK_SUCCESS, "ctx unbound");
   ws->base.ctx_destroy(ctx);
   for (unsigned s = 0; s < 34; s++)
      ws->base.cs_destroy(sim34[s]);
   ws->base.cs_destroy(cont_pre);
   for (unsigned s = 0; s < 20; s++)
      ws->base.cs_destroy(sim20[s]);
   ws->base.cs_destroy(sec_copy);
   ws->base.cs_destroy(sec_ib2);
   ws->base.cs_destroy(gfx_b);
   ws->base.cs_destroy(gfx_a);
   ws->base.cs_destroy(merge_cs);
   ws->base.cs_destroy(secondary_cs);
   ws->base.cs_destroy(primary_cs);
   p_atomic_set(&ws->host_primary_count, 0);
   contract();
}

/* Wave 8A + 8B: verify ac_info_has_32b_vram silicon classification, wait_is_signaled winsys hook
 * edge cases, and zero intra-submit continue_preamble_cs injection in single-batch multi-CS submits. */
static void
test_wave8_32b_vram_wait_and_preambles(void)
{
   struct radeon_info info = {0};
   info.family = CHIP_GFX1013;
   info.has_dedicated_vram = false;
   info.vram_type = AMD_VRAM_TYPE_UNKNOWN;
   check(ac_info_has_32b_vram(&info), "CHIP_GFX1013 with vram_type=UNKNOWN has 32B VRAM");

   memset(&info, 0, sizeof(info));
   info.family = CHIP_STRIX_HALO;
   check(ac_info_has_32b_vram(&info), "CHIP_STRIX_HALO has 32B VRAM");

   memset(&info, 0, sizeof(info));
   info.family = CHIP_NAVI21;
   info.has_dedicated_vram = true;
   check(ac_info_has_32b_vram(&info), "dedicated VRAM dGPU has 32B VRAM");

   const enum amd_vram_type fast_types[] = {
      AMD_VRAM_TYPE_GDDR6, AMD_VRAM_TYPE_HBM, AMD_VRAM_TYPE_HBM3E, AMD_VRAM_TYPE_HBM4
   };
   for (unsigned i = 0; i < ARRAY_SIZE(fast_types); i++) {
      memset(&info, 0, sizeof(info));
      info.family = CHIP_REMBRANDT;
      info.vram_type = fast_types[i];
      check(ac_info_has_32b_vram(&info), "APU with high-BW vram_type=%u has 32B VRAM", (unsigned)fast_types[i]);
   }

   const enum amd_vram_type ddr_types[] = {
      AMD_VRAM_TYPE_UNKNOWN, AMD_VRAM_TYPE_DDR4, AMD_VRAM_TYPE_DDR5, AMD_VRAM_TYPE_LPDDR5
   };
   for (unsigned i = 0; i < ARRAY_SIZE(ddr_types); i++) {
      memset(&info, 0, sizeof(info));
      info.family = CHIP_REMBRANDT;
      info.vram_type = ddr_types[i];
      check(!ac_info_has_32b_vram(&info), "DDR/LPDDR/UNKNOWN non-BC250 APU vram_type=%u is 64B", (unsigned)ddr_types[i]);
   }

   /* wait_is_signaled edge cases */
   clear_ib_env();
   clear_deferred_env();
   struct radv_wddm2_winsys *ws = make_ib_ws();
   check(ws->base.wait_is_signaled != NULL, "wddm2 winsys exports wait_is_signaled");
   uint64_t fence_val = 5u;
   struct vk_wddm2_monitored_fence mf = {0};
   mf.base.type = &vk_wddm2_monitored_fence_hosted_type;
   mf.value_map = &fence_val;
   struct vk_sync_wait w = { .sync = &mf.base, .wait_value = 5u };
   ws->bc250_drop_waits = true;

   check(!ws->base.wait_is_signaled(&ws->base, NULL), "wait_is_signaled(NULL) is false");
   struct vk_sync_wait w_null = { .sync = NULL, .wait_value = 0u };
   check(!ws->base.wait_is_signaled(&ws->base, &w_null), "wait_is_signaled(sync=NULL) is false");
   check(ws->base.wait_is_signaled(&ws->base, &w), "wait_is_signaled true when seen == wait_value");
   fence_val = 9u;
   check(ws->base.wait_is_signaled(&ws->base, &w), "wait_is_signaled true when seen > wait_value");
   fence_val = 4u;
   check(!ws->base.wait_is_signaled(&ws->base, &w), "wait_is_signaled false when seen < wait_value");
   fence_val = UINT64_MAX;
   check(!ws->base.wait_is_signaled(&ws->base, &w), "wait_is_signaled false on device-lost UINT64_MAX");
   fence_val = 9u;
   mf.value_map = NULL;
   check(!ws->base.wait_is_signaled(&ws->base, &w), "wait_is_signaled false when value_map is NULL");
   mf.value_map = &fence_val;
   ws->bc250_drop_waits = false;
   check(!ws->base.wait_is_signaled(&ws->base, &w), "wait_is_signaled false when bc250_drop_waits is false");
   ws->bc250_drop_waits = true;
   ws->bc250 = false;
   check(!ws->base.wait_is_signaled(&ws->base, &w), "wait_is_signaled false when ws->bc250 is false");
   ws->bc250 = true;
   struct vk_sync_type non_mf_type = {0};
   struct vk_sync non_mf_sync = { .type = &non_mf_type };
   struct vk_sync_wait w_other = { .sync = &non_mf_sync, .wait_value = 1u };
   check(!ws->base.wait_is_signaled(&ws->base, &w_other), "wait_is_signaled false for non-monitored-fence vk_sync");

   /* Single-batch multi-CS submit omits continue_preamble_cs completely. */
   ws->bc250_multi_ib_submit = true;
   ws->bc250_gather_copy = false;
   ws->bc250_ib_dwords_cap = 0;
   struct radeon_winsys_ctx *ctx = NULL;
   check(ws->base.ctx_create_bindable(&ws->base, RADEON_CTX_PRIORITY_MEDIUM, &ctx) == VK_SUCCESS, "bindable ctx");
   void *cookie = (void *)(uintptr_t)0x8810u;
   check(bind(ws, ctx, cookie) == VK_SUCCESS, "gfx ctx bound");

   struct ac_cmdbuf *init_pre = ws->base.cs_create(&ws->base, AMD_IP_GFX, false);
   struct ac_cmdbuf *cont_pre = ws->base.cs_create(&ws->base, AMD_IP_GFX, false);
   struct ac_cmdbuf *post_cs = ws->base.cs_create(&ws->base, AMD_IP_GFX, false);
   struct ac_cmdbuf *cbs[4];
   emit_nop_pads(init_pre, 8);
   emit_nop_pads(cont_pre, 8);
   emit_nop_pads(post_cs, 8);
   check(ws->base.cs_finalize(init_pre) == VK_SUCCESS && ws->base.cs_finalize(cont_pre) == VK_SUCCESS &&
            ws->base.cs_finalize(post_cs) == VK_SUCCESS,
         "wave8 preambles/postamble finalized");
   for (unsigned i = 0; i < 4; i++) {
      cbs[i] = ws->base.cs_create(&ws->base, AMD_IP_GFX, false);
      emit_nop_pads(cbs[i], 8);
      check(ws->base.cs_finalize(cbs[i]) == VK_SUCCESS, "wave8 cb[%u] finalized", i);
   }
   const struct radv_winsys_submit_info sinfo = {
      .ip_type = AMD_IP_GFX,
      .cs_count = 4,
      .cs_array = cbs,
      .initial_preamble_count = 1,
      .initial_preamble_cs = &init_pre,
      .continue_preamble_count = 1,
      .continue_preamble_cs = &cont_pre,
      .postamble_count = 1,
      .postamble_cs = &post_cs,
   };
   const unsigned mark = h.n_ev;
   check(ws->base.cs_submit(ctx, &sinfo, 0, NULL, 0, NULL) == VK_SUCCESS, "wave8 4-CS multi-IB submit succeeds");
   const unsigned submits = count_op(mark, BC250_HOST_SubmitCommand);
   const uint64_t init_va = radv_winsys_cs(init_pre)->ib_buffers[0].va;
   const uint64_t cont_va = radv_winsys_cs(cont_pre)->ib_buffers[0].va;
   const uint64_t post_va = radv_winsys_cs(post_cs)->ib_buffers[0].va;
   bool saw_cont = false;
   for (unsigned i = 0; i < h.submit_blob.num_ibs; i++) {
      if (h.submit_blob.ib[i].va_start == cont_va)
         saw_cont = true;
   }
   /* 1 init_pre + 4 user CBs + 1 postamble = 6 IBs (kernel-merged progress), 0 cont_pre! */
   check(submits == 1 && h.submit_blob.num_ibs == 6u && !saw_cont &&
            h.submit_blob.ib[0].va_start == init_va &&
            h.submit_blob.ib[1].va_start == radv_winsys_cs(cbs[0])->ib_buffers[0].va &&
            h.submit_blob.ib[4].va_start == radv_winsys_cs(cbs[3])->ib_buffers[0].va &&
            h.submit_blob.ib[5].va_start == post_va,
         "4-CS single-batch submit emits [init_pre, 4xCS, post] = 6 IBs with zero continue_preamble");

   /* Native multi-IB: (a) 16 user CSs + 1 postamble -> Batch 1 is postamble-only with zero continue_preamble;
    * (b) 15 1-IB CSs + 1 2-IB non-chained CS -> whole 2-IB CS moves cleanly to Batch 1 with cont_pre (never split mid-CS). */
   struct ac_cmdbuf *u16[16];
   for (unsigned i = 0; i < 16; i++) {
      u16[i] = ws->base.cs_create(&ws->base, AMD_IP_GFX, false);
      emit_nop_pads(u16[i], 8);
      check(ws->base.cs_finalize(u16[i]) == VK_SUCCESS, "u16[%u] finalized", i);
   }
   const struct radv_winsys_submit_info post_trail = {
      .ip_type = AMD_IP_GFX,
      .cs_count = 16,
      .cs_array = u16,
      .continue_preamble_count = 1,
      .continue_preamble_cs = &cont_pre,
      .postamble_count = 1,
      .postamble_cs = &post_cs,
   };
   const unsigned mark_pt = h.n_ev;
   check(ws->base.cs_submit(ctx, &post_trail, 0, NULL, 0, NULL) == VK_SUCCESS, "16 CS + postamble submits");
   check(count_op(mark_pt, BC250_HOST_SubmitCommand) == 2 && h.submit_blob.num_ibs == 1u &&
            h.submit_blob.ib[0].va_start == post_va,
         "postamble-only trailing multi-IB batch omits continue_preamble_cs");

   ws->chain_ib = false;
   struct ac_cmdbuf *two_chunk = ws->base.cs_create(&ws->base, AMD_IP_GFX, false);
   emit_nop_pads(two_chunk, 8);
   ws->base.cs_grow(two_chunk, 8);
   emit_nop_pads(two_chunk, 8);
   check(ws->base.cs_finalize(two_chunk) == VK_SUCCESS && radv_winsys_cs(two_chunk)->num_ib_buffers == 2,
         "2-chunk noibchaining CS finalized");
   ws->base.cs_destroy(u16[15]);
   u16[15] = two_chunk;
   const struct radv_winsys_submit_info whole_cs_info = {
      .ip_type = AMD_IP_GFX,
      .cs_count = 16,
      .cs_array = u16,
      .continue_preamble_count = 1,
      .continue_preamble_cs = &cont_pre,
   };
   const unsigned mark_wc = h.n_ev;
   check(ws->base.cs_submit(ctx, &whole_cs_info, 0, NULL, 0, NULL) == VK_SUCCESS, "15+2chunk submits");
   /* Batch 0: 15 1-IB CSs; Batch 1: [cont_pre, chunk0, chunk1] = 3 IBs (not split mid-CS!). */
   check(count_op(mark_wc, BC250_HOST_SubmitCommand) == 2 && h.submit_blob.num_ibs == 3u &&
            h.submit_blob.ib[0].va_start == cont_va &&
            h.submit_blob.ib[1].va_start == radv_winsys_cs(two_chunk)->ib_buffers[0].va &&
            h.submit_blob.ib[2].va_start == radv_winsys_cs(two_chunk)->ib_buffers[1].va,
         "multi-IB keeps 2-chunk noibchaining CS whole in Batch 1 with [cont_pre, c0, c1]");

   check(ws->base.ctx_wait_idle(ctx, AMD_IP_GFX, 0), "wave8 queue idle");
   check(unbind(ws, ctx, cookie) == VK_SUCCESS, "wave8 ctx unbound");
   ws->base.ctx_destroy(ctx);
   ws->base.cs_destroy(two_chunk);
   for (unsigned i = 0; i < 15; i++)
      ws->base.cs_destroy(u16[i]);
   for (unsigned i = 0; i < 4; i++)
      ws->base.cs_destroy(cbs[i]);
   ws->base.cs_destroy(post_cs);
   ws->base.cs_destroy(cont_pre);
   ws->base.cs_destroy(init_pre);
   contract();

   /* Legacy bc250_plan_parts coverage: (1) multi-CS Part 1 packs [cont_pre, cs1, cs2, post] with cont_pre
    * emitted ONCE (not before cs2), (2) empty-unit guard after split does not double-emit cont_pre,
    * (3) cont_valid == false refuses !unit_has_chain split cleanly. */
   {
      const unsigned big = 0x80000;
      struct radv_wddm2_winsys *sws = make_compute_ws();
      sws->bc250_multi_ib_submit = false;
      struct radeon_winsys_ctx *sc = device_ctx(sws);
      struct radeon_winsys_bo *sbo[4];
      const uint32_t *smap[4];
      smap[0] = big_pattern_bo(sws, big, 10, &sbo[0]);
      smap[1] = big_pattern_bo(sws, big, 11, &sbo[1]);
      smap[2] = big_pattern_bo(sws, 64, 12, &sbo[2]);
      smap[3] = big_pattern_bo(sws, 1024, 13, &sbo[3]);
      check(smap[0] && smap[1] && smap[2] && smap[3], "wave8 split BOs mapped");
      struct fake_cs f0, fempty, f1, f2, fi, fc, fp;
      struct ac_cmdbuf *cs0 = fake_cs(&f0, sbo[0], sbo[0]->va, big);
      struct ac_cmdbuf *cs_empty = fake_cs(&fempty, sbo[2], sbo[2]->va, 0);
      fempty.cs.num_ib_buffers = 0;
      struct ac_cmdbuf *cs1 = fake_cs(&f1, sbo[1], sbo[1]->va, big);
      struct ac_cmdbuf *cs2 = fake_cs(&f2, sbo[2], sbo[2]->va, 32);
      struct ac_cmdbuf *s_init = fake_cs(&fi, sbo[3], sbo[3]->va, 16);
      struct ac_cmdbuf *s_cont = fake_cs(&fc, sbo[3], sbo[3]->va + 256, 24);
      struct ac_cmdbuf *s_post = fake_cs(&fp, sbo[3], sbo[3]->va + 512, 8);
      struct ac_cmdbuf *sall[] = {cs0, cs_empty, cs1, cs2, s_init, s_cont, s_post};
      for (unsigned i = 0; i < ARRAY_SIZE(sall); i++)
         radv_winsys_cs(sall[i])->hw_ip = AMD_IP_COMPUTE;

      /* (1)+(2): [cs0 (0x80000), cs_empty (0 IBs), cs1 (0x80000), cs2 (32)] ->
       * Part 0 = [init(16), cs0(big), post(8)]; Part 1 = [cont(24), cs1(big), cs2(32), post(8)]. */
      struct ac_cmdbuf *arr4[4] = {cs0, cs_empty, cs1, cs2};
      const struct radv_winsys_submit_info sp_info = {
         .ip_type = AMD_IP_COMPUTE,
         .cs_count = 4,
         .cs_array = arr4,
         .initial_preamble_count = 1,
         .initial_preamble_cs = &s_init,
         .continue_preamble_count = 1,
         .continue_preamble_cs = &s_cont,
         .postamble_count = 1,
         .postamble_cs = &s_post,
      };
      const unsigned smark = h.n_ev;
      const VkResult sres = sws->base.cs_submit(sc, &sp_info, 0, NULL, 0, NULL);
      struct radv_wddm2_queue *sq = compute(sc);
      int p0_idx = -1, p1_idx = -1;
      const unsigned ssub = two_submits(smark, &p0_idx, &p1_idx);
      const uint32_t *sp0 = part_ib1(sq, p0_idx), *sp1 = part_ib1(sq, p1_idx);
      check(sres == VK_SUCCESS && ssub == 2 && sp0 && sp1 &&
               h.ev[p0_idx].bytes == (16u + big + 8u) * 4u &&
               h.ev[p1_idx].bytes == (24u + big + 32u + 8u) * 4u &&
               !memcmp(sp1, smap[3] + 64, 24u * 4u) &&
               !memcmp(sp1 + 24, smap[1], big * 4u) &&
               !memcmp(sp1 + 24 + big, smap[2], 32u * 4u) &&
               !memcmp(sp1 + 24 + big + 32, smap[3] + 128, 8u * 4u),
            "bc250_plan_parts skips empty unit and packs Part 1=[cont, cs1, cs2, post] with single cont_pre");

      /* (3): cont_valid == false (chains_out on continue_preamble) refuses !unit_has_chain split cleanly. */
      fc.cs.ib_buffers[0].chains_out = true;
      const uint64_t ref_before = sws->submit_stats.split_refused;
      const VkResult sref = sws->base.cs_submit(sc, &sp_info, 0, NULL, 0, NULL);
      check(sref != VK_SUCCESS && sws->submit_stats.split_refused == ref_before + 1u,
            "bc250_plan_parts refuses invalid continue_preamble (chains_out) on !unit_has_chain split");

      compute_end(sws, sc, 4, sbo);
   }
}

static struct {
   void (*real_dump)(struct ac_cmdbuf *cs, FILE *file, const int *trace_ids, int trace_id_count,
                     enum radv_cs_dump_type type);
   FILE *capture;
   unsigned calls;
   enum radv_cs_dump_type types[16];
   enum amd_ip_type ips[16];
   struct ac_cmdbuf *cs_ptrs[16];
   bool all_stderr;
} dump_spy;

static void
spy_cs_dump(struct ac_cmdbuf *cs, FILE *file, const int *trace_ids, int trace_id_count,
            enum radv_cs_dump_type type)
{
   if (file != stderr)
      dump_spy.all_stderr = false;
   if (dump_spy.calls < ARRAY_SIZE(dump_spy.types)) {
      dump_spy.types[dump_spy.calls] = type;
      dump_spy.ips[dump_spy.calls] = radv_winsys_cs(cs)->hw_ip;
      dump_spy.cs_ptrs[dump_spy.calls] = cs;
   }
   dump_spy.calls++;
   if (dump_spy.real_dump)
      dump_spy.real_dump(cs, dump_spy.capture ? dump_spy.capture : file, trace_ids, trace_id_count, type);
}

static FILE *
open_capture_file(char *path_out, size_t path_cap)
{
   const char *tmp = getenv("TEMP");
   if (!tmp || !tmp[0])
      tmp = getenv("TMP");
   if (!tmp || !tmp[0])
      tmp = ".";
   snprintf(path_out, path_cap, "%s\\radv_bc250_dump_ibs_%lu.txt", tmp, (unsigned long)GetCurrentProcessId());
   return fopen(path_out, "w+b");
}

static char *
read_capture_file(FILE *f)
{
   if (!f)
      return NULL;
   fflush(f);
   fseek(f, 0, SEEK_END);
   long sz = ftell(f);
   if (sz < 0)
      return NULL;
   fseek(f, 0, SEEK_SET);
   char *buf = malloc((size_t)sz + 1u);
   if (!buf)
      return NULL;
   size_t got = sz > 0 ? fread(buf, 1, (size_t)sz, f) : 0;
   buf[got] = '\0';
   return buf;
}

static void
emit_gfx10_sh_reg(struct ac_cmdbuf *cs, uint32_t reg, uint32_t val)
{
   cs->reserved_dw = MAX2(cs->reserved_dw, cs->cdw + 3u + 64u);
   cs->buf[cs->cdw++] = PKT3(PKT3_SET_SH_REG, 1, 0);
   cs->buf[cs->cdw++] = (reg - SI_SH_REG_OFFSET) >> 2;
   cs->buf[cs->cdw++] = val;
}

static void
emit_gfx10_uconfig_reg(struct ac_cmdbuf *cs, uint32_t reg, uint32_t val)
{
   cs->reserved_dw = MAX2(cs->reserved_dw, cs->cdw + 3u + 64u);
   cs->buf[cs->cdw++] = PKT3(PKT3_SET_UCONFIG_REG, 1, 0);
   cs->buf[cs->cdw++] = (reg - CIK_UCONFIG_REG_OFFSET) >> 2;
   cs->buf[cs->cdw++] = val;
}

static void
emit_gfx10_reg_writes(struct ac_cmdbuf *cs)
{
   cs->reserved_dw = MAX2(cs->reserved_dw, cs->cdw + 9u + 64u);
   /* R_00B21C_SPI_SHADER_PGM_RSRC3_GS, R_00B204_SPI_SHADER_PGM_RSRC4_GS, R_030980_GE_PC_ALLOC. */
   emit_gfx10_sh_reg(cs, R_00B21C_SPI_SHADER_PGM_RSRC3_GS, 0x003f0fffu);
   emit_gfx10_sh_reg(cs, R_00B204_SPI_SHADER_PGM_RSRC4_GS, 0x00001234u);
   emit_gfx10_uconfig_reg(cs, R_030980_GE_PC_ALLOC, 0x0001007fu);
}

/* Verify RADV_DEBUG=dumpibs (ws->dump_ibs -> ws->base.cs_dump -> ac_parse_ib) on the BC-250 native
 * submit path: zero dump calls when dump_ibs is false; decoded GFX10 PM4 register writes for
 * preamble/main/postamble, inter-CS cs_chain(cb0, cb1), real 2-CS gather fallback, COMPUTE, and
 * gang submit (prepare/dump order GFX -> ACE vs kernel commit order ACE -> GFX) when true. */
static void
test_bc250_dump_ibs(void)
{
   clear_ib_env();
   clear_deferred_env();
   struct radv_wddm2_winsys *ws = make_ib_ws();
   ws->gpu_info.gfx_level = GFX10;
   ws->gpu_info.family = CHIP_GFX1013;
   ws->bc250_multi_ib_submit = true;
   ws->bc250_gather_copy = false;
   ws->bc250_ib_dwords_cap = 0;
   ws->chain_ib = true;

   check(ws->base.cs_dump != NULL, "wddm2 winsys wires cs_dump");
   char cap_path[MAX_PATH];
   memset(&dump_spy, 0, sizeof(dump_spy));
   dump_spy.real_dump = ws->base.cs_dump;
   dump_spy.all_stderr = true;
   ws->base.cs_dump = spy_cs_dump;

   struct radeon_winsys_ctx *ctx = NULL;
   check(ws->base.ctx_create_bindable(&ws->base, RADEON_CTX_PRIORITY_MEDIUM, &ctx) == VK_SUCCESS, "bindable ctx");
   void *cookie = (void *)(uintptr_t)0x9100u;
   check(bind(ws, ctx, cookie) == VK_SUCCESS, "gfx ctx bound");

   struct ac_cmdbuf *pre_cs = ws->base.cs_create(&ws->base, AMD_IP_GFX, false);
   struct ac_cmdbuf *main_cs = ws->base.cs_create(&ws->base, AMD_IP_GFX, false);
   struct ac_cmdbuf *post_cs = ws->base.cs_create(&ws->base, AMD_IP_GFX, false);
   emit_nop_pads(pre_cs, 8);
   emit_gfx10_reg_writes(main_cs);
   emit_nop_pads(post_cs, 8);
   check(ws->base.cs_finalize(pre_cs) == VK_SUCCESS && ws->base.cs_finalize(main_cs) == VK_SUCCESS &&
            ws->base.cs_finalize(post_cs) == VK_SUCCESS,
         "gfx preamble/main/postamble finalized");

   const struct radv_winsys_submit_info sinfo = {
      .ip_type = AMD_IP_GFX,
      .cs_count = 1,
      .cs_array = &main_cs,
      .initial_preamble_count = 1,
      .initial_preamble_cs = &pre_cs,
      .postamble_count = 1,
      .postamble_cs = &post_cs,
   };

   /* 1. Negative control: ws->dump_ibs == false produces 0 cs_dump calls. */
   ws->dump_ibs = false;
   dump_spy.calls = 0;
   dump_spy.all_stderr = true;
   dump_spy.capture = NULL;
   check(ws->base.cs_submit(ctx, &sinfo, 0, NULL, 0, NULL) == VK_SUCCESS, "gfx submit with dump_ibs=false");
   check(dump_spy.calls == 0, "dump_ibs=false produces 0 cs_dump calls (got %u)", dump_spy.calls);

   /* 2. Positive control: ws->dump_ibs == true dumps preamble, main, postamble and decodes GFX10 PM4 regs. */
   ws->dump_ibs = true;
   dump_spy.calls = 0;
   dump_spy.all_stderr = true;
   dump_spy.capture = open_capture_file(cap_path, sizeof(cap_path));
   check(dump_spy.capture != NULL, "capture temp file opened");
   check(ws->base.cs_submit(ctx, &sinfo, 0, NULL, 0, NULL) == VK_SUCCESS, "gfx submit with dump_ibs=true");
   check(dump_spy.calls == 3 && dump_spy.all_stderr &&
            dump_spy.types[0] == RADV_CS_DUMP_TYPE_PREAMBLE_IBS &&
            dump_spy.types[1] == RADV_CS_DUMP_TYPE_MAIN_IBS &&
            dump_spy.types[2] == RADV_CS_DUMP_TYPE_POSTAMBLE_IBS &&
            dump_spy.ips[0] == AMD_IP_GFX && dump_spy.ips[1] == AMD_IP_GFX && dump_spy.ips[2] == AMD_IP_GFX,
         "dump_ibs=true invokes cs_dump for preamble, main, postamble on GFX to stderr (calls=%u)", dump_spy.calls);
   char *text = read_capture_file(dump_spy.capture);
   if (dump_spy.capture) {
      fclose(dump_spy.capture);
      dump_spy.capture = NULL;
      remove(cap_path);
   }
   check(text != NULL &&
            strstr(text, "Preamble IB begin - GFX") != NULL &&
            strstr(text, "Main IB begin - GFX") != NULL &&
            strstr(text, "Postamble IB begin - GFX") != NULL &&
            strstr(text, "SPI_SHADER_PGM_RSRC3_GS") != NULL &&
            strstr(text, "SPI_SHADER_PGM_RSRC4_GS") != NULL &&
            strstr(text, "GE_PC_ALLOC") != NULL,
         "ac_parse_ib decodes GFX10 preamble/main/postamble and SH/UCONFIG register writes");
   free(text);

   /* 2b. Inter-CS chaining (cs_chain(cb0, cb1)): radv_wddm2_get_cpu_addr must walk chained_to so
    * ac_parse_ib follows PKT3_INDIRECT_BUFFER CHAIN=1 into cb1 even when global_bo_list is empty. */
   struct ac_cmdbuf *cb0 = ws->base.cs_create(&ws->base, AMD_IP_GFX, false);
   struct ac_cmdbuf *cb1 = ws->base.cs_create(&ws->base, AMD_IP_GFX, false);
   emit_gfx10_sh_reg(cb0, R_00B21C_SPI_SHADER_PGM_RSRC3_GS, 0x003f0aaau);
   emit_gfx10_uconfig_reg(cb1, R_030980_GE_PC_ALLOC, 0x00010055u);
   check(ws->base.cs_finalize(cb0) == VK_SUCCESS && ws->base.cs_finalize(cb1) == VK_SUCCESS &&
            radv_winsys_cs(cb0)->chain_ib && radv_winsys_cs(cb1)->chain_ib && !ws->global_bo_list.count,
         "chained cb0/cb1 finalized with chain_ib=true and empty global_bo_list");
   check(ws->base.cs_chain(cb0, cb1, false) && radv_winsys_cs(cb0)->chained_to == radv_winsys_cs(cb1),
         "cs_chain(cb0, cb1) chains cb0 to cb1");
   const struct radv_winsys_submit_info chain_info = {
      .ip_type = AMD_IP_GFX,
      .cs_count = 1,
      .cs_array = &cb0,
   };
   dump_spy.calls = 0;
   dump_spy.all_stderr = true;
   dump_spy.capture = open_capture_file(cap_path, sizeof(cap_path));
   check(dump_spy.capture != NULL, "chain capture temp file opened");
   check(ws->base.cs_submit(ctx, &chain_info, 0, NULL, 0, NULL) == VK_SUCCESS,
         "chained gfx submit with dump_ibs=true");
   check(dump_spy.calls == 1 && dump_spy.all_stderr &&
            dump_spy.types[0] == RADV_CS_DUMP_TYPE_MAIN_IBS && dump_spy.ips[0] == AMD_IP_GFX &&
            dump_spy.cs_ptrs[0] == cb0,
         "chained submit invokes cs_dump once for head cb0 (calls=%u)", dump_spy.calls);
   text = read_capture_file(dump_spy.capture);
   if (dump_spy.capture) {
      fclose(dump_spy.capture);
      dump_spy.capture = NULL;
      remove(cap_path);
   }
   {
      const char *r0 = text ? strstr(text, "SPI_SHADER_PGM_RSRC3_GS") : NULL;
      const char *r1 = text ? strstr(text, "GE_PC_ALLOC") : NULL;
      check(r0 != NULL && r1 != NULL && r0 < r1,
            "cs_chain(cb0, cb1) dump follows CHAIN=1 and decodes cb0 then cb1 registers in order");
   }
   free(text);

   /* 3. Non-chained CSs on real gather fallback path (bc250_multi_ib_submit=false, chain_ib=false):
    * submit two non-empty CSs (n == 2 -> prep->direct == false) so bc250_prepare_submit builds a
    * real gather IB1 (last_ib1(q) != NULL), and verify both CS identities and dump order. */
   ws->bc250_multi_ib_submit = false;
   ws->chain_ib = false;
   struct ac_cmdbuf *nc_cs0 = ws->base.cs_create(&ws->base, AMD_IP_GFX, false);
   struct ac_cmdbuf *nc_cs1 = ws->base.cs_create(&ws->base, AMD_IP_GFX, false);
   emit_gfx10_sh_reg(nc_cs0, R_00B21C_SPI_SHADER_PGM_RSRC3_GS, 0x003f0111u);
   emit_gfx10_uconfig_reg(nc_cs1, R_030980_GE_PC_ALLOC, 0x00010022u);
   check(ws->base.cs_finalize(nc_cs0) == VK_SUCCESS && ws->base.cs_finalize(nc_cs1) == VK_SUCCESS &&
            !radv_winsys_cs(nc_cs0)->chain_ib && !radv_winsys_cs(nc_cs1)->chain_ib,
         "two non-chained gfx CSs finalized");
   struct ac_cmdbuf *nc_arr[2] = {nc_cs0, nc_cs1};
   const struct radv_winsys_submit_info nc_info = {
      .ip_type = AMD_IP_GFX,
      .cs_count = 2,
      .cs_array = nc_arr,
   };
   dump_spy.calls = 0;
   dump_spy.all_stderr = true;
   dump_spy.capture = open_capture_file(cap_path, sizeof(cap_path));
   check(dump_spy.capture != NULL, "gather capture temp file opened");
   check(ws->base.cs_submit(ctx, &nc_info, 0, NULL, 0, NULL) == VK_SUCCESS,
         "gather gfx submit (2 CSs) with dump_ibs=true");
   check(last_ib1(gfx(ctx)) != NULL,
         "2-CS non-chained submit builds a real gather IB1 (not direct path)");
   check(dump_spy.calls == 2 && dump_spy.all_stderr &&
            dump_spy.types[0] == RADV_CS_DUMP_TYPE_MAIN_IBS && dump_spy.ips[0] == AMD_IP_GFX &&
            dump_spy.cs_ptrs[0] == nc_cs0 &&
            dump_spy.types[1] == RADV_CS_DUMP_TYPE_MAIN_IBS && dump_spy.ips[1] == AMD_IP_GFX &&
            dump_spy.cs_ptrs[1] == nc_cs1,
         "gather path dump_ibs=true invokes cs_dump for nc_cs0 then nc_cs1 on GFX (calls=%u)", dump_spy.calls);
   text = read_capture_file(dump_spy.capture);
   if (dump_spy.capture) {
      fclose(dump_spy.capture);
      dump_spy.capture = NULL;
      remove(cap_path);
   }
   {
      const char *hdr0 = text ? strstr(text, "Main IB begin - GFX") : NULL;
      const char *hdr1 = hdr0 ? strstr(hdr0 + 1, "Main IB begin - GFX") : NULL;
      const char *r0 = text ? strstr(text, "SPI_SHADER_PGM_RSRC3_GS") : NULL;
      const char *r1 = text ? strstr(text, "GE_PC_ALLOC") : NULL;
      check(hdr0 != NULL && r0 != NULL && hdr1 != NULL && r1 != NULL &&
               hdr0 < r0 && r0 < hdr1 && hdr1 < r1,
            "gather path dumps nc_cs0 (RSRC3_GS) then nc_cs1 (GE_PC_ALLOC) in order");
   }
   free(text);

   check(ws->base.ctx_wait_idle(ctx, AMD_IP_GFX, 0), "gfx queue idle");
   ws->base.cs_unchain(cb0);
   check(unbind(ws, ctx, cookie) == VK_SUCCESS, "gfx ctx unbound");
   ws->base.ctx_destroy(ctx);
   ws->base.cs_destroy(nc_cs1);
   ws->base.cs_destroy(nc_cs0);
   ws->base.cs_destroy(cb1);
   ws->base.cs_destroy(cb0);
   ws->base.cs_destroy(post_cs);
   ws->base.cs_destroy(main_cs);
   ws->base.cs_destroy(pre_cs);
   contract();

   /* 4. COMPUTE queue submit: dump_ibs=false -> 0 calls; dump_ibs=true -> decoded COMPUTE IB. */
   struct radv_wddm2_winsys *cws = make_compute_ws();
   cws->gpu_info.gfx_level = GFX10;
   cws->gpu_info.family = CHIP_GFX1013;
   memset(&dump_spy, 0, sizeof(dump_spy));
   dump_spy.real_dump = cws->base.cs_dump;
   dump_spy.all_stderr = true;
   cws->base.cs_dump = spy_cs_dump;

   struct radeon_winsys_ctx *cctx = device_ctx(cws);
   struct ac_cmdbuf *comp_cs = cws->base.cs_create(&cws->base, AMD_IP_COMPUTE, false);
   emit_nop_pads(comp_cs, 8);
   check(cws->base.cs_finalize(comp_cs) == VK_SUCCESS, "compute CS finalized");
   const struct radv_winsys_submit_info cinfo = {
      .ip_type = AMD_IP_COMPUTE,
      .cs_count = 1,
      .cs_array = &comp_cs,
   };

   cws->dump_ibs = false;
   dump_spy.calls = 0;
   check(cws->base.cs_submit(cctx, &cinfo, 0, NULL, 0, NULL) == VK_SUCCESS, "compute submit with dump_ibs=false");
   check(dump_spy.calls == 0, "compute dump_ibs=false produces 0 cs_dump calls (got %u)", dump_spy.calls);

   cws->dump_ibs = true;
   dump_spy.calls = 0;
   dump_spy.all_stderr = true;
   dump_spy.capture = open_capture_file(cap_path, sizeof(cap_path));
   check(cws->base.cs_submit(cctx, &cinfo, 0, NULL, 0, NULL) == VK_SUCCESS, "compute submit with dump_ibs=true");
   check(dump_spy.calls == 1 && dump_spy.all_stderr &&
            dump_spy.types[0] == RADV_CS_DUMP_TYPE_MAIN_IBS && dump_spy.ips[0] == AMD_IP_COMPUTE,
         "compute dump_ibs=true invokes cs_dump once for COMPUTE (calls=%u)", dump_spy.calls);
   text = read_capture_file(dump_spy.capture);
   if (dump_spy.capture) {
      fclose(dump_spy.capture);
      dump_spy.capture = NULL;
      remove(cap_path);
   }
   check(text != NULL && strstr(text, "Main IB begin - COMPUTE") != NULL,
         "ac_parse_ib decodes COMPUTE IB header");
   free(text);

   /* 5. Gang submit (GFX + ACE): dump emits source CSs in prepare order (GFX -> ACE), while Phase 2
    * commits rings to the kernel in ACE -> GFX order. */
   struct ac_cmdbuf *gang_gfx = cws->base.cs_create(&cws->base, AMD_IP_GFX, false);
   emit_gfx10_reg_writes(gang_gfx);
   check(cws->base.cs_finalize(gang_gfx) == VK_SUCCESS, "gang gfx CS finalized");
   struct ac_cmdbuf *gang_arr[2] = {comp_cs, gang_gfx};
   const struct radv_winsys_submit_info gang_info = {
      .ip_type = AMD_IP_GFX,
      .is_gang = true,
      .cs_count = 2,
      .cs_array = gang_arr,
   };
   const unsigned gang_mark = h.n_ev;
   dump_spy.calls = 0;
   dump_spy.all_stderr = true;
   dump_spy.capture = open_capture_file(cap_path, sizeof(cap_path));
   check(dump_spy.capture != NULL, "gang capture temp file opened");
   check(cws->base.cs_submit(cctx, &gang_info, 0, NULL, 0, NULL) == VK_SUCCESS, "gang submit with dump_ibs=true");
   check(dump_spy.calls == 2 && dump_spy.all_stderr &&
            dump_spy.types[0] == RADV_CS_DUMP_TYPE_MAIN_IBS && dump_spy.ips[0] == AMD_IP_GFX &&
            dump_spy.cs_ptrs[0] == gang_gfx &&
            dump_spy.types[1] == RADV_CS_DUMP_TYPE_MAIN_IBS && dump_spy.ips[1] == AMD_IP_COMPUTE &&
            dump_spy.cs_ptrs[1] == comp_cs,
         "gang dump_ibs=true dumps source CSs in prepare order GFX -> ACE (calls=%u)", dump_spy.calls);
   {
      int k0 = -1, k1 = -1;
      const unsigned k_submits = two_submits(gang_mark, &k0, &k1);
      const uint32_t ace_ctx_h = radv_wddm2_ctx(cctx)->ace_queue.context_h;
      const uint32_t gfx_ctx_h = gfx(cctx)->context_h;
      check(k_submits == 2 && k0 >= 0 && k1 > k0 && ace_ctx_h != 0 && gfx_ctx_h != 0 &&
               ace_ctx_h != gfx_ctx_h && h.ev[k0].context == ace_ctx_h && h.ev[k1].context == gfx_ctx_h,
            "gang kernel commit order is ACE (0x%x) -> GFX (0x%x), opposite of prepare/dump order",
            ace_ctx_h, gfx_ctx_h);
   }
   text = read_capture_file(dump_spy.capture);
   if (dump_spy.capture) {
      fclose(dump_spy.capture);
      dump_spy.capture = NULL;
      remove(cap_path);
   }
   {
      const char *gfx_hdr = text ? strstr(text, "Main IB begin - GFX") : NULL;
      const char *ace_hdr = text ? strstr(text, "Main IB begin - COMPUTE") : NULL;
      check(gfx_hdr != NULL && ace_hdr != NULL && gfx_hdr < ace_hdr &&
               strstr(text, "SPI_SHADER_PGM_RSRC3_GS") != NULL,
            "gang submit decodes GFX then COMPUTE source CSs in prepare order");
   }
   free(text);

   check(cws->base.ctx_wait_idle(cctx, AMD_IP_GFX, 0), "gang gfx queue idle");
   check(cws->base.ctx_wait_idle(cctx, AMD_IP_COMPUTE, 0), "compute queue idle");
   if (radv_wddm2_ctx(cctx)->ace_queue.bc250_progress.value_map)
      *radv_wddm2_ctx(cctx)->ace_queue.bc250_progress.value_map =
         radv_wddm2_ctx(cctx)->ace_queue.bc250_progress.wait_value;
   cws->base.cs_destroy(gang_gfx);
   cws->base.cs_destroy(comp_cs);
   compute_end(cws, cctx, 0, NULL);
}

static void
test_sw_vrs_secondary_patched_and_rebase(void)
{
   clear_ib_env();
   clear_deferred_env();
   struct radv_wddm2_winsys *ws = make_ib_ws();
   ws->deferred.witness = false;
   ws->base.cs_add_buffer = NULL;
   ws->bc250_multi_ib_submit = true;

   const uint32_t sh_reg = (R_00B030_SPI_SHADER_USER_DATA_PS_0 + 8 * 4 - SI_SH_REG_OFFSET) >> 2;
   const uint32_t old_va0 = 0x10000040u;
   const uint32_t old_va1 = 0x10000080u;

   /* Build a 2-IB secondary CS with a PKT3_SET_SH_REG in IB 0 and another after cs_grow in IB 1. */
   struct ac_cmdbuf *child = ws->base.cs_create(&ws->base, AMD_IP_GFX, true);
   check(child != NULL, "child CS created");
   check(ws->base.cs_current_ib_index(child) == 0, "child starts at ib_idx 0");

   child->reserved_dw = child->cdw + 4;
   child->buf[child->cdw++] = PKT3_NOP_PAD;
   child->buf[child->cdw++] = PKT3(PKT3_SET_SH_REG, 1, 0);
   child->buf[child->cdw++] = sh_reg;
   const uint32_t dw0 = child->cdw;
   child->buf[child->cdw++] = old_va0;

   /* Force cs_grow so the second packet lands in IB 1. */
   ws->base.cs_grow(child, 16);
   check(ws->base.cs_current_ib_index(child) == 1, "child advanced to ib_idx 1 after cs_grow");
   child->reserved_dw = child->cdw + 4;
   child->buf[child->cdw++] = PKT3_NOP_PAD;
   child->buf[child->cdw++] = PKT3(PKT3_SET_SH_REG, 1, 0);
   child->buf[child->cdw++] = sh_reg;
   const uint32_t dw1 = child->cdw;
   child->buf[child->cdw++] = old_va1;

   struct radv_wddm2_bo pri_bo = {0};
   pri_bo.base.handle = 0x7701u;
   pri_bo.base.is_primary = true;
   pri_bo.host_primary = true;
   ws->base.cs_mark_written_primary(child, &pri_bo.base);

   check(ws->base.cs_finalize(child) == VK_SUCCESS, "child finalized");
   struct radv_winsys_cs *wcs_child = radv_winsys_cs(child);
   check(wcs_child->num_ib_buffers == 2, "child has 2 finalized IBs (%u)", wcs_child->num_ib_buffers);

   /* Snapshot both child IBs before any execution to prove immutability (SIMULTANEOUS_USE). */
   const uint32_t ib0_bytes = wcs_child->ib_buffers[0].cdw * 4u;
   const uint32_t ib1_bytes = wcs_child->ib_buffers[1].cdw * 4u;
   uint8_t *snap0 = malloc(ib0_bytes);
   uint8_t *snap1 = malloc(ib1_bytes);
   check(snap0 && snap1, "child IB snapshots allocated");
   memcpy(snap0, radv_buffer_map(&ws->base, wcs_child->ib_buffers[0].bo), ib0_bytes);
   memcpy(snap1, radv_buffer_map(&ws->base, wcs_child->ib_buffers[1].bo), ib1_bytes);

   /* 1. Patch into Primary 1 while forcing Primary 1 cs_grow mid-copy, and verify written_primaries merge. */
   struct ac_cmdbuf *pri1 = ws->base.cs_create(&ws->base, AMD_IP_GFX, false);
   check(pri1 != NULL, "pri1 created");
   const uint32_t c0_copy_dw = wcs_child->ib_buffers[0].cdw - (wcs_child->chain_ib ? 4u : 0u);
   const uint32_t fill_dw = pri1->max_dw - c0_copy_dw;
   pri1->reserved_dw = fill_dw;
   for (uint32_t i = 0; i < fill_dw; i++)
      pri1->buf[pri1->cdw++] = PKT3_NOP_PAD;

   struct radv_winsys_cs_patch p_a[2] = {
      {.ib_idx = 0, .dw_offset = dw0, .sh_reg_offset = sh_reg, .expected_old = old_va0, .new_value = 0x20001000u},
      {.ib_idx = 1, .dw_offset = dw1, .sh_reg_offset = sh_reg, .expected_old = old_va1, .new_value = 0x20001040u},
   };
   check(ws->base.cs_execute_secondary_patched(pri1, child, p_a, 2, false),
         "pri1 cs_execute_secondary_patched succeeds across child+parent cs_grow");
   check(((struct radv_wddm2_cs *)pri1)->num_written_primaries == 1 &&
            ((struct radv_wddm2_cs *)pri1)->written_primaries[0] == 0x7701u,
         "cs_execute_secondary_patched merges written_primaries");
   check(ws->base.cs_finalize(pri1) == VK_SUCCESS, "pri1 finalized");
   struct radv_winsys_cs *wcs_pri1 = radv_winsys_cs(pri1);
   check(wcs_pri1->num_ib_buffers == 2, "pri1 grew to 2 IBs mid-copy (%u)", wcs_pri1->num_ib_buffers);
   const uint32_t *pri1_ib0 = (const uint32_t *)radv_buffer_map(&ws->base, wcs_pri1->ib_buffers[0].bo);
   const uint32_t *pri1_ib1 = (const uint32_t *)radv_buffer_map(&ws->base, wcs_pri1->ib_buffers[1].bo);
   check(pri1_ib0[fill_dw + dw0] == 0x20001000u && pri1_ib1[dw1] == 0x20001040u,
         "pri1 patched both IBs across parent cs_grow (0x%x, 0x%x)", pri1_ib0[fill_dw + dw0], pri1_ib1[dw1]);

   /* 2. Reuse SAME child in Primary 2 with different VAs, and in Primary 3 with allow_ib2=true (unpatched). */
   struct ac_cmdbuf *pri2 = ws->base.cs_create(&ws->base, AMD_IP_GFX, false);
   struct radv_winsys_cs_patch p_b[2] = {
      {.ib_idx = 0, .dw_offset = dw0, .sh_reg_offset = sh_reg, .expected_old = old_va0, .new_value = 0x30002000u},
      {.ib_idx = 1, .dw_offset = dw1, .sh_reg_offset = sh_reg, .expected_old = old_va1, .new_value = 0x30002040u},
   };
   check(ws->base.cs_execute_secondary_patched(pri2, child, p_b, 2, false),
         "pri2 reuse of same child succeeds");
   check(pri2->buf[dw0] == 0x30002000u && pri2->buf[c0_copy_dw + dw1] == 0x30002040u,
         "pri2 received distinct B VAs");

   struct ac_cmdbuf *pri3 = ws->base.cs_create(&ws->base, AMD_IP_GFX, false);
   ws->base.cs_execute_secondary(pri3, child, true);
   check(radv_winsys_cs(pri3)->calls_ib2, "pri3 without SRI uses fast IB2");

   check(memcmp(snap0, radv_buffer_map(&ws->base, wcs_child->ib_buffers[0].bo), ib0_bytes) == 0 &&
            memcmp(snap1, radv_buffer_map(&ws->base, wcs_child->ib_buffers[1].bo), ib1_bytes) == 0,
         "child IB BOs remain bit-identical after 2x patched + 1x IB2 execution");

   /* 3. Nested secondary rebase: SecOuter (patch 0, cs_grow, rebase child patches 1..2, patch 3) -> Primary 4. */
   struct ac_cmdbuf *outer = ws->base.cs_create(&ws->base, AMD_IP_GFX, true);
   outer->reserved_dw = outer->cdw + 3;
   outer->buf[outer->cdw++] = PKT3(PKT3_SET_SH_REG, 1, 0);
   outer->buf[outer->cdw++] = sh_reg;
   const uint32_t od0 = outer->cdw;
   outer->buf[outer->cdw++] = 0x10000010u;

   ws->base.cs_grow(outer, 16);
   struct radv_winsys_cs_patch nested[2] = {
      {.ib_idx = 0, .dw_offset = dw0, .sh_reg_offset = sh_reg, .expected_old = old_va0, .new_value = old_va0},
      {.ib_idx = 1, .dw_offset = dw1, .sh_reg_offset = sh_reg, .expected_old = old_va1, .new_value = old_va1},
   };
   check(ws->base.cs_execute_secondary_patched(outer, child, nested, 2, true),
         "nested secondary rebase_only succeeds");
   check(nested[0].ib_idx == 1 && nested[1].ib_idx == 1, "rebased patches point into outer IB 1");

   outer->reserved_dw = outer->cdw + 3;
   outer->buf[outer->cdw++] = PKT3(PKT3_SET_SH_REG, 1, 0);
   outer->buf[outer->cdw++] = sh_reg;
   const uint32_t od3 = outer->cdw;
   outer->buf[outer->cdw++] = 0x100000c0u;
   check(ws->base.cs_finalize(outer) == VK_SUCCESS, "outer finalized");

   struct ac_cmdbuf *pri4 = ws->base.cs_create(&ws->base, AMD_IP_GFX, false);
   struct radv_winsys_cs_patch p_all[4] = {
      {.ib_idx = 0, .dw_offset = od0, .sh_reg_offset = sh_reg, .expected_old = 0x10000010u, .new_value = 0x40000000u},
      {.ib_idx = nested[0].ib_idx, .dw_offset = nested[0].dw_offset, .sh_reg_offset = sh_reg, .expected_old = old_va0, .new_value = 0x40000030u},
      {.ib_idx = nested[1].ib_idx, .dw_offset = nested[1].dw_offset, .sh_reg_offset = sh_reg, .expected_old = old_va1, .new_value = 0x40000060u},
      {.ib_idx = 1, .dw_offset = od3, .sh_reg_offset = sh_reg, .expected_old = 0x100000c0u, .new_value = 0x40000090u},
   };
   check(ws->base.cs_execute_secondary_patched(pri4, outer, p_all, 4, false),
         "pri4 patches all 4 nested+outer entries in one call");
   const uint32_t o0_copy_dw = radv_winsys_cs(outer)->ib_buffers[0].cdw - (radv_winsys_cs(outer)->chain_ib ? 4u : 0u);
   check(pri4->buf[od0] == 0x40000000u && pri4->buf[o0_copy_dw + nested[0].dw_offset] == 0x40000030u &&
            pri4->buf[o0_copy_dw + nested[1].dw_offset] == 0x40000060u && pri4->buf[o0_copy_dw + od3] == 0x40000090u,
         "pri4 holds all 4 nested patched VAs");

   /* 4. Fail-closed zero-overwrite checks on invalid patches. */
   struct ac_cmdbuf *pri_bad = ws->base.cs_create(&ws->base, AMD_IP_GFX, false);
   pri_bad->reserved_dw = 4;
   pri_bad->buf[pri_bad->cdw++] = 0xdeadbeefu;
   const uint32_t saved_cdw = pri_bad->cdw;

   struct radv_winsys_cs_patch bad_va = {0, dw0, sh_reg, old_va0 ^ 0x10u, 0x55550000u};
   check(!ws->base.cs_execute_secondary_patched(pri_bad, child, &bad_va, 1, false), "bad expected_old rejected");
   check(pri_bad->cdw == saved_cdw && pri_bad->buf[0] == 0xdeadbeefu, "zero parent mutation on bad expected_old");

   struct radv_winsys_cs_patch bad_dw_lo = {0, 1, sh_reg, old_va0, 0x55550000u};
   check(!ws->base.cs_execute_secondary_patched(pri_bad, child, &bad_dw_lo, 1, false), "dw_offset < 2 rejected");
   struct radv_winsys_cs_patch bad_dw_hi = {0, 999999u, sh_reg, old_va0, 0x55550000u};
   check(!ws->base.cs_execute_secondary_patched(pri_bad, child, &bad_dw_hi, 1, false), "dw_offset OOB rejected");
   struct radv_winsys_cs_patch bad_ib = {5, dw0, sh_reg, old_va0, 0x55550000u};
   check(!ws->base.cs_execute_secondary_patched(pri_bad, child, &bad_ib, 1, false), "ib_idx OOB rejected");
   struct radv_winsys_cs_patch bad_reg = {0, dw0, sh_reg + 1, old_va0, 0x55550000u};
   check(!ws->base.cs_execute_secondary_patched(pri_bad, child, &bad_reg, 1, false), "wrong sh_reg_offset rejected");
   check(pri_bad->cdw == saved_cdw, "parent cdw untouched across all negative checks");

   /* Corrupted PKT3_SET_SH_REG opcode rejected with zero overwrite. */
   struct ac_cmdbuf *bad_op_child = ws->base.cs_create(&ws->base, AMD_IP_GFX, true);
   bad_op_child->reserved_dw = 3;
   bad_op_child->buf[bad_op_child->cdw++] = PKT3(PKT3_NOP, 1, 0);
   bad_op_child->buf[bad_op_child->cdw++] = sh_reg;
   bad_op_child->buf[bad_op_child->cdw++] = old_va0;
   check(ws->base.cs_finalize(bad_op_child) == VK_SUCCESS, "bad_op_child finalized");
   struct radv_winsys_cs_patch bad_op_patch = {0, 2, sh_reg, old_va0, 0x55550000u};
   check(!ws->base.cs_execute_secondary_patched(pri_bad, bad_op_child, &bad_op_patch, 1, false),
         "corrupted PKT3 opcode rejected");
   check(pri_bad->cdw == saved_cdw, "parent cdw untouched on corrupted PKT3 opcode");

   free(snap0);
   free(snap1);
   ws->base.cs_destroy(bad_op_child);
   ws->base.cs_destroy(pri_bad);
   ws->base.cs_destroy(pri4);
   ws->base.cs_destroy(outer);
   ws->base.cs_destroy(pri3);
   ws->base.cs_destroy(pri2);
   ws->base.cs_destroy(pri1);
   ws->base.cs_destroy(child);
   radv_wddm2_deferred_finish(ws);
   radv_wddm2_bo_pool_finish(ws);
   free(ws);
}

static const struct {
   const char *name;
   void (*run)(void);
} tests[] = {
   {"innocent_wait", test_innocent_wait},
   {"lost_during_wait", test_lost_during_wait},
   {"wait_bound", test_wait_bound},
   {"bind_failure", test_bind_failure},
   {"second_queue", test_second_queue},
   {"signal_wait", test_signal_wait},
   {"gather_teardown", test_gather_teardown},
   {"device_loss", test_device_loss},
   {"abandon", test_abandon},
   {"outside_scope", test_outside_scope},
   {"internal_queue", test_internal_queue},
   {"sparse", test_sparse},
   {"rebind", test_rebind},
   {"review_wait_failure", test_review_wait_failure},
   {"review_destroy_failure", test_review_destroy_failure},
   {"hosted_map", test_hosted_map},
   {"lock_ownership", test_lock_ownership},
   {"lock_kept", test_lock_kept},
   {"lock_borrowed", test_lock_borrowed},
   {"host_import_chain", test_host_import_chain},
   {"hosted_nt_import", test_hosted_nt_import},
   {"deferred_destroy", test_deferred_destroy},
   {"ib2_calls", test_ib2_calls},
   {"ib2_fallback", test_ib2_fallback},
   {"ib_in_bo", test_ib_in_bo},
   {"deferred_cap", test_deferred_cap},
   {"deferred_oom", test_deferred_oom},
   {"deferred_no_entry", test_deferred_no_entry},
   {"deferred_refused", test_deferred_refused},
   {"va_refused", test_va_refused},
   {"allocation_status", test_allocation_status},
   {"allocation_cleanup_removed", test_allocation_cleanup_removed},
   {"cs_vram_fallback", test_cs_vram_fallback},
   {"cs_vram_terminal", test_cs_vram_terminal},
   {"cs_vram_cleanup_held", test_cs_vram_cleanup_held},
   {"cs_vram_caller", test_cs_vram_caller},
   {"cs_domain", test_cs_domain},
   {"cs_needs_cpu_read", test_cs_needs_cpu_read},
   {"async_paging_fence", test_async_paging_fence},
   {"deferred_removed", test_deferred_removed},
   {"deferred_teardown", test_deferred_teardown},
   {"deferred_witness", test_deferred_witness},
   {"deferred_policy", test_deferred_policy},
   {"deferred_cost", test_deferred_cost},
   {"submit_coalesce", test_submit_coalesce},
   {"coalesce_hold", test_coalesce_hold},
   {"gather_slots", test_gather_slots},
   {"gather_busy_no_wait", test_gather_busy_no_wait},
   {"summary", test_summary},
   {"submit_cost", test_submit_cost},
   {"progress_gpu", test_progress_gpu},
   {"progress_gpu_hold", test_progress_gpu_hold},
   {"progress_gpu_fallback", test_progress_gpu_fallback},
   {"progress_gpu_loss", test_progress_gpu_loss},
   {"progress_gpu_cost", test_progress_gpu_cost},
   {"cs_add_buffer", test_cs_add_buffer},
   {"draw_stats", test_draw_stats},
   {"barrier_track", test_barrier_track},
   {"cs_create_failure", test_cs_create_failure},
   {"flavour_defaults", test_flavour_defaults},
   {"compute_intent", test_compute_intent},
   {"compute_unbound", test_compute_unbound},
   {"compute_refused", test_compute_refused},
   {"compute_sparse_first", test_compute_sparse_first},
   {"compute_sparse_bound", test_compute_sparse_bound},
   {"compute_sparse_failure", test_compute_sparse_failure},
   {"compute_sparse_boundary_failure", test_compute_sparse_boundary_failure},
   {"compute_sparse_wait_only", test_compute_sparse_wait_only},
   {"compute_bound", test_compute_bound},
   {"compute_wait_before_signal", test_compute_wait_before_signal},
   {"preamble_destroy_defers", test_preamble_destroy_defers},
   {"split_compute_limit", test_split_compute_limit},
   {"split_single_cs", test_split_single_cs},
   {"split_gpu_write", test_split_gpu_write},
   {"split_preambles", test_split_preambles},
   {"split_gfx_nested", test_split_gfx_nested},
   {"split_busy_slot", test_split_busy_slot},
   {"split_kmd_refuses", test_split_kmd_refuses},
   {"split_slot_refused", test_split_slot_refused},
   {"split_primaries", test_split_primaries},
   {"split_slots_exceeded", test_split_slots_exceeded},
   {"split_slots_default", test_split_slots_default},
   {"split_cap_note", test_split_cap_note},
   {"ip_chain_ib_policy", test_ip_chain_ib_policy},
   {"compute_dgc_chain_alignments", test_compute_dgc_chain_alignments},
   {"compute_dgc_reset", test_compute_dgc_reset},
   {"compute_dgc_submit_gpu_progress", test_compute_dgc_submit_gpu_progress},
   {"compute_dgc_noibchaining_grow", test_compute_dgc_noibchaining_grow},
   {"compute_dgc_oom", test_compute_dgc_oom},
   {"compute_chain_witness_primaries", test_compute_chain_witness_primaries},
   {"compute_dgc_edge_cases", test_compute_dgc_edge_cases},
   {"bc250_multi_ib_submit", test_bc250_multi_ib_submit},
   {"inline_written_primaries", test_inline_written_primaries},
   {"wave8_32b_vram_wait_and_preambles", test_wave8_32b_vram_wait_and_preambles},
   {"bc250_dump_ibs", test_bc250_dump_ibs},
   {"sw_vrs_secondary_patched", test_sw_vrs_secondary_patched_and_rebase},
};

int
main(int argc, char **argv)
{
   unsigned run = 0;
   setvbuf(stdout, NULL, _IONBF, 0);
   for (unsigned i = 0; i < ARRAY_SIZE(tests); i++) {
      if (argc > 1 && strcmp(argv[1], tests[i].name))
         continue;
      current = tests[i].name;
      tests[i].run();
      run++;
   }
   if (!run) {
      fprintf(stderr, "unknown test %s\n", argv[1]);
      return 2;
   }
   printf("tests=%u checks=%u failures=%u skipped=%u\n", run, checks, failures, skipped);
   return failures ? 1 : 0;
}
