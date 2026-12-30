/* Copyright (c) 2026 D-Ogi */
/* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
 * Private BC250 bootstrap contract, not a registered Vulkan extension.
 * Both endpoints are built together against the same WDK and x64 ABI.
 * Version 2 carries device-scoped runtime operations.
 */
#ifndef BC250_HOST_BOOTSTRAP_H
#define BC250_HOST_BOOTSTRAP_H
#include <stddef.h>
#include <stdint.h>
#define BC250_HOST_STYPE 0x42434831u
#define BC250_HOST_VERSION 5u
#define BC250_HOST_IMPORT_STYPE 0x42434832u
/* bc250_host_import with its flags field valid. Under BC250_HOST_IMPORT_STYPE the bytes of that field
 * were padding and are never read: such an import has no flags. */
#define BC250_HOST_IMPORT_FLAGS_STYPE 0x42434835u
/* Adapter GetCaps precedes the runtime device callbacks. This instance can
 * enumerate the real adapter and its queue policy, but cannot create a device.
 * Use a distinct identity from every device instance; no paging queue is made.
 */
#define BC250_HOST_ADAPTER_QUERY_STYPE 0x42434834u
#define BC250_HOST_ADAPTER_QUERY_VERSION 1u
struct bc250_host_adapter_query {
   uint32_t sType;
   const void *pNext;
   uint32_t version, size;
};
/* Policy of the host for this instance. Chained next to struct bc250_host; a host that does not chain
 * it leaves every decision where it was. With the structure present the host alone decides on sparse
 * binding: BC250_HOST_POLICY_SPARSE turns it on, its absence turns it off, and the process environment
 * is not asked. reserved is zero.
 *
 * Version 2 adds the submission-path knobs the winsys used to take from the environment and from the
 * machine-wide file C:\BC250\tmp\amdgpu_wddm_radv.cfg. That file is gone (it was read by every process
 * that loaded this ICD, dwm.exe on the GPU desktop route included, and no trial recorded its contents),
 * so a host that wants a value other than the compiled default states it here, in its own binary.
 *
 * The host names in `specified` the knobs it is deciding, and only those fields are read. A knob the host
 * does not name keeps the compiled default, which is the value the lab validated; the environment is then
 * still consulted for it, so a bisect needs no new binary. Version 1, and a version 2 with specified 0,
 * therefore behave exactly as before minus the file. */
#define BC250_HOST_POLICY_STYPE 0x42434836u
#define BC250_HOST_POLICY_VERSION 2u
#define BC250_HOST_POLICY_SPARSE 1u
#define BC250_HOST_POLICY_KNOWN_FLAGS BC250_HOST_POLICY_SPARSE
/* Bits of `specified`, each naming one field of version 2. */
#define BC250_HOST_POLICY_HAS_COALESCE 1u      /* coalesce: BC250_HOST_POLICY_COALESCE_* bits */
#define BC250_HOST_POLICY_HAS_GATHER_SLOTS 2u  /* gather_slots: 4..32 submissions in flight per queue */
#define BC250_HOST_POLICY_HAS_PROGRESS_GPU 4u  /* progress_gpu: 1 the GPU writes the progress value, 0 the kernel */
#define BC250_HOST_POLICY_HAS_DEFERRED_DESTROY 8u /* deferred_destroy: 1 holds a freed BO until the GPU passed it, 0 frees at once */
#define BC250_HOST_POLICY_KNOWN_SPECIFIED                                                                              \
   (BC250_HOST_POLICY_HAS_COALESCE | BC250_HOST_POLICY_HAS_GATHER_SLOTS | BC250_HOST_POLICY_HAS_PROGRESS_GPU |          \
    BC250_HOST_POLICY_HAS_DEFERRED_DESTROY)
/* coalesce: merge the progress signal into the application's signal, and drop GPU waits the CPU already
 * saw complete. Both are the compiled default. */
#define BC250_HOST_POLICY_COALESCE_SIGNALS 1u
#define BC250_HOST_POLICY_COALESCE_WAITS 2u
#define BC250_HOST_POLICY_COALESCE_KNOWN (BC250_HOST_POLICY_COALESCE_SIGNALS | BC250_HOST_POLICY_COALESCE_WAITS)
/* The accepted range of gather_slots, the contract's copy of BC250_GATHER_SLOTS_MIN/MAX; radv_wddm2_cs.h
 * asserts the two agree. The instance validates against these without reaching into the winsys. */
#define BC250_HOST_POLICY_GATHER_SLOTS_MIN 4u
#define BC250_HOST_POLICY_GATHER_SLOTS_MAX 32u
struct bc250_host_policy {
   uint32_t sType;
   const void *pNext;
   uint32_t version, size;
   uint32_t flags, reserved;
   /* version 2 and later */
   uint32_t specified;    /* BC250_HOST_POLICY_HAS_* */
   uint32_t coalesce;     /* BC250_HOST_POLICY_COALESCE_* */
   uint32_t gather_slots; /* 4..32 */
   uint32_t progress_gpu; /* 0 or 1 */
   uint32_t deferred_destroy; /* 0 or 1 */
   uint32_t reserved2;        /* zero */
};
/* A version 1 policy is the structure up to `specified`, so its size is that offset. Both endpoints are
 * built together, but a host built before version 2 keeps working: see radv_instance.c. */
#define BC250_HOST_POLICY_SIZE_V1 ((uint32_t)offsetof(struct bc250_host_policy, specified))
#if defined(_M_X64) || defined(__x86_64__)
#ifdef __cplusplus
static_assert(BC250_HOST_POLICY_SIZE_V1 == 32, "bc250_host_policy version 1 layout");
static_assert(sizeof(bc250_host_policy) == 56, "bc250_host_policy version 2 layout");
#else
_Static_assert(BC250_HOST_POLICY_SIZE_V1 == 32, "bc250_host_policy version 1 layout");
_Static_assert(sizeof(struct bc250_host_policy) == 56, "bc250_host_policy version 2 layout");
#endif
#endif
/* The host's values for the winsys, as a copy the instance keeps. present is 0 for a host that chained no
 * policy, and specified is 0 unless the policy was version 2 or later. */
struct bc250_host_policy_values {
   int present;
   uint32_t flags, specified, coalesce, gather_slots, progress_gpu, deferred_destroy;
};
/* Whether the host decided this knob; the caller reads the matching field only then. */
static inline int bc250_host_policy_has(const struct bc250_host_policy_values *values, uint32_t bit)
{
   return values && values->present && (values->specified & bit) != 0;
}
/* The sparse bit of an instance's experimental flags: the host's when it chained a policy, the
 * environment's otherwise. */
static inline int bc250_host_policy_sparse_bit(int present, uint32_t flags, int environment)
{
   return present ? (flags & BC250_HOST_POLICY_SPARSE) != 0 : environment != 0;
}
/* A host that said off holds against sparse support the winsys reports of its own. */
static inline int bc250_host_policy_sparse_refused(int present, uint32_t flags)
{
   return present && !(flags & BC250_HOST_POLICY_SPARSE);
}
struct bc250_host_import {
   uint32_t sType;
   const void *pNext;
   void *identity;
   uint32_t allocation;
   /* BC250_HOST_IMPORT_* bits, read only when sType is BC250_HOST_IMPORT_FLAGS_STYPE. The field takes
    * the padding that followed allocation on x64, the one supported layout, so the size and every other
    * offset are unchanged. */
   uint32_t flags;
   uint64_t va, size;
};
/* Both endpoints live in one process and are built for one target, so the layout is that target's natural one,
 * pinned here per target. MSVC x86 (the WoW64 UMDs): pointers are 4 bytes, flags follows allocation at offset 16,
 * 4 bytes of padding put va at 24, 40 bytes in all. A 32-bit GCC aligns uint64_t to 4 and is not supported. */
#if defined(_M_X64) || defined(__x86_64__)
#define BC250_HOST_IMPORT_LAYOUT_BYTES 48
#elif defined(_M_IX86)
#define BC250_HOST_IMPORT_LAYOUT_BYTES 40
#else
#error "bc250_host_import is defined for x64 and MSVC x86 only"
#endif
#ifdef __cplusplus
static_assert(sizeof(bc250_host_import) == BC250_HOST_IMPORT_LAYOUT_BYTES, "bc250_host_import layout");
#else
_Static_assert(sizeof(struct bc250_host_import) == BC250_HOST_IMPORT_LAYOUT_BYTES, "bc250_host_import layout");
#endif
/* The host answers Lock2 and Unlock2 for this allocation: vkMapMemory may map it. Without the bit a
 * borrowed allocation is never mapped by the ICD. */
#define BC250_HOST_IMPORT_CPU_MAP 1u
/* The host allocation is a scan-out primary/displayable surface: every SubmitCommand that touches this BO
 * must list its handle in WrittenPrimaries so dxgmms2 synchronizes GPU writes against pending flips. */
#define BC250_HOST_IMPORT_PRIMARY 2u
#define BC250_HOST_IMPORT_KNOWN_FLAGS (BC250_HOST_IMPORT_CPU_MAP | BC250_HOST_IMPORT_PRIMARY)
#define BC250_HOST_CREATE_PAGING 1u
#define BC250_HOST_DESTROY_PAGING 2u
#define BC250_HOST_PUBLISH_PROGRESS 3u
#define BC250_HOST_CHECK_STATUS 4u
#define BC250_HOST_REPORT_LOST 5u
/* The optional argument of BC250_HOST_REPORT_LOST: which read saw the lost-device value, so that the host's loss line
 * names the fence (BD-258). A host that does not know it ignores it, and an ICD without it passes 0. site is a fixed
 * name, handle the sync object (0 when the caller has none), value the value that was read. */
#define BC250_HOST_LOST_REPORT_STYPE 0x42434837u
struct bc250_host_lost_report {
   uint32_t sType, size;
   const char *site;
   uint32_t handle, reserved;
   uint64_t value;
};
/* Optional argument of BC250_HOST_CHECK_STATUS: a fast non-blocking query (BC250_HOST_STATUS_FAST)
 * checks the host's latched device-lost state and lock-free throttled adapter presence without
 * locking or scanning every monitored fence. Passing 0 (bc250_host_check_status) always performs
 * the full fence + BD-179 adapter-presence check. Older hosts ignore the argument and perform the
 * full check. */
#define BC250_HOST_STATUS_QUERY_STYPE 0x42434838u
#define BC250_HOST_STATUS_FAST 1u
struct bc250_host_status_query {
   uint32_t sType, size;
   uint32_t flags, reserved;
};
#ifdef __cplusplus
static_assert(sizeof(bc250_host_status_query) == 16, "bc250_host_status_query ABI is 16 bytes");
#else
_Static_assert(sizeof(struct bc250_host_status_query) == 16, "bc250_host_status_query ABI is 16 bytes");
#endif
struct bc250_host_progress {
   uint32_t context, sync;
   uint64_t value;
   const uint64_t *cpu_address;
};
struct bc250_host_paging {
   uint32_t queue, sync;
   void *cpu_address;
};
struct bc250_host {
   uint32_t sType;
   const void *pNext;
   uint32_t version, size;
   uint64_t adapter_luid;
   void *identity;
   void *userdata;
   int32_t (*dispatch)(void *userdata, uint32_t operation, void *argument);
};
/* Queue binding, a draft of engine ABI 1.1 that T0 may still change.
 * Chained to VkInstanceCreateInfo next to struct bc250_host, it opts the
 * instance into runtime-bound queues: every VkQueue then gets a WDDM context
 * of its own that exists only while the embedder has the queue bound, and
 * the GENERAL family offers a bounded number of queues instead of one.
 * vkCreateInstance validates the structure and fills *funcs.
 *
 * bind(vk_queue, queue) runs on the calling thread and creates the queue's
 * context through BC250_HOST_CREATE_QUEUE_CONTEXT with queue, the embedder's
 * cookie (NULL for the engine's internal queue), then its two monitored
 * fences through CreateSynchronizationObject2. A failure releases, within
 * the call, whatever was created and leaves the queue unbound; a lost device
 * or an already bound queue is refused.
 *
 * unbind(vk_queue) runs on the calling thread once the queue is idle for its
 * user. It waits, bounded and not on a lost device, for the queue's last
 * submission and mapping update. Once they retired it releases the fences
 * and gather BOs and destroys the context through
 * BC250_HOST_DESTROY_QUEUE_CONTEXT with the same cookie, and returns
 * VK_SUCCESS. Otherwise RADV keeps ownership and destroys or forgets
 * nothing it could not release:
 * - VK_ERROR_DEVICE_LOST: the work did not retire (a failed or timed-out
 *   wait, a lost device). Nothing is released, the context included, and
 *   the queue is lost.
 * - VK_ERROR_UNKNOWN: the host failed a destroy; that object is kept.
 * The same holds for a failed bind. After either the queue is never bound
 * again and no call names its context or its cookie: what RADV kept stays
 * until the host's device goes, and vkDestroyDevice makes no call for it.
 *
 * Unbound, a queue makes no host call: vkQueueSubmit and vkQueueBindSparse
 * fail with VK_ERROR_VALIDATION_FAILED and vkQueueWaitIdle returns at once.
 * A queue still bound at vkDestroyDevice abandons its context to the
 * embedder's queue, without a call through the cookie; its fences and
 * gather BOs are released once its work retired, and kept otherwise.
 */
#define BC250_HOST_QUEUE_BINDING_STYPE 0x42434833u
#define BC250_HOST_QUEUE_BINDING_VERSION 1u
struct bc250_host_queue_funcs {
   uint32_t size; /* in: sizeof(struct bc250_host_queue_funcs) */
   /* out: both return a VkResult; vk_queue is a VkQueue of the instance */
   int32_t (*bind)(void *vk_queue, void *queue);
   int32_t (*unbind)(void *vk_queue);
};
#define BC250_HOST_CREATE_QUEUE_CONTEXT 6u  /* arguments: D3DKMT_CREATECONTEXTVIRTUAL */
#define BC250_HOST_DESTROY_QUEUE_CONTEXT 7u /* arguments: D3DKMT_DESTROYCONTEXT */
/* Optional BD-455 owner-tag/capture handoff for userspace BO reuse cache: PROBE (handle=0) checks
 * host support once on the DDI thread at winsys init; RELEASE clears owner_tag when a transient BO
 * enters the cache; ACQUIRE attaches the calling thread's current owner_tag/capture on reuse. Older
 * hosts return STATUS_NOT_IMPLEMENTED. */
#define BC250_HOST_RETAG_ALLOCATION 8u
#define BC250_HOST_AUDIT_PRESENT 9u
struct bc250_host_present_audit {
   uint32_t size, version;
   uint64_t completed, signaled;
   uint32_t sync, reserved;
};
#define BC250_HOST_RETAG_STYPE 0x42434839u
#define BC250_HOST_RETAG_RELEASE 1u
#define BC250_HOST_RETAG_ACQUIRE 2u
#define BC250_HOST_RETAG_PROBE 3u
struct bc250_host_retag {
   uint32_t sType, size;
   uint32_t handle, action;
};
#ifdef __cplusplus
static_assert(sizeof(bc250_host_retag) == 16, "bc250_host_retag ABI is 16 bytes");
#else
_Static_assert(sizeof(struct bc250_host_retag) == 16, "bc250_host_retag ABI is 16 bytes");
#endif
struct bc250_host_queue_context {
   void *queue; /* the cookie given to bind */
   void *arguments;
};
struct bc250_host_queue_binding {
   uint32_t sType;
   const void *pNext;
   uint32_t version, size;
   struct bc250_host_queue_funcs *funcs;
};
static inline int32_t bc250_host_check_status(const struct bc250_host *host)
{
   return host->dispatch ? host->dispatch(host->userdata, BC250_HOST_CHECK_STATUS, 0) : 0;
}
static inline int32_t bc250_host_check_status_fast(const struct bc250_host *host)
{
   if (!host->dispatch)
      return 0;
   struct bc250_host_status_query query = {
      BC250_HOST_STATUS_QUERY_STYPE, (uint32_t)sizeof(query), BC250_HOST_STATUS_FAST, 0
   };
   return host->dispatch(host->userdata, BC250_HOST_CHECK_STATUS, &query);
}
/* Reports a device the host considers lost, for a WAIT that then returns VK_ERROR_DEVICE_LOST. It is
 * not proof of anything about the GPU, and no release decision may rest on it (R4, BD-201): UINT64_MAX
 * in a monitored fence's value is undocumented as a loss marker (the documented field of
 * native-gpu-fence-objects.md:46 is MonitoredValue, another one), and the host's status says what the
 * host believes, not whether the GPU stopped reading memory. The only proof of completion the winsys
 * admits is the GPU-written value reaching the wanted one (radv_wddm2_tracker_retired_locked). */
static inline int bc250_host_fence_valid(const struct bc250_host *host, uint64_t value, const char *site,
                                         uint32_t handle)
{
   if (host->dispatch && value == UINT64_MAX) {
      struct bc250_host_lost_report report = {
         BC250_HOST_LOST_REPORT_STYPE, sizeof(report), site, handle, 0, value,
      };
      host->dispatch(host->userdata, BC250_HOST_REPORT_LOST, &report);
      return 0;
   }
   return bc250_host_check_status(host) >= 0;
}
/* Non-blocking hot-path variant: still reports UINT64_MAX immediately, otherwise checks only the
 * host's latched lost state without locking or scanning every fence/adapter. Use full
 * bc250_host_fence_valid on wait slices and explicit status queries. */
static inline int bc250_host_fence_valid_fast(const struct bc250_host *host, uint64_t value, const char *site,
                                              uint32_t handle)
{
   if (host->dispatch && value == UINT64_MAX) {
      struct bc250_host_lost_report report = {
         BC250_HOST_LOST_REPORT_STYPE, sizeof(report), site, handle, 0, value,
      };
      host->dispatch(host->userdata, BC250_HOST_REPORT_LOST, &report);
      return 0;
   }
   return bc250_host_check_status_fast(host) >= 0;
}
#define BC250_HOST_CreateAllocation2 16u
#define BC250_HOST_DestroyAllocation2 17u
#define BC250_HOST_ReserveGpuVirtualAddress 18u
#define BC250_HOST_MapGpuVirtualAddress 19u
#define BC250_HOST_FreeGpuVirtualAddress 20u
#define BC250_HOST_MakeResident 21u
#define BC250_HOST_Evict 22u
#define BC250_HOST_Lock2 23u
#define BC250_HOST_Unlock2 24u
#define BC250_HOST_CreateContextVirtual 25u
#define BC250_HOST_DestroyContext 26u
#define BC250_HOST_CreateSynchronizationObject2 27u
#define BC250_HOST_DestroySynchronizationObject 28u
#define BC250_HOST_WaitForSynchronizationObjectFromCpu 29u
#define BC250_HOST_SignalSynchronizationObjectFromCpu 30u
#define BC250_HOST_WaitForSynchronizationObjectFromGpu 31u
#define BC250_HOST_SignalSynchronizationObjectFromGpu 32u
#define BC250_HOST_SignalSynchronizationObjectFromGpu2 33u
#define BC250_HOST_SubmitCommand 34u
#define BC250_HOST_UpdateGpuVirtualAddress 35u
#define BC250_HOST_GetDeviceState 36u
#define BC250_HOST_QueryResourceInfoFromNtHandle 37u
#define BC250_HOST_OpenResourceFromNtHandle 38u
#define BC250_HOST_OpenSyncObjectFromNtHandle2 39u
#define BC250_HOST_CreateHwQueue 40u
#define BC250_HOST_DestroyHwQueue 41u
#define BC250_HOST_SubmitCommandToHwQueue 42u
#define BC250_HOST_SubmitWaitForSyncObjectsToHwQueue 43u
#define BC250_HOST_SubmitSignalSyncObjectsToHwQueue 44u
#define BC250_HOST_SubmitCommandEx 45u
#define BC250_HOST_SUBMIT_EX_VERSION 1u
struct bc250_host_submit_batched_marker {
   void *rt_command_list;
   const uint32_t *completed_seq_low;
   uint32_t first_api_seq_high;
   uint32_t completed_seq_low_size;
};
struct bc250_host_submit_ex {
   uint32_t version;
   uint32_t size;
   void *submit; /* D3DKMT_SUBMITCOMMAND * */
   const struct bc250_host_submit_batched_marker *batched_markers;
   const uint32_t *history_buffers; /* D3DKMT_HANDLE array */
   uint32_t *history_header_seq;    /* CPU ptr to RenderCbSequence field in DXGK_HISTORY_BUFFER_HEADER */
   uint32_t marker_log_type;        /* D3DDDI_MARKERLOGTYPE: 0=NONE, 3=BATCHED */
   uint32_t batched_marker_count;
   uint32_t history_buffer_count;   /* 0 or 1 */
   uint32_t reserved;               /* 0 */
};
#if defined(_M_X64) || defined(__x86_64__)
#define BC250_HOST_SUBMIT_BATCHED_MARKER_LAYOUT_BYTES 24
#define BC250_HOST_SUBMIT_EX_LAYOUT_BYTES 56
#elif defined(_M_IX86)
#define BC250_HOST_SUBMIT_BATCHED_MARKER_LAYOUT_BYTES 16
#define BC250_HOST_SUBMIT_EX_LAYOUT_BYTES 40
#else
#error "bc250_host_submit_ex is defined for x64 and MSVC x86 only"
#endif
#ifdef __cplusplus
static_assert(sizeof(bc250_host_submit_batched_marker) == BC250_HOST_SUBMIT_BATCHED_MARKER_LAYOUT_BYTES,
              "bc250_host_submit_batched_marker layout");
static_assert(sizeof(bc250_host_submit_ex) == BC250_HOST_SUBMIT_EX_LAYOUT_BYTES, "bc250_host_submit_ex layout");
#else
_Static_assert(sizeof(struct bc250_host_submit_batched_marker) == BC250_HOST_SUBMIT_BATCHED_MARKER_LAYOUT_BYTES,
               "bc250_host_submit_batched_marker layout");
_Static_assert(sizeof(struct bc250_host_submit_ex) == BC250_HOST_SUBMIT_EX_LAYOUT_BYTES,
               "bc250_host_submit_ex layout");
#endif
#define BC250_HOST_CONTRACT_QUERY_NAME "bc250GetHostContract"
#define BC250_HOST_CONTRACT_REVISION 1u
struct bc250_host_contract {
   uint32_t size, revision, pointer_size;
   uint32_t host_version, host_size, host_dispatch_offset;
   uint32_t query_version, query_size;
   uint32_t binding_version, binding_size, queue_funcs_size;
   uint32_t policy_version, policy_size, policy_flags, policy_specified;
   uint32_t import_size, import_va_offset;
};
static inline struct bc250_host_contract bc250_host_contract_description(void)
{
   const struct bc250_host_contract result = {
      sizeof(struct bc250_host_contract), BC250_HOST_CONTRACT_REVISION, sizeof(void *),
      BC250_HOST_VERSION, sizeof(struct bc250_host), offsetof(struct bc250_host, dispatch),
      BC250_HOST_ADAPTER_QUERY_VERSION, sizeof(struct bc250_host_adapter_query),
      BC250_HOST_QUEUE_BINDING_VERSION, sizeof(struct bc250_host_queue_binding), sizeof(struct bc250_host_queue_funcs),
      BC250_HOST_POLICY_VERSION, sizeof(struct bc250_host_policy),
      BC250_HOST_POLICY_KNOWN_FLAGS, BC250_HOST_POLICY_KNOWN_SPECIFIED,
      sizeof(struct bc250_host_import), offsetof(struct bc250_host_import, va),
   };
   return result;
}
#define BC250_WDDM_CALL(host, name, argument) \
   ((host)->dispatch ? (host)->dispatch((host)->userdata, BC250_HOST_##name, (void *)(argument)) : WDDM2_DISPATCH(name(argument)))
#endif
