/*
 * Copyright © 2021 Intel Corporation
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

#ifndef VK_DXGI_FENCE_H
#define VK_DXGI_FENCE_H

#include "vk_sync.h"

#include "util/macros.h"

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32) && !defined(_WINDEF)
typedef void *HANDLE;
#endif

struct vk_queue;

extern const struct vk_sync_type vk_wddm2_monitored_fence_type;
/* The same fence for a hosted device (BD-038): the host creates no NT handle for it (no ShareObjects in
 * init) and opens none, so it has no Win32 import or export, and a semaphore of this type reports no
 * OPAQUE_WIN32 or D3D12_FENCE handle type. */
extern const struct vk_sync_type vk_wddm2_monitored_fence_hosted_type;
/* The hosted fence for a device whose queues the host binds: it also declares WAIT_BEFORE_SIGNAL, so the
 * device gets the NATIVE timeline mode and the IMMEDIATE submit mode that bound queues require. */
extern const struct vk_sync_type vk_wddm2_monitored_fence_hosted_bound_type;

struct vk_wddm2_monitored_fence {
   struct vk_sync base;

   uint32_t handle;
#ifdef _WIN32
   HANDLE shared_handle;
   bool shared_handle_inheritable;
   /* The payload came from another process (an import). */
   bool shared_handle_imported;
   bool export_access_explicit;
   uint32_t export_access;
#endif
   uint64_t *value_map;

   /* BD-200: the largest value of a signal that this process has handed to
    * the kernel (a CPU signal, or a GPU signal queued behind a submission).
    * VK_SYNC_WAIT_PENDING waits for this value, not for value_map. Only
    * meaningful while no other process can signal the payload (no
    * VK_SYNC_IS_SHAREABLE, no VK_SYNC_IS_SHARED). */
   uint64_t pending_value;
};

static inline bool
vk_sync_type_is_wddm2_monitored_fence(const struct vk_sync_type *type)
{
   return type == &vk_wddm2_monitored_fence_type || type == &vk_wddm2_monitored_fence_hosted_type ||
          type == &vk_wddm2_monitored_fence_hosted_bound_type;
}

static inline struct vk_wddm2_monitored_fence *
vk_sync_as_wddm2_monitored_fence(struct vk_sync *sync)
{
   if (!vk_sync_type_is_wddm2_monitored_fence(sync->type))
      return NULL;

   return container_of(sync, struct vk_wddm2_monitored_fence, base);
}

VkResult vk_wddm2_check_device_status(struct vk_device *device);

/* BD-200: record that a signal of value to the fence is in the kernel's
 * hands, and wake the VK_SYNC_WAIT_PENDING waits of this process. A winsys
 * that queues a GPU signal of a monitored fence calls it after the kernel
 * accepted the signal. */
void vk_wddm2_monitored_fence_note_submitted(struct vk_wddm2_monitored_fence *fence, uint64_t value);

/* The time between two liveness checks of a CPU wait on these fences
 * (BD-179), 1 s. Only host tests write it. */
extern uint64_t vk_wddm2_monitored_fence_wait_slice_ns;

VkResult
vk_wddm2_monitored_fence_gpu_wait_many(struct vk_queue *queue,
                                       uint32_t context_handle,
                                       uint32_t wait_count,
                                       const struct vk_sync_wait *waits);
VkResult
vk_wddm2_monitored_fence_gpu_signal_many(struct vk_queue *queue,
                                         uint32_t context_handle,
                                         uint32_t signal_count,
                                         const struct vk_sync_signal *signals);

#ifdef __cplusplus
}
#endif

#endif /* VK_DXGI_FENCE_H */
