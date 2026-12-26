/*
 * Copyright © 2016 Red Hat.
 * Copyright © 2016 Bas Nieuwenhuizen
 *
 * based in part on anv driver which is:
 * Copyright © 2015 Intel Corporation
 *
 * SPDX-License-Identifier: MIT
 */

#ifndef RADV_RMV_H
#define RADV_RMV_H

#include "rmv/vk_rmv_common.h"
#include "radv_device.h"
#include "radv_radeon_winsys.h"

struct radv_physical_device;
struct radv_pipeline;
struct radv_ray_tracing_pipeline;

void radv_memory_trace_init(struct radv_device *device);

void radv_rmv_fill_device_info(const struct radv_physical_device *pdev, struct vk_rmv_device_info *info);

void radv_rmv_collect_trace_events(struct radv_device *device);

void radv_memory_trace_finish(struct radv_device *device);

void radv_rmv_log_heap_create_slow(struct radv_device *device, VkDeviceMemory heap, bool is_internal,
                                   VkMemoryAllocateFlags alloc_flags);

static inline void
radv_rmv_log_heap_create(struct radv_device *device, VkDeviceMemory heap, bool is_internal,
                         VkMemoryAllocateFlags alloc_flags)
{
   if (unlikely(device->vk.memory_trace_data.is_enabled))
      radv_rmv_log_heap_create_slow(device, heap, is_internal, alloc_flags);
}

void radv_rmv_log_bo_allocate_slow(struct radv_device *device, struct radeon_winsys_bo *bo, bool is_internal);

static inline void
radv_rmv_log_bo_allocate(struct radv_device *device, struct radeon_winsys_bo *bo, bool is_internal)
{
   if (unlikely(device->vk.memory_trace_data.is_enabled))
      radv_rmv_log_bo_allocate_slow(device, bo, is_internal);
}

void radv_rmv_log_bo_destroy_slow(struct radv_device *device, struct radeon_winsys_bo *bo);

static inline void
radv_rmv_log_bo_destroy(struct radv_device *device, struct radeon_winsys_bo *bo)
{
   if (unlikely(device->vk.memory_trace_data.is_enabled))
      radv_rmv_log_bo_destroy_slow(device, bo);
}

void radv_rmv_log_buffer_bind_slow(struct radv_device *device, VkBuffer _buffer);

static inline void
radv_rmv_log_buffer_bind(struct radv_device *device, VkBuffer _buffer)
{
   if (unlikely(device->vk.memory_trace_data.is_enabled))
      radv_rmv_log_buffer_bind_slow(device, _buffer);
}

void radv_rmv_log_image_create_slow(struct radv_device *device, const VkImageCreateInfo *create_info, bool is_internal,
                                    VkImage _image);

static inline void
radv_rmv_log_image_create(struct radv_device *device, const VkImageCreateInfo *create_info, bool is_internal,
                          VkImage _image)
{
   if (unlikely(device->vk.memory_trace_data.is_enabled))
      radv_rmv_log_image_create_slow(device, create_info, is_internal, _image);
}

void radv_rmv_log_image_bind_slow(struct radv_device *device, uint32_t bind_idx, VkImage _image);

static inline void
radv_rmv_log_image_bind(struct radv_device *device, uint32_t bind_idx, VkImage _image)
{
   if (unlikely(device->vk.memory_trace_data.is_enabled))
      radv_rmv_log_image_bind_slow(device, bind_idx, _image);
}

void radv_rmv_log_query_pool_create_slow(struct radv_device *device, VkQueryPool pool);

static inline void
radv_rmv_log_query_pool_create(struct radv_device *device, VkQueryPool pool)
{
   if (unlikely(device->vk.memory_trace_data.is_enabled))
      radv_rmv_log_query_pool_create_slow(device, pool);
}

void radv_rmv_log_command_buffer_bo_create_slow(struct radv_device *device, struct radeon_winsys_bo *bo,
                                                uint32_t executable_size, uint32_t data_size, uint32_t scratch_size);

static inline void
radv_rmv_log_command_buffer_bo_create(struct radv_device *device, struct radeon_winsys_bo *bo, uint32_t executable_size,
                                      uint32_t data_size, uint32_t scratch_size)
{
   if (unlikely(device->vk.memory_trace_data.is_enabled))
      radv_rmv_log_command_buffer_bo_create_slow(device, bo, executable_size, data_size, scratch_size);
}

void radv_rmv_log_command_buffer_bo_destroy_slow(struct radv_device *device, struct radeon_winsys_bo *bo);

static inline void
radv_rmv_log_command_buffer_bo_destroy(struct radv_device *device, struct radeon_winsys_bo *bo)
{
   if (unlikely(device->vk.memory_trace_data.is_enabled))
      radv_rmv_log_command_buffer_bo_destroy_slow(device, bo);
}

void radv_rmv_log_border_color_palette_create_slow(struct radv_device *device, struct radeon_winsys_bo *bo);

static inline void
radv_rmv_log_border_color_palette_create(struct radv_device *device, struct radeon_winsys_bo *bo)
{
   if (unlikely(device->vk.memory_trace_data.is_enabled))
      radv_rmv_log_border_color_palette_create_slow(device, bo);
}

void radv_rmv_log_border_color_palette_destroy_slow(struct radv_device *device, struct radeon_winsys_bo *bo);

static inline void
radv_rmv_log_border_color_palette_destroy(struct radv_device *device, struct radeon_winsys_bo *bo)
{
   if (unlikely(device->vk.memory_trace_data.is_enabled))
      radv_rmv_log_border_color_palette_destroy_slow(device, bo);
}

void radv_rmv_log_sparse_add_residency_slow(struct radv_device *device, struct radeon_winsys_bo *src_bo,
                                            uint64_t offset);

static inline void
radv_rmv_log_sparse_add_residency(struct radv_device *device, struct radeon_winsys_bo *src_bo, uint64_t offset)
{
   if (unlikely(device->vk.memory_trace_data.is_enabled))
      radv_rmv_log_sparse_add_residency_slow(device, src_bo, offset);
}

void radv_rmv_log_sparse_remove_residency_slow(struct radv_device *device, struct radeon_winsys_bo *src_bo,
                                               uint64_t offset);

static inline void
radv_rmv_log_sparse_remove_residency(struct radv_device *device, struct radeon_winsys_bo *src_bo, uint64_t offset)
{
   if (unlikely(device->vk.memory_trace_data.is_enabled))
      radv_rmv_log_sparse_remove_residency_slow(device, src_bo, offset);
}

void radv_rmv_log_descriptor_pool_create_slow(struct radv_device *device, const VkDescriptorPoolCreateInfo *create_info,
                                              VkDescriptorPool pool);

static inline void
radv_rmv_log_descriptor_pool_create(struct radv_device *device, const VkDescriptorPoolCreateInfo *create_info,
                                    VkDescriptorPool pool)
{
   if (unlikely(device->vk.memory_trace_data.is_enabled))
      radv_rmv_log_descriptor_pool_create_slow(device, create_info, pool);
}

void radv_rmv_log_graphics_pipeline_create_slow(struct radv_device *device, struct radv_pipeline *pipeline,
                                                bool is_internal);

static inline void
radv_rmv_log_graphics_pipeline_create(struct radv_device *device, struct radv_pipeline *pipeline, bool is_internal)
{
   if (unlikely(device->vk.memory_trace_data.is_enabled))
      radv_rmv_log_graphics_pipeline_create_slow(device, pipeline, is_internal);
}

void radv_rmv_log_compute_pipeline_create_slow(struct radv_device *device, struct radv_pipeline *pipeline,
                                               bool is_internal);

static inline void
radv_rmv_log_compute_pipeline_create(struct radv_device *device, struct radv_pipeline *pipeline, bool is_internal)
{
   if (unlikely(device->vk.memory_trace_data.is_enabled))
      radv_rmv_log_compute_pipeline_create_slow(device, pipeline, is_internal);
}

void radv_rmv_log_rt_pipeline_create_slow(struct radv_device *device, struct radv_ray_tracing_pipeline *pipeline);

static inline void
radv_rmv_log_rt_pipeline_create(struct radv_device *device, struct radv_ray_tracing_pipeline *pipeline)
{
   if (unlikely(device->vk.memory_trace_data.is_enabled))
      radv_rmv_log_rt_pipeline_create_slow(device, pipeline);
}

void radv_rmv_log_event_create_slow(struct radv_device *device, VkEvent event, VkEventCreateFlags flags,
                                    bool is_internal);

static inline void
radv_rmv_log_event_create(struct radv_device *device, VkEvent event, VkEventCreateFlags flags, bool is_internal)
{
   if (unlikely(device->vk.memory_trace_data.is_enabled))
      radv_rmv_log_event_create_slow(device, event, flags, is_internal);
}

void radv_rmv_log_submit_slow(struct radv_device *device, enum amd_ip_type type);

static inline void
radv_rmv_log_submit(struct radv_device *device, enum amd_ip_type type)
{
   if (unlikely(device->vk.memory_trace_data.is_enabled))
      radv_rmv_log_submit_slow(device, type);
}

void radv_rmv_log_resource_destroy_slow(struct radv_device *device, uint64_t handle);

static inline void
radv_rmv_log_resource_destroy(struct radv_device *device, uint64_t handle)
{
   if (unlikely(device->vk.memory_trace_data.is_enabled && handle != 0))
      radv_rmv_log_resource_destroy_slow(device, handle);
}

#endif /* RADV_RMV_H */
