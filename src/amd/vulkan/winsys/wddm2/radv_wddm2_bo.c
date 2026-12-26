/*
 * Copyright © 2020 Valve Corporation
 *
 * based on amdgpu winsys.
 * Copyright © 2016 Red Hat.
 * Copyright © 2016 Bas Nieuwenhuizen
 * Copyright © 2022 Collabora, Ltd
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

/* Windows headers conflict with Wayland and XLib headers */
#undef VK_USE_PLATFORM_WAYLAND_KHR
#undef VK_USE_PLATFORM_XLIB_KHR
#undef VK_USE_PLATFORM_XLIB_XRANDR_EXT

#include "radv_wddm2_bo.h"
#include "radv_wddm2_bc250.h"
#include "radv_wddm2_wsi_route.h"
#include "util/amdgpu_wddm_stdio.h"
#include "radv_wddm2_cs.h"
#include "util/bc250_env.h"
#include "util/os_time.h"
#include "util/u_debug.h"
#include "util/u_memory.h"

#include <inttypes.h>
#include <stdarg.h>

/* Xlib headers conflict with DXGI headers */
#ifdef Status
#undef Status
#endif

/* Windows headers need to be included dead last because they have lots of
 * #defines which may mess with other included headers.
 */
#ifdef _WIN32
#include <windows.h>
#else
#include "wsl/winadapter.h"
#endif
#include "d3dkmthk.h"

static const bool all_resident = true;

static bool
radv_wddm2_device_is_lost(struct radeon_winsys *rws)
{
   return p_atomic_read(&radv_wddm2_winsys(rws)->allocation_device_removed) != 0;
}

/* Only the exact terminal status changes the existing allocation mapping.
 * vkAllocateMemory and pipeline creation do not admit VK_ERROR_DEVICE_LOST.
 * Keep the loss for radv_device_check_status and return a non-retry create
 * failure. Unknown KMT failures retain their existing allocation result. */
static VkResult
radv_wddm2_allocation_error(struct radv_wddm2_winsys *ws, NTSTATUS status)
{
   if (status == STATUS_DEVICE_REMOVED) {
      p_atomic_set(&ws->allocation_device_removed, 1);
      return VK_ERROR_UNKNOWN;
   }
   return VK_ERROR_OUT_OF_DEVICE_MEMORY;
}

#ifndef STATUS_GRAPHICS_GPU_EXCEPTION_ON_DEVICE
#define STATUS_GRAPHICS_GPU_EXCEPTION_ON_DEVICE ((NTSTATUS)0xC01E0200L)
#endif

/* BD-226: what a failed create attempt leaves for a caller that could ask again. status is the status of
 * the KMT call that refused the attempt, STATUS_SUCCESS when no KMT call did. cleanup_refused is set when
 * the attempt could not destroy its own allocation, which then stays with the ICD on the refused list; it
 * stays set over the attempts of one request. */
struct radv_wddm2_create_outcome {
   NTSTATUS status;
   bool cleanup_refused;
};

/* BD-226: a status after which no allocation is asked again: the device is removed, or it is in the error
 * state in which "it cannot perform any more operations and must be destroyed and re-created"
 * (ref\ddi-display\d3dkmthk.md:5978). Only the removal also latches the loss (radv_wddm2_allocation_error);
 * the error state keeps its existing allocation result, and the next submission reports it. */
static bool
radv_wddm2_status_ends_device(NTSTATUS status)
{
   return status == STATUS_DEVICE_REMOVED || status == STATUS_GRAPHICS_GPU_EXCEPTION_ON_DEVICE;
}

/* Every operation on a device paging queue gets a unique value of the queue's
 * monitored fence, signaled when the operation completes, and zero when it
 * completed immediately ("Device paging queues" in the WDDM docs). A monitored
 * fence value only grows, so waiting for the largest returned value waits for
 * all of them. A later value must never replace an earlier one: a zero or
 * smaller later result would drop the wait for an operation still pending.
 *
 * MapGpuVirtualAddress always reports the value to wait for. MakeResident
 * documents it only for STATUS_PENDING (E_PENDING in the UMD callback). It is
 * taken for any success here, as the d3d10umd shared-surface import does: the
 * field is zero-initialized, and an under-wait lets the GPU touch an unmapped
 * page, which this part cannot recover from.
 */
static inline void
radv_wddm2_require_paging_fence(uint64_t *required, uint64_t value)
{
   *required = MAX2(*required, value);
}

/* BO structs (ws->deferred.pool). A destroyed struct waits behind RADV_WDDM2_BO_POOL_KEEP others before
 * reuse and is freed only with the winsys. A command stream's BO set that still names a destroyed BO (an
 * application or driver fault) then names a BO struct, and the witness's stamp (radv_wddm2_cs.c) writes
 * into it, never into freed memory. Every struct that reached RADV goes back through the pool. */
#define RADV_WDDM2_BO_POOL_KEEP 4096u

static struct radv_wddm2_bo *
radv_wddm2_bo_struct_alloc(struct radv_wddm2_winsys *ws)
{
   struct radv_wddm2_bo *bo = NULL;
   simple_mtx_lock(&ws->deferred.pool_lock);
   if (ws->deferred.pool_count > RADV_WDDM2_BO_POOL_KEEP) {
      bo = list_first_entry(&ws->deferred.pool, struct radv_wddm2_bo, pool_link);
      list_del(&bo->pool_link);
      ws->deferred.pool_count--;
   }
   simple_mtx_unlock(&ws->deferred.pool_lock);
   if (bo)
      memset(bo, 0, sizeof(*bo));
   else
      bo = CALLOC_STRUCT(radv_wddm2_bo);
   return bo;
}

static void
radv_wddm2_bo_struct_free(struct radv_wddm2_winsys *ws, struct radv_wddm2_bo *bo)
{
   bo->destroyed = true;
   simple_mtx_lock(&ws->deferred.pool_lock);
   list_addtail(&bo->pool_link, &ws->deferred.pool);
   ws->deferred.pool_count++;
   simple_mtx_unlock(&ws->deferred.pool_lock);
}

void
radv_wddm2_bo_pool_finish(struct radv_wddm2_winsys *ws)
{
   list_for_each_entry_safe (struct radv_wddm2_bo, bo, &ws->deferred.pool, pool_link)
      FREE(bo);
   list_inithead(&ws->deferred.pool);
   ws->deferred.pool_count = 0;
   simple_mtx_destroy(&ws->deferred.pool_lock);
   free(ws->active_primaries.entries);
   ws->active_primaries.entries = NULL;
   ws->active_primaries.count = 0;
   ws->active_primaries.cap = 0;
   simple_mtx_destroy(&ws->active_primaries.lock);
}

static bool
radv_wddm2_active_primary_add(struct radv_wddm2_winsys *ws, uint32_t handle, uint64_t *out_id)
{
   simple_mtx_lock(&ws->active_primaries.lock);
   if (ws->active_primaries.count == ws->active_primaries.cap) {
      const uint32_t new_cap = ws->active_primaries.cap ? ws->active_primaries.cap * 2u : 8u;
      void *grown = realloc(ws->active_primaries.entries, new_cap * sizeof(*ws->active_primaries.entries));
      if (!grown) {
         simple_mtx_unlock(&ws->active_primaries.lock);
         return false;
      }
      ws->active_primaries.entries = grown;
      ws->active_primaries.cap = new_cap;
   }
   const uint64_t id = ++ws->active_primaries.next_id;
   ws->active_primaries.entries[ws->active_primaries.count].handle = handle;
   ws->active_primaries.entries[ws->active_primaries.count].primary_id = id;
   ws->active_primaries.count++;
   simple_mtx_unlock(&ws->active_primaries.lock);
   *out_id = id;
   return true;
}

static void
radv_wddm2_active_primary_remove(struct radv_wddm2_winsys *ws, uint32_t handle, uint64_t primary_id)
{
   if (!handle || !primary_id)
      return;
   simple_mtx_lock(&ws->active_primaries.lock);
   for (uint32_t i = 0; i < ws->active_primaries.count; i++) {
      if (ws->active_primaries.entries[i].handle == handle &&
          ws->active_primaries.entries[i].primary_id == primary_id) {
         ws->active_primaries.entries[i] = ws->active_primaries.entries[--ws->active_primaries.count];
         break;
      }
   }
   simple_mtx_unlock(&ws->active_primaries.lock);
}

bool
radv_wddm2_primary_is_active(struct radv_wddm2_winsys *ws, uint32_t handle, uint64_t primary_id)
{
   if (!handle || !primary_id || p_atomic_read(&ws->host_primary_count) == 0)
      return false;
   bool found = false;
   simple_mtx_lock(&ws->active_primaries.lock);
   for (uint32_t i = 0; i < ws->active_primaries.count; i++) {
      if (ws->active_primaries.entries[i].handle == handle &&
          ws->active_primaries.entries[i].primary_id == primary_id) {
         found = true;
         break;
      }
   }
   simple_mtx_unlock(&ws->active_primaries.lock);
   return found;
}

#pragma pack(push, 4)
struct create_alloc_pdata {
   uint32_t adapter_id;
   uint32_t _dw1;
   uint32_t flags; // 0x80
   uint32_t checksum;
   uint32_t reserved[11];
   uint32_t pdata_size;
};

struct alloc_header {
   uint32_t entry_size[4];
   uint32_t adapter_id;
   uint32_t checksum;
   uint32_t reserved[9];
   uint32_t num_entries;
};

struct alloc_bo_info {
   uint32_t section_size;
   uint32_t _dw1;
   uint32_t flags;
   uint32_t size;
   uint32_t alignment;
   uint32_t priority;
   uint8_t heaps[4];
   uint32_t _unknown[16];
   uint32_t flags2;
   uint64_t phys_size;
   uint64_t va_addr;
   uint64_t va_size;
   uint32_t reserved[2];
};

struct alloc_surf {
   uint32_t section_size;
   uint32_t flags;
   uint32_t swizzle_mode; // linear = 0x20
   uint32_t resource_type;
   uint32_t format;
   uint32_t width;
   uint32_t height;
   uint32_t width_in_texels;
   uint32_t height_in_texels;
   uint32_t depth;
   uint32_t slice_size;
   uint32_t _unknown0[16];
   uint32_t width2;
   uint32_t height2;
   uint32_t depth2;
   uint32_t size;
   uint32_t _unknown1[41];
};

struct alloc_metadata  {
   uint32_t section_size;
   uint32_t _pad;
   uint64_t va_addr;
   uint64_t va_size;
   uint32_t _unknown0[45];
   uint32_t mtype;
   uint32_t flags;
   uint32_t mall_policy;
   uint32_t mall_range[2];
   uint32_t _unknown2[13];
};

struct alloc_entry {
   uint32_t entry_size;
   uint32_t enabled_sections;
   struct alloc_bo_info bo_info;
   uint32_t num_planes;
   uint32_t _unknown0[2];
   uint16_t samples;
   uint16_t mask;
   uint32_t mip_levels;
   uint32_t layers;
   uint32_t _unknown1[4];
   uint32_t metadata_offset;
   uint32_t _unknown2[2];
   uint32_t version;
   uint32_t _unknown3;
};
#pragma pack(pop)

static inline uint32_t
calculate_checksum(const uint32_t *data, size_t dword_count)
{
   uint32_t acc[8] = {0};

   for (size_t i = 0; i < dword_count; i++)
      acc[i % 8] += i ^ data[i];
   return acc[0] + acc[1] + acc[2] + acc[3] + acc[4] + acc[5] + acc[6] + acc[7];
}

enum alloc_entry_section {
   ALLOC_SECTION_METADATA = 0x1,
   ALLOC_SECTION_SURF = 0xc,
};

enum alloc_flags {
   ALLOC_FLAG_NOT_VIRTUAL = 0x2000,
   ALLOC_FLAG_UDMA_BUFFER = 0x40000,
   ALLOC_FLAG_HOST_ALLOCATED = 0x4000000,
   ALLOC_FLAG_CPU_VISIBLE = 0x20000000,
   ALLOC_FLAG_SHARED = 0x80000000,
};

enum alloc_heap {
   ALLOC_HEAP_LOCAL = 0,
   ALLOC_HEAP_INVISIBLE = 1,
   ALLOC_HEAP_GART_USWC = 2,
   ALLOC_HEAP_GART_CACHEABLE = 3,
};

#define ADD_HEAP(heap) \
   do { \
      bo_info->flags |= 1 << ALLOC_HEAP_##heap; \
      bo_info->heaps[heap_count++] = ALLOC_HEAP_##heap + 1; \
   } while (0)

static void
fill_alloc_heaps(struct radv_wddm2_winsys *ws, enum radeon_bo_domain initial_domain, enum radeon_bo_flag flags,
                 bool host_allocated, struct alloc_bo_info *bo_info)
{
   uint32_t heap_count = 0;

   if (initial_domain & RADEON_DOMAIN_VRAM) {
      assert(!host_allocated);
      if (!(flags & RADEON_FLAG_CPU_ACCESS))
         ADD_HEAP(INVISIBLE);
      if (!(flags & RADEON_FLAG_NO_CPU_ACCESS))
         ADD_HEAP(LOCAL);
   }

   if (initial_domain & RADEON_DOMAIN_GTT || initial_domain == 0) {
      if (!(flags & RADEON_FLAG_GTT_WC))
         ADD_HEAP(GART_CACHEABLE);
      if (!host_allocated)
         ADD_HEAP(GART_USWC);
   }
}

#define ADD_SECTION(section) \
   do { \
      section = (struct alloc_##section *)pdata; \
      pdata += sizeof(struct alloc_##section); \
      entry_size += sizeof(struct alloc_##section); \
   } while (0)

#define ADD_OPT_SECTION(section, type) \
   do { \
      entry->enabled_sections |= ALLOC_SECTION_##type; \
      ADD_SECTION(section); \
      section->section_size = sizeof(struct alloc_##section); \
   } while (0)

static uint32_t
fill_alloc_pdata(struct radv_wddm2_winsys *ws, uint64_t size, unsigned alignment,
                 enum radeon_bo_domain initial_domain, enum radeon_bo_flag flags,
                 unsigned priority, uint64_t address, void *cpu_ptr, uint8_t *pdata)
{
   struct alloc_header *header = (struct alloc_header *)pdata;
   struct alloc_entry *entry;
   struct alloc_surf *surf;
   struct alloc_metadata *metadata;
   uint32_t entry_size = 0;

   pdata += sizeof(struct alloc_header);
   ADD_SECTION(entry);

   // BO info
   entry->bo_info.section_size = sizeof(struct alloc_bo_info);
   entry->bo_info.flags = (flags & RADEON_FLAG_VIRTUAL) ? 0 : ALLOC_FLAG_NOT_VIRTUAL;
   if (!(flags & RADEON_FLAG_NO_INTERPROCESS_SHARING))
      entry->bo_info.flags |= ALLOC_FLAG_SHARED;
   if (!(flags & RADEON_FLAG_NO_CPU_ACCESS))
      entry->bo_info.flags |= ALLOC_FLAG_CPU_VISIBLE;
   if (cpu_ptr)
      entry->bo_info.flags |= ALLOC_FLAG_HOST_ALLOCATED;
   entry->bo_info.size = size;
   entry->bo_info.alignment = alignment;
   entry->bo_info.priority = 0x5;
   if (cpu_ptr)
      entry->bo_info.priority |= 0x800;
   entry->bo_info.phys_size = size;
   entry->bo_info.va_size = size;
   entry->bo_info.va_addr = address;
   entry->bo_info.flags2 = 0x1000000;
   fill_alloc_heaps(ws, initial_domain, flags, cpu_ptr != NULL, &entry->bo_info);

   if (!(flags & RADEON_FLAG_NO_INTERPROCESS_SHARING)) {
      entry->num_planes = 1;
      entry->mip_levels = 1;
      entry->layers = 1;
      entry->samples = 1;

      ADD_OPT_SECTION(surf, SURF);
      surf->flags = 0x20000; // typed?
      surf->swizzle_mode = 0x20; // linear
      surf->resource_type = 1; // 1D
      surf->width = size;
      surf->height = 1;
      surf->width_in_texels = size;
      surf->height_in_texels = 1;
      surf->depth = 1;
      surf->slice_size = size;
      surf->width2 = size;
      surf->height2 = 1;
      surf->depth2 = 1;
      surf->size = size;
   }

   // Metadata
   entry->metadata_offset = entry_size;
   ADD_OPT_SECTION(metadata, METADATA);
   metadata->va_addr = address;
   metadata->va_size = size;
   if (flags & RADEON_FLAG_NO_CPU_ACCESS)
      metadata->flags |= 0x2000; // no CPU access
   if (flags & RADEON_FLAG_GL2_BYPASS) {
      metadata->mtype = 0x4; // L2_UNCACHED;
      metadata->mall_policy = 0x1; // never
   }

   entry->version = 0x9;
   entry->entry_size = entry_size;

   header->entry_size[0] = entry_size;
   header->adapter_id = 0;
   header->num_entries = 1;
   header->checksum = calculate_checksum((const uint32_t *)header, sizeof(*header) / 4);

   return entry_size + sizeof(*header);
}

static uint64_t
radv_wddm2_get_optimal_vm_alignment(struct radv_wddm2_winsys *ws, uint64_t size, unsigned alignment)
{
   uint64_t vm_alignment = alignment;

   /* Increase the VM alignment for faster address translation. */
   if (size >= ws->gpu_info.pte_fragment_size)
      vm_alignment = MAX2(vm_alignment, ws->gpu_info.pte_fragment_size);

   /* Gfx9: Increase the VM alignment to the most significant bit set
    * in the size for faster address translation.
    */
   if (ws->gpu_info.gfx_level >= GFX9) {
      unsigned msb = util_last_bit64(size); /* 0 = no bit is set */
      uint64_t msb_alignment = msb ? 1ull << (msb - 1) : 0;

      vm_alignment = MAX2(vm_alignment, msb_alignment);
   }
   return vm_alignment;
}

static inline void
radv_wddm2_note_paging_fence(struct radv_wddm2_winsys *ws, struct radv_wddm2_bo *bo, uint64_t fence)
{
   if (!fence)
      return;
   if (bo && fence > bo->paging_fence)
      bo->paging_fence = fence;
   uint64_t cur = p_atomic_read(&ws->paging_fence_target);
   while (fence > cur && p_atomic_cmpxchg(&ws->paging_fence_target, cur, fence) != cur)
      cur = p_atomic_read(&ws->paging_fence_target);
}

static NTSTATUS
radv_wddm2_wait_paging_fence_cpu(struct radv_wddm2_winsys *ws, uint64_t fence)
{
   if (!fence)
      return STATUS_SUCCESS;
   if (ws->paging_fence_cpu_va) {
      const uint64_t seen = p_atomic_read(ws->paging_fence_cpu_va);
      if (seen != UINT64_MAX && seen >= fence)
         return STATUS_SUCCESS;
   }
   const D3DKMT_WAITFORSYNCHRONIZATIONOBJECTFROMCPU wait = {
      .hDevice = ws->device_h,
      .ObjectCount = 1,
      .ObjectHandleArray = &ws->paging_fence_h,
      .FenceValueArray = &fence,
   };
   return BC250_WDDM_CALL(&ws->host, WaitForSynchronizationObjectFromCpu, &wait);
}

static uint64_t
radv_wddm2_reserve_va_range(struct radv_wddm2_winsys *ws, struct radv_wddm2_bo *bo,
                           uint64_t size, unsigned alignment, enum radeon_bo_flag flags,
                           uint64_t address)
{
   /* WDDM reservations use 64 KiB granularity. Preserve the whole reservation
    * when a larger resource alignment requires an aligned interior address.
    * The OS owns VA placement; its reservation also excludes ordinary BO maps.
    * Local WDK26100: D3DDDI_RESERVEGPUVIRTUALADDRESS / FreeGpuVirtualAddress.
    */
   const unsigned granularity = 65536;
   uint64_t min, max;
   NTSTATUS status;

   alignment = MAX2(alignment, granularity);
   /* Vulkan sparse-binding images can occupy fewer than64KiB. WDDM rounds
    * the reservation, not the resource or its4KiB mapping/binding granularity. */
   if (!size || (size & 4095) || size > UINT64_MAX - (granularity - 1) ||
       (alignment & (alignment - 1)) || (address & (alignment - 1)))
      return 0;
   const uint64_t reserved_size = align64(size, granularity);
   if (reserved_size > UINT64_MAX - (alignment - granularity))
      return 0;

   if (flags & RADEON_FLAG_32BIT) {
      min = RADV_WDDM2_32BIT_HEAP_START;
      max = RADV_WDDM2_HEAP_START;
   } else if (flags & RADEON_FLAG_REPLAYABLE) {
      min = RADV_WDDM2_REPLAY_HEAP_START;
      max = min + (4ull << 32);
   } else {
      min = RADV_WDDM2_HEAP_START;
      max = RADV_WDDM2_REPLAY_HEAP_START;
   }

   if (address && (address < min || address >= max || reserved_size > max - address))
      return 0;

   D3DDDI_RESERVEGPUVIRTUALADDRESS reserve = {
      /* The current D3DKMT contract uses hAdapter, not obsolete hPagingQueue. */
      .hAdapter = ws->adapter_h,
      .BaseAddress = address,
      .MinimumAddress = min,
      .MaximumAddress = max,
      .Size = reserved_size + (address ? 0 : alignment - granularity),
   };
   status = BC250_WDDM_CALL(&ws->host, ReserveGpuVirtualAddress, &reserve);
   if (!NT_SUCCESS(status))
      return 0;

   const uint64_t va = align64(reserve.VirtualAddress, alignment);
   D3DDDI_MAPGPUVIRTUALADDRESS map = {
      .hPagingQueue = ws->paging_queue_h,
      .BaseAddress = va,
      .SizeInPages = size / 4096,
      .Protection = {
         .Zero = 1,
      },
   };
   status = BC250_WDDM_CALL(&ws->host, MapGpuVirtualAddress, &map);
   if (NT_SUCCESS(status)) {
      /* Initial zero mapping is asynchronous, just like physical BO mapping.
       * Wait here so subsequent UpdateGpuVirtualAddress calls on this sparse BO are ordered. */
      status = radv_wddm2_wait_paging_fence_cpu(ws, map.PagingFenceValue);
   }
   if (!NT_SUCCESS(status)) {
      const D3DKMT_FREEGPUVIRTUALADDRESS release = {
         .hAdapter = ws->adapter_h,
         .BaseAddress = reserve.VirtualAddress,
         .Size = reserve.Size,
      };
      BC250_WDDM_CALL(&ws->host, FreeGpuVirtualAddress, &release);
      return 0;
   }

   bo->reserved_va = reserve.VirtualAddress;
   bo->reserved_size = reserve.Size;
   return va;
}

/* Same two-view policy as radv_amdgpu_bo.c, using WDDM-owned reservations.
 * The compiler clears the control bit for scalar loads; vector loads/stores keep
 * the high PRT view. Low unbound ranges reference an actual read-only zero BO.
 */
static VkResult
radv_wddm2_init_null_prt_bo(struct radv_wddm2_winsys *ws)
{
   VkResult result = VK_SUCCESS;
   simple_mtx_lock(&ws->null_prt.lock);
   if (!ws->null_prt.bo) {
      struct radeon_winsys_bo *bo = NULL;
      result = ws->base.buffer_create(&ws->base, 8 * 1024 * 1024, 65536, RADEON_DOMAIN_VRAM,
                                      RADEON_FLAG_CPU_ACCESS | RADEON_FLAG_READ_ONLY |
                                         RADEON_FLAG_NO_INTERPROCESS_SHARING | RADEON_FLAG_PREFER_LOCAL_BO |
                                         RADEON_FLAG_INTERNAL,
                                      RADV_BO_PRIORITY_VIRTUAL, 0, NULL, &bo);
      if (result == VK_SUCCESS) {
         /* BC2A does not implement ZERO_VRAM: initialise explicitly before
          * publishing the shared object. Drain WC CPU stores before unlocking.
          */
         void *map = ws->base.buffer_map(&ws->base, bo, false, NULL);
         if (map) {
            memset(map, 0, bo->size);
            MemoryBarrier();
            ws->base.buffer_unmap(&ws->base, bo, false);
            ws->null_prt.bo = bo;
         } else {
            ws->base.buffer_destroy(&ws->base, bo);
            result = VK_ERROR_MEMORY_MAP_FAILED;
         }
      }
   }
   simple_mtx_unlock(&ws->null_prt.lock);
   return result;
}

static bool
radv_wddm2_init_sparse_alias(struct radv_wddm2_winsys *ws, struct radv_wddm2_bo *bo)
{
   const uint64_t low = bo->base.va;
   const uint64_t high = low | RADV_WDDM2_PRT_CONTROL_MASK;
   D3DDDI_RESERVEGPUVIRTUALADDRESS reserve = {
      .hAdapter = ws->adapter_h,
      .BaseAddress = high,
      .Size = align64(bo->base.size, 65536),
   };
   NTSTATUS status = BC250_WDDM_CALL(&ws->host, ReserveGpuVirtualAddress, &reserve);
   if (!NT_SUCCESS(status))
      return false;
   bo->sparse_high_va = high;

   D3DDDI_MAPGPUVIRTUALADDRESS map = {
      .hPagingQueue = ws->paging_queue_h,
      .BaseAddress = high,
      .SizeInPages = bo->base.size / 4096,
      .Protection.Zero = 1,
   };
   status = BC250_WDDM_CALL(&ws->host, MapGpuVirtualAddress, &map);
   if (!NT_SUCCESS(status))
      return false;

   uint64_t fence = map.PagingFenceValue;
   for (uint64_t offset = 0; offset < bo->base.size;) {
      const uint64_t bytes = MIN2(bo->base.size - offset, ws->null_prt.bo->size);
      map = (D3DDDI_MAPGPUVIRTUALADDRESS){
         .hPagingQueue = ws->paging_queue_h,
         .BaseAddress = low + offset,
         .hAllocation = ws->null_prt.bo->handle,
         .SizeInPages = bytes / 4096,
         /* Read-only; every chunk aliases offset zero of the shared BO. */
      };
      status = BC250_WDDM_CALL(&ws->host, MapGpuVirtualAddress, &map);
      if (!NT_SUCCESS(status))
         return false;
      radv_wddm2_require_paging_fence(&fence, map.PagingFenceValue);
      offset += bytes;
   }

   /* One paging-queue wait covers both initial views, not one per zero chunk. */
   status = radv_wddm2_wait_paging_fence_cpu(ws, fence);
   if (!NT_SUCCESS(status))
      return false;
   bo->base.va = high;
   return true;
}

static VkResult
radv_wddm2_virtual_bo_create(struct radeon_winsys *_ws, uint64_t size, unsigned alignment,
                             enum radeon_bo_domain initial_domain, enum radeon_bo_flag flags,
                             unsigned priority, uint64_t address, struct radeon_winsys_bo **out_bo)
{
   struct radv_wddm2_winsys *ws = radv_wddm2_winsys(_ws);
   struct radv_wddm2_bo *bo;
   VkResult result;

   /* Courtesy for users using NULL to check if they need to destroy the BO. */
   *out_bo = NULL;
   if (flags & RADEON_FLAG_WDDM2_HISTORY_BUFFER)
      return VK_ERROR_FEATURE_NOT_PRESENT;

   bo = radv_wddm2_bo_struct_alloc(ws);
   if (!bo)
      return VK_ERROR_OUT_OF_HOST_MEMORY;

   bo->base.initial_domain = initial_domain;
   bo->account_domain = initial_domain;
   bo->ws = ws;
   bo->flags = flags;
   bo->priority = MIN2(priority, UINT8_MAX);
   bo->base.is_virtual = true;
   bo->base.size = size;
   bo->emulate_sparse_residency = flags & RADEON_FLAG_EMULATE_SPARSE_RESIDENCY;
   if (bo->emulate_sparse_residency) {
      result = radv_wddm2_init_null_prt_bo(ws);
      if (result != VK_SUCCESS)
         goto error_va_reserve;
      address &= ~RADV_WDDM2_PRT_CONTROL_MASK;
   }
   bo->base.va = radv_wddm2_reserve_va_range(ws, bo, size, alignment, flags, address);
   if (bo->base.va == 0) {
      result = VK_ERROR_OUT_OF_DEVICE_MEMORY;
      goto error_va_reserve;
   }

   if (bo->emulate_sparse_residency && !radv_wddm2_init_sparse_alias(ws, bo)) {
      const D3DKMT_FREEGPUVIRTUALADDRESS low = {
         .hAdapter = ws->adapter_h,
         .BaseAddress = bo->reserved_va,
         .Size = bo->reserved_size,
      };
      BC250_WDDM_CALL(&ws->host, FreeGpuVirtualAddress, &low);
      if (bo->sparse_high_va) {
         const D3DKMT_FREEGPUVIRTUALADDRESS high = {
            .hAdapter = ws->adapter_h,
            .BaseAddress = bo->sparse_high_va,
            .Size = align64(bo->base.size, 65536),
         };
         BC250_WDDM_CALL(&ws->host, FreeGpuVirtualAddress, &high);
      }
      result = VK_ERROR_OUT_OF_DEVICE_MEMORY;
      goto error_va_reserve;
   }

   *out_bo = &bo->base;
   return VK_SUCCESS;

error_va_reserve:
   radv_wddm2_bo_struct_free(ws, bo);
   return result;
}

/* Match amdgpu's initial-domain accounting. Imported/borrowed BOs without
 * NO_CPU_ACCESS belong to visible VRAM; virtual reservations have no backing.
 * Publish only fully constructed BOs. Failed teardown retains its byte charge.
 */
static void
radv_wddm2_bo_account(struct radv_wddm2_winsys *ws, struct radv_wddm2_bo *bo, bool add)
{
   if (bo->base.is_virtual)
      return;
   const uint64_t bytes = bo->base.size;
   const uint64_t delta = add ? bytes : (uint64_t)0 - bytes;
   const enum radeon_bo_domain domain = bo->account_domain ? bo->account_domain : bo->base.initial_domain;
   if (domain & RADEON_DOMAIN_VRAM) {
      if (bo->flags & RADEON_FLAG_NO_CPU_ACCESS)
         p_atomic_add(&ws->allocated_vram, delta);
      else
         p_atomic_add(&ws->allocated_vram_vis, delta);
   }
   if (domain & RADEON_DOMAIN_GTT)
      p_atomic_add(&ws->allocated_gtt, delta);
}

static void radv_wddm2_bo_keep_refused(struct radv_wddm2_winsys *ws, struct radv_wddm2_bo *bo, NTSTATUS status);
static void radv_wddm2_bo_keep_va_refused(struct radv_wddm2_winsys *ws, struct radv_wddm2_bo *bo, const char *call,
                                          NTSTATUS status);

/* outcome (may be NULL): what a failure left (struct radv_wddm2_create_outcome). */
static bool radv_wddm2_bo_cache_try_acquire(struct radv_wddm2_winsys *ws, uint64_t phys_size, uint32_t phys_alignment,
                                            enum radeon_bo_domain initial_domain,
                                            enum radeon_bo_domain account_domain,
                                            enum radeon_bo_flag flags, unsigned priority,
                                            struct radeon_winsys_bo **out_bo);
static bool radv_wddm2_bo_cache_purge(struct radv_wddm2_winsys *ws, bool all);

static VkResult
radv_wddm2_bo_create_internal(struct radeon_winsys *_ws, uint64_t size, unsigned alignment,
                              enum radeon_bo_domain initial_domain, enum radeon_bo_domain account_domain,
                              enum radeon_bo_flag flags, unsigned priority, uint64_t address, void *cpu_ptr,
                              struct radeon_winsys_bo **out_bo, struct radv_wddm2_create_outcome *outcome)
{
   struct radv_wddm2_winsys *ws = radv_wddm2_winsys(_ws);
   struct radv_wddm2_bo *bo;
   NTSTATUS status;
   VkResult result;

   /* Courtesy for users using NULL to check if they need to destroy the BO. */
   *out_bo = NULL;
   if (outcome)
      outcome->status = STATUS_SUCCESS;

   /* The contract has no userptr allocation. A normal BO would be the wrong object. */
   if (radv_wddm2_device_is_lost(_ws))
      return VK_ERROR_UNKNOWN;
   if (ws->bc250 && cpu_ptr)
      return VK_ERROR_FEATURE_NOT_PRESENT;
   if (flags & RADEON_FLAG_WDDM2_HISTORY_BUFFER) {
      if (!ws->bc250 || cpu_ptr || !(flags & RADEON_FLAG_NO_INTERPROCESS_SHARING) ||
          !(flags & RADEON_FLAG_CPU_ACCESS) || (flags & (RADEON_FLAG_NO_CPU_ACCESS | RADEON_FLAG_VIRTUAL)))
         return VK_ERROR_FEATURE_NOT_PRESENT;
      initial_domain = RADEON_DOMAIN_GTT;
      account_domain = RADEON_DOMAIN_GTT;
      flags &= ~RADEON_FLAG_GTT_WC;
   }
   if (address && (address >= RADV_WDDM2_PRT_CONTROL_MASK ||
                   size > RADV_WDDM2_PRT_CONTROL_MASK - address))
      return VK_ERROR_INVALID_OPAQUE_CAPTURE_ADDRESS;

   /* Request explicit VA reservation when MapGpuVirtualAddress(.BaseAddress = 0) cannot be
    * relied on to satisfy the caller's alignment:
    * - Any 32-bit BO requesting > 4 KiB alignment (e.g. GFX11 ge_rings_bo at 2 MiB, where
    *   SPI_ATTRIBUTE_RING_BASE truncates bits [15:0] and 4 KiB BOs share the 32-bit heap).
    * - Any 64-bit BO with size >= alignment requesting > 64 KiB alignment (e.g. GFX11
    *   SW_256KB_* vkAllocateMemory at 256 KiB, while keeping small < 256 KiB buffer
    *   allocations on R1).
    * 64-bit 64 KiB allocations (BC-250 vkAllocateMemory where max_alignment == 64 KiB) stay
    * on the R1 fast path because bc250kmd honors BC2A.phys_alignment / info->Alignment up to
    * 1 MiB and BC-250 keeps ordinary device memory out of R2 deferred holds.
    * Replay-phase BOs (address != 0) already pass their exact BaseAddress; capture-phase
    * RADEON_FLAG_REPLAYABLE BOs (address == 0) take aligned reservation here as well. */
   const bool need_aligned_va =
      !address &&
      (((flags & RADEON_FLAG_32BIT) && alignment > 4096u) ||
       (alignment > 65536u && size >= alignment));
   if (need_aligned_va && ((alignment & (alignment - 1u)) != 0 || size == 0))
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;

   uint32_t phys_alignment = MAX2(alignment, 0x1000);
   if (initial_domain & RADEON_DOMAIN_VRAM) {
      if (size >= 0x10000)
         phys_alignment = MAX2(phys_alignment, 0x10000);
      if (size >= 0x40000)
         phys_alignment = MAX2(phys_alignment, 0x40000);
   }
   if (need_aligned_va && size > UINT64_MAX - (phys_alignment - 1u))
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;

   const uint64_t phys_size = align64(size, phys_alignment);

   const enum radeon_bo_domain eff_account_domain = account_domain ? account_domain : initial_domain;

   if (!cpu_ptr && !address &&
       radv_wddm2_bo_cache_try_acquire(ws, phys_size, phys_alignment, initial_domain, eff_account_domain, flags,
                                       priority, out_bo))
      return VK_SUCCESS;

   bo = radv_wddm2_bo_struct_alloc(ws);
   if (!bo)
      return VK_ERROR_OUT_OF_HOST_MEMORY;

   bo->base.initial_domain = initial_domain;
   bo->account_domain = eff_account_domain;
   bo->ws = ws;
   bo->flags = flags;
   bo->priority = MIN2(priority, UINT8_MAX);
   bo->phys_alignment = phys_alignment;
   bo->is_history_buffer = !!(flags & RADEON_FLAG_WDDM2_HISTORY_BUFFER);

   uint8_t alloc_pdata[824] = {0};
   uint32_t pdata_size;
   if (ws->bc250) {
      struct bc250_alloc_blob blob;
      memset(&blob, 0, sizeof(blob));
      blob.magic = BC250_ALLOC_MAGIC;
      /* BC2A v2 makes cache intent explicit; v1 KMD allocations retain WC. */
      blob.version = 2;
      blob.size = sizeof(blob);
      blob.alloc_size = phys_size;
      blob.phys_alignment = phys_alignment;
      blob.preferred_heap = (initial_domain & RADEON_DOMAIN_VRAM) ? BC250_HEAP_VRAM : BC250_HEAP_GTT;
      /* AMDGPU_GEM_CREATE_CPU_ACCESS_REQUIRED / NO_CPU_ACCESS / CPU_GTT_USWC,
       * matching radv_amdgpu_bo.c. Other GEM flags have no new WDDM policy here. */
      if (flags & RADEON_FLAG_CPU_ACCESS)
         blob.gem_flags |= 1ull << 0;
      if (flags & RADEON_FLAG_NO_CPU_ACCESS)
         blob.gem_flags |= 1ull << 1;
      if (flags & RADEON_FLAG_GTT_WC)
         blob.gem_flags |= 1ull << 2;
      blob.requested_va = address;
      blob.va_size = phys_size;
      if (address)
         blob.flags = BC250_A_EXACT_VA;
      if (flags & RADEON_FLAG_WDDM2_HISTORY_BUFFER) {
         if (blob.flags & (BC250_A_SHARED | BC250_A_SCANOUT)) {
            result = VK_ERROR_FEATURE_NOT_PRESENT;
            goto error_ptr_alloc;
         }
         blob.version = BC250_ALLOC_VERSION_HISTORY_BUFFER;
         blob.flags |= BC250_A_HISTORY_BUFFER;
         blob.preferred_heap = BC250_HEAP_GTT;
         /* Cached CPU-visible GTT: set CPU_ACCESS_REQUIRED (bit 0), clear NO_CPU_ACCESS (bit 1) and USWC (bit 2). */
         blob.gem_flags = (blob.gem_flags & ~((1ull << 1) | (1ull << 2))) | (1ull << 0);
      }
      _Static_assert(sizeof(blob) == 192, "BC2A is 192 bytes");
      _Static_assert(sizeof(blob) <= sizeof(alloc_pdata), "BC2A fits the allocation private buffer");
      memcpy(alloc_pdata, &blob, sizeof(blob));
      pdata_size = sizeof(blob);
   } else {
      pdata_size = fill_alloc_pdata(ws, phys_size, phys_alignment, initial_domain,
                                    flags, priority, address, cpu_ptr, alloc_pdata);
   }

   D3DDDI_ALLOCATIONINFO2 alloc_info = {
      .pSystemMem = cpu_ptr,
      .pPrivateDriverData = alloc_pdata,
      .PrivateDriverDataSize = pdata_size,
      .VidPnSourceId = 0xffffffff,
      .Priority = D3DDDI_ALLOCATIONPRIORITY_NORMAL,
   };

   struct create_alloc_pdata create_pdata = {
      .adapter_id = 0,
      .flags = 0x80,
      .pdata_size = pdata_size,
   };
   create_pdata.checksum =
      calculate_checksum((const uint32_t *)&create_pdata, sizeof(create_pdata) / 4);

   D3DKMT_CREATEALLOCATION create = {
      .hDevice = ws->device_h,
      .pPrivateDriverData = &create_pdata,
      .PrivateDriverDataSize = sizeof(create_pdata),
      .NumAllocations = 1,
      .pAllocationInfo2 = &alloc_info,
      .Flags = {
         .CreateResource = 1,
         .CreateShared = !(flags & RADEON_FLAG_NO_INTERPROCESS_SHARING),
         .NonSecure = 1,
      }
   };

#if 0
   fprintf(stdout, "pArgs (%zi bytes):\n", sizeof(create));
   print_hex_data(stdout, &create, sizeof(create));
   fprintf(stdout, "pPrivateDriverData (%zi bytes):\n", sizeof(create_pdata));
   print_hex_data(stdout, &create_pdata, sizeof(create_pdata));
   fprintf(stdout, "child (%zi bytes):\n", sizeof(alloc_info));
   print_hex_data(stdout, &alloc_info, sizeof(alloc_info));
   fprintf(stdout, "child.pPrivateDriverData (%i bytes):\n", pdata_size);
   print_hex_data(stdout, alloc_pdata, pdata_size);
   fflush(stdout);
#endif

   status = BC250_WDDM_CALL(&ws->host, CreateAllocation2, &create);
   if (!NT_SUCCESS(status)) {
      amdgpu_wddm_log("CreateAllocation2 failed 0x%X\n", status);
      result = radv_wddm2_allocation_error(ws, status);
      if (outcome)
         outcome->status = status;
      goto error_ptr_alloc;
   }

   bo->base.obj_id = alloc_info.hAllocation;
   bo->base.size = phys_size;
   bo->base.handle = alloc_info.hAllocation;
   amdgpu_wddm_log("allocation handle=0x%x\n", bo->base.handle);

   const D3DKMT_DESTROYALLOCATION2 destroy = {
      .hDevice = ws->device_h,
      .phAllocationList = &bo->base.handle,
      .AllocationCount = 1,
   };

   D3DGPU_VIRTUAL_ADDRESS min = flags & RADEON_FLAG_32BIT ? RADV_WDDM2_32BIT_HEAP_START : RADV_WDDM2_HEAP_START;
   if (flags & RADEON_FLAG_REPLAYABLE)
      min = RADV_WDDM2_REPLAY_HEAP_START;
   D3DGPU_VIRTUAL_ADDRESS max = flags & RADEON_FLAG_32BIT ? RADV_WDDM2_HEAP_START : RADV_WDDM2_REPLAY_HEAP_START;
   if (flags & RADEON_FLAG_REPLAYABLE)
      max = RADV_WDDM2_REPLAY_HEAP_START + (4ull << 32);

   uint64_t map_base = address;
   uint64_t paging_fence_value = 0;
   if (need_aligned_va) {
      /* WDDM MapGpuVirtualAddress with BaseAddress == 0 allocates at 4 KiB granularity.
       * Reserve a 64 KiB-multiple range via ReserveGpuVirtualAddress (d3dukmdt.md:5208-5226)
       * with full va_alignment headroom (matching d3d12/paging.h) so even a 4 KiB-aligned
       * VirtualAddress return guarantees [aligned_va, aligned_va + phys_size) fits inside
       * the reservation. */
      const uint64_t granularity = 65536ull;
      const uint64_t va_alignment = MAX2((uint64_t)alignment, granularity);
      if (!phys_size || (phys_size & 4095ull) != 0 || phys_size > UINT64_MAX - (granularity - 1ull)) {
         status = STATUS_INVALID_PARAMETER;
         result = VK_ERROR_OUT_OF_DEVICE_MEMORY;
         goto error_va_alloc;
      }
      const uint64_t aligned_size = align64(phys_size, granularity);
      if (aligned_size > UINT64_MAX - va_alignment) {
         status = STATUS_INVALID_PARAMETER;
         result = VK_ERROR_OUT_OF_DEVICE_MEMORY;
         goto error_va_alloc;
      }
      const uint64_t reserve_size = aligned_size + va_alignment;
      if (min >= max || reserve_size > max - min) {
         status = STATUS_NO_MEMORY;
         result = VK_ERROR_OUT_OF_DEVICE_MEMORY;
         goto error_va_alloc;
      }

      D3DDDI_RESERVEGPUVIRTUALADDRESS reserve = {
         .hAdapter = ws->adapter_h,
         .BaseAddress = 0,
         .MinimumAddress = min,
         .MaximumAddress = max,
         .Size = reserve_size,
      };
      status = BC250_WDDM_CALL(&ws->host, ReserveGpuVirtualAddress, &reserve);
      if (!NT_SUCCESS(status)) {
         amdgpu_wddm_log("reserving %" PRIu64 " aligned bytes failed: 0x%X\n", reserve_size, status);
         result = radv_wddm2_allocation_error(ws, status);
         goto error_va_alloc;
      }
      if (reserve.VirtualAddress) {
         bo->reserved_va = reserve.VirtualAddress;
         bo->reserved_size = reserve.Size;
      }

      if (!reserve.VirtualAddress || reserve.Size < reserve_size ||
          reserve.VirtualAddress < min || reserve.VirtualAddress > max ||
          reserve.Size > max - reserve.VirtualAddress ||
          reserve.VirtualAddress > UINT64_MAX - (va_alignment - 1ull)) {
         status = STATUS_INVALID_PARAMETER;
         result = VK_ERROR_OUT_OF_DEVICE_MEMORY;
         goto error_va_alloc;
      }
      const uint64_t aligned_va = align64(reserve.VirtualAddress, va_alignment);
      if (aligned_va < reserve.VirtualAddress ||
          aligned_va > reserve.VirtualAddress + reserve.Size ||
          phys_size > (reserve.VirtualAddress + reserve.Size) - aligned_va) {
         status = STATUS_INVALID_PARAMETER;
         result = VK_ERROR_OUT_OF_DEVICE_MEMORY;
         goto error_va_alloc;
      }
      map_base = aligned_va;
   }

   D3DDDI_MAPGPUVIRTUALADDRESS map = {
      .hPagingQueue = ws->paging_queue_h,
      .BaseAddress = map_base,
      .MinimumAddress = need_aligned_va ? 0 : min,
      .MaximumAddress = need_aligned_va ? 0 : max,
      .hAllocation = bo->base.handle,
      .SizeInPages = phys_size / 4096,
      .Protection = {
         .Write = !(flags & RADEON_FLAG_READ_ONLY),
      },
   };
   status = BC250_WDDM_CALL(&ws->host, MapGpuVirtualAddress, &map);
   if (!NT_SUCCESS(status)) {
      amdgpu_wddm_log("mapping 0x%" PRIx64 " failed: 0x%X\n", map_base, status);
      result = radv_wddm2_allocation_error(ws, status);
      goto error_va_alloc;
   }
   paging_fence_value = map.PagingFenceValue;
   if (need_aligned_va && map.VirtualAddress != map_base) {
      amdgpu_wddm_log("mapping moved from 0x%" PRIx64 " to 0x%" PRIx64 "\n", map_base, map.VirtualAddress);
      status = STATUS_INVALID_PARAMETER;
      result = VK_ERROR_OUT_OF_DEVICE_MEMORY;
      goto error_va_alloc;
   }
   bo->base.va = map.VirtualAddress;

   if (all_resident) {
      /* BD-096: the memory overflow policy, never MustSucceed by default (radv_wddm2_mem_overflow.h).
       * An allocation the driver makes for itself keeps MustSucceed: the application cannot free it and
       * a pipeline compile or a submission that does not get one has no smaller choice (session 486). */
      const unsigned resident_flags =
         (flags & RADEON_FLAG_INTERNAL) ? ws->make_resident_flags_internal : ws->make_resident_flags;
      D3DDDI_MAKERESIDENT make_resident = {
         .hPagingQueue = ws->paging_queue_h,
         .NumAllocations = 1,
         .AllocationList = &bo->base.handle,
         .Flags = {
            .Value = resident_flags,
         },
      };
      status = BC250_WDDM_CALL(&ws->host, MakeResident, &make_resident);
      if (!NT_SUCCESS(status)) {
         amdgpu_wddm_log("MakeResident failed 0x%X, %" PRIu64 " bytes, %" PRIu64 " bytes over budget, flags 0x%X\n",
                         (unsigned)status, phys_size, (uint64_t)make_resident.NumBytesToTrim, resident_flags);
         result = radv_wddm2_allocation_error(ws, status);
         goto error_va_alloc;
      }

      radv_wddm2_require_paging_fence(&paging_fence_value, make_resident.PagingFenceValue);
   }

   /* Defer waiting on the paging fence to GPU submit (WaitForSynchronizationObjectFromGpu)
    * or CPU Lock2 / teardown, avoiding synchronous CPU stalls on every BO creation. */
   radv_wddm2_note_paging_fence(ws, bo, paging_fence_value);

   if (ws->debug_all_bos)
      radv_winsys_bo_list_add(&ws->global_bo_list, &bo->base);
   if (ws->debug_log_bos)
      radv_winsys_log_bo(&ws->bo_log, &bo->base, false);

   radv_wddm2_bo_account(ws, bo, true);
   *out_bo = (struct radeon_winsys_bo *)bo;
   return VK_SUCCESS;

error_va_alloc:
   /* status is the refused call's: every jump here follows one. */
   if (outcome)
      outcome->status = status;
   if (bo->reserved_va) {
      if (paging_fence_value)
         (void)radv_wddm2_wait_paging_fence_cpu(ws, paging_fence_value);
      const D3DKMT_FREEGPUVIRTUALADDRESS release = {
         .hAdapter = ws->adapter_h,
         .BaseAddress = bo->reserved_va,
         .Size = bo->reserved_size,
      };
      const NTSTATUS free_status = BC250_WDDM_CALL(&ws->host, FreeGpuVirtualAddress, &release);
      if (NT_SUCCESS(free_status)) {
         bo->reserved_va = 0;
         bo->reserved_size = 0;
      } else if (free_status == STATUS_DEVICE_REMOVED) {
         result = radv_wddm2_allocation_error(ws, free_status);
         if (outcome)
            outcome->status = free_status;
      } else {
         p_atomic_inc(&ws->create_cleanup_failures);
         if (outcome)
            outcome->cleanup_refused = true;
         radv_wddm2_bo_account(ws, bo, true);
         if (ws->debug_all_bos)
            radv_winsys_bo_list_add(&ws->global_bo_list, &bo->base);
         if (ws->debug_log_bos)
            radv_winsys_log_bo(&ws->bo_log, &bo->base, false);
         radv_wddm2_bo_keep_va_refused(ws, bo, "FreeGpuVirtualAddress after failed create", free_status);
         return result;
      }
   }
   amdgpu_wddm_log("destroy allocation\n");
   status = BC250_WDDM_CALL(&ws->host, DestroyAllocation2, &destroy);
   if (status == STATUS_DEVICE_REMOVED) {
      /* No BO was published or CPU-mapped. The removed KMT device retains
       * any remaining allocation until its teardown, not an OOM retry. */
      amdgpu_wddm_log("DestroyAllocation2 after failed create: device removed\n");
      result = radv_wddm2_allocation_error(ws, status);
      if (outcome)
         outcome->status = status;
   } else if (!NT_SUCCESS(status)) {
      /* BD-226: the allocation is still this driver's (R7). It is kept, with its byte charge, on the refused
       * list, which the drain points and teardown retry, as a refused release is. Its GPU address, if one was
       * mapped, is the API-allocated one that goes with the allocation. The caller is told, and asks neither
       * domain again for this request while the failed attempt holds the allocation. */
      p_atomic_inc(&ws->create_cleanup_failures);
      if (outcome)
         outcome->cleanup_refused = true;
      bo->va_gone = true;
      radv_wddm2_bo_account(ws, bo, true);
      if (ws->debug_all_bos)
         radv_winsys_bo_list_add(&ws->global_bo_list, &bo->base);
      if (ws->debug_log_bos)
         radv_winsys_log_bo(&ws->bo_log, &bo->base, false);
      radv_wddm2_bo_keep_refused(ws, bo, status);
      return result;
   }

error_ptr_alloc:
   amdgpu_wddm_log("free va\n");
   radv_wddm2_bo_struct_free(ws, bo);
   return result;
}

static VkResult
radv_wddm2_bo_create_once(struct radeon_winsys *_ws, uint64_t size, unsigned alignment,
                          enum radeon_bo_domain initial_domain, enum radeon_bo_domain account_domain,
                          enum radeon_bo_flag flags, unsigned priority, uint64_t address,
                          struct radeon_winsys_bo **out_bo, struct radv_wddm2_create_outcome *outcome)
{
   if (flags & RADEON_FLAG_VIRTUAL)
      return radv_wddm2_virtual_bo_create(_ws, size, alignment, initial_domain, flags,
                                          priority, address, out_bo);
   return radv_wddm2_bo_create_internal(_ws, size, alignment, initial_domain, account_domain, flags, priority, address,
                                        NULL, out_bo, outcome);
}

static bool radv_wddm2_deferred_wait_oldest(struct radv_wddm2_winsys *ws, uint64_t *waited_ns);
static void radv_wddm2_deferred_line(const char *format, ...);

/* The create with the R7 retries. outcome (may be NULL): as radv_wddm2_bo_create_internal, for the last
 * attempt. A refused cleanup or a status that ends the device also ends the retries (BD-226): the request is
 * not asked again while a failed attempt holds an allocation, or on a device that cannot serve it. */
static VkResult
radv_wddm2_bo_create_checked(struct radeon_winsys *_ws, uint64_t size, unsigned alignment,
                             enum radeon_bo_domain initial_domain, enum radeon_bo_domain account_domain,
                             enum radeon_bo_flag flags, unsigned priority, uint64_t address, struct radv_image *image,
                             struct radeon_winsys_bo **out_bo, struct radv_wddm2_create_outcome *outcome)
{
   struct radv_wddm2_winsys *ws = radv_wddm2_winsys(_ws);
   struct radv_wddm2_create_outcome own = {STATUS_SUCCESS, false};
   if (!outcome)
      outcome = &own;
   /* Held BOs whose work retired go first: their memory and VA are free before this allocation. */
   if (radv_wddm2_device_is_lost(_ws)) {
      *out_bo = NULL;
      return VK_ERROR_UNKNOWN;
   }
   radv_wddm2_deferred_drain_budgeted(ws, RADV_WDDM2_SUBMIT_DRAIN_MAX_BOS, RADV_WDDM2_SUBMIT_DRAIN_MAX_CACHE_PURGES);
   VkResult result = radv_wddm2_bo_create_once(_ws, size, alignment, initial_domain, account_domain, flags, priority,
                                               address, out_bo, outcome);
   /* Before failing OOM or waiting on held ranges, drain all retired deferred BOs and purge idle cached BOs. */
   if (result == VK_ERROR_OUT_OF_DEVICE_MEMORY && !outcome->cleanup_refused &&
       !radv_wddm2_status_ends_device(outcome->status)) {
      const uint32_t deferred_before = p_atomic_read(&ws->deferred.count);
      radv_wddm2_deferred_drain(ws);
      const bool drained = p_atomic_read(&ws->deferred.count) < deferred_before;
      const bool purged = radv_wddm2_bo_cache_purge(ws, true);
      if (drained || purged) {
         result = radv_wddm2_bo_create_once(_ws, size, alignment, initial_domain, account_domain, flags, priority,
                                            address, out_bo, outcome);
      }
   }
   /* R7: the sweep runs after a failed allocation and after a failed VA reservation alike. Both report
    * VK_ERROR_OUT_OF_DEVICE_MEMORY here (radv_wddm2_allocation_error, radv_wddm2_virtual_bo_create), and
    * what the held BOs keep is address space, which a reservation needs as much as an allocation does. */
   if (result != VK_ERROR_OUT_OF_DEVICE_MEMORY || outcome->cleanup_refused ||
       radv_wddm2_status_ends_device(outcome->status) || !p_atomic_read(&ws->deferred.count))
      return result;
   /* A held BO keeps a range a destroy has already given back to the application: before the create
    * fails, CPU-wait for the oldest held range, release what is proved and try again, until it succeeds
    * or nothing held is released any more. A released allocation is another matter: DestroyAllocation2
    * only asked the OS to destroy it, so this never assumes that memory is back (R7). */
   simple_mtx_lock(&ws->deferred.lock);
   const uint32_t held = ws->deferred.count;
   const uint64_t held_va = ws->deferred.held_va_bytes;
   simple_mtx_unlock(&ws->deferred.lock);
   uint64_t waits = 0, waited = 0;
   while (result == VK_ERROR_OUT_OF_DEVICE_MEMORY) {
      uint64_t ns;
      const bool released = radv_wddm2_deferred_wait_oldest(ws, &ns);
      waited += ns;
      if (!released)
         break;
      waits++;
      result = radv_wddm2_bo_create_once(_ws, size, alignment, initial_domain, account_domain, flags, priority, address,
                                         out_bo, outcome);
      if (outcome->cleanup_refused || radv_wddm2_status_ends_device(outcome->status))
         break;
   }
   simple_mtx_lock(&ws->deferred.lock);
   ws->deferred.retries++;
   ws->deferred.sweeps++;
   ws->deferred.oom_waits += waits;
   radv_wddm2_deferred_line("a %" PRIu64 "-byte create failed with %u BOs holding %" PRIu64 " KiB of ranges; %" PRIu64
                            " CPU waits for the oldest, %" PRIu64 " ms; %u still held (%" PRIu64
                            " KiB); the retry %s",
                            size, held, held_va >> 10, waits, waited / 1000000u, ws->deferred.count,
                            ws->deferred.held_va_bytes >> 10,
                            result == VK_SUCCESS          ? "succeeded"
                            : outcome->cleanup_refused   ? "stopped: its cleanup was refused"
                                                         : "failed too");
   simple_mtx_unlock(&ws->deferred.lock);
   return result;
}

static VkResult
radv_wddm2_bo_create(struct radeon_winsys *_ws, uint64_t size, unsigned alignment,
                     enum radeon_bo_domain initial_domain, enum radeon_bo_domain account_domain,
                     enum radeon_bo_flag flags, unsigned priority, uint64_t address, struct radv_image *image,
                     struct radeon_winsys_bo **out_bo)
{
   return radv_wddm2_bo_create_checked(_ws, size, alignment, initial_domain, account_domain, flags, priority, address,
                                       image, out_bo, NULL);
}

static VkResult
radv_wddm2_bo_from_ptr(struct radeon_winsys *_ws, void *pointer, uint64_t size, unsigned priority,
                       struct radeon_winsys_bo **out_bo)
{
   struct radv_wddm2_winsys *ws = radv_wddm2_winsys(_ws);
   enum radeon_bo_domain initial_domain = RADEON_DOMAIN_GTT;
   enum radeon_bo_flag flags = RADEON_FLAG_NO_INTERPROCESS_SHARING | RADEON_FLAG_CPU_ACCESS;
   unsigned alignment = ws->gpu_info.gart_page_size;

   return radv_wddm2_bo_create_internal(_ws, size, alignment, initial_domain, initial_domain, flags, priority, 0,
                                        pointer, out_bo, NULL);
}

static bool
radv_wddm2_bo_get_handle(struct radeon_winsys *_ws, struct radeon_winsys_bo *_bo, void **handle)
{
   return false;
}

/* BD-309: the D3D11 shell offers the allocation of an engine-private resource. Only an allocation this
 * winsys created through CreateAllocation2 qualifies: a borrowed one (runtime surface) is offered by its
 * owner, an opened shared resource is another process's, and a virtual BO has no allocation of its own. */
static bool
radv_wddm2_bo_get_kmt_allocation(struct radeon_winsys *_ws, struct radeon_winsys_bo *_bo, uint32_t *allocation,
                                 bool *cpu_mapped)
{
   struct radv_wddm2_bo *bo = radv_wddm2_bo(_bo);
   *allocation = 0;
   *cpu_mapped = false;
   if (!bo || bo->borrowed || bo->resource_handle || bo->base.is_virtual || bo->destroyed || !bo->base.handle)
      return false;
   *allocation = bo->base.handle;
   *cpu_mapped = bo->map != NULL;
   return true;
}

static VkResult
radv_wddm2_bo_from_handle(struct radeon_winsys *_ws, void *handle, unsigned priority,
                           struct radeon_winsys_bo **out_bo, uint64_t *alloc_size)
{
   struct radv_wddm2_winsys *ws = radv_wddm2_winsys(_ws);
   struct radv_wddm2_bo *bo;
   NTSTATUS status;
   VkResult result;

   *out_bo = NULL;

   if (ws->host.dispatch) {
      amdgpu_wddm_log("BC250 hosted: NT-handle memory import refused\n");
      return VK_ERROR_INVALID_EXTERNAL_HANDLE;
   }

   bo = radv_wddm2_bo_struct_alloc(ws);
   if (!bo)
      return VK_ERROR_OUT_OF_HOST_MEMORY;

   bo->base.initial_domain = RADEON_DOMAIN_VRAM;
   bo->ws = ws;
   bo->flags = 0;
   bo->priority = MIN2(priority, UINT8_MAX);

   /* Query resource info to determine private data sizes */
   D3DKMT_QUERYRESOURCEINFOFROMNTHANDLE query_info = {
      .hDevice = ws->device_h,
      .hNtHandle = (HANDLE)handle,
   };
   status = BC250_WDDM_CALL(&ws->host, QueryResourceInfoFromNtHandle, &query_info);
   if (!NT_SUCCESS(status)) {
      amdgpu_wddm_log("QueryResourceInfoFromNtHandle failed 0x%X\n", status);
      result = VK_ERROR_INVALID_EXTERNAL_HANDLE;
      goto error_alloc;
   }

   /* One allocation is the native D3D linear-surface sharing contract.
    * Resource, runtime and per-allocation private data are distinct buffers
    * (WDK D3DKMT_QUERYRESOURCEINFOFROMNTHANDLE/OPENRESOURCEFROMNTHANDLE).
    */
   if (query_info.NumAllocations != 1) {
      result = VK_ERROR_INVALID_EXTERNAL_HANDLE;
      goto error_alloc;
   }
   /* Align each sub-buffer to 8 bytes in uint64_t before checking SIZE_MAX so 32-bit builds
    * cannot truncate large sizes and runtime/resource payloads (e.g. DXGI backbuffer
    * PrivateRuntimeDataSize=280, ResourcePrivateDriverDataSize=12, LB7A=32) stay aligned. */
   const uint64_t total_priv_aligned = align64((uint64_t)query_info.TotalPrivateDriverDataSize, 8);
   const uint64_t res_priv_aligned = align64((uint64_t)query_info.ResourcePrivateDriverDataSize, 8);
   const uint64_t runtime_aligned = align64((uint64_t)query_info.PrivateRuntimeDataSize, 8);
   const uint64_t pdata_size64 = total_priv_aligned + res_priv_aligned + runtime_aligned;
   if (pdata_size64 > SIZE_MAX) {
      result = VK_ERROR_INVALID_EXTERNAL_HANDLE;
      goto error_alloc;
   }
   const size_t pdata_size = (size_t)pdata_size64;
   void *pdata = calloc(1, MAX2(pdata_size, 1));
   D3DDDI_OPENALLOCATIONINFO2 alloc_info[1] = {0};
   if (!pdata) {
      result = VK_ERROR_OUT_OF_HOST_MEMORY;
      goto error_alloc;
   }
   void *res_pdata = query_info.ResourcePrivateDriverDataSize
                        ? (uint8_t *)pdata + (size_t)total_priv_aligned
                        : NULL;
   void *runtime_data = query_info.PrivateRuntimeDataSize
                           ? (uint8_t *)pdata + (size_t)(total_priv_aligned + res_priv_aligned)
                           : NULL;

   D3DKMT_OPENRESOURCEFROMNTHANDLE open_resource = {
      .hDevice = ws->device_h,
      .hNtHandle = (HANDLE)handle,
      .NumAllocations = query_info.NumAllocations,
      .pOpenAllocationInfo2 = alloc_info,
      .TotalPrivateDriverDataBufferSize = query_info.TotalPrivateDriverDataSize,
      .pTotalPrivateDriverDataBuffer = query_info.TotalPrivateDriverDataSize ? pdata : NULL,
      .ResourcePrivateDriverDataSize = query_info.ResourcePrivateDriverDataSize,
      .pResourcePrivateDriverData = res_pdata,
      .PrivateRuntimeDataSize = query_info.PrivateRuntimeDataSize,
      .pPrivateRuntimeData = runtime_data,
   };
   status = BC250_WDDM_CALL(&ws->host, OpenResourceFromNtHandle, &open_resource);
   if (!NT_SUCCESS(status)) {
      result = VK_ERROR_INVALID_EXTERNAL_HANDLE;
      goto error_import;
   }

   bo->resource_handle = open_resource.hResource;
   bo->base.obj_id = bo->base.handle = alloc_info[0].hAllocation;

   if (ws->bc250) {
      /* KMD's LB7A v1 surface ABI, not the proprietary AMD allocation ABI. The formats are the
       * contract table's composed rows (8-bit BGRA/RGBA, RGB10A2, RGBA16F), and the pixel size
       * comes from the format (radv_wddm2_wsi_route.h), so a 10-bit or FP16 swapchain image of
       * the DXGI present route imports as well as an 8-bit one.
       */
      struct radv_wddm2_lb7a surface;
      _Static_assert(sizeof(surface) == 32, "LB7A v1 ABI");
      _Static_assert(RADV_WDDM2_D3DDDIFMT_A8R8G8B8 == D3DDDIFMT_A8R8G8B8 &&
                     RADV_WDDM2_D3DDDIFMT_X8R8G8B8 == D3DDDIFMT_X8R8G8B8 &&
                     RADV_WDDM2_D3DDDIFMT_A2B10G10R10 == D3DDDIFMT_A2B10G10R10 &&
                     RADV_WDDM2_D3DDDIFMT_A8B8G8R8 == D3DDDIFMT_A8B8G8R8 &&
                     RADV_WDDM2_D3DDDIFMT_A16B16G16R16F == D3DDDIFMT_A16B16G16R16F,
                     "LB7A format numbers match d3dukmdt.h");
      if (!alloc_info[0].pPrivateDriverData ||
          alloc_info[0].PrivateDriverDataSize < sizeof(surface)) {
         result = VK_ERROR_INVALID_EXTERNAL_HANDLE;
         goto error_import;
      }
      memcpy(&surface, alloc_info[0].pPrivateDriverData, sizeof(surface));
      if (!radv_wddm2_lb7a_valid(&surface)) {
         amdgpu_wddm_log("BC250 NT-handle import: LB7A refused (magic 0x%x version %u %ux%u pitch %u "
                         "format %u size %" PRIu64 ")\n",
                         surface.magic, surface.version, surface.width, surface.height,
                         surface.pitch, surface.format, surface.size);
         result = VK_ERROR_INVALID_EXTERNAL_HANDLE;
         goto error_import;
      }
      bo->base.size = align64(surface.size, 4096); /* KMD ROUND_TO_PAGES(Size) */
      bo->md.u.gfx9.swizzle_mode = 0; /* radv_patch_surface_from_metadata: linear */
      bo->md.metadata_type = RADEON_METADATA_TYPE_KMW;
      bo->md.kmw.pitch_bytes = surface.pitch;
      bo->md.kmw.surf_size = surface.size;
   } else {
      struct alloc_entry *entry = (struct alloc_entry *)((uint8_t *)pdata + sizeof(struct alloc_header));
      struct alloc_surf *surf = (struct alloc_surf *)((uint8_t *)entry + sizeof(struct alloc_entry));
      bo->base.size = entry->bo_info.phys_size;
      bo->md.u.gfx9.swizzle_mode = surf->swizzle_mode;
      bo->md.metadata_type = RADEON_METADATA_TYPE_KMW;
      bo->md.kmw.pitch_bytes = surf->width;
      bo->md.kmw.surf_size = surf->slice_size;
   }

   /* Map the opened allocation into GPU virtual address space */
   D3DDDI_MAPGPUVIRTUALADDRESS map = {
      .hPagingQueue = ws->paging_queue_h,
      .MinimumAddress = RADV_WDDM2_HEAP_START,
      .MaximumAddress = RADV_WDDM2_REPLAY_HEAP_START,
      .hAllocation = bo->base.handle,
      .Protection = {
         .Write = 1,
      },
   };
   status = BC250_WDDM_CALL(&ws->host, MapGpuVirtualAddress, &map);
   if (!NT_SUCCESS(status)) {
      result = VK_ERROR_OUT_OF_DEVICE_MEMORY;
      goto error_import;
   }
   bo->base.va = map.VirtualAddress;
   uint64_t paging_fence_value = map.PagingFenceValue;

   if (alloc_size)
      *alloc_size = bo->base.size;

   /* Make the allocation resident. An opened allocation belongs to the application or to another
    * process, never to this driver, so it takes the memory overflow policy and not the flags of a
    * driver allocation (radv_wddm2_mem_overflow.h). */
   D3DDDI_MAKERESIDENT make_resident = {
      .hPagingQueue = ws->paging_queue_h,
      .NumAllocations = 1,
      .AllocationList = &bo->base.handle,
      .Flags = {
         .Value = ws->make_resident_flags,
      },
   };
   status = BC250_WDDM_CALL(&ws->host, MakeResident, &make_resident);
   if (!NT_SUCCESS(status)) {
      amdgpu_wddm_log("MakeResident of an opened allocation failed 0x%X, %" PRIu64 " bytes over budget\n",
                      (unsigned)status, (uint64_t)make_resident.NumBytesToTrim);
      result = VK_ERROR_OUT_OF_DEVICE_MEMORY;
      goto error_map;
   }
   radv_wddm2_require_paging_fence(&paging_fence_value, make_resident.PagingFenceValue);

   /* Defer waiting on the paging fence to GPU submit or CPU Lock2 / teardown. */
   radv_wddm2_note_paging_fence(ws, bo, paging_fence_value);

   free(pdata);
   radv_wddm2_bo_account(ws, bo, true);
   *out_bo = &bo->base;
   return VK_SUCCESS;

error_map:
   {
      const D3DKMT_FREEGPUVIRTUALADDRESS unmap = {
         .hAdapter = ws->adapter_h,
         .BaseAddress = bo->base.va,
         .Size = bo->base.size,
      };
      BC250_WDDM_CALL(&ws->host, FreeGpuVirtualAddress, &unmap);
   }
error_import:
   if (bo->resource_handle) {
      const D3DKMT_DESTROYALLOCATION2 destroy = {
         .hDevice = ws->device_h,
         .hResource = bo->resource_handle,
      };
      BC250_WDDM_CALL(&ws->host, DestroyAllocation2, &destroy);
   }
   free(pdata);
error_alloc:
   radv_wddm2_bo_struct_free(ws, bo);
   return result;
}

static bool
radv_wddm2_bo_get_flags_from_handle(struct radeon_winsys *_ws, void *handle,
                                    enum radeon_bo_domain *domains,
                                    enum radeon_bo_flag *flags)
{
   *domains = RADEON_DOMAIN_VRAM;
   *flags = RADEON_FLAG_CPU_ACCESS;

   return true;
}

static bool
radv_wddm2_bo_set_metadata(struct radeon_winsys *_ws, struct radeon_winsys_bo *_bo,
                           struct radeon_bo_metadata *md)
{
   struct radv_wddm2_bo *bo = radv_wddm2_bo(_bo);

   memcpy(&bo->md, md, sizeof(*md));
   return true;
}

static bool
radv_wddm2_bo_get_metadata(struct radeon_winsys *_ws, struct radeon_winsys_bo *_bo,
                           struct radeon_bo_metadata *md)
{
   struct radv_wddm2_bo *bo = radv_wddm2_bo(_bo);

   memcpy(md, &bo->md, sizeof(*md));
   return true;
}

/* The CPU mapping of bo. On a NULL result *lock_status is the refused Lock2's status, or STATUS_SUCCESS when no
 * Lock2 was asked (a BO that cannot be mapped). */
static void *
radv_wddm2_bo_lock(struct radv_wddm2_bo *bo, void *fixed_addr, NTSTATUS *lock_status)
{
   NTSTATUS status;

   *lock_status = STATUS_SUCCESS;
   /* A borrowed allocation is mapped only when its import asked for it. */
   if (bo->borrowed && !bo->host_mappable) return NULL;

   if (bo->paging_fence) {
      status = radv_wddm2_wait_paging_fence_cpu(bo->ws, bo->paging_fence);
      if (!NT_SUCCESS(status)) {
         *lock_status = status;
         return NULL;
      }
      bo->paging_fence = 0;
   }

   if (bo->map && !fixed_addr)
      return bo->map;

   if (bo->flags & RADEON_FLAG_NO_CPU_ACCESS) {
      amdgpu_wddm_log("attempt to map non-CPU-accessible BO\n");
      return NULL;
   }

   D3DKMT_LOCK2 lock = {
      .hDevice = bo->ws->device_h,
      .hAllocation = bo->base.handle,
   };
   status = BC250_WDDM_CALL(&bo->ws->host, Lock2, &lock);
   if (!NT_SUCCESS(status)) {
      bo->lock_failed = true;
      *lock_status = status;
      return NULL;
   }

   bo->map = lock.pData;

   return lock.pData;
}

static void *
radv_wddm2_bo_map(struct radeon_winsys *_ws, struct radeon_winsys_bo *_bo,
                  bool use_fixed_addr, void *fixed_addr)
{
   NTSTATUS status;
   return radv_wddm2_bo_lock(radv_wddm2_bo(_bo), fixed_addr, &status);
}

/* Releases the BO's CPU lock. False if Unlock2 failed: the lock and the mapping are then still valid, and
 * bo->map keeps them, so a later map returns the same pointer and a later destroy retries (BD-045). */
static bool
radv_wddm2_bo_unlock(struct radv_wddm2_bo *bo)
{
   if (bo->map == NULL)
      return true;

   const D3DKMT_UNLOCK2 unlock = {
      .hDevice = bo->ws->device_h,
      .hAllocation = bo->base.handle,
   };
   const NTSTATUS status = BC250_WDDM_CALL(&bo->ws->host, Unlock2, &unlock);
   if (!NT_SUCCESS(status)) {
      if (p_atomic_inc_return(&bo->ws->deferred.unlock_failed) <= 16)
         amdgpu_wddm_log("radv: Unlock2 of allocation 0x%x (%" PRIu64 " bytes%s) failed 0x%08lx; the lock is kept\n",
                         bo->base.handle, bo->base.size, bo->borrowed ? ", host import" : "",
                         (unsigned long)status);
      return false;
   }
   bo->map = NULL;
   return true;
}

static bool
radv_wddm2_bo_unmap(struct radeon_winsys *_ws, struct radeon_winsys_bo *_bo, bool replace)
{
   radv_wddm2_bo_unlock(radv_wddm2_bo(_bo));
   return true;
}

static VkResult
radv_wddm2_bo_make_resident(struct radeon_winsys *_ws, struct radeon_winsys_bo *_bo,
                            bool resident)
{
   if (all_resident || radv_wddm2_bo(_bo)->borrowed)
      return VK_SUCCESS;

   //fprintf(stderr, "make resident \n");
   struct radv_wddm2_winsys *ws = radv_wddm2_winsys(_ws);
   struct radv_wddm2_bo *bo = radv_wddm2_bo(_bo);
   NTSTATUS status;

   if (resident) {
      /* A driver allocation keeps MustSucceed, the application's takes the policy (session 486). */
      const unsigned resident_flags =
         (bo->flags & RADEON_FLAG_INTERNAL) ? ws->make_resident_flags_internal : ws->make_resident_flags;
      D3DDDI_MAKERESIDENT make_resident = {
         .hPagingQueue = ws->paging_queue_h,
         .NumAllocations = 1,
         .AllocationList = &bo->base.handle,
         .Flags = {
            .Value = resident_flags,
         },
      };
      status = BC250_WDDM_CALL(&ws->host, MakeResident, &make_resident);
      if (!NT_SUCCESS(status)) {
         amdgpu_wddm_log("MakeResident failed 0x%X, %" PRIu64 " bytes over budget, flags 0x%X\n", (unsigned)status,
                         (uint64_t)make_resident.NumBytesToTrim, resident_flags);
         return VK_ERROR_OUT_OF_DEVICE_MEMORY;
      }

      radv_wddm2_note_paging_fence(ws, bo, make_resident.PagingFenceValue);
   } else {
      if (bo->paging_fence) {
         status = radv_wddm2_wait_paging_fence_cpu(ws, bo->paging_fence);
         if (!NT_SUCCESS(status))
            return VK_ERROR_OUT_OF_DEVICE_MEMORY;
         bo->paging_fence = 0;
      }
      D3DKMT_EVICT evict = {
         .hDevice = ws->device_h,
         .NumAllocations = 1,
         .AllocationList = &bo->base.handle,
         .Flags.EvictOnlyIfNecessary = false,
      };
      status = BC250_WDDM_CALL(&ws->host, Evict, &evict);
      if (!NT_SUCCESS(status))
         return VK_ERROR_OUT_OF_DEVICE_MEMORY;
   }

   return VK_SUCCESS;
}

/* BD-045: an owned BO whose CPU lock the host would not release. A host refuses to free the VA of a locked
 * allocation or to destroy it (the D3D12 shell's HostedDispatch answers E_INVALIDARG), so nothing more is
 * released: the BO keeps its allocation, VA and byte charge on ws->deferred.locked until a retry unlocks it.
 * The struct is not in the pool, so pool_link is free to carry it. */
static void
radv_wddm2_bo_keep_locked(struct radv_wddm2_winsys *ws, struct radv_wddm2_bo *bo)
{
   simple_mtx_lock(&ws->deferred.lock);
   if (!bo->lock_kept)
      radv_wddm2_deferred_line("a %" PRIu64 "-byte BO kept: its allocation stays CPU-locked, retried at the drain points",
                               bo->base.size);
   bo->lock_kept = true;
   bo->destroyed = true;
   /* The first kept BO starts the interval: the destroy that just failed was its first try. */
   if (!ws->deferred.locked_count)
      ws->deferred.locked_next_ns = os_time_get_nano() + ws->deferred.locked_interval_ns;
   list_addtail(&bo->pool_link, &ws->deferred.locked);
   ws->deferred.locked_bytes += bo->base.size;
   p_atomic_inc(&ws->deferred.locked_count);
   simple_mtx_unlock(&ws->deferred.lock);
}

/* R7: an allocation the host or the OS refused to destroy. It is still the ICD's, with its handle, its
 * byte charge and its residency, and the drain points and teardown retry it. The list costs no
 * allocation: the BO's own pool_link carries it, as the BD-045 locked list does. The struct is not in
 * the pool, so nothing reuses it meanwhile. */
static void
radv_wddm2_bo_keep_refused(struct radv_wddm2_winsys *ws, struct radv_wddm2_bo *bo, NTSTATUS status)
{
   simple_mtx_lock(&ws->deferred.lock);
   /* The first kept allocation starts the interval: the call that just failed was its first try. */
   if (!ws->deferred.refused_count)
      ws->deferred.refused_next_ns = os_time_get_nano() + ws->deferred.locked_interval_ns;
   list_addtail(&bo->pool_link, &ws->deferred.refused);
   ws->deferred.refused_bytes += bo->base.size;
   ws->deferred.refused_total++;
   p_atomic_inc(&ws->deferred.refused_count);
   radv_wddm2_deferred_line("DestroyAllocation2 refused a %" PRIu64 "-byte allocation (0x%08x): it stays with the "
                            "ICD, %u kept (%" PRIu64 " MiB), retried at the drain points (%" PRIu64
                            " refusals so far)",
                            bo->base.size, (unsigned)status, ws->deferred.refused_count,
                            ws->deferred.refused_bytes >> 20, ws->deferred.refused_total);
   simple_mtx_unlock(&ws->deferred.lock);
}

static uint64_t radv_wddm2_va_bytes(const struct radv_wddm2_bo *bo);

/* A FreeGpuVirtualAddress the host or the OS refused, of a range this driver owns by itself
 * (radv_wddm2_bo_owns_va). The call "releases a range ... which was previously reserved or mapped", any
 * NTSTATUS other than success is a failure, and nothing says the range was released then
 * (ref\ddi-display\d3dkmthk.md:12613, :12621-12628). So the range is still the ICD's: it is not written
 * down as gone, and the OS, which places every range of this winsys (ReserveGpuVirtualAddress,
 * MapGpuVirtualAddress), cannot hand it out again while it stays reserved.
 *
 * Retried, not left to the device: a reservation lives "in the current process graphics processing unit
 * (GPU) virtual address space" (d3dkmthk.md:16150), each process has its own
 * (ref\windows-driver-docs\windows-driver-docs-pr\display\gpu-virtual-address.md:24), and the free names
 * the adapter, not the device (d3dkmthk.md:23960).
 * No DDI text frees a reservation with the device, so nothing but this driver's own free gives the
 * range back. The drain points and teardown retry it (radv_wddm2_va_refused_retry), and teardown leaks
 * and counts what is still refused then (radv_wddm2_deferred_finish). The D3D12 shell's HostedDispatch
 * answers a refused free the same way: it admits the retry of exactly that extent.
 *
 * Nothing else of the BO is released meanwhile, so the BO is kept whole. A REPLAYABLE BO's allocation
 * stays: destroying it would let the OS free the same range with it (d3dkmthk.md:13810), and a retried
 * free after that could free an address another BO was given in between. The list costs no allocation:
 * the BO's own pool_link carries it, as the BD-045 and R7 lists do. call and status are the first call of
 * this destroy that failed. */
static void
radv_wddm2_bo_keep_va_refused(struct radv_wddm2_winsys *ws, struct radv_wddm2_bo *bo, const char *call,
                              NTSTATUS status)
{
   const uint64_t va = radv_wddm2_va_bytes(bo);
   simple_mtx_lock(&ws->deferred.lock);
   /* The first kept BO starts the interval: the call that just failed was its first try. */
   if (!ws->deferred.va_refused_count)
      ws->deferred.va_refused_next_ns = os_time_get_nano() + ws->deferred.locked_interval_ns;
   list_addtail(&bo->pool_link, &ws->deferred.va_refused);
   ws->deferred.va_refused_bytes += va;
   ws->deferred.va_refused_total++;
   p_atomic_inc(&ws->deferred.va_refused_count);
   radv_wddm2_deferred_line("%s refused (0x%08x) for a %" PRIu64 "-byte BO: its %" PRIu64
                            " KiB of own address space stay with the ICD and nothing of it is released, "
                            "%u kept (%" PRIu64 " KiB), retried at the drain points (%" PRIu64 " refusals so far)",
                            call, (unsigned)status, bo->base.size, va >> 10, ws->deferred.va_refused_count,
                            ws->deferred.va_refused_bytes >> 10, ws->deferred.va_refused_total);
   simple_mtx_unlock(&ws->deferred.lock);
}

/* R2 (BD-201, DESIGN.md 6.1): the BO owns a GPU virtual address range of its own, which only this driver
 * can free, so its release needs proof that the work naming it has retired.
 *
 * A virtual BO's range comes from ReserveGpuVirtualAddress (radv_wddm2_reserve_va_range, and the high PRT
 * view in radv_wddm2_init_sparse_alias): no allocation holds it, so nothing else will ever free it. A
 * REPLAYABLE BO's range is API-allocated, but capture/replay promises the application the same address
 * again: the range has to be gone when the destroy returns, not whenever VidMm gets to the deferred
 * allocation destroy, so this driver frees it explicitly and must prove it is idle first.
 *
 * A virtual BO's bindings are made with UpdateGpuVirtualAddress MAP_PROTECT, and no allocation destroy
 * unmaps them: Vulkan requires the application to unbind the memory before it frees the sparse resource,
 * so by the time this runs the range carries nothing of the application's. The range itself is still
 * ours, and that is what needs the proof.
 *
 * Every other BO is R1: the range is freed with the allocation by the OS, which defers both. */
static inline bool
radv_wddm2_bo_owns_va(const struct radv_wddm2_bo *bo)
{
   return bo->base.is_virtual || (bo->flags & RADEON_FLAG_REPLAYABLE) || bo->reserved_va != 0;
}

/* R1 (BD-201, DESIGN.md 6.1): release one BO, now. The unlock comes first, because a BO the host keeps
 * locked is kept whole (radv_wddm2_bo_keep_locked) and not half released. Then the ranges that are this
 * driver's alone (radv_wddm2_bo_owns_va), and then DestroyAllocation2 with flags 0.
 *
 * What is not here any more, and why. There is no Evict: with AssumeNotInUse clear VidMm "assume[s] that
 * commands queued prior to the destruction request may attempt to access the allocation being destroyed
 * and defers the destruction operation until the queued commands finish"
 * (ref\ddi-display\d3dukmdt.md:3398-3402, d3dumddi.md:3328), so the residency reference goes with the
 * allocation, while an Evict of an allocation that queued work still reads is the BD-201 breach itself
 * (d3dkmthk.md:12514). There is no FreeGpuVirtualAddress of an ordinary BO's address either: that range
 * is allocated by the API and "is freed when the allocation (the GPU VA is mapped to) is destroyed"
 * (d3dkmthk.md:13810), so VidMm frees it with the deferred destruction, whereas freeing it here would
 * let the next allocation take the address at once (d3dkmthk.md:12632), under the running work.
 *
 * The contract covers the commands already queued to the OS, and no further (C1). That is what
 * ORDER-PROOF.md establishes for every internal BO class of this line: the queue submits inline, under
 * vk_queue::lock, before vkQueueSubmit returns (VK_QUEUE_SUBMIT_MODE_IMMEDIATE, no submit thread), so no
 * submission naming the BO can still be waiting in a software queue when the destroy reaches the OS.
 *
 * The proof for the ranges this function does free belongs to the caller: radv_wddm2_bo_destroy either
 * has it at the destroy or defers the BO until it does (R2). An ordinary BO needs no proof at all.
 *
 * A refused call releases nothing after it. A refused range free keeps the BO whole
 * (radv_wddm2_bo_keep_va_refused) and a refused DestroyAllocation2 keeps the allocation
 * (radv_wddm2_bo_keep_refused); both are retried by calling this function again, which skips what is
 * already done. The first failing call of the sequence is the one logged: a later success does not hide
 * it.
 *
 * True when the BO is released and its struct freed; false when it is kept (locked, a refused range free, a
 * refused DestroyAllocation2). destroy_status (may be NULL) is the refused DestroyAllocation2's status, else
 * STATUS_SUCCESS. */
static bool
radv_wddm2_bo_destroy_now_status(struct radv_wddm2_winsys *ws, struct radv_wddm2_bo *bo, NTSTATUS *destroy_status)
{
   NTSTATUS status, failed = STATUS_SUCCESS;
   const char *failed_call = NULL;

   if (destroy_status)
      *destroy_status = STATUS_SUCCESS;
   if (!radv_wddm2_bo_unlock(bo)) {
      if (!bo->borrowed) {
         radv_wddm2_bo_keep_locked(ws, bo);
         return false;
      }
      /* A host import: the allocation and its lock are the host's, which releases both with the
       * allocation. The ICD only forgets its pointer. */
      bo->map = NULL;
   }

   if (bo->borrowed) {
      if (bo->host_primary) {
         radv_wddm2_active_primary_remove(ws, bo->base.handle, bo->base.primary_id);
         p_atomic_dec(&ws->host_primary_count);
      }
      radv_wddm2_bo_account(ws, bo, false);
      radv_wddm2_bo_struct_free(ws, bo);
      return true;
   }

   if (bo->paging_fence) {
      /* Ensure pending async map/residency on this BO has completed before freeing its VA/allocation. */
      if (NT_SUCCESS(radv_wddm2_wait_paging_fence_cpu(ws, bo->paging_fence)))
         bo->paging_fence = 0;
   }

   if (radv_wddm2_bo_owns_va(bo) && !bo->va_gone) {
      /* Each range on its own: a refusal of one does not stop the free of the other, and only a range
       * whose own free succeeded is written down as freed. */
      if (bo->sparse_high_va && !bo->sparse_high_freed) {
         const D3DKMT_FREEGPUVIRTUALADDRESS high = {
            .hAdapter = ws->adapter_h,
            .BaseAddress = bo->sparse_high_va,
            .Size = align64(bo->base.size, 65536),
         };
         status = BC250_WDDM_CALL(&ws->host, FreeGpuVirtualAddress, &high);
         bo->sparse_high_freed = NT_SUCCESS(status);
         if (!NT_SUCCESS(status) && !failed_call) {
            failed = status;
            failed_call = "FreeGpuVirtualAddress of the sparse high view";
         }
      }
      if (!bo->va_freed) {
         const D3DKMT_FREEGPUVIRTUALADDRESS unmap = {
            .hAdapter = ws->adapter_h,
            .BaseAddress = bo->reserved_va ? bo->reserved_va : bo->base.va,
            .Size = bo->reserved_size ? bo->reserved_size : bo->base.size,
         };
         status = BC250_WDDM_CALL(&ws->host, FreeGpuVirtualAddress, &unmap);
         bo->va_freed = NT_SUCCESS(status);
         if (!NT_SUCCESS(status) && !failed_call) {
            failed = status;
            failed_call = "FreeGpuVirtualAddress of the range";
         }
      }
      if (failed_call) {
         radv_wddm2_bo_keep_va_refused(ws, bo, failed_call, failed);
         return false;
      }
      bo->va_gone = true;
   }

   if (!bo->base.is_virtual) {
      /* Flags stay 0: AssumeNotInUse clear is what makes the destruction a deferred one. That call waits
       * until the work queued before it finishes (BD-254), so a BO held by buffer_destroy_queued, whose
       * work is proved retired, sets AssumeNotInUse (d3dukmdt.md:3398-3403): the drain inside a submit
       * must not wait for the work queued at that moment (BD-200). */
      D3DKMT_DESTROYALLOCATION2 destroy = {
         .hDevice = ws->device_h,
         .hResource = bo->resource_handle,
         .phAllocationList = bo->resource_handle ? NULL : &bo->base.handle,
         .AllocationCount = bo->resource_handle ? 0 : 1,
         .Flags.AssumeNotInUse = bo->assume_not_in_use,
      };
      status = BC250_WDDM_CALL(&ws->host, DestroyAllocation2, &destroy);
      if (!NT_SUCCESS(status) && bo->assume_not_in_use) {
         /* A host that takes flags 0 only (the dispatch of the D3D12 and D3D11 shells) refuses the flag.
          * The destroy then goes with flags 0, which the OS defers behind the work queued now and which
          * can wait for that work (BD-200); the hold has already kept it out of the submit that replaced
          * the BO. */
         bo->assume_not_in_use = false;
         if (p_atomic_inc_return(&ws->deferred.assume_refused) == 1)
            radv_wddm2_deferred_line("DestroyAllocation2 refused AssumeNotInUse (0x%08x): held queued BOs are "
                                     "destroyed with flags 0 on this host",
                                     (unsigned)status);
         destroy.Flags.Value = 0;
         status = BC250_WDDM_CALL(&ws->host, DestroyAllocation2, &destroy);
      }
      /* The other half of the count: the host took the destroy with AssumeNotInUse (BD-200). */
      if (NT_SUCCESS(status) && destroy.Flags.AssumeNotInUse)
         p_atomic_inc(&ws->deferred.assume_used);
      if (NT_SUCCESS(status)) {
         if (bo->host_primary) {
            radv_wddm2_active_primary_remove(ws, bo->base.handle, bo->base.primary_id);
            p_atomic_dec(&ws->host_primary_count);
            bo->host_primary = false;
            bo->base.is_primary = false;
         }
         radv_wddm2_bo_account(ws, bo, false);
      } else {
         /* R7: the allocation is still this driver's. It keeps its byte charge and goes on the kept
          * list, which the drain points and teardown retry; it is never written down as released. */
         if (destroy_status)
            *destroy_status = status;
         radv_wddm2_bo_keep_refused(ws, bo, status);
         return false;
      }

      if (ws->debug_all_bos)
         radv_winsys_bo_list_del(&ws->global_bo_list, &bo->base);
      if (ws->debug_log_bos)
         radv_winsys_log_bo(&ws->bo_log, &bo->base, true);
   }

   radv_wddm2_bo_struct_free(ws, bo);
   return true;
}

static void
radv_wddm2_bo_destroy_now(struct radv_wddm2_winsys *ws, struct radv_wddm2_bo *bo)
{
   radv_wddm2_bo_destroy_now_status(ws, bo, NULL);
}

/* Deferred destruction (amdgpu-wddm), R v2 (BD-201, DESIGN.md 6).
 *
 * The amdgpu kernel keeps a freed BO, its pages and its VA mapping until the fences of the work that
 * used it signal, so a Vulkan-level free of memory still in use is harmless on Linux. WDDM gives the
 * same guarantee for an allocation, through the OS: DestroyAllocation2 with flags 0 defers the
 * destruction until the commands queued before the request finish, and the API-allocated VA range goes
 * with the allocation (d3dukmdt.md:3398-3402, d3dkmthk.md:13810). So an ordinary BO is released at its
 * destroy, with no record, no wait and no allocation of ours (R1, radv_wddm2_bo_destroy_now).
 *
 * What the OS does not cover is a range this driver owns by itself: a virtual BO's reservations, and a
 * REPLAYABLE BO's address, which has to be free when the destroy returns (radv_wddm2_bo_owns_va). Such
 * a BO is held here (R2) until the progress values captured at its destroy are reached, which covers
 * every submission in flight then; the values are compared against the queues' fence pages with no
 * kernel call, at every submission, BO creation and BO destruction, and at a queue's idle point. An
 * allocation that fails for want of memory or of address space sweeps and CPU-waits for the oldest held
 * range before it gives up. Borrowed BOs are the host's, which retires them itself.
 * BC250_DEFERRED_DESTROY=0 turns the hold off; an ordinary BO's release does not depend on it.
 *
 * Nothing is ever released without proof (owner criterion 2): a failed wait, a timeout, a missing
 * tracker and teardown are not proof, and the only answer to a missing proof is to keep the range or, at
 * teardown, to leak it and count it (R5). Every allocation the ICD still holds has an owner and a
 * counter: the BD-045 Unlock2 refusal (locked_*) and a refused DestroyAllocation2 (refused_*), both
 * retried at the drain points. A cap on held bytes never forces a release; it only reports (R7).
 *
 * The hold needs one allocation, of the entry that records the captured values, and the destroy path may
 * not depend on it (BD-201): the answer to "no host memory" cannot be a VA free under running work. An
 * ordinary BO needs no entry at all, so the question only arises for an R2 BO, and the answer there is
 * to give its range up unfreed and count it (leaked_ranges), never to free it.
 *
 * The witness, which needs no fault: every submission stamps the BOs it names with its queue and the
 * progress value it signals (radv_wddm2_cs.c), and a destroy whose stamp has not retired counts as
 * destroyed in flight, by class. The first RADV_WDDM2_WITNESS_LINES such destroys are logged with
 * their stack, totals at powers of two, and a finish line at teardown. BC250_DEFERRED_WITNESS=0 turns
 * it off. Application memory that a submission reaches only through addresses (descriptor buffers,
 * buffer device addresses) is in no BO set: the witness cannot see its use, the hold covers it anyway.
 *
 * The log: nothing is written unless BC250_DEFERRED_LOG names a file. There is no default path any
 * more: the driver that an application gets writes into no directory of its own, and a line asked for
 * is written through and flushed, and goes to stderr as well with AMDGPU_WDDM_LOG=stderr
 * (amdgpu_wddm_log). The submission-path knobs are the host's (struct bc250_host_policy version 2);
 * every other knob, and every knob the host did not name, is read from the environment alone.
 */
struct radv_wddm2_deferred_wait {
   struct radv_wddm2_tracker *tracker;
   uint64_t value;
};

struct radv_wddm2_deferred_bo {
   struct list_head link;
   struct radv_wddm2_bo *bo;
   uint64_t since_ns;
   unsigned wait_count;
   struct radv_wddm2_deferred_wait waits[];
};

/* The entry of a held BO is the one allocation the destroy path makes (BD-201). The counter below
 * forces that allocation to fail, for the winsys host tests, which are the only writers of it; no
 * driver code writes it, so an installed driver reads 0 and allocates as before. It is not a knob: no
 * environment variable and no host policy reaches it. */
int32_t radv_wddm2_deferred_entry_fail;

static struct radv_wddm2_deferred_bo *
radv_wddm2_deferred_entry_alloc(unsigned trackers)
{
   if (unlikely(p_atomic_read(&radv_wddm2_deferred_entry_fail) > 0)) {
      p_atomic_dec(&radv_wddm2_deferred_entry_fail);
      return NULL;
   }
   return malloc(sizeof(struct radv_wddm2_deferred_bo) + trackers * sizeof(struct radv_wddm2_deferred_wait));
}

static bool
radv_wddm2_deferred_debugger_lines(void)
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

static int32_t radv_wddm2_deferred_line_budget = 256;

static simple_mtx_t radv_wddm2_deferred_log_mtx = SIMPLE_MTX_INITIALIZER;
static bool radv_wddm2_deferred_log_opened;
static char radv_wddm2_deferred_log_knob[512];
static char radv_wddm2_deferred_log_name[512] = "(none)";
#ifdef _WIN32
static HANDLE radv_wddm2_deferred_log_file = INVALID_HANDLE_VALUE;

static HANDLE
radv_wddm2_deferred_log_try(const char *path)
{
   return CreateFileA(path, GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, NULL,
                      OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL | FILE_FLAG_WRITE_THROUGH, NULL);
}
#endif

static void
radv_wddm2_deferred_log_open_locked(void)
{
   if (radv_wddm2_deferred_log_opened)
      return;
   radv_wddm2_deferred_log_opened = true;
#ifdef _WIN32
   /* A file is written only where BC250_DEFERRED_LOG names one. An installed driver creates no file of its
    * own: until 2026-10-03 this opened C:\BC250\tmp\amdgpu_wddm_radv-deferred-<pid>.log on every bc250 winsys
    * and fell back to %TEMP%, so every process that loaded the ICD, dwm.exe included, left a write-through
    * flushed log behind in a hardcoded lab directory. The witness still runs and its lines still reach
    * amdgpu_wddm_log and, under AMDGPU_WDDM_DDI_TRACE=2, the debugger; they just have nowhere to land by
    * default. %s of the name is "(none)" then, which the header line prints. */
   char path[512];
   HANDLE file = INVALID_HANDLE_VALUE;
   if (radv_wddm2_deferred_log_knob[0]) {
      /* %p in the name is this process's id, so one setting gives a game and its helper a file each, the
       * way the old hardcoded name did. Without it they would share one file and interleave. */
      const char *mark = strstr(radv_wddm2_deferred_log_knob, "%p");
      if (mark)
         snprintf(path, sizeof(path), "%.*s%lu%s", (int)(mark - radv_wddm2_deferred_log_knob),
                  radv_wddm2_deferred_log_knob, (unsigned long)GetCurrentProcessId(), mark + 2);
      else
         snprintf(path, sizeof(path), "%s", radv_wddm2_deferred_log_knob);
      file = radv_wddm2_deferred_log_try(path);
   }
   if (file != INVALID_HANDLE_VALUE) {
      LARGE_INTEGER zero = {0};
      SetFilePointerEx(file, zero, NULL, FILE_END);
      snprintf(radv_wddm2_deferred_log_name, sizeof(radv_wddm2_deferred_log_name), "%s", path);
   }
   radv_wddm2_deferred_log_file = file;
#endif
}

/* The log file's name; opens it on first use. */
static const char *
radv_wddm2_deferred_log_path(void)
{
   simple_mtx_lock(&radv_wddm2_deferred_log_mtx);
   radv_wddm2_deferred_log_open_locked();
   simple_mtx_unlock(&radv_wddm2_deferred_log_mtx);
   return radv_wddm2_deferred_log_name;
}

/* The log file when BC250_DEFERRED_LOG named one (by default there is none), stderr with
 * AMDGPU_WDDM_LOG=stderr; with AMDGPU_WDDM_DDI_TRACE=2 also the debugger, at most 256 lines. */
static void
radv_wddm2_deferred_line(const char *format, ...)
{
   char text[3584];
   va_list args;
   va_start(args, format);
   vsnprintf(text, sizeof(text), format, args);
   va_end(args);
   amdgpu_wddm_log("bc250: deferred destroy: %s\n", text);
#ifdef _WIN32
   char line[3840];
   SYSTEMTIME utc;
   LARGE_INTEGER now;
   GetSystemTime(&utc);
   QueryPerformanceCounter(&now);
   int len = snprintf(line, sizeof(line), "%04u-%02u-%02uT%02u:%02u:%02u.%03uZ qpc=%lld tid=%lu deferred destroy: %s\n",
                      utc.wYear, utc.wMonth, utc.wDay, utc.wHour, utc.wMinute, utc.wSecond, utc.wMilliseconds,
                      (long long)now.QuadPart, (unsigned long)GetCurrentThreadId(), text);
   if (len < 0)
      return;
   if (len >= (int)sizeof(line)) {
      len = sizeof(line) - 1;
      line[len - 1] = '\n';
   }
   simple_mtx_lock(&radv_wddm2_deferred_log_mtx);
   radv_wddm2_deferred_log_open_locked();
   if (radv_wddm2_deferred_log_file != INVALID_HANDLE_VALUE) {
      DWORD written = 0;
      WriteFile(radv_wddm2_deferred_log_file, line, (DWORD)len, &written, NULL);
      FlushFileBuffers(radv_wddm2_deferred_log_file);
   }
   simple_mtx_unlock(&radv_wddm2_deferred_log_mtx);
   if (radv_wddm2_deferred_debugger_lines() && p_atomic_dec_return(&radv_wddm2_deferred_line_budget) >= 0) {
      char debugger[3840];
      snprintf(debugger, sizeof(debugger), "amdgpu_wddm_radv deferred destroy: %s qpc=%lld thread=%lu\n", text,
               (long long)now.QuadPart, (unsigned long)GetCurrentThreadId());
      OutputDebugStringA(debugger);
   }
#endif
}

/* The knobs. The host decides the submission-path ones in its own binary (struct bc250_host_policy,
 * version 2); for every knob the host did not name, the environment is read, so a bisect needs no new
 * binary. The machine-wide file C:\BC250\tmp\amdgpu_wddm_radv.cfg is gone: every process that loaded
 * this ICD read it, dwm.exe on the GPU desktop route included, and no trial ever recorded its contents,
 * so it could change a measured run invisibly. The release flavour reads no knob (BD-167): each one keeps
 * its default, as with the variable unset, and only the host policy can change it. */
#if defined(AMDGPU_WDDM_LAB_FLAVOUR)
static const char *
radv_wddm2_knob(const char *key, const char **source)
{
   const char *env = getenv(key);
   if (env && *env) {
      *source = "env";
      return env;
   }
   *source = "default";
   return NULL;
}
#endif

/* The witness's classes: which RADV owner the creation looks like (radv_radeon_winsys.h priorities). */
enum radv_wddm2_bo_class {
   RADV_WDDM2_CLASS_VIRTUAL,
   RADV_WDDM2_CLASS_COMMAND_STREAM,
   RADV_WDDM2_CLASS_SHADER_RING,
   RADV_WDDM2_CLASS_CPU_UPLOAD,
   RADV_WDDM2_CLASS_DESCRIPTOR_POOL,
   RADV_WDDM2_CLASS_QUERY_POOL,
   RADV_WDDM2_CLASS_APPLICATION,
   RADV_WDDM2_CLASS_OTHER,
};
_Static_assert(RADV_WDDM2_CLASS_OTHER + 1 == RADV_WDDM2_BO_CLASSES, "the witness counts every class");

static const char *const radv_wddm2_bo_class_names[RADV_WDDM2_BO_CLASSES] = {
   "virtual", "command-stream", "shader-ring", "cpu-upload", "descriptor-pool", "query-pool", "application", "other",
};

static enum radv_wddm2_bo_class
radv_wddm2_bo_class_of(const struct radv_wddm2_bo *bo)
{
   const uint32_t f = bo->flags;
   if (bo->base.is_virtual)
      return RADV_WDDM2_CLASS_VIRTUAL;
   /* radv_winsys_cs_bo_create */
   if (bo->priority == RADV_BO_PRIORITY_CS && (f & RADEON_FLAG_GL2_BYPASS) && (f & RADEON_FLAG_READ_ONLY))
      return RADV_WDDM2_CLASS_COMMAND_STREAM;
   /* radv_shader.c arenas, radv_queue.c rings and scratch */
   if (bo->priority == RADV_BO_PRIORITY_SHADER)
      return RADV_WDDM2_CLASS_SHADER_RING;
   /* radv_cmd_buffer.c upload BOs, fence and EOP BOs, the shader DMA BO */
   if (bo->priority == RADV_BO_PRIORITY_UPLOAD_BUFFER && (f & RADEON_FLAG_CPU_ACCESS) && (f & RADEON_FLAG_GTT_WC))
      return RADV_WDDM2_CLASS_CPU_UPLOAD;
   /* radv_descriptor_pool.c */
   if (bo->priority == RADV_BO_PRIORITY_DESCRIPTOR && (f & RADEON_FLAG_READ_ONLY) && !(f & RADEON_FLAG_CPU_ACCESS))
      return RADV_WDDM2_CLASS_DESCRIPTOR_POOL;
   if (bo->priority == RADV_BO_PRIORITY_QUERY_POOL)
      return RADV_WDDM2_CLASS_QUERY_POOL;
   /* application memory, and radv_device.c's zero BO (priority 0) */
   if (bo->priority <= RADV_BO_PRIORITY_APPLICATION_MAX)
      return RADV_WDDM2_CLASS_APPLICATION;
   return RADV_WDDM2_CLASS_OTHER;
}

static void
radv_wddm2_flag_names(uint32_t flags, char *out, size_t size)
{
   static const char *const names[] = {
      "GTT_WC",       "CPU_ACCESS",   "NO_CPU_ACCESS",   "VIRTUAL",       "GL2_BYPASS",       "IMPLICIT_SYNC",
      "NO_INTERPROCESS_SHARING",      "READ_ONLY",       "32BIT",         "PREFER_LOCAL_BO",  "REPLAYABLE",
      "DISCARDABLE",  "GFX12_ALLOW_DCC", "VM_UPDATE_WAIT", "VM_PAD_1PAGE", "ENCRYPTED",
      "EMULATE_SPARSE_RESIDENCY",
   };
   size_t used = 0;
   out[0] = 0;
   for (unsigned i = 0; i < 32; i++) {
      if (!(flags & (1u << i)))
         continue;
      char unknown[16];
      const char *name = unknown;
      if (i < ARRAY_SIZE(names))
         name = names[i];
      else
         snprintf(unknown, sizeof(unknown), "bit%u", i);
      const int n = snprintf(out + used, size - used, "%s%s", used ? "|" : "", name);
      if (n < 0 || (size_t)n >= size - used)
         break;
      used += n;
   }
}

/* module+offset per frame, module base names only (no paths). */
static void
radv_wddm2_symbolize(void *const *frames, unsigned n, char *out, size_t size)
{
   size_t used = 0;
   out[0] = 0;
   for (unsigned i = 0; i < n; i++) {
      char name[260] = "?";
      uintptr_t base = 0;
#ifdef _WIN32
      HMODULE module = NULL;
      if (GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                             (LPCSTR)frames[i], &module) &&
          module) {
         char path[MAX_PATH];
         const DWORD len = GetModuleFileNameA(module, path, sizeof(path));
         if (len && len < sizeof(path)) {
            const char *slash = strrchr(path, '\\');
            snprintf(name, sizeof(name), "%s", slash ? slash + 1 : path);
         }
         base = (uintptr_t)module;
      }
#endif
      const int k = snprintf(out + used, size - used, "%s%s+0x%" PRIxPTR, i ? " " : "", name,
                             (uintptr_t)frames[i] - base);
      if (k < 0 || (size_t)k >= size - used)
         break;
      used += k;
   }
}

/* Physical bytes a held BO keeps; a virtual BO keeps only its VA reservation. */
static uint64_t
radv_wddm2_held_bytes(const struct radv_wddm2_bo *bo)
{
   return bo->base.is_virtual ? 0 : bo->base.size;
}

/* R7/G4: the address space this BO still owns, the only thing an R2 hold keeps from the OS. Zero for an
 * ordinary BO, whose range the OS frees with the allocation, and zero once the range is gone. A range
 * whose own free succeeded while the other one was refused no longer counts. */
static uint64_t
radv_wddm2_va_bytes(const struct radv_wddm2_bo *bo)
{
   if (!radv_wddm2_bo_owns_va(bo) || bo->va_gone)
      return 0;
   uint64_t bytes = 0;
   if (!bo->va_freed)
      bytes += bo->reserved_size ? bo->reserved_size : bo->base.size;
   if (bo->sparse_high_va && !bo->sparse_high_freed)
      bytes += align64(bo->base.size, 65536);
   return bytes;
}

static uint64_t
radv_wddm2_ms(uint64_t ns)
{
   return ns / 1000000u;
}

struct radv_wddm2_tracker *
radv_wddm2_tracker_attach(struct radv_wddm2_winsys *ws, uint32_t fence, const uint64_t *value_map, uint32_t context)
{
   if ((!ws->deferred.enabled && !ws->deferred.witness) || !value_map)
      return NULL;
   struct radv_wddm2_tracker *tracker = CALLOC_STRUCT(radv_wddm2_tracker);
   if (!tracker) {
      radv_wddm2_deferred_line("no memory for the tracker of context 0x%x: its work is not waited for", context);
      return NULL;
   }
   tracker->value_map = value_map;
   tracker->fence = fence;
   tracker->context = context;
   tracker->refs = 1;
   tracker->attached = true;
   simple_mtx_lock(&ws->deferred.lock);
   tracker->serial = ++ws->deferred.next_serial;
   if (!tracker->serial) /* 0 means "no submission" in a stamp */
      tracker->serial = ++ws->deferred.next_serial;
   list_addtail(&tracker->link, &ws->deferred.trackers);
   simple_mtx_unlock(&ws->deferred.lock);
   return tracker;
}

static void
radv_wddm2_tracker_unref_locked(struct radv_wddm2_tracker *tracker)
{
   assert(tracker->refs > 0);
   if (--tracker->refs == 0) {
      list_del(&tracker->link);
      FREE(tracker);
   }
}

/* R4 (DESIGN.md 6.4): what counts as proof that the work up to value completed on this queue. Only the
 * GPU-written value does. A tracker with no value page is not proof, and neither is UINT64_MAX in the
 * page: that value is undocumented as a loss marker (native-gpu-fence-objects.md:46 is MonitoredValue,
 * another field), so a read of it proves nothing in either direction. retired_done is set only where
 * every published value was proved before the page went (a retired detach, the reap), and that proof
 * carries all the values an entry can name, because an entry never names a value above the one
 * published at its destroy. A failed wait, a timeout, a missing tracker and teardown are never proof. */
static bool
radv_wddm2_tracker_retired_locked(const struct radv_wddm2_tracker *tracker, uint64_t value)
{
   if (tracker->retired_done)
      return true;
   if (!tracker->value_map)
      return false;
   const uint64_t seen = p_atomic_read(tracker->value_map);
   if (seen == UINT64_MAX)
      return false;
   return seen >= value;
}

/* The value page goes only where every published value is proved: the tracker then answers every
 * later question without the page. */
static void
radv_wddm2_tracker_page_done_locked(struct radv_wddm2_tracker *tracker)
{
   tracker->retired_done = true;
   tracker->value_map = NULL;
}

void
radv_wddm2_tracker_detach(struct radv_wddm2_winsys *ws, struct radv_wddm2_tracker *tracker, bool retired)
{
   if (!tracker)
      return;
   simple_mtx_lock(&ws->deferred.lock);
   assert(tracker->attached);
   /* A CPU wait of an allocation or of teardown may be using the fence: the fence goes only after that
    * wait. Every value the queue signalled retired, so that wait returns at once. */
   while (retired && tracker->waiters) {
      simple_mtx_unlock(&ws->deferred.lock);
      os_time_sleep(100);
      simple_mtx_lock(&ws->deferred.lock);
   }
   /* BD-212: whether the published work really retired decides this, not the caller's word. A value
    * still unretired keeps the tracker listed, with its fence and its value page, and keeps the
    * queue's reference with it: the queue that could not retire keeps its fence too (it releases
    * nothing until its work retired), so the page stays mapped and later destroys still record a wait
    * for that value. radv_wddm2_tracker_reap_locked drops the reference once the value retires.
    * Dropping the tracker here is the BD-212 breach: every later destroy would record no wait for a
    * queue whose work is still running. */
   const uint64_t value = p_atomic_read(&tracker->published);
   const bool unretired = value && !radv_wddm2_tracker_retired_locked(tracker, value);
   tracker->attached = false;
   if (unretired) {
      tracker->abandoned = true;
      p_atomic_inc(&ws->deferred.abandoned);
      radv_wddm2_deferred_line("the queue of context 0x%x went with %" PRIu64
                               " published and %" PRIu64 " retired: its tracker stays until it retires",
                               tracker->context, value, tracker->value_map ? p_atomic_read(tracker->value_map) : 0);
   } else {
      /* Retired, or it never published: the fence may go right after this call and nothing reads the
       * page again. */
      radv_wddm2_tracker_page_done_locked(tracker);
      radv_wddm2_tracker_unref_locked(tracker);
   }
   simple_mtx_unlock(&ws->deferred.lock);
}

/* BD-212: drops the reference an abandoned tracker kept, once its published work retired. Only the
 * reference goes: an entry that still names the tracker holds its own. */
static void
radv_wddm2_tracker_reap_locked(struct radv_wddm2_winsys *ws)
{
   list_for_each_entry_safe (struct radv_wddm2_tracker, tracker, &ws->deferred.trackers, link) {
      if (!tracker->abandoned)
         continue;
      const uint64_t value = p_atomic_read(&tracker->published);
      if (value && !radv_wddm2_tracker_retired_locked(tracker, value))
         continue;
      tracker->abandoned = false;
      p_atomic_dec(&ws->deferred.abandoned);
      radv_wddm2_tracker_page_done_locked(tracker);
      ws->deferred.reaped++;
      radv_wddm2_tracker_unref_locked(tracker);
   }
}

static int
radv_wddm2_bo_cache_key(struct radv_wddm2_winsys *ws, uint64_t phys_size, enum radeon_bo_domain initial_domain,
                        enum radeon_bo_flag flags, unsigned priority, uint32_t *out_cache_flags)
{
   if (!ws->bc250 || !ws->deferred.enabled || ws->debug_all_bos || ws->debug_log_bos || ws->adapter_query ||
       p_atomic_read(&ws->bo_cache.disabled))
      return -1;
   /* Strict allowlist: only transient CPU-written CS and upload BOs are cached. Note that
    * RADV_BO_PRIORITY_SCRATCH == RADV_BO_PRIORITY_SHADER == RADV_BO_PRIORITY_CS (31) and
    * RADV_BO_PRIORITY_FENCE == RADV_BO_PRIORITY_DESCRIPTOR == RADV_BO_PRIORITY_UPLOAD_BUFFER (30),
    * so priority alone is insufficient: disambiguate strictly by the exact flag signatures used by
    * radv_winsys_cs_bo_create (GL2_BYPASS | READ_ONLY) and RADV's 32-bit transient upload
    * allocators (32BIT, neither GL2_BYPASS nor READ_ONLY). FENCE, SCRATCH, SHADER, DESCRIPTOR,
    * and perf-counter BOs (which may rely on VidMm zero-init) always receive fresh allocations. */
   const uint32_t allowed = RADEON_FLAG_INTERNAL | RADEON_FLAG_NO_INTERPROCESS_SHARING | RADEON_FLAG_CPU_ACCESS |
                            RADEON_FLAG_GTT_WC | RADEON_FLAG_READ_ONLY | RADEON_FLAG_32BIT | RADEON_FLAG_GL2_BYPASS |
                            RADEON_FLAG_PREFER_LOCAL_BO;
   if ((flags & ~allowed) != 0)
      return -1;
   if (!(flags & RADEON_FLAG_INTERNAL) || !(flags & RADEON_FLAG_NO_INTERPROCESS_SHARING) ||
       !(flags & RADEON_FLAG_CPU_ACCESS))
      return -1;
   const bool is_cs = (priority == RADV_BO_PRIORITY_CS) && (flags & RADEON_FLAG_GL2_BYPASS) &&
                      (flags & RADEON_FLAG_READ_ONLY);
   const bool is_upload = (priority == RADV_BO_PRIORITY_UPLOAD_BUFFER) && (flags & RADEON_FLAG_32BIT) &&
                          !(flags & (RADEON_FLAG_GL2_BYPASS | RADEON_FLAG_READ_ONLY));
   if (!is_cs && !is_upload)
      return -1;
   if (initial_domain != RADEON_DOMAIN_VRAM && initial_domain != RADEON_DOMAIN_GTT)
      return -1;
   /* Bucket by ceil(log2(phys_size)) so non-power-of-two page-aligned CS sizes (e.g. 80 KiB /
    * 160 KiB from radv_winsys_cs_get_initial_size / grow in GTT) are cached while try_acquire
    * still requires an exact cand->base.size == phys_size match. */
   if (phys_size < (1ull << RADV_WDDM2_BO_CACHE_MIN_SHIFT) ||
       phys_size > (1ull << RADV_WDDM2_BO_CACHE_MAX_SHIFT) || (phys_size & 0xFFFull) != 0)
      return -1;
   *out_cache_flags = flags & (RADEON_FLAG_CPU_ACCESS | RADEON_FLAG_GTT_WC | RADEON_FLAG_READ_ONLY |
                               RADEON_FLAG_32BIT | RADEON_FLAG_GL2_BYPASS | RADEON_FLAG_PREFER_LOCAL_BO);
   unsigned shift = RADV_WDDM2_BO_CACHE_MIN_SHIFT;
   while (shift < RADV_WDDM2_BO_CACHE_MAX_SHIFT && (1ull << shift) < phys_size)
      shift++;
   return (int)(shift - RADV_WDDM2_BO_CACHE_MIN_SHIFT);
}

static bool
radv_wddm2_bo_cache_retag(struct radv_wddm2_winsys *ws, uint32_t handle, uint32_t action)
{
   if (!ws->host.dispatch)
      return true;
   struct bc250_host_retag retag = {
      .sType = BC250_HOST_RETAG_STYPE,
      .size = (uint32_t)sizeof(retag),
      .handle = handle,
      .action = action,
   };
   const int32_t status = ws->host.dispatch(ws->host.userdata, BC250_HOST_RETAG_ALLOCATION, &retag);
   if (status < 0) {
      if (status == STATUS_DEVICE_REMOVED)
         (void)radv_wddm2_allocation_error(ws, status);
      if ((action == BC250_HOST_RETAG_PROBE || action == BC250_HOST_RETAG_RELEASE) &&
          (status == (int32_t)0xC0000002u || status == (int32_t)0xC00000BBu || status == (int32_t)0xC000000Du))
         p_atomic_set(&ws->bo_cache.disabled, 1);
      return false;
   }
   return true;
}

static void
radv_wddm2_bo_cache_release_waits_locked(struct radv_wddm2_bo *bo)
{
   for (uint8_t i = 0; i < bo->cache_wait_count; i++) {
      if (bo->cache_wait_trackers[i]) {
         radv_wddm2_tracker_unref_locked(bo->cache_wait_trackers[i]);
         bo->cache_wait_trackers[i] = NULL;
      }
      bo->cache_wait_values[i] = 0;
   }
   bo->cache_wait_count = 0;
}

static void
radv_wddm2_bo_cache_destroy_list(struct radv_wddm2_winsys *ws, struct list_head *list)
{
   if (list_is_empty(list))
      return;
   simple_mtx_lock(&ws->deferred.lock);
   list_for_each_entry (struct radv_wddm2_bo, bo, list, pool_link)
      radv_wddm2_bo_cache_release_waits_locked(bo);
   simple_mtx_unlock(&ws->deferred.lock);
   list_for_each_entry_safe (struct radv_wddm2_bo, bo, list, pool_link) {
      list_del(&bo->pool_link);
      bo->cached = false;
      radv_wddm2_bo_destroy_now(ws, bo);
   }
}

static bool
radv_wddm2_bo_cache_purge_budgeted(struct radv_wddm2_winsys *ws, bool all, unsigned max_purges, bool *hit_limit)
{
   if (hit_limit)
      *hit_limit = false;
   if (!p_atomic_read(&ws->bo_cache.count))
      return false;
   struct list_head to_destroy;
   list_inithead(&to_destroy);
   const uint64_t max_age = ws->bo_cache.max_age_ns ? ws->bo_cache.max_age_ns : RADV_WDDM2_BO_CACHE_MAX_AGE_NS;
   const uint64_t now = all ? 0 : os_time_get_nano();
   uint32_t purged = 0;
   bool more_expired = false;
   simple_mtx_lock(&ws->bo_cache.lock);
   if (!all && max_purges) {
      /* Global FIFO across all buckets so small-bucket churn never starves expired large BOs. */
      while (purged < max_purges) {
         struct radv_wddm2_bo *oldest = NULL;
         for (unsigned b = 0; b < RADV_WDDM2_BO_CACHE_BUCKETS; b++) {
            if (list_is_empty(&ws->bo_cache.buckets[b]))
               continue;
            struct radv_wddm2_bo *head =
               list_first_entry(&ws->bo_cache.buckets[b], struct radv_wddm2_bo, pool_link);
            if (now < head->cache_entered_ns || now - head->cache_entered_ns < max_age)
               continue;
            if (!oldest || head->cache_entered_ns < oldest->cache_entered_ns)
               oldest = head;
         }
         if (!oldest)
            break;
         list_del(&oldest->pool_link);
         oldest->cached = false;
         list_addtail(&oldest->pool_link, &to_destroy);
         p_atomic_set(&ws->bo_cache.count, ws->bo_cache.count - 1);
         ws->bo_cache.bytes -= oldest->base.size;
         purged++;
      }
      if (purged >= max_purges) {
         for (unsigned b = 0; b < RADV_WDDM2_BO_CACHE_BUCKETS; b++) {
            if (list_is_empty(&ws->bo_cache.buckets[b]))
               continue;
            struct radv_wddm2_bo *head =
               list_first_entry(&ws->bo_cache.buckets[b], struct radv_wddm2_bo, pool_link);
            if (now >= head->cache_entered_ns && now - head->cache_entered_ns >= max_age) {
               more_expired = true;
               break;
            }
         }
      }
   } else {
      for (unsigned b = 0; b < RADV_WDDM2_BO_CACHE_BUCKETS; b++) {
         list_for_each_entry_safe (struct radv_wddm2_bo, bo, &ws->bo_cache.buckets[b], pool_link) {
            if (!all && (now < bo->cache_entered_ns || now - bo->cache_entered_ns < max_age))
               break; /* FIFO: entries after this one are newer */
            list_del(&bo->pool_link);
            bo->cached = false;
            list_addtail(&bo->pool_link, &to_destroy);
            p_atomic_set(&ws->bo_cache.count, ws->bo_cache.count - 1);
            ws->bo_cache.bytes -= bo->base.size;
            purged++;
         }
      }
   }
   if (purged)
      ws->bo_cache.purges += purged;
   simple_mtx_unlock(&ws->bo_cache.lock);
   if (hit_limit)
      *hit_limit = more_expired;
   radv_wddm2_bo_cache_destroy_list(ws, &to_destroy);
   return purged > 0;
}

static bool
radv_wddm2_bo_cache_purge(struct radv_wddm2_winsys *ws, bool all)
{
   return radv_wddm2_bo_cache_purge_budgeted(ws, all, 0u, NULL);
}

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
   if (p_atomic_read(next_ns_ptr) != expected_next)
      return;
   const uint64_t gate_ms = radv_wddm2_coarse_gate_deadline_ms(base_tick_ms, interval_ns);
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
   const uint64_t gate_ms = p_atomic_read(gate_tick_ms);
   _ReadBarrier();
#else
   MemoryBarrier();
   const uint64_t gate_ms = p_atomic_read(gate_tick_ms);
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

static bool
radv_wddm2_bo_cache_try_insert(struct radv_wddm2_winsys *ws, struct radv_wddm2_bo *bo)
{
   if (bo->borrowed || bo->resource_handle || bo->host_primary || bo->lock_kept || bo->lock_failed ||
       bo->va_leaked || bo->va_gone || bo->base.is_virtual || radv_wddm2_bo_owns_va(bo) ||
       radv_wddm2_device_is_lost(&ws->base))
      return false;
   uint32_t key_flags = 0;
   const int bucket = radv_wddm2_bo_cache_key(ws, bo->base.size, bo->base.initial_domain, bo->flags,
                                              bo->priority, &key_flags);
   if (bucket < 0)
      return false;

   struct radv_wddm2_tracker *wait_trackers[RADV_WDDM2_BO_CACHE_MAX_WAITS];
   uint64_t wait_values[RADV_WDDM2_BO_CACHE_MAX_WAITS];
   uint8_t waits = 0;
   bool overflow = false;
   simple_mtx_lock(&ws->deferred.lock);
   list_for_each_entry (struct radv_wddm2_tracker, tracker, &ws->deferred.trackers, link) {
      const uint64_t value = p_atomic_read(&tracker->published);
      if (!value || radv_wddm2_tracker_retired_locked(tracker, value))
         continue;
      if (waits >= RADV_WDDM2_BO_CACHE_MAX_WAITS) {
         overflow = true;
         break;
      }
      wait_trackers[waits] = tracker;
      wait_values[waits] = value;
      tracker->refs++;
      waits++;
   }
   if (overflow) {
      for (uint8_t i = 0; i < waits; i++)
         radv_wddm2_tracker_unref_locked(wait_trackers[i]);
      simple_mtx_unlock(&ws->deferred.lock);
      return false;
   }
   simple_mtx_unlock(&ws->deferred.lock);

   if (!radv_wddm2_bo_cache_retag(ws, bo->base.handle, BC250_HOST_RETAG_RELEASE)) {
      if (waits) {
         simple_mtx_lock(&ws->deferred.lock);
         for (uint8_t i = 0; i < waits; i++)
            radv_wddm2_tracker_unref_locked(wait_trackers[i]);
         simple_mtx_unlock(&ws->deferred.lock);
      }
      return false;
   }

   struct list_head evict_list;
   list_inithead(&evict_list);
   simple_mtx_lock(&ws->bo_cache.lock);
   /* Sample coarse tick before QPC inside bo_cache.lock so per-bucket FIFO order is strictly
    * monotonic and any armed coarse gate never overshoots now + interval. */
   const uint64_t base_tick_ms = radv_wddm2_coarse_tick_ms();
   const uint64_t now = os_time_get_nano();
   for (uint8_t i = 0; i < waits; i++) {
      bo->cache_wait_trackers[i] = wait_trackers[i];
      bo->cache_wait_values[i] = wait_values[i];
   }
   bo->cache_wait_count = waits;
   bo->cache_flags = key_flags;
   bo->cache_entered_ns = now;
   bo->destroyed = true;
   bo->cached = true;
   if (!p_atomic_read(&ws->bo_cache.trim_next_ns)) {
      const uint64_t interval =
         ws->bo_cache.trim_interval_ns ? ws->bo_cache.trim_interval_ns : RADV_WDDM2_BO_CACHE_TRIM_INTERVAL_NS;
      const uint64_t deadline = now + interval;
      if (p_atomic_cmpxchg(&ws->bo_cache.trim_next_ns, 0ull, deadline) == 0ull) {
         radv_wddm2_coarse_gate_arm_locked(&ws->bo_cache.trim_next_ns, deadline, base_tick_ms, interval,
                                           &ws->bo_cache.trim_gate_for_next_ns, &ws->bo_cache.trim_gate_tick_ms);
      }
   }
   list_addtail(&bo->pool_link, &ws->bo_cache.buckets[bucket]);
   p_atomic_set(&ws->bo_cache.count, ws->bo_cache.count + 1);
   ws->bo_cache.bytes += bo->base.size;
   ws->bo_cache.inserts++;
   while (ws->bo_cache.count > RADV_WDDM2_BO_CACHE_MAX_COUNT ||
          ws->bo_cache.bytes > RADV_WDDM2_BO_CACHE_MAX_BYTES) {
      struct radv_wddm2_bo *oldest = NULL;
      for (unsigned b = 0; b < RADV_WDDM2_BO_CACHE_BUCKETS; b++) {
         if (list_is_empty(&ws->bo_cache.buckets[b]))
            continue;
         struct radv_wddm2_bo *head = list_first_entry(&ws->bo_cache.buckets[b], struct radv_wddm2_bo, pool_link);
         if (head == bo)
            continue;
         if (!oldest || head->cache_entered_ns < oldest->cache_entered_ns)
            oldest = head;
      }
      if (!oldest)
         break;
      list_del(&oldest->pool_link);
      oldest->cached = false;
      list_addtail(&oldest->pool_link, &evict_list);
      p_atomic_set(&ws->bo_cache.count, ws->bo_cache.count - 1);
      ws->bo_cache.bytes -= oldest->base.size;
      ws->bo_cache.evictions++;
   }
   simple_mtx_unlock(&ws->bo_cache.lock);
   radv_wddm2_bo_cache_destroy_list(ws, &evict_list);
   return true;
}

static bool
radv_wddm2_bo_cache_try_acquire(struct radv_wddm2_winsys *ws, uint64_t phys_size, uint32_t phys_alignment,
                                enum radeon_bo_domain initial_domain, enum radeon_bo_domain account_domain,
                                enum radeon_bo_flag flags, unsigned priority,
                                struct radeon_winsys_bo **out_bo)
{
   uint32_t key_flags = 0;
   const int bucket = radv_wddm2_bo_cache_key(ws, phys_size, initial_domain, flags, priority, &key_flags);
   if (bucket < 0 || !p_atomic_read(&ws->bo_cache.count))
      return false;

   struct radv_wddm2_bo *found = NULL;
   simple_mtx_lock(&ws->bo_cache.lock);
   list_for_each_entry_safe (struct radv_wddm2_bo, cand, &ws->bo_cache.buckets[bucket], pool_link) {
      if (cand->base.initial_domain != initial_domain || cand->account_domain != account_domain ||
          cand->cache_flags != key_flags ||
          cand->base.size != phys_size || cand->phys_alignment < phys_alignment ||
          (phys_alignment && (cand->base.va % phys_alignment) != 0))
         continue;
      bool ready = true;
      if (cand->cache_wait_count) {
         simple_mtx_lock(&ws->deferred.lock);
         for (uint8_t i = 0; i < cand->cache_wait_count; i++) {
            if (!radv_wddm2_tracker_retired_locked(cand->cache_wait_trackers[i], cand->cache_wait_values[i])) {
               ready = false;
               break;
            }
         }
         if (ready)
            radv_wddm2_bo_cache_release_waits_locked(cand);
         simple_mtx_unlock(&ws->deferred.lock);
      }
      if (!ready)
         continue;
      list_del(&cand->pool_link);
      cand->cached = false;
      p_atomic_set(&ws->bo_cache.count, ws->bo_cache.count - 1);
      ws->bo_cache.bytes -= cand->base.size;
      ws->bo_cache.hits++;
      found = cand;
      break;
   }
   if (!found)
      ws->bo_cache.misses++;
   simple_mtx_unlock(&ws->bo_cache.lock);

   if (!found)
      return false;

   found->destroyed = false;
   found->last_use_serial = 0;
   found->last_use_value = 0;
   found->priority = MIN2(priority, UINT8_MAX);
   found->flags = flags;
   memset(&found->md, 0, sizeof(found->md));
   if (!radv_wddm2_bo_cache_retag(ws, found->base.handle, BC250_HOST_RETAG_ACQUIRE)) {
      found->destroyed = true;
      radv_wddm2_bo_destroy_now(ws, found);
      return false;
   }
   *out_bo = &found->base;
   return true;
}

/* Takes one entry off the held list: the tracker references go, the counters drop and the entry moves to
 * ready, whose BOs the caller destroys with no lock held. leak: no proof ever arrived, so the range is
 * given up unfreed and counted (R2/R5); the BO is not counted as released. */
static void
radv_wddm2_deferred_unhold_locked(struct radv_wddm2_winsys *ws, struct radv_wddm2_deferred_bo *e, uint64_t now,
                                  struct list_head *ready, bool leak)
{
   const uint64_t va = radv_wddm2_va_bytes(e->bo);
   for (unsigned i = 0; i < e->wait_count; i++)
      radv_wddm2_tracker_unref_locked(e->waits[i].tracker);
   e->wait_count = 0;
   const uint64_t held = now - e->since_ns;
   ws->deferred.max_hold_ns = MAX2(ws->deferred.max_hold_ns, held);
   p_atomic_set(&ws->deferred.count, ws->deferred.count - 1);
   ws->deferred.bytes -= radv_wddm2_held_bytes(e->bo);
   ws->deferred.held_va_bytes -= va;
   if (e->bo->flags & RADEON_FLAG_32BIT)
      ws->deferred.held_va_32bit--;
   if (leak) {
      /* BD-200: a BO held only because buffer_destroy_queued destroyed it owns no range, so nothing of it
       * leaks: its DestroyAllocation2 keeps AssumeNotInUse 0 and the OS waits for the work itself. */
      if (radv_wddm2_bo_owns_va(e->bo)) {
         e->bo->va_leaked = true;
         e->bo->va_gone = true;
         ws->deferred.leaked_ranges++;
         ws->deferred.leaked_va_bytes += va;
      }
   } else {
      ws->deferred.released++;
      /* BD-200: the values captured at its destroy retired, so the OS need not wait for queued work. */
      if (e->bo->hold_queued)
         e->bo->assume_not_in_use = true;
   }
   list_del(&e->link);
   list_addtail(&e->link, ready);
   if (held >= ws->deferred.report_hold_ns) {
      radv_wddm2_deferred_line("a %" PRIu64 "-byte BO held its %" PRIu64 "-KiB range %" PRIu64 " ms%s (%u BOs, %" PRIu64
                               " MiB of ranges still held)",
                               e->bo->base.size, va >> 10, radv_wddm2_ms(held), leak ? ", the range leaked" : "",
                               ws->deferred.count, ws->deferred.held_va_bytes >> 20);
      while (ws->deferred.report_hold_ns <= held)
         ws->deferred.report_hold_ns *= 2;
   }
}

/* Moves the held BOs whose waits all retired to ready. The entries are in destroy order and a queue's
 * published value only grows: a later entry waits on the queue that holds an earlier one, for a value at
 * least as large, so the first entry still held ends the scan.
 *
 * R2/R4: a captured value is reached or it is not, and nothing here releases anything else. There is no
 * forced release and no release on a failed wait, a timeout or a missing tracker; an entry whose proof
 * never arrives is leaked at teardown (radv_wddm2_deferred_finish), never released on a guess. */
static void
radv_wddm2_deferred_take_locked(struct radv_wddm2_winsys *ws, struct list_head *ready, unsigned max_take)
{
   const uint64_t now = os_time_get_nano();
   unsigned taken = 0;
   list_for_each_entry_safe (struct radv_wddm2_deferred_bo, e, &ws->deferred.entries, link) {
      if (max_take && taken >= max_take)
         return;
      for (unsigned i = 0; i < e->wait_count; i++) {
         if (!radv_wddm2_tracker_retired_locked(e->waits[i].tracker, e->waits[i].value))
            return;
      }
      radv_wddm2_deferred_unhold_locked(ws, e, now, ready, false);
      taken++;
   }
}

static void
radv_wddm2_deferred_destroy_list(struct radv_wddm2_winsys *ws, struct list_head *ready)
{
   list_for_each_entry_safe (struct radv_wddm2_deferred_bo, e, ready, link) {
      list_del(&e->link);
      radv_wddm2_bo_destroy_now(ws, e->bo);
      FREE(e);
   }
}

/* BD-045: destroys the kept BOs again, which retries their unlock; one that still fails is kept again.
 * At most once per locked_interval_ns, unless final (teardown). */
static void
radv_wddm2_locked_retry(struct radv_wddm2_winsys *ws, bool final)
{
   struct list_head kept;
   list_inithead(&kept);
   simple_mtx_lock(&ws->deferred.lock);
   const uint64_t now = os_time_get_nano();
   if (final || now >= ws->deferred.locked_next_ns) {
      list_splicetail(&ws->deferred.locked, &kept);
      list_inithead(&ws->deferred.locked);
      ws->deferred.locked_bytes = 0;
      p_atomic_set(&ws->deferred.locked_count, 0);
      ws->deferred.locked_next_ns = now + ws->deferred.locked_interval_ns;
   }
   simple_mtx_unlock(&ws->deferred.lock);
   list_for_each_entry_safe (struct radv_wddm2_bo, bo, &kept, pool_link) {
      list_del(&bo->pool_link);
      radv_wddm2_bo_destroy_now(ws, bo);
   }
}

/* R7: destroys the allocations a DestroyAllocation2 refused, which retries the call; one that is refused
 * again is kept again. At most once per locked_interval_ns, unless final (teardown). The retry needs no
 * proof of anything: the first call already asked the OS to destroy the allocation when its queued work
 * finishes, and so does this one. */
static void
radv_wddm2_refused_retry(struct radv_wddm2_winsys *ws, bool final)
{
   struct list_head kept;
   list_inithead(&kept);
   simple_mtx_lock(&ws->deferred.lock);
   const uint64_t now = os_time_get_nano();
   if (final || now >= ws->deferred.refused_next_ns) {
      list_splicetail(&ws->deferred.refused, &kept);
      list_inithead(&ws->deferred.refused);
      ws->deferred.refused_bytes = 0;
      p_atomic_set(&ws->deferred.refused_count, 0);
      ws->deferred.refused_next_ns = now + ws->deferred.locked_interval_ns;
   }
   simple_mtx_unlock(&ws->deferred.lock);
   uint64_t tried = 0;
   list_for_each_entry_safe (struct radv_wddm2_bo, bo, &kept, pool_link) {
      list_del(&bo->pool_link);
      /* A refusal puts it straight back on the list (radv_wddm2_bo_keep_refused), which counts it; a
       * success frees the struct, so nothing of bo may be read after this call. */
      radv_wddm2_bo_destroy_now(ws, bo);
      tried++;
   }
   if (tried) {
      simple_mtx_lock(&ws->deferred.lock);
      ws->deferred.refused_retries += tried;
      simple_mtx_unlock(&ws->deferred.lock);
   }
}

/* Destroys the BOs a refused FreeGpuVirtualAddress kept, which retries the free of each range still
 * theirs (radv_wddm2_bo_keep_va_refused); one that is refused again is kept again, and one whose ranges
 * are freed goes on to its DestroyAllocation2. At most once per locked_interval_ns, unless final
 * (teardown). The retry needs no proof of retirement: the BO came here from a destroy that had it. */
static void
radv_wddm2_va_refused_retry(struct radv_wddm2_winsys *ws, bool final)
{
   struct list_head kept;
   list_inithead(&kept);
   simple_mtx_lock(&ws->deferred.lock);
   const uint64_t now = os_time_get_nano();
   if (final || now >= ws->deferred.va_refused_next_ns) {
      list_splicetail(&ws->deferred.va_refused, &kept);
      list_inithead(&ws->deferred.va_refused);
      ws->deferred.va_refused_bytes = 0;
      p_atomic_set(&ws->deferred.va_refused_count, 0);
      ws->deferred.va_refused_next_ns = now + ws->deferred.locked_interval_ns;
   }
   simple_mtx_unlock(&ws->deferred.lock);
   uint64_t tried = 0;
   list_for_each_entry_safe (struct radv_wddm2_bo, bo, &kept, pool_link) {
      list_del(&bo->pool_link);
      /* A refusal puts it straight back on the list, which counts it again; nothing of bo may be read
       * after this call. */
      radv_wddm2_bo_destroy_now(ws, bo);
      tried++;
   }
   if (tried) {
      simple_mtx_lock(&ws->deferred.lock);
      ws->deferred.va_refused_retries += tried;
      simple_mtx_unlock(&ws->deferred.lock);
   }
}

static void
radv_wddm2_bo_cache_maybe_trim(struct radv_wddm2_winsys *ws, unsigned max_purges)
{
   if (!p_atomic_read(&ws->bo_cache.count))
      return;
   const uint64_t next = p_atomic_read(&ws->bo_cache.trim_next_ns);
   if (radv_wddm2_coarse_gate_skip(next, &ws->bo_cache.trim_gate_for_next_ns, &ws->bo_cache.trim_gate_tick_ms))
      return;
   const uint64_t base_tick_ms = radv_wddm2_coarse_tick_ms();
   const uint64_t now = os_time_get_nano();
   const uint64_t interval =
      ws->bo_cache.trim_interval_ns ? ws->bo_cache.trim_interval_ns : RADV_WDDM2_BO_CACHE_TRIM_INTERVAL_NS;
   const uint64_t deadline = now + interval;
   if (now >= next && p_atomic_cmpxchg(&ws->bo_cache.trim_next_ns, next, deadline) == next) {
      bool hit_limit = false;
      radv_wddm2_bo_cache_purge_budgeted(ws, false, max_purges, &hit_limit);
      /* When budgeted trimming stopped early with expired entries remaining, rewind only our own
       * deadline token (avoiding 0 sentinel collision) and disarm the coarse gate only if our CAS
       * succeeded, so subsequent submits continue trimming without clobbering a concurrent writer. */
      if (hit_limit) {
         const uint64_t rewound = MAX2(now, 1ull);
         if (p_atomic_cmpxchg(&ws->bo_cache.trim_next_ns, deadline, rewound) == deadline) {
            simple_mtx_lock(&ws->bo_cache.lock);
            radv_wddm2_coarse_gate_arm_locked(&ws->bo_cache.trim_next_ns, rewound, 0, 0,
                                              &ws->bo_cache.trim_gate_for_next_ns, &ws->bo_cache.trim_gate_tick_ms);
            simple_mtx_unlock(&ws->bo_cache.lock);
         }
      } else {
         simple_mtx_lock(&ws->bo_cache.lock);
         radv_wddm2_coarse_gate_arm_locked(&ws->bo_cache.trim_next_ns, deadline, base_tick_ms, interval,
                                           &ws->bo_cache.trim_gate_for_next_ns, &ws->bo_cache.trim_gate_tick_ms);
         simple_mtx_unlock(&ws->bo_cache.lock);
      }
   }
}

void
radv_wddm2_deferred_drain_budgeted(struct radv_wddm2_winsys *ws, unsigned max_bo_destroys, unsigned max_cache_purges)
{
   /* In the order of a destroy: the unlock, the range frees, the allocation destroy. A retry that gets
    * further and is refused there puts the BO on the next list. */
   if (p_atomic_read(&ws->deferred.locked_count))
      radv_wddm2_locked_retry(ws, false);
   if (p_atomic_read(&ws->deferred.va_refused_count))
      radv_wddm2_va_refused_retry(ws, false);
   if (p_atomic_read(&ws->deferred.refused_count))
      radv_wddm2_refused_retry(ws, false);
   radv_wddm2_bo_cache_maybe_trim(ws, max_cache_purges);
   const bool reap = p_atomic_read(&ws->deferred.abandoned) != 0;
   if (!reap && !p_atomic_read(&ws->deferred.count))
      return;
   struct list_head ready;
   list_inithead(&ready);
   simple_mtx_lock(&ws->deferred.lock);
   /* BD-212: an abandoned tracker's reference goes here, once its work retired. */
   if (reap)
      radv_wddm2_tracker_reap_locked(ws);
   if (ws->deferred.count) {
      /* Under memory or VA pressure, lift the per-submit cap so allocation-heavy workloads reclaim promptly. */
      const unsigned effective_max =
         (ws->deferred.bytes >= RADV_WDDM2_SUBMIT_DRAIN_PRESSURE_BYTES ||
          ws->deferred.held_va_bytes >= RADV_WDDM2_SUBMIT_DRAIN_PRESSURE_VA_BYTES)
            ? 0u
            : max_bo_destroys;
      radv_wddm2_deferred_take_locked(ws, &ready, effective_max);
   }
   simple_mtx_unlock(&ws->deferred.lock);
   radv_wddm2_deferred_destroy_list(ws, &ready);
}

void
radv_wddm2_deferred_drain(struct radv_wddm2_winsys *ws)
{
   radv_wddm2_deferred_drain_budgeted(ws, 0u, 0u);
}

/* One CPU wait of a held BO on one queue's fence, with references that keep the tracker and its fence. */
struct radv_wddm2_cpu_wait {
   struct radv_wddm2_tracker *tracker;
   uint32_t fence;
   const uint64_t *value_map;
   uint64_t value;
};

#define RADV_WDDM2_CPU_WAITS 16u

/* The waits of e that have not retired, at most RADV_WDDM2_CPU_WAITS (a later round takes the rest). */
static unsigned
radv_wddm2_cpu_waits_locked(struct radv_wddm2_deferred_bo *e, struct radv_wddm2_cpu_wait *out)
{
   unsigned n = 0;
   for (unsigned i = 0; i < e->wait_count && n < RADV_WDDM2_CPU_WAITS; i++) {
      struct radv_wddm2_tracker *tracker = e->waits[i].tracker;
      if (radv_wddm2_tracker_retired_locked(tracker, e->waits[i].value) || !tracker->fence)
         continue;
      tracker->refs++;
      tracker->waiters++;
      out[n++] = (struct radv_wddm2_cpu_wait){tracker, tracker->fence, tracker->value_map, e->waits[i].value};
   }
   return n;
}

/* Without the lock. False if a wait failed or timed out. */
static bool
radv_wddm2_cpu_waits(struct radv_wddm2_winsys *ws, const struct radv_wddm2_cpu_wait *waits, unsigned n)
{
   bool ok = true;
   for (unsigned i = 0; i < n; i++)
      ok &= radv_wddm2_fence_wait_value(ws, waits[i].fence, waits[i].value_map, waits[i].value);
   simple_mtx_lock(&ws->deferred.lock);
   for (unsigned i = 0; i < n; i++) {
      waits[i].tracker->waiters--;
      radv_wddm2_tracker_unref_locked(waits[i].tracker);
   }
   simple_mtx_unlock(&ws->deferred.lock);
   return ok;
}

/* CPU-waits for the oldest held BO's work, then destroys every held BO that retired. False when
 * nothing was held, or a wait failed, or nothing was released. */
static bool
radv_wddm2_deferred_wait_oldest(struct radv_wddm2_winsys *ws, uint64_t *waited_ns)
{
   struct radv_wddm2_cpu_wait waits[RADV_WDDM2_CPU_WAITS];
   *waited_ns = 0;
   simple_mtx_lock(&ws->deferred.lock);
   if (list_is_empty(&ws->deferred.entries)) {
      simple_mtx_unlock(&ws->deferred.lock);
      return false;
   }
   struct radv_wddm2_deferred_bo *oldest = list_first_entry(&ws->deferred.entries, struct radv_wddm2_deferred_bo, link);
   const unsigned n = radv_wddm2_cpu_waits_locked(oldest, waits);
   const uint64_t released = ws->deferred.released;
   simple_mtx_unlock(&ws->deferred.lock);

   const uint64_t start = os_time_get_nano();
   const bool ok = radv_wddm2_cpu_waits(ws, waits, n);
   *waited_ns = os_time_get_nano() - start;
   radv_wddm2_deferred_drain(ws);
   simple_mtx_lock(&ws->deferred.lock);
   const bool progress = ws->deferred.released != released;
   simple_mtx_unlock(&ws->deferred.lock);
   return ok && progress;
}

/* The witness's counters, copied under the lock for a line written after it. */
struct radv_wddm2_witness_totals {
   uint64_t destroys[RADV_WDDM2_BO_CLASSES], held[RADV_WDDM2_BO_CLASSES], in_flight[RADV_WDDM2_BO_CLASSES];
   uint64_t destroys_total, in_flight_total, in_flight_32bit, in_flight_bytes, stale_names;
};

static void
radv_wddm2_witness_totals_locked(const struct radv_wddm2_winsys *ws, struct radv_wddm2_witness_totals *t)
{
   memcpy(t->destroys, ws->deferred.destroys, sizeof(t->destroys));
   memcpy(t->held, ws->deferred.held_by_class, sizeof(t->held));
   memcpy(t->in_flight, ws->deferred.in_flight, sizeof(t->in_flight));
   t->destroys_total = ws->deferred.destroys_total;
   t->in_flight_total = ws->deferred.in_flight_total;
   t->in_flight_32bit = ws->deferred.in_flight_32bit;
   t->in_flight_bytes = ws->deferred.in_flight_bytes;
   t->stale_names = p_atomic_read(&ws->deferred.stale_names);
}

/* class:destroyed/held/in_flight for each class. */
static void
radv_wddm2_witness_classes(const struct radv_wddm2_witness_totals *t, char *classes, size_t size)
{
   size_t used = 0;
   classes[0] = 0;
   for (unsigned c = 0; c < RADV_WDDM2_BO_CLASSES; c++) {
      const int n = snprintf(classes + used, size - used, "%s%s:%" PRIu64 "/%" PRIu64 "/%" PRIu64,
                             c ? " " : "", radv_wddm2_bo_class_names[c], t->destroys[c], t->held[c],
                             t->in_flight[c]);
      if (n < 0 || (size_t)n >= size - used)
         break;
      used += n;
   }
}

static void
radv_wddm2_witness_totals_line(const char *what, const struct radv_wddm2_witness_totals *t)
{
   char classes[1024];
   radv_wddm2_witness_classes(t, classes, sizeof(classes));
   radv_wddm2_deferred_line("witness %s destroys=%" PRIu64 " in_flight=%" PRIu64 " in_flight_32bit=%" PRIu64
                            " in_flight_kib=%" PRIu64 " stale_names=%" PRIu64
                            " classes(destroyed/held/in_flight)=%s",
                            what, t->destroys_total, t->in_flight_total, t->in_flight_32bit, t->in_flight_bytes >> 10,
                            t->stale_names, classes);
}

/* What the witness logs of one destroy, copied under the lock: a held BO may go on another thread. */
struct radv_wddm2_witness_note {
   bool log;
   uint32_t n;
   enum radv_wddm2_bo_class cls;
   uint64_t size, va;
   uint32_t flags, domain, priority, context;
   uint64_t last_use, completed, published;
   bool held;
};

/* Counts one non-borrowed destroy. True if a totals line is due (copied to totals). */
static bool
radv_wddm2_witness_count_locked(struct radv_wddm2_winsys *ws, const struct radv_wddm2_bo *bo, bool held,
                                bool in_flight, struct radv_wddm2_witness_note *note,
                                struct radv_wddm2_witness_totals *totals)
{
   const enum radv_wddm2_bo_class c = radv_wddm2_bo_class_of(bo);
   bool line = false;
   ws->deferred.destroys[c]++;
   ws->deferred.destroys_total++;
   if (held)
      ws->deferred.held_by_class[c]++;
   if (in_flight) {
      ws->deferred.in_flight[c]++;
      ws->deferred.in_flight_total++;
      ws->deferred.in_flight_bytes += bo->base.size;
      if (bo->flags & RADEON_FLAG_32BIT)
         ws->deferred.in_flight_32bit++;
      if (ws->deferred.in_flight_logged < RADV_WDDM2_WITNESS_LINES) {
         note->log = true;
         note->n = ++ws->deferred.in_flight_logged;
         note->cls = c;
         note->size = bo->base.size;
         note->va = bo->base.va;
         note->flags = bo->flags;
         note->domain = bo->base.initial_domain;
         note->priority = bo->priority;
         note->last_use = bo->last_use_value;
         note->held = held;
      }
      if (ws->deferred.in_flight_total >= ws->deferred.report_in_flight) {
         line = true;
         while (ws->deferred.report_in_flight <= ws->deferred.in_flight_total)
            ws->deferred.report_in_flight *= 2;
      }
   }
   if (ws->deferred.destroys_total >= ws->deferred.report_destroys) {
      line = true;
      while (ws->deferred.report_destroys <= ws->deferred.destroys_total)
         ws->deferred.report_destroys *= 2;
   }
   if (line)
      radv_wddm2_witness_totals_locked(ws, totals);
   return line;
}

/* Without the lock, on the destroying thread: the in-flight line with this thread's stack. */
static void
radv_wddm2_witness_lines(const struct radv_wddm2_witness_note *note, const struct radv_wddm2_witness_totals *totals)
{
   if (note->log) {
      char bt[24 * 64] = "";
#ifdef _WIN32
      void *frames[24];
      const unsigned n = RtlCaptureStackBackTrace(0, ARRAY_SIZE(frames), frames, NULL);
      radv_wddm2_symbolize(frames, n, bt, sizeof(bt));
#endif
      char flags[256];
      radv_wddm2_flag_names(note->flags, flags, sizeof(flags));
      radv_wddm2_deferred_line("witness in flight #%u class=%s size=%" PRIu64 " flags=0x%x(%s) domain=0x%x(%s%s) prio=%u"
                               " va=0x%" PRIx64 " 32bit=%s context=0x%x last_use=%" PRIu64 " completed=%" PRIu64
                               " published=%" PRIu64 " held=%s bt=%s",
                               note->n, radv_wddm2_bo_class_names[note->cls], note->size, note->flags, flags,
                               note->domain, (note->domain & RADEON_DOMAIN_VRAM) ? "VRAM" : "",
                               (note->domain & RADEON_DOMAIN_GTT) ? "GTT" : "", note->priority, note->va,
                               (note->flags & RADEON_FLAG_32BIT) ? "yes" : "no", note->context, note->last_use,
                               note->completed, note->published, note->held ? "yes" : "no", bt);
   }
   if (totals)
      radv_wddm2_witness_totals_line("totals", totals);
}

void
radv_wddm2_witness_stale(struct radv_wddm2_winsys *ws, struct radv_wddm2_bo *first, uint32_t stale, uint32_t context)
{
   const uint64_t total = p_atomic_add_return(&ws->deferred.stale_names, (uint64_t)stale);
   if (p_atomic_inc_return(&ws->deferred.stale_logged) > 16)
      return;
   /* first may be reused meanwhile; the pool keeps it a BO struct. */
   char flags[256];
   radv_wddm2_flag_names(first->flags, flags, sizeof(flags));
   radv_wddm2_deferred_line("witness stale name: a submission on context 0x%x names %u destroyed BOs (%" PRIu64
                            " so far); the first: class=%s size=%" PRIu64 " flags=0x%x(%s) prio=%u va=0x%" PRIx64,
                            context, stale, total, radv_wddm2_bo_class_names[radv_wddm2_bo_class_of(first)],
                            first->base.size, (unsigned)first->flags, flags, first->priority, first->base.va);
}

/* The periodic summary. The lines above are written as counters cross thresholds that double (256 BOs
 * or 256 MiB held, a 1 s hold, 1024 BOs held or destroyed, 64 in-flight destroys), and the summary at
 * teardown; a session that crosses none and is killed at its end writes the first held BO only
 * (session 219: the game device's header, then one line in its five minutes). So every
 * BC250_DEFERRED_SUMMARY_S seconds (30 by default, 0 off) a submission writes two lines, each only
 * when its counters changed since its last one, both again at teardown: the deferred-destroy counters
 * (held now and at the peak, the address space held and leaked, the allocations kept by an Unlock2 or a
 * DestroyAllocation2 refusal, held and released since creation, destroys, host imports, the witness's
 * in-flight destroys by class, stale names, cap reports,
 * allocation retries and sweeps, the BOs kept by a FreeGpuVirtualAddress refusal) and the submit path's
 * (submissions, progress signals in their own call or merged or written by the GPU, application signals, waits queued and left out, gather-slot waits, queues
 * that fell back to the kernel signal). Every count is since the
 * winsys was created; t= is the time since then. */
struct radv_wddm2_summary_deferred {
   uint64_t held, held_bytes, peak, peak_bytes, total, total_bytes, released, immediate, max_hold_ns;
   uint64_t held_va_bytes, held_va_32bit, leaked_ranges, leaked_va_bytes;
   uint64_t borrowed, cap_reports, retries, oom_waits, sweeps;
   uint64_t locked, locked_bytes, refused, refused_bytes, refused_total, refused_retries;
   uint64_t va_refused, va_refused_bytes, va_refused_total, va_refused_retries;
   struct radv_wddm2_witness_totals witness;
};

struct radv_wddm2_summary_submit {
   uint64_t submits, progress_separate, progress_merged, signal_calls, signal_objects;
   uint64_t wait_objects, wait_dropped, wait_calls, wait_skipped, gather_busy, gather_spares, gather_dropped;
   uint64_t progress_gpu, kernel_queues, progress_repairs, progress_repairs_failed;
   uint64_t splits, split_parts, split_refused;
};

_Static_assert(sizeof(struct radv_wddm2_summary_deferred) <= sizeof(((struct radv_wddm2_winsys *)0)->summary.deferred_snapshot),
              "the deferred snapshot fits");
_Static_assert(sizeof(struct radv_wddm2_summary_submit) <= sizeof(((struct radv_wddm2_winsys *)0)->summary.submit_snapshot),
              "the submit snapshot fits");

#if defined(AMDGPU_WDDM_LAB_FLAVOUR)

/* BC250_DRAW_STATS: radeon_winsys::draw_stats_add, called at the end of every command buffer the
 * application records. */
static void
radv_wddm2_draw_stats_add(struct radeon_winsys *_ws, const uint32_t counts[RADV_DRAW_STAT_COUNT])
{
   struct radv_wddm2_winsys *ws = radv_wddm2_winsys(_ws);
   for (unsigned i = 0; i < RADV_DRAW_STAT_COUNT; i++) {
      if (counts[i])
         p_atomic_add(&ws->draw_stats.totals[i], (uint64_t)counts[i]);
   }
}

/* The counter names of the draw:, sync: and track: lines. The release flavour of the driver has no counters, so
 * this table, the knob that turns them on and the lines themselves are not compiled there and none of these names
 * is in its binary. */
static const char *const radv_wddm2_draw_stat_names[RADV_DRAW_STAT_COUNT] = {
#define RADV_DRAW_STAT_NAME(name) #name,
   RADV_DRAW_STATS(RADV_DRAW_STAT_NAME)
#undef RADV_DRAW_STAT_NAME
};

#endif /* AMDGPU_WDDM_LAB_FLAVOUR */

static const char *
radv_wddm2_coalesce_name(const struct radv_wddm2_winsys *ws)
{
   return ws->bc250_merge_signals ? (ws->bc250_drop_waits ? "on" : "signals") : (ws->bc250_drop_waits ? "waits" : "off");
}

static void radv_wddm2_summary_write_at(struct radv_wddm2_winsys *ws, uint64_t now, uint64_t base_tick_ms,
                                        uint64_t due, bool final);

void
radv_wddm2_summary_tick_due(struct radv_wddm2_winsys *ws, uint64_t due)
{
   if (radv_wddm2_coarse_gate_skip(due, &ws->summary.gate_for_next_ns, &ws->summary.gate_tick_ms))
      return;
   const uint64_t base_tick_ms = radv_wddm2_coarse_tick_ms();
   const uint64_t now = os_time_get_nano();
   if (unlikely(now >= due))
      radv_wddm2_summary_write_at(ws, now, base_tick_ms, due, false);
}

void
radv_wddm2_summary_write(struct radv_wddm2_winsys *ws, uint64_t now, uint64_t due, bool final)
{
   radv_wddm2_summary_write_at(ws, now, final ? 0 : radv_wddm2_coarse_tick_ms(), due, final);
}

static void
radv_wddm2_summary_write_at(struct radv_wddm2_winsys *ws, uint64_t now, uint64_t base_tick_ms, uint64_t due, bool final)
{
   uint64_t next_due = 0;
   /* One writer per period: every other submission that finds the deadline passed goes on. */
   if (!final) {
      next_due = now + ws->summary.interval_ns;
      if (p_atomic_cmpxchg(&ws->summary.next_ns, due, next_due) != due)
         return;
   }

   struct radv_wddm2_summary_deferred d;
   memset(&d, 0, sizeof(d));
   simple_mtx_lock(&ws->deferred.lock);
   d.held = ws->deferred.count;
   d.held_bytes = ws->deferred.bytes;
   d.peak = ws->deferred.peak_count;
   d.peak_bytes = ws->deferred.peak_bytes;
   d.total = ws->deferred.total;
   d.total_bytes = ws->deferred.total_bytes;
   d.released = ws->deferred.released;
   d.immediate = p_atomic_read(&ws->deferred.immediate);
   d.max_hold_ns = ws->deferred.max_hold_ns;
   d.held_va_bytes = ws->deferred.held_va_bytes;
   d.held_va_32bit = ws->deferred.held_va_32bit;
   d.leaked_ranges = ws->deferred.leaked_ranges;
   d.leaked_va_bytes = ws->deferred.leaked_va_bytes;
   d.borrowed = p_atomic_read(&ws->deferred.borrowed);
   d.cap_reports = ws->deferred.cap_reports;
   d.retries = ws->deferred.retries;
   d.oom_waits = ws->deferred.oom_waits;
   d.sweeps = ws->deferred.sweeps;
   /* R7/G4: what the ICD still holds now, each with its owner, in every periodic line and not only at
    * teardown. No figure here can read "nothing held" while one of these lists is not empty. */
   d.locked = ws->deferred.locked_count;
   d.locked_bytes = ws->deferred.locked_bytes;
   d.refused = ws->deferred.refused_count;
   d.refused_bytes = ws->deferred.refused_bytes;
   d.refused_total = ws->deferred.refused_total;
   d.refused_retries = ws->deferred.refused_retries;
   d.va_refused = ws->deferred.va_refused_count;
   d.va_refused_bytes = ws->deferred.va_refused_bytes;
   d.va_refused_total = ws->deferred.va_refused_total;
   d.va_refused_retries = ws->deferred.va_refused_retries;
   radv_wddm2_witness_totals_locked(ws, &d.witness);
   simple_mtx_unlock(&ws->deferred.lock);

   struct radv_wddm2_summary_submit s = {
      .submits = p_atomic_read(&ws->submit_stats.submits),
      .progress_separate = p_atomic_read(&ws->submit_stats.progress_separate),
      .progress_merged = p_atomic_read(&ws->submit_stats.progress_merged),
      .signal_calls = p_atomic_read(&ws->submit_stats.signal_calls),
      .signal_objects = p_atomic_read(&ws->submit_stats.signal_objects),
      .wait_objects = p_atomic_read(&ws->submit_stats.wait_objects),
      .wait_dropped = p_atomic_read(&ws->submit_stats.wait_dropped),
      .wait_calls = p_atomic_read(&ws->submit_stats.wait_calls),
      .wait_skipped = p_atomic_read(&ws->submit_stats.wait_skipped),
      .gather_busy = p_atomic_read(&ws->submit_stats.gather_busy),
      .gather_spares = p_atomic_read(&ws->submit_stats.gather_spares),
      .gather_dropped = p_atomic_read(&ws->submit_stats.gather_dropped),
      .progress_gpu = p_atomic_read(&ws->submit_stats.progress_gpu),
      .kernel_queues = p_atomic_read(&ws->submit_stats.kernel_queues),
      .progress_repairs = p_atomic_read(&ws->submit_stats.progress_repairs),
      .progress_repairs_failed = p_atomic_read(&ws->submit_stats.progress_repairs_failed),
      .splits = p_atomic_read(&ws->submit_stats.splits),
      .split_parts = p_atomic_read(&ws->submit_stats.split_parts),
      .split_refused = p_atomic_read(&ws->submit_stats.split_refused),
   };

#if defined(AMDGPU_WDDM_LAB_FLAVOUR)
   uint64_t draw[RADV_DRAW_STAT_COUNT];
   for (unsigned i = 0; i < RADV_DRAW_STAT_COUNT; i++)
      draw[i] = p_atomic_read(&ws->draw_stats.totals[i]);

   static const uint64_t no_draw[RADV_DRAW_STAT_COUNT];
#endif

   static const struct radv_wddm2_summary_deferred no_deferred;
   static const struct radv_wddm2_summary_submit no_submit;
   simple_mtx_lock(&ws->summary.lock);
   if (!final) {
      radv_wddm2_coarse_gate_arm_locked(&ws->summary.next_ns, next_due, base_tick_ms, ws->summary.interval_ns,
                                        &ws->summary.gate_for_next_ns, &ws->summary.gate_tick_ms);
   }
   /* Teardown writes what was ever counted; a period, what changed since its last line. */
   const bool write_d = memcmp(&d, final ? (const void *)&no_deferred : ws->summary.deferred_snapshot, sizeof(d)) != 0;
   const bool write_s = memcmp(&s, final ? (const void *)&no_submit : ws->summary.submit_snapshot, sizeof(s)) != 0;
#if defined(AMDGPU_WDDM_LAB_FLAVOUR)
   const bool write_draw = ws->base.draw_stats_add &&
                           memcmp(draw, final ? no_draw : ws->draw_stats.snapshot, sizeof(draw)) != 0;
#else
   const bool write_draw = false;
#endif
   if (write_d || write_s || write_draw) {
      char tag[32];
      if (final)
         snprintf(tag, sizeof(tag), "final");
      else
         snprintf(tag, sizeof(tag), "#%u", ++ws->summary.lines);
      const uint64_t t = (now - ws->summary.start_ns) / 1000000000u;
      if (write_d) {
         char classes[1024];
         radv_wddm2_witness_classes(&d.witness, classes, sizeof(classes));
         radv_wddm2_deferred_line("periodic %s t=%" PRIu64 "s deferred: held=%" PRIu64 " held_kib=%" PRIu64
                                  " held_va_kib=%" PRIu64 " held_va_32bit=%" PRIu64 " peak=%" PRIu64
                                  " peak_kib=%" PRIu64 " held_total=%" PRIu64 " held_total_mib=%" PRIu64
                                  " released=%" PRIu64 " immediate=%" PRIu64 " longest_hold_ms=%" PRIu64
                                  " leaked_ranges=%" PRIu64 " leaked_va_kib=%" PRIu64 " locked=%" PRIu64
                                  " locked_kib=%" PRIu64 " refused=%" PRIu64 " refused_kib=%" PRIu64
                                  " refusals=%" PRIu64 " refused_retries=%" PRIu64 " destroys=%" PRIu64
                                  " borrowed=%" PRIu64 " in_flight=%" PRIu64 " in_flight_32bit=%" PRIu64
                                  " in_flight_kib=%" PRIu64 " stale_names=%" PRIu64 " cap_reports=%" PRIu64
                                  " retries=%" PRIu64 " oom_waits=%" PRIu64 " sweeps=%" PRIu64
                                  " va_refused=%" PRIu64 " va_refused_kib=%" PRIu64 " va_refusals=%" PRIu64
                                  " va_refused_retries=%" PRIu64 " classes(destroyed/held/in_flight)=%s",
                                  tag, t, d.held, d.held_bytes >> 10, d.held_va_bytes >> 10, d.held_va_32bit, d.peak,
                                  d.peak_bytes >> 10, d.total, d.total_bytes >> 20, d.released, d.immediate,
                                  radv_wddm2_ms(d.max_hold_ns), d.leaked_ranges, d.leaked_va_bytes >> 10, d.locked,
                                  d.locked_bytes >> 10, d.refused, d.refused_bytes >> 10, d.refused_total,
                                  d.refused_retries, d.witness.destroys_total, d.borrowed, d.witness.in_flight_total,
                                  d.witness.in_flight_32bit, d.witness.in_flight_bytes >> 10, d.witness.stale_names,
                                  d.cap_reports, d.retries, d.oom_waits, d.sweeps, d.va_refused,
                                  d.va_refused_bytes >> 10, d.va_refused_total, d.va_refused_retries, classes);
         memcpy(ws->summary.deferred_snapshot, &d, sizeof(d));
      }
      if (write_s) {
         radv_wddm2_deferred_line("periodic %s t=%" PRIu64 "s submit: submits=%" PRIu64 " progress_separate=%" PRIu64
                                  " progress_merged=%" PRIu64 " signal_calls=%" PRIu64 " signal_objects=%" PRIu64
                                  " wait_objects=%" PRIu64 " wait_dropped=%" PRIu64 " wait_calls=%" PRIu64
                                  " wait_skipped=%" PRIu64 " gather_slots=%u gather_busy=%" PRIu64
                                  " gather_spares=%" PRIu64 " gather_dropped=%" PRIu64 " coalesce=%s"
                                  " progress_fence=%s progress_gpu=%" PRIu64 " kernel_queues=%" PRIu64
                                  " progress_repairs=%" PRIu64 " progress_repairs_failed=%" PRIu64
                                  " splits=%" PRIu64 " split_parts=%" PRIu64 " split_refused=%" PRIu64,
                                  tag, t, s.submits, s.progress_separate, s.progress_merged, s.signal_calls,
                                  s.signal_objects, s.wait_objects, s.wait_dropped, s.wait_calls, s.wait_skipped,
                                  ws->bc250_gather_slots, s.gather_busy, s.gather_spares, s.gather_dropped,
                                  radv_wddm2_coalesce_name(ws),
                                  ws->bc250_progress_gpu ? "gpu" : "kernel", s.progress_gpu, s.kernel_queues,
                                  s.progress_repairs, s.progress_repairs_failed, s.splits, s.split_parts,
                                  s.split_refused);
         memcpy(ws->summary.submit_snapshot, &s, sizeof(s));
      }
#if defined(AMDGPU_WDDM_LAB_FLAVOUR)
      if (write_draw) {
         /* Three lines, draw:, sync: (RADV_DRAW_STATS_SYNC) and track: (RADV_DRAW_STATS_TRACK), each within what
          * radv_wddm2_deferred_line keeps. */
         static const struct {
            const char *name;
            unsigned first, end;
         } parts[] = {{"draw", 0, RADV_DRAW_STAT_SYNC_FIRST},
                      {"sync", RADV_DRAW_STAT_SYNC_FIRST, RADV_DRAW_STAT_TRACK_FIRST},
                      {"track", RADV_DRAW_STAT_TRACK_FIRST, RADV_DRAW_STAT_COUNT}};
         for (unsigned p = 0; p < ARRAY_SIZE(parts); p++) {
            char counts[2048];
            size_t len = 0;
            counts[0] = '\0';
            for (unsigned i = parts[p].first; i < parts[p].end && len < sizeof(counts); i++) {
               const int n = snprintf(counts + len, sizeof(counts) - len, " %s=%" PRIu64,
                                      radv_wddm2_draw_stat_names[i], draw[i]);
               if (n < 0)
                  break;
               len += (size_t)n;
            }
            radv_wddm2_deferred_line("periodic %s t=%" PRIu64 "s %s:%s", tag, t, parts[p].name, counts);
         }
         memcpy(ws->draw_stats.snapshot, draw, sizeof(draw));
      }
#endif /* AMDGPU_WDDM_LAB_FLAVOUR */
   }
   simple_mtx_unlock(&ws->summary.lock);
}

/* R5 (DESIGN.md 6.4): the whole teardown wait, not one bound per BO. The R1 path waits for nothing here:
 * VidMm completes those deferred destroys for the device, which outlives this winsys on a hosted line.
 * What is waited for is the proof the R2 ranges need, and when the budget is spent the ranges left are
 * leaked and counted (leaked_ranges) instead of being freed without proof. 2 s is a process teardown
 * budget, not a per-wait timeout: radv_wddm2_fence_wait_value has its own. */
#define RADV_WDDM2_TEARDOWN_BUDGET_NS (2ull * 1000000000ull)

void
radv_wddm2_deferred_finish(struct radv_wddm2_winsys *ws)
{
   radv_wddm2_bo_cache_purge(ws, true);
   const uint64_t start = os_time_get_nano();
   uint64_t waits = 0;
   bool failed = false, spent = false;
   /* Oldest first: one CPU wait for each held range still unproven, which releases it and everything
    * older on the same queues. A failed wait or the spent budget ends the waiting. */
   while (p_atomic_read(&ws->deferred.count)) {
      if (os_time_get_nano() - start >= RADV_WDDM2_TEARDOWN_BUDGET_NS) {
         spent = failed = true;
         break;
      }
      uint64_t waited;
      if (!radv_wddm2_deferred_wait_oldest(ws, &waited)) {
         failed = p_atomic_read(&ws->deferred.count) != 0;
         break;
      }
      waits++;
   }
   const uint64_t waited = os_time_get_nano() - start;

   struct list_head rest;
   list_inithead(&rest);
   struct radv_wddm2_witness_totals totals;
   simple_mtx_lock(&ws->deferred.lock);
   const uint32_t left = ws->deferred.count;
   const uint64_t left_va = ws->deferred.held_va_bytes;
   /* R5: every entry still held is given up with its range unfreed. Teardown is not proof, so the
    * alternative would be a FreeGpuVirtualAddress under work that may still run. */
   const uint64_t now = os_time_get_nano();
   list_for_each_entry_safe (struct radv_wddm2_deferred_bo, e, &ws->deferred.entries, link)
      radv_wddm2_deferred_unhold_locked(ws, e, now, &rest, true);
   if (left)
      radv_wddm2_deferred_line("%u BOs still held after %" PRIu64 " CPU waits (%" PRIu64
                               " ms) at teardown%s: their %" PRIu64 " KiB of ranges are leaked, not freed",
                               left, waits, radv_wddm2_ms(waited),
                               spent ? ", the budget spent" : (failed ? ", a wait failed" : ""), left_va >> 10);
   if (ws->deferred.enabled)
      radv_wddm2_deferred_line("summary: %" PRIu64 " BOs held (%" PRIu64 " MiB), %" PRIu64 " destroyed at once; "
                               "peak %u BOs, %" PRIu64 " MiB; longest hold %" PRIu64 " ms; %" PRIu64
                               " ranges leaked (%" PRIu64 " KiB); %" PRIu64 " allocations retried after %" PRIu64
                               " CPU waits and %" PRIu64 " sweeps; %" PRIu64 " cap reports; teardown: %" PRIu64
                               " CPU waits, %" PRIu64 " ms; %" PRIu64 " host imports destroyed, never held; %" PRIu64
                               " queued BOs held, %" PRIu64 " not held, %u destroyed with AssumeNotInUse, %u AssumeNotInUse refused (destroyed with flags 0)",
                               ws->deferred.total, ws->deferred.total_bytes >> 20,
                               p_atomic_read(&ws->deferred.immediate),
                               ws->deferred.peak_count, ws->deferred.peak_bytes >> 20,
                               radv_wddm2_ms(ws->deferred.max_hold_ns), ws->deferred.leaked_ranges,
                               ws->deferred.leaked_va_bytes >> 10, ws->deferred.retries, ws->deferred.oom_waits,
                               ws->deferred.sweeps, ws->deferred.cap_reports, waits, radv_wddm2_ms(waited),
                               p_atomic_read(&ws->deferred.borrowed), ws->deferred.queued_held,
                               ws->deferred.queued_unheld, p_atomic_read(&ws->deferred.assume_used),
                               p_atomic_read(&ws->deferred.assume_refused));
   if (ws->deferred.witness)
      radv_wddm2_witness_totals_locked(ws, &totals);
   simple_mtx_unlock(&ws->deferred.lock);
   radv_wddm2_deferred_destroy_list(ws, &rest);

   /* The last retries go in the order of a destroy, unlock, range frees, allocation destroy, because a
    * retry that gets further and is refused there puts the BO on the next list: each list is emptied
    * only after every list before it. */

   /* BD-045: one last unlock of the kept BOs. What the host still keeps locked is its to release with the
    * device; the ICD gives up only its structs. */
   radv_wddm2_locked_retry(ws, true);
   simple_mtx_lock(&ws->deferred.lock);
   const uint32_t locked = ws->deferred.locked_count;
   if (locked)
      radv_wddm2_deferred_line("%u BOs (%" PRIu64 " MiB) still CPU-locked at teardown after %" PRIu64
                               " failed unlocks: left to the host",
                               locked, ws->deferred.locked_bytes >> 20, p_atomic_read(&ws->deferred.unlock_failed));
   struct list_head kept;
   list_inithead(&kept);
   list_splicetail(&ws->deferred.locked, &kept);
   list_inithead(&ws->deferred.locked);
   ws->deferred.locked_bytes = 0;
   p_atomic_set(&ws->deferred.locked_count, 0);
   simple_mtx_unlock(&ws->deferred.lock);
   list_for_each_entry_safe (struct radv_wddm2_bo, bo, &kept, pool_link) {
      list_del(&bo->pool_link);
      radv_wddm2_bo_struct_free(ws, bo);
   }

   /* One last FreeGpuVirtualAddress for every range a refusal kept. No DDI text frees such a range with
    * the device (radv_wddm2_bo_keep_va_refused), and no retry can follow this one, so a range refused
    * again is given up unfreed and counted with the leaked ones: leaked_ranges counts the own ranges this
    * driver gave up without a free of its own. The rest of the BO then goes as any destroy does; a
    * REPLAYABLE BO's DestroyAllocation2 is the R7 retry's just below if it is refused. */
   radv_wddm2_va_refused_retry(ws, true);
   simple_mtx_lock(&ws->deferred.lock);
   const uint32_t va_refused = ws->deferred.va_refused_count;
   if (va_refused)
      radv_wddm2_deferred_line("%u BOs (%" PRIu64 " KiB of own address space) still refused a FreeGpuVirtualAddress"
                               " at teardown, of %" PRIu64 " refusals and %" PRIu64
                               " retries: the ranges are leaked, not freed",
                               va_refused, ws->deferred.va_refused_bytes >> 10, ws->deferred.va_refused_total,
                               ws->deferred.va_refused_retries);
   struct list_head unfreed;
   list_inithead(&unfreed);
   list_splicetail(&ws->deferred.va_refused, &unfreed);
   list_inithead(&ws->deferred.va_refused);
   ws->deferred.va_refused_bytes = 0;
   p_atomic_set(&ws->deferred.va_refused_count, 0);
   list_for_each_entry (struct radv_wddm2_bo, bo, &unfreed, pool_link) {
      ws->deferred.leaked_ranges++;
      ws->deferred.leaked_va_bytes += radv_wddm2_va_bytes(bo);
      bo->va_leaked = true;
      bo->va_gone = true;
   }
   simple_mtx_unlock(&ws->deferred.lock);
   list_for_each_entry_safe (struct radv_wddm2_bo, bo, &unfreed, pool_link) {
      list_del(&bo->pool_link);
      radv_wddm2_bo_destroy_now(ws, bo);
   }

   /* R7: one last DestroyAllocation2 for every allocation a refusal kept. What is refused again goes
    * with the device, whose allocations the OS destroys with it; the ICD gives up only its structs, and
    * the count below says how many. */
   radv_wddm2_refused_retry(ws, true);
   simple_mtx_lock(&ws->deferred.lock);
   const uint32_t refused = ws->deferred.refused_count;
   if (refused)
      radv_wddm2_deferred_line("%u allocations (%" PRIu64 " MiB) still refused at teardown, of %" PRIu64
                               " refusals and %" PRIu64 " retries: left to the device's own teardown",
                               refused, ws->deferred.refused_bytes >> 20, ws->deferred.refused_total,
                               ws->deferred.refused_retries);
   struct list_head unretired;
   list_inithead(&unretired);
   list_splicetail(&ws->deferred.refused, &unretired);
   list_inithead(&ws->deferred.refused);
   ws->deferred.refused_bytes = 0;
   p_atomic_set(&ws->deferred.refused_count, 0);
   simple_mtx_unlock(&ws->deferred.lock);
   list_for_each_entry_safe (struct radv_wddm2_bo, bo, &unretired, pool_link) {
      list_del(&bo->pool_link);
      radv_wddm2_bo_struct_free(ws, bo);
   }

   if (ws->deferred.witness)
      radv_wddm2_witness_totals_line("finish", &totals);
   /* The periodic lines once more, with the teardown's counts: what a session that ends cleanly did. */
   if (ws->summary.interval_ns)
      radv_wddm2_summary_write(ws, os_time_get_nano(), 0, true);
}

/* queued (BD-200, buffer_destroy_queued): work queued before this call can still use the BO, and one
 * submission of it can wait for a signal that comes only after the caller returns. A DestroyAllocation2
 * with flags 0 waits for that work (BD-254), so the BO is held like an R2 BO even when it owns no range,
 * and its DestroyAllocation2 goes with AssumeNotInUse once the captured values retire. */
static void
radv_wddm2_bo_destroy_common(struct radv_wddm2_winsys *ws, struct radv_wddm2_bo *bo, bool queued)
{
   const bool enabled = ws->deferred.enabled;
   /* R1/R2: only a BO with a range of its own can need a hold. Every other BO is released here and now,
    * and the OS defers what has to be deferred (radv_wddm2_bo_destroy_now). BD-200: a queued BO is held
    * too. */
   const bool owns_va = radv_wddm2_bo_owns_va(bo);
   const bool hold = owns_va || queued;

   if (bo->borrowed || (!enabled && !ws->deferred.witness)) {
      /* A host import is the host's to retire: never held, never witnessed, only counted. */
      if (bo->borrowed)
         p_atomic_inc(&ws->deferred.borrowed);
      radv_wddm2_bo_destroy_now(ws, bo);
      return;
   }

   if (!hold && !ws->deferred.witness) {
      /* Release-flavour ordinary BO fast path: skip deferred.lock and tracker scans when witness is off. */
      bo->destroyed = true;
      if (p_atomic_read(&ws->deferred.count) || p_atomic_read(&ws->deferred.abandoned) ||
          p_atomic_read(&ws->deferred.locked_count) || p_atomic_read(&ws->deferred.va_refused_count) ||
          p_atomic_read(&ws->deferred.refused_count))
         radv_wddm2_deferred_drain_budgeted(ws, RADV_WDDM2_SUBMIT_DRAIN_MAX_BOS,
                                           RADV_WDDM2_SUBMIT_DRAIN_MAX_CACHE_PURGES);
      else
         radv_wddm2_bo_cache_maybe_trim(ws, RADV_WDDM2_SUBMIT_DRAIN_MAX_CACHE_PURGES);
      if (enabled)
         p_atomic_inc(&ws->deferred.immediate);
      if (radv_wddm2_bo_cache_try_insert(ws, bo))
         return;
      radv_wddm2_bo_destroy_now(ws, bo);
      return;
   }

   radv_wddm2_deferred_drain_budgeted(ws, RADV_WDDM2_SUBMIT_DRAIN_MAX_BOS, RADV_WDDM2_SUBMIT_DRAIN_MAX_CACHE_PURGES);

   struct radv_wddm2_witness_note note = {0};
   struct radv_wddm2_witness_totals totals;
   simple_mtx_lock(&ws->deferred.lock);
   bo->destroyed = true;
   unsigned trackers = 0;
   list_for_each_entry (struct radv_wddm2_tracker, tracker, &ws->deferred.trackers, link)
      trackers++;
   /* R2: the entry is allocated only for a BO whose range this driver frees itself. Every other destroy
    * allocates nothing at all, which is where the BD-201 hole was: a destroy that could not get its
    * entry used to fall back on an Evict and a VA free under running work. */
   struct radv_wddm2_deferred_bo *e =
      enabled && hold && trackers ? radv_wddm2_deferred_entry_alloc(trackers) : NULL;
   unsigned waits = 0;
   bool in_flight = false;
   /* R2: the range is ours to free, work is in flight, and there is no entry to record the values in.
    * Nothing can ever prove this range idle then, so it is given up unfreed and counted. */
   bool unprovable = false;
   list_for_each_entry (struct radv_wddm2_tracker, tracker, &ws->deferred.trackers, link) {
      /* The witness: the queue of the BO's last submission has not retired it. */
      if (ws->deferred.witness && bo->last_use_serial == tracker->serial &&
          !radv_wddm2_tracker_retired_locked(tracker, bo->last_use_value)) {
         in_flight = true;
         note.context = tracker->context;
         note.completed = p_atomic_read(tracker->value_map);
         note.published = p_atomic_read(&tracker->published);
      }
      /* Detached trackers stay listed while held BOs name them: a retired one is skipped here, an
       * abandoned one (its queue's work did not retire) is still waited for. */
      const uint64_t value = p_atomic_read(&tracker->published);
      if (!value || radv_wddm2_tracker_retired_locked(tracker, value))
         continue;
      /* R1: an ordinary BO records nothing. Its allocation and its range are released by the OS, which
       * defers both until the commands queued before this destroy finish (C1, C3). */
      if (!hold)
         continue;
      if (!e) {
         unprovable = true;
         continue;
      }
      /* R2: the value captured here, never a value the tracker publishes later. */
      e->waits[waits].tracker = tracker;
      e->waits[waits].value = value;
      tracker->refs++;
      waits++;
   }
   const bool totals_due =
      ws->deferred.witness && radv_wddm2_witness_count_locked(ws, bo, waits > 0, in_flight, &note, &totals);

   if (!waits) {
      if (enabled && !unprovable)
         p_atomic_inc(&ws->deferred.immediate);
      if (unprovable && !owns_va) {
         /* BD-200: a queued BO with no entry owns no range, so the only route left is the OS's own
          * deferral (AssumeNotInUse 0), which can wait for the queued work in this call. */
         ws->deferred.queued_unheld++;
         radv_wddm2_deferred_line("no memory to hold a queued %" PRIu64 "-byte BO while work is in flight: it is "
                                  "destroyed with AssumeNotInUse 0, which can wait for that work (%" PRIu64
                                  " so far)",
                                  bo->base.size, ws->deferred.queued_unheld);
      } else if (unprovable) {
         const uint64_t va = radv_wddm2_va_bytes(bo);
         bo->va_leaked = true;
         bo->va_gone = true;
         ws->deferred.leaked_ranges++;
         ws->deferred.leaked_va_bytes += va;
         radv_wddm2_deferred_line("no memory to hold a %" PRIu64 "-byte BO's own %" PRIu64
                                  " KiB of address space while work is in flight: the range is leaked, not freed "
                                  "(%" PRIu64 " ranges, %" PRIu64 " KiB so far)",
                                  bo->base.size, va >> 10, ws->deferred.leaked_ranges,
                                  ws->deferred.leaked_va_bytes >> 10);
      }
      simple_mtx_unlock(&ws->deferred.lock);
      free(e); /* NULL whenever unprovable is set; a spare entry of a retired queue goes back here */
      radv_wddm2_witness_lines(&note, totals_due ? &totals : NULL);
      if (!hold && !unprovable && radv_wddm2_bo_cache_try_insert(ws, bo))
         return;
      radv_wddm2_bo_destroy_now(ws, bo);
      return;
   }

   e->bo = bo;
   e->wait_count = waits;
   e->since_ns = os_time_get_nano();
   bo->hold_queued = queued;
   if (queued)
      ws->deferred.queued_held++;
   list_addtail(&e->link, &ws->deferred.entries);
   const uint64_t bytes = radv_wddm2_held_bytes(bo);
   p_atomic_set(&ws->deferred.count, ws->deferred.count + 1);
   ws->deferred.bytes += bytes;
   ws->deferred.held_va_bytes += radv_wddm2_va_bytes(bo);
   if (bo->flags & RADEON_FLAG_32BIT)
      ws->deferred.held_va_32bit++;
   ws->deferred.total++;
   ws->deferred.total_bytes += bytes;
   ws->deferred.peak_count = MAX2(ws->deferred.peak_count, ws->deferred.count);
   ws->deferred.peak_bytes = MAX2(ws->deferred.peak_bytes, ws->deferred.bytes);
   if (ws->deferred.total == 1)
      radv_wddm2_deferred_line("first BO held: %" PRIu64 " bytes and %" PRIu64
                               " KiB of its own address space, until %u queues reach the values published now",
                               bo->base.size, radv_wddm2_va_bytes(bo) >> 10, waits);
   if (ws->deferred.count >= ws->deferred.report_count || ws->deferred.bytes >= ws->deferred.report_bytes) {
      radv_wddm2_deferred_line("%u BOs, %" PRIu64 " MiB held (peak %u, %" PRIu64 " MiB; %" PRIu64
                               " held so far; longest hold %" PRIu64 " ms)",
                               ws->deferred.count, ws->deferred.bytes >> 20, ws->deferred.peak_count,
                               ws->deferred.peak_bytes >> 20, ws->deferred.total,
                               radv_wddm2_ms(ws->deferred.max_hold_ns));
      while (ws->deferred.report_count <= ws->deferred.count)
         ws->deferred.report_count *= 2;
      while (ws->deferred.report_bytes <= ws->deferred.bytes)
         ws->deferred.report_bytes *= 2;
   }
   if (ws->deferred.total >= ws->deferred.report_total) {
      radv_wddm2_deferred_line("progress: %" PRIu64 " BOs held so far (%" PRIu64 " MiB), %" PRIu64
                               " destroyed at once; now %u BOs, %" PRIu64 " MiB and %" PRIu64
                               " KiB of ranges; peak %u BOs, %" PRIu64 " MiB; longest hold %" PRIu64
                               " ms; %" PRIu64 " ranges leaked; %" PRIu64 " allocations retried",
                               ws->deferred.total, ws->deferred.total_bytes >> 20,
                               p_atomic_read(&ws->deferred.immediate),
                               ws->deferred.count, ws->deferred.bytes >> 20, ws->deferred.held_va_bytes >> 10,
                               ws->deferred.peak_count, ws->deferred.peak_bytes >> 20,
                               radv_wddm2_ms(ws->deferred.max_hold_ns), ws->deferred.leaked_ranges,
                               ws->deferred.retries);
      ws->deferred.report_total *= 2;
   }
   /* R7: a cap never forces a release; it only reports. The held bytes belong to BOs whose ranges no
    * proof has reached yet, and a wait here would be a destroy-path wait for GPU completion, which is
    * exactly what R v2 removes. The line is written at most once per doubling of the reports. */
   if (ws->deferred.cap_bytes && ws->deferred.bytes > ws->deferred.cap_bytes &&
       ++ws->deferred.cap_reports >= ws->deferred.report_cap_reports) {
      radv_wddm2_deferred_line("cap: %" PRIu64 " MiB held over the %" PRIu64 " MiB cap, in %u BOs holding %" PRIu64
                               " KiB of their own ranges; nothing is released early (%" PRIu64 " reports)",
                               ws->deferred.bytes >> 20, ws->deferred.cap_bytes >> 20, ws->deferred.count,
                               ws->deferred.held_va_bytes >> 10, ws->deferred.cap_reports);
      while (ws->deferred.report_cap_reports <= ws->deferred.cap_reports)
         ws->deferred.report_cap_reports *= 2;
   }
   simple_mtx_unlock(&ws->deferred.lock);
   radv_wddm2_witness_lines(&note, totals_due ? &totals : NULL);
}

static void
radv_wddm2_bo_destroy(struct radeon_winsys *_ws, struct radeon_winsys_bo *_bo)
{
   radv_wddm2_bo_destroy_common(radv_wddm2_winsys(_ws), radv_wddm2_bo(_bo), false);
}

/* The winsys's buffer_destroy_queued (BD-200): the replaced preamble objects of a queue
 * (radv_update_preamble_cs), destroyed inside a submit while earlier submissions can still use them. */
static void
radv_wddm2_bo_destroy_queued(struct radeon_winsys *_ws, struct radeon_winsys_bo *_bo)
{
   radv_wddm2_bo_destroy_common(radv_wddm2_winsys(_ws), radv_wddm2_bo(_bo), true);
}

struct radv_wddm2_sparse_group {
   uint64_t reservation;
   struct util_dynarray operations;
};

void
radv_wddm2_sparse_groups_clear(struct radv_wddm2_queue *queue)
{
   util_dynarray_foreach (&queue->sparse_ops, struct radv_wddm2_sparse_group, group)
      util_dynarray_fini(&group->operations);
   util_dynarray_clear(&queue->sparse_ops);
}

static VkResult
radv_wddm2_virtual_bind_begin(struct radeon_winsys *_ws, struct radeon_winsys_ctx *_ctx,
                             enum amd_ip_type ip_type)
{
   struct radv_wddm2_ctx *ctx = (struct radv_wddm2_ctx *)_ctx;
   struct radv_wddm2_queue *queue = &ctx->per_ip[ip_type].queue;

   if (radv_wddm2_ctx_unbound(ctx))
      return VK_ERROR_VALIDATION_FAILED;

   /* RADV externally serializes submission to each advertised hardware queue. */
   if (queue->sparse_batch_active || !queue->context_h || !queue->vm_fence.handle)
      return VK_ERROR_DEVICE_LOST;
   radv_wddm2_sparse_groups_clear(queue);
   queue->sparse_batch_active = true;
   return VK_SUCCESS;
}

static VkResult
radv_wddm2_virtual_bind_append(struct radv_wddm2_ctx *ctx, enum amd_ip_type ip_type,
                              uint64_t reservation, const D3DDDI_UPDATEGPUVIRTUALADDRESS_OPERATION *op)
{
   struct radv_wddm2_queue *queue = &ctx->per_ip[ip_type].queue;
   if (!queue->sparse_batch_active)
      return VK_ERROR_DEVICE_LOST;

   /* MS D3DDDI_UPDATEGPUVIRTUALADDRESS_OPERATION: one Update call can touch
    * only one ReserveGpuVirtualAddress reservation. Group by reservation,
    * preserving the original operation order within every resource/view.
    * Map/unmap operations in different reservations are independent.
    */
   struct radv_wddm2_sparse_group *dst_group = NULL;
   util_dynarray_foreach (&queue->sparse_ops, struct radv_wddm2_sparse_group, group) {
      if (group->reservation == reservation) {
         dst_group = group;
         break;
      }
   }
   if (!dst_group) {
      dst_group = util_dynarray_grow_bytes(&queue->sparse_ops, 1, sizeof(*dst_group));
      if (!dst_group)
         return VK_ERROR_OUT_OF_HOST_MEMORY;
      dst_group->reservation = reservation;
      util_dynarray_init(&dst_group->operations, NULL);
   }
   D3DDDI_UPDATEGPUVIRTUALADDRESS_OPERATION *dst =
      util_dynarray_grow_bytes(&dst_group->operations, 1, sizeof(*op));
   if (!dst)
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   *dst = *op;
   return VK_SUCCESS;
}

static VkResult
radv_wddm2_virtual_bind_end(struct radeon_winsys *_ws, struct radeon_winsys_ctx *_ctx,
                           enum amd_ip_type ip_type, uint32_t queue_index,
                           uint32_t wait_count, const struct vk_sync_wait *waits, bool commit)
{
   struct radv_wddm2_winsys *ws = radv_wddm2_winsys(_ws);
   struct radv_wddm2_ctx *ctx = (struct radv_wddm2_ctx *)_ctx;
   struct radv_wddm2_queue *queue = &ctx->per_ip[ip_type].queue;
   VkResult result = VK_SUCCESS;
   NTSTATUS status;

   if (!queue->sparse_batch_active)
      return VK_ERROR_DEVICE_LOST;
   queue->sparse_batch_active = false;
   if (!commit)
      goto done;

   /* An empty GPU submission queues application waits without a CPU wait.
    * The boundary signal below follows both those waits and earlier rendering.
    */
   const struct radv_winsys_submit_info submit = {
      .ip_type = ip_type,
      .queue_index = queue_index,
   };
   result = _ws->cs_submit(_ctx, &submit, wait_count, waits, 0, NULL);
   if (result != VK_SUCCESS)
      goto done;

   const unsigned count =
      util_dynarray_num_elements(&queue->sparse_ops, struct radv_wddm2_sparse_group);
   if (!count)
      goto done;
   if (queue->vm_fence.wait_value > UINT64_MAX - count - 1) {
      result = VK_ERROR_DEVICE_LOST;
      goto done;
   }
   const uint64_t boundary = queue->vm_fence.wait_value + 1;
   const uint64_t completed = boundary + count;
   if (queue->handle) {
      const D3DKMT_SUBMITSIGNALSYNCOBJECTSTOHWQUEUE signal = {
         .BroadcastHwQueueCount = 1,
         .BroadcastHwQueueArray = &queue->handle,
         .ObjectCount = 1,
         .ObjectHandleArray = &queue->vm_fence.handle,
         .FenceValueArray = &boundary,
      };
      status = BC250_WDDM_CALL(&ws->host, SubmitSignalSyncObjectsToHwQueue, &signal);
   } else {
      const D3DKMT_SIGNALSYNCHRONIZATIONOBJECTFROMGPU2 signal = {
         .BroadcastContextCount = 1,
         .BroadcastContextArray = &queue->context_h,
         .ObjectCount = 1,
         .ObjectHandleArray = &queue->vm_fence.handle,
         .MonitoredFenceValueArray = &boundary,
      };
      status = BC250_WDDM_CALL(&ws->host, SignalSynchronizationObjectFromGpu2, &signal);
   }
   if (!NT_SUCCESS(status)) {
      result = VK_ERROR_DEVICE_LOST;
      goto done;
   }

   /* Chain reservation batches on one monitored fence. The first waits for
    * earlier rendering/application dependencies; subsequent batches wait for
    * the previous update. Rendering waits once, for all views/resources.
    */
   uint64_t update_fence = boundary;
   util_dynarray_foreach (&queue->sparse_ops, struct radv_wddm2_sparse_group, group) {
      const D3DKMT_UPDATEGPUVIRTUALADDRESS update = {
         .hDevice = ws->device_h,
         .hContext = queue->context_h,
         .hFenceObject = queue->vm_fence.handle,
         .FenceValue = update_fence++,
         .Operations = group->operations.data,
         .NumOperations =
            util_dynarray_num_elements(&group->operations, D3DDDI_UPDATEGPUVIRTUALADDRESS_OPERATION),
      };
      status = BC250_WDDM_CALL(&ws->host, UpdateGpuVirtualAddress, &update);
      if (!NT_SUCCESS(status)) {
         result = VK_ERROR_DEVICE_LOST;
         goto done;
      }
   }

   if (queue->handle) {
      const D3DKMT_SUBMITWAITFORSYNCOBJECTSTOHWQUEUE wait = {
         .hHwQueue = queue->handle,
         .ObjectCount = 1,
         .ObjectHandleArray = &queue->vm_fence.handle,
         .FenceValueArray = &completed,
      };
      status = BC250_WDDM_CALL(&ws->host, SubmitWaitForSyncObjectsToHwQueue, &wait);
   } else {
      const D3DKMT_WAITFORSYNCHRONIZATIONOBJECTFROMGPU wait = {
         .hContext = queue->context_h,
         .ObjectCount = 1,
         .ObjectHandleArray = &queue->vm_fence.handle,
         .MonitoredFenceValueArray = &completed,
      };
      status = BC250_WDDM_CALL(&ws->host, WaitForSynchronizationObjectFromGpu, &wait);
   }
   if (!NT_SUCCESS(status)) {
      result = VK_ERROR_DEVICE_LOST;
      goto done;
   }
   queue->vm_fence.wait_value = completed;

done:
   radv_wddm2_sparse_groups_clear(queue);
   return result;
}

static VkResult
radv_wddm2_virtual_bo_map(struct radv_wddm2_winsys *ws, struct radv_wddm2_ctx *ctx,
                            enum amd_ip_type ip_type, struct radv_wddm2_bo *parent,
                            uint64_t offset, uint64_t size, struct radv_wddm2_bo *bo,
                            uint64_t bo_offset)
{
   D3DDDI_UPDATEGPUVIRTUALADDRESS_OPERATION op = {
      .OperationType = D3DDDI_UPDATEGPUVIRTUALADDRESS_MAP_PROTECT,
      .MapProtect = {
         .BaseAddress = parent->base.va + offset,
         .SizeInBytes = size,
         .hAllocation = bo->base.handle,
         .AllocationOffsetInBytes = bo_offset,
         .AllocationSizeInBytes = size,
         .Protection.Write = !(bo->flags & RADEON_FLAG_READ_ONLY),
         .DriverProtection = 1,
      },
   };
   VkResult result = radv_wddm2_virtual_bind_append(ctx, ip_type, parent->base.va, &op);
   if (result != VK_SUCCESS || !parent->emulate_sparse_residency)
      return result;
   op.MapProtect.BaseAddress &= ~RADV_WDDM2_PRT_CONTROL_MASK;
   return radv_wddm2_virtual_bind_append(ctx, ip_type, parent->base.va & ~RADV_WDDM2_PRT_CONTROL_MASK, &op);
}

static VkResult
radv_wddm2_virtual_bo_unmap(struct radv_wddm2_winsys *ws, struct radv_wddm2_ctx *ctx,
                            enum amd_ip_type ip_type, struct radv_wddm2_bo *parent,
                            uint64_t offset, uint64_t size)
{
   D3DDDI_UPDATEGPUVIRTUALADDRESS_OPERATION op = {
      .OperationType = D3DDDI_UPDATEGPUVIRTUALADDRESS_UNMAP,
      .Unmap = {
         .BaseAddress = parent->base.va + offset,
         .SizeInBytes = size,
         .Protection.Zero = 1,
      },
   };
   VkResult result = radv_wddm2_virtual_bind_append(ctx, ip_type, parent->base.va, &op);
   if (result != VK_SUCCESS || !parent->emulate_sparse_residency)
      return result;

   uint64_t va = (parent->base.va & ~RADV_WDDM2_PRT_CONTROL_MASK) + offset;
   while (size) {
      const uint64_t bytes = MIN2(size, ws->null_prt.bo->size);
      op = (D3DDDI_UPDATEGPUVIRTUALADDRESS_OPERATION){
         .OperationType = D3DDDI_UPDATEGPUVIRTUALADDRESS_MAP_PROTECT,
         .MapProtect = {
            .BaseAddress = va,
            .SizeInBytes = bytes,
            .hAllocation = ws->null_prt.bo->handle,
            .AllocationSizeInBytes = bytes,
            .DriverProtection = 1,
         },
      };
      result = radv_wddm2_virtual_bind_append(ctx, ip_type, parent->base.va & ~RADV_WDDM2_PRT_CONTROL_MASK, &op);
      if (result != VK_SUCCESS)
         return result;
      size -= bytes;
      va += bytes;
   }
   return VK_SUCCESS;
}

static VkResult
radv_wddm2_bo_virtual_bind(struct radeon_winsys *_ws, struct radeon_winsys_ctx *_ctx, enum amd_ip_type ip_type,
                           struct radeon_winsys_bo *_parent, uint64_t offset, uint64_t size,
                           struct radeon_winsys_bo *_bo, uint64_t bo_offset)
{
   struct radv_wddm2_winsys *ws = radv_wddm2_winsys(_ws);
   struct radv_wddm2_ctx *ctx = (struct radv_wddm2_ctx *)_ctx;
   struct radv_wddm2_bo *parent = (struct radv_wddm2_bo *)_parent;
   struct radv_wddm2_bo *bo = (struct radv_wddm2_bo *)_bo;
   VkResult ret;

   assert(parent->base.is_virtual);
   assert(!bo || !bo->base.is_virtual);

   if (bo) {
      ret = radv_wddm2_virtual_bo_map(ws, ctx, ip_type, parent, offset, size, bo, bo_offset);
   } else {
      ret = radv_wddm2_virtual_bo_unmap(ws, ctx, ip_type, parent, offset, size);
   }

   return ret;
}

static void
radv_wddm2_dump_bo_log(struct radeon_winsys *_ws, FILE *file)
{
   struct radv_wddm2_winsys *ws = radv_wddm2_winsys(_ws);

   if (!ws->debug_log_bos)
      return;

   radv_winsys_dump_bo_log(&ws->bo_log, file);
}

static void
radv_wddm2_dump_bo_ranges(struct radeon_winsys *_ws, FILE *file)
{
   struct radv_wddm2_winsys *ws = radv_wddm2_winsys(_ws);

   amdgpu_wddm_log("dump bo ranges\n");
   if (ws->debug_all_bos)
      radv_winsys_dump_bo_ranges(&ws->global_bo_list, file);
   else
#ifdef AMDGPU_WDDM_LAB_FLAVOUR
      fprintf(file, "  To get BO VA ranges, please specify RADV_DEBUG=allbos\n");
#else
      fprintf(file, "  BO VA ranges are recorded only by a lab build (allbos)\n");
#endif
}

static VkResult
radv_wddm2_bo_mark_primary(struct radeon_winsys *_ws, struct radeon_winsys_bo *_bo)
{
   struct radv_wddm2_winsys *ws = radv_wddm2_winsys(_ws);
   struct radv_wddm2_bo *bo = radv_wddm2_bo(_bo);

   if (!bo || bo->base.is_virtual || !bo->base.handle)
      return VK_ERROR_INVALID_EXTERNAL_HANDLE;
   if (bo->host_primary)
      return VK_SUCCESS;
   uint64_t primary_id = 0;
   if (!radv_wddm2_active_primary_add(ws, bo->base.handle, &primary_id))
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   bo->host_primary = true;
   bo->base.is_primary = true;
   bo->base.primary_id = primary_id;
   p_atomic_inc(&ws->host_primary_count);
   return VK_SUCCESS;
}

static VkResult
radv_wddm2_bo_from_hosted(struct radeon_winsys *rws, void *identity, uint32_t allocation, uint32_t flags,
                         uint64_t va, uint64_t size, struct radeon_winsys_bo **out)
{
   struct radv_wddm2_winsys *ws=radv_wddm2_winsys(rws);
   if (!ws->host.dispatch || identity!=ws->host.identity || !allocation || !va || !size ||
       (flags & ~BC250_HOST_IMPORT_KNOWN_FLAGS) ||
       (va & 4095) || (size & 4095) || va>=RADV_WDDM2_PRT_CONTROL_MASK || size>RADV_WDDM2_PRT_CONTROL_MASK-va)
      return VK_ERROR_INVALID_EXTERNAL_HANDLE;
   struct radv_wddm2_bo *bo=radv_wddm2_bo_struct_alloc(ws);
   if (!bo) return VK_ERROR_OUT_OF_HOST_MEMORY;
   bo->ws=ws; bo->borrowed=true; bo->host_mappable=!!(flags & BC250_HOST_IMPORT_CPU_MAP);
   bo->host_primary=!!(flags & BC250_HOST_IMPORT_PRIMARY);
   bo->base.is_primary=bo->host_primary;
   if (bo->host_primary) {
      uint64_t primary_id = 0;
      if (!radv_wddm2_active_primary_add(ws, allocation, &primary_id)) {
         radv_wddm2_bo_struct_free(ws, bo);
         return VK_ERROR_OUT_OF_HOST_MEMORY;
      }
      bo->base.primary_id = primary_id;
      p_atomic_inc(&ws->host_primary_count);
   }
   bo->base.va=va; bo->base.size=size; bo->base.handle=allocation; bo->base.obj_id=allocation;
   bo->base.initial_domain=RADEON_DOMAIN_VRAM;
   radv_wddm2_bo_account(ws, bo, true);
   *out=&bo->base;
   return VK_SUCCESS;
}

/* BD-226: a command stream or command buffer upload BO that radv_wddm2_cs_domain put in VRAM. It is the
 * driver's own CPU-written BO (RADV_BO_PRIORITY_CS or _UPLOAD_BUFFER, never an application priority) that
 * GTT served before; RADEON_FLAG_GTT_WC is how all its callers ask for it. */
static bool
radv_wddm2_cs_vram_bo(enum radeon_bo_domain domain, enum radeon_bo_flag flags, unsigned priority)
{
   return domain == RADEON_DOMAIN_VRAM && (flags & RADEON_FLAG_CPU_ACCESS) && (flags & RADEON_FLAG_GTT_WC) &&
          !(flags & (RADEON_FLAG_VIRTUAL | RADEON_FLAG_NO_CPU_ACCESS)) &&
          (priority == RADV_BO_PRIORITY_CS || priority == RADV_BO_PRIORITY_UPLOAD_BUFFER);
}

/* BD-226: the buffer_create of the winsys. A command stream or upload BO in VRAM is CPU-mapped here, because
 * every caller maps it at once, so that a refused VRAM allocation, residency or CPU lock all end inside this
 * call. Only a recoverable refusal, one that radv_wddm2_allocation_error answers with
 * VK_ERROR_OUT_OF_DEVICE_MEMORY, is asked once more as the GTT BO of before, and only when the failed attempt
 * left nothing behind: neither its own cleanup nor the release of the BO whose lock failed was refused. A
 * status that ends the device (radv_wddm2_status_ends_device), from the allocation, the lock or the cleanup,
 * and a device that the loss flag or the host reports lost, get no second attempt; a removal is latched
 * through radv_wddm2_allocation_error before that decision. Every other BO, and every other answer, is
 * returned as radv_wddm2_bo_create gives it. */
static VkResult
radv_wddm2_bo_create_placed(struct radeon_winsys *_ws, uint64_t size, unsigned alignment,
                            enum radeon_bo_domain initial_domain, enum radeon_bo_flag flags, unsigned priority,
                            uint64_t address, struct radv_image *image, struct radeon_winsys_bo **out_bo)
{
   struct radv_wddm2_winsys *ws = radv_wddm2_winsys(_ws);
   const enum radeon_bo_domain account_domain = initial_domain;
   if (radv_wddm2_bo_needs_uc_gtt(ws, initial_domain, flags, priority))
      initial_domain = RADEON_DOMAIN_GTT;
   if (!radv_wddm2_cs_vram_bo(initial_domain, flags, priority))
      return radv_wddm2_bo_create(_ws, size, alignment, initial_domain, account_domain, flags, priority, address, image,
                                  out_bo);

   struct radv_wddm2_create_outcome outcome = {STATUS_SUCCESS, false};
   VkResult result = radv_wddm2_bo_create_checked(_ws, size, alignment, initial_domain, account_domain, flags, priority,
                                                  address, image, out_bo, &outcome);
   const char *stage = "allocation";
   if (result == VK_SUCCESS && !radv_wddm2_bo_lock(radv_wddm2_bo(*out_bo), NULL, &outcome.status)) {
      /* No work and no other thread has seen this BO: it is released now, never held. The lock's status is
       * mapped as an allocation status is (STATUS_SUCCESS when no Lock2 was asked), and a removal that the
       * cleanup reports is latched too. */
      result = radv_wddm2_allocation_error(ws, outcome.status);
      NTSTATUS destroy_status;
      if (!radv_wddm2_bo_destroy_now_status(ws, radv_wddm2_bo(*out_bo), &destroy_status)) {
         outcome.cleanup_refused = true;
         if (destroy_status == STATUS_DEVICE_REMOVED)
            result = radv_wddm2_allocation_error(ws, destroy_status);
      }
      *out_bo = NULL;
      stage = "CPU lock";
   }
   if (result != VK_ERROR_OUT_OF_DEVICE_MEMORY || outcome.cleanup_refused ||
       radv_wddm2_status_ends_device(outcome.status) || radv_wddm2_device_is_lost(_ws) ||
       bc250_host_check_status(&ws->host) < 0) {
      if (result == VK_ERROR_OUT_OF_DEVICE_MEMORY)
         amdgpu_wddm_log("BD-226: a %" PRIu64 "-byte command buffer BO failed in VRAM (%s, 0x%08x)%s; no GTT "
                         "attempt\n",
                         size, stage, (unsigned)outcome.status,
                         outcome.cleanup_refused ? ", its cleanup was refused" : ", the device is lost");
      return result;
   }
   p_atomic_inc(&ws->cs_vram_fallbacks);
   result = radv_wddm2_bo_create(_ws, size, alignment, RADEON_DOMAIN_GTT, RADEON_DOMAIN_GTT, flags, priority, address,
                                 image, out_bo);
   amdgpu_wddm_log("BD-226: a %" PRIu64 "-byte command buffer BO failed in VRAM (%s); in GTT it %s\n", size, stage,
                   result == VK_SUCCESS ? "succeeded" : "failed too");
   return result;
}

void
radv_wddm2_bo_init_functions(struct radv_wddm2_winsys *ws)
{
   simple_mtx_init(&ws->deferred.lock, mtx_plain);
   simple_mtx_init(&ws->deferred.pool_lock, mtx_plain);
   simple_mtx_init(&ws->active_primaries.lock, mtx_plain);
   simple_mtx_init(&ws->bo_cache.lock, mtx_plain);
   ws->bo_cache.max_age_ns = RADV_WDDM2_BO_CACHE_MAX_AGE_NS;
   ws->bo_cache.trim_interval_ns = RADV_WDDM2_BO_CACHE_TRIM_INTERVAL_NS;
   for (unsigned b = 0; b < RADV_WDDM2_BO_CACHE_BUCKETS; b++)
      list_inithead(&ws->bo_cache.buckets[b]);
   list_inithead(&ws->deferred.trackers);
   list_inithead(&ws->deferred.entries);
   list_inithead(&ws->deferred.pool);
   list_inithead(&ws->deferred.locked);
   list_inithead(&ws->deferred.va_refused);
   list_inithead(&ws->deferred.refused);
   ws->deferred.locked_interval_ns = 1000000000ull;

   /* Only the bc250 path has per-queue progress fences to wait on. */
   const struct bc250_host_policy_values *policy = &ws->bc250_policy;
   const char *destroy_from = "default", *witness_from = "default", *cap_from = "default", *log_from = "default";
   const char *destroy = NULL, *witness = NULL, *cap = NULL, *log_path = NULL;
#if defined(AMDGPU_WDDM_LAB_FLAVOUR)
   destroy = radv_wddm2_knob("BC250_DEFERRED_DESTROY", &destroy_from);
   witness = radv_wddm2_knob("BC250_DEFERRED_WITNESS", &witness_from);
   cap = radv_wddm2_knob("BC250_DEFERRED_CAP_MB", &cap_from);
   log_path = radv_wddm2_knob("BC250_DEFERRED_LOG", &log_from);
   ws->deferred.witness = ws->bc250 && !(witness && !strcmp(witness, "0"));
#else
   /* Release builds disable the per-CS deferred-destruction witness BO set to avoid per-draw
    * _mesa_set hashing and allocation; scan-out primaries are tracked inline on radv_wddm2_cs. */
   ws->deferred.witness = false;
#endif
   if (bc250_host_policy_has(policy, BC250_HOST_POLICY_HAS_DEFERRED_DESTROY)) {
      ws->deferred.enabled = ws->bc250 && policy->deferred_destroy != 0;
      destroy_from = "host";
   } else {
      ws->deferred.enabled = ws->bc250 && !(destroy && !strcmp(destroy, "0"));
   }
   /* 512 MiB by default: the line above which the held bytes are worth a line. R7: a cap never forces a
    * release; it only reports. Under R v2 the held BOs are the ones with a range of their own, so this
    * figure is a sign of a sparse or capture-replay workload whose queues are behind, not of memory the
    * driver is sitting on. */
   uint64_t cap_mb = 512;
   if (cap) {
      char *end = NULL;
      const unsigned long long value = strtoull(cap, &end, 10);
      if (end != cap && !*end && value <= (UINT64_MAX >> 20))
         cap_mb = value;
      else
         cap_from = "invalid, default";
   }
   ws->deferred.cap_bytes = cap_mb << 20;

   /* The periodic summary: 30 s is about 900 frames at the lab's 30 fps, 14 periods (up to two lines
    * each) in a 7-minute session. */
   const char *summary_from = "default", *coalesce_from = "default", *slots_from = "default";
   const char *progress_from = "default";
   const char *summary = NULL, *coalesce = NULL, *slots = NULL, *progress = NULL;
#if defined(AMDGPU_WDDM_LAB_FLAVOUR)
   summary = radv_wddm2_knob("BC250_DEFERRED_SUMMARY_S", &summary_from);
   coalesce = radv_wddm2_knob("BC250_SUBMIT_COALESCE", &coalesce_from);
   slots = radv_wddm2_knob("BC250_GATHER_SLOTS", &slots_from);
   progress = radv_wddm2_knob("BC250_PROGRESS_FENCE", &progress_from);
#endif
   uint64_t summary_s = 30;
   if (summary) {
      char *end = NULL;
      const unsigned long long value = strtoull(summary, &end, 10);
      if (end != summary && !*end && value <= 86400)
         summary_s = value;
      else
         summary_from = "invalid, default";
   }
   simple_mtx_init(&ws->summary.lock, mtx_plain);
   ws->summary.interval_ns = summary_s * 1000000000ull;
   const uint64_t summary_base_tick_ms = radv_wddm2_coarse_tick_ms();
   ws->summary.start_ns = os_time_get_nano();
   bool deferred_log_configured = false;
   if (ws->bc250) {
      simple_mtx_lock(&radv_wddm2_deferred_log_mtx);
      if (log_path && !radv_wddm2_deferred_log_opened)
         snprintf(radv_wddm2_deferred_log_knob, sizeof(radv_wddm2_deferred_log_knob), "%s", log_path);
      deferred_log_configured = radv_wddm2_deferred_log_knob[0] != '\0';
      simple_mtx_unlock(&radv_wddm2_deferred_log_mtx);
      /* Probe BC250_HOST_RETAG_ALLOCATION once on the DDI thread so unsupported hosts (e.g. DXVK
       * or older D3D12 shells) disable the BO cache before any worker thread can call op 8. */
      if (ws->host.dispatch && !ws->adapter_query)
         (void)radv_wddm2_bo_cache_retag(ws, 0, BC250_HOST_RETAG_PROBE);
   }
   const bool summary_has_sink =
#ifdef _MSC_VER
      amdgpu_wddm_log_stream() != NULL ||
#endif
      deferred_log_configured || radv_wddm2_deferred_debugger_lines();
   ws->summary.next_ns =
      (ws->bc250 && summary_s && summary_has_sink) ? ws->summary.start_ns + ws->summary.interval_ns : 0;
   if (ws->summary.next_ns) {
      simple_mtx_lock(&ws->summary.lock);
      radv_wddm2_coarse_gate_arm_locked(&ws->summary.next_ns, ws->summary.next_ns, summary_base_tick_ms,
                                        ws->summary.interval_ns, &ws->summary.gate_for_next_ns,
                                        &ws->summary.gate_tick_ms);
      simple_mtx_unlock(&ws->summary.lock);
   }
   /* The submit path (radv_wddm2_cs.c). BC250_SUBMIT_COALESCE: 1 (the default) merges the progress
    * signal into the application's signal call and leaves out the GPU waits the CPU sees complete;
    * "signals" or "waits" does only that one; 0 neither, as before. */
   ws->bc250_merge_signals = true;
   ws->bc250_drop_waits = true;
   /* A knob the host named is the host's: the environment is not asked for it at all. */
   if (bc250_host_policy_has(policy, BC250_HOST_POLICY_HAS_COALESCE)) {
      ws->bc250_merge_signals = (policy->coalesce & BC250_HOST_POLICY_COALESCE_SIGNALS) != 0;
      ws->bc250_drop_waits = (policy->coalesce & BC250_HOST_POLICY_COALESCE_WAITS) != 0;
      coalesce_from = "host";
   } else if (coalesce) {
      if (!strcmp(coalesce, "0"))
         ws->bc250_merge_signals = ws->bc250_drop_waits = false;
      else if (!strcmp(coalesce, "signals"))
         ws->bc250_drop_waits = false;
      else if (!strcmp(coalesce, "waits"))
         ws->bc250_merge_signals = false;
      else if (strcmp(coalesce, "1"))
         coalesce_from = "invalid, default";
   }
   /* BC250_GATHER_SLOTS: how many submissions of a queue may be in flight before the next one waits on
    * the CPU for the oldest to retire. 16 lets the submitting thread run about three frames ahead at
    * the five submissions a frame of session 217, where 7 held it to 1.3. */
   ws->bc250_gather_slots = BC250_GATHER_SLOTS_DEFAULT;
   if (bc250_host_policy_has(policy, BC250_HOST_POLICY_HAS_GATHER_SLOTS)) {
      ws->bc250_gather_slots = policy->gather_slots; /* the instance validated the range */
      slots_from = "host";
   } else if (slots) {
      char *end = NULL;
      const unsigned long value = strtoul(slots, &end, 10);
      if (end != slots && !*end && value >= BC250_GATHER_SLOTS_MIN && value <= BC250_GATHER_SLOTS_MAX)
         ws->bc250_gather_slots = (unsigned)value;
      else
         slots_from = "invalid, default";
   }
   /* GFX11+ BC250/Phoenix: 1-knob Wave 3 GL2 preservation gate. Enabled by default on GFX11+;
    * setting RADV_BC250_NO_MEM_SYNC=0 in a lab build disables both the MTYPE_UC GTT placement
    * redirect and the BC2S BC250_S_NO_MEM_SYNC flag for 1:1 Wave 2 vs Wave 3 A/B comparison. */
   ws->bc250_no_mem_sync =
      ws->bc250 && ws->gpu_info.gfx_level >= GFX11 && BC250_ENV_BOOL(RADV_BC250_NO_MEM_SYNC, true);
   /* BC250_PROGRESS_FENCE: "gpu" (the default on GFX10..GFX11_5) has each queue's IB1 end with the
    * GPU's write of its progress value (radv_wddm2_cs.c, bc250_emit_progress_write), so that fence
    * takes no kernel signal on either GFX or COMPUTE (including GFX11 gang ACE); "kernel" (the
    * default on GFX9/GFX12/unknown) signals it through SignalSynchronizationObjectFromGpu2. */
   ws->bc250_progress_gpu = ws->gpu_info.gfx_level >= GFX10 && ws->gpu_info.gfx_level <= GFX11_5;
   if (bc250_host_policy_has(policy, BC250_HOST_POLICY_HAS_PROGRESS_GPU)) {
      ws->bc250_progress_gpu = policy->progress_gpu != 0;
      progress_from = "host";
   } else if (progress) {
      if (!strcmp(progress, "kernel"))
         ws->bc250_progress_gpu = false;
      else if (!strcmp(progress, "gpu"))
         ws->bc250_progress_gpu = true;
      else
         progress_from = "invalid, default";
   }
#if defined(AMDGPU_WDDM_LAB_FLAVOUR)
   /* BC250_DRAW_STATS=1: RADV counts what the application records in its command buffers
    * (RADV_DRAW_STATS, radv_cmd_buffer.c) for a third and a fourth summary line (draw: and sync:). Off by
    * default; when off, a command buffer pays one branch per counted command and the log is unchanged. */
   const char *draw_from;
   const char *draw = radv_wddm2_knob("BC250_DRAW_STATS", &draw_from);
   if (ws->bc250 && draw && !strcmp(draw, "1"))
      ws->base.draw_stats_add = radv_wddm2_draw_stats_add;
#endif /* AMDGPU_WDDM_LAB_FLAVOUR */

   /* BC250_BARRIER_TRACK: 1 (the default) lets RADV track what an application barrier without an image must
    * flush (radv_barrier_track, radv_cmd_buffer.c): the L2 write-back only while CB or DB writes to a
    * pipe-misaligned attachment are pending, the CB and DB flush for transfer writes only after transfers that
    * may have reached them; 0 flushes as RADV upstream does. */
   ws->base.barrier_track = ws->bc250;
#if defined(AMDGPU_WDDM_LAB_FLAVOUR)
   /* Only the lab flavour looks the knob up: the release flavour of the driver reads no diagnostic
    * variable (BD-167) and takes the default above. */
   const char *track_from;
   const char *track = radv_wddm2_knob("BC250_BARRIER_TRACK", &track_from);
   if (track) {
      if (!strcmp(track, "0"))
         ws->base.barrier_track = false;
      else if (strcmp(track, "1"))
         track_from = "invalid, default";
   }
#endif /* AMDGPU_WDDM_LAB_FLAVOUR */

   ws->deferred.report_count = 256;
   ws->deferred.report_bytes = 256ull << 20;
   ws->deferred.report_hold_ns = 1000000000ull;
   ws->deferred.report_total = 1024;
   ws->deferred.report_cap_reports = 1;
   ws->deferred.report_destroys = 1024;
   ws->deferred.report_in_flight = RADV_WDDM2_WITNESS_LINES;
   if (ws->bc250) {
      radv_wddm2_deferred_line("header version=4 destroy=%s(%s) witness=%s(%s) cap_mb=%" PRIu64
                               "(%s) policy=%s/%02x log=%s(%s) summary_s=%" PRIu64 "(%s) coalesce=%s(%s)"
                               " gather_slots=%u(%s) progress_fence=%s(%s)",
                               ws->deferred.enabled ? "on" : "off", destroy_from,
                               ws->deferred.witness ? "on" : "off", witness_from, cap_mb, cap_from,
                               policy->present ? "host" : "absent", policy->specified,
                               radv_wddm2_deferred_log_path(), log_from, summary_s,
                               summary_from, radv_wddm2_coalesce_name(ws), coalesce_from, ws->bc250_gather_slots,
                               slots_from, ws->bc250_progress_gpu ? "gpu" : "kernel", progress_from);
#if defined(AMDGPU_WDDM_LAB_FLAVOUR)
      if (ws->base.draw_stats_add)
         radv_wddm2_deferred_line("draw stats on (%s): counters of every application command buffer, in the "
                                  "summary's draw line", draw_from);
#endif /* AMDGPU_WDDM_LAB_FLAVOUR */
#if defined(AMDGPU_WDDM_LAB_FLAVOUR)
      radv_wddm2_deferred_line("barrier tracking %s (%s)", ws->base.barrier_track ? "on" : "off", track_from);
#else
      radv_wddm2_deferred_line("barrier tracking %s (default)", ws->base.barrier_track ? "on" : "off");
#endif
   }
   ws->base.buffer_from_hosted=radv_wddm2_bo_from_hosted;
   ws->base.buffer_create = radv_wddm2_bo_create_placed;
   ws->base.device_is_lost = radv_wddm2_device_is_lost;
   ws->base.buffer_destroy = radv_wddm2_bo_destroy;
   ws->base.buffer_destroy_queued = radv_wddm2_bo_destroy_queued;
   /* R1: an ordinary BO goes to DestroyAllocation2 with flags 0 alone, with no Evict and no
    * FreeGpuVirtualAddress, so VidMm defers it behind the queued work (radv_wddm2_bo_destroy_now_status).
    * That holds with the deferred hold on or off: the hold is for the ranges this driver owns
    * (radv_wddm2_bo_owns_va), and no ordinary BO has one. */
   ws->base.destroy_defers_to_queued_work = true;
   ws->base.buffer_map = radv_wddm2_bo_map;
   ws->base.buffer_unmap = radv_wddm2_bo_unmap;
   ws->base.buffer_make_resident = radv_wddm2_bo_make_resident;
   ws->base.buffer_from_ptr = radv_wddm2_bo_from_ptr;
   ws->base.buffer_get_handle = radv_wddm2_bo_get_handle;
   ws->base.buffer_get_kmt_allocation = radv_wddm2_bo_get_kmt_allocation;
   ws->base.buffer_from_handle = radv_wddm2_bo_from_handle;
   ws->base.buffer_mark_primary = radv_wddm2_bo_mark_primary;
   ws->base.buffer_get_flags_from_handle = radv_wddm2_bo_get_flags_from_handle;
   ws->base.buffer_set_metadata = radv_wddm2_bo_set_metadata;
   ws->base.buffer_get_metadata = radv_wddm2_bo_get_metadata;
   ws->base.buffer_virtual_bind_begin = radv_wddm2_virtual_bind_begin;
   ws->base.buffer_virtual_bind_end = radv_wddm2_virtual_bind_end;
   ws->base.buffer_virtual_bind = radv_wddm2_bo_virtual_bind;
   ws->base.dump_bo_ranges = radv_wddm2_dump_bo_ranges;
   ws->base.dump_bo_log = radv_wddm2_dump_bo_log;
}
