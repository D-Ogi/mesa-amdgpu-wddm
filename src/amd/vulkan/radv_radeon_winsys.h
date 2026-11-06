/*
 * Copyright © 2016 Red Hat.
 * Copyright © 2016 Bas Nieuwenhuizen
 *
 * Based on radeon_winsys.h which is:
 * Copyright 2008 Corbin Simpson <MostAwesomeDude@gmail.com>
 * Copyright 2010 Marek Olšák <maraeo@gmail.com>
 *
 * SPDX-License-Identifier: MIT
 */

#ifndef RADV_RADEON_WINSYS_H
#define RADV_RADEON_WINSYS_H

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "util/u_math.h"
#include "util/u_memory.h"
#include <vulkan/vulkan_core.h>
#include "ac_cmdbuf.h"
#include "amd_family.h"

struct ac_addr_info;
struct radeon_info;
struct radv_image;
struct vk_device;
struct vk_sync_type;
struct vk_sync_wait;
struct vk_sync_signal;
struct wsi_device;

enum radeon_bo_domain { /* bitfield */
                        RADEON_DOMAIN_GTT = 2,
                        RADEON_DOMAIN_VRAM = 4,
                        RADEON_DOMAIN_VRAM_GTT = RADEON_DOMAIN_VRAM | RADEON_DOMAIN_GTT,
                        RADEON_DOMAIN_GDS = 8,
                        RADEON_DOMAIN_OA = 16,
};

enum radeon_bo_flag { /* bitfield */
                      RADEON_FLAG_GTT_WC = (1 << 0),
                      RADEON_FLAG_CPU_ACCESS = (1 << 1),
                      RADEON_FLAG_NO_CPU_ACCESS = (1 << 2),
                      RADEON_FLAG_VIRTUAL = (1 << 3),
                      RADEON_FLAG_GL2_BYPASS = (1 << 4),
                      RADEON_FLAG_IMPLICIT_SYNC = (1 << 5),
                      RADEON_FLAG_NO_INTERPROCESS_SHARING = (1 << 6),
                      RADEON_FLAG_READ_ONLY = (1 << 7),
                      RADEON_FLAG_32BIT = (1 << 8),
                      RADEON_FLAG_PREFER_LOCAL_BO = (1 << 9),
                      RADEON_FLAG_REPLAYABLE = (1 << 10),
                      RADEON_FLAG_DISCARDABLE = (1 << 11),
                      RADEON_FLAG_GFX12_ALLOW_DCC = (1 << 12),
                      RADEON_FLAG_VM_UPDATE_WAIT = (1 << 13),
                      RADEON_FLAG_VM_PAD_1PAGE = (1 << 14),
                      RADEON_FLAG_ENCRYPTED = (1 << 15),
                      RADEON_FLAG_EMULATE_SPARSE_RESIDENCY = (1 << 16),
                      /* An allocation the driver makes for itself, not one the application asked for.
                       * radv_bo_create sets it from its is_internal argument. The WDDM2 winsys keeps
                       * such an allocation resident with MustSucceed (radv_wddm2_bo.c). */
                      RADEON_FLAG_INTERNAL = (1 << 17),
};

enum radeon_ctx_priority {
   RADEON_CTX_PRIORITY_INVALID = -1,
   RADEON_CTX_PRIORITY_LOW = 0,
   RADEON_CTX_PRIORITY_MEDIUM,
   RADEON_CTX_PRIORITY_HIGH,
   RADEON_CTX_PRIORITY_REALTIME,
};

enum radeon_ctx_pstate {
   RADEON_CTX_PSTATE_NONE = 0,
   RADEON_CTX_PSTATE_STANDARD,
   RADEON_CTX_PSTATE_MIN_SCLK,
   RADEON_CTX_PSTATE_MIN_MCLK,
   RADEON_CTX_PSTATE_PEAK,
};

enum radeon_value_id {
   RADEON_ALLOCATED_VRAM,
   RADEON_ALLOCATED_VRAM_VIS,
   RADEON_ALLOCATED_GTT,
   RADEON_TIMESTAMP,
   RADEON_NUM_BYTES_MOVED,
   RADEON_NUM_EVICTIONS,
   RADEON_NUM_VRAM_CPU_PAGE_FAULTS,
   RADEON_VRAM_USAGE,
   RADEON_VRAM_VIS_USAGE,
   RADEON_GTT_USAGE,
   RADEON_GPU_TEMPERATURE,
   RADEON_CURRENT_SCLK,
   RADEON_CURRENT_MCLK,
};

#define RADEON_SURF_TYPE_MASK     0xFF
#define RADEON_SURF_TYPE_SHIFT    0
#define RADEON_SURF_TYPE_1D       0
#define RADEON_SURF_TYPE_2D       1
#define RADEON_SURF_TYPE_3D       2
#define RADEON_SURF_TYPE_CUBEMAP  3
#define RADEON_SURF_TYPE_1D_ARRAY 4
#define RADEON_SURF_TYPE_2D_ARRAY 5
#define RADEON_SURF_MODE_MASK     0xFF
#define RADEON_SURF_MODE_SHIFT    8

#define RADEON_SURF_GET(v, field) (((v) >> RADEON_SURF_##field##_SHIFT) & RADEON_SURF_##field##_MASK)
#define RADEON_SURF_SET(v, field) (((v) & RADEON_SURF_##field##_MASK) << RADEON_SURF_##field##_SHIFT)
#define RADEON_SURF_CLR(v, field) ((v) & ~(RADEON_SURF_##field##_MASK << RADEON_SURF_##field##_SHIFT))

enum radeon_bo_layout {
   RADEON_LAYOUT_LINEAR = 0,
   RADEON_LAYOUT_TILED,
   RADEON_LAYOUT_SQUARETILED,

   RADEON_LAYOUT_UNKNOWN
};

enum radeon_bo_metadata_type {
   RADEON_METADATA_TYPE_NONE,
   RADEON_METADATA_TYPE_UMD,
   RADEON_METADATA_TYPE_KMW,
};

/* Tiling info for display code, DRI sharing, and other data. */
struct radeon_bo_metadata {
   /* Tiling flags describing the texture layout for display code
    * and DRI sharing.
    */
   union {
      struct {
         enum radeon_bo_layout microtile;
         enum radeon_bo_layout macrotile;
         unsigned pipe_config;
         unsigned bankw;
         unsigned bankh;
         unsigned tile_split;
         unsigned mtilea;
         unsigned num_banks;
         unsigned stride;
         bool scanout;
      } legacy;

      struct {
         /* surface flags */
         unsigned swizzle_mode : 5;
         bool scanout;
         uint32_t dcc_offset_256b;
         uint32_t dcc_pitch_max;
         bool dcc_independent_64b_blocks;
         bool dcc_independent_128b_blocks;
         unsigned dcc_max_compressed_block_size;
      } gfx9;

      struct {
         unsigned swizzle_mode : 3;
         unsigned dcc_max_compressed_block : 3;
         unsigned dcc_data_format : 6;
         unsigned dcc_number_type : 3;
         bool dcc_write_compress_disable;
         bool scanout;
      } gfx12;
   } u;

   enum radeon_bo_metadata_type metadata_type;
   union {
      /* Additional metadata associated with the buffer, in bytes.
       * The maximum size is 64 * 4. This is opaque for the winsys & kernel.
       * Supported by amdgpu only.
       */
      struct {
         uint32_t size_metadata;
         uint32_t metadata[64];
      } umd;

      /* Non-opaque surface metadata (WDDM2/KMW path).
       */
      struct {
         uint16_t tile_swizzle;
         uint32_t pitch_bytes;
         uint64_t surf_size;

         uint64_t dcc_offset;
         uint64_t display_dcc_offset;
         bool dcc_pipe_aligned;
         bool dcc_rb_aligned;

         uint64_t cmask_offset;
         uint64_t fmask_offset;
         uint64_t fmask_xor;
         uint8_t fmask_swizzle_mode;

         uint64_t htile_offset;

         /* GFX12 HiSZ */
         uint64_t hi_z_offset;
         uint64_t hi_s_offset;
         uint8_t hi_z_swizzle_mode;
         uint8_t hi_s_swizzle_mode;
      } kmw;
   };
};

struct radeon_winsys_ctx;

struct radeon_winsys_bo {
   uint32_t handle;
   uint64_t va;
   uint64_t size;
   /* buffer is created with AMDGPU_GEM_CREATE_VM_ALWAYS_VALID */
   bool is_local;
   bool vram_no_cpu_access;
   /* buffer is added to the BO list of all submissions */
   bool use_global_list;
   bool gfx12_allow_dcc;
   bool is_virtual; /* sparse buffers */
   enum radeon_bo_domain initial_domain;
   uint64_t obj_id;
};

struct radv_winsys_submit_info {
   enum amd_ip_type ip_type;
   int queue_index;
   bool is_gang;
   unsigned cs_count;
   unsigned initial_preamble_count;
   unsigned continue_preamble_count;
   unsigned postamble_count;
   struct ac_cmdbuf **cs_array;
   struct ac_cmdbuf **initial_preamble_cs;
   struct ac_cmdbuf **continue_preamble_cs;
   struct ac_cmdbuf **postamble_cs;
   bool uses_shadow_regs;
   bool secure;
};

/* Kernel effectively allows 0-31. This sets some priorities for fixed
 * functionality buffers */
enum {
   RADV_BO_PRIORITY_APPLICATION_MAX = 28,

   /* virtual buffers have 0 priority since the priority is not used. */
   RADV_BO_PRIORITY_VIRTUAL = 0,

   RADV_BO_PRIORITY_METADATA = 10,
   /* This should be considerably lower than most of the stuff below,
    * but how much lower is hard to say since we don't know application
    * assignments. Put it pretty high since it is GTT anyway. */
   RADV_BO_PRIORITY_QUERY_POOL = 29,

   RADV_BO_PRIORITY_DESCRIPTOR = 30,
   RADV_BO_PRIORITY_UPLOAD_BUFFER = 30,
   RADV_BO_PRIORITY_FENCE = 30,
   RADV_BO_PRIORITY_SHADER = 31,
   RADV_BO_PRIORITY_SCRATCH = 31,
   RADV_BO_PRIORITY_CS = 31,
};

struct radv_winsys_gpuvm_fault_info {
   uint64_t addr;
   uint32_t status;
   uint32_t vmhub;
};

enum radv_cs_dump_type {
   RADV_CS_DUMP_TYPE_PREAMBLE_IBS,
   RADV_CS_DUMP_TYPE_MAIN_IBS,
   RADV_CS_DUMP_TYPE_POSTAMBLE_IBS,
   RADV_CS_DUMP_TYPE_CTX_ROLLS,
};

struct radeon_winsys {
   void (*destroy)(struct radeon_winsys *ws);

   struct radeon_info *(*query_info)(struct radeon_winsys *ws);

   uint64_t (*query_value)(struct radeon_winsys *ws, enum radeon_value_id value);

   bool (*read_registers)(struct radeon_winsys *ws, unsigned reg_offset, unsigned num_registers, uint32_t *out);

   bool (*query_gpuvm_fault)(struct radeon_winsys *ws, struct radv_winsys_gpuvm_fault_info *fault_info);

   /* Optional: a terminal failure already observed on the winsys's device. */
   bool (*device_is_lost)(struct radeon_winsys *ws);

   VkResult (*buffer_create)(struct radeon_winsys *ws, uint64_t size, unsigned alignment, enum radeon_bo_domain domain,
                             enum radeon_bo_flag flags, unsigned priority, uint64_t address, struct radv_image *image,
                             struct radeon_winsys_bo **out_bo);

   void (*buffer_destroy)(struct radeon_winsys *ws, struct radeon_winsys_bo *bo);

   /* Optional (BD-200): destroys a BO that work queued before this call can still use, and makes no wait
    * for that work. The winsys keeps the BO until the work retires. Where it is NULL, use buffer_destroy.
    * RADV_WINSYS_HAS_DESTROY_QUEUED tells the winsys host tests that this hook and cs_destroy_queued
    * exist. */
#define RADV_WINSYS_HAS_DESTROY_QUEUED 1
   void (*buffer_destroy_queued)(struct radeon_winsys *ws, struct radeon_winsys_bo *bo);

   void *(*buffer_map)(struct radeon_winsys *ws, struct radeon_winsys_bo *bo, bool use_fixed_addr, void *fixed_addr);

   VkResult (*buffer_from_ptr)(struct radeon_winsys *ws, void *pointer, uint64_t size, unsigned priority,
                               struct radeon_winsys_bo **out_bo);

   VkResult (*buffer_from_fd)(struct radeon_winsys *ws, int fd, unsigned priority, struct radeon_winsys_bo **out_bo,
                              uint64_t *alloc_size);

   VkResult (*buffer_from_handle)(struct radeon_winsys *ws, void *handle, unsigned priority,
                                  struct radeon_winsys_bo **out_bo, uint64_t *alloc_size);

   bool (*buffer_get_fd)(struct radeon_winsys *ws, struct radeon_winsys_bo *bo, int *fd);

   bool (*buffer_get_flags_from_fd)(struct radeon_winsys *ws, int fd, enum radeon_bo_domain *domains,
                                    enum radeon_bo_flag *flags);

   bool (*buffer_get_handle)(struct radeon_winsys *ws, struct radeon_winsys_bo *bo, void **handle);

   bool (*buffer_get_flags_from_handle)(struct radeon_winsys *ws, void *handle, enum radeon_bo_domain *domains,
                                        enum radeon_bo_flag *flags);

   void (*buffer_unmap)(struct radeon_winsys *ws, struct radeon_winsys_bo *bo, bool replace);

   void (*buffer_set_metadata)(struct radeon_winsys *ws, struct radeon_winsys_bo *bo, struct radeon_bo_metadata *md);
   void (*buffer_get_metadata)(struct radeon_winsys *ws, struct radeon_winsys_bo *bo, struct radeon_bo_metadata *md);

   /* Optional queued mapping transaction. When present, end(commit=true)
    * consumes the input waits on the GPU and orders later queue work after
    * mapping completion. end(false) discards the unsubmitted mapping list. */
   VkResult (*buffer_virtual_bind_begin)(struct radeon_winsys *ws, struct radeon_winsys_ctx *ctx,
                                        enum amd_ip_type ip_type);
   VkResult (*buffer_virtual_bind_end)(struct radeon_winsys *ws, struct radeon_winsys_ctx *ctx,
                                      enum amd_ip_type ip_type, uint32_t queue_index,
                                      uint32_t wait_count, const struct vk_sync_wait *waits, bool commit);

   VkResult (*buffer_virtual_bind)(struct radeon_winsys *ws, struct radeon_winsys_ctx *ctx, enum amd_ip_type ip_type,
                                   struct radeon_winsys_bo *parent, uint64_t offset, uint64_t size,
                                   struct radeon_winsys_bo *bo, uint64_t bo_offset);

   VkResult (*buffer_make_resident)(struct radeon_winsys *ws, struct radeon_winsys_bo *bo, bool resident);

   VkResult (*ctx_create)(struct radeon_winsys *ws, enum radeon_ctx_priority priority, struct radeon_winsys_ctx **ctx);
   void (*ctx_destroy)(struct radeon_winsys_ctx *ctx);

   bool (*ctx_wait_idle)(struct radeon_winsys_ctx *ctx, enum amd_ip_type amd_ip_type, int ring_index);

   int (*ctx_set_pstate)(struct radeon_winsys_ctx *ctx, uint32_t pstate, uint64_t timeout);

   enum radeon_bo_domain (*cs_domain)(const struct radeon_winsys *ws);

   struct ac_cmdbuf *(*cs_create)(struct radeon_winsys *ws, enum amd_ip_type amd_ip_type, bool is_secondary);

   void (*cs_destroy)(struct ac_cmdbuf *cs);

   /* Optional (BD-200): cs_destroy for a command stream that work queued before this call can still
    * read. The host memory goes now; the IB BOs go through buffer_destroy_queued. Where it is NULL, use
    * cs_destroy. */
   void (*cs_destroy_queued)(struct ac_cmdbuf *cs);

   void (*cs_reset)(struct ac_cmdbuf *cs);

   bool (*cs_chain)(struct ac_cmdbuf *cs, struct ac_cmdbuf *next_cs, bool pre_en);

   void (*cs_unchain)(struct ac_cmdbuf *cs);

   VkResult (*cs_finalize)(struct ac_cmdbuf *cs);

   void (*cs_grow)(struct ac_cmdbuf *cs, size_t min_size);

   void (*cs_set_last_cp_dma_header)(struct ac_cmdbuf *cs, uint32_t *ib_ptr);
   uint32_t *(*cs_get_last_cp_dma_header)(struct ac_cmdbuf *cs);

   VkResult (*cs_submit)(struct radeon_winsys_ctx *ctx, const struct radv_winsys_submit_info *submit,
                         uint32_t wait_count, const struct vk_sync_wait *waits, uint32_t signal_count,
                         const struct vk_sync_signal *signals);

   void (*cs_add_buffer)(struct ac_cmdbuf *cs, struct radeon_winsys_bo *bo);

   void (*cs_execute_secondary)(struct ac_cmdbuf *parent, struct ac_cmdbuf *child, bool allow_ib2);

   void (*cs_execute_ib)(struct ac_cmdbuf *cs, struct radeon_winsys_bo *bo, const uint64_t va, const uint32_t cdw,
                         const bool predicate);

   void (*cs_chain_dgc_ib)(struct ac_cmdbuf *cs, uint64_t va, uint32_t cdw, uint64_t trailer_va, const bool predicate);

   void (*cs_dump)(struct ac_cmdbuf *cs, FILE *file, const int *trace_ids, int trace_id_count,
                   enum radv_cs_dump_type type);
   
   void (*cs_get_cpu_addr)(void *cs, uint64_t va, struct ac_addr_info *addr_info);

   void (*cs_annotate)(struct ac_cmdbuf *cs, const char *marker);

   void (*cs_pad)(struct ac_cmdbuf *cs, unsigned leave_dw_space);

   void (*dump_bo_ranges)(struct radeon_winsys *ws, FILE *file);

   void (*dump_bo_log)(struct radeon_winsys *ws, FILE *file);

   bool (*bo_wait_for_idle)(struct radeon_winsys *ws, struct radeon_winsys_bo *bo);
   uint32_t (*get_wddm2_handle)(struct radeon_winsys *ws);
   const struct vk_sync_type *const *(*get_sync_types)(struct radeon_winsys *ws);

   int (*get_fd)(struct radeon_winsys *ws);

   struct util_sync_provider *(*get_sync_provider)(struct radeon_winsys *ws);

   VkResult (*copy_sync_payloads)(struct vk_device *device, uint32_t wait_count, const struct vk_sync_wait *waits,
                                  uint32_t signal_count, const struct vk_sync_signal *signals);

   int (*reserve_vmid)(struct radeon_winsys *ws);
   void (*unreserve_vmid)(struct radeon_winsys *ws);

   void (*init_wsi)(struct radeon_winsys *ws, struct wsi_device *wsi);

   /* When non-NULL and true, do not build the indirect gfx-init IB. The state is
    * emitted inline, the same stream as RADV_DEBUG=noibchaining. NULL means no. */
   VkResult (*buffer_from_hosted)(struct radeon_winsys *, void *, uint32_t, uint64_t, uint64_t, struct radeon_winsys_bo **);
   bool (*inline_gfx_preamble)(struct radeon_winsys *ws);

   /* BD-118. True when a D3D11/D3D12 resource that this stack shares is a linear surface whose
    * pitch and size the allocation carries (driver/contract/bc250_shared_surface.h, BD-075, and
    * the LB7A record radv_wddm2_bo_from_handle reads). The WDDM2 winsys sets it on the BC-250;
    * every other winsys leaves it false and nothing changes there.
    */
   bool shared_surfaces_are_linear;

   /* True when RADEON_DOMAIN_GDS allocations give the submission a real GDS partition, so a shader
    * may execute a DS instruction with the GDS bit (nir_gds_atomic_add_amd) and a COPY_DATA may read
    * GDS. The amdgpu winsys has it: the kernel programs GDS_VMID<n>_BASE/SIZE for the submission's
    * VMID from the GDS BO. Our WDDM winsys does not: RADEON_DOMAIN_GDS reaches no heap in
    * fill_alloc_heaps() and lands in GTT, and nothing in the WDDM stack programs a GDS partition
    * (driver/contract/bc250_umd_submit.h:109 "GDS and OA are a gap on WDDM").
    *
    * What that costs is the BD-119 hang: a submission whose shader performs a GDS access does not
    * retire, the CP parks in a partial flush and the fence times out. The most likely mechanism is a
    * GDS access into an unprogrammed partition that never returns its acknowledgement, so the wave
    * waits at s_waitcnt lgkmcnt forever; that step is an inference from the register state and from
    * upstream's own note that streamout hangs without GDS (radv_queue.c), not a measurement. Either
    * way the rule is the same: every GDS user must consult this flag, and it is false unless the
    * winsys sets it. */
   bool supports_gds;
};

static inline uint64_t
radv_buffer_get_va(const struct radeon_winsys_bo *bo)
{
   return bo->va;
}

static inline bool
radv_buffer_is_resident(const struct radeon_winsys_bo *bo)
{
   return bo->use_global_list || bo->is_local;
}

static inline void
radv_cs_add_buffer(struct radeon_winsys *ws, struct ac_cmdbuf *cs, struct radeon_winsys_bo *bo)
{
   if (radv_buffer_is_resident(bo))
      return;

   ws->cs_add_buffer(cs, bo);
}

static inline void *
radv_buffer_map(struct radeon_winsys *ws, struct radeon_winsys_bo *bo)
{
   return ws->buffer_map(ws, bo, false, NULL);
}

#endif /* RADV_RADEON_WINSYS_H */
