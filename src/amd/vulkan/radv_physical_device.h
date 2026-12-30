/*
 * Copyright © 2016 Red Hat.
 * Copyright © 2016 Bas Nieuwenhuizen
 *
 * based in part on anv driver which is:
 * Copyright © 2015 Intel Corporation
 *
 * SPDX-License-Identifier: MIT
 */
/* Changes for Nagi (amdgpu-wddm): Copyright (c) 2026 D-Ogi. PolyForm Noncommercial License 1.0.0, see NOTICE. */

#ifndef RADV_PHYSICAL_DEVICE_H
#define RADV_PHYSICAL_DEVICE_H

#include "ac_gpu_info.h"
#include "ac_perfcounter.h"

#include "ac_vcn_enc.h"
#include "radv_constants.h"
#include "radv_drirc.h"
#include "radv_instance.h"
#include "radv_queue.h"
#include "radv_radeon_winsys.h"
#include "wsi_common.h"

#include "compiler/shader_enums.h"
#include "nir_shader_compiler_options.h"

#include "vk_dx_adapter_info.h"
#include "vk_physical_device.h"
#include "vk_sync.h"
#include "vk_sync_timeline.h"

#ifndef _WIN32
#include <xf86drm.h>
#endif

typedef struct ac_drm_device ac_drm_device;

struct radv_binning_settings {
   unsigned context_states_per_bin;    /* allowed range: [1, 6] */
   unsigned persistent_states_per_bin; /* allowed range: [1, 32] */
   unsigned fpovs_per_batch;           /* allowed range: [0, 255], 0 = unlimited */
};

enum radv_video_enc_hw_ver {
   RADV_VIDEO_ENC_HW_1_2,
   RADV_VIDEO_ENC_HW_2,
   RADV_VIDEO_ENC_HW_3,
   RADV_VIDEO_ENC_HW_4,
   RADV_VIDEO_ENC_HW_5,
};

/**
 * Description of the various HiZ workarounds for GFX12.
 *
 * - disabled: None of the HiZ/HiS workarounds are enabled. This is very risky and should only be
 *   used when we guarantee no issues. Performance is optimal.
 *
 * - partial: Emit BOTTOM_OF_PIPE_TS events after every draw to mitigate the issue. This is
 *   potentially risky because it doesn't mitigate the issue complety but it helps in most cases.
 *   Performance should be mostly optimal.
 *
 * - full: Disable HiZ/HiS at draw time when required to prevent the issue to happen. This solution
 *   should be completely safe but it might decrease performance in some cases.
 *
 * - full_rez: Disable HiZ/HiS like full and force the fragment Z-order to early-Z-then-ReZ to recover
 *   some of the early-Z rejection lost by disabling HiZ.
 */
enum radv_gfx12_hiz_wa {
   RADV_GFX12_HIZ_WA_DISABLED,
   RADV_GFX12_HIZ_WA_PARTIAL,
   RADV_GFX12_HIZ_WA_FULL,
   RADV_GFX12_HIZ_WA_FULL_REZ,
};

enum radv_drm_device_type {
   RADV_DRM_DEVICE_AMDGPU,
   RADV_DRM_DEVICE_AMDGPU_VPIPE,
   RADV_DRM_DEVICE_VIRTIO,
};

struct radv_physical_device {
   struct vk_physical_device vk;

   struct vk_dx_adapter_info wddm2_adapter;
   struct radeon_winsys *ws;
   struct radeon_info info;
   char name[VK_MAX_PHYSICAL_DEVICE_NAME_SIZE];
   char marketing_name[VK_MAX_PHYSICAL_DEVICE_NAME_SIZE];
   uint8_t driver_uuid[VK_UUID_SIZE];
   uint8_t device_uuid[VK_UUID_SIZE];
   uint8_t cache_uuid[VK_UUID_SIZE];
   uint8_t optimal_tiling_layout_uuid[VK_UUID_SIZE];

   struct disk_cache *disk_cache_meta;

   struct ac_addrlib *addrlib;

   int wsi_master_fd;
   int wsi_syncobj_fd;
   struct wsi_device wsi_device;

   /* Whether DCC should be enabled for MSAA textures. */
   bool dcc_msaa_allowed;

   /* Whether to enable FMASK compression for MSAA textures (GFX6-GFX10.3) */
   bool use_fmask;

   /* Whether to use space for 2 descriptors for sampled image descriptors, even when fmask is disabled. */
   bool force_64_byte_sampled_image;

   /* Whether to enable HTILE compression for depth/stencil images. */
   bool use_hiz;

   /* GFX12 HiZ workaround behavior. */
   enum radv_gfx12_hiz_wa gfx12_hiz_wa;

   /* Whether to enable NGG. */
   bool use_ngg;

   /* DirectMesh capability; WDDM admission remains restricted to BC-250 (GFX1013). */
   bool bc250_native_mesh;
   bool bc250_native_task; /* Experimental native TASK capability; submission separately gated. */
   bool bc250_hybrid_task;
   bool bc250_expose_dgc;
   /* VK_KHR_fragment_shader_barycentric on GFX1013 (vertex order recovered in
    * the fragment shader, radv_nir_bc250_lower_bary_rotation); off with
    * RADV_BC250_NO_BARYCENTRICS=1. */
   bool bc250_barycentrics;
   /* GFX1013, off by default (RADV_BC250_VRS_NOOP=1 enables it): VK_KHR_fragment_shading_rate is
    * exposed (pipeline, primitive and attachment rates) but every fragment is shaded at 1x1.
    * GFX10.1 has no VRS hardware: no VRS register or HTILE VRS field is ever written, shading
    * rate outputs are stripped and shading rate reads return 0 (radv_nir_bc250_vrs_noop). */
   bool bc250_vrs_noop;
   /* GFX1013 software VRS Tier 1 (RADV_BC250_SW_VRS, on by default on CHIP_GFX1013 when !use_llvm
    * and !bc250_vrs_noop): exposes pipelineFragmentShadingRate only ({1x1, 1x2, 2x1, 2x2} up to
    * 4x MSAA) via radv_nir_lower_sw_vrs inside hardware 2x2 quads. */
   bool bc250_sw_vrs;
   /* GFX1013 software VRS Tier 2 (RADV_BC250_SW_VRS_TIER2, on by default on CHIP_GFX1013
    * when bc250_sw_vrs is enabled; lab-flavour opt-out via RADV_BC250_SW_VRS_TIER2=0):
    * exposes per-primitive and attachment shading rates and SV_Coverage. */
   bool bc250_sw_vrs_tier2;
   /* RADV_BC250_EXPOSE_FAST_BINDING (opt-in): VK_EXT_descriptor_buffer stays exposed
    * with hybrid Task, and the BC250 Mesh/Task pipeline paths accept descriptor
    * buffer pipelines (radv_bc250_prepare_task). */
   bool bc250_fast_binding;

   /* Whether to enable NGG culling. */
   bool use_ngg_culling;

   /* Whether to emulate the number of primitives generated by GS. */
   bool emulate_ngg_gs_query_pipeline_stat;

   /* Whether to emulate mesh/task shader queries. */
   bool emulate_mesh_shader_queries;

   /* Whether to inline the compute dispatch size in user sgprs. */
   bool load_grid_size_from_user_sgpr;

   /* Number of threads per wave. */
   uint8_t ps_wave_size;
   uint8_t cs_wave_size;
   uint8_t ge_wave_size;
   uint8_t rt_wave_size;

   /* Whether to use the LLVM compiler backend */
   bool use_llvm;

   /* Whether to emulate ETC2 image support on HW without support. */
   bool emulate_etc2;

   /* Whether to emulate ASTC image support on HW without support. */
   bool emulate_astc;

   VkPhysicalDeviceMemoryProperties memory_properties;
   enum radeon_bo_domain memory_domains[VK_MAX_MEMORY_TYPES];
   enum radeon_bo_flag memory_flags[VK_MAX_MEMORY_TYPES];
   unsigned heaps;

   /* Bitmask of memory types that use the 32-bit address space. */
   uint32_t memory_types_32bit;

   /* Bitmask of memory types that are host-visible. */
   uint32_t memory_types_host_visible;

   /* Bitmask of memory types that are protected. */
   uint32_t memory_types_protected;

   /* Bitmask of memory types that are device coherent. */
   uint32_t memory_types_device_coherent;

#ifndef _WIN32
   int available_nodes;
   drmPciBusInfo bus_info;

   dev_t primary_devid;
   dev_t render_devid;
#endif

   enum radv_queue_family vk_queue_to_radv[RADV_MAX_QUEUE_FAMILIES];
   uint32_t num_queues;

   /* Mask of supported global queue priorities. */
   uint32_t global_priority_mask;

   uint32_t gs_table_depth;

   struct ac_task_info task_info;

   struct radv_binning_settings binning_settings;

   /* Performance counters. */
   struct ac_perfcounters ac_perfcounters;

   uint32_t num_perfcounters;
   struct radv_perfcounter_desc *perfcounters;

   enum amd_ip_type vid_decode_ip;
   rvcn_enc_cmd_t vcn_enc_cmds;
   enum radv_video_enc_hw_ver enc_hw_ver;
   uint32_t encoder_interface_version;
   bool video_encode_enabled;
   bool video_decode_enabled;

   uint32_t tess_distribution_mode;

   struct {
      struct {
         uint32_t width;
         uint32_t height;
         uint32_t depth;
      } max_dims;

      uint32_t max_array_layers;
   } image_props;

   struct vk_sync_type syncobj_sync_type;
   struct vk_sync_timeline_type emulated_timeline_sync_type;
   const struct vk_sync_type *sync_types[3];

   /* Type of DRM device. */
   enum radv_drm_device_type drm_device_type;

   /* Cached device used to query heap info. */
   simple_mtx_t drm_device_mtx;
   ac_drm_device *drm_device;

   struct radv_drirc drirc;
};

VK_DEFINE_HANDLE_CASTS(radv_physical_device, vk.base, VkPhysicalDevice, VK_OBJECT_TYPE_PHYSICAL_DEVICE)

bool radv_sparse_enabled(const struct radv_physical_device *pdev);

/* GENERAL queues of a hosted instance whose queues the embedder binds
 * (draft): the engine's internal queue plus application queues. 64 is
 * the most that vkd3d-proton takes of one family in its inline queue mode.
 * With the compute family hidden (node 2 closed), the D3D12 compute and copy
 * queues are GENERAL queues too. Each bound queue holds one WDDM context, two
 * monitored fences and at most BC250_GATHER_SLOTS gather BOs, so this also
 * bounds those per device; none of them exists before the bind, and bc250kmd
 * takes any number of contexts on node 0.
 */
#define RADV_BC250_BOUND_GENERAL_QUEUES 64

/* COMPUTE queues of a bound instance, when the compute family exists: the
 * D3D12 compute and copy queues of one device. Each has its own node 2
 * context, with the same objects per queue as a GENERAL one. bc250kmd takes
 * any number of contexts on node 2; they share its one MEC queue. 64 is the
 * most that vkd3d-proton takes of one family in its inline queue mode, and a
 * queue holds no kernel object before its bind. */
#define RADV_BC250_BOUND_COMPUTE_QUEUES 64

bool radv_bound_queues_enabled(const struct radv_physical_device *pdev);

uint32_t radv_general_queue_count(const struct radv_physical_device *pdev);

bool radv_msrtss_enabled(const struct radv_physical_device *pdev);

static inline struct radv_instance *
radv_physical_device_instance(const struct radv_physical_device *pdev)
{
   return (struct radv_instance *)pdev->vk.instance;
}

static inline bool
radv_dedicated_sparse_queue_enabled(const struct radv_physical_device *pdev)
{
   /* Dedicated sparse queue requires VK_QUEUE_SUBMIT_MODE_THREADED, which is incompatible with
    * VK_DEVICE_TIMELINE_MODE_EMULATED. */
   return pdev->info.has_timeline_syncobj && radv_sparse_enabled(pdev);
}

/* Upstream replaces a custom border color by transparent black in task, compute and RT shaders on the
 * compute queue: TA_CS_BC_BASE_ADDR has one copy for all MEC queues, so parallel compute queues of other
 * processes overwrite the palette address. The BC-250 WDDM kernel driver gives user mode one MEC queue
 * (WDDM node 2). It runs one DMA buffer at a time, each to its end (DMA buffer boundary preemption), and
 * each RADV submission starts with the preamble that writes the address of its own palette. The compute
 * queue preamble then waits for the earlier dispatches of the queue before that write
 * (ac_preamble_state::cs_idle_before_border_color), so no job samples through the palette address of
 * another job. D3D12 requires the custom border color on every queue type.
 */
static inline bool
radv_custom_border_on_compute_queue(const struct radv_physical_device *pdev)
{
   return pdev->drirc.features.enable_custom_border_on_compute_queue || pdev->info.has_bc250_compute_node;
}

static inline bool
radv_has_shader_buffer_float_minmax(const struct radv_physical_device *pdev, unsigned bitsize)
{
   return (pdev->info.gfx_level <= GFX7 && !pdev->use_llvm) || pdev->info.gfx_level == GFX10 ||
          pdev->info.gfx_level == GFX10_3 || (pdev->info.gfx_level >= GFX11 && bitsize == 32);
}

static inline bool
radv_use_vm_pad_1page(const struct radv_physical_device *pdev)
{
   const struct radv_instance *instance = radv_physical_device_instance(pdev);

   return (pdev->info.compiler_info.has_smem_oob_access_bug && !RADV_DEBUG(instance, NO_SMEM_MITIGATION)) ||
          pdev->info.has_smem_partial_oob_access_bug;
}

static inline bool
radv_has_pops(const struct radv_physical_device *pdev)
{
   return pdev->info.gfx_level >= GFX9 && !pdev->use_llvm;
}

static inline bool
radv_has_uvd(struct radv_physical_device *pdev)
{
   return pdev->info.ip[AMD_IP_UVD].num_queues > 0;
}

static inline enum radv_queue_family
vk_queue_to_radv(const struct radv_physical_device *pdev, int queue_family_index)
{
   if (queue_family_index == VK_QUEUE_FAMILY_EXTERNAL || queue_family_index == VK_QUEUE_FAMILY_FOREIGN_EXT)
      return RADV_QUEUE_FOREIGN;
   if (queue_family_index == VK_QUEUE_FAMILY_IGNORED)
      return RADV_QUEUE_IGNORED;

   assert(queue_family_index < RADV_MAX_QUEUE_FAMILIES);
   return pdev->vk_queue_to_radv[queue_family_index];
}

bool radv_host_image_copy_enabled(const struct radv_physical_device *pdev);

bool radv_enable_rt(const struct radv_physical_device *pdev);

bool radv_emulate_rt(const struct radv_physical_device *pdev);

bool radv_use_bvh8(const struct radv_physical_device *pdev);

bool radv_is_dcc_disabled(const struct radv_physical_device *pdev);

VkResult create_drm_physical_device(struct vk_instance *vk_instance, struct _drmDevice *device,
                                    struct vk_physical_device **out);

VkResult create_dx_physical_device(struct vk_instance *vk_instance,
                                   const struct vk_dx_adapter_info *adapter,
                                   void *unk_adapter,
                                   struct vk_physical_device **out);

void radv_physical_device_destroy(struct vk_physical_device *vk_pdev);

void radv_physical_device_get_supported_extensions(const struct radv_physical_device *pdev,
                                                   struct vk_device_extension_table *out_ext);

void radv_physical_device_get_features(const struct radv_physical_device *pdev, struct vk_features *features);

void radv_physical_device_get_properties(struct radv_physical_device *pdev);

void radv_bc250_init_vrs_mode(struct radv_physical_device *pdev);

bool radv_graphics_queue_enabled(const struct radv_physical_device *pdev);

bool radv_emulated_graphics_queue_enabled(const struct radv_physical_device *pdev);

bool radv_transfer_queue_enabled(const struct radv_physical_device *pdev);

bool radv_compute_queue_enabled(const struct radv_physical_device *pdev);

bool radv_spm_trace_enabled(const struct radv_physical_device *pdev);

bool radv_tmz_enabled(const struct radv_physical_device *pdev);

bool radv_is_rt_wave64_enabled(const struct radv_physical_device *pdev);

static inline uint32_t
radv_get_sampled_image_desc_size(const struct radv_physical_device *pdev)
{
   /* Main descriptor + FMASK desccriptor if needed. */
   return 32 + (pdev->use_fmask || pdev->force_64_byte_sampled_image ? 32 : 0);
}

static inline uint32_t
radv_get_texel_buffer_desc_size(const struct radv_physical_device *pdev)
{
   return pdev->info.gfx_level >= GFX13 ? RADV_TEXEL_BUFFER_DESC_SIZE_GFX13 : RADV_BUFFER_DESC_SIZE;
}

static inline uint32_t
radv_get_combined_image_sampler_desc_size(const struct radv_physical_device *pdev)
{
   const uint32_t image_desc_size = radv_get_sampled_image_desc_size(pdev);

   return align(image_desc_size + RADV_SAMPLER_DESC_SIZE, 32);
}

static inline uint32_t
radv_get_combined_image_sampler_offset(const struct radv_physical_device *pdev)
{
   return radv_get_combined_image_sampler_desc_size(pdev) - RADV_SAMPLER_DESC_SIZE;
}

static inline bool
radv_supports_transform_feedback(enum amd_gfx_level gfx_level, bool supports_gds)
{
   /* GFX11 streamout uses NGG ds_ordered_count, which requires GDS OA VMID allocation.
    * Without GDS support, executing ds_ordered_count hangs the GPU permanently. */
   return !(gfx_level >= GFX11 && gfx_level < GFX12 && !supports_gds);
}

static inline bool
radv_use_shader_query_buf(const struct radv_physical_device *pdev)
{
   return pdev->info.gfx_level >= GFX11 || (pdev->info.gfx_level >= GFX10 && !pdev->ws->supports_gds);
}

static inline bool
radv_physical_device_supports_conditional_loop(const struct radv_physical_device *pdev)
{
   return pdev->info.gfx_level >= GFX10 && pdev->ws != NULL && pdev->ws->cs_begin_conditional_loop != NULL &&
          pdev->ws->cs_end_conditional_loop != NULL;
}

static inline bool
radv_use_ngg_culling_for_info(bool use_ngg, const struct radeon_info *info,
                              bool perftest_nggc, bool debug_no_nggc)
{
   return use_ngg &&
          (info->gfx_level == GFX10 ||
           (info->gfx_level == GFX10_3 && info->family != CHIP_RAPHAEL_MENDOCINO) ||
           (info->gfx_level == GFX11 && info->max_render_backends >= 2) ||
           perftest_nggc) &&
          !debug_no_nggc;
}

#endif /* RADV_PHYSICAL_DEVICE_H */
