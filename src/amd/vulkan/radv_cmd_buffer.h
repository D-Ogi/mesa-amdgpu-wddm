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

#ifndef RADV_CMD_BUFFER_H
#define RADV_CMD_BUFFER_H

#include "ac_barrier.h"
#include "ac_cmdbuf.h"
#include "ac_vcn.h"
#include "ac_nir_meta.h" /* bc250: ac_cs_clear_copy_buffer_key, the fill/copy cache key below */

#include "vk_command_buffer.h"

#include "radv_device.h"
#include "radv_image_view.h"
#include "radv_physical_device.h"
#include "radv_pipeline_graphics.h"
#include "radv_predicated_transfers.h"
#include "radv_video.h"

extern const struct vk_command_buffer_ops radv_cmd_buffer_ops;

enum radv_dynamic_state_bits {
   RADV_DYNAMIC_VIEWPORT,
   RADV_DYNAMIC_SCISSOR,
   RADV_DYNAMIC_LINE_WIDTH,
   RADV_DYNAMIC_DEPTH_BIAS,
   RADV_DYNAMIC_BLEND_CONSTANTS,
   RADV_DYNAMIC_DEPTH_BOUNDS,
   RADV_DYNAMIC_STENCIL_COMPARE_MASK,
   RADV_DYNAMIC_STENCIL_WRITE_MASK,
   RADV_DYNAMIC_STENCIL_REFERENCE,
   RADV_DYNAMIC_DISCARD_RECTANGLE,
   RADV_DYNAMIC_SAMPLE_LOCATIONS,
   RADV_DYNAMIC_LINE_STIPPLE,
   RADV_DYNAMIC_CULL_MODE,
   RADV_DYNAMIC_FRONT_FACE,
   RADV_DYNAMIC_PRIMITIVE_TOPOLOGY,
   RADV_DYNAMIC_DEPTH_TEST_ENABLE,
   RADV_DYNAMIC_DEPTH_WRITE_ENABLE,
   RADV_DYNAMIC_DEPTH_COMPARE_OP,
   RADV_DYNAMIC_DEPTH_BOUNDS_TEST_ENABLE,
   RADV_DYNAMIC_STENCIL_TEST_ENABLE,
   RADV_DYNAMIC_STENCIL_OP,
   RADV_DYNAMIC_VERTEX_INPUT_BINDING_STRIDE,
   RADV_DYNAMIC_FRAGMENT_SHADING_RATE,
   RADV_DYNAMIC_PATCH_CONTROL_POINTS,
   RADV_DYNAMIC_RASTERIZER_DISCARD_ENABLE,
   RADV_DYNAMIC_DEPTH_BIAS_ENABLE,
   RADV_DYNAMIC_LOGIC_OP,
   RADV_DYNAMIC_PRIMITIVE_RESTART_ENABLE,
   RADV_DYNAMIC_COLOR_WRITE_ENABLE,
   RADV_DYNAMIC_VERTEX_INPUT,
   RADV_DYNAMIC_POLYGON_MODE,
   RADV_DYNAMIC_TESS_DOMAIN_ORIGIN,
   RADV_DYNAMIC_LOGIC_OP_ENABLE,
   RADV_DYNAMIC_LINE_STIPPLE_ENABLE,
   RADV_DYNAMIC_ALPHA_TO_COVERAGE_ENABLE,
   RADV_DYNAMIC_SAMPLE_MASK,
   RADV_DYNAMIC_DEPTH_CLIP_ENABLE,
   RADV_DYNAMIC_CONSERVATIVE_RAST_MODE,
   RADV_DYNAMIC_DEPTH_CLIP_NEGATIVE_ONE_TO_ONE,
   RADV_DYNAMIC_PROVOKING_VERTEX_MODE,
   RADV_DYNAMIC_DEPTH_CLAMP_ENABLE,
   RADV_DYNAMIC_COLOR_WRITE_MASK,
   RADV_DYNAMIC_COLOR_BLEND_ENABLE,
   RADV_DYNAMIC_RASTERIZATION_SAMPLES,
   RADV_DYNAMIC_LINE_RASTERIZATION_MODE,
   RADV_DYNAMIC_COLOR_BLEND_EQUATION,
   RADV_DYNAMIC_DISCARD_RECTANGLE_ENABLE,
   RADV_DYNAMIC_DISCARD_RECTANGLE_MODE,
   RADV_DYNAMIC_ATTACHMENT_FEEDBACK_LOOP_ENABLE,
   RADV_DYNAMIC_SAMPLE_LOCATIONS_ENABLE,
   RADV_DYNAMIC_ALPHA_TO_ONE_ENABLE,
   RADV_DYNAMIC_COLOR_ATTACHMENT_MAP,
   RADV_DYNAMIC_INPUT_ATTACHMENT_MAP,
   RADV_DYNAMIC_DEPTH_CLAMP_RANGE,
   RADV_DYNAMIC_VIEWPORT_WITH_COUNT,
   RADV_DYNAMIC_SCISSOR_WITH_COUNT,
   RADV_DYNAMIC_COUNT,
};

#define RADV_DYNAMIC(state) (1ull << RADV_DYNAMIC_##state)
#define RADV_DYNAMIC_ALL    ((1ull << RADV_DYNAMIC_COUNT) - 1)

enum radv_cmd_dirty_bits {
   RADV_CMD_DIRTY_GRAPHICS_PIPELINE,
   RADV_CMD_DIRTY_COMPUTE_PIPELINE,
   RADV_CMD_DIRTY_RAY_TRACING_PIPELINE,
   RADV_CMD_DIRTY_INDEX_BUFFER,
   RADV_CMD_DIRTY_VERTEX_BUFFER,
   RADV_CMD_DIRTY_STREAMOUT_BUFFER,
   RADV_CMD_DIRTY_GUARDBAND,
   RADV_CMD_DIRTY_RBPLUS,
   RADV_CMD_DIRTY_OCCLUSION_QUERY,
   RADV_CMD_DIRTY_DB_SHADER_CONTROL,
   RADV_CMD_DIRTY_STREAMOUT_ENABLE,
   RADV_CMD_DIRTY_GRAPHICS_SHADERS,
   RADV_CMD_DIRTY_FRAGMENT_OUTPUT,
   RADV_CMD_DIRTY_PS_STATE,
   RADV_CMD_DIRTY_NGG_STATE,
   RADV_CMD_DIRTY_TASK_STATE,
   RADV_CMD_DIRTY_DEPTH_STENCIL_STATE,
   RADV_CMD_DIRTY_RASTER_STATE,
   RADV_CMD_DIRTY_MSAA_STATE,
   RADV_CMD_DIRTY_CLIP_RECTS_STATE,
   RADV_CMD_DIRTY_TCS_TES_STATE,
   RADV_CMD_DIRTY_CB_RENDER_STATE,
   RADV_CMD_DIRTY_VIEWPORT_STATE,
   RADV_CMD_DIRTY_BINNING_STATE,
   RADV_CMD_DIRTY_FSR_STATE,
   RADV_CMD_DIRTY_RAST_SAMPLES_STATE,
   RADV_CMD_DIRTY_DEPTH_BIAS_STATE,
   RADV_CMD_DIRTY_VS_PROLOG_STATE,
   RADV_CMD_DIRTY_BLEND_CONSTANTS_STATE,
   RADV_CMD_DIRTY_SAMPLE_LOCATIONS_STATE,
   RADV_CMD_DIRTY_SCISSOR_STATE,
   RADV_CMD_DIRTY_TESS_DOMAIN_ORIGIN_STATE,
   RADV_CMD_DIRTY_LS_HS_CONFIG,
   RADV_CMD_DIRTY_VGT_PRIM_STATE,
   RADV_CMD_DIRTY_FORCE_VRS_STATE,
   RADV_CMD_DIRTY_NGGC_VIEWPORT,
   RADV_CMD_DIRTY_NGGC_SETTINGS,
   RADV_CMD_DIRTY_PS_EPILOG_SHADER,
   RADV_CMD_DIRTY_PS_EPILOG_STATE,
   RADV_CMD_DIRTY_GFX12_HIZ_WA_STATE,
   RADV_CMD_DIRTY_OVERRIDE_VRS_STATE,
   RADV_CMD_DIRTY_MSRTSS_INPUT_ATT,
   RADV_CMD_DIRTY_COUNT,
};

#define RADV_CMD_DIRTY(state)       (1ull << RADV_CMD_DIRTY_##state)
#define RADV_CMD_DIRTY_ALL          ((1ull << RADV_CMD_DIRTY_COUNT) - 1)
#define RADV_CMD_DIRTY_SHADER_QUERY (RADV_CMD_DIRTY(NGG_STATE) | RADV_CMD_DIRTY(TASK_STATE) | RADV_CMD_DIRTY(PS_STATE))

enum radv_linear_suballocator {
   RADV_SUBALLOCATOR_VRAM,
   RADV_SUBALLOCATOR_CPU_UPLOAD,

   RADV_NUM_LINEAR_SUBALLOCATORS,
};

struct radv_streamout_binding {
   uint64_t va;
   VkDeviceSize size;
};

struct radv_streamout_state {
   /* Buffer bindings. */
   struct radv_streamout_binding bindings[MAX_SO_BUFFERS];

   /* Mask of bound streamout buffers. */
   uint8_t enabled_mask;

   /* State of VGT_STRMOUT_BUFFER_(CONFIG|END) */
   uint32_t hw_enabled_mask;

   /* State of VGT_STRMOUT_(CONFIG|EN) */
   bool streamout_enabled;

   /* VA of the streamout state (GFX12+). */
   uint64_t state_va;

   /* Whether streamout is suspended for internal driver operations. */
   bool suspended;
};

/**
 * Attachment state when recording a renderpass instance.
 *
 * The clear value is valid only if there exists a pending clear.
 */
struct radv_attachment {
   VkFormat format;
   struct radv_image_view *iview;
   VkRenderingAttachmentFlagsKHR flags;
   VkImageLayout layout;
   VkImageLayout stencil_layout;

   union {
      struct radv_color_buffer_info cb;
      struct radv_ds_buffer_info ds;
   };

   struct radv_image_view *resolve_iview;
   VkResolveModeFlagBits resolve_mode;
   VkResolveModeFlagBits stencil_resolve_mode;
   VkImageLayout resolve_layout;
   VkImageLayout stencil_resolve_layout;

   /* iview is an MSRTSS transient image that is rendered to. */
   bool msrtss;

   /* The internal multisampled image of VK_EXT_multisampled_render_to_single_sampled is only resolved
    * when the store op is VK_ATTACHMENT_STORE_OP_STORE.
    */
   bool skip_msrtss_resolve; /* Color or depth. */
   bool skip_msrtss_stencil_resolve;
};

struct radv_rendering_state {
   bool active;
   bool has_image_views;
   VkRenderingFlags flags;
   VkRect2D area;
   uint32_t layer_count;
   uint32_t view_mask;
   uint32_t color_samples;
   uint32_t ds_samples;
   uint32_t max_samples;
   struct radv_sample_locations_state sample_locations;
   uint32_t color_att_count;
   struct radv_attachment color_att[MAX_RTS];
   struct radv_attachment ds_att;
   VkImageAspectFlags ds_att_aspects;
   bool gfx12_has_hiz;
   struct radv_attachment vrs_att;
   VkExtent2D vrs_texel_size;
};

struct radv_push_descriptor_set {
   struct radv_descriptor_set_header set;
   uint32_t capacity;
};

struct radv_descriptor_state {
   struct radv_descriptor_set *sets[MAX_SETS];
   uint32_t dirty;
   uint32_t valid;
   struct radv_push_descriptor_set push_set;
   uint32_t dynamic_buffers[4 * MAX_DYNAMIC_BUFFERS];
   uint32_t dynamic_offset_count;
   bool need_dynamic_descriptors_offset_addr;
   uint32_t dynamic_descriptors_offsets[MAX_SETS];
   bool dirty_dynamic;
   uint64_t descriptor_buffers[MAX_SETS];
   bool need_indirect_descriptors;
   uint64_t indirect_descriptor_sets_va;

   uint8_t dirty_heaps;
   uint8_t valid_heaps;
};

struct radv_push_constant_state {
   uint32_t size;
   bool need_upload;
};

enum radv_depth_clamp_mode {
   RADV_DEPTH_CLAMP_MODE_VIEWPORT = 0,     /* Clamp to the viewport min/max depth bounds */
   RADV_DEPTH_CLAMP_MODE_USER_DEFINED = 1, /* Range set using VK_EXT_depth_clamp_control */
   RADV_DEPTH_CLAMP_MODE_DISABLED = 2,     /* Disable depth clamping */
};

struct radv_meta_saved_descriptor_state {
   struct radv_descriptor_set *old_descriptor_set0;
   bool old_descriptor_set0_valid;
   uint64_t old_descriptor_buffer0;
   uint8_t old_descriptor_heaps_dirty;
};

struct radv_meta_saved_state {
   uint32_t flags;

   struct radv_meta_saved_descriptor_state graphics_descriptors;
   struct radv_meta_saved_descriptor_state compute_descriptors;

   uint64_t old_descriptor_buffer_addr0;

   struct radv_graphics_pipeline *old_graphics_pipeline;
   struct radv_compute_pipeline *old_compute_pipeline;
   struct radv_dynamic_state dynamic;

   struct radv_shader_object *old_shader_objs[MESA_VULKAN_SHADER_STAGES];

   char push_constants[MAX_PUSH_CONSTANTS_SIZE];

   unsigned active_emulated_pipeline_queries;
   unsigned active_emulated_prims_gen_queries;
   unsigned active_emulated_prims_xfb_queries;
   unsigned active_occlusion_queries;

   bool inside_meta_op;
};

struct radv_vertex_binding {
   uint64_t addr;
   VkDeviceSize size;
};

struct radv_vertex_buffer_state {
   struct radv_vertex_binding bindings[MAX_VBS];
   uint32_t bound_mask;
};

struct radv_index_buffer_state {
   uint64_t va;
   uint32_t index_type;
   uint32_t index_size;
   uint32_t max_index_count;
};

struct radv_cond_render_state {
   uint64_t user_va;         /* User predication VA. */
   uint64_t emulated_va;     /* Emulated VA if no 32-bit predication support. */
   uint64_t mec_inv_pred_va; /* For inverted predication when using MEC. */
   int8_t type;              /* -1: disabled, 0: normal, 1: inverted */
   uint8_t op;               /* 32-bit or 64-bit predicate value */
   bool enabled;
   bool enabled_save;
   bool predicate_transfers;  /* Opt-in contract: predicate transfer/resolve commands. */
   bool mec_inv_pred_emitted; /* To ensure we don't have to repeat inverting the VA. */
   uint8_t suspend_count;     /* Suspend/resume can be nested (meta ops inside barriers). */
};

struct radv_cmd_state {
   uint64_t bc250_pgp_view_va;
   uint32_t bc250_pgp_view_stages;
   uint64_t dirty;
   uint64_t dirty_dynamic;

   VkShaderStageFlags active_stages;
   /* bc250: the stages of shader_objs that are not NULL, next to the state every bind reads, so that a pipeline bind
    * without shader objects skips the walk over them. */
   VkShaderStageFlags shader_obj_stages;
   struct radv_shader *shaders[MESA_VULKAN_SHADER_STAGES];
   struct radv_shader_object *shader_objs[MESA_VULKAN_SHADER_STAGES];

   uint32_t prefetch_L2_mask;

   struct radv_graphics_pipeline *graphics_pipeline;
   struct radv_shader_part *emitted_vs_prolog;
   struct radv_shader *gs_copy_shader;
   struct radv_shader *last_vgt_shader;
   struct radv_shader *emitted_ps;
   struct radv_shader_part *ps_epilog;

   struct radv_compute_pipeline *compute_pipeline;

   struct radv_ray_tracing_pipeline *rt_pipeline;
   struct radv_shader *rt_prolog;
   uint32_t rt_stack_size;

   /* True once an application draw, dispatch, ray-trace, DGC or secondary with one was recorded
    * in this command buffer (BD-613: guards src-side shader-write image barriers). */
   bool has_draw_or_dispatch;

   struct radv_dynamic_state dynamic;
   struct radv_streamout_state streamout;
   struct radv_vertex_buffer_state vertex_buffer;
   /* bc250: the vertex shader whose vertex buffer descriptors this recording uploaded last, at vb_desc_va, while
    * the vertex buffers, their strides and the vertex input are those they were written from: a change to any of
    * those clears vb_desc_vs (radv_vb_desc_invalidate), as does the memset of this state. A new bind of the same
    * vertex shader then points it at the same descriptors (radv_flush_vertex_descriptors). */
   const struct radv_shader *vb_desc_vs;
   uint64_t vb_desc_va;
   struct radv_index_buffer_state index_buffer;
   struct radv_cond_render_state cond_render;

   struct {
      bool active;
      uint64_t trailer_va;
      uint32_t trailer_cdw;
      uint64_t loop_va;
      uint32_t loop_chunk_idx;
      uint32_t *init_exit_va_lo;
      uint32_t *init_exit_va_hi;
      uint32_t *init_exit_sz;
   } conditional_loop;
   struct radv_rendering_state render;
   struct radv_meta_saved_state meta;

   enum ac_barrier_flags flush_bits;

   /* Flush bits required to wait for pending EOP timestamps. */
   enum ac_barrier_flags pending_timestamp_flush_bits;

   /* Flush bits required to wait for pending queries. */
   enum ac_barrier_flags pending_query_flush_bits;

   /* Earliest PWS acquire point required by the currently pending flush_bits*/
   enum ac_pws_acquire_point pws_acquire_point;
   unsigned active_occlusion_queries;
   bool perfect_occlusion_queries_enabled;
   unsigned active_pipeline_queries;
   unsigned active_emulated_pipeline_queries;
   unsigned active_pipeline_ace_queries; /* Task shader invocations query */
   unsigned active_prims_gen_queries;
   unsigned active_prims_xfb_queries;
   unsigned active_emulated_prims_gen_queries;
   unsigned active_emulated_prims_xfb_queries;
   uint32_t external_query_suspend_depth;
   uint32_t external_saved_emulated_pipeline_queries;
   bool external_query_suspended_hw;

   uint32_t primitive_restart_index;

   /* Whether CP DMA is busy/idle. */
   bool dma_is_busy;
   bool cp_dma_realignment_is_busy;

   /* Whether any images that are not L2 coherent are dirty from the CB. */
   bool rb_noncoherent_dirty;

   /* bc250: the barrier tracking of radv_barrier_track. rb_misaligned_dirty: the CB or DB may have written
    * an attachment that is not L2 coherent since the last flush of CB, DB and L2 together (cleared only by
    * such a flush, unlike rb_noncoherent_dirty). xfer_cb_inv and xfer_db_inv: the CB or DB may hold lines
    * that a transfer write made stale or that a transfer wrote, so a barrier without an image whose source
    * has transfer writes still flushes and invalidates it. xfer_eop_pending: a buffer marker may have been
    * written at the end of the pipe (a transfer write) after the last flush that waited there. xfer_l2_inv:
    * a CP write that bypasses GL2 (radv_update_memory_cp, vkCmdWriteMarkerToMemoryAMD, or
    * radv_bc250_cmd_write_rtas_tools_visualization_size) wrote to DRAM since the last L2 invalidation
    * (after any pending EOP write), so a subsequent barrier without an image, command-buffer end,
    * or secondary-execution boundary must still invalidate L2. */
   bool rb_misaligned_dirty;
   bool xfer_cb_inv;
   bool xfer_db_inv;
   bool xfer_eop_pending;
   bool xfer_l2_inv;

   /* Inheritance info. */
   VkQueryPipelineStatisticFlags inherited_pipeline_statistics;
   bool inherited_occlusion_queries;
   VkQueryControlFlags inherited_query_control_flags;

   uint8_t cb_mip[MAX_RTS];
   uint8_t ds_mip;

   /* Whether DRAW_{INDEX}_INDIRECT_{MULTI} is emitted. */
   bool uses_draw_indirect;

   struct radv_ia_multi_vgt_param_helpers ia_multi_vgt_param;

   /* Tessellation info when patch control points is dynamic. */
   unsigned tess_num_patches;
   unsigned tess_lds_size;

   unsigned spi_shader_col_format;
   unsigned spi_shader_z_format;
   unsigned cb_shader_mask;

   uint32_t num_rast_samples;
   uint8_t no16_draw; /* enum radv_no16_draw of the current graphics state (radv_no16.h) */
   uint8_t no16_pass; /* pass of the current SPLIT16 draw, 0 or 1 */

   /* Custom blend mode for internal operations. */
   unsigned custom_blend_mode;

   VkLineRasterizationMode line_rast_mode;
   unsigned vgt_outprim_type;

   float guardband_clip_discard_distance_watermark;
   float guardband_clip_discard_distance;

   uint32_t vtx_base_sgpr;
   uint8_t vtx_emit_num;
   bool uses_drawid;
   bool uses_baseinstance;
   bool can_use_simple_vertex_input;

   bool uses_out_of_order_rast;
   bool uses_vrs_attachment;
   bool force_vrs_per_vertex;
   bool ignore_ds_state;

   uint64_t shader_query_buf_va; /* GFX12+ */
   uint64_t bc250_safe_stats_buf_va; /* opt-in SAFE_FAST diagnostics for GFX10 Mesh */

   enum radv_depth_clamp_mode depth_clamp_mode;
   bool depth_clip_enable;

   uint32_t last_cb_target_mask;
   uint32_t last_num_instances;
   uint32_t last_first_instance;
   uint32_t last_vertex_offset;
   uint32_t last_drawid;
   uint32_t last_subpass_color_count;
   uint32_t last_primitive_restart_index;
   int32_t last_index_type;
   int32_t last_primitive_restart_en;
   bool last_vertex_offset_valid;

   /* SQTT related state. */
   uint32_t current_event_type;
   uint32_t num_events;
   uint32_t num_layout_transitions;
   bool in_barrier;
   bool pending_sqtt_barrier_end;
   enum ac_rgp_flush_bits rgp_flush_bits;

   uint32_t trace_id;
};

struct radv_enc_state {
   uint32_t *p_task_size;
   uint32_t total_task_size;
   unsigned shifter;
   unsigned bits_in_shifter;
   uint32_t num_zeros;
   uint32_t byte_index;
   unsigned bits_output;
   unsigned bits_size;
   bool emulation_prevention;
   unsigned task_id;
   uint32_t *copy_start;
   VkVideoEncodeRateControlModeFlagBitsKHR rate_control_mode;
   uint32_t rate_control_num_layers;
   uint32_t coded_width;
   uint32_t coded_height;
};

struct radv_linear_suballoc_buffer {
   uint64_t bc250_sample_chain; /* Selected diagnostic output; zero for ordinary uploads. */
   uint8_t *cpu_map;
   unsigned offset;
   uint64_t size;
   struct radeon_winsys_bo *bo;
   struct list_head list;
};

struct radv_cmd_stream {
   struct ac_cmdbuf *b;

   struct ac_tracked_regs tracked_regs;

   enum amd_ip_type hw_ip;

   struct ac_buffered_sh_regs buffered_sh_regs;
};

struct radv_cmd_buffer_queue_state {
   uint64_t shader_upload_seq;
   uint32_t scratch_size_per_wave_needed;
   uint32_t scratch_waves_wanted;
   uint32_t compute_scratch_size_per_wave_needed;
   uint32_t compute_scratch_waves_wanted;
   uint32_t esgs_ring_size_needed;
   uint32_t gsvs_ring_size_needed;
   uint32_t task_payload_size_needed;
   bool tess_rings_needed;
   bool task_rings_needed;
   bool mesh_scratch_ring_needed;
   bool gds_needed;    /* Emulated queries on GFX10-GFX10.3 */
   bool gds_oa_needed; /* NGG streamout on GFX11-GFX11.5 */
   bool sample_positions_needed;
   bool uses_perf_counters;
};

/* bc250: BC250_DRAW_STATS (RADV_DRAW_STATS in radv_radeon_winsys.h). The kinds of command recorded
 * outside a render pass, which tell what separates two passes and what ended one. */
enum radv_draw_stats_kind {
   RADV_DRAW_STATS_BARRIER_RO = 1u << 0,
   RADV_DRAW_STATS_BARRIER = 1u << 1,
   RADV_DRAW_STATS_QUERY = 1u << 2,
   RADV_DRAW_STATS_TRANSFER = 1u << 3,
   RADV_DRAW_STATS_DISPATCH = 1u << 4,
};

/* Whose work a wait would wait for (the wt_* counters): the application's draws and dispatches, RADV's meta
 * operations (transfers, clears, layout transitions), or work recorded before this command buffer began. */
enum radv_draw_stats_work {
   RADV_DRAW_STATS_WORK_APP = 1u << 0,
   RADV_DRAW_STATS_WORK_META = 1u << 1,
   RADV_DRAW_STATS_WORK_PRIOR = 1u << 2,
};

/* radv_draw_stats_track: a memory range [va, end) that pending work touched or a barrier names. */
struct radv_draw_stats_range {
   uint64_t va, end;
};

#define RADV_DRAW_STATS_TRACK_RANGES 48
#define RADV_DRAW_STATS_TRACK_HINT 32

/* The ranges of one kind (RADV's transfer writes, their reads, the application's storage resources) that the work
 * pending in one stage touched, and whether that work touched more that is not in them. */
struct radv_draw_stats_ranges {
   struct radv_draw_stats_range r[RADV_DRAW_STATS_TRACK_RANGES];
   uint8_t count;
   bool more;
};

/* What makes two render passes the same: compared with memcmp, so always zeroed before it is filled. */
struct radv_draw_stats_pass {
   VkImageView color[MAX_RTS];
   VkImageView depth;
   VkImageView stencil;
   VkRect2D area;
   uint32_t color_count;
   uint32_t layer_count;
   uint32_t view_mask;
};

/* bc250: how many buffer fill/copy pipelines one recording remembers. Two was enough for the old 16-byte variant
 * split; the merged upstream key has more variants, so keep a few slots. */
#define RADV_META_BUFFER_PIPELINE_CACHE_SIZE 4

struct radv_bc250_sw_vrs_patch {
   uint32_t ib_idx;
   uint32_t dw_offset;
   uint32_t sh_reg_offset;
   uint32_t expected_old_va;
   uint32_t base_control;
};

struct radv_cmd_buffer {
   struct vk_command_buffer vk;
   uint64_t bc250_diag_mesh, bc250_diag_task;
   /* RADV_BC250_MESH_IDXPASS usage: direct index-route draws, indirect calls and their maximum records. */
   uint64_t bc250_diag_idx_direct, bc250_diag_idx_indirect, bc250_diag_idx_records;
   uint64_t bc250_trace_epoch, bc250_trace_chain, bc250_trace_producer;
   bool bc250_trace_has_target;
   const uint32_t *bc250_trace_start_buf;
   uint32_t bc250_trace_start_dw;
   bool bc250_inside_mesh_draw;
   /* BD-119: this command buffer records a witnessed hybrid-task draw, so the submission that carries
    * it - and only that submission - claims the device's witness (radv_bc250.c, radv_queue.c). */
   bool bc250_task_witness;
   struct radv_bc250_timer_cmd bc250_timer; /* BC250_MESH_TIMER (radv_bc250_timer.h) */
   /* RADV_BC250_MESH_MERGE option A: low 32 bits of the prepped driver
    * records of the indirect draw being emitted (0 otherwise). */
   uint32_t bc250_merge_dims_va;
   bool bc250_mesh_amd_reuse_off; /* VGT_REUSE_OFF = 1 was written for a RADV_BC250_MESH_AMD Mesh. */
   bool bc250_mesh_dealloc_dist_set; /* RADV_BC250_MESH_DEALLOC_DIST was written, 32 not restored yet. */
   /* The radv_bc250_cmd_refuse site that decided the result of this recording, or NULL, and if its line was written
    * (false: the site had used its line budget). Set only when refusal lines are on; the end line names them
    * (radv_bc250.h, radv_bc250_end_note). */
   const char *bc250_refusal_site;
   bool bc250_refusal_line_written;

   struct {
      struct u_trace *trace;
      uint32_t last_cdw;
   } utrace;

   VkCommandBufferUsageFlags usage_flags;
   struct radv_cmd_stream *cs;
   struct radv_cmd_state state;
   enum radv_queue_family qf;
   bool is_mec;

   /* Push constants and the push data of VK_EXT_descriptor_heap. */
   uint8_t push_constants[MAX_PUSH_DATA_SIZE];
   VkShaderStageFlags push_constant_stages;

   struct radv_descriptor_state descriptors[MAX_BIND_POINTS];

   struct radv_push_constant_state push_constant_state[MAX_BIND_POINTS];

   uint64_t descriptor_buffers[MAX_SETS];
   uint64_t descriptor_heaps[RADV_MAX_HEAPS];

   /* DGC capture writes uploads into its preprocess-owned arena. */
   uint64_t bc250_dgc_upload_va;
   uint64_t bc250_dgc_application_va;
   /* RADV_BC250_TASK_TAIL in a DGC capture: the program VA where the capture places the chunk
    * slots 1..1023 (reached by one conditional CHAIN), and the side stream holding them. */
   uint64_t bc250_dgc_tail_va;
   struct radv_cmd_stream *bc250_dgc_tail;
   bool bc250_dgc_merged_constants;
   bool bc250_dgc_inherit_graphics_state;
   uint64_t bc250_dgc_nonuniform_pc;
   VkShaderStageFlags bc250_dgc_pc_stages[MAX_PUSH_CONSTANTS_SIZE / 4];
   /* Capture-only typed Task constant uploads for a reusable count IB. */
   struct {
      uint32_t offsets[2050];
      unsigned count;
      bool overflow;
   } *bc250_dgc_task_uploads;
   struct radv_linear_suballoc_buffer linear_suballocators[RADV_NUM_LINEAR_SUBALLOCATORS];
   struct radv_linear_suballoc_buffer *bc250_small_arena;
   /* RADV_BC250_MESH_IDXPASS: device-local index pages, bump allocated by this recording. Reset and destroy
    * return them (and the pool) to the device spare list, so recordings reuse them instead of creating buffers
    * (a new buffer cost a clear each frame). */
   struct radeon_winsys_bo *bc250_idx_pages[16];
   uint64_t bc250_idx_page_size[16];
   uint32_t bc250_idx_npages, bc250_idx_page, bc250_idx_added;
   uint64_t bc250_idx_offset;
   struct radeon_winsys_bo *bc250_idx_pool_bo;
   bool bc250_idx_pool_used;
   /* RADV_BC250_MESH_IDXPASS batch: the index passes of consecutive draws are recorded into this side stream; one
    * call reserved before the first of those draws runs them (copied into body at close) followed by one wait. */
   struct radv_cmd_stream *bc250_idx_batch;
   bool bc250_idx_batch_stored;
   /* The side stream, kept across batches and resets (reset when a batch opens). */
   struct radv_cmd_stream *bc250_idx_side;
   uint32_t *bc250_idx_batch_body;
   uint32_t *bc250_idx_batch_buf;
   /* Size word in the reserved IB2 call, patched at close. Chained main-stream BOs stay mapped. */
   uint32_t *bc250_idx_batch_size;
   uint32_t bc250_idx_batch_capacity;
   uint32_t bc250_idx_batch_upload_bytes;
   /* Optional shared indirect setup: keep the ordinary first setup until a second
    * call joins. Its replacement scan and wait precede all indirect producers. */
   uint32_t *bc250_idx_setup_list;
   uint64_t bc250_idx_setup_list_va;
   uint32_t bc250_idx_setup_begin_dw, bc250_idx_setup_end_dw;
   /* RADV_BC250_IDX_DEBUG: CPU-visible tables of the first indirect calls, printed when the buffer is reset. */
   uint32_t *bc250_idx_dbg_map[8];
   uint32_t bc250_idx_dbg_max[8];
   uint32_t bc250_idx_dbg_n;
   uint32_t *bc250_idx_dbg_pool;
   /* RADV_BC250_MESH_IDXPASS: the index-route pipeline is bound in place of this application pipeline (rebound
    * before anything else uses graphics state); bc250_idx_drawing marks the route's own indexed draw. */
   struct radv_graphics_pipeline *bc250_idx_restore;
   /* Indirect index pool: indices from pool + 256, the GPU-side count of used indices at pool. */
   uint64_t bc250_idx_pool;
   uint32_t bc250_idx_pool_capacity;
   bool bc250_idx_drawing;
   uint64_t bc250_ordered_arena;
   unsigned bc250_ordered_arena_size;
   /* RADV_BC250_SPLIT_BATCH_PREP: CPU mapping of the open split-argument
    * batch list of the current render pass instance (NULL when none is open),
    * its GPU address and the number of entries appended so far. */
   uint32_t *bc250_split_batch;
   /* RADV_BC250_TASK_TAIL: side streams holding the shared chunk slots 1..1023 (struct radv_cmd_stream *). */
   struct util_dynarray bc250_task_tails;
   struct util_dynarray bc250_sw_vrs_patches;
   uint64_t bc250_split_batch_va;
   uint32_t bc250_split_batch_used;

   struct radv_cmd_buffer_queue_state queue_state;

   uint64_t eop_fence_va;
   uint32_t eop_fence_idx;
   uint64_t eop_bug_va;

   struct set vs_prologs;
   struct set ps_epilogs;

   /**
    * Gang state.
    * Used when the command buffer needs work done on a different queue
    * (eg. when a graphics command buffer needs compute work).
    * Currently only one follower is possible per command buffer.
    */
   struct {
      /** Follower command stream active for the current recording. */
      struct radv_cmd_stream *cs;

      /** Reset follower command stream cached across command-buffer resets. */
      struct radv_cmd_stream *saved_cs;

      /** Flush bits for the follower cmdbuf. */
      enum ac_barrier_flags flush_bits;

      /**
       * For synchronization between the follower and leader.
       * The value of these semaphores are incremented whenever we
       * encounter a barrier that affects the follower.
       *
       * DWORD 0: Leader to follower semaphore.
       *          The leader writes the value and the follower waits.
       * DWORD 1: Follower to leader semaphore.
       *          The follower writes the value, and the leader waits.
       */
      struct {
         struct radeon_winsys_bo *bo;     /* Buffer object of the semaphore (if separate) */
         uint64_t va;                     /* Virtual address of the semaphore. */
         uint32_t leader_value;           /* Current value of the leader. */
         uint32_t emitted_leader_value;   /* Last value emitted by the leader. */
         uint32_t follower_value;         /* Current value of the follower. */
         uint32_t emitted_follower_value; /* Last value emitted by the follower. */
      } sem;

      /** Whether it's inside a gang compute begin/end session. */
      bool compute_active;
   } gang;

   /**
    * Whether a query pool has been reset and we have to flush caches.
    */
   bool pending_reset_query;

   struct {
      struct radv_video_session *vid;
      struct vk_video_session_parameters *params;
      struct rvcn_sq_var sq;
      struct rvcn_decode_buffer_s *decode_buffer;
      struct radv_enc_state enc;

      uint32_t status_offset;
      uint32_t statistics_offset;
      uint64_t feedback_query_va;
   } video;

   struct {
      /* Temporary space for some transfer queue copy command workarounds. */
      struct radeon_winsys_bo *copy_temp;
   } transfer;

   uint32_t sqtt_cb_id;
   uint64_t sqtt_gfx_api_hash; /* API PSO hash of bound graphics shader objects */

   struct set *accel_struct_buffers;
   struct util_dynarray ray_history;

   struct list_head msrtss_transients;

   /* bc250: the compute pipelines and layouts of buffer copies and fills (radv_meta_buffer.c), as the device's vk_meta
    * cache returned them, kept by the ac_cs_clear_copy_buffer shader key of the dispatch. The device cache keeps them
    * until the device is destroyed, so a later copy or fill recorded here skips its key hashes and locked lookups.
    * Upstream 2026-10 merged the fill and copy pipeline getters and keys them by that shader key, so these slots are
    * keyed by it instead of by the old 16-byte variant index. */
   struct radv_meta_buffer_pipeline_cache {
      struct {
         ac_cs_clear_copy_buffer_key key;
         bool valid;
         VkPipeline pipeline;
         VkPipelineLayout layout;
      } entry[RADV_META_BUFFER_PIPELINE_CACHE_SIZE];
      unsigned next; /* round-robin victim */
   } meta_copy_memory, meta_fill_memory;

   /* bc250: the counters of BC250_DRAW_STATS for this recording, reset at vkBeginCommandBuffer when the
    * winsys counts and added to its totals at vkEndCommandBuffer. */
   struct {
      bool on;
      bool had_pass;     /* pass holds the last render pass of this recording */
      bool ended;        /* a pass ended and no command followed it yet */
      bool last_barrier; /* the last command recorded outside a pass was a barrier */
      bool worked;       /* a draw, dispatch, transfer or query since the last application barrier */
      uint32_t between;  /* radv_draw_stats_kind bits recorded since the last pass began */
      /* radv_draw_stats_work bits of the draws (vs, ps) and dispatches (cs) since the last wait that covers
       * them; the partial flushes (AC_BARRIER_SYNC_*) the application's barriers asked for since the last
       * flush, those of them needed for that work, and those RADV had asked for before such a barrier
       * (radv_draw_stats_wait). */
      uint8_t work_vs, work_ps, work_cs;
      enum ac_barrier_flags req, need, intl;
      struct radv_draw_stats_pass pass;
      uint32_t counts[RADV_DRAW_STAT_COUNT];
      /* The vertex buffer descriptors uploaded last (vb_desc_size bytes), against which a write the reuse
       * would have skipped is checked. */
      uint32_t vb_desc_size;
      uint32_t vb_desc[MAX_VERTEX_ATTRIBS * 4];
      /* What the last counted push constant emission of each stage wrote, for pc_stage_same. */
      struct {
         const struct radv_shader *shader;
         uint64_t va;
         uint32_t values[AC_MAX_INLINE_PUSH_CONSTS];
      } pc[MESA_VULKAN_SHADER_STAGES];
      /* radv_draw_stats_track: what the work pending in each stage (vs, ps, cs, as work_*) touched: RADV's
       * transfer writes and reads, the application's storage resources; the attachments rendered since the last
       * CB and DB flush (more: those of earlier command buffers too); the level the application's barriers since
       * the last wait reached for each stage (radv_draw_stats_level), whether one needs a CB or DB flush for an
       * attachment still in it (or may: cache_unk), and whether one asked for anything at all. */
      struct {
         struct radv_draw_stats_ranges w[3], r[3], uav[3];
         struct radv_draw_stats_ranges cb, db;
         uint8_t level[3];
         bool cache, cache_unk, asked;
         /* The resources of the RADV operation being recorded (radv_draw_stats_transfer), whole memory where it
          * is not known which. */
         bool op;
         struct radv_draw_stats_range op_w, op_r;
         /* The storage resources the engine named last for each bind point (graphics, compute) with the pipeline
          * they belong to (bc250_uav_hint), and which of them each stage's pending work has taken already. */
         struct {
            VkPipeline pipeline;
            uint32_t gen;
            uint8_t count;
            bool more;
            struct radv_draw_stats_range r[RADV_DRAW_STATS_TRACK_HINT];
         } hint[2];
         uint32_t hints, hint_taken[3];
      } track;
   } draw_stats;
};

/* bc250: the cache holds the dispatch's shader key itself, so a hit means the cached pipeline was built
 * from exactly this key. The cached type is the shader key type, and the asserts keep it that way: the
 * 8-byte compare below is the whole key only while ac_cs_clear_copy_buffer_key is 8 bytes and the
 * dispatch's shader_key is that same type. A compiler that lays the union out larger (MSVC does this as
 * soon as the bit-fields mix declared types) fails the build here instead of handing out a pipeline built
 * for another alignment variant.
 */
static_assert(sizeof(ac_cs_clear_copy_buffer_key) == sizeof(uint64_t),
              "the fill/copy cache compares the whole ac_cs_clear_copy_buffer_key as one uint64_t");
static_assert(sizeof(((ac_cs_clear_copy_buffer_dispatch *)NULL)->shader_key) ==
              sizeof(ac_cs_clear_copy_buffer_key),
              "the fill/copy cache must be keyed by the dispatch's own shader key type");

/* bc250: the recording's fill/copy pipeline cache. Returns true and the cached pair when key was seen before. */
static inline bool
radv_meta_buffer_cache_get(const struct radv_meta_buffer_pipeline_cache *cache,
                           const ac_cs_clear_copy_buffer_key key, VkPipeline *pipeline_out,
                           VkPipelineLayout *layout_out)
{
   for (unsigned i = 0; i < RADV_META_BUFFER_PIPELINE_CACHE_SIZE; i++) {
      if (cache->entry[i].valid && cache->entry[i].key.key == key.key) {
         *pipeline_out = cache->entry[i].pipeline;
         *layout_out = cache->entry[i].layout;
         return true;
      }
   }
   return false;
}

static inline void
radv_meta_buffer_cache_put(struct radv_meta_buffer_pipeline_cache *cache,
                           const ac_cs_clear_copy_buffer_key key, VkPipeline pipeline,
                           VkPipelineLayout layout)
{
   unsigned slot = cache->next % RADV_META_BUFFER_PIPELINE_CACHE_SIZE;

   for (unsigned i = 0; i < RADV_META_BUFFER_PIPELINE_CACHE_SIZE; i++) {
      if (!cache->entry[i].valid) {
         slot = i;
         break;
      }
   }

   cache->entry[slot].key = key;
   cache->entry[slot].pipeline = pipeline;
   cache->entry[slot].layout = layout;
   cache->entry[slot].valid = true;
   cache->next = slot + 1;
}

/* bc250: whether this recording counts at all (BC250_DRAW_STATS). The release flavour of the driver compiles no
 * counters: this is false at compile time there, so every counted site is a branch on a constant and the compiler
 * removes it together with the counting behind it. The lab flavour (AMDGPU_WDDM_LAB_FLAVOUR, the default of this
 * tree) counts as before. The barrier tracking of radv_barrier_track is NOT part of this: it changes what a
 * barrier emits and belongs to both flavours. */
#if defined(AMDGPU_WDDM_LAB_FLAVOUR)
#define radv_draw_stats_recording(cmd_buffer) unlikely((cmd_buffer)->draw_stats.on)
#else
#define radv_draw_stats_recording(cmd_buffer) (((void)(cmd_buffer)), false)
#endif

/* An application command counts; one that RADV records for its own meta operation does not. */
static inline bool
radv_draw_stats_on(const struct radv_cmd_buffer *cmd_buffer)
{
   return radv_draw_stats_recording(cmd_buffer) && !cmd_buffer->state.meta.inside_meta_op;
}

void radv_draw_stats_command(struct radv_cmd_buffer *cmd_buffer, enum radv_draw_stat stat, uint32_t kind);
void radv_draw_stats_track_work(struct radv_cmd_buffer *cmd_buffer, enum ac_barrier_flags flags);

/* A draw (AC_BARRIER_SYNC_VS | PS) or dispatch (AC_BARRIER_SYNC_CS) went out, in meta operations too. */
static inline void
radv_draw_stats_work(struct radv_cmd_buffer *cmd_buffer, enum ac_barrier_flags flags)
{
   const uint8_t work = cmd_buffer->state.meta.inside_meta_op ? RADV_DRAW_STATS_WORK_META : RADV_DRAW_STATS_WORK_APP;

   if (flags & AC_BARRIER_SYNC_PS) {
      cmd_buffer->draw_stats.work_vs |= work;
      cmd_buffer->draw_stats.work_ps |= work;
   }
   if (flags & AC_BARRIER_SYNC_CS)
      cmd_buffer->draw_stats.work_cs |= work;
   cmd_buffer->draw_stats.worked = true;
   radv_draw_stats_track_work(cmd_buffer, flags);
}

/* bc250: radv_draw_stats_track: the RADV operation recorded between RADV_DRAW_STATS_TRANSFER and
 * radv_draw_stats_transfer_end writes w and reads r (RADV_DRAW_STATS_ALL where it is not known what); the value
 * keeps the operation it interrupts, if any, which the end restores. */
struct radv_draw_stats_op {
   bool set, op;
   struct radv_draw_stats_range w, r;
};

#define RADV_DRAW_STATS_ALL ((struct radv_draw_stats_range){0, UINT64_MAX})
#define RADV_DRAW_STATS_NOTHING ((struct radv_draw_stats_range){0, 0})

struct radv_image;
struct radv_draw_stats_op radv_draw_stats_transfer(struct radv_cmd_buffer *cmd_buffer, struct radv_draw_stats_range w,
                                                   struct radv_draw_stats_range r);
struct radv_draw_stats_range radv_draw_stats_image_range(const struct radv_image *image);

static inline struct radv_draw_stats_range
radv_draw_stats_va_range(uint64_t va, uint64_t size)
{
   return (struct radv_draw_stats_range){va, va + size};
}

#define RADV_DRAW_STATS_TRANSFER(cmd_buffer, w, r)                                                               \
   (radv_draw_stats_recording(cmd_buffer) ? radv_draw_stats_transfer(cmd_buffer, w, r)                         \
                                          : (struct radv_draw_stats_op){0})

static inline void
radv_draw_stats_transfer_end(struct radv_cmd_buffer *cmd_buffer, struct radv_draw_stats_op prev)
{
   if (prev.set) {
      cmd_buffer->draw_stats.track.op = prev.op;
      cmd_buffer->draw_stats.track.op_w = prev.w;
      cmd_buffer->draw_stats.track.op_r = prev.r;
   }
}

/* A command of kind (radv_draw_stats_kind, 0 for one that only sets state) counted as stat. */
#define RADV_DRAW_STATS_COMMAND(cmd_buffer, stat, kind)                                                          \
   do {                                                                                                         \
      if (radv_draw_stats_on(cmd_buffer))                                                                       \
         radv_draw_stats_command(cmd_buffer, RADV_DRAW_STAT_##stat, kind);                                      \
   } while (0)

/* n more of stat, in RADV's meta operations too (the synchronization counters). */
#define RADV_DRAW_STATS_ADD(cmd_buffer, stat, n)                                                                 \
   do {                                                                                                         \
      if (radv_draw_stats_recording(cmd_buffer))                                                              \
         (cmd_buffer)->draw_stats.counts[RADV_DRAW_STAT_##stat] += (n);                                         \
   } while (0)

/* bc250: a transfer to an image ends (radv_barrier_track). Its writes may still be in the CB or DB (a
 * graphics copy, blit, resolve or clear), or may have made lines there stale (a compute copy), so the next
 * barrier without an image whose source has transfer writes keeps its CB and DB flush. Called after the
 * command's own flushes, which must not clear it. */
static inline void
radv_cmd_buffer_image_transfer_done(struct radv_cmd_buffer *cmd_buffer)
{
   cmd_buffer->state.xfer_cb_inv = true;
   cmd_buffer->state.xfer_db_inv = true;
   RADV_DRAW_STATS_ADD(cmd_buffer, xfer_img, 1);
}

bool radv_barrier_track(const struct radv_device *device);

struct radv_msrtss_transient {
   struct list_head link;
   VkImage image;
   VkDeviceMemory memory;
   VkImageView iview;
   struct radv_msrtss_transient_memory *shared_memory;
};

VK_DEFINE_HANDLE_CASTS(radv_cmd_buffer, vk.base, VkCommandBuffer, VK_OBJECT_TYPE_COMMAND_BUFFER)

static inline struct radv_device *
radv_cmd_buffer_device(const struct radv_cmd_buffer *cmd_buffer)
{
   return (struct radv_device *)cmd_buffer->vk.base.device;
}

ALWAYS_INLINE static bool
radv_is_streamout_enabled(struct radv_cmd_buffer *cmd_buffer)
{
   struct radv_streamout_state *so = &cmd_buffer->state.streamout;

   /* Streamout must be enabled for the PRIMITIVES_GENERATED query to work. */
   return (so->streamout_enabled || cmd_buffer->state.active_prims_gen_queries) && !so->suspended;
}

ALWAYS_INLINE static unsigned
vk_to_bind_point(VkPipelineBindPoint bind_point)
{
   return bind_point == VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR ? 2 : bind_point;
}

ALWAYS_INLINE static struct radv_descriptor_state *
radv_get_descriptors_state(struct radv_cmd_buffer *cmd_buffer, VkPipelineBindPoint bind_point)
{
   return &cmd_buffer->descriptors[vk_to_bind_point(bind_point)];
}

ALWAYS_INLINE static const struct radv_push_constant_state *
radv_get_push_constants_state(const struct radv_cmd_buffer *cmd_buffer, VkPipelineBindPoint bind_point)
{
   return &cmd_buffer->push_constant_state[vk_to_bind_point(bind_point)];
}

static inline bool
radv_cmdbuf_has_stage(const struct radv_cmd_buffer *cmd_buffer, mesa_shader_stage stage)
{
   return !!(cmd_buffer->state.active_stages & mesa_to_vk_shader_stage(stage));
}

static inline uint32_t
radv_get_num_pipeline_stat_queries(struct radv_cmd_buffer *cmd_buffer)
{
   /* SAMPLE_STREAMOUTSTATS also requires PIPELINESTAT_START to be enabled. */
   return cmd_buffer->state.active_pipeline_queries + cmd_buffer->state.active_prims_gen_queries +
          cmd_buffer->state.active_prims_xfb_queries;
}

bool radv_cmd_buffer_vram_suballoc(struct radv_cmd_buffer *cmd_buffer, unsigned size, unsigned alignment,
                                   uint64_t *out_va);

bool radv_cmd_buffer_upload_alloc(struct radv_cmd_buffer *cmd_buffer, unsigned size, unsigned alignment,
                                  uint64_t *out_va, void **ptr);

bool radv_cmd_buffer_upload_data(struct radv_cmd_buffer *cmd_buffer, unsigned size, unsigned alignment,
                                 const void *data, uint64_t *out_va);

void radv_cmd_buffer_trace_emit(struct radv_cmd_buffer *cmd_buffer);

void radv_cmd_buffer_annotate(struct radv_cmd_buffer *cmd_buffer, const char *annotation);

void radv_gang_cache_flush(struct radv_cmd_buffer *cmd_buffer);

bool radv_flush_gang_leader_semaphore(struct radv_cmd_buffer *cmd_buffer);

bool radv_flush_gang_follower_semaphore(struct radv_cmd_buffer *cmd_buffer);

void radv_wait_gang_leader(struct radv_cmd_buffer *cmd_buffer);

void radv_wait_gang_follower(struct radv_cmd_buffer *cmd_buffer);

bool radv_gang_init(struct radv_cmd_buffer *cmd_buffer);

/**
 * Operations required by an image layout transition.
 */
struct radv_image_transition {
   /* Metadata init. */
   bool init;

   /* Depth/stencil */
   struct {
      bool htile_decompress;
   } ds;

   /* Color */
   struct {
      bool dcc_decompress;
      bool dcc_retile;
      bool fce;
      bool fmask_decompress;
      bool fmask_color_expand;
   } color;
};

struct radv_image_transition radv_get_image_transition(const struct radv_device *device, const struct radv_image *image,
                                                       VkImageLayout src_layout, VkImageLayout dst_layout,
                                                       unsigned src_queue_mask, unsigned dst_queue_mask,
                                                       const VkImageSubresourceRange *range);

unsigned radv_transition_queue_family_mask(struct radv_cmd_buffer *cmd_buffer, const struct radv_image *image,
                                           enum radv_queue_family qf);

struct radv_barrier_info {
   VkPipelineStageFlags2 src_stage_mask;
   VkPipelineStageFlags2 dst_stage_mask;
   enum ac_barrier_flags src_flush_bits;
   enum ac_barrier_flags dst_flush_bits;
   bool has_image_transitions;
};

struct radv_barrier_info radv_get_barrier_info(struct radv_cmd_buffer *cmd_buffer, uint32_t dep_count,
                                               const VkDependencyInfo *dep_infos);

void radv_gang_barrier(struct radv_cmd_buffer *cmd_buffer, VkPipelineStageFlags2 src_stage_mask,
                       VkPipelineStageFlags2 dst_stage_mask);

struct radv_image_barrier_layouts {
   VkImageLayout src_layout;
   VkImageLayout dst_layout;
   VkImageLayout src_stencil_layout;
   VkImageLayout dst_stencil_layout;
   uint32_t src_qf_index;
   uint32_t dst_qf_index;
};

/**
 * Return the depth/color and stencil layouts and the queue family indices of an image memory barrier.
 */
static inline struct radv_image_barrier_layouts
radv_get_image_barrier_layouts(const VkImageMemoryBarrier2 *barrier)
{
   const VkImageSubresourceRange *range = &barrier->subresourceRange;
   struct radv_image_barrier_layouts l = {
      .src_layout = barrier->oldLayout,
      .dst_layout = barrier->newLayout,
      .src_stencil_layout = VK_IMAGE_LAYOUT_UNDEFINED,
      .dst_stencil_layout = VK_IMAGE_LAYOUT_UNDEFINED,
      .src_qf_index = barrier->srcQueueFamilyIndex,
      .dst_qf_index = barrier->dstQueueFamilyIndex,
   };

   /* The src and dst queue family indices may contrain arbitrary values
    * that should be ignored if they are equal. For example, see
    * VUID-VkBufferMemoryBarrier-buffer-09095 (Vulkan spec 1.4.313).
    *
    *   If buffer was created with a sharing mode of
    *   VK_SHARING_MODE_EXCLUSIVE, and srcQueueFamilyIndex and
    *   dstQueueFamilyIndex are not equal, srcQueueFamilyIndex must be
    *   VK_QUEUE_FAMILY_EXTERNAL, VK_QUEUE_FAMILY_FOREIGN_EXT, or a valid
    *   queue family
    */
   if (l.src_qf_index == l.dst_qf_index) {
      l.src_qf_index = VK_QUEUE_FAMILY_IGNORED;
      l.dst_qf_index = VK_QUEUE_FAMILY_IGNORED;
   }

   if (range->aspectMask & VK_IMAGE_ASPECT_DEPTH_BIT) {
      l.src_layout = vk_image_layout_depth_only(barrier->oldLayout);
      l.dst_layout = vk_image_layout_depth_only(barrier->newLayout);
   }

   if (range->aspectMask & VK_IMAGE_ASPECT_STENCIL_BIT) {
      l.src_stencil_layout = vk_image_layout_stencil_only(barrier->oldLayout);
      l.dst_stencil_layout = vk_image_layout_stencil_only(barrier->newLayout);
   }

   return l;
}

struct radv_aspect_transition {
   VkImageSubresourceRange range;
   VkImageLayout src_layout;
   VkImageLayout dst_layout;
};

/**
 * Split an image layout transition into depth-only and stencil-only transitions when the stencil layouts differ
 * from the depth layouts. Return the number of transitions written to out.
 */
static inline uint32_t
radv_split_image_transition(const VkImageSubresourceRange *range, VkImageLayout src_layout, VkImageLayout dst_layout,
                            VkImageLayout src_stencil_layout, VkImageLayout dst_stencil_layout,
                            struct radv_aspect_transition out[2])
{
   if (!(range->aspectMask & VK_IMAGE_ASPECT_STENCIL_BIT) ||
       (vk_depth_and_stencil_layouts_equal(src_layout, src_stencil_layout) &&
        vk_depth_and_stencil_layouts_equal(dst_layout, dst_stencil_layout))) {
      out[0] = (struct radv_aspect_transition){*range, src_layout, dst_layout};
      return 1;
   }

   uint32_t count = 0;

   /* Depth-only transitions. */
   if (range->aspectMask & VK_IMAGE_ASPECT_DEPTH_BIT) {
      out[count] = (struct radv_aspect_transition){*range, src_layout, dst_layout};
      out[count++].range.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
   }

   /* Stencil-only transitions. */
   out[count] = (struct radv_aspect_transition){*range, src_stencil_layout, dst_stencil_layout};
   out[count++].range.aspectMask = VK_IMAGE_ASPECT_STENCIL_BIT;

   return count;
}

void radv_set_descriptor_set(struct radv_cmd_buffer *cmd_buffer, VkPipelineBindPoint bind_point,
                             struct radv_descriptor_set *set, unsigned idx);

void radv_update_ds_clear_metadata(struct radv_cmd_buffer *cmd_buffer, const struct radv_image_view *iview,
                                   VkClearDepthStencilValue ds_clear_value, VkImageAspectFlags aspects);

void radv_update_fce_metadata(struct radv_cmd_buffer *cmd_buffer, struct radv_image *image,
                              const VkImageSubresourceRange *range, bool value);

void radv_update_dcc_metadata(struct radv_cmd_buffer *cmd_buffer, struct radv_image *image,
                              const VkImageSubresourceRange *range, bool value);

void radv_update_color_clear_metadata(struct radv_cmd_buffer *cmd_buffer, const struct radv_image_view *iview,
                                      int cb_idx, uint32_t color_values[2]);

void radv_update_hiz_metadata(struct radv_cmd_buffer *cmd_buffer, struct radv_image *image,
                              const VkImageSubresourceRange *range, bool enable);

unsigned radv_instance_rate_prolog_index(unsigned num_attributes, uint32_t instance_rate_inputs);

enum ac_barrier_flags radv_src_access_flush(struct radv_cmd_buffer *cmd_buffer, VkPipelineStageFlags2 src_stages,
                                            VkAccessFlags2 src_flags, VkAccessFlags3KHR src3_flags,
                                            const struct radv_image *image, const VkImageSubresourceRange *range);

enum ac_barrier_flags radv_dst_access_flush(struct radv_cmd_buffer *cmd_buffer, VkPipelineStageFlags2 dst_stages,
                                            VkAccessFlags2 dst_flags, VkAccessFlags3KHR dst3_flags,
                                            const struct radv_image *image, const VkImageSubresourceRange *range);

void radv_precompute_hw_sample_location_state(const struct radv_physical_device *pdev,
                                              struct radv_sample_locations_state *state);

struct radv_resolve_barrier {
   VkPipelineStageFlags2 src_stage_mask;
   VkPipelineStageFlags2 dst_stage_mask;
   VkAccessFlags2 src_access_mask;
   VkAccessFlags2 dst_access_mask;
};

void radv_emit_resolve_barrier(struct radv_cmd_buffer *cmd_buffer, const struct radv_resolve_barrier *barrier);

struct radv_draw_info {
   /**
    * Number of vertices.
    */
   uint32_t count;

   /**
    * Vertex offset.
    */
   uint32_t vertex_offset;

   /**
    * First instance id.
    */
   uint32_t first_instance;

   /**
    * Number of instances.
    */
   uint32_t instance_count;

   /**
    * Whether it's an indexed draw.
    */
   bool indexed;

   /**
    * Indirect draw parameters.
    */
   uint64_t indirect_va;
   uint32_t stride;

   /**
    * Draw count parameters VA.
    */
   uint64_t count_va;

   /**
    * Stream output parameters VA.
    */
   uint64_t strmout_va;
};

struct radv_dispatch_info {
   /**
    * Determine the layout of the grid (in block units) to be used.
    */
   uint32_t blocks[3];

   /**
    * A starting offset for the grid. If unaligned is set, the offset
    * must still be aligned.
    */
   uint32_t offsets[3];

   /**
    * A variable block size if the compute shader declares that it's variable.
    */
   uint32_t variable_block_size[3];

   /**
    * Whether it's an unaligned compute dispatch.
    */
   bool unaligned;

   /**
    * Whether waves must be launched in order.
    */
   bool ordered;

   /**
    * Indirect compute parameters VA.
    */
   uint64_t indirect_va;
};

void radv_compute_dispatch(struct radv_cmd_buffer *cmd_buffer, const struct radv_dispatch_info *info);

VKAPI_ATTR void VKAPI_CALL radv_CmdBeginConditionalLoopAMDGPU(VkCommandBuffer commandBuffer,
                                                              VkDeviceAddress trailerVa, uint32_t maxTrailerBytes);

VKAPI_ATTR void VKAPI_CALL radv_CmdEndConditionalLoopAMDGPU(VkCommandBuffer commandBuffer, VkDeviceAddress *pLoopVaOut,
                                                            uint32_t *pLoopCdwOut, VkDeviceAddress *pExitVaOut,
                                                            uint32_t *pExitCdwOut);

/*
 * Takes x,y,z as exact numbers of invocations, instead of blocks.
 *
 * Limitations: Can't call normal dispatch functions without binding or rebinding
 *              the compute pipeline.
 */
void radv_unaligned_dispatch(struct radv_cmd_buffer *cmd_buffer, uint32_t x, uint32_t y, uint32_t z);

uint32_t radv_init_fmask(struct radv_cmd_buffer *cmd_buffer, struct radv_image *image,
                         const VkImageSubresourceRange *range);

uint32_t radv_init_display_dcc(struct radv_cmd_buffer *cmd_buffer, struct radv_image *image, uint32_t value);

void radv_emit_cache_flush(struct radv_cmd_buffer *cmd_buffer, bool pws_defer_allowed);

void radv_emit_set_predication_state(struct radv_cmd_buffer *cmd_buffer, bool draw_visible, unsigned pred_op,
                                     uint64_t va);

void radv_begin_conditional_rendering(struct radv_cmd_buffer *cmd_buffer, uint64_t va, bool draw_visible,
                                      bool predicate_transfers);

void radv_end_conditional_rendering(struct radv_cmd_buffer *cmd_buffer);

struct radv_vbo_info {
   uint64_t va;

   uint32_t binding;
   uint32_t stride;
   uint64_t size;

   uint32_t attrib_offset;
   uint32_t attrib_format_size;

   uint32_t non_trivial_format;
};

static ALWAYS_INLINE void
radv_get_vbo_info(const struct radv_cmd_buffer *cmd_buffer, uint32_t idx, struct radv_vbo_info *vbo_info)
{
   const struct radv_vertex_buffer_state *vertex_buffer = &cmd_buffer->state.vertex_buffer;
   const struct radv_dynamic_state *d = &cmd_buffer->state.dynamic;
   const uint32_t binding = d->vertex_input.bindings[idx];

   vbo_info->binding = binding;
   vbo_info->va = vertex_buffer->bindings[binding].addr;
   vbo_info->size = vertex_buffer->bindings[binding].size;

   vbo_info->stride = d->vk.vi_binding_strides[binding];

   vbo_info->attrib_offset = d->vertex_input.offsets[idx];
   vbo_info->attrib_format_size = d->vertex_input.format_sizes[idx];
   vbo_info->non_trivial_format = d->vertex_input.non_trivial_format[idx];
}

void radv_emit_compute_shader(const struct radv_physical_device *pdev, struct radv_cmd_stream *cs,
                              const struct radv_shader *shader, bool emit_cs_state);

void radv_upload_indirect_descriptor_sets(struct radv_cmd_buffer *cmd_buffer,
                                          struct radv_descriptor_state *descriptors_state);

static inline void
radv_suspend_conditional_rendering(struct radv_cmd_buffer *cmd_buffer)
{
   struct radv_cond_render_state *cond_render = &cmd_buffer->state.cond_render;

   if (cond_render->suspend_count++)
      return;

   cond_render->enabled_save = cond_render->enabled;
   cond_render->enabled = false;
}

static inline void
radv_resume_conditional_rendering(struct radv_cmd_buffer *cmd_buffer)
{
   struct radv_cond_render_state *cond_render = &cmd_buffer->state.cond_render;

   assert(cond_render->suspend_count);
   if (--cond_render->suspend_count)
      return;

   cond_render->enabled = cond_render->enabled_save;
}

static inline bool
radv_should_suspend_cond_render_for_transfer(const struct radv_cmd_buffer *cmd_buffer)
{
   return bc250_cond_render_should_suspend_transfer(cmd_buffer->state.cond_render.enabled,
                                                    cmd_buffer->state.cond_render.predicate_transfers,
                                                    cmd_buffer->qf == RADV_QUEUE_TRANSFER);
}

static inline bool
radv_copy_buffer_may_use_cp_dma(const struct radv_cmd_buffer *cmd_buffer)
{
   return bc250_cond_render_copy_buffer_may_use_cp_dma(cmd_buffer->state.cond_render.enabled,
                                                       cmd_buffer->state.cond_render.suspend_count);
}

static inline bool
radv_suspend_conditional_rendering_for_transfer(struct radv_cmd_buffer *cmd_buffer)
{
   if (!radv_should_suspend_cond_render_for_transfer(cmd_buffer))
      return false;

   radv_suspend_conditional_rendering(cmd_buffer);
   return true;
}

static inline void
radv_resume_conditional_rendering_for_transfer(struct radv_cmd_buffer *cmd_buffer, bool suspended)
{
   if (suspended)
      radv_resume_conditional_rendering(cmd_buffer);
}

/* The Mesh shader the next draw will use (radv_cmd_buffer.c). */
const struct radv_shader *radv_bc250_api_mesh_shader(const struct radv_cmd_buffer *cmd_buffer);

#endif /* RADV_CMD_BUFFER_H */
