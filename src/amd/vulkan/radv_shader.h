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

#ifndef RADV_SHADER_H
#define RADV_SHADER_H

#include "util/mesa-blake3.h"
#include "util/shader_stats.h"
#include "util/u_math.h"
#include "vulkan/vulkan.h"
#include "ac_binary.h"
#include "ac_gpu_info.h"
#include "ac_shader_util.h"
#include "amd_family.h"
#include "radv_constants.h"
#include "radv_shader_args.h"
#include "radv_shader_info.h"
#include "vk_nir_lower_descriptor_heaps.h"
#include "vk_pipeline.h"
#include "vk_pipeline_cache.h"

#include "nir/nir_shader_compiler_options.h"
#include "spirv/spirv_info.h"

#include "aco_interface.h"
#include "aco_shader_info.h"

struct radv_physical_device;
struct radv_device;
struct radv_shader_stage;
struct radv_serialized_shader_arena_block;
struct nir_parameter;
typedef struct nir_parameter nir_parameter;

#define RADV_GRAPHICS_STAGE_BITS                                                                                       \
   (VK_SHADER_STAGE_ALL_GRAPHICS | VK_SHADER_STAGE_MESH_BIT_EXT | VK_SHADER_STAGE_TASK_BIT_EXT)
#define RADV_RT_STAGE_BITS                                                                                             \
   (VK_SHADER_STAGE_RAYGEN_BIT_KHR | VK_SHADER_STAGE_ANY_HIT_BIT_KHR | VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR |           \
    VK_SHADER_STAGE_MISS_BIT_KHR | VK_SHADER_STAGE_INTERSECTION_BIT_KHR | VK_SHADER_STAGE_CALLABLE_BIT_KHR)

#define RADV_STAGE_MASK ((1 << MESA_VULKAN_SHADER_STAGES) - 1)

#define radv_foreach_stage(stage, stage_bits)                                                                          \
   for (mesa_shader_stage stage, __tmp = (mesa_shader_stage)((stage_bits) & RADV_STAGE_MASK);                          \
        stage = ffs(__tmp) - 1, __tmp; __tmp &= ~(1 << (stage)))

enum radv_nggc_settings {
   radv_nggc_none = 0,
   radv_nggc_cull_face_negative_determinant = 1 << 0,
   radv_nggc_cull_face_positive_determinant = 1 << 1,
   radv_nggc_small_primitives = 1 << 2,
   radv_nggc_clip_cull_distances = 1 << 3,
};

static inline bool
radv_nggc_disabled_for_pipeline_queries(unsigned active_pipeline_queries,
                                        VkQueryPipelineStatisticFlags inherited_pipeline_statistics)
{
   return active_pipeline_queries > 0 ||
          (inherited_pipeline_statistics &
           (VK_QUERY_PIPELINE_STATISTIC_CLIPPING_INVOCATIONS_BIT |
            VK_QUERY_PIPELINE_STATISTIC_CLIPPING_PRIMITIVES_BIT)) != 0;
}

enum radv_shader_query_state {
   radv_shader_query_none = 0,
   radv_shader_query_pipeline_stat = 1 << 0,
   radv_shader_query_prim_gen = 1 << 1,
   radv_shader_query_prim_xfb = 1 << 2,
};

enum radv_required_subgroup_size {
   RADV_REQUIRED_NONE = 0,
   RADV_REQUIRED_WAVE32 = 1,
   RADV_REQUIRED_WAVE64 = 2,
};

struct radv_shader_stage_key {
   uint8_t subgroup_required_size : 2; /* radv_required_subgroup_size */
   uint8_t subgroup_require_full : 1;  /* whether full subgroups are required */
   uint8_t subgroup_allow_varying : 1; /* whether subgroup size can differ from the api constant */

   uint8_t storage_robustness2 : 1;
   uint8_t uniform_robustness2 : 1;
   uint8_t vertex_robustness1 : 1;

   uint8_t optimisations_disabled : 1;
   uint8_t keep_statistic_info : 1;
   uint8_t keep_executable_info : 1;
   uint8_t keep_shader_arg_info : 1;
   uint8_t view_index_from_device_index : 1;
   uint8_t multiview : 1;
   uint8_t descriptor_heap : 1;

   /* Shader version (up to 8) to force re-compilation when RADV_BUILD_ID_OVERRIDE is enabled. */
   uint8_t version : 3;

   /* Whether the mesh shader is used with a task shader. */
   uint8_t has_task_shader : 1;

   /* Whether the shader can be bound by an indirect execution set (DGC). */
   uint8_t indirect_bindable : 1;

   uint32_t reserved : 13;
};

struct radv_ps_epilog_key {
   uint32_t spi_shader_col_format;

   /* Bitmasks, each bit represents one of the 8 MRTs. */
   uint8_t color_is_int8;
   uint8_t color_is_int10;
   uint8_t enable_mrt_output_nan_fixup;
   uint8_t no_signed_zero;

   uint32_t colors_needed;

   uint32_t colors_written;
   uint8_t color_map[MAX_RTS];
   /* Per MRT, the widths of R, G and B (ac_unorm_round_width) that the FP16_ABGR export to an unblended
    * UNORM target rounds to before the pack (radv_generate_ps_epilog_key). 0: not rounded.
    */
   uint16_t color_round_unorm_bits[MAX_RTS];
   uint8_t spi_shader_z_format : 4;
   bool wave32 : 1;
   bool mrt0_is_dual_src : 1;
   bool has_depth_output : 1;
   bool has_stencil_output : 1;
   bool has_sample_mask_output : 1;
   bool ignore_depth_output : 1;
   bool ignore_stencil_output : 1;
   bool lower_1bit_sample_mask_to_discard : 1;
   bool alpha_to_coverage_via_mrtz : 1;
   bool alpha_to_one : 1;
   uint32_t reserved : 18;
};

struct radv_spirv_to_nir_options {
   uint32_t lower_view_index_to_zero : 1;
   uint32_t lower_view_index_to_device_index : 1;
};

struct radv_graphics_state_key {
   uint32_t lib_flags : 4; /* VkGraphicsPipelineLibraryFlagBitsEXT */

   uint32_t vrs_may_be_enabled : 1;
   uint32_t adjust_frag_coord_z : 1;
   uint32_t custom_sample_locs_may_be_enabled : 1;
   uint32_t dynamic_rasterization_samples : 1;
   uint32_t dynamic_provoking_vtx_mode : 1;
   uint32_t smooth_lines_may_be_enabled : 1;
   uint32_t dcc_decompress_gfx11 : 1;
   /* BC250 barycentrics: the provoking vertex mode is dynamic (any last
    * pre-rasterization stage; dynamic_provoking_vtx_mode is only set for NGG VS, GS
    * and Mesh, not TES). */
   uint32_t bc250_ps_dynamic_provoking : 1;
   /* radv_no16.h: an admitted 16-sample request without attachments. */
   uint32_t no16_logical16 : 1;
   uint32_t has_vrs_ds_export_bug : 1;
   /* BC250 SW-VRS Tier 1: dynamic FSR compiles a fast 1x1 PS first and retains
    * post-link FS NIR to compile the SW-VRS PS variant lazily on first non-1x1 draw. */
   uint32_t bc250_sw_vrs_lazy : 1;
   uint32_t reserved : 9;

   /* Private D3D TIR state participates in shader and pipeline cache keys. */
   uint8_t tir_forced_samples;
   bool bc250_pgp_so_capture;
   bool tir_dynamic_output;
   uint8_t tir_output_samples;
   uint16_t tir_output_mask;

   struct {
      uint8_t topology;
   } ia;

   struct {
      uint32_t attributes_valid;
      uint32_t instance_rate_inputs;
      uint32_t instance_rate_divisors[MAX_VERTEX_ATTRIBS];
      uint8_t vertex_attribute_formats[MAX_VERTEX_ATTRIBS];
      uint32_t vertex_attribute_bindings[MAX_VERTEX_ATTRIBS];
      uint32_t vertex_attribute_offsets[MAX_VERTEX_ATTRIBS];
      uint8_t vertex_binding_align[MAX_VBS];
   } vi;

   struct {
      unsigned patch_control_points;
   } ts;

   struct {
      uint32_t provoking_vtx_last : 1;
      uint32_t cull_mode : 2;
      bool skip_ngg_cull_face : 1;
      bool skip_all_ngg_culling : 1;
      bool rasterizer_discard : 1;
      bool polygon_mode_unknown : 1;
      uint8_t polygon_mode : 2; /* VK_POLYGON_MODE_FILL/LINE_POINT */
      uint8_t rasterized_stream : 2;
   } rs;

   struct {
      bool sample_shading_enable : 1;
      bool max_sample_shading_enable : 1;
      bool alpha_to_coverage_unknown : 1;
      bool alpha_to_coverage_enable : 1;
      bool alpha_to_one_enable : 1;
      uint8_t rasterization_samples;
      uint8_t ps_iter_samples; /* 0 if dynamic */
      float min_sample_shading;
   } ms;

   struct vs {
      bool has_prolog;
   } vs;

   struct {
      struct radv_ps_epilog_key epilog;
      bool force_vrs_enabled;
      bool color_outputs_need_epilog;
      bool depth_output_needs_epilog;
      bool stencil_output_needs_epilog;
      bool sample_mask_output_needs_epilog;
      bool mrt0_alpha_is_dead;
   } ps;
};

#define SET_SGPR_FIELD(field, value) (((unsigned)(value) & field##__MASK) << field##__SHIFT)

#define TCS_OFFCHIP_LAYOUT_NUM_PATCHES__SHIFT           0
#define TCS_OFFCHIP_LAYOUT_NUM_PATCHES__MASK            0x7f
#define TCS_OFFCHIP_LAYOUT_PATCH_VERTICES_IN__SHIFT     7
#define TCS_OFFCHIP_LAYOUT_PATCH_VERTICES_IN__MASK      0x1f
#define TCS_OFFCHIP_LAYOUT_TCS_MEM_ATTRIB_STRIDE__SHIFT 12
#define TCS_OFFCHIP_LAYOUT_TCS_MEM_ATTRIB_STRIDE__MASK  0x1f
#define TCS_OFFCHIP_LAYOUT_NUM_LS_OUTPUTS__SHIFT        17
#define TCS_OFFCHIP_LAYOUT_NUM_LS_OUTPUTS__MASK         0x3f
#define TCS_OFFCHIP_LAYOUT_NUM_HS_OUTPUTS__SHIFT        23
#define TCS_OFFCHIP_LAYOUT_NUM_HS_OUTPUTS__MASK         0x3f
#define TCS_OFFCHIP_LAYOUT_PRIMITIVE_MODE__SHIFT        29
#define TCS_OFFCHIP_LAYOUT_PRIMITIVE_MODE__MASK         0x03
#define TCS_OFFCHIP_LAYOUT_TES_READS_TF__SHIFT          31
#define TCS_OFFCHIP_LAYOUT_TES_READS_TF__MASK           0x01

#define TES_STATE_NUM_PATCHES__SHIFT      0
#define TES_STATE_NUM_PATCHES__MASK       0xff
#define TES_STATE_TCS_VERTICES_OUT__SHIFT 8
#define TES_STATE_TCS_VERTICES_OUT__MASK  0xff
#define TES_STATE_NUM_TCS_OUTPUTS__SHIFT  16
#define TES_STATE_NUM_TCS_OUTPUTS__MASK   0xff

#define NGG_LDS_LAYOUT_GS_OUT_VERTEX_BASE__SHIFT 0
#define NGG_LDS_LAYOUT_GS_OUT_VERTEX_BASE__MASK  0xffff

#define NGG_STATE_NUM_VERTS_PER_PRIM__SHIFT 0
#define NGG_STATE_NUM_VERTS_PER_PRIM__MASK  0x7
#define NGG_STATE_PROVOKING_VTX__SHIFT      3
#define NGG_STATE_PROVOKING_VTX__MASK       0x7
#define NGG_STATE_QUERY__SHIFT              6
#define NGG_STATE_QUERY__MASK               0x7
/* radv_no16.h SPLIT16: set in pass 1, where the vertex shader skips its memory writes. */
#define NGG_STATE_NO16_PASS__SHIFT          9
#define NGG_STATE_NO16_PASS__MASK           0x1

#define PS_STATE_NUM_SAMPLES__SHIFT  0
#define PS_STATE_NUM_SAMPLES__MASK   0xf
#define PS_STATE_SMOOTH_LINES__SHIFT 4
#define PS_STATE_SMOOTH_LINES__MASK  0x1
#define PS_STATE_PS_ITER_MASK__SHIFT 5
#define PS_STATE_PS_ITER_MASK__MASK  0xff
/* radv_no16.h SPLIT16: the logical sample index of hardware sample h is h + NO16_BASE. */
#define PS_STATE_NO16_BASE__SHIFT    13
#define PS_STATE_NO16_BASE__MASK     0xf
/* BC-250 software VRS Tier 1: bit 0 = rate_x (0:1px, 1:2px), bit 1 = rate_y (0:1px, 1:2px). */
#define PS_STATE_SW_VRS_RATE__SHIFT  17
#define PS_STATE_SW_VRS_RATE__MASK   0x3
/* BC-250 software VRS Tier 1 GDS fallback query-active flag (used when !use_shader_query_buf). */
#define PS_STATE_SW_VRS_QUERY__SHIFT 19
#define PS_STATE_SW_VRS_QUERY__MASK  0x1
/* gap: bits 20:21 */
#define PS_STATE_RAST_PRIM__SHIFT               22
#define PS_STATE_RAST_PRIM__MASK                0x3
#define PS_STATE_USE_FLOAT_FRAG_COORD_XY__SHIFT 24
#define PS_STATE_PROVOKING_LAST__SHIFT          27
#define PS_STATE_PROVOKING_LAST__MASK           0x1
#define PS_STATE_USE_FLOAT_FRAG_COORD_XY__MASK  0x1
#define PS_STATE_USE_QUAD_POS__SHIFT            25
#define PS_STATE_USE_QUAD_POS__MASK             0x1
#define PS_STATE_USE_SAMPLE_MASK_IN__SHIFT      26
#define PS_STATE_USE_SAMPLE_MASK_IN__MASK       0x1
/* gap: bits 27:29 */
#define PS_STATE_FRONT_FACE_SELECT__SHIFT 30 /* 0=sysval, 1=front, -1=back; sign-extended */
#define PS_STATE_FRONT_FACE_SELECT__MASK  0x3

/* For AC_UD_CS_STATE */
#define CS_STATE_IS_COMPUTE_QUEUE__SHIFT 0
#define CS_STATE_IS_COMPUTE_QUEUE__MASK  0x1

struct radv_shader_layout {
   uint32_t num_sets;

   struct {
      struct radv_descriptor_set_layout *layout;
      uint32_t dynamic_offset_start;
   } set[MAX_SETS];

   bool use_dynamic_descriptors;

   bool independent_sets;

   const VkShaderDescriptorSetAndBindingMappingInfoEXT *mapping;
};

struct radv_shader_stage {
   mesa_shader_stage stage;
   mesa_shader_stage next_stage;

   struct {
      const struct vk_object_base *object;
      const char *data;
      uint32_t size;
   } spirv;

   const char *entrypoint;
   const VkSpecializationInfo *spec_info;

   blake3_hash shader_blake3;

   nir_shader *nir;
   bool bc250_split_mesh; /* Requires successful private-vertex expansion. */
   /* BC250 Mesh LDS fit (radv_graphics_pipeline_init retries a pipeline whose
    * expanded Mesh shader does not fit in LDS). Inputs of a retry: */
   bool bc250_fit_reclaim; /* Drop dead shared-variable copies before the expansion layout. */
   bool bc250_fit_allow_scratch; /* Allow RING_MS_SCRATCH VRAM staging when expansion exceeds 28 KiB LDS. */
   uint8_t bc250_fit_min_pieces; /* Split into at least this many pieces (0/1: normal policy). */
   /* Outputs of an attempt: */
   uint8_t bc250_split_pieces; /* Pieces of the split (0: not split). */
   bool bc250_split_flat_index; /* Split piece index comes from workgroup_index (direct_split or task_grid_fold). */
   bool bc250_split_piece_zero_lds; /* Piece-0 flag stored in LDS by radv_bc250_split_mesh (prep-free piece_select). */
   uint32_t bc250_split_piece_zero_lds_addr;
   bool bc250_split_pre_cull_prims_lds; /* Pre-cull slice primitive count stored in LDS by radv_bc250_split_mesh. */
   uint32_t bc250_split_pre_cull_prims_lds_addr;
   bool bc250_lds_refused; /* Refused because the expanded outputs do not fit in LDS. */
   bool bc250_lds_needs_scratch; /* Per-vertex staging alone exceeds 28 KiB LDS (piece splitting cannot shrink it). */
   bool bc250_scratch_overflow; /* Combined VRAM staging + scratch-ring outputs exceeded AC_MESH_SCRATCH_ENTRY_BYTES. */
   uint32_t bc250_scratch_staging_bytes; /* Bytes reserved at start of RING_MS_SCRATCH for pre-expansion staging. */
   bool bc250_dead_shared; /* The expansion found dead shared-variable copies to drop. */
   bool bc250_expanded; /* Mesh outputs were staged by radv_bc250_expand_primitive_attributes. */
   bool bc250_empty_output; /* Mesh shader proven to output nothing (both counts literally zero). */
   /* The expansion gave every primitive its own consecutive vertices (no compact vertex map),
    * RADV_BC250_MESH_IMPLICIT_TRIS. */
   bool bc250_private_tris;
   /* Primitive index staging of the expanded shader (LDS offset, array stride, component bytes,
    * logical vertices), for BC250_MESH_NIR_DUMP. */
   uint32_t bc250_index_staging[4];
   /* The expansion used the base driver's compact vertex map (BC250_COMPACT_VERTICES). */
   bool bc250_compact_map;
   /* Output locations the expansion turned from per-primitive into flat per-vertex. */
   uint64_t bc250_pp_locations;
   /* RADV_BC250_MESH_COMPACT candidate: corners owning the per-primitive payload
    * (bit 0 corner 0, bit 2 corner 2), and whether the lowering applied it. */
   bool bc250_compact;
   bool bc250_safe_direct;
   bool bc250_safe_fast;
   /* RADV_BC250_MESH_PP_DIRECT: per-primitive generic outputs on the fast route (bit 0) with the provoking
    * corner (bits 1-2: 0 or 2) owning a fresh export slot that carries them as flat attributes. */
   uint8_t bc250_pp_direct;
   bool bc250_safe_stats;
   bool bc250_safe_owned;
   bool bc250_safe_bary_affine;
   bool bc250_safe_bary_tiny; /* Proven private connectivity; no second remap. */
   bool bc250_ordered_export;
   uint8_t bc250_compact_owned;
   bool bc250_compact_applied;
   bool bc250_autocull; /* RADV_BC250_MESH_AUTOCULL candidate (radv_bc250_mesh_autocull_candidate). */
   /* RADV_BC250_MESH_CULLDIST_CULL: autocull candidate that writes cull distances: they are culled
    * in the shader and not exported (the size policy is then the one-wave rule). */
   bool bc250_autocull_culldist;
   bool bc250_amd_mesh; /* RADV_BC250_MESH_AMD route part: no split, no expansion, native draws. */
   bool bc250_amd_size; /* RADV_BC250_MESH_AMD size part: AMP = THDS = T, workgroup align(T, wave). */
   bool bc250_amd_reuse; /* RADV_BC250_MESH_AMD reuse part: VGT_REUSE_OFF = 1 while bound. */
   bool bc250_fl0; /* RADV_BC250_MESH_FL0: GS_FAST_LAUNCH=0 launch, PRIM_AMP_FACTOR covers the workgroup. */
   bool bc250_task_replay; /* Mesh replayed by the base driver's hybrid/synthetic Task producer. */
   bool bc250_imported_nir; /* NIR came from a graphics pipeline library (never merged). */
   uint8_t bc250_merge_k; /* RADV_BC250_MESH_MERGE: API workgroups per hardware subgroup (0 = not merged). */
   uint8_t bc250_merge_s; /* RADV_BC250_MESH_MERGE: lane stride of one API workgroup. */
   bool bc250_merge_dims; /* RADV_BC250_MESH_MERGE option A: dims user SGPR (see radv_shader_info). */
   /* BC250 barycentrics: the two generic slots this last pre-rasterization stage
    * exports its position to (radv_nir_bc250_export_bary_ref), 0 if none. */
   uint64_t bc250_bary_ref_mask;
   int8_t bc250_bary_raw_slot;
   int8_t bc250_bary_flat_slot;
   nir_shader *gs_copy_shader;
   nir_shader *internal_nir; /* meta shaders */

   /* Post-link pre-SW-VRS FS NIR captured for lazy SW-VRS specialization (malloc-owned). */
   void *bc250_sw_vrs_nir;
   size_t bc250_sw_vrs_nir_size;
   /* BC-250 SW-VRS Tier 2 per-primitive rate route (radv_bc250_vrs_route.h). */
   uint16_t bc250_psr_route;

   struct radv_shader_info info;
   struct radv_shader_args args;
   struct radv_shader_stage_key key;

   VkPipelineCreationFeedback feedback;

   /* Why the compilation of this stage gave no shader, when the reason is not a failed allocation: the result that
    * the creation of the pipeline or shader object returns. VK_SUCCESS otherwise.
    */
   VkResult compile_result;

   struct radv_shader_layout layout;
};

/* The result of a stage whose compilation gave no shader: the reason that the compiler recorded, otherwise the given
 * result of a failed allocation.
 */
static inline VkResult
radv_shader_stage_failure(const struct radv_shader_stage *stage, VkResult allocation_failure)
{
   return stage->compile_result != VK_SUCCESS ? stage->compile_result : allocation_failure;
}

static inline struct radv_spirv_to_nir_options
radv_get_graphics_spirv_to_nir_options(const struct radv_shader_stage *stage)
{
   return (struct radv_spirv_to_nir_options){
      .lower_view_index_to_zero = !stage->key.multiview,
      .lower_view_index_to_device_index = stage->key.view_index_from_device_index,
   };
}

static inline bool
radv_is_last_vgt_stage(const struct radv_shader_stage *stage)
{
   return (stage->info.stage == MESA_SHADER_VERTEX || stage->info.stage == MESA_SHADER_TESS_EVAL ||
           stage->info.stage == MESA_SHADER_GEOMETRY || stage->info.stage == MESA_SHADER_MESH) &&
          (stage->info.next_stage == MESA_SHADER_FRAGMENT || stage->info.next_stage == MESA_SHADER_NONE);
}

struct radv_vs_prolog_key {
   /* All the fields are pre-masked with BITFIELD_MASK(num_attributes).
    * Some of the fields are pre-masked by other conditions. See lookup_vs_prolog.
    */
   uint32_t instance_rate_inputs;
   uint32_t nontrivial_divisors;
   uint32_t zero_divisors;
   uint32_t post_shuffle;
   /* Having two separate fields instead of a single uint64_t makes it easier to remove attributes
    * using bitwise arithmetic.
    */
   uint32_t alpha_adjust_lo;
   uint32_t alpha_adjust_hi;
   uint8_t formats[MAX_VERTEX_ATTRIBS];
   unsigned num_attributes;
   uint32_t misaligned_mask;
   uint32_t unaligned_mask;
   bool as_ls;
   bool is_ngg;
   bool wave32;
   mesa_shader_stage next_stage;
};

enum radv_shader_binary_type { RADV_BINARY_TYPE_LEGACY, RADV_BINARY_TYPE_RTLD };

struct radv_shader_binary {
   uint32_t type; /* enum radv_shader_binary_type */

   struct ac_shader_config config;
   struct radv_shader_info info;

   /* Self-referential size so we avoid consistency issues. */
   uint32_t total_size;
};

struct radv_shader_binary_legacy {
   struct radv_shader_binary base;
   uint32_t code_size;
   uint32_t exec_size;
   uint32_t ir_size;
   uint32_t disasm_size;
   uint32_t stats_size;
   uint32_t debug_info_size;
   uint32_t symbols_size;
   uint32_t padding;

   /* data has size of stats_size + code_size + symbols_size + ir_size + disasm_size + 2,
    * where the +2 is for 0 of the ir strings. */
   uint8_t data[0];
};
static_assert(sizeof(struct radv_shader_binary_legacy) == offsetof(struct radv_shader_binary_legacy, data),
              "Unexpected padding");

struct radv_shader_binary_rtld {
   struct radv_shader_binary base;
   unsigned elf_size;
   unsigned llvm_ir_size;
   uint8_t data[0];
};

struct radv_shader_part_binary {
   struct {
      uint32_t spi_shader_col_format;
      uint32_t cb_shader_mask;
      uint32_t db_shader_control;
      uint32_t spi_shader_z_format;
   } info;

   uint8_t num_sgprs;
   uint8_t num_vgprs;
   unsigned code_size;
   unsigned exec_size;
   unsigned disasm_size;

   /* Self-referential size so we avoid consistency issues. */
   uint32_t total_size;

   uint8_t data[0];
};

enum radv_shader_arena_type { RADV_SHADER_ARENA_DEFAULT, RADV_SHADER_ARENA_REPLAYABLE, RADV_SHADER_ARENA_REPLAYED };

struct radv_shader_arena {
   struct list_head list;
   struct list_head entries;
   uint32_t size;
   struct radeon_winsys_bo *bo;
   char *ptr;
   enum radv_shader_arena_type type;
};

union radv_shader_arena_block {
   struct list_head pool;
   struct {
      /* List of blocks in the arena, sorted by address. */
      struct list_head list;
      /* For holes, a list_head for the free-list. For allocations, freelist.prev=NULL and
       * freelist.next is a pointer associated with the allocation.
       */
      struct list_head freelist;
      struct radv_shader_arena *arena;
      uint32_t offset;
      uint32_t size;
      uint64_t bc250_trace_allocation; /* CPU diagnostic identity, not cached. */
   };
};

struct radv_shader_free_list {
   uint8_t size_mask;
   struct list_head free_lists[RADV_SHADER_ALLOC_NUM_FREE_LISTS];
};

struct radv_serialized_shader_arena_block {
   uint32_t offset;
   uint32_t size;
   uint64_t arena_va;
   uint32_t arena_size;
};

struct radv_shader_binary_debug_info {
   enum radv_shader_binary_type type;

   char *disasm_string;
   char *ir_string;
   struct amd_stats *statistics;
   struct ac_shader_debug_info *debug_info;
   uint32_t debug_info_count;
};

struct radv_shader_debug_info {
   /* These are uncached. */
   bool dump_shader;
   uint32_t stages; /* mesa_shader_stage */

   /* The rest of these are cached. */
   char *spirv;
   uint32_t spirv_size;
   char *nir_string;
   char *args_string;
};

/* bc250: how a shader takes its push constants, precomputed when it is created (radv_precompute_registers), so that
 * radv_emit_push_constants_per_stage emits them from this block alone instead of scanning the inline push constant
 * mask and looking up the user SGPR locations of the shader info at every flush. */
struct radv_shader_push_const_regs {
   uint32_t inline_reg;  /* SH register of the first inline push constant SGPR */
   uint32_t ptr_reg;     /* SH register of the push constants pointer, 0 when the shader takes none */
   uint8_t inline_count; /* inline push constant SGPRs, 0 when none */
   uint8_t inline_dwords[AC_MAX_INLINE_PUSH_CONSTS]; /* the push constant dword each of them takes, in order */
};

struct radv_shader {
   struct vk_pipeline_cache_object base;

   simple_mtx_t replay_mtx;
   bool has_replay_alloc;

   struct radeon_winsys_bo *bo;
   union radv_shader_arena_block *alloc;
   uint64_t va;

   uint64_t upload_seq;
   uint64_t bc250_trace_upload;
   bool bc250_trace_target;
   char bc250_trace_code[BLAKE3_HEX_LEN];

   struct ac_shader_config config;
   uint32_t code_size;
   uint32_t exec_size;
   struct radv_shader_info info;
   struct radv_shader_regs regs;
   struct radv_shader_push_const_regs push_const_regs;
   uint32_t max_waves;

   blake3_hash hash;

   struct radv_shader_debug_info dbg;

   struct radv_shader_binary *binary;
};

struct radv_shader_part {
   uint32_t ref_count;

   union {
      struct radv_vs_prolog_key vs;
      struct radv_ps_epilog_key ps;
   } key;

   uint64_t va;

   struct radeon_winsys_bo *bo;
   union radv_shader_arena_block *alloc;
   uint32_t code_size;
   uint32_t rsrc1;
   bool nontrivial_divisors;
   uint32_t spi_shader_col_format;
   uint32_t cb_shader_mask;
   uint32_t db_shader_control;
   uint32_t spi_shader_z_format;
   uint32_t inst_pref_size;
   uint64_t upload_seq;

   /* debug only */
   char *disasm_string;
};

struct radv_shader_part_cache_ops {
   uint32_t (*hash)(const void *key);
   bool (*equals)(const void *a, const void *b);
   struct radv_shader_part *(*create)(struct radv_device *device, const void *key);
};

struct radv_shader_part_cache {
   simple_mtx_t lock;
   struct radv_shader_part_cache_ops *ops;
   struct set entries;
};

struct radv_shader_dma_submission {
   struct list_head list;

   struct radv_cmd_stream *cs;
   struct radeon_winsys_bo *bo;
   uint64_t bo_size;
   char *ptr;

   /* The semaphore value to wait for before reusing this submission. */
   uint64_t seq;
};

struct radv_ps_epilog_format_info {
   struct ac_spi_color_formats spi_color_formats;
   uint8_t colormask;
   bool ignores_signed_zero;
   bool is_int8;
   bool is_int10;
   bool is_float32;
   /* The widths of R, G and B (ac_unorm_round_width) that an FP16_ABGR export rounds to, or 0. */
   uint16_t unorm_round_bits;
};

struct radv_compiler_info {
   /* Hardware info */
   const struct ac_compiler_info *ac;

   struct {
      uint32_t address32_hi;
      uint32_t instr_prefetch_distance : 8;
      uint32_t rbplus_allowed : 1;
      uint32_t address_prt_wa_control_bit : 8;
      uint32_t bc250_output_regions : 1;
      /* GFX1013 barycentrics (radv_physical_device::bc250_barycentrics). */
      uint32_t bc250_barycentrics : 1;
      /* RADV_BC250_DIAG_BARY_NO_REF: no vertex-order reference (rotation 0), for A/B tests. */
      uint32_t bc250_bary_no_ref : 1;
      /* GFX1013 no-op VRS (radv_physical_device::bc250_vrs_noop, RADV_BC250_VRS_NOOP): shading
       * rate outputs stripped, shading rate reads are 0 (radv_nir_bc250_vrs_noop). */
      uint32_t bc250_vrs_noop : 1;
      /* BC250 Mesh clip/cull distances (radv_physical_device::bc250_native_mesh only):
       * RADV_BC250_MESH_CLIPCULL_CONST (default 1): constant non-negative distances are removed
       * before the BC250 rewrites (radv_bc250_mesh_clip_cull_const). */
      uint32_t bc250_mesh_cc_const : 1;
      /* RADV_BC250_MESH_CULLDIST_CULL (default 1): cull distances are culled in the shader
       * (autocull) and not exported, as VS NGG culling does. */
      uint32_t bc250_mesh_culldist_cull : 1;
      /* RADV_BC250_MESH_ALLOW_POS1 (default 0): admit Mesh pipelines that still export clip/cull
       * distance position vectors (POS1/POS2; not hardware-proven, for hardware gates only). */
      uint32_t bc250_mesh_allow_pos1 : 1;
      /* RADV_BC250_MESH_REFERENCE=1 (GFX1013, default off): Mesh pipelines that the raw route
       * (radv_bc250_mesh_amd_route) admits are compiled and drawn exactly as the reference driver
       * (mesa 26.1.4 + the bc250 Mesh patch) draws them: PRIM_AMP_FACTOR = declared primitives,
       * workgroup max(V, P, API threads), output counts always broadcast through LDS, a one-position
       * fully-culled dummy, GE_CNTL.VERT_GRP_SIZE clamped (radv_bc250_mesh_reference). */
      uint32_t bc250_mesh_reference : 1;
      /* RADV_BC250_MESH_REFERENCE_CULLDIST=keep (default with the reference mode): clip/cull
       * distances of raw-route Mesh shaders are kept and exported as POS1, like the reference
       * driver; strip = RADV_BC250_MESH_CLIPCULL_CONST first, as the normal path does. */
      uint32_t bc250_mesh_reference_keep_cd : 1;
      /* GFX1013, on by default (RADV_BC250_MESH_WAVE_SYNC=0 turns it off for A/B): Mesh waves that run no
       * API invocations (hardware workgroup larger than the API workgroup, e.g. split/expanded pieces) stop
       * following the API barriers at an exact barrier total published by the API waves. The upstream
       * "waves in flight == 0" check can observe the API waves' decrement in the same barrier epoch and end
       * one barrier early; the extra wave then runs one barrier ahead, reads the output counts before
       * wave 0 wrote them and skips a barrier the API waves wait at (FF7 Rebirth hang, live dump). */
      uint32_t bc250_mesh_wave_sync : 1;
      /* RADV_BC250_MESH_SAFE_COMPACT (with RADV_BC250_MESH_SAFE_ADAPTIVE): a workgroup whose surviving
       * triangles, after deleting the vertices they do not reference, keep backjump <= 31 exports only
       * those vertices, renumbered in order, and its survivors in order (ac_nir_lower_ngg_mesh). */
      uint32_t bc250_mesh_safe_compact : 1;
      /* RADV_BC250_MESH_DEAD_PAYLOAD: a Mesh shader that declares a task payload but never accesses
       * it drops the declaration, so it is not treated as a payload consumer (radv_shader.c). */
      uint32_t bc250_mesh_dead_payload : 1;
      /* RADV_BC250_MESH_PIECE_PRIMID: the safe direct pieces accept a fragment shader reading
       * PrimitiveId when the Mesh shader writes it per primitive (each piece keeps the written value). */
      uint32_t bc250_mesh_piece_primid : 1;
      /* RADV_BC250_MESH_FAIL_CLOSED: a Mesh pipeline that ends up on no protected route (not safe direct,
       * ordered, split or expanded) is refused instead of drawing the raw API connectivity; the
       * refused-pipeline retry may still split it (radv_pipeline_graphics.c). */
      uint32_t bc250_mesh_fail_closed : 1;
      /* GFX1013 software VRS Tier 1 (radv_physical_device::bc250_sw_vrs, RADV_BC250_SW_VRS). */
      uint32_t bc250_sw_vrs : 1;
   } hw;

   /* Misc values included as part of the cache key */
   struct {
      /* Shader features */
      uint32_t use_llvm : 1;
      uint32_t use_ngg : 1;
      uint32_t use_ngg_culling : 1;
      uint32_t nggc_max_ps_params : 4;
      uint32_t no_ngg_gs : 1;
      uint32_t load_grid_size_from_user_sgpr : 1;
      uint32_t bc250_native_mesh : 1;
      uint32_t bc250_native_task : 1;
      uint32_t bc250_expand_primitives : 1;
      uint32_t bc250_split_mesh : 1;
      uint32_t bc250_direct_split : 1;
      uint32_t emulate_ngg_gs_query_pipeline_stat : 1;
      uint32_t primitives_generated_query : 1;
      uint32_t mesh_shader_queries : 1;
      uint32_t use_shader_query_buf : 1;
      uint32_t image_2d_view_of_3d : 1;
      uint32_t use_fmask : 1;
      uint32_t force_64_byte_sampled_image : 1;
      uint32_t robust_buffer_access : 1; /* Only used by LLVM. */
      uint32_t mitigate_smem_oob : 1;
      uint32_t mitigate_smem_with_null_prt : 1;
      uint32_t bvh8 : 1;
      uint32_t no_rt : 1;
      uint32_t rt_cps : 1;
      uint32_t clear_lds : 1;
      uint32_t disable_aniso_single_level : 1;
      uint32_t disable_shrink_image_store : 1;
      uint32_t disable_sinking_load_input_fs : 1;
      uint32_t disable_trunc_coord : 1;
      uint32_t emulate_point_rounding : 1;
      uint32_t enable_mrt_output_nan_fixup : 1;
      uint32_t emulate_rt : 1;
      uint32_t split_fma : 1;
      uint32_t ssbo_non_uniform : 1;
      uint32_t tex_non_uniform : 1;
      uint32_t lower_terminate_to_discard : 1;
      uint32_t no_implicit_varying_subgroup_size : 1;
      uint32_t force_nan_preserve_min_max : 1;
      uint32_t force_exact_glsl_fma : 1;
      uint32_t enable_custom_border_on_compute_queue : 1;
      uint32_t gfx10_descriptor_alias_robust : 1;
      uint32_t nir_debug_info : 1;
      uint32_t use_elf : 1;
      uint32_t bc250_compute_cu_mode : 1;
      uint32_t bc250_cull_compact : 1;
      uint32_t bc250_pack_triangle_vertices : 1;
      uint32_t bc250_balanced_slices : 1;
      uint32_t bc250_single_piece : 1;
      uint32_t bc250_cache_plan : 1;
      uint32_t bc250_parallel_cull : 1;
      uint32_t bc250_compact_vertices : 1;
      uint32_t bc250_output_regions : 1;
      uint32_t bc250_mesh_amd : 1; /* RADV_BC250_MESH_AMD route part: no split/expansion, native draws. */
      uint32_t bc250_mesh_amd_size : 1; /* RADV_BC250_MESH_AMD size part: PRIM_AMP = THDS = T. */
      uint32_t bc250_mesh_amd_reuse : 1; /* RADV_BC250_MESH_AMD reuse part: VGT_REUSE_OFF = 1. */
      uint32_t bc250_mesh_fl0 : 1; /* RADV_BC250_MESH_FL0: launch mesh-only Mesh with GS_FAST_LAUNCH=0. */
      uint32_t bc250_mesh_alloc_barrier : 1; /* RADV_BC250_MESH_ALLOC_BARRIER: s_barrier right before GS_ALLOC_REQ. */
      uint32_t bc250_mesh_min2waves : 1; /* RADV_BC250_MESH_MIN2WAVES: raw Mesh workgroups span >= 2 waves. */
      uint32_t bc250_mesh_fast : 1; /* RADV_BC250_MESH_FAST: fast launch 0 + raw for > 64 triangles. */
      uint32_t bc250_mesh_merge : 1; /* RADV_BC250_MESH_MERGE: K small Mesh workgroups per subgroup. */
      uint32_t bc250_mesh_merge_prep : 1; /* RADV_BC250_MESH_MERGE_INDIRECT=a: prepped indirect (option A). */
      uint32_t bc250_mesh_autocull : 1; /* RADV_BC250_MESH_AUTOCULL: cull expanded Mesh triangles in the epilogue. */
      uint32_t bc250_mesh_autocull_all : 1; /* RADV_BC250_MESH_AUTOCULL_ALL: autocull every candidate size. */
      uint32_t bc250_mesh_compact_lds : 1; /* RADV_BC250_MESH_COMPACT_LDS: smaller LDS layout for expanded Mesh. */
      uint32_t bc250_split_prep_free : 1; /* RADV_BC250_SPLIT_PREP_FREE: direct split shaders carry the piece select. */
      uint32_t bc250_mesh_implicit_tris : 1; /* RADV_BC250_MESH_IMPLICIT_TRIS: derived expanded Mesh connectivity. */
      /* VK_EXT_opacity_micromap is enabled: ray queries use opacity micromaps without an execution mode. */
      uint32_t ray_query_opacity_micromap : 1;
      uint32_t msrtss : 1;
      uint32_t d3d_sample_shading_semantics : 1;
      /* Default MESA_SHADER_MESH to Wave32 on GFX11+ while keeping GE stages Wave64. */
      uint32_t ms_wave32 : 1;
      /* Fill the third word: every byte is hashed and serialized. */
      uint32_t padding : 23;

      int32_t force_aniso;

      uint32_t family; /* CHIP_UNKNOWN unless LLVM is used. */

      /* Wave/subgroup sizes */
      uint8_t ge_wave_size;
      uint8_t ps_wave_size;
      uint8_t cs_wave_size;
      uint8_t rt_wave_size;

      /* RADV_BC250_PERF_PIECE_PRIMS: per-piece primitive ceiling of the Mesh
       * split (default 63; 0 without BC250 native Mesh). */
      /* RADV_BC250_PERF_PIECE_PRIMS is clamped to 1..85: bit 7 of this byte is free. */
      uint8_t bc250_piece_prims : 7;
      /* RADV_BC250_MESH_SAFE_ADAPTIVE: per-workgroup shared vertices or private corners. */
      uint8_t bc250_mesh_safe_adaptive : 1;
      /* RADV_BC250_MESH_DIRECT_READ: RADV_BC250_DIRECT_READ_* parts (0 when off). */
      uint8_t bc250_mesh_direct_read;
      /* RADV_BC250_MESH_AUTOCULL_WIDE: 0 off, 1 wide size policy with the primitives in
       * one wave, 2 also primitives spanning several waves (radv_shader_info.c). */
      uint8_t bc250_mesh_autocull_wide : 2;
      /* Uses an unused bit in the same byte; all switch-off key bytes stay unchanged. */
      uint8_t bc250_mesh_safe_corners : 1;
      uint8_t bc250_mesh_safe_bary : 1;
      uint8_t bc250_mesh_safe_bary_tiny : 1;
      uint8_t bc250_mesh_safe_bary_affine : 1;
      uint8_t bc250_bary_io16 : 1;
      uint8_t bc250_mesh_safe_bary_last : 1;
      /* Shared byte for compact (bit 0) and safe direct (bit 1). Keeping its position
       * and size preserves every switch-off key byte; the key stays 24 bytes. */
      uint8_t bc250_mesh_compact : 1;
      /* Shares the existing byte; the unset compiler key is unchanged. */
      uint8_t bc250_mesh_safe_direct : 1;
      uint8_t bc250_mesh_safe_parallel : 1;
      uint8_t bc250_mesh_safe_autocull : 1;
      uint8_t bc250_mesh_safe_ordered : 1;
      uint8_t bc250_mesh_safe_fast : 1;
      uint8_t bc250_mesh_safe_owned : 1;
      uint8_t bc250_mesh_safe_pieces : 1;
   } key;

   /* BC-250 switches added after the key and hw words filled up. Included in the cache hash
    * only when non-zero, so the hash with all of them off is unchanged (radv_device_init_cache_key). */
   struct {
      /* RADV_BC250_TASK_GRID_FOLD: a Task launch count without a compile-time bound folds the split
       * pieces into their own grid dimension instead of refusing the pipeline. */
      uint32_t task_grid_fold : 1;
      /* RADV_BC250_MESH_SAFE_PIECES_EXT: more split shapes on the safe pieces: private corners for every
       * split piece (Task pieces included), wave64 for subgroup-free wave32 Mesh shaders, and
       * CullPrimitive (consumed by the split) no longer blocks the shared-vertex piece check. */
      uint32_t safe_pieces_ext : 1;
      /* RADV_BC250_MESH_PP_SHARE: the owned private-corner route shares vertices inside 10-triangle
       * windows; each triangle's provoking corner keeps its own copy (it carries the per-primitive data). */
      uint32_t pp_share : 1;
      /* RADV_BC250_MESH_LEAN_CHECK: skip per-workgroup checks whose result is already known. */
      uint32_t lean_check : 1;
      /* RADV_BC250_MESH_SPLIT_STORES: a split Mesh shader may store to images; the stores run in the
       * first piece only (exactly once per original workgroup). */
      uint32_t split_stores : 1;
      /* RADV_BC250_TASK_TAIL: hybrid Task chunk slots 1..1023 are recorded once per indirect
       * call and called per record; the API DrawID is read from the per-draw slot. */
      uint32_t task_tail : 1;
      /* RADV_BC250_TASK_MULTIVIEW: hybrid Task with a view mask when the Task shader ignores the view. */
      uint32_t task_multiview : 1;
      /* RADV_BC250_MESH_MULTIVIEW_VTX: the inserted multiview layer is exported per vertex. */
      uint32_t mesh_multiview_vtx : 1;
      /* RADV_BC250_MESH_PP_DIRECT: per-primitive generic outputs on the fast local route without expansion. */
      uint32_t pp_direct : 1;
      /* RADV_BC250_MESH_PIECES_65: 65..85-primitive Mesh shaders take the safe pieces. */
      uint32_t pieces65 : 1;
      /* RADV_BC250_MESH_LDS_PLAN: the local slot planner finds first occurrences with an LDS table. */
      uint32_t lds_plan : 1;
      /* RADV_BC250_MESH_LDS_COVER: the local route's coverage words and hole ranks come from LDS. */
      uint32_t lds_cover : 1;
      /* RADV_BC250_MESH_MERGED_CHECK: one ranked check gives the adaptive shared and renumbered results. */
      uint32_t merged_check : 1;
      /* RADV_BC250_MESH_IDXPASS: eligible Mesh draws become an index pass plus an indexed draw. */
      uint32_t idxpass : 1;
      /* RADV_BC250_MESH_CORNER_ALIAS: unchanged, valid primitive streams
       * reuse the original connectivity buffer as their corner source map. */
      uint32_t corner_alias : 1;
      /* Software VRS with the fragment shading rate attachment and combiner state. */
      uint32_t sw_vrs_tier2 : 1;
      uint32_t padding : 16;
   } bc250x;

   /* Debug/tracing */
   struct {
      bool dump_spirv;
      bool dump_backend_ir;
      bool dump_preopt_ir;
      bool dump_nir;
      bool dump_asm;
      bool dump_meta_shaders;
      bool dump_shader_stats;
      VkShaderStageFlags dump_shaders;
      bool check_ir;
      bool printf_enabled;
      bool trap_enabled;
      uint64_t trap_excp_flags;
      struct vk_debug_report *debug_report;
      struct radv_debug_nir *debug_nir;
      simple_mtx_t *shader_dump_mtx;
      bool keep_shader_info;
      bool capture_shaders;
      bool capture_shader_stats;
      uint32_t family; /* For ACO disassembly only */
   } debug;

   struct radv_rra_trace_data *rra_trace;

   /* Cache */
   bool cache_disabled;
   bool enable_nir_cache;
   struct vk_pipeline_cache *mem_cache;
   uint8_t override_compute_shader_version;
   uint8_t override_graphics_shader_version;
   uint8_t override_ray_tracing_shader_version;

   /* Descriptors */
   uint8_t sampled_image_desc_size;
   uint8_t combined_image_sampler_desc_size;
   uint8_t combined_image_sampler_offset;
   uint32_t sampler_descriptor_size;
   uint32_t sampler_descriptor_alignment;
   uint32_t image_descriptor_size;
   uint32_t image_descriptor_alignment;
   uint32_t buffer_descriptor_size;
   uint32_t buffer_descriptor_alignment;

   /* Shader features, included as part of the shader keys */
   struct vk_pipeline_robustness_state device_robustness_state;
   bool smooth_lines;
   bool force_vrs_enabled;

   /* Wave/subgroup sizes */
   uint32_t subgroup_size;
   uint32_t min_subgroup_size;
   uint32_t max_subgroup_size;

   /* NIR/SPIR-V */
   struct spirv_capabilities spirv_caps;
   nir_shader_compiler_options nir_options[MESA_VULKAN_SHADER_STAGES];

   struct radv_ps_epilog_format_info ps_epilog_formats[PIPE_FORMAT_COUNT];
};

struct radv_shader_arenas {
   struct list_head arenas;
   struct hash_table_u64 *capture_replay_vas;
   unsigned shift;
   uint8_t free_list_mask;
   struct radv_shader_free_list free_list;
   struct radv_shader_free_list capture_replay_free_list;
   struct list_head block_obj_pool;
   mtx_t mutex;
};

struct radv_shader_upload {
   mtx_t hw_ctx_mutex;
   struct radeon_winsys_ctx *hw_ctx;
   VkSemaphore sem;
   uint64_t seq;
   struct list_head dma_submissions;
   mtx_t dma_submission_list_mutex;
   cnd_t dma_submission_list_cond;
};

void radv_optimize_nir(struct nir_shader *shader, bool optimize_conservatively);
void radv_optimize_nir_algebraic_early(nir_shader *shader);
void radv_optimize_nir_algebraic_late(nir_shader *shader);
void radv_optimize_nir_algebraic(nir_shader *shader, bool opt_offsets, bool opt_mqsad, enum amd_gfx_level gfx_level);

void radv_shader_choose_subgroup_size(const struct radv_compiler_info *compiler_info, nir_shader *nir,
                                      const struct radv_shader_stage_key *stage_key, unsigned spirv_version);

void radv_shader_stage_key_init(const struct radv_compiler_info *compiler_info, uint32_t required_subgroup_size,
                                struct radv_shader_stage_key *key);

void radv_shader_stage_init(VkShaderStageFlagBits stage, const char *entrypoint, const VkSpecializationInfo *spec_info,
                            const void *pNext, const struct radv_shader_stage_key *key,
                            struct radv_shader_stage *out_stage);

nir_shader *radv_shader_spirv_to_nir(const struct radv_compiler_info *compiler_info, struct radv_shader_stage *stage,
                                     const struct radv_spirv_to_nir_options *options, bool is_internal);

bool radv_shader_lower_descriptor_heaps(nir_shader *nir, const VkShaderDescriptorSetAndBindingMappingInfoEXT *mapping,
                                        struct vk_sampler_state_array *embedded_samplers);

void radv_init_shader_arenas(struct radv_device *device);
void radv_destroy_shader_arenas(struct radv_device *device);
VkResult radv_init_shader_upload_queue(struct radv_device *device);
void radv_destroy_shader_upload_queue(struct radv_device *device);

struct radv_shader_binary_debug_info radv_parse_binary_debug_info(const struct radv_compiler_info *compiler_info,
                                                                  const struct radv_shader_binary *binary);

void radv_free_binary_debug_info(struct radv_shader_binary_debug_info *dbg);

VkResult radv_shader_create_uncached(struct radv_device *device, const struct radv_shader_binary *binary,
                                     bool replayable, struct radv_serialized_shader_arena_block *replay_block,
                                     struct radv_shader_debug_info *dbg, struct radv_shader **out_shader);

void radv_postprocess_nir(const struct radv_compiler_info *compiler_info,
                          const struct radv_graphics_state_key *gfx_state, struct radv_shader_stage *stage);

bool radv_shader_should_clear_lds(const struct radv_compiler_info *compiler_info, const nir_shader *shader);

struct radv_shader_binary *radv_shader_nir_to_asm(const struct radv_compiler_info *compiler_info,
                                                  struct radv_shader_stage *pl_stage, struct nir_shader *const *shaders,
                                                  int shader_count, const struct radv_graphics_state_key *gfx_state);

void radv_shader_dump_asm(const struct radv_compiler_info *compiler_info, struct radv_shader_debug_info *debug,
                          const struct radv_shader_binary *binary, const struct radv_shader_info *info);

char *radv_dump_nir_shaders(const struct radv_compiler_info *compiler_info, struct nir_shader *const *shaders,
                            int shader_count);

VkResult radv_shader_wait_for_upload(struct radv_device *device, uint64_t seq);

union radv_shader_arena_block *radv_alloc_shader_memory(struct radv_device *device, uint32_t size, bool replayable,
                                                        void *ptr);

union radv_shader_arena_block *radv_replay_shader_arena_block(struct radv_device *device,
                                                              const struct radv_serialized_shader_arena_block *src,
                                                              void *ptr);

void radv_free_shader_memory(struct radv_device *device, union radv_shader_arena_block *alloc);

struct radv_shader *radv_create_trap_handler_shader(struct radv_device *device);

struct radv_shader *radv_compile_rt_prolog(struct radv_device *device, struct radv_shader_stage *stage,
                                           struct radv_shader_debug_info *debug);

struct radv_shader_part *radv_shader_part_create(struct radv_device *device, struct radv_shader_part_binary *binary,
                                                 unsigned wave_size);

void radv_aco_fill_compiler_options(struct aco_compiler_options *aco_info,
                                    const struct radv_compiler_info *compiler_info,
                                    const struct radv_shader_stage_key *stage_key,
                                    const struct radv_graphics_state_key *gfx_state, bool should_use_wgp,
                                    bool can_dump_shader);

void radv_aco_build_shader_part(void **bin, const aco_callback_params *params);

void radv_shader_part_destroy(struct radv_device *device, struct radv_shader_part *shader_part);

void radv_shader_part_cache_init(struct radv_shader_part_cache *cache, struct radv_shader_part_cache_ops *ops);
void radv_shader_part_cache_finish(struct radv_device *device, struct radv_shader_part_cache *cache);
struct radv_shader_part *radv_shader_part_cache_get(struct radv_device *device, struct radv_shader_part_cache *cache,
                                                    struct set *local_entries, const void *key);

uint64_t radv_shader_get_va(const struct radv_shader *shader);
struct radv_shader *radv_find_shader(struct radv_device *device, uint64_t pc);

unsigned radv_get_max_waves(const struct radv_device *device, const struct ac_shader_config *conf,
                            const struct radv_shader_info *info);

unsigned radv_get_max_scratch_waves(const struct radv_device *device, struct radv_shader *shader);

const char *radv_get_shader_name(const struct radv_shader_info *info, mesa_shader_stage stage);

bool radv_is_traversal_shader(nir_shader *nir);

bool radv_is_meta_shader(nir_shader *nir);

unsigned radv_get_inst_pref_size(const struct radv_compiler_info *compiler_info, unsigned exec_size);

bool radv_can_dump_shader(const struct radv_compiler_info *compiler_info, nir_shader *nir);

bool radv_can_dump_shader_stats(const struct radv_compiler_info *compiler_info, nir_shader *nir);

/* Returns true on success and false on failure */
bool radv_shader_get_code(struct radv_device *device, const struct radv_shader *shader, void *dest_ptr);
bool radv_shader_upload(struct radv_device *device, struct radv_shader *shader);

extern const struct vk_pipeline_cache_object_ops radv_shader_ops;

static inline struct radv_shader *
radv_shader_ref(struct radv_shader *shader)
{
   vk_pipeline_cache_object_ref(&shader->base);
   return shader;
}

static inline void
radv_shader_unref(struct radv_device *device, struct radv_shader *shader)
{
   vk_pipeline_cache_object_unref((struct vk_device *)device, &shader->base);
}

static inline struct radv_shader_part *
radv_shader_part_ref(struct radv_shader_part *shader_part)
{
   assert(shader_part && shader_part->ref_count >= 1);
   p_atomic_inc(&shader_part->ref_count);
   return shader_part;
}

static inline void
radv_shader_part_unref(struct radv_device *device, struct radv_shader_part *shader_part)
{
   assert(shader_part && shader_part->ref_count >= 1);
   if (p_atomic_dec_zero(&shader_part->ref_count))
      radv_shader_part_destroy(device, shader_part);
}

static inline struct radv_shader_part *
radv_shader_part_from_cache_entry(const void *key)
{
   return container_of(key, struct radv_shader_part, key);
}

static inline unsigned
radv_shader_encode_vgprs(const struct ac_compiler_info *info, unsigned num_vgprs, unsigned wave_size)
{
   const unsigned enc_granularity = info->wave64_vgpr_encode_granularity * 64 / wave_size;

   return (num_vgprs - 1) / enc_granularity;
}

static inline unsigned
get_tcs_input_vertex_stride(unsigned tcs_num_inputs)
{
   unsigned stride = tcs_num_inputs * 16;

   /* Add 1 dword to reduce LDS bank conflicts. */
   if (stride)
      stride += 4;

   return stride;
}

void radv_get_nir_options(struct radv_compiler_info *compiler_info);

enum radv_rt_lowering_mode {
   RADV_RT_LOWERING_MODE_MONOLITHIC,
   RADV_RT_LOWERING_MODE_CPS,
   RADV_RT_LOWERING_MODE_FUNCTION_CALLS,
};

struct radv_shader_layout;

static inline const struct radv_userdata_info *
radv_get_user_sgpr_info(const struct radv_shader *shader, int idx)
{
   return &shader->info.user_sgprs_locs.shader_data[idx];
}

static inline uint32_t
radv_get_user_sgpr_loc(const struct radv_shader *shader, int idx)
{
   const struct radv_userdata_info *loc = radv_get_user_sgpr_info(shader, idx);

   if (loc->sgpr_idx == -1)
      return 0;

   return shader->info.user_data_0 + loc->sgpr_idx * 4;
}

uint32_t radv_get_user_sgpr(const struct radv_shader *shader, int idx);

static inline bool
radv_shader_need_indirect_descriptors(const struct radv_shader *shader)
{
   const struct radv_userdata_info *loc = radv_get_user_sgpr_info(shader, AC_UD_INDIRECT_DESCRIPTORS);
   return loc->sgpr_idx != -1;
}

static inline bool
radv_shader_need_push_constants_upload(const struct radv_shader *shader)
{
   const struct radv_userdata_info *loc = radv_get_user_sgpr_info(shader, AC_UD_PUSH_CONSTANTS);
   return loc->sgpr_idx != -1;
}

static inline bool
radv_shader_need_dynamic_descriptors_offset_addr(const struct radv_shader *shader)
{
   const struct radv_userdata_info *loc = radv_get_user_sgpr_info(shader, AC_UD_DYNAMIC_DESCRIPTORS_OFFSET_ADDR);
   return loc->sgpr_idx != -1;
}

#endif /* RADV_SHADER_H */
