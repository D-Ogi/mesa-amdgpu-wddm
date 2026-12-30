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

#include "util/u_compile_stack.h"
#include "radv_shader_graphics.h"
#include "nir/nir.h"
#include "nir/nir_builder.h"
#include "nir/nir_serialize.h"
#include "nir/nir_xfb_info.h"
#include "util/blob.h"
#include "nir/radv_nir.h"
#include "nir/radv_nir_no16.h"
#include "radv_bc250.h"
#include "radv_bc250_mesh_contract.h"
#include "radv_bc250_vrs_route.h"
#include "radv_no16.h"
#include "radv_ps_front_face.h"
#include "radv_s16f8_probe.h"
#include "tools/radv_debug_hang.h"
#include "tools/radv_sqtt.h"
#include "util/os_time.h"
#include "radv_aco_shader_info.h"
#include "radv_device.h"
#include "radv_formats.h"
#include "radv_instance.h"
#include "radv_physical_device.h"
#include "radv_pipeline_cache.h"
#include "radv_shader.h"
#include "radv_shader_args.h"
#include "vk_graphics_state.h"

#include "ac_formats.h"
#include "ac_nir.h"
#include "ac_shader_util.h"
#include "aco_interface.h"
#include "sid.h"

#if AMD_LLVM_AVAILABLE
#include "ac_llvm_util.h"
#endif

bool
radv_consider_culling(const struct radv_compiler_info *compiler_info, struct nir_shader *nir, uint64_t ps_inputs_read,
                      unsigned num_vertices_per_primitive, const struct radv_shader_info *info,
                      const struct radv_graphics_state_key *gfx_state)
{
   /* Culling doesn't make sense for meta shaders. */
   if (radv_is_meta_shader(nir))
      return false;

   /* We don't support culling with vertex shader prologs. */
   if (info->vs.has_prolog)
      return false;

   if (!compiler_info->key.use_ngg_culling)
      return false;

   if (gfx_state->rs.skip_all_ngg_culling)
      return false;

   /* TODO: consider other heuristics here, such as PS execution time */
   assert(compiler_info->key.nggc_max_ps_params);
   if (util_bitcount64(ps_inputs_read) > compiler_info->key.nggc_max_ps_params)
      return false;

   /* Only triangle culling is supported. */
   if (num_vertices_per_primitive != 3)
      return false;

   /* NGG culling after streamout is not supported for VS/TES (ac_nir_lower_ngg_nogs asserts !can_cull). */
   if (nir->info.stage != MESA_SHADER_GEOMETRY && nir->xfb_info)
      return false;

   /* When the shader writes memory, it is difficult to guarantee correctness.
    * Future work:
    * - if only write-only SSBOs are used
    * - if we can prove that non-position outputs don't rely on memory stores
    * then may be okay to keep the memory stores in the 1st shader part, and delete them from the 2nd.
    */
   if (nir->info.writes_memory)
      return false;

   /* NGG lowering exports 0 primitives and vertices with rasterizer discard. There's nothing
    * to cull.
    */
   if (gfx_state->rs.rasterizer_discard)
      return false;

   /* When the shader relies on the subgroup invocation ID, we'd break it, because the ID changes after the culling.
    * Future work: try to save this to LDS and reload, but it can still be broken in subtle ways.
    */
   if (BITSET_TEST(nir->info.system_values_read, SYSTEM_VALUE_SUBGROUP_INVOCATION))
      return false;

   /* When re-using values that depend on subgroup operations, we'd break convergence guarantees.
    * Since we only re-use uniform values, the only subgroup operations we really care about are
    * ballot, reductions and vote intrinsics.
    */
   if (nir->info.maximally_reconverges && nir->info.uses_wide_subgroup_intrinsics)
      return false;

   return true;
}

void
radv_lower_ngg(const struct radv_compiler_info *compiler_info, struct radv_shader_stage *ngg_stage,
               const struct radv_graphics_state_key *gfx_state)
{
   const struct radv_shader_info *info = &ngg_stage->info;
   nir_shader *nir = ngg_stage->nir;

   assert(nir->info.stage == MESA_SHADER_VERTEX || nir->info.stage == MESA_SHADER_TESS_EVAL ||
          nir->info.stage == MESA_SHADER_GEOMETRY || nir->info.stage == MESA_SHADER_MESH);

   unsigned num_vertices_per_prim = 3;

   /* Get the number of vertices per input primitive */
   if (nir->info.stage == MESA_SHADER_TESS_EVAL) {
      if (nir->info.tess.point_mode)
         num_vertices_per_prim = 1;
      else if (nir->info.tess._primitive_mode == TESS_PRIMITIVE_ISOLINES)
         num_vertices_per_prim = 2;

      /* Manually mark the primitive ID used, so the shader can repack it. */
      if (info->outinfo.export_prim_id)
         BITSET_SET(nir->info.system_values_read, SYSTEM_VALUE_PRIMITIVE_ID);

   } else if (nir->info.stage == MESA_SHADER_VERTEX) {
      num_vertices_per_prim = radv_get_num_vertices_per_prim(compiler_info->ac->gfx_level, gfx_state);

      /* Manually mark the instance ID used, so the shader can repack it. */
      if (gfx_state->vi.instance_rate_inputs)
         BITSET_SET(nir->info.system_values_read, SYSTEM_VALUE_INSTANCE_ID);

   } else if (nir->info.stage == MESA_SHADER_GEOMETRY) {
      num_vertices_per_prim = nir->info.gs.vertices_in;
   } else if (nir->info.stage == MESA_SHADER_MESH) {
      if (nir->info.mesh.primitive_type == MESA_PRIM_POINTS)
         num_vertices_per_prim = 1;
      else if (nir->info.mesh.primitive_type == MESA_PRIM_LINES)
         num_vertices_per_prim = 2;
      else
         assert(nir->info.mesh.primitive_type == MESA_PRIM_TRIANGLES);
   } else {
      UNREACHABLE("NGG needs to be VS, TES or GS.");
   }

   ac_nir_lower_ngg_options options = {0};
   options.compiler_info = compiler_info->ac;
   options.max_workgroup_size = info->workgroup_size;
   options.wave_size = info->wave_size;
   options.export_clipdist_mask = info->outinfo.clip_dist_mask | info->outinfo.cull_dist_mask;
   options.cull_clipdist_mask = options.export_clipdist_mask;
   options.vs_output_param_offset = info->outinfo.vs_output_param_offset;
   options.has_param_exports = info->outinfo.param_exports || info->outinfo.prim_param_exports;
   options.can_cull = info->has_ngg_culling;
   options.export_cull_distances = true;
   options.disable_streamout = compiler_info->ac->gfx_level < GFX11;
   options.has_xfb_prim_query = info->has_xfb_query;
   options.has_gs_primitives_query = compiler_info->ac->gfx_level < GFX11;
   options.force_vrs = info->force_vrs_per_vertex;
   options.skip_face_culling = gfx_state->rs.skip_ngg_cull_face;
   options.rasterizer_discard = gfx_state->rs.rasterizer_discard;
   options.rasterized_stream = gfx_state->rs.rasterized_stream;

   if (nir->info.stage == MESA_SHADER_VERTEX || nir->info.stage == MESA_SHADER_TESS_EVAL) {
      assert(info->is_ngg);

      if (info->has_ngg_culling)
         radv_optimize_nir_algebraic_late(nir);

      options.has_gen_prim_query = info->has_prim_query;
      options.num_vertices_per_primitive = num_vertices_per_prim;
      options.early_prim_export = info->has_ngg_early_prim_export;
      options.passthrough = info->is_ngg_passthrough;
      options.export_primitive_id = info->outinfo.export_prim_id;
      options.export_primitive_id_per_prim = info->outinfo.export_prim_id_per_primitive;
      options.instance_rate_inputs = gfx_state->vi.instance_rate_inputs << VERT_ATTRIB_GENERIC0;

      NIR_PASS(_, nir, ac_nir_lower_ngg_nogs, &options, &ngg_stage->info.ngg_lds_vertex_size,
               &ngg_stage->info.ngg_lds_scratch_size);
   } else if (nir->info.stage == MESA_SHADER_GEOMETRY) {
      assert(info->is_ngg);

      options.has_gen_prim_query = info->has_prim_query;
      options.has_ms_gs_invocations_query = compiler_info->ac->gfx_level < GFX11;

      NIR_PASS(_, nir, ac_nir_lower_ngg_gs, &options, &ngg_stage->info.ngg_lds_vertex_size,
               &ngg_stage->info.ngg_lds_scratch_size);
   } else if (nir->info.stage == MESA_SHADER_MESH) {
      /* ACO aligns the workgroup size to the wave size. */
      options.max_workgroup_size = align(info->workgroup_size, info->wave_size);

      options.has_gen_prim_query = info->ms.has_query;
      options.has_ms_gs_invocations_query = info->ms.has_query;
      options.bc250_count_hw_wg = info->ms.bc250_count_hw_wg;
      options.multiview = ngg_stage->key.multiview;
      options.multiview_layer_per_vertex = compiler_info->bc250x.mesh_multiview_vtx;
      options.bc250_cull_compact = compiler_info->key.bc250_cull_compact;
      options.bc250_pack_triangle_vertices = compiler_info->key.bc250_pack_triangle_vertices;
      options.bc250_autocull = info->ms.bc250_autocull && !ngg_stage->bc250_scratch_staging_bytes;
      /* RADV_BC250_MESH_CULLDIST_CULL: cull the cull distances in the shader, do not export them. */
      options.bc250_autocull_culldist = info->ms.bc250_autocull_culldist && !ngg_stage->bc250_scratch_staging_bytes;
      bool culldist_culled = false;
      options.bc250_culldist_culled = &culldist_culled;
      /* RADV_BC250_MESH_COMPACT_LDS: packed per-vertex LDS records for the expanded shaders. */
      options.bc250_compact_lds = compiler_info->key.bc250_mesh_compact_lds && ngg_stage->bc250_expanded;
      /* RADV_BC250_MESH_DIRECT_READ: export the expanded shaders' outputs from their staging. */
      options.bc250_direct_read = (compiler_info->key.bc250_mesh_direct_read & RADV_BC250_DIRECT_READ_EXPORT) &&
                                  (ngg_stage->bc250_expanded || ngg_stage->bc250_safe_direct) &&
                                  !ngg_stage->bc250_scratch_staging_bytes;
      /* RADV_BC250_MESH_IMPLICIT_TRIS: derive the expanded shaders' primitive connectivity. */
      options.bc250_implicit_tris = compiler_info->key.bc250_mesh_implicit_tris && ngg_stage->bc250_expanded &&
                                    ngg_stage->bc250_private_tris;
      options.bc250_bary_ref_mask = ngg_stage->bc250_bary_ref_mask;
      options.bc250_safe_bary = compiler_info->key.bc250_mesh_safe_bary;
      /* RADV_BC250_MESH_COMPACT: shared-vertex renumbering of the expanded shaders. */
      options.bc250_compact = ngg_stage->bc250_compact && !ngg_stage->bc250_scratch_staging_bytes;
      options.bc250_safe_autocull = info->ms.bc250_safe_autocull;
      if (compiler_info->key.bc250_mesh_safe_bary && ngg_stage->bc250_bary_ref_mask)
         options.bc250_safe_autocull &= radv_bc250_autocull_size_policy(compiler_info,
            nir->info.mesh.max_primitives_out, options.wave_size, options.max_workgroup_size);
      options.bc250_safe_fast = ngg_stage->bc250_safe_fast;
      /* Private corners remove the check/planner, at the cost of more exports.
       * Keep the small min(V,3P) bound and the wider shared-vertex classes unchanged. */
      options.bc250_safe_corners = compiler_info->key.bc250_mesh_safe_corners &&
         ((options.bc250_safe_fast && nir->info.mesh.max_vertices_out > 32 &&
           nir->info.mesh.max_vertices_out <= 64) || ngg_stage->bc250_safe_owned) &&
         nir->info.mesh.max_primitives_out <= options.wave_size &&
         3 * nir->info.mesh.max_primitives_out <= options.max_workgroup_size;
      /* The owned representation already keeps primitive values on distinct
       * provoking vertices. Copying its three corners preserves that ownership;
       * it needs neither coverage checks nor the general W31 planner. */
      options.bc250_safe_adaptive = options.bc250_safe_corners && compiler_info->key.bc250_mesh_safe_adaptive &&
         !ngg_stage->bc250_safe_owned;
      options.bc250_safe_compact = options.bc250_safe_adaptive && compiler_info->hw.bc250_mesh_safe_compact;
      options.bc250_lean_check = compiler_info->bc250x.lean_check;
      options.bc250_lds_plan = compiler_info->bc250x.lds_plan;
      options.bc250_lds_cover = compiler_info->bc250x.lds_cover;
      options.bc250_merged_check = compiler_info->bc250x.merged_check;
      options.bc250_corner_alias = compiler_info->bc250x.corner_alias && !ngg_stage->bc250_safe_owned;
      options.bc250_pp_share = options.bc250_safe_corners && ngg_stage->bc250_safe_owned &&
         compiler_info->bc250x.pp_share &&
         (ngg_stage->bc250_compact_owned == 0x1 || ngg_stage->bc250_compact_owned == 0x4);
      options.bc250_safe_fast |= options.bc250_safe_corners;
      options.bc250_safe_local = options.bc250_safe_fast &&
         ((compiler_info->key.bc250_mesh_direct_read & RADV_BC250_MESH_SAFE_LOCAL_KEY) || options.bc250_safe_corners);
      options.bc250_safe_check = options.bc250_safe_local &&
         ((compiler_info->key.bc250_mesh_direct_read & RADV_BC250_MESH_SAFE_CHECK_KEY) || options.bc250_safe_corners);
      /* RADV_BC250_MESH_PP_DIRECT: the one-wave local planner only (it keeps each provoking corner fresh);
       * the private-corner, adaptive, compact and owned-sharing representations do not apply. */
      options.bc250_pp_direct = ngg_stage->bc250_pp_direct;
      if (options.bc250_pp_direct) {
         assert(options.bc250_safe_local && options.bc250_safe_check);
         options.bc250_safe_corners = false;
         options.bc250_safe_adaptive = false;
         options.bc250_safe_compact = false;
         options.bc250_pp_share = false;
      }
      if (options.bc250_safe_local)
         options.bc250_compact_lds = true;
      options.bc250_safe_stats = ngg_stage->bc250_safe_stats;
      options.bc250_split_pieces = ngg_stage->bc250_split_pieces;
      options.bc250_split_flat_index = ngg_stage->bc250_split_flat_index;
      options.bc250_split_piece_zero_lds = ngg_stage->bc250_split_piece_zero_lds;
      options.bc250_split_piece_zero_lds_addr = ngg_stage->bc250_split_piece_zero_lds_addr;
      options.bc250_split_pre_cull_prims_lds = ngg_stage->bc250_split_pre_cull_prims_lds;
      options.bc250_split_pre_cull_prims_lds_addr = ngg_stage->bc250_split_pre_cull_prims_lds_addr;
      options.bc250_safe_parallel = options.bc250_safe_fast || ngg_stage->bc250_safe_owned || (compiler_info->key.bc250_mesh_safe_parallel &&
                                   nir->info.mesh.max_primitives_out <= 85);
      if (ngg_stage->bc250_ordered_export) {
         options.has_gen_prim_query = false;
         options.has_ms_gs_invocations_query = false;
      }
      options.bc250_safe_direct = ngg_stage->bc250_safe_direct;
      const unsigned mesh_corners = mesa_vertices_per_prim(nir->info.mesh.primitive_type);
      options.bc250_safe_direct_bound = nir->info.mesh.max_vertices_out <= 32 && !options.bc250_pp_direct ?
         MIN2(nir->info.mesh.max_vertices_out, mesh_corners * nir->info.mesh.max_primitives_out) :
         mesh_corners * nir->info.mesh.max_primitives_out;
      options.bc250_safe_direct_index_staging = ngg_stage->bc250_safe_owned ? NULL : ngg_stage->bc250_index_staging;
      options.bc250_compact_owned_corners = ngg_stage->bc250_compact_owned;
      memcpy(options.bc250_compact_index_staging, ngg_stage->bc250_index_staging,
             sizeof(options.bc250_compact_index_staging));
      ngg_stage->bc250_compact_applied = false;
      options.bc250_compact_applied = &ngg_stage->bc250_compact_applied;
      /* RADV_BC250_MESH_REFERENCE: the reference driver's count broadcast and fully-culled dummy. */
      options.bc250_reference = compiler_info->hw.bc250_mesh_reference && info->ms.bc250_amd_mesh;
      if (ngg_stage->bc250_safe_bary_tiny || ngg_stage->bc250_safe_bary_affine) {
         /* Expansion emits exactly N*pc slots and consecutive private corners.
          * No CullPrimitive is admitted here. LAST also reuses the split
          * culler for the larger private classes. Use the split exporter's
          * direct reads and implicit connectivity, avoiding
          * the redundant corner-map publication and reload. */
         /* These small line/point shapes also bypass the triangle culler. */
         options.bc250_safe_autocull = false;
         assert(!options.bc250_autocull || compiler_info->key.bc250_mesh_safe_bary_last);
         if (compiler_info->key.bc250_mesh_safe_bary_last && ngg_stage->bc250_safe_bary_tiny)
            options.bc250_compact_lds = compiler_info->key.bc250_mesh_compact_lds && ngg_stage->bc250_expanded;
         if (ngg_stage->bc250_safe_bary_affine)
            options.bc250_compact_lds = false; /* Preserve the original raw layout. */
         options.bc250_implicit_tris = !(compiler_info->key.bc250_mesh_safe_bary_last &&
            ngg_stage->bc250_safe_bary_affine && nir->info.mesh.primitive_type == MESA_PRIM_TRIANGLES &&
            nir->info.mesh.max_primitives_out >= 24);
         options.bc250_safe_direct = false;
         options.bc250_safe_fast = false;
         options.bc250_safe_local = false;
         options.bc250_safe_check = false;
         options.bc250_safe_corners = false;
         options.bc250_safe_adaptive = false;
         options.bc250_safe_compact = false;
         options.bc250_pp_share = false;
         options.bc250_safe_parallel = false;
         if (BC250_GETENV(BC250_TRACE_COMPILE))
            fprintf(stderr, "BC250 MESH SAFE BARY TINY: proven private connectivity, no remap\n");
      }
      options.bc250_wave_sync = compiler_info->hw.bc250_mesh_wave_sync;
      options.bc250_scratch_ring_offset = ngg_stage->bc250_scratch_staging_bytes;
      ngg_stage->bc250_scratch_overflow = false;
      options.bc250_scratch_ring_overflow = &ngg_stage->bc250_scratch_overflow;

      bool scratch_ring = false;
      NIR_PASS(_, nir, ac_nir_lower_ngg_mesh, &options, &scratch_ring);
      /* BC250_MESH_NIR_DUMP=<dir>: the lowered NGG Mesh NIR for the offline
       * equivalence oracle (tests/bc250-mesh/direct-read). */
      if (BC250_GETENV(BC250_MESH_NIR_DUMP)) {
         if (BC250_GETENV(BC250_ORDERED_NIR_DUMP)) {
            unsigned ai = 0;
            u_foreach_bit64 (dw, ngg_stage->args.ac.inline_push_const_mask)
               fprintf(stderr, "BC250 ORDERED ABI: arg=%u pc=%u\n",
                       ngg_stage->args.ac.inline_push_consts[ai++].arg_index, (unsigned)dw * 4);
         }
         /* The parameter exports of the per-primitive (flat) payload, for the oracle. */
         uint64_t pp_params = 0;
         u_foreach_bit64 (loc, ngg_stage->bc250_pp_locations) {
            const uint8_t param = info->outinfo.vs_output_param_offset[loc];
            if (param <= AC_EXP_PARAM_OFFSET_31)
               pp_params |= BITFIELD64_BIT(param);
         }
         const uint32_t compact_flags = (ngg_stage->bc250_compact_applied || ngg_stage->bc250_safe_direct) |
                                        (uint32_t)ngg_stage->bc250_compact_owned << 8 |
                                        (uint32_t)(ngg_stage->bc250_safe_direct ? 31 : AC_NIR_BC250_COMPACT_W) << 16;
         /* Clip/cull distance exports: the exported clip and cull components and whether the
          * cull distances are culled in the shader instead (RADV_BC250_MESH_CULLDIST_CULL). */
         const uint32_t clipcull = util_bitcount(info->outinfo.clip_dist_mask) |
                                   (culldist_culled ? 0 : util_bitcount(info->outinfo.cull_dist_mask)) << 4 |
                                   (uint32_t)culldist_culled << 8;
         radv_bc250_dump_mesh_nir(BC250_GETENV(BC250_MESH_NIR_DUMP), nir, info->wave_size, options.max_workgroup_size,
                                  ngg_stage->shader_blake3, ngg_stage->bc250_index_staging, compact_flags, pp_params,
                                  clipcull);
      }
      ngg_stage->info.ms.bc250_culldist_culled = culldist_culled;
      ngg_stage->info.ms.needs_ms_scratch_ring = scratch_ring;
      /* RADV_BC250_MESH_COMPACT: what the lowering applied (BC250_MESH_TIMER route "+cmp"). */
      ngg_stage->info.ms.bc250_compact = ngg_stage->bc250_compact_applied;
      ngg_stage->info.ngg_wave_id_en = scratch_ring;
   } else {
      UNREACHABLE("invalid SW stage passed to radv_lower_ngg");
   }
}

static unsigned
radv_get_num_pos_exports(enum amd_gfx_level gfx_level, const struct radv_shader_info *info, bool sw_vrs_tier2,
                         unsigned *clip_dist_mask, unsigned *cull_dist_mask)
{
   unsigned num = 1;
   const bool hw_psr = gfx_level >= GFX10_3 && info->outinfo.writes_primitive_shading_rate && !sw_vrs_tier2;

   if (info->outinfo.writes_pointsize || info->outinfo.writes_viewport_index || info->outinfo.writes_layer || hw_psr)
      num++;

   /* Clip and cull distances are packed by ac_nir_export_position. */
   unsigned num_clip_dist_comps = util_bitcount(info->outinfo.clip_dist_mask);
   /* Export VS/TES/GS cull distances even when has_ngg_culling is true so hardware PA
    * evaluates them whenever NGG culling is dynamically disabled (e.g. during active
    * pipeline-statistics queries). BC250 Mesh autocull with RADV_BC250_MESH_CULLDIST_CULL
    * still omits them when bc250_culldist_culled is set. */
   unsigned num_cull_dist_comps = info->ms.bc250_culldist_culled ?
                                  0 : util_bitcount(info->outinfo.cull_dist_mask);
   unsigned clip_cull_mask = BITFIELD_MASK(num_clip_dist_comps + num_cull_dist_comps);

   if (clip_cull_mask & 0x0f)
      num++;
   if (clip_cull_mask & 0xf0)
      num++;

   *clip_dist_mask = BITFIELD_MASK(num_clip_dist_comps);
   *cull_dist_mask = BITFIELD_RANGE(num_clip_dist_comps, num_cull_dist_comps);
   return num;
}

/* BC250 Mesh position exports, after the NGG lowering (radv_graphics_shaders_compile). Returns
 * why the pipeline is refused, or NULL:
 *  - the lowered shader must export exactly the position vectors that SPI_SHADER_POS_FORMAT
 *    declares (radv_get_num_pos_exports): no position target beyond them, and every export that
 *    carries DONE (every vertex export and the GFX10 fully-culled workaround's dummy vertex)
 *    ends on the last declared one;
 *  - clip/cull distance vectors (POS1/POS2, PA_CL_VS_OUT_CNTL CCDIST0/1) are refused until the
 *    hardware gates of that form pass (MESH_PERF/ff7hang): constant non-negative distances are
 *    removed (RADV_BC250_MESH_CLIPCULL_CONST) and cull distances are culled in the shader
 *    (RADV_BC250_MESH_CULLDIST_CULL); what is left is a clip distance (the hardware must clip
 *    against it) or a cull distance on a shape autocull does not cover.
 *    RADV_BC250_MESH_ALLOW_POS1=1 admits them (hardware gates). */
const char *
radv_bc250_mesh_pos_export_refusal(const struct radv_compiler_info *compiler_info, const nir_shader *nir,
                                   const struct radv_shader_info *info)
{
   unsigned clip_dist_mask, cull_dist_mask;
   const unsigned num = radv_get_num_pos_exports(compiler_info->ac->gfx_level, info, compiler_info->bc250x.sw_vrs_tier2,
                                                 &clip_dist_mask, &cull_dist_mask);
   unsigned max_target = 0, done_exports = 0;
   bool done_mismatch = false;
   nir_foreach_function_impl (impl, nir) {
      nir_foreach_block (block, impl) {
         nir_foreach_instr (instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);
            if (in->intrinsic != nir_intrinsic_export_amd)
               continue;
            const unsigned target = nir_intrinsic_target(in);
            if (target < V_008DFC_SQ_EXP_POS || target >= V_008DFC_SQ_EXP_POS + 4)
               continue;
            max_target = MAX2(max_target, target - V_008DFC_SQ_EXP_POS + 1);
            if (nir_intrinsic_flags(in) & AC_EXP_FLAG_DONE) {
               done_exports++;
               done_mismatch |= target != V_008DFC_SQ_EXP_POS + num - 1;
            }
         }
      }
   }
   /* Traced only for shaders with clip/cull distances or more than one position vector (the trace of
    * every other shader stays as it was). */
   if (BC250_GETENV(BC250_TRACE_COMPILE) &&
       (num > 1 || info->outinfo.clip_dist_mask || info->outinfo.cull_dist_mask || max_target > num ||
        done_mismatch))
      fprintf(stderr, "BC250 MESH POS EXPORTS: format=%u clip=%u cull=%u culldist_culled=%u exported=%u "
              "done_exports=%u%s\n", num, util_bitcount(clip_dist_mask), util_bitcount(cull_dist_mask),
              info->ms.bc250_culldist_culled, max_target, done_exports, done_mismatch ? " done_mismatch=1" : "");
   /* RADV_BC250_MESH_REFERENCE: raw-route shaders take the reference driver's form, which has
    * no such checks: clip/cull distances exported as POS1 and a fully-culled dummy that exports
    * POS0 only (DONE on POS0 while POS_FORMAT declares two vectors). */
   const bool reference = compiler_info->hw.bc250_mesh_reference && info->ms.bc250_amd_mesh;
   if (max_target > num || (done_mismatch && !reference))
      return "position exports do not match SPI_SHADER_POS_FORMAT";
   if (reference)
      return NULL;
   if (clip_dist_mask && !compiler_info->hw.bc250_mesh_allow_pos1)
      return "clip distances need a clip/cull distance position export (POS1), not hardware-proven on "
             "BC250 Mesh"
#ifdef AMDGPU_WDDM_LAB_FLAVOUR
             " (RADV_BC250_MESH_ALLOW_POS1=1 admits it)"
#endif
             ;
   if (cull_dist_mask && !compiler_info->hw.bc250_mesh_allow_pos1)
      return "cull distances not culled in the shader (autocull not applicable) need a clip/cull distance "
             "position export (POS1), not hardware-proven on BC250 Mesh"
#ifdef AMDGPU_WDDM_LAB_FLAVOUR
             " (RADV_BC250_MESH_ALLOW_POS1=1 admits it)"
#endif
             ;
   return NULL;
}

void
radv_precompute_registers_hw_vs(struct radv_device *device, struct radv_shader *shader)
{
   const struct radv_physical_device *pdev = radv_device_physical(device);
   const struct radv_shader_info *info = &shader->info;
   struct radv_shader_regs *regs = &shader->regs;
   unsigned clip_dist_mask, cull_dist_mask;
   unsigned num_pos_exports = radv_get_num_pos_exports(pdev->info.gfx_level, info, pdev->bc250_sw_vrs_tier2,
                                                       &clip_dist_mask, &cull_dist_mask);

   /* VS is required to export at least one param. */
   const uint32_t nparams = MAX2(info->outinfo.param_exports, 1);
   regs->spi_vs_out_config = S_0286C4_VS_EXPORT_COUNT(nparams - 1);
   if (pdev->info.gfx_level >= GFX10) {
      regs->spi_vs_out_config |= S_0286C4_NO_PC_EXPORT(info->outinfo.param_exports == 0);
   }

   regs->spi_shader_pos_format =
      S_02870C_POS0_EXPORT_FORMAT(V_02870C_SPI_SHADER_4COMP) |
      S_02870C_POS1_EXPORT_FORMAT(num_pos_exports > 1 ? V_02870C_SPI_SHADER_4COMP : V_02870C_SPI_SHADER_NONE) |
      S_02870C_POS2_EXPORT_FORMAT(num_pos_exports > 2 ? V_02870C_SPI_SHADER_4COMP : V_02870C_SPI_SHADER_NONE) |
      S_02870C_POS3_EXPORT_FORMAT(num_pos_exports > 3 ? V_02870C_SPI_SHADER_4COMP : V_02870C_SPI_SHADER_NONE);

   const bool hw_psr =
      pdev->info.gfx_level >= GFX10_3 && info->outinfo.writes_primitive_shading_rate && !pdev->bc250_sw_vrs_tier2;
   const bool misc_vec_ena =
      info->outinfo.writes_pointsize || info->outinfo.writes_layer || info->outinfo.writes_viewport_index || hw_psr;
   const unsigned total_mask = clip_dist_mask | cull_dist_mask;

   regs->pa_cl_vs_out_cntl =
      S_02881C_USE_VTX_POINT_SIZE(info->outinfo.writes_pointsize) |
      S_02881C_USE_VTX_RENDER_TARGET_INDX(info->outinfo.writes_layer) |
      S_02881C_USE_VTX_VIEWPORT_INDX(info->outinfo.writes_viewport_index) |
      S_02881C_USE_VTX_VRS_RATE(hw_psr) |
      S_02881C_VS_OUT_MISC_VEC_ENA(misc_vec_ena) |
      S_02881C_VS_OUT_MISC_SIDE_BUS_ENA(misc_vec_ena || (pdev->info.gfx_level >= GFX10_3 && num_pos_exports > 1)) |
      S_02881C_VS_OUT_CCDIST0_VEC_ENA((total_mask & 0x0f) != 0) |
      S_02881C_VS_OUT_CCDIST1_VEC_ENA((total_mask & 0xf0) != 0) | total_mask << 8 | clip_dist_mask;

   if (pdev->info.gfx_level <= GFX8)
      regs->vs.vgt_reuse_off = info->outinfo.writes_viewport_index;

   unsigned late_alloc_wave64, cu_mask;
   ac_compute_late_alloc(&pdev->info, false, false, shader->config.scratch_bytes_per_wave > 0, &late_alloc_wave64,
                         &cu_mask);

   if (pdev->info.gfx_level >= GFX7) {
      regs->vs.spi_shader_pgm_rsrc3_vs =
         ac_apply_cu_en(S_00B118_CU_EN(cu_mask) | S_00B118_WAVE_LIMIT(0x3F), C_00B118_CU_EN, 0, &pdev->info);
      regs->vs.spi_shader_late_alloc_vs = S_00B11C_LIMIT(late_alloc_wave64);

      if (pdev->info.gfx_level >= GFX10) {
         const uint32_t oversub_pc_lines = late_alloc_wave64 ? pdev->info.pc_lines / 4 : 0;

         regs->ge_pc_alloc = S_030980_OVERSUB_EN(oversub_pc_lines > 0) | S_030980_NUM_PC_LINES(oversub_pc_lines - 1);

         /* Required programming for tessellation (legacy GS only). */
         if (shader->info.stage == MESA_SHADER_TESS_EVAL) {
            regs->vgt_gs_onchip_cntl = S_028A44_ES_VERTS_PER_SUBGRP(250) | S_028A44_GS_PRIMS_PER_SUBGRP(126) |
                                       S_028A44_GS_INST_PRIMS_IN_SUBGRP(126);
         }
      }
   }
}

void
radv_precompute_registers_hw_hs(struct radv_device *device, struct radv_shader *shader)
{
   const struct radv_physical_device *pdev = radv_device_physical(device);
   struct radv_shader_regs *regs = &shader->regs;

   if (pdev->info.gfx_level < GFX11)
      return;

   unsigned inst_pref_size = radv_get_inst_pref_size(&device->compiler_info, shader->exec_size);

   if (pdev->info.gfx_level >= GFX12) {
      regs->spi_shader_pgm_rsrc4_gs_hs =
         S_00B420_WAVE_LIMIT(0x3ff) | S_00B420_GLG_FORCE_DISABLE(1) | S_00B420_INST_PREF_SIZE(inst_pref_size);
   } else {
      regs->spi_shader_pgm_rsrc4_gs_hs = ac_apply_cu_en(
         S_00B404_INST_PREF_SIZE(inst_pref_size) | S_00B404_CU_EN(0xffff), C_00B404_CU_EN, 16, &pdev->info);
   }
}

void
radv_precompute_registers_hw_gs(struct radv_device *device, const struct radv_shader_info *es_info,
                                struct radv_shader *shader)
{
   const struct radv_physical_device *pdev = radv_device_physical(device);
   const struct radv_shader_info *gs_info = &shader->info;
   struct radv_shader_regs *regs = &shader->regs;

   regs->gs.vgt_esgs_ring_itemsize = es_info ? es_info->esgs_itemsize / 4 : gs_info->legacy_gs_info.esgs_itemsize / 4;

   regs->gs.vgt_gs_max_prims_per_subgroup =
      S_028A94_MAX_PRIMS_PER_SUBGROUP(gs_info->legacy_gs_info.gs_inst_prims_in_subgroup);

   regs->vgt_gs_onchip_cntl = S_028A44_ES_VERTS_PER_SUBGRP(gs_info->legacy_gs_info.es_verts_per_subgroup) |
                              S_028A44_GS_PRIMS_PER_SUBGRP(gs_info->legacy_gs_info.gs_prims_per_subgroup) |
                              S_028A44_GS_INST_PRIMS_IN_SUBGRP(gs_info->legacy_gs_info.gs_inst_prims_in_subgroup);

   const uint32_t gs_max_out_vertices = gs_info->gs.vertices_out;
   const uint8_t max_stream = gs_info->gs.num_components_per_stream[3]   ? 3
                              : gs_info->gs.num_components_per_stream[2] ? 2
                              : gs_info->gs.num_components_per_stream[1] ? 1
                                                                         : 0;
   const uint8_t *num_components = gs_info->gs.num_components_per_stream;

   uint32_t offset = num_components[0] * gs_max_out_vertices;
   regs->gs.vgt_gsvs_ring_offset[0] = offset;

   if (max_stream >= 1)
      offset += num_components[1] * gs_max_out_vertices;
   regs->gs.vgt_gsvs_ring_offset[1] = offset;

   if (max_stream >= 2)
      offset += num_components[2] * gs_max_out_vertices;
   regs->gs.vgt_gsvs_ring_offset[2] = offset;

   if (max_stream >= 3)
      offset += num_components[3] * gs_max_out_vertices;
   regs->gs.vgt_gsvs_ring_itemsize = offset;

   for (uint32_t i = 0; i < 4; i++)
      regs->gs.vgt_gs_vert_itemsize[i] = (max_stream >= i) ? num_components[i] : 0;

   const uint32_t gs_num_invocations = gs_info->gs.invocations;
   regs->gs.vgt_gs_instance_cnt = S_028B90_CNT(MIN2(gs_num_invocations, 127)) | S_028B90_ENABLE(gs_num_invocations > 0);

   regs->spi_shader_pgm_rsrc3_gs =
      ac_apply_cu_en(S_00B21C_CU_EN(0xffff) | S_00B21C_WAVE_LIMIT(0x3F), C_00B21C_CU_EN, 0, &pdev->info);

   if (pdev->info.gfx_level >= GFX10) {
      regs->spi_shader_pgm_rsrc4_gs_hs =
         ac_apply_cu_en(S_00B204_CU_EN_GFX10(0xffff) | S_00B204_SPI_SHADER_LATE_ALLOC_GS_GFX10(0), C_00B204_CU_EN_GFX10,
                        16, &pdev->info);
   }

   regs->vgt_gs_max_vert_out = gs_info->gs.vertices_out;

   radv_get_esgs_gsvs_ring_size(device, regs, NULL, gs_info);
}

void
radv_precompute_registers_hw_ngg(struct radv_device *device, struct radv_shader *shader)
{
   const struct radv_physical_device *pdev = radv_device_physical(device);
   const struct radv_shader_info *info = &shader->info;
   const struct ac_shader_config *config = &shader->config;
   struct radv_shader_regs *regs = &shader->regs;

   const bool no_pc_export = info->outinfo.param_exports == 0 && info->outinfo.prim_param_exports == 0;
   const unsigned num_prim_params = info->outinfo.prim_param_exports;

   if (pdev->info.gfx_level >= GFX12) {
      const unsigned num_params = MAX2(info->outinfo.param_exports, 1);
      unsigned inst_pref_size = radv_get_inst_pref_size(&device->compiler_info, shader->exec_size);

      regs->spi_vs_out_config = S_00B0C4_VS_EXPORT_COUNT(num_params - 1) | S_00B0C4_PRIM_EXPORT_COUNT(num_prim_params) |
                                S_00B0C4_NO_PC_EXPORT(no_pc_export);

      regs->spi_shader_pgm_rsrc4_gs_hs = S_00B220_SPI_SHADER_LATE_ALLOC_GS(127) | S_00B220_GLG_FORCE_DISABLE(1) |
                                         S_00B220_WAVE_LIMIT(0x3ff) | S_00B220_INST_PREF_SIZE(inst_pref_size);
   } else {
      const unsigned num_params = MAX2(info->outinfo.param_exports, 1);

      regs->spi_vs_out_config = S_0286C4_VS_EXPORT_COUNT(num_params - 1) | S_0286C4_PRIM_EXPORT_COUNT(num_prim_params) |
                                S_0286C4_NO_PC_EXPORT(no_pc_export);

      unsigned late_alloc_wave64, cu_mask;
      ac_compute_late_alloc(&pdev->info, true, info->has_ngg_culling, config->scratch_bytes_per_wave > 0,
                            &late_alloc_wave64, &cu_mask);

      regs->spi_shader_pgm_rsrc3_gs =
         ac_apply_cu_en(S_00B21C_CU_EN(cu_mask) | S_00B21C_WAVE_LIMIT(0x3F), C_00B21C_CU_EN, 0, &pdev->info);

      if (pdev->info.gfx_level >= GFX11) {
         unsigned inst_pref_size = radv_get_inst_pref_size(&device->compiler_info, shader->exec_size);

         regs->spi_shader_pgm_rsrc4_gs_hs =
            ac_apply_cu_en(S_00B204_CU_EN_GFX11(0x1) | S_00B204_SPI_SHADER_LATE_ALLOC_GS_GFX10(late_alloc_wave64) |
                              S_00B204_INST_PREF_SIZE(inst_pref_size),
                           C_00B204_CU_EN_GFX11, 16, &pdev->info);
      } else {
         regs->spi_shader_pgm_rsrc4_gs_hs =
            ac_apply_cu_en(S_00B204_CU_EN_GFX10(0xffff) | S_00B204_SPI_SHADER_LATE_ALLOC_GS_GFX10(late_alloc_wave64),
                           C_00B204_CU_EN_GFX10, 16, &pdev->info);
      }

      uint32_t oversub_pc_lines = late_alloc_wave64 ? pdev->info.pc_lines / 4 : 0;
      if (info->has_ngg_culling) {
         unsigned oversub_factor = 2;

         if (info->outinfo.param_exports > 4)
            oversub_factor = 4;
         else if (info->outinfo.param_exports > 2)
            oversub_factor = 3;

         oversub_pc_lines *= oversub_factor;
      }

      regs->ge_pc_alloc = S_030980_OVERSUB_EN(oversub_pc_lines > 0) | S_030980_NUM_PC_LINES(oversub_pc_lines - 1);
   }

   const bool hw_psr =
      pdev->info.gfx_level >= GFX10_3 && info->outinfo.writes_primitive_shading_rate && !pdev->bc250_sw_vrs_tier2;
   const bool hw_psr_per_prim = pdev->info.gfx_level >= GFX10_3 &&
                                info->outinfo.writes_primitive_shading_rate_per_primitive && !pdev->bc250_sw_vrs_tier2;
   unsigned idx_format = V_028708_SPI_SHADER_1COMP;
   if (info->outinfo.writes_layer_per_primitive || info->outinfo.writes_viewport_index_per_primitive || hw_psr_per_prim)
      idx_format = V_028708_SPI_SHADER_2COMP;
   unsigned clip_dist_mask, cull_dist_mask;
   unsigned num_pos_exports = radv_get_num_pos_exports(pdev->info.gfx_level, info, pdev->bc250_sw_vrs_tier2,
                                                       &clip_dist_mask, &cull_dist_mask);

   regs->ngg.spi_shader_idx_format = S_028708_IDX0_EXPORT_FORMAT(idx_format);

   regs->spi_shader_pos_format =
      S_02870C_POS0_EXPORT_FORMAT(V_02870C_SPI_SHADER_4COMP) |
      S_02870C_POS1_EXPORT_FORMAT(num_pos_exports > 1 ? V_02870C_SPI_SHADER_4COMP : V_02870C_SPI_SHADER_NONE) |
      S_02870C_POS2_EXPORT_FORMAT(num_pos_exports > 2 ? V_02870C_SPI_SHADER_4COMP : V_02870C_SPI_SHADER_NONE) |
      S_02870C_POS3_EXPORT_FORMAT(num_pos_exports > 3 ? V_02870C_SPI_SHADER_4COMP : V_02870C_SPI_SHADER_NONE);

   const bool misc_vec_ena =
      info->outinfo.writes_pointsize || info->outinfo.writes_layer || info->outinfo.writes_viewport_index || hw_psr;
   const unsigned total_mask = clip_dist_mask | cull_dist_mask;

   regs->pa_cl_vs_out_cntl =
      S_02881C_USE_VTX_POINT_SIZE(info->outinfo.writes_pointsize) |
      S_02881C_USE_VTX_RENDER_TARGET_INDX(info->outinfo.writes_layer) |
      S_02881C_USE_VTX_VIEWPORT_INDX(info->outinfo.writes_viewport_index) |
      S_02881C_USE_VTX_VRS_RATE(hw_psr) |
      S_02881C_VS_OUT_MISC_VEC_ENA(misc_vec_ena) |
      S_02881C_VS_OUT_MISC_SIDE_BUS_ENA(misc_vec_ena || (pdev->info.gfx_level >= GFX10_3 && num_pos_exports > 1)) |
      S_02881C_VS_OUT_CCDIST0_VEC_ENA((total_mask & 0x0f) != 0) |
      S_02881C_VS_OUT_CCDIST1_VEC_ENA((total_mask & 0xf0) != 0) | total_mask << 8 | clip_dist_mask;

   regs->ngg.vgt_primitiveid_en =
      S_028A84_NGG_DISABLE_PROVOK_REUSE(info->stage == MESA_SHADER_VERTEX && info->outinfo.export_prim_id);

   const uint32_t gs_num_invocations = info->stage == MESA_SHADER_GEOMETRY ? info->gs.invocations : 1;

   regs->ngg.ge_max_output_per_subgroup = S_0287FC_MAX_VERTS_PER_SUBGROUP(info->ngg_info.max_out_verts);

   regs->ngg.ge_ngg_subgrp_cntl =
      S_028B4C_PRIM_AMP_FACTOR(info->ngg_info.prim_amp_factor) | S_028B4C_THDS_PER_SUBGRP(0); /* for fast launch */
   /* RADV_BC250_MESH_AMD: THDS_PER_SUBGRP = PRIM_AMP_FACTOR = T, as LLPC programs Mesh. */
   if (info->stage == MESA_SHADER_MESH && info->ms.bc250_amd_size)
      regs->ngg.ge_ngg_subgrp_cntl = S_028B4C_PRIM_AMP_FACTOR(info->ngg_info.prim_amp_factor) |
                                     S_028B4C_THDS_PER_SUBGRP(info->ngg_info.prim_amp_factor);

   regs->vgt_gs_instance_cnt = S_028B90_CNT(gs_num_invocations) | S_028B90_ENABLE(gs_num_invocations > 1) |
                               S_028B90_EN_MAX_VERT_OUT_PER_GS_INSTANCE(info->ngg_info.max_vert_out_per_gs_instance);

   if (pdev->info.gfx_level >= GFX11) {
      /* This should be <= 252 for performance on Gfx11. 256 works too but is slower. */
      const uint32_t max_prim_grp_size = pdev->info.gfx_level >= GFX12 ? 256 : 252;

      regs->ngg.ge_cntl = S_03096C_PRIMS_PER_SUBGRP(info->ngg_info.max_gsprims) |
                          S_03096C_VERTS_PER_SUBGRP(info->ngg_info.hw_max_esverts) |
                          S_03096C_PRIM_GRP_SIZE_GFX11(max_prim_grp_size) |
                          S_03096C_DIS_PG_SIZE_ADJUST_FOR_STRIP(pdev->info.gfx_level >= GFX12);
   } else {
      regs->ngg.ge_cntl = S_03096C_PRIM_GRP_SIZE_GFX10(info->ngg_info.max_gsprims) |
                          S_03096C_VERT_GRP_SIZE(info->ngg_info.hw_max_esverts);

      regs->vgt_gs_onchip_cntl = S_028A44_ES_VERTS_PER_SUBGRP(info->ngg_info.hw_max_esverts) |
                                 S_028A44_GS_PRIMS_PER_SUBGRP(info->ngg_info.max_gsprims) |
                                 S_028A44_GS_INST_PRIMS_IN_SUBGRP(info->ngg_info.max_gsprims * gs_num_invocations);
   }

   regs->vgt_gs_max_vert_out = info->gs.vertices_out;
}

void
radv_precompute_registers_hw_ms(struct radv_device *device, struct radv_shader *shader)
{
   const struct radv_physical_device *pdev = radv_device_physical(device);
   const struct radv_shader_info *info = &shader->info;
   struct radv_shader_regs *regs = &shader->regs;

   radv_precompute_registers_hw_ngg(device, shader);

   regs->vgt_gs_max_vert_out = pdev->info.gfx_level >= GFX11 ? info->ngg_info.max_out_verts : info->workgroup_size;
   /* RADV_BC250_MESH_AMD aligns the workgroup to the wave size; keep the base driver's
    * VGT_GS_MAX_VERT_OUT = max(API threads, V, P) (= T), unaligned. */
   if (info->ms.bc250_amd_size && pdev->info.gfx_level < GFX11)
      regs->vgt_gs_max_vert_out = info->ngg_info.prim_amp_factor;

   if ((info->ms.bc250_amd_mesh || info->ms.bc250_amd_size || info->ms.bc250_amd_reuse || info->ms.bc250_fl0) &&
       (BC250_GETENV(BC250_TRACE_COMPILE) || BC250_GETENV(BC250_TRACE_REGS)))
      fprintf(stderr, "BC250 MESH AMD: fl0=%u route=%u size=%u reuse=%u T=%u WG=%u WAVE=%u V=%u GE_NGG_SUBGRP_CNTL=%08x VGT_GS_MAX_VERT_OUT=%u merge_k=%u merge_s=%u scratch_ring=%u%s\n",
              info->ms.bc250_fl0, info->ms.bc250_amd_mesh, info->ms.bc250_amd_size, info->ms.bc250_amd_reuse, info->ngg_info.prim_amp_factor, info->workgroup_size, info->wave_size, info->ngg_info.max_out_verts,
              regs->ngg.ge_ngg_subgrp_cntl, regs->vgt_gs_max_vert_out, info->ms.bc250_merge_k, info->ms.bc250_merge_s, info->ms.needs_ms_scratch_ring,
              info->ms.bc250_merge_dims ? " merge_dims=1" : "");

   regs->ngg.ms.spi_shader_gs_meshlet_dim = S_00B2B0_MESHLET_NUM_THREAD_X(info->cs.block_size[0] - 1) |
                                            S_00B2B0_MESHLET_NUM_THREAD_Y(info->cs.block_size[1] - 1) |
                                            S_00B2B0_MESHLET_NUM_THREAD_Z(info->cs.block_size[2] - 1) |
                                            S_00B2B0_MESHLET_THREADGROUP_SIZE(info->workgroup_size - 1);

   regs->ngg.ms.spi_shader_gs_meshlet_exp_alloc =
      S_00B2B4_MAX_EXP_VERTS(info->ngg_info.max_out_verts) | S_00B2B4_MAX_EXP_PRIMS(info->ngg_info.prim_amp_factor);

   if (pdev->info.gfx_level >= GFX12) {
      const bool derivative_group_quads = info->cs.derivative_group == DERIVATIVE_GROUP_QUADS;

      regs->ngg.ms.spi_shader_gs_meshlet_ctrl =
         S_00B2B8_INTERLEAVE_BITS_X(derivative_group_quads) | S_00B2B8_INTERLEAVE_BITS_Y(derivative_group_quads);
   }
}

static uint32_t
radv_ps_input_type_bits(enum amd_gfx_level gfx_level, const struct radv_shader_info *info, unsigned index,
                        uint32_t default_bits)
{
   if (info->ps.explicit_shaded_mask & BITFIELD_BIT(index)) {
      /* Force parameter cache to be read in passthrough mode. */
      return S_028644_OFFSET(1 << 5) | S_028644_FLAT_SHADE(1);
   } else if (info->ps.explicit_strict_shaded_mask & BITFIELD_BIT(index)) {
      /* Rotate parameter cache contents to strict vertex order. GFX10.3+
       * only: on BC250 (GFX10.1) the bit is reserved, strict inputs are read
       * in the raw order and reordered in the fragment shader
       * (radv_nir_bc250_lower_bary_rotation).
       */
      return (gfx_level >= GFX10_3 ? S_028644_ROTATE_PC_PTR(1) : 0) | S_028644_OFFSET(1 << 5) |
             S_028644_FLAT_SHADE(1);
   } else if (info->ps.float16_hi_shaded_mask & BITFIELD_BIT(index)) {
      /* These must be set even if only the high 16 bits are used. */
      return S_028644_ATTR1_VALID(1) | S_028644_FP16_INTERP_MODE(1) | S_028644_ATTR0_VALID(1);
   } else if (info->ps.float16_shaded_mask & BITFIELD_BIT(index)) {
      return S_028644_FP16_INTERP_MODE(1) | S_028644_ATTR0_VALID(1);
   } else if (info->ps.float32_shaded_mask & BITFIELD_BIT(index)) {
      return 0;
   }

   return default_bits;
}

static void
radv_ps_add_input(struct radv_ps_inputs_regs *in, uint8_t slot, uint32_t cntl)
{
   assert(in->num < ARRAY_SIZE(in->cntl));
   in->slot[in->num] = slot;
   in->cntl[in->num] = cntl;
   in->num++;
}

static void
radv_precompute_ps_inputs(const struct radv_physical_device *pdev, struct radv_shader *shader)
{
   const struct radv_shader_info *info = &shader->info;
   const uint32_t per_prim_bits = pdev->info.gfx_level >= GFX11 ? S_028644_PRIM_ATTR(1) : 0;
   const uint32_t flat_bits = S_028644_FLAT_SHADE(1);
   struct radv_ps_inputs_regs *in = &shader->regs.ps.inputs;

   in->num = 0;
   in->viewport_index = RADV_PS_INPUT_NONE;
   in->prim_id_index = RADV_PS_INPUT_NONE;

   if (info->ps.has_pcoord)
      radv_ps_add_input(in, VARYING_SLOT_PNTC, 0);

   if (info->ps.input_clips_culls_mask & 0x0f)
      radv_ps_add_input(in, VARYING_SLOT_CLIP_DIST0, 0);

   if (info->ps.input_clips_culls_mask & 0xf0)
      radv_ps_add_input(in, VARYING_SLOT_CLIP_DIST1, 0);

   u_foreach_bit (i, info->ps.input_mask)
      radv_ps_add_input(in, VARYING_SLOT_VAR0 + i, radv_ps_input_type_bits(pdev->info.gfx_level, info, in->num, flat_bits));

   /* Potentially per-primitive PS inputs, decided at emit time.
    * Match ac_nir_assign_io_locations.c slot order: PRIMITIVE_ID (21) < VIEWPORT (23) < PSR (24). */
   if (info->ps.prim_id_input) {
      in->prim_id_index = in->num;
      radv_ps_add_input(in, VARYING_SLOT_PRIMITIVE_ID, flat_bits);
   }

   if (info->ps.viewport_index_input) {
      in->viewport_index = in->num;
      radv_ps_add_input(in, VARYING_SLOT_VIEWPORT, flat_bits);
   }

   if (info->ps.prim_shading_rate_input)
      radv_ps_add_input(in, VARYING_SLOT_PRIMITIVE_SHADING_RATE, flat_bits);

   /* Per-primitive PS inputs: the HW needs these to be last. */
   in->num_per_primitive = util_bitcount(info->ps.input_per_primitive_mask);
   u_foreach_bit (i, info->ps.input_per_primitive_mask)
      radv_ps_add_input(in, VARYING_SLOT_VAR0 + i, radv_ps_input_type_bits(pdev->info.gfx_level, info, in->num, per_prim_bits));
}

void
radv_precompute_registers_hw_fs(struct radv_device *device, struct radv_shader *shader)
{
   const struct radv_physical_device *pdev = radv_device_physical(device);
   const struct radv_shader_info *info = &shader->info;
   struct radv_shader_regs *regs = &shader->regs;

   unsigned conservative_z_export = V_02880C_EXPORT_ANY_Z;
   if (info->ps.depth_layout == FRAG_DEPTH_LAYOUT_GREATER)
      conservative_z_export = V_02880C_EXPORT_GREATER_THAN_Z;
   else if (info->ps.depth_layout == FRAG_DEPTH_LAYOUT_LESS)
      conservative_z_export = V_02880C_EXPORT_LESS_THAN_Z;

   const unsigned z_order =
      info->ps.early_fragment_test || !info->ps.writes_memory ? V_02880C_EARLY_Z_THEN_LATE_Z : V_02880C_LATE_Z;

   /* It shouldn't be needed to export gl_SampleMask when MSAA is disabled, but this appears to break Project Cars
    * (DXVK). See https://bugs.freedesktop.org/show_bug.cgi?id=109401
    */
   const bool mask_export_enable = info->ps.writes_sample_mask;
   const bool disable_rbplus = pdev->info.has_rbplus && !pdev->info.rbplus_allowed;

   regs->ps.db_shader_control =
      S_02880C_KILL_ENABLE(info->ps.can_discard) | S_02880C_CONSERVATIVE_Z_EXPORT(conservative_z_export) |
      S_02880C_Z_ORDER(z_order) | S_02880C_DEPTH_BEFORE_SHADER(info->ps.early_fragment_test) |
      S_02880C_PRE_SHADER_DEPTH_COVERAGE_ENABLE(info->ps.post_depth_coverage) |
      S_02880C_EXEC_ON_HIER_FAIL(info->ps.writes_memory) | S_02880C_EXEC_ON_NOOP(info->ps.writes_memory) |
      S_02880C_DUAL_QUAD_DISABLE(disable_rbplus) | S_02880C_PRIMITIVE_ORDERED_PIXEL_SHADER(info->ps.pops);

   if (!info->ps.has_epilog) {
      regs->ps.db_shader_control |= S_02880C_Z_EXPORT_ENABLE(info->ps.writes_z) |
                                    S_02880C_STENCIL_TEST_VAL_EXPORT_ENABLE(info->ps.writes_stencil) |
                                    S_02880C_MASK_EXPORT_ENABLE(mask_export_enable);
   }

   if (pdev->info.gfx_level >= GFX12) {
      regs->ps.spi_ps_in_control = S_028640_PS_W32_EN(info->wave_size == 32);
      regs->ps.spi_gs_out_config_ps = S_00B0C4_NUM_INTERP(info->ps.num_inputs);

      unsigned inst_pref_size = radv_get_inst_pref_size(&device->compiler_info, shader->exec_size);
      regs->ps.spi_shader_pgm_rsrc4_ps =
         S_00B01C_WAVE_LIMIT_GFX12(0x3FF) | S_00B01C_LDS_GROUP_SIZE_GFX12(1) | S_00B01C_INST_PREF_SIZE(inst_pref_size);

      if (info->ps.depth_layout == FRAG_DEPTH_LAYOUT_GREATER)
         regs->ps.pa_sc_hisz_control |= S_028BBC_CONSERVATIVE_Z_EXPORT(V_028BBC_EXPORT_GREATER_THAN_Z);
      else if (info->ps.depth_layout == FRAG_DEPTH_LAYOUT_LESS)
         regs->ps.pa_sc_hisz_control |= S_028BBC_CONSERVATIVE_Z_EXPORT(V_028BBC_EXPORT_LESS_THAN_Z);
   } else {
      /* GFX11 workaround when there are no PS inputs but LDS is used. */
      const bool param_gen = pdev->info.gfx_level == GFX11 && !info->ps.num_inputs && shader->config.lds_size;

      regs->ps.spi_ps_in_control = S_0286D8_PS_W32_EN(info->wave_size == 32) | S_0286D8_PARAM_GEN(param_gen);

      /* Can't precompute NUM_INTERP on GFX10.3 because per-primititve attributes
       * are tracked separately in NUM_PRIM_INTERP.
       */
      if (pdev->info.gfx_level != GFX10_3) {
         regs->ps.spi_ps_in_control |= S_0286D8_NUM_INTERP(info->ps.num_inputs);
      }

      if (pdev->info.gfx_level >= GFX11) {
         unsigned inst_pref_size = radv_get_inst_pref_size(&device->compiler_info, shader->exec_size);

         unsigned cu_mask_ps = ac_gfx103_get_cu_mask_ps(&pdev->info);

         regs->ps.spi_shader_pgm_rsrc4_ps =
            ac_apply_cu_en(S_00B004_CU_EN(cu_mask_ps >> 16) | S_00B004_INST_PREF_SIZE(inst_pref_size), C_00B004_CU_EN,
                           16, &pdev->info);
      }

      if (pdev->info.gfx_level >= GFX9 && pdev->info.gfx_level < GFX11)
         regs->ps.pa_sc_shader_control = S_028C40_LOAD_COLLISION_WAVEID(info->ps.pops);
   }

   regs->ps.spi_shader_z_format = ac_get_spi_shader_z_format(
      info->ps.writes_z, info->ps.writes_stencil, info->ps.writes_sample_mask, info->ps.writes_mrt0_alpha_to_mrtz);

   radv_precompute_ps_inputs(pdev, shader);
}

void
radv_precompute_vgt_ps_inputs(const struct radv_physical_device *pdev, struct radv_shader *shader)
{
   const struct radv_vs_output_info *outinfo = &shader->info.outinfo;
   const uint32_t per_prim_bits = pdev->info.gfx_level >= GFX11 ? S_028644_PRIM_ATTR(1) : 0;
   struct radv_vgt_ps_inputs_regs *r = &shader->regs.ps_inputs;

   r->exported_mask = 0;

   for (unsigned slot = 0; slot < VARYING_SLOT_MAX; slot++) {
      const uint32_t offset = outinfo->vs_output_param_offset[slot];

      if (offset == AC_EXP_PARAM_UNDEFINED) {
         /* The input is UNDEFINED, use zero. */
         r->offset[slot] = S_028644_OFFSET(0x20) | S_028644_DEFAULT_VAL(0);
      } else if (offset >= AC_EXP_PARAM_DEFAULT_VAL_0000 && offset <= AC_EXP_PARAM_DEFAULT_VAL_1111) {
         /* The input is a DEFAULT_VAL constant. */
         r->offset[slot] = S_028644_OFFSET(0x20) | S_028644_DEFAULT_VAL(offset - AC_EXP_PARAM_DEFAULT_VAL_0000);
      } else {
         r->offset[slot] = S_028644_OFFSET(offset);
         r->exported_mask |= BITFIELD64_BIT(slot);
      }
   }

   /* Point coord is FS-only and doesn't depend on the last pre-rasterization shader. */
   r->offset[VARYING_SLOT_PNTC] = S_028644_PT_SPRITE_TEX(1) | S_028644_OFFSET(0x20);

   /* Per-primitive outputs for viewport index and primitive ID. */
   if (outinfo->writes_viewport_index_per_primitive) {
      r->viewport_per_primitive = true;
      r->viewport_cntl = r->offset[VARYING_SLOT_VIEWPORT];
      if (r->exported_mask & BITFIELD64_BIT(VARYING_SLOT_VIEWPORT))
         r->viewport_cntl |= per_prim_bits;
   }

   if (outinfo->export_prim_id_per_primitive) {
      r->prim_id_per_primitive = true;
      r->prim_id_cntl = r->offset[VARYING_SLOT_PRIMITIVE_ID];
      if (r->exported_mask & BITFIELD64_BIT(VARYING_SLOT_PRIMITIVE_ID))
         r->prim_id_cntl |= per_prim_bits;
   }
}

void
radv_shader_combine_cfg_vs_tcs(const struct radv_device *device, const struct radv_shader *vs,
                               const struct radv_shader *tcs, uint32_t *rsrc1_out, uint32_t *rsrc2_out)
{
   const struct radv_physical_device *pdev = radv_device_physical(device);

   if (rsrc1_out) {
      uint32_t rsrc1 = vs->config.rsrc1;

      if (pdev->info.gfx_level >= GFX13) {
         if (G_00B848_VGPRS_GFX13(tcs->config.rsrc1) > G_00B848_VGPRS_GFX13(rsrc1))
            rsrc1 = (rsrc1 & C_00B848_VGPRS_GFX13) | (tcs->config.rsrc1 & ~C_00B848_VGPRS_GFX13);
      } else {
         if (G_00B848_VGPRS_GFX6(tcs->config.rsrc1) > G_00B848_VGPRS_GFX6(rsrc1))
            rsrc1 = (rsrc1 & C_00B848_VGPRS_GFX6) | (tcs->config.rsrc1 & ~C_00B848_VGPRS_GFX6);
         if (G_00B228_SGPRS(tcs->config.rsrc1) > G_00B228_SGPRS(rsrc1))
            rsrc1 = (rsrc1 & C_00B228_SGPRS) | (tcs->config.rsrc1 & ~C_00B228_SGPRS);
      }
      if (G_00B428_LS_VGPR_COMP_CNT(tcs->config.rsrc1) > G_00B428_LS_VGPR_COMP_CNT(rsrc1))
         rsrc1 = (rsrc1 & C_00B428_LS_VGPR_COMP_CNT) | (tcs->config.rsrc1 & ~C_00B428_LS_VGPR_COMP_CNT);

      if (pdev->info.gfx_level >= GFX10 && pdev->info.gfx_level < GFX12)
         rsrc1 |= tcs->config.rsrc1 & ~C_00B428_MEM_ORDERED;

      *rsrc1_out = rsrc1;
   }

   if (rsrc2_out) {
      uint32_t rsrc2 = vs->config.rsrc2;

      rsrc2 |= tcs->config.rsrc2 & ~C_00B12C_SCRATCH_EN;

      *rsrc2_out = rsrc2;
   }
}

void
radv_shader_combine_cfg_vs_gs(const struct radv_device *device, const struct radv_shader *vs,
                              const struct radv_shader *gs, uint32_t *rsrc1_out, uint32_t *rsrc2_out,
                              uint32_t *rsrc4_out)
{
   const struct radv_physical_device *pdev = radv_device_physical(device);

   assert(G_00B12C_USER_SGPR(vs->config.rsrc2) == G_00B12C_USER_SGPR(gs->config.rsrc2));

   if (rsrc1_out) {
      uint32_t rsrc1 = vs->config.rsrc1;

      if (pdev->info.gfx_level >= GFX13) {
         if (G_00B848_VGPRS_GFX13(gs->config.rsrc1) > G_00B848_VGPRS_GFX13(rsrc1))
            rsrc1 = (rsrc1 & C_00B848_VGPRS_GFX13) | (gs->config.rsrc1 & ~C_00B848_VGPRS_GFX13);
      } else {
         if (G_00B848_VGPRS_GFX6(gs->config.rsrc1) > G_00B848_VGPRS_GFX6(rsrc1))
            rsrc1 = (rsrc1 & C_00B848_VGPRS_GFX6) | (gs->config.rsrc1 & ~C_00B848_VGPRS_GFX6);
         if (G_00B228_SGPRS(gs->config.rsrc1) > G_00B228_SGPRS(rsrc1))
            rsrc1 = (rsrc1 & C_00B228_SGPRS) | (gs->config.rsrc1 & ~C_00B228_SGPRS);
      }
      if (G_00B228_GS_VGPR_COMP_CNT(gs->config.rsrc1) > G_00B228_GS_VGPR_COMP_CNT(rsrc1))
         rsrc1 = (rsrc1 & C_00B228_GS_VGPR_COMP_CNT) | (gs->config.rsrc1 & ~C_00B228_GS_VGPR_COMP_CNT);

      if (pdev->info.gfx_level >= GFX10 && pdev->info.gfx_level < GFX12)
         rsrc1 |= gs->config.rsrc1 & ~C_00B228_MEM_ORDERED;

      *rsrc1_out = rsrc1;
   }

   if (rsrc2_out) {
      uint32_t rsrc2 = vs->config.rsrc2;
      uint32_t lds_size;

      if (G_00B22C_ES_VGPR_COMP_CNT(gs->config.rsrc2) > G_00B22C_ES_VGPR_COMP_CNT(rsrc2))
         rsrc2 = (rsrc2 & C_00B22C_ES_VGPR_COMP_CNT) | (gs->config.rsrc2 & ~C_00B22C_ES_VGPR_COMP_CNT);

      rsrc2 |= gs->config.rsrc2 & ~(C_00B12C_SCRATCH_EN & C_00B12C_SO_EN & C_00B12C_SO_BASE0_EN & C_00B12C_SO_BASE1_EN &
                                    C_00B12C_SO_BASE2_EN & C_00B12C_SO_BASE3_EN);
      if (gs->info.is_ngg) {
         lds_size = gs->info.ngg_info.lds_size;
      } else {
         lds_size = gs->info.legacy_gs_info.lds_size;
      }

      rsrc2 |= S_00B22C_LDS_SIZE(ac_shader_encode_lds_size(lds_size, pdev->info.gfx_level, MESA_SHADER_VERTEX));

      *rsrc2_out = rsrc2;
   }

   if (rsrc4_out && pdev->info.gfx_level >= GFX11) {
      uint32_t inst_pref_mask = pdev->info.gfx_level >= GFX12 ? C_00B220_INST_PREF_SIZE : C_00B204_INST_PREF_SIZE;

      *rsrc4_out = (vs->regs.spi_shader_pgm_rsrc4_gs_hs & ~inst_pref_mask) |
                   (gs->regs.spi_shader_pgm_rsrc4_gs_hs & inst_pref_mask);
   }
}

void
radv_shader_combine_cfg_tes_gs(const struct radv_device *device, const struct radv_shader *tes,
                               const struct radv_shader *gs, uint32_t *rsrc1_out, uint32_t *rsrc2_out,
                               uint32_t *rsrc4_out)
{
   radv_shader_combine_cfg_vs_gs(device, tes, gs, rsrc1_out, rsrc2_out, rsrc4_out);

   if (rsrc2_out) {
      *rsrc2_out |= S_00B22C_OC_LDS_EN(1);
   }
}

unsigned
radv_compute_spi_ps_input(const struct radv_compiler_info *compiler_info,
                          const struct radv_graphics_state_key *gfx_state, const struct radv_shader_info *info)
{
   enum amd_gfx_level gfx_level = compiler_info->ac->gfx_level;
   unsigned spi_ps_input;

   spi_ps_input = S_0286CC_PERSP_CENTER_ENA(info->ps.reads_persp_center) |
                  S_0286CC_PERSP_CENTROID_ENA(info->ps.reads_persp_centroid) |
                  S_0286CC_PERSP_SAMPLE_ENA(info->ps.reads_persp_sample) |
                  S_0286CC_LINEAR_CENTER_ENA(info->ps.reads_linear_center) |
                  S_0286CC_LINEAR_CENTROID_ENA(info->ps.reads_linear_centroid) |
                  S_0286CC_LINEAR_SAMPLE_ENA(info->ps.reads_linear_sample) |
                  S_0286CC_PERSP_PULL_MODEL_ENA(info->ps.reads_barycentric_model) |
                  S_0286CC_FRONT_FACE_ENA(info->ps.reads_front_face) |
                  S_0286CC_POS_FIXED_PT_ENA(info->ps.reads_pixel_coord);

   if (info->ps.reads_frag_coord_mask) {
      uint8_t mask = info->ps.reads_frag_coord_mask;

      for (unsigned i = 0; i < 4; i++) {
         if (mask & (1 << i))
            spi_ps_input |= S_0286CC_POS_X_FLOAT_ENA(1) << i;
      }

      if (gfx_state->adjust_frag_coord_z && info->ps.reads_frag_coord_mask & (1 << 2)) {
         spi_ps_input |= S_0286CC_ANCILLARY_ENA(1);
      }
   }

   if (info->ps.reads_sample_id || info->ps.reads_frag_shading_rate || info->ps.reads_layer ||
       (!gfx_state->has_vrs_ds_export_bug && info->ps.reads_fully_covered)) {
      spi_ps_input |= S_0286CC_ANCILLARY_ENA(1);
   }

   if (info->ps.reads_sample_mask_in || info->ps.reads_fully_covered || info->ps.needs_poly_line_smooth_coverage) {
      spi_ps_input |= S_0286CC_SAMPLE_COVERAGE_ENA(1) |
                      S_02865C_COVERAGE_TO_SHADER_SELECT(gfx_level >= GFX12 && info->ps.reads_fully_covered);
   }

   /* POW_W_FLOAT requires that one set of perspective barycentric coordinates is enabled. */
   if (G_0286CC_POS_W_FLOAT_ENA(spi_ps_input) && !G_0286CC_PERSP_SAMPLE_ENA(spi_ps_input) &&
       !G_0286CC_PERSP_CENTER_ENA(spi_ps_input) && !G_0286CC_PERSP_CENTROID_ENA(spi_ps_input) &&
       !G_0286CC_PERSP_PULL_MODEL_ENA(spi_ps_input))
      spi_ps_input |= S_0286CC_PERSP_CENTER_ENA(1);

   if (!G_0286CC_PERSP_SAMPLE_ENA(spi_ps_input) && !G_0286CC_PERSP_CENTER_ENA(spi_ps_input) &&
       !G_0286CC_PERSP_CENTROID_ENA(spi_ps_input) && !G_0286CC_PERSP_PULL_MODEL_ENA(spi_ps_input) &&
       !G_0286CC_LINEAR_SAMPLE_ENA(spi_ps_input) && !G_0286CC_LINEAR_CENTER_ENA(spi_ps_input) &&
       !G_0286CC_LINEAR_CENTROID_ENA(spi_ps_input) && !G_0286CC_LINE_STIPPLE_TEX_ENA(spi_ps_input)) {
      /* At least one of PERSP_*, LINEAR_*, or LINE_STIPPLE_TEX must be enabled.
       * LINE_STIPPLE_TEX uses the least number of initialized VGPRs, so let's use it because
       * pixel throughput is limited by the number of initialized VGPRs.
       *
       * We can't set LINE_STIPPLE_TEX on GFX12 because it reduces primitive throughput to only
       * 1 SE. Other gens are fine (tested on Navi10, Navi21, Navi31).
       * TODO: Test Strix Halo.
       */
      if (gfx_level == GFX12)
         spi_ps_input |= S_0286CC_PERSP_SAMPLE_ENA(1);
      else
         spi_ps_input |= S_0286CC_LINE_STIPPLE_TEX_ENA(1);
   }

   return spi_ps_input;
}

void
radv_get_tess_wg_info(const struct radv_compiler_info *compiler_info, const ac_nir_tess_io_info *io_info,
                      unsigned tcs_vertices_out, unsigned tcs_num_input_vertices, unsigned tcs_num_lds_inputs,
                      unsigned *num_patches_per_wg, unsigned *lds_size)
{
   const uint32_t lds_input_vertex_size = get_tcs_input_vertex_stride(tcs_num_lds_inputs);

   ac_nir_compute_tess_wg_info(compiler_info->ac, io_info, tcs_vertices_out, compiler_info->key.ge_wave_size, false,
                               tcs_num_input_vertices, lds_input_vertex_size, 0, num_patches_per_wg, lds_size);
}

static const mesa_shader_stage graphics_shader_order[] = {
   MESA_SHADER_VERTEX,   MESA_SHADER_TESS_CTRL, MESA_SHADER_TESS_EVAL, MESA_SHADER_GEOMETRY,

   MESA_SHADER_TASK,     MESA_SHADER_MESH,

   MESA_SHADER_FRAGMENT,
};

static bool
format_is_int8(const struct util_format_description *desc)
{
   int channel = util_format_get_first_non_void_channel(desc->format);

   return channel >= 0 && desc->channel[channel].pure_integer && desc->channel[channel].size == 8;
}

static bool
format_is_int10(const struct util_format_description *desc)
{
   if (desc->nr_channels != 4)
      return false;
   for (unsigned i = 0; i < 4; i++) {
      if (desc->channel[i].pure_integer && desc->channel[i].size == 10)
         return true;
   }
   return false;
}

/* The widths of R, G and B (ac_unorm_round_width) that an FP16_ABGR export to this format rounds to
 * before the pack (radv_generate_ps_epilog_key), or 0: a UNORM format in the RGB colour space whose R, G
 * and B are each at most 10 bits and not 8. The widths come through the swizzle, so they follow the
 * colour channel, not the storage position; a colour channel that the format does not store is not
 * rounded. Above 10 bits the pack can lose nearly a whole step, more than the quarter-step offset of the
 * rounding absorbs. 8-bit targets keep the plain pack: they are the most common targets, every c / 255
 * value is stored exactly there, and the cost of the five ALU operations per channel is not measured.
 */
static uint16_t
format_unorm_round_bits(const struct util_format_description *desc)
{
   if (desc->colorspace != UTIL_FORMAT_COLORSPACE_RGB)
      return 0;

   uint16_t bits = 0;
   for (unsigned i = 0; i < 3; i++) {
      const unsigned swizzle = desc->swizzle[i];
      if (swizzle > PIPE_SWIZZLE_W)
         continue;

      const struct util_format_channel_description *chan = &desc->channel[swizzle];
      if (chan->type != UTIL_FORMAT_TYPE_UNSIGNED || !chan->normalized || chan->pure_integer || chan->size > 10 ||
          chan->size == 8)
         return 0;
      bits |= chan->size << (4 * i);
   }
   return bits;
}

static bool
format_is_float32(const struct util_format_description *desc)
{
   int channel = util_format_get_first_non_void_channel(desc->format);

   return channel >= 0 && desc->channel[channel].type == UTIL_FORMAT_TYPE_FLOAT && desc->channel[channel].size == 32;
}

static bool
format_ignores_signed_zero(const struct util_format_description *desc)
{
   /* Unsigned float formats don't care about signed zeros. */
   if (desc->format == PIPE_FORMAT_R11G11B10_FLOAT || desc->format == PIPE_FORMAT_R9G9B9E5_FLOAT)
      return true;

   for (unsigned i = 0; i < desc->nr_channels; i++) {
      if (desc->channel[i].pure_integer || desc->channel[i].type == UTIL_FORMAT_TYPE_FLOAT)
         return false;
   }

   return true;
}

struct radv_ia_multi_vgt_param_helpers
radv_compute_ia_multi_vgt_param(const struct radv_device *device, struct radv_shader *const *shaders)
{
   const struct radv_physical_device *pdev = radv_device_physical(device);
   struct radv_ia_multi_vgt_param_helpers ia_multi_vgt_param = {0};

   if (shaders[MESA_SHADER_TESS_CTRL]) {
      const struct radv_shader *tes = radv_get_shader(shaders, MESA_SHADER_TESS_EVAL);

      /* SWITCH_ON_EOI must be set if PrimID is used. */
      if (shaders[MESA_SHADER_TESS_CTRL]->info.uses_prim_id || tes->info.uses_prim_id ||
          (tes->info.merged_shader_compiled_separately && shaders[MESA_SHADER_GEOMETRY]->info.uses_prim_id))
         ia_multi_vgt_param.ia_switch_on_eoi = true;
      if (shaders[MESA_SHADER_FRAGMENT] && shaders[MESA_SHADER_FRAGMENT]->info.ps.prim_id_input)
         ia_multi_vgt_param.ia_switch_on_eoi = true;
      if (shaders[MESA_SHADER_GEOMETRY] && shaders[MESA_SHADER_GEOMETRY]->info.uses_prim_id)
         ia_multi_vgt_param.ia_switch_on_eoi = true;
   }

   if (shaders[MESA_SHADER_TESS_CTRL]) {
      /* Bug with tessellation and GS on Bonaire and older 2 SE chips. */
      if ((pdev->info.family == CHIP_TAHITI || pdev->info.family == CHIP_PITCAIRN ||
           pdev->info.family == CHIP_BONAIRE) &&
          shaders[MESA_SHADER_GEOMETRY])
         ia_multi_vgt_param.partial_vs_wave = true;
      /* Needed for 028B6C_DISTRIBUTION_MODE != 0 */
      if (pdev->info.has_distributed_tess) {
         if (shaders[MESA_SHADER_GEOMETRY]) {
            if (pdev->info.gfx_level <= GFX8)
               ia_multi_vgt_param.partial_es_wave = true;
         } else {
            ia_multi_vgt_param.partial_vs_wave = true;
         }
      }
   }

   if (shaders[MESA_SHADER_GEOMETRY]) {
      /* On these chips there is the possibility of a hang if a GS is used and partial_vs_wave is
       * not set.
       *
       * This mostly does not hit 4-SE chips, as those typically set ia_switch_on_eoi and then
       * partial_vs_wave is set for GS shaders due to another workaround.
       *
       * Reproducer: https://bugs.freedesktop.org/show_bug.cgi?id=109242
       */
      if (pdev->info.family == CHIP_TONGA || pdev->info.family == CHIP_FIJI || pdev->info.family == CHIP_POLARIS10 ||
          pdev->info.family == CHIP_POLARIS11 || pdev->info.family == CHIP_POLARIS12 ||
          pdev->info.family == CHIP_VEGAM) {
         ia_multi_vgt_param.partial_vs_wave = true;
      }
   }

   ia_multi_vgt_param.base =
      /* The following field was moved to VGT_SHADER_STAGES_EN in GFX9. */
      S_028AA8_MAX_PRIMGRP_IN_WAVE(pdev->info.gfx_level == GFX8 ? 2 : 0) |
      S_030960_EN_INST_OPT_BASIC(pdev->info.gfx_level >= GFX9) | S_030960_EN_INST_OPT_ADV(pdev->info.gfx_level >= GFX9);

   return ia_multi_vgt_param;
}

static bool
radv_should_export_multiview(const struct radv_shader_stage *stage)
{
   /* Export the layer in the last VGT stage if multiview is used.
    * Also checks for NONE stage, which happens when we have depth-only rendering.
    * When the next stage is unknown (with GPL or ESO), the layer is exported unconditionally.
    */
   return stage->key.multiview && radv_is_last_vgt_stage(stage) &&
          !(stage->nir->info.outputs_written & VARYING_BIT_LAYER);
}

static void
merge_tess_info(struct shader_info *tes_info, struct shader_info *tcs_info)
{
   /* The Vulkan 1.0.38 spec, section 21.1 Tessellator says:
    *
    *    "PointMode. Controls generation of points rather than triangles
    *     or lines. This functionality defaults to disabled, and is
    *     enabled if either shader stage includes the execution mode.
    *
    * and about Triangles, Quads, IsoLines, VertexOrderCw, VertexOrderCcw,
    * PointMode, SpacingEqual, SpacingFractionalEven, SpacingFractionalOdd,
    * and OutputVertices, it says:
    *
    *    "One mode must be set in at least one of the tessellation
    *     shader stages."
    *
    * So, the fields can be set in either the TCS or TES, but they must
    * agree if set in both.  Our backend looks at TES, so bitwise-or in
    * the values from the TCS.
    */
   assert(tcs_info->tess.tcs_vertices_out == 0 || tes_info->tess.tcs_vertices_out == 0 ||
          tcs_info->tess.tcs_vertices_out == tes_info->tess.tcs_vertices_out);
   tes_info->tess.tcs_vertices_out |= tcs_info->tess.tcs_vertices_out;

   assert(tcs_info->tess.spacing == TESS_SPACING_UNSPECIFIED || tes_info->tess.spacing == TESS_SPACING_UNSPECIFIED ||
          tcs_info->tess.spacing == tes_info->tess.spacing);
   tes_info->tess.spacing |= tcs_info->tess.spacing;

   assert(tcs_info->tess._primitive_mode == TESS_PRIMITIVE_UNSPECIFIED ||
          tes_info->tess._primitive_mode == TESS_PRIMITIVE_UNSPECIFIED ||
          tcs_info->tess._primitive_mode == tes_info->tess._primitive_mode);
   tes_info->tess._primitive_mode |= tcs_info->tess._primitive_mode;
   tes_info->tess.ccw |= tcs_info->tess.ccw;
   tes_info->tess.point_mode |= tcs_info->tess.point_mode;

   /* Copy the merged info back to the TCS */
   tcs_info->tess.tcs_vertices_out = tes_info->tess.tcs_vertices_out;
   tcs_info->tess._primitive_mode = tes_info->tess._primitive_mode;
}

static void
radv_graphics_shaders_fill_linked_vs_io_info(struct radv_shader_stage *vs_stage,
                                             struct radv_shader_stage *consumer_stage)
{
   const unsigned num_reserved_slots = util_bitcount64(consumer_stage->nir->info.inputs_read);
   vs_stage->info.vs.num_linked_outputs = num_reserved_slots;
   vs_stage->info.outputs_linked = true;

   switch (consumer_stage->stage) {
   case MESA_SHADER_TESS_CTRL: {
      consumer_stage->info.tcs.num_linked_inputs = num_reserved_slots;
      consumer_stage->info.inputs_linked = true;
      break;
   }
   case MESA_SHADER_GEOMETRY: {
      consumer_stage->info.gs.num_linked_inputs = num_reserved_slots;
      consumer_stage->info.inputs_linked = true;
      break;
   }
   default:
      UNREACHABLE("invalid next stage for VS");
   }
}

static void
radv_graphics_shaders_fill_linked_tcs_tes_io_info(struct radv_shader_stage *tcs_stage,
                                                  struct radv_shader_stage *tes_stage)
{
   assume(tes_stage->stage == MESA_SHADER_TESS_EVAL);

   /* Count the number of per-vertex output slots we need to reserve for the TCS and TES. */
   const uint64_t per_vertex_mask =
      tes_stage->nir->info.inputs_read & ~(VARYING_BIT_TESS_LEVEL_OUTER | VARYING_BIT_TESS_LEVEL_INNER);
   const unsigned num_reserved_slots = util_bitcount64(per_vertex_mask);

   /* Count the number of per-patch output slots we need to reserve for the TCS and TES.
    * This is necessary because we need it to determine the patch size in VRAM.
    */
   const uint64_t tess_lvl_mask =
      tes_stage->nir->info.inputs_read & (VARYING_BIT_TESS_LEVEL_OUTER | VARYING_BIT_TESS_LEVEL_INNER);
   const unsigned num_reserved_patch_slots =
      util_bitcount64(tess_lvl_mask) + util_bitcount64(tes_stage->nir->info.patch_inputs_read);

   tcs_stage->info.outputs_linked = true;

   tes_stage->info.tes.num_linked_inputs = num_reserved_slots;
   tes_stage->info.tes.num_linked_patch_inputs = num_reserved_patch_slots;
   tes_stage->info.inputs_linked = true;
}

static void
radv_graphics_shaders_fill_linked_tes_gs_io_info(struct radv_shader_stage *tes_stage,
                                                 struct radv_shader_stage *gs_stage)
{
   assume(gs_stage->stage == MESA_SHADER_GEOMETRY);

   const unsigned num_reserved_slots = util_bitcount64(gs_stage->nir->info.inputs_read);
   tes_stage->info.tes.num_linked_outputs = num_reserved_slots;
   tes_stage->info.outputs_linked = true;
   gs_stage->info.gs.num_linked_inputs = num_reserved_slots;
   gs_stage->info.inputs_linked = true;
}

static void
radv_graphics_shaders_fill_linked_io_info(struct radv_shader_stage *producer_stage,
                                          struct radv_shader_stage *consumer_stage)
{
   /* We don't need to fill this info for the last pre-rasterization stage. */
   if (consumer_stage->stage == MESA_SHADER_FRAGMENT)
      return;

   switch (producer_stage->stage) {
   case MESA_SHADER_VERTEX:
      radv_graphics_shaders_fill_linked_vs_io_info(producer_stage, consumer_stage);
      break;

   case MESA_SHADER_TESS_CTRL:
      radv_graphics_shaders_fill_linked_tcs_tes_io_info(producer_stage, consumer_stage);
      break;

   case MESA_SHADER_TESS_EVAL:
      radv_graphics_shaders_fill_linked_tes_gs_io_info(producer_stage, consumer_stage);
      break;

   default:
      break;
   }
}

/**
 * Varying optimizations performed on lowered shader I/O.
 *
 * We do this after lowering shader I/O because this is more effective
 * than running the same optimizations on I/O derefs.
 */
static void
radv_graphics_shaders_link_varyings(struct radv_shader_stage *stages, enum amd_gfx_level gfx_level,
                                    const struct radv_graphics_state_key *gfx_state)
{
   bool fs_layer_lowered_to_input = false;

   /* Prepare shaders before running nir_opt_varyings. */
   for (int i = 0; i < ARRAY_SIZE(graphics_shader_order); ++i) {
      const mesa_shader_stage s = graphics_shader_order[i];
      if (!stages[s].nir)
         continue;

      if (stages[s].key.optimisations_disabled)
         continue;

      nir_shader *shader = stages[s].nir;

      /* It is expected by nir_opt_varyings that no undefined stores are present in the shader. */
      NIR_PASS(_, shader, nir_opt_undef);

      /* Update load/store alignments because inter-stage code motion may move instructions used to deduce this info. */
      NIR_PASS(_, shader, nir_opt_load_store_update_alignments);

      if (s == MESA_SHADER_FRAGMENT) {
         /* LAYER_ID must be an input to be optimizable by nir_opt_varyings.
          * PRIMITIVE_ID too, but that's already an input.
          */
         NIR_PASS(fs_layer_lowered_to_input, shader, nir_lower_sysvals_to_varyings,
                  &(nir_lower_sysvals_to_varyings_options){.layer_id = true});
      }
   }

   int highest_changed_producer = -1;

   /* Optimize varyings from first to last stage. */
   for (int i = 0; i < ARRAY_SIZE(graphics_shader_order); ++i) {
      const mesa_shader_stage s = graphics_shader_order[i];
      const mesa_shader_stage next = stages[s].info.next_stage;
      if (!stages[s].nir || next == MESA_SHADER_NONE || !stages[next].nir)
         continue;

      if (stages[s].key.optimisations_disabled || stages[next].key.optimisations_disabled)
         continue;

      nir_shader *producer = stages[s].nir;
      nir_shader *consumer = stages[next].nir;

      if (s == MESA_SHADER_GEOMETRY && next == MESA_SHADER_FRAGMENT && gfx_state && gfx_state->rs.rasterized_stream != 0)
         continue;

      const nir_opt_varyings_progress p = ac_nir_opt_varyings_preserving_gs_raster_map(producer, consumer);

      /* Run algebraic optimizations on shaders that changed. */
      if (p & nir_progress_producer) {
         radv_optimize_nir_algebraic_early(producer);
         NIR_PASS(_, producer, nir_opt_undef);

         highest_changed_producer = i;
      }
      if (p & nir_progress_consumer) {
         radv_optimize_nir_algebraic_early(consumer);
         NIR_PASS(_, consumer, nir_opt_undef);
      }
   }

   /* Optimize varyings from last to first stage. */
   for (int i = highest_changed_producer; i >= 0; --i) {
      const mesa_shader_stage s = graphics_shader_order[i];
      const mesa_shader_stage next = stages[s].info.next_stage;
      if (!stages[s].nir || next == MESA_SHADER_NONE || !stages[next].nir)
         continue;

      if (stages[s].key.optimisations_disabled || stages[next].key.optimisations_disabled)
         continue;

      nir_shader *producer = stages[s].nir;
      nir_shader *consumer = stages[next].nir;

      if (s == MESA_SHADER_GEOMETRY && next == MESA_SHADER_FRAGMENT && gfx_state && gfx_state->rs.rasterized_stream != 0)
         continue;

      const nir_opt_varyings_progress p = ac_nir_opt_varyings_preserving_gs_raster_map(producer, consumer);

      /* Run algebraic optimizations on shaders that changed. */
      if (p & nir_progress_producer) {
         radv_optimize_nir_algebraic_early(producer);
         NIR_PASS(_, producer, nir_opt_undef);
      }
      if (p & nir_progress_consumer) {
         radv_optimize_nir_algebraic_early(consumer);
         NIR_PASS(_, consumer, nir_opt_undef);
      }
   }

   /* Run optimizations and fixups after linking. */
   for (int i = 0; i < ARRAY_SIZE(graphics_shader_order); ++i) {
      const mesa_shader_stage s = graphics_shader_order[i];
      if (!stages[s].nir)
         continue;

      nir_shader *shader = stages[s].nir;

      if (shader->info.stage == MESA_SHADER_FRAGMENT && fs_layer_lowered_to_input)
         NIR_PASS(_, shader, nir_lower_system_values);

      /* Re-vectorize I/O for stages that use memory for I/O (LDS or VRAM).
       * Don't vectorize FS I/O, doing so just regresses shader stats without any benefit.
       */
      if (s != MESA_SHADER_FRAGMENT && !stages[s].key.optimisations_disabled) {
         /* Delete dead instructions to prevent them from being vectorized. */
         NIR_PASS(_, shader, nir_opt_dce);

         /* Vectorize inputs. Non-FS inputs are always read from memory. */
         nir_variable_mode vec_mode = nir_var_shader_in;

         /* There is also no benefit from re-vectorizing the outputs of the last pre-rasterization
          * stage here, because ac_nir_lower_ngg/legacy already takes care of that.
          */
         if (!radv_is_last_vgt_stage(&stages[s]))
            vec_mode |= nir_var_shader_out;

         /* Scalarize and revectorize VS inputs to make sure every VS input is loaded by a
          * single *_load_format_* instruction. Those instructions can't skip loading unused
          * components before the last used component, so loading X, Y, Z, W separately
          * actually loads X, XY, XYZ, XYZW, which unnecessarily increases VMEM return data
          * transfers between the VMEM cache and the SIMDs, which wastes SIMD<->VMEM cache bandwidth.
          * By allowing holes during VS input vectorization, VS input loads loading different
          * components are always merged, so that no used or unused component is ever loaded twice.
          */
         if (s == MESA_SHADER_VERTEX) {
            NIR_PASS(_, shader, nir_opt_vectorize_io, nir_var_shader_in, true);
            vec_mode &= ~nir_var_shader_in;
         }

         if (vec_mode)
            NIR_PASS(_, shader, nir_opt_vectorize_io, vec_mode, false);
      }

      /* Gather shader info; at least the I/O info likely changed
       * and changes to only the I/O info are not reflected in nir_opt_varyings_progress.
       */
      nir_shader_gather_info(shader, nir_shader_get_entrypoint(shader));

      /* Recreate XFB info from intrinsics (nir_opt_varyings may have changed it). */
      if (shader->xfb_info) {
         nir_gather_xfb_info_from_intrinsics(shader);
      }
   }

   /* Fill linked I/O info.
    * This needs to be done after all optimizations are done and shader info gathered.
    */
   for (int i = 0; i < ARRAY_SIZE(graphics_shader_order); ++i) {
      const mesa_shader_stage s = graphics_shader_order[i];
      const mesa_shader_stage next = stages[s].info.next_stage;
      if (!stages[s].nir || next == MESA_SHADER_NONE || !stages[next].nir)
         continue;

      radv_graphics_shaders_fill_linked_io_info(&stages[s], &stages[next]);
   }
}

void
radv_init_ps_epilog_format_infos(struct radv_compiler_info *compiler_info)
{
   const enum amd_gfx_level gfx_level = compiler_info->ac->gfx_level;

   for (unsigned i = 0; i < PIPE_FORMAT_COUNT; i++) {
      const enum pipe_format format = i;
      const struct util_format_description *desc = util_format_description(format);
      struct radv_ps_epilog_format_info *info = &compiler_info->ps_epilog_formats[format];

      if (!ac_is_colorbuffer_format_supported(gfx_level, format))
         continue;

      ac_choose_spi_color_formats(ac_get_cb_format(gfx_level, format), ac_translate_colorswap(gfx_level, format, false),
                                  ac_get_cb_number_type(format), false, compiler_info->hw.rbplus_allowed,
                                  &info->spi_color_formats);

      info->colormask = util_format_colormask(desc);
      info->ignores_signed_zero = format_ignores_signed_zero(desc);
      info->is_int8 = format_is_int8(desc);
      info->is_int10 = format_is_int10(desc);
      info->is_float32 = format_is_float32(desc);
      info->unorm_round_bits = format_unorm_round_bits(desc);
   }
}

struct radv_ps_epilog_key
radv_generate_ps_epilog_key(const struct radv_compiler_info *compiler_info, const struct radv_ps_epilog_state *state)
{
   unsigned col_format = 0, is_int8 = 0, is_int10 = 0, is_float32 = 0, z_format = 0, no_signed_zero = 0;
   struct radv_ps_epilog_key key;

   memset(&key, 0, sizeof(key));
   memset(key.color_map, MESA_VK_ATTACHMENT_UNUSED, sizeof(key.color_map));

   for (unsigned i = 0; i < state->color_attachment_count; ++i) {
      unsigned cf;
      unsigned cb_idx = state->color_attachment_mappings[i];
      VkFormat fmt = state->color_attachment_formats[i];

      if (fmt == VK_FORMAT_UNDEFINED || !(state->color_write_mask & (0xfu << (i * 4))) ||
          cb_idx == MESA_VK_ATTACHMENT_UNUSED) {
         cf = V_028714_SPI_SHADER_ZERO;
      } else {
         const struct radv_ps_epilog_format_info *fmt_info =
            &compiler_info->ps_epilog_formats[radv_format_to_pipe_format(fmt)];
         const bool blend_enable = (state->color_blend_enable >> i) & 0x1u;
         const bool need_src_alpha = (state->need_src_alpha >> i) & 0x1u;

         if (blend_enable && need_src_alpha)
            cf = fmt_info->spi_color_formats.blend_alpha;
         else if (need_src_alpha)
            cf = fmt_info->spi_color_formats.alpha;
         else if (blend_enable)
            cf = fmt_info->spi_color_formats.blend;
         else
            cf = fmt_info->spi_color_formats.normal;

         uint32_t comp_used = fmt_info->colormask;

         comp_used &= (state->color_write_mask >> (i * 4));
         comp_used |= need_src_alpha << 3;

         key.colors_needed |= comp_used << (4 * i);

         if (fmt_info->ignores_signed_zero || blend_enable)
            no_signed_zero |= 1 << i;
         if (fmt_info->is_int8)
            is_int8 |= 1 << i;
         if (fmt_info->is_int10)
            is_int10 |= 1 << i;
         if (fmt_info->is_float32)
            is_float32 |= 1 << i;
         /* The FP16 export's round-toward-zero pack can store a UNORM value one step low where one
          * fp16 ulp is a large part of a step (0.6 -> 613 of 1023, 218/255 -> 26 of 31); the export
          * rounds R, G and B to the target's grid first (ac_nir_lower_ps_late). Not with blending,
          * which needs the unrounded source, and not with RB+, where the SX converts the export and
          * this has not been measured. Alpha keeps the plain pack on every MRT: on MRT0 it can drive
          * alpha to coverage, and the alpha of these formats has 1, 2 or 4 bits, where 2^n - 1 divides
          * 255, so an alpha of c/255 is stored exactly.
          */
         if (fmt_info->unorm_round_bits && !blend_enable && cf == V_028714_SPI_SHADER_FP16_ABGR &&
             !compiler_info->hw.rbplus_allowed)
            key.color_round_unorm_bits[i] = fmt_info->unorm_round_bits;
      }

      col_format |= cf << (4 * i);

      key.color_map[i] = state->color_attachment_mappings[i];
   }

   if (!(col_format & 0xf) && state->need_src_alpha & (1 << 0)) {
      /* When a subpass doesn't have any color attachments, write the alpha channel of MRT0 when
       * alpha coverage is enabled because the depth attachment needs it.
       */
      col_format |= V_028714_SPI_SHADER_32_AR;
      key.color_map[0] = 0;
      key.colors_needed |= 0x8;
   }

   /* The output for dual source blending should have the same format as the first output. */
   if (state->mrt0_is_dual_src) {
      assert(!(col_format >> 4));
      col_format |= (col_format & 0xf) << 4;
      key.color_map[1] = 1;
      key.colors_needed |= (key.colors_needed & 0xf) << 4;
      no_signed_zero |= 0x2;
   }

   z_format = ac_get_spi_shader_z_format(state->has_depth_output && !state->ignore_depth_output,
                                         state->has_stencil_output && !state->ignore_stencil_output,
                                         state->has_sample_mask_output && !state->lower_1bit_sample_mask_to_discard,
                                         state->alpha_to_coverage_via_mrtz);

   key.spi_shader_col_format = col_format;
   key.color_is_int8 = compiler_info->ac->has_cb_lt16bit_int_clamp_bug ? is_int8 : 0;
   key.color_is_int10 = compiler_info->ac->has_cb_lt16bit_int_clamp_bug ? is_int10 : 0;
   key.enable_mrt_output_nan_fixup = compiler_info->key.enable_mrt_output_nan_fixup ? is_float32 : 0;
   key.no_signed_zero = no_signed_zero;
   key.colors_written = state->colors_written;
   key.mrt0_is_dual_src = state->mrt0_is_dual_src && key.colors_needed & 0xf;
   key.has_depth_output = state->has_depth_output;
   key.has_stencil_output = state->has_stencil_output;
   key.has_sample_mask_output = state->has_sample_mask_output;
   key.alpha_to_coverage_via_mrtz = state->alpha_to_coverage_via_mrtz;
   key.spi_shader_z_format = z_format;
   key.alpha_to_one = state->alpha_to_one;
   key.ignore_depth_output = state->ignore_depth_output;
   key.ignore_stencil_output = state->ignore_stencil_output;
   key.lower_1bit_sample_mask_to_discard = state->lower_1bit_sample_mask_to_discard;

   return key;
}

static void
radv_fill_shader_info_ngg(const struct radv_compiler_info *compiler_info, struct radv_shader_stage *stages,
                          VkShaderStageFlagBits active_nir_stages)
{
   /* Navi14's ordinary graphics stages keep their legacy path. */
   if (compiler_info->key.bc250_native_mesh && stages[MESA_SHADER_MESH].nir)
      stages[MESA_SHADER_MESH].info.is_ngg = true;

   if (!compiler_info->key.use_ngg)
      return;

   if (stages[MESA_SHADER_VERTEX].nir && stages[MESA_SHADER_VERTEX].info.next_stage != MESA_SHADER_TESS_CTRL) {
      stages[MESA_SHADER_VERTEX].info.is_ngg = true;
   } else if (stages[MESA_SHADER_TESS_EVAL].nir) {
      stages[MESA_SHADER_TESS_EVAL].info.is_ngg = true;
   } else if (stages[MESA_SHADER_MESH].nir) {
      stages[MESA_SHADER_MESH].info.is_ngg = true;
   }

   if (compiler_info->ac->gfx_level >= GFX11) {
      if (stages[MESA_SHADER_GEOMETRY].nir)
         stages[MESA_SHADER_GEOMETRY].info.is_ngg = true;
   } else {
      /* GFX10/GFX10.3 can't always enable NGG due to HW bugs/limitations. */
      if (stages[MESA_SHADER_TESS_EVAL].nir && stages[MESA_SHADER_GEOMETRY].nir &&
          stages[MESA_SHADER_GEOMETRY].nir->info.gs.invocations *
                stages[MESA_SHADER_GEOMETRY].nir->info.gs.vertices_out >
             256) {
         /* Fallback to the legacy path if tessellation is
          * enabled with extreme geometry because
          * EN_MAX_VERT_OUT_PER_GS_INSTANCE doesn't work and it
          * might hang.
          */
         stages[MESA_SHADER_TESS_EVAL].info.is_ngg = false;
      }

      struct radv_shader_stage *last_vgt_stage = NULL;
      radv_foreach_stage (i, active_nir_stages) {
         if (radv_is_last_vgt_stage(&stages[i])) {
            last_vgt_stage = &stages[i];
         }
      }

      if ((last_vgt_stage && (last_vgt_stage->nir->xfb_info || last_vgt_stage->nir->info.bc250_pgp_so_capture)) ||
          (compiler_info->key.no_ngg_gs && stages[MESA_SHADER_GEOMETRY].nir)) {
         /* NGG needs to be disabled on GFX10/GFX10.3 when:
          * - streamout is used because NGG streamout isn't supported
          * - NGG GS is explictly disabled to workaround performance issues
          */
         if (stages[MESA_SHADER_TESS_EVAL].nir)
            stages[MESA_SHADER_TESS_EVAL].info.is_ngg = false;
         else
            stages[MESA_SHADER_VERTEX].info.is_ngg = false;
      }

      if (stages[MESA_SHADER_GEOMETRY].nir) {
         if (stages[MESA_SHADER_TESS_EVAL].nir)
            stages[MESA_SHADER_GEOMETRY].info.is_ngg = stages[MESA_SHADER_TESS_EVAL].info.is_ngg;
         else
            stages[MESA_SHADER_GEOMETRY].info.is_ngg = stages[MESA_SHADER_VERTEX].info.is_ngg;
      }

      /* When pre-rasterization stages are compiled separately with shader objects, NGG GS needs to
       * be disabled because if the next stage of VS/TES is GS and GS is unknown, it might use
       * streamout but it's not possible to know that when compiling VS or TES only.
       */
      if (stages[MESA_SHADER_VERTEX].nir && stages[MESA_SHADER_VERTEX].info.next_stage == MESA_SHADER_GEOMETRY &&
          !stages[MESA_SHADER_GEOMETRY].nir) {
         stages[MESA_SHADER_VERTEX].info.is_ngg = false;
      } else if (stages[MESA_SHADER_TESS_EVAL].nir &&
                 stages[MESA_SHADER_TESS_EVAL].info.next_stage == MESA_SHADER_GEOMETRY &&
                 !stages[MESA_SHADER_GEOMETRY].nir) {
         stages[MESA_SHADER_TESS_EVAL].info.is_ngg = false;
      } else if (stages[MESA_SHADER_GEOMETRY].nir &&
                 (!stages[MESA_SHADER_VERTEX].nir && !stages[MESA_SHADER_TESS_EVAL].nir)) {
         stages[MESA_SHADER_GEOMETRY].info.is_ngg = false;
      }
   }

   /* Now that we know if ngg is used for geometry shaders, determine the subgroup size. */
   if (stages[MESA_SHADER_GEOMETRY].nir) {
      unsigned wave_size = stages[MESA_SHADER_GEOMETRY].info.is_ngg
                              ? stages[MESA_SHADER_GEOMETRY].nir->info.min_subgroup_size
                              : stages[MESA_SHADER_GEOMETRY].nir->info.max_subgroup_size;
      stages[MESA_SHADER_GEOMETRY].nir->info.max_subgroup_size = wave_size;
      stages[MESA_SHADER_GEOMETRY].nir->info.min_subgroup_size = wave_size;
   }
}

static bool
radv_consider_force_vrs(const struct radv_graphics_state_key *gfx_state, const struct radv_shader_stage *last_vgt_stage,
                        const struct radv_shader_stage *fs_stage)
{
   if (!gfx_state->ps.force_vrs_enabled)
      return false;

   /* Mesh shaders aren't considered. */
   if (last_vgt_stage->info.stage == MESA_SHADER_MESH)
      return false;

   if (last_vgt_stage->nir->info.outputs_written & VARYING_BIT_PRIMITIVE_SHADING_RATE)
      return false;

   /* VRS has no effect if there is no pixel shader. */
   if (last_vgt_stage->info.next_stage == MESA_SHADER_NONE)
      return false;

   return true;
}

static mesa_shader_stage
radv_get_next_stage(mesa_shader_stage stage, VkShaderStageFlagBits active_nir_stages)
{
   switch (stage) {
   case MESA_SHADER_VERTEX:
      if (active_nir_stages & VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT) {
         return MESA_SHADER_TESS_CTRL;
      } else if (active_nir_stages & VK_SHADER_STAGE_GEOMETRY_BIT) {
         return MESA_SHADER_GEOMETRY;
      } else if (active_nir_stages & VK_SHADER_STAGE_FRAGMENT_BIT) {
         return MESA_SHADER_FRAGMENT;
      } else {
         return MESA_SHADER_NONE;
      }
   case MESA_SHADER_TESS_CTRL:
      return MESA_SHADER_TESS_EVAL;
   case MESA_SHADER_TESS_EVAL:
      if (active_nir_stages & VK_SHADER_STAGE_GEOMETRY_BIT) {
         return MESA_SHADER_GEOMETRY;
      } else if (active_nir_stages & VK_SHADER_STAGE_FRAGMENT_BIT) {
         return MESA_SHADER_FRAGMENT;
      } else {
         return MESA_SHADER_NONE;
      }
   case MESA_SHADER_GEOMETRY:
   case MESA_SHADER_MESH:
      if (active_nir_stages & VK_SHADER_STAGE_FRAGMENT_BIT) {
         return MESA_SHADER_FRAGMENT;
      } else {
         return MESA_SHADER_NONE;
      }
   case MESA_SHADER_TASK:
      return MESA_SHADER_MESH;
   case MESA_SHADER_FRAGMENT:
      return MESA_SHADER_NONE;
   default:
      UNREACHABLE("invalid graphics shader stage");
   }
}

static void
radv_fill_shader_info(const struct radv_compiler_info *compiler_info, const struct radv_graphics_state_key *gfx_state,
                      struct radv_shader_stage *stages, VkShaderStageFlagBits active_nir_stages)
{
   radv_foreach_stage (i, active_nir_stages) {
      bool consider_force_vrs = false;

      if (radv_is_last_vgt_stage(&stages[i])) {
         consider_force_vrs = radv_consider_force_vrs(gfx_state, &stages[i], &stages[MESA_SHADER_FRAGMENT]);
      }

      if (i == MESA_SHADER_FRAGMENT)
         NIR_PASS(_, stages[i].nir, ac_nir_assign_fs_input_locations);

      radv_nir_shader_info_pass(compiler_info, stages[i].nir, &stages[i].layout, &stages[i].key, gfx_state,
                                consider_force_vrs, &stages[i].info);
      if (radv_is_last_vgt_stage(&stages[i]) && stages[i].bc250_psr_route != RADV_RATE_NONE) {
         stages[i].info.outinfo.bc250_psr_route = stages[i].bc250_psr_route;
         stages[i].info.outinfo.writes_primitive_shading_rate = true;
      }
      if (i == MESA_SHADER_FRAGMENT) {
         stages[i].info.ps.bc250_psr_route =
            stages[i].info.ps.uses_bc250_sw_vrs ? stages[i].bc250_psr_route : RADV_RATE_NONE;
      }
   }

   radv_nir_shader_info_link(compiler_info, gfx_state, stages);
}

static void
radv_declare_graphics_shaders_args(const struct radv_compiler_info *compiler_info, struct radv_shader_stage *stages,
                                   const struct radv_graphics_state_key *gfx_state,
                                   VkShaderStageFlagBits active_nir_stages, struct radv_shader_debug_info *debug)
{
   enum amd_gfx_level gfx_level = compiler_info->ac->gfx_level;

   if (gfx_level >= GFX9 && stages[MESA_SHADER_TESS_CTRL].nir) {
      radv_declare_shader_args(compiler_info, gfx_state, &stages[MESA_SHADER_TESS_CTRL], MESA_SHADER_VERTEX,
                               &debug[MESA_SHADER_TESS_CTRL]);
      stages[MESA_SHADER_TESS_CTRL].info.user_sgprs_locs = stages[MESA_SHADER_TESS_CTRL].args.user_sgprs_locs;
      stages[MESA_SHADER_TESS_CTRL].info.inline_push_constant_mask =
         stages[MESA_SHADER_TESS_CTRL].args.ac.inline_push_const_mask;

      stages[MESA_SHADER_VERTEX].info.user_sgprs_locs = stages[MESA_SHADER_TESS_CTRL].info.user_sgprs_locs;
      stages[MESA_SHADER_VERTEX].info.inline_push_constant_mask =
         stages[MESA_SHADER_TESS_CTRL].info.inline_push_constant_mask;
      stages[MESA_SHADER_VERTEX].args = stages[MESA_SHADER_TESS_CTRL].args;

      active_nir_stages &= ~(1 << MESA_SHADER_VERTEX);
      active_nir_stages &= ~(1 << MESA_SHADER_TESS_CTRL);
   }

   if (gfx_level >= GFX9 && stages[MESA_SHADER_GEOMETRY].nir) {
      mesa_shader_stage pre_stage = stages[MESA_SHADER_TESS_EVAL].nir ? MESA_SHADER_TESS_EVAL : MESA_SHADER_VERTEX;
      radv_declare_shader_args(compiler_info, gfx_state, &stages[MESA_SHADER_GEOMETRY], pre_stage,
                               &debug[MESA_SHADER_GEOMETRY]);
      stages[MESA_SHADER_GEOMETRY].info.user_sgprs_locs = stages[MESA_SHADER_GEOMETRY].args.user_sgprs_locs;
      stages[MESA_SHADER_GEOMETRY].info.inline_push_constant_mask =
         stages[MESA_SHADER_GEOMETRY].args.ac.inline_push_const_mask;

      stages[pre_stage].info.user_sgprs_locs = stages[MESA_SHADER_GEOMETRY].info.user_sgprs_locs;
      stages[pre_stage].info.inline_push_constant_mask = stages[MESA_SHADER_GEOMETRY].info.inline_push_constant_mask;
      stages[pre_stage].args = stages[MESA_SHADER_GEOMETRY].args;
      active_nir_stages &= ~(1 << pre_stage);
      active_nir_stages &= ~(1 << MESA_SHADER_GEOMETRY);
   }

   u_foreach_bit (i, active_nir_stages) {
      radv_declare_shader_args(compiler_info, gfx_state, &stages[i], MESA_SHADER_NONE, &debug[i]);
      stages[i].info.user_sgprs_locs = stages[i].args.user_sgprs_locs;
      stages[i].info.inline_push_constant_mask = stages[i].args.ac.inline_push_const_mask;
   }
}

static struct radv_shader_binary *
radv_create_gs_copy_shader(const struct radv_compiler_info *compiler_info, struct radv_shader_stage *gs_stage,
                           const struct radv_graphics_state_key *gfx_state,
                           struct radv_shader_debug_info *gs_copy_debug)
{

   const struct radv_shader_info *gs_info = &gs_stage->info;
   nir_shader *nir = gs_stage->gs_copy_shader;

   nir_validate_shader(nir, "after ac_nir_create_gs_copy_shader");
   nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));

   struct radv_shader_stage gs_copy_stage = {
      .stage = MESA_SHADER_VERTEX,
      .shader_blake3 = {0},
      .key =
         {
            .optimisations_disabled = gs_stage->key.optimisations_disabled,
            .keep_statistic_info = gs_stage->key.keep_statistic_info,
            .keep_executable_info = gs_stage->key.keep_executable_info,
         },
   };
   radv_nir_shader_info_init(gs_copy_stage.stage, MESA_SHADER_FRAGMENT, &gs_copy_stage.info);
   radv_nir_shader_info_pass(compiler_info, nir, &gs_stage->layout, &gs_stage->key, gfx_state, false,
                             &gs_copy_stage.info);
   gs_copy_stage.info.wave_size = 64;      /* Wave32 not supported. */
   gs_copy_stage.info.workgroup_size = 64; /* HW VS: separate waves, no workgroups */
   gs_copy_stage.info.so = gs_info->so;
   gs_copy_stage.info.outinfo = gs_info->outinfo;
   gs_copy_stage.info.force_vrs_per_vertex = gs_info->force_vrs_per_vertex;
   gs_copy_stage.info.type = RADV_SHADER_TYPE_GS_COPY;

   radv_declare_shader_args(compiler_info, gfx_state, &gs_copy_stage, MESA_SHADER_NONE, gs_copy_debug);
   gs_copy_stage.info.user_sgprs_locs = gs_copy_stage.args.user_sgprs_locs;
   gs_copy_stage.info.inline_push_constant_mask = gs_copy_stage.args.ac.inline_push_const_mask;

   NIR_PASS(_, nir, ac_nir_lower_intrinsics_to_args, &gs_copy_stage.args.ac,
            &(ac_nir_lower_intrinsics_to_args_options){.gfx_level = compiler_info->ac->gfx_level,
                                                       .has_ls_vgpr_init_bug = compiler_info->ac->has_ls_vgpr_init_bug,
                                                       .hw_stage = AC_HW_VERTEX_SHADER,
                                                       .wave_size = 64,
                                                       .workgroup_size = 64,
                                                       .use_llvm = compiler_info->key.use_llvm});
   NIR_PASS(_, nir, radv_nir_lower_abi, compiler_info->ac->gfx_level, &gs_copy_stage, gfx_state,
            compiler_info->hw.address32_hi, compiler_info->key.use_shader_query_buf);

   NIR_PASS(_, nir, ac_nir_lower_global_access, compiler_info->ac->gfx_level);
   NIR_PASS(_, nir, nir_lower_int64);

   struct radv_graphics_state_key empty_gfx_state = {0};
   gs_copy_debug->dump_shader = radv_can_dump_shader(compiler_info, nir);

   if (gs_copy_debug->dump_shader)
      simple_mtx_lock(compiler_info->debug.shader_dump_mtx);

   struct radv_shader_binary *gs_copy_binary =
      radv_shader_nir_to_asm(compiler_info, &gs_copy_stage, &nir, 1, &empty_gfx_state);

   char *nir_string = NULL;
   if (gs_copy_stage.key.keep_executable_info)
      nir_string = radv_dump_nir_shaders(compiler_info, &nir, 1);

   gs_copy_debug->nir_string = nir_string;
   gs_copy_debug->stages = 1 << MESA_SHADER_VERTEX;
   radv_shader_dump_asm(compiler_info, gs_copy_debug, gs_copy_binary, &gs_copy_stage.info);

   if (gs_copy_debug->dump_shader)
      simple_mtx_unlock(compiler_info->debug.shader_dump_mtx);

   return gs_copy_binary;
}

RADV_BC250_THREAD struct radv_bc250_async_job *bc250_async_capture;

static VkResult
radv_graphics_shaders_nir_to_asm(const struct radv_compiler_info *compiler_info, struct radv_shader_stage *stages,
                                 const struct radv_graphics_state_key *gfx_state,
                                 VkShaderStageFlagBits active_nir_stages, struct radv_shader_debug_info *debug,
                                 struct radv_shader_binary **binaries, struct radv_shader_debug_info *gs_copy_debug,
                                 struct radv_shader_binary **gs_copy_binary)
{
   for (int s = MESA_VULKAN_SHADER_STAGES - 1; s >= 0; s--) {
      if (!(active_nir_stages & (1 << s)))
         continue;

      nir_shader *nir_shaders[2] = {stages[s].nir, NULL};
      unsigned shader_count = 1;

      /* On GFX9+, TES is merged with GS and VS is merged with TCS or GS. */
      if (compiler_info->ac->gfx_level >= GFX9 &&
          ((s == MESA_SHADER_GEOMETRY &&
            (active_nir_stages & (VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT))) ||
           (s == MESA_SHADER_TESS_CTRL && (active_nir_stages & VK_SHADER_STAGE_VERTEX_BIT)))) {
         mesa_shader_stage pre_stage;

         if (s == MESA_SHADER_GEOMETRY && (active_nir_stages & VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT)) {
            pre_stage = MESA_SHADER_TESS_EVAL;
         } else {
            pre_stage = MESA_SHADER_VERTEX;
         }

         nir_shaders[0] = stages[pre_stage].nir;
         nir_shaders[1] = stages[s].nir;
         shader_count = 2;
      }

      int64_t stage_start = os_time_get_nano();

      for (unsigned i = 0; i < shader_count; ++i)
         debug[s].dump_shader |= radv_can_dump_shader(compiler_info, nir_shaders[i]);

      bool dump_nir = debug[s].dump_shader && compiler_info->debug.dump_nir;

      if (debug[s].dump_shader) {
         simple_mtx_lock(compiler_info->debug.shader_dump_mtx);

         if (dump_nir) {
            for (uint32_t i = 0; i < shader_count; i++)
               nir_print_shader(nir_shaders[i], stderr);
         }
      }

      if (bc250_async_capture && shader_count == 1 && (s == MESA_SHADER_MESH || s == MESA_SHADER_FRAGMENT)) {
         struct radv_bc250_async_job *job = bc250_async_capture;
         job->nir[s] = nir_shader_clone(NULL, stages[s].nir);
         job->stage[s] = stages[s];
         job->stage[s].nir = NULL;
         job->stage_mask |= 1u << s;
         struct radv_shader_stage quick = stages[s];
         quick.key.optimisations_disabled = 1;
         binaries[s] = radv_shader_nir_to_asm(compiler_info, &quick, nir_shaders, shader_count, gfx_state);
      } else {
         binaries[s] = radv_shader_nir_to_asm(compiler_info, &stages[s], nir_shaders, shader_count, gfx_state);
      }

      if (!binaries[s]) {
         /* The compiler could not produce the binary of this stage, which leaves the pipeline
          * without a shader for it. Report it to the caller; the pipeline state setup reads the
          * shaders without a null check (session 486). */
         if (debug[s].dump_shader)
            simple_mtx_unlock(compiler_info->debug.shader_dump_mtx);
         return VK_ERROR_OUT_OF_HOST_MEMORY;
      }

      /* Dump NIR after nir_to_asm, because ACO modifies it. */
      char *nir_string = NULL;
      if (stages[s].key.keep_executable_info)
         nir_string = radv_dump_nir_shaders(compiler_info, nir_shaders, shader_count);

      debug[s].nir_string = nir_string;
      for (uint32_t i = 0; i < shader_count; i++)
         debug[s].stages |= 1 << nir_shaders[i]->info.stage;

      radv_shader_dump_asm(compiler_info, &debug[s], binaries[s], &stages[s].info);

      if (debug[s].dump_shader)
         simple_mtx_unlock(compiler_info->debug.shader_dump_mtx);

      if (stages[s].key.keep_executable_info && stages[s].spirv.size) {
         debug[s].spirv = malloc(stages[s].spirv.size);
         memcpy(debug[s].spirv, stages[s].spirv.data, stages[s].spirv.size);
         debug[s].spirv_size = stages[s].spirv.size;
      }

      if (s == MESA_SHADER_GEOMETRY && !stages[s].info.is_ngg) {
         *gs_copy_binary =
            radv_create_gs_copy_shader(compiler_info, &stages[MESA_SHADER_GEOMETRY], gfx_state, gs_copy_debug);
         if (!*gs_copy_binary) {
            /* A legacy geometry shader cannot run without its copy shader (session 486). */
            stages[s].feedback.duration += os_time_get_nano() - stage_start;
            return VK_ERROR_OUT_OF_HOST_MEMORY;
         }
      }

      stages[s].feedback.duration += os_time_get_nano() - stage_start;

      active_nir_stages &= ~(1 << nir_shaders[0]->info.stage);
      if (nir_shaders[1])
         active_nir_stages &= ~(1 << nir_shaders[1]->info.stage);
   }

   return VK_SUCCESS;
}

/* The vertices per primitive that the last pre-rasterization stage emits, before the polygon mode: 1, 2 or 3,
 * 0 when unknown.
 */
static unsigned
radv_get_num_pre_raster_vertices_per_prim(enum amd_gfx_level gfx_level, const struct radv_shader_stage *stages,
                                          const struct radv_graphics_state_key *gfx_state)
{
   unsigned vgt_outprim_type;

   /* If VS or MS is present, it means we have all pre-rasterization shaders. We can't determine
    * the raster primitive type without them.
    */
   if (!stages[MESA_SHADER_VERTEX].nir && !stages[MESA_SHADER_MESH].nir)
      return 0; /* unknown */

   /* The pre-raster primitive type is determined from enabled shaders and the input topology. */
   if (stages[MESA_SHADER_GEOMETRY].nir) {
      vgt_outprim_type = radv_conv_gl_prim_to_gs_out(stages[MESA_SHADER_GEOMETRY].nir->info.gs.output_primitive);
   } else if (stages[MESA_SHADER_TESS_EVAL].nir) {
      if (stages[MESA_SHADER_TESS_EVAL].nir->info.tess.point_mode) {
         vgt_outprim_type = V_028A6C_POINTLIST;
      } else {
         vgt_outprim_type = radv_conv_tess_prim_to_gs_out(stages[MESA_SHADER_TESS_EVAL].nir->info.tess._primitive_mode);
      }
   } else if (stages[MESA_SHADER_MESH].nir) {
      vgt_outprim_type = radv_conv_gl_prim_to_gs_out(stages[MESA_SHADER_MESH].nir->info.mesh.primitive_type);
   } else {
      if (gfx_state->ia.topology == V_008958_DI_PT_NONE)
         return 0; /* unknown */

      vgt_outprim_type = radv_conv_prim_to_gs_out(gfx_level, gfx_state->ia.topology, false);
   }

   switch (vgt_outprim_type) {
   case V_028A6C_POINTLIST:
      return 1;
   case V_028A6C_LINESTRIP:
      return 2;
   case V_028A6C_TRISTRIP:
      return 3;
   default:
      UNREACHABLE("invalid vgt_outprim_type");
   }
}

static unsigned
radv_get_num_raster_vertices_per_prim(enum amd_gfx_level gfx_level, const struct radv_shader_stage *stages,
                                      const struct radv_graphics_state_key *gfx_state)
{
   const unsigned num_pre_raster_vertices_per_prim =
      radv_get_num_pre_raster_vertices_per_prim(gfx_level, stages, gfx_state);

   /* The rasterized primitive type is determined from the pre-raster primitive type and the polygon mode. */
   if (num_pre_raster_vertices_per_prim != 3)
      return num_pre_raster_vertices_per_prim;

   if (gfx_state->rs.polygon_mode_unknown)
      return 0;

   switch (gfx_state->rs.polygon_mode) {
   case VK_POLYGON_MODE_POINT:
      return 1;
   case VK_POLYGON_MODE_LINE:
      return 2;
   default:
      return 3;
   }
}

void
radv_graphics_state_key_init(const struct radv_compiler_info *compiler_info, struct radv_graphics_state_key *key)
{
   memset(key, 0, sizeof(*key));

   key->vrs_may_be_enabled = compiler_info->ac->gfx_level >= GFX10_3 || compiler_info->hw.bc250_sw_vrs;
   key->adjust_frag_coord_z = compiler_info->ac->has_vrs_frag_pos_z_bug;
   key->has_vrs_ds_export_bug = compiler_info->ac->has_vrs_ds_export_bug;

   /* Assume everything is unknown or dynammic by default. */
   key->vs.has_prolog = true;
   key->ps.color_outputs_need_epilog = true;
   key->ps.depth_output_needs_epilog = true;
   key->ps.stencil_output_needs_epilog = true;
   key->ps.sample_mask_output_needs_epilog = true;
   key->dynamic_rasterization_samples = true;
   key->dynamic_provoking_vtx_mode = true;
   key->smooth_lines_may_be_enabled = true;
   key->custom_sample_locs_may_be_enabled = true;
   key->rs.polygon_mode_unknown = true;
   key->ms.alpha_to_coverage_unknown = true;
}

void
radv_bc250_sw_vrs_configure_key(const struct radv_compiler_info *compiler_info, bool vrs_is_possible,
                                bool static_vrs, bool dynamic_fsr, struct radv_graphics_state_key *key)
{
   key->bc250_sw_vrs_lazy = false;

   /* RADV_BC250_VRS_NOOP: the rate is always 1x1, whatever the pipeline or dynamic state says. */
   if (compiler_info->hw.bc250_vrs_noop || !vrs_is_possible ||
       (!static_vrs && !dynamic_fsr && !key->ps.force_vrs_enabled)) {
      key->vrs_may_be_enabled = false;
      key->adjust_frag_coord_z = false;
      return;
   }

   /* BC-250 SW-VRS Tier 1: only lower immediately when a static non-1x1 rate (or force_vrs) is
    * configured. For dynamic FSR, compile a clean 1x1 PS with zero SW-VRS overhead and retain the
    * post-link FS NIR to lazily compile the SW-VRS variant on the first non-1x1 draw. */
   if (compiler_info->hw.bc250_sw_vrs && !static_vrs && !key->ps.force_vrs_enabled && dynamic_fsr) {
      key->vrs_may_be_enabled = false;
      key->adjust_frag_coord_z = false;
      key->bc250_sw_vrs_lazy = true;
      return;
   }

   key->vrs_may_be_enabled = compiler_info->ac->gfx_level >= GFX10_3 || compiler_info->hw.bc250_sw_vrs;
}

VkResult
radv_graphics_shaders_spirv_to_nir(const struct radv_compiler_info *compiler_info, struct radv_shader_stage *stages,
                                   bool is_internal)
{
   for (unsigned s = 0; s < MESA_VULKAN_SHADER_STAGES; s++) {
      /* NIR might already have been imported from a library or found in the cache. */
      if (stages[s].stage == MESA_SHADER_NONE || stages[s].nir)
         continue;

      int64_t stage_start = os_time_get_nano();

      const struct radv_spirv_to_nir_options options = radv_get_graphics_spirv_to_nir_options(&stages[s]);
      stages[s].nir = radv_shader_spirv_to_nir(compiler_info, &stages[s], &options, is_internal);

      stages[s].feedback.duration += os_time_get_nano() - stage_start;

      if (!stages[s].nir) {
         /* The shader has no NIR: the translation refused the shader, or an allocation failed. Report it instead
          * of building a pipeline without this stage (session 486). */
         return radv_shader_stage_failure(&stages[s], VK_ERROR_OUT_OF_HOST_MEMORY);
      }
   }

   return VK_SUCCESS;
}

/* BC250 (GFX1013) barycentrics: export the vertex-order reference from the last
 * pre-rasterization stage and resolve the fragment shader's rotation
 * (radv_nir_bc250_lower_bary_rotation). Only fragment shaders that read
 * barycentric coordinates or strict per-vertex inputs are affected; every other
 * pipeline compiles exactly as before. Runs on linked, lowered I/O, after
 * nir_opt_varyings, so that no varying optimization merges or drops the two
 * reference slots, and before the FS input locations are assigned.
 */
static VkResult
radv_bc250_link_bary_rotation(const struct radv_compiler_info *compiler_info, struct radv_shader_stage *stages,
                              const struct radv_graphics_state_key *gfx_state)
{
   nir_shader *fs = stages[MESA_SHADER_FRAGMENT].nir;

   if (!fs || !compiler_info->hw.bc250_barycentrics || compiler_info->ac->gfx_level >= GFX10_3 ||
       !radv_nir_bc250_fs_needs_bary_rotation(fs))
      return VK_SUCCESS;

   struct radv_shader_stage *producer = NULL;
   for (unsigned s = 0; s < MESA_VULKAN_SHADER_STAGES; s++) {
      if (s != MESA_SHADER_FRAGMENT && stages[s].nir && stages[s].info.next_stage == MESA_SHADER_FRAGMENT)
         producer = &stages[s];
   }

   const unsigned num_raster_vertices_per_prim = radv_get_num_raster_vertices_per_prim(compiler_info->ac->gfx_level, stages, gfx_state);
   const char *fallback = NULL;
   int raw_slot = -1, flat_slot = -1;

   if (!producer) {
      /* Fragment shader library or unlinked shader object. */
      fallback = "no producer";
   } else if (compiler_info->hw.bc250_bary_no_ref) {
      /* Diagnostic only: wrong for the triangles the hardware rotates. */
      fallback = "RADV_BC250_DIAG_BARY_NO_REF";
   } else if (num_raster_vertices_per_prim && num_raster_vertices_per_prim != 3) {
      /* Points and lines are not rotated. */
      fallback = "points or lines";
   } else if (producer->stage == MESA_SHADER_MESH && producer->bc250_safe_owned && compiler_info->key.bc250_mesh_safe_corners &&
              BC250_ENV_BOOL(RADV_BC250_BARY_PRIVATE_ROT0, false)) {
      /* Hardware experiment: private corners export every triangle as three fresh ascending
       * vertices (3p, 3p+1, 3p+2); if the parameter cache then never rotates, no reference
       * parameters are needed (also when all 32 PARAMs are used). Proven only by the GPU CTS. */
      fallback = "private corners (RADV_BC250_BARY_PRIVATE_ROT0)";
   } else {
      nir_shader *nir = producer->nir;
      /* Admission and linking use the same conservative PARAM-capacity proof. */
      int cid_slot = -1;
      /* RADV_BC250_BARY_CORNER_ID_FORCE=1 (validation only): use the corner id even when two
       * reference slots are free, so the barycentric CTS exercises it on hardware. */
      const bool cid_force = BC250_ENV_BOOL(RADV_BC250_BARY_CORNER_ID_FORCE, false);
      if ((cid_force || !radv_bc250_bary_ref_slots(nir, fs, &raw_slot, &flat_slot)) &&
          producer->stage == MESA_SHADER_MESH && producer->bc250_safe_owned &&
          compiler_info->key.bc250_mesh_safe_corners && BC250_ENV_BOOL_P(RADV_BC250_BARY_CORNER_ID, false) &&
          radv_bc250_bary_cid_slot(nir, fs, &cid_slot)) {
         /* RADV_BC250_BARY_CORNER_ID: one slot carries each private corner's number (0, 1, 2);
          * the fragment shader finds the raw slot holding corner 0. */
         raw_slot = cid_slot;
         flat_slot = -1;
         NIR_PASS(_, nir, radv_nir_bc250_export_bary_ref, cid_slot, cid_slot, false);
         nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));
         producer->bc250_bary_ref_mask = BITFIELD64_BIT(cid_slot);
      } else if (raw_slot < 0) {
         if (compiler_info->key.bc250_mesh_safe_bary_last && producer->stage == MESA_SHADER_MESH) {
            /* Split uses the same FS ABI and cannot repair missing rotation
             * information. Fail closed in the opt-in conformance mode rather
             * than silently executing the old, incorrect rotation-zero path. */
            fprintf(stderr, "BC250 Mesh pipeline refused: bary_reference_capacity_unresolved; "
                            "SAFE_BARY_LAST requires a proven rotation reference\n");
            return VK_ERROR_FEATURE_NOT_PRESENT;
         }
         fallback = "no two free parameters";
      } else {
         NIR_PASS(_, nir, radv_nir_bc250_export_bary_ref, raw_slot, flat_slot, compiler_info->bc250x.sw_vrs_tier2);
         nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));
         producer->bc250_bary_ref_mask = BITFIELD64_BIT(raw_slot) | BITFIELD64_BIT(flat_slot);
      }
   }

   if (BC250_GETENV(BC250_TRACE_COMPILE))
      fprintf(stderr, "BC250 BARYCENTRICS: %s producer=%s raw=%d flat=%d raster_vertices=%u provoking=%s%s%s\n",
              fallback ? "rotation 0" : flat_slot < 0 ? "rotation from corner id" : "rotation from reference", producer ? mesa_shader_stage_name(producer->stage) : "none",
              raw_slot >= 0 ? raw_slot - VARYING_SLOT_VAR0 : -1, flat_slot >= 0 ? flat_slot - VARYING_SLOT_VAR0 : -1,
              num_raster_vertices_per_prim,
              gfx_state->bc250_ps_dynamic_provoking ? "dynamic" : gfx_state->rs.provoking_vtx_last ? "last" : "first",
              fallback ? " reason=" : "", fallback ? fallback : "");

   NIR_PASS(_, fs, radv_nir_bc250_lower_bary_rotation, raw_slot, flat_slot, num_raster_vertices_per_prim,
            gfx_state->bc250_ps_dynamic_provoking, gfx_state->rs.provoking_vtx_last);
   if (producer) {
      producer->bc250_bary_raw_slot = raw_slot;
      producer->bc250_bary_flat_slot = flat_slot;
   }
   nir_shader_gather_info(fs, nir_shader_get_entrypoint(fs));
   return VK_SUCCESS;
}

/* Multiview Mesh pipelines normally keep to the routes proven for them. One that every such route refused is
 * compiled once more (the refused-pipeline retry, radv_bc250_split_refused_retry) with this flag set, which lets the
 * owned and AMD routes take it: their view-index SGPR and per-vertex layer export are the ones the multiview draw
 * loop already provides. */
RADV_BC250_THREAD bool radv_bc250_multiview_fast_retry;

static enum radv_bc250_mesh_route_reason
radv_bc250_mesh_no_split_reason(const struct radv_compiler_info *compiler_info,
                                 struct radv_shader_stage *stages,
                                 const struct radv_graphics_state_key *gfx_state)
{
   struct radv_shader_stage *ms = &stages[MESA_SHADER_MESH];
   nir_shader *mesh = ms->nir;
   nir_shader *fs = stages[MESA_SHADER_FRAGMENT].nir;
   struct radv_bc250_mesh_contract contract = {0};
   if (mesh)
      radv_bc250_mesh_contract_init(mesh, &contract);
   if (ms->bc250_safe_direct)
      return RADV_BC250_ROUTE_REASON_UNKNOWN;
   if (!compiler_info->key.bc250_mesh_safe_fast && !compiler_info->key.bc250_mesh_safe_pieces &&
       !compiler_info->key.bc250_mesh_safe_owned && !compiler_info->key.bc250_mesh_safe_direct)
      return RADV_BC250_ROUTE_REASON_SWITCHES_OFF;
   if (stages[MESA_SHADER_TASK].stage != MESA_SHADER_NONE || ms->key.has_task_shader || ms->bc250_task_replay)
      return RADV_BC250_ROUTE_REASON_TASK_STAGE;
   if (ms->key.multiview)
      return RADV_BC250_ROUTE_REASON_MULTIVIEW;
   if (gfx_state->vrs_may_be_enabled && !compiler_info->hw.bc250_sw_vrs)
      return RADV_BC250_ROUTE_REASON_VRS;
   if (!fs)
      return RADV_BC250_ROUTE_REASON_NO_FRAGMENT;
   if (compiler_info->key.bc250_mesh_safe_bary && radv_bc250_mesh_fs_refused(compiler_info, fs)) {
      int raw_slot, flat_slot;
      if (compiler_info->hw.bc250_bary_no_ref || !mesh ||
          !radv_bc250_bary_ref_slots(mesh, fs, &raw_slot, &flat_slot))
         return RADV_BC250_ROUTE_REASON_BARY_REFERENCE;
      if (contract.primitive_type == MESA_PRIM_TRIANGLES && contract.max_primitives < 24)
         return RADV_BC250_ROUTE_REASON_BARY_COST;
      return RADV_BC250_ROUTE_REASON_BARY_PRIVATE;
   }
   if (radv_bc250_merge_fs_refusal(fs))
      return RADV_BC250_ROUTE_REASON_FRAGMENT_ABI;
   if (mesh && contract.shared_size > 16 * 1024)
      return RADV_BC250_ROUTE_REASON_SHARED_MEMORY;
   if (ms->bc250_pp_locations || (mesh && radv_bc250_mesh_needs_expansion(mesh)))
      return RADV_BC250_ROUTE_REASON_PER_PRIMITIVE_OUTPUT;
   if (mesh && (contract.outputs_written & RADV_BC250_CLIPCULL_OUTPUTS))
      return RADV_BC250_ROUTE_REASON_CLIPCULL_EXPORT;
   if (!mesh || contract.primitive_type != MESA_PRIM_TRIANGLES)
      return RADV_BC250_ROUTE_REASON_TOPOLOGY;
   if (!contract.max_vertices || contract.max_vertices > 256 ||
       !contract.max_primitives || contract.max_primitives > 256)
      return RADV_BC250_ROUTE_REASON_API_BOUND;
   if (contract.workgroup_size_variable ||
       contract.workgroup_invocations > 256)
      return RADV_BC250_ROUTE_REASON_WORKGROUP_BOUND;
   const unsigned v = contract.max_vertices;
   const unsigned p = contract.max_primitives;
   const unsigned bound = v <= 32 ? MIN2(v, 3 * p) : 3 * p;
   if (bound > 256)
      return RADV_BC250_ROUTE_REASON_LAUNCH_BOUND;
   if (contract.outputs_read || contract.outputs_written_16bit)
      return RADV_BC250_ROUTE_REASON_MESH_IO;
   if (contract.shared_size > 16 * 1024)
      return RADV_BC250_ROUTE_REASON_SHARED_MEMORY;
   const uint64_t special = VARYING_BIT_PRIMITIVE_INDICES | VARYING_BIT_PRIMITIVE_COUNT;
   const uint64_t primitive_id_vertex =
      (contract.outputs_written & VARYING_BIT_PRIMITIVE_ID) &&
      !(contract.per_primitive_outputs & VARYING_BIT_PRIMITIVE_ID) ? VARYING_BIT_PRIMITIVE_ID : 0;
   const uint64_t vertex = contract.outputs_written & ~(special | primitive_id_vertex);
   const uint64_t allowed = VARYING_BIT_POS | primitive_id_vertex | (UINT64_C(0xffffffff) << VARYING_SLOT_VAR0);
   if (!(vertex & VARYING_BIT_POS) || (vertex & ~allowed))
      return RADV_BC250_ROUTE_REASON_MESH_IO;
   const unsigned max_slots = compiler_info->key.bc250_mesh_safe_fast ||
                              compiler_info->key.bc250_mesh_safe_pieces ? 16 : 8;
   if (util_bitcount64(vertex) > max_slots)
      return RADV_BC250_ROUTE_REASON_VARYING_LAYOUT;
   if (contract.non_32bit_generic_output)
      return RADV_BC250_ROUTE_REASON_VARYING_LAYOUT;
   const bool parallel = p <= 85;
   const unsigned lds_bound = align(contract.shared_size, 16) + 128 +
      16 * util_bitcount64(vertex) * v + 6 * p +
      (parallel ? MAX2(4 * v, align(3 * p, 4) + 32) : 4 * v) + bound;
   if (lds_bound >= 30 * 1024)
      return RADV_BC250_ROUTE_REASON_SHARED_MEMORY;
   if (!radv_bc250_mesh_safe_direct_contract_slots(mesh, &contract, true, max_slots))
      return RADV_BC250_ROUTE_REASON_VARYING_LAYOUT;
   return RADV_BC250_ROUTE_REASON_CANDIDATE_UNPROVEN;
}

/* The D3D output mask is not the rasterizer input mask. Leave SC coverage
 * intact for SV_Coverage and centroid, and apply the mask to the PS export. */
static bool
radv_tir_mask_intrinsic(nir_builder *b, nir_intrinsic_instr *in, void *data)
{
   const struct radv_graphics_state_key *key = data;
   if (in->intrinsic == nir_intrinsic_store_output &&
       nir_intrinsic_io_semantics(in).location == FRAG_RESULT_SAMPLE_MASK) {
      b->cursor = nir_before_instr(&in->instr);
      nir_def *mask = nir_iand_imm(b, in->src[0].ssa, key->tir_output_mask);
      if (key->tir_forced_samples > 1) {
         /* A single output sample controls the whole input-coverage cluster. */
         mask = nir_bcsel(b, nir_ine_imm(b, mask, 0),
                         nir_imm_int(b, (1u << key->tir_forced_samples) - 1), nir_imm_int(b, 0));
      }
      nir_src_rewrite(&in->src[0], mask);
      return true;
   }
   if (in->intrinsic == nir_intrinsic_load_sample_mask_in && key->tir_forced_samples == 1) {
      b->cursor = nir_after_instr(&in->instr);
      nir_def *coverage = key->tir_dynamic_output ?
         nir_b2i32(b, nir_ine_imm(b, &in->def, 0)) : nir_iand_imm(b, &in->def, 1);
      nir_def_rewrite_uses_after(&in->def, coverage);
      return true;
   }
   return false;
}

static void
radv_tir_lower_fs(nir_shader *fs, const struct radv_graphics_state_key *key)
{
   const bool had_mask = fs->info.outputs_written & BITFIELD64_BIT(FRAG_RESULT_SAMPLE_MASK);
   nir_shader_intrinsics_pass(fs, radv_tir_mask_intrinsic, nir_metadata_control_flow, (void *)key);
   nir_function_impl *impl = nir_shader_get_entrypoint(fs);
   nir_builder b = nir_builder_create(impl);
   if (!had_mask) {
      nir_lower_returns(fs);
      b.cursor = nir_after_impl(impl);
      unsigned export_mask = key->tir_forced_samples > 1 && key->tir_output_mask
                                ? (1u << key->tir_forced_samples) - 1 : key->tir_output_mask;
      nir_store_output(&b, nir_imm_int(&b, export_mask), nir_imm_int(&b, 0),
                       .base = fs->num_outputs++, .write_mask = 1,
                       .src_type = nir_type_uint32,
                       .io_semantics = {.location = FRAG_RESULT_SAMPLE_MASK, .num_slots = 1});
      fs->info.outputs_written |= BITFIELD64_BIT(FRAG_RESULT_SAMPLE_MASK);
   }
   fs->info.fs.sample_mask_out_declared = true;
   nir_metadata_invalidate(fs);
}

/* radv_no16.h. Runs after radv_nir_lower_io of the fragment shader of a
 * pipeline that radv_no16_pipeline_candidate admitted (gfx_state->no16_logical16).
 * Selects NATIVE16 or SPLIT16 for the shader, or fails pipeline creation: a
 * 16-sample shader never runs on a route that this file does not admit.
 */
static enum radv_no16_draw
radv_no16_lower_fs(struct radv_shader_stage *stages, const struct radv_graphics_state_key *gfx_state,
                   VkShaderStageFlagBits active_nir_stages, bool *vs_guard)
{
   nir_shader *fs = stages[MESA_SHADER_FRAGMENT].nir;
   const unsigned pre_raster = BITFIELD_BIT(MESA_SHADER_VERTEX) | BITFIELD_BIT(MESA_SHADER_TESS_CTRL) |
                               BITFIELD_BIT(MESA_SHADER_TESS_EVAL) | BITFIELD_BIT(MESA_SHADER_GEOMETRY);
   bool pre_raster_memory = false, xfb = false, vs_memory = false, vs_memory_result = false;
   const bool library = !(active_nir_stages & pre_raster);
   const bool task_mesh = active_nir_stages & (BITFIELD_BIT(MESA_SHADER_TASK) | BITFIELD_BIT(MESA_SHADER_MESH));
   radv_foreach_stage (i, active_nir_stages & pre_raster) {
      if (i == MESA_SHADER_VERTEX) {
         vs_memory = stages[i].nir->info.writes_memory;
         vs_memory_result = vs_memory && radv_nir_no16_memory_result_used(stages[i].nir);
      } else {
         pre_raster_memory |= stages[i].nir->info.writes_memory;
      }
      xfb |= stages[i].nir->xfb_info != NULL;
   }
   /* The pass guard is in the NGG vertex shader only: with tessellation or a
    * geometry shader the vertex shader is not the last pre-raster stage. */
   if (vs_memory && (active_nir_stages & pre_raster) != BITFIELD_BIT(MESA_SHADER_VERTEX))
      pre_raster_memory = true;
   const struct radv_no16_shader_inputs in = {
      .per_sample = fs->info.fs.uses_sample_shading || gfx_state->ms.max_sample_shading_enable ||
                    (gfx_state->ms.sample_shading_enable && gfx_state->ms.ps_iter_samples > 8),
      .ps_iter_samples = gfx_state->ms.sample_shading_enable ? MAX2(gfx_state->ms.ps_iter_samples, 1) : 1,
      /* A fragment shader library cannot see its pre-raster stages, which SPLIT16 runs two times. */
      .pre_raster_memory = pre_raster_memory || (library && !task_mesh),
      .vs_memory_result = vs_memory_result,
      .xfb = xfb,
      .task_mesh = task_mesh,
      .interlock = fs->info.fs.sample_interlock_ordered || fs->info.fs.sample_interlock_unordered ||
                   fs->info.fs.pixel_interlock_ordered || fs->info.fs.pixel_interlock_unordered,
   };
   const char *reason;
   const enum radv_no16_draw decision = radv_no16_shader_decide(&in, &reason);
   if (decision == RADV_NO16_DRAW_SPLIT16)
      NIR_PASS(_, fs, radv_nir_no16_lower_split_early);
   *vs_guard = decision == RADV_NO16_DRAW_SPLIT16 && vs_memory;

#if defined(RADV_S16F8_PROBE) && RADV_S16F8_PROBE
   fprintf(stderr, "RADV_NO16_AUTO compile mode=%s decision=%s reason=%s per_sample=%u ps_iter=%u vs_guard=%u\n",
           radv_no16_auto_mode_name(radv_no16_auto_mode()), radv_no16_draw_name(decision), reason, in.per_sample,
           in.ps_iter_samples, *vs_guard);
#else
   (void)reason;
#endif
   return decision;
}

struct bc250_sw_vrs_deferred {
   bool has_sample_mask_in;
   bool has_sample_mask_out;
   bool has_centroid;
   bool has_at_offset_or_sample;
};

static bool
bc250_fs_has_at_offset_or_sample(const nir_shader *nir)
{
   nir_foreach_function_impl (impl, nir) {
      nir_foreach_block (block, impl) {
         nir_foreach_instr (instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            switch (nir_instr_as_intrinsic(instr)->intrinsic) {
            case nir_intrinsic_load_barycentric_at_offset:
            case nir_intrinsic_load_barycentric_at_sample:
            case nir_intrinsic_load_barycentric_coord_at_offset:
            case nir_intrinsic_load_barycentric_coord_at_sample:
            case nir_intrinsic_interp_deref_at_offset:
            case nir_intrinsic_interp_deref_at_sample:
               return true;
            default:
               break;
            }
         }
      }
   }
   return false;
}

static struct bc250_sw_vrs_deferred
bc250_sw_vrs_scan_deferred(const nir_shader *nir)
{
   struct bc250_sw_vrs_deferred d = {0};
   nir_foreach_function_impl (impl, nir) {
      nir_foreach_block (block, impl) {
         nir_foreach_instr (instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            switch (intr->intrinsic) {
            case nir_intrinsic_load_sample_mask_in:
               d.has_sample_mask_in = true;
               break;
            case nir_intrinsic_store_output:
               if (nir_intrinsic_io_semantics(intr).location == FRAG_RESULT_SAMPLE_MASK)
                  d.has_sample_mask_out = true;
               break;
            case nir_intrinsic_load_barycentric_centroid:
               d.has_centroid = true;
               break;
            case nir_intrinsic_load_barycentric_at_offset:
            case nir_intrinsic_load_barycentric_at_sample:
               d.has_at_offset_or_sample = true;
               break;
            default:
               break;
            }
         }
      }
   }
   return d;
}

static bool
bc250_lower_deferred_centroid_to_pixel_cb(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (intr->intrinsic != nir_intrinsic_load_barycentric_centroid)
      return false;
   b->cursor = nir_before_instr(&intr->instr);
   nir_def *pix = nir_load_barycentric_pixel(b, 32, .interp_mode = nir_intrinsic_interp_mode(intr));
   nir_def_replace(&intr->def, pix);
   return true;
}

static bool
bc250_lower_deferred_centroid_to_pixel(nir_shader *nir)
{
   return nir_shader_intrinsics_pass(nir, bc250_lower_deferred_centroid_to_pixel_cb, nir_metadata_control_flow, NULL);
}

static bool
bc250_lower_deferred_at_offset_nopersp_cb(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (intr->intrinsic != nir_intrinsic_load_barycentric_at_offset)
      return false;
   enum glsl_interp_mode mode = nir_intrinsic_interp_mode(intr);
   nir_builder sb = nir_builder_at(nir_before_impl(b->impl));
   nir_def *baryc = nir_load_barycentric_pixel(&sb, 32, .interp_mode = mode);
   nir_def *i = nir_channel(&sb, baryc, 0);
   nir_def *j = nir_channel(&sb, baryc, 1);
   nir_def *ddx_i = nir_ddx(&sb, i);
   nir_def *ddx_j = nir_ddx(&sb, j);
   nir_def *ddy_i = nir_ddy(&sb, i);
   nir_def *ddy_j = nir_ddy(&sb, j);

   b->cursor = nir_before_instr(&intr->instr);
   nir_def *ox = nir_channel(b, intr->src[0].ssa, 0);
   nir_def *oy = nir_channel(b, intr->src[0].ssa, 1);
   nir_def *oi = nir_ffma_weak(b, ddy_i, oy, nir_ffma_weak(b, ddx_i, ox, i));
   nir_def *oj = nir_ffma_weak(b, ddy_j, oy, nir_ffma_weak(b, ddx_j, ox, j));
   nir_def_replace(&intr->def, nir_vec2(b, oi, oj));
   return true;
}

static bool
bc250_lower_deferred_at_offset_nopersp(nir_shader *nir)
{
   return nir_shader_intrinsics_pass(nir, bc250_lower_deferred_at_offset_nopersp_cb, nir_metadata_control_flow, NULL);
}

struct bc250_lower_1bit_sm_state {
   nir_variable *mask_var;
};

static bool
bc250_lower_1bit_sample_mask_to_discard_cb(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (intr->intrinsic != nir_intrinsic_store_output ||
       nir_intrinsic_io_semantics(intr).location != FRAG_RESULT_SAMPLE_MASK)
      return false;

   struct bc250_lower_1bit_sm_state *s = data;
   if (!s->mask_var) {
      nir_builder ib = nir_builder_at(nir_before_impl(b->impl));
      s->mask_var = nir_local_variable_create(b->impl, glsl_uint_type(), "sw_vrs_1bit_sm_out");
      nir_store_var(&ib, s->mask_var, nir_imm_int(&ib, 1), 0x1);
   }

   b->cursor = nir_before_instr(&intr->instr);
   nir_store_var(b, s->mask_var, nir_channel(b, intr->src[0].ssa, 0), 0x1);
   nir_instr_remove(&intr->instr);
   return true;
}

static bool
bc250_lower_1bit_sample_mask_to_discard(nir_shader *nir)
{
   struct bc250_lower_1bit_sm_state state = {0};
   bool progress =
      nir_shader_intrinsics_pass(nir, bc250_lower_1bit_sample_mask_to_discard_cb, nir_metadata_none, &state);
   if (state.mask_var) {
      nir_lower_returns(nir);
      nir_function_impl *impl = nir_shader_get_entrypoint(nir);
      nir_builder b = nir_builder_at(nir_after_impl(impl));
      nir_def *mask = nir_load_var(&b, state.mask_var);
      nir_demote_if(&b, nir_ieq_imm(&b, nir_iand_imm(&b, mask, 0x1), 0));
      NIR_PASS(_, nir, nir_lower_vars_to_ssa);
   }
   return progress;
}

static void
bc250_lower_sw_vrs_sample_mask_in(nir_shader *nir, const struct radv_graphics_state_key *gfx_state)
{
   if (radv_s16f8_probe_mode() || gfx_state->tir_forced_samples)
      return;

   /* Static 2x/4x MSAA reads hardware SAMPLE_COVERAGE directly; 1x uses !helper;
    * dynamic MSAA branches on load_use_sample_mask_in_amd. */
   if (!gfx_state->dynamic_rasterization_samples && gfx_state->ms.rasterization_samples > 0)
      return;

   ac_nir_lower_sample_mask_in_options opts = {0};
   if (!gfx_state->dynamic_rasterization_samples && gfx_state->ms.rasterization_samples == 0)
      opts.behavior = ac_nir_lower_samplemask_1sample_no_vrs;
   else
      opts.behavior = ac_nir_lower_samplemask_unknown_states_no_sample_shading;

   NIR_PASS(_, nir, ac_nir_lower_sample_mask_in, &opts);
}

struct bc250_psr_rewrite_state {
   unsigned target_slot;
   unsigned target_comp;
   unsigned target_base;
   bool target_is_sysval;
   bool dedicated;
};

static bool
bc250_psr_rewrite_store_cb(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (intr->intrinsic != nir_intrinsic_store_output)
      return false;

   nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
   if (sem.location != VARYING_SLOT_PRIMITIVE_SHADING_RATE)
      return false;

   const struct bc250_psr_rewrite_state *st = data;
   if (st->dedicated) {
      sem.no_varying = 0;
      sem.no_sysval_output = 1;
      nir_intrinsic_set_io_semantics(intr, sem);
      return true;
   }

   sem.location = st->target_slot;
   sem.num_slots = 1;
   sem.no_varying = 0;
   sem.no_sysval_output = st->target_is_sysval ? 1 : 0;
   nir_intrinsic_set_io_semantics(intr, sem);
   nir_intrinsic_set_base(intr, st->target_base);
   nir_intrinsic_set_component(intr, st->target_comp);
   nir_intrinsic_set_write_mask(intr, 1);
   return true;
}

static VkResult
radv_bc250_route_primitive_shading_rate(const struct radv_compiler_info *compiler_info,
                                        struct radv_shader_stage *stages,
                                        const struct radv_graphics_state_key *gfx_state,
                                        VkShaderStageFlagBits active_nir_stages)
{
   if (!compiler_info->bc250x.sw_vrs_tier2 || gfx_state->rs.rasterizer_discard)
      return VK_SUCCESS;

   struct radv_shader_stage *last_vgt = NULL;
   radv_foreach_stage (i, active_nir_stages) {
      if (radv_is_last_vgt_stage(&stages[i])) {
         last_vgt = &stages[i];
         break;
      }
   }

   if (!last_vgt || !last_vgt->nir || last_vgt->stage == MESA_SHADER_MESH)
      return VK_SUCCESS;
   if (!(last_vgt->nir->info.outputs_written & VARYING_BIT_PRIMITIVE_SHADING_RATE))
      return VK_SUCCESS;
   if (last_vgt->stage == MESA_SHADER_GEOMETRY &&
       (last_vgt->nir->info.bc250_pgp_so_capture || gfx_state->rs.rasterized_stream > 0)) {
      fprintf(stderr,
              "radv: BC-250 SW-VRS Tier 2 cannot route PrimitiveShadingRateKHR on GS with %s\n",
              last_vgt->nir->info.bc250_pgp_so_capture ? "streamout capture" : "non-zero rasterized stream");
      return VK_ERROR_FEATURE_NOT_PRESENT;
   }

   struct radv_shader_stage *fs_stage = stages[MESA_SHADER_FRAGMENT].nir ? &stages[MESA_SHADER_FRAGMENT] : NULL;
   if (fs_stage && ((!gfx_state->vrs_may_be_enabled && !gfx_state->bc250_sw_vrs_lazy) ||
                    fs_stage->nir->info.internal || compiler_info->hw.bc250_vrs_noop ||
                    radv_force_disable_vrs(compiler_info, fs_stage->nir, gfx_state)))
      return VK_SUCCESS;

   nir_shader *prod_nir = last_vgt->nir;
   nir_shader *cons_nir = fs_stage ? fs_stage->nir : NULL;

   const bool ps_prim_id_in = !cons_nir || !!(cons_nir->info.inputs_read & VARYING_BIT_PRIMITIVE_ID);
   const bool ps_viewport_in = !cons_nir || !!(cons_nir->info.inputs_read & VARYING_BIT_VIEWPORT);
   const bool ps_clip_dists_in =
      !cons_nir || !!(cons_nir->info.inputs_read & (VARYING_BIT_CLIP_DIST0 | VARYING_BIT_CLIP_DIST1));
   const bool implicit_prim_id =
      ps_prim_id_in && (last_vgt->stage == MESA_SHADER_VERTEX || last_vgt->stage == MESA_SHADER_TESS_EVAL) &&
      !(prod_nir->info.outputs_written & VARYING_BIT_PRIMITIVE_ID);

   unsigned exports = 0;
   const uint64_t non_psr = prod_nir->info.outputs_written & ~prod_nir->info.per_primitive_outputs &
                            ~VARYING_BIT_PRIMITIVE_SHADING_RATE;
   u_foreach_bit64 (idx, non_psr) {
      if (idx >= VARYING_SLOT_VAR0 || idx == VARYING_SLOT_PRIMITIVE_ID ||
          (ps_viewport_in && idx == VARYING_SLOT_VIEWPORT))
         exports++;
   }
   if (implicit_prim_id)
      exports++;
   if (ps_clip_dists_in) {
      if (prod_nir->info.outputs_written & VARYING_BIT_CLIP_DIST0)
         exports++;
      if (prod_nir->info.outputs_written & VARYING_BIT_CLIP_DIST1)
         exports++;
   }

   const unsigned inputs =
      cons_nir ? util_bitcount64(cons_nir->info.inputs_read & ~VARYING_BIT_PRIMITIVE_SHADING_RATE) : 0;

   struct radv_rate_channel channels[64];
   unsigned prod_base[64] = {0};
   unsigned count = 0;

   {
      uint8_t prod_written[64] = {0};
      uint8_t cons_read[64] = {0};
      uint64_t disqualified = prod_nir->info.outputs_written_indirectly | prod_nir->info.outputs_read_indirectly |
                              prod_nir->info.per_primitive_outputs;

      if (prod_nir->xfb_info) {
         for (unsigned k = 0; k < prod_nir->xfb_info->output_count; k++) {
            const unsigned loc = prod_nir->xfb_info->outputs[k].location;
            if (loc < 64)
               disqualified |= BITFIELD64_BIT(loc);
         }
      }

      nir_foreach_function_impl (impl, prod_nir) {
         nir_foreach_block (block, impl) {
            nir_foreach_instr (instr, block) {
               if (instr->type != nir_instr_type_intrinsic)
                  continue;
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               if (intr->intrinsic != nir_intrinsic_store_output)
                  continue;
               const nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
               if (sem.location >= 64)
                  continue;
               if (!nir_src_is_const(*nir_get_io_offset_src(intr)) || sem.num_slots > 1 ||
                   intr->src[0].ssa->bit_size != 32 || sem.high_16bits) {
                  disqualified |= BITFIELD64_RANGE(sem.location, MIN2(MAX2(sem.num_slots, 1u), 64u - sem.location));
               } else if (!sem.no_varying) {
                  if (!prod_written[sem.location])
                     prod_base[sem.location] = nir_intrinsic_base(intr);
                  prod_written[sem.location] |= (nir_intrinsic_write_mask(intr) << nir_intrinsic_component(intr)) & 0xfu;
               }
            }
         }
      }
      if (implicit_prim_id)
         prod_written[VARYING_SLOT_PRIMITIVE_ID] |= 1u;

      if (cons_nir) {
         disqualified |= cons_nir->info.inputs_read_indirectly | cons_nir->info.per_primitive_inputs;
         nir_foreach_function_impl (impl, cons_nir) {
            nir_foreach_block (block, impl) {
               nir_foreach_instr (instr, block) {
                  if (instr->type != nir_instr_type_intrinsic)
                     continue;
                  nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
                  if (intr->intrinsic != nir_intrinsic_load_input &&
                      intr->intrinsic != nir_intrinsic_load_interpolated_input &&
                      intr->intrinsic != nir_intrinsic_load_input_vertex &&
                      intr->intrinsic != nir_intrinsic_load_per_primitive_input)
                     continue;
                  const nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
                  if (sem.location >= 64)
                     continue;
                  if (intr->intrinsic != nir_intrinsic_load_input ||
                      !nir_src_is_const(*nir_get_io_offset_src(intr)) || sem.num_slots > 1 ||
                      intr->def.bit_size != 32 || sem.high_16bits) {
                     disqualified |= BITFIELD64_RANGE(sem.location, MIN2(MAX2(sem.num_slots, 1u), 64u - sem.location));
                  } else {
                     const unsigned read_mask = nir_def_components_read(&intr->def);
                     cons_read[sem.location] |= (read_mask << nir_intrinsic_component(intr)) & 0xfu;
                  }
               }
            }
         }

         static const unsigned builtin_slots[] = {VARYING_SLOT_PRIMITIVE_ID, VARYING_SLOT_VIEWPORT};
         for (unsigned i = 0; i < ARRAY_SIZE(builtin_slots); i++) {
            const unsigned s = builtin_slots[i];
            if (prod_written[s] && cons_read[s]) {
               channels[count++] = (struct radv_rate_channel){
                  .semantic = (uint8_t)s,
                  .written = prod_written[s],
                  .read = cons_read[s],
                  .flat32 = !(disqualified & BITFIELD64_BIT(s)),
               };
            }
         }
         for (unsigned s = VARYING_SLOT_VAR0; s <= VARYING_SLOT_VAR31; s++) {
            if (prod_written[s] && cons_read[s]) {
               channels[count++] = (struct radv_rate_channel){
                  .semantic = (uint8_t)s,
                  .written = prod_written[s],
                  .read = cons_read[s],
                  .flat32 = !(disqualified & BITFIELD64_BIT(s)),
               };
            }
         }
      } else {
         /* Standalone pre-raster GPL library: only 1-comp flat32 builtins are
          * guaranteed free on .y across every conforming fragment shader. */
         static const unsigned builtin_slots[] = {VARYING_SLOT_PRIMITIVE_ID, VARYING_SLOT_VIEWPORT};
         for (unsigned i = 0; i < ARRAY_SIZE(builtin_slots); i++) {
            const unsigned s = builtin_slots[i];
            if (prod_written[s] == 1u && !(disqualified & BITFIELD64_BIT(s))) {
               channels[count++] = (struct radv_rate_channel){
                  .semantic = (uint8_t)s,
                  .written = 1u,
                  .read = 1u,
                  .flat32 = true,
               };
            }
         }
      }
   }

   const uint16_t route = radv_rate_select(true, exports, inputs, channels, count);
   if (route == RADV_RATE_UNRESOLVED) {
      fprintf(stderr,
              "radv: BC-250 SW-VRS Tier 2 cannot route PrimitiveShadingRateKHR "
              "(stage=%s, exports=%u, inputs=%u, candidates=%u)\n",
              _mesa_shader_stage_to_string(last_vgt->stage), exports, inputs, count);
      return VK_ERROR_FEATURE_NOT_PRESENT;
   }

   if (radv_rate_is_packed(route)) {
      const unsigned slot = radv_rate_packed_slot(route);
      struct bc250_psr_rewrite_state st = {
         .target_slot = slot,
         .target_comp = radv_rate_packed_component(route),
         .target_base = prod_base[slot],
         .target_is_sysval = nir_slot_is_sysval_output(slot, MESA_SHADER_FRAGMENT),
      };
      NIR_PASS(_, prod_nir, nir_shader_intrinsics_pass, bc250_psr_rewrite_store_cb, nir_metadata_control_flow, &st);
      nir_shader_gather_info(prod_nir, nir_shader_get_entrypoint(prod_nir));
   } else if (route == RADV_RATE_DEDICATED) {
      struct bc250_psr_rewrite_state st = {
         .dedicated = true,
      };
      NIR_PASS(_, prod_nir, nir_shader_intrinsics_pass, bc250_psr_rewrite_store_cb, nir_metadata_control_flow, &st);
   }

   last_vgt->bc250_psr_route = route;
   if (fs_stage)
      fs_stage->bc250_psr_route = route;
   return VK_SUCCESS;
}

VkResult
radv_graphics_shaders_compile(const struct radv_compiler_info *compiler_info, struct radv_shader_stage *stages,
                              const struct radv_graphics_state_key *gfx_state, bool noop_fs, bool retain_shaders,
                              struct radv_shader_debug_info *debug, struct radv_shader_binary **binaries,
                              struct radv_shader_debug_info *gs_copy_debug, struct radv_shader_binary **gs_copy_binary)
{
   /* RADV_BC250_MESH_CLIPCULL_CONST (radv_bc250_mesh_clip_cull_const): constant non-negative
    * clip/cull distances are removed before any BC250 rewrite and route decision (merge, AMD
    * route, split, expansion, autocull). radv_bc250_prepare_task already did this for the Mesh
    * shaders it rewrites; a second run finds nothing to remove. */
   /* RADV_BC250_MESH_REFERENCE with RADV_BC250_MESH_REFERENCE_CULLDIST=keep: a Mesh shader the raw
    * route admits keeps its clip/cull distances (exported as POS1), as in the reference driver. */
   const bool bc250_reference_keep_cd =
      compiler_info->hw.bc250_mesh_reference_keep_cd && stages[MESA_SHADER_MESH].nir &&
      !stages[MESA_SHADER_MESH].bc250_split_mesh &&
      radv_bc250_mesh_amd_route(true, false, false, stages[MESA_SHADER_MESH].nir,
                                stages[MESA_SHADER_TASK].stage != MESA_SHADER_NONE ||
                                   stages[MESA_SHADER_MESH].key.has_task_shader ||
                                   stages[MESA_SHADER_MESH].bc250_task_replay,
                                stages[MESA_SHADER_MESH].key.multiview, true);
   if (compiler_info->hw.bc250_mesh_cc_const && stages[MESA_SHADER_MESH].nir && !bc250_reference_keep_cd)
      radv_bc250_mesh_clip_cull_const(stages[MESA_SHADER_MESH].nir, stages[MESA_SHADER_FRAGMENT].nir,
                                      stages[MESA_SHADER_FRAGMENT].nir || noop_fs);

   /* gl_CullPrimitiveEXT lowers to the NGG null-primitive bit in the prim-exp
    * argument (ac_nir_lower_ngg_mesh -> ac_nir_pack_ngg_prim_exp_arg), not to
    * the quarantined per-primitive attribute export path, and the GFX10
    * fully-culled allocation workaround covers 100% culling. */

   /* RADV_BC250_MESH_MERGE: K small triangle Mesh workgroups become one raw
    * subgroup of K*P >= 65 triangles (radv_bc250_merge_mesh), before the route
    * decision. Mesh-only pipelines whose NIR is compiled here and not retained:
    * no Task stage or replay, no split, no multiview, no mesh queries, no
    * graphics pipeline library NIR (a retained merged NIR would be merged
    * again at link time). */
   /* Clip/cull distances left after RADV_BC250_MESH_CLIPCULL_CONST keep the expanded route, which
    * culls cull distances in the shader (the merged raw shape would export them as POS1). */
   struct radv_shader_stage *owned_ms = &stages[MESA_SHADER_MESH];
   /* A fixed private-index proof depends only on the Mesh output. It is also
    * valid for a depth-only pipeline and after the existing Task transport has
    * lowered its payload; neither needs a new transport or export planner. */
   if (compiler_info->key.bc250_mesh_safe_bary_last && !retain_shaders &&
       !owned_ms->bc250_imported_nir && !owned_ms->bc250_split_mesh &&
       !owned_ms->bc250_ordered_export && !owned_ms->bc250_safe_fast && !owned_ms->bc250_safe_owned &&
       stages[MESA_SHADER_TASK].stage == MESA_SHADER_NONE &&
       (!owned_ms->key.multiview || radv_bc250_multiview_fast_retry) &&
       (!gfx_state->vrs_may_be_enabled || compiler_info->hw.bc250_sw_vrs) &&
       !compiler_info->key.bc250_mesh_amd_size && !compiler_info->key.bc250_mesh_min2waves)
      radv_bc250_prepare_bary_affine(compiler_info, owned_ms, stages[MESA_SHADER_FRAGMENT].nir);
   const bool private_bary = radv_bc250_mesh_private_bary(compiler_info, stages[MESA_SHADER_FRAGMENT].nir);
   /* The private expansion already references every vertex with a small backjump. For tiny classes
    * without shader culling the ordinary exporter needs no survivor map.
    * AUTOCULL_ALL retains the existing route until separately costed. */
   const bool tiny_bary = compiler_info->key.bc250_mesh_safe_bary &&
      compiler_info->key.bc250_mesh_safe_bary_tiny && compiler_info->key.bc250_mesh_safe_corners &&
      owned_ms->nir && !compiler_info->key.bc250_mesh_autocull_all &&
      ((owned_ms->nir->info.mesh.max_primitives_out <
         (compiler_info->key.bc250_mesh_safe_bary_last ? 86u : 24u)) ||
       owned_ms->nir->info.mesh.max_primitives_out > 85) &&
      (private_bary || (compiler_info->key.bc250_mesh_safe_bary_last &&
       (radv_bc250_mesh_has_per_primitive_data(owned_ms->nir) ||
        (owned_ms->nir->info.outputs_written & (RADV_BC250_CLIPCULL_OUTPUTS | VARYING_BIT_CULL_PRIMITIVE)))) ||
       owned_ms->nir->info.mesh.primitive_type != MESA_PRIM_TRIANGLES ||
       owned_ms->nir->info.mesh.max_primitives_out > 85 ||
       /* RADV_BC250_MESH_SAFE_PIECES_EXT: every split piece (Task pieces included) takes the
        * private-corner export, not only pieces with barycentrics or per-primitive data. */
       (compiler_info->bc250x.safe_pieces_ext && compiler_info->key.bc250_mesh_safe_bary_last &&
        owned_ms->bc250_split_mesh && BC250_ENV_BOOL_P(RADV_BC250_MESH_SAFE_SPLIT_PIECES, false))) &&
      owned_ms->nir->info.mesh.max_vertices_out <= 256;
   /* RADV_BC250_MESH_SAFE_SPLIT_PIECES (default 0): every split piece (Task replay or the direct
    * Mesh-only split) is its own workgroup exporting its own slice, like the one-piece case, so it
    * takes the private-corner export too; a missing fragment shader (rasterizer discard) is allowed. */
   const bool safe_split_pieces = BC250_ENV_BOOL_P(RADV_BC250_MESH_SAFE_SPLIT_PIECES, false) &&
      compiler_info->key.bc250_mesh_safe_bary_last && tiny_bary && owned_ms->bc250_split_mesh;
   const bool no_fs_ok = safe_split_pieces && !stages[MESA_SHADER_FRAGMENT].nir;
   /* RADV_BC250_MESH_SAFE_PIECES_EXT: an unsplit subgroup-free wave32 Mesh shader with 33..64 primitives
    * (above the wave32 owned capacity) tries the owned route in wave64; if it is not admitted it keeps
    * wave32 and its route. */
   bool owned_wave64 = false;
   if (compiler_info->bc250x.safe_pieces_ext && owned_ms->nir && !owned_ms->bc250_split_mesh &&
       !owned_ms->bc250_safe_fast && !owned_ms->bc250_safe_owned &&
       owned_ms->nir->info.mesh.max_primitives_out > 32 && owned_ms->nir->info.mesh.max_primitives_out <= 64 &&
       radv_bc250_mesh_wave64_promotable(owned_ms)) {
      radv_bc250_mesh_set_wave(owned_ms->nir, 64);
      owned_wave64 = true;
   }
   if (compiler_info->key.bc250_mesh_safe_owned && !retain_shaders &&
       (private_bary || no_fs_ok || !radv_bc250_mesh_fs_refused(compiler_info, stages[MESA_SHADER_FRAGMENT].nir)) &&
       (!owned_ms->bc250_split_mesh || safe_split_pieces ||
        (compiler_info->key.bc250_mesh_safe_bary_last && tiny_bary &&
         owned_ms->bc250_task_replay && owned_ms->bc250_split_pieces == 1)) &&
       !owned_ms->bc250_ordered_export &&
       !owned_ms->bc250_imported_nir && !owned_ms->bc250_safe_fast && !owned_ms->bc250_safe_owned &&
       (!owned_ms->key.multiview || radv_bc250_multiview_fast_retry) &&
       (!gfx_state->vrs_may_be_enabled || compiler_info->hw.bc250_sw_vrs) &&
       (private_bary || tiny_bary || (!gfx_state->dynamic_provoking_vtx_mode && !gfx_state->rs.provoking_vtx_last)) &&
       !compiler_info->key.bc250_mesh_amd_size && !compiler_info->key.bc250_mesh_min2waves) {
      for (unsigned attempt = 0; attempt < 2; attempt++) {
         /* A failed constant-count specialization must not displace the
          * existing safe owned route (HB2's counts can be dynamic). */
         if (attempt && !(compiler_info->key.bc250_mesh_safe_bary_last && tiny_bary &&
                          (private_bary || (!gfx_state->dynamic_provoking_vtx_mode &&
                                            !gfx_state->rs.provoking_vtx_last))))
            break;
         const bool use_tiny = tiny_bary && !attempt;
         radv_bc250_owned_lds_direct = compiler_info->bc250x.safe_pieces_ext && use_tiny &&
            owned_ms->bc250_split_mesh &&
            (compiler_info->key.bc250_mesh_direct_read & RADV_BC250_DIRECT_READ_ALL) == RADV_BC250_DIRECT_READ_ALL;
         const bool owned_ok = radv_bc250_mesh_safe_owned(&owned_ms->nir, &stages[MESA_SHADER_FRAGMENT].nir,
                                        compiler_info->key.bc250_mesh_safe_corners,
                                        private_bary, use_tiny, compiler_info->key.bc250_mesh_safe_bary_last,
                                        compiler_info->key.bc250_bary_io16, safe_split_pieces,
                                        compiler_info->key.mesh_shader_queries,
                                        compiler_info->key.bc250_mesh_direct_read & RADV_BC250_DIRECT_READ_ALL,
                                        owned_ms->bc250_index_staging, &owned_ms->bc250_pp_locations);
         radv_bc250_owned_lds_direct = false;
         if (!owned_ok)
            continue;
         owned_ms->bc250_safe_owned = true;
         owned_ms->bc250_safe_bary_tiny = use_tiny;
         if (use_tiny) {
            owned_ms->bc250_expanded = true;
            owned_ms->bc250_private_tris = true;
         }
         /* RADV_BC250_MESH_PP_SHARE needs the real provoking corner (0x5: dynamic, not shared). */
         owned_ms->bc250_compact_owned = !compiler_info->bc250x.pp_share ? 1 :
            gfx_state->dynamic_provoking_vtx_mode ? 0x5 : gfx_state->rs.provoking_vtx_last ? 0x4 : 0x1;
         if (BC250_GETENV(BC250_TRACE_COMPILE))
            fprintf(stderr, "BC250 MESH SAFE OWNED: logical_V=%u P=%u bound=%u task_transport=%u\n",
                    owned_ms->nir->info.mesh.max_vertices_out, owned_ms->nir->info.mesh.max_primitives_out,
                    3 * owned_ms->nir->info.mesh.max_primitives_out, owned_ms->bc250_task_replay);
         break;
      }
   }
   if (owned_wave64) {
      if (!owned_ms->bc250_safe_owned)
         radv_bc250_mesh_set_wave(owned_ms->nir, 32);
      else if (BC250_GETENV(BC250_TRACE_COMPILE))
         fprintf(stderr, "BC250 MESH SAFE PIECES EXT: owned route in wave64\n");
   }

   const bool bc250_merge_clipcull = stages[MESA_SHADER_MESH].nir && !compiler_info->hw.bc250_mesh_allow_pos1 &&
      (stages[MESA_SHADER_MESH].nir->info.outputs_written & RADV_BC250_CLIPCULL_OUTPUTS);
   if (compiler_info->key.bc250_mesh_merge && bc250_merge_clipcull && BC250_GETENV(BC250_TRACE_COMPILE))
      fprintf(stderr, "BC250 MESH MERGE: not merged reason=clip/cull distance output\n");
   if (compiler_info->key.bc250_mesh_merge && !bc250_merge_clipcull && stages[MESA_SHADER_MESH].nir &&
       !stages[MESA_SHADER_MESH].bc250_split_mesh && !stages[MESA_SHADER_MESH].bc250_task_replay &&
       !stages[MESA_SHADER_MESH].bc250_imported_nir && !stages[MESA_SHADER_MESH].bc250_ordered_export &&
       !stages[MESA_SHADER_MESH].bc250_safe_fast && !stages[MESA_SHADER_MESH].bc250_safe_owned &&
       !retain_shaders &&
       stages[MESA_SHADER_TASK].stage == MESA_SHADER_NONE && !stages[MESA_SHADER_MESH].key.has_task_shader &&
       !stages[MESA_SHADER_MESH].key.multiview && !compiler_info->key.mesh_shader_queries) {
      /* Stage 2 (per-primitive outputs): the data rides on each primitive's
       * provoking vertex and the fragment shader reads it flat, so the
       * provoking mode must be static, the fragment shader must be linked
       * here and must not read explicit per-vertex inputs, and VRS stays
       * excluded (as for the base driver's compact vertex map). Outputs the fragment
       * shader never reads are dropped first, as the expansion does. */
      nir_shader *merge_fs = stages[MESA_SHADER_FRAGMENT].nir;
      const char *pp_refusal = NULL;
      if (radv_bc250_mesh_has_per_primitive_data(stages[MESA_SHADER_MESH].nir)) {
         if (merge_fs) {
            NIR_PASS(_, merge_fs, nir_remove_dead_variables, nir_var_shader_in, NULL);
            NIR_PASS(_, stages[MESA_SHADER_MESH].nir, nir_remove_unused_varyings, merge_fs);
            nir_shader_gather_info(stages[MESA_SHADER_MESH].nir,
                                   nir_shader_get_entrypoint(stages[MESA_SHADER_MESH].nir));
         }
         pp_refusal = radv_bc250_merge_fs_refusal(merge_fs);
         if (!pp_refusal && gfx_state->dynamic_provoking_vtx_mode)
            pp_refusal = "dynamic provoking vertex mode";
         if (!pp_refusal && gfx_state->vrs_may_be_enabled && !compiler_info->hw.bc250_sw_vrs)
            pp_refusal = "VRS may be enabled";
      }
      struct radv_bc250_merge_plan plan;
      const bool merge = radv_bc250_mesh_merge_plan(stages[MESA_SHADER_MESH].nir, pp_refusal,
                                                    gfx_state->rs.provoking_vtx_last, &plan);
      if (BC250_GETENV(BC250_TRACE_COMPILE)) {
         char stage2[96] = "";
         if (plan.pp)
            snprintf(stage2, sizeof(stage2), " stage2=1 wave=%u provoking=%s cull=%u physical_per_instance=%u",
                     plan.wave, plan.provoking ? (plan.provoking_last ? "last" : "first") : "none", plan.cull, plan.c);
         fprintf(stderr, "BC250 MESH MERGE: %s K=%u S=%u L=%u V=%u P=%u merged_V=%u merged_P=%u lanes=%u lds_bound=%u subgroup_ops=%u%s%s%s\n",
                 merge ? "merged" : "not merged", plan.k, plan.s, plan.l, plan.v, plan.p, plan.vm, plan.k * plan.p,
                 plan.lanes, plan.lds, plan.subgroup_ops, stage2, merge ? "" : " reason=", merge ? "" : plan.reason);
      }
      plan.dims = compiler_info->key.bc250_mesh_merge_prep;
      plan.address32_hi = compiler_info->hw.address32_hi;
      if (merge && radv_bc250_merge_mesh(stages[MESA_SHADER_MESH].nir, merge_fs, &plan)) {
         stages[MESA_SHADER_MESH].bc250_merge_k = plan.k;
         stages[MESA_SHADER_MESH].bc250_merge_s = plan.s;
         stages[MESA_SHADER_MESH].bc250_merge_dims = plan.dims;
      }
   }

   /* RADV_BC250_MESH_AMD: eligible Mesh shaders skip the split and the
    * expansion and run as one NGG subgroup of T lanes (radv_bc250.c). A Mesh
    * shader that radv_bc250_prepare_task already split or attached to a
    * Task replay is rewritten (e.g. the split consumes CullPrimitive) and
    * keeps the base driver's route. */
   struct radv_shader_stage *safe_ms = &stages[MESA_SHADER_MESH];
   safe_ms->bc250_safe_direct = safe_ms->bc250_safe_fast || safe_ms->bc250_safe_owned || (compiler_info->key.bc250_mesh_safe_direct &&
      !safe_ms->bc250_ordered_export && !safe_ms->bc250_split_mesh && !safe_ms->bc250_task_replay && safe_ms->bc250_merge_k <= 1 &&
      stages[MESA_SHADER_TASK].stage == MESA_SHADER_NONE && !safe_ms->key.has_task_shader &&
      !safe_ms->key.multiview && (!gfx_state->vrs_may_be_enabled || compiler_info->hw.bc250_sw_vrs) &&
      !compiler_info->key.bc250_mesh_amd_size && !compiler_info->key.bc250_mesh_min2waves &&
      radv_bc250_mesh_safe_direct_candidate(safe_ms->nir, compiler_info->key.bc250_mesh_safe_parallel) &&
      stages[MESA_SHADER_FRAGMENT].nir && !radv_bc250_mesh_fs_refused(compiler_info, stages[MESA_SHADER_FRAGMENT].nir));
   if (compiler_info->key.bc250_mesh_safe_direct && safe_ms->nir && BC250_GETENV(BC250_TRACE_COMPILE))
      fprintf(stderr, "BC250 MESH SAFE DIRECT: %s V=%u P=%u bound=%u\n",
              safe_ms->bc250_safe_direct ? "admitted" : "fallback",
              safe_ms->nir->info.mesh.max_vertices_out, safe_ms->nir->info.mesh.max_primitives_out,
              safe_ms->nir->info.mesh.max_vertices_out <= 32 ?
                 MIN2(safe_ms->nir->info.mesh.max_vertices_out, 3 * safe_ms->nir->info.mesh.max_primitives_out) :
                 3 * safe_ms->nir->info.mesh.max_primitives_out);

   stages[MESA_SHADER_MESH].bc250_amd_mesh = safe_ms->bc250_ordered_export || safe_ms->bc250_safe_direct || (
      !stages[MESA_SHADER_MESH].bc250_split_mesh &&
      radv_bc250_mesh_amd_route(compiler_info->key.bc250_mesh_amd, compiler_info->key.bc250_mesh_fast,
                                stages[MESA_SHADER_MESH].bc250_merge_k > 1, stages[MESA_SHADER_MESH].nir,
                                stages[MESA_SHADER_TASK].stage != MESA_SHADER_NONE ||
                                   stages[MESA_SHADER_MESH].key.has_task_shader ||
                                   stages[MESA_SHADER_MESH].bc250_task_replay,
                                stages[MESA_SHADER_MESH].key.multiview && !radv_bc250_multiview_fast_retry,
                                compiler_info->hw.bc250_mesh_allow_pos1 || compiler_info->hw.bc250_mesh_reference_keep_cd));

   bool bc250_over_budget = false;
   if (compiler_info->key.bc250_expand_primitives && stages[MESA_SHADER_MESH].nir &&
       !stages[MESA_SHADER_MESH].bc250_amd_mesh) {
      nir_shader *bc250_mesh = stages[MESA_SHADER_MESH].nir;

      /* The split and the expansion below stage every declared Mesh output in
       * at most 16 KiB of LDS, and they run before the ordinary varying
       * linking. Drop the outputs the linked fragment shader never reads
       * first: an unread output has no observable effect, and without this
       * Hellblade 2's Nanite shader (256V/128P, a dead flat uvec3 output)
       * needs 18.9 KiB of staging and every such pipeline is refused. Outputs
       * the Mesh shader reads back itself and built-ins other than PrimitiveId
       * are kept (nir_remove_unused_io_vars).
       */
      nir_shader *bc250_fs = stages[MESA_SHADER_FRAGMENT].nir;
      if (bc250_fs) {
         NIR_PASS(_, bc250_fs, nir_remove_dead_variables, nir_var_shader_in, NULL);
         NIR_PASS(_, bc250_mesh, nir_remove_unused_varyings, bc250_fs);
      }
      if (compiler_info->key.bc250_split_mesh && !stages[MESA_SHADER_MESH].bc250_split_mesh &&
          ((bc250_mesh->info.outputs_written & VARYING_BIT_CULL_PRIMITIVE) ||
           (bc250_mesh->info.mesh.primitive_type == MESA_PRIM_TRIANGLES &&
            (bc250_mesh->info.mesh.max_primitives_out > 85 || stages[MESA_SHADER_MESH].bc250_fit_min_pieces > 1 ||
             radv_bc250_mesh_culldist_split(compiler_info, bc250_mesh))))) {
         unsigned pieces = 0;
         radv_bc250_split_piece_primid = compiler_info->hw.bc250_mesh_piece_primid;
         const bool split_ok = radv_bc250_split_mesh(bc250_mesh, NULL, stages[MESA_SHADER_FRAGMENT].nir, false, false, compiler_info->key.bc250_balanced_slices, compiler_info->key.bc250_parallel_cull, compiler_info->key.bc250_output_regions,
                                    compiler_info->key.bc250_mesh_compact_lds, compiler_info->key.bc250_piece_prims, stages[MESA_SHADER_MESH].bc250_fit_min_pieces, &pieces);
         radv_bc250_split_piece_primid = false;
         if (!split_ok)
            return VK_ERROR_FEATURE_NOT_PRESENT;
         stages[MESA_SHADER_MESH].bc250_split_mesh = true;
         stages[MESA_SHADER_MESH].bc250_split_pieces = pieces;
         stages[MESA_SHADER_MESH].bc250_split_pre_cull_prims_lds =
            radv_bc250_split_pre_cull_prims_lds != UINT32_MAX;
         stages[MESA_SHADER_MESH].bc250_split_pre_cull_prims_lds_addr =
            radv_bc250_split_pre_cull_prims_lds != UINT32_MAX ? radv_bc250_split_pre_cull_prims_lds : 0;
      }
      /* The per-primitive outputs the expansion turns into flat per-vertex outputs. */
      stages[MESA_SHADER_MESH].bc250_pp_locations =
         bc250_mesh->info.per_primitive_outputs & bc250_mesh->info.outputs_written &
         ((UINT64_C(0xffffffff) << VARYING_SLOT_VAR0) | VARYING_BIT_PRIMITIVE_ID | VARYING_BIT_VIEWPORT |
          VARYING_BIT_LAYER);
      /* A Mesh shader without a fragment shader (depth-only / rasterizer discard) that requires
       * expansion (split mesh, per-primitive outputs such as ViewInstancing Layer/ViewportIndex,
       * RADV_BC250_MESH_SPLIT_ANY, or bc250_mesh_fail_closed) expands against an empty fragment
       * shader: no varying is read, only positions and system outputs export. */
      nir_shader *bc250_empty_fs = NULL;
      if (radv_bc250_mesh_needs_empty_fs(stages[MESA_SHADER_FRAGMENT].nir != NULL,
                                         stages[MESA_SHADER_MESH].bc250_split_mesh,
                                         radv_bc250_mesh_needs_expansion(bc250_mesh),
                                         BC250_ENV_BOOL_P(RADV_BC250_MESH_SPLIT_ANY, false),
                                         compiler_info->hw.bc250_mesh_fail_closed))
         bc250_empty_fs = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, bc250_mesh->options,
                                                         "bc250_empty_fs").shader;
      bool bc250_expanded = radv_bc250_expand_primitive_attributes(bc250_mesh, bc250_empty_fs ? bc250_empty_fs : stages[MESA_SHADER_FRAGMENT].nir, compiler_info->key.bc250_compact_vertices &&
         stages[MESA_SHADER_TASK].stage == MESA_SHADER_NONE &&
         !stages[MESA_SHADER_MESH].key.multiview &&
         (!gfx_state->vrs_may_be_enabled || compiler_info->hw.bc250_sw_vrs) &&
         !gfx_state->dynamic_provoking_vtx_mode && !gfx_state->rs.provoking_vtx_last,
         stages[MESA_SHADER_MESH].bc250_fit_reclaim || compiler_info->key.bc250_mesh_compact_lds,
         (compiler_info->key.bc250_mesh_direct_read & RADV_BC250_DIRECT_READ_ALL), &bc250_over_budget,
         &stages[MESA_SHADER_MESH].bc250_dead_shared, stages[MESA_SHADER_MESH].bc250_index_staging,
         &stages[MESA_SHADER_MESH].bc250_compact_map, compiler_info->key.bc250_mesh_compact,
         stages[MESA_SHADER_MESH].bc250_fit_allow_scratch,
         &stages[MESA_SHADER_MESH].bc250_lds_needs_scratch,
         &stages[MESA_SHADER_MESH].bc250_scratch_staging_bytes);
      ralloc_free(bc250_empty_fs);
      stages[MESA_SHADER_MESH].bc250_expanded = bc250_expanded;
      /* RADV_BC250_MESH_IMPLICIT_TRIS: without the compact vertex map every primitive has
       * its own consecutive vertices (radv_bc250_expand_primitive_attributes). */
      stages[MESA_SHADER_MESH].bc250_private_tris = bc250_expanded && !stages[MESA_SHADER_MESH].bc250_compact_map;
      /* Per-primitive generic attributes are only representable through the
       * expansion epilogue. If it was required but not applied (e.g. the mesh
       * shared-memory + staging budget is exceeded), reject now instead of
       * leaving raw per-primitive output intrinsics that later NIR passes
       * assert on and crash in. */
      if (!bc250_expanded && (stages[MESA_SHADER_MESH].bc250_split_mesh ||
                              radv_bc250_mesh_needs_expansion(bc250_mesh))) {
         if (stages[MESA_SHADER_MESH].bc250_split_mesh)
            fprintf(stderr,
                    "BC250 mesh split rejected: required vertex expansion unavailable "
                    "(shared=%u V=%u P=%u over_budget=%u)\n",
                    bc250_mesh->info.shared_size, bc250_mesh->info.mesh.max_vertices_out,
                    bc250_mesh->info.mesh.max_primitives_out, bc250_over_budget);
         /* Output staging over the LDS budget: smaller pieces stage less. */
         stages[MESA_SHADER_MESH].bc250_lds_refused = bc250_over_budget;
         return VK_ERROR_FEATURE_NOT_PRESENT;
      }
   }

   /* RADV_BC250_MESH_FAIL_CLOSED: every protected route has been decided by now. A Mesh shader on
    * none of them would draw the API connectivity unchecked (the route the hang rules forbid):
    * refuse it. The refused-pipeline retry may still split it; otherwise pipeline creation fails. */
   if (compiler_info->hw.bc250_mesh_fail_closed && stages[MESA_SHADER_MESH].nir &&
       !radv_bc250_mesh_protected_route(stages[MESA_SHADER_MESH].bc250_safe_direct,
                                       stages[MESA_SHADER_MESH].bc250_ordered_export,
                                       stages[MESA_SHADER_MESH].bc250_split_mesh,
                                       stages[MESA_SHADER_MESH].bc250_expanded,
                                       stages[MESA_SHADER_MESH].bc250_merge_k,
                                       stages[MESA_SHADER_MESH].bc250_empty_output)) {
      if (BC250_GETENV(BC250_TRACE_COMPILE))
         fprintf(stderr, "BC250 MESH FAIL CLOSED: no protected route (V=%u P=%u prim=%u), refused\n",
                 stages[MESA_SHADER_MESH].nir->info.mesh.max_vertices_out,
                 stages[MESA_SHADER_MESH].nir->info.mesh.max_primitives_out,
                 stages[MESA_SHADER_MESH].nir->info.mesh.primitive_type);
      /* Unsplit large mesh shaders (e.g. P <= 85 with 0 per-primitive generic outputs) that
       * hit the 28 KiB LDS expansion ceiling still need radv_bc250_fit_retry to escalate to
       * RING_MS_SCRATCH VRAM staging. */
      stages[MESA_SHADER_MESH].bc250_lds_refused = bc250_over_budget;
      return VK_ERROR_FEATURE_NOT_PRESENT;
   }

   /* RADV_BC250_MESH_AMD size and reuse parts: they apply to AMD-route Mesh
    * shaders and, switched on alone, to the other native mesh-only shaders
    * that the base driver did not split (expanded or not), with T taken from the final
    * NIR. Task, replayed, split and multiview Mesh shaders are excluded.
    * With the route part on (RADV_BC250_MESH_AMD=1), only AMD-route Mesh
    * shaders get them, so every base-route pipeline stays unchanged. */
   if (stages[MESA_SHADER_MESH].nir) {
      const bool bc250_plain_mesh =
         stages[MESA_SHADER_MESH].bc250_amd_mesh ||
         (!compiler_info->key.bc250_mesh_amd && !stages[MESA_SHADER_MESH].bc250_split_mesh && !stages[MESA_SHADER_MESH].bc250_task_replay &&
          stages[MESA_SHADER_TASK].stage == MESA_SHADER_NONE && !stages[MESA_SHADER_MESH].key.has_task_shader &&
          !stages[MESA_SHADER_MESH].key.multiview && !stages[MESA_SHADER_MESH].nir->info.mesh.nv);
      const bool bc250_merged = stages[MESA_SHADER_MESH].bc250_merge_k > 1;
      /* Merged subgroups keep THDS_PER_SUBGRP = 0 and fast launch 0. */
      stages[MESA_SHADER_MESH].bc250_amd_size =
         bc250_plain_mesh && compiler_info->key.bc250_mesh_amd_size && !bc250_merged;
      stages[MESA_SHADER_MESH].bc250_amd_reuse = bc250_plain_mesh && compiler_info->key.bc250_mesh_amd_reuse;
      /* Fast launch 0 for every Mesh pipeline: plain, expanded, split pieces,
       * hybrid-Task replay consumers and multiview. Their NIR reads the
       * workgroup index (readfirstlane of lane 0's input), draw id, view index
       * and grid SGPRs only, never per-lane launch VGPRs, and their draws use
       * the same DRAW_INDEX_AUTO / DISPATCH_MESH_INDIRECT_MULTI packets. Only a
       * native hardware Task stage (not used by the base driver's policy) and the
       * experimental AMD size part keep fast launch 1 (see radv_device.c). */
      stages[MESA_SHADER_MESH].bc250_fl0 =
         (compiler_info->key.bc250_mesh_fl0 || stages[MESA_SHADER_MESH].bc250_amd_mesh || bc250_merged) &&
         !stages[MESA_SHADER_MESH].bc250_amd_size &&
         stages[MESA_SHADER_TASK].stage == MESA_SHADER_NONE && !stages[MESA_SHADER_MESH].key.has_task_shader &&
         !stages[MESA_SHADER_MESH].nir->info.mesh.nv;

      /* RADV_BC250_MESH_AUTOCULL (radv_bc250_mesh_autocull_candidate). RADV_BC250_MESH_CULLDIST_CULL:
       * a Mesh shader that writes cull distances (constant non-negative ones are already gone) is
       * a candidate also without RADV_BC250_MESH_AUTOCULL: the shader culls with them and does
       * not export them, as VS NGG culling (ac_nir_lower_ngg_mesh bc250_autocull_culldist). */
      const bool bc250_culldist = compiler_info->hw.bc250_mesh_culldist_cull &&
                                  stages[MESA_SHADER_MESH].nir->info.cull_distance_array_size &&
                                  (stages[MESA_SHADER_MESH].nir->info.outputs_written & RADV_BC250_CLIPCULL_OUTPUTS);
      if ((compiler_info->key.bc250_mesh_autocull || bc250_culldist) &&
          !stages[MESA_SHADER_MESH].bc250_scratch_staging_bytes) {
         const char *reason;
         stages[MESA_SHADER_MESH].bc250_autocull = radv_bc250_mesh_autocull_candidate(
            stages[MESA_SHADER_MESH].nir, stages[MESA_SHADER_MESH].bc250_expanded, bc250_merged,
            stages[MESA_SHADER_MESH].bc250_amd_mesh &&
               !(compiler_info->key.bc250_mesh_safe_bary_last &&
                 stages[MESA_SHADER_MESH].bc250_safe_bary_tiny),
            stages[MESA_SHADER_MESH].key.multiview, gfx_state, &reason);
         stages[MESA_SHADER_MESH].bc250_autocull_culldist = stages[MESA_SHADER_MESH].bc250_autocull && bc250_culldist;
         if (BC250_GETENV(BC250_TRACE_COMPILE))
            fprintf(stderr, "BC250 MESH AUTOCULL candidate: %s V=%u P=%u split=%u replay=%u%s%s%s\n",
                    stages[MESA_SHADER_MESH].bc250_autocull ? "yes" : "no",
                    stages[MESA_SHADER_MESH].nir->info.mesh.max_vertices_out,
                    stages[MESA_SHADER_MESH].nir->info.mesh.max_primitives_out,
                    stages[MESA_SHADER_MESH].bc250_split_mesh, stages[MESA_SHADER_MESH].bc250_task_replay,
                    bc250_culldist ? " culldist=1" : "", reason ? " reason=" : "", reason ? reason : "");
      }
   }

   /* RADV_BC250_MESH_COMPACT (ac_nir_lower_ngg_mesh.c, ms_compact_vertices): the base driver's
    * plain expansion (3 private vertices per triangle, not the compact vertex map), no
    * multiview. The per-primitive payload the expansion copies to every corner stays on
    * a vertex owned by its primitive: the provoking corner (0 first, 2 last), both for a
    * dynamic provoking mode. The lowering applies its own checks (trace line
    * BC250 MESH COMPACT). */
   if (compiler_info->key.bc250_mesh_compact && stages[MESA_SHADER_MESH].nir) {
      struct radv_shader_stage *ms = &stages[MESA_SHADER_MESH];
      ms->bc250_compact = ms->bc250_expanded && !ms->bc250_compact_map && !ms->bc250_amd_mesh &&
                          !ms->bc250_scratch_staging_bytes &&
                          ms->bc250_merge_k <= 1 && !ms->key.multiview &&
                          ms->nir->info.mesh.primitive_type == MESA_PRIM_TRIANGLES;
      ms->bc250_compact_owned = !ms->bc250_pp_locations ? 0 :
                                gfx_state->dynamic_provoking_vtx_mode ? 0x5 :
                                gfx_state->rs.provoking_vtx_last ? 0x4 : 0x1;
      if (BC250_GETENV(BC250_TRACE_COMPILE))
         fprintf(stderr, "BC250 MESH COMPACT candidate: %s V=%u P=%u expanded=%u compact_map=%u pp_locations=0x%" PRIx64
                 " owned=0x%x provoking=%s\n", ms->bc250_compact ? "yes" : "no",
                 ms->nir->info.mesh.max_vertices_out, ms->nir->info.mesh.max_primitives_out, ms->bc250_expanded,
                 ms->bc250_compact_map, ms->bc250_pp_locations, ms->bc250_compact_owned,
                 gfx_state->dynamic_provoking_vtx_mode ? "dynamic" : gfx_state->rs.provoking_vtx_last ? "last" : "first");
   }

   VkShaderStageFlagBits active_nir_stages = 0;
   enum radv_no16_draw no16_decision = RADV_NO16_DRAW_DEFAULT;
   bool no16_vs_guard = false;
   for (int i = 0; i < MESA_VULKAN_SHADER_STAGES; i++) {
      if (stages[i].nir)
         active_nir_stages |= mesa_to_vk_shader_stage(i);
   }

   if (compiler_info->ac->gfx_level < GFX11 && stages[MESA_SHADER_MESH].nir &&
       BITSET_TEST(stages[MESA_SHADER_MESH].nir->info.system_values_read, SYSTEM_VALUE_WORKGROUP_ID)) {
      nir_shader *mesh = stages[MESA_SHADER_MESH].nir;
      nir_shader *task = stages[MESA_SHADER_TASK].nir;

      /* Mesh shaders only have a 1D "vertex index" which we use
       * as "workgroup index" to emulate the 3D workgroup ID.
       */
      nir_lower_compute_system_values_options o = {
         .lower_workgroup_id_to_index = true,
         .shortcut_1d_workgroup_id = true,
         .num_workgroups[0] = task ? task->info.mesh.ts_mesh_dispatch_dimensions[0] : 0,
         .num_workgroups[1] = task ? task->info.mesh.ts_mesh_dispatch_dimensions[1] : 0,
         .num_workgroups[2] = task ? task->info.mesh.ts_mesh_dispatch_dimensions[2] : 0,
      };

      NIR_PASS(_, mesh, nir_lower_compute_system_values, &o);
   }

   radv_foreach_stage (i, active_nir_stages) {
      mesa_shader_stage next_stage;

      if (stages[i].next_stage != MESA_SHADER_NONE) {
         next_stage = stages[i].next_stage;
      } else {
         next_stage = radv_get_next_stage(i, active_nir_stages);
      }

      radv_nir_shader_info_init(i, next_stage, &stages[i].info);
   }
   if (stages[MESA_SHADER_MESH].nir) {
      stages[MESA_SHADER_MESH].info.ms.bc250_amd_mesh = stages[MESA_SHADER_MESH].bc250_amd_mesh;
      stages[MESA_SHADER_MESH].info.ms.bc250_safe_fast = stages[MESA_SHADER_MESH].bc250_safe_fast;
      stages[MESA_SHADER_MESH].info.ms.bc250_pp_direct = stages[MESA_SHADER_MESH].bc250_pp_direct;
      stages[MESA_SHADER_MESH].bc250_safe_stats =
         (compiler_info->key.bc250_mesh_direct_read & RADV_BC250_MESH_SAFE_STATS_KEY) &&
         stages[MESA_SHADER_MESH].bc250_safe_fast &&
         !(compiler_info->key.use_shader_query_buf && compiler_info->key.mesh_shader_queries);
      stages[MESA_SHADER_MESH].info.ms.bc250_safe_stats = stages[MESA_SHADER_MESH].bc250_safe_stats;
      stages[MESA_SHADER_MESH].info.ms.bc250_safe_direct = stages[MESA_SHADER_MESH].bc250_safe_direct;
      stages[MESA_SHADER_MESH].info.ms.bc250_route_reason = radv_bc250_mesh_no_split_reason(compiler_info, stages, gfx_state);
      stages[MESA_SHADER_MESH].info.ms.bc250_safe_autocull = stages[MESA_SHADER_MESH].bc250_safe_direct &&
         (compiler_info->key.bc250_mesh_safe_parallel ||
          (stages[MESA_SHADER_MESH].bc250_safe_fast &&
           ((compiler_info->key.bc250_mesh_direct_read & RADV_BC250_MESH_SAFE_LOCAL_KEY) ||
            compiler_info->key.bc250_mesh_safe_corners))) &&
         compiler_info->key.bc250_mesh_safe_autocull &&
         stages[MESA_SHADER_MESH].nir->info.mesh.max_primitives_out <= 85 &&
         !gfx_state->rs.polygon_mode_unknown && gfx_state->rs.polygon_mode == VK_POLYGON_MODE_FILL;
      stages[MESA_SHADER_MESH].info.ms.bc250_amd_size = stages[MESA_SHADER_MESH].bc250_amd_size;
      stages[MESA_SHADER_MESH].info.ms.bc250_amd_reuse = stages[MESA_SHADER_MESH].bc250_amd_reuse;
      stages[MESA_SHADER_MESH].info.ms.bc250_fl0 = stages[MESA_SHADER_MESH].bc250_fl0;
      stages[MESA_SHADER_MESH].info.ms.bc250_autocull = stages[MESA_SHADER_MESH].bc250_autocull;
      stages[MESA_SHADER_MESH].info.ms.bc250_autocull_culldist = stages[MESA_SHADER_MESH].bc250_autocull_culldist;
      stages[MESA_SHADER_MESH].info.ms.bc250_compact = stages[MESA_SHADER_MESH].bc250_compact;
      stages[MESA_SHADER_MESH].info.ms.bc250_expanded = stages[MESA_SHADER_MESH].bc250_expanded;
      stages[MESA_SHADER_MESH].info.ms.bc250_merge_k = stages[MESA_SHADER_MESH].bc250_merge_k;
      stages[MESA_SHADER_MESH].info.ms.bc250_merge_s = stages[MESA_SHADER_MESH].bc250_merge_s;
      stages[MESA_SHADER_MESH].info.ms.bc250_merge_dims = stages[MESA_SHADER_MESH].bc250_merge_dims;
      stages[MESA_SHADER_MESH].info.ms.bc250_alloc_barrier = compiler_info->key.bc250_mesh_alloc_barrier;
      stages[MESA_SHADER_MESH].info.ms.bc250_min2waves =
         compiler_info->key.bc250_mesh_min2waves && stages[MESA_SHADER_MESH].bc250_amd_mesh;
   }

   /* Determine if shaders uses NGG before linking because it's needed for some NIR pass. */
   if (gfx_state->bc250_pgp_so_capture) {
      radv_foreach_stage (s, active_nir_stages) {
         if (stages[s].nir->xfb_info) {
            const nir_xfb_info *xfb = stages[s].nir->xfb_info;
            for (unsigned n = 0; n < xfb->output_count; n++) {
               const nir_xfb_output_info *o = &xfb->outputs[n];
               if (o->buffer >= 4 || xfb->buffer_to_stream[o->buffer] != o->buffer ||
                   xfb->buffers[o->buffer].stride != 512 || (o->offset & 3) ||
                   o->offset + 4 * util_bitcount(o->component_mask) > 512) {
                  fprintf(stderr, "stream-output canonical capture refused: stage=%u buffer=%u stream=%u stride=%u offset=%u mask=%x\n",
                          s, o->buffer, o->buffer < 4 ? xfb->buffer_to_stream[o->buffer] : 0,
                          o->buffer < 4 ? xfb->buffers[o->buffer].stride : 0, o->offset, o->component_mask);
                  return VK_ERROR_FEATURE_NOT_PRESENT;
               }
            }
            stages[s].nir->info.bc250_pgp_so_capture = true;
         } else if (radv_is_last_vgt_stage(&stages[s]) && s != MESA_SHADER_MESH) {
            /* Gap-only or dead/unwritten XFB outputs still require the legacy
             * capture producer contract when pgp_so is active. */
            stages[s].nir->info.bc250_pgp_so_capture = true;
         }
      }
   }
   radv_fill_shader_info_ngg(compiler_info, stages, active_nir_stages);

   if (stages[MESA_SHADER_GEOMETRY].nir) {
      unsigned nir_gs_flags = nir_lower_gs_intrinsics_per_stream;

      if (stages[MESA_SHADER_GEOMETRY].info.is_ngg) {
         nir_gs_flags |= nir_lower_gs_intrinsics_count_primitives |
                         nir_lower_gs_intrinsics_count_vertices_per_primitive |
                         nir_lower_gs_intrinsics_overwrite_incomplete;
      }

      NIR_PASS(_, stages[MESA_SHADER_GEOMETRY].nir, nir_lower_gs_intrinsics, nir_gs_flags);
      NIR_PASS(_, stages[MESA_SHADER_GEOMETRY].nir, nir_lower_vars_to_ssa);
   }

   if (stages[MESA_SHADER_TESS_CTRL].nir && stages[MESA_SHADER_TESS_EVAL].nir) {
      /* Copy TCS info into the TES info */
      merge_tess_info(&stages[MESA_SHADER_TESS_EVAL].nir->info, &stages[MESA_SHADER_TESS_CTRL].nir->info);
   }

   unsigned num_raster_vertices_per_prim =
      radv_get_num_raster_vertices_per_prim(compiler_info->ac->gfx_level, stages, gfx_state);

   const bool sw_vrs_tier2 = compiler_info->bc250x.sw_vrs_tier2;
   bool bc250_sw_vrs_frag_pos_preserved = false;
   bool bc250_sw_vrs_early_eligible = false;
   bool bc250_sw_vrs_defer_sample_mask = false;
   bool bc250_sw_vrs_defer_lower_1bit_sm = false;
   bool bc250_sw_vrs_defer_centroid = false;
   bool bc250_sw_vrs_preserve_at_offset = false;
   struct bc250_sw_vrs_deferred bc250_sw_vrs_deferred = {0};
   ac_nir_lower_sample_mask_in_options bc250_sw_vrs_fast_sm_opts = {0};

   if (stages[MESA_SHADER_FRAGMENT].nir) {
      if (sw_vrs_tier2) {
         bc250_sw_vrs_early_eligible =
            compiler_info->hw.bc250_sw_vrs && (gfx_state->vrs_may_be_enabled || gfx_state->bc250_sw_vrs_lazy) &&
            !stages[MESA_SHADER_FRAGMENT].nir->info.internal &&
            !radv_force_disable_vrs(compiler_info, stages[MESA_SHADER_FRAGMENT].nir, gfx_state);
         bc250_sw_vrs_preserve_at_offset =
            bc250_sw_vrs_early_eligible && bc250_fs_has_at_offset_or_sample(stages[MESA_SHADER_FRAGMENT].nir);
      }

      NIR_PASS(_, stages[MESA_SHADER_FRAGMENT].nir, radv_nir_lower_fs_barycentric, gfx_state,
               num_raster_vertices_per_prim, compiler_info->ac->gfx_level >= GFX10_3, bc250_sw_vrs_preserve_at_offset);

      /* frag_depth = gl_FragCoord.z broadcasts to all samples of the fragment shader invocation,
       * so only optimize it away if we know there is only one sample per invocation.
       * Because we don't know if sample shading is used with factor 1.0f, this means
       * we only optimize single sampled shaders.
       */
      if ((gfx_state->lib_flags & VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_OUTPUT_INTERFACE_BIT_EXT) &&
          !gfx_state->dynamic_rasterization_samples && gfx_state->ms.rasterization_samples == 0)
         NIR_PASS(_, stages[MESA_SHADER_FRAGMENT].nir, nir_opt_fragdepth);
   }

   if (stages[MESA_SHADER_VERTEX].nir && !gfx_state->vs.has_prolog)
      NIR_PASS(_, stages[MESA_SHADER_VERTEX].nir, radv_nir_optimize_vs_inputs_to_const, gfx_state);

   radv_foreach_stage (i, active_nir_stages) {
      int64_t stage_start = os_time_get_nano();

      if (i == MESA_SHADER_FRAGMENT && stages[MESA_SHADER_MESH].nir) {
         nir_foreach_shader_in_variable (var, stages[i].nir) {
            /* These variables are implicitly per-primitive when used with mesh->fragment stages
             * and this can't be determined with only the FS.
             * nir_opt_varyings relies on inputs and outputs agreeing on per-primitive.
             */
            if (var->data.location == VARYING_SLOT_PRIMITIVE_ID || var->data.location == VARYING_SLOT_VIEWPORT ||
                var->data.location == VARYING_SLOT_LAYER) {
               const nir_shader *mesh = stages[MESA_SHADER_MESH].nir;
               const uint64_t bit = BITFIELD64_BIT(var->data.location);
               /* BC250 expansion carries these builtins on duplicated vertices. */
               bool expanded_builtin = compiler_info->key.bc250_expand_primitives &&
                                       (mesh->info.outputs_written & bit) &&
                                       !(mesh->info.per_primitive_outputs & bit);
               var->data.per_primitive = !expanded_builtin;
               if (expanded_builtin)
                  var->data.interpolation = INTERP_MODE_FLAT;
            }
         }
      }

      radv_nir_lower_io(stages[i].nir);

      if (i == MESA_SHADER_FRAGMENT && gfx_state->tir_forced_samples) {
         if (stages[i].nir->info.fs.uses_sample_shading ||
             (stages[i].nir->info.outputs_written &
              (BITFIELD64_BIT(FRAG_RESULT_DEPTH) | BITFIELD64_BIT(FRAG_RESULT_STENCIL))))
            return VK_ERROR_FEATURE_NOT_PRESENT;
         radv_tir_lower_fs(stages[i].nir, gfx_state);
      }

      if (i == MESA_SHADER_FRAGMENT && gfx_state->no16_logical16) {
         no16_decision = radv_no16_lower_fs(stages, gfx_state, active_nir_stages, &no16_vs_guard);
         if (no16_decision == RADV_NO16_DRAW_REFUSE)
            return VK_ERROR_FEATURE_NOT_PRESENT;
      }

      /* Lowering interpolated dereferences creates ordinary at-offset/sample
       * barycentrics after the earlier explicit-coordinate pass. Resolve them
       * before shader-info and input ABI selection as well.
       */
      if (i == MESA_SHADER_FRAGMENT)
         NIR_PASS(_, stages[i].nir, radv_nir_lower_fs_barycentric, gfx_state,
                  num_raster_vertices_per_prim, compiler_info->ac->gfx_level >= GFX10_3,
                  bc250_sw_vrs_preserve_at_offset);

      /* Scalarize all I/O, because nir_opt_varyings and nir_opt_vectorize_io expect all I/O to be scalarized.
       * Scalar IO is also required by ac_nir_lower_fs_input_loads.
       */
      if (i == MESA_SHADER_FRAGMENT || !stages[i].key.optimisations_disabled) {
         NIR_PASS(_, stages[i].nir, nir_lower_io_to_scalar, nir_var_shader_in | nir_var_shader_out, NULL, NULL);

         /* Eliminate useless vec->mov copies resulting from scalarization. */
         NIR_PASS(_, stages[i].nir, nir_opt_copy_prop);
         NIR_PASS(_, stages[i].nir, nir_opt_constant_folding);
      }

      stages[i].feedback.duration += os_time_get_nano() - stage_start;
   }

   if (stages[MESA_SHADER_FRAGMENT].nir) {
      /* Inter-shader code motion in nir_opt_varyings only works with FS inputs that are loaded only once,
       * so move all input loads to the entry block, so that CSE can deduplicate them, which increases
       * the likelihood of there being only one load per FS input component.
       *
       * This only moves FS input loads to the end of the entry block.
       */
      NIR_PASS(_, stages[MESA_SHADER_FRAGMENT].nir, nir_opt_move_to_top,
               nir_move_to_entry_block_only | nir_move_to_top_input_loads_simple);

      if ((!num_raster_vertices_per_prim || num_raster_vertices_per_prim == 2) &&
          gfx_state->smooth_lines_may_be_enabled)
         NIR_PASS(_, stages[MESA_SHADER_FRAGMENT].nir, nir_lower_poly_line_smooth, false, RADV_NUM_SMOOTH_AA_SAMPLES);

      if (!gfx_state->ps.color_outputs_need_epilog)
         NIR_PASS(_, stages[MESA_SHADER_FRAGMENT].nir, radv_nir_remap_color_attachment, gfx_state);

      const bool vrs_may_be_enabled =
         gfx_state->vrs_may_be_enabled &&
         !radv_force_disable_vrs(compiler_info, stages[MESA_SHADER_FRAGMENT].nir, gfx_state);
      const bool max_sample_shading =
         gfx_state->ms.max_sample_shading_enable || stages[MESA_SHADER_FRAGMENT].nir->info.fs.uses_sample_shading;

      if (sw_vrs_tier2) {
         bc250_sw_vrs_early_eligible =
            bc250_sw_vrs_early_eligible && (vrs_may_be_enabled || gfx_state->bc250_sw_vrs_lazy) &&
            !radv_force_disable_vrs(compiler_info, stages[MESA_SHADER_FRAGMENT].nir, gfx_state);

         if (bc250_sw_vrs_early_eligible) {
            bc250_sw_vrs_deferred = bc250_sw_vrs_scan_deferred(stages[MESA_SHADER_FRAGMENT].nir);
            bc250_sw_vrs_defer_sample_mask =
               bc250_sw_vrs_deferred.has_sample_mask_in || bc250_sw_vrs_deferred.has_sample_mask_out;
            bc250_sw_vrs_defer_centroid = gfx_state->bc250_sw_vrs_lazy && bc250_sw_vrs_deferred.has_centroid &&
                                          !gfx_state->dynamic_rasterization_samples &&
                                          !gfx_state->ms.rasterization_samples;
            bc250_sw_vrs_preserve_at_offset = bc250_sw_vrs_preserve_at_offset ||
                                              bc250_sw_vrs_deferred.has_at_offset_or_sample;
         } else if (bc250_sw_vrs_preserve_at_offset) {
            NIR_PASS(_, stages[MESA_SHADER_FRAGMENT].nir, radv_nir_lower_fs_barycentric, gfx_state,
                     num_raster_vertices_per_prim, compiler_info->ac->gfx_level >= GFX10_3, false);
            bc250_sw_vrs_preserve_at_offset = false;
         }
      }

      ac_nir_lower_ps_early_options opts = {0};
      opts.msaa_disabled = !gfx_state->dynamic_rasterization_samples && !gfx_state->ms.rasterization_samples;
      opts.vrs_disabled = !vrs_may_be_enabled;
      opts.custom_sample_locations_disabled = !gfx_state->custom_sample_locs_may_be_enabled;
      opts.dynamic_rasterization_samples = gfx_state->dynamic_rasterization_samples;
      opts.sample_shading = max_sample_shading;
      opts.preserve_pixel_centroid_interp = compiler_info->key.d3d_sample_shading_semantics;
      opts.preserve_centroid = bc250_sw_vrs_defer_centroid;
      opts.preserve_barycentric_at_offset = bc250_sw_vrs_preserve_at_offset;
      opts.alpha_func = COMPARE_FUNC_ALWAYS;

      opts.color_mask = 0xffffffff;
      if (!gfx_state->ps.color_outputs_need_epilog) {
         opts.color_mask = gfx_state->ps.epilog.colors_needed;
         if (gfx_state->ps.mrt0_alpha_is_dead)
            opts.color_mask &= ~0x8u;
         opts.color_no_signed_zero = gfx_state->ps.epilog.no_signed_zero;
         opts.kill_z = gfx_state->ps.epilog.ignore_depth_output;
         opts.kill_stencil = gfx_state->ps.epilog.ignore_stencil_output;
         if (bc250_sw_vrs_defer_sample_mask && gfx_state->ps.epilog.lower_1bit_sample_mask_to_discard) {
            bc250_sw_vrs_defer_lower_1bit_sm = true;
         } else {
            opts.lower_1bit_sample_mask_to_discard = gfx_state->ps.epilog.lower_1bit_sample_mask_to_discard;
         }
      }

      /* BD-431: the primitive class before polygon mode, so a triangle drawn as lines or points keeps its face. */
      static_assert(RADV_PS_FRONT_FACE_INPUT == 0 && RADV_PS_FRONT_FACE_FRONT == 1 &&
                    RADV_PS_FRONT_FACE_BACK == -1,
                    "radv_ps_front_face must match ac_nir_lower_ps_early_options::force_front_face");
      const unsigned num_pre_raster_vertices_per_prim =
         radv_get_num_pre_raster_vertices_per_prim(compiler_info->ac->gfx_level, stages, gfx_state);
      opts.force_front_face =
         radv_ps_front_face_select(num_pre_raster_vertices_per_prim, gfx_state->rs.cull_mode);
      opts.has_front_face_select = true;

      NIR_PASS(_, stages[MESA_SHADER_FRAGMENT].nir, ac_nir_lower_ps_early, &opts);

      if (!gfx_state->ps.color_outputs_need_epilog) {
         /* Cleanup after ac_nir_lower_ps_early might have removed outputs. */
         NIR_PASS(_, stages[MESA_SHADER_FRAGMENT].nir, nir_opt_copy_prop);
         NIR_PASS(_, stages[MESA_SHADER_FRAGMENT].nir, nir_opt_dce);
         NIR_PASS(_, stages[MESA_SHADER_FRAGMENT].nir, nir_opt_dead_cf);
      }

      NIR_PASS(_, stages[MESA_SHADER_FRAGMENT].nir, radv_nir_lower_fs_input_attachment);

      NIR_PASS(_, stages[MESA_SHADER_FRAGMENT].nir, nir_opt_copy_prop);
      NIR_PASS(_, stages[MESA_SHADER_FRAGMENT].nir, nir_opt_dce);
      NIR_PASS(_, stages[MESA_SHADER_FRAGMENT].nir, nir_opt_cse);

      /* nir_opt_dce must be run before this pass.
       * On BC-250 software VRS, skip frag_pos lowering here when SW-VRS is active (or will be
       * captured lazily after varying linking) so radv_nir_lower_sw_vrs sees untouched
       * load_frag_coord_xy and load_pixel_coord. Keep the Tier 1 condition exact when
       * sw_vrs_tier2 is false so disabled-switch compiles preserve pass ordering and bytes. */
      const bool skip_early_frag_pos =
         sw_vrs_tier2
            ? bc250_sw_vrs_early_eligible
            : (compiler_info->hw.bc250_sw_vrs && (vrs_may_be_enabled || gfx_state->bc250_sw_vrs_lazy) &&
               !stages[MESA_SHADER_FRAGMENT].nir->info.internal);
      if (skip_early_frag_pos) {
         bc250_sw_vrs_frag_pos_preserved = true;
      } else {
         NIR_PASS(_, stages[MESA_SHADER_FRAGMENT].nir, radv_nir_lower_opt_fs_frag_pos, vrs_may_be_enabled,
                  gfx_state->ms.sample_shading_enable || stages[MESA_SHADER_FRAGMENT].nir->info.fs.uses_sample_shading);
      }

      ac_nir_lower_sample_mask_in_options lower_sample_mask_in_options = {0};

      if (!compiler_info->key.d3d_sample_shading_semantics && max_sample_shading) {
         lower_sample_mask_in_options.behavior = ac_nir_lower_samplemask_sample_shading_max;
      } else if (!compiler_info->key.d3d_sample_shading_semantics && gfx_state->ms.sample_shading_enable) {
         lower_sample_mask_in_options.behavior = ac_nir_lower_samplemask_sample_shading_partial;
         lower_sample_mask_in_options.ps_iter_samples = gfx_state->ms.ps_iter_samples;
      } else if (!vrs_may_be_enabled && !gfx_state->dynamic_rasterization_samples &&
                 gfx_state->ms.rasterization_samples == 0) {
         lower_sample_mask_in_options.behavior = ac_nir_lower_samplemask_1sample_no_vrs;
      } else {
         lower_sample_mask_in_options.behavior = ac_nir_lower_samplemask_unknown_states_no_sample_shading;
      }

      /* Diagnostic raw hardware coverage, including the 8-sample positive control.
       * Default-off; disables the API-visible per-invocation mask adjustment only here.
       * Run with RADV_DEBUG=nocache and a fresh engine shader cache.
       */
      if (!radv_s16f8_probe_mode() && !gfx_state->tir_forced_samples) {
         if (bc250_sw_vrs_defer_sample_mask) {
            bc250_sw_vrs_fast_sm_opts = lower_sample_mask_in_options;
         } else {
            NIR_PASS(_, stages[MESA_SHADER_FRAGMENT].nir, ac_nir_lower_sample_mask_in, &lower_sample_mask_in_options);
         }
      }
   }

   radv_foreach_stage (i, active_nir_stages) {
      if (!radv_is_last_vgt_stage(&stages[i]))
         continue;

      /* Lower mesh shader draw ID to zero prevent app bugs from triggering undefined behaviour. */
      if (i == MESA_SHADER_MESH && stages[i].info.ms.has_task &&
          BITSET_TEST(stages[i].nir->info.system_values_read, SYSTEM_VALUE_DRAW_ID))
         radv_nir_lower_draw_id_to_zero(stages[i].nir);

      if (i != MESA_SHADER_MESH && radv_should_export_multiview(&stages[i]))
         NIR_PASS(_, stages[i].nir, radv_nir_export_multiview);

      uint64_t remove_as_varying = VARYING_BIT_PSIZ | VARYING_BIT_LAYER;
      uint64_t remove_as_sysval = 0;

      /* Remove all varyings when the fragment shader is a noop. */
      if (noop_fs)
         remove_as_varying |= ~0ull;

      /* Remove PSIZ from shaders when it's not needed.
       * This is typically produced by translation layers like Zink or d3d9 DXVK.
       */
      if (num_raster_vertices_per_prim > 1)
         remove_as_sysval |= VARYING_BIT_PSIZ;

      if (gfx_state->rs.rasterizer_discard) {
         remove_as_sysval |= ~0ull;
         remove_as_varying |= ~0ull;
      }

      NIR_PASS(_, stages[i].nir, nir_remove_outputs, MESA_SHADER_FRAGMENT, remove_as_varying, remove_as_sysval);
      break;
   }

   radv_foreach_stage (i, active_nir_stages) {
      int64_t stage_start = os_time_get_nano();

      ac_nir_lower_indirect_derefs_early(stages[i].nir);
      NIR_PASS(_, stages[i].nir, nir_lower_vars_to_ssa);

      radv_optimize_nir(stages[i].nir, stages[i].key.optimisations_disabled);

      stages[i].feedback.duration += os_time_get_nano() - stage_start;
   }

   /* Optimize varyings on lowered shader I/O (more efficient than optimizing I/O derefs). */
   radv_graphics_shaders_link_varyings(stages, compiler_info->ac->gfx_level, gfx_state);
   if (stages[MESA_SHADER_MESH].nir && stages[MESA_SHADER_MESH].bc250_pp_direct && stages[MESA_SHADER_FRAGMENT].nir)
      radv_bc250_pp_direct_fs_inputs(stages[MESA_SHADER_FRAGMENT].nir);

   VkResult bary_result = radv_bc250_link_bary_rotation(compiler_info, stages, gfx_state);
   if (bary_result != VK_SUCCESS)
      return bary_result;

   /* Optimize constant clip/cull distance after linking to operate on scalar io in the last
    * pre raster stage.
    */
   radv_foreach_stage (
      i, active_nir_stages &
            (VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT | VK_SHADER_STAGE_GEOMETRY_BIT)) {
      if (stages[i].key.optimisations_disabled)
         continue;

      int64_t stage_start = os_time_get_nano();

      NIR_PASS(_, stages[i].nir, nir_opt_clip_cull_const);

      stages[i].feedback.duration += os_time_get_nano() - stage_start;
   }

   radv_foreach_stage (i, active_nir_stages) {
      int64_t stage_start = os_time_get_nano();

      /* Indirect lowering must be called after the radv_optimize_nir() loop
       * has been called at least once. Otherwise indirect lowering can
       * bloat the instruction count of the loop and cause it to be
       * considered too large for unrolling.
       *
       * We want to do this as late as possible because scratch access isn't
       * very optimizable. We lower smaller arrays to SSA earlier with
       * ac_nir_lower_indirect_derefs_early, because that can actually enable
       * optimizations.
       */
      bool indirect_derefs_lowered = false;
      NIR_PASS(indirect_derefs_lowered, stages[i].nir, ac_nir_lower_indirect_derefs);
      NIR_PASS(_, stages[i].nir, nir_lower_vars_to_ssa);
      if (indirect_derefs_lowered && !stages[i].key.optimisations_disabled)
         radv_optimize_nir(stages[i].nir, false);

      stages[i].feedback.duration += os_time_get_nano() - stage_start;
   }

   /* In linked compiles with VRS statically disabled, strip PrimitiveShadingRateKHR before
    * routing so 32-PARAM layouts succeed and PACKED_FLAT32 never rewrites a dead rate store. */
   if (compiler_info->bc250x.sw_vrs_tier2 && stages[MESA_SHADER_FRAGMENT].nir &&
       !gfx_state->vrs_may_be_enabled && !gfx_state->bc250_sw_vrs_lazy) {
      radv_foreach_stage (i, active_nir_stages) {
         if (!radv_is_last_vgt_stage(&stages[i]) || stages[i].stage == MESA_SHADER_MESH)
            continue;
         if (stages[i].nir->info.outputs_written & VARYING_BIT_PRIMITIVE_SHADING_RATE) {
            NIR_PASS(_, stages[i].nir, nir_remove_outputs, MESA_SHADER_FRAGMENT,
                     VARYING_BIT_PRIMITIVE_SHADING_RATE, VARYING_BIT_PRIMITIVE_SHADING_RATE);
            nir_shader_gather_info(stages[i].nir, nir_shader_get_entrypoint(stages[i].nir));
         }
         break;
      }
   }

   VkResult psr_result = radv_bc250_route_primitive_shading_rate(compiler_info, stages, gfx_state, active_nir_stages);
   if (psr_result != VK_SUCCESS)
      return psr_result;

   if (bc250_sw_vrs_frag_pos_preserved && stages[MESA_SHADER_FRAGMENT].nir) {
      const bool sw_vrs_eligible =
         !radv_force_disable_vrs(compiler_info, stages[MESA_SHADER_FRAGMENT].nir, gfx_state);
      bool lowered_sw_vrs = false;

      if (gfx_state->vrs_may_be_enabled && sw_vrs_eligible) {
         const uint16_t rate_route = sw_vrs_tier2 ? stages[MESA_SHADER_FRAGMENT].bc250_psr_route : RADV_RATE_NONE;
         bool sw_vrs_progress = false;
         NIR_PASS(sw_vrs_progress, stages[MESA_SHADER_FRAGMENT].nir, radv_nir_lower_sw_vrs,
                  sw_vrs_tier2, rate_route, bc250_sw_vrs_defer_lower_1bit_sm);
         if (sw_vrs_progress) {
            lowered_sw_vrs = true;
            if (bc250_sw_vrs_defer_sample_mask && bc250_sw_vrs_deferred.has_sample_mask_in)
               bc250_lower_sw_vrs_sample_mask_in(stages[MESA_SHADER_FRAGMENT].nir, gfx_state);
            NIR_PASS(_, stages[MESA_SHADER_FRAGMENT].nir, nir_lower_vars_to_ssa);
            NIR_PASS(_, stages[MESA_SHADER_FRAGMENT].nir, nir_opt_dce);
            nir_shader_gather_info(stages[MESA_SHADER_FRAGMENT].nir,
                                   nir_shader_get_entrypoint(stages[MESA_SHADER_FRAGMENT].nir));
         }
      } else if (gfx_state->bc250_sw_vrs_lazy && sw_vrs_eligible) {
         struct blob blob;
         blob_init(&blob);
         nir_serialize(&blob, stages[MESA_SHADER_FRAGMENT].nir, true);
         blob_finish_get_buffer(&blob, &stages[MESA_SHADER_FRAGMENT].bc250_sw_vrs_nir,
                                &stages[MESA_SHADER_FRAGMENT].bc250_sw_vrs_nir_size);
      }

      const bool run_late_cleanup =
         sw_vrs_tier2 ? !lowered_sw_vrs : (!(gfx_state->vrs_may_be_enabled && sw_vrs_eligible) && gfx_state->bc250_sw_vrs_lazy);
      if (run_late_cleanup) {
         bool deferred_progress = false;
         if (bc250_sw_vrs_defer_sample_mask) {
            if (bc250_sw_vrs_defer_lower_1bit_sm && bc250_sw_vrs_deferred.has_sample_mask_out)
               NIR_PASS(deferred_progress, stages[MESA_SHADER_FRAGMENT].nir, bc250_lower_1bit_sample_mask_to_discard);
            if (bc250_sw_vrs_deferred.has_sample_mask_in && !radv_s16f8_probe_mode() && !gfx_state->tir_forced_samples)
               NIR_PASS(deferred_progress, stages[MESA_SHADER_FRAGMENT].nir, ac_nir_lower_sample_mask_in,
                        &bc250_sw_vrs_fast_sm_opts);
         }
         if (bc250_sw_vrs_defer_centroid)
            NIR_PASS(deferred_progress, stages[MESA_SHADER_FRAGMENT].nir, bc250_lower_deferred_centroid_to_pixel);
         if (bc250_sw_vrs_preserve_at_offset) {
            NIR_PASS(deferred_progress, stages[MESA_SHADER_FRAGMENT].nir, radv_nir_lower_fs_barycentric, gfx_state,
                     num_raster_vertices_per_prim, compiler_info->ac->gfx_level >= GFX10_3, false);
            NIR_PASS(deferred_progress, stages[MESA_SHADER_FRAGMENT].nir, bc250_lower_deferred_at_offset_nopersp);
         }

         bool frag_pos_progress = false;
         NIR_PASS(frag_pos_progress, stages[MESA_SHADER_FRAGMENT].nir, radv_nir_lower_opt_fs_frag_pos, false,
                  gfx_state->ms.sample_shading_enable || stages[MESA_SHADER_FRAGMENT].nir->info.fs.uses_sample_shading);
         if (frag_pos_progress || deferred_progress) {
            NIR_PASS(_, stages[MESA_SHADER_FRAGMENT].nir, nir_opt_copy_prop);
            NIR_PASS(_, stages[MESA_SHADER_FRAGMENT].nir, nir_opt_dce);
            NIR_PASS(_, stages[MESA_SHADER_FRAGMENT].nir, nir_opt_cse);
            nir_shader_gather_info(stages[MESA_SHADER_FRAGMENT].nir,
                                   nir_shader_get_entrypoint(stages[MESA_SHADER_FRAGMENT].nir));
         }
      }
   }

   radv_fill_shader_info(compiler_info, gfx_state, stages, active_nir_stages);
   /* radv_no16_lower_fs selected the route of this shader or failed the compile. */
   if (gfx_state->no16_logical16 && stages[MESA_SHADER_FRAGMENT].nir)
      stages[MESA_SHADER_FRAGMENT].info.ps.no16 = no16_decision;
   if (gfx_state->tir_forced_samples && stages[MESA_SHADER_FRAGMENT].nir) {
      stages[MESA_SHADER_FRAGMENT].info.ps.tir_forced_samples = gfx_state->tir_forced_samples;
      stages[MESA_SHADER_FRAGMENT].info.ps.tir_dynamic_output = gfx_state->tir_dynamic_output;
      stages[MESA_SHADER_FRAGMENT].info.ps.tir_output_samples = gfx_state->tir_output_samples;
      stages[MESA_SHADER_FRAGMENT].info.ps.tir_output_mask = gfx_state->tir_output_mask;
      stages[MESA_SHADER_FRAGMENT].info.ps.force_disable_vrs = true;
   }
   if (no16_vs_guard) {
      /* The pass guard needs the NGG state SGPR (radv_shader_args.c). */
      if (!stages[MESA_SHADER_VERTEX].info.is_ngg)
         return VK_ERROR_FEATURE_NOT_PRESENT;
      stages[MESA_SHADER_VERTEX].info.vs.no16_guard = true;
   }

   /* Remove the primitive shading rate output if VRS flat shading overrides it. */
   radv_foreach_stage (i, active_nir_stages) {
      if (!radv_is_last_vgt_stage(&stages[i]))
         continue;

      struct radv_shader_stage *fs_stage = &stages[MESA_SHADER_FRAGMENT];

      /* RADV_BC250_VRS_NOOP strips the output right after spirv_to_nir (radv_nir_bc250_vrs_noop);
       * this is only a backstop for NIR that did not come from there. Under Tier 2 SW-VRS, do not
       * strip PSR on fast_fs->allow_flat_shading because the lazy SW-VRS FS may still execute. */
      const bool strip_for_flat_shading =
         fs_stage->info.ps.allow_flat_shading &&
         !(compiler_info->bc250x.sw_vrs_tier2 && (gfx_state->vrs_may_be_enabled || gfx_state->bc250_sw_vrs_lazy));
      if (fs_stage->nir && (strip_for_flat_shading || fs_stage->info.ps.force_disable_vrs ||
                            compiler_info->hw.bc250_vrs_noop)) {
         stages[i].info.force_vrs_per_vertex = false;

         if (stages[i].info.outinfo.writes_primitive_shading_rate ||
             stages[i].info.outinfo.writes_primitive_shading_rate_per_primitive) {
            NIR_PASS(_, stages[i].nir, nir_remove_outputs, MESA_SHADER_FRAGMENT,
                     compiler_info->bc250x.sw_vrs_tier2 ? VARYING_BIT_PRIMITIVE_SHADING_RATE : 0,
                     VARYING_BIT_PRIMITIVE_SHADING_RATE);

            stages[i].info.outinfo.writes_primitive_shading_rate = false;
            stages[i].info.outinfo.writes_primitive_shading_rate_per_primitive = false;
            stages[i].info.outinfo.bc250_psr_route = RADV_RATE_NONE;
            stages[i].info.outinfo.vs_output_param_offset[VARYING_SLOT_PRIMITIVE_SHADING_RATE] =
               AC_EXP_PARAM_UNDEFINED;
            stages[i].nir->info.outputs_written &= ~VARYING_BIT_PRIMITIVE_SHADING_RATE;
            stages[i].nir->info.per_primitive_outputs &= ~VARYING_BIT_PRIMITIVE_SHADING_RATE;
         }
      } else if (fs_stage->nir && fs_stage->info.ps.disallow_force_vrs_per_vertex &&
                 stages[i].info.force_vrs_per_vertex) {
         stages[i].info.force_vrs_per_vertex = false;
         stages[i].info.outinfo.writes_primitive_shading_rate = false;

         assert(!(stages[i].nir->info.outputs_written & ~stages[i].nir->info.per_primitive_outputs &
                  VARYING_BIT_PRIMITIVE_SHADING_RATE));
      }
      break;
   }

   radv_declare_graphics_shaders_args(compiler_info, stages, gfx_state, active_nir_stages, debug);

   radv_foreach_stage (i, active_nir_stages) {
      int64_t stage_start = os_time_get_nano();

      radv_postprocess_nir(compiler_info, gfx_state, &stages[i]);

      stages[i].feedback.duration += os_time_get_nano() - stage_start;
   }

   /* BC250: expanded Mesh shaders stage up to 28 KiB in LDS by default and only
    * admit RING_MS_SCRATCH when the LDS fit retry explicitly enables VRAM staging
    * (bc250_fit_allow_scratch) and the combined scratch entry fits within
    * AC_MESH_SCRATCH_ENTRY_BYTES. Merged subgroups (bc250_merge_k > 1) never use
    * the scratch ring.
    */
   if (stages[MESA_SHADER_MESH].nir && stages[MESA_SHADER_MESH].bc250_scratch_overflow) {
      if (BC250_GETENV(BC250_TRACE_COMPILE))
         fprintf(stderr, "BC250 expanded Mesh rejected: scratch ring entry exceeded %u bytes\n",
                 AC_MESH_SCRATCH_ENTRY_BYTES);
      stages[MESA_SHADER_MESH].bc250_lds_refused = true;
      return VK_ERROR_FEATURE_NOT_PRESENT;
   }
   if (stages[MESA_SHADER_MESH].nir &&
       stages[MESA_SHADER_MESH].info.ms.needs_ms_scratch_ring &&
       (stages[MESA_SHADER_MESH].bc250_merge_k > 1 ||
        (stages[MESA_SHADER_MESH].bc250_expanded && !stages[MESA_SHADER_MESH].bc250_fit_allow_scratch))) {
      if (BC250_GETENV(BC250_TRACE_COMPILE))
         fprintf(stderr, "BC250 expanded Mesh rejected: output storage would spill to the Mesh scratch ring\n");
      stages[MESA_SHADER_MESH].bc250_lds_refused = stages[MESA_SHADER_MESH].bc250_expanded;
      return VK_ERROR_FEATURE_NOT_PRESENT;
   }

   /* BC250 Mesh position exports (radv_bc250_mesh_pos_export_refusal): the lowered shader must
    * export exactly the position vectors SPI_SHADER_POS_FORMAT declares, and clip/cull distance
    * vectors (POS1/POS2) are refused until the hardware gates pass (RADV_BC250_MESH_ALLOW_POS1). */
   if (stages[MESA_SHADER_MESH].nir && compiler_info->key.bc250_native_mesh) {
      const char *refusal = radv_bc250_mesh_pos_export_refusal(compiler_info, stages[MESA_SHADER_MESH].nir,
                                                              &stages[MESA_SHADER_MESH].info);
      if (refusal) {
         fprintf(stderr, "BC250 Mesh pipeline refused: %s\n", refusal);
         return VK_ERROR_FEATURE_NOT_PRESENT;
      }
   }

   if (stages[MESA_SHADER_VERTEX].nir || stages[MESA_SHADER_TESS_EVAL].nir) {
      struct radv_shader_stage *es_stage =
         stages[MESA_SHADER_TESS_EVAL].nir ? &stages[MESA_SHADER_TESS_EVAL] : &stages[MESA_SHADER_VERTEX];
      struct radv_shader_stage *gs_stage = stages[MESA_SHADER_GEOMETRY].nir ? &stages[MESA_SHADER_GEOMETRY] : NULL;
      struct radv_shader_stage *stage = gs_stage ? gs_stage : es_stage;

      if ((gs_stage ? gs_stage : es_stage)->info.is_ngg) {
         gfx10_get_ngg_info(compiler_info, &es_stage->info, gs_stage ? &gs_stage->info : NULL, &stage->info.ngg_info);
         stage->info.nir_shared_size = stage->info.ngg_info.lds_size;
      }
   }

   if (stages[MESA_SHADER_GEOMETRY].nir && !stages[MESA_SHADER_GEOMETRY].info.is_ngg)
      radv_get_legacy_gs_info(compiler_info, NULL, &stages[MESA_SHADER_GEOMETRY].info);

   /* Compile NIR shaders to AMD assembly. */
   return radv_graphics_shaders_nir_to_asm(compiler_info, stages, gfx_state, active_nir_stages, debug, binaries,
                                           gs_copy_debug, gs_copy_binary);
}

VkResult
radv_graphics_shaders_create(struct radv_device *device, struct vk_pipeline_cache *cache,
                             struct radv_shader_stage *stages, const struct radv_graphics_state_key *gfx_state,
                             bool skip_cache, bool noop_fs, bool retain_shaders, struct radv_shader **shaders,
                             struct radv_shader **gs_copy_shader)
{
   struct radv_shader_binary *binaries[MESA_VULKAN_SHADER_STAGES] = {NULL};
   struct radv_shader_debug_info debug[MESA_VULKAN_SHADER_STAGES] = {0};
   struct radv_shader_binary *gs_copy_binary = NULL;
   struct radv_shader_debug_info gs_copy_debug = {0};

   VkResult result = radv_graphics_shaders_compile(&device->compiler_info, stages, gfx_state, noop_fs, retain_shaders,
                                                   debug, binaries, &gs_copy_debug, &gs_copy_binary);

   for (uint32_t i = 0; i < MESA_VULKAN_SHADER_STAGES; i++) {
      if (!binaries[i])
         continue;

      if (result == VK_SUCCESS) {
         shaders[i] = radv_shader_create(device, cache, binaries[i], skip_cache, &debug[i]);
         if (!shaders[i]) {
            /* The shader could not be uploaded, most often because the video memory the shader
             * arena needs is not there. The caller must fail; the pipeline state setup reads the
             * shaders without a null check (session 486). */
            result = VK_ERROR_OUT_OF_DEVICE_MEMORY;
         }
      }
      free(binaries[i]);
   }

   if (gs_copy_binary) {
      if (result == VK_SUCCESS) {
         *gs_copy_shader = radv_shader_create(device, cache, gs_copy_binary, skip_cache, &gs_copy_debug);
         if (!*gs_copy_shader)
            result = VK_ERROR_OUT_OF_DEVICE_MEMORY;
      }
      free(gs_copy_binary);
   }

   return result;
}

struct radv_shader_binary *
radv_compile_bc250_sw_vrs_fs_binary(const struct radv_compiler_info *compiler_info,
                                    const struct radv_bc250_sw_vrs_compile_input *input,
                                    struct radv_shader_debug_info *debug, bool *declined_benign)
{
   if (declined_benign)
      *declined_benign = false;
   if (!compiler_info->hw.bc250_sw_vrs || !input || !input->serialized_nir || !input->serialized_nir_size)
      return NULL;
   if (input->rate_route != RADV_RATE_NONE &&
       (!compiler_info->bc250x.sw_vrs_tier2 || input->rate_route >= RADV_RATE_LIMIT))
      return NULL;
   if (input->fixed_rate &&
       (!compiler_info->bc250x.sw_vrs_tier2 || input->rate_route != RADV_RATE_NONE || input->fixed_rate > 3))
      return NULL;

   struct blob_reader reader;
   blob_reader_init(&reader, input->serialized_nir, input->serialized_nir_size);
   nir_shader *nir = nir_deserialize(NULL, &compiler_info->nir_options[MESA_SHADER_FRAGMENT], &reader);
   if (!nir || reader.overrun) {
      ralloc_free(nir);
      return NULL;
   }

   struct radv_graphics_state_key gfx_state = input->gfx_state;
   gfx_state.vrs_may_be_enabled = true;
   gfx_state.bc250_sw_vrs_lazy = false;

   if (radv_force_disable_vrs(compiler_info, nir, &gfx_state)) {
      if (declined_benign)
         *declined_benign = true;
      ralloc_free(nir);
      return NULL;
   }

   const bool sw_vrs_tier2 = compiler_info->bc250x.sw_vrs_tier2;
   const struct bc250_sw_vrs_deferred deferred =
      sw_vrs_tier2 ? bc250_sw_vrs_scan_deferred(nir) : (struct bc250_sw_vrs_deferred){0};
   const bool lower_1bit_sm =
      sw_vrs_tier2 && !gfx_state.ps.color_outputs_need_epilog && gfx_state.ps.epilog.lower_1bit_sample_mask_to_discard;

   bool sw_vrs_progress = false;
   if (input->fixed_rate) {
      NIR_PASS(sw_vrs_progress, nir, radv_nir_lower_sw_vrs_fixed, input->fixed_rate, lower_1bit_sm);
   } else {
      NIR_PASS(sw_vrs_progress, nir, radv_nir_lower_sw_vrs, sw_vrs_tier2, input->rate_route, lower_1bit_sm);
   }
   if (!sw_vrs_progress) {
      if (declined_benign)
         *declined_benign = true;
      ralloc_free(nir);
      return NULL;
   }
   if (sw_vrs_tier2 && deferred.has_sample_mask_in)
      bc250_lower_sw_vrs_sample_mask_in(nir, &gfx_state);
   NIR_PASS(_, nir, nir_lower_vars_to_ssa);
   NIR_PASS(_, nir, nir_opt_dce);
   nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));

   struct radv_shader_stage stage;
   memset(&stage, 0, sizeof(stage));
   stage.stage = MESA_SHADER_FRAGMENT;
   stage.next_stage = MESA_SHADER_NONE;
   stage.nir = nir;
   stage.key = input->stage_key;
   stage.layout = input->layout;
   stage.layout.mapping = NULL;
   stage.bc250_psr_route = input->rate_route;
   memcpy(stage.shader_blake3, input->shader_blake3, sizeof(stage.shader_blake3));

   radv_nir_shader_info_init(MESA_SHADER_FRAGMENT, MESA_SHADER_NONE, &stage.info);
   NIR_PASS(_, stage.nir, ac_nir_assign_fs_input_locations);
   radv_nir_shader_info_pass(compiler_info, stage.nir, &stage.layout, &stage.key, &gfx_state, false, &stage.info);
   if (stage.info.ps.num_inputs > 32) {
      ralloc_free(stage.nir);
      return NULL;
   }
   stage.info.ps.bc250_psr_route = input->rate_route;
   stage.info.ps.bc250_fixed_rate = input->fixed_rate;
   radv_declare_shader_args(compiler_info, &gfx_state, &stage, MESA_SHADER_NONE, debug);
   stage.info.user_sgprs_locs = stage.args.user_sgprs_locs;
   stage.info.inline_push_constant_mask = stage.args.ac.inline_push_const_mask;

   radv_postprocess_nir(compiler_info, &gfx_state, &stage);

   struct radv_shader_binary *binary = radv_shader_nir_to_asm(compiler_info, &stage, &stage.nir, 1, &gfx_state);
   ralloc_free(stage.nir);
   return binary;
}

struct radv_create_bc250_sw_vrs_fs_stack_args {
   struct radv_device *device;
   const struct radv_bc250_sw_vrs_compile_input *input;
   bool *declined_benign;
   struct radv_shader *result;
};

static ATTRIBUTE_NOINLINE struct radv_shader *
radv_create_bc250_sw_vrs_fs_on_stack(struct radv_device *device,
                                     const struct radv_bc250_sw_vrs_compile_input *input, bool *declined_benign)
{
   struct radv_shader_debug_info debug = {0};
   struct radv_shader_binary *binary =
      radv_compile_bc250_sw_vrs_fs_binary(&device->compiler_info, input, &debug, declined_benign);
   if (!binary)
      return NULL;

   struct radv_shader *shader = radv_shader_create(device, NULL, binary, false, &debug);
   free(binary);
   return shader;
}

static void
radv_create_bc250_sw_vrs_fs_stack_call(void *data)
{
   struct radv_create_bc250_sw_vrs_fs_stack_args *args = data;
   args->result = radv_create_bc250_sw_vrs_fs_on_stack(args->device, args->input, args->declined_benign);
}

struct radv_shader *
radv_create_bc250_sw_vrs_fs(struct radv_device *device, const struct radv_bc250_sw_vrs_compile_input *input,
                            bool *declined_benign)
{
   if (declined_benign)
      *declined_benign = false;
   struct radv_create_bc250_sw_vrs_fs_stack_args args = {
      .device = device,
      .input = input,
      .declined_benign = declined_benign,
   };
   if (!util_call_on_compile_stack("radv_create_bc250_sw_vrs_fs", radv_create_bc250_sw_vrs_fs_stack_call, &args))
      return NULL;
   return args.result;
}

struct radv_vgt_shader_key
radv_get_vgt_shader_key(const struct radv_device *device, struct radv_shader **shaders,
                        const struct radv_shader *gs_copy_shader)
{
   uint8_t hs_size = 64, gs_size = 64, vs_size = 64;
   struct radv_shader *last_vgt_shader = NULL;
   struct radv_vgt_shader_key key;

   memset(&key, 0, sizeof(key));

   if (shaders[MESA_SHADER_GEOMETRY]) {
      last_vgt_shader = shaders[MESA_SHADER_GEOMETRY];
   } else if (shaders[MESA_SHADER_TESS_EVAL]) {
      last_vgt_shader = shaders[MESA_SHADER_TESS_EVAL];
   } else if (shaders[MESA_SHADER_VERTEX]) {
      last_vgt_shader = shaders[MESA_SHADER_VERTEX];
   } else {
      assert(shaders[MESA_SHADER_MESH]);
      last_vgt_shader = shaders[MESA_SHADER_MESH];
   }

   vs_size = gs_size = last_vgt_shader->info.wave_size;
   if (gs_copy_shader)
      vs_size = gs_copy_shader->info.wave_size;

   if (shaders[MESA_SHADER_TESS_CTRL])
      hs_size = shaders[MESA_SHADER_TESS_CTRL]->info.wave_size;

   key.tess = !!shaders[MESA_SHADER_TESS_CTRL];
   key.gs = !!shaders[MESA_SHADER_GEOMETRY];
   key.mesh = !!shaders[MESA_SHADER_MESH];
   key.bc250_fl0 = shaders[MESA_SHADER_MESH] && shaders[MESA_SHADER_MESH]->info.ms.bc250_fl0;
   if (last_vgt_shader->info.is_ngg) {
      key.ngg = 1;
      key.ngg_passthrough = last_vgt_shader->info.is_ngg_passthrough;
      key.ngg_wave_id_en = last_vgt_shader->info.ngg_wave_id_en;
   }

   key.hs_wave32 = hs_size == 32;
   key.vs_wave32 = vs_size == 32;
   key.gs_wave32 = gs_size == 32;

   return key;
}

bool
radv_needs_null_export_workaround(const struct radv_device *device, const struct radv_shader *ps,
                                  const struct radv_shader_part *ps_epilog, unsigned custom_blend_mode)
{
   const struct radv_physical_device *pdev = radv_device_physical(device);
   const enum amd_gfx_level gfx_level = pdev->info.gfx_level;

   if (!ps)
      return false;

   /* Ensure that some export memory is always allocated, for two reasons:
    *
    * 1) Correctness: The hardware ignores the EXEC mask if no export
    *    memory is allocated, so KILL and alpha test do not work correctly
    *    without this.
    * 2) Performance: Every shader needs at least a NULL export, even when
    *    it writes no color/depth output. The NULL export instruction
    *    stalls without this setting.
    *
    * Don't add this to CB_SHADER_MASK.
    *
    * GFX10 supports pixel shaders without exports by setting both the
    * color and Z formats to SPI_SHADER_ZERO. The hw will skip export
    * instructions if any are present.
    *
    * GFX11 requires one color output, otherwise the DCC decompression does nothing.
    *
    * Primitive Ordered Pixel Shading also requires an export, otherwise interlocking doesn't work
    * correctly before GFX11, and a hang happens on GFX11.
    *
    * fbfetch Z/S reads via input attachments expect pre-depth values (late-Z) to be returned but
    * Z_ORDER has no effect without any exports.
    */
   const uint32_t z_format = ps_epilog ? ps_epilog->spi_shader_z_format : ps->regs.ps.spi_shader_z_format;
   const bool can_discard =
      ps->info.ps.can_discard || (ps_epilog && ps_epilog->key.ps.lower_1bit_sample_mask_to_discard);

   return (gfx_level <= GFX9 || can_discard || ps->info.ps.pops || ps->info.ps.uses_fbfetch_output ||
           (custom_blend_mode == V_028808_CB_DCC_DECOMPRESS_GFX11 && gfx_level >= GFX11)) &&
          !z_format;
}

/* Keep this wrapper small: even the implementation's prologue must run on
 * the compiler stack, including linked stages and lazy shader variants. */
struct radv_create_vs_prolog_stack_args {
   struct radv_device *device;
   const struct radv_vs_prolog_key *key;
   struct radv_shader_part *result;
};

static ATTRIBUTE_NOINLINE struct radv_shader_part *
radv_create_vs_prolog_on_stack(struct radv_device *device, const struct radv_vs_prolog_key *key);

static void
radv_create_vs_prolog_stack_call(void *data)
{
   struct radv_create_vs_prolog_stack_args *args = data;
   args->result = radv_create_vs_prolog_on_stack(args->device, args->key);
}

struct radv_shader_part *
radv_create_vs_prolog(struct radv_device *device, const struct radv_vs_prolog_key *key)
{
   struct radv_create_vs_prolog_stack_args args = {
      .device = device,
      .key = key,
   };
   if (!util_call_on_compile_stack("radv_create_vs_prolog", radv_create_vs_prolog_stack_call, &args)) {
      return NULL;
   }
   return args.result;
}

static ATTRIBUTE_NOINLINE struct radv_shader_part *
radv_create_vs_prolog_on_stack(struct radv_device *device, const struct radv_vs_prolog_key *key)
{
   const struct radv_compiler_info *compiler_info = &device->compiler_info;
   const struct radv_physical_device *pdev = radv_device_physical(device);
   const struct radv_instance *instance = radv_physical_device_instance(pdev);
   bool dump_shader = RADV_DEBUG(instance, DUMP_PROLOGS);
   bool keep_shader_info = radv_device_fault_detection_enabled(device);

   struct radv_shader_part *prolog;

   struct radv_shader_stage stage = {0};
   stage.stage = key->next_stage;
   stage.info.stage = MESA_SHADER_VERTEX;
   stage.info.wave_size = key->wave32 ? 32 : 64;
   stage.info.vs.needs_instance_id = true;
   stage.info.vs.needs_base_instance = true;
   stage.info.vs.use_per_attribute_vb_descs = true;
   stage.info.vs.vb_desc_usage_mask = BITFIELD_MASK(key->num_attributes);
   stage.info.vs.has_prolog = true;
   stage.info.vs.as_ls = key->as_ls;
   stage.info.is_ngg = key->is_ngg;

   struct radv_graphics_state_key gfx_state = {0};

   radv_declare_shader_args(compiler_info, &gfx_state, &stage,
                            key->next_stage != MESA_SHADER_VERTEX ? MESA_SHADER_VERTEX : MESA_SHADER_NONE, NULL);

   stage.info.user_sgprs_locs = stage.args.user_sgprs_locs;
   stage.info.inline_push_constant_mask = stage.args.ac.inline_push_const_mask;

#if AMD_LLVM_AVAILABLE
   if (dump_shader || keep_shader_info)
      ac_init_llvm_once();
#endif

   struct radv_shader_part_binary *binary = NULL;
   struct radv_shader_stage_key stage_key = {0};
   struct aco_shader_info ac_info;
   struct aco_vs_prolog_info ac_prolog_info;
   struct aco_compiler_options ac_opts;
   stage_key.keep_executable_info = keep_shader_info;
   radv_aco_convert_shader_info(&ac_info, &stage.info, &stage.args, compiler_info);
   radv_aco_fill_compiler_options(&ac_opts, compiler_info, &stage_key, &gfx_state, false, dump_shader);
   radv_aco_convert_vs_prolog_key(&ac_prolog_info, key, &stage.args);
   aco_compile_vs_prolog(&ac_opts, &ac_info, &ac_prolog_info, &stage.args.ac, &radv_aco_build_shader_part,
                         (void **)&binary);

   prolog = radv_shader_part_create(device, binary, stage.info.wave_size);
   if (!prolog)
      goto fail;

   prolog->key.vs = *key;
   prolog->nontrivial_divisors = key->nontrivial_divisors;

   if (device->sqtt.bo)
      radv_sqtt_register_shader_part(device, prolog, binary, stage.info.wave_size, MESA_SHADER_VERTEX);

   if (dump_shader) {
      fprintf(stderr, "Vertex prolog");
      fprintf(stderr, "\ndisasm:\n%s\n", prolog->disasm_string);
   }

   free(binary);

   return prolog;

fail:
   free(binary);
   return NULL;
}

/* Keep this wrapper small: even the implementation's prologue must run on
 * the compiler stack, including linked stages and lazy shader variants. */
struct radv_create_ps_epilog_stack_args {
   struct radv_device *device;
   const struct radv_ps_epilog_key *key;
   struct radv_shader_part_binary **binary_out;
   struct radv_shader_part *result;
};

static ATTRIBUTE_NOINLINE struct radv_shader_part *
radv_create_ps_epilog_on_stack(struct radv_device *device, const struct radv_ps_epilog_key *key,
                               struct radv_shader_part_binary **binary_out);

static void
radv_create_ps_epilog_stack_call(void *data)
{
   struct radv_create_ps_epilog_stack_args *args = data;
   args->result = radv_create_ps_epilog_on_stack(args->device, args->key, args->binary_out);
}

struct radv_shader_part *
radv_create_ps_epilog(struct radv_device *device, const struct radv_ps_epilog_key *key,
                      struct radv_shader_part_binary **binary_out)
{
   struct radv_create_ps_epilog_stack_args args = {
      .device = device,
      .key = key,
      .binary_out = binary_out,
   };
   if (!util_call_on_compile_stack("radv_create_ps_epilog", radv_create_ps_epilog_stack_call, &args)) {
      return NULL;
   }
   return args.result;
}

static ATTRIBUTE_NOINLINE struct radv_shader_part *
radv_create_ps_epilog_on_stack(struct radv_device *device, const struct radv_ps_epilog_key *key,
                               struct radv_shader_part_binary **binary_out)
{
   const struct radv_compiler_info *compiler_info = &device->compiler_info;
   const struct radv_physical_device *pdev = radv_device_physical(device);
   const struct radv_instance *instance = radv_physical_device_instance(pdev);
   bool dump_shader = RADV_DEBUG(instance, DUMP_EPILOGS);
   bool keep_shader_info = radv_device_fault_detection_enabled(device);

   struct radv_shader_part *epilog;
   struct radv_shader_args args = {0};

   struct radv_shader_info info = {0};
   info.stage = MESA_SHADER_FRAGMENT;
   info.wave_size = key->wave32 ? 32 : 64;
   info.workgroup_size = 64;

   radv_declare_ps_epilog_args(compiler_info, key, &args);

#if AMD_LLVM_AVAILABLE
   if (dump_shader || keep_shader_info)
      ac_init_llvm_once();
#endif

   struct radv_shader_part_binary *binary = NULL;
   struct radv_shader_stage_key stage_key = {0};
   struct aco_shader_info ac_info;
   struct aco_ps_epilog_info ac_epilog_info = {0};
   struct aco_compiler_options ac_opts;
   stage_key.keep_executable_info = keep_shader_info;
   radv_aco_convert_shader_info(&ac_info, &info, &args, compiler_info);
   radv_aco_fill_compiler_options(&ac_opts, compiler_info, &stage_key, NULL, false, dump_shader);
   radv_aco_convert_ps_epilog_key(&ac_epilog_info, key, &args);
   aco_compile_ps_epilog(&ac_opts, &ac_info, &ac_epilog_info, &args.ac, &radv_aco_build_shader_part, (void **)&binary);

   binary->info.spi_shader_col_format = key->spi_shader_col_format;
   binary->info.cb_shader_mask = ac_get_cb_shader_mask(key->spi_shader_col_format);
   binary->info.db_shader_control =
      S_02880C_Z_EXPORT_ENABLE(key->has_depth_output && !key->ignore_depth_output) |
      S_02880C_STENCIL_TEST_VAL_EXPORT_ENABLE(key->has_stencil_output && !key->ignore_stencil_output) |
      S_02880C_MASK_EXPORT_ENABLE(key->has_sample_mask_output && !key->lower_1bit_sample_mask_to_discard) |
      S_02880C_KILL_ENABLE(key->lower_1bit_sample_mask_to_discard);
   binary->info.spi_shader_z_format = key->spi_shader_z_format;

   epilog = radv_shader_part_create(device, binary, info.wave_size);
   if (!epilog)
      goto fail;

   epilog->key.ps = *key;

   if (device->sqtt.bo)
      radv_sqtt_register_shader_part(device, epilog, binary, info.wave_size, MESA_SHADER_FRAGMENT);

   if (dump_shader) {
      fprintf(stderr, "Fragment epilog");
      fprintf(stderr, "\ndisasm:\n%s\n", epilog->disasm_string);
   }

   if (binary_out) {
      *binary_out = binary;
   } else {
      free(binary);
   }

   return epilog;

fail:
   free(binary);
   return NULL;
}
