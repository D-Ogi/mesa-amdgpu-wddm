/*
 * Copyright © 2026 D-Ogi
 *
 * SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
 */

#include "radv_nir.h"
#include "radv_bc250_vrs_route.h"
#include "radv_nir_sw_vrs_tile.h"
#include "nir_builder.h"
#include "nir_control_flow.h"
#include "util/hash_table.h"
#include "util/set.h"
#include "util/u_dynarray.h"

/*
 * Software Variable Rate Shading Tier 1 (D3D12_VARIABLE_SHADING_RATE_TIER_1 /
 * VK_KHR_fragment_shading_rate pipelineFragmentShadingRate only) for GFX10.1 / BC-250.
 *
 * Every Tier 1 shading rate ({1x1, 2x1, 1x2, 2x2}) fits strictly inside a single
 * hardware 2x2 quad (lanes 4k + {0, 1, 2, 3}), requiring zero cross-quad LDS/VRAM
 * synchronization:
 *   - rate 0 (1x1): {0}, {1}, {2}, {3}
 *   - rate 1 (2x1): {0, 1}, {2, 3}
 *   - rate 2 (1x2): {0, 2}, {1, 3}
 *   - rate 3 (2x2): {0, 1, 2, 3}
 *
 * All quad broadcasts use a 2-step pure-DPP butterfly (quad_swap_horizontal +
 * quad_swap_vertical), never passing a dynamic lane index to nir_quad_broadcast.
 */

struct sw_vrs_output_slot {
   struct nir_io_semantics io_semantics;
   unsigned base;
   nir_alu_type src_type;
   unsigned bit_size;
   uint8_t written_mask;
   nir_variable *comp_vars[4];
};

struct sw_vrs_tex_grads {
   nir_def *ddx;
   nir_def *ddy;
};

struct sw_vrs_state {
   nir_shader *nir;
   nir_function_impl *impl;

   /* Entry prologue values (wave-uniform / quad-uniform). */
   nir_def *rate;
   nir_def *rate_x;
   nir_def *rate_y;
   nir_def *is_coarse;
   nir_def *scale_x;
   nir_def *scale_y;
   nir_def *vrs_rate_vk;
   nir_def *active;
   nir_def *q;
   nir_def *leader;
   nir_def *is_leader;
   nir_def *need_h;
   nir_def *need_v;

   /* Usage flags gathered from the original shader. */
   bool uses_pixel_coord;
   bool uses_frag_coord_xy;
   bool uses_frag_coord;
   bool uses_frag_coord_z;
   bool uses_frag_coord_w_rcp;
   bool uses_persp_pixel;
   bool uses_linear_pixel;
   bool uses_at_offset_smooth;
   bool uses_at_offset_linear;
   bool uses_point_coord;
   bool uses_sample_mask_in;
   bool has_sample_mask_out;
   bool lower_1bit_sample_mask_to_discard;
   bool has_discard;
   bool has_non_hoistable_deriv;
   bool has_wave_subgroup_op;
   bool has_nested_subgroup_op;
   bool uses_helper_invocation;

   /* Fine and coarse precomputed sysvals / barycentrics (Full Mode). */
   nir_def *fine_px_u16;
   nir_def *fine_fc_xy;
   nir_def *coarse_px_u16;
   nir_def *coarse_fc_xy;
   nir_def *fine_z;
   nir_def *coarse_z;
   nir_def *fine_w_rcp;
   nir_def *coarse_w_rcp;
   nir_def *fine_fc;
   nir_def *coarse_fc;
   nir_def *fine_persp_bary;
   nir_def *coarse_persp_bary;
   nir_def *fine_linear_bary;
   nir_def *coarse_linear_bary;
   nir_def *linear_dx;
   nir_def *linear_dy;
   nir_def *fine_pm;
   nir_def *coarse_pm;
   nir_def *pm_dx;
   nir_def *pm_dy;
   nir_def *fine_point_coord;
   nir_def *coarse_point_coord;

   /* Coarse coverage gather / scatter state (SV_Coverage / gl_SampleMask). */
   nir_def *cov_num_samples;
   nir_def *cov_shift_q;
   nir_def *coarse_sample_mask_in;
   unsigned sample_mask_out_base;
   struct nir_io_semantics sample_mask_out_sem;
   nir_variable *sample_mask_out_var;

   /* Tracked derivative & implicit-LOD instructions. */
   struct util_dynarray deriv_instrs;
   struct util_dynarray implicit_tex_instrs;

   /* Cloned prologue maps (Full Mode). */
   struct hash_table *fine_clone_map;
   struct hash_table *coarse_clone_map;
   struct hash_table *deriv_replacements;
   struct hash_table *tex_grads_map;
   struct hash_table *lod_replacements;

   /* Tracked color outputs redirected to local vars and broadcast after reconvergence. */
   struct util_dynarray output_slots;

   /* 32-bit VGPR flag tracking leader discard BEFORE demote so epilogue can broadcast
    * via 32-bit WQM DPP (quad_swap_horizontal + quad_swap_vertical). */
   nir_variable *discarded_var;
};

static bool
is_deriv_intrinsic(nir_intrinsic_op op)
{
   switch (op) {
   case nir_intrinsic_ddx:
   case nir_intrinsic_ddx_fine:
   case nir_intrinsic_ddx_coarse:
   case nir_intrinsic_ddy:
   case nir_intrinsic_ddy_fine:
   case nir_intrinsic_ddy_coarse:
      return true;
   default:
      return false;
   }
}

static bool
is_deriv_x(nir_intrinsic_op op)
{
   return op == nir_intrinsic_ddx || op == nir_intrinsic_ddx_fine || op == nir_intrinsic_ddx_coarse;
}

static bool
is_implicit_lod_tex(const nir_tex_instr *tex)
{
   return tex->op == nir_texop_tex || tex->op == nir_texop_txb || tex->op == nir_texop_lod;
}

static bool
is_side_effect_mem_write(nir_intrinsic_instr *intr)
{
   switch (intr->intrinsic) {
   case nir_intrinsic_store_ssbo:
   case nir_intrinsic_ssbo_atomic:
   case nir_intrinsic_ssbo_atomic_swap:
   case nir_intrinsic_store_global:
   case nir_intrinsic_store_global_amd:
   case nir_intrinsic_global_atomic:
   case nir_intrinsic_global_atomic_swap:
   case nir_intrinsic_global_atomic_amd:
   case nir_intrinsic_global_atomic_swap_amd:
   case nir_intrinsic_store_buffer_amd:
   case nir_intrinsic_image_store:
   case nir_intrinsic_image_atomic:
   case nir_intrinsic_image_atomic_swap:
   case nir_intrinsic_image_deref_store:
   case nir_intrinsic_image_deref_atomic:
   case nir_intrinsic_image_deref_atomic_swap:
   case nir_intrinsic_bindless_image_store:
   case nir_intrinsic_bindless_image_atomic:
   case nir_intrinsic_bindless_image_atomic_swap:
   case nir_intrinsic_deref_atomic:
   case nir_intrinsic_deref_atomic_swap:
      return true;
   case nir_intrinsic_store_deref: {
      nir_deref_instr *deref = nir_src_as_deref(intr->src[0]);
      return deref && (deref->modes & (nir_var_mem_ssbo | nir_var_mem_global));
   }
   default:
      return false;
   }
}

static bool
is_wave_subgroup_op(nir_intrinsic_op op)
{
   switch (op) {
   case nir_intrinsic_elect:
   case nir_intrinsic_ballot:
   case nir_intrinsic_reduce:
   case nir_intrinsic_inclusive_scan:
   case nir_intrinsic_exclusive_scan:
   case nir_intrinsic_vote_all:
   case nir_intrinsic_vote_any:
   case nir_intrinsic_vote_feq:
   case nir_intrinsic_vote_ieq:
   case nir_intrinsic_read_first_invocation:
   case nir_intrinsic_mbcnt_amd:
   case nir_intrinsic_load_subgroup_invocation:
   case nir_intrinsic_load_subgroup_eq_mask:
   case nir_intrinsic_load_subgroup_ge_mask:
   case nir_intrinsic_load_subgroup_gt_mask:
   case nir_intrinsic_load_subgroup_le_mask:
   case nir_intrinsic_load_subgroup_lt_mask:
      return true;
   default:
      return false;
   }
}

static bool
is_color_output_slot(unsigned slot)
{
   return slot == FRAG_RESULT_COLOR || slot == FRAG_RESULT_DUAL_SRC_BLEND ||
          (slot >= FRAG_RESULT_DATA0 && slot <= FRAG_RESULT_DATA7);
}

static bool
instr_in_top_level_cf(const nir_instr *instr)
{
   return instr->block && instr->block->cf_node.parent &&
          instr->block->cf_node.parent->type == nir_cf_node_function;
}

/*
 * Broadcast from `leader` (0..3, uniform across each coarse group) to every lane
 * `q` in the same coarse group:
 * - For 1-bit booleans: pure SALU nir_quad_broadcast(0..3) selected by `leader`
 *   (compiles in ACO to s_and + s_wqm, never touching VALU v_cndmask_b32 or DPP
 *   on demoted lanes).
 * - For 8/16/32/64-bit values: 2-step pure-DPP butterfly (quad_swap_horizontal +
 *   quad_swap_vertical), always scalarized so ACO emits 2 single-cycle v_mov_b32_dpp
 *   instructions.
 */
static nir_def *
sw_vrs_broadcast_scalar(nir_builder *b, struct sw_vrs_state *s, nir_def *val)
{
   assert(val->num_components == 1);
   if (val->bit_size == 1) {
      nir_def *b0 = nir_quad_broadcast(b, val, nir_imm_int(b, 0));
      nir_def *b1 = nir_quad_broadcast(b, val, nir_imm_int(b, 1));
      nir_def *b2 = nir_quad_broadcast(b, val, nir_imm_int(b, 2));
      nir_def *b3 = nir_quad_broadcast(b, val, nir_imm_int(b, 3));
      return nir_bcsel(b, nir_ieq_imm(b, s->leader, 0), b0,
                       nir_bcsel(b, nir_ieq_imm(b, s->leader, 1), b1,
                                 nir_bcsel(b, nir_ieq_imm(b, s->leader, 2), b2, b3)));
   }
   nir_def *v1 = nir_bcsel(b, s->need_h, nir_quad_swap_horizontal(b, val), val);
   return nir_bcsel(b, s->need_v, nir_quad_swap_vertical(b, v1), v1);
}

static nir_def *
sw_vrs_broadcast(nir_builder *b, struct sw_vrs_state *s, nir_def *val)
{
   if (val->num_components == 1)
      return sw_vrs_broadcast_scalar(b, s, val);

   nir_def *comps[NIR_MAX_VEC_COMPONENTS];
   for (unsigned c = 0; c < val->num_components; c++)
      comps[c] = sw_vrs_broadcast_scalar(b, s, nir_channel(b, val, c));
   return nir_vec(b, comps, val->num_components);
}

/*
 * Pure-DPP coarse-group average in WQM:
 *   1x1: x (exact identity)
 *   2x1: 0.5 * (x + hswap(x))
 *   1x2: 0.5 * (x + vswap(x))
 *   2x2: 0.25 * (x0 + x1 + x2 + x3)
 */
static nir_def *
sw_vrs_coarse_avg_scalar(nir_builder *b, nir_def *val, nir_def *rate_x, nir_def *rate_y)
{
   assert(val->num_components == 1);
   nir_def *half = nir_imm_floatN_t(b, 0.5f, val->bit_size);
   nir_def *h_avg = nir_bcsel(b, rate_x, nir_fmul(b, nir_fadd(b, val, nir_quad_swap_horizontal(b, val)), half), val);
   return nir_bcsel(b, rate_y, nir_fmul(b, nir_fadd(b, h_avg, nir_quad_swap_vertical(b, h_avg)), half), h_avg);
}

static nir_def *
sw_vrs_coarse_avg(nir_builder *b, nir_def *val, nir_def *rate_x, nir_def *rate_y)
{
   if (val->num_components == 1)
      return sw_vrs_coarse_avg_scalar(b, val, rate_x, rate_y);

   nir_def *comps[NIR_MAX_VEC_COMPONENTS];
   for (unsigned c = 0; c < val->num_components; c++)
      comps[c] = sw_vrs_coarse_avg_scalar(b, nir_channel(b, val, c), rate_x, rate_y);
   return nir_vec(b, comps, val->num_components);
}

/*
 * Compute coarse-pixel derivatives (coarse_ddx, coarse_ddy) from a fine-pixel
 * value `fine_val` evaluated in top-level WQM across the fine 2x2 quad:
 *   row_dx = (q & 1) ? (v - hswap(v)) : (hswap(v) - v)
 *   col_dy = (q & 2) ? (v - vswap(v)) : (vswap(v) - v)
 *   fine_dx = rate_y ? 0.5 * (row_dx + vswap(row_dx)) : row_dx
 *   fine_dy = rate_x ? 0.5 * (col_dy + hswap(col_dy)) : col_dy
 *   coarse_ddx = fine_dx * scale_x
 *   coarse_ddy = fine_dy * scale_y
 */
static void
sw_vrs_compute_coarse_derivs(nir_builder *b, struct sw_vrs_state *s, nir_def *fine_val, unsigned num_comps,
                             bool need_dx, bool need_dy, bool scale_by_rate, nir_def **out_dx, nir_def **out_dy)
{
   nir_def *q_odd_x = nir_ine_imm(b, nir_iand_imm(b, s->q, 1), 0);
   nir_def *q_odd_y = nir_ine_imm(b, nir_iand_imm(b, s->q, 2), 0);
   nir_def *half = nir_imm_float(b, 0.5f);

   nir_def *dx_comps[NIR_MAX_VEC_COMPONENTS];
   nir_def *dy_comps[NIR_MAX_VEC_COMPONENTS];

   for (unsigned c = 0; c < num_comps; c++) {
      nir_def *vc = nir_channel(b, fine_val, c);
      if (vc->bit_size != 32)
         vc = nir_f2f32(b, vc);

      if (need_dx) {
         nir_def *vh = nir_quad_swap_horizontal(b, vc);
         nir_def *row_dx = nir_bcsel(b, q_odd_x, nir_fsub(b, vc, vh), nir_fsub(b, vh, vc));
         nir_def *fine_dx =
            nir_bcsel(b, s->rate_y, nir_fmul(b, nir_fadd(b, row_dx, nir_quad_swap_vertical(b, row_dx)), half), row_dx);
         dx_comps[c] = scale_by_rate ? nir_fmul(b, fine_dx, s->scale_x) : fine_dx;
      }

      if (need_dy) {
         nir_def *vv = nir_quad_swap_vertical(b, vc);
         nir_def *col_dy = nir_bcsel(b, q_odd_y, nir_fsub(b, vc, vv), nir_fsub(b, vv, vc));
         nir_def *fine_dy =
            nir_bcsel(b, s->rate_x, nir_fmul(b, nir_fadd(b, col_dy, nir_quad_swap_horizontal(b, col_dy)), half),
                      col_dy);
         dy_comps[c] = scale_by_rate ? nir_fmul(b, fine_dy, s->scale_y) : fine_dy;
      }
   }

   if (need_dx)
      *out_dx = nir_vec(b, dx_comps, num_comps);
   if (need_dy)
      *out_dy = nir_vec(b, dy_comps, num_comps);
}

static nir_def *
eval_barycentric_at_offset(nir_builder *b, struct sw_vrs_state *s, nir_def *offset, enum glsl_interp_mode mode,
                           bool use_coarse)
{
   nir_def *ox = nir_channel(b, offset, 0);
   nir_def *oy = nir_channel(b, offset, 1);

   if (mode == INTERP_MODE_NOPERSPECTIVE) {
      nir_def *base = use_coarse ? s->coarse_linear_bary : s->fine_linear_bary;
      return nir_ffma(b, s->linear_dy, oy, nir_ffma(b, s->linear_dx, ox, base));
   }

   nir_def *base = use_coarse ? s->coarse_pm : s->fine_pm;
   nir_def *adj = nir_fadd(b, nir_fadd(b, base, nir_fmul(b, s->pm_dx, ox)), nir_fmul(b, s->pm_dy, oy));
   nir_def *ij = nir_vec2(b, nir_channel(b, adj, 0), nir_channel(b, adj, 1));
   return nir_fmul(b, ij, nir_frcp(b, nir_channel(b, adj, 2)));
}

struct slice_check_ctx {
   struct set *visited;
   bool allow_mem_loads;
   bool hoistable;
};

static bool
check_def_hoistable(nir_def *def, struct slice_check_ctx *ctx);

static bool
check_src_hoistable_cb(nir_src *src, void *state)
{
   struct slice_check_ctx *ctx = state;
   if (!check_def_hoistable(src->ssa, ctx)) {
      ctx->hoistable = false;
      return false;
   }
   return true;
}

static bool
check_def_hoistable(nir_def *def, struct slice_check_ctx *ctx)
{
   if (!ctx->hoistable)
      return false;

   nir_instr *instr = nir_def_instr(def);
   if (_mesa_set_search(ctx->visited, instr))
      return true;
   _mesa_set_add(ctx->visited, instr);

   switch (instr->type) {
   case nir_instr_type_load_const:
   case nir_instr_type_undef:
      return true;

   case nir_instr_type_alu:
      nir_foreach_src(instr, check_src_hoistable_cb, ctx);
      return ctx->hoistable;

   case nir_instr_type_deref: {
      nir_deref_instr *deref = nir_instr_as_deref(instr);
      if (deref->modes & ~(nir_var_uniform | nir_var_shader_in | nir_var_mem_ubo | nir_var_image)) {
         ctx->hoistable = false;
         return false;
      }
      nir_foreach_src(instr, check_src_hoistable_cb, ctx);
      return ctx->hoistable;
   }

   case nir_instr_type_intrinsic: {
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      switch (intr->intrinsic) {
      case nir_intrinsic_load_pixel_coord:
      case nir_intrinsic_load_frag_coord:
      case nir_intrinsic_load_frag_coord_xy:
      case nir_intrinsic_load_frag_coord_z:
      case nir_intrinsic_load_frag_coord_w_rcp:
      case nir_intrinsic_load_barycentric_pixel:
      case nir_intrinsic_load_barycentric_centroid:
      case nir_intrinsic_load_barycentric_at_offset:
      case nir_intrinsic_load_interpolated_input:
      case nir_intrinsic_load_input:
      case nir_intrinsic_load_per_vertex_input:
      case nir_intrinsic_load_per_primitive_input:
      case nir_intrinsic_load_front_face:
      case nir_intrinsic_load_front_face_fsign:
      case nir_intrinsic_load_primitive_id:
      case nir_intrinsic_load_layer_id:
      case nir_intrinsic_load_view_index:
      case nir_intrinsic_load_point_coord:
      case nir_intrinsic_load_frag_shading_rate:
      case nir_intrinsic_load_sample_mask_in:
      case nir_intrinsic_load_sample_positions_amd:
      case nir_intrinsic_load_rasterization_samples_amd:
      case nir_intrinsic_vulkan_resource_index:
      case nir_intrinsic_vulkan_resource_reindex:
      case nir_intrinsic_load_vulkan_descriptor:
         nir_foreach_src(instr, check_src_hoistable_cb, ctx);
         return ctx->hoistable;

      case nir_intrinsic_load_push_constant:
      case nir_intrinsic_load_ubo:
      case nir_intrinsic_load_constant:
      case nir_intrinsic_load_global_constant:
         if (!ctx->allow_mem_loads) {
            ctx->hoistable = false;
            return false;
         }
         nir_foreach_src(instr, check_src_hoistable_cb, ctx);
         return ctx->hoistable;

      case nir_intrinsic_load_ssbo:
      case nir_intrinsic_load_buffer_amd:
         if (!ctx->allow_mem_loads || !(nir_intrinsic_access(intr) & ACCESS_NON_WRITEABLE)) {
            ctx->hoistable = false;
            return false;
         }
         nir_foreach_src(instr, check_src_hoistable_cb, ctx);
         return ctx->hoistable;

      case nir_intrinsic_load_global:
         /* Raw 64-bit BDA loads must not be speculated onto helper lanes or above a discard. */
         if (!ctx->allow_mem_loads ||
             (nir_intrinsic_access(intr) & (ACCESS_NON_WRITEABLE | ACCESS_CAN_SPECULATE)) !=
                (ACCESS_NON_WRITEABLE | ACCESS_CAN_SPECULATE)) {
            ctx->hoistable = false;
            return false;
         }
         nir_foreach_src(instr, check_src_hoistable_cb, ctx);
         return ctx->hoistable;

      case nir_intrinsic_load_deref: {
         nir_deref_instr *deref = nir_src_as_deref(intr->src[0]);
         if (!deref) {
            ctx->hoistable = false;
            return false;
         }
         if (deref->modes & nir_var_shader_in) {
            nir_foreach_src(instr, check_src_hoistable_cb, ctx);
            return ctx->hoistable;
         }
         if (ctx->allow_mem_loads && (deref->modes & (nir_var_uniform | nir_var_mem_ubo))) {
            nir_foreach_src(instr, check_src_hoistable_cb, ctx);
            return ctx->hoistable;
         }
         ctx->hoistable = false;
         return false;
      }

      default:
         ctx->hoistable = false;
         return false;
      }
   }

   case nir_instr_type_tex: {
      nir_tex_instr *tex = nir_instr_as_tex(instr);
      if (!ctx->allow_mem_loads || is_implicit_lod_tex(tex)) {
         ctx->hoistable = false;
         return false;
      }
      nir_foreach_src(instr, check_src_hoistable_cb, ctx);
      return ctx->hoistable;
   }

   case nir_instr_type_phi:
   default:
      ctx->hoistable = false;
      return false;
   }
}

static bool
is_def_slice_hoistable(nir_def *def, bool allow_mem_loads)
{
   struct slice_check_ctx ctx = {
      .visited = _mesa_pointer_set_create(NULL),
      .allow_mem_loads = allow_mem_loads,
      .hoistable = true,
   };
   bool ok = check_def_hoistable(def, &ctx);
   _mesa_set_destroy(ctx.visited, NULL);
   return ok;
}

static void
scan_original_shader(struct sw_vrs_state *s)
{
   bool seen_return = false;

   nir_foreach_block (block, s->impl) {
      nir_foreach_instr (instr, block) {
         if (instr->type == nir_instr_type_jump && nir_instr_as_jump(instr)->type == nir_jump_return) {
            seen_return = true;
         } else if (instr->type == nir_instr_type_intrinsic) {
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            switch (intr->intrinsic) {
            case nir_intrinsic_load_pixel_coord:
               s->uses_pixel_coord = true;
               break;
            case nir_intrinsic_load_frag_coord_xy:
               s->uses_frag_coord_xy = true;
               break;
            case nir_intrinsic_load_frag_coord:
               s->uses_frag_coord = true;
               break;
            case nir_intrinsic_load_frag_coord_z:
               s->uses_frag_coord_z = true;
               break;
            case nir_intrinsic_load_frag_coord_w_rcp:
               s->uses_frag_coord_w_rcp = true;
               break;
            case nir_intrinsic_load_point_coord:
               s->uses_point_coord = true;
               break;
            case nir_intrinsic_load_sample_mask_in:
               s->uses_sample_mask_in = true;
               break;
            case nir_intrinsic_store_output:
               if (nir_intrinsic_io_semantics(intr).location == FRAG_RESULT_SAMPLE_MASK) {
                  s->has_sample_mask_out = true;
                  s->sample_mask_out_base = nir_intrinsic_base(intr);
                  s->sample_mask_out_sem = nir_intrinsic_io_semantics(intr);
               }
               break;
            case nir_intrinsic_load_barycentric_pixel: {
               enum glsl_interp_mode mode = nir_intrinsic_interp_mode(intr);
               if (mode == INTERP_MODE_NOPERSPECTIVE)
                  s->uses_linear_pixel = true;
               else
                  s->uses_persp_pixel = true;
               break;
            }
            case nir_intrinsic_load_barycentric_at_offset: {
               enum glsl_interp_mode mode = nir_intrinsic_interp_mode(intr);
               if (mode == INTERP_MODE_NOPERSPECTIVE)
                  s->uses_at_offset_linear = true;
               else
                  s->uses_at_offset_smooth = true;
               break;
            }
            case nir_intrinsic_is_helper_invocation:
            case nir_intrinsic_load_helper_invocation:
               s->uses_helper_invocation = true;
               break;
            case nir_intrinsic_demote:
            case nir_intrinsic_demote_if:
            case nir_intrinsic_terminate:
            case nir_intrinsic_terminate_if:
               s->has_discard = true;
               break;
            default:
               if (is_wave_subgroup_op(intr->intrinsic)) {
                  s->has_wave_subgroup_op = true;
                  if (seen_return || !instr_in_top_level_cf(instr))
                     s->has_nested_subgroup_op = true;
               }
               if (is_deriv_intrinsic(intr->intrinsic)) {
                  util_dynarray_append(&s->deriv_instrs, intr);
                  bool top_level = !seen_return && instr_in_top_level_cf(instr);
                  if (!is_def_slice_hoistable(intr->src[0].ssa, top_level))
                     s->has_non_hoistable_deriv = true;
               }
               break;
            }
         } else if (instr->type == nir_instr_type_tex) {
            nir_tex_instr *tex = nir_instr_as_tex(instr);
            if (is_implicit_lod_tex(tex)) {
               util_dynarray_append(&s->implicit_tex_instrs, tex);
               int coord_idx = nir_tex_instr_src_index(tex, nir_tex_src_coord);
               int proj_idx = nir_tex_instr_src_index(tex, nir_tex_src_projector);
               bool top_level = !seen_return && instr_in_top_level_cf(instr);

               if (coord_idx < 0 || proj_idx >= 0) {
                  s->has_non_hoistable_deriv = true;
               } else if (tex->op == nir_texop_lod) {
                  if (!top_level) {
                     s->has_non_hoistable_deriv = true;
                  } else {
                     for (unsigned i = 0; i < tex->num_srcs; i++) {
                        if (!is_def_slice_hoistable(tex->src[i].src.ssa, true)) {
                           s->has_non_hoistable_deriv = true;
                           break;
                        }
                     }
                  }
               } else {
                  /* tex / txb: only the coordinate derivative slice is hoisted; the texture op
                   * itself remains inside its original CF under if (is_leader). */
                  if (!is_def_slice_hoistable(tex->src[coord_idx].src.ssa, top_level))
                     s->has_non_hoistable_deriv = true;
               }
            }
         }
      }
   }
}

struct clone_src_ctx {
   nir_builder *b;
   struct sw_vrs_state *s;
   struct hash_table *map;
   bool use_coarse_inputs;
};

static nir_def *
clone_slice_def(nir_builder *b, struct sw_vrs_state *s, struct hash_table *map, nir_def *orig_def,
                bool use_coarse_inputs);

static bool
clone_slice_src_cb(nir_src *src, void *state)
{
   struct clone_src_ctx *ctx = state;
   clone_slice_def(ctx->b, ctx->s, ctx->map, src->ssa, ctx->use_coarse_inputs);
   return true;
}

static nir_def *
map_sysval_for_clone(struct sw_vrs_state *s, nir_intrinsic_instr *intr, bool use_coarse)
{
   switch (intr->intrinsic) {
   case nir_intrinsic_load_pixel_coord:
      return use_coarse ? s->coarse_px_u16 : s->fine_px_u16;
   case nir_intrinsic_load_frag_coord_xy:
      return use_coarse ? s->coarse_fc_xy : s->fine_fc_xy;
   case nir_intrinsic_load_frag_coord_z:
      return use_coarse ? s->coarse_z : s->fine_z;
   case nir_intrinsic_load_frag_coord_w_rcp:
      return use_coarse ? s->coarse_w_rcp : s->fine_w_rcp;
   case nir_intrinsic_load_frag_coord:
      return use_coarse ? s->coarse_fc : s->fine_fc;
   case nir_intrinsic_load_point_coord:
      return use_coarse ? s->coarse_point_coord : s->fine_point_coord;
   case nir_intrinsic_load_frag_shading_rate:
      return s->vrs_rate_vk;
   case nir_intrinsic_load_sample_mask_in:
      return s->coarse_sample_mask_in;
   case nir_intrinsic_load_barycentric_pixel: {
      enum glsl_interp_mode mode = nir_intrinsic_interp_mode(intr);
      if (mode == INTERP_MODE_NOPERSPECTIVE)
         return use_coarse ? s->coarse_linear_bary : s->fine_linear_bary;
      return use_coarse ? s->coarse_persp_bary : s->fine_persp_bary;
   }
   default:
      return NULL;
   }
}

static nir_def *
clone_slice_def(nir_builder *b, struct sw_vrs_state *s, struct hash_table *map, nir_def *orig_def,
                bool use_coarse_inputs)
{
   struct hash_entry *entry = _mesa_hash_table_search(map, orig_def);
   if (entry)
      return entry->data;

   nir_instr *orig_instr = nir_def_instr(orig_def);
   if (orig_instr->type == nir_instr_type_intrinsic) {
      nir_intrinsic_instr *orig_intr = nir_instr_as_intrinsic(orig_instr);
      if (orig_intr->intrinsic == nir_intrinsic_load_barycentric_at_offset) {
         nir_def *cloned_off = clone_slice_def(b, s, map, orig_intr->src[0].ssa, use_coarse_inputs);
         nir_def *res =
            eval_barycentric_at_offset(b, s, cloned_off, nir_intrinsic_interp_mode(orig_intr), use_coarse_inputs);
         _mesa_hash_table_insert(map, orig_def, res);
         return res;
      }
      nir_def *mapped = map_sysval_for_clone(s, orig_intr, use_coarse_inputs);
      if (mapped) {
         _mesa_hash_table_insert(map, orig_def, mapped);
         return mapped;
      }
   }

   /* Clone all dependencies first so remap_table has every source ready. */
   struct clone_src_ctx src_ctx = {
      .b = b,
      .s = s,
      .map = map,
      .use_coarse_inputs = use_coarse_inputs,
   };
   nir_foreach_src(orig_instr, clone_slice_src_cb, &src_ctx);

   nir_instr *cloned = nir_instr_clone_deep(s->nir, orig_instr, map);
   nir_builder_instr_insert(b, cloned);
   nir_def *new_def = nir_instr_def(cloned);
   assert(new_def != NULL);
   _mesa_hash_table_insert(map, orig_def, new_def);
   return new_def;
}

static struct sw_vrs_output_slot *
get_or_create_output_slot(nir_builder *init_b, struct sw_vrs_state *s, nir_intrinsic_instr *store)
{
   struct nir_io_semantics sem = nir_intrinsic_io_semantics(store);
   unsigned base = nir_intrinsic_base(store);
   nir_alu_type src_type = nir_intrinsic_src_type(store);
   unsigned bit_size = store->src[0].ssa->bit_size;

   util_dynarray_foreach (&s->output_slots, struct sw_vrs_output_slot, slot) {
      if (slot->io_semantics.location == sem.location &&
          slot->io_semantics.dual_source_blend_index == sem.dual_source_blend_index &&
          slot->bit_size == bit_size) {
         return slot;
      }
   }

   struct sw_vrs_output_slot new_slot = {
      .io_semantics = sem,
      .base = base,
      .src_type = src_type,
      .bit_size = bit_size,
      .written_mask = 0,
   };
   util_dynarray_append(&s->output_slots, new_slot);
   return util_dynarray_top_ptr(&s->output_slots, struct sw_vrs_output_slot);
}

static void
ensure_output_slot_vars(nir_builder *init_b, struct sw_vrs_state *s, struct sw_vrs_output_slot *slot, uint8_t mask)
{
   const struct glsl_type *scalar_type =
      slot->bit_size == 16 ? glsl_uint16_t_type() : (slot->bit_size == 64 ? glsl_uint64_t_type() : glsl_uint_type());

   u_foreach_bit (c, mask) {
      if (!slot->comp_vars[c]) {
         char name[32];
         snprintf(name, sizeof(name), "sw_vrs_out_%u_%u", slot->io_semantics.location, c);
         slot->comp_vars[c] = nir_local_variable_create(s->impl, scalar_type, name);
         nir_store_var(init_b, slot->comp_vars[c], nir_undef(init_b, 1, slot->bit_size), 0x1);
      }
   }
   slot->written_mask |= mask;
}

static void
precreate_output_slot_vars(nir_builder *init_b, struct sw_vrs_state *s, nir_block *start_block)
{
   bool seen_start = (start_block == NULL);
   nir_foreach_block (block, s->impl) {
      if (!seen_start) {
         if (block == start_block)
            seen_start = true;
         else
            continue;
      }
      nir_foreach_instr (instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_store_output)
            continue;
         unsigned loc = nir_intrinsic_io_semantics(intr).location;
         if (!is_color_output_slot(loc))
            continue;
         uint8_t wmask = nir_intrinsic_write_mask(intr) << nir_intrinsic_component(intr);
         struct sw_vrs_output_slot *slot = get_or_create_output_slot(init_b, s, intr);
         ensure_output_slot_vars(init_b, s, slot, wmask);
      }
   }
}

static void
redirect_color_store(nir_builder *b, struct sw_vrs_state *s, nir_intrinsic_instr *intr)
{
   unsigned loc = nir_intrinsic_io_semantics(intr).location;
   if (!is_color_output_slot(loc))
      return;

   unsigned comp = nir_intrinsic_component(intr);
   unsigned write_mask = nir_intrinsic_write_mask(intr);
   unsigned bit_size = intr->src[0].ssa->bit_size;
   struct nir_io_semantics sem = nir_intrinsic_io_semantics(intr);

   struct sw_vrs_output_slot *slot = NULL;
   util_dynarray_foreach (&s->output_slots, struct sw_vrs_output_slot, cand) {
      if (cand->io_semantics.location == sem.location &&
          cand->io_semantics.dual_source_blend_index == sem.dual_source_blend_index &&
          cand->bit_size == bit_size) {
         slot = cand;
         break;
      }
   }
   assert(slot != NULL);

   b->cursor = nir_before_instr(&intr->instr);
   nir_def *val = intr->src[0].ssa;
   u_foreach_bit (i, write_mask) {
      unsigned c = comp + i;
      assert(c < 4 && slot->comp_vars[c] != NULL);
      nir_store_var(b, slot->comp_vars[c], nir_channel(b, val, i), 0x1);
   }
   nir_instr_remove(&intr->instr);
}

static void
emit_epilogue_discard_and_outputs(nir_builder *b, struct sw_vrs_state *s)
{
   /* 1. Broadcast discard and output sample mask before any lane demotion. */
   nir_def *group_d32 = NULL;
   if (s->has_discard) {
      nir_def *leader_d32 = nir_load_var(b, s->discarded_var);
      group_d32 = sw_vrs_broadcast_scalar(b, s, leader_d32);
   }

   nir_def *fine_out = NULL;
   if (s->has_sample_mask_out) {
      nir_def *leader_mask = nir_load_var(b, s->sample_mask_out_var);
      nir_def *group_mask = sw_vrs_broadcast_scalar(b, s, leader_mask);
      fine_out = nir_ubfe(b, group_mask, s->cov_shift_q, s->cov_num_samples);
   }

   /* 2. Broadcast ALL color outputs BEFORE ANY demote_if so a leader lane
    *    discarded by SampleMaskOut (e.g., 2x2 mask 0x6 killing q=0 while q=1,2
    *    survive) still supplies its color to peer lanes via DPP. */
   struct util_dynarray out_vecs = UTIL_DYNARRAY_INIT;
   util_dynarray_foreach (&s->output_slots, struct sw_vrs_output_slot, slot) {
      nir_def *out_vec = NULL;
      if (slot->written_mask) {
         unsigned num_comps = util_last_bit(slot->written_mask);
         nir_def *comps[4];
         for (unsigned c = 0; c < num_comps; c++) {
            if (slot->written_mask & BITFIELD_BIT(c)) {
               nir_def *v = nir_load_var(b, slot->comp_vars[c]);
               comps[c] = sw_vrs_broadcast_scalar(b, s, v);
            } else {
               comps[c] = nir_undef(b, 1, slot->bit_size);
            }
         }
         out_vec = nir_vec(b, comps, num_comps);
      }
      util_dynarray_append(&out_vecs, out_vec);
   }

   /* 3. Emit coarse-group discard. */
   if (group_d32)
      nir_demote_if(b, nir_ine_imm(b, group_d32, 0));

   /* 4. Emit per-fine-pixel SampleMaskOut (1-bit discard or MRTZ mask export). */
   if (fine_out) {
      if (s->lower_1bit_sample_mask_to_discard) {
         nir_demote_if(b, nir_ieq_imm(b, nir_iand_imm(b, fine_out, 1), 0));
      } else {
         nir_store_output(b, fine_out, nir_imm_int(b, 0),
                          .base = s->sample_mask_out_base,
                          .component = 0,
                          .write_mask = 0x1,
                          .src_type = nir_type_uint32,
                          .io_semantics = s->sample_mask_out_sem);
      }
   }

   /* 5. Emit color output stores using the pre-broadcast vectors. */
   unsigned idx = 0;
   util_dynarray_foreach (&s->output_slots, struct sw_vrs_output_slot, slot) {
      nir_def *out_vec = *util_dynarray_element(&out_vecs, nir_def *, idx++);
      if (!out_vec)
         continue;
      nir_store_output(b, out_vec, nir_imm_int(b, 0),
                       .base = slot->base,
                       .component = 0,
                       .write_mask = slot->written_mask,
                       .src_type = slot->src_type,
                       .io_semantics = slot->io_semantics);
   }
   util_dynarray_fini(&out_vecs);
}

static void
emit_common_prologue(nir_builder *b, struct sw_vrs_state *s, bool tier2, uint16_t rate_route, uint8_t fixed_rate)
{
   /* Normalize both encodings to the Tier 1 layout used by the quad helpers. */
   if (fixed_rate) {
      s->rate = nir_imm_int(b, fixed_rate);
   } else if (tier2) {
      nir_def *ctrl = nir_load_bc250_sw_vrs_control_amd(b);
      nir_def *prim_rate = nir_imm_int(b, 0);
      if (rate_route == RADV_RATE_DEDICATED) {
         prim_rate = nir_load_input(b, 1, 32, nir_imm_int(b, 0),
                                    .base = 0,
                                    .component = 0,
                                    .dest_type = nir_type_uint32,
                                    .io_semantics = {
                                       .location = VARYING_SLOT_PRIMITIVE_SHADING_RATE,
                                       .num_slots = 1,
                                    });
      } else if (radv_rate_is_packed(rate_route)) {
         prim_rate = nir_load_input(b, 1, 32, nir_imm_int(b, 0),
                                    .base = 0,
                                    .component = radv_rate_packed_component(rate_route),
                                    .dest_type = nir_type_uint32,
                                    .io_semantics = {
                                       .location = radv_rate_packed_slot(rate_route),
                                       .num_slots = 1,
                                    });
      }
      nir_def *vk = radv_bc250_vrs_effective_rate(b, ctrl, prim_rate);
      s->rate = nir_ior(b, nir_ushr_imm(b, vk, 2), nir_ishl_imm(b, nir_iand_imm(b, vk, 1), 1));
   } else {
      s->rate = nir_load_bc250_sw_vrs_rate_amd(b);
   }
   s->rate_x = nir_ine_imm(b, nir_iand_imm(b, s->rate, 1), 0);
   s->rate_y = nir_ine_imm(b, nir_iand_imm(b, s->rate, 2), 0);
   s->is_coarse = nir_ine_imm(b, s->rate, 0);
   s->scale_x = nir_bcsel(b, s->rate_x, nir_imm_float(b, 2.0f), nir_imm_float(b, 1.0f));
   s->scale_y = nir_bcsel(b, s->rate_y, nir_imm_float(b, 2.0f), nir_imm_float(b, 1.0f));
   s->vrs_rate_vk = nir_ior(b, nir_bcsel(b, s->rate_x, nir_imm_int(b, 4), nir_imm_int(b, 0)),
                            nir_bcsel(b, s->rate_y, nir_imm_int(b, 1), nir_imm_int(b, 0)));

   /* 2. Active-lane leader election (never elects a helper lane).
    *    On GFX10 late-Z memory writers, radv_nir_lower_abi prepends
    *    demote_if(sample_coverage == 0) at nir_before_impl, before this point.
    */
   s->active = nir_inot(b, nir_is_helper_invocation(b, 1));
   nir_def *a0 = nir_quad_broadcast(b, s->active, nir_imm_int(b, 0));
   nir_def *a1 = nir_quad_broadcast(b, s->active, nir_imm_int(b, 1));
   nir_def *a2 = nir_quad_broadcast(b, s->active, nir_imm_int(b, 2));

   s->q = nir_iand_imm(b, nir_load_subgroup_invocation(b), 3);

   nir_def *l_2x1_top = nir_bcsel(b, a0, nir_imm_int(b, 0), nir_imm_int(b, 1));
   nir_def *l_2x1_bot = nir_bcsel(b, a2, nir_imm_int(b, 2), nir_imm_int(b, 3));
   nir_def *l_2x1 = nir_bcsel(b, nir_ult_imm(b, s->q, 2), l_2x1_top, l_2x1_bot);

   nir_def *l_1x2_left = nir_bcsel(b, a0, nir_imm_int(b, 0), nir_imm_int(b, 2));
   nir_def *l_1x2_right = nir_bcsel(b, a1, nir_imm_int(b, 1), nir_imm_int(b, 3));
   nir_def *l_1x2 = nir_bcsel(b, nir_ieq_imm(b, nir_iand_imm(b, s->q, 1), 0), l_1x2_left, l_1x2_right);

   nir_def *l_2x2 = nir_bcsel(b, a0, nir_imm_int(b, 0),
                              nir_bcsel(b, a1, nir_imm_int(b, 1),
                                        nir_bcsel(b, a2, nir_imm_int(b, 2), nir_imm_int(b, 3))));

   s->leader = nir_bcsel(b, s->rate_x, nir_bcsel(b, s->rate_y, l_2x2, l_2x1),
                         nir_bcsel(b, s->rate_y, l_1x2, s->q));

   /* At 1x1 (rate == 0), keep all lanes including initial helper lanes in EXEC inside
    * if (s.is_leader) so helper-dependent quad/wave operations are never masked when a
    * lowered shader executes at 1x1 (BD-578).
    */
   s->is_leader = nir_bcsel(b, s->is_coarse,
                            nir_iand(b, s->active, nir_ieq(b, s->q, s->leader)),
                            nir_imm_true(b));

   nir_def *diff = nir_ixor(b, s->leader, s->q);
   s->need_h = nir_ine_imm(b, nir_iand_imm(b, diff, 1), 0);
   s->need_v = nir_ine_imm(b, nir_iand_imm(b, diff, 2), 0);

   /* 2b. Coarse SV_Coverage (SampleMaskIn / SampleMaskOut) 2-DPP WQM gather & shift.
    *     Packed MSB->LSB left-to-right, top-to-bottom in low (N * fw * fh) bits
    *     (2x2 at 1x MSAA: bit3=TL, bit2=TR, bit1=BL, bit0=BR). Emitted strictly
    *     before body_start so fallback mode never rewrites the prologue load. */
   if (s->uses_sample_mask_in || s->has_sample_mask_out) {
      s->cov_num_samples = nir_umax(b, nir_load_rasterization_samples_amd(b), nir_imm_int(b, 1));
      nir_def *shift_v = nir_bcsel(b, s->rate_x, nir_ishl_imm(b, s->cov_num_samples, 1), s->cov_num_samples);
      nir_def *q_odd_x = nir_ine_imm(b, nir_iand_imm(b, s->q, 1), 0);
      nir_def *q_odd_y = nir_ine_imm(b, nir_iand_imm(b, s->q, 2), 0);
      nir_def *col_shift =
         nir_bcsel(b, nir_iand(b, s->rate_x, nir_inot(b, q_odd_x)), s->cov_num_samples, nir_imm_int(b, 0));
      nir_def *row_shift = nir_bcsel(b, nir_iand(b, s->rate_y, nir_inot(b, q_odd_y)), shift_v, nir_imm_int(b, 0));
      s->cov_shift_q = nir_iadd(b, col_shift, row_shift);

      if (s->uses_sample_mask_in) {
         nir_def *n_mask = nir_iadd_imm(b, nir_ishl(b, nir_imm_int(b, 1), s->cov_num_samples), -1);
         nir_def *fine_cov = nir_iand(b, nir_load_sample_mask_in(b), n_mask);

         nir_def *h_peer = nir_quad_swap_horizontal(b, fine_cov);
         nir_def *left = nir_bcsel(b, q_odd_x, h_peer, fine_cov);
         nir_def *right = nir_bcsel(b, q_odd_x, fine_cov, h_peer);
         nir_def *row_cov =
            nir_bcsel(b, s->rate_x, nir_ior(b, nir_ishl(b, left, s->cov_num_samples), right), fine_cov);

         nir_def *v_peer = nir_quad_swap_vertical(b, row_cov);
         nir_def *top = nir_bcsel(b, q_odd_y, v_peer, row_cov);
         nir_def *bot = nir_bcsel(b, q_odd_y, row_cov, v_peer);
         s->coarse_sample_mask_in = nir_bcsel(b, s->rate_y, nir_ior(b, nir_ishl(b, top, shift_v), bot), row_cov);
      }
   }

   /* 2c. Precompute unscaled fine-pixel derivatives and coarse averages for
    *     load_barycentric_at_offset (EvaluateAttributeSnapped / AtSample) in WQM
    *     strictly before body_start so both Full Mode and Fallback Mode use them. */
   if (s->uses_at_offset_smooth) {
      s->fine_pm = nir_load_barycentric_model(b, 32);
      s->coarse_pm = sw_vrs_coarse_avg(b, s->fine_pm, s->rate_x, s->rate_y);
      sw_vrs_compute_coarse_derivs(b, s, s->fine_pm, 3, true, true, false, &s->pm_dx, &s->pm_dy);
   }
   if (s->uses_at_offset_linear) {
      s->fine_linear_bary = nir_load_barycentric_pixel(b, 32, .interp_mode = INTERP_MODE_NOPERSPECTIVE);
      s->coarse_linear_bary = sw_vrs_coarse_avg(b, s->fine_linear_bary, s->rate_x, s->rate_y);
      sw_vrs_compute_coarse_derivs(b, s, s->fine_linear_bary, 2, true, true, false, &s->linear_dx, &s->linear_dy);
   }

   /* 3. Exact PSInvocations delta counter (offset 56 in shader_query_buf / GDS):
    *    Keep the query branch uniform when the rate varies across a wave.
    *    Elect strictly an active skipped lane via find_lsb(ballot(skipped_lane)) so the chosen lane
    *    is guaranteed non-helper (in exact_mask) even when lane 0 is a helper, and zero-add waves
    *    skip the atomic entirely (find_lsb(0) == -1 != subgroup_invocation).
    */
   nir_def *qbuf_lo = nir_load_bc250_ps_query_buf_va_amd(b);
   nir_def *track_skipped = nir_ine_imm(b, qbuf_lo, 0);
   if (!tier2)
      track_skipped = nir_iand(b, track_skipped, s->is_coarse);
   nir_push_if(b, track_skipped);
   {
      nir_def *skipped_lane = nir_iand(b, s->active, nir_inot(b, s->is_leader));
      nir_def *skipped_ballot = nir_ballot(b, 1, 64, skipped_lane);
      nir_def *skipped = nir_bit_count(b, skipped_ballot);
      nir_def *elected_lane = nir_find_lsb(b, skipped_ballot);
      nir_push_if(b, nir_ieq(b, nir_load_subgroup_invocation(b), elected_lane));
      {
         nir_atomic_add_bc250_ps_vrs_skipped_amd(b, skipped);
      }
      nir_pop_if(b, NULL);
   }
   nir_pop_if(b, NULL);
}

static void
emit_full_mode_inputs_and_derivs(nir_builder *b, struct sw_vrs_state *s)
{
   /* Precompute fine and coarse sysvals / barycentrics in top-level WQM. */
   if (s->uses_pixel_coord || s->uses_frag_coord_xy || s->uses_frag_coord) {
      s->fine_px_u16 = nir_load_pixel_coord(b);
      nir_def *fine_px_u32 = nir_u2u32(b, s->fine_px_u16);
      nir_def *px = nir_channel(b, fine_px_u32, 0);
      nir_def *py = nir_channel(b, fine_px_u32, 1);

      s->fine_fc_xy = nir_fadd_imm(b, nir_u2f32(b, fine_px_u32), 0.5);

      /* Coarse pixel center: (px & ~1) + 1 == px | 1; floor is px | rate_x. */
      nir_def *cpx = nir_ior(b, px, nir_b2i32(b, s->rate_x));
      nir_def *cpy = nir_ior(b, py, nir_b2i32(b, s->rate_y));
      s->coarse_px_u16 = nir_u2u16(b, nir_vec2(b, cpx, cpy));

      nir_def *cx = nir_bcsel(b, s->rate_x, nir_u2f32(b, nir_ior_imm(b, px, 1)),
                              nir_fadd_imm(b, nir_u2f32(b, px), 0.5));
      nir_def *cy = nir_bcsel(b, s->rate_y, nir_u2f32(b, nir_ior_imm(b, py, 1)),
                              nir_fadd_imm(b, nir_u2f32(b, py), 0.5));
      s->coarse_fc_xy = nir_vec2(b, cx, cy);
   }

   if (s->uses_frag_coord_z || s->uses_frag_coord) {
      s->fine_z = nir_load_frag_coord_z(b);
      s->coarse_z = sw_vrs_coarse_avg_scalar(b, s->fine_z, s->rate_x, s->rate_y);
   }

   if (s->uses_frag_coord_w_rcp || s->uses_frag_coord || s->uses_persp_pixel) {
      s->fine_w_rcp = nir_load_frag_coord_w_rcp(b);
      s->coarse_w_rcp = sw_vrs_coarse_avg_scalar(b, s->fine_w_rcp, s->rate_x, s->rate_y);
   }

   if (s->uses_frag_coord) {
      s->fine_fc = nir_vec4(b, nir_channel(b, s->fine_fc_xy, 0), nir_channel(b, s->fine_fc_xy, 1),
                            s->fine_z, s->fine_w_rcp);
      s->coarse_fc = nir_vec4(b, nir_channel(b, s->coarse_fc_xy, 0), nir_channel(b, s->coarse_fc_xy, 1),
                              s->coarse_z, s->coarse_w_rcp);
   }

   if (s->uses_persp_pixel) {
      s->fine_persp_bary = nir_load_barycentric_pixel(b, 32, .interp_mode = INTERP_MODE_SMOOTH);
      nir_def *bary_w = nir_fmul(b, s->fine_persp_bary, s->fine_w_rcp);
      nir_def *coarse_bary_w = sw_vrs_coarse_avg(b, bary_w, s->rate_x, s->rate_y);
      nir_def *coarse_bary = nir_fdiv(b, coarse_bary_w, s->coarse_w_rcp);
      /* Keep 1x1 bit-exact with fine_persp_bary. */
      s->coarse_persp_bary = nir_bcsel(b, s->is_coarse, coarse_bary, s->fine_persp_bary);
   }

   if (s->uses_linear_pixel && !s->fine_linear_bary) {
      s->fine_linear_bary = nir_load_barycentric_pixel(b, 32, .interp_mode = INTERP_MODE_NOPERSPECTIVE);
      s->coarse_linear_bary = sw_vrs_coarse_avg(b, s->fine_linear_bary, s->rate_x, s->rate_y);
   }

   if (s->uses_point_coord) {
      s->fine_point_coord = nir_load_point_coord(b);
      s->coarse_point_coord = sw_vrs_coarse_avg(b, s->fine_point_coord, s->rate_x, s->rate_y);
   }

   /* Clone pure slices for explicit ddx/ddy intrinsics into WQM prologue. */
   util_dynarray_foreach (&s->deriv_instrs, nir_intrinsic_instr *, intr_ptr) {
      nir_intrinsic_instr *intr = *intr_ptr;
      nir_def *fine_val = clone_slice_def(b, s, s->fine_clone_map, intr->src[0].ssa, false);
      bool dx = is_deriv_x(intr->intrinsic);
      nir_def *deriv = NULL;
      sw_vrs_compute_coarse_derivs(b, s, fine_val, intr->def.num_components, dx, !dx, true,
                                   dx ? &deriv : NULL, dx ? NULL : &deriv);
      if (intr->def.bit_size != 32)
         deriv = nir_f2fN(b, deriv, intr->def.bit_size);
      _mesa_hash_table_insert(s->deriv_replacements, intr, deriv);
   }

   /* Clone pure coordinate slices for implicit-LOD textures (tex, txb, lod). */
   util_dynarray_foreach (&s->implicit_tex_instrs, nir_tex_instr *, tex_ptr) {
      nir_tex_instr *tex = *tex_ptr;
      int coord_idx = nir_tex_instr_src_index(tex, nir_tex_src_coord);
      assert(coord_idx >= 0);

      nir_def *orig_coord = tex->src[coord_idx].src.ssa;
      unsigned grad_comps = tex->coord_components - (tex->is_array ? 1 : 0);
      assert(grad_comps >= 1 && grad_comps <= orig_coord->num_components);

      nir_def *fine_coord = clone_slice_def(b, s, s->fine_clone_map, orig_coord, false);
      nir_def *coarse_ddx = NULL;
      nir_def *coarse_ddy = NULL;
      sw_vrs_compute_coarse_derivs(b, s, fine_coord, grad_comps, true, true, true, &coarse_ddx, &coarse_ddy);

      if (tex->op == nir_texop_lod) {
         /* Reconstruct synthetic quad coordinates around u_coarse so HW image_get_lod
          * sees exact (coarse_ddx, coarse_ddy) across the 2x2 quad in WQM. */
         for (unsigned i = 0; i < tex->num_srcs; i++)
            clone_slice_def(b, s, s->coarse_clone_map, tex->src[i].src.ssa, true);

         nir_def *u_coarse = _mesa_hash_table_search(s->coarse_clone_map, orig_coord)->data;
         nir_def *qx = nir_bcsel(b, nir_ine_imm(b, nir_iand_imm(b, s->q, 1), 0),
                                 nir_imm_float(b, 0.5f), nir_imm_float(b, -0.5f));
         nir_def *qy = nir_bcsel(b, nir_ine_imm(b, nir_iand_imm(b, s->q, 2), 0),
                                 nir_imm_float(b, 0.5f), nir_imm_float(b, -0.5f));

         nir_def *synth_comps[NIR_MAX_VEC_COMPONENTS];
         for (unsigned c = 0; c < u_coarse->num_components; c++) {
            nir_def *uc = nir_channel(b, u_coarse, c);
            if (c < grad_comps) {
               nir_def *uc32 = uc->bit_size == 32 ? uc : nir_f2f32(b, uc);
               nir_def *dx_c = nir_channel(b, coarse_ddx, c);
               nir_def *dy_c = nir_channel(b, coarse_ddy, c);
               nir_def *sc = nir_fadd(b, uc32, nir_fadd(b, nir_fmul(b, qx, dx_c), nir_fmul(b, qy, dy_c)));
               synth_comps[c] = uc->bit_size == 32 ? sc : nir_f2fN(b, sc, uc->bit_size);
            } else {
               synth_comps[c] = uc;
            }
         }
         nir_def *u_synth = nir_vec(b, synth_comps, u_coarse->num_components);

         nir_instr *cloned = nir_instr_clone_deep(s->nir, &tex->instr, s->coarse_clone_map);
         nir_tex_instr *cloned_lod = nir_instr_as_tex(cloned);
         int cloned_coord_idx = nir_tex_instr_src_index(cloned_lod, nir_tex_src_coord);
         nir_builder_instr_insert(b, cloned);
         nir_src_rewrite(&cloned_lod->src[cloned_coord_idx].src, u_synth);
         _mesa_hash_table_insert(s->lod_replacements, tex, &cloned_lod->def);
      } else {
         struct sw_vrs_tex_grads *grads = ralloc(s->tex_grads_map, struct sw_vrs_tex_grads);
         grads->ddx = coarse_ddx;
         grads->ddy = coarse_ddy;
         _mesa_hash_table_insert(s->tex_grads_map, tex, grads);
      }
   }
}

static void
rewrite_full_mode_body(struct sw_vrs_state *s, nir_if *if_leader)
{
   nir_builder b = nir_builder_create(s->impl);

   nir_foreach_block_in_cf_node (block, &if_leader->cf_node) {
      nir_foreach_instr_safe (instr, block) {
         if (instr->type == nir_instr_type_intrinsic) {
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);

            if (is_deriv_intrinsic(intr->intrinsic)) {
               struct hash_entry *e = _mesa_hash_table_search(s->deriv_replacements, intr);
               assert(e != NULL);
               nir_def_rewrite_uses(&intr->def, e->data);
               nir_instr_remove(instr);
               continue;
            }

            nir_def *coarse_sv = map_sysval_for_clone(s, intr, true);
            if (coarse_sv) {
               nir_def_rewrite_uses(&intr->def, coarse_sv);
               nir_instr_remove(instr);
               continue;
            }

            switch (intr->intrinsic) {
            case nir_intrinsic_load_barycentric_at_offset: {
               b.cursor = nir_before_instr(instr);
               nir_def *res = eval_barycentric_at_offset(&b, s, intr->src[0].ssa, nir_intrinsic_interp_mode(intr), true);
               nir_def_rewrite_uses(&intr->def, res);
               nir_instr_remove(instr);
               break;
            }
            case nir_intrinsic_terminate:
            case nir_intrinsic_demote:
               b.cursor = nir_before_instr(instr);
               nir_store_var(&b, s->discarded_var, nir_imm_int(&b, 1), 0x1);
               intr->intrinsic = nir_intrinsic_demote;
               break;
            case nir_intrinsic_terminate_if:
            case nir_intrinsic_demote_if: {
               b.cursor = nir_before_instr(instr);
               nir_def *cond = intr->src[0].ssa;
               nir_def *prev = nir_load_var(&b, s->discarded_var);
               nir_store_var(&b, s->discarded_var,
                             nir_bcsel(&b, cond, nir_imm_int(&b, 1), prev), 0x1);
               intr->intrinsic = nir_intrinsic_demote_if;
               break;
            }
            case nir_intrinsic_store_output:
               if (nir_intrinsic_io_semantics(intr).location == FRAG_RESULT_SAMPLE_MASK) {
                  b.cursor = nir_before_instr(instr);
                  nir_store_var(&b, s->sample_mask_out_var, nir_channel(&b, intr->src[0].ssa, 0), 0x1);
                  nir_instr_remove(instr);
               } else {
                  redirect_color_store(&b, s, intr);
               }
               break;
            default:
               break;
            }
         } else if (instr->type == nir_instr_type_tex) {
            nir_tex_instr *tex = nir_instr_as_tex(instr);
            if (tex->op == nir_texop_lod) {
               struct hash_entry *e = _mesa_hash_table_search(s->lod_replacements, tex);
               assert(e != NULL);
               nir_def_rewrite_uses(&tex->def, e->data);
               nir_instr_remove(instr);
            } else if (tex->op == nir_texop_tex || tex->op == nir_texop_txb) {
               struct hash_entry *e = _mesa_hash_table_search(s->tex_grads_map, tex);
               assert(e != NULL);
               struct sw_vrs_tex_grads *grads = e->data;
               nir_def *ddx = grads->ddx;
               nir_def *ddy = grads->ddy;

               b.cursor = nir_before_instr(instr);
               if (tex->op == nir_texop_txb) {
                  nir_def *bias = nir_steal_tex_src(tex, nir_tex_src_bias);
                  assert(bias != NULL);
                  nir_def *bias32 = bias->bit_size == 32 ? bias : nir_f2f32(&b, bias);
                  nir_def *clamped = nir_fclamp(&b, bias32, nir_imm_float(&b, -16.0f), nir_imm_float(&b, 16.0f));
                  nir_def *bias_scale = nir_fexp2(&b, clamped);
                  ddx = nir_fmul(&b, ddx, bias_scale);
                  ddy = nir_fmul(&b, ddy, bias_scale);
               }

               tex->op = nir_texop_txd;
               nir_tex_instr_add_src(tex, nir_tex_src_ddx, ddx);
               nir_tex_instr_add_src(tex, nir_tex_src_ddy, ddy);
            }
         }
      }
   }
}

static void
apply_fallback_mode(struct sw_vrs_state *s, nir_block *body_start)
{
   nir_builder b = nir_builder_create(s->impl);
   struct util_dynarray guarded_ops = UTIL_DYNARRAY_INIT;

   /* Collect side-effecting writes/atomics and wave subgroup ops, and perform
    * in-place rewrites (derivatives scaled by coarse pixel dimensions,
    * terminate -> demote, load_frag_shading_rate / load_sample_mask_in lowered,
    * MRT and sample-mask stores redirected). */
   bool seen_start = false;
   nir_foreach_block (block, s->impl) {
      if (!seen_start) {
         if (block == body_start)
            seen_start = true;
         else
            continue;
      }
      nir_foreach_instr_safe (instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);

         if (intr->intrinsic == nir_intrinsic_load_frag_shading_rate) {
            nir_def_rewrite_uses(&intr->def, s->vrs_rate_vk);
            nir_instr_remove(instr);
         } else if (intr->intrinsic == nir_intrinsic_load_sample_mask_in) {
            nir_def_rewrite_uses(&intr->def, s->coarse_sample_mask_in);
            nir_instr_remove(instr);
         } else if (intr->intrinsic == nir_intrinsic_load_barycentric_at_offset) {
            /* In Fallback Mode all fine lanes run so derivatives across the fine 2x2 quad
             * stay non-zero; use fine-pixel pull-model / linear barycentric base matching
             * fine load_barycentric_pixel. */
            b.cursor = nir_before_instr(instr);
            nir_def *res = eval_barycentric_at_offset(&b, s, intr->src[0].ssa, nir_intrinsic_interp_mode(intr), false);
            nir_def_rewrite_uses(&intr->def, res);
            nir_instr_remove(instr);
         } else if (is_deriv_intrinsic(intr->intrinsic)) {
            b.cursor = nir_after_instr(instr);
            nir_def *scale = is_deriv_x(intr->intrinsic) ? s->scale_x : s->scale_y;
            if (intr->def.bit_size != 32)
               scale = nir_f2fN(&b, scale, intr->def.bit_size);
            nir_def *scaled = nir_fmul(&b, &intr->def, scale);
            nir_def_rewrite_uses_after(&intr->def, scaled);
         } else if (intr->intrinsic == nir_intrinsic_terminate || intr->intrinsic == nir_intrinsic_demote ||
                    intr->intrinsic == nir_intrinsic_terminate_if || intr->intrinsic == nir_intrinsic_demote_if) {
            /* In fallback mode the body executes on all lanes: gate discard strictly to the leader
             * so a non-leader lane cannot kill itself independently; record discard in the 32-bit
             * local var BEFORE demote_if so the epilogue broadcasts it via 32-bit WQM DPP. */
            bool is_cond = (intr->intrinsic == nir_intrinsic_terminate_if ||
                            intr->intrinsic == nir_intrinsic_demote_if);
            b.cursor = nir_before_instr(instr);
            nir_def *cond = is_cond ? nir_iand(&b, s->is_leader, intr->src[0].ssa) : s->is_leader;
            nir_def *prev = nir_load_var(&b, s->discarded_var);
            nir_store_var(&b, s->discarded_var,
                          nir_bcsel(&b, cond, nir_imm_int(&b, 1), prev), 0x1);
            nir_demote_if(&b, cond);
            nir_instr_remove(instr);
         } else if (intr->intrinsic == nir_intrinsic_store_output) {
            if (nir_intrinsic_io_semantics(intr).location == FRAG_RESULT_SAMPLE_MASK) {
               b.cursor = nir_before_instr(instr);
               nir_def *prev = nir_load_var(&b, s->sample_mask_out_var);
               nir_store_var(&b, s->sample_mask_out_var,
                             nir_bcsel(&b, s->is_leader, nir_channel(&b, intr->src[0].ssa, 0), prev), 0x1);
               nir_instr_remove(instr);
            } else {
               redirect_color_store(&b, s, intr);
            }
         } else if (is_side_effect_mem_write(intr) || is_wave_subgroup_op(intr->intrinsic)) {
            util_dynarray_append(&guarded_ops, intr);
         }
      }
   }

   /* Guard each side-effecting UAV/image store, atomic, or wave subgroup op with
    * if (is_leader), broadcasting results across the coarse group. */
   util_dynarray_foreach (&guarded_ops, nir_intrinsic_instr *, intr_ptr) {
      nir_intrinsic_instr *intr = *intr_ptr;
      bool has_dest = nir_intrinsic_infos[intr->intrinsic].has_dest;

      b.cursor = nir_before_instr(&intr->instr);
      if (has_dest) {
         unsigned comps = intr->def.num_components;
         unsigned bit_size = intr->def.bit_size;
         const struct glsl_type *type =
            glsl_vector_type(bit_size == 1 ? GLSL_TYPE_BOOL
                             : bit_size == 8 ? GLSL_TYPE_UINT8
                             : bit_size == 16 ? GLSL_TYPE_UINT16
                             : bit_size == 64 ? GLSL_TYPE_UINT64
                             : GLSL_TYPE_UINT,
                             comps);
         nir_variable *tmp = nir_local_variable_create(s->impl, type, "sw_vrs_guarded_res");
         nir_store_var(&b, tmp, nir_undef(&b, comps, bit_size), nir_component_mask(comps));

         nir_if *nif = nir_push_if(&b, s->is_leader);
         nir_instr_remove(&intr->instr);
         nir_builder_instr_insert(&b, &intr->instr);
         nir_store_var(&b, tmp, nir_undef(&b, comps, bit_size), nir_component_mask(comps));
         nir_intrinsic_instr *store_tmp =
            nir_instr_as_intrinsic(nir_block_last_instr(nir_cursor_current_block(b.cursor)));
         nir_pop_if(&b, nif);

         nir_def *bcast = sw_vrs_broadcast(&b, s, nir_load_var(&b, tmp));
         nir_def_rewrite_uses(&intr->def, bcast);
         nir_src_rewrite(&store_tmp->src[1], &intr->def);
      } else {
         nir_if *nif = nir_push_if(&b, s->is_leader);
         nir_instr_remove(&intr->instr);
         nir_builder_instr_insert(&b, &intr->instr);
         nir_pop_if(&b, nif);
      }
   }

   util_dynarray_fini(&guarded_ops);
}

static bool
lower_sw_vrs(nir_shader *nir, bool tier2, uint16_t rate_route, bool lower_1bit_sample_mask_to_discard, uint8_t fixed_rate)
{
   assert(nir->info.stage == MESA_SHADER_FRAGMENT);
   assert(!tier2 || rate_route < RADV_RATE_LIMIT);

   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   struct sw_vrs_state s = {
      .nir = nir,
      .impl = impl,
      .lower_1bit_sample_mask_to_discard = lower_1bit_sample_mask_to_discard,
      .deriv_instrs = UTIL_DYNARRAY_INIT,
      .implicit_tex_instrs = UTIL_DYNARRAY_INIT,
      .output_slots = UTIL_DYNARRAY_INIT,
   };

   scan_original_shader(&s);

   /* Tier 1 declines Fallback Mode on any wave subgroup op. Tier 2 wraps top-level
    * wave subgroup ops in if (is_leader) + quad broadcast, and declines cleanly to 1x1
    * when Fallback Mode sees nested-CF subgroup ops, helper queries, discard + subgroup
    * ops, or maximally_reconverges. */
   const bool fallback_blocked =
      !tier2 ? s.has_wave_subgroup_op
             : (s.has_nested_subgroup_op || s.uses_helper_invocation ||
                (s.has_discard && s.has_wave_subgroup_op) || nir->info.maximally_reconverges);
   if (s.has_non_hoistable_deriv && fallback_blocked) {
      util_dynarray_fini(&s.deriv_instrs);
      util_dynarray_fini(&s.implicit_tex_instrs);
      util_dynarray_fini(&s.output_slots);
      return nir_no_progress(impl);
   }

   /* Ensure no early returns exist before wrapping the body in if (is_leader). */
   if (nir_lower_returns(nir)) {
      util_dynarray_clear(&s.deriv_instrs);
      util_dynarray_clear(&s.implicit_tex_instrs);
      s.uses_pixel_coord = false;
      s.uses_frag_coord_xy = false;
      s.uses_frag_coord = false;
      s.uses_frag_coord_z = false;
      s.uses_frag_coord_w_rcp = false;
      s.uses_persp_pixel = false;
      s.uses_linear_pixel = false;
      s.uses_at_offset_smooth = false;
      s.uses_at_offset_linear = false;
      s.uses_point_coord = false;
      s.uses_sample_mask_in = false;
      s.has_sample_mask_out = false;
      s.has_discard = false;
      s.has_non_hoistable_deriv = false;
      s.has_wave_subgroup_op = false;
      s.has_nested_subgroup_op = false;
      s.uses_helper_invocation = false;
      scan_original_shader(&s);

      const bool post_fallback_blocked =
         !tier2 ? s.has_wave_subgroup_op
                : (s.has_nested_subgroup_op || s.uses_helper_invocation ||
                   (s.has_discard && s.has_wave_subgroup_op) || nir->info.maximally_reconverges);
      if (s.has_non_hoistable_deriv && post_fallback_blocked) {
         util_dynarray_fini(&s.deriv_instrs);
         util_dynarray_fini(&s.implicit_tex_instrs);
         util_dynarray_fini(&s.output_slots);
         return nir_no_progress(impl);
      }
   }

   nir_builder b = nir_builder_at(nir_before_impl(impl));
   emit_common_prologue(&b, &s, tier2, tier2 ? rate_route : RADV_RATE_NONE, fixed_rate);

   if (s.has_discard) {
      s.discarded_var = nir_local_variable_create(impl, glsl_uint_type(), "sw_vrs_discarded");
      nir_store_var(&b, s.discarded_var, nir_imm_int(&b, 0), 0x1);
   }
   if (s.has_sample_mask_out) {
      s.sample_mask_out_var = nir_local_variable_create(impl, glsl_uint_type(), "sw_vrs_sample_mask_out");
      nir_store_var(&b, s.sample_mask_out_var, nir_imm_int(&b, 0xffffffffu), 0x1);
   }

   if (!s.has_non_hoistable_deriv) {
      s.fine_clone_map = _mesa_pointer_hash_table_create(NULL);
      s.coarse_clone_map = _mesa_pointer_hash_table_create(NULL);
      s.deriv_replacements = _mesa_pointer_hash_table_create(NULL);
      s.tex_grads_map = _mesa_pointer_hash_table_create(NULL);
      s.lod_replacements = _mesa_pointer_hash_table_create(NULL);

      emit_full_mode_inputs_and_derivs(&b, &s);

      /* Pre-create output local variables in the prologue before extracting the body. */
      nir_block *body_start = nir_cursor_current_block(b.cursor);
      precreate_output_slot_vars(&b, &s, body_start);

      nir_cf_list body;
      nir_cf_extract(&body, b.cursor, nir_after_impl(impl));

      /* Reset cursor after nir_cf_extract: when the prologue emitted 0 instructions after
       * emit_common_prologue's nir_pop_if (e.g. zero-input, zero-output UAV-only PS),
       * b.cursor may point into the extracted block and cause a CF-tree cycle on reinsert. */
      b.cursor = nir_after_impl(impl);
      nir_if *if_leader = nir_push_if(&b, s.is_leader);
      nir_cf_reinsert(&body, b.cursor);
      nir_pop_if(&b, if_leader);

      rewrite_full_mode_body(&s, if_leader);

      b.cursor = nir_after_cf_node(&if_leader->cf_node);
      emit_epilogue_discard_and_outputs(&b, &s);

      _mesa_hash_table_destroy(s.fine_clone_map, NULL);
      _mesa_hash_table_destroy(s.coarse_clone_map, NULL);
      _mesa_hash_table_destroy(s.deriv_replacements, NULL);
      ralloc_free(s.tex_grads_map);
      _mesa_hash_table_destroy(s.lod_replacements, NULL);
   } else {
      nir_block *body_start = nir_cursor_current_block(b.cursor);
      precreate_output_slot_vars(&b, &s, body_start);

      apply_fallback_mode(&s, body_start);

      b.cursor = nir_after_impl(impl);
      emit_epilogue_discard_and_outputs(&b, &s);
   }

   util_dynarray_fini(&s.deriv_instrs);
   util_dynarray_fini(&s.implicit_tex_instrs);
   util_dynarray_fini(&s.output_slots);

   /* Lowered SW-VRS shaders replace implicit-LOD tex/txb and ddx/ddy with txd and
    * quad_swap/quad_broadcast ops (for coarse derivatives, coarse averages, and leader
    * discard broadcast). Those ops do not enable WQM helper lanes in ACO on their own,
    * so require full quads explicitly.
    */
   nir->info.fs.require_full_quads = true;

   return nir_progress(true, impl, nir_metadata_none);
}

bool
radv_nir_lower_sw_vrs(nir_shader *nir, bool tier2, uint16_t rate_route, bool lower_1bit_sample_mask_to_discard)
{
   return lower_sw_vrs(nir, tier2, rate_route, lower_1bit_sample_mask_to_discard, 0);
}

bool
radv_nir_lower_sw_vrs_fixed(nir_shader *nir, uint8_t rate, bool lower_1bit_sample_mask_to_discard)
{
   assert(rate >= 1 && rate <= 3);
   /* Only the rate source changes. Keep Tier 2 coverage, query and subgroup rules. */
   return lower_sw_vrs(nir, true, RADV_RATE_NONE, lower_1bit_sample_mask_to_discard, rate);
}
