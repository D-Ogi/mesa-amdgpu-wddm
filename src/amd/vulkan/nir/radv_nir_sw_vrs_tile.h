/* SPDX-License-Identifier: MIT */
#pragma once

#include "nir/radv_nir_sw_vrs_tier2.h"
#include "radv_bc250_vrs_state.h"

static inline nir_def *
radv_bc250_vrs_tile(nir_builder *b, nir_def *ctrl)
{
   nir_def *zero = nir_imm_int(b, 0);
   nir_def *read_image = nir_ine_imm(b, nir_iand_imm(b, ctrl, RADV_BC250_VRS_IMAGE), 0);
   nir_if *enabled = nir_push_if(b, read_image);
   nir_def *pixel = nir_u2u32(b, nir_load_pixel_coord(b));
   nir_def *tile = nir_ushr_imm(b, pixel, 3);
   nir_def *array = nir_ine_imm(b, nir_iand_imm(b, ctrl, RADV_BC250_VRS_ARRAY), 0);
   nir_if *layered = nir_push_if(b, array);
   nir_def *xyz = nir_vec3(b, nir_channel(b, tile, 0), nir_channel(b, tile, 1), zero);
   nir_def *from_array = nir_load_bc250_sw_vrs_tile_amd(b, xyz);
   nir_push_else(b, layered);
   nir_def *from_2d = nir_load_bc250_sw_vrs_tile_amd(b, tile);
   nir_pop_if(b, layered);
   nir_def *rate = nir_if_phi(b, from_array, from_2d);
   nir_pop_if(b, enabled);
   return nir_if_phi(b, rate, zero);
}

static inline nir_def *
radv_bc250_vrs_effective_rate(nir_builder *b, nir_def *ctrl, nir_def *primitive)
{
   nir_def *draw = nir_iand_imm(b, ctrl, RADV_BC250_VRS_DRAW_MASK);
   nir_def *op0 = nir_iand_imm(b, nir_ushr_imm(b, ctrl, RADV_BC250_VRS_OP0_SHIFT), RADV_BC250_VRS_OP_MASK);
   nir_def *op1 = nir_iand_imm(b, nir_ushr_imm(b, ctrl, RADV_BC250_VRS_OP1_SHIFT), RADV_BC250_VRS_OP_MASK);
   nir_def *has_prim = nir_ine_imm(b, nir_iand_imm(b, ctrl, RADV_BC250_VRS_PRIMITIVE), 0);
   nir_def *prim = nir_bcsel(b, has_prim, radv_nir_bc250_vrs_input(b, primitive), nir_imm_int(b, 0));
   nir_def *attachment = radv_nir_bc250_vrs_input(b, radv_bc250_vrs_tile(b, ctrl));
   nir_def *mid = radv_nir_bc250_vrs_combine(b, op0, draw, prim);
   nir_def *result = radv_nir_bc250_vrs_combine(b, op1, mid, attachment);
   return radv_nir_bc250_vrs_finish(b, result, nir_imm_bool(b, false));
}
