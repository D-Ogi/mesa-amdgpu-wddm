/* SPDX-License-Identifier: MIT */
#pragma once

#include "nir/nir_builder.h"
#include "radv_bc250_vrs_state.h"
#include "ac_nir.h"

/* Tile coordinates are in framebuffer space, with layer zero relative to the
 * view for a 2D array image. The uniform branches belong to the prologue.
 * ABI lowering only inserts straight-line code into the selected block.
 */
static inline nir_def *
radv_bc250_vrs_tile_abi(nir_builder *b, nir_def *state_ptr, nir_def *coord)
{
   assert(coord->bit_size == 32 && (coord->num_components == 2 || coord->num_components == 3));
   nir_def *offset = nir_imm_int(b, offsetof(struct radv_bc250_sw_vrs_state_buf, image));
   nir_def *image = ac_nir_load_smem(b, 8, state_ptr, offset, 16, 0);
   nir_tex_instr *fetch = nir_tex_instr_create(b->shader, 3);
   fetch->op = nir_texop_txf;
   fetch->sampler_dim = GLSL_SAMPLER_DIM_2D;
   fetch->is_array = coord->num_components == 3;
   fetch->coord_components = coord->num_components;
   fetch->dest_type = nir_type_uint32;
   fetch->src[0] = nir_tex_src_for_ssa(nir_tex_src_texture_handle, image);
   fetch->src[1] = nir_tex_src_for_ssa(nir_tex_src_coord, coord);
   fetch->src[2] = nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_int(b, 0));
   nir_def_init(&fetch->instr, &fetch->def, 4, 32);
   nir_builder_instr_insert(b, &fetch->instr);
   return nir_channel(b, &fetch->def, 0);
}
