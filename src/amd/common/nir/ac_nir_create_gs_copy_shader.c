/*
 * Copyright © 2021 Valve Corporation
 *
 * SPDX-License-Identifier: MIT
 */
/* Changes for Nagi (amdgpu-wddm): Copyright (c) 2026 D-Ogi. PolyForm Noncommercial License 1.0.0, see NOTICE. */

#include "ac_nir.h"
#include "ac_nir_helpers.h"
#include "ac_pgp_so.h"
#include "amdgfxregs.h"

#include "nir_builder.h"
#include "nir_xfb_info.h"

static void
ac_nir_export_gs_raster_parameters(nir_builder *b, unsigned stream,
                                    const nir_xfb_info *info, ac_nir_prerast_out *out)
{
   nir_def *table = info ? nir_load_streamout_buffer_amd(b, .base = 4) : NULL;
   nir_def *zero = nir_imm_int(b, 0);
   for (unsigned reg = 0; reg < 32; reg++) {
      nir_def *values[4];
      for (unsigned component = 0; component < 4; component++) {
         nir_def *value = zero;
         if (info) {
            nir_def *source = nir_load_buffer_amd(b, 1, 32, table, zero, zero, zero,
               .base = offsetof(struct bc250_pgp_so_table, raster_source) + 4 * (reg * 4 + component),
               .access = ACCESS_CAN_REORDER | ACCESS_NON_WRITEABLE, .align_mul = 4);
            for (unsigned i = 0; i < info->output_count; i++) {
               const nir_xfb_output_info *o = &info->outputs[i];
               if (info->buffer_to_stream[o->buffer] != stream)
                  continue;
               u_foreach_bit(c, o->component_mask) {
                  nir_def *candidate = out->outputs[o->location][c];
                  if (!candidate)
                     continue;
                  if (o->data_is_16bit) {
                     candidate = o->high_16bits ? nir_unpack_32_2x16_split_y(b, candidate)
                                                : nir_unpack_32_2x16_split_x(b, candidate);
                     if (o->mediump)
                        candidate = nir_convert_to_bit_size(b, candidate, o->mediump_upconvert_type, 32);
                  }
                  unsigned index = o->buffer * 128 + o->offset / 4 + c - o->component_offset;
                  value = nir_bcsel(b, nir_ieq_imm(b, source, index), candidate, value);
               }
            }
         }
         values[component] = value;
      }
      nir_export_amd(b, nir_vec(b, values, 4), .target = V_008DFC_SQ_EXP_PARAM + reg,
                     .enabled_channels = 15);
   }
}

nir_shader *
ac_nir_create_gs_copy_shader(const nir_shader *gs_nir, ac_nir_lower_legacy_gs_options *options,
                             ac_nir_prerast_out out[4], const uint64_t outputs_written[4],
                             const uint16_t outputs_written_16bit[4])
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, gs_nir->options, "gs_copy");

   b.shader->info.api_subgroup_size = 64;
   b.shader->info.max_subgroup_size = 64;
   b.shader->info.min_subgroup_size = 64;
   b.shader->info.outputs_written = gs_nir->info.outputs_written;
   b.shader->info.bc250_pgp_so_capture = gs_nir->info.bc250_pgp_so_capture;
   b.shader->info.outputs_written_16bit = gs_nir->info.outputs_written_16bit;

   nir_def *gsvs_ring = nir_load_ring_gsvs_amd(&b);

   nir_xfb_info *info = ac_nir_get_sorted_xfb_info(gs_nir);
   const unsigned raster_stream = options->rasterized_stream < 4 ? options->rasterized_stream : 0;
   nir_def *stream_id = NULL;
   if ((!options->disable_streamout && (info || b.shader->info.bc250_pgp_so_capture)) ||
       raster_stream > 0)
      stream_id = nir_ubfe_imm(&b, nir_load_streamout_config_amd(&b), 24, 2);

   nir_def *vtx_offset = nir_imul_imm(&b, nir_load_vertex_id_zero_base(&b), 4);
   nir_def *zero = nir_imm_zero(&b, 1, 32);

   for (unsigned stream = 0; stream < 4; stream++) {
      const bool has_xfb_stream =
         !options->disable_streamout && info && (info->streams_written & BITFIELD_BIT(stream));
      const bool has_pgp_stream = b.shader->info.bc250_pgp_so_capture &&
                                  (gs_nir->info.gs.active_stream_mask & BITFIELD_BIT(stream));
      const bool is_raster_stream = !b.shader->info.bc250_pgp_so_capture && stream == raster_stream;

      if (stream > 0 && (!stream_id || !(has_xfb_stream || has_pgp_stream || is_raster_stream)))
         continue;
      if (stream == 0 && stream_id && !(has_xfb_stream || has_pgp_stream || is_raster_stream))
         continue;

      if (stream_id)
         nir_push_if(&b, nir_ieq_imm(&b, stream_id, stream));

      unsigned offset = 0;
      uint64_t stream_outputs = 0;
      uint16_t stream_outputs_16bit = 0;
      ac_nir_prerast_out *stream_out = &out[stream];
      /* Each stream is a separate control-flow branch. Do not let an SSA value
       * from an earlier stream escape its defining branch through exports. */
      memset(stream_out->outputs, 0, sizeof(stream_out->outputs));

      u_foreach_bit64_two_masks(i, outputs_written[stream],
                                VARYING_SLOT_VAR0_16BIT, outputs_written_16bit[stream]) {
         u_foreach_bit (j, stream_out->infos[i].components_mask) {
            if (i >= VARYING_SLOT_VAR0_16BIT)
               stream_outputs_16bit |= BITFIELD_BIT(i - VARYING_SLOT_VAR0_16BIT);
            else
               stream_outputs |= BITFIELD64_BIT(i);

            if (ac_nir_is_const_output(stream_out, i, j)) {
               stream_out->outputs[i][j] = ac_nir_get_const_output(&b, stream_out, i, j);
               continue;
            }

            unsigned base = offset * gs_nir->info.gs.vertices_out * 16;
            stream_out->outputs[i][j] =
               nir_load_buffer_amd(&b, 1, 32, gsvs_ring, vtx_offset, zero, zero,
                                   .base = base,
                                   .access = ACCESS_COHERENT | ACCESS_NON_TEMPORAL |
                                             ACCESS_CAN_REORDER | ACCESS_CAN_SPECULATE);
            offset += 4;
         }
      }

      if (!options->disable_streamout && stream_id && info)
         ac_nir_emit_legacy_streamout(&b, stream, info, stream_out);

      /* This should be after streamout and before exports. */
      ac_nir_clamp_vertex_color_outputs(&b, stream_out);

      if (b.shader->info.bc250_pgp_so_capture) {
         nir_def *table = nir_load_streamout_buffer_amd(&b, .base = 4);
         nir_def *selected = nir_load_buffer_amd(&b, 1, 32, table, zero, zero, zero,
            .base = offsetof(struct bc250_pgp_so_table, rasterized_stream),
            .access = ACCESS_CAN_REORDER | ACCESS_NON_WRITEABLE, .align_mul = 4);
         /* Without a rasterized stream VGT_STRMOUT_CONFIG.RAST_STREAM stays 0 and the rasterizer discards
          * the primitives, but the vertices of stream 0 still need their position export, as in the copy
          * shader without the capture. A copy shader that exported no position hung the GPU (TDR). */
         nir_def *dyn_raster_stream = nir_bcsel(&b, nir_ult_imm(&b, selected, 4), selected, zero);
         nir_push_if(&b, nir_ieq_imm(&b, dyn_raster_stream, stream));
      }
      if (stream == raster_stream || b.shader->info.bc250_pgp_so_capture) {
         static const unsigned aliased_slots[] = {
            VARYING_SLOT_POS, VARYING_SLOT_LAYER, VARYING_SLOT_VIEWPORT,
            VARYING_SLOT_PRIMITIVE_ID, VARYING_SLOT_CLIP_DIST0, VARYING_SLOT_CLIP_DIST1,
         };
         nir_def *saved_outputs[ARRAY_SIZE(aliased_slots)][4];
         ac_nir_prerast_per_output_info saved_infos[ARRAY_SIZE(aliased_slots)];
         const bool alias_builtins = b.shader->info.bc250_pgp_so_capture || stream > 0;
         uint64_t raster_outputs = stream_outputs | VARYING_BIT_POS;
         if (alias_builtins) {
            for (unsigned i = 0; i < ARRAY_SIZE(aliased_slots); i++) {
               memcpy(saved_outputs[i], stream_out->outputs[aliased_slots[i]], sizeof(saved_outputs[i]));
               saved_infos[i] = stream_out->infos[aliased_slots[i]];
            }
            raster_outputs |= ac_nir_gs_alias_raster_builtins(&b, gs_nir, stream,
                                                              b.shader->info.bc250_pgp_so_capture,
                                                              stream_out);
         }
         unsigned clip_mask = 0;
         for (unsigned c = 0; c < 8; c++) {
            if (stream_out->outputs[VARYING_SLOT_CLIP_DIST0 + c / 4][c % 4])
               clip_mask |= BITFIELD_BIT(c);
         }
         ac_nir_export_position(&b, options->gfx_level, options->export_clipdist_mask & clip_mask, false,
                                options->write_pos_to_clipvertex,
                                !(options->has_param_exports || b.shader->info.bc250_pgp_so_capture),
                                options->force_vrs, raster_outputs,
                                stream_out, NULL);

         if (b.shader->info.bc250_pgp_so_capture) {
            ac_nir_export_gs_raster_parameters(&b, stream, info, stream_out);
         } else if (options->has_param_exports) {
            ac_nir_export_parameters(&b, options->param_offsets,
                                     raster_outputs,
                                     stream_outputs_16bit,
                                     stream_out);
         }

         if (alias_builtins) {
            for (unsigned i = 0; i < ARRAY_SIZE(aliased_slots); i++) {
               memcpy(stream_out->outputs[aliased_slots[i]], saved_outputs[i], sizeof(saved_outputs[i]));
               stream_out->infos[aliased_slots[i]] = saved_infos[i];
            }
         }
      }

      if (b.shader->info.bc250_pgp_so_capture)
         nir_pop_if(&b, NULL);

      if (stream_id)
         nir_push_else(&b, NULL);
   }

   b.shader->info.clip_distance_array_size = gs_nir->info.clip_distance_array_size;
   b.shader->info.cull_distance_array_size = gs_nir->info.cull_distance_array_size;

   /* The copy shader goes directly to ABI lowering and native compilation. */
   if (b.shader->info.bc250_pgp_so_capture) {
      nir_lower_vars_to_ssa(b.shader);
      nir_opt_dce(b.shader);
   }

   return b.shader;
}
