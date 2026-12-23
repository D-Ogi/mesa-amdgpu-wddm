/* Copyright (c) 2026 D-Ogi */
/* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 */
/* Host unit tests for BD-483: multi-stream GSOut128 (up to 4 streams x 128 components)
 * across NIR generic passes, legacy GS + GS copy shader (GFX10-GFX10.3), and NGG GS
 * (GFX11-GFX12) with arbitrary rasterized_stream (0..3).
 */
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ac_gpu_info.h"
#include "ac_nir.h"
#include "ac_nir_helpers.h"
#include "amdgfxregs.h"
#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_xfb_info.h"
#include "nir/radv_nir.h"
#include "radv_bc250.h"
#include "radv_shader.h"
#include "radv_shader_graphics.h"
#include "radv_shader_info.h"
#include "util/ralloc.h"

/* Minimal link stubs required by radv_shader_info.c when linked into this standalone host test. */
bool
radv_nir_tex_is_msaa_fbfetch(const nir_tex_instr *tex)
{
   (void)tex;
   return false;
}

unsigned
radv_map_io_driver_location(unsigned semantic)
{
   return semantic;
}

bool
radv_bc250_autocull_size_policy(const struct radv_compiler_info *compiler_info,
                                unsigned prims, unsigned wave, unsigned lanes)
{
   (void)compiler_info;
   (void)prims;
   (void)wave;
   (void)lanes;
   return false;
}

bool
radv_shader_should_clear_lds(const struct radv_compiler_info *compiler_info, const nir_shader *shader)
{
   (void)compiler_info;
   (void)shader;
   return false;
}

unsigned
radv_compute_spi_ps_input(const struct radv_compiler_info *compiler_info,
                          const struct radv_graphics_state_key *gfx_state,
                          const struct radv_shader_info *info)
{
   (void)compiler_info;
   (void)gfx_state;
   (void)info;
   return 0;
}

void
radv_get_tess_wg_info(const struct radv_compiler_info *compiler_info, const ac_nir_tess_io_info *io_info,
                      unsigned tcs_vertices_out, unsigned tcs_num_input_vertices, unsigned tcs_num_lds_inputs,
                      unsigned *num_patches_per_wg, unsigned *lds_size)
{
   (void)compiler_info;
   (void)io_info;
   (void)tcs_vertices_out;
   (void)tcs_num_input_vertices;
   (void)tcs_num_lds_inputs;
   if (num_patches_per_wg)
      *num_patches_per_wg = 1;
   if (lds_size)
      *lds_size = 0;
}

bool
radv_consider_culling(const struct radv_compiler_info *compiler_info, struct nir_shader *nir,
                      uint64_t ps_inputs_read, unsigned num_vertices_per_primitive,
                      const struct radv_shader_info *info, const struct radv_graphics_state_key *gfx_state)
{
   (void)compiler_info;
   (void)nir;
   (void)ps_inputs_read;
   (void)num_vertices_per_primitive;
   (void)info;
   (void)gfx_state;
   return false;
}

static unsigned checks, failures;

#define CHECK(cond)                                                                                \
   do {                                                                                            \
      checks++;                                                                                    \
      if (!(cond)) {                                                                               \
         failures++;                                                                               \
         fprintf(stderr, "FAIL %s:%u: %s\n", __func__, __LINE__, #cond);                           \
      }                                                                                            \
   } while (0)

static unsigned
stream_pos_slot(unsigned stream)
{
   return stream ? AC_NIR_GS_STREAM_POS_SLOT(stream) : VARYING_SLOT_POS;
}

/* Build a multi-stream GS writing 128 scalar 32-bit components per active stream
 * (pos slot + VARYING_SLOT_VAR1..VAR31 = 32 vec4s = 128 components per stream)
 * with per-stream XFB buffers (stream s -> buffer s, stride 512 bytes).
 */
static nir_shader *
build_multistream_gs(const nir_shader_compiler_options *options, unsigned stream_mask,
                     unsigned vertices_out, enum mesa_prim output_prim, bool bc250_pgp_so_capture)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_GEOMETRY, options, "gs_multistream");
   nir_shader *nir = b.shader;

   nir->info.gs.input_primitive = MESA_PRIM_POINTS;
   nir->info.gs.output_primitive = output_prim;
   nir->info.gs.vertices_in = 1;
   nir->info.gs.vertices_out = vertices_out;
   nir->info.gs.invocations = 1;
   nir->info.gs.active_stream_mask = stream_mask;
   nir->info.bc250_pgp_so_capture = bc250_pgp_so_capture;
   nir->info.api_subgroup_size = 64;
   nir->info.min_subgroup_size = 64;
   nir->info.max_subgroup_size = 64;

   const unsigned num_streams = util_bitcount(stream_mask);
   const unsigned outputs_per_stream = 32; /* pos + VAR1..VAR31 */
   const unsigned total_xfb_outputs = num_streams * outputs_per_stream;
   nir_xfb_info *xfb =
      rzalloc_size(nir, nir_xfb_info_size(total_xfb_outputs));
   xfb->output_count = total_xfb_outputs;
   xfb->buffers_written = stream_mask;
   xfb->streams_written = stream_mask;

   unsigned xfb_idx = 0;
   u_foreach_bit (s, stream_mask) {
      xfb->buffer_to_stream[s] = s;
      xfb->buffers[s].stride = 128 * 4;
      xfb->buffers[s].varying_count = outputs_per_stream;

      for (unsigned k = 0; k < outputs_per_stream; k++) {
         nir_xfb_output_info *o = &xfb->outputs[xfb_idx++];
         o->buffer = s;
         o->offset = k * 16;
         o->location = (k == 0) ? stream_pos_slot(s) : (VARYING_SLOT_VAR0 + k);
         o->component_offset = 0;
         o->component_mask = 0xf;
      }
   }
   nir->xfb_info = xfb;

   nir_def *base_val = nir_load_local_invocation_index(&b);

   for (unsigned v = 0; v < vertices_out; v++) {
      u_foreach_bit (s, stream_mask) {
         for (unsigned k = 0; k < outputs_per_stream; k++) {
            const unsigned loc = (k == 0) ? stream_pos_slot(s) : (VARYING_SLOT_VAR0 + k);
            nir_io_semantics sem = {0};
            sem.location = loc;
            sem.num_slots = 1;
            sem.gs_streams = s; /* scalar store: component 0 carries stream s */

            for (unsigned c = 0; c < 4; c++) {
               nir_def *val = nir_iadd_imm(&b, base_val, (s << 16) | (v << 12) | (k << 4) | c);
               nir_store_output(&b, val, nir_imm_int(&b, 0), .base = k, .component = c,
                                .write_mask = 1, .src_type = nir_type_uint32, .io_semantics = sem);
            }
         }
         nir_emit_vertex(&b, .stream_id = s);
         nir_end_primitive(&b, .stream_id = s);
      }
   }

   nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));
   nir_validate_shader(nir, "built multistream GS");
   return nir;
}

static void
test_nir_xfb_and_vectorize_4stream(const nir_shader_compiler_options *options)
{
   nir_shader *gs = build_multistream_gs(options, 0xf, 1, MESA_PRIM_POINTS, false);

   /* 1. Verify no phantom builtin bits in outputs_written. */
   CHECK(!(gs->info.outputs_written & (VARYING_BIT_PSIZ | VARYING_BIT_LAYER | VARYING_BIT_VIEWPORT)));

   /* 2. nir_io_add_intrinsic_xfb_info must tag each stream's stores with its own buffer only. */
   CHECK(nir_io_add_intrinsic_xfb_info(gs));
   unsigned scalar_counts[4] = {0};
   nir_foreach_block (block, nir_shader_get_entrypoint(gs)) {
      nir_foreach_instr (instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_store_output)
            continue;
         nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
         unsigned s = sem.gs_streams & 0x3;
         unsigned comp = nir_intrinsic_component(intr);
         nir_io_xfb xfb = nir_intrinsic_io_xfb(intr);
         CHECK(xfb.out[comp].num_components == 1);
         CHECK(xfb.out[comp].buffer == s);
         scalar_counts[s]++;
      }
   }
   for (unsigned s = 0; s < 4; s++)
      CHECK(scalar_counts[s] == 128);

   /* 3. nir_opt_vectorize_io must vectorize within each stream without cross-stream merge/DCE. */
   nir_opt_vectorize_io(gs, nir_var_shader_out, false);
   nir_validate_shader(gs, "after nir_opt_vectorize_io on 4-stream GSOut128");

   unsigned vec_comps[4] = {0};
   nir_foreach_block (block, nir_shader_get_entrypoint(gs)) {
      nir_foreach_instr (instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_store_output)
            continue;
         nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
         unsigned wm = nir_intrinsic_write_mask(intr);
         unsigned comp_off = nir_intrinsic_component(intr);
         nir_io_xfb xfb = nir_intrinsic_io_xfb(intr);
         unsigned first_stream = sem.gs_streams & 0x3;
         u_foreach_bit (i, wm) {
            unsigned s = (sem.gs_streams >> (i * 2)) & 0x3;
            CHECK(s == first_stream);
            vec_comps[s]++;
         }
         CHECK(xfb.out[comp_off].buffer == first_stream);
         CHECK(xfb.out[comp_off].num_components == util_bitcount(wm));
      }
   }
   for (unsigned s = 0; s < 4; s++)
      CHECK(vec_comps[s] == 128);

   /* 4. Recreating XFB info from intrinsics preserves all 4 streams and 4 buffers. */
   nir_gather_xfb_info_from_intrinsics(gs);
   CHECK(gs->xfb_info != NULL);
   CHECK(gs->xfb_info->buffers_written == 0xf);
   CHECK(gs->xfb_info->streams_written == 0xf);
   for (unsigned s = 0; s < 4; s++)
      CHECK(gs->xfb_info->buffer_to_stream[s] == s);

   /* 5. ac_nir_opt_varyings_preserving_gs_raster_map skips multi-stream GS -> FS. */
   nir_builder fb = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, options, "fs_dummy");
   CHECK(ac_nir_opt_varyings_preserving_gs_raster_map(gs, fb.shader) == 0);

   ralloc_free(fb.shader);
   ralloc_free(gs);
   printf("ok  test_nir_xfb_and_vectorize_4stream\n");
}

static void
test_legacy_gs_case(const nir_shader_compiler_options *options, unsigned stream_mask,
                    unsigned raster_stream, bool pgp_capture, enum amd_gfx_level gfx_level)
{
   nir_shader *gs = build_multistream_gs(options, stream_mask, 1, MESA_PRIM_POINTS, pgp_capture);
   CHECK(nir_io_add_intrinsic_xfb_info(gs));
   nir_lower_gs_intrinsics(gs, nir_lower_gs_intrinsics_per_stream);
   nir_validate_shader(gs, "after nir_lower_gs_intrinsics (legacy)");

   uint8_t param_offsets[NUM_TOTAL_VARYING_SLOTS];
   memset(param_offsets, AC_EXP_PARAM_UNDEFINED, sizeof(param_offsets));
   for (unsigned r = 0; r < 31; r++)
      param_offsets[VARYING_SLOT_VAR0 + 1 + r] = r;

   ac_nir_lower_legacy_gs_options lg_opts = {
      .gfx_level = gfx_level,
      .param_offsets = param_offsets,
      .has_param_exports = true,
      .disable_streamout = false,
      .rasterized_stream = raster_stream,
   };
   nir_shader *copy = NULL;
   ac_nir_legacy_gs_info info = {0};

   CHECK(ac_nir_lower_legacy_gs(gs, &lg_opts, &copy, &info));
   CHECK(copy != NULL);
   nir_validate_shader(gs, "after ac_nir_lower_legacy_gs");
   nir_validate_shader(copy, "after ac_nir_create_gs_copy_shader");

   for (unsigned s = 0; s < 4; s++) {
      const unsigned expected = (stream_mask & BITFIELD_BIT(s)) ? 128 : 0;
      CHECK(info.num_components_per_stream[s] == expected);
   }

   unsigned ring_loads = 0, xfb_stores = 0, pos_exports = 0, param_exports = 0;
   nir_foreach_block (block, nir_shader_get_entrypoint(copy)) {
      nir_foreach_instr (instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_load_buffer_amd)
            ring_loads++;
         else if (intr->intrinsic == nir_intrinsic_store_buffer_amd)
            xfb_stores++;
         else if (intr->intrinsic == nir_intrinsic_export_amd) {
            unsigned tgt = nir_intrinsic_target(intr);
            if (tgt >= V_008DFC_SQ_EXP_POS && tgt < V_008DFC_SQ_EXP_PARAM)
               pos_exports++;
            else if (tgt >= V_008DFC_SQ_EXP_PARAM)
               param_exports++;
         }
      }
   }

   const unsigned active = util_bitcount(stream_mask);
   CHECK(ring_loads >= active * 128);
   CHECK(xfb_stores >= active * 32);
   if (pgp_capture || (stream_mask & BITFIELD_BIT(raster_stream))) {
      CHECK(pos_exports >= 1);
      CHECK(param_exports >= (pgp_capture ? 32 : 31));
   }

   ralloc_free(copy);
   ralloc_free(gs);
}

static void
test_ngg_gs_case(const nir_shader_compiler_options *options, enum amd_gfx_level gfx_level,
                 unsigned stream_mask, unsigned raster_stream, bool can_cull)
{
   const enum mesa_prim out_prim = can_cull ? MESA_PRIM_TRIANGLE_STRIP : MESA_PRIM_POINTS;
   const unsigned verts_out = can_cull ? 3 : 1;
   nir_shader *gs = build_multistream_gs(options, stream_mask, verts_out, out_prim, false);
   CHECK(nir_io_add_intrinsic_xfb_info(gs));
   nir_lower_gs_intrinsics(gs, nir_lower_gs_intrinsics_per_stream);
   nir_validate_shader(gs, "after nir_lower_gs_intrinsics (ngg)");

   struct ac_compiler_info ac = {0};
   ac.gfx_level = gfx_level;
   ac.has_attr_ring = gfx_level >= GFX11;

   uint8_t param_offsets[NUM_TOTAL_VARYING_SLOTS];
   memset(param_offsets, AC_EXP_PARAM_UNDEFINED, sizeof(param_offsets));
   for (unsigned r = 0; r < 31; r++)
      param_offsets[VARYING_SLOT_VAR0 + 1 + r] = r;

   ac_nir_lower_ngg_options ngg_opts = {
      .compiler_info = &ac,
      .max_workgroup_size = 128,
      .wave_size = 64,
      .vs_output_param_offset = param_offsets,
      .has_param_exports = true,
      .can_cull = can_cull && gs->info.gs.output_primitive != MESA_PRIM_POINTS,
      .disable_streamout = false,
      .use_gfx12_xfb_intrinsic = gfx_level >= GFX12,
      .rasterized_stream = raster_stream,
   };

   uint32_t lds_vtx_size = 0;
   uint8_t lds_scratch_size = 0;
   CHECK(ac_nir_lower_ngg_gs(gs, &ngg_opts, &lds_vtx_size, &lds_scratch_size));
   nir_validate_shader(gs, "after ac_nir_lower_ngg_gs");

   const unsigned active = util_bitcount(stream_mask);
   const unsigned expected_packed_bytes = active * 128 * 4;
   const unsigned expected_vtx_size = (expected_packed_bytes + 4) | 0x4;
   CHECK(lds_vtx_size == expected_vtx_size);

   unsigned xfb_stores = 0, prim_exports = 0, pos_exports = 0, alloc_reqs = 0;
   bool saw_raster_primflag_load = false;
   bool saw_compact_store = false;
   bool saw_compact_load = false;
   const unsigned compact_offs = expected_packed_bytes + ((raster_stream + 1) & 3);
   nir_foreach_block (block, nir_shader_get_entrypoint(gs)) {
      nir_foreach_instr (instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_store_buffer_amd)
            xfb_stores++;
         else if (intr->intrinsic == nir_intrinsic_sendmsg_amd &&
                  nir_intrinsic_base(intr) == AC_SENDMSG_GS_ALLOC_REQ)
            alloc_reqs++;
         else if (intr->intrinsic == nir_intrinsic_load_shared) {
            if (nir_intrinsic_base(intr) == expected_packed_bytes + raster_stream)
               saw_raster_primflag_load = true;
            if (nir_intrinsic_base(intr) == compact_offs)
               saw_compact_load = true;
         } else if (intr->intrinsic == nir_intrinsic_store_shared) {
            if (nir_intrinsic_base(intr) == compact_offs)
               saw_compact_store = true;
         } else if (intr->intrinsic == nir_intrinsic_export_amd) {
            unsigned tgt = nir_intrinsic_target(intr);
            if (tgt == V_008DFC_SQ_EXP_PRIM)
               prim_exports++;
            else if (tgt >= V_008DFC_SQ_EXP_POS && tgt < V_008DFC_SQ_EXP_PARAM)
               pos_exports++;
         }
      }
   }

   CHECK(alloc_reqs >= 1);
   CHECK(xfb_stores >= active * 32);
   if (stream_mask & BITFIELD_BIT(raster_stream)) {
      CHECK(saw_raster_primflag_load);
      CHECK(prim_exports >= 1);
      CHECK(pos_exports >= 1);
      if (can_cull) {
         CHECK(saw_compact_store);
         CHECK(saw_compact_load);
      }
   } else {
      /* Inactive rasterized stream exports 0 prims/verts while still streaming out active streams. */
      CHECK(prim_exports == 0);
      CHECK(pos_exports == 0);
   }

   ralloc_free(gs);
}

/* Regression test: vectorized store_output with non-zero component offset (component = 2,
 * write_mask = 0x3) and distinct per-component gs_streams through nir_io_add_intrinsic_xfb_info.
 */
static void
test_xfb_vectorized_offset_distinct_streams(const nir_shader_compiler_options *options)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_GEOMETRY, options, "gs_vec_offset_streams");
   nir_shader *nir = b.shader;
   nir->info.gs.input_primitive = MESA_PRIM_POINTS;
   nir->info.gs.output_primitive = MESA_PRIM_POINTS;
   nir->info.gs.vertices_in = 1;
   nir->info.gs.vertices_out = 1;
   nir->info.gs.invocations = 1;
   nir->info.gs.active_stream_mask = 0x7;

   nir_xfb_info *xfb = rzalloc_size(nir, nir_xfb_info_size(3));
   xfb->output_count = 3;
   xfb->buffers_written = 0x7;
   xfb->streams_written = 0x7;
   for (unsigned s = 0; s < 3; s++) {
      xfb->buffer_to_stream[s] = s;
      xfb->buffers[s].stride = 32;
      xfb->buffers[s].varying_count = 1;
   }
   /* Overlapping stream-0 entry covering all 4 components must NOT match stream 1 or 2. */
   xfb->outputs[0].buffer = 0;
   xfb->outputs[0].offset = 0;
   xfb->outputs[0].location = VARYING_SLOT_VAR0;
   xfb->outputs[0].component_offset = 0;
   xfb->outputs[0].component_mask = 0xf;
   /* Stream 1 captures component z (2) at byte offset 4 (dword 1). */
   xfb->outputs[1].buffer = 1;
   xfb->outputs[1].offset = 4;
   xfb->outputs[1].location = VARYING_SLOT_VAR0;
   xfb->outputs[1].component_offset = 2;
   xfb->outputs[1].component_mask = 0x4;
   /* Stream 2 captures component w (3) at byte offset 16 (dword 4). */
   xfb->outputs[2].buffer = 2;
   xfb->outputs[2].offset = 16;
   xfb->outputs[2].location = VARYING_SLOT_VAR0;
   xfb->outputs[2].component_offset = 3;
   xfb->outputs[2].component_mask = 0x8;
   nir->xfb_info = xfb;

   nir_io_semantics sem = {0};
   sem.location = VARYING_SLOT_VAR0;
   sem.num_slots = 1;
   /* Relative to component=2: src lane 0 (z) -> stream 1, src lane 1 (w) -> stream 2. */
   sem.gs_streams = (1u << 0) | (2u << 2);
   nir_def *val = nir_imm_ivec2(&b, 11, 22);
   nir_intrinsic_instr *store =
      nir_store_output(&b, val, nir_imm_int(&b, 0), .base = 0, .component = 2, .write_mask = 0x3,
                       .src_type = nir_type_uint32, .io_semantics = sem);
   nir_emit_vertex(&b, .stream_id = 1);
   nir_emit_vertex(&b, .stream_id = 2);

   CHECK(nir_io_add_intrinsic_xfb_info(nir));
   nir_io_xfb res = nir_intrinsic_io_xfb(store);
   CHECK(res.out[0].num_components == 0);
   CHECK(res.out[1].num_components == 0);
   CHECK(res.out[2].num_components == 1);
   CHECK(res.out[2].buffer == 1);
   CHECK(res.out[2].offset == 1);
   CHECK(res.out[3].num_components == 1);
   CHECK(res.out[3].buffer == 2);
   CHECK(res.out[3].offset == 4);

   ralloc_free(nir);
   printf("ok  test_xfb_vectorized_offset_distinct_streams\n");
}

static nir_shader *
build_asymmetric_builtins_gs(const nir_shader_compiler_options *options, enum mesa_prim out_prim,
                             unsigned verts_out)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_GEOMETRY, options, "gs_asym_builtins");
   nir_shader *nir = b.shader;
   nir->info.gs.input_primitive = MESA_PRIM_POINTS;
   nir->info.gs.output_primitive = out_prim;
   nir->info.gs.vertices_in = 1;
   nir->info.gs.vertices_out = verts_out;
   nir->info.gs.invocations = 1;
   nir->info.gs.active_stream_mask = 0x3;
   nir->info.clip_distance_array_size = 2;
   nir->info.api_subgroup_size = 64;
   nir->info.min_subgroup_size = 64;
   nir->info.max_subgroup_size = 64;

   /* Stream 0 writes POS, CLIP_DIST0[2], LAYER, VIEWPORT, PSIZ, and VAR0. */
   nir_variable *s0_pos = nir_variable_create(nir, nir_var_shader_out, glsl_vec4_type(), "s0_pos");
   s0_pos->data.location = VARYING_SLOT_POS;
   s0_pos->data.stream = 0;

   nir_variable *s0_clip = nir_variable_create(nir, nir_var_shader_out,
                                               glsl_array_type(glsl_float_type(), 2, 0), "s0_clip");
   s0_clip->data.location = VARYING_SLOT_CLIP_DIST0;
   s0_clip->data.compact = true;
   s0_clip->data.stream = 0;

   nir_variable *s0_layer = nir_variable_create(nir, nir_var_shader_out, glsl_int_type(), "s0_layer");
   s0_layer->data.location = VARYING_SLOT_LAYER;
   s0_layer->data.stream = 0;

   nir_variable *s0_vp = nir_variable_create(nir, nir_var_shader_out, glsl_int_type(), "s0_vp");
   s0_vp->data.location = VARYING_SLOT_VIEWPORT;
   s0_vp->data.stream = 0;

   nir_variable *s0_psiz = nir_variable_create(nir, nir_var_shader_out, glsl_float_type(), "s0_psiz");
   s0_psiz->data.location = VARYING_SLOT_PSIZ;
   s0_psiz->data.stream = 0;

   nir_variable *s0_var0 = nir_variable_create(nir, nir_var_shader_out, glsl_vec4_type(), "s0_var0");
   s0_var0->data.location = VARYING_SLOT_VAR0;
   s0_var0->data.stream = 0;

   /* Stream 1 (rasterized_stream = 1) writes ONLY POS and VAR0. */
   nir_variable *s1_pos = nir_variable_create(nir, nir_var_shader_out, glsl_vec4_type(), "s1_pos");
   s1_pos->data.location = VARYING_SLOT_POS;
   s1_pos->data.stream = 1;

   nir_variable *s1_var0 = nir_variable_create(nir, nir_var_shader_out, glsl_vec4_type(), "s1_var0");
   s1_var0->data.location = VARYING_SLOT_VAR0;
   s1_var0->data.stream = 1;

   nir_def *idx = nir_u2f32(&b, nir_load_local_invocation_index(&b));
   for (unsigned v = 0; v < verts_out; v++) {
      nir_store_var(&b, s0_pos, nir_vec4(&b, idx, nir_imm_float(&b, (float)v), nir_imm_float(&b, 0.5f),
                                         nir_imm_float(&b, 1.0f)), 0xf);
      nir_deref_instr *clip_deref = nir_build_deref_var(&b, s0_clip);
      nir_store_deref(&b, nir_build_deref_array_imm(&b, clip_deref, 0), nir_imm_float(&b, 1.0f), 0x1);
      nir_store_deref(&b, nir_build_deref_array_imm(&b, clip_deref, 1), nir_imm_float(&b, 2.0f), 0x1);
      nir_store_var(&b, s0_layer, nir_imm_int(&b, 3), 0x1);
      nir_store_var(&b, s0_vp, nir_imm_int(&b, 1), 0x1);
      nir_store_var(&b, s0_psiz, nir_imm_float(&b, 4.0f), 0x1);
      nir_store_var(&b, s0_var0, nir_vec4(&b, idx, idx, idx, idx), 0xf);
      nir_emit_vertex(&b, .stream_id = 0);

      nir_store_var(&b, s1_pos, nir_vec4(&b, idx, nir_imm_float(&b, (float)v), nir_imm_float(&b, 0.25f),
                                         nir_imm_float(&b, 1.0f)), 0xf);
      nir_store_var(&b, s1_var0, nir_vec4(&b, nir_imm_float(&b, 1.0f), idx, nir_imm_float(&b, 2.0f),
                                          nir_imm_float(&b, 3.0f)), 0xf);
      nir_emit_vertex(&b, .stream_id = 1);
   }
   nir_end_primitive(&b, .stream_id = 0);
   nir_end_primitive(&b, .stream_id = 1);

   CHECK(ac_nir_lower_gs_stream_positions(nir) == 1);
   nir_lower_io(nir, nir_var_shader_out, glsl_count_attribute_slots, nir_lower_io_lower_64bit_to_32);
   nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));
   nir_validate_shader(nir, "built asymmetric builtins GS");
   return nir;
}

static void
test_asymmetric_stream_builtins(const nir_shader_compiler_options *options)
{
   /* 1. RADV shader info + output param linking with rasterized_stream = 1 must NOT leak
    *    stream-0 CLIP_DIST, LAYER, VIEWPORT, or PSIZ into outinfo or SQ_EXP_PARAM.
    */
   nir_shader *gs_info_nir = build_asymmetric_builtins_gs(options, MESA_PRIM_POINTS, 1);
   nir_builder fb = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, options, "fs_asym");
   nir_shader *fs_nir = fb.shader;
   /* Request clip_dist0 in FS too so export_clip_cull_dists = true is exercised. */
   fs_nir->info.inputs_read = BITFIELD64_BIT(VARYING_SLOT_VAR0) | VARYING_BIT_CLIP_DIST0;

   struct ac_compiler_info ac11 = { .gfx_level = GFX11, .has_attr_ring = true };
   struct radv_compiler_info comp = { .ac = &ac11 };
   struct radv_shader_layout layout = {0};
   struct radv_shader_stage_key stage_key = {0};
   struct radv_graphics_state_key gfx_state = {0};
   gfx_state.rs.rasterized_stream = 1;

   struct radv_shader_stage stages[MESA_VULKAN_SHADER_STAGES];
   memset(stages, 0, sizeof(stages));
   stages[MESA_SHADER_GEOMETRY].stage = MESA_SHADER_GEOMETRY;
   stages[MESA_SHADER_GEOMETRY].nir = gs_info_nir;
   stages[MESA_SHADER_GEOMETRY].info.stage = MESA_SHADER_GEOMETRY;
   stages[MESA_SHADER_GEOMETRY].info.next_stage = MESA_SHADER_FRAGMENT;
   stages[MESA_SHADER_GEOMETRY].info.is_ngg = true;
   stages[MESA_SHADER_FRAGMENT].stage = MESA_SHADER_FRAGMENT;
   stages[MESA_SHADER_FRAGMENT].nir = fs_nir;
   stages[MESA_SHADER_FRAGMENT].info.stage = MESA_SHADER_FRAGMENT;
   stages[MESA_SHADER_FRAGMENT].info.ps.input_clips_culls_mask = 0x3;

   radv_nir_shader_info_pass(&comp, gs_info_nir, &layout, &stage_key, &gfx_state, false,
                             &stages[MESA_SHADER_GEOMETRY].info);
   radv_nir_shader_info_link(&comp, &gfx_state, stages);

   const struct radv_vs_output_info *oi = &stages[MESA_SHADER_GEOMETRY].info.outinfo;
   CHECK(oi->clip_dist_mask == 0);
   CHECK(oi->cull_dist_mask == 0);
   CHECK(!oi->writes_layer);
   CHECK(!oi->writes_viewport_index);
   CHECK(!oi->writes_pointsize);
   CHECK(!oi->writes_primitive_shading_rate);
   CHECK(oi->vs_output_param_offset[VARYING_SLOT_LAYER] == AC_EXP_PARAM_UNDEFINED);
   CHECK(oi->vs_output_param_offset[VARYING_SLOT_VIEWPORT] == AC_EXP_PARAM_UNDEFINED);
   CHECK(oi->vs_output_param_offset[VARYING_SLOT_PRIMITIVE_ID] == AC_EXP_PARAM_UNDEFINED);
   CHECK(oi->vs_output_param_offset[VARYING_SLOT_CLIP_DIST0] == AC_EXP_PARAM_UNDEFINED);
   CHECK(oi->vs_output_param_offset[VARYING_SLOT_CLIP_DIST1] == AC_EXP_PARAM_UNDEFINED);
   CHECK(oi->vs_output_param_offset[VARYING_SLOT_VAR0] == 0);
   CHECK(oi->param_exports == 1);

   ralloc_free(fs_nir);
   ralloc_free(gs_info_nir);

   /* 2. Non-PGP ac_nir_lower_gs_stream_positions preserves per-stream clip/cull <= 8 even when
    *    max_clip (stream 0: 6) + max_cull (stream 1: 4) > 8, while PGP capture clears streams 1..3.
    */
   for (unsigned pgp = 0; pgp < 2; pgp++) {
      nir_builder cb = nir_builder_init_simple_shader(MESA_SHADER_GEOMETRY, options, "gs_clip_cull_budget");
      nir_shader *cnir = cb.shader;
      cnir->info.gs.active_stream_mask = 0x3;
      cnir->info.bc250_pgp_so_capture = pgp != 0;
      nir_variable *v0 = nir_variable_create(cnir, nir_var_shader_out,
                                             glsl_array_type(glsl_float_type(), 6, 0), "s0_clip6");
      v0->data.location = VARYING_SLOT_CLIP_DIST0;
      v0->data.compact = true;
      v0->data.stream = 0;
      nir_variable *v1 = nir_variable_create(cnir, nir_var_shader_out,
                                             glsl_array_type(glsl_float_type(), 4, 0), "s1_cull4");
      v1->data.location = VARYING_SLOT_CULL_DIST0;
      v1->data.compact = true;
      v1->data.stream = 1;
      CHECK(ac_nir_lower_gs_stream_positions(cnir) == 1);
      CHECK(cnir->info.gs.stream_clip_cull[1] == (pgp ? 0 : (4u << 4)));
      ralloc_free(cnir);
   }

   /* 3. Legacy GS + GS copy shader with rasterized_stream = 1 (both disable_streamout=false/true). */
   for (unsigned dis_so = 0; dis_so < 2; dis_so++) {
      nir_shader *gs = build_asymmetric_builtins_gs(options, MESA_PRIM_POINTS, 1);
      nir_lower_gs_intrinsics(gs, nir_lower_gs_intrinsics_per_stream);

      uint8_t param_offsets[NUM_TOTAL_VARYING_SLOTS];
      memset(param_offsets, AC_EXP_PARAM_UNDEFINED, sizeof(param_offsets));
      param_offsets[VARYING_SLOT_VAR0] = 0;

      ac_nir_lower_legacy_gs_options lg_opts = {
         .gfx_level = GFX10,
         .param_offsets = param_offsets,
         .has_param_exports = true,
         .disable_streamout = dis_so != 0,
         .rasterized_stream = 1,
      };
      nir_shader *copy = NULL;
      ac_nir_legacy_gs_info lg_info = {0};
      CHECK(ac_nir_lower_legacy_gs(gs, &lg_opts, &copy, &lg_info));
      CHECK(copy != NULL);
      nir_validate_shader(gs, "asymmetric legacy GS");
      nir_validate_shader(copy, "asymmetric legacy GS copy");

      unsigned stream_cfg_loads = 0, pos_exports = 0, param_exports = 0, xfb_stores = 0;
      nir_foreach_block (block, nir_shader_get_entrypoint(copy)) {
         nir_foreach_instr (instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_load_streamout_config_amd)
               stream_cfg_loads++;
            else if (intr->intrinsic == nir_intrinsic_store_buffer_amd)
               xfb_stores++;
            else if (intr->intrinsic == nir_intrinsic_export_amd) {
               unsigned tgt = nir_intrinsic_target(intr);
               if (tgt >= V_008DFC_SQ_EXP_POS && tgt < V_008DFC_SQ_EXP_PARAM)
                  pos_exports++;
               else if (tgt >= V_008DFC_SQ_EXP_PARAM)
                  param_exports++;
            }
         }
      }
      CHECK(stream_cfg_loads >= 1);
      CHECK(pos_exports >= 1);
      CHECK(param_exports == 1);
      if (dis_so)
         CHECK(xfb_stores == 0);
      ralloc_free(copy);
      ralloc_free(gs);
   }

   /* 4. NGG GS (GFX11/GFX12, with and without culling) on the asymmetric-builtins GS. */
   const enum amd_gfx_level gfx_levels[] = { GFX11, GFX12 };
   for (unsigned g = 0; g < ARRAY_SIZE(gfx_levels); g++) {
      for (unsigned cull = 0; cull < 2; cull++) {
         nir_shader *gs = build_asymmetric_builtins_gs(
            options, cull ? MESA_PRIM_TRIANGLE_STRIP : MESA_PRIM_POINTS, cull ? 3 : 1);
         nir_lower_gs_intrinsics(gs, nir_lower_gs_intrinsics_per_stream);

         struct ac_compiler_info ac = {
            .gfx_level = gfx_levels[g],
            .has_attr_ring = true,
         };
         uint8_t param_offsets[NUM_TOTAL_VARYING_SLOTS];
         memset(param_offsets, AC_EXP_PARAM_UNDEFINED, sizeof(param_offsets));
         param_offsets[VARYING_SLOT_VAR0] = 0;

         ac_nir_lower_ngg_options ngg_opts = {
            .compiler_info = &ac,
            .max_workgroup_size = 128,
            .wave_size = 64,
            .vs_output_param_offset = param_offsets,
            .has_param_exports = true,
            .can_cull = cull != 0,
            .disable_streamout = false,
            .use_gfx12_xfb_intrinsic = gfx_levels[g] >= GFX12,
            .rasterized_stream = 1,
         };
         uint32_t lds_vtx = 0;
         uint8_t lds_scratch = 0;
         CHECK(ac_nir_lower_ngg_gs(gs, &ngg_opts, &lds_vtx, &lds_scratch));
         nir_validate_shader(gs, "asymmetric NGG GS");
         ralloc_free(gs);
      }
   }

   printf("ok  test_asymmetric_stream_builtins\n");
}

static void
check_gs_max_vertices_case(const nir_shader_compiler_options *options, unsigned stream_mask,
                           unsigned vertices_out, unsigned loop_iters,
                           const unsigned expected[4], bool expect_total_var)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_GEOMETRY, options, "gs_max_verts");
   nir_shader *nir = b.shader;
   nir->info.gs.input_primitive = MESA_PRIM_POINTS;
   nir->info.gs.output_primitive = MESA_PRIM_POINTS;
   nir->info.gs.vertices_in = 1;
   nir->info.gs.vertices_out = vertices_out;
   nir->info.gs.invocations = 1;
   nir->info.gs.active_stream_mask = stream_mask;

   for (unsigned iter = 0; iter < loop_iters; iter++) {
      u_foreach_bit (s, stream_mask) {
         nir_emit_vertex(&b, .stream_id = s);
      }
   }

   CHECK(nir_lower_gs_intrinsics(nir, nir_lower_gs_intrinsics_per_stream));
   nir_validate_shader(nir, "after nir_lower_gs_intrinsics (max_verts)");

   bool saw_total_var = false;
   nir_foreach_function_temp_variable (var, nir_shader_get_entrypoint(nir)) {
      if (var->name && strcmp(var->name, "total_vertex_count") == 0)
         saw_total_var = true;
   }
   CHECK(saw_total_var == expect_total_var);

   /* Fold counters, phis, and dead control flow to fixed point. */
   nir_lower_vars_to_ssa(nir);
   bool progress;
   do {
      progress = false;
      progress |= nir_opt_constant_folding(nir);
      progress |= nir_opt_dead_cf(nir);
      progress |= nir_opt_remove_phis(nir);
      progress |= nir_opt_dce(nir);
   } while (progress);
   nir_validate_shader(nir, "after folding nir_lower_gs_intrinsics (max_verts)");

   bool saw_set_count[4] = {false};
   unsigned got_vtx[4] = {0};
   unsigned got_prim[4] = {0};
   unsigned emit_counts[4] = {0};
   nir_foreach_block (block, nir_shader_get_entrypoint(nir)) {
      nir_foreach_instr (instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_set_vertex_and_primitive_count) {
            unsigned s = nir_intrinsic_stream_id(intr);
            CHECK(s < 4);
            if (s < 4) {
               saw_set_count[s] = true;
               CHECK(nir_src_is_const(intr->src[0]));
               CHECK(nir_src_is_const(intr->src[1]));
               got_vtx[s] = nir_src_as_uint(intr->src[0]);
               got_prim[s] = nir_src_as_uint(intr->src[1]);
            }
         } else if (intr->intrinsic == nir_intrinsic_emit_vertex_with_counter) {
            unsigned s = nir_intrinsic_stream_id(intr);
            CHECK(s < 4);
            if (s < 4) {
               CHECK(nir_src_is_const(intr->src[0]));
               CHECK(nir_src_as_uint(intr->src[0]) == emit_counts[s]);
               emit_counts[s]++;
            }
         }
      }
   }

   for (unsigned s = 0; s < 4; s++) {
      CHECK(saw_set_count[s]);
      CHECK(got_vtx[s] == expected[s]);
      CHECK(got_prim[s] == expected[s]);
      CHECK(emit_counts[s] == expected[s]);
   }

   ralloc_free(nir);
}

static void
test_gs_max_vertices_across_streams(const nir_shader_compiler_options *options)
{
   /* ThreeStreamFourBuffer: loop=4, maxvertexcount=8 -> streams 0,1,2 get 3,3,2 (sum = 8). */
   const unsigned exp_3stream[4] = { 3, 3, 2, 0 };
   check_gs_max_vertices_case(options, 0x7, 8, 4, exp_3stream, true);

   /* TwoStreamTwoBuffer: loop=10, maxvertexcount=6 -> streams 0,1 get 3,3 (sum = 6). */
   const unsigned exp_2stream[4] = { 3, 3, 0, 0 };
   check_gs_max_vertices_case(options, 0x3, 6, 10, exp_2stream, true);

   /* Single-stream GS: no total_vertex_count variable, stream 0 capped at vertices_out. */
   const unsigned exp_1stream[4] = { 5, 0, 0, 0 };
   check_gs_max_vertices_case(options, 0x1, 5, 7, exp_1stream, false);

   printf("ok  test_gs_max_vertices_across_streams\n");
}

int
main(void)
{
   glsl_type_singleton_init_or_ref();

   struct ac_compiler_info ac10 = { .gfx_level = GFX10 };
   nir_shader_compiler_options nir_opts = {0};
   ac_nir_set_options(&ac10, false, &nir_opts);

   test_nir_xfb_and_vectorize_4stream(&nir_opts);
   test_xfb_vectorized_offset_distinct_streams(&nir_opts);
   test_asymmetric_stream_builtins(&nir_opts);
   test_gs_max_vertices_across_streams(&nir_opts);

   const unsigned masks[] = { 0x3, 0x7, 0xf }; /* 2, 3, and 4 streams */
   for (unsigned m = 0; m < ARRAY_SIZE(masks); m++) {
      for (unsigned rs = 0; rs < 4; rs++) {
         test_legacy_gs_case(&nir_opts, masks[m], rs, false, GFX10);
         test_legacy_gs_case(&nir_opts, masks[m], rs, true, GFX10);
         test_legacy_gs_case(&nir_opts, masks[m], rs, false, GFX10_3);
         test_ngg_gs_case(&nir_opts, GFX11, masks[m], rs, false);
         test_ngg_gs_case(&nir_opts, GFX12, masks[m], rs, false);
         test_ngg_gs_case(&nir_opts, GFX11, masks[m], rs, true);
         test_ngg_gs_case(&nir_opts, GFX12, masks[m], rs, true);
      }
   }
   /* Inactive rasterized stream case (stream 1 active, rasterized_stream = 0). */
   test_ngg_gs_case(&nir_opts, GFX11, 0x2, 0, false);
   test_ngg_gs_case(&nir_opts, GFX12, 0x2, 0, false);
   printf("ok  test_legacy_gs_and_ngg_gs (2/3/4 streams x rasterized_stream 0..3 x GFX10/10.3/11/12)\n");

   glsl_type_singleton_decref();

   if (failures) {
      fprintf(stderr, "radv_gs_multistream_test: %u/%u checks failed\n", failures, checks);
      return 1;
   }
   printf("radv_gs_multistream_test: %u checks passed\n", checks);
   return 0;
}
