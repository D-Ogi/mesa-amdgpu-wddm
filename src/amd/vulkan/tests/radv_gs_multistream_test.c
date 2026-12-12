/* SPDX-License-Identifier: MIT */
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
#include "util/ralloc.h"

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

int
main(void)
{
   glsl_type_singleton_init_or_ref();

   struct ac_compiler_info ac10 = { .gfx_level = GFX10 };
   nir_shader_compiler_options nir_opts = {0};
   ac_nir_set_options(&ac10, false, &nir_opts);

   test_nir_xfb_and_vectorize_4stream(&nir_opts);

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
