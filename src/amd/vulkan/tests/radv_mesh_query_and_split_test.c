/* SPDX-License-Identifier: MIT */
/* Host unit tests for BD-501:
 * 1. radv_use_shader_query_buf() capability matrix across GFX9/GFX10/GFX10.3/GFX11/GFX11.5/GFX12
 *    with and without winsys GDS support.
 * 2. radv_declare_shader_args() + radv_nir_lower_abi() VRAM shader_query_buf lowering vs GDS.
 * 3. Split-mesh invocation query guarding to piece 0 in ac_nir_lower_ngg_mesh().
 * 4. radv_bc250_split_mesh() PrimitiveId/Layer/Viewport slicing with Task+Mesh amplification,
 *    pieces > 5 (up to RADV_BC250_MAX_SPLIT_PIECES), dynamic (x, y, 1) task_grid_fold,
 *    and RayQuery BVH ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER + scratch acceptance.
 */
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ac_nir.h"
#include "nir.h"
#include "nir_builder.h"
#include "radv_bc250.h"
#include "radv_bc250_mesh_contract.h"
#include "radv_constants.h"
#include "radv_nir.h"
#include "radv_physical_device.h"
#include "radv_shader.h"
#include "radv_shader_args.h"

static const nir_shader_compiler_options test_nir_options = {
   .lower_int64_options = 0,
};

static unsigned checks, failures;

#define CHECK(cond)                                                                                \
   do {                                                                                            \
      checks++;                                                                                    \
      if (!(cond)) {                                                                               \
         failures++;                                                                               \
         fprintf(stderr, "FAIL %s:%u: %s\n", __func__, __LINE__, #cond);                           \
      }                                                                                            \
   } while (0)

static void
test_use_shader_query_buf_matrix(void)
{
   struct radeon_winsys ws_gds = {.supports_gds = true};
   struct radeon_winsys ws_nogds = {.supports_gds = false};
   struct radv_physical_device pdev = {0};

   /* GFX9: neither NGG nor shader_query_buf applies. */
   pdev.info.gfx_level = GFX9;
   pdev.ws = &ws_gds;
   CHECK(!radv_use_shader_query_buf(&pdev));
   pdev.ws = &ws_nogds;
   CHECK(!radv_use_shader_query_buf(&pdev));

   /* GFX10 (BC-250): GDS on Linux, VRAM shader_query_buf on WDDM (!supports_gds). */
   pdev.info.gfx_level = GFX10;
   pdev.ws = &ws_gds;
   CHECK(!radv_use_shader_query_buf(&pdev));
   pdev.ws = &ws_nogds;
   CHECK(radv_use_shader_query_buf(&pdev));

   /* GFX10.3: GDS on Linux, VRAM shader_query_buf on WDDM (!supports_gds). */
   pdev.info.gfx_level = GFX10_3;
   pdev.ws = &ws_gds;
   CHECK(!radv_use_shader_query_buf(&pdev));
   pdev.ws = &ws_nogds;
   CHECK(radv_use_shader_query_buf(&pdev));

   /* GFX11, GFX11.5, GFX12: always VRAM shader_query_buf regardless of ws->supports_gds. */
   enum amd_gfx_level modern[] = {GFX11, GFX11_5, GFX12};
   for (unsigned i = 0; i < ARRAY_SIZE(modern); i++) {
      pdev.info.gfx_level = modern[i];
      pdev.ws = &ws_gds;
      CHECK(radv_use_shader_query_buf(&pdev));
      pdev.ws = &ws_nogds;
      CHECK(radv_use_shader_query_buf(&pdev));
   }
}

static void
count_query_atomics(nir_shader *shader, unsigned *gds_count, unsigned *global_count, uint32_t *offsets,
                    unsigned max_offsets)
{
   *gds_count = 0;
   *global_count = 0;
   nir_foreach_function_impl (impl, shader) {
      nir_foreach_block (block, impl) {
         nir_foreach_instr (instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);
            if (in->intrinsic == nir_intrinsic_gds_atomic_add_amd) {
               (*gds_count)++;
            } else if (in->intrinsic == nir_intrinsic_global_atomic_amd) {
               if (*global_count < max_offsets && nir_src_is_const(in->src[2]))
                  offsets[*global_count] = nir_src_as_uint(in->src[2]);
               (*global_count)++;
            }
         }
      }
   }
}

static void
test_shader_args_and_abi_lowering(void)
{
   struct ac_compiler_info ac_gfx10 = {.gfx_level = GFX10, .wave64_vgpr_alloc_granularity = 4};
   struct ac_compiler_info ac_gfx103 = {.gfx_level = GFX10_3, .wave64_vgpr_alloc_granularity = 4};
   struct ac_compiler_info ac_gfx11 = {.gfx_level = GFX11, .wave64_vgpr_alloc_granularity = 4};
   struct ac_compiler_info ac_gfx12 = {.gfx_level = GFX12, .wave64_vgpr_alloc_granularity = 4};
   struct radv_graphics_state_key gfx_state = {0};

   /* 1. GFX10 Mesh with use_shader_query_buf=true allocates AC_UD_NGG_QUERY_BUF_VA. */
   struct radv_compiler_info ci = {.ac = &ac_gfx10};
   ci.key.use_shader_query_buf = 1;
   struct radv_shader_stage stage = {.stage = MESA_SHADER_MESH};
   stage.info.stage = MESA_SHADER_MESH;
   stage.info.is_ngg = true;
   stage.info.ms.has_query = true;
   radv_declare_shader_args(&ci, &gfx_state, &stage, MESA_SHADER_NONE, NULL);
   CHECK(stage.args.ngg_query_buf_va.used);
   CHECK(stage.args.user_sgprs_locs.shader_data[AC_UD_NGG_QUERY_BUF_VA].sgpr_idx >= 0);

   /* Lowering Mesh query atomics with use_shader_query_buf=true emits global_atomic_amd, zero GDS. */
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_MESH, &test_nir_options, "ms_query_buf");
   nir_atomic_add_shader_invocation_count_amd(&b, nir_imm_int(&b, 32));
   nir_atomic_add_gen_prim_count_amd(&b, nir_imm_int(&b, 16), .stream_id = 0);
   CHECK(radv_nir_lower_abi(b.shader, GFX10, &stage, &gfx_state, 0xffff8000u, true));
   unsigned gds_cnt = 0, global_cnt = 0;
   uint32_t offsets[4] = {0};
   count_query_atomics(b.shader, &gds_cnt, &global_cnt, offsets, ARRAY_SIZE(offsets));
   CHECK(gds_cnt == 0);
   CHECK(global_cnt == 2);
   CHECK(offsets[0] == RADV_SHADER_QUERY_MS_INVOCATION_OFFSET);
   CHECK(offsets[1] == RADV_SHADER_QUERY_MS_PRIM_GEN_OFFSET);
   ralloc_free(b.shader);

   /* 2. GFX10 Mesh with use_shader_query_buf=false (Linux GDS) does NOT allocate AC_UD_NGG_QUERY_BUF_VA
    *    and lowers to nir_gds_atomic_add_amd. */
   ci.key.use_shader_query_buf = 0;
   memset(&stage.args, 0, sizeof(stage.args));
   radv_declare_shader_args(&ci, &gfx_state, &stage, MESA_SHADER_NONE, NULL);
   CHECK(!stage.args.ngg_query_buf_va.used);

   nir_builder b_gds = nir_builder_init_simple_shader(MESA_SHADER_MESH, &test_nir_options, "ms_query_gds");
   nir_atomic_add_shader_invocation_count_amd(&b_gds, nir_imm_int(&b_gds, 32));
   nir_atomic_add_gen_prim_count_amd(&b_gds, nir_imm_int(&b_gds, 16), .stream_id = 0);
   CHECK(radv_nir_lower_abi(b_gds.shader, GFX10, &stage, &gfx_state, 0xffff8000u, false));
   count_query_atomics(b_gds.shader, &gds_cnt, &global_cnt, offsets, ARRAY_SIZE(offsets));
   CHECK(gds_cnt == 2);
   CHECK(global_cnt == 0);
   ralloc_free(b_gds.shader);

   /* 3. GFX10.3 Task shader with use_shader_query_buf=true vs false. */
   struct radv_compiler_info ci103 = {.ac = &ac_gfx103};
   struct radv_shader_stage ts_stage = {.stage = MESA_SHADER_TASK};
   ts_stage.info.stage = MESA_SHADER_TASK;
   ts_stage.info.cs.has_query = true;

   ci103.key.use_shader_query_buf = 1;
   radv_declare_shader_args(&ci103, &gfx_state, &ts_stage, MESA_SHADER_NONE, NULL);
   CHECK(ts_stage.args.task_state.used);
   CHECK(ts_stage.args.ngg_query_buf_va.used);

   ci103.key.use_shader_query_buf = 0;
   memset(&ts_stage.args, 0, sizeof(ts_stage.args));
   radv_declare_shader_args(&ci103, &gfx_state, &ts_stage, MESA_SHADER_NONE, NULL);
   CHECK(ts_stage.args.task_state.used);
   CHECK(!ts_stage.args.ngg_query_buf_va.used);

   /* 4. GFX11 and GFX12 allocate AC_UD_NGG_QUERY_BUF_VA unconditionally when has_shader_query. */
   struct radv_compiler_info ci11 = {.ac = &ac_gfx11};
   memset(&stage.args, 0, sizeof(stage.args));
   radv_declare_shader_args(&ci11, &gfx_state, &stage, MESA_SHADER_NONE, NULL);
   CHECK(stage.args.ngg_query_buf_va.used);

   struct radv_compiler_info ci12 = {.ac = &ac_gfx12};
   memset(&stage.args, 0, sizeof(stage.args));
   radv_declare_shader_args(&ci12, &gfx_state, &stage, MESA_SHADER_NONE, NULL);
   CHECK(stage.args.ngg_query_buf_va.used);
}

static nir_shader *
build_simple_mesh(unsigned max_verts, unsigned max_prims, bool write_prim_id, bool write_layer, bool write_viewport)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_MESH, &test_nir_options, "test_mesh");
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.mesh.primitive_type = MESA_PRIM_TRIANGLES;
   b.shader->info.mesh.max_vertices_out = max_verts;
   b.shader->info.mesh.max_primitives_out = max_prims;

   nir_variable *pos = nir_variable_create(b.shader, nir_var_shader_out,
                                           glsl_array_type(glsl_vec4_type(), max_verts, 0), "pos");
   pos->data.location = VARYING_SLOT_POS;

   nir_variable *idx = nir_variable_create(b.shader, nir_var_shader_out,
                                           glsl_array_type(glsl_vector_type(GLSL_TYPE_UINT, 3), max_prims, 0),
                                           "indices");
   idx->data.location = VARYING_SLOT_PRIMITIVE_INDICES;
   idx->data.per_primitive = true;

   nir_set_vertex_and_primitive_count(&b, nir_imm_int(&b, max_verts), nir_imm_int(&b, max_prims),
                                      nir_undef(&b, 1, 32));

   nir_def *lane = nir_load_local_invocation_index(&b);
   nir_store_deref(&b, nir_build_deref_array(&b, nir_build_deref_var(&b, pos), lane),
                   nir_imm_vec4(&b, 0.0f, 0.0f, 0.0f, 1.0f), 0xf);
   nir_store_deref(&b, nir_build_deref_array(&b, nir_build_deref_var(&b, idx), lane),
                   nir_imm_ivec3(&b, 0, 1, 2), 0x7);

   if (write_prim_id) {
      nir_variable *pid = nir_variable_create(b.shader, nir_var_shader_out,
                                              glsl_array_type(glsl_uint_type(), max_prims, 0), "prim_id");
      pid->data.location = VARYING_SLOT_PRIMITIVE_ID;
      pid->data.per_primitive = true;
      nir_store_deref(&b, nir_build_deref_array(&b, nir_build_deref_var(&b, pid), lane), lane, 0x1);
   }
   if (write_layer) {
      nir_variable *layer = nir_variable_create(b.shader, nir_var_shader_out,
                                                glsl_array_type(glsl_uint_type(), max_prims, 0), "layer");
      layer->data.location = VARYING_SLOT_LAYER;
      layer->data.per_primitive = true;
      nir_store_deref(&b, nir_build_deref_array(&b, nir_build_deref_var(&b, layer), lane), nir_imm_int(&b, 0), 0x1);
   }
   if (write_viewport) {
      nir_variable *vp = nir_variable_create(b.shader, nir_var_shader_out,
                                             glsl_array_type(glsl_uint_type(), max_prims, 0), "viewport");
      vp->data.location = VARYING_SLOT_VIEWPORT;
      vp->data.per_primitive = true;
      nir_store_deref(&b, nir_build_deref_array(&b, nir_build_deref_var(&b, vp), lane), nir_imm_int(&b, 0), 0x1);
   }

   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));
   return b.shader;
}

static nir_shader *
build_simple_fs(bool read_prim_id_var, bool read_prim_id_sysval, bool read_layer, bool read_viewport)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, &test_nir_options, "test_fs");
   nir_variable *color = nir_variable_create(b.shader, nir_var_shader_out, glsl_vec4_type(), "color");
   color->data.location = FRAG_RESULT_DATA0;

   nir_def *acc = nir_imm_int(&b, 0);
   if (read_prim_id_var) {
      nir_variable *pid = nir_variable_create(b.shader, nir_var_shader_in, glsl_uint_type(), "in_prim_id");
      pid->data.location = VARYING_SLOT_PRIMITIVE_ID;
      pid->data.interpolation = INTERP_MODE_FLAT;
      acc = nir_iadd(&b, acc, nir_load_var(&b, pid));
   }
   if (read_prim_id_sysval) {
      acc = nir_iadd(&b, acc, nir_load_primitive_id(&b));
   }
   if (read_layer) {
      nir_variable *layer = nir_variable_create(b.shader, nir_var_shader_in, glsl_uint_type(), "in_layer");
      layer->data.location = VARYING_SLOT_LAYER;
      layer->data.interpolation = INTERP_MODE_FLAT;
      acc = nir_iadd(&b, acc, nir_load_var(&b, layer));
   }
   if (read_viewport) {
      nir_variable *vp = nir_variable_create(b.shader, nir_var_shader_in, glsl_uint_type(), "in_viewport");
      vp->data.location = VARYING_SLOT_VIEWPORT;
      vp->data.interpolation = INTERP_MODE_FLAT;
      acc = nir_iadd(&b, acc, nir_load_var(&b, vp));
   }

   nir_def *f = nir_u2f32(&b, acc);
   nir_store_var(&b, color, nir_vec4(&b, f, f, f, nir_imm_float(&b, 1.0f)), 0xf);
   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));
   return b.shader;
}

static nir_shader *
build_simple_task(uint32_t x, uint32_t y, uint32_t z, bool dynamic_xy)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_TASK, &test_nir_options, "test_task");
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *dims;
   if (dynamic_xy) {
      nir_def *dx = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0), .range = 4);
      nir_def *dy = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 4), .range = 4);
      dims = nir_vec3(&b, dx, dy, nir_imm_int(&b, z));
   } else {
      dims = nir_imm_ivec3(&b, x, y, z);
   }
   nir_launch_mesh_workgroups(&b, dims);
   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));
   return b.shader;
}

static void
strip_push_constants_for_test(nir_shader *shader)
{
   /* Simulate radv_nir_lower_descriptors() having already lowered every pre-NGG load_push_constant. */
   nir_foreach_function_impl (impl, shader) {
      nir_builder b = nir_builder_create(impl);
      nir_foreach_block (block, impl) {
         nir_foreach_instr_safe (instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);
            if (in->intrinsic != nir_intrinsic_load_push_constant)
               continue;
            b.cursor = nir_before_instr(instr);
            nir_def *val = nir_imm_zero(&b, in->def.num_components, in->def.bit_size);
            nir_def_rewrite_uses(&in->def, val);
            nir_instr_remove(instr);
         }
      }
      nir_progress(true, impl, nir_metadata_none);
   }
}

struct lowered_mesh_audit {
   unsigned invoc_atomic;
   unsigned prim_atomic;
   unsigned load_wg_index;
   unsigned load_wg_id;
   unsigned load_push_const;
   unsigned load_shared_at_addr;
   bool found_mod;
};

static struct lowered_mesh_audit
audit_lowered_mesh(nir_shader *mesh, unsigned expected_mod, uint32_t expected_lds_addr)
{
   struct lowered_mesh_audit a = {0};
   nir_foreach_function_impl (impl, mesh) {
      nir_foreach_block (block, impl) {
         nir_foreach_instr (instr, block) {
            if (instr->type == nir_instr_type_intrinsic) {
               nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);
               switch (in->intrinsic) {
               case nir_intrinsic_atomic_add_shader_invocation_count_amd:
                  a.invoc_atomic++;
                  break;
               case nir_intrinsic_atomic_add_gen_prim_count_amd:
                  a.prim_atomic++;
                  break;
               case nir_intrinsic_load_workgroup_index:
                  a.load_wg_index++;
                  break;
               case nir_intrinsic_load_workgroup_id:
                  a.load_wg_id++;
                  break;
               case nir_intrinsic_load_push_constant:
                  a.load_push_const++;
                  break;
               case nir_intrinsic_load_shared:
                  if (expected_lds_addr != UINT32_MAX && nir_intrinsic_base(in) == expected_lds_addr)
                     a.load_shared_at_addr++;
                  break;
               default:
                  break;
               }
            } else if (instr->type == nir_instr_type_alu && expected_mod > 1) {
               nir_alu_instr *alu = nir_instr_as_alu(instr);
               if ((alu->op == nir_op_umod && nir_src_is_const(alu->src[1].src) &&
                    nir_src_as_uint(alu->src[1].src) == expected_mod) ||
                   (util_is_power_of_two_nonzero(expected_mod) && alu->op == nir_op_iand &&
                    nir_src_is_const(alu->src[1].src) &&
                    nir_src_as_uint(alu->src[1].src) == expected_mod - 1)) {
                  a.found_mod = true;
               }
            }
         }
      }
   }
   return a;
}

static void
test_split_mesh_invocation_query_guard(void)
{
   struct ac_compiler_info ac = {.gfx_level = GFX10, .lds_size_per_workgroup = 65536};
   ac_nir_lower_ngg_options opts = {
      .compiler_info = &ac,
      .max_workgroup_size = 64,
      .wave_size = 32,
      .has_gen_prim_query = true,
      .has_ms_gs_invocations_query = true,
   };

   /* 1. Split into 4 pieces with flat index (shader does NOT read workgroup_index itself):
    *    must populate s->workgroup_index, guard by umod(..., 4) == 0, and leave ZERO unlowered
    *    load_workgroup_index / load_workgroup_id / load_push_constant intrinsics. */
   nir_shader *mesh = build_simple_mesh(32, 32, false, false, false);
   radv_nir_lower_io(mesh);
   nir_shader_gather_info(mesh, nir_shader_get_entrypoint(mesh));
   opts.bc250_split_pieces = 4;
   opts.bc250_split_flat_index = true;
   opts.bc250_split_piece_zero_lds = false;
   bool scratch_ring = false;
   CHECK(ac_nir_lower_ngg_mesh(mesh, &opts, &scratch_ring));
   struct lowered_mesh_audit a = audit_lowered_mesh(mesh, 4, UINT32_MAX);
   CHECK(a.invoc_atomic == 1);
   CHECK(a.prim_atomic == 1);
   CHECK(a.found_mod);
   CHECK(a.load_wg_index == 0);
   CHECK(a.load_wg_id == 0);
   CHECK(a.load_push_const == 0);
   ralloc_free(mesh);

   /* 2. Non-folded hybrid Task+Mesh split (pieces=3, bc250_split_flat_index=false) on GFX10:
    *    uses s->workgroup_index % 3 == 0 without emitting unlowered load_workgroup_id. */
   mesh = build_simple_mesh(32, 32, false, false, false);
   radv_nir_lower_io(mesh);
   nir_shader_gather_info(mesh, nir_shader_get_entrypoint(mesh));
   opts.bc250_split_pieces = 3;
   opts.bc250_split_flat_index = false;
   opts.bc250_split_piece_zero_lds = false;
   CHECK(ac_nir_lower_ngg_mesh(mesh, &opts, &scratch_ring));
   a = audit_lowered_mesh(mesh, 3, UINT32_MAX);
   CHECK(a.invoc_atomic == 1);
   CHECK(a.prim_atomic == 1);
   CHECK(a.found_mod);
   CHECK(a.load_wg_index == 0);
   CHECK(a.load_wg_id == 0);
   CHECK(a.load_push_const == 0);
   ralloc_free(mesh);

   /* 3. Prep-free piece_select (bc250_split_prep_free): radv_bc250_split_mesh stores piece_zero
    *    into LDS before descriptor lowering; ac_nir_lower_ngg_mesh reads it via load_shared and
    *    leaves ZERO load_push_constant, ZERO load_workgroup_index, and ZERO load_workgroup_id. */
   mesh = build_simple_mesh(64, 128, false, false, false);
   nir_shader *fs = build_simple_fs(false, false, false, false);
   unsigned pieces = 0;
   CHECK(radv_bc250_split_mesh(mesh, NULL, fs, true, true, true, false, true, true, 64, 0, &pieces));
   CHECK(pieces == 2);
   CHECK(radv_bc250_split_piece_zero_lds != UINT32_MAX);
   const uint32_t piece_zero_lds = radv_bc250_split_piece_zero_lds;
   strip_push_constants_for_test(mesh);
   radv_nir_lower_io(mesh);
   nir_shader_gather_info(mesh, nir_shader_get_entrypoint(mesh));
   opts.bc250_split_pieces = pieces;
   opts.bc250_split_flat_index = true;
   opts.bc250_split_piece_zero_lds = true;
   opts.bc250_split_piece_zero_lds_addr = piece_zero_lds;
   CHECK(ac_nir_lower_ngg_mesh(mesh, &opts, &scratch_ring));
   a = audit_lowered_mesh(mesh, 0, piece_zero_lds);
   CHECK(a.invoc_atomic == 1);
   CHECK(a.prim_atomic == 1);
   CHECK(a.load_shared_at_addr >= 1);
   CHECK(a.load_wg_index == 0);
   CHECK(a.load_wg_id == 0);
   CHECK(a.load_push_const == 0);
   ralloc_free(mesh);
   ralloc_free(fs);

   /* 4. GFX11 fast_launch_2 (s->workgroup_index == NULL): falls back to workgroup_id/num_workgroups
    *    with ZERO load_workgroup_index and ZERO load_push_constant. */
   struct ac_compiler_info ac11 = {.gfx_level = GFX11, .lds_size_per_workgroup = 65536};
   ac_nir_lower_ngg_options opts11 = {
      .compiler_info = &ac11,
      .max_workgroup_size = 64,
      .wave_size = 32,
      .has_gen_prim_query = true,
      .has_ms_gs_invocations_query = true,
      .bc250_split_pieces = 4,
      .bc250_split_flat_index = true,
   };
   mesh = build_simple_mesh(32, 32, false, false, false);
   radv_nir_lower_io(mesh);
   nir_shader_gather_info(mesh, nir_shader_get_entrypoint(mesh));
   CHECK(ac_nir_lower_ngg_mesh(mesh, &opts11, &scratch_ring));
   a = audit_lowered_mesh(mesh, 4, UINT32_MAX);
   CHECK(a.invoc_atomic == 1);
   CHECK(a.load_wg_index == 0);
   CHECK(a.load_push_const == 0);
   ralloc_free(mesh);
}

static void
test_split_mesh_primid_with_amplification(void)
{
   /* Case 1: Task+Mesh writing PrimitiveId + FS reading VARYING_SLOT_PRIMITIVE_ID. */
   nir_shader *mesh = build_simple_mesh(64, 128, true, false, false);
   nir_shader *task = build_simple_task(4, 1, 1, false);
   nir_shader *fs = build_simple_fs(true, false, false, false);
   unsigned pieces = 0;

   /* Rejected when radv_bc250_split_piece_primid is false. */
   radv_bc250_split_piece_primid = false;
   CHECK(!radv_bc250_split_mesh(mesh, task, fs, false, false, true, false, true, true, 64, 0, &pieces));

   /* Accepted when radv_bc250_split_piece_primid is true (Task+Mesh hybrid split!). */
   radv_bc250_split_piece_primid = true;
   CHECK(radv_bc250_split_mesh(mesh, task, fs, false, false, true, false, true, true, 64, 0, &pieces));
   radv_bc250_split_piece_primid = false;
   CHECK(pieces == 2);
   CHECK(mesh->info.mesh.max_primitives_out == 64);
   ralloc_free(mesh);
   ralloc_free(task);
   ralloc_free(fs);

   /* Case 2: Task+Mesh writing PrimitiveId + FS reading load_primitive_id intrinsic. */
   mesh = build_simple_mesh(64, 128, true, false, false);
   task = build_simple_task(4, 1, 1, false);
   fs = build_simple_fs(false, true, false, false);
   radv_bc250_split_piece_primid = true;
   CHECK(radv_bc250_split_mesh(mesh, task, fs, false, false, true, false, true, true, 64, 0, &pieces));
   radv_bc250_split_piece_primid = false;
   CHECK(pieces == 2);
   ralloc_free(mesh);
   ralloc_free(task);
   ralloc_free(fs);

   /* Case 3: Negative control: Mesh does NOT write PrimitiveId, FS reads it -> MUST STILL REJECT. */
   mesh = build_simple_mesh(64, 128, false, false, false);
   task = build_simple_task(4, 1, 1, false);
   fs = build_simple_fs(true, false, false, false);
   radv_bc250_split_piece_primid = true;
   CHECK(!radv_bc250_split_mesh(mesh, task, fs, false, false, true, false, true, true, 64, 0, &pieces));
   radv_bc250_split_piece_primid = false;
   ralloc_free(mesh);
   ralloc_free(task);
   ralloc_free(fs);

   /* Case 4: Sliceable Layer and ViewportIndex written by Mesh + read by FS. */
   mesh = build_simple_mesh(64, 128, false, true, true);
   task = build_simple_task(4, 1, 1, false);
   fs = build_simple_fs(false, false, true, true);
   radv_bc250_split_piece_primid = true;
   CHECK(radv_bc250_split_mesh(mesh, task, fs, false, false, true, false, true, true, 64, 0, &pieces));
   radv_bc250_split_piece_primid = false;
   CHECK(pieces == 2);
   ralloc_free(mesh);
   ralloc_free(task);
   ralloc_free(fs);
}

static void
test_split_mesh_pieces_above_5_and_task_grid_fold(void)
{
   unsigned pieces = 0;

   /* 256 primitives split to min_pieces=8 -> 8 pieces of 32 prims. */
   nir_shader *mesh = build_simple_mesh(128, 256, false, false, false);
   nir_shader *fs = build_simple_fs(false, false, false, false);
   CHECK(radv_bc250_split_mesh(mesh, NULL, fs, true, false, true, false, true, true, 64, 8, &pieces));
   CHECK(pieces == 8);
   CHECK(mesh->info.mesh.max_primitives_out == 32);
   ralloc_free(mesh);

   /* 256 primitives split to min_pieces=16 (RADV_BC250_MAX_SPLIT_PIECES) -> 16 pieces of 16 prims. */
   mesh = build_simple_mesh(128, 256, false, false, false);
   CHECK(radv_bc250_split_mesh(mesh, NULL, fs, true, false, true, false, true, true, 64, 16, &pieces));
   CHECK(pieces == 16);
   CHECK(mesh->info.mesh.max_primitives_out == 16);
   ralloc_free(mesh);

   /* min_pieces=17 exceeds RADV_BC250_MAX_SPLIT_PIECES -> rejected cleanly. */
   mesh = build_simple_mesh(128, 256, false, false, false);
   CHECK(!radv_bc250_split_mesh(mesh, NULL, fs, true, false, true, false, true, true, 64, 17, &pieces));
   ralloc_free(mesh);

   /* Task shader launching dynamic (cb_x, cb_y, 1) with task_grid_fold -> accepted & folded! */
   mesh = build_simple_mesh(128, 256, false, false, false);
   nir_shader *task = build_simple_task(0, 0, 1, true);
   radv_bc250_split_task_grid_fold = true;
   CHECK(radv_bc250_split_mesh(mesh, task, fs, false, false, true, false, true, true, 64, 8, &pieces));
   radv_bc250_split_task_grid_fold = false;
   CHECK(radv_bc250_split_folded);
   CHECK(pieces == 8);
   ralloc_free(mesh);
   ralloc_free(task);

   /* Multi-launch Task shader: one dynamic (cb_x, 1, 1) launch triggering fold plus a second
    * launch with z == 2 MUST be rejected (cannot silently drop z > 1 under fold). */
   mesh = build_simple_mesh(128, 256, false, false, false);
   nir_builder tb = nir_builder_init_simple_shader(MESA_SHADER_TASK, &test_nir_options, "test_multi_launch_task");
   tb.shader->info.workgroup_size[0] = 32;
   tb.shader->info.workgroup_size[1] = 1;
   tb.shader->info.workgroup_size[2] = 1;
   nir_def *cond = nir_ine_imm(&tb, nir_load_push_constant(&tb, 1, 32, nir_imm_int(&tb, 0), .range = 4), 0);
   nir_push_if(&tb, cond);
   {
      nir_def *dx = nir_load_push_constant(&tb, 1, 32, nir_imm_int(&tb, 4), .range = 4);
      nir_launch_mesh_workgroups(&tb, nir_vec3(&tb, dx, nir_imm_int(&tb, 1), nir_imm_int(&tb, 1)));
   }
   nir_push_else(&tb, NULL);
   {
      nir_launch_mesh_workgroups(&tb, nir_imm_ivec3(&tb, 4, 1, 2));
   }
   nir_pop_if(&tb, NULL);
   nir_shader_gather_info(tb.shader, nir_shader_get_entrypoint(tb.shader));
   radv_bc250_split_task_grid_fold = true;
   CHECK(!radv_bc250_split_mesh(mesh, tb.shader, fs, false, false, true, false, true, true, 64, 8, &pieces));
   radv_bc250_split_task_grid_fold = false;
   ralloc_free(mesh);
   ralloc_free(tb.shader);
   ralloc_free(fs);

   /* Pipeline plan cache validation: direct_pieces / split_pieces accept up to 16 and reject 17. */
   struct radv_bc250_pipeline_plan plan = {
      .version = RADV_BC250_PIPELINE_PLAN_VERSION,
      .direct_pieces = RADV_BC250_MAX_SPLIT_PIECES,
      .split_pieces = RADV_BC250_MAX_SPLIT_PIECES,
      .flags = RADV_BC250_PLAN_SPLIT,
   };
   CHECK(radv_bc250_pipeline_plan_valid(&plan));
   plan.direct_pieces = RADV_BC250_MAX_SPLIT_PIECES + 1;
   CHECK(!radv_bc250_pipeline_plan_valid(&plan));
   plan.direct_pieces = 0;
   plan.flags = RADV_BC250_PLAN_TASK | RADV_BC250_PLAN_SPLIT;
   plan.payload_stride = 64;
   plan.split_pieces = RADV_BC250_MAX_SPLIT_PIECES;
   CHECK(radv_bc250_pipeline_plan_valid(&plan));
   plan.split_pieces = RADV_BC250_MAX_SPLIT_PIECES + 1;
   CHECK(!radv_bc250_pipeline_plan_valid(&plan));
}

static void
test_ray_query_bvh_readonly_and_split_mesh(void)
{
   /* 1. Lower a real ray query in a Mesh shader and verify every BVH nir_load_global has
    *    ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER and does not set RADV_BC250_STORAGE_READ. */
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_MESH, &test_nir_options, "rq_mesh");
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.mesh.primitive_type = MESA_PRIM_TRIANGLES;
   b.shader->info.mesh.max_vertices_out = 64;
   b.shader->info.mesh.max_primitives_out = 128;
   b.shader->info.ray_queries = 1;

   nir_variable *rq = nir_variable_create(b.shader, nir_var_shader_temp, glsl_uint_type(), "rq");
   rq->data.ray_query = true;
   nir_deref_instr *rq_d = nir_build_deref_var(&b, rq);
   nir_rq_initialize(&b, &rq_d->def, nir_imm_int64(&b, 0x100000), nir_imm_int(&b, 0), nir_imm_int(&b, 0xff),
                     nir_imm_vec3(&b, 0.0f, 0.0f, 0.0f), nir_imm_float(&b, 0.001f),
                     nir_imm_vec3(&b, 0.0f, 0.0f, 1.0f), nir_imm_float(&b, 100.0f));
   nir_rq_proceed(&b, 1, &rq_d->def);
   nir_def *t = nir_rq_load(&b, 1, 32, &rq_d->def, .committed = true, .ray_query_value = nir_ray_query_value_intersection_t);

   nir_variable *pos = nir_variable_create(b.shader, nir_var_shader_out,
                                           glsl_array_type(glsl_vec4_type(), 64, 0), "pos");
   pos->data.location = VARYING_SLOT_POS;
   nir_variable *idx = nir_variable_create(b.shader, nir_var_shader_out,
                                           glsl_array_type(glsl_vector_type(GLSL_TYPE_UINT, 3), 128, 0), "indices");
   idx->data.location = VARYING_SLOT_PRIMITIVE_INDICES;
   idx->data.per_primitive = true;

   nir_set_vertex_and_primitive_count(&b, nir_imm_int(&b, 64), nir_imm_int(&b, 128), nir_undef(&b, 1, 32));
   nir_def *lane = nir_load_local_invocation_index(&b);
   nir_store_scratch(&b, t, nir_imul_imm(&b, lane, 4), .write_mask = 0x1, .align_mul = 4);
   nir_def *t_reload = nir_load_scratch(&b, 1, 32, nir_imul_imm(&b, lane, 4), .align_mul = 4);
   nir_store_deref(&b, nir_build_deref_array(&b, nir_build_deref_var(&b, pos), lane),
                   nir_vec4(&b, t_reload, nir_imm_float(&b, 0.0f), nir_imm_float(&b, 0.0f), nir_imm_float(&b, 1.0f)),
                   0xf);
   nir_store_deref(&b, nir_build_deref_array(&b, nir_build_deref_var(&b, idx), lane),
                   nir_imm_ivec3(&b, 0, 1, 2), 0x7);

   struct ac_compiler_info ac = {.gfx_level = GFX10, .lds_size_per_workgroup = 65536, .has_image_bvh_intersect_ray = false};
   struct radv_compiler_info ci = {.ac = &ac};
   CHECK(radv_nir_lower_ray_queries(b.shader, &ci));
   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));

   unsigned global_loads = 0;
   unsigned missing_ro = 0;
   nir_foreach_function_impl (impl, b.shader) {
      nir_foreach_block (block, impl) {
         nir_foreach_instr (instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);
            if (in->intrinsic == nir_intrinsic_load_global) {
               global_loads++;
               enum gl_access_qualifier acc = nir_intrinsic_access(in);
               if ((acc & (ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER)) !=
                   (ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER))
                  missing_ro++;
            }
         }
      }
   }
   CHECK(global_loads > 0);
   CHECK(missing_ro == 0);

   struct radv_bc250_mesh_contract contract;
   radv_bc250_mesh_contract_init(b.shader, &contract);
   CHECK((contract.memory_effects & RADV_BC250_STORAGE_READ) == 0);

   /* Split the RayQuery + scratch Mesh shader! */
   nir_shader *fs = build_simple_fs(false, false, false, false);
   unsigned pieces = 0;
   CHECK(radv_bc250_split_mesh(b.shader, NULL, fs, true, false, true, false, true, true, 64, 0, &pieces));
   CHECK(pieces == 2);

   ralloc_free(b.shader);

   /* 2. Hardware bvh64_intersect_ray_amd path (GFX10.3/GFX11): verify BVH global loads are still
    *    ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER and bvh64_intersect_ray_amd is accepted by split. */
   nir_builder b2 = nir_builder_init_simple_shader(MESA_SHADER_MESH, &test_nir_options, "rq_mesh_hw");
   b2.shader->info.workgroup_size[0] = 32;
   b2.shader->info.workgroup_size[1] = 1;
   b2.shader->info.workgroup_size[2] = 1;
   b2.shader->info.mesh.primitive_type = MESA_PRIM_TRIANGLES;
   b2.shader->info.mesh.max_vertices_out = 64;
   b2.shader->info.mesh.max_primitives_out = 128;
   b2.shader->info.ray_queries = 1;

   nir_variable *rq2 = nir_variable_create(b2.shader, nir_var_shader_temp, glsl_uint_type(), "rq2");
   rq2->data.ray_query = true;
   nir_deref_instr *rq2_d = nir_build_deref_var(&b2, rq2);
   nir_rq_initialize(&b2, &rq2_d->def, nir_imm_int64(&b2, 0x100000), nir_imm_int(&b2, 0), nir_imm_int(&b2, 0xff),
                     nir_imm_vec3(&b2, 0.0f, 0.0f, 0.0f), nir_imm_float(&b2, 0.001f),
                     nir_imm_vec3(&b2, 0.0f, 0.0f, 1.0f), nir_imm_float(&b2, 100.0f));
   nir_rq_proceed(&b2, 1, &rq2_d->def);
   nir_def *t2 = nir_rq_load(&b2, 1, 32, &rq2_d->def, .committed = true, .ray_query_value = nir_ray_query_value_intersection_t);

   nir_variable *pos2 = nir_variable_create(b2.shader, nir_var_shader_out,
                                            glsl_array_type(glsl_vec4_type(), 64, 0), "pos");
   pos2->data.location = VARYING_SLOT_POS;
   nir_variable *idx2 = nir_variable_create(b2.shader, nir_var_shader_out,
                                            glsl_array_type(glsl_vector_type(GLSL_TYPE_UINT, 3), 128, 0), "indices");
   idx2->data.location = VARYING_SLOT_PRIMITIVE_INDICES;
   idx2->data.per_primitive = true;

   nir_set_vertex_and_primitive_count(&b2, nir_imm_int(&b2, 64), nir_imm_int(&b2, 128), nir_undef(&b2, 1, 32));
   nir_def *lane2 = nir_load_local_invocation_index(&b2);
   nir_store_deref(&b2, nir_build_deref_array(&b2, nir_build_deref_var(&b2, pos2), lane2),
                   nir_vec4(&b2, t2, nir_imm_float(&b2, 0.0f), nir_imm_float(&b2, 0.0f), nir_imm_float(&b2, 1.0f)),
                   0xf);
   nir_store_deref(&b2, nir_build_deref_array(&b2, nir_build_deref_var(&b2, idx2), lane2),
                   nir_imm_ivec3(&b2, 0, 1, 2), 0x7);

   struct ac_compiler_info ac_hw = {.gfx_level = GFX10_3, .lds_size_per_workgroup = 65536, .has_image_bvh_intersect_ray = true};
   struct radv_compiler_info ci_hw = {.ac = &ac_hw};
   CHECK(radv_nir_lower_ray_queries(b2.shader, &ci_hw));
   nir_shader_gather_info(b2.shader, nir_shader_get_entrypoint(b2.shader));

   bool found_bvh_intersect = false;
   missing_ro = 0;
   nir_foreach_function_impl (impl, b2.shader) {
      nir_foreach_block (block, impl) {
         nir_foreach_instr (instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);
            if (in->intrinsic == nir_intrinsic_bvh64_intersect_ray_amd)
               found_bvh_intersect = true;
            if (in->intrinsic == nir_intrinsic_load_global) {
               enum gl_access_qualifier acc = nir_intrinsic_access(in);
               if ((acc & (ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER)) !=
                   (ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER))
                  missing_ro++;
            }
         }
      }
   }
   CHECK(found_bvh_intersect);
   CHECK(missing_ro == 0);
   radv_bc250_mesh_contract_init(b2.shader, &contract);
   CHECK((contract.memory_effects & RADV_BC250_STORAGE_READ) == 0);
   CHECK(radv_bc250_split_mesh(b2.shader, NULL, fs, true, false, true, false, true, true, 64, 0, &pieces));
   CHECK(pieces == 2);

   ralloc_free(b2.shader);
   ralloc_free(fs);
}

int
main(void)
{
   glsl_type_singleton_init_or_ref();
   test_use_shader_query_buf_matrix();
   test_shader_args_and_abi_lowering();
   test_split_mesh_invocation_query_guard();
   test_split_mesh_primid_with_amplification();
   test_split_mesh_pieces_above_5_and_task_grid_fold();
   test_ray_query_bvh_readonly_and_split_mesh();
   glsl_type_singleton_decref();

   printf("radv_mesh_query_and_split_test: %u checks, %u failures\n", checks, failures);
   return failures ? 1 : 0;
}
