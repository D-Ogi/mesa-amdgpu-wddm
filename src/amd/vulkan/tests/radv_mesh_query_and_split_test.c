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
#include "radv_cmd_buffer.h"
#include "radv_constants.h"
#include "radv_nir.h"
#include "radv_physical_device.h"
#include "radv_pipeline_query_suspend.h"
#include "radv_query.h"
#include "radv_shader.h"
#include "radv_shader_args.h"

extern VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL vk_icdGetInstanceProcAddr(VkInstance instance, const char *pName);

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
               if (*gds_count < max_offsets && nir_src_is_const(in->src[1]))
                  offsets[*gds_count] = nir_src_as_uint(in->src[1]);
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
   unsigned hw_wg_atomic;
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
               case nir_intrinsic_atomic_add_bc250_mesh_hw_wg_count_amd:
                  a.hw_wg_atomic++;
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

static void
test_pipeline_query_suspend_abi(void)
{
   CHECK(sizeof(Bc250PipelineQuerySuspendProcs) == 16);
   CHECK(offsetof(Bc250PipelineQuerySuspendProcs, abi_version) == 0);
   CHECK(offsetof(Bc250PipelineQuerySuspendProcs, reserved) == 4);
   CHECK(offsetof(Bc250PipelineQuerySuspendProcs, cmd_set_pipeline_query_suspended) == 8);

   PFN_bc250_get_pipeline_query_suspend_procs get_procs =
      (PFN_bc250_get_pipeline_query_suspend_procs)vk_icdGetInstanceProcAddr(
         NULL, BC250_PIPELINE_QUERY_SUSPEND_QUERY_NAME);
   CHECK(get_procs != NULL);
   CHECK(get_procs == radv_bc250_get_pipeline_query_suspend_procs);

   VkDevice fake_dev = (VkDevice)(uintptr_t)0x5678;
   Bc250PipelineQuerySuspendProcs procs;

   /* Reject NULL device or NULL out_procs. */
   memset(&procs, 0, sizeof(procs));
   procs.abi_version = BC250_PIPELINE_QUERY_SUSPEND_ABI_VERSION;
   CHECK(get_procs(VK_NULL_HANDLE, &procs) == VK_FALSE);
   CHECK(get_procs(fake_dev, NULL) == VK_FALSE);

   /* Reject mismatched ABI versions. */
   procs.abi_version = 0u;
   CHECK(get_procs(fake_dev, &procs) == VK_FALSE);
   procs.abi_version = BC250_PIPELINE_QUERY_SUSPEND_ABI_VERSION + 1u;
   CHECK(get_procs(fake_dev, &procs) == VK_FALSE);

   /* Accept ABI version 1 and populate entrypoint. */
   memset(&procs, 0xaa, sizeof(procs));
   procs.abi_version = BC250_PIPELINE_QUERY_SUSPEND_ABI_VERSION;
   CHECK(get_procs(fake_dev, &procs) == VK_TRUE);
   CHECK(procs.abi_version == BC250_PIPELINE_QUERY_SUSPEND_ABI_VERSION);
   CHECK(procs.reserved == 0u);
   CHECK(procs.cmd_set_pipeline_query_suspended == radv_bc250_cmd_set_pipeline_query_suspended);

   /* NULL commandBuffer must be a safe no-op. */
   procs.cmd_set_pipeline_query_suspended(VK_NULL_HANDLE, VK_TRUE);
   procs.cmd_set_pipeline_query_suspended(VK_NULL_HANDLE, VK_FALSE);

   /* Non-GFX / non-Compute queue families (Transfer, Video Dec/Enc) must be a safe no-op. */
   const enum radv_queue_family ignored_qfs[] = {
      RADV_QUEUE_TRANSFER,
      RADV_QUEUE_VIDEO_DEC,
      RADV_QUEUE_VIDEO_ENC,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(ignored_qfs); i++) {
      struct radv_cmd_buffer fake_cmd = {0};
      fake_cmd.qf = ignored_qfs[i];
      fake_cmd.state.active_pipeline_queries = 1;
      fake_cmd.state.active_emulated_pipeline_queries = 1;
      fake_cmd.state.external_query_suspend_depth = 0;
      VkCommandBuffer h = radv_cmd_buffer_to_handle(&fake_cmd);

      procs.cmd_set_pipeline_query_suspended(h, VK_TRUE);
      CHECK(fake_cmd.state.external_query_suspend_depth == 0);
      CHECK(fake_cmd.state.active_emulated_pipeline_queries == 1);
      CHECK(!fake_cmd.state.external_query_suspended_hw);

      procs.cmd_set_pipeline_query_suspended(h, VK_FALSE);
      CHECK(fake_cmd.state.external_query_suspend_depth == 0);
      CHECK(fake_cmd.state.active_emulated_pipeline_queries == 1);
   }
}

static nir_shader *
build_atomic_read_mesh(bool readonly_global, bool add_ubo, bool add_writable_ssbo)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_MESH, &test_nir_options, "atomic_read_mesh");
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.mesh.primitive_type = MESA_PRIM_TRIANGLES;
   b.shader->info.mesh.max_vertices_out = 64;
   b.shader->info.mesh.max_primitives_out = 128;

   nir_variable *pos = nir_variable_create(b.shader, nir_var_shader_out,
                                           glsl_array_type(glsl_vec4_type(), 64, 0), "pos");
   pos->data.location = VARYING_SLOT_POS;
   nir_variable *idx = nir_variable_create(b.shader, nir_var_shader_out,
                                           glsl_array_type(glsl_vector_type(GLSL_TYPE_UINT, 3), 128, 0), "indices");
   idx->data.location = VARYING_SLOT_PRIMITIVE_INDICES;
   idx->data.per_primitive = true;

   nir_set_vertex_and_primitive_count(&b, nir_imm_int(&b, 64), nir_imm_int(&b, 128), nir_undef(&b, 1, 32));
   nir_def *lane = nir_load_local_invocation_index(&b);

   /* Write-only external atomic (result unused). */
   nir_global_atomic(&b, 32, nir_imm_int64(&b, 0x200000), nir_imm_int(&b, 1),
                     .atomic_op = nir_atomic_op_iadd);

   /* Global load: read-only BVH/SRV vs writable storage load. */
   nir_def *val = nir_load_global(
      &b, 1, 32, nir_imm_int64(&b, 0x100000), .align_mul = 4,
      .access = readonly_global ? (ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER) : 0);

   if (add_ubo) {
      nir_def *ubo = nir_load_ubo(&b, 1, 32, nir_imm_int(&b, 0), nir_imm_int(&b, 0),
                                  .align_mul = 4, .range_base = 0, .range = 16);
      val = nir_iadd(&b, val, ubo);
   }

   if (add_writable_ssbo) {
      nir_def *ssbo = nir_load_ssbo(&b, 1, 32, nir_imm_int(&b, 0), nir_imm_int(&b, 0), .align_mul = 4);
      val = nir_iadd(&b, val, ssbo);
   }

   nir_store_deref(&b, nir_build_deref_array(&b, nir_build_deref_var(&b, pos), lane),
                   nir_vec4(&b, nir_u2f32(&b, val), nir_imm_float(&b, 0.0f), nir_imm_float(&b, 0.0f),
                            nir_imm_float(&b, 1.0f)),
                   0xf);
   nir_store_deref(&b, nir_build_deref_array(&b, nir_build_deref_var(&b, idx), lane),
                   nir_imm_ivec3(&b, 0, 1, 2), 0x7);

   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));
   return b.shader;
}

static void
test_split_mesh_external_atomic_and_readonly_vs_storage_reads(void)
{
   nir_shader *fs = build_simple_fs(false, false, false, false);
   struct radv_bc250_mesh_contract contract;
   unsigned pieces = 0;

   /* 1. Write-only external atomic + ACCESS_NON_WRITEABLE global load + UBO load: ADMITTED. */
   nir_shader *mesh_ro = build_atomic_read_mesh(true, true, false);
   radv_bc250_mesh_contract_init(mesh_ro, &contract);
   CHECK((contract.memory_effects & RADV_BC250_EXTERNAL_READ) != 0);
   CHECK((contract.memory_effects & RADV_BC250_STORAGE_READ) == 0);
   CHECK(radv_bc250_split_mesh(mesh_ro, NULL, fs, true, false, true, false, true, true, 64, 0, &pieces));
   CHECK(pieces == 2);
   ralloc_free(mesh_ro);

   /* 2. Write-only external atomic + writable global load: REJECTED. */
   nir_shader *mesh_rw_global = build_atomic_read_mesh(false, false, false);
   radv_bc250_mesh_contract_init(mesh_rw_global, &contract);
   CHECK((contract.memory_effects & RADV_BC250_STORAGE_READ) != 0);
   CHECK(!radv_bc250_split_mesh(mesh_rw_global, NULL, fs, true, false, true, false, true, true, 64, 0, &pieces));
   ralloc_free(mesh_rw_global);

   /* 3. Write-only external atomic + writable SSBO load: REJECTED. */
   nir_shader *mesh_rw_ssbo = build_atomic_read_mesh(true, false, true);
   radv_bc250_mesh_contract_init(mesh_rw_ssbo, &contract);
   CHECK((contract.memory_effects & RADV_BC250_STORAGE_READ) != 0);
   CHECK(!radv_bc250_split_mesh(mesh_rw_ssbo, NULL, fs, true, false, true, false, true, true, 64, 0, &pieces));
   ralloc_free(mesh_rw_ssbo);

   ralloc_free(fs);
}

static nir_shader *
build_cull_generic_mesh(unsigned max_verts, unsigned max_prims, unsigned wg_size, bool read_back_cull)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_MESH, &test_nir_options, "cull_generic_mesh");
   b.shader->info.workgroup_size[0] = wg_size;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.mesh.primitive_type = MESA_PRIM_TRIANGLES;
   b.shader->info.mesh.max_vertices_out = max_verts;
   b.shader->info.mesh.max_primitives_out = max_prims;

   nir_variable *pos = nir_variable_create(b.shader, nir_var_shader_out,
                                           glsl_array_type(glsl_vec4_type(), max_verts, 0), "pos");
   pos->data.location = VARYING_SLOT_POS;
   nir_variable *vattr = nir_variable_create(b.shader, nir_var_shader_out,
                                             glsl_array_type(glsl_vec4_type(), max_verts, 0), "vattr");
   vattr->data.location = VARYING_SLOT_VAR0;

   nir_variable *idx = nir_variable_create(b.shader, nir_var_shader_out,
                                           glsl_array_type(glsl_vector_type(GLSL_TYPE_UINT, 3), max_prims, 0),
                                           "indices");
   idx->data.location = VARYING_SLOT_PRIMITIVE_INDICES;
   idx->data.per_primitive = true;

   nir_variable *cull = nir_variable_create(b.shader, nir_var_shader_out,
                                            glsl_array_type(glsl_bool_type(), max_prims, 0), "cull");
   cull->data.location = VARYING_SLOT_CULL_PRIMITIVE;
   cull->data.per_primitive = true;

   nir_variable *pattr0 = nir_variable_create(b.shader, nir_var_shader_out,
                                              glsl_array_type(glsl_vec4_type(), max_prims, 0), "pattr0");
   pattr0->data.location = VARYING_SLOT_VAR1;
   pattr0->data.per_primitive = true;

   nir_variable *pattr1 = nir_variable_create(b.shader, nir_var_shader_out,
                                              glsl_array_type(glsl_vec4_type(), max_prims, 0), "pattr1");
   pattr1->data.location = VARYING_SLOT_VAR2;
   pattr1->data.per_primitive = true;

   nir_set_vertex_and_primitive_count(&b, nir_imm_int(&b, max_verts), nir_imm_int(&b, max_prims),
                                      nir_undef(&b, 1, 32));
   nir_def *lane = nir_load_local_invocation_index(&b);

   nir_store_deref(&b, nir_build_deref_array(&b, nir_build_deref_var(&b, pos), lane),
                   nir_imm_vec4(&b, 0.0f, 0.0f, 0.0f, 1.0f), 0xf);
   nir_store_deref(&b, nir_build_deref_array(&b, nir_build_deref_var(&b, vattr), lane),
                   nir_imm_vec4(&b, 1.0f, 0.0f, 0.0f, 1.0f), 0xf);

   nir_def *is_odd = nir_i2b(&b, nir_iand_imm(&b, lane, 1));
   nir_store_deref(&b, nir_build_deref_array(&b, nir_build_deref_var(&b, cull), lane), is_odd, 0x1);
   nir_def *p0_x = nir_imm_float(&b, 1.0f);
   if (read_back_cull) {
      nir_def *c = nir_load_deref(&b, nir_build_deref_array(&b, nir_build_deref_var(&b, cull), lane));
      p0_x = nir_b2f32(&b, c);
   }
   nir_store_deref(&b, nir_build_deref_array(&b, nir_build_deref_var(&b, idx), lane),
                   nir_imm_ivec3(&b, 0, 1, 2), 0x7);
   nir_store_deref(&b, nir_build_deref_array(&b, nir_build_deref_var(&b, pattr0), lane),
                   nir_vec4(&b, p0_x, nir_imm_float(&b, 2.0f), nir_imm_float(&b, 3.0f), nir_imm_float(&b, 4.0f)), 0xf);
   nir_store_deref(&b, nir_build_deref_array(&b, nir_build_deref_var(&b, pattr1), lane),
                   nir_imm_vec4(&b, 5.0f, 6.0f, 7.0f, 8.0f), 0xf);

   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));
   return b.shader;
}

static void
test_split_mesh_cull_slice_staging_and_expansion(void)
{
   nir_shader *fs = build_simple_fs(false, false, false, false);
   const struct {
      unsigned max_verts;
      unsigned max_prims;
      unsigned expected_pieces;
      unsigned full_prim_bytes;
   } cases[] = {
      {128, 126, 2, 126 * (12 + 4 + 32)},
      {256, 222, 4, 222 * (12 + 4 + 32)},
   };

   for (unsigned c = 0; c < ARRAY_SIZE(cases); c++) {
      for (unsigned par = 0; par < 2; par++) {
         nir_shader *mesh = build_cull_generic_mesh(cases[c].max_verts, cases[c].max_prims, 64, false);
         unsigned pieces = 0;
         CHECK(radv_bc250_split_mesh(mesh, NULL, fs, true, false, true, par != 0, true, true, 63, 0, &pieces));
         CHECK(pieces == cases[c].expected_pieces);
         nir_validate_shader(mesh, "cull_slice_split");
         /* Slice-sized shared staging must be far smaller than full declared-length arrays. */
         CHECK(mesh->info.shared_size < cases[c].full_prim_bytes);
         CHECK(mesh->info.shared_size < 4096);

         bool over_budget = false;
         bool dead_shared = false;
         bool compact_map = false;
         uint32_t index_staging[4] = {0};
         CHECK(radv_bc250_expand_primitive_attributes(mesh, fs, false, true, 0, &over_budget, &dead_shared,
                                                      index_staging, &compact_map, true, false, NULL, NULL));
         CHECK(!over_budget);
         nir_validate_shader(mesh, "cull_slice_expand");
         ralloc_free(mesh);
      }
   }

   /* Fallback path when shader reads back cull output: still splits and validates cleanly. */
   nir_shader *mesh_rb = build_cull_generic_mesh(128, 126, 64, true);
   unsigned pieces = 0;
   CHECK(radv_bc250_split_mesh(mesh_rb, NULL, fs, true, false, true, true, true, true, 63, 0, &pieces));
   CHECK(pieces == 2);
   CHECK(mesh_rb->info.shared_size >= 126 * (12 + 4 + 32));
   nir_validate_shader(mesh_rb, "cull_fallback_split");
   ralloc_free(mesh_rb);

   ralloc_free(fs);
}

static unsigned
cf_nesting_depth(nir_cf_node *node)
{
   unsigned depth = 0;
   while (node && node->type != nir_cf_node_function) {
      if (node->type == nir_cf_node_if)
         depth++;
      node = node->parent;
   }
   return depth;
}

static void
test_bc250_hw_wg_counter_and_abi(void)
{
   CHECK(RADV_SHADER_QUERY_BC250_MESH_HW_WG_OFFSET == 52);
   CHECK(RADV_SHADER_QUERY_BUF_SIZE >= RADV_SHADER_QUERY_BC250_MESH_HW_WG_OFFSET + 4);
   CHECK(RADV_SHADER_QUERY_BUF_SIZE <= 64);

   struct ac_compiler_info ac_gfx10 = {.gfx_level = GFX10, .wave64_vgpr_alloc_granularity = 4, .lds_size_per_workgroup = 65536};
   struct radv_graphics_state_key gfx_state = {0};
   struct radv_compiler_info ci = {.ac = &ac_gfx10};

   /* 1. bc250_count_hw_wg alone (even when ms.has_query == false) must allocate ngg_state and
    *    ngg_query_buf_va (when use_shader_query_buf == true), and lower to global_atomic_amd at offset 52. */
   ci.key.use_shader_query_buf = 1;
   struct radv_shader_stage stage = {.stage = MESA_SHADER_MESH};
   stage.info.stage = MESA_SHADER_MESH;
   stage.info.is_ngg = true;
   stage.info.ms.has_query = false;
   stage.info.ms.bc250_count_hw_wg = true;
   radv_declare_shader_args(&ci, &gfx_state, &stage, MESA_SHADER_NONE, NULL);
   CHECK(stage.args.ngg_state.used);
   CHECK(stage.args.ngg_query_buf_va.used);

   nir_builder b_vram = nir_builder_init_simple_shader(MESA_SHADER_MESH, &test_nir_options, "hw_wg_vram");
   nir_atomic_add_bc250_mesh_hw_wg_count_amd(&b_vram, nir_imm_int(&b_vram, 1));
   CHECK(radv_nir_lower_abi(b_vram.shader, GFX10, &stage, &gfx_state, 0xffff8000u, true));
   unsigned gds_cnt = 0, global_cnt = 0;
   uint32_t offsets[4] = {0};
   count_query_atomics(b_vram.shader, &gds_cnt, &global_cnt, offsets, ARRAY_SIZE(offsets));
   CHECK(gds_cnt == 0);
   CHECK(global_cnt == 1);
   CHECK(offsets[0] == RADV_SHADER_QUERY_BC250_MESH_HW_WG_OFFSET);
   ralloc_free(b_vram.shader);

   /* 2. With use_shader_query_buf == false (Linux GDS), lowers to gds_atomic_add_amd at offset 52. */
   ci.key.use_shader_query_buf = 0;
   memset(&stage.args, 0, sizeof(stage.args));
   radv_declare_shader_args(&ci, &gfx_state, &stage, MESA_SHADER_NONE, NULL);
   CHECK(stage.args.ngg_state.used);
   CHECK(!stage.args.ngg_query_buf_va.used);

   nir_builder b_gds = nir_builder_init_simple_shader(MESA_SHADER_MESH, &test_nir_options, "hw_wg_gds");
   nir_atomic_add_bc250_mesh_hw_wg_count_amd(&b_gds, nir_imm_int(&b_gds, 1));
   CHECK(radv_nir_lower_abi(b_gds.shader, GFX10, &stage, &gfx_state, 0xffff8000u, false));
   memset(offsets, 0, sizeof(offsets));
   count_query_atomics(b_gds.shader, &gds_cnt, &global_cnt, offsets, ARRAY_SIZE(offsets));
   CHECK(gds_cnt == 1);
   CHECK(global_cnt == 0);
   CHECK(offsets[0] == RADV_SHADER_QUERY_BC250_MESH_HW_WG_OFFSET);
   ralloc_free(b_gds.shader);

   /* 3. Split mesh with bc250_count_hw_wg=true: hw_wg atomic MUST be emitted BEFORE the piece_zero
    *    branch (lower if-nesting depth than MS invocation atomic). */
   ac_nir_lower_ngg_options opts = {
      .compiler_info = &ac_gfx10,
      .max_workgroup_size = 64,
      .wave_size = 32,
      .has_gen_prim_query = true,
      .has_ms_gs_invocations_query = true,
      .bc250_count_hw_wg = true,
      .bc250_split_pieces = 4,
      .bc250_split_flat_index = true,
   };
   nir_shader *mesh = build_simple_mesh(32, 32, false, false, false);
   radv_nir_lower_io(mesh);
   nir_shader_gather_info(mesh, nir_shader_get_entrypoint(mesh));
   bool scratch_ring = false;
   CHECK(ac_nir_lower_ngg_mesh(mesh, &opts, &scratch_ring));
   struct lowered_mesh_audit a = audit_lowered_mesh(mesh, 4, UINT32_MAX);
   CHECK(a.hw_wg_atomic == 1);
   CHECK(a.invoc_atomic == 1);
   CHECK(a.prim_atomic == 1);

   unsigned hw_wg_depth = 0, invoc_depth = 0;
   nir_foreach_function_impl (impl, mesh) {
      nir_foreach_block (block, impl) {
         nir_foreach_instr (instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);
            if (in->intrinsic == nir_intrinsic_atomic_add_bc250_mesh_hw_wg_count_amd) {
               CHECK(nir_src_is_const(in->src[0]) && nir_src_as_uint(in->src[0]) == 1);
               hw_wg_depth = cf_nesting_depth(&block->cf_node);
            } else if (in->intrinsic == nir_intrinsic_atomic_add_shader_invocation_count_amd) {
               invoc_depth = cf_nesting_depth(&block->cf_node);
            }
         }
      }
   }
   CHECK(hw_wg_depth == 2); /* if (lane == 0) -> if (query_enabled) */
   CHECK(invoc_depth == 3); /* if (lane == 0) -> if (query_enabled) -> if (piece == 0) */
   ralloc_free(mesh);

   /* 4. Ordered-export mesh (has_ms_gs_invocations_query=false, has_gen_prim_query=false,
    *    bc250_count_hw_wg=true): still emits hw_wg atomic, zero MS invoc/prim atomics. */
   opts.has_gen_prim_query = false;
   opts.has_ms_gs_invocations_query = false;
   opts.bc250_split_pieces = 0;
   mesh = build_simple_mesh(32, 32, false, false, false);
   radv_nir_lower_io(mesh);
   nir_shader_gather_info(mesh, nir_shader_get_entrypoint(mesh));
   CHECK(ac_nir_lower_ngg_mesh(mesh, &opts, &scratch_ring));
   a = audit_lowered_mesh(mesh, 0, UINT32_MAX);
   CHECK(a.hw_wg_atomic == 1);
   CHECK(a.invoc_atomic == 0);
   CHECK(a.prim_atomic == 0);
   ralloc_free(mesh);

   /* 5. Non-BC250 (bc250_count_hw_wg=false): zero hw_wg atomics. */
   opts.has_gen_prim_query = true;
   opts.has_ms_gs_invocations_query = true;
   opts.bc250_count_hw_wg = false;
   mesh = build_simple_mesh(32, 32, false, false, false);
   radv_nir_lower_io(mesh);
   nir_shader_gather_info(mesh, nir_shader_get_entrypoint(mesh));
   CHECK(ac_nir_lower_ngg_mesh(mesh, &opts, &scratch_ring));
   a = audit_lowered_mesh(mesh, 0, UINT32_MAX);
   CHECK(a.hw_wg_atomic == 0);
   CHECK(a.invoc_atomic == 1);
   CHECK(a.prim_atomic == 1);
   ralloc_free(mesh);
}

static void
test_query_pool_flags_stride_and_offsets(void)
{
   struct radeon_winsys ws_nogds = {.supports_gds = false};
   struct radeon_winsys ws_gds = {.supports_gds = true};
   struct radv_physical_device pdev = {0};
   pdev.info.gfx_level = GFX10;
   pdev.ws = &ws_nogds;
   pdev.use_ngg = true;
   pdev.bc250_native_mesh = true;
   pdev.emulate_mesh_shader_queries = true;
   pdev.emulate_ngg_gs_query_pipeline_stat = true;

   const uint32_t block_size = 14 * 8; /* 112 bytes on BC250 / GFX10.3+ */
   struct radv_query_pool pool;

   /* Combo 1: (uses_emulated_queries=false, uses_bc250_mesh_hw_wg=false) */
   memset(&pool, 0, sizeof(pool));
   radv_init_query_pool_flags(&pdev, VK_QUERY_TYPE_PIPELINE_STATISTICS,
                              VK_QUERY_PIPELINE_STATISTIC_CLIPPING_INVOCATIONS_BIT, &pool);
   CHECK(!pool.uses_emulated_queries);
   CHECK(!pool.uses_bc250_mesh_hw_wg);
   CHECK(!pool.uses_ace);
   CHECK(!pool.uses_shader_query_buf);
   CHECK(radv_pipeline_stat_query_emu_flags(pool.uses_emulated_queries, pool.uses_bc250_mesh_hw_wg,
                                            pool.uses_bc250_ps_vrs_skipped) == 0u);
   CHECK(radv_pipeline_stat_query_stride(block_size, pool.uses_emulated_queries, pool.uses_bc250_mesh_hw_wg,
                                         pool.uses_bc250_ps_vrs_skipped) == 224u);

   /* Combo 2: (uses_emulated_queries=true, uses_bc250_mesh_hw_wg=false) */
   memset(&pool, 0, sizeof(pool));
   radv_init_query_pool_flags(&pdev, VK_QUERY_TYPE_PIPELINE_STATISTICS,
                              VK_QUERY_PIPELINE_STATISTIC_MESH_SHADER_INVOCATIONS_BIT_EXT, &pool);
   CHECK(pool.uses_emulated_queries);
   CHECK(!pool.uses_bc250_mesh_hw_wg);
   CHECK(!pool.uses_ace);
   CHECK(pool.uses_shader_query_buf);
   CHECK(radv_pipeline_stat_query_emu_flags(pool.uses_emulated_queries, pool.uses_bc250_mesh_hw_wg,
                                            pool.uses_bc250_ps_vrs_skipped) ==
         RADV_PIPELINE_STAT_EMU_GS_PRIM_BIT);
   CHECK(radv_pipeline_stat_query_stride(block_size, pool.uses_emulated_queries, pool.uses_bc250_mesh_hw_wg,
                                         pool.uses_bc250_ps_vrs_skipped) == 240u);

   /* Combo 3: (uses_emulated_queries=false, uses_bc250_mesh_hw_wg=true) for each leak bit individually */
   const VkQueryPipelineStatisticFlagBits leak_bits[] = {
      VK_QUERY_PIPELINE_STATISTIC_INPUT_ASSEMBLY_VERTICES_BIT,
      VK_QUERY_PIPELINE_STATISTIC_INPUT_ASSEMBLY_PRIMITIVES_BIT,
      VK_QUERY_PIPELINE_STATISTIC_VERTEX_SHADER_INVOCATIONS_BIT,
      VK_QUERY_PIPELINE_STATISTIC_GEOMETRY_SHADER_INVOCATIONS_BIT,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(leak_bits); i++) {
      memset(&pool, 0, sizeof(pool));
      radv_init_query_pool_flags(&pdev, VK_QUERY_TYPE_PIPELINE_STATISTICS, leak_bits[i], &pool);
      CHECK(!pool.uses_emulated_queries);
      CHECK(pool.uses_bc250_mesh_hw_wg);
      CHECK(!pool.uses_ace);
      CHECK(pool.uses_shader_query_buf);
      CHECK(radv_pipeline_stat_query_emu_flags(pool.uses_emulated_queries, pool.uses_bc250_mesh_hw_wg,
                                               pool.uses_bc250_ps_vrs_skipped) ==
            RADV_PIPELINE_STAT_EMU_BC250_HW_WG_BIT);
      CHECK(radv_pipeline_stat_query_hw_wg_offset(block_size, pool.uses_emulated_queries) == 224u);
      CHECK(radv_pipeline_stat_query_stride(block_size, pool.uses_emulated_queries, pool.uses_bc250_mesh_hw_wg,
                                            pool.uses_bc250_ps_vrs_skipped) == 240u);
   }

   /* Combo 4: (uses_emulated_queries=true, uses_bc250_mesh_hw_wg=true) */
   memset(&pool, 0, sizeof(pool));
   radv_init_query_pool_flags(&pdev, VK_QUERY_TYPE_PIPELINE_STATISTICS,
                              VK_QUERY_PIPELINE_STATISTIC_INPUT_ASSEMBLY_VERTICES_BIT |
                                 VK_QUERY_PIPELINE_STATISTIC_GEOMETRY_SHADER_PRIMITIVES_BIT |
                                 VK_QUERY_PIPELINE_STATISTIC_MESH_SHADER_INVOCATIONS_BIT_EXT |
                                 VK_QUERY_PIPELINE_STATISTIC_TASK_SHADER_INVOCATIONS_BIT_EXT,
                              &pool);
   CHECK(pool.uses_emulated_queries);
   CHECK(pool.uses_bc250_mesh_hw_wg);
   CHECK(!pool.uses_ace);
   CHECK(pool.uses_shader_query_buf);
   CHECK(radv_pipeline_stat_query_emu_flags(pool.uses_emulated_queries, pool.uses_bc250_mesh_hw_wg,
                                            pool.uses_bc250_ps_vrs_skipped) ==
         (RADV_PIPELINE_STAT_EMU_GS_PRIM_BIT | RADV_PIPELINE_STAT_EMU_BC250_HW_WG_BIT));
   CHECK(radv_pipeline_stat_query_hw_wg_offset(block_size, pool.uses_emulated_queries) == 240u);
   CHECK(radv_pipeline_stat_query_stride(block_size, pool.uses_emulated_queries, pool.uses_bc250_mesh_hw_wg,
                                         pool.uses_bc250_ps_vrs_skipped) == 256u);

   /* Standalone MESH_PRIMITIVES_GENERATED_EXT / PRIMITIVES_GENERATED_EXT / TRANSFORM_FEEDBACK_STREAM_EXT */
   const VkQueryType standalone_types[] = {
      VK_QUERY_TYPE_MESH_PRIMITIVES_GENERATED_EXT,
      VK_QUERY_TYPE_PRIMITIVES_GENERATED_EXT,
      VK_QUERY_TYPE_TRANSFORM_FEEDBACK_STREAM_EXT,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(standalone_types); i++) {
      memset(&pool, 0, sizeof(pool));
      radv_init_query_pool_flags(&pdev, standalone_types[i], 0, &pool);
      CHECK(!pool.uses_bc250_mesh_hw_wg);
      CHECK(pool.uses_shader_query_buf);
   }

   /* Linux GDS (supports_gds=true): uses_shader_query_buf must remain false on GFX10. */
   pdev.ws = &ws_gds;
   memset(&pool, 0, sizeof(pool));
   radv_init_query_pool_flags(&pdev, VK_QUERY_TYPE_PIPELINE_STATISTICS,
                              VK_QUERY_PIPELINE_STATISTIC_INPUT_ASSEMBLY_VERTICES_BIT, &pool);
   CHECK(pool.uses_bc250_mesh_hw_wg);
   CHECK(!pool.uses_shader_query_buf);

   /* Non-BC250 (GFX10.3 / GFX11 / GFX12): uses_bc250_mesh_hw_wg is always false. */
   const enum amd_gfx_level non_bc250[] = {GFX10_3, GFX11, GFX11_5, GFX12};
   pdev.bc250_native_mesh = false;
   pdev.ws = &ws_nogds;
   for (unsigned i = 0; i < ARRAY_SIZE(non_bc250); i++) {
      pdev.info.gfx_level = non_bc250[i];
      memset(&pool, 0, sizeof(pool));
      radv_init_query_pool_flags(&pdev, VK_QUERY_TYPE_PIPELINE_STATISTICS,
                                 RADV_BC250_MESH_HW_WG_LEAK_STATS |
                                    VK_QUERY_PIPELINE_STATISTIC_MESH_SHADER_INVOCATIONS_BIT_EXT,
                                 &pool);
      CHECK(!pool.uses_bc250_mesh_hw_wg);
   }
}

static void
test_ms_prim_gen_query_discard_autocull_and_split(void)
{
   struct ac_compiler_info ac = {.gfx_level = GFX10, .lds_size_per_workgroup = 65536};
   bool scratch_ring = false;

   /* 1. rasterizer_discard=true with SetMeshOutputsEXT(3, 2): prim query MUST add 2, not 0. */
   nir_shader *mesh = build_simple_mesh(3, 2, false, false, false);
   radv_nir_lower_io(mesh);
   nir_shader_gather_info(mesh, nir_shader_get_entrypoint(mesh));
   ac_nir_lower_ngg_options opts = {
      .compiler_info = &ac,
      .max_workgroup_size = 32,
      .wave_size = 32,
      .has_gen_prim_query = true,
      .has_ms_gs_invocations_query = true,
      .rasterizer_discard = true,
   };
   CHECK(ac_nir_lower_ngg_mesh(mesh, &opts, &scratch_ring));
   NIR_PASS(_, mesh, nir_opt_intrinsics);
   NIR_PASS(_, mesh, nir_opt_constant_folding);
   unsigned prim_atomics = 0;
   nir_foreach_function_impl (impl, mesh) {
      nir_foreach_block (block, impl) {
         nir_foreach_instr (instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);
            if (in->intrinsic == nir_intrinsic_atomic_add_gen_prim_count_amd) {
               prim_atomics++;
               CHECK(nir_src_is_const(in->src[0]) && nir_src_as_uint(in->src[0]) == 2);
            }
         }
      }
   }
   CHECK(prim_atomics == 1);
   ralloc_free(mesh);

   /* 2. rasterizer_discard=true with SetMeshOutputsEXT(0, 2) (vertex_count == 0): prim query MUST add 0. */
   mesh = build_simple_mesh(3, 2, false, false, false);
   nir_foreach_block (block, nir_shader_get_entrypoint(mesh)) {
      nir_foreach_instr (instr, block) {
         if (instr->type == nir_instr_type_intrinsic) {
            nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);
            if (in->intrinsic == nir_intrinsic_set_vertex_and_primitive_count) {
               nir_builder b = nir_builder_at(nir_before_instr(instr));
               nir_src_rewrite(&in->src[0], nir_imm_int(&b, 0));
            }
         }
      }
   }
   radv_nir_lower_io(mesh);
   nir_shader_gather_info(mesh, nir_shader_get_entrypoint(mesh));
   CHECK(ac_nir_lower_ngg_mesh(mesh, &opts, &scratch_ring));
   NIR_PASS(_, mesh, nir_opt_intrinsics);
   NIR_PASS(_, mesh, nir_opt_constant_folding);
   prim_atomics = 0;
   nir_foreach_function_impl (impl, mesh) {
      nir_foreach_block (block, impl) {
         nir_foreach_instr (instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);
            if (in->intrinsic == nir_intrinsic_atomic_add_gen_prim_count_amd) {
               prim_atomics++;
               CHECK(nir_src_is_const(in->src[0]) && nir_src_as_uint(in->src[0]) == 0);
            }
         }
      }
   }
   CHECK(prim_atomics == 1);
   ralloc_free(mesh);

   /* 3. bc250_autocull=true with SetMeshOutputsEXT(6, 2): every prim query (both cull & non-cull
    *    epilogue branches) MUST report pre-cull 2, not compacted post-cull survivor count. */
   mesh = build_simple_mesh(6, 2, false, false, false);
   radv_nir_lower_io(mesh);
   nir_shader_gather_info(mesh, nir_shader_get_entrypoint(mesh));
   ac_nir_lower_ngg_options auto_opts = {
      .compiler_info = &ac,
      .max_workgroup_size = 32,
      .wave_size = 32,
      .has_gen_prim_query = true,
      .has_ms_gs_invocations_query = true,
      .bc250_autocull = true,
   };
   CHECK(ac_nir_lower_ngg_mesh(mesh, &auto_opts, &scratch_ring));
   NIR_PASS(_, mesh, nir_opt_intrinsics);
   NIR_PASS(_, mesh, nir_opt_constant_folding);
   prim_atomics = 0;
   nir_foreach_function_impl (impl, mesh) {
      nir_foreach_block (block, impl) {
         nir_foreach_instr (instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);
            if (in->intrinsic == nir_intrinsic_atomic_add_gen_prim_count_amd) {
               prim_atomics++;
               CHECK(nir_src_is_const(in->src[0]) && nir_src_as_uint(in->src[0]) == 2);
            }
         }
      }
   }
   CHECK(prim_atomics >= 1);
   ralloc_free(mesh);

   /* 4. radv_bc250_split_mesh with old_cull != NULL: stores pre-cull slice count in explicit LDS
    *    dword (not pruned by nir_remove_dead_variables), and ac_nir_lower_ngg_mesh loads that
    *    exact LDS dword for atomic_add_gen_prim_count_amd. */
   nir_shader *fs = build_simple_fs(false, false, false, false);
   nir_shader *cull_mesh = build_cull_generic_mesh(128, 126, 64, false);
   unsigned pieces = 0;
   CHECK(radv_bc250_split_mesh(cull_mesh, NULL, fs, true, false, true, true, true, true, 63, 0, &pieces));
   CHECK(pieces == 2);
   CHECK(radv_bc250_split_pre_cull_prims_lds != UINT32_MAX);
   const uint32_t pre_cull_lds = radv_bc250_split_pre_cull_prims_lds;
   CHECK(pre_cull_lds + 4 <= cull_mesh->info.shared_size);

   unsigned pre_cull_stores = 0;
   nir_foreach_function_impl (impl, cull_mesh) {
      nir_foreach_block (block, impl) {
         nir_foreach_instr (instr, block) {
            if (instr->type == nir_instr_type_intrinsic) {
               nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);
               if (in->intrinsic == nir_intrinsic_store_shared && nir_src_is_const(in->src[1]) &&
                   nir_intrinsic_base(in) + nir_src_as_uint(in->src[1]) == pre_cull_lds)
                  pre_cull_stores++;
            }
         }
      }
   }
   CHECK(pre_cull_stores == 1);

   bool over_budget = false, dead_shared = false, compact_map = false;
   uint32_t index_staging[4] = {0};
   CHECK(radv_bc250_expand_primitive_attributes(cull_mesh, fs, false, true, 0, &over_budget, &dead_shared,
                                                index_staging, &compact_map, true, false, NULL, NULL));
   CHECK(!over_budget);
   strip_push_constants_for_test(cull_mesh);
   radv_nir_lower_io(cull_mesh);
   nir_shader_gather_info(cull_mesh, nir_shader_get_entrypoint(cull_mesh));

   ac_nir_lower_ngg_options split_opts = {
      .compiler_info = &ac,
      .max_workgroup_size = 256,
      .wave_size = 64,
      .has_gen_prim_query = true,
      .has_ms_gs_invocations_query = true,
      .bc250_count_hw_wg = true,
      .bc250_split_pieces = pieces,
      .bc250_split_flat_index = true,
      .bc250_split_pre_cull_prims_lds = true,
      .bc250_split_pre_cull_prims_lds_addr = pre_cull_lds,
   };
   CHECK(ac_nir_lower_ngg_mesh(cull_mesh, &split_opts, &scratch_ring));
   bool prim_reads_pre_cull_lds = false;
   nir_foreach_function_impl (impl, cull_mesh) {
      nir_foreach_block (block, impl) {
         nir_foreach_instr (instr, block) {
            if (instr->type == nir_instr_type_intrinsic) {
               nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);
               if (in->intrinsic == nir_intrinsic_atomic_add_gen_prim_count_amd) {
                  nir_instr *src_instr = nir_def_instr(in->src[0].ssa);
                  if (src_instr->type == nir_instr_type_intrinsic) {
                     nir_intrinsic_instr *ld = nir_instr_as_intrinsic(src_instr);
                     if (ld->intrinsic == nir_intrinsic_load_shared && nir_intrinsic_base(ld) == pre_cull_lds)
                        prim_reads_pre_cull_lds = true;
                  }
               }
            }
         }
      }
   }
   CHECK(prim_reads_pre_cull_lds);
   ralloc_free(cull_mesh);

   /* 5. Split without old_cull must NOT set radv_bc250_split_pre_cull_prims_lds. */
   nir_shader *nocull_mesh = build_simple_mesh(64, 128, false, false, false);
   CHECK(radv_bc250_split_mesh(nocull_mesh, NULL, fs, true, false, true, false, true, true, 64, 0, &pieces));
   CHECK(radv_bc250_split_pre_cull_prims_lds == UINT32_MAX);
   ralloc_free(nocull_mesh);
   ralloc_free(fs);
}

static nir_shader *
build_largemesh_fs(unsigned num_vtx_vec4, unsigned num_prim_vec4)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, &test_nir_options, "largemesh_fs");
   nir_variable *out = nir_variable_create(b.shader, nir_var_shader_out, glsl_vec4_type(), "color");
   out->data.location = FRAG_RESULT_DATA0;
   nir_def *acc = nir_imm_vec4(&b, 0.0f, 0.0f, 0.0f, 1.0f);
   for (unsigned i = 0; i < num_vtx_vec4 + num_prim_vec4; i++) {
      nir_variable *in = nir_variable_create(b.shader, nir_var_shader_in, glsl_vec4_type(), "in_var");
      in->data.location = VARYING_SLOT_VAR0 + i;
      if (i >= num_vtx_vec4) {
         in->data.per_primitive = true;
         in->data.interpolation = INTERP_MODE_FLAT;
      }
      acc = nir_fadd(&b, acc, nir_load_var(&b, in));
   }
   nir_store_var(&b, out, acc, 0xf);
   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));
   return b.shader;
}

static nir_shader *
build_largemesh_nir(unsigned max_verts, unsigned max_prims, unsigned num_vtx_vec4, unsigned num_prim_vec4,
                    unsigned groupshared_bytes)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_MESH, &test_nir_options, "largemesh_ms");
   b.shader->info.workgroup_size[0] = 64;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.mesh.primitive_type = MESA_PRIM_TRIANGLES;
   b.shader->info.mesh.max_vertices_out = max_verts;
   b.shader->info.mesh.max_primitives_out = max_prims;
   b.shader->info.shared_size = groupshared_bytes;

   nir_def *lane = nir_load_local_invocation_index(&b);
   nir_def *lane_f = nir_u2f32(&b, lane);
   nir_def *shared_val = nir_imm_float(&b, 1.0f);
   if (groupshared_bytes >= 4) {
      nir_store_shared(&b, lane, nir_imm_int(&b, 0), .base = 0, .write_mask = 1, .align_mul = 4, .align_offset = 0);
      nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP, .memory_scope = SCOPE_WORKGROUP,
                  .memory_semantics = NIR_MEMORY_ACQ_REL, .memory_modes = nir_var_mem_shared);
      shared_val = nir_u2f32(&b, nir_load_shared(&b, 1, 32, nir_imm_int(&b, 0), .base = 0, .align_mul = 4,
                                                 .align_offset = 0));
   }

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
   nir_store_deref(&b, nir_build_deref_array(&b, nir_build_deref_var(&b, pos), lane),
                   nir_vec4(&b, lane_f, shared_val, nir_imm_float(&b, 0.0f), nir_imm_float(&b, 1.0f)), 0xf);
   nir_store_deref(&b, nir_build_deref_array(&b, nir_build_deref_var(&b, idx), lane),
                   nir_imm_ivec3(&b, 0, 1, 2), 0x7);

   for (unsigned i = 0; i < num_vtx_vec4; i++) {
      nir_variable *v = nir_variable_create(b.shader, nir_var_shader_out,
                                            glsl_array_type(glsl_vec4_type(), max_verts, 0), "vattr");
      v->data.location = VARYING_SLOT_VAR0 + i;
      nir_def *val = nir_vec4(&b, lane_f, nir_imm_float(&b, (float)(i + 1)), shared_val, nir_imm_float(&b, 1.0f));
      nir_store_deref(&b, nir_build_deref_array(&b, nir_build_deref_var(&b, v), lane), val, 0xf);
   }
   for (unsigned i = 0; i < num_prim_vec4; i++) {
      nir_variable *p = nir_variable_create(b.shader, nir_var_shader_out,
                                            glsl_array_type(glsl_vec4_type(), max_prims, 0), "pattr");
      p->data.location = VARYING_SLOT_VAR0 + num_vtx_vec4 + i;
      p->data.per_primitive = true;
      nir_def *val = nir_vec4(&b, lane_f, nir_imm_float(&b, (float)(100 + i)), shared_val, nir_imm_float(&b, 1.0f));
      nir_store_deref(&b, nir_build_deref_array(&b, nir_build_deref_var(&b, p), lane), val, 0xf);
   }

   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));
   return b.shader;
}

static void
test_bc250_largemesh_vram_staging(void)
{
   struct ac_compiler_info ac = {
      .gfx_level = GFX10,
      .wave64_vgpr_alloc_granularity = 4,
      .lds_size_per_workgroup = 65536,
      .has_attr_ring = false,
   };

   /* (a) LargeMesh-shaped NIR (V=256, P=222, 8 per-vertex vec4s = 32 KiB, 2 per-primitive vec4s,
    *     4 KiB groupshared): attempt 0 fails with over_budget + needs_vram_staging; retry with
    *     allow_vram_staging succeeds, emits coherent buffer_amd on RING_MS_SCRATCH, keeps LDS
    *     < 29 KiB, updates expansion barrier, and lowers cleanly through ac_nir_lower_ngg_mesh. */
   {
      nir_shader *fs = build_largemesh_fs(7, 2);
      nir_shader *mesh = build_largemesh_nir(256, 222, 7, 2, 4096);
      unsigned pieces = 0;
      CHECK(radv_bc250_split_mesh(mesh, NULL, fs, true, false, true, false, true, true, 63, 0, &pieces));
      CHECK(pieces == 4);
      nir_validate_shader(mesh, "bd504_largemesh_split");

      nir_shader *mesh_attempt0 = nir_shader_clone(NULL, mesh);
      nir_shader *fs_attempt0 = nir_shader_clone(NULL, fs);
      bool over_budget = false, dead_shared = false, compact_map = false, needs_vram = false;
      uint32_t index_staging[4] = {0};
      uint32_t vram_bytes = 999;
      CHECK(!radv_bc250_expand_primitive_attributes(mesh_attempt0, fs_attempt0, true, false,
                                                    RADV_BC250_DIRECT_READ_ALL, &over_budget, &dead_shared,
                                                    index_staging, &compact_map, true, false, &needs_vram,
                                                    &vram_bytes));
      CHECK(over_budget);
      CHECK(needs_vram);
      CHECK(vram_bytes == 0);
      ralloc_free(mesh_attempt0);
      ralloc_free(fs_attempt0);

      over_budget = dead_shared = compact_map = needs_vram = false;
      memset(index_staging, 0, sizeof(index_staging));
      vram_bytes = 0;
      CHECK(radv_bc250_expand_primitive_attributes(mesh, fs, true, true, RADV_BC250_DIRECT_READ_ALL,
                                                   &over_budget, &dead_shared, index_staging, &compact_map, true,
                                                   true, &needs_vram, &vram_bytes));
      CHECK(!over_budget);
      CHECK(needs_vram);
      CHECK(!compact_map);
      CHECK(vram_bytes > 0);
      CHECK(vram_bytes <= AC_MESH_SCRATCH_ENTRY_BYTES);
      CHECK(mesh->info.shared_size < 29 * 1024);
      nir_validate_shader(mesh, "bd504_largemesh_vram_expand");

      unsigned buf_loads = 0, buf_stores = 0, orig_shared_loads = 0, orig_shared_stores = 0;
      unsigned shader_out_barriers = 0;
      nir_foreach_function_impl (impl, mesh) {
         nir_foreach_block (block, impl) {
            nir_foreach_instr (instr, block) {
               if (instr->type != nir_instr_type_intrinsic)
                  continue;
               nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);
               if (in->intrinsic == nir_intrinsic_load_buffer_amd) {
                  buf_loads++;
                  CHECK(nir_intrinsic_access(in) == ACCESS_COHERENT);
                  CHECK(nir_intrinsic_memory_modes(in) == nir_var_shader_out);
                  CHECK(nir_def_instr(in->src[0].ssa)->type == nir_instr_type_intrinsic &&
                        nir_instr_as_intrinsic(nir_def_instr(in->src[0].ssa))->intrinsic ==
                           nir_intrinsic_load_ring_mesh_scratch_amd);
                  CHECK(nir_def_instr(in->src[2].ssa)->type == nir_instr_type_intrinsic &&
                        nir_instr_as_intrinsic(nir_def_instr(in->src[2].ssa))->intrinsic ==
                           nir_intrinsic_load_ring_mesh_scratch_offset_amd);
               } else if (in->intrinsic == nir_intrinsic_store_buffer_amd) {
                  buf_stores++;
                  CHECK(nir_intrinsic_access(in) == ACCESS_COHERENT);
                  CHECK(nir_intrinsic_memory_modes(in) == nir_var_shader_out);
                  CHECK(nir_def_instr(in->src[1].ssa)->type == nir_instr_type_intrinsic &&
                        nir_instr_as_intrinsic(nir_def_instr(in->src[1].ssa))->intrinsic ==
                           nir_intrinsic_load_ring_mesh_scratch_amd);
                  CHECK(nir_def_instr(in->src[3].ssa)->type == nir_instr_type_intrinsic &&
                        nir_instr_as_intrinsic(nir_def_instr(in->src[3].ssa))->intrinsic ==
                           nir_intrinsic_load_ring_mesh_scratch_offset_amd);
               } else if (in->intrinsic == nir_intrinsic_load_shared && nir_intrinsic_base(in) == 0 &&
                          nir_src_is_const(in->src[0]) && nir_src_as_uint(in->src[0]) == 0) {
                  orig_shared_loads++;
               } else if (in->intrinsic == nir_intrinsic_store_shared && nir_intrinsic_base(in) == 0 &&
                          nir_src_is_const(in->src[1]) && nir_src_as_uint(in->src[1]) == 0) {
                  orig_shared_stores++;
               } else if (in->intrinsic == nir_intrinsic_barrier &&
                          (nir_intrinsic_memory_modes(in) & (nir_var_mem_shared | nir_var_shader_out)) ==
                             (nir_var_mem_shared | nir_var_shader_out)) {
                  shader_out_barriers++;
               }
            }
         }
      }
      CHECK(buf_loads > 0);
      CHECK(buf_stores > 0);
      CHECK(orig_shared_loads >= 1);
      CHECK(orig_shared_stores >= 1);
      CHECK(shader_out_barriers >= 1);

      strip_push_constants_for_test(mesh);
      radv_nir_lower_io(mesh);
      nir_shader_gather_info(mesh, nir_shader_get_entrypoint(mesh));

      bool scratch_ring = false, scratch_overflow = false;
      ac_nir_lower_ngg_options opts = {
         .compiler_info = &ac,
         .max_workgroup_size = 256,
         .wave_size = 64,
         .bc250_scratch_ring_offset = vram_bytes,
         .bc250_scratch_ring_overflow = &scratch_overflow,
      };
      CHECK(ac_nir_lower_ngg_mesh(mesh, &opts, &scratch_ring));
      CHECK(scratch_ring);
      CHECK(!scratch_overflow);
      CHECK(mesh->info.shared_size <= 32 * 1024);

      /* Verify NGG scratch-ring stores/loads start at or after align(vram_bytes, 16). */
      const uint32_t aligned_base = align(vram_bytes, 16);
      unsigned post_offset_stores = 0;
      nir_foreach_function_impl (impl, mesh) {
         nir_foreach_block (block, impl) {
            nir_foreach_instr (instr, block) {
               if (instr->type != nir_instr_type_intrinsic)
                  continue;
               nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);
               if (in->intrinsic == nir_intrinsic_store_buffer_amd && nir_intrinsic_base(in) >= aligned_base)
                  post_offset_stores++;
            }
         }
      }
      CHECK(post_offset_stores > 0);

      ralloc_free(mesh);
      ralloc_free(fs);
   }

   /* (b) Extreme 28 KiB groupshared + 32 KiB per-vertex outputs: passes without UNREACHABLE,
    *     spills indices too (zeroing index_staging[4]), keeps LDS <= 32 KiB. */
   {
      nir_shader *fs = build_largemesh_fs(7, 2);
      nir_shader *mesh = build_largemesh_nir(256, 56, 7, 2, 28 * 1024);
      bool over_budget = false, dead_shared = false, compact_map = false, needs_vram = false;
      uint32_t index_staging[4] = {1, 2, 3, 4};
      uint32_t vram_bytes = 0;
      CHECK(radv_bc250_expand_primitive_attributes(mesh, fs, false, true, RADV_BC250_DIRECT_READ_ALL,
                                                   &over_budget, &dead_shared, index_staging, &compact_map, true,
                                                   true, &needs_vram, &vram_bytes));
      CHECK(!over_budget);
      CHECK(needs_vram);
      CHECK(vram_bytes >= 32 * 1024);
      CHECK(vram_bytes <= AC_MESH_SCRATCH_ENTRY_BYTES);
      CHECK(mesh->info.shared_size < 29 * 1024);
      CHECK(index_staging[0] == 0 && index_staging[1] == 0 && index_staging[2] == 0 && index_staging[3] == 0);
      nir_validate_shader(mesh, "bd504_extreme_vram_expand");

      radv_nir_lower_io(mesh);
      nir_shader_gather_info(mesh, nir_shader_get_entrypoint(mesh));

      bool scratch_ring = false, scratch_overflow = false;
      ac_nir_lower_ngg_options opts = {
         .compiler_info = &ac,
         .max_workgroup_size = 256,
         .wave_size = 64,
         .bc250_scratch_ring_offset = vram_bytes,
         .bc250_scratch_ring_overflow = &scratch_overflow,
      };
      CHECK(ac_nir_lower_ngg_mesh(mesh, &opts, &scratch_ring));
      CHECK(scratch_ring);
      CHECK(!scratch_overflow);
      CHECK(mesh->info.shared_size <= 32 * 1024);

      ralloc_free(mesh);
      ralloc_free(fs);
   }

   /* (c) Small/Medium (<= 28 KiB) shader stays 100% LDS-only even with allow_vram_staging=true. */
   {
      nir_shader *fs = build_largemesh_fs(1, 1);
      nir_shader *mesh = build_largemesh_nir(64, 40, 1, 1, 1024);
      bool over_budget = false, dead_shared = false, compact_map = false, needs_vram = true;
      uint32_t index_staging[4] = {0};
      uint32_t vram_bytes = 1234;
      CHECK(radv_bc250_expand_primitive_attributes(mesh, fs, false, true, 0, &over_budget, &dead_shared,
                                                   index_staging, &compact_map, true, true, &needs_vram,
                                                   &vram_bytes));
      CHECK(!over_budget);
      CHECK(!needs_vram);
      CHECK(vram_bytes == 0);
      CHECK(index_staging[1] > 0 && index_staging[3] == 64);

      unsigned buf_ops = 0;
      nir_foreach_function_impl (impl, mesh) {
         nir_foreach_block (block, impl) {
            nir_foreach_instr (instr, block) {
               if (instr->type != nir_instr_type_intrinsic)
                  continue;
               nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);
               if (in->intrinsic == nir_intrinsic_load_buffer_amd || in->intrinsic == nir_intrinsic_store_buffer_amd)
                  buf_ops++;
            }
         }
      }
      CHECK(buf_ops == 0);

      ralloc_free(mesh);
      ralloc_free(fs);
   }

   /* (d) AC_MESH_SCRATCH_ENTRY_BYTES (160 KiB) overflow sets bc250_scratch_overflow = true,
    *     and pre-expansion VRAM staging > 160 KiB fails closed cleanly. */
   {
      nir_shader *fs = build_largemesh_fs(7, 2);
      nir_shader *mesh = build_largemesh_nir(256, 56, 7, 2, 28 * 1024);
      bool over_budget = false, dead_shared = false, compact_map = false, needs_vram = false;
      uint32_t index_staging[4] = {0};
      uint32_t vram_bytes = 0;
      CHECK(radv_bc250_expand_primitive_attributes(mesh, fs, false, true, 0, &over_budget, &dead_shared,
                                                   index_staging, &compact_map, true, true, &needs_vram,
                                                   &vram_bytes));
      radv_nir_lower_io(mesh);
      nir_shader_gather_info(mesh, nir_shader_get_entrypoint(mesh));

      bool scratch_ring = false, scratch_overflow = false;
      ac_nir_lower_ngg_options opts = {
         .compiler_info = &ac,
         .max_workgroup_size = 256,
         .wave_size = 64,
         .bc250_scratch_ring_offset = AC_MESH_SCRATCH_ENTRY_BYTES - 1024,
         .bc250_scratch_ring_overflow = &scratch_overflow,
      };
      CHECK(ac_nir_lower_ngg_mesh(mesh, &opts, &scratch_ring));
      CHECK(scratch_ring);
      CHECK(scratch_overflow);

      ralloc_free(mesh);
      ralloc_free(fs);

      /* Pre-expansion VRAM staging > 160 KiB fails closed without requesting another LDS retry
       * and without mutating shader outputs into half-lowered shared variables. */
      nir_shader *fs_huge = build_largemesh_fs(1, 1);
      nir_shader *mesh_huge = build_largemesh_nir(256, 16, 40, 1, 28 * 1024);
      over_budget = false;
      needs_vram = false;
      vram_bytes = 0;
      CHECK(!radv_bc250_expand_primitive_attributes(mesh_huge, fs_huge, false, true, 0, &over_budget,
                                                    &dead_shared, index_staging, &compact_map, true, true,
                                                    &needs_vram, &vram_bytes));
      CHECK(!over_budget);
      CHECK(needs_vram);
      CHECK(vram_bytes == 0);
      CHECK(mesh_huge->info.mesh.max_vertices_out == 256);
      unsigned huge_shader_outs = 0, huge_shared_vars = 0;
      nir_foreach_shader_out_variable (var, mesh_huge)
         huge_shader_outs++;
      nir_foreach_variable_with_modes (var, mesh_huge, nir_var_mem_shared)
         huge_shared_vars++;
      CHECK(huge_shader_outs == 43);
      CHECK(huge_shared_vars == 0);
      nir_validate_shader(mesh_huge, "bd504_huge_fail_closed_unmutated");
      ralloc_free(mesh_huge);
      ralloc_free(fs_huge);
   }

   /* (e) LargeMesh with CullPrimitive (V=256, P=222, cull_compaction=1, generic_primitive_arrays=2,
    *     > 28 KiB per-vertex + groupshared) splits, expands with VRAM staging, and lowers cleanly. */
   {
      nir_shader *fs = build_largemesh_fs(7, 2);
      nir_shader *mesh = build_largemesh_nir(256, 222, 7, 2, 4096);
      nir_variable *cull = nir_variable_create(mesh, nir_var_shader_out,
                                               glsl_array_type(glsl_bool_type(), 222, 0), "cull");
      cull->data.location = VARYING_SLOT_CULL_PRIMITIVE;
      cull->data.per_primitive = true;
      nir_builder cb = nir_builder_at(nir_after_cf_list(&nir_shader_get_entrypoint(mesh)->body));
      nir_def *lane = nir_load_local_invocation_index(&cb);
      nir_store_deref(&cb, nir_build_deref_array(&cb, nir_build_deref_var(&cb, cull), lane),
                      nir_i2b(&cb, nir_iand_imm(&cb, lane, 1)), 1);
      nir_shader_gather_info(mesh, nir_shader_get_entrypoint(mesh));

      unsigned pieces = 0;
      CHECK(radv_bc250_split_mesh(mesh, NULL, fs, true, false, true, true, true, true, 63, 0, &pieces));
      CHECK(pieces == 4);
      bool over_budget = false, dead_shared = false, compact_map = false, needs_vram = false;
      uint32_t index_staging[4] = {0};
      uint32_t vram_bytes = 0;
      CHECK(radv_bc250_expand_primitive_attributes(mesh, fs, false, true, RADV_BC250_DIRECT_READ_ALL,
                                                   &over_budget, &dead_shared, index_staging, &compact_map, true,
                                                   true, &needs_vram, &vram_bytes));
      CHECK(!over_budget);
      CHECK(needs_vram);
      CHECK(vram_bytes > 0);
      CHECK(mesh->info.shared_size < 29 * 1024);
      nir_validate_shader(mesh, "bd504_largemesh_cull_expand");

      strip_push_constants_for_test(mesh);
      radv_nir_lower_io(mesh);
      nir_shader_gather_info(mesh, nir_shader_get_entrypoint(mesh));
      bool scratch_ring = false, scratch_overflow = false;
      ac_nir_lower_ngg_options opts = {
         .compiler_info = &ac,
         .max_workgroup_size = 256,
         .wave_size = 64,
         .bc250_scratch_ring_offset = vram_bytes,
         .bc250_scratch_ring_overflow = &scratch_overflow,
      };
      CHECK(ac_nir_lower_ngg_mesh(mesh, &opts, &scratch_ring));
      CHECK(scratch_ring);
      CHECK(!scratch_overflow);
      CHECK(mesh->info.shared_size <= 32 * 1024);

      ralloc_free(mesh);
      ralloc_free(fs);
   }

   /* (f) Unsplit (P <= 85) per-vertex-only large mesh (0 per-primitive generic outputs, > 28 KiB
    *     per-vertex staging): attempt 0 fails with over_budget + needs_vram_staging (triggering
    *     bc250_lds_refused on fail-closed so radv_bc250_fit_retry escalates to allow_scratch),
    *     and attempt 1 with allow_vram_staging expands into a protected route and lowers cleanly. */
   {
      nir_shader *fs = build_largemesh_fs(7, 0);
      nir_shader *mesh = build_largemesh_nir(256, 64, 7, 0, 4096);
      CHECK(!radv_bc250_mesh_needs_expansion(mesh));

      nir_shader *mesh_attempt0 = nir_shader_clone(NULL, mesh);
      nir_shader *fs_attempt0 = nir_shader_clone(NULL, fs);
      bool over_budget = false, dead_shared = false, compact_map = false, needs_vram = false;
      uint32_t index_staging[4] = {0};
      uint32_t vram_bytes = 0;
      CHECK(!radv_bc250_expand_primitive_attributes(mesh_attempt0, fs_attempt0, true, false,
                                                    RADV_BC250_DIRECT_READ_ALL, &over_budget, &dead_shared,
                                                    index_staging, &compact_map, true, false, &needs_vram,
                                                    &vram_bytes));
      CHECK(over_budget);
      CHECK(needs_vram);
      CHECK(vram_bytes == 0);
      CHECK(!radv_bc250_mesh_protected_route(false, false, false, false, 0, false));
      nir_validate_shader(mesh_attempt0, "bd504_unsplit_vtx_only_attempt0");
      ralloc_free(mesh_attempt0);
      ralloc_free(fs_attempt0);

      over_budget = dead_shared = compact_map = needs_vram = false;
      memset(index_staging, 0, sizeof(index_staging));
      vram_bytes = 0;
      CHECK(radv_bc250_expand_primitive_attributes(mesh, fs, true, true, RADV_BC250_DIRECT_READ_ALL,
                                                   &over_budget, &dead_shared, index_staging, &compact_map, true,
                                                   true, &needs_vram, &vram_bytes));
      CHECK(!over_budget);
      CHECK(needs_vram);
      CHECK(!compact_map);
      CHECK(vram_bytes > 0);
      CHECK(vram_bytes <= AC_MESH_SCRATCH_ENTRY_BYTES);
      CHECK(mesh->info.shared_size < 29 * 1024);
      CHECK(radv_bc250_mesh_protected_route(false, false, false, true, 0, false));
      nir_validate_shader(mesh, "bd504_unsplit_vtx_only_vram_expand");

      radv_nir_lower_io(mesh);
      nir_shader_gather_info(mesh, nir_shader_get_entrypoint(mesh));
      bool scratch_ring = false, scratch_overflow = false;
      ac_nir_lower_ngg_options opts = {
         .compiler_info = &ac,
         .max_workgroup_size = 256,
         .wave_size = 64,
         .bc250_scratch_ring_offset = vram_bytes,
         .bc250_scratch_ring_overflow = &scratch_overflow,
      };
      CHECK(ac_nir_lower_ngg_mesh(mesh, &opts, &scratch_ring));
      CHECK(scratch_ring);
      CHECK(!scratch_overflow);
      CHECK(mesh->info.shared_size <= 32 * 1024);

      ralloc_free(mesh);
      ralloc_free(fs);
   }

   /* (g) VRAM alignment invariance with 8-byte aligned 64-bit outputs:
    *     A POINTS shader (P=1, indices = uint[1] = 4 B < 8 B) with a 4 B uniform output
    *     (float[1]) and a 12 B 1-element uniform output (vec3[1]) packed before 64-bit
    *     outputs up to exact AC_MESH_SCRATCH_ENTRY_BYTES must never grow vram_staging_bytes
    *     through list-order relocation of uniform_cell or narrow_indices. */
   {
      nir_builder fb = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, &test_nir_options, "vram_align_fs");
      nir_variable *fin0 = nir_variable_create(fb.shader, nir_var_shader_in, glsl_float_type(), "in0");
      fin0->data.location = VARYING_SLOT_VAR0;
      fin0->data.interpolation = INTERP_MODE_FLAT;
      nir_variable *fout = nir_variable_create(fb.shader, nir_var_shader_out, glsl_vec4_type(), "col");
      fout->data.location = FRAG_RESULT_DATA0;
      nir_store_var(&fb, fout, nir_vec4(&fb, nir_load_var(&fb, fin0), nir_imm_float(&fb, 0.0f),
                                        nir_imm_float(&fb, 0.0f), nir_imm_float(&fb, 1.0f)),
                    0xf);
      nir_shader_gather_info(fb.shader, nir_shader_get_entrypoint(fb.shader));

      nir_builder mb = nir_builder_init_simple_shader(MESA_SHADER_MESH, &test_nir_options, "vram_align_ms");
      nir_shader *mesh = mb.shader;
      mesh->info.workgroup_size[0] = 64;
      mesh->info.workgroup_size[1] = 1;
      mesh->info.workgroup_size[2] = 1;
      mesh->info.mesh.max_vertices_out = 252;
      mesh->info.mesh.max_primitives_out = 1;
      mesh->info.mesh.primitive_type = MESA_PRIM_POINTS;
      /* 28 KiB pre-existing shared memory forces every output (including 4 B indices) to spill to VRAM. */
      mesh->info.shared_size = 28 * 1024;

      nir_def *lane = nir_load_local_invocation_index(&mb);
      nir_set_vertex_and_primitive_count(&mb, nir_imm_int(&mb, 252), nir_imm_int(&mb, 1), nir_undef(&mb, 1, 32));

      /* Layout before replacement (all in vram_vars, every per-vertex array has length 252 and
       * every per-primitive array has length 1):
       *   pos: vec4[252] = 4032 B (align 4) -> [0..4032)
       *   indices: uint[1] = 4 B (align 4) -> [4032..4036)
       *   u_scalar: float[1] = 4 B (align 4, uniform) -> [4036..4040)
       *   u_vec3: vec3[1] = 12 B (align 4, uniform) -> [4040..4052)
       *   pad4: float[1] = 4 B (align 4, non-uniform) -> [4052..4056) -> 8-byte aligned!
       *   big64[0..18]: u64vec4[252] (8064 B each, align 8) -> 19 * 8064 = 153216 B -> [4056..157272)
       *   tail_v2: u64vec2[252] = 4032 B (align 8) -> [157272..161304)
       *   tail_s1: uint64_t[252] = 2016 B (align 8) -> [161304..163320)
       *   tail_u16: uint16_t[252] = 504 B (align 2) -> [163320..163824)
       *   tail_p: u64vec2[1] = 16 B (align 8) -> [163824..163840) == exact AC_MESH_SCRATCH_ENTRY_BYTES!
       * Moving indices (4 B -> 2 B), u_scalar (4 B -> 4 B), or u_vec3 (12 B -> 12 B) to the tail
       * would pad big64[0] back up to 4056 B, pushing total to 163842..163852 B (align 16 = 163856 B > 160 KiB). */
      nir_variable *pos = nir_variable_create(mesh, nir_var_shader_out, glsl_array_type(glsl_vec4_type(), 252, 0), "pos");
      pos->data.location = VARYING_SLOT_POS;
      nir_store_deref(&mb, nir_build_deref_array(&mb, nir_build_deref_var(&mb, pos), lane),
                      nir_imm_vec4(&mb, 0.0f, 0.0f, 0.0f, 1.0f), 0xf);

      nir_variable *idx = nir_variable_create(mesh, nir_var_shader_out, glsl_array_type(glsl_uint_type(), 1, 0), "idx");
      idx->data.location = VARYING_SLOT_PRIMITIVE_INDICES;
      idx->data.per_primitive = true;
      nir_store_deref(&mb, nir_build_deref_array_imm(&mb, nir_build_deref_var(&mb, idx), 0), nir_imm_int(&mb, 0), 0x1);

      nir_variable *u_scalar = nir_variable_create(mesh, nir_var_shader_out, glsl_array_type(glsl_float_type(), 1, 0), "u_scalar");
      u_scalar->data.location = VARYING_SLOT_VAR0;
      u_scalar->data.per_primitive = true;
      nir_store_deref(&mb, nir_build_deref_array_imm(&mb, nir_build_deref_var(&mb, u_scalar), 0),
                      nir_imm_float(&mb, 1.0f), 0x1);

      nir_variable *u_vec3 = nir_variable_create(mesh, nir_var_shader_out, glsl_array_type(glsl_vec_type(3), 1, 0), "u_vec3");
      u_vec3->data.location = VARYING_SLOT_VAR1;
      u_vec3->data.per_primitive = true;
      nir_store_deref(&mb, nir_build_deref_array_imm(&mb, nir_build_deref_var(&mb, u_vec3), 0),
                      nir_imm_vec3(&mb, 1.0f, 2.0f, 3.0f), 0x7);

      nir_variable *pad4 = nir_variable_create(mesh, nir_var_shader_out, glsl_array_type(glsl_float_type(), 1, 0), "pad4");
      pad4->data.location = VARYING_SLOT_VAR2;
      pad4->data.per_primitive = true;
      nir_store_deref(&mb, nir_build_deref_array_imm(&mb, nir_build_deref_var(&mb, pad4), 0),
                      nir_u2f32(&mb, lane), 0x1);

      const struct glsl_type *u64vec4_t = glsl_vector_type(GLSL_TYPE_UINT64, 4);
      const struct glsl_type *u64vec2_t = glsl_vector_type(GLSL_TYPE_UINT64, 2);
      for (unsigned k = 0; k < 19; k++) {
         char name[24];
         snprintf(name, sizeof(name), "big64_%u", k);
         nir_variable *v = nir_variable_create(mesh, nir_var_shader_out, glsl_array_type(u64vec4_t, 252, 0), name);
         v->data.location = VARYING_SLOT_VAR3 + k;
         nir_store_deref(&mb, nir_build_deref_array(&mb, nir_build_deref_var(&mb, v), lane),
                         nir_imm_ivec4_intN(&mb, k, k + 1, k + 2, k + 3, 64), 0xf);
      }
      nir_variable *tail_v2 = nir_variable_create(mesh, nir_var_shader_out, glsl_array_type(u64vec2_t, 252, 0), "tail_v2");
      tail_v2->data.location = VARYING_SLOT_VAR22;
      nir_store_deref(&mb, nir_build_deref_array(&mb, nir_build_deref_var(&mb, tail_v2), lane),
                      nir_vec2(&mb, nir_imm_int64(&mb, 1), nir_imm_int64(&mb, 2)), 0x3);

      nir_variable *tail_s1 = nir_variable_create(mesh, nir_var_shader_out,
                                                  glsl_array_type(glsl_uint64_t_type(), 252, 0), "tail_s1");
      tail_s1->data.location = VARYING_SLOT_VAR23;
      nir_store_deref(&mb, nir_build_deref_array(&mb, nir_build_deref_var(&mb, tail_s1), lane),
                      nir_imm_int64(&mb, 42), 0x1);

      nir_variable *tail_u16 = nir_variable_create(mesh, nir_var_shader_out,
                                                   glsl_array_type(glsl_uint16_t_type(), 252, 0), "tail_u16");
      tail_u16->data.location = VARYING_SLOT_VAR24;
      nir_store_deref(&mb, nir_build_deref_array(&mb, nir_build_deref_var(&mb, tail_u16), lane),
                      nir_imm_intN_t(&mb, 7, 16), 0x1);

      nir_variable *tail_p = nir_variable_create(mesh, nir_var_shader_out, glsl_array_type(u64vec2_t, 1, 0), "tail_p");
      tail_p->data.location = VARYING_SLOT_VAR25;
      tail_p->data.per_primitive = true;
      nir_store_deref(&mb, nir_build_deref_array_imm(&mb, nir_build_deref_var(&mb, tail_p), 0),
                      nir_vec2(&mb, nir_imm_int64(&mb, 3), nir_imm_int64(&mb, 4)), 0x3);

      nir_shader_gather_info(mesh, nir_shader_get_entrypoint(mesh));

      bool over_budget = false, dead_shared = false, compact_map = false, needs_vram = false;
      uint32_t index_staging[4] = {1, 2, 3, 4};
      uint32_t vram_bytes = 0;
      CHECK(radv_bc250_expand_primitive_attributes(mesh, fb.shader, false, true, RADV_BC250_DIRECT_READ_ALL,
                                                   &over_budget, &dead_shared, index_staging, &compact_map, true,
                                                   true, &needs_vram, &vram_bytes));
      CHECK(!over_budget);
      CHECK(vram_bytes == AC_MESH_SCRATCH_ENTRY_BYTES);
      CHECK(index_staging[0] == 0 && index_staging[1] == 0 && index_staging[2] == 0 && index_staging[3] == 0);
      nir_validate_shader(mesh, "bd504_vram_align_64bit_invariance");

      ralloc_free(mesh);
      ralloc_free(fb.shader);
   }

   /* (h) radv_bc250_fit_retry_next: unsplittable shaders (e.g. LINES/POINTS or storage-read)
    *     whose piece split stalls escalate to allow_scratch=true, reclaim=true, min_pieces=0
    *     instead of failing closed, and stop cleanly if a second stall occurs with allow_scratch. */
   {
      bool reclaim = false, allow_scratch = false;
      unsigned min_pieces = 0;

      /* Attempt 1: initial LDS refusal with nothing to reclaim -> tries 2 pieces first. */
      CHECK(radv_bc250_fit_retry_next(1, 0, false, true, false, 5, 1, &reclaim, &min_pieces, &allow_scratch));
      CHECK(reclaim && min_pieces == 2 && !allow_scratch);

      /* Attempt 2: split stalled (requested 2, shader produced 1) without allow_scratch -> escalates to scratch! */
      CHECK(radv_bc250_fit_retry_next(1, 2, false, true, false, 5, 2, &reclaim, &min_pieces, &allow_scratch));
      CHECK(reclaim && min_pieces == 0 && allow_scratch);

      /* Attempt 3: still refused with allow_scratch=true, min_pieces=0 -> tries min_pieces=2 with allow_scratch. */
      CHECK(radv_bc250_fit_retry_next(1, 0, true, true, false, 5, 3, &reclaim, &min_pieces, &allow_scratch));
      CHECK(reclaim && min_pieces == 2 && allow_scratch);

      /* Attempt 4: split stalled again while already allow_scratch=true -> stops cleanly (returns false). */
      CHECK(!radv_bc250_fit_retry_next(1, 2, true, true, false, 5, 4, &reclaim, &min_pieces, &allow_scratch));

      /* Fast-escalation when needs_scratch=true on attempt 1. */
      CHECK(radv_bc250_fit_retry_next(1, 0, false, false, true, 5, 1, &reclaim, &min_pieces, &allow_scratch));
      CHECK(reclaim && min_pieces == 0 && allow_scratch);

      /* Splittable shader hitting max_split_pieces escalates once to allow_scratch, then stops past max. */
      CHECK(radv_bc250_fit_retry_next(5, 5, false, true, false, 5, 5, &reclaim, &min_pieces, &allow_scratch));
      CHECK(reclaim && min_pieces == 0 && allow_scratch);
      CHECK(!radv_bc250_fit_retry_next(5, 5, true, true, false, 5, 10, &reclaim, &min_pieces, &allow_scratch));
   }
}

/* 7d856efa#8: a no-FS Mesh shader (depth-only or rasterizer-discard) with ViewInstancing
 * per-primitive BuiltInLayer / BuiltInViewportIndex requires expansion and must synthesize
 * bc250_empty_fs unconditionally (even when RADV_BC250_MESH_SPLIT_ANY is false). */
static void
test_no_fs_mesh_view_instancing_expansion(void)
{
   /* Decision helper truth table. */
   CHECK(!radv_bc250_mesh_needs_empty_fs(true, true, true, true, true));
   CHECK(!radv_bc250_mesh_needs_empty_fs(false, false, false, false, false));
   CHECK(radv_bc250_mesh_needs_empty_fs(false, true, false, false, false));
   CHECK(radv_bc250_mesh_needs_empty_fs(false, false, true, false, false));
   CHECK(radv_bc250_mesh_needs_empty_fs(false, false, false, true, false));
   CHECK(radv_bc250_mesh_needs_empty_fs(false, false, false, false, true));

   nir_builder mb = nir_builder_init_simple_shader(MESA_SHADER_MESH, &test_nir_options, "no_fs_vi_mesh");
   nir_shader *mesh = mb.shader;
   mesh->info.workgroup_size[0] = 32;
   mesh->info.workgroup_size[1] = 1;
   mesh->info.workgroup_size[2] = 1;
   mesh->info.mesh.max_vertices_out = 12;
   mesh->info.mesh.max_primitives_out = 4;
   mesh->info.mesh.primitive_type = MESA_PRIM_TRIANGLES;

   nir_def *lane = nir_load_local_invocation_index(&mb);
   nir_set_vertex_and_primitive_count(&mb, nir_imm_int(&mb, 12), nir_imm_int(&mb, 4), nir_undef(&mb, 1, 32));

   nir_variable *pos = nir_variable_create(mesh, nir_var_shader_out, glsl_array_type(glsl_vec4_type(), 12, 0), "pos");
   pos->data.location = VARYING_SLOT_POS;
   nir_store_deref(&mb, nir_build_deref_array(&mb, nir_build_deref_var(&mb, pos), lane),
                   nir_imm_vec4(&mb, 0.0f, 0.0f, 0.5f, 1.0f), 0xf);

   nir_variable *idx =
      nir_variable_create(mesh, nir_var_shader_out, glsl_array_type(glsl_vector_type(GLSL_TYPE_UINT, 3), 4, 0), "idx");
   idx->data.location = VARYING_SLOT_PRIMITIVE_INDICES;
   idx->data.per_primitive = true;
   nir_def *base = nir_imul_imm(&mb, lane, 3);
   nir_store_deref(&mb, nir_build_deref_array(&mb, nir_build_deref_var(&mb, idx), lane),
                   nir_vec3(&mb, base, nir_iadd_imm(&mb, base, 1), nir_iadd_imm(&mb, base, 2)), 0x7);

   /* Per-primitive BuiltInLayer + BuiltInViewportIndex as emitted by ViewInstancing draw_loop. */
   nir_variable *layer =
      nir_variable_create(mesh, nir_var_shader_out, glsl_array_type(glsl_int_type(), 4, 0), "layer");
   layer->data.location = VARYING_SLOT_LAYER;
   layer->data.per_primitive = true;
   nir_store_deref(&mb, nir_build_deref_array(&mb, nir_build_deref_var(&mb, layer), lane),
                   nir_iand_imm(&mb, lane, 1), 0x1);

   nir_variable *vp =
      nir_variable_create(mesh, nir_var_shader_out, glsl_array_type(glsl_int_type(), 4, 0), "viewport");
   vp->data.location = VARYING_SLOT_VIEWPORT;
   vp->data.per_primitive = true;
   nir_store_deref(&mb, nir_build_deref_array(&mb, nir_build_deref_var(&mb, vp), lane),
                   nir_iand_imm(&mb, lane, 3), 0x1);

   nir_shader_gather_info(mesh, nir_shader_get_entrypoint(mesh));
   CHECK(radv_bc250_mesh_needs_expansion(mesh));
   CHECK(radv_bc250_mesh_needs_empty_fs(false, false, radv_bc250_mesh_needs_expansion(mesh), false, false));

   /* Without bc250_empty_fs (NULL fs), expansion refuses (the old bug). */
   bool over_budget = false, dead_shared = false, compact_map = false;
   uint32_t index_staging[4] = {0};
   CHECK(!radv_bc250_expand_primitive_attributes(mesh, NULL, false, false, 0, &over_budget, &dead_shared,
                                                 index_staging, &compact_map, true, false, NULL, NULL));

   /* With synthetic bc250_empty_fs, expansion succeeds and lowers cleanly to NGG mesh. */
   nir_shader *empty_fs =
      nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, mesh->options, "bc250_empty_fs").shader;
   CHECK(radv_bc250_expand_primitive_attributes(mesh, empty_fs, false, false, 0, &over_budget, &dead_shared,
                                                index_staging, &compact_map, true, false, NULL, NULL));
   CHECK(!over_budget);
   nir_validate_shader(mesh, "no_fs_vi_mesh_expanded");

   /* Expanded layer & viewport must now be flat per-vertex outputs (no remaining per-primitive layer/vp). */
   CHECK(!(mesh->info.per_primitive_outputs & (VARYING_BIT_LAYER | VARYING_BIT_VIEWPORT)));
   CHECK((mesh->info.outputs_written & (VARYING_BIT_LAYER | VARYING_BIT_VIEWPORT)) ==
         (VARYING_BIT_LAYER | VARYING_BIT_VIEWPORT));

   radv_nir_lower_io(mesh);
   nir_shader_gather_info(mesh, nir_shader_get_entrypoint(mesh));
   struct ac_compiler_info ac = {.gfx_level = GFX10, .lds_size_per_workgroup = 65536};
   ac_nir_lower_ngg_options opts = {
      .compiler_info = &ac,
      .max_workgroup_size = 32,
      .wave_size = 32,
   };
   bool scratch_ring = false;
   CHECK(ac_nir_lower_ngg_mesh(mesh, &opts, &scratch_ring));
   CHECK(!scratch_ring);
   nir_validate_shader(mesh, "no_fs_vi_mesh_ngg");

   ralloc_free(empty_fs);
   ralloc_free(mesh);

   /* 7d856efa#8: fragment-less Mesh shader with NO per-primitive outputs (so
    * needs_expansion == false) under bc250_mesh_fail_closed == true must still
    * synthesize bc250_empty_fs and expand, and radv_bc250_split_mesh() must accept
    * fs == NULL without RADV_BC250_MESH_SPLIT_ANY. */
   {
      nir_builder pb = nir_builder_init_simple_shader(MESA_SHADER_MESH, &test_nir_options, "no_fs_plain_mesh");
      nir_shader *pmesh = pb.shader;
      pmesh->info.workgroup_size[0] = 32;
      pmesh->info.workgroup_size[1] = 1;
      pmesh->info.workgroup_size[2] = 1;
      pmesh->info.mesh.max_vertices_out = 12;
      pmesh->info.mesh.max_primitives_out = 4;
      pmesh->info.mesh.primitive_type = MESA_PRIM_TRIANGLES;

      nir_def *plane = nir_load_local_invocation_index(&pb);
      nir_set_vertex_and_primitive_count(&pb, nir_imm_int(&pb, 12), nir_imm_int(&pb, 4), nir_undef(&pb, 1, 32));

      nir_variable *ppos =
         nir_variable_create(pmesh, nir_var_shader_out, glsl_array_type(glsl_vec4_type(), 12, 0), "pos");
      ppos->data.location = VARYING_SLOT_POS;
      nir_store_deref(&pb, nir_build_deref_array(&pb, nir_build_deref_var(&pb, ppos), plane),
                      nir_imm_vec4(&pb, 0.0f, 0.0f, 0.5f, 1.0f), 0xf);

      nir_variable *pidx = nir_variable_create(
         pmesh, nir_var_shader_out, glsl_array_type(glsl_vector_type(GLSL_TYPE_UINT, 3), 4, 0), "idx");
      pidx->data.location = VARYING_SLOT_PRIMITIVE_INDICES;
      pidx->data.per_primitive = true;
      nir_def *pbase = nir_imul_imm(&pb, plane, 3);
      nir_store_deref(&pb, nir_build_deref_array(&pb, nir_build_deref_var(&pb, pidx), plane),
                      nir_vec3(&pb, pbase, nir_iadd_imm(&pb, pbase, 1), nir_iadd_imm(&pb, pbase, 2)), 0x7);

      nir_shader_gather_info(pmesh, nir_shader_get_entrypoint(pmesh));
      CHECK(!radv_bc250_mesh_needs_expansion(pmesh));
      CHECK(radv_bc250_mesh_needs_empty_fs(false, false, false, false, true));

      nir_shader *pempty_fs =
         nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, pmesh->options, "bc250_empty_fs").shader;
      bool pob = false, pds = false, pcm = false;
      uint32_t pis[4] = {0};
      CHECK(radv_bc250_expand_primitive_attributes(pmesh, pempty_fs, false, false, 0, &pob, &pds, pis, &pcm, true,
                                                   false, NULL, NULL));
      CHECK(!pob);
      nir_validate_shader(pmesh, "no_fs_plain_mesh_expanded");
      ralloc_free(pempty_fs);
      ralloc_free(pmesh);

      /* Fragment-less radv_bc250_split_mesh(mesh, NULL, NULL, ...) succeeds without SPLIT_ANY. */
      nir_builder sb = nir_builder_init_simple_shader(MESA_SHADER_MESH, &test_nir_options, "no_fs_split_mesh");
      nir_shader *smesh = sb.shader;
      smesh->info.workgroup_size[0] = 64;
      smesh->info.workgroup_size[1] = 1;
      smesh->info.workgroup_size[2] = 1;
      smesh->info.mesh.max_vertices_out = 192;
      smesh->info.mesh.max_primitives_out = 126;
      smesh->info.mesh.primitive_type = MESA_PRIM_TRIANGLES;

      nir_def *slane = nir_load_local_invocation_index(&sb);
      nir_set_vertex_and_primitive_count(&sb, nir_imm_int(&sb, 192), nir_imm_int(&sb, 126), nir_undef(&sb, 1, 32));

      nir_variable *spos =
         nir_variable_create(smesh, nir_var_shader_out, glsl_array_type(glsl_vec4_type(), 192, 0), "pos");
      spos->data.location = VARYING_SLOT_POS;
      nir_store_deref(&sb, nir_build_deref_array(&sb, nir_build_deref_var(&sb, spos), slane),
                      nir_imm_vec4(&sb, 0.0f, 0.0f, 0.5f, 1.0f), 0xf);

      nir_variable *sidx = nir_variable_create(
         smesh, nir_var_shader_out, glsl_array_type(glsl_vector_type(GLSL_TYPE_UINT, 3), 126, 0), "idx");
      sidx->data.location = VARYING_SLOT_PRIMITIVE_INDICES;
      sidx->data.per_primitive = true;
      nir_def *sbase = nir_imul_imm(&sb, slane, 3);
      nir_store_deref(&sb, nir_build_deref_array(&sb, nir_build_deref_var(&sb, sidx), slane),
                      nir_vec3(&sb, sbase, nir_iadd_imm(&sb, sbase, 1), nir_iadd_imm(&sb, sbase, 2)), 0x7);

      nir_shader_gather_info(smesh, nir_shader_get_entrypoint(smesh));
      unsigned pieces = 0;
      CHECK(radv_bc250_split_mesh(smesh, NULL, NULL, true, false, true, false, true, true, 63, 0, &pieces));
      CHECK(pieces == 2);
      nir_validate_shader(smesh, "no_fs_split_mesh_after");
      ralloc_free(smesh);
   }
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
   test_pipeline_query_suspend_abi();
   test_split_mesh_external_atomic_and_readonly_vs_storage_reads();
   test_split_mesh_cull_slice_staging_and_expansion();
   test_bc250_hw_wg_counter_and_abi();
   test_query_pool_flags_stride_and_offsets();
   test_ms_prim_gen_query_discard_autocull_and_split();
   test_bc250_largemesh_vram_staging();
   test_no_fs_mesh_view_instancing_expansion();
   glsl_type_singleton_decref();

   printf("radv_mesh_query_and_split_test: %u checks, %u failures\n", checks, failures);
   return failures ? 1 : 0;
}
