/*
 * BC250 DGC records ordinary indirect Mesh/Task PM4 with final preprocess
 * addresses. The prepare shader copies that immutable program and its initial
 * data into the caller's preprocess allocation and resolves DRAW_MESH tokens.
 * No private executable, grid encoding or barrier is synthesized a second time.
 */
/* Copyright (c) 2026 D-Ogi */
/* Parts of this file come from lonewolf0622/bc250meshtaskwork, MIT, which commit 5e247e4c165d of this fork brought in. */
/* SPDX-License-Identifier: MIT AND PolyForm-Noncommercial-1.0.0 */

#include "radv_bc250_dgc.h"
#include "radv_bc250_dgc_query.h"
#include "radv_bc250_dgc_table.h"
#include "radv_bc250.h"
#include "radv_cmd_buffer.h"
#include "radv_cs.h"
#include "radv_entrypoints.h"
#include "radv_pipeline_graphics.h"
#include "meta/radv_meta.h"
#include "nir_builder.h"
#include "nir_serialize.h"
#include "util/blob.h"
#include "util/u_debug.h"
#include "vk_command_pool.h"

/* Bounded experimental capture. Exceeding any bound rejects recording rather
 * than truncating a program, wrapping an offset, or emitting a raw exporter. */
#define BC250_DGC_MAX_BYTES (1u << 30)
#define BC250_DGC_CODE_MESH 65536u
#define BC250_DGC_CODE_TASK 1048576u
#define BC250_DGC_CODE_PATCH 131072u

struct bc250_dgc_shape {
   uint32_t records, code, data, stride, segments, segment_code, template_offset;
   uint64_t size;
   bool task;
};
struct bc250_dgc_params {
   uint64_t source, output, stream, count;
   uint32_t sequences, stride, code, records;
};

bool
radv_bc250_dgc_layout(const struct radv_device *device, const struct radv_indirect_command_layout *layout)
{
   const struct radv_physical_device *pdev = radv_device_physical(device);
   /* bc250_expose_dgc must be tested here as well as in bc250_dgc_state_valid(): with
    * RADV_BC250_EXPOSE_DGC=0 the route is off, so it must not claim the layout and then refuse every
    * command buffer that uses it. The mesh and task stages are removed from
    * supportedIndirectCommandsShaderStages in that case (radv_physical_device.c), so a mesh DGC
    * layout is refused at the capability level instead. */
   return pdev->bc250_native_mesh && !pdev->bc250_native_task && pdev->bc250_expose_dgc &&
          (layout->vk.dgc_info & BITFIELD_BIT(MESA_VK_DGC_DRAW_MESH));
}

static bool
bc250_dgc_shape(const struct radv_indirect_command_layout *layout, const void *next,
                uint32_t sequences, uint32_t max_draws, struct bc250_dgc_shape *s)
{
   const VkGeneratedCommandsPipelineInfoEXT *pi = vk_find_struct_const(next, GENERATED_COMMANDS_PIPELINE_INFO_EXT);
   const VkGeneratedCommandsShaderInfoEXT *si = vk_find_struct_const(next, GENERATED_COMMANDS_SHADER_INFO_EXT);
   if (!pi || si || !pi->pipeline || !layout->bc250_pc_stages_valid || sequences > 1048576 ||
       (layout->vk.dgc_info & ~RADV_BC250_DGC_LAYOUT_INFO))
      return false;
   VK_FROM_HANDLE(radv_pipeline, base, pi->pipeline);
   if (base->type != RADV_PIPELINE_GRAPHICS)
      return false;
   struct radv_graphics_pipeline *p = radv_pipeline_to_graphics(base);
   const struct radv_shader *ms = base->shaders[MESA_SHADER_MESH];
   /* The pipeline's direct/merge/split admission used the logical Mesh
    * contract before rewriting NIR. DGC consumes that compiled decision,
    * including cached plans; it must not infer eligibility from transformed
    * shader outputs or reanalyze a different logical program at execution.
    */
   if (!ms || ms->info.ms.has_task ||
       !radv_bc250_mesh_protected_route(ms->info.ms.bc250_safe_direct, p->bc250_ordered,
          p->bc250_direct_split_pieces || (p->bc250_plan.flags & RADV_BC250_PLAN_SPLIT),
          ms->info.ms.bc250_expanded, ms->info.ms.bc250_merge_k,
          p->bc250_plan.flags & RADV_BC250_PLAN_EMPTY))
      return false;
   /* Hybrid Task requires its private producer/consumer constants. A merged
    * Mesh-only helper instead retains the application's ordinary ABI. */
   if (p->bc250_task_pipeline && ms->info.ms.bc250_merge_k > 1)
      return false;
   memset(s, 0, sizeof(*s));
   s->task = !!p->bc250_task_pipeline;
   s->records = layout->vk.draw_count ? max_draws : MAX2(sequences, 1);
   if (!s->records || (layout->vk.draw_count && s->records > 4096))
      return false;
   uint64_t draws = layout->vk.draw_count ? s->records : 1;
   bool reuse = s->task && layout->vk.draw_count;
   uint64_t code = s->task ? BC250_DGC_CODE_TASK + (reuse ? draws * BC250_DGC_CODE_PATCH : 0) : BC250_DGC_CODE_MESH;
   /* Every capture upload, record table and payload is preprocess-owned.
    * The upload margin covers all 1024 chunk constants and descriptor tables.
    * Task count draws reuse the ordinary shared scratch allocation. */
   uint64_t data = 65536u + (uint64_t)s->records * 32;
   if (s->task)
      data += 1048576u + 4096ull * p->bc250_payload_stride;
   uint64_t stride = align64(code + data, 256);
   if (stride > BC250_DGC_MAX_BYTES ||
       stride * sequences > BC250_DGC_MAX_BYTES)
      return false;
   s->code = code;
   s->data = stride - code;
   s->stride = stride;
   s->size = stride * sequences;
   s->segments = s->task ? draws : 1;
   s->segment_code = reuse ? BC250_DGC_CODE_PATCH : s->code;
   s->template_offset = reuse ? draws * BC250_DGC_CODE_PATCH : 0;
   return true;
}

void
radv_bc250_dgc_requirements(struct radv_device *device,
                            const VkGeneratedCommandsMemoryRequirementsInfoEXT *info,
                            VkMemoryRequirements2 *requirements)
{
   VK_FROM_HANDLE(radv_indirect_command_layout, layout, info->indirectCommandsLayout);
   const struct radv_physical_device *pdev = radv_device_physical(device);
   struct bc250_dgc_shape s;
   requirements->memoryRequirements = (VkMemoryRequirements){
      .alignment = MAX2(256, radv_dgc_get_buffer_alignment(device)),
      .memoryTypeBits = pdev->memory_types_32bit,
      .size = bc250_dgc_shape(layout, info->pNext, info->maxSequenceCount, info->maxDrawCount, &s)
                 ? MAX2(s.size, 256) : 0,
   };
}

#define PC(field) nir_load_push_constant(&b, 1, sizeof(((struct bc250_dgc_params *)0)->field) * 8, \
   nir_imm_int(&b, offsetof(struct bc250_dgc_params, field)), .range = sizeof(struct bc250_dgc_params))

nir_shader *
radv_bc250_dgc_shader(struct radv_device *device, const struct radv_indirect_command_layout *layout)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
      &device->compiler_info.nir_options[MESA_SHADER_COMPUTE], "bc250_dgc_prepare");
   b.shader->info.workgroup_size[0] = 64;
   nir_def *seq = nir_channel(&b, nir_load_workgroup_id(&b), 0);
   nir_def *lane = nir_load_local_invocation_index(&b);
   nir_def *stride = PC(stride), *code = PC(code), *records = PC(records);
   nir_def *offset = nir_u2u64(&b, nir_imul(&b, seq, stride));
   nir_def *src = nir_iadd(&b, PC(source), offset);
   nir_def *dst = nir_iadd(&b, PC(output), offset);
   nir_def *stream = nir_iadd(&b, PC(stream), nir_u2u64(&b, nir_imul_imm(&b, seq, layout->vk.stride)));
   nir_def *count = PC(sequences);
   nir_def *limit = count;
   nir_push_if(&b, nir_ine_imm(&b, PC(count), 0));
   count = nir_umin(&b, count, nir_load_global(&b, 1, 32, PC(count), .align_mul = 4));
   nir_pop_if(&b, NULL);
   /* count must be SSA across the optional load. */
   count = nir_if_phi(&b, count, limit);
   nir_def *active = nir_ult(&b, seq, count);
   nir_def *input_bytes = nir_iadd_imm(&b, nir_imul_imm(&b, records, 12), 4);
   nir_def *app_offset = nir_iand_imm(&b, nir_iadd_imm(&b, input_bytes, 15), ~15u);
   const bool push_tokens = !BITSET_IS_EMPTY(layout->push_constant_mask);
   nir_def *reserved = push_tokens ? nir_iadd_imm(&b, app_offset, BC250_APPLICATION_CONSTANT_BYTES) : input_bytes;
   /* Copy programs and initial uploads. Reserved token records are written
    * separately, so no workgroup lane can race a copy with a token write. */
   nir_variable *i = nir_local_variable_create(b.impl, glsl_uint_type(), "word");
   nir_store_var(&b, i, lane, 1);
   nir_push_loop(&b);
   nir_def *word = nir_load_var(&b, i);
   nir_def *byte = nir_imul_imm(&b, word, 4);
   nir_push_if(&b, nir_uge(&b, byte, stride));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);
   nir_push_if(&b, nir_ior(&b, nir_ult(&b, byte, code), nir_uge(&b, byte, nir_iadd(&b, code, reserved))));
   nir_def *v = nir_load_global(&b, 1, 32, nir_iadd(&b, src, nir_u2u64(&b, byte)), .align_mul = 4);
   v = nir_bcsel(&b, nir_iand(&b, nir_inot(&b, active), nir_ult(&b, byte, code)),
                   nir_imm_int(&b, PKT3_NOP_PAD), v);
   nir_store_global(&b, v, nir_iadd(&b, dst, nir_u2u64(&b, byte)), .align_mul = 4);
   nir_pop_if(&b, NULL);
   nir_store_var(&b, i, nir_iadd_imm(&b, word, 64), 1);
   nir_pop_loop(&b, NULL);
   nir_def *input = nir_iadd(&b, dst, nir_u2u64(&b, code));
   if (push_tokens) {
      const struct radv_bc250_dgc_push_tokens tokens = {
         .written = layout->push_constant_mask,
         .sequence_index = layout->sequence_index_mask,
         .offsets = layout->push_constant_offsets,
      };
      nir_def *table_offset = nir_u2u64(&b, app_offset);
      nir_def *initial = nir_iadd(&b, nir_iadd(&b, src, nir_u2u64(&b, code)), table_offset);
      radv_bc250_dgc_build_push_table(&b, lane, b.shader->info.workgroup_size[0],
                                      BC250_APPLICATION_CONSTANT_BYTES / 4, seq, stream, initial,
                                      nir_iadd(&b, input, table_offset), &tokens);
   }
   nir_def *token = nir_iadd_imm(&b, stream, layout->vk.draw_src_offset_B);
   nir_def *draws = nir_imm_int(&b, 1), *address = token, *step = nir_imm_int(&b, 12);
   if (layout->vk.draw_count) {
      nir_def *data = nir_load_global(&b, 4, 32, token, .align_mul = 4);
      address = nir_pack_64_2x32(&b, nir_channels(&b, data, 3));
      step = nir_channel(&b, data, 2);
      draws = nir_umin(&b, records, nir_channel(&b, data, 3));
   }
   draws = nir_bcsel(&b, active, draws, nir_imm_int(&b, 0));
   nir_push_if(&b, nir_ieq_imm(&b, lane, 0));
   nir_store_global(&b, layout->vk.draw_count ? draws : nir_bcsel(&b, active, nir_iadd_imm(&b, seq, 1), nir_imm_int(&b, 0)),
      input, .align_mul = 4);
   nir_pop_if(&b, NULL);
   nir_store_var(&b, i, lane, 1);
   nir_push_loop(&b);
   word = nir_load_var(&b, i);
   nir_push_if(&b, nir_uge(&b, word, records));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);
   nir_def *valid = layout->vk.draw_count ? nir_ult(&b, word, draws) : nir_iand(&b, active, nir_ieq(&b, word, seq));
   nir_def *xyz = nir_imm_ivec3(&b, 0, 0, 0);
   nir_def *zero_xyz = xyz;
   nir_push_if(&b, valid);
   xyz = nir_load_global(&b, 3, 32, nir_iadd(&b, address,
      layout->vk.draw_count ? nir_imul(&b, nir_u2u64(&b, word), nir_u2u64(&b, step)) : nir_imm_int64(&b, 0)), .align_mul = 4);
   nir_pop_if(&b, NULL);
   xyz = nir_if_phi(&b, xyz, zero_xyz);
   nir_store_global(&b, xyz, nir_iadd(&b, input, nir_u2u64(&b, nir_iadd_imm(&b, nir_imul_imm(&b, word, 12), 4))),
      .align_mul = 4);
   nir_store_var(&b, i, nir_iadd_imm(&b, word, 64), 1);
   nir_pop_loop(&b, NULL);
   nir_validate_shader(b.shader, "BC250 DGC token resolution");
   const char *dump = BC250_ENV_STR(BC250_DGC_DUMP, NULL);
   if (dump) {
      char path[4096];
      snprintf(path, sizeof(path), "%s/prepare-%u.nir", dump, layout->vk.draw_count);
      struct blob blob;
      blob_init(&blob);
      nir_serialize(&blob, b.shader, false);
      FILE *f = fopen(path, "wb");
      if (f) { fwrite(blob.data, 1, blob.size, f); fclose(f); }
      blob_finish(&blob);
   }
   return b.shader;
}

/* BD-121, the device-creation self-check.
 *
 * The lab round that found BD-121 could only see the consequence (a command signature refused at
 * d3d12_pso.c:4238) and had to read the consumer's own INFO line to learn the cause. This states the
 * cause up front, once per device, on any BC-250 with the native mesh route: the stage mask as it is
 * REPORTED (read back out of pdev->vk.properties, not recomputed, so the line cannot name a mask the
 * driver does not hand out), the dgc_info token kinds the mesh route accepts (the same
 * RADV_BC250_DGC_LAYOUT_INFO the layout refusal uses), and the verdict a D3D12 runtime reaches on that
 * mask, computed with the consumer's own rule from radv_bc250_dgc_stages.h, which also spells the mask
 * out in names. A line that says "d3d12=ExecuteIndirect-unavailable-for-every-signature" is the whole
 * of BD-121, visible before a test runs. */
void
radv_bc250_dgc_report(const struct radv_device *device)
{
   const struct radv_physical_device *pdev = radv_device_physical(device);

   if (!pdev->bc250_native_mesh)
      return;

   const VkShaderStageFlags stages = pdev->vk.properties.supportedIndirectCommandsShaderStages;
   const bool mesh_feature = pdev->vk.supported_features.meshShader;
   const bool task_feature = pdev->vk.supported_features.taskShader;
   /* The verdict needs the extension itself, not only the mask: RADV_BC250_TASK_STRICT_EXT hides
    * VK_EXT_device_generated_commands (radv_physical_device.c, .EXT_device_generated_commands), and a
    * line that said "available" there would send an operator after the engine instead of the switch. */
   const bool ext_dgc = pdev->vk.supported_extensions.EXT_device_generated_commands;
   const bool mesh_stages = (stages & RADV_BC250_DGC_MESH_STAGES) == RADV_BC250_DGC_MESH_STAGES;
   const bool keeps = ext_dgc && radv_bc250_dgc_consumer_keeps_dgc(stages, mesh_feature);
   char names[320];

   radv_bc250_dgc_stage_names(stages, names, sizeof(names));

   const char *verdict;
   if (!ext_dgc)
      verdict = "ExecuteIndirect-unavailable-extension-not-exposed (VK_EXT_device_generated_commands is "
                "hidden on this device, so the mask is moot)";
   else if (!keeps)
      verdict = "ExecuteIndirect-unavailable-for-every-signature (the runtime needs MESH and TASK once "
                "meshShader is exposed)";
   else
      verdict = "ExecuteIndirect-available";

   /* task_latched is the live state of the process-global hybrid-task latch (radv_bc250.c), which
    * taskShader above cannot follow: that feature was decided once, at physical-device creation. The
    * mask is deliberately independent of both, so the two are printed rather than folded in. */
   fprintf(stderr,
           "BC250 DGC: stages=0x%08x(%s) tokens=%s route=%s meshShader=%d taskShader=%d ext_dgc=%d "
           "expose_dgc=%d native_task=%d hybrid_task=%d task_latched=%d why=\"%s\" d3d12=%s\n",
           stages, names,
           mesh_stages ? "DRAW_MESH_TASKS(+COUNT,+NV)|PUSH_CONSTANT|SEQUENCE_INDEX|PUSH_DATA(+SEQUENCE_INDEX)"
                       : "no-mesh-token",
           pdev->bc250_expose_dgc ? "radv_bc250_dgc" : "none", mesh_feature, task_feature, ext_dgc,
           pdev->bc250_expose_dgc, pdev->bc250_native_task, pdev->bc250_hybrid_task,
           radv_bc250_task_latched_off(),
           mesh_stages ? "a mesh draw token executes through radv_bc250_dgc, so MESH is reported; TASK is "
                         "reported with it because a D3D12 runtime names MESH|TASK|FRAGMENT in every "
                         "DISPATCH_MESH command signature and drops the extension for the whole device "
                         "without both bits, and no task stage can be bound while taskShader is false. The "
                         "route's accepted state is narrower than the direct DispatchMesh path's (BD-119, "
                         "bc250_dgc_state_valid): multiview, streamout, VRS, an active query and a few more "
                         "refuse the execute"
                       : "the mesh DGC route is off ("
#ifdef AMDGPU_WDDM_LAB_FLAVOUR
                         "RADV_BC250_EXPOSE_DGC=0 or "
#endif
                         "the native-task compile), so no "
                         "mesh draw token can execute and no mesh stage is reported",
           verdict);
}

/* False when the route cannot record the execute in this state; *why then names the check, for the refusal line
 * (radv_bc250.h, radv_bc250_cmd_refuse). The checks are pure reads, so their grouping does not change the answer. */
static bool
bc250_dgc_state_valid(const struct radv_cmd_buffer *state, const VkGeneratedCommandsInfoEXT *info, const char **why)
{
   const struct radv_device *device = radv_cmd_buffer_device(state);
   if (!radv_device_physical(device)->bc250_expose_dgc) {
      *why = "the mesh DGC route is off";
      return false;
   }
   const VkGeneratedCommandsPipelineInfoEXT *pi = vk_find_struct_const(info->pNext, GENERATED_COMMANDS_PIPELINE_INFO_EXT);
   VK_FROM_HANDLE(radv_pipeline, p, pi ? pi->pipeline : VK_NULL_HANDLE);
   const struct radv_cmd_state *s = &state->state;
   VK_FROM_HANDLE(radv_indirect_command_layout, layout, info->indirectCommandsLayout);
   /* Push constants are the first dwords of the push space. */
   if (state->bc250_dgc_nonuniform_pc & ~radv_dgc_push_map_inline(layout->push_constant_mask)) {
      *why = "push constants that change between sequences outside the inline push map";
      return false;
   }
   if (!p || s->graphics_pipeline != radv_pipeline_to_graphics(p)) {
      *why = "the generated commands pipeline is not the bound graphics pipeline";
      return false;
   }
   if (state->qf != RADV_QUEUE_GENERAL || state->vk.level != VK_COMMAND_BUFFER_LEVEL_PRIMARY ||
       (state->vk.pool->flags & VK_COMMAND_POOL_CREATE_PROTECTED_BIT) ||
       (state->usage_flags & VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT)) {
      *why = "not a primary, unprotected, single-use-at-a-time command buffer of the general queue";
      return false;
   }
   if (s->render.view_mask) {
      *why = "multiview";
      return false;
   }
   if (state->gang.cs) {
      *why = "the command buffer has a gang command stream";
      return false;
   }
   if (s->render.vrs_att.iview || s->uses_vrs_attachment || s->force_vrs_per_vertex ||
       device->force_vrs_enabled || s->dynamic.vk.fsr.fragment_size.width != 1 ||
       s->dynamic.vk.fsr.fragment_size.height != 1 ||
       s->dynamic.vk.fsr.combiner_ops[0] != VK_FRAGMENT_SHADING_RATE_COMBINER_OP_KEEP_KHR ||
       s->dynamic.vk.fsr.combiner_ops[1] != VK_FRAGMENT_SHADING_RATE_COMBINER_OP_KEEP_KHR) {
      *why = "variable rate shading";
      return false;
   }
   if (s->active_pipeline_ace_queries || s->active_prims_xfb_queries || s->active_emulated_prims_xfb_queries ||
       s->streamout.enabled_mask) {
      *why = "an active ACE pipeline query, primitives query or transform feedback";
      return false;
   }
   if (device->sqtt.bo || device->utrace.context || device->bc250_timer.enabled ||
       radv_bc250_chain_enabled(device) || device->bc250_split_batch_prep) {
      *why = "a trace, the mesh timer, the chain diagnostic or the split batch prepare is on";
      return false;
   }
   /* BD-288: a bound descriptor heap is accepted. Its address is application-owned, like a descriptor
    * buffer's, and bc250_dgc_capture() emits it into each captured draw (dirty_heaps below), as the
    * direct mesh route does for its compute producer (radv_bc250.c). */
   for (unsigned i = 0; i < MAX_BIND_POINTS; i++) {
      if (state->descriptors[i].dynamic_offset_count) {
         *why = "dynamic descriptor offsets";
         return false;
      }
   }
   return true;
}

/* radv_bc250_dgc_query.h keeps its own copy of the packet constants, so that a host test can run it. */
static_assert(RADV_BC250_DGC_Q_PKT3(RADV_BC250_DGC_Q_OP_NOP, 0) == PKT3(PKT3_NOP, 0, false), "NOP header");
static_assert(RADV_BC250_DGC_Q_PKT3(RADV_BC250_DGC_Q_OP_WRITE_DATA, 4) == PKT3(PKT3_WRITE_DATA, 4, false), "WRITE_DATA header");
static_assert(RADV_BC250_DGC_Q_OP_EVENT_WRITE == PKT3_EVENT_WRITE, "EVENT_WRITE opcode");
static_assert(RADV_BC250_DGC_Q_NOP_PAD == PKT3_NOP_PAD, "single-dword NOP");
static_assert(RADV_BC250_DGC_Q_PIPELINESTAT_START == V_028A90_PIPELINESTAT_START, "PIPELINESTAT_START");
static_assert(RADV_BC250_DGC_Q_PIPELINESTAT_STOP == V_028A90_PIPELINESTAT_STOP, "PIPELINESTAT_STOP");
static_assert(RADV_BC250_DGC_Q_WRITE_CONTROL ==
              (S_371_DST_SEL(V_371_MEMORY) | S_371_WR_CONFIRM(1) | S_371_ENGINE_SEL(V_371_MICRO_ENGINE)), "WRITE_DATA control");
static_assert(RADV_BC250_DGC_Q_IB_SIZE_MAX == ~C_3F3_IB_SIZE, "IB_SIZE field");

struct bc250_dgc_program {
   VkIndirectCommandsLayoutEXT layout;
   VkPipeline pipeline;
   uint64_t size;
   uint32_t sequences, draws, count;
   struct radv_bc250_dgc_query_site patches[];
};

/* The query-event offsets of one captured program. It is never looked up by preprocess address
 * (two preprocesses into one buffer would otherwise exchange offsets): an inline preprocess hands
 * it to its execute, and an execute of an explicit preprocess rebuilds it from its own state, which
 * the API requires to match the preprocessing state. */
static struct bc250_dgc_program *
bc250_dgc_build_program(const VkGeneratedCommandsInfoEXT *info, const struct bc250_dgc_shape *shape,
                        const uint8_t *snapshot)
{
   uint64_t count = 0;
   for (uint32_t seq = 0; seq < info->maxSequenceCount; seq++) {
      const int64_t n = radv_bc250_dgc_query_scan((const uint32_t *)(snapshot + (uint64_t)seq * shape->stride),
                                                  shape->code / 4, (uint64_t)seq * shape->stride, NULL, 0);
      if (n < 0)
         return NULL;
      count += n;
   }
   if (count > UINT32_MAX)
      return NULL;
   struct bc250_dgc_program *program = malloc(sizeof(*program) + (size_t)count * sizeof(program->patches[0]));
   if (!program)
      return NULL;
   uint64_t index = 0;
   for (uint32_t seq = 0; seq < info->maxSequenceCount; seq++)
      index += radv_bc250_dgc_query_scan((const uint32_t *)(snapshot + (uint64_t)seq * shape->stride),
                                         shape->code / 4, (uint64_t)seq * shape->stride,
                                         program->patches + index, count - index);
   const VkGeneratedCommandsPipelineInfoEXT *pi = vk_find_struct_const(info->pNext, GENERATED_COMMANDS_PIPELINE_INFO_EXT);
   *program = (struct bc250_dgc_program){.layout = info->indirectCommandsLayout, .pipeline = pi->pipeline,
      .size = shape->size, .sequences = info->maxSequenceCount, .draws = info->maxDrawCount, .count = (uint32_t)count};
   return program;
}

/* BD-288: the sites of the uploaded program are two-dword NOPs; an execute inside a native
 * pipeline-statistics scope switches them with uploaded IB2 bodies (radv_bc250_dgc_query.h). */
static bool
bc250_dgc_write_query_sites(struct radv_cmd_buffer *cmd, const VkGeneratedCommandsInfoEXT *info,
                            const struct bc250_dgc_program *program, bool enable, FILE *packets)
{
   struct radv_device *device = radv_cmd_buffer_device(cmd);
   const struct radv_physical_device *pdev = radv_device_physical(device);
   const unsigned pad = pdev->info.ip[AMD_IP_GFX].ib_pad_dw_mask + 1;
   const unsigned alignment = MAX2(256u, pdev->info.ip[AMD_IP_GFX].ib_alignment);
   const uint64_t per_body = radv_bc250_dgc_query_sites_per_body(pad);
   for (uint64_t first = 0; first < program->count;) {
      const uint64_t n = MIN2(program->count - first, per_body);
      const uint64_t dw = radv_bc250_dgc_query_body_dw(n, pad);
      uint64_t va;
      void *map;
      if (!radv_cmd_buffer_upload_alloc(cmd, (unsigned)(dw * 4), alignment, &va, &map))
         return false;
      radv_bc250_dgc_query_body(map, program->patches + first, n, info->preprocessAddress, enable, pad);
      if (packets)
         fwrite(map, 4, dw, packets);
      radeon_check_space(device->ws, cmd->cs->b, 4);
      device->ws->cs_execute_ib(cmd->cs->b, NULL, va, (uint32_t)dw, false);
      first += n;
   }
   return true;
}

static bool
bc250_dgc_program_matches(const VkGeneratedCommandsInfoEXT *info, const struct bc250_dgc_shape *shape,
                          const struct bc250_dgc_program *program)
{
   const VkGeneratedCommandsPipelineInfoEXT *pi = vk_find_struct_const(info->pNext, GENERATED_COMMANDS_PIPELINE_INFO_EXT);
   return program && program->pipeline == pi->pipeline && program->layout == info->indirectCommandsLayout &&
      program->size == shape->size && program->sequences == info->maxSequenceCount &&
      program->draws == info->maxDrawCount;
}

static FILE *
bc250_dgc_open_query_dump(const VkGeneratedCommandsInfoEXT *info, const char *mode)
{
   const char *dump = BC250_ENV_STR(BC250_DGC_DUMP, NULL);
   if (!dump)
      return NULL;
   VK_FROM_HANDLE(radv_indirect_command_layout, layout, info->indirectCommandsLayout);
   char path[4096];
   snprintf(path, sizeof(path), "%s/query-owner-%u.bin", dump, layout->vk.draw_count);
   return fopen(path, mode);
}

static bool
bc250_dgc_capture(struct radv_cmd_buffer *owner, const struct radv_cmd_buffer *state,
                  const VkGeneratedCommandsInfoEXT *info, const struct bc250_dgc_shape *shape,
                  uint32_t seq, uint8_t *snapshot)
{
   struct radv_device *device = radv_cmd_buffer_device(owner);
   VK_FROM_HANDLE(radv_indirect_command_layout, layout, info->indirectCommandsLayout);
   struct radv_cmd_buffer *cmd = malloc(sizeof(*cmd));
   if (!cmd)
      return false;
   *cmd = *state;
   /* Index storage belongs to the source recording. Capture uses the application Mesh pipeline
    * and must neither close its batch nor reuse its persistent ranges. */
   cmd->state.graphics_pipeline = radv_bc250_mesh_pipeline(state);
   cmd->bc250_idx_restore = NULL;
   cmd->bc250_idx_batch = cmd->bc250_idx_side = NULL;
   cmd->bc250_idx_npages = cmd->bc250_idx_page = cmd->bc250_idx_added = 0;
   cmd->bc250_idx_pool_bo = NULL;
   cmd->bc250_idx_pool_used = cmd->bc250_idx_drawing = false;
   /* The shallow copy must not touch the owner's task tails; a capture keeps its own. */
   util_dynarray_init(&cmd->bc250_task_tails, NULL);
   cmd->bc250_dgc_tail = NULL;
   cmd->bc250_dgc_tail_va = shape->task && device->compiler_info.bc250x.task_tail ?
      info->preprocessAddress + (uint64_t)seq * shape->stride + shape->template_offset + BC250_DGC_TAIL_OFFSET : 0;
   cmd->bc250_dgc_inherit_graphics_state = true;
   /* Capture all native meta query stop/start pairs. Execution patches these
    * typed packets according to its query scope, independently of preprocessing. */
   cmd->state.active_pipeline_queries = 1;
   cmd->bc250_dgc_merged_constants = cmd->state.graphics_pipeline->base.shaders[MESA_SHADER_MESH]->info.ms.bc250_merge_k > 1;
   cmd->bc250_dgc_upload_va = info->preprocessAddress + (uint64_t)seq * shape->stride + shape->code;
   /* The capture owns no suballocator buffer: radv_cmd_buffer_linear_suballoc() serves every allocation from
    * this CPU copy of the preprocess range at bc250_dgc_upload_va. */
   memset(cmd->linear_suballocators, 0, sizeof(cmd->linear_suballocators));
   for (unsigned i = 0; i < ARRAY_SIZE(cmd->linear_suballocators); i++)
      list_inithead(&cmd->linear_suballocators[i].list);
   struct radv_linear_suballoc_buffer *capture_upload = &cmd->linear_suballocators[RADV_SUBALLOCATOR_CPU_UPLOAD];
   capture_upload->cpu_map = snapshot + shape->code;
   capture_upload->size = shape->data;
   unsigned app_offset = align(4 + shape->records * 12, 16);
   const struct radv_shader *fs = cmd->state.graphics_pipeline->base.shaders[MESA_SHADER_FRAGMENT];
   bool app_constants = !BITSET_IS_EMPTY(layout->push_constant_mask) ||
      (fs && (fs->info.loads_push_constants || fs->info.inline_push_constant_mask));
   if (app_constants) {
      cmd->bc250_dgc_application_va = cmd->bc250_dgc_upload_va + app_offset;
      memcpy(capture_upload->cpu_map + app_offset, state->push_constants, BC250_APPLICATION_CONSTANT_BYTES);
   }
   capture_upload->offset = align(app_offset + (app_constants ? BC250_APPLICATION_CONSTANT_BYTES : 0), 256);
   unsigned fence_offset = align(capture_upload->offset, 8);
   cmd->eop_fence_va = cmd->bc250_dgc_upload_va + fence_offset;
   cmd->eop_fence_idx = 0;
   cmd->eop_bug_va = 0;
   capture_upload->offset = fence_offset + 8;
   /* Descriptor-buffer addresses are application-owned and copied with the
    * descriptor state. Push sets instead point inside the source command
    * buffer, and their VA normally points at that buffer's upload BO. Copy
    * their bytes into the final arena and rebase every bound header pointer.
    * The hybrid producer receives this same graphics state, so both compute
    * and graphics bind the frozen push-set upload, not a preparation lifetime. */
   bool descriptors_ok = true;
   for (unsigned bp = 0; bp < MAX_BIND_POINTS && descriptors_ok; bp++) {
      struct radv_descriptor_state *ds = &cmd->descriptors[bp];
      const struct radv_descriptor_set_header *original = &state->descriptors[bp].push_set.set;
      if (!original->size)
         continue;
      descriptors_ok = radv_cmd_buffer_upload_data(cmd, original->size, 4, original->mapped_ptr, &ds->push_set.set.va);
      if (!descriptors_ok)
         break;
      for (unsigned set = 0; set < MAX_SETS; set++)
         if ((void *)ds->sets[set] == (const void *)original)
            ds->sets[set] = (struct radv_descriptor_set *)&ds->push_set.set;
   }
   cmd->bc250_dgc_task_uploads = NULL;
   if (shape->template_offset)
      cmd->bc250_dgc_task_uploads = calloc(1, sizeof(*cmd->bc250_dgc_task_uploads));
   descriptors_ok &= !shape->template_offset || cmd->bc250_dgc_task_uploads;
   cmd->bc250_small_arena = NULL;
   cmd->bc250_ordered_arena = 0;
   cmd->bc250_ordered_arena_size = 0;
   cmd->bc250_split_batch = NULL;
   cmd->utrace.trace = NULL;
   cmd->state.meta = (struct radv_meta_saved_state){0};
   cmd->state.dirty = state->state.dirty;
   cmd->state.dirty_dynamic = cmd->state.graphics_pipeline->needed_dynamic_state;
   cmd->state.emitted_ps = NULL;

   cmd->state.flush_bits |= AC_BARRIER_SYNC_CS | AC_BARRIER_SYNC_VS |
                            AC_BARRIER_SYNC_PS | AC_BARRIER_INV_L2;
   cmd->usage_flags |= VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT;
   memset(&cmd->vs_prologs, 0, sizeof(cmd->vs_prologs));
   memset(&cmd->ps_epilogs, 0, sizeof(cmd->ps_epilogs));
   if (device->vs_prologs.ops)
      _mesa_set_init(&cmd->vs_prologs, NULL, device->vs_prologs.ops->hash, device->vs_prologs.ops->equals);
   if (device->ps_epilogs.ops)
      _mesa_set_init(&cmd->ps_epilogs, NULL, device->ps_epilogs.ops->hash, device->ps_epilogs.ops->equals);
   for (unsigned i = 0; i < MAX_BIND_POINTS; i++) {
      cmd->descriptors[i].dirty |= cmd->descriptors[i].valid;
      cmd->descriptors[i].dirty_dynamic = true;
      /* The heap addresses of the source state (BD-288): the capture starts from an empty stream. */
      cmd->descriptors[i].dirty_heaps |= cmd->descriptors[i].valid_heaps;
      cmd->descriptors[i].indirect_descriptor_sets_va = 0;
      cmd->push_constant_state[i].need_upload = true;
   }
   cmd->push_constant_stages = VK_SHADER_STAGE_ALL;
   cmd->cs = NULL;
   bool ok = descriptors_ok && radv_create_cmd_stream(device, AMD_IP_GFX, false, &cmd->cs) == VK_SUCCESS;
   if (ok) {
      /* Each Task draw is a separate IB. No packet or local COND_EXEC spans
       * that boundary. Private constants remain unique; scratch is shared
       * using the ordinary backend's consumer drains between count draws. */
      radeon_check_space(device->ws, cmd->cs->b, (shape->task ? BC250_DGC_CODE_TASK : shape->code) / 4);
      struct radv_graphics_pipeline *pipeline = cmd->state.graphics_pipeline;
      cmd->state.graphics_pipeline = NULL;
      radv_foreach_stage(stage, RADV_GRAPHICS_STAGE_BITS) {
         cmd->state.shaders[stage] = NULL;
         cmd->state.bc250_pgp_view_stages &= ~(1u << stage);
      }
      cmd->state.active_stages &= ~RADV_GRAPHICS_STAGE_BITS;
      radv_CmdBindPipeline(radv_cmd_buffer_to_handle(cmd), VK_PIPELINE_BIND_POINT_GRAPHICS,
                          radv_pipeline_to_handle(&pipeline->base));
      const char *dump = BC250_ENV_STR(BC250_DGC_DUMP, NULL);
      if (dump) {
         char path[4096];
         snprintf(path, sizeof(path), "%s/bindings-%u-%u.json", dump, layout->vk.draw_count, seq);
         FILE *f = fopen(path, "w");
         if (f) {
            const struct radv_descriptor_state *ds = radv_get_descriptors_state(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS);
            VK_FROM_HANDLE(radv_pipeline, producer, pipeline->bc250_task_pipeline);
            const struct radv_shader *shaders[] = {pipeline->base.shaders[MESA_SHADER_MESH],
               pipeline->base.shaders[MESA_SHADER_FRAGMENT], producer ? producer->shaders[MESA_SHADER_COMPUTE] : NULL};
            fprintf(f, "[");
            bool first = true;
            for (unsigned stage = 0; stage < ARRAY_SIZE(shaders); stage++) {
               const struct radv_shader *shader = shaders[stage];
               if (!shader)
                  continue;
               u_foreach_bit(set, shader->info.user_sgprs_locs.descriptor_sets_enabled & ds->valid) {
                  uint64_t va = ds->sets[set] ? ds->sets[set]->header.va : ds->descriptor_buffers[set];
                  unsigned reg = shader->info.user_data_0 + shader->info.user_sgprs_locs.descriptor_sets[set].sgpr_idx * 4;
                  fprintf(f, "%s{\"stage\":%u,\"set\":%u,\"reg\":%u,\"va\":%llu}",
                     first ? "" : ",", stage, set, reg, (unsigned long long)va);
                  first = false;
               }
            }
            fprintf(f, "]\n");
            fclose(f);
         }
         snprintf(path, sizeof(path), "%s/constants-%u-%u.json", dump, layout->vk.draw_count, seq);
         f = fopen(path, "w");
         const struct radv_shader *fragment = pipeline->base.shaders[MESA_SHADER_FRAGMENT];
         if (f) {
            fprintf(f, "{\"app\":%llu,\"fragment_inline\":%u,\"fragment_mask\":%llu,\"fragment_pointer\":%u}\n",
               (unsigned long long)cmd->bc250_dgc_application_va,
               fragment ? radv_get_user_sgpr_loc(fragment, AC_UD_INLINE_PUSH_CONSTANTS) : 0,
               (unsigned long long)(fragment ? fragment->info.inline_push_constant_mask : 0),
               fragment ? radv_get_user_sgpr_loc(fragment, AC_UD_PUSH_CONSTANTS) : 0);
            fclose(f);
         }
      }
      const uint32_t *capture_buf = cmd->cs->b->buf;
      uint64_t records = cmd->bc250_dgc_upload_va + 4;
      uint64_t count = cmd->bc250_dgc_upload_va;
      uint64_t scratch = 0;
      {
         unsigned template_code = shape->task ? BC250_DGC_CODE_TASK : shape->code;
         if (shape->task) {
            unsigned draw_id = layout->vk.draw_count ? 0 : seq;
            radv_bc250_draw_task_dgc(cmd, records + (uint64_t)draw_id * 12, count, draw_id, &scratch);
         } else {
            VkDrawIndirectCount2InfoKHR draw = {
               .sType = VK_STRUCTURE_TYPE_DRAW_INDIRECT_COUNT_2_INFO_KHR,
               .addressRange = {.address = records, .size = (uint64_t)shape->records * 12, .stride = 12},
               .countAddressRange = {.address = count, .size = 4},
               .maxDrawCount = layout->vk.draw_count ? shape->records : seq + 1,
            };
            radv_CmdDrawMeshTasksIndirectCount2EXT(radv_cmd_buffer_to_handle(cmd), &draw);
         }
         /* Preserve the ordinary helper's deferred post-consumer flush, including
          * readers that must finish before this preprocess region is reused. */
         radv_emit_cache_flush(cmd, false);
         ok = !vk_command_buffer_has_error(&cmd->vk) && cmd->cs->b->buf == capture_buf &&
              cmd->cs->b->cdw * 4 <= (cmd->bc250_dgc_tail ? BC250_DGC_TAIL_OFFSET : template_code) &&
              (!cmd->bc250_dgc_tail_va || cmd->bc250_dgc_tail) &&
              (!cmd->bc250_dgc_task_uploads || !cmd->bc250_dgc_task_uploads->overflow) &&
              cmd->linear_suballocators[RADV_SUBALLOCATOR_CPU_UPLOAD].offset <= shape->data && !cmd->gang.cs;
         if (!ok && dump)
            fprintf(stderr, "BC250 DGC capture refused: words=%u code=%u uploads=%u data=%u sites=%u overflow=%u moved=%u\n",
               cmd->cs->b->cdw, template_code, cmd->linear_suballocators[RADV_SUBALLOCATOR_CPU_UPLOAD].offset, shape->data,
               cmd->bc250_dgc_task_uploads ? cmd->bc250_dgc_task_uploads->count : 0,
               cmd->bc250_dgc_task_uploads ? cmd->bc250_dgc_task_uploads->overflow : 0,
               cmd->cs->b->buf != capture_buf);
         if (ok) {
            uint8_t *program = snapshot + shape->template_offset;
            memcpy(program, cmd->cs->b->buf, cmd->cs->b->cdw * 4);
            uint32_t *padding = (uint32_t *)program;
            for (uint32_t i = cmd->cs->b->cdw; i < template_code / 4; i++)
               padding[i] = PKT3_NOP_PAD;
            /* RADV_BC250_TASK_TAIL: the chunk slots after the first, reached by one CHAIN. */
            if (cmd->bc250_dgc_tail) {
               memcpy(program + BC250_DGC_TAIL_OFFSET, cmd->bc250_dgc_tail->b->buf, cmd->bc250_dgc_tail->b->cdw * 4);
               device->ws->cs_execute_secondary(owner->cs->b, cmd->bc250_dgc_tail->b, false);
            }
            /* Transfer residency only: an unfinalized capture has no IB buffers.
             * The winsys copies its residency list and no executable commands. */
            device->ws->cs_execute_secondary(owner->cs->b, cmd->cs->b, false);
            owner->queue_state.shader_upload_seq = MAX2(owner->queue_state.shader_upload_seq, cmd->queue_state.shader_upload_seq);
            owner->queue_state.compute_scratch_size_per_wave_needed = MAX2(owner->queue_state.compute_scratch_size_per_wave_needed,
               cmd->queue_state.compute_scratch_size_per_wave_needed);
            owner->queue_state.compute_scratch_waves_wanted = MAX2(owner->queue_state.compute_scratch_waves_wanted,
               cmd->queue_state.compute_scratch_waves_wanted);
            owner->queue_state.scratch_size_per_wave_needed = MAX2(owner->queue_state.scratch_size_per_wave_needed,
               cmd->queue_state.scratch_size_per_wave_needed);
            owner->queue_state.scratch_waves_wanted = MAX2(owner->queue_state.scratch_waves_wanted, cmd->queue_state.scratch_waves_wanted);
            owner->queue_state.gds_needed |= cmd->queue_state.gds_needed;
            owner->queue_state.mesh_scratch_ring_needed |= cmd->queue_state.mesh_scratch_ring_needed;
            owner->queue_state.esgs_ring_size_needed = MAX2(owner->queue_state.esgs_ring_size_needed, cmd->queue_state.esgs_ring_size_needed);
            owner->queue_state.gsvs_ring_size_needed = MAX2(owner->queue_state.gsvs_ring_size_needed, cmd->queue_state.gsvs_ring_size_needed);
         }
         cmd->cs->b->cdw = 0;
      }
      if (ok && shape->template_offset) {
         ok = cmd->bc250_dgc_task_uploads->count >= 1025;
         for (unsigned u = 0; u < cmd->bc250_dgc_task_uploads->count && ok; u++) {
            unsigned offset = cmd->bc250_dgc_task_uploads->offsets[u];
            const uint32_t *pc = (const uint32_t *)(snapshot + shape->code + offset);
            ok = offset + 72 <= shape->data && pc[5] == 0 &&
                 ((uint64_t)pc[8] | (uint64_t)pc[9] << 32) == records &&
                 ((uint64_t)pc[10] | (uint64_t)pc[11] << 32) == count;
         }
         /* Each patch is bounded and calls the same immutable ordinary IB.
          * A full drain precedes writes into constants read by the last draw;
          * publish CP writes before either inline SGPR loads or shader loads.
          * Descriptor tables, application constants and chunk coordinates
          * keep their captured values. Only DrawID and input change. */
         for (unsigned draw = 0; draw < shape->segments && ok; draw++) {
            cmd->cs->b->cdw = 0;
            cmd->state.flush_bits |= AC_BARRIER_SYNC_CS | AC_BARRIER_SYNC_VS |
               AC_BARRIER_SYNC_PS | AC_BARRIER_WB_L2;
            radv_emit_cache_flush(cmd, false);
            for (unsigned u = 0; u < cmd->bc250_dgc_task_uploads->count; u++) {
               unsigned offset = cmd->bc250_dgc_task_uploads->offsets[u];
               const uint32_t *original = (const uint32_t *)(snapshot + shape->code + offset);
               uint64_t input = records + (uint64_t)draw * 12;
               uint32_t patch[] = {draw, original[6], original[7], input, input >> 32};
               radv_cs_write_data(device, cmd->cs, V_371_MICRO_ENGINE,
                  cmd->bc250_dgc_upload_va + offset + 20, ARRAY_SIZE(patch), patch, false);
            }
            cmd->state.flush_bits |= AC_BARRIER_INV_L2 | AC_BARRIER_INV_SMEM | AC_BARRIER_INV_VMEM;
            radv_emit_cache_flush(cmd, false);
            ac_emit_cp_pfp_sync_me(cmd->cs->b, false);
            /* Tail-chain at IB2 rather than nesting an unsupported IB3. The
             * original IB1 return address is retained by CHAIN. */
            ac_emit_cp_indirect_buffer(cmd->cs->b, info->preprocessAddress + (uint64_t)seq * shape->stride +
               shape->template_offset, BC250_DGC_CODE_TASK / 4, AC_CP_INDIRECT_BUFFER_CHAIN, false);
            ok = cmd->cs->b->buf == capture_buf && cmd->cs->b->cdw * 4 <= shape->segment_code &&
                 !vk_command_buffer_has_error(&cmd->vk);
            if (ok) {
               uint32_t *program = (uint32_t *)(snapshot + (uint64_t)draw * shape->segment_code);
               memcpy(program, capture_buf, cmd->cs->b->cdw * 4);
               for (unsigned i = cmd->cs->b->cdw; i < shape->segment_code / 4; i++)
                  program[i] = PKT3_NOP_PAD;
            }
         }
         if (dump) {
            char path[4096];
            snprintf(path, sizeof(path), "%s/task-uploads-%u.bin", dump, seq);
            FILE *f = fopen(path, "wb");
            if (f) { fwrite(cmd->bc250_dgc_task_uploads->offsets, sizeof(uint32_t), cmd->bc250_dgc_task_uploads->count, f); fclose(f); }
         }
      }
      radv_destroy_cmd_stream(device, cmd->cs);
   }
   if (cmd->bc250_dgc_tail)
      radv_destroy_cmd_stream(device, cmd->bc250_dgc_tail);
   _mesa_set_fini(&cmd->vs_prologs, NULL);
   _mesa_set_fini(&cmd->ps_epilogs, NULL);
   free(cmd->bc250_dgc_task_uploads);
   free(cmd);
   return ok;
}

/* False when the route cannot record the execute; *why then names the check (bc250_dgc_state_valid). */
static bool
bc250_dgc_info_valid(const struct radv_cmd_buffer *cmd, const VkGeneratedCommandsInfoEXT *info,
                     struct bc250_dgc_shape *shape, const char **why)
{
   VK_FROM_HANDLE(radv_indirect_command_layout, layout, info->indirectCommandsLayout);
   if (info->indirectExecutionSet) {
      *why = "indirect execution set";
      return false;
   }
   if (!bc250_dgc_state_valid(cmd, info, why))
      return false;
   if (!bc250_dgc_shape(layout, info->pNext, info->maxSequenceCount, info->maxDrawCount, shape)) {
      *why = "indirect commands layout or sequence count outside the DGC route";
      return false;
   }
   if (info->preprocessSize < shape->size) {
      *why = "preprocess buffer smaller than the sequences";
      return false;
   }
   if ((info->preprocessAddress & 255) ||
       (info->preprocessAddress >> 32) != radv_device_physical(radv_cmd_buffer_device(cmd))->info.address32_hi ||
       (uint64_t)(uint32_t)info->preprocessAddress + shape->size > (1ull << 32)) {
      *why = "preprocess address not 256-byte aligned or not in the 32-bit window";
      return false;
   }
   if (info->indirectAddressSize < (uint64_t)layout->vk.stride * info->maxSequenceCount) {
      *why = "indirect buffer smaller than the sequences";
      return false;
   }
   return true;
}

static void
bc250_dgc_prepare(struct radv_cmd_buffer *cmd, const VkGeneratedCommandsInfoEXT *info,
                  struct radv_cmd_buffer *state, struct bc250_dgc_program **program_out)
{
   struct bc250_dgc_shape shape;
   const char *why = NULL;
   if (!bc250_dgc_info_valid(state, info, &shape, &why) || cmd->qf != RADV_QUEUE_GENERAL ||
       cmd->vk.level != VK_COMMAND_BUFFER_LEVEL_PRIMARY) {
      radv_bc250_cmd_refuse(cmd, RADV_BC250_CMD_REFUSED,
                            why ? why : "preprocess command buffer not a primary of the general queue");
      return;
   }
   if (!info->maxSequenceCount)
      return;
   uint8_t *snapshot = calloc(1, shape.size);
   if (!snapshot) {
      radv_bc250_cmd_refuse(cmd, VK_ERROR_OUT_OF_HOST_MEMORY, "host allocation of the sequence snapshot");
      return;
   }
   bool ok = true;
   for (uint32_t seq = 0; seq < info->maxSequenceCount && ok; seq++)
      ok = bc250_dgc_capture(cmd, state, info, &shape, seq, snapshot + (uint64_t)seq * shape.stride);
   if (!ok) {
      free(snapshot);
      radv_bc250_cmd_refuse(cmd, RADV_BC250_CMD_REFUSED, "a sequence capture failed");
      return;
   }
   /* The sites come from the captured EVENT_WRITE headers, so the program is built before they
    * become NOPs. bc250_dgc_program_from_state() captures again and finds the same sites. */
   struct bc250_dgc_program *program = bc250_dgc_build_program(info, &shape, snapshot);
   if (!program) {
      free(snapshot);
      radv_bc250_cmd_refuse(cmd, VK_ERROR_OUT_OF_HOST_MEMORY, "host allocation of the query site program");
      return;
   }
   /* BD-288: upload a query-neutral program (see bc250_dgc_write_query_sites()). */
   for (unsigned i = 0; i < program->count; i++)
      *(uint32_t *)(snapshot + program->patches[i].offset) = radv_bc250_dgc_query_neutral();
   uint64_t source = 0;
   if (!radv_cmd_buffer_upload_data(cmd, shape.size, 4, snapshot, &source)) {
      free(snapshot);
      free(program);
      radv_bc250_cmd_refuse(cmd, RADV_BC250_CMD_REFUSED, "upload of the sequence snapshot");
      return;
   }
   VK_FROM_HANDLE(radv_indirect_command_layout, layout, info->indirectCommandsLayout);
   struct bc250_dgc_params params = {
      .source = source, .output = info->preprocessAddress,
      .stream = info->indirectAddress, .count = info->sequenceCountAddress,
      .sequences = info->maxSequenceCount, .stride = shape.stride,
      .code = shape.code, .records = shape.records,
   };
   const char *dump = BC250_ENV_STR(BC250_DGC_DUMP, NULL);
   if (dump) {
      char path[4096];
      snprintf(path, sizeof(path), "%s/capture-%u.bin", dump, layout->vk.draw_count);
      FILE *f = fopen(path, "wb");
      if (f) { fwrite(&params, 1, sizeof(params), f); fwrite(snapshot, 1, shape.size, f); fclose(f); }
   }
   free(snapshot);
   if (program_out)
      *program_out = program;
   else
      free(program);
   cmd->state.flush_bits |= AC_BARRIER_SYNC_CS | AC_BARRIER_SYNC_VS |
                            AC_BARRIER_SYNC_PS | AC_BARRIER_WB_L2;
   radv_meta_begin(cmd);
   radv_meta_bind_compute_pipeline(cmd, layout->pipeline);
   radv_meta_push_constants(cmd, layout->pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(params), &params);
   bool conditional = cmd->state.cond_render.enabled;
   cmd->state.cond_render.enabled = false;
   radv_CmdDispatchBase(radv_cmd_buffer_to_handle(cmd), 0, 0, 0, info->maxSequenceCount, 1, 1);
   cmd->state.cond_render.enabled = conditional;
   radv_meta_end(cmd);
}

void
radv_bc250_dgc_prepare(struct radv_cmd_buffer *cmd, const VkGeneratedCommandsInfoEXT *info,
                       struct radv_cmd_buffer *state)
{
   bc250_dgc_prepare(cmd, info, state, NULL);
}

/* Query offsets for an execute of an explicit preprocess: capture again with the execution state
 * (no upload, no dispatch). */
static struct bc250_dgc_program *
bc250_dgc_program_from_state(struct radv_cmd_buffer *cmd, const VkGeneratedCommandsInfoEXT *info,
                             const struct bc250_dgc_shape *shape)
{
   uint8_t *snapshot = calloc(1, shape->size);
   if (!snapshot)
      return NULL;
   bool ok = true;
   for (uint32_t seq = 0; seq < info->maxSequenceCount && ok; seq++)
      ok = bc250_dgc_capture(cmd, cmd, info, shape, seq, snapshot + (uint64_t)seq * shape->stride);
   struct bc250_dgc_program *program = ok ? bc250_dgc_build_program(info, shape, snapshot) : NULL;
   free(snapshot);
   return program;
}

void
radv_bc250_dgc_execute(struct radv_cmd_buffer *cmd, VkBool32 preprocessed, const VkGeneratedCommandsInfoEXT *info)
{
   struct bc250_dgc_shape shape;
   const char *why = NULL;
   if (!bc250_dgc_info_valid(cmd, info, &shape, &why)) {
      radv_bc250_cmd_refuse(cmd, RADV_BC250_CMD_REFUSED, why);
      return;
   }
   if (!info->maxSequenceCount)
      return;
   struct bc250_dgc_program *program = NULL;
   if (!preprocessed)
      bc250_dgc_prepare(cmd, info, cmd, &program);
   else if (!(program = bc250_dgc_program_from_state(cmd, info, &shape)))
      radv_bc250_cmd_refuse(cmd, RADV_BC250_CMD_REFUSED,
                            "the query site program of the preprocessed sequences could not be built");
   if (vk_command_buffer_has_error(&cmd->vk)) {
      free(program);
      return;
   }
   struct radv_device *device = radv_cmd_buffer_device(cmd);
   struct radv_graphics_pipeline *p = radv_bc250_mesh_pipeline(cmd);
   if (!radv_bc250_dgc_before(cmd)) {
      free(program);
      return;
   }
   /* Explicit preprocess buffers may be reset after completion. Scratch and
    * constants are all in preprocess memory; executable residency belongs to
    * the execution command buffer as well as the preprocessing buffer. */
   for (unsigned i = 0; i < MESA_VULKAN_SHADER_STAGES; i++) {
      struct radv_shader *shader = p->base.shaders[i];
      if (shader) {
         radv_cs_add_buffer(device->ws, cmd->cs->b, shader->bo);
         cmd->queue_state.shader_upload_seq = MAX2(cmd->queue_state.shader_upload_seq, shader->upload_seq);
      }
   }
   VkPipeline helpers[] = {p->bc250_setup_pipeline, p->bc250_task_pipeline};
   for (unsigned i = 0; i < ARRAY_SIZE(helpers); i++) {
      VK_FROM_HANDLE(radv_pipeline, helper, helpers[i]);
      if (helper) {
         struct radv_shader *shader = helper->shaders[MESA_SHADER_COMPUTE];
         radv_cs_add_buffer(device->ws, cmd->cs->b, shader->bo);
         cmd->queue_state.shader_upload_seq = MAX2(cmd->queue_state.shader_upload_seq, shader->upload_seq);
         cmd->queue_state.compute_scratch_size_per_wave_needed = MAX2(cmd->queue_state.compute_scratch_size_per_wave_needed,
            shader->config.scratch_bytes_per_wave);
         cmd->queue_state.compute_scratch_waves_wanted = MAX2(cmd->queue_state.compute_scratch_waves_wanted,
            radv_get_max_scratch_waves(device, shader));
      }
   }
   /* BD-119: the same consequence as radv_bc250.c's direct route. The queue needs the shader-query
    * GDS region exactly when the producer of this pipeline carries the GDS counter, which it does
    * only where the winsys programs a GDS partition. Asking unconditionally allocated a buffer that
    * is not GDS and, since the fix, makes the queue's BD-119 warning fire for a submission with no
    * GDS user in it. */
   cmd->queue_state.gds_needed |= shape.task && p->bc250_task_gds;
   cmd->state.flush_bits |= AC_BARRIER_SYNC_CS | AC_BARRIER_INV_L2 | AC_BARRIER_INV_VMEM |
                            AC_BARRIER_INV_SMEM | AC_BARRIER_WB_L2;
   radv_emit_cache_flush(cmd, false);
   if (!bc250_dgc_program_matches(info, &shape, program)) {
      free(program);
      radv_bc250_cmd_refuse(cmd, RADV_BC250_CMD_REFUSED, "the query site program does not match the sequences");
      return;
   }
   /* Query sites change only inside a native pipeline-statistics scope; elsewhere the neutral
    * preprocess buffer runs as it is and this stream receives no write. */
   const bool native_stats = radv_bc250_dgc_query_switch(program->count, radv_get_num_pipeline_stat_queries(cmd));
   FILE *packets = bc250_dgc_open_query_dump(info, "wb");
   if (native_stats && !bc250_dgc_write_query_sites(cmd, info, program, true, packets)) {
      if (packets) fclose(packets);
      free(program);
      radv_bc250_cmd_refuse(cmd, VK_ERROR_OUT_OF_DEVICE_MEMORY, "the query sites could not be written");
      return;
   }
   cmd->state.flush_bits |= AC_BARRIER_WB_L2 | AC_BARRIER_INV_L2;
   radv_emit_cache_flush(cmd, false);
   ac_emit_cp_pfp_sync_me(cmd->cs->b, false);
   if (packets)
      fwrite(cmd->cs->b->buf, 4, cmd->cs->b->cdw, packets);
   for (uint32_t seq = 0; seq < info->maxSequenceCount; seq++) {
      for (uint32_t segment = 0; segment < shape.segments; segment++) {
         radeon_check_space(device->ws, cmd->cs->b, 4);
         device->ws->cs_chain_dgc_ib(cmd->cs->b, info->preprocessAddress + (uint64_t)seq * shape.stride +
                                    (uint64_t)segment * shape.segment_code, shape.segment_code / 4, 0,
                                    cmd->state.cond_render.enabled);
      }
   }
   /* The CP has fetched every chain before the ME runs these writes, so they cannot change the
    * commands of this execute. The cache flush at the start of every execute publishes them. */
   const bool restored = !native_stats || bc250_dgc_write_query_sites(cmd, info, program, false, packets);
   if (packets) fclose(packets);
   free(program);
   if (!restored) {
      radv_bc250_cmd_refuse(cmd, VK_ERROR_OUT_OF_DEVICE_MEMORY, "the query sites could not be restored");
      return;
   }
   /* Captured helper dispatches and indirect draws change tracked registers.
    * Require the next ordinary draw/dispatch to re-emit all affected state. */
   radv_init_cmd_stream(device, cmd->cs, AMD_IP_GFX);
   cmd->state.dirty |= RADV_CMD_DIRTY(GRAPHICS_PIPELINE) |
                       RADV_CMD_DIRTY(COMPUTE_PIPELINE) | RADV_CMD_DIRTY(PS_STATE) |
                       RADV_CMD_DIRTY(NGG_STATE) | RADV_CMD_DIRTY(INDEX_BUFFER);
   cmd->state.dirty_dynamic |= cmd->state.graphics_pipeline->needed_dynamic_state;

   cmd->state.emitted_ps = NULL;
   cmd->state.last_index_type = -1;
   cmd->state.last_num_instances = -1;
   cmd->state.last_drawid = -1;
   for (unsigned i = 0; i < MAX_BIND_POINTS; i++) {
      cmd->descriptors[i].dirty |= cmd->descriptors[i].valid;
      cmd->descriptors[i].dirty_dynamic = true;
   }
   cmd->push_constant_stages |= VK_SHADER_STAGE_ALL;
   cmd->state.flush_bits |= AC_BARRIER_SYNC_CS | AC_BARRIER_SYNC_VS |
                            AC_BARRIER_SYNC_PS | AC_BARRIER_INV_L2;
}
