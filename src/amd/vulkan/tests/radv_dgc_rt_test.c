/* Copyright (c) 2026 D-Ogi */
/* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 */
/* Host unit tests for BD-495 (RADV RT DGC push-constant and upload invariants):
 * 1. radv_dgc_get_pc_layout_info rounds pc_info->size up to a 4-byte multiple across RT,
 *    IES, and compute/graphics pipelines so dgc_pc_info.size / 4 never truncates sub-dword loads.
 * 2. dgc_alloc_push_constant guards every DGC token store in layout->push_constant_mask with
 *    nir_ult(i, load_param8(push_constant_size)), preventing out-of-bounds writes when rt_prolog
 *    sets need_upload = true while RT shaders use 0 or fewer push constants.
 * 3. radv_prepare_dgc_rt clamps *upload_size to at least 16 before radv_cmd_buffer_upload_alloc
 *    across GFX10-GFX13 so push_constant_mask == 0 on a fresh cmdbuf never requests a 0-byte alloc.
 * 4. The push map of a layout whose tokens write push data past the push constants (a D3D12 root
 *    signature of 128 DWORDs): radv_dgc_init_push_map records dwords 96 to 127 without aliasing them
 *    to dwords 32 to 63, the copy of the command buffer's push data skips exactly the dwords that a
 *    token writes, the token stores reach them, and only the first 64 dwords can be inline.
 */
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "nir.h"
#include "nir_builder.h"

/* Include production radv_dgc.c directly so tests exercise the static helpers unchanged. */
#include "../radv_dgc.c"

static unsigned checks, failures;

#define CHECK(cond)                                                                                \
   do {                                                                                            \
      checks++;                                                                                    \
      if (!(cond)) {                                                                               \
         failures++;                                                                               \
         fprintf(stderr, "FAIL %s:%u: %s\n", __func__, __LINE__, #cond);                           \
      }                                                                                            \
   } while (0)

/* Recorded radv_cmd_buffer_upload_alloc call state for radv_prepare_dgc_rt tests. */
static unsigned g_upload_alloc_calls;
static unsigned g_last_upload_size;
static unsigned g_last_upload_align;
static uint8_t g_upload_scratch[512];

bool
radv_cmd_buffer_upload_alloc(struct radv_cmd_buffer *cmd_buffer, unsigned size, unsigned alignment,
                             uint64_t *out_va, void **ptr)
{
   (void)cmd_buffer;
   g_upload_alloc_calls++;
   g_last_upload_size = size;
   g_last_upload_align = alignment;
   if (size == 0 || size > sizeof(g_upload_scratch))
      return false;
   *out_va = 0x10000000ull;
   *ptr = g_upload_scratch;
   return true;
}

/* Minimal link stubs for unrelated paths in radv_dgc.c. */
bool
radv_bc250_dgc_layout(const struct radv_device *device, const struct radv_indirect_command_layout *layout)
{
   (void)device;
   (void)layout;
   return false;
}

void
radv_bc250_dgc_requirements(struct radv_device *device, const VkGeneratedCommandsMemoryRequirementsInfoEXT *info,
                            VkMemoryRequirements2 *reqs)
{
   (void)device;
   (void)info;
   (void)reqs;
}

void
radv_bc250_dgc_prepare(struct radv_cmd_buffer *cmd_buffer, const VkGeneratedCommandsInfoEXT *info,
                       struct radv_cmd_buffer *state_cmd_buffer)
{
   (void)cmd_buffer;
   (void)info;
   (void)state_cmd_buffer;
}

void
radv_meta_begin(struct radv_cmd_buffer *cmd_buffer)
{
   (void)cmd_buffer;
}

void
radv_meta_end(struct radv_cmd_buffer *cmd_buffer)
{
   (void)cmd_buffer;
}

VKAPI_ATTR void VKAPI_CALL
radv_CmdDispatchBase(VkCommandBuffer commandBuffer, uint32_t baseGroupX, uint32_t baseGroupY, uint32_t baseGroupZ,
                     uint32_t groupCountX, uint32_t groupCountY, uint32_t groupCountZ)
{
   (void)commandBuffer;
   (void)baseGroupX;
   (void)baseGroupY;
   (void)baseGroupZ;
   (void)groupCountX;
   (void)groupCountY;
   (void)groupCountZ;
}

VKAPI_ATTR VkResult VKAPI_CALL
radv_CreatePipelineLayout(VkDevice _device, const VkPipelineLayoutCreateInfo *pCreateInfo,
                          const VkAllocationCallbacks *pAllocator, VkPipelineLayout *pPipelineLayout)
{
   (void)_device;
   (void)pCreateInfo;
   (void)pAllocator;
   (void)pPipelineLayout;
   return VK_ERROR_FEATURE_NOT_PRESENT;
}

VKAPI_ATTR void VKAPI_CALL
radv_DestroyPipelineLayout(VkDevice _device, VkPipelineLayout pipelineLayout, const VkAllocationCallbacks *pAllocator)
{
   (void)_device;
   (void)pipelineLayout;
   (void)pAllocator;
}

VKAPI_ATTR VkResult VKAPI_CALL
radv_CreateComputePipelines(VkDevice _device, VkPipelineCache pipelineCache, uint32_t count,
                            const VkComputePipelineCreateInfo *pCreateInfos, const VkAllocationCallbacks *pAllocator,
                            VkPipeline *pPipelines)
{
   (void)_device;
   (void)pipelineCache;
   (void)count;
   (void)pCreateInfos;
   (void)pAllocator;
   (void)pPipelines;
   return VK_ERROR_FEATURE_NOT_PRESENT;
}

VKAPI_ATTR void VKAPI_CALL
radv_DestroyPipeline(VkDevice _device, VkPipeline pipeline, const VkAllocationCallbacks *pAllocator)
{
   (void)_device;
   (void)pipeline;
   (void)pAllocator;
}

void
radv_upload_indirect_descriptor_sets(struct radv_cmd_buffer *cmd_buffer, struct radv_descriptor_state *descriptors_state)
{
   (void)cmd_buffer;
   (void)descriptors_state;
}

void
radv_get_compute_shader_metadata(const struct radv_device *device, const struct radv_shader *cs,
                                 struct radv_compute_shader_metadata *metadata)
{
   (void)device;
   (void)cs;
   memset(metadata, 0, sizeof(*metadata));
}

void
radv_emit_compute_shader(const struct radv_physical_device *pdev, struct radv_cmd_stream *cs,
                         const struct radv_shader *shader, bool emit_cs_state)
{
   (void)pdev;
   (void)cs;
   (void)shader;
   (void)emit_cs_state;
}

unsigned
radv_get_max_scratch_waves(const struct radv_device *device, struct radv_shader *shader)
{
   (void)device;
   (void)shader;
   return 0;
}

VkResult
radv_bo_create(struct radv_device *device, struct vk_object_base *base, uint64_t size, unsigned alignment,
               enum radeon_bo_domain domain, enum radeon_bo_flag flags, unsigned priority, uint64_t address,
               bool is_internal, struct radeon_winsys_bo **out_bo)
{
   (void)device;
   (void)base;
   (void)size;
   (void)alignment;
   (void)domain;
   (void)flags;
   (void)priority;
   (void)address;
   (void)is_internal;
   (void)out_bo;
   return VK_ERROR_OUT_OF_HOST_MEMORY;
}

void
radv_bo_destroy(struct radv_device *device, struct vk_object_base *base, struct radeon_winsys_bo *bo)
{
   (void)device;
   (void)base;
   (void)bo;
}

nir_builder PRINTFLIKE(2, 3)
radv_meta_nir_init_shader(mesa_shader_stage stage, const char *name, ...)
{
   return nir_builder_init_simple_shader(stage, NULL, "%s", name);
}

nir_def *
radv_meta_nir_get_global_ids(nir_builder *b, unsigned num_components)
{
   return nir_imm_zero(b, num_components, 32);
}

void
radv_init_cmd_stream(const struct radv_device *device, struct radv_cmd_stream *cs, const enum amd_ip_type ip_type)
{
   (void)device;
   (void)cs;
   (void)ip_type;
}

bool
radv_graphics_queue_enabled(const struct radv_physical_device *pdev)
{
   (void)pdev;
   return true;
}

bool
radv_compute_queue_enabled(const struct radv_physical_device *pdev)
{
   (void)pdev;
   return true;
}

uint32_t
radv_get_user_sgpr(const struct radv_shader *shader, int idx)
{
   const struct radv_userdata_info *loc = radv_get_user_sgpr_info(shader, idx);
   if (loc->sgpr_idx == -1)
      return 0;
   return (shader->info.user_data_0 + 4 * loc->sgpr_idx - SI_SH_REG_OFFSET) >> 2;
}

void
radv_meta_save(struct radv_cmd_buffer *cmd_buffer, uint32_t flags)
{
   (void)cmd_buffer;
   (void)flags;
}

VKAPI_ATTR void VKAPI_CALL
radv_CmdBindPipeline(VkCommandBuffer commandBuffer, VkPipelineBindPoint pipelineBindPoint, VkPipeline pipeline)
{
   (void)commandBuffer;
   (void)pipelineBindPoint;
   (void)pipeline;
}

VKAPI_ATTR void VKAPI_CALL
radv_CmdPushConstants2(VkCommandBuffer commandBuffer, const VkPushConstantsInfo *pPushConstantsInfo)
{
   (void)commandBuffer;
   (void)pPushConstantsInfo;
}

static void
init_shader_locs(struct radv_shader *shader, uint32_t user_data_0)
{
   memset(shader, 0, sizeof(*shader));
   shader->info.user_data_0 = user_data_0;
   for (unsigned i = 0; i < AC_UD_MAX_UD; i++)
      shader->info.user_sgprs_locs.shader_data[i].sgpr_idx = -1;
}

static void
test_pc_layout_info_alignment(void)
{
   /* 1. RT pipeline with sub-dword push_constant_size across stages and rt_prolog upload SGPR. */
   struct radv_shader prolog;
   init_shader_locs(&prolog, R_00B900_COMPUTE_USER_DATA_0);
   prolog.info.stage = MESA_SHADER_COMPUTE;
   prolog.info.user_sgprs_locs.shader_data[AC_UD_PUSH_CONSTANTS].sgpr_idx = 2;
   prolog.info.push_constant_size = 0;

   struct radv_shader stage0, stage1;
   init_shader_locs(&stage0, R_00B900_COMPUTE_USER_DATA_0);
   init_shader_locs(&stage1, R_00B900_COMPUTE_USER_DATA_0);

   struct radv_ray_tracing_stage stages[2];
   memset(stages, 0, sizeof(stages));
   stages[0].shader = &stage0;
   stages[1].shader = &stage1;

   struct radv_ray_tracing_pipeline rt_pipeline;
   memset(&rt_pipeline, 0, sizeof(rt_pipeline));
   rt_pipeline.base.base.type = RADV_PIPELINE_RAY_TRACING;
   rt_pipeline.prolog = &prolog;
   rt_pipeline.stages = stages;
   rt_pipeline.stage_count = 2;

   struct radv_indirect_command_layout layout;
   memset(&layout, 0, sizeof(layout));
   layout.vk.dgc_info = BITFIELD_BIT(MESA_VK_DGC_RT) | BITFIELD_BIT(MESA_VK_DGC_PC);

   VkGeneratedCommandsPipelineInfoEXT pipeline_info = {
      .sType = VK_STRUCTURE_TYPE_GENERATED_COMMANDS_PIPELINE_INFO_EXT,
      .pipeline = radv_pipeline_to_handle(&rt_pipeline.base.base),
   };

   const struct {
      uint16_t s0_bytes;
      uint16_t s1_bytes;
      uint16_t expected_bytes;
   } rt_cases[] = {
      { 0, 0, 0 },
      { 1, 0, 4 },
      { 2, 0, 4 },
      { 3, 2, 4 },
      { 4, 0, 4 },
      { 5, 2, 8 },
      { 6, 4, 8 },
      { 13, 10, 16 },
      { 254, 0, 256 },
   };

   for (unsigned c = 0; c < ARRAY_SIZE(rt_cases); c++) {
      stage0.info.push_constant_size = rt_cases[c].s0_bytes;
      stage1.info.push_constant_size = rt_cases[c].s1_bytes;

      struct radv_dgc_pc_layout_info pc_info;
      radv_dgc_get_pc_layout_info(&layout, NULL, &pipeline_info, NULL, &pc_info);
      CHECK(pc_info.need_upload == true);
      CHECK(pc_info.size == rt_cases[c].expected_bytes);
      CHECK((pc_info.size % 4) == 0);
      CHECK(pc_info.size / 4 == DIV_ROUND_UP(MAX2(rt_cases[c].s0_bytes, rt_cases[c].s1_bytes), 4));
      CHECK(pc_info.stages == VK_SHADER_STAGE_COMPUTE_BIT);
   }

   /* 2. IES path with sub-dword push_constant_size. */
   struct radv_indirect_command_layout ies_layout;
   memset(&ies_layout, 0, sizeof(ies_layout));
   ies_layout.vk.dgc_info = BITFIELD_BIT(MESA_VK_DGC_IES) | BITFIELD_BIT(MESA_VK_DGC_DISPATCH) |
                            BITFIELD_BIT(MESA_VK_DGC_PC);

   struct radv_indirect_execution_set ies;
   memset(&ies, 0, sizeof(ies));
   ies.uses_upload_sgpr = true;
   ies.push_constant_size = 6;

   struct radv_dgc_pc_layout_info ies_pc_info;
   radv_dgc_get_pc_layout_info(&ies_layout, &ies, NULL, NULL, &ies_pc_info);
   CHECK(ies_pc_info.need_upload == true);
   CHECK(ies_pc_info.size == 8);

   /* 3. Non-RT compute pipeline with sub-dword push_constant_size. */
   struct radv_shader cs;
   init_shader_locs(&cs, R_00B900_COMPUTE_USER_DATA_0);
   cs.info.stage = MESA_SHADER_COMPUTE;
   cs.info.user_sgprs_locs.shader_data[AC_UD_PUSH_CONSTANTS].sgpr_idx = 4;
   cs.info.push_constant_size = 2;

   struct radv_pipeline cs_pipeline;
   memset(&cs_pipeline, 0, sizeof(cs_pipeline));
   cs_pipeline.type = RADV_PIPELINE_COMPUTE;
   cs_pipeline.shaders[MESA_SHADER_COMPUTE] = &cs;

   struct radv_indirect_command_layout cs_layout;
   memset(&cs_layout, 0, sizeof(cs_layout));
   cs_layout.vk.dgc_info = BITFIELD_BIT(MESA_VK_DGC_DISPATCH) | BITFIELD_BIT(MESA_VK_DGC_PC);

   VkGeneratedCommandsPipelineInfoEXT cs_pipeline_info = {
      .sType = VK_STRUCTURE_TYPE_GENERATED_COMMANDS_PIPELINE_INFO_EXT,
      .pipeline = radv_pipeline_to_handle(&cs_pipeline),
   };

   struct radv_dgc_pc_layout_info cs_pc_info;
   radv_dgc_get_pc_layout_info(&cs_layout, NULL, &cs_pipeline_info, NULL, &cs_pc_info);
   CHECK(cs_pc_info.need_upload == true);
   CHECK(cs_pc_info.size == 4);

   printf("ok  test_pc_layout_info_alignment\n");
}

/* The dwords of the push data of a D3D12 root signature of 128 DWORDs. */
#define ROOT_SIGNATURE_DWORDS 128

/* Counts the token stores of dgc_alloc_push_constant for a push constant size in dwords, and records the push dwords
 * that they write.
 */
static unsigned
count_dgc_token_stores(const struct radv_indirect_command_layout *layout, uint8_t push_constant_size_dw,
                       BITSET_WORD *written_dws)
{
   const nir_shader_compiler_options nir_options = {0};
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &nir_options, "dgc_pc_guard_test");

   nir_variable *upload_offset = nir_variable_create(b.shader, nir_var_shader_temp, glsl_uint_type(), "upload_offset");
   nir_store_var(&b, upload_offset, nir_imm_int(&b, 0), 0x1);

   struct dgc_cmdbuf cs = {
      .layout = layout,
      .b = &b,
      .va = nir_imm_int64(&b, 0x20000000ull),
      .upload_offset = upload_offset,
   };

   struct dgc_pc_params params = {
      .offset = nir_imm_int(&b, 0),
      .const_offset = nir_imm_int(&b, MESA_VULKAN_SHADER_STAGES * 12),
   };

   nir_def *stream_addr = nir_imm_int64(&b, 0x30000000ull);
   nir_def *sequence_id = nir_imm_int(&b, 7);

   dgc_alloc_push_constant(&cs, stream_addr, sequence_id, &params);
   nir_validate_shader(b.shader, "dgc_alloc_push_constant raw");

   /* Specialize the push_constant_size byte in radv_dgc_params so constant folding + dead CF
    * resolves the exact guarded stores that execute for push_constant_size_dw. */
   const unsigned pc_size_off = offsetof(struct radv_dgc_params, push_constant_size);
   const unsigned pc_size_base = pc_size_off & ~3u;
   const unsigned pc_size_shift = (pc_size_off & 3u) * 8u;
   const uint32_t packed_word = (uint32_t)push_constant_size_dw << pc_size_shift;

   nir_function_impl *impl = nir_shader_get_entrypoint(b.shader);
   nir_foreach_block (block, impl) {
      nir_foreach_instr_safe (instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_load_push_constant && nir_intrinsic_base(intr) == pc_size_base) {
            b.cursor = nir_before_instr(instr);
            nir_def_replace(&intr->def, nir_imm_int(&b, packed_word));
         }
      }
   }

   /* Lower variables to SSA and fold constants + dead branches, leaving only active stores. */
   nir_lower_global_vars_to_local(b.shader);
   nir_lower_vars_to_ssa(b.shader);
   bool progress;
   do {
      progress = false;
      progress |= nir_opt_copy_prop(b.shader);
      progress |= nir_opt_constant_folding(b.shader);
      progress |= nir_opt_dead_cf(b.shader);
      progress |= nir_opt_dce(b.shader);
   } while (progress);
   nir_validate_shader(b.shader, "dgc_alloc_push_constant folded");

   /* Count global stores outside the cmdbuf copy loop (i.e. from the DGC token section). */
   unsigned token_stores = 0;
   memset(written_dws, 0, BITSET_WORDS(ROOT_SIGNATURE_DWORDS) * sizeof(BITSET_WORD));
   foreach_list_typed (nir_cf_node, node, node, &impl->body) {
      if (node->type == nir_cf_node_loop)
         continue;
      if (node->type != nir_cf_node_block)
         continue;
      nir_block *block = nir_cf_node_as_block(node);
      nir_foreach_instr (instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_store_global)
            continue;
         token_stores++;
         nir_scalar addr_s = nir_get_scalar(intr->src[1].ssa, 0);
         CHECK(nir_scalar_is_const(addr_s));
         if (nir_scalar_is_const(addr_s)) {
            uint64_t addr = nir_scalar_as_uint(addr_s);
            CHECK(addr >= 0x20000000ull);
            uint64_t byte_off = addr - 0x20000000ull;
            CHECK((byte_off % 4) == 0);
            uint64_t dw = byte_off / 4;
            CHECK(dw < ROOT_SIGNATURE_DWORDS);
            if (dw < ROOT_SIGNATURE_DWORDS)
               BITSET_SET(written_dws, dw);
         }
      }
   }

   ralloc_free(b.shader);
   return token_stores;
}

static unsigned
count_dgc_token_stores_for_pc_size(uint64_t pc_mask, uint64_t seq_idx_mask, uint8_t push_constant_size_dw,
                                   uint64_t *written_dw_mask)
{
   struct radv_indirect_command_layout layout;
   memset(&layout, 0, sizeof(layout));
   for (unsigned i = 0; i < 64; i++) {
      if (pc_mask & BITFIELD64_BIT(i))
         BITSET_SET(layout.push_constant_mask, i);
      if (seq_idx_mask & BITFIELD64_BIT(i))
         BITSET_SET(layout.sequence_index_mask, i);
   }
   for (unsigned i = 0; i < RADV_DGC_PUSH_DWORDS; i++)
      layout.push_constant_offsets[i] = i * 4;

   BITSET_DECLARE(written, ROOT_SIGNATURE_DWORDS);
   const unsigned stores = count_dgc_token_stores(&layout, push_constant_size_dw, written);
   *written_dw_mask = (uint64_t)written[0] | (uint64_t)written[1] << 32;
   return stores;
}

static void
test_dgc_alloc_push_constant_bounds_guard(void)
{
   /* Layout updates dwords {0, 1, 2, 5, 7}, with dword 5 as sequence_index. */
   const uint64_t mask = (1ull << 0) | (1ull << 1) | (1ull << 2) | (1ull << 5) | (1ull << 7);
   const uint64_t seq_mask = (1ull << 5);
   uint64_t written = 0;

   /* RT shaders read 0 push constants despite rt_prolog setting need_upload = true: 0 stores. */
   CHECK(count_dgc_token_stores_for_pc_size(mask, seq_mask, 0, &written) == 0);
   CHECK(written == 0);

   /* RT shaders read 1 dword (4 bytes): only dword 0 is stored. */
   CHECK(count_dgc_token_stores_for_pc_size(mask, seq_mask, 1, &written) == 1);
   CHECK(written == (1ull << 0));

   /* RT shaders read 3 dwords (12 bytes): dwords 0, 1, 2 stored; dwords 5, 7 skipped. */
   CHECK(count_dgc_token_stores_for_pc_size(mask, seq_mask, 3, &written) == 3);
   CHECK(written == ((1ull << 0) | (1ull << 1) | (1ull << 2)));

   /* RT shaders read 6 dwords (24 bytes): dwords 0, 1, 2, 5 (sequence_index) stored; dword 7 skipped. */
   CHECK(count_dgc_token_stores_for_pc_size(mask, seq_mask, 6, &written) == 4);
   CHECK(written == ((1ull << 0) | (1ull << 1) | (1ull << 2) | (1ull << 5)));

   /* RT shaders read 8 dwords (32 bytes): all 5 masked dwords stored. */
   CHECK(count_dgc_token_stores_for_pc_size(mask, seq_mask, 8, &written) == 5);
   CHECK(written == mask);

   printf("ok  test_dgc_alloc_push_constant_bounds_guard\n");
}

static void
test_prepare_dgc_rt_min_upload_size(void)
{
   const enum amd_gfx_level levels[] = { GFX10, GFX10_3, GFX11, GFX12, GFX13 };

   for (unsigned l = 0; l < ARRAY_SIZE(levels); l++) {
      struct radv_physical_device pdev;
      memset(&pdev, 0, sizeof(pdev));
      pdev.info.gfx_level = levels[l];

      struct radv_device device;
      memset(&device, 0, sizeof(device));
      device.vk.physical = &pdev.vk;

      struct radv_cmd_buffer cmd_buffer;
      memset(&cmd_buffer, 0, sizeof(cmd_buffer));
      cmd_buffer.vk.base.device = &device.vk;

      struct radv_shader prolog;
      init_shader_locs(&prolog, R_00B900_COMPUTE_USER_DATA_0);
      prolog.info.wave_size = 32;
      prolog.info.user_sgprs_locs.shader_data[AC_UD_CS_GRID_SIZE].sgpr_idx = 4;
      prolog.info.user_sgprs_locs.shader_data[AC_UD_CS_SBT_DESCRIPTORS].sgpr_idx = 8;
      prolog.info.user_sgprs_locs.shader_data[AC_UD_CS_RAY_LAUNCH_SIZE_ADDR].sgpr_idx = 10;

      struct radv_ray_tracing_pipeline rt_pipeline;
      memset(&rt_pipeline, 0, sizeof(rt_pipeline));
      rt_pipeline.base.base.type = RADV_PIPELINE_RAY_TRACING;
      rt_pipeline.prolog = &prolog;

      VkGeneratedCommandsPipelineInfoEXT pipeline_info = {
         .sType = VK_STRUCTURE_TYPE_GENERATED_COMMANDS_PIPELINE_INFO_EXT,
         .pipeline = radv_pipeline_to_handle(&rt_pipeline.base.base),
      };
      VkGeneratedCommandsInfoEXT dgc_info = {
         .sType = VK_STRUCTURE_TYPE_GENERATED_COMMANDS_INFO_EXT,
         .pNext = &pipeline_info,
      };

      const struct {
         unsigned in_size;
         unsigned expected_size;
      } size_cases[] = {
         { 0, 16 },
         { 4, 16 },
         { 15, 16 },
         { 16, 16 },
         { 192, 192 },
      };

      for (unsigned c = 0; c < ARRAY_SIZE(size_cases); c++) {
         unsigned upload_size = size_cases[c].in_size;
         uint64_t out_va = 0;
         void *upload_data = NULL;
         struct radv_dgc_params params;
         memset(&params, 0, sizeof(params));

         g_upload_alloc_calls = 0;
         g_last_upload_size = 0;
         g_last_upload_align = 0;

         radv_prepare_dgc_rt(&cmd_buffer, &dgc_info, &upload_size, &out_va, &upload_data, &params);

         CHECK(g_upload_alloc_calls == 1);
         CHECK(g_last_upload_size == size_cases[c].expected_size);
         CHECK(g_last_upload_align == 4);
         CHECK(upload_size == size_cases[c].expected_size);
         CHECK(out_va == 0x10000000ull);
         CHECK(upload_data == g_upload_scratch);
         CHECK(params.wave32 == 1);
         CHECK(params.grid_base_sgpr == radv_get_user_sgpr(&prolog, AC_UD_CS_GRID_SIZE));
         CHECK(params.cs_sbt_descriptors == radv_get_user_sgpr(&prolog, AC_UD_CS_SBT_DESCRIPTORS));
         CHECK(params.cs_ray_launch_size_addr == radv_get_user_sgpr(&prolog, AC_UD_CS_RAY_LAUNCH_SIZE_ADDR));
      }
   }

   printf("ok  test_prepare_dgc_rt_min_upload_size (GFX10/10.3/11/12/13)\n");
}

/* A layout whose tokens write the push data of a root signature of 128 DWORDs past the push constants: a push data
 * token at bytes 384 to 391 (dwords 96 and 97, values at bytes 8 and 12 of the sequence), one at bytes 0 to 3
 * (dword 0, value at byte 0) and the sequence index at bytes 504 to 507 (dword 126). The dwords 32, 33 and 62 are
 * the dwords that 96, 97 and 126 become in a map of 64 bits.
 */
static void
init_root_signature_layout(struct radv_indirect_command_layout *layout,
                           struct vk_indirect_command_push_constant_layout *pcs)
{
   memset(layout, 0, sizeof(*layout));
   pcs[0] = (struct vk_indirect_command_push_constant_layout){.dst_offset_B = 384, .src_offset_B = 8, .size_B = 8};
   pcs[1] = (struct vk_indirect_command_push_constant_layout){.dst_offset_B = 0, .src_offset_B = 0, .size_B = 4};
   layout->vk.n_pc_layouts = 2;
   layout->vk.pc_layouts = pcs;
   layout->vk.dgc_info = BITFIELD_BIT(MESA_VK_DGC_PC) | BITFIELD_BIT(MESA_VK_DGC_SI);
   layout->vk.si_layout.dst_offset_B = 504;
   layout->vk.si_layout.size_B = 4;
   radv_dgc_init_push_map(layout);
}

static bool
push_map_has(const BITSET_WORD *map, unsigned dw)
{
   return dw < RADV_DGC_PUSH_DWORDS && BITSET_TEST(map, dw);
}

static void
test_dgc_push_map_past_push_constants(void)
{
   CHECK(RADV_DGC_PUSH_DWORDS >= ROOT_SIGNATURE_DWORDS);

   struct radv_indirect_command_layout layout;
   struct vk_indirect_command_push_constant_layout pcs[2];
   init_root_signature_layout(&layout, pcs);

   CHECK(push_map_has(layout.push_constant_mask, 0));
   CHECK(push_map_has(layout.push_constant_mask, 96));
   CHECK(push_map_has(layout.push_constant_mask, 97));
   CHECK(push_map_has(layout.push_constant_mask, 126));
   CHECK(!push_map_has(layout.push_constant_mask, 32));
   CHECK(!push_map_has(layout.push_constant_mask, 33));
   CHECK(!push_map_has(layout.push_constant_mask, 62));
   CHECK(!push_map_has(layout.push_constant_mask, 98));
   CHECK(push_map_has(layout.sequence_index_mask, 126));
   CHECK(!push_map_has(layout.sequence_index_mask, 62));
   CHECK(!push_map_has(layout.sequence_index_mask, 96));
   if (RADV_DGC_PUSH_DWORDS >= ROOT_SIGNATURE_DWORDS) {
      CHECK(layout.push_constant_offsets[96] == 8);
      CHECK(layout.push_constant_offsets[97] == 12);
   }
   CHECK(layout.push_constant_offsets[32] == 0);

   /* Only dword 0 can be an inline push constant: the inline SGPR writes and their command size count it alone. */
   CHECK(radv_dgc_push_map_inline(layout.push_constant_mask) == BITFIELD64_BIT(0));

   printf("ok  test_dgc_push_map_past_push_constants\n");
}

/* The value of dgc_push_map_test for a constant dword, folded. */
static bool
fold_push_map_test(const BITSET_WORD *map, unsigned dw)
{
   const nir_shader_compiler_options nir_options = {0};
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &nir_options, "dgc_push_map_test");
   nir_store_global(&b, nir_b2i32(&b, dgc_push_map_test(&b, map, nir_imm_int(&b, dw))), nir_imm_int64(&b, 0x1000),
                    .align_mul = 4);

   bool progress;
   do {
      progress = false;
      progress |= nir_opt_constant_folding(b.shader);
      progress |= nir_opt_dce(b.shader);
   } while (progress);

   bool value = false;
   nir_foreach_block (block, nir_shader_get_entrypoint(b.shader)) {
      nir_foreach_instr (instr, block) {
         if (instr->type != nir_instr_type_intrinsic ||
             nir_instr_as_intrinsic(instr)->intrinsic != nir_intrinsic_store_global)
            continue;
         nir_src *src = &nir_instr_as_intrinsic(instr)->src[0];
         CHECK(nir_src_is_const(*src));
         value = nir_src_is_const(*src) && nir_src_as_uint(*src) != 0;
      }
   }
   ralloc_free(b.shader);
   return value;
}

static void
test_dgc_push_data_copy_and_tokens(void)
{
   struct radv_indirect_command_layout layout;
   struct vk_indirect_command_push_constant_layout pcs[2];
   init_root_signature_layout(&layout, pcs);

   /* The copy of the command buffer's push data skips exactly the dwords that a token writes. */
   CHECK(fold_push_map_test(layout.push_constant_mask, 0));
   CHECK(fold_push_map_test(layout.push_constant_mask, 96));
   CHECK(fold_push_map_test(layout.push_constant_mask, 97));
   CHECK(fold_push_map_test(layout.push_constant_mask, 126));
   CHECK(!fold_push_map_test(layout.push_constant_mask, 1));
   CHECK(!fold_push_map_test(layout.push_constant_mask, 32));
   CHECK(!fold_push_map_test(layout.push_constant_mask, 33));
   CHECK(!fold_push_map_test(layout.push_constant_mask, 62));
   CHECK(!fold_push_map_test(layout.push_constant_mask, 64));
   CHECK(!fold_push_map_test(layout.push_constant_mask, 95));
   CHECK(!fold_push_map_test(layout.push_constant_mask, 127));

   /* A shader that reads all 128 dwords: the tokens write dwords 0, 96, 97 and 126 of the upload. */
   BITSET_DECLARE(written, ROOT_SIGNATURE_DWORDS);
   CHECK(count_dgc_token_stores(&layout, ROOT_SIGNATURE_DWORDS, written) == 4);
   CHECK(BITSET_TEST(written, 0) && BITSET_TEST(written, 96) && BITSET_TEST(written, 97) &&
         BITSET_TEST(written, 126));
   CHECK(!BITSET_TEST(written, 32) && !BITSET_TEST(written, 33) && !BITSET_TEST(written, 62));

   /* A shader that reads 100 dwords: the sequence index at dword 126 is past its upload. */
   CHECK(count_dgc_token_stores(&layout, 100, written) == 3);
   CHECK(BITSET_TEST(written, 96) && !BITSET_TEST(written, 126));

   printf("ok  test_dgc_push_data_copy_and_tokens\n");
}

int
main(void)
{
   printf("push map %u dwords, struct radv_indirect_command_layout %zu bytes\n", RADV_DGC_PUSH_DWORDS,
          sizeof(struct radv_indirect_command_layout));
   test_pc_layout_info_alignment();
   test_dgc_alloc_push_constant_bounds_guard();
   test_dgc_push_map_past_push_constants();
   test_dgc_push_data_copy_and_tokens();
   test_prepare_dgc_rt_min_upload_size();

   printf("radv_dgc_rt_test: checks=%u, failures=%u\n", checks, failures);
   return failures ? 1 : 0;
}
