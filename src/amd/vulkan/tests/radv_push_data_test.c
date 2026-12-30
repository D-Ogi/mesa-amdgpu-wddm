/* Copyright (c) 2026 D-Ogi */
/* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 */
/* Host tests of the push data of descriptor heap pipelines past the push constants. A D3D12 driver must accept root
 * signatures of up to 128 DWORDs, and a D3D12 implementation on descriptor heaps keeps the root arguments in push
 * data, so shaders read push data at bytes 256 to 511:
 * 1. vkCmdPushDataEXT keeps the bytes that it writes there in the command buffer.
 * 2. A shader whose mappings read push data there (a uniform buffer at a fixed push data offset, an unsized array
 *    that can reach the end of the push data, a push address in the last 8 bytes) is lowered with the heap lowering
 *    of the driver. Each push data load of the lowered shader stays in the push space of the command buffer, and the
 *    unsized array covers the push data up to byte 511. The push constant info of the shader sizes the upload of
 *    each draw to every byte that the shader reads, and the descriptor lowering reads the bytes past the inline
 *    dwords through the push constant pointer.
 */
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "nir.h"
#include "nir_builder.h"
#include "radv_cmd_buffer.h"
#include "radv_entrypoints.h"
#include "radv_nir.h"
#include "radv_shader.h"
#include "radv_shader_args.h"
#include "radv_shader_info.h"
#include "vk_nir_lower_descriptor_heaps.h"

/* The bytes of push data of a D3D12 root signature of 128 DWORDs. */
#define ROOT_SIGNATURE_BYTES (128 * 4)

#define PUSH_SPACE_BYTES sizeof(((struct radv_cmd_buffer *)0)->push_constants)

static const nir_shader_compiler_options test_nir_options = {0};
static unsigned checks, failures;

#define CHECK(cond)                                                                                                    \
   do {                                                                                                                \
      checks++;                                                                                                        \
      if (!(cond)) {                                                                                                   \
         failures++;                                                                                                   \
         fprintf(stderr, "FAIL %s:%u: %s\n", __func__, __LINE__, #cond);                                              \
      }                                                                                                                \
   } while (0)

static void
test_push_data_command(void)
{
   /* The push space must hold the root signature before a write to its end is valid. */
   CHECK(PUSH_SPACE_BYTES >= ROOT_SIGNATURE_BYTES);
   if (PUSH_SPACE_BYTES < ROOT_SIGNATURE_BYTES)
      return;

   struct radv_cmd_buffer *cmd = calloc(1, sizeof(*cmd));
   cmd->vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
   uint8_t data[64];
   for (unsigned i = 0; i < sizeof(data); i++)
      data[i] = 0xa0 + i;

   const VkPushDataInfoEXT info = {
      .sType = VK_STRUCTURE_TYPE_PUSH_DATA_INFO_EXT,
      .offset = ROOT_SIGNATURE_BYTES - sizeof(data),
      .data = {.address = data, .size = sizeof(data)},
   };
   radv_CmdPushDataEXT(radv_cmd_buffer_to_handle(cmd), &info);

   CHECK(memcmp(cmd->push_constants + info.offset, data, sizeof(data)) == 0);
   CHECK(cmd->push_constant_stages & VK_SHADER_STAGE_COMPUTE_BIT);
   free(cmd);

   printf("ok  test_push_data_command\n");
}

/* The member of the buffer block {member} of the descriptor at set 0, binding: a uniform buffer or a read-only storage
 * buffer.
 */
static nir_deref_instr *
build_block_member(nir_builder *b, uint32_t binding, bool uniform, const struct glsl_type *member)
{
   glsl_struct_field field = {
      .type = member,
      .name = "member",
      .location = -1,
      .offset = 0,
   };
   const struct glsl_type *block = glsl_struct_type(&field, 1, "B", false);
   const nir_descriptor_type desc_type =
      uniform ? nir_descriptor_type_uniform_buffer : nir_descriptor_type_storage_buffer;

   nir_def *index = nir_vulkan_resource_index(
      b, 3, 32, nir_imm_int(b, 0), .desc_set = 0, .binding = binding, .desc_type = desc_type,
      .resource_type = uniform ? nir_resource_type_uniform_buffer : nir_resource_type_read_only_storage_buffer);
   nir_def *desc = nir_load_vulkan_descriptor(b, 3, 32, index, .desc_type = desc_type);
   nir_deref_instr *cast = nir_build_deref_cast(b, desc, uniform ? nir_var_mem_ubo : nir_var_mem_ssbo, block, 0);
   return nir_build_deref_struct(b, cast, 0);
}

static void
store_result(nir_builder *b, unsigned slot, nir_def *value)
{
   nir_store_global(b, value, nir_imm_int64(b, 0x1000 + slot * 16), .align_mul = 4);
}

/* binding 0: uniform buffer {uvec4 v[2];} in push data at byte 448, the shader reads v[1] (bytes 464 to 479).
 * binding 1: uniform buffer {uint a[];} in push data at byte 256, the shader reads a[local invocation index].
 * binding 2: storage buffer at the push address in bytes 504 to 511.
 */
#define BLOCK_OFFSET   448
#define ARRAY_OFFSET   256
#define ADDRESS_OFFSET 504

static nir_shader *
build_root_signature_shader(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &test_nir_options, "root_arguments");
   b.shader->info.workgroup_size[0] = 64;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.min_subgroup_size = 64;
   b.shader->info.max_subgroup_size = 64;

   nir_deref_instr *block = build_block_member(&b, 0, true, glsl_array_type(glsl_uvec4_type(), 2, 16));
   store_result(&b, 0, nir_load_deref(&b, nir_build_deref_array_imm(&b, block, 1)));

   nir_deref_instr *array = build_block_member(&b, 1, true, glsl_array_type(glsl_uint_type(), 0, 4));
   store_result(&b, 1, nir_load_deref(&b, nir_build_deref_array(&b, array, nir_load_local_invocation_index(&b))));

   nir_deref_instr *buffer = build_block_member(&b, 2, false, glsl_array_type(glsl_uint_type(), 0, 4));
   store_result(&b, 2, nir_load_deref(&b, nir_build_deref_array_imm(&b, buffer, 3)));

   return b.shader;
}

static void
test_root_signature_shader(void)
{
   const VkDescriptorSetAndBindingMappingEXT entries[] = {
      {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_AND_BINDING_MAPPING_EXT,
         .descriptorSet = 0,
         .firstBinding = 0,
         .bindingCount = 1,
         .resourceMask = VK_SPIRV_RESOURCE_TYPE_ALL_EXT,
         .source = VK_DESCRIPTOR_MAPPING_SOURCE_PUSH_DATA_EXT,
         .sourceData.pushDataOffset = BLOCK_OFFSET,
      },
      {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_AND_BINDING_MAPPING_EXT,
         .descriptorSet = 0,
         .firstBinding = 1,
         .bindingCount = 1,
         .resourceMask = VK_SPIRV_RESOURCE_TYPE_ALL_EXT,
         .source = VK_DESCRIPTOR_MAPPING_SOURCE_PUSH_DATA_EXT,
         .sourceData.pushDataOffset = ARRAY_OFFSET,
      },
      {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_AND_BINDING_MAPPING_EXT,
         .descriptorSet = 0,
         .firstBinding = 2,
         .bindingCount = 1,
         .resourceMask = VK_SPIRV_RESOURCE_TYPE_ALL_EXT,
         .source = VK_DESCRIPTOR_MAPPING_SOURCE_PUSH_ADDRESS_EXT,
         .sourceData.pushAddressOffset = ADDRESS_OFFSET,
      },
   };
   const VkShaderDescriptorSetAndBindingMappingInfoEXT mapping = {
      .sType = VK_STRUCTURE_TYPE_SHADER_DESCRIPTOR_SET_AND_BINDING_MAPPING_INFO_EXT,
      .mappingCount = ARRAY_SIZE(entries),
      .pMappings = entries,
   };

   nir_shader *shader = build_root_signature_shader();
   struct vk_sampler_state_array embedded = {0};
   CHECK(radv_shader_lower_descriptor_heaps(shader, &mapping, &embedded));
   vk_sampler_state_array_finish(&embedded);
   /* The lowering adds the offset in the block to the push data offset of the mapping. The driver folds the sum
    * (radv_optimize_nir) before it reads the offsets of the loads.
    */
   nir_opt_constant_folding(shader);

   /* Every push data load of the lowered shader: the end of the bytes that it can read. */
   unsigned loads = 0, block_end = 0, array_end = 0, address_end = 0;
   nir_foreach_function_impl (impl, shader) {
      nir_foreach_block (block, impl) {
         nir_foreach_instr (instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intrin = nir_instr_as_intrinsic(instr);
            if (intrin->intrinsic != nir_intrinsic_load_push_constant)
               continue;
            loads++;
            const unsigned base = nir_intrinsic_base(intrin);
            if (!nir_src_is_const(intrin->src[0])) {
               array_end = base + nir_intrinsic_range(intrin);
               continue;
            }
            const unsigned offset = base + nir_src_as_uint(intrin->src[0]);
            const unsigned end = offset + intrin->def.num_components * intrin->def.bit_size / 8;
            if (offset == ADDRESS_OFFSET)
               address_end = end;
            else
               block_end = end;
         }
      }
   }
   CHECK(loads == 3);
   CHECK(block_end == BLOCK_OFFSET + 32);
   CHECK(address_end == ADDRESS_OFFSET + 8);
   /* The unsized array can reach the last byte of the root signature. */
   CHECK(array_end >= ROOT_SIGNATURE_BYTES);
   CHECK(block_end <= PUSH_SPACE_BYTES);
   CHECK(address_end <= PUSH_SPACE_BYTES);
   CHECK(array_end <= PUSH_SPACE_BYTES);

   /* The upload of each draw: radv_upload_push_constants copies push_constant_size bytes of the push space. */
   struct ac_compiler_info ac = {.gfx_level = GFX10_3};
   struct radv_compiler_info compiler_info = {.ac = &ac};
   const struct radv_shader_layout layout = {.mapping = &mapping};
   const struct radv_shader_stage_key stage_key = {.descriptor_heap = true};
   struct radv_shader_stage stage = {.stage = MESA_SHADER_COMPUTE, .layout = layout};
   radv_nir_shader_info_init(MESA_SHADER_COMPUTE, MESA_SHADER_NONE, &stage.info);
   radv_nir_shader_info_pass(&compiler_info, shader, &layout, &stage_key, NULL, false, &stage.info);
   CHECK(stage.info.loads_push_constants);
   CHECK(stage.info.push_constant_size >= ROOT_SIGNATURE_BYTES);
   CHECK(stage.info.push_constant_size <= PUSH_SPACE_BYTES);
   CHECK(!stage.info.can_inline_all_push_constants);
   CHECK(stage.info.inline_push_constant_mask == 0);

   /* The descriptor lowering with the push constant pointer as the first argument and no inline push constant: the
    * three loads read the upload through the pointer.
    */
   stage.info.stage = MESA_SHADER_COMPUTE;
   stage.args.ac.push_constants.used = true;
   stage.args.ac.push_constants.arg_index = 0;
   stage.info.user_sgprs_locs.shader_data[AC_UD_INDIRECT_DESCRIPTORS].sgpr_idx = 1;
   stage.args.descriptors[0].used = true;
   stage.args.descriptors[0].arg_index = 1;
   stage.args.cs_state.used = true;
   stage.args.cs_state.arg_index = 2;
   radv_nir_lower_descriptors(shader, &compiler_info, &stage);

   unsigned push_loads = 0, pointer_reads = 0, global_loads = 0;
   nir_foreach_function_impl (impl, shader) {
      nir_foreach_block (block, impl) {
         nir_foreach_instr (instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intrin = nir_instr_as_intrinsic(instr);
            push_loads += intrin->intrinsic == nir_intrinsic_load_push_constant;
            pointer_reads += intrin->intrinsic == nir_intrinsic_load_scalar_arg_amd && nir_intrinsic_base(intrin) == 0;
            global_loads += intrin->intrinsic == nir_intrinsic_load_global;
         }
      }
   }
   CHECK(push_loads == 0);
   CHECK(pointer_reads >= 1);
   CHECK(global_loads >= 3);

   ralloc_free(shader);
   printf("ok  test_root_signature_shader\n");
}

int
main(void)
{
   glsl_type_singleton_init_or_ref();
   printf("push space %zu bytes, struct radv_cmd_buffer %zu bytes\n", PUSH_SPACE_BYTES, sizeof(struct radv_cmd_buffer));
   test_push_data_command();
   test_root_signature_shader();
   glsl_type_singleton_decref();

   printf("radv_push_data_test: %u checks, %u failures\n", checks, failures);
   return failures ? 1 : 0;
}
