/* Copyright (c) 2026 D-Ogi */
/* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 */
/* Host tests of the refusal of shaders that name a descriptor which the layout does not have
 * (radv_nir_check_descriptor_bindings, called by radv_shader_spirv_to_nir before any pass reads a set layout):
 * 1. A buffer length query (OpArrayLength) on a storage buffer that a push address maps on a descriptor heap
 *    pipeline: vk_nir_lower_descriptor_heaps leaves it as a descriptor set access, and heap pipelines have no set
 *    layouts. The shader is refused with VK_ERROR_VALIDATION_FAILED. The same shader with a load in place of the
 *    query is lowered completely and passes.
 * 2. Every kind of descriptor that the descriptor lowering looks up: buffers (vulkan_resource_index), storage
 *    images (image derefs), textures and samplers (texture instruction derefs), with a missing set layout, a set
 *    index past MAX_SETS and a binding past the set layout's bindings. Each shader passes with a layout that has
 *    its descriptors.
 * A shader that passes the check is lowered with radv_nir_lower_descriptors, as the driver does next: the check
 * must not pass a shader that the lowering cannot take.
 */
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "nir.h"
#include "nir_builder.h"
#include "radv_descriptor_set.h"
#include "radv_nir.h"
#include "radv_physical_device.h"
#include "radv_shader.h"
#include "radv_shader_args.h"
#include "vk_nir_lower_descriptor_heaps.h"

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

/* A set layout with binding_count storage buffer bindings of one descriptor each. */
static struct radv_descriptor_set_layout *
make_set_layout(uint32_t binding_count)
{
   struct radv_descriptor_set_layout *layout =
      calloc(1, sizeof(*layout) + binding_count * sizeof(struct radv_descriptor_set_binding_layout));
   layout->binding_count = binding_count;
   for (uint32_t i = 0; i < binding_count; i++) {
      layout->binding[i].type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      layout->binding[i].array_size = 1;
      layout->binding[i].offset = i * 16;
      layout->binding[i].size = 16;
   }
   layout->size = binding_count * 16;
   return layout;
}

static unsigned
count_resource_indices(nir_shader *shader)
{
   unsigned count = 0;
   nir_foreach_function_impl (impl, shader) {
      nir_foreach_block (block, impl) {
         nir_foreach_instr (instr, block) {
            if (instr->type == nir_instr_type_intrinsic &&
                nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_vulkan_resource_index)
               count++;
         }
      }
   }
   return count;
}

/* What the driver does with the descriptors of a shader: refuse it (radv_shader_spirv_to_nir), or lower them
 * (radv_postprocess_nir). Returns the result of the pipeline creation and the descriptor that refused it.
 */
static VkResult
compile_descriptors(nir_shader *shader, const struct radv_shader_layout *layout, uint32_t *set, uint32_t *binding)
{
   *set = *binding = UINT32_MAX;
   if (!radv_nir_check_descriptor_bindings(shader, layout, set, binding))
      return VK_ERROR_VALIDATION_FAILED;

   struct ac_compiler_info ac = {.gfx_level = GFX10_3};
   struct radv_compiler_info compiler_info = {.ac = &ac};
   struct radv_shader_stage stage = {.stage = shader->info.stage, .layout = *layout};
   stage.info.stage = shader->info.stage;
   /* Descriptor set addresses from the indirect table, whose address is the first descriptor argument. */
   stage.info.user_sgprs_locs.shader_data[AC_UD_INDIRECT_DESCRIPTORS].sgpr_idx = 0;
   stage.args.descriptors[0].used = true;
   stage.args.descriptors[0].arg_index = 0;
   /* The sampler lowering of compute shaders reads whether the queue is a compute queue. */
   stage.args.cs_state.used = true;
   stage.args.cs_state.arg_index = 1;

   radv_nir_lower_descriptors(shader, &compiler_info, &stage);
   return VK_SUCCESS;
}

/* The member data of a storage buffer {uint data[];} through the descriptor access that spirv_to_nir makes for it,
 * in the buffer address format of RADV (nir_address_format_vec2_index_32bit_offset, three components).
 */
static nir_deref_instr *
build_buffer_access(nir_builder *b, uint32_t set, uint32_t binding)
{
   glsl_struct_field field = {
      .type = glsl_array_type(glsl_uint_type(), 0, 4),
      .name = "data",
      .location = -1,
      .offset = 0,
   };
   const struct glsl_type *block = glsl_struct_type(&field, 1, "B", false);

   nir_def *index = nir_vulkan_resource_index(b, 3, 32, nir_imm_int(b, 0), .desc_set = set, .binding = binding,
                                              .desc_type = nir_descriptor_type_storage_buffer,
                                              .resource_type = nir_resource_type_read_write_storage_buffer);
   nir_def *desc = nir_load_vulkan_descriptor(b, 3, 32, index, .desc_type = nir_descriptor_type_storage_buffer);
   nir_deref_instr *cast = nir_build_deref_cast(b, desc, nir_var_mem_ssbo, block, 0);
   return nir_build_deref_struct(b, cast, 0);
}

static void
store_result(nir_builder *b, nir_def *value)
{
   nir_store_global(b, value, nir_imm_int64(b, 0x1000), .align_mul = 4);
}

static VkResult
lower_heaps_and_compile(nir_shader *shader, uint32_t *set, uint32_t *binding)
{
   VkDescriptorSetAndBindingMappingEXT entry = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_AND_BINDING_MAPPING_EXT,
      .descriptorSet = 0,
      .firstBinding = 1,
      .bindingCount = 1,
      .resourceMask = VK_SPIRV_RESOURCE_TYPE_ALL_EXT,
      .source = VK_DESCRIPTOR_MAPPING_SOURCE_PUSH_ADDRESS_EXT,
      .sourceData.pushAddressOffset = 16,
   };
   const VkShaderDescriptorSetAndBindingMappingInfoEXT mapping = {
      .sType = VK_STRUCTURE_TYPE_SHADER_DESCRIPTOR_SET_AND_BINDING_MAPPING_INFO_EXT,
      .mappingCount = 1,
      .pMappings = &entry,
   };
   const vk_nir_lower_descriptor_heaps_options options = {
      .max_push_data_size = 256,
      .lower_shader_record_index_to_non_uniform = true,
   };

   /* As radv_shader_spirv_to_nir does for a heap pipeline. */
   struct vk_sampler_state_array embedded = {0};
   if (vk_nir_lower_descriptor_heaps(shader, &mapping, &options, &embedded))
      nir_opt_dce(shader);
   vk_sampler_state_array_finish(&embedded);

   /* A heap pipeline has no pipeline layout. */
   const struct radv_shader_layout layout = {.mapping = &mapping};
   return compile_descriptors(shader, &layout, set, binding);
}

static void
test_heap_buffer_length_on_push_address(void)
{
   uint32_t set, binding;

   /* OpArrayLength on the buffer: not valid usage on an address mapping, and the heap lowering has no lowering
    * for it. */
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &test_nir_options, "heap_buffer_length");
   nir_deref_instr *data = build_buffer_access(&b, 0, 1);
   store_result(&b, nir_deref_buffer_array_length(&b, 32, &data->def, .access = 0));

   CHECK(lower_heaps_and_compile(b.shader, &set, &binding) == VK_ERROR_VALIDATION_FAILED);
   CHECK(set == 0 && binding == 1);
   CHECK(count_resource_indices(b.shader) == 1);
   ralloc_free(b.shader);

   /* Positive control: a load from the same buffer, which the heap lowering turns into a global load. */
   b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &test_nir_options, "heap_buffer_load");
   data = build_buffer_access(&b, 0, 1);
   store_result(&b, nir_load_deref(&b, nir_build_deref_array_imm(&b, data, 3)));

   CHECK(lower_heaps_and_compile(b.shader, &set, &binding) == VK_SUCCESS);
   CHECK(count_resource_indices(b.shader) == 0);
   ralloc_free(b.shader);

   printf("ok  test_heap_buffer_length_on_push_address\n");
}

static nir_shader *
buffer_shader(uint32_t set, uint32_t binding)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &test_nir_options, "buffer");
   nir_def *index = nir_vulkan_resource_index(&b, 3, 32, nir_imm_int(&b, 0), .desc_set = set, .binding = binding,
                                              .desc_type = nir_descriptor_type_storage_buffer,
                                              .resource_type = nir_resource_type_read_write_storage_buffer);
   nir_def *desc = nir_load_vulkan_descriptor(&b, 3, 32, index, .desc_type = nir_descriptor_type_storage_buffer);
   store_result(&b, nir_channel(&b, desc, 1));
   return b.shader;
}

static nir_shader *
image_shader(uint32_t set, uint32_t binding)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &test_nir_options, "image");
   const struct glsl_type *type = glsl_image_type(GLSL_SAMPLER_DIM_2D, false, GLSL_TYPE_FLOAT);
   nir_variable *var = nir_variable_create(b.shader, nir_var_image, glsl_array_type(type, 2, 0), "images");
   var->data.descriptor_set = set;
   var->data.binding = binding;

   nir_deref_instr *deref = nir_build_deref_array_imm(&b, nir_build_deref_var(&b, var), 1);
   nir_def *texel = nir_image_deref_load(&b, 4, 32, &deref->def, nir_imm_ivec4(&b, 1, 2, 0, 0), nir_undef(&b, 1, 32),
                                         nir_imm_int(&b, 0), .image_dim = GLSL_SAMPLER_DIM_2D,
                                         .dest_type = nir_type_float32);
   store_result(&b, nir_channel(&b, texel, 0));
   return b.shader;
}

static nir_shader *
texture_shader(uint32_t texture_set, uint32_t texture_binding, uint32_t sampler_set, uint32_t sampler_binding)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &test_nir_options, "texture");
   nir_variable *texture = nir_variable_create(
      b.shader, nir_var_uniform, glsl_texture_type(GLSL_SAMPLER_DIM_2D, false, GLSL_TYPE_FLOAT), "texture");
   texture->data.descriptor_set = texture_set;
   texture->data.binding = texture_binding;
   nir_variable *sampler = nir_variable_create(b.shader, nir_var_uniform, glsl_bare_sampler_type(), "sampler");
   sampler->data.descriptor_set = sampler_set;
   sampler->data.binding = sampler_binding;

   nir_tex_instr *tex = nir_tex_instr_create(b.shader, 4);
   tex->op = nir_texop_txl;
   tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
   tex->dest_type = nir_type_float32;
   tex->coord_components = 2;
   tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, nir_imm_vec2(&b, 0.25f, 0.75f));
   tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_float(&b, 0.0f));
   tex->src[2] = nir_tex_src_for_ssa(nir_tex_src_texture_deref, &nir_build_deref_var(&b, texture)->def);
   tex->src[3] = nir_tex_src_for_ssa(nir_tex_src_sampler_deref, &nir_build_deref_var(&b, sampler)->def);
   nir_def_init(&tex->instr, &tex->def, 4, 32);
   nir_builder_instr_insert(&b, &tex->instr);

   store_result(&b, nir_channel(&b, &tex->def, 0));
   return b.shader;
}

/* Compiles a shader against a layout of set_count sets, each with binding_count bindings (set_count 0: no layout),
 * and checks the result and the refused descriptor.
 */
static bool
compile_with_layout(nir_shader *shader, uint32_t set_count, uint32_t binding_count, VkResult expected,
                    uint32_t expected_set, uint32_t expected_binding)
{
   struct radv_shader_layout layout = {.num_sets = set_count};
   for (uint32_t i = 0; i < set_count; i++)
      layout.set[i].layout = make_set_layout(binding_count);

   uint32_t set, binding;
   const VkResult result = compile_descriptors(shader, &layout, &set, &binding);
   bool ok = result == expected;
   if (expected != VK_SUCCESS)
      ok = ok && set == expected_set && binding == expected_binding;
   else
      ok = ok && count_resource_indices(shader) == 0;
   if (!ok)
      fprintf(stderr, "  result %d (expected %d), descriptor set %u binding %u\n", result, expected, set, binding);

   for (uint32_t i = 0; i < set_count; i++)
      free(layout.set[i].layout);
   ralloc_free(shader);
   return ok;
}

static void
test_every_descriptor_kind(void)
{
   /* Buffers: no set layout, a set past MAX_SETS, a binding past the set layout. */
   CHECK(compile_with_layout(buffer_shader(1, 0), 1, 1, VK_ERROR_VALIDATION_FAILED, 1, 0));
   CHECK(compile_with_layout(buffer_shader(MAX_SETS + 8, 0), 2, 1, VK_ERROR_VALIDATION_FAILED, MAX_SETS + 8, 0));
   CHECK(compile_with_layout(buffer_shader(0, 5), 1, 2, VK_ERROR_VALIDATION_FAILED, 0, 5));
   CHECK(compile_with_layout(buffer_shader(1, 1), 2, 2, VK_SUCCESS, 0, 0));

   /* Storage images, an array of them included. */
   CHECK(compile_with_layout(image_shader(0, 3), 0, 0, VK_ERROR_VALIDATION_FAILED, 0, 3));
   CHECK(compile_with_layout(image_shader(0, 3), 1, 3, VK_ERROR_VALIDATION_FAILED, 0, 3));
   CHECK(compile_with_layout(image_shader(0, 3), 1, 4, VK_SUCCESS, 0, 0));

   /* Textures and samplers: each of the two derefs of one texture instruction. */
   CHECK(compile_with_layout(texture_shader(2, 0, 0, 0), 1, 1, VK_ERROR_VALIDATION_FAILED, 2, 0));
   CHECK(compile_with_layout(texture_shader(0, 0, 1, 4), 2, 2, VK_ERROR_VALIDATION_FAILED, 1, 4));
   CHECK(compile_with_layout(texture_shader(0, 1, 1, 0), 2, 2, VK_SUCCESS, 0, 0));

   printf("ok  test_every_descriptor_kind\n");
}

static void
test_stage_failure_result(void)
{
   struct radv_shader_stage stage = {0};
   CHECK(radv_shader_stage_failure(&stage, VK_ERROR_OUT_OF_HOST_MEMORY) == VK_ERROR_OUT_OF_HOST_MEMORY);
   stage.compile_result = VK_ERROR_VALIDATION_FAILED;
   CHECK(radv_shader_stage_failure(&stage, VK_ERROR_OUT_OF_HOST_MEMORY) == VK_ERROR_VALIDATION_FAILED);

   printf("ok  test_stage_failure_result\n");
}

int
main(void)
{
   glsl_type_singleton_init_or_ref();
   test_heap_buffer_length_on_push_address();
   test_every_descriptor_kind();
   test_stage_failure_result();
   glsl_type_singleton_decref();

   printf("radv_unbound_descriptor_test: %u checks, %u failures\n", checks, failures);
   return failures ? 1 : 0;
}
