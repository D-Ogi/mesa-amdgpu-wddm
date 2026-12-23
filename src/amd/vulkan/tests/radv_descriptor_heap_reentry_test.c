/* Copyright (c) 2026 D-Ogi */
/* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 */
/* Host unit tests for BD-498:
 * 1. Re-running vk_nir_lower_descriptor_heaps() on already-lowered image_heap_*
 *    intrinsics (atomic 32-bit int, 32-bit float, 64-bit int, atomic_swap,
 *    load, store) with a 32-bit integer heap_offset in src[0] returns false
 *    without crashing and preserves all instructions and offsets intact.
 * 2. Re-running vk_nir_lower_descriptor_heaps() on already-lowered nir_tex_instr
 *    (texture_heap_offset + sampler_heap_offset, embedded_sampler = true, and
 *    sampler-less txf) returns false without crashing or OOB access on src[-1]
 *    and preserves all offsets and embedded sampler state intact.
 * 3. Positive control + two-pass round-trip: vk_nir_lower_descriptor_heaps()
 *    lowers deref-backed image_deref_atomic / image_deref_store and deref-backed
 *    nir_tex_instr (including an embedded sampler) on pass 1, and a second pass
 *    on a cloned shader returns false with all lowered instructions intact.
 */
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "nir.h"
#include "nir_builder.h"
#include "vk_nir_lower_descriptor_heaps.h"

static const nir_shader_compiler_options test_nir_options = {0};
static unsigned checks, failures;

#define CHECK(cond)                                                                                \
   do {                                                                                            \
      checks++;                                                                                    \
      if (!(cond)) {                                                                               \
         failures++;                                                                               \
         fprintf(stderr, "FAIL %s:%u: %s\n", __func__, __LINE__, #cond);                           \
      }                                                                                            \
   } while (0)

static VkShaderDescriptorSetAndBindingMappingInfoEXT
make_test_mapping(VkDescriptorSetAndBindingMappingEXT *entries, uint32_t count)
{
   VkShaderDescriptorSetAndBindingMappingInfoEXT info = {
      .sType = VK_STRUCTURE_TYPE_SHADER_DESCRIPTOR_SET_AND_BINDING_MAPPING_INFO_EXT,
      .mappingCount = count,
      .pMappings = entries,
   };
   return info;
}

static bool
find_image_heap_offset(nir_shader *shader, nir_intrinsic_op op, unsigned bit_size,
                       nir_atomic_op atomic_op, bool match_atomic, uint32_t *out_offset)
{
   nir_foreach_function_impl (impl, shader) {
      nir_foreach_block (block, impl) {
         nir_foreach_instr (instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intrin = nir_instr_as_intrinsic(instr);
            if (intrin->intrinsic != op)
               continue;
            if (match_atomic) {
               if (nir_intrinsic_atomic_op(intrin) != atomic_op)
                  continue;
               if (intrin->def.bit_size != bit_size)
                  continue;
            }
            if (nir_src_as_deref(intrin->src[0]) != NULL)
               return false;
            if (!nir_src_is_const(intrin->src[0]))
               return false;
            *out_offset = nir_src_as_uint(intrin->src[0]);
            return true;
         }
      }
   }
   return false;
}

static void
test_already_lowered_image_heap_intrinsics(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &test_nir_options,
                                                  "bd498_image_heap_reentry");
   nir_def *coord = nir_imm_ivec4(&b, 1, 2, 0, 0);
   nir_def *sample = nir_imm_int(&b, 0);
   nir_def *lod = nir_imm_int(&b, 0);

   /* 32-bit int atomic (SM 6.6 int atomics) */
   nir_def *a32 = nir_image_heap_atomic(&b, 32, nir_imm_int(&b, 0x40), coord, sample,
                                        nir_imm_int(&b, 7),
                                        .image_dim = GLSL_SAMPLER_DIM_2D,
                                        .image_array = false,
                                        .format = PIPE_FORMAT_R32_UINT,
                                        .access = ACCESS_COHERENT,
                                        .atomic_op = nir_atomic_op_iadd);
   /* 32-bit float atomic (SM 6.6 float atomics) */
   nir_def *af32 = nir_image_heap_atomic(&b, 32, nir_imm_int(&b, 0x80), coord, sample,
                                         nir_imm_float(&b, 1.5f),
                                         .image_dim = GLSL_SAMPLER_DIM_2D,
                                         .image_array = false,
                                         .format = PIPE_FORMAT_R32_FLOAT,
                                         .access = ACCESS_COHERENT,
                                         .atomic_op = nir_atomic_op_fadd);
   /* 64-bit typed atomic (SM 6.6 64-bit atomics) */
   nir_def *a64 = nir_image_heap_atomic(&b, 64, nir_imm_int(&b, 0xc0), coord, sample,
                                        nir_imm_int64(&b, 0x123456789abcdef0ull),
                                        .image_dim = GLSL_SAMPLER_DIM_2D,
                                        .image_array = false,
                                        .format = PIPE_FORMAT_R64_UINT,
                                        .access = ACCESS_COHERENT,
                                        .atomic_op = nir_atomic_op_iadd);
   /* 32-bit atomic swap (cmpxchg) */
   nir_def *aswap = nir_image_heap_atomic_swap(&b, 32, nir_imm_int(&b, 0x100), coord, sample,
                                               nir_imm_int(&b, 0), nir_imm_int(&b, 1),
                                               .image_dim = GLSL_SAMPLER_DIM_2D,
                                               .image_array = false,
                                               .format = PIPE_FORMAT_R32_UINT,
                                               .access = ACCESS_COHERENT,
                                               .atomic_op = nir_atomic_op_cmpxchg);
   /* image_heap_load */
   nir_def *loaded = nir_image_heap_load(&b, 4, 32, nir_imm_int(&b, 0x140), coord, sample, lod,
                                         .image_dim = GLSL_SAMPLER_DIM_2D,
                                         .image_array = false,
                                         .format = PIPE_FORMAT_R32G32B32A32_UINT,
                                         .access = 0,
                                         .dest_type = nir_type_uint32);
   /* image_heap_store consuming all atomic/load results so DCE cannot remove them */
   nir_def *packed = nir_vec4(&b, nir_iadd(&b, a32, nir_channel(&b, loaded, 0)), af32,
                              nir_u2u32(&b, a64), aswap);
   nir_image_heap_store(&b, nir_imm_int(&b, 0x180), coord, sample, packed, lod,
                        .image_dim = GLSL_SAMPLER_DIM_2D,
                        .image_array = false,
                        .format = PIPE_FORMAT_R32G32B32A32_UINT,
                        .access = 0,
                        .src_type = nir_type_uint32);

   nir_validate_shader(b.shader, "before image_heap re-entry");

   VkDescriptorSetAndBindingMappingEXT entry = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_AND_BINDING_MAPPING_EXT,
      .descriptorSet = 0,
      .firstBinding = 0,
      .bindingCount = 16,
      .resourceMask = VK_SPIRV_RESOURCE_TYPE_ALL_EXT,
      .source = VK_DESCRIPTOR_MAPPING_SOURCE_HEAP_WITH_CONSTANT_OFFSET_EXT,
      .sourceData.constantOffset = {
         .heapOffset = 0x1000,
         .heapArrayStride = 0x20,
      },
   };
   VkShaderDescriptorSetAndBindingMappingInfoEXT mapping = make_test_mapping(&entry, 1);
   const vk_nir_lower_descriptor_heaps_options heap_opts = {
      .max_push_data_size = 256,
      .lower_shader_record_index_to_non_uniform = true,
   };

   for (unsigned pass = 0; pass < 2; pass++) {
      struct vk_sampler_state_array embedded = {0};
      bool progress = vk_nir_lower_descriptor_heaps(b.shader, pass == 0 ? &mapping : NULL,
                                                    &heap_opts, &embedded);
      CHECK(!progress);
      CHECK(embedded.sampler_count == 0);
      CHECK(embedded.samplers == NULL);
      vk_sampler_state_array_finish(&embedded);
      nir_validate_shader(b.shader, "after image_heap re-entry");
   }

   uint32_t off = 0;
   CHECK(find_image_heap_offset(b.shader, nir_intrinsic_image_heap_atomic, 32,
                                nir_atomic_op_iadd, true, &off) && off == 0x40);
   CHECK(find_image_heap_offset(b.shader, nir_intrinsic_image_heap_atomic, 32,
                                nir_atomic_op_fadd, true, &off) && off == 0x80);
   CHECK(find_image_heap_offset(b.shader, nir_intrinsic_image_heap_atomic, 64,
                                nir_atomic_op_iadd, true, &off) && off == 0xc0);
   CHECK(find_image_heap_offset(b.shader, nir_intrinsic_image_heap_atomic_swap, 32,
                                nir_atomic_op_cmpxchg, true, &off) && off == 0x100);
   CHECK(find_image_heap_offset(b.shader, nir_intrinsic_image_heap_load, 32,
                                nir_atomic_op_iadd, false, &off) && off == 0x140);
   CHECK(find_image_heap_offset(b.shader, nir_intrinsic_image_heap_store, 32,
                                nir_atomic_op_iadd, false, &off) && off == 0x180);

   ralloc_free(b.shader);
   printf("ok  test_already_lowered_image_heap_intrinsics\n");
}

static void
test_already_lowered_tex_instrs(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &test_nir_options,
                                                  "bd498_tex_heap_reentry");
   nir_def *uv = nir_imm_vec2(&b, 0.25f, 0.75f);

   /* 1. Already-lowered tex with texture_heap_offset + sampler_heap_offset. */
   nir_tex_instr *tex_heap = nir_tex_instr_create(b.shader, 3);
   tex_heap->op = nir_texop_tex;
   tex_heap->sampler_dim = GLSL_SAMPLER_DIM_2D;
   tex_heap->dest_type = nir_type_float32;
   tex_heap->coord_components = 2;
   tex_heap->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, uv);
   tex_heap->src[1] = nir_tex_src_for_ssa(nir_tex_src_texture_heap_offset, nir_imm_int(&b, 0x200));
   tex_heap->src[2] = nir_tex_src_for_ssa(nir_tex_src_sampler_heap_offset, nir_imm_int(&b, 0x240));
   nir_def_init(&tex_heap->instr, &tex_heap->def, 4, 32);
   nir_builder_instr_insert(&b, &tex_heap->instr);

   /* 2. Already-lowered tex with texture_heap_offset + embedded_sampler = true. */
   nir_tex_instr *tex_emb = nir_tex_instr_create(b.shader, 2);
   tex_emb->op = nir_texop_tex;
   tex_emb->sampler_dim = GLSL_SAMPLER_DIM_2D;
   tex_emb->dest_type = nir_type_float32;
   tex_emb->coord_components = 2;
   tex_emb->embedded_sampler = true;
   tex_emb->sampler_index = 3;
   tex_emb->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, uv);
   tex_emb->src[1] = nir_tex_src_for_ssa(nir_tex_src_texture_heap_offset, nir_imm_int(&b, 0x300));
   nir_def_init(&tex_emb->instr, &tex_emb->def, 4, 32);
   nir_builder_instr_insert(&b, &tex_emb->instr);

   /* 3. Already-lowered txf (no sampler needed) with texture_heap_offset only. */
   nir_tex_instr *tex_txf = nir_tex_instr_create(b.shader, 2);
   tex_txf->op = nir_texop_txf;
   tex_txf->sampler_dim = GLSL_SAMPLER_DIM_2D;
   tex_txf->dest_type = nir_type_float32;
   tex_txf->coord_components = 2;
   tex_txf->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, nir_imm_ivec2(&b, 1, 1));
   tex_txf->src[1] = nir_tex_src_for_ssa(nir_tex_src_texture_heap_offset, nir_imm_int(&b, 0x400));
   nir_def_init(&tex_txf->instr, &tex_txf->def, 4, 32);
   nir_builder_instr_insert(&b, &tex_txf->instr);

   nir_def *sum = nir_fadd(&b, nir_fadd(&b, &tex_heap->def, &tex_emb->def), &tex_txf->def);
   nir_store_ssbo(&b, sum, nir_imm_int(&b, 0), nir_imm_int(&b, 0), .align_mul = 4, .write_mask = 0xf);
   nir_validate_shader(b.shader, "before tex re-entry");

   const vk_nir_lower_descriptor_heaps_options heap_opts = {
      .max_push_data_size = 256,
      .lower_shader_record_index_to_non_uniform = true,
   };
   struct vk_sampler_state_array embedded = {0};
   bool progress = vk_nir_lower_descriptor_heaps(b.shader, NULL, &heap_opts, &embedded);
   CHECK(!progress);
   CHECK(embedded.sampler_count == 0);
   CHECK(embedded.samplers == NULL);
   vk_sampler_state_array_finish(&embedded);
   nir_validate_shader(b.shader, "after tex re-entry");

   int t_idx = nir_tex_instr_src_index(tex_heap, nir_tex_src_texture_heap_offset);
   int s_idx = nir_tex_instr_src_index(tex_heap, nir_tex_src_sampler_heap_offset);
   CHECK(t_idx >= 0 && nir_src_as_uint(tex_heap->src[t_idx].src) == 0x200);
   CHECK(s_idx >= 0 && nir_src_as_uint(tex_heap->src[s_idx].src) == 0x240);

   int e_idx = nir_tex_instr_src_index(tex_emb, nir_tex_src_texture_heap_offset);
   CHECK(e_idx >= 0 && nir_src_as_uint(tex_emb->src[e_idx].src) == 0x300);
   CHECK(tex_emb->embedded_sampler == true);
   CHECK(tex_emb->sampler_index == 3);

   int f_idx = nir_tex_instr_src_index(tex_txf, nir_tex_src_texture_heap_offset);
   CHECK(f_idx >= 0 && nir_src_as_uint(tex_txf->src[f_idx].src) == 0x400);

   ralloc_free(b.shader);
   printf("ok  test_already_lowered_tex_instrs\n");
}

static void
test_deref_lowering_positive_and_roundtrip(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &test_nir_options,
                                                  "bd498_deref_roundtrip");

   nir_variable *img_var = nir_variable_create(
      b.shader, nir_var_image, glsl_image_type(GLSL_SAMPLER_DIM_2D, false, GLSL_TYPE_UINT), "uav");
   img_var->data.descriptor_set = 0;
   img_var->data.binding = 1;
   img_var->data.resource_type = nir_resource_type_read_write_image;

   nir_variable *tex_var = nir_variable_create(
      b.shader, nir_var_uniform, glsl_texture_type(GLSL_SAMPLER_DIM_2D, false, GLSL_TYPE_FLOAT), "tex");
   tex_var->data.descriptor_set = 0;
   tex_var->data.binding = 2;
   tex_var->data.resource_type = nir_resource_type_sampled_image;

   nir_variable *samp_var = nir_variable_create(
      b.shader, nir_var_uniform, glsl_bare_sampler_type(), "samp");
   samp_var->data.descriptor_set = 0;
   samp_var->data.binding = 3;
   samp_var->data.resource_type = nir_resource_type_sampler;

   nir_deref_instr *img_deref = nir_build_deref_var(&b, img_var);
   nir_def *coord = nir_imm_ivec4(&b, 3, 4, 0, 0);
   nir_def *sample = nir_imm_int(&b, 0);
   nir_def *lod = nir_imm_int(&b, 0);

   nir_def *old = nir_image_deref_atomic(&b, 32, &img_deref->def, coord, sample,
                                         nir_imm_int(&b, 5),
                                         .image_dim = GLSL_SAMPLER_DIM_2D,
                                         .image_array = false,
                                         .format = PIPE_FORMAT_R32_UINT,
                                         .access = ACCESS_COHERENT,
                                         .atomic_op = nir_atomic_op_iadd);

   nir_deref_instr *tex_deref = nir_build_deref_var(&b, tex_var);
   nir_deref_instr *samp_deref = nir_build_deref_var(&b, samp_var);
   nir_tex_instr *tex = nir_tex_instr_create(b.shader, 3);
   tex->op = nir_texop_tex;
   tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
   tex->dest_type = nir_type_float32;
   tex->coord_components = 2;
   tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, nir_imm_vec2(&b, 0.5f, 0.5f));
   tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_texture_deref, &tex_deref->def);
   tex->src[2] = nir_tex_src_for_ssa(nir_tex_src_sampler_deref, &samp_deref->def);
   nir_def_init(&tex->instr, &tex->def, 4, 32);
   nir_builder_instr_insert(&b, &tex->instr);

   nir_def *val = nir_vec4(&b, old, nir_channel(&b, &tex->def, 0), nir_imm_int(&b, 0), nir_imm_int(&b, 0));
   nir_image_deref_store(&b, &img_deref->def, coord, sample, val, lod,
                         .image_dim = GLSL_SAMPLER_DIM_2D,
                         .image_array = false,
                         .format = PIPE_FORMAT_R32G32B32A32_UINT,
                         .access = 0,
                         .src_type = nir_type_uint32);

   nir_validate_shader(b.shader, "before pass 1 lowering");

   const VkSamplerCreateInfo embedded_sampler_ci = {
      .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
      .magFilter = VK_FILTER_LINEAR,
      .minFilter = VK_FILTER_LINEAR,
      .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
      .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
      .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
      .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
   };
   VkDescriptorSetAndBindingMappingEXT entries[3] = {
      {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_AND_BINDING_MAPPING_EXT,
         .descriptorSet = 0,
         .firstBinding = 1,
         .bindingCount = 1,
         .resourceMask = VK_SPIRV_RESOURCE_TYPE_READ_WRITE_IMAGE_BIT_EXT,
         .source = VK_DESCRIPTOR_MAPPING_SOURCE_HEAP_WITH_CONSTANT_OFFSET_EXT,
         .sourceData.constantOffset = { .heapOffset = 0x100, .heapArrayStride = 0x20 },
      },
      {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_AND_BINDING_MAPPING_EXT,
         .descriptorSet = 0,
         .firstBinding = 2,
         .bindingCount = 1,
         .resourceMask = VK_SPIRV_RESOURCE_TYPE_SAMPLED_IMAGE_BIT_EXT,
         .source = VK_DESCRIPTOR_MAPPING_SOURCE_HEAP_WITH_CONSTANT_OFFSET_EXT,
         .sourceData.constantOffset = { .heapOffset = 0x200, .heapArrayStride = 0x20 },
      },
      {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_AND_BINDING_MAPPING_EXT,
         .descriptorSet = 0,
         .firstBinding = 3,
         .bindingCount = 1,
         .resourceMask = VK_SPIRV_RESOURCE_TYPE_SAMPLER_BIT_EXT,
         .source = VK_DESCRIPTOR_MAPPING_SOURCE_HEAP_WITH_CONSTANT_OFFSET_EXT,
         .sourceData.constantOffset = {
            .heapOffset = 0x300,
            .heapArrayStride = 0x10,
            .pEmbeddedSampler = &embedded_sampler_ci,
         },
      },
   };
   VkShaderDescriptorSetAndBindingMappingInfoEXT mapping = make_test_mapping(entries, 3);
   const vk_nir_lower_descriptor_heaps_options heap_opts = {
      .max_push_data_size = 256,
      .lower_shader_record_index_to_non_uniform = true,
   };

   /* Pass 1: lowers derefs to heap offsets and records embedded sampler. */
   struct vk_sampler_state_array embedded1 = {0};
   bool progress1 = vk_nir_lower_descriptor_heaps(b.shader, &mapping, &heap_opts, &embedded1);
   CHECK(progress1);
   CHECK(embedded1.sampler_count == 1);
   CHECK(embedded1.samplers != NULL);
   vk_sampler_state_array_finish(&embedded1);

   nir_opt_constant_folding(b.shader);
   nir_remove_dead_variables(b.shader, nir_var_uniform | nir_var_image, NULL);
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "after pass 1 lowering");

   uint32_t off = 0;
   CHECK(find_image_heap_offset(b.shader, nir_intrinsic_image_heap_atomic, 32,
                                nir_atomic_op_iadd, true, &off) && off == 0x100);
   CHECK(find_image_heap_offset(b.shader, nir_intrinsic_image_heap_store, 32,
                                nir_atomic_op_iadd, false, &off) && off == 0x100);
   int t_idx = nir_tex_instr_src_index(tex, nir_tex_src_texture_heap_offset);
   CHECK(t_idx >= 0 && nir_src_as_uint(tex->src[t_idx].src) == 0x200);
   CHECK(tex->embedded_sampler == true);
   CHECK(tex->sampler_index == 0);

   /* Pass 2: clone (simulating internal_nir re-entry) and re-run descriptor heap lowering. */
   nir_shader *cloned = nir_shader_clone(NULL, b.shader);
   CHECK(cloned != NULL);
   for (unsigned pass = 0; pass < 2; pass++) {
      struct vk_sampler_state_array embedded2 = {0};
      bool progress2 = vk_nir_lower_descriptor_heaps(cloned, pass == 0 ? &mapping : NULL,
                                                     &heap_opts, &embedded2);
      CHECK(!progress2);
      CHECK(embedded2.sampler_count == 0);
      CHECK(embedded2.samplers == NULL);
      vk_sampler_state_array_finish(&embedded2);
      nir_validate_shader(cloned, "after pass 2 re-entry");
   }

   CHECK(find_image_heap_offset(cloned, nir_intrinsic_image_heap_atomic, 32,
                                nir_atomic_op_iadd, true, &off) && off == 0x100);
   CHECK(find_image_heap_offset(cloned, nir_intrinsic_image_heap_store, 32,
                                nir_atomic_op_iadd, false, &off) && off == 0x100);

   bool found_tex = false;
   nir_foreach_function_impl (impl, cloned) {
      nir_foreach_block (block, impl) {
         nir_foreach_instr (instr, block) {
            if (instr->type != nir_instr_type_tex)
               continue;
            nir_tex_instr *ctex = nir_instr_as_tex(instr);
            int ct_idx = nir_tex_instr_src_index(ctex, nir_tex_src_texture_heap_offset);
            CHECK(ct_idx >= 0 && nir_src_as_uint(ctex->src[ct_idx].src) == 0x200);
            CHECK(ctex->embedded_sampler == true);
            CHECK(ctex->sampler_index == 0);
            found_tex = true;
         }
      }
   }
   CHECK(found_tex);

   ralloc_free(cloned);
   ralloc_free(b.shader);
   printf("ok  test_deref_lowering_positive_and_roundtrip\n");
}

int
main(void)
{
   glsl_type_singleton_init_or_ref();

   test_already_lowered_image_heap_intrinsics();
   test_already_lowered_tex_instrs();
   test_deref_lowering_positive_and_roundtrip();

   glsl_type_singleton_decref();

   printf("radv_descriptor_heap_reentry_test: checks=%u, failures=%u\n", checks, failures);
   return failures ? 1 : 0;
}
