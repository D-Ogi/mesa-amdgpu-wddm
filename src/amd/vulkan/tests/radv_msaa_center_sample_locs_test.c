/* SPDX-License-Identifier: MIT */
/* Host unit tests for BD-492 (D3D12_CENTER_MULTISAMPLE_PATTERN):
 * 1. Private VkImageViewCenterSampleLocationsInfoMESA (0x4D455303) pNext parsing
 *    in radv_image_view_init (MSAA 2D / 2D_ARRAY SRV vs storage vs 1x non-MSAA).
 * 2. Hardware MIN_LOD bit-0 encoding across GFX10, GFX10.3, GFX11, GFX11.5, GFX12,
 *    GFX13 (and negative check on GFX9 and num_samples == 1), preserved across
 *    ac_set_mutable_tex_desc_fields().
 * 3. ac_nir_lower_resinfo() query_samples() decoding of emitted hardware descriptors
 *    (standard N, center N | 0x10000u, NULL descriptor -> 0) across all generations.
 * 4. nir_opt_uub() run BEFORE ac_nir_lower_resinfo() preserves & 0xffff, & 0x10000,
 *    >> 16, and >= 0x10000 checks on nir_texop_texture_samples.
 */
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "ac_descriptors.h"
#include "ac_gpu_info.h"
#include "ac_nir.h"
#include "amdgfxregs.h"
#include "nir.h"
#include "nir_builder.h"
#include "radv_device.h"
#include "radv_formats.h"
#include "radv_image.h"
#include "radv_image_view.h"
#include "radv_instance.h"
#include "radv_physical_device.h"

#define VK_STRUCTURE_TYPE_IMAGE_VIEW_CENTER_SAMPLE_LOCATIONS_INFO_MESA ((VkStructureType)0x4D455303)
typedef struct VkImageViewCenterSampleLocationsInfoMESA {
   VkStructureType sType;
   const void *pNext;
   VkBool32 centerSampleLocations;
} VkImageViewCenterSampleLocationsInfoMESA;

static unsigned checks, failures;

#define CHECK(cond)                                                                                \
   do {                                                                                            \
      checks++;                                                                                    \
      if (!(cond)) {                                                                               \
         failures++;                                                                               \
         fprintf(stderr, "FAIL %s:%u: %s\n", __func__, __LINE__, #cond);                           \
      }                                                                                            \
   } while (0)

/* Minimal link stubs for radv_image_view.c when linked standalone in this host test. */
void
radv_compose_swizzle(const struct util_format_description *desc, const VkComponentMapping *mapping,
                     enum pipe_swizzle swizzle[4])
{
   (void)mapping;
   for (unsigned i = 0; i < 4; i++)
      swizzle[i] = desc->swizzle[i];
}

struct ac_surf_info
radv_get_ac_surf_info(struct radv_device *device, const struct radv_image *image)
{
   (void)device;
   (void)image;
   struct ac_surf_info info = {0};
   return info;
}

void
radv_gfx11_set_db_render_control(const struct radv_device *device, unsigned num_samples,
                                 unsigned *db_render_control)
{
   (void)device;
   (void)num_samples;
   if (db_render_control)
      *db_render_control = 0;
}

bool
radv_is_format_emulated(const struct radv_physical_device *pdev, VkFormat format)
{
   (void)pdev;
   (void)format;
   return false;
}

bool
radv_image_can_fast_clear(const struct radv_device *device, const struct radv_image *image)
{
   (void)device;
   (void)image;
   return false;
}

unsigned
radv_plane_from_aspect(VkImageAspectFlags mask)
{
   switch (mask) {
   case VK_IMAGE_ASPECT_PLANE_1_BIT:
      return 1;
   case VK_IMAGE_ASPECT_PLANE_2_BIT:
      return 2;
   default:
      return 0;
   }
}

static uint32_t
extract_center_bit_hw(enum amd_gfx_level gfx_level, const uint32_t desc[8])
{
   if (gfx_level >= GFX13)
      return G_00A014_MIN_LOD_LO_GFX13(desc[5]) & 1u;
   if (gfx_level >= GFX12)
      return G_00A014_MIN_LOD_LO_GFX12(desc[5]) & 1u;
   if (gfx_level >= GFX11)
      return G_00A014_MIN_LOD_LO_GFX11(desc[5]) & 1u;
   if (gfx_level >= GFX10)
      return G_00A004_MIN_LOD(desc[1]) & 1u;
   return 0u;
}

static void
substitute_descriptor_amd(nir_shader *nir, const uint32_t desc[8])
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_builder b = nir_builder_create(impl);

   nir_foreach_block(block, impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_tex)
            continue;
         nir_tex_instr *tex = nir_instr_as_tex(instr);
         if (tex->op != nir_texop_descriptor_amd)
            continue;
         b.cursor = nir_before_instr(instr);
         nir_def *comps[8];
         for (unsigned i = 0; i < 8; i++)
            comps[i] = nir_imm_int(&b, desc[i]);
         nir_def *vec = nir_vec(&b, comps, tex->def.num_components);
         nir_def_rewrite_uses(&tex->def, vec);
         nir_instr_remove(instr);
      }
   }
}

static bool
get_stored_u32(nir_shader *nir, unsigned idx, uint32_t *out_val)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_store_scratch)
            continue;
         if (!nir_src_is_const(intr->src[1]) || nir_src_as_uint(intr->src[1]) != idx * 4u)
            continue;
         if (!nir_src_is_const(intr->src[0]))
            return false;
         *out_val = nir_src_as_uint(intr->src[0]);
         return true;
      }
   }
   return false;
}

static uint32_t
eval_resinfo_query_samples(enum amd_gfx_level gfx_level, bool is_array, const uint32_t desc[8])
{
   struct radeon_info info = {0};
   info.gfx_level = gfx_level;
   info.compiler_info.gfx_level = gfx_level;

   nir_shader_compiler_options opts = {0};
   ac_nir_set_options(&info.compiler_info, false, &opts);

   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &opts, "query_samples_test");
   nir_def *handle = nir_imm_int(&b, 0);

   nir_tex_instr *tex = nir_tex_instr_create(b.shader, 1);
   tex->op = nir_texop_texture_samples;
   tex->sampler_dim = GLSL_SAMPLER_DIM_MS;
   tex->is_array = is_array;
   tex->dest_type = nir_type_int32;
   tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_texture_handle, handle);
   nir_def_init(&tex->instr, &tex->def, 1, 32);
   nir_builder_instr_insert(&b, &tex->instr);

   nir_store_scratch(&b, &tex->def, nir_imm_int(&b, 0), .write_mask = 0x1, .align_mul = 4);
   nir_validate_shader(b.shader, "before ac_nir_lower_resinfo");

   bool progress = ac_nir_lower_resinfo(b.shader, gfx_level);
   CHECK(progress);
   nir_validate_shader(b.shader, "after ac_nir_lower_resinfo");

   substitute_descriptor_amd(b.shader, desc);
   nir_opt_constant_folding(b.shader);
   nir_opt_algebraic(b.shader);
   nir_opt_constant_folding(b.shader);
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "after fold");

   uint32_t val = 0xdeadbeefu;
   CHECK(get_stored_u32(b.shader, 0, &val));
   ralloc_free(b.shader);
   return val;
}

static void
build_msaa_desc(enum amd_gfx_level gfx_level, VkImageViewType view_type, VkFormat format,
                unsigned num_samples, float min_lod, bool center_sample_locations, uint32_t desc[8])
{
   struct radv_physical_device pdev = {0};
   pdev.info.gfx_level = gfx_level;
   pdev.info.has_image_opcodes = true;
   pdev.info.compiler_info.has_desc_resource_level = gfx_level < GFX12;

   struct radv_device device = {0};
   device.vk.physical = &pdev.vk;

   struct radv_image image = {0};
   image.vk.image_type = VK_IMAGE_TYPE_2D;
   image.vk.format = format;
   image.vk.extent = (VkExtent3D){ 64, 64, 1 };
   image.vk.mip_levels = 1;
   image.vk.array_layers = view_type == VK_IMAGE_VIEW_TYPE_2D_ARRAY ? 4 : 1;
   image.vk.samples = num_samples;
   image.plane_count = 1;
   image.planes[0].format = format;
   image.planes[0].surface.blk_w = 1;
   image.planes[0].surface.u.gfx9.swizzle_mode = 9;
   image.bindings[0].addr = 0x0000012345678000ull;

   const VkComponentMapping identity = {
      VK_COMPONENT_SWIZZLE_IDENTITY,
      VK_COMPONENT_SWIZZLE_IDENTITY,
      VK_COMPONENT_SWIZZLE_IDENTITY,
      VK_COMPONENT_SWIZZLE_IDENTITY,
   };

   memset(desc, 0, 8 * sizeof(uint32_t));
   radv_make_texture_descriptor(&device, &image, false, view_type, format, &identity, 0, 0, 0, 0,
                                image.vk.array_layers - 1, 64, 64, 1, min_lod, desc, NULL, NULL,
                                NULL, false, false, false, false, center_sample_locations);

   if (gfx_level >= GFX9) {
      const struct ac_mutable_tex_state mutable_state = {
         .surf = &image.planes[0].surface,
         .va = image.bindings[0].addr,
      };
      ac_set_mutable_tex_desc_fields(&pdev.info, &mutable_state, desc);
   }
}

static void
test_descriptor_and_resinfo_all_gens(void)
{
   const enum amd_gfx_level levels[] = { GFX9, GFX10, GFX10_3, GFX11, GFX11_5, GFX12, GFX13 };
   const VkImageViewType view_types[] = { VK_IMAGE_VIEW_TYPE_2D, VK_IMAGE_VIEW_TYPE_2D_ARRAY };
   const VkFormat formats[] = { VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_D32_SFLOAT };
   const unsigned sample_counts[] = { 2, 4, 8, 16 };

   for (unsigned g = 0; g < ARRAY_SIZE(levels); g++) {
      const enum amd_gfx_level gfx_level = levels[g];

      for (unsigned v = 0; v < ARRAY_SIZE(view_types); v++) {
         const VkImageViewType vt = view_types[v];
         const bool is_array = vt == VK_IMAGE_VIEW_TYPE_2D_ARRAY;

         for (unsigned f = 0; f < ARRAY_SIZE(formats); f++) {
            for (unsigned s = 0; s < ARRAY_SIZE(sample_counts); s++) {
               const unsigned samples = sample_counts[s];
               for (unsigned c = 0; c < 2; c++) {
                  const bool center = c != 0;
                  uint32_t desc[8];
                  build_msaa_desc(gfx_level, vt, formats[f], samples, 0.0f, center, desc);

                  const uint32_t hw_bit = extract_center_bit_hw(gfx_level, desc);
                  const uint32_t expect_bit = (gfx_level >= GFX10 && center) ? 1u : 0u;
                  CHECK(hw_bit == expect_bit);

                  const uint32_t queried = eval_resinfo_query_samples(gfx_level, is_array, desc);
                  const uint32_t expect_q = samples | (expect_bit ? 0x10000u : 0u);
                  CHECK(queried == expect_q);
               }
            }
         }

         /* NULL descriptor (all zeros) must always return 0, never 0x10000. */
         const uint32_t null_desc[8] = {0};
         CHECK(eval_resinfo_query_samples(gfx_level, is_array, null_desc) == 0u);

         /* Adversarial NULL descriptor (desc[1] == 0, desc[5] == ~0) must still return 0. */
         const uint32_t adv_null_desc[8] = { 0, 0, 0, 0, 0, 0xffffffffu, 0, 0 };
         CHECK(eval_resinfo_query_samples(gfx_level, is_array, adv_null_desc) == 0u);
      }

      /* Non-MSAA (num_samples == 1) must ignore center_sample_locations and preserve min_lod. */
      if (gfx_level >= GFX10) {
         uint32_t desc_1x_false[8], desc_1x_true[8];
         build_msaa_desc(gfx_level, VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM, 1, 2.0f,
                         false, desc_1x_false);
         build_msaa_desc(gfx_level, VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM, 1, 2.0f,
                         true, desc_1x_true);
         CHECK(memcmp(desc_1x_false, desc_1x_true, sizeof(desc_1x_false)) == 0);
      }
   }

   printf("ok  test_descriptor_and_resinfo_all_gens\n");
}

static void
test_image_view_pnext_parsing(void)
{
   const enum amd_gfx_level levels[] = { GFX10, GFX10_3, GFX11, GFX11_5, GFX12 };
   const VkImageViewType view_types[] = { VK_IMAGE_VIEW_TYPE_2D, VK_IMAGE_VIEW_TYPE_2D_ARRAY };

   for (unsigned g = 0; g < ARRAY_SIZE(levels); g++) {
      const enum amd_gfx_level gfx_level = levels[g];

      struct radv_instance *instance = calloc(1, sizeof(*instance));
      struct radv_physical_device *pdev = calloc(1, sizeof(*pdev));
      struct radv_device *device = calloc(1, sizeof(*device));
      pdev->vk.instance = &instance->vk;
      pdev->info.gfx_level = gfx_level;
      pdev->info.has_image_opcodes = true;
      pdev->info.compiler_info.has_desc_resource_level = gfx_level < GFX12;
      device->vk.physical = &pdev->vk;

      for (unsigned v = 0; v < ARRAY_SIZE(view_types); v++) {
         const VkImageViewType vt = view_types[v];
         const unsigned samples_cases[] = { 1, 4 };

         for (unsigned sc = 0; sc < ARRAY_SIZE(samples_cases); sc++) {
            struct radv_image image = {0};
            image.vk.base.type = VK_OBJECT_TYPE_IMAGE;
            image.vk.image_type = VK_IMAGE_TYPE_2D;
            image.vk.format = VK_FORMAT_R8G8B8A8_UNORM;
            image.vk.extent = (VkExtent3D){ 32, 32, 1 };
            image.vk.mip_levels = 1;
            image.vk.array_layers = vt == VK_IMAGE_VIEW_TYPE_2D_ARRAY ? 3 : 1;
            image.vk.samples = samples_cases[sc];
            image.vk.aspects = VK_IMAGE_ASPECT_COLOR_BIT;
            image.vk.usage = VK_IMAGE_USAGE_SAMPLED_BIT;
            image.plane_count = 1;
            image.planes[0].format = VK_FORMAT_R8G8B8A8_UNORM;
            image.planes[0].surface.blk_w = 1;
            image.planes[0].surface.u.gfx9.swizzle_mode = 9;
            image.bindings[0].bo = (struct radeon_winsys_bo *)(uintptr_t)1;
            image.bindings[0].addr = 0x0000010000000000ull;

            for (unsigned mode = 0; mode < 3; mode++) {
               VkImageViewCenterSampleLocationsInfoMESA ext = {
                  .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CENTER_SAMPLE_LOCATIONS_INFO_MESA,
                  .pNext = NULL,
                  .centerSampleLocations = (mode == 2) ? VK_TRUE : VK_FALSE,
               };
               VkImageViewCreateInfo ci = {
                  .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
                  .pNext = (mode == 0) ? NULL : &ext,
                  .image = radv_image_to_handle(&image),
                  .viewType = vt,
                  .format = VK_FORMAT_R8G8B8A8_UNORM,
                  .subresourceRange = {
                     .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                     .baseMipLevel = 0,
                     .levelCount = 1,
                     .baseArrayLayer = 0,
                     .layerCount = image.vk.array_layers,
                  },
               };
               struct radv_image_view iview;
               radv_image_view_init(&iview, device, &ci,
                                    &(struct radv_image_view_extra_create_info){.from_client = true});

               const uint32_t expect_bit = (mode == 2 && samples_cases[sc] > 1) ? 1u : 0u;
               CHECK(extract_center_bit_hw(gfx_level, iview.descriptor.plane_descriptors[0]) == expect_bit);
               CHECK(extract_center_bit_hw(gfx_level, iview.storage_descriptor.plane_descriptors[0]) == 0u);

               if (samples_cases[sc] > 1) {
                  const uint32_t q = eval_resinfo_query_samples(
                     gfx_level, vt == VK_IMAGE_VIEW_TYPE_2D_ARRAY, iview.descriptor.plane_descriptors[0]);
                  CHECK(q == (samples_cases[sc] | (expect_bit ? 0x10000u : 0u)));
               }

               radv_image_view_finish(&iview);
            }
         }
      }

      free(device);
      free(pdev);
      free(instance);
   }

   printf("ok  test_image_view_pnext_parsing\n");
}

static void
test_nir_opt_uub_preserves_center_bit(void)
{
   const enum amd_gfx_level levels[] = { GFX10, GFX10_3, GFX11, GFX11_5, GFX12 };

   for (unsigned g = 0; g < ARRAY_SIZE(levels); g++) {
      const enum amd_gfx_level gfx_level = levels[g];

      struct radeon_info info = {0};
      info.gfx_level = gfx_level;
      info.compiler_info.gfx_level = gfx_level;

      nir_shader_compiler_options opts = {0};
      ac_nir_set_options(&info.compiler_info, false, &opts);
      CHECK(opts.max_samples == 8);
      CHECK(opts.texture_samples_has_extra_bits == true);

      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &opts, "uub_center_test");
      nir_def *handle = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0));

      nir_tex_instr *tex = nir_tex_instr_create(b.shader, 1);
      tex->op = nir_texop_texture_samples;
      tex->sampler_dim = GLSL_SAMPLER_DIM_MS;
      tex->is_array = false;
      tex->dest_type = nir_type_int32;
      tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_texture_handle, handle);
      nir_def_init(&tex->instr, &tex->def, 1, 32);
      nir_builder_instr_insert(&b, &tex->instr);

      nir_def *samples = &tex->def;
      nir_def *count = nir_iand_imm(&b, samples, 0xffffu);
      nir_def *is_center_and = nir_b2i32(&b, nir_ine_imm(&b, nir_iand_imm(&b, samples, 0x10000u), 0));
      nir_def *is_center_shr = nir_b2i32(&b, nir_ine_imm(&b, nir_ushr_imm(&b, samples, 16), 0));
      nir_def *is_center_uge = nir_b2i32(&b, nir_uge_imm(&b, samples, 0x10000u));

      nir_store_scratch(&b, count, nir_imm_int(&b, 0), .write_mask = 0x1, .align_mul = 4);
      nir_store_scratch(&b, is_center_and, nir_imm_int(&b, 4), .write_mask = 0x1, .align_mul = 4);
      nir_store_scratch(&b, is_center_shr, nir_imm_int(&b, 8), .write_mask = 0x1, .align_mul = 4);
      nir_store_scratch(&b, is_center_uge, nir_imm_int(&b, 12), .write_mask = 0x1, .align_mul = 4);

      /* Run pre-resinfo optimizations exactly as radv_optimize_nir() does. */
      nir_opt_uub(b.shader, &(nir_opt_uub_options){0});
      nir_opt_algebraic(b.shader);
      nir_opt_constant_folding(b.shader);
      nir_opt_dce(b.shader);
      nir_validate_shader(b.shader, "after pre-resinfo nir_opt_uub");

      /* Now lower resinfo and evaluate against standard, center, and NULL descriptors. */
      CHECK(ac_nir_lower_resinfo(b.shader, gfx_level));
      nir_validate_shader(b.shader, "after resinfo");

      uint32_t desc_std[8], desc_ctr[8], desc_null[8] = {0};
      build_msaa_desc(gfx_level, VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM, 4, 0.0f, false, desc_std);
      build_msaa_desc(gfx_level, VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM, 4, 0.0f, true, desc_ctr);

      const struct {
         const uint32_t *desc;
         uint32_t expect[4];
      } cases[] = {
         { desc_std,  { 4u, 0u, 0u, 0u } },
         { desc_ctr,  { 4u, 1u, 1u, 1u } },
         { desc_null, { 0u, 0u, 0u, 0u } },
      };

      for (unsigned ci = 0; ci < ARRAY_SIZE(cases); ci++) {
         nir_shader *clone = nir_shader_clone(NULL, b.shader);
         substitute_descriptor_amd(clone, cases[ci].desc);
         nir_opt_constant_folding(clone);
         nir_opt_algebraic(clone);
         nir_opt_constant_folding(clone);
         nir_opt_dce(clone);
         nir_validate_shader(clone, "after clone fold");

         for (unsigned k = 0; k < 4; k++) {
            uint32_t got = 0xdeadbeefu;
            CHECK(get_stored_u32(clone, k, &got));
            CHECK(got == cases[ci].expect[k]);
         }
         ralloc_free(clone);
      }

      ralloc_free(b.shader);
   }

   printf("ok  test_nir_opt_uub_preserves_center_bit\n");
}

int
main(void)
{
   setvbuf(stdout, NULL, _IONBF, 0);
   glsl_type_singleton_init_or_ref();
   test_descriptor_and_resinfo_all_gens();
   test_image_view_pnext_parsing();
   test_nir_opt_uub_preserves_center_bit();
   glsl_type_singleton_decref();

   if (failures) {
      fprintf(stderr, "radv_msaa_center_sample_locs_test: %u/%u checks failed\n", failures, checks);
      return 1;
   }
   printf("radv_msaa_center_sample_locs_test: PASS (%u checks)\n", checks);
   return 0;
}
