/* SPDX-License-Identifier: MIT */
/* Host unit tests for BD-487:
 * 1. Bit-exact depth compute copy predicates (radv_copy_needs_bit_exact_depth_compute and
 *    radv_meta_cs_blit_needs_bit_exact_depth_copy) across D32_SFLOAT, D32_SFLOAT_S8_UINT,
 *    D16_UNORM, plus MSAA, stencil-only, color, and non-copy negative controls.
 * 2. Planar image plane_id surface selection in radv_make_texture_descriptor across
 *    GFX10, GFX10.3, GFX11, and GFX12.
 */
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ac_gpu_info.h"
#include "amdgfxregs.h"
#include "meta/radv_meta.h"
#include "radv_device.h"
#include "radv_formats.h"
#include "radv_image.h"
#include "radv_image_view.h"
#include "radv_physical_device.h"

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

static void
test_bit_exact_depth_compute_predicates(void)
{
   /* Positive cases: single-sampled depth-aspect copies on D32_SFLOAT, D32_SFLOAT_S8_UINT, D16_UNORM. */
   const VkFormat depth_formats[] = {
      VK_FORMAT_D32_SFLOAT,
      VK_FORMAT_D32_SFLOAT_S8_UINT,
      VK_FORMAT_D16_UNORM,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(depth_formats); i++) {
      CHECK(radv_copy_needs_bit_exact_depth_compute(depth_formats[i], VK_IMAGE_ASPECT_DEPTH_BIT));
      CHECK(radv_meta_cs_blit_needs_bit_exact_depth_copy(true, 1, depth_formats[i], 1,
                                                         VK_IMAGE_ASPECT_DEPTH_BIT));
   }

   /* Combined depth+stencil aspect on D32_SFLOAT_S8_UINT also needs bit-exact depth compute. */
   CHECK(radv_copy_needs_bit_exact_depth_compute(
      VK_FORMAT_D32_SFLOAT_S8_UINT, VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT));
   CHECK(radv_meta_cs_blit_needs_bit_exact_depth_copy(
      true, 1, VK_FORMAT_D32_SFLOAT_S8_UINT, 1,
      VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT));

   /* Negative control 1: MSAA (src or dst > 1) must NOT route through this single-sample predicate. */
   for (unsigned i = 0; i < ARRAY_SIZE(depth_formats); i++) {
      CHECK(!radv_meta_cs_blit_needs_bit_exact_depth_copy(true, 4, depth_formats[i], 4,
                                                          VK_IMAGE_ASPECT_DEPTH_BIT));
      CHECK(!radv_meta_cs_blit_needs_bit_exact_depth_copy(true, 4, depth_formats[i], 1,
                                                          VK_IMAGE_ASPECT_DEPTH_BIT));
      CHECK(!radv_meta_cs_blit_needs_bit_exact_depth_copy(true, 1, depth_formats[i], 4,
                                                          VK_IMAGE_ASPECT_DEPTH_BIT));
   }

   /* Negative control 2: non-copy ops (scaled blit / clear / resolve -> is_copy = false). */
   for (unsigned i = 0; i < ARRAY_SIZE(depth_formats); i++) {
      CHECK(!radv_meta_cs_blit_needs_bit_exact_depth_copy(false, 1, depth_formats[i], 1,
                                                          VK_IMAGE_ASPECT_DEPTH_BIT));
   }

   /* Negative control 3: stencil-only aspect on D32_SFLOAT_S8_UINT and S8_UINT. */
   CHECK(!radv_copy_needs_bit_exact_depth_compute(VK_FORMAT_D32_SFLOAT_S8_UINT,
                                                  VK_IMAGE_ASPECT_STENCIL_BIT));
   CHECK(!radv_copy_needs_bit_exact_depth_compute(VK_FORMAT_S8_UINT, VK_IMAGE_ASPECT_STENCIL_BIT));
   CHECK(!radv_meta_cs_blit_needs_bit_exact_depth_copy(true, 1, VK_FORMAT_D32_SFLOAT_S8_UINT, 1,
                                                       VK_IMAGE_ASPECT_STENCIL_BIT));

   /* Negative control 4: color formats never match. */
   const VkFormat color_formats[] = {
      VK_FORMAT_R32_SFLOAT,
      VK_FORMAT_R32_UINT,
      VK_FORMAT_R16_UNORM,
      VK_FORMAT_R8G8B8A8_UNORM,
      VK_FORMAT_D24_UNORM_S8_UINT,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(color_formats); i++) {
      CHECK(!radv_copy_needs_bit_exact_depth_compute(color_formats[i], VK_IMAGE_ASPECT_COLOR_BIT));
      CHECK(!radv_copy_needs_bit_exact_depth_compute(color_formats[i], VK_IMAGE_ASPECT_DEPTH_BIT));
      CHECK(!radv_meta_cs_blit_needs_bit_exact_depth_copy(true, 1, color_formats[i], 1,
                                                          VK_IMAGE_ASPECT_COLOR_BIT));
   }

   printf("ok  test_bit_exact_depth_compute_predicates\n");
}

static void
test_planar_texture_descriptor_plane_id(void)
{
   const enum amd_gfx_level levels[] = { GFX10, GFX10_3, GFX11, GFX12 };

   for (unsigned i = 0; i < ARRAY_SIZE(levels); i++) {
      struct radv_physical_device *pdev = calloc(1, sizeof(*pdev));
      struct radv_device *device = calloc(1, sizeof(*device));
      struct radv_image *image = calloc(1, sizeof(*image) + 2 * sizeof(struct radv_image_plane));
      CHECK(pdev && device && image);
      if (!pdev || !device || !image) {
         free(image);
         free(device);
         free(pdev);
         continue;
      }

      pdev->info.gfx_level = levels[i];
      pdev->info.compiler_info.has_desc_resource_level = levels[i] < GFX12;
      device->vk.physical = &pdev->vk;

      image->vk.image_type = VK_IMAGE_TYPE_2D;
      image->vk.format = VK_FORMAT_G8_B8R8_2PLANE_420_UNORM;
      image->vk.extent = (VkExtent3D){ 64, 64, 1 };
      image->vk.mip_levels = 1;
      image->vk.array_layers = 1;
      image->vk.samples = 1;
      image->plane_count = 2;

      /* Enable DCC metadata on GFX10/10.3/11 so desc[6] carries MAX_COMPRESSED_BLOCK_SIZE;
       * on GFX12 ac_build_gfx12_texture_descriptor reads it unconditionally from state->surf.
       */
      image->planes[0].format = VK_FORMAT_R8_UNORM;
      image->planes[0].surface.meta_offset = 4096;
      image->planes[0].surface.num_meta_levels = 1;
      image->planes[0].surface.u.gfx9.color.dcc.max_compressed_block_size = V_028C78_MAX_BLOCK_SIZE_64B;

      image->planes[1].format = VK_FORMAT_R8G8_UNORM;
      image->planes[1].surface.meta_offset = 8192;
      image->planes[1].surface.num_meta_levels = 1;
      image->planes[1].surface.u.gfx9.color.dcc.max_compressed_block_size = V_028C78_MAX_BLOCK_SIZE_256B;

      const VkComponentMapping identity = {
         VK_COMPONENT_SWIZZLE_IDENTITY,
         VK_COMPONENT_SWIZZLE_IDENTITY,
         VK_COMPONENT_SWIZZLE_IDENTITY,
         VK_COMPONENT_SWIZZLE_IDENTITY,
      };
      uint32_t desc_p0[8] = {0};
      uint32_t desc_p1[8] = {0};

      radv_make_texture_descriptor(device, image, false, VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_R8_UNORM,
                                   &identity, 0, 0, 0, 0, 0, 64, 64, 1, 0.0f, desc_p0, NULL, NULL,
                                   NULL, false, false, false, false, false);
      radv_make_texture_descriptor(device, image, false, VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_R8G8_UNORM,
                                   &identity, 1, 0, 0, 0, 0, 32, 32, 1, 0.0f, desc_p1, NULL, NULL,
                                   NULL, false, false, false, false, false);

      const uint32_t mcb_p0 = G_00A018_MAX_COMPRESSED_BLOCK_SIZE(desc_p0[6]);
      const uint32_t mcb_p1 = G_00A018_MAX_COMPRESSED_BLOCK_SIZE(desc_p1[6]);
      CHECK(mcb_p0 == V_028C78_MAX_BLOCK_SIZE_64B);
      CHECK(mcb_p1 == V_028C78_MAX_BLOCK_SIZE_256B);
      CHECK(mcb_p0 != mcb_p1);

      free(image);
      free(device);
      free(pdev);
   }

   printf("ok  test_planar_texture_descriptor_plane_id (GFX10/10.3/11/12)\n");
}

int
main(void)
{
   test_bit_exact_depth_compute_predicates();
   test_planar_texture_descriptor_plane_id();

   if (failures) {
      fprintf(stderr, "radv_depth_copy_and_planar_test: %u/%u checks failed\n", failures, checks);
      return 1;
   }
   printf("radv_depth_copy_and_planar_test: %u checks passed\n", checks);
   return 0;
}
