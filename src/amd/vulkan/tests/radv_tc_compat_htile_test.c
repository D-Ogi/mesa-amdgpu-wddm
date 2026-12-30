/* Copyright (c) 2026 D-Ogi */
/* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 */
/* Host unit tests for TC-compatible HTILE selection and layout compression across AMD GFX levels.
 * Verifies that mipmapped depth images disable TC-compatible HTILE when both
 * has_htile_stencil_mipmap_bug and has_htile_tc_z_clear_bug_without_stencil apply (CHIP_GFX1013),
 * while preserving single-mip TC-compat HTILE on CHIP_GFX1013 and mipmapped TC-compat HTILE on
 * unaffected GPUs (GFX8, Navi10, Navi21, Navi31) and leaving GFX12 unaffected.
 */
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ac_gpu_info.h"
#include "radv_device.h"
#include "radv_image.h"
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

struct gpu_profile {
   const char *name;
   enum amd_gfx_level gfx_level;
   enum radeon_family family;
   bool has_tc_compatible_htile;
   bool has_htile_stencil_mipmap_bug;
   bool has_htile_tc_z_clear_bug_without_stencil;
   bool has_htile_tc_z_clear_bug_with_stencil;
   bool expect_mip1_tc_compat;
   bool expect_mip4_tc_compat;
};

static struct radv_image *
alloc_test_depth_image(VkFormat format, uint32_t mip_levels)
{
   struct radv_image *image = calloc(1, sizeof(*image) + sizeof(struct radv_image_plane));
   if (!image)
      return NULL;

   image->vk.image_type = VK_IMAGE_TYPE_2D;
   image->vk.format = format;
   image->vk.tiling = VK_IMAGE_TILING_OPTIMAL;
   image->vk.extent = (VkExtent3D){ 10, 10, 1 };
   image->vk.mip_levels = mip_levels;
   image->vk.array_layers = 1;
   image->vk.samples = 1;
   image->vk.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                     VK_IMAGE_USAGE_SAMPLED_BIT;
   image->plane_count = 1;
   image->planes[0].format = format;
   image->planes[0].surface.flags = RADEON_SURF_ZBUFFER;
   image->planes[0].surface.meta_offset = 4096;
   image->planes[0].surface.meta_size = 4096;
   image->planes[0].surface.num_meta_levels = mip_levels;
   return image;
}

static void
test_tc_compat_htile_selection(void)
{
   const struct gpu_profile profiles[] = {
      {
         .name = "CHIP_GFX1013 (GFX10 + tc_z_clear_bug_without_stencil)",
         .gfx_level = GFX10,
         .family = CHIP_GFX1013,
         .has_tc_compatible_htile = true,
         .has_htile_stencil_mipmap_bug = true,
         .has_htile_tc_z_clear_bug_without_stencil = true,
         .has_htile_tc_z_clear_bug_with_stencil = true,
         .expect_mip1_tc_compat = true,
         .expect_mip4_tc_compat = false,
      },
      {
         .name = "CHIP_NAVI10 (GFX10)",
         .gfx_level = GFX10,
         .family = CHIP_NAVI10,
         .has_tc_compatible_htile = true,
         .has_htile_stencil_mipmap_bug = true,
         .has_htile_tc_z_clear_bug_without_stencil = false,
         .has_htile_tc_z_clear_bug_with_stencil = false,
         .expect_mip1_tc_compat = true,
         .expect_mip4_tc_compat = true,
      },
      {
         .name = "CHIP_NAVI21 (GFX10.3)",
         .gfx_level = GFX10_3,
         .family = CHIP_NAVI21,
         .has_tc_compatible_htile = true,
         .has_htile_stencil_mipmap_bug = false,
         .has_htile_tc_z_clear_bug_without_stencil = false,
         .has_htile_tc_z_clear_bug_with_stencil = false,
         .expect_mip1_tc_compat = true,
         .expect_mip4_tc_compat = true,
      },
      {
         .name = "CHIP_NAVI31 (GFX11)",
         .gfx_level = GFX11,
         .family = CHIP_NAVI31,
         .has_tc_compatible_htile = true,
         .has_htile_stencil_mipmap_bug = false,
         .has_htile_tc_z_clear_bug_without_stencil = false,
         .has_htile_tc_z_clear_bug_with_stencil = false,
         .expect_mip1_tc_compat = true,
         .expect_mip4_tc_compat = true,
      },
      {
         .name = "CHIP_GFX1200 (GFX12)",
         .gfx_level = GFX12,
         .family = CHIP_GFX1200,
         .has_tc_compatible_htile = false,
         .has_htile_stencil_mipmap_bug = false,
         .has_htile_tc_z_clear_bug_without_stencil = false,
         .has_htile_tc_z_clear_bug_with_stencil = false,
         .expect_mip1_tc_compat = false,
         .expect_mip4_tc_compat = false,
      },
      {
         .name = "CHIP_POLARIS10 (GFX8)",
         .gfx_level = GFX8,
         .family = CHIP_POLARIS10,
         .has_tc_compatible_htile = true,
         .has_htile_stencil_mipmap_bug = false,
         .has_htile_tc_z_clear_bug_without_stencil = true,
         .has_htile_tc_z_clear_bug_with_stencil = true,
         .expect_mip1_tc_compat = true,
         .expect_mip4_tc_compat = true,
      },
   };

   const VkFormat depth_formats[] = {
      VK_FORMAT_D32_SFLOAT,
      VK_FORMAT_D16_UNORM,
   };

   for (unsigned p = 0; p < ARRAY_SIZE(profiles); p++) {
      struct radv_physical_device *pdev = calloc(1, sizeof(*pdev));
      struct radv_device *device = calloc(1, sizeof(*device));
      CHECK(pdev && device);
      if (!pdev || !device) {
         free(device);
         free(pdev);
         continue;
      }

      pdev->info.gfx_level = profiles[p].gfx_level;
      pdev->info.family = profiles[p].family;
      pdev->info.has_tc_compatible_htile = profiles[p].has_tc_compatible_htile;
      pdev->info.has_htile_stencil_mipmap_bug = profiles[p].has_htile_stencil_mipmap_bug;
      pdev->info.has_htile_tc_z_clear_bug_without_stencil =
         profiles[p].has_htile_tc_z_clear_bug_without_stencil;
      pdev->info.has_htile_tc_z_clear_bug_with_stencil =
         profiles[p].has_htile_tc_z_clear_bug_with_stencil;
      device->vk.physical = &pdev->vk;

      for (unsigned f = 0; f < ARRAY_SIZE(depth_formats); f++) {
         struct radv_image *img_mip1 = alloc_test_depth_image(depth_formats[f], 1);
         struct radv_image *img_mip4 = alloc_test_depth_image(depth_formats[f], 4);
         CHECK(img_mip1 && img_mip4);
         if (!img_mip1 || !img_mip4) {
            free(img_mip4);
            free(img_mip1);
            continue;
         }

         const bool tc_mip1 = radv_use_tc_compat_htile_for_image(device, img_mip1, depth_formats[f]);
         const bool tc_mip4 = radv_use_tc_compat_htile_for_image(device, img_mip4, depth_formats[f]);

         CHECK(tc_mip1 == profiles[p].expect_mip1_tc_compat);
         CHECK(tc_mip4 == profiles[p].expect_mip4_tc_compat);

         if (tc_mip1)
            img_mip1->planes[0].surface.flags |= RADEON_SURF_TC_COMPATIBLE_HTILE;
         if (tc_mip4)
            img_mip4->planes[0].surface.flags |= RADEON_SURF_TC_COMPATIBLE_HTILE;

         if (profiles[p].family == CHIP_GFX1013) {
            /* Single-mip TC-compat HTILE uses TILE_STENCIL_DISABLE=0 workaround + zrange metadata. */
            CHECK(!radv_image_tile_stencil_disabled(device, img_mip1));
            CHECK(radv_image_has_tc_compat_zrange_metadata(device, img_mip1));

            /* Mipmapped depth disables TC-compat HTILE so TILE_STENCIL_DISABLE=1 is restored. */
            CHECK(radv_image_tile_stencil_disabled(device, img_mip4));
            CHECK(!radv_image_has_tc_compat_zrange_metadata(device, img_mip4));
         }

         free(img_mip4);
         free(img_mip1);
      }

      free(device);
      free(pdev);
   }

   printf("ok  test_tc_compat_htile_selection\n");
}

static void
test_non_tc_compat_htile_layout_compression(void)
{
   struct radv_physical_device *pdev = calloc(1, sizeof(*pdev));
   struct radv_device *device = calloc(1, sizeof(*device));
   struct radv_image *img_mip4 = alloc_test_depth_image(VK_FORMAT_D32_SFLOAT, 4);
   struct radv_image *img_mip1 = alloc_test_depth_image(VK_FORMAT_D32_SFLOAT, 1);
   CHECK(pdev && device && img_mip4 && img_mip1);
   if (!pdev || !device || !img_mip4 || !img_mip1) {
      free(img_mip1);
      free(img_mip4);
      free(device);
      free(pdev);
      return;
   }

   pdev->info.gfx_level = GFX10;
   pdev->info.family = CHIP_GFX1013;
   pdev->info.has_tc_compatible_htile = true;
   pdev->info.has_htile_stencil_mipmap_bug = true;
   pdev->info.has_htile_tc_z_clear_bug_without_stencil = true;
   pdev->info.has_htile_tc_z_clear_bug_with_stencil = true;
   device->vk.physical = &pdev->vk;

   if (radv_use_tc_compat_htile_for_image(device, img_mip4, VK_FORMAT_D32_SFLOAT))
      img_mip4->planes[0].surface.flags |= RADEON_SURF_TC_COMPATIBLE_HTILE;
   if (radv_use_tc_compat_htile_for_image(device, img_mip1, VK_FORMAT_D32_SFLOAT))
      img_mip1->planes[0].surface.flags |= RADEON_SURF_TC_COMPATIBLE_HTILE;

   const unsigned gfx_queue = 1u << RADV_QUEUE_GENERAL;

   /* Mipmapped D32_SFLOAT on GFX1013: HTILE active in DEPTH_ATTACHMENT_OPTIMAL, but uncompressed
    * in GENERAL, TRANSFER_SRC_OPTIMAL, and SHADER_READ_ONLY_OPTIMAL so barriers expand HTILE and
    * clears in GENERAL write uncompressed depth directly.
    */
   for (unsigned level = 0; level < 4; level++) {
      CHECK(radv_htile_enabled(img_mip4, level));
      CHECK(!radv_tc_compat_htile_enabled(img_mip4, level));
      CHECK(radv_layout_is_htile_compressed(device, img_mip4, level,
                                            VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL, gfx_queue));
      CHECK(!radv_layout_is_htile_compressed(device, img_mip4, level,
                                             VK_IMAGE_LAYOUT_GENERAL, gfx_queue));
      CHECK(!radv_layout_is_htile_compressed(device, img_mip4, level,
                                             VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, gfx_queue));
      CHECK(!radv_layout_is_htile_compressed(device, img_mip4, level,
                                             VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, gfx_queue));
   }

   /* Single-mip D32_SFLOAT on GFX1013 retains TC-compat HTILE in GENERAL and TRANSFER_SRC_OPTIMAL. */
   CHECK(radv_tc_compat_htile_enabled(img_mip1, 0));
   CHECK(radv_layout_is_htile_compressed(device, img_mip1, 0,
                                         VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL, gfx_queue));
   CHECK(radv_layout_is_htile_compressed(device, img_mip1, 0,
                                         VK_IMAGE_LAYOUT_GENERAL, gfx_queue));
   CHECK(radv_layout_is_htile_compressed(device, img_mip1, 0,
                                         VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, gfx_queue));
   CHECK(radv_layout_is_htile_compressed(device, img_mip1, 0,
                                         VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, gfx_queue));

   free(img_mip1);
   free(img_mip4);
   free(device);
   free(pdev);

   printf("ok  test_non_tc_compat_htile_layout_compression\n");
}

int
main(void)
{
   test_tc_compat_htile_selection();
   test_non_tc_compat_htile_layout_compression();

   if (failures) {
      fprintf(stderr, "radv_tc_compat_htile_test: %u/%u checks failed\n", failures, checks);
      return 1;
   }
   printf("radv_tc_compat_htile_test: %u checks passed\n", checks);
   return 0;
}
