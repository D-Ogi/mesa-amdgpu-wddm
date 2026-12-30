/* Copyright (c) 2026 D-Ogi */
/* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 */
/* Host unit tests for 1D depth/stencil support and 2D single-aspect sparse depth residency
 * across AMD GFX8..GFX12 hardware profiles (BD-586 / WGF11 Depth Stencil).
 *
 * Verifies:
 *   1. radv_GetPhysicalDeviceImageFormatProperties2 admits 1D/1D-array optimal depth/stencil
 *      formats (D16_UNORM, D32_SFLOAT, D16_UNORM_S8_UINT, D32_SFLOAT_S8_UINT, S8_UINT) on
 *      GFX9..GFX12, keeps them rejected on GFX8, keeps 3D/linear/DRM-modifier and unsupported
 *      D24 formats rejected on all GFX levels, and reports compression disabled for 1D depth.
 *   2. End-to-end radv_image_init_layout() -> radv_get_surface_flags() -> ac_compute_surface()
 *      succeeds for 1D and 1D-array depth/stencil surfaces across GFX9..GFX12 (including GFX12
 *      with chip_rev == 1), disables HTILE/HiZ on 1D depth, sets RADEON_MICRO_MODE_DEPTH and
 *      !is_displayable on GFX9..GFX11.5 (including stencil-only S8_UINT), and produces non-zero
 *      depth and stencil surface sizes.
 *   3. radv_GetPhysicalDeviceImageFormatProperties2 and
 *      radv_GetPhysicalDeviceSparseImageFormatProperties2 admit 2D optimal single-aspect depth
 *      sparse residency (D16_UNORM, D32_SFLOAT) on GFX9..GFX12 with sampleCounts == 1,
 *      aspectMask == VK_IMAGE_ASPECT_DEPTH_BIT, compression disabled, and 64 KiB tile
 *      granularity (256x128x1 / 128x128x1), while rejecting dual-aspect D16_UNORM_S8_UINT /
 *      D32_SFLOAT_S8_UINT, S8_UINT, D24 formats, 1D/linear/DRM-modifier/MSAA sparse depth,
 *      GFX8 sparse depth, and sparse queries when has_sparse == false.
 *   4. End-to-end radv_image_init_layout() -> radv_GetImageSparseMemoryRequirements2() for
 *      sparse single-aspect depth across GFX9..GFX12 (including GFX12 chip_rev == 1) clears
 *      RADEON_SURF_TC_COMPATIBLE_HTILE, disables HTILE/HiZ (meta_size == 0, hiz.size == 0),
 *      selects ADDR_SW_64KB_Z_T on GFX9, ADDR_SW_64KB_Z_X on GFX10..GFX11.5 (matching upstream
 *      GFX10+ MSAA PRT fallback; 1:1 residency is self-consistent while physical page aliasing
 *      is a silicon constraint without 64KB_Z_T), and ADDR3_64KB_2D on GFX12, and populates
 *      exact mip-tail requirements (none, full tail, partial tail), contrasted against non-sparse
 *      2D depth images that enable HTILE/HiZ.
 */
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ac_drm_fourcc.h"
#include "ac_gpu_info.h"
#include "ac_surface.h"
#include "addrlib/inc/addrtypes.h"
#include "radv_device.h"
#include "radv_entrypoints.h"
#include "radv_image.h"
#include "radv_instance.h"
#include "radv_physical_device.h"
#include "radv_radeon_winsys.h"
#include "vk_format.h"

static unsigned checks, failures;

#define CHECK(cond)                                                                                \
   do {                                                                                            \
      checks++;                                                                                    \
      if (!(cond)) {                                                                               \
         failures++;                                                                               \
         fprintf(stderr, "FAIL %s:%u: %s\n", __func__, __LINE__, #cond);                           \
      }                                                                                            \
   } while (0)

struct gfx_profile {
   const char *name;
   enum amd_gfx_level gfx_level;
   enum radeon_family family;
   uint32_t family_id;
   uint32_t chip_external_rev;
   uint32_t chip_rev;
   uint32_t gb_addr_config;
   bool has_addrlib;
};

static const struct gfx_profile profiles[] = {
   {"GFX8 (Polaris10)", GFX8, CHIP_POLARIS10, 0x82, 0x50, 0, 0x22011003, false},
   {"GFX9 (Vega10)", GFX9, CHIP_VEGA10, 0x8d, 0x01, 0, 0x2a114042, true},
   {"GFX10 (GFX1013)", GFX10, CHIP_GFX1013, 0x8f, 0x84, 0, 0x00100044, true},
   {"GFX10.3 (Navi21)", GFX10_3, CHIP_NAVI21, 0x8f, 0x29, 0, 0x00000444, true},
   {"GFX11 (Navi31)", GFX11, CHIP_NAVI31, 0x91, 0x01, 0, 0x00000545, true},
   {"GFX11.5 (Strix1)", GFX11_5, CHIP_STRIX1, 0x96, 0x01, 0, 0x00000242, true},
   {"GFX12 (GFX1201)", GFX12, CHIP_GFX1201, 0x98, 0x51, 1, 0x08200545, true},
};

static struct radv_instance test_instance;

static struct radv_physical_device *
make_pdev(const struct gfx_profile *p)
{
   struct radv_physical_device *pdev = calloc(1, sizeof(*pdev));
   if (!pdev)
      return NULL;

   test_instance.vk.base.type = VK_OBJECT_TYPE_INSTANCE;
   pdev->vk.base.type = VK_OBJECT_TYPE_PHYSICAL_DEVICE;
   pdev->vk.instance = &test_instance.vk;
   pdev->info.gfx_level = p->gfx_level;
   pdev->info.family = p->family;
   pdev->info.family_id = p->family_id;
   pdev->info.chip_external_rev = p->chip_external_rev;
   pdev->info.chip_rev = p->chip_rev;
   pdev->info.gb_addr_config = p->gb_addr_config;
   pdev->info.has_graphics = true;
   pdev->info.has_image_opcodes = true;
   pdev->info.has_vm_always_valid = true;
   pdev->info.has_sparse = true;
   pdev->info.sparse_va_size = 1ull << 36;
   pdev->info.has_sparse_image_3d = p->gfx_level >= GFX9;
   pdev->info.has_tc_compatible_htile = p->gfx_level >= GFX8 && p->gfx_level < GFX12;
   pdev->use_hiz = true;
   pdev->image_props.max_dims.width = 16384;
   pdev->image_props.max_dims.height = 16384;
   pdev->image_props.max_dims.depth = 2048;
   pdev->image_props.max_array_layers = 2048;
   if (p->has_addrlib)
      pdev->addrlib = ac_addrlib_create(&pdev->info, NULL);
   return pdev;
}

static void
destroy_pdev(struct radv_physical_device *pdev)
{
   if (!pdev)
      return;
   if (pdev->addrlib)
      ac_addrlib_destroy(pdev->addrlib);
   free(pdev);
}

static struct radv_device *
make_dev(struct radv_physical_device *pdev)
{
   struct radv_device *dev = calloc(1, sizeof(*dev));
   if (!dev)
      return NULL;
   dev->vk.base.type = VK_OBJECT_TYPE_DEVICE;
   dev->vk.physical = &pdev->vk;
   return dev;
}

static struct radv_image *
init_test_image_layout(struct radv_device *dev, VkFormat format, VkImageType type, uint32_t width, uint32_t height,
                       uint32_t levels, uint32_t layers, VkImageUsageFlags usage, VkImageCreateFlags flags,
                       VkResult *out_res)
{
   struct radv_image *img = calloc(1, sizeof(*img) + sizeof(struct radv_image_plane));
   if (!img) {
      if (out_res)
         *out_res = VK_ERROR_OUT_OF_HOST_MEMORY;
      return NULL;
   }

   const VkImageCreateInfo vk_info = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .flags = flags,
      .imageType = type,
      .format = format,
      .extent = {width, height, 1},
      .mipLevels = levels,
      .arrayLayers = layers,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = usage,
      .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
      .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
   };

   img->vk.base.type = VK_OBJECT_TYPE_IMAGE;
   img->vk.create_flags = flags;
   img->vk.image_type = type;
   img->vk.format = format;
   img->vk.extent = vk_info.extent;
   img->vk.mip_levels = levels;
   img->vk.array_layers = layers;
   img->vk.samples = VK_SAMPLE_COUNT_1_BIT;
   img->vk.tiling = VK_IMAGE_TILING_OPTIMAL;
   img->vk.usage = usage;
   img->vk.aspects = vk_format_aspects(format);
   img->plane_count = 1;

   const struct radv_image_create_info create_info = {
      .vk_info = &vk_info,
   };
   VkResult res = radv_image_init_layout(dev, create_info, DRM_FORMAT_MOD_INVALID, NULL, NULL, img);
   if (out_res)
      *out_res = res;
   return img;
}

static VkResult
query_image_fmt_ext(struct radv_physical_device *pdev, VkFormat format, VkImageType type, VkImageTiling tiling,
                    VkImageUsageFlags usage, VkImageCreateFlags flags, const void *info_pnext,
                    VkImageFormatProperties *out, VkImageCompressionPropertiesEXT *out_comp)
{
   const VkPhysicalDeviceImageFormatInfo2 info = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_FORMAT_INFO_2,
      .pNext = info_pnext,
      .format = format,
      .type = type,
      .tiling = tiling,
      .usage = usage,
      .flags = flags,
   };
   VkImageCompressionPropertiesEXT comp = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_COMPRESSION_PROPERTIES_EXT,
   };
   VkImageFormatProperties2 props = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_FORMAT_PROPERTIES_2,
      .pNext = out_comp ? &comp : NULL,
   };
   VkResult r = radv_GetPhysicalDeviceImageFormatProperties2(radv_physical_device_to_handle(pdev), &info, &props);
   if (out)
      *out = props.imageFormatProperties;
   if (out_comp)
      *out_comp = comp;
   return r;
}

static VkResult
query_image_fmt(struct radv_physical_device *pdev, VkFormat format, VkImageType type, VkImageTiling tiling,
                VkImageUsageFlags usage, VkImageCreateFlags flags, VkImageFormatProperties *out)
{
   return query_image_fmt_ext(pdev, format, type, tiling, usage, flags, NULL, out, NULL);
}

static void
test_1d_depth_format_and_surfaces(void)
{
   static const struct {
      VkFormat format;
      bool has_depth;
      bool has_stencil;
   } depth_fmts[] = {
      {VK_FORMAT_D16_UNORM, true, false},
      {VK_FORMAT_D32_SFLOAT, true, false},
      {VK_FORMAT_D16_UNORM_S8_UINT, true, true},
      {VK_FORMAT_D32_SFLOAT_S8_UINT, true, true},
      {VK_FORMAT_S8_UINT, false, true},
   };
   static const VkFormat unsupported_d24[] = {
      VK_FORMAT_X8_D24_UNORM_PACK32,
      VK_FORMAT_D24_UNORM_S8_UINT,
   };
   static const struct {
      unsigned width;
      unsigned layers;
      unsigned levels;
   } shapes[] = {
      {1, 1, 1},
      {128, 1, 1},
      {128, 4, 4},
      {300, 2, 1},
   };
   const VkImageUsageFlags usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;

   for (unsigned pi = 0; pi < ARRAY_SIZE(profiles); pi++) {
      const struct gfx_profile *p = &profiles[pi];
      struct radv_physical_device *pdev = make_pdev(p);
      struct radv_device *dev = pdev ? make_dev(pdev) : NULL;
      CHECK(pdev != NULL && dev != NULL);
      if (!pdev || !dev) {
         free(dev);
         destroy_pdev(pdev);
         continue;
      }
      if (p->has_addrlib)
         CHECK(pdev->addrlib != NULL);

      const bool expect_1d = p->gfx_level >= GFX9;
      for (unsigned fi = 0; fi < ARRAY_SIZE(depth_fmts); fi++) {
         VkImageFormatProperties props = {0};
         VkImageCompressionPropertiesEXT comp = {0};
         VkResult r1d = query_image_fmt_ext(pdev, depth_fmts[fi].format, VK_IMAGE_TYPE_1D, VK_IMAGE_TILING_OPTIMAL,
                                            usage, 0, NULL, &props, &comp);
         CHECK(r1d == (expect_1d ? VK_SUCCESS : VK_ERROR_FORMAT_NOT_SUPPORTED));
         if (expect_1d && r1d == VK_SUCCESS) {
            CHECK(props.maxExtent.width == 16384 && props.maxExtent.height == 1 && props.maxExtent.depth == 1);
            CHECK(props.sampleCounts == VK_SAMPLE_COUNT_1_BIT);
            CHECK(comp.imageCompressionFlags == VK_IMAGE_COMPRESSION_DISABLED_EXT);
         }

         /* 3D depth/stencil must stay unsupported on every GFX generation. */
         CHECK(query_image_fmt(pdev, depth_fmts[fi].format, VK_IMAGE_TYPE_3D, VK_IMAGE_TILING_OPTIMAL,
                               VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, 0, NULL) ==
               VK_ERROR_FORMAT_NOT_SUPPORTED);

         /* Linear 1D depth/stencil must stay unsupported on every GFX generation. */
         CHECK(query_image_fmt(pdev, depth_fmts[fi].format, VK_IMAGE_TYPE_1D, VK_IMAGE_TILING_LINEAR,
                               VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, 0, NULL) ==
               VK_ERROR_FORMAT_NOT_SUPPORTED);

         /* DRM format modifier 1D depth/stencil must stay unsupported. */
         const VkPhysicalDeviceImageDrmFormatModifierInfoEXT mod_info = {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_DRM_FORMAT_MODIFIER_INFO_EXT,
            .drmFormatModifier = DRM_FORMAT_MOD_LINEAR,
            .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
         };
         CHECK(query_image_fmt_ext(pdev, depth_fmts[fi].format, VK_IMAGE_TYPE_1D,
                                   VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT,
                                   VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, 0, &mod_info, NULL, NULL) ==
               VK_ERROR_FORMAT_NOT_SUPPORTED);

         if (!p->has_addrlib || !pdev->addrlib)
            continue;

         for (unsigned si = 0; si < ARRAY_SIZE(shapes); si++) {
            VkResult lres = VK_ERROR_UNKNOWN;
            struct radv_image *img = init_test_image_layout(dev, depth_fmts[fi].format, VK_IMAGE_TYPE_1D,
                                                            shapes[si].width, 1, shapes[si].levels, shapes[si].layers,
                                                            usage, 0, &lres);
            CHECK(img != NULL && lres == VK_SUCCESS);
            if (!img)
               continue;

            const struct radeon_surf *surf = &img->planes[0].surface;
            CHECK(surf->total_size > 0);
            if (depth_fmts[fi].has_depth) {
               CHECK(surf->surf_size > 0);
               /* 1D depth disables HTILE/HiZ (including GFX12 chip_rev == 1). */
               CHECK((surf->flags & RADEON_SURF_NO_HTILE) != 0);
               CHECK((surf->flags & RADEON_SURF_TC_COMPATIBLE_HTILE) == 0);
               CHECK(surf->meta_size == 0);
               CHECK(surf->u.gfx9.zs.hiz.size == 0);
            }
            if (depth_fmts[fi].has_stencil) {
               /* Unconditional check: stencil_surf_size is populated even for stencil-only S8_UINT. */
               CHECK(surf->stencil_surf_size > 0);
            }
            if (p->gfx_level < GFX12) {
               /* Must derive micro_tile_mode and displayability from stencil_swizzle_mode when stencil-only. */
               CHECK(surf->micro_tile_mode == RADEON_MICRO_MODE_DEPTH);
               CHECK(!surf->is_displayable);
               CHECK(!surf->is_linear);
            }
            CHECK(!radv_use_tc_compat_htile_for_image(dev, img, depth_fmts[fi].format));
            free(img);
         }
      }

      /* Unsupported D24 formats must stay rejected for 1D on every GFX generation. */
      for (unsigned ui = 0; ui < ARRAY_SIZE(unsupported_d24); ui++) {
         CHECK(query_image_fmt(pdev, unsupported_d24[ui], VK_IMAGE_TYPE_1D, VK_IMAGE_TILING_OPTIMAL, usage, 0, NULL) ==
               VK_ERROR_FORMAT_NOT_SUPPORTED);
      }

      free(dev);
      destroy_pdev(pdev);
   }
}

static void
test_sparse_single_aspect_depth(void)
{
   static const struct {
      VkFormat format;
      uint32_t gran_w;
      uint32_t gran_h;
   } sparse_fmts[] = {
      {VK_FORMAT_D16_UNORM, 256, 128},
      {VK_FORMAT_D32_SFLOAT, 128, 128},
   };
   static const VkFormat rejected_sparse_zs[] = {
      VK_FORMAT_D16_UNORM_S8_UINT,
      VK_FORMAT_D32_SFLOAT_S8_UINT,
      VK_FORMAT_S8_UINT,
      VK_FORMAT_X8_D24_UNORM_PACK32,
      VK_FORMAT_D24_UNORM_S8_UINT,
   };
   enum tail_expect {
      TAIL_NONE,
      TAIL_ALL,
      TAIL_PARTIAL,
   };
   static const struct {
      unsigned width;
      unsigned height;
      unsigned levels;
      unsigned layers;
      enum tail_expect tail;
   } shapes[] = {
      {1, 1, 1, 1, TAIL_NONE},
      {16, 2, 1, 1, TAIL_NONE},
      {5, 256, 1, 1, TAIL_NONE},
      {16, 2, 2, 1, TAIL_ALL},
      {64, 64, 4, 2, TAIL_ALL},
      {512, 512, 6, 1, TAIL_PARTIAL},
      {256, 256, 4, 2, TAIL_PARTIAL},
   };
   const VkImageCreateFlags sparse_flags =
      VK_IMAGE_CREATE_SPARSE_BINDING_BIT | VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT | VK_IMAGE_CREATE_SPARSE_ALIASED_BIT;
   const VkImageUsageFlags usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;

   for (unsigned pi = 0; pi < ARRAY_SIZE(profiles); pi++) {
      const struct gfx_profile *p = &profiles[pi];
      struct radv_physical_device *pdev = make_pdev(p);
      struct radv_device *dev = pdev ? make_dev(pdev) : NULL;
      CHECK(pdev != NULL && dev != NULL);
      if (!pdev || !dev) {
         free(dev);
         destroy_pdev(pdev);
         continue;
      }

      const bool expect_sparse = p->gfx_level >= GFX9;
      for (unsigned fi = 0; fi < ARRAY_SIZE(sparse_fmts); fi++) {
         VkImageFormatProperties props = {0};
         VkImageCompressionPropertiesEXT comp = {0};
         VkResult r = query_image_fmt_ext(pdev, sparse_fmts[fi].format, VK_IMAGE_TYPE_2D, VK_IMAGE_TILING_OPTIMAL,
                                          usage, sparse_flags, NULL, &props, &comp);
         CHECK(r == (expect_sparse ? VK_SUCCESS : VK_ERROR_FORMAT_NOT_SUPPORTED));
         if (expect_sparse && r == VK_SUCCESS) {
            CHECK(props.sampleCounts == VK_SAMPLE_COUNT_1_BIT);
            CHECK(comp.imageCompressionFlags == VK_IMAGE_COMPRESSION_DISABLED_EXT);
         }

         /* SPARSE_BINDING alone (without SPARSE_RESIDENCY) stays admitted on all profiles when sparse is enabled. */
         VkImageFormatProperties bind_only_props = {0};
         CHECK(query_image_fmt(pdev, sparse_fmts[fi].format, VK_IMAGE_TYPE_2D, VK_IMAGE_TILING_OPTIMAL, usage,
                               VK_IMAGE_CREATE_SPARSE_BINDING_BIT, &bind_only_props) == VK_SUCCESS);

         /* Non-sparse 2D depth contrast: compression reports DEFAULT_EXT when use_hiz is enabled. */
         VkImageCompressionPropertiesEXT non_sparse_comp = {0};
         CHECK(query_image_fmt_ext(pdev, sparse_fmts[fi].format, VK_IMAGE_TYPE_2D, VK_IMAGE_TILING_OPTIMAL, usage, 0,
                                   NULL, NULL, &non_sparse_comp) == VK_SUCCESS);
         CHECK(non_sparse_comp.imageCompressionFlags == VK_IMAGE_COMPRESSION_DEFAULT_EXT);

         /* 1D sparse depth, linear sparse depth, and DRM-modifier sparse depth must remain rejected. */
         CHECK(query_image_fmt(pdev, sparse_fmts[fi].format, VK_IMAGE_TYPE_1D, VK_IMAGE_TILING_OPTIMAL, usage,
                               sparse_flags, NULL) == VK_ERROR_FORMAT_NOT_SUPPORTED);
         CHECK(query_image_fmt(pdev, sparse_fmts[fi].format, VK_IMAGE_TYPE_2D, VK_IMAGE_TILING_LINEAR, usage,
                               sparse_flags, NULL) == VK_ERROR_FORMAT_NOT_SUPPORTED);
         const VkPhysicalDeviceImageDrmFormatModifierInfoEXT mod_info = {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_DRM_FORMAT_MODIFIER_INFO_EXT,
            .drmFormatModifier = DRM_FORMAT_MOD_LINEAR,
            .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
         };
         CHECK(query_image_fmt_ext(pdev, sparse_fmts[fi].format, VK_IMAGE_TYPE_2D,
                                   VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT, usage, sparse_flags, &mod_info, NULL,
                                   NULL) == VK_ERROR_FORMAT_NOT_SUPPORTED);

         /* Query sparse image format properties: aspectMask must be DEPTH_BIT, never COLOR_BIT. */
         const VkPhysicalDeviceSparseImageFormatInfo2 sinfo = {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SPARSE_IMAGE_FORMAT_INFO_2,
            .format = sparse_fmts[fi].format,
            .type = VK_IMAGE_TYPE_2D,
            .samples = VK_SAMPLE_COUNT_1_BIT,
            .usage = usage,
            .tiling = VK_IMAGE_TILING_OPTIMAL,
         };
         uint32_t count = 0;
         radv_GetPhysicalDeviceSparseImageFormatProperties2(radv_physical_device_to_handle(pdev), &sinfo, &count, NULL);
         CHECK(count == (expect_sparse ? 1u : 0u));
         if (expect_sparse && count == 1u) {
            VkSparseImageFormatProperties2 sprops = {
               .sType = VK_STRUCTURE_TYPE_SPARSE_IMAGE_FORMAT_PROPERTIES_2,
            };
            radv_GetPhysicalDeviceSparseImageFormatProperties2(radv_physical_device_to_handle(pdev), &sinfo, &count,
                                                               &sprops);
            CHECK(count == 1u);
            CHECK(sprops.properties.aspectMask == VK_IMAGE_ASPECT_DEPTH_BIT);
            CHECK(sprops.properties.imageGranularity.width == sparse_fmts[fi].gran_w);
            CHECK(sprops.properties.imageGranularity.height == sparse_fmts[fi].gran_h);
            CHECK(sprops.properties.imageGranularity.depth == 1u);
         }

         /* MSAA sparse depth must return 0 properties. */
         VkPhysicalDeviceSparseImageFormatInfo2 msaa_info = sinfo;
         msaa_info.samples = VK_SAMPLE_COUNT_4_BIT;
         uint32_t msaa_count = 7;
         radv_GetPhysicalDeviceSparseImageFormatProperties2(radv_physical_device_to_handle(pdev), &msaa_info,
                                                            &msaa_count, NULL);
         CHECK(msaa_count == 0u);

         if (!p->has_addrlib || !pdev->addrlib)
            continue;

         /* Non-sparse 2D 512x512 contrast: verifies HTILE/HiZ genuinely activates on this profile. */
         {
            VkResult cres = VK_ERROR_UNKNOWN;
            struct radv_image *cimg = init_test_image_layout(dev, sparse_fmts[fi].format, VK_IMAGE_TYPE_2D, 512, 512,
                                                             1, 1, usage, 0, &cres);
            CHECK(cimg != NULL && cres == VK_SUCCESS);
            if (cimg) {
               const struct radeon_surf *csurf = &cimg->planes[0].surface;
               CHECK((csurf->flags & RADEON_SURF_NO_HTILE) == 0);
               if (p->gfx_level < GFX12) {
                  CHECK(csurf->meta_size > 0);
                  CHECK(radv_use_tc_compat_htile_for_image(dev, cimg, sparse_fmts[fi].format));
               } else {
                  CHECK(csurf->u.gfx9.zs.hiz.size > 0);
               }
               free(cimg);
            }
         }

         for (unsigned si = 0; si < ARRAY_SIZE(shapes); si++) {
            /* Exercise real radv_image_init_layout() -> radv_get_surface_flags() -> ac_compute_surface(). */
            VkResult lres = VK_ERROR_UNKNOWN;
            struct radv_image *img = init_test_image_layout(dev, sparse_fmts[fi].format, VK_IMAGE_TYPE_2D,
                                                            shapes[si].width, shapes[si].height, shapes[si].levels,
                                                            shapes[si].layers, usage, sparse_flags, &lres);
            CHECK(img != NULL && lres == VK_SUCCESS);
            if (!img)
               continue;

            const struct radeon_surf *surf = &img->planes[0].surface;
            CHECK((surf->flags & RADEON_SURF_PRT) != 0);
            CHECK((surf->flags & RADEON_SURF_NO_HTILE) != 0);
            CHECK((surf->flags & RADEON_SURF_TC_COMPATIBLE_HTILE) == 0);
            CHECK(surf->surf_size >= 65536 && (surf->surf_size & 65535) == 0);
            CHECK(surf->surf_alignment_log2 >= 16);
            CHECK(surf->prt_tile_width == sparse_fmts[fi].gran_w);
            CHECK(surf->prt_tile_height == sparse_fmts[fi].gran_h);
            CHECK(surf->prt_tile_depth == 1);
            CHECK(surf->u.gfx9.prt_level_pitch[0] > 0);
            CHECK(surf->u.gfx9.surf_slice_size >= 65536 && (surf->u.gfx9.surf_slice_size & 65535) == 0);
            CHECK(surf->tile_swizzle == 0);
            CHECK(surf->meta_size == 0);
            CHECK(surf->u.gfx9.zs.hiz.size == 0);
            if (p->gfx_level == GFX9)
               CHECK(surf->u.gfx9.swizzle_mode == ADDR_SW_64KB_Z_T);
            else if (p->gfx_level < GFX12)
               CHECK(surf->u.gfx9.swizzle_mode == ADDR_SW_64KB_Z_X);
            else
               CHECK(surf->u.gfx9.swizzle_mode == ADDR3_64KB_2D);
            if (p->gfx_level < GFX12) {
               CHECK(surf->micro_tile_mode == RADEON_MICRO_MODE_DEPTH);
               CHECK(!surf->is_displayable);
            }
            if (shapes[si].tail == TAIL_NONE)
               CHECK(surf->first_mip_tail_level == shapes[si].levels);
            else if (shapes[si].tail == TAIL_ALL)
               CHECK(surf->first_mip_tail_level == 0);
            else
               CHECK(surf->first_mip_tail_level > 0 && surf->first_mip_tail_level < shapes[si].levels);

            const VkImageSparseMemoryRequirementsInfo2 req_info = {
               .sType = VK_STRUCTURE_TYPE_IMAGE_SPARSE_MEMORY_REQUIREMENTS_INFO_2,
               .image = radv_image_to_handle(img),
            };
            uint32_t req_count = 1;
            VkSparseImageMemoryRequirements2 req = {
               .sType = VK_STRUCTURE_TYPE_SPARSE_IMAGE_MEMORY_REQUIREMENTS_2,
            };
            radv_GetImageSparseMemoryRequirements2(radv_device_to_handle(dev), &req_info, &req_count, &req);
            CHECK(req_count == 1u);
            CHECK(req.memoryRequirements.formatProperties.aspectMask == VK_IMAGE_ASPECT_DEPTH_BIT);
            CHECK(req.memoryRequirements.formatProperties.imageGranularity.width == sparse_fmts[fi].gran_w);
            CHECK(req.memoryRequirements.formatProperties.imageGranularity.height == sparse_fmts[fi].gran_h);
            CHECK(req.memoryRequirements.formatProperties.imageGranularity.depth == 1u);
            CHECK(req.memoryRequirements.imageMipTailFirstLod == surf->first_mip_tail_level);
            if (shapes[si].tail == TAIL_NONE) {
               CHECK(req.memoryRequirements.imageMipTailSize == 0);
               CHECK(req.memoryRequirements.imageMipTailOffset == 0);
               CHECK(req.memoryRequirements.imageMipTailStride == 0);
            } else {
               CHECK(req.memoryRequirements.imageMipTailSize == 65536);
               CHECK(req.memoryRequirements.imageMipTailOffset ==
                     (surf->u.gfx9.prt_level_offset[surf->first_mip_tail_level] & ~65535ull));
               CHECK(req.memoryRequirements.imageMipTailStride == surf->u.gfx9.surf_slice_size);
            }

            /* Sparse residency depth must never select TC-compatible HTILE. */
            CHECK(!radv_use_tc_compat_htile_for_image(dev, img, sparse_fmts[fi].format));
            free(img);
         }
      }

      /* Negative control: when sparse is disabled on the device, sparse depth must be rejected. */
      pdev->info.has_sparse = false;
      CHECK(query_image_fmt(pdev, VK_FORMAT_D32_SFLOAT, VK_IMAGE_TYPE_2D, VK_IMAGE_TILING_OPTIMAL, usage, sparse_flags,
                            NULL) == VK_ERROR_FORMAT_NOT_SUPPORTED);
      CHECK(query_image_fmt(pdev, VK_FORMAT_D32_SFLOAT, VK_IMAGE_TYPE_2D, VK_IMAGE_TILING_OPTIMAL, usage,
                            VK_IMAGE_CREATE_SPARSE_BINDING_BIT, NULL) == VK_ERROR_FORMAT_NOT_SUPPORTED);
      pdev->info.has_sparse = true;

      /* Dual-aspect D+S, stencil-only, and unsupported D24 sparse residency must stay rejected on every GFX generation. */
      for (unsigned ri = 0; ri < ARRAY_SIZE(rejected_sparse_zs); ri++) {
         CHECK(query_image_fmt(pdev, rejected_sparse_zs[ri], VK_IMAGE_TYPE_2D, VK_IMAGE_TILING_OPTIMAL, usage,
                               sparse_flags, NULL) == VK_ERROR_FORMAT_NOT_SUPPORTED);
      }

      /* Color sparse residency aspectMask remains VK_IMAGE_ASPECT_COLOR_BIT. */
      {
         const VkPhysicalDeviceSparseImageFormatInfo2 cinfo = {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SPARSE_IMAGE_FORMAT_INFO_2,
            .format = VK_FORMAT_R8G8B8A8_UNORM,
            .type = VK_IMAGE_TYPE_2D,
            .samples = VK_SAMPLE_COUNT_1_BIT,
            .usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
            .tiling = VK_IMAGE_TILING_OPTIMAL,
         };
         uint32_t ccount = 1;
         VkSparseImageFormatProperties2 cprops = {
            .sType = VK_STRUCTURE_TYPE_SPARSE_IMAGE_FORMAT_PROPERTIES_2,
         };
         radv_GetPhysicalDeviceSparseImageFormatProperties2(radv_physical_device_to_handle(pdev), &cinfo, &ccount,
                                                            &cprops);
         CHECK(ccount == 1u && cprops.properties.aspectMask == VK_IMAGE_ASPECT_COLOR_BIT);
      }

      free(dev);
      destroy_pdev(pdev);
   }
}

static VkResult
unused_bindable_context(struct radeon_winsys *ws, enum radeon_ctx_priority priority, struct radeon_winsys_ctx **ctx)
{
   return VK_ERROR_INITIALIZATION_FAILED;
}

static void
test_sparse_queue_families(void)
{
   const struct gfx_profile targets[] = {
      {.gfx_level = GFX10, .family = CHIP_GFX1013},
      {.gfx_level = GFX11, .family = CHIP_PHOENIX},
   };
   for (unsigned i = 0; i < ARRAY_SIZE(targets); i++) {
      struct radv_physical_device *pdev = make_pdev(&targets[i]);
      CHECK(pdev != NULL);
      if (!pdev)
         continue;
      struct radeon_winsys ws = {
         .ctx_create_bindable = unused_bindable_context,
         .no_gang_submit = targets[i].gfx_level < GFX11,
      };
      pdev->ws = &ws;
      pdev->info.ip[AMD_IP_GFX].num_queues = 1;
      for (unsigned mode = 0; mode < 4; mode++) {
         const bool compute = mode & 1;
         const bool bound = mode & 2;
         test_instance.bc250_bound_queues = bound;
         pdev->info.has_bc250_compute_node = compute;
         pdev->info.ip[AMD_IP_COMPUTE].num_queues = compute;
         VkQueueFamilyProperties2 props[6] = {0};
         for (unsigned k = 0; k < ARRAY_SIZE(props); k++)
            props[k].sType = VK_STRUCTURE_TYPE_QUEUE_FAMILY_PROPERTIES_2;
         uint32_t count = ARRAY_SIZE(props);
         radv_GetPhysicalDeviceQueueFamilyProperties2(radv_physical_device_to_handle(pdev), &count, props);
         CHECK(count == (compute ? 2 : 1));
         for (uint32_t j = 0; j < count; j++) {
            const VkQueueFamilyProperties *q = &props[j].queueFamilyProperties;
            const VkQueueFlags required = VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT | VK_QUEUE_SPARSE_BINDING_BIT;
            CHECK((q->queueFlags & required) == required);
            CHECK(!!(q->queueFlags & VK_QUEUE_GRAPHICS_BIT) == (j == 0));
            CHECK(q->queueCount == (bound ? (j ? RADV_BC250_BOUND_COMPUTE_QUEUES : RADV_BC250_BOUND_GENERAL_QUEUES) : 1));
         }
      }
      test_instance.bc250_bound_queues = false;
      destroy_pdev(pdev);
   }
}

int
main(void)
{
   setvbuf(stdout, NULL, _IONBF, 0);
   setvbuf(stderr, NULL, _IONBF, 0);
   test_1d_depth_format_and_surfaces();
   test_sparse_single_aspect_depth();
   test_sparse_queue_families();
   printf("radv_depth_1d_and_sparse_test: %u checks, %u failures\n", checks, failures);
   return failures ? 1 : 0;
}
