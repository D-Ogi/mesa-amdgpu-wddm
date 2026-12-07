/* SPDX-License-Identifier: MIT
 *
 * BD-430: the surface description queries of radv_bc250_surface.h. radv_instance.c gives them for
 * vk_icdGetInstanceProcAddr with a NULL instance. Both read state only.
 */
#include "radv_bc250_surface.h"

#include <string.h>

#include "ac_surface.h"
#include "radv_bc250.h"
#include "radv_device.h"
#include "radv_image.h"
#include "radv_physical_device.h"

/* Gfx10Lib of addrlib: the generations whose equations the D3D12 driver was checked against. */
static bool
radv_bc250_surface_generation(const struct radv_physical_device *pdev)
{
   return (pdev->info.gfx_level == GFX10 || pdev->info.gfx_level == GFX10_3) && pdev->addrlib;
}

VKAPI_ATTR VkResult VKAPI_CALL
radv_bc250_get_surface_equations(VkPhysicalDevice physical_device, struct bc250_surface_equations *info,
                                 struct bc250_surface_equation *equations)
{
   VK_FROM_HANDLE(radv_physical_device, pdev, physical_device);

   if (!pdev || !info || info->revision != BC250_SURFACE_REVISION || info->size != sizeof(*info) ||
       (info->capacity && !equations))
      return VK_ERROR_INITIALIZATION_FAILED;

   if (!radv_bc250_surface_generation(pdev)) {
      info->count = 0;
      return VK_ERROR_FEATURE_NOT_PRESENT;
   }

   const unsigned count = ac_addrlib_num_equations(pdev->addrlib);
   const unsigned copied = MIN2(count, info->capacity);
   for (unsigned i = 0; i < copied; i++) {
      struct ac_surface_equation e;
      struct bc250_surface_equation *out = &equations[i];

      ac_addrlib_get_equation(pdev->addrlib, i, &e);
      memset(out, 0, sizeof(*out));
      out->num_bits = e.num_bits;
      out->flags = e.stacked_depth_slices ? BC250_SURFACE_EQUATION_STACKED_DEPTH_SLICES : 0;
      for (unsigned c = 0; c < BC250_SURFACE_EQUATION_TERMS; c++) {
         for (unsigned b = 0; b < e.num_bits; b++) {
            out->terms[c][b].valid = e.terms[c][b].valid;
            out->terms[c][b].channel = e.terms[c][b].channel;
            out->terms[c][b].index = e.terms[c][b].index;
         }
      }
   }
   info->count = count;
   return copied < count ? VK_INCOMPLETE : VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
radv_bc250_get_image_surface(VkDevice _device, VkImage _image, struct bc250_image_surface *out)
{
   if (!_device || !_image || !out || out->revision != BC250_SURFACE_REVISION || out->size != sizeof(*out))
      return VK_ERROR_INITIALIZATION_FAILED;

   VK_FROM_HANDLE(radv_device, device, _device);
   VK_FROM_HANDLE(radv_image, image, _image);
   const struct radv_physical_device *pdev = radv_device_physical(device);

   memset((uint8_t *)out + offsetof(struct bc250_image_surface, swizzle_mode), 0,
          sizeof(*out) - offsetof(struct bc250_image_surface, swizzle_mode));

   if (!radv_bc250_surface_generation(pdev) || image->plane_count != 1 || image->vk.samples != VK_SAMPLE_COUNT_1_BIT ||
       (image->vk.aspects & (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT)) ||
       image->vk.tiling == VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT ||
       (image->planes[0].surface.flags & RADEON_SURF_Z_OR_SBUFFER))
      return VK_ERROR_FEATURE_NOT_PRESENT;

   /* The config that radv_surface_init (radv_image.c) gave ac_compute_surface for this surface. */
   const struct radeon_surf *surf = &image->planes[0].surface;
   const uint32_t type = RADEON_SURF_GET(surf->flags, TYPE);
   struct ac_surf_config config;
   memset(&config, 0, sizeof(config));
   config.info = radv_get_ac_surf_info(device, image);
   config.is_1d = type == RADEON_SURF_TYPE_1D || type == RADEON_SURF_TYPE_1D_ARRAY;
   config.is_3d = type == RADEON_SURF_TYPE_3D;
   config.is_cube = type == RADEON_SURF_TYPE_CUBEMAP;
   config.is_array = type == RADEON_SURF_TYPE_1D_ARRAY || type == RADEON_SURF_TYPE_2D_ARRAY;
   config.blk_w = surf->blk_w;
   config.blk_h = surf->blk_h;
   config.bpe = surf->bpe;
   config.surf_flags = surf->flags;
   config.modifier = surf->modifier;

   struct ac_surface_gfx10_layout layout;
   if (!ac_surface_get_gfx10_layout(pdev->addrlib, &pdev->info, surf, &config, &layout))
      return VK_ERROR_FEATURE_NOT_PRESENT;

   out->swizzle_mode = layout.swizzle_mode;
   out->resource_type = layout.resource_type;
   out->bpe = layout.bpe;
   out->element_width = layout.blk_w;
   out->element_height = layout.blk_h;
   out->equation_index = layout.equation_index == AC_SURFACE_NO_EQUATION ? BC250_SURFACE_NO_EQUATION
                                                                        : layout.equation_index;
   out->tile_swizzle = surf->tile_swizzle;
   out->block_width = layout.block_width;
   out->block_height = layout.block_height;
   out->block_slices = layout.block_slices;
   out->first_mip_in_tail = layout.first_mip_in_tail;
   out->level_count = layout.levels;
   out->slice_count = layout.slices;
   out->metadata = (radv_image_has_dcc(image) ? BC250_SURFACE_METADATA_DCC : 0) |
                   (radv_image_has_cmask(image) ? BC250_SURFACE_METADATA_CMASK : 0) |
                   (radv_image_has_fmask(image) ? BC250_SURFACE_METADATA_FMASK : 0) |
                   (radv_image_has_htile(image) ? BC250_SURFACE_METADATA_HTILE : 0);
   out->surface_size = layout.surf_size;
   out->slice_size = layout.slice_size;
   out->surface_offset = surf->u.gfx9.surf_offset;
   for (unsigned i = 0; i < layout.levels; i++) {
      out->levels[i].offset = layout.level[i].offset;
      out->levels[i].macro_block_offset = layout.level[i].macro_block_offset;
      out->levels[i].pitch = layout.level[i].pitch;
      out->levels[i].height = layout.level[i].height;
      out->levels[i].depth = layout.level[i].depth;
      out->levels[i].mip_tail_offset = layout.level[i].mip_tail_offset;
      out->levels[i].mip_tail_x = layout.level[i].mip_tail_x;
      out->levels[i].mip_tail_y = layout.level[i].mip_tail_y;
      out->levels[i].mip_tail_z = layout.level[i].mip_tail_z;
   }
   return VK_SUCCESS;
}
