/* Copyright (c) 2026 D-Ogi */
/* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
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
#include "vk_format.h"

/* GFX10+ (Addr2 on GFX10/10.3/11/11.5, Addr3 on GFX12/13+): every generation whose addrlib exposes
 * swizzle equations. */
static bool
radv_bc250_surface_generation(const struct radv_physical_device *pdev)
{
   return pdev->info.gfx_level >= GFX10 && pdev->addrlib && ac_addrlib_num_equations(pdev->addrlib) > 0;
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

static VkResult
radv_bc250_fill_image_plane_surface(struct radv_device *device, const struct radv_image *image, uint32_t plane,
                                    struct bc250_image_surface *out)
{
   const struct radv_physical_device *pdev = radv_device_physical(device);

   if (!radv_bc250_surface_generation(pdev) || image->plane_count == 0 ||
       image->plane_count > BC250_SURFACE_MAX_PLANES || plane >= image->plane_count ||
       (image->plane_count > 1 && image->disjoint) || image->vk.samples != VK_SAMPLE_COUNT_1_BIT ||
       (image->vk.aspects & (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT)) ||
       image->vk.tiling == VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT)
      return VK_ERROR_FEATURE_NOT_PRESENT;

   const struct radeon_surf *surf = &image->planes[plane].surface;
   if (surf->flags & RADEON_SURF_Z_OR_SBUFFER)
      return VK_ERROR_FEATURE_NOT_PRESENT;

   if (image->plane_count > 1 && image->plane_count != vk_format_get_plane_count(image->vk.format))
      return VK_ERROR_FEATURE_NOT_PRESENT;

   /* The config that radv_surface_init (radv_image.c) gave ac_compute_surface for this plane. */
   const uint32_t type = RADEON_SURF_GET(surf->flags, TYPE);
   struct ac_surf_config config;
   memset(&config, 0, sizeof(config));
   config.info = radv_get_ac_surf_info(device, image);
   if (image->plane_count > 1) {
      config.info.width = vk_format_get_plane_width(image->vk.format, plane, config.info.width);
      config.info.height = vk_format_get_plane_height(image->vk.format, plane, config.info.height);
   }
   config.is_1d = type == RADEON_SURF_TYPE_1D || type == RADEON_SURF_TYPE_1D_ARRAY;
   config.is_3d = type == RADEON_SURF_TYPE_3D;
   config.is_cube = type == RADEON_SURF_TYPE_CUBEMAP;
   config.is_array = type == RADEON_SURF_TYPE_1D_ARRAY || type == RADEON_SURF_TYPE_2D_ARRAY;
   config.blk_w = surf->blk_w;
   config.blk_h = surf->blk_h;
   config.bpe = surf->bpe;
   config.surf_flags = surf->flags;
   config.modifier = surf->modifier;

   struct ac_surface_layout layout;
   if (!ac_surface_get_layout(pdev->addrlib, &pdev->info, surf, &config, &layout))
      return VK_ERROR_FEATURE_NOT_PRESENT;

   const bool has_dcc = pdev->info.gfx_level >= GFX12
                           ? surf->u.gfx9.gfx12_enable_dcc
                           : (!(surf->flags & RADEON_SURF_Z_OR_SBUFFER) && surf->meta_offset != 0);
   const bool has_cmask = surf->cmask_offset != 0;
   const bool has_fmask = surf->fmask_offset != 0;
   const bool has_htile = (surf->flags & RADEON_SURF_Z_OR_SBUFFER) && surf->meta_size != 0;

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
   out->metadata = (has_dcc ? BC250_SURFACE_METADATA_DCC : 0) |
                   (has_cmask ? BC250_SURFACE_METADATA_CMASK : 0) |
                   (has_fmask ? BC250_SURFACE_METADATA_FMASK : 0) |
                   (has_htile ? BC250_SURFACE_METADATA_HTILE : 0);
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

VKAPI_ATTR VkResult VKAPI_CALL
radv_bc250_get_image_surface(VkDevice _device, VkImage _image, struct bc250_image_surface *out)
{
   if (!_device || !_image || !out || out->revision != BC250_SURFACE_REVISION || out->size != sizeof(*out))
      return VK_ERROR_INITIALIZATION_FAILED;

   VK_FROM_HANDLE(radv_device, device, _device);
   VK_FROM_HANDLE(radv_image, image, _image);

   memset((uint8_t *)out + offsetof(struct bc250_image_surface, swizzle_mode), 0,
          sizeof(*out) - offsetof(struct bc250_image_surface, swizzle_mode));

   if (image->plane_count != 1)
      return VK_ERROR_FEATURE_NOT_PRESENT;

   return radv_bc250_fill_image_plane_surface(device, image, 0, out);
}

#if defined(AMDGPU_WDDM_LAB_FLAVOUR) && defined(_WIN64) && defined(__x86_64__)
VKAPI_ATTR VkResult VKAPI_CALL
radv_bc250_get_window_image_surface(VkDevice _device, VkImage _image, struct bc250_image_surface *out)
{
   if (!_device || !_image || !out || out->revision != BC250_SURFACE_REVISION || out->size != sizeof(*out))
      return VK_ERROR_INITIALIZATION_FAILED;

   VK_FROM_HANDLE(radv_device, device, _device);
   VK_FROM_HANDLE(radv_image, image, _image);
   if (image->vk.base.device != &device->vk || !image->window_image_v1 || image->plane_count != 1 ||
       !(image->planes[0].surface.flags & RADEON_SURF_SHAREABLE))
      return VK_ERROR_FEATURE_NOT_PRESENT;

   VkResult result = radv_bc250_get_image_surface(_device, _image, out);
   if (result != VK_SUCCESS)
      return result;

   if (!out->swizzle_mode || out->tile_swizzle || out->metadata || out->surface_offset)
      return VK_ERROR_FEATURE_NOT_PRESENT;

   return VK_SUCCESS;
}
#endif

VKAPI_ATTR VkResult VKAPI_CALL
radv_bc250_get_image_plane_surface(VkDevice _device, VkImage _image, uint32_t plane, uint32_t *out_plane_count,
                                   struct bc250_image_surface *out)
{
   if (!_device || !_image || !out || out->revision != BC250_SURFACE_REVISION || out->size != sizeof(*out))
      return VK_ERROR_INITIALIZATION_FAILED;

   VK_FROM_HANDLE(radv_device, device, _device);
   VK_FROM_HANDLE(radv_image, image, _image);

   if (out_plane_count)
      *out_plane_count = 0;
   memset((uint8_t *)out + offsetof(struct bc250_image_surface, swizzle_mode), 0,
          sizeof(*out) - offsetof(struct bc250_image_surface, swizzle_mode));

   const VkResult r = radv_bc250_fill_image_plane_surface(device, image, plane, out);
   if (r == VK_SUCCESS && out_plane_count)
      *out_plane_count = image->plane_count;
   return r;
}
