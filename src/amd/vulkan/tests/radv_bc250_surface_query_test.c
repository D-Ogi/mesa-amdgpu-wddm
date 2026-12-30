/* Copyright (c) 2026 D-Ogi */
/* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
 *
 * BD-430: bc250GetSurfaceEquations and bc250GetImageSurface (radv_bc250_surface.h), reached as the vkd3d-proton
 * engine reaches them: vk_icdGetInstanceProcAddr with a NULL instance. The physical device, the device and the
 * images are made by hand (zeroed structs with their object types). The physical device has the real addrlib of
 * gfx1013 (family 0x8F, external revision 0x84, GB_ADDR_CONFIG 0x00100044, the values of the WDDM winsys), and
 * each image has a surface that ac_compute_surface laid out, as radv_image_create does.
 *
 * Checked:
 *   - both names route to the queries through both GetInstanceProcAddr entries with a NULL instance;
 *   - a NULL argument, a revision or a size other than revision 1 and the size of the structure:
 *     VK_ERROR_INITIALIZATION_FAILED, nothing written;
 *   - the equation count with capacity 0, VK_INCOMPLETE for a short array, VK_SUCCESS for the whole table;
 *   - refusals with zeroed outputs: two samples, a depth format, two planes, a DRM format modifier, a device of
 *     another generation, a surface whose recorded size is not the one addrlib gives;
 *   - the reported metadata bits of an image with DCC and CMASK offsets;
 *   - for every image of the set (element sizes 1 to 16 bytes, BC1 and BC3, 1D, 2D, 2D arrays, cubes and 3D,
 *     full mip chains, LINEAR, the mode ac_compute_surface prefers, and every forced 4 KiB and 64 KiB mode that
 *     addrlib accepts, each forced mode also as an aliased surface): the address of each element of each level
 *     and each layer, computed from the answer by the rule of the header (surface_address below), is the address
 *     of Addr2ComputeSurfaceAddrFromCoord, and, for a surface without a tile swizzle, the element is there after
 *     ac_surface_copy_mem_to_surface (the host image copy of RADV) wrote it, and the copy wrote nothing outside
 *     the surface. RADV gives no tile swizzle to an image that it copies on the host or to an aliased image, and
 *     ac_surface gives addrlib's copy the tile swizzle in 256-byte units, which the copy XORs into the byte offset
 *     (addrswizzler.cpp), so the copy is no oracle for a surface with one;
 *   - a refusal of a surface that ac_compute_surface laid out is correct only where addrlib gives the surface no
 *     equation (the 1D surfaces of some *_X modes); it is counted, not failed.
 *
 * Built and run by tools/build/radv-surface-query-test.py of the driver repository: the test, radv_instance.c,
 * radv_image.c, ac_surface.c and radv_bc250_surface.c (when it exists) are compiled from this tree with the
 * build's own flags and linked with the build's static libraries and /FORCE:UNRESOLVED, because the rest of
 * RADV needs the whole driver and none of it runs here.
 */
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ac_drm_fourcc.h"
#include "ac_gpu_info.h"
#include "ac_surface.h"
#include "addrlib/inc/addrinterface.h"
#include "radv_bc250_surface.h"
#include "radv_device.h"
#include "radv_image.h"
#include "radv_physical_device.h"
#include "vk_format.h"

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL radv_GetInstanceProcAddr(VkInstance instance, const char *pName);
VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL vk_icdGetInstanceProcAddr(VkInstance instance, const char *pName);

static int checks, failures;

static void
check(bool ok, const char *what)
{
   checks++;
   if (!ok) {
      failures++;
      printf("FAIL %s\n", what);
   } else {
      printf("PASS %s\n", what);
   }
}

static struct radv_physical_device *pdev;
static struct radv_device *device;
static PFN_bc250_get_surface_equations get_equations;
static PFN_bc250_get_image_surface get_surface;
static PFN_bc250_get_image_plane_surface get_plane_surface;
static struct bc250_surface_equation *equations;
static uint32_t equation_count;

struct format_case {
   VkFormat format;
   unsigned bpe, blk;
};

static const struct format_case formats[] = {
   {VK_FORMAT_R8_UNORM, 1, 1},
   {VK_FORMAT_R8G8_UNORM, 2, 1},
   {VK_FORMAT_R8G8B8A8_UNORM, 4, 1},
   {VK_FORMAT_R16G16B16A16_SFLOAT, 8, 1},
   {VK_FORMAT_R32G32B32A32_SFLOAT, 16, 1},
   {VK_FORMAT_BC1_RGBA_UNORM_BLOCK, 8, 4},
   {VK_FORMAT_BC3_UNORM_BLOCK, 16, 4},
};

struct shape {
   VkImageType type;
   bool cube;
   unsigned w, h, d, layers, levels;
};

static unsigned
level_dim(unsigned v, unsigned level)
{
   return MAX2(v >> level, 1u);
}

static struct radv_image *
make_image(const struct format_case *f, const struct shape *s, enum radeon_surf_mode mode, uint64_t flags,
           int forced_mode)
{
   struct radv_image *image = calloc(1, sizeof(*image) + sizeof(struct radv_image_plane));
   image->vk.base.type = VK_OBJECT_TYPE_IMAGE;
   image->vk.image_type = s->type;
   image->vk.format = f->format;
   image->vk.extent = (VkExtent3D){s->w, s->h, s->d};
   image->vk.mip_levels = s->levels;
   image->vk.array_layers = s->layers;
   image->vk.samples = VK_SAMPLE_COUNT_1_BIT;
   image->vk.tiling = mode == RADEON_SURF_MODE_LINEAR_ALIGNED ? VK_IMAGE_TILING_LINEAR : VK_IMAGE_TILING_OPTIMAL;
   image->vk.aspects = VK_IMAGE_ASPECT_COLOR_BIT;
#if DETECT_OS_LINUX || DETECT_OS_BSD
   image->vk.drm_format_mod = DRM_FORMAT_MOD_INVALID;
#endif
   image->plane_count = 1;
   image->planes[0].format = f->format;

   struct radeon_surf *surf = &image->planes[0].surface;
   const unsigned type = s->type == VK_IMAGE_TYPE_3D   ? RADEON_SURF_TYPE_3D
                         : s->type == VK_IMAGE_TYPE_1D ? (s->layers > 1 ? RADEON_SURF_TYPE_1D_ARRAY : RADEON_SURF_TYPE_1D)
                         : s->cube                     ? RADEON_SURF_TYPE_CUBEMAP
                         : s->layers > 1               ? RADEON_SURF_TYPE_2D_ARRAY
                                                       : RADEON_SURF_TYPE_2D;
   surf->blk_w = f->blk;
   surf->blk_h = f->blk;
   surf->bpe = f->bpe;
   surf->modifier = DRM_FORMAT_MOD_INVALID;
   surf->flags = RADEON_SURF_SET(type, TYPE) | RADEON_SURF_SET(mode, MODE) | flags;
   if (forced_mode >= 0) {
      surf->flags |= RADEON_SURF_FORCE_SWIZZLE_MODE;
      surf->u.gfx9.swizzle_mode = forced_mode;
   }

   struct ac_surf_config config = {0};
   config.info.width = s->w;
   config.info.height = s->h;
   config.info.depth = s->d;
   config.info.samples = 1;
   config.info.storage_samples = 1;
   config.info.array_size = s->layers;
   config.info.levels = s->levels;
   config.info.num_channels = 4;
   config.is_1d = s->type == VK_IMAGE_TYPE_1D;
   config.is_3d = s->type == VK_IMAGE_TYPE_3D;
   config.is_cube = s->cube;
   config.is_array = s->layers > 1 && !s->cube;
   config.blk_w = f->blk;
   config.blk_h = f->blk;
   config.bpe = f->bpe;
   config.surf_flags = surf->flags;
   config.modifier = surf->modifier;
   if (forced_mode >= 0)
      config.gfx9.swizzle_mode = forced_mode;
   if (ac_compute_surface(pdev->addrlib, &pdev->info, &config, mode, surf)) {
      free(image);
      return NULL;
   }
   return image;
}

static uint32_t
coordinate_bit(const uint32_t source[3], const struct bc250_surface_term *t)
{
   return t->channel < 3 ? (source[t->channel] >> t->index) & 1u : 0u;
}

/* The address of element (x, y) of slice z (3D) or layer z (otherwise) of a level, in bytes from the start of
 * the image's memory, by the rule of radv_bc250_surface.h. */
static uint64_t
surface_address(const struct bc250_image_surface *q, unsigned level, unsigned x, unsigned y, unsigned z)
{
   const struct bc250_surface_level *l = &q->levels[level];
   const bool is_3d = q->resource_type == ADDR_RSRC_TEX_3D;

   if (q->swizzle_mode == ADDR_SW_LINEAR)
      return q->surface_offset + l->offset + (uint64_t)z * q->slice_size + (uint64_t)y * l->pitch * q->bpe +
             (uint64_t)x * q->bpe;

   const struct bc250_surface_equation *e = &equations[q->equation_index];
   const uint32_t source[3] = {(x + l->mip_tail_x) * q->bpe, y + l->mip_tail_y, z + l->mip_tail_z};
   const uint64_t block_bytes = 1ull << e->num_bits;
   const uint64_t row_stride = (uint64_t)(l->pitch / q->block_width) * block_bytes;
   const uint64_t depth_stride = q->block_slices == 1 ? q->slice_size : q->slice_size * q->block_slices;
   uint64_t base = q->surface_offset + l->macro_block_offset;
   uint64_t blocks = (source[0] / q->bpe / q->block_width) * block_bytes + (source[1] / q->block_height) * row_stride;
   if (is_3d)
      blocks += (source[2] / q->block_slices) * depth_stride;
   else
      base += (uint64_t)z * q->slice_size;

   uint64_t in_block = 0;
   for (unsigned b = 0; b < e->num_bits; b++) {
      uint32_t bit = 0;
      for (unsigned c = 0; c < BC250_SURFACE_EQUATION_TERMS; c++) {
         if (e->terms[c][b].valid)
            bit ^= coordinate_bit(source, &e->terms[c][b]);
      }
      in_block |= (uint64_t)bit << b;
   }
   return base + blocks + (in_block ^ ((uint64_t)q->tile_swizzle << 8));
}

static uint8_t
tag_byte(uint32_t id, unsigned b)
{
   return (uint8_t)(((id * 2654435761u) >> ((b & 3) * 8)) ^ b);
}

static long long surfaces, elements, address_mismatches, copy_mismatches, copy_outside, copies_not_compared;

/* Where the copy put the bytes of an element: the first offset of the buffer that holds them, or -1. */
static long long
find_element(const uint8_t *memory, size_t size, const uint8_t *e, unsigned bpe)
{
   for (size_t i = 0; i + bpe <= size; i++)
      if (!memcmp(&memory[i], e, bpe))
         return (long long)i;
   return -1;
}

/* Checks every element of every level and layer of one plane. Returns false at the first mismatch. */
static bool
check_plane_addresses(struct radv_image *image, unsigned plane, const struct bc250_image_surface *q, const char *name)
{
   const struct radeon_surf *surf = &image->planes[plane].surface;
   const bool is_3d = image->vk.image_type == VK_IMAGE_TYPE_3D;
   const unsigned blk = surf->blk_w;
   const unsigned plane_w = image->plane_count > 1
                               ? vk_format_get_plane_width(image->vk.format, plane, image->vk.extent.width)
                               : image->vk.extent.width;
   const unsigned plane_h = image->plane_count > 1
                               ? vk_format_get_plane_height(image->vk.format, plane, image->vk.extent.height)
                               : image->vk.extent.height;
   struct ac_surf_info info = radv_get_ac_surf_info(device, image);
   info.width = plane_w;
   info.height = plane_h;
   /* A guard of one more surface after the surface: a copy that writes outside the surface is seen there and
    * counted, not a heap corruption. */
   const size_t total_alloc = (size_t)(surf->u.gfx9.surf_offset + surf->surf_size);
   const size_t guarded = total_alloc + (size_t)surf->surf_size + 65536;
   uint8_t *memory = calloc(1, guarded);
   ADDR_HANDLE addrlib = ac_addrlib_get_handle(pdev->addrlib);
   bool ok = true;

   surfaces++;
   for (unsigned level = 0; ok && level < image->vk.mip_levels; level++) {
      const unsigned ew = DIV_ROUND_UP(level_dim(plane_w, level), blk);
      const unsigned eh = DIV_ROUND_UP(level_dim(plane_h, level), blk);
      const unsigned ed = is_3d ? level_dim(image->vk.extent.depth, level) : 1;
      const unsigned layers = is_3d ? 1 : image->vk.array_layers;

      for (unsigned layer = 0; ok && layer < layers; layer++) {
         uint8_t *host = malloc((size_t)ew * eh * ed * q->bpe);
         for (unsigned z = 0; z < ed; z++)
            for (unsigned y = 0; y < eh; y++)
               for (unsigned x = 0; x < ew; x++) {
                  const uint32_t id =
                     (((plane * 32u + level) * 64u + layer) * 4096u + z) * 4096u * 4096u + y * 4096u + x + 1u;
                  uint8_t *e = &host[(((size_t)z * eh + y) * ew + x) * q->bpe];
                  for (unsigned b = 0; b < q->bpe; b++)
                     e[b] = tag_byte(id, b);
               }
         const struct ac_surface_copy_region region = {
            .surf_ptr = memory + surf->u.gfx9.surf_offset,
            .host_ptr = host,
            .extent = {ew, eh, ed},
            .level = level,
            .base_layer = is_3d ? 0 : layer,
            .num_layers = 1,
            .mem_row_pitch = (uint64_t)ew * q->bpe, /* bytes, as radv_host_image_copy.c gives them */
            .mem_slice_pitch = (uint64_t)ew * eh * q->bpe,
         };
         if (!ac_surface_copy_mem_to_surface(pdev->addrlib, &pdev->info, surf, &info, &region)) {
            printf("FAIL %s: ac_surface_copy_mem_to_surface plane %u level %u layer %u\n", name, plane, level, layer);
            free(host);
            ok = false;
            break;
         }
         for (size_t i = total_alloc; !surf->tile_swizzle && i < guarded; i++) {
            if (memory[i]) {
               copy_outside++;
               printf("FAIL %s: plane %u level %u layer %u: the copy wrote at %llu, outside the surface of %llu bytes\n",
                      name, plane, level, layer, (unsigned long long)i, (unsigned long long)total_alloc);
               ok = false;
               break;
            }
         }
         for (unsigned z = 0; ok && z < ed; z++)
            for (unsigned y = 0; ok && y < eh; y++)
               for (unsigned x = 0; ok && x < ew; x++) {
                  bool a_ok = false;
                  uint64_t expected_addr = 0;
                  if (pdev->info.gfx_level >= GFX12) {
                     ADDR3_COMPUTE_SURFACE_ADDRFROMCOORD_INPUT in = {0};
                     ADDR3_COMPUTE_SURFACE_ADDRFROMCOORD_OUTPUT out = {0};
                     in.size = sizeof(in);
                     out.size = sizeof(out);
                     in.x = x;
                     in.y = y;
                     in.slice = is_3d ? z : layer;
                     in.mipId = level;
                     in.swizzleMode = (Addr3SwizzleMode)surf->u.gfx9.swizzle_mode;
                     in.flags.value = surf->u.gfx9.flags;
                     in.resourceType = (AddrResourceType)surf->u.gfx9.resource_type;
                     in.bpp = surf->bpe * 8;
                     in.unAlignedDims.width = DIV_ROUND_UP(plane_w, blk);
                     in.unAlignedDims.height = DIV_ROUND_UP(plane_h, blk);
                     in.unAlignedDims.depth = is_3d ? image->vk.extent.depth : q->slice_count;
                     in.numMipLevels = image->vk.mip_levels;
                     in.numSamples = 1;
                     if (surf->u.gfx9.uses_custom_pitch && in.swizzleMode == ADDR3_LINEAR)
                        in.pitchInElement = surf->u.gfx9.surf_pitch;
                     a_ok = Addr3ComputeSurfaceAddrFromCoord(addrlib, &in, &out) == ADDR_OK;
                     expected_addr = surf->u.gfx9.surf_offset + out.addr;
                     if (surf->tile_swizzle && in.swizzleMode != ADDR3_LINEAR)
                        expected_addr ^= ((uint64_t)surf->tile_swizzle << 8);
                  } else {
                     ADDR2_COMPUTE_SURFACE_ADDRFROMCOORD_INPUT in = {0};
                     ADDR2_COMPUTE_SURFACE_ADDRFROMCOORD_OUTPUT out = {0};
                     in.size = sizeof(in);
                     out.size = sizeof(out);
                     in.x = x;
                     in.y = y;
                     in.slice = is_3d ? z : layer;
                     in.mipId = level;
                     in.swizzleMode = surf->u.gfx9.swizzle_mode;
                     in.flags.value = surf->u.gfx9.flags;
                     in.resourceType = (AddrResourceType)surf->u.gfx9.resource_type;
                     in.bpp = surf->bpe * 8;
                     in.unalignedWidth = DIV_ROUND_UP(plane_w, blk);
                     in.unalignedHeight = DIV_ROUND_UP(plane_h, blk);
                     in.numSlices = is_3d ? image->vk.extent.depth : q->slice_count;
                     in.numMipLevels = image->vk.mip_levels;
                     in.numSamples = 1;
                     in.numFrags = 1;
                     in.pipeBankXor = surf->tile_swizzle;
                     a_ok = Addr2ComputeSurfaceAddrFromCoord(addrlib, &in, &out) == ADDR_OK;
                     expected_addr = surf->u.gfx9.surf_offset + out.addr;
                  }
                  const uint64_t address = surface_address(q, level, x, y, is_3d ? z : layer);
                  const uint8_t *e = &host[(((size_t)z * eh + y) * ew + x) * q->bpe];
                  const bool copy_ok = surf->tile_swizzle ||
                                       (address + q->bpe <= total_alloc && !memcmp(&memory[address], e, q->bpe));
                  if (surf->tile_swizzle)
                     copies_not_compared++;
                  elements++;
                  if (!a_ok || expected_addr != address) {
                     address_mismatches++;
                     ok = false;
                  }
                  if (!copy_ok) {
                     copy_mismatches++;
                     ok = false;
                  }
                  if (!ok) {
                     const struct bc250_surface_level *l = &q->levels[level];
                     printf("FAIL %s: plane %u level %u layer %u element (%u,%u,%u): addrlib %llu%s, answer %llu, "
                            "copy %s (the element's bytes first at %lld); level: macro block %llu, tail (%u,%u,%u), "
                            "pitch %u; surface: equation %u of %u bits, block %ux%ux%u, first in tail %u, size %llu, "
                            "offset %llu\n",
                            name, plane, level, layer, x, y, z, (unsigned long long)expected_addr,
                            a_ok ? "" : " (error)", (unsigned long long)address, copy_ok ? "there" : "not there",
                            copy_ok ? (long long)address : find_element(memory, guarded, e, q->bpe),
                            (unsigned long long)l->macro_block_offset, l->mip_tail_x, l->mip_tail_y, l->mip_tail_z,
                            l->pitch, q->equation_index,
                            q->equation_index < equation_count ? equations[q->equation_index].num_bits : 0u,
                            q->block_width, q->block_height, q->block_slices, q->first_mip_in_tail,
                            (unsigned long long)q->surface_size, (unsigned long long)q->surface_offset);
                  }
               }
         free(host);
      }
   }
   free(memory);
   return ok;
}

static bool
check_addresses(struct radv_image *image, const struct bc250_image_surface *q, const char *name)
{
   return check_plane_addresses(image, 0, q, name);
}

static VkResult
query(struct radv_image *image, struct bc250_image_surface *q)
{
   memset(q, 0xa5, sizeof(*q));
   q->revision = BC250_SURFACE_REVISION;
   q->size = sizeof(*q);
   return get_surface(radv_device_to_handle(device), radv_image_to_handle(image), q);
}

static VkResult
query_plane(struct radv_image *image, uint32_t plane, uint32_t *out_plane_count, struct bc250_image_surface *q)
{
   memset(q, 0xa5, sizeof(*q));
   q->revision = BC250_SURFACE_REVISION;
   q->size = sizeof(*q);
   return get_plane_surface(radv_device_to_handle(device), radv_image_to_handle(image), plane, out_plane_count, q);
}

static bool
zeroed_outputs(const struct bc250_image_surface *q)
{
   const uint8_t *p = (const uint8_t *)q + offsetof(struct bc250_image_surface, swizzle_mode);
   for (size_t i = 0; i < sizeof(*q) - offsetof(struct bc250_image_surface, swizzle_mode); i++)
      if (p[i])
         return false;
   return true;
}

static bool
answer_matches_plane_surface(const struct radv_image *image, unsigned plane, const struct bc250_image_surface *q)
{
   const struct radeon_surf *surf = &image->planes[plane].surface;
   return q->revision == BC250_SURFACE_REVISION && q->size == sizeof(*q) &&
          q->swizzle_mode == surf->u.gfx9.swizzle_mode && q->resource_type == surf->u.gfx9.resource_type &&
          q->bpe == surf->bpe && q->element_width == surf->blk_w && q->element_height == surf->blk_h &&
          q->tile_swizzle == surf->tile_swizzle && q->level_count == image->vk.mip_levels &&
          q->surface_size == surf->surf_size && q->slice_size == surf->u.gfx9.surf_slice_size &&
          q->surface_offset == surf->u.gfx9.surf_offset && q->metadata == 0 &&
          (q->swizzle_mode == 0 ? q->equation_index == BC250_SURFACE_NO_EQUATION
                                : q->equation_index < equation_count);
}

static bool
answer_matches_surface(const struct radv_image *image, const struct bc250_image_surface *q)
{
   return answer_matches_plane_surface(image, 0, q);
}

static struct radv_image *
make_planar_image(VkFormat format, unsigned w, unsigned h, unsigned layers, unsigned levels,
                  enum radeon_surf_mode mode, uint64_t flags, bool disjoint)
{
   const unsigned plane_count = vk_format_get_plane_count(format);
   struct radv_image *image = calloc(1, sizeof(*image) + plane_count * sizeof(struct radv_image_plane));
   image->vk.base.type = VK_OBJECT_TYPE_IMAGE;
   image->vk.image_type = VK_IMAGE_TYPE_2D;
   image->vk.format = format;
   image->vk.extent = (VkExtent3D){w, h, 1};
   image->vk.mip_levels = levels;
   image->vk.array_layers = layers;
   image->vk.samples = VK_SAMPLE_COUNT_1_BIT;
   image->vk.tiling = mode == RADEON_SURF_MODE_LINEAR_ALIGNED ? VK_IMAGE_TILING_LINEAR : VK_IMAGE_TILING_OPTIMAL;
   image->vk.aspects = VK_IMAGE_ASPECT_PLANE_0_BIT | VK_IMAGE_ASPECT_PLANE_1_BIT |
                       (plane_count > 2 ? VK_IMAGE_ASPECT_PLANE_2_BIT : 0);
#if DETECT_OS_LINUX || DETECT_OS_BSD
   image->vk.drm_format_mod = DRM_FORMAT_MOD_INVALID;
#endif
   image->plane_count = plane_count;
   image->disjoint = disjoint;

   const unsigned type = layers > 1 ? RADEON_SURF_TYPE_2D_ARRAY : RADEON_SURF_TYPE_2D;
   uint64_t running_size = 0;
   for (unsigned p = 0; p < plane_count; p++) {
      const VkFormat pfmt = vk_format_get_plane_format(format, p);
      image->planes[p].format = pfmt;
      struct radeon_surf *surf = &image->planes[p].surface;
      surf->blk_w = vk_format_get_blockwidth(pfmt);
      surf->blk_h = vk_format_get_blockheight(pfmt);
      surf->bpe = vk_format_get_blocksize(pfmt);
      surf->modifier = DRM_FORMAT_MOD_INVALID;
      surf->flags = RADEON_SURF_SET(type, TYPE) | RADEON_SURF_SET(mode, MODE) | RADEON_SURF_DISABLE_DCC | flags;

      struct ac_surf_config config = {0};
      config.info.width = vk_format_get_plane_width(format, p, w);
      config.info.height = vk_format_get_plane_height(format, p, h);
      config.info.depth = 1;
      config.info.samples = 1;
      config.info.storage_samples = 1;
      config.info.array_size = layers;
      config.info.levels = levels;
      config.info.num_channels = vk_format_get_nr_components(pfmt);
      config.is_array = layers > 1;
      config.blk_w = surf->blk_w;
      config.blk_h = surf->blk_h;
      config.bpe = surf->bpe;
      config.surf_flags = surf->flags;
      config.modifier = surf->modifier;
      if (ac_compute_surface(pdev->addrlib, &pdev->info, &config, mode, surf)) {
         free(image);
         return NULL;
      }
      const uint64_t offset = disjoint ? 0 : align64(running_size, 1ull << surf->alignment_log2);
      if (!ac_surface_override_offset_stride(&pdev->info, surf, layers, levels, offset, 0)) {
         free(image);
         return NULL;
      }
      running_size = MAX2(running_size, offset + surf->total_size);
   }
   image->size = running_size;
   return image;
}

static long long images_checked, images_failed, modes_refused_by_addrlib, refused_without_equation;

/* True when addrlib gives no equation for the surface of the image (equationIndex ADDR_INVALID_EQUATION_INDEX with
 * needEquation): the one reason, apart from those of check_arguments, for which a query of a surface that
 * ac_compute_surface laid out may answer VK_ERROR_FEATURE_NOT_PRESENT. */
static bool
addrlib_has_no_equation(const struct radv_image *image, const struct shape *s)
{
   if (pdev->info.gfx_level >= GFX12)
      return false;
   const struct radeon_surf *surf = &image->planes[0].surface;
   ADDR2_COMPUTE_SURFACE_INFO_INPUT in = {0};
   ADDR2_COMPUTE_SURFACE_INFO_OUTPUT out = {0};
   in.size = sizeof(in);
   out.size = sizeof(out);
   in.flags.value = surf->u.gfx9.flags;
   in.flags.needEquation = 1;
   in.flags.allowExtEquation = 1;
   in.swizzleMode = surf->u.gfx9.swizzle_mode;
   in.resourceType = (AddrResourceType)surf->u.gfx9.resource_type;
   in.format = surf->u.gfx9.format;
   if (surf->blk_w == 1)
      in.bpp = surf->bpe * 8;
   in.width = s->w;
   in.height = s->h;
   in.numSlices = s->type == VK_IMAGE_TYPE_3D ? s->d : s->cube ? 6 : s->layers;
   in.numMipLevels = s->levels;
   in.numSamples = 1;
   in.numFrags = 1;
   return in.swizzleMode != ADDR_SW_LINEAR &&
          Addr2ComputeSurfaceInfo(ac_addrlib_get_handle(pdev->addrlib), &in, &out) == ADDR_OK &&
          out.equationIndex == ADDR_INVALID_EQUATION_INDEX;
}

static void
check_image(const struct format_case *f, const struct shape *s, enum radeon_surf_mode mode, uint64_t flags,
            int forced_mode)
{
   char name[160];
   snprintf(name, sizeof(name), "format %d %ux%ux%u layers %u levels %u type %d%s mode %d flags 0x%llx", f->format,
            s->w, s->h, s->d, s->layers, s->levels, s->type, s->cube ? " cube" : "", forced_mode,
            (unsigned long long)flags);
   struct radv_image *image = make_image(f, s, mode, flags, forced_mode);
   if (!image) {
      modes_refused_by_addrlib++;
      return;
   }
   struct bc250_image_surface q;
   const VkResult r = query(image, &q);
   images_checked++;
   if (r == VK_ERROR_FEATURE_NOT_PRESENT && zeroed_outputs(&q) && addrlib_has_no_equation(image, s)) {
      refused_without_equation++;
      free(image);
      return;
   }
   bool ok = r == VK_SUCCESS && answer_matches_surface(image, &q);
   if (!ok)
      printf("FAIL %s: result %d, mode %u, equation %u\n", name, r, q.swizzle_mode, q.equation_index);
   else
      ok = check_addresses(image, &q, name);
   if (!ok)
      images_failed++;
   free(image);
}

static void
check_arguments(void)
{
   struct bc250_surface_equations info = {BC250_SURFACE_REVISION, sizeof(info), 0, 0};
   struct bc250_surface_equations bad = info;
   const VkPhysicalDevice pd = radv_physical_device_to_handle(pdev);

   check(get_equations(VK_NULL_HANDLE, &info, NULL) == VK_ERROR_INITIALIZATION_FAILED, "equations: NULL device");
   check(get_equations(pd, NULL, NULL) == VK_ERROR_INITIALIZATION_FAILED, "equations: NULL info");
   bad.revision = 2;
   bad.count = 77;
   check(get_equations(pd, &bad, NULL) == VK_ERROR_INITIALIZATION_FAILED && bad.count == 77,
         "equations: revision 2 refused, nothing written");
   bad = info;
   bad.size = sizeof(info) - 4;
   bad.count = 77;
   check(get_equations(pd, &bad, NULL) == VK_ERROR_INITIALIZATION_FAILED && bad.count == 77,
         "equations: a short size refused, nothing written");
   bad = info;
   bad.capacity = 1;
   check(get_equations(pd, &bad, NULL) == VK_ERROR_INITIALIZATION_FAILED, "equations: capacity 1 and no array");

   struct radv_image *image = make_image(&formats[2], &(struct shape){VK_IMAGE_TYPE_2D, false, 64, 64, 1, 1, 1},
                                         RADEON_SURF_MODE_2D, RADEON_SURF_DISABLE_DCC, -1);
   struct bc250_image_surface q;
   memset(&q, 0x5a, sizeof(q));
   q.revision = BC250_SURFACE_REVISION;
   q.size = sizeof(q);
   const struct bc250_image_surface before = q;
   check(get_surface(VK_NULL_HANDLE, radv_image_to_handle(image), &q) == VK_ERROR_INITIALIZATION_FAILED &&
            !memcmp(&q, &before, sizeof(q)),
         "image: NULL device refused, nothing written");
   check(get_surface(radv_device_to_handle(device), VK_NULL_HANDLE, &q) == VK_ERROR_INITIALIZATION_FAILED &&
            !memcmp(&q, &before, sizeof(q)),
         "image: NULL image refused, nothing written");
   check(get_surface(radv_device_to_handle(device), radv_image_to_handle(image), NULL) ==
            VK_ERROR_INITIALIZATION_FAILED,
         "image: NULL output refused");
   q.revision = 2;
   struct bc250_image_surface before2 = q;
   check(get_surface(radv_device_to_handle(device), radv_image_to_handle(image), &q) ==
               VK_ERROR_INITIALIZATION_FAILED &&
            !memcmp(&q, &before2, sizeof(q)),
         "image: revision 2 refused, nothing written");
   q.revision = BC250_SURFACE_REVISION;
   q.size = sizeof(q) - 8;
   before2 = q;
   check(get_surface(radv_device_to_handle(device), radv_image_to_handle(image), &q) ==
               VK_ERROR_INITIALIZATION_FAILED &&
            !memcmp(&q, &before2, sizeof(q)),
         "image: a short size refused, nothing written");

   check(query(image, &q) == VK_SUCCESS && answer_matches_surface(image, &q), "image: a plain 64x64 RGBA8 texture");

   /* Refusals, each with zeroed outputs. */
   image->vk.samples = VK_SAMPLE_COUNT_2_BIT;
   check(query(image, &q) == VK_ERROR_FEATURE_NOT_PRESENT && zeroed_outputs(&q), "image: two samples refused");
   image->vk.samples = VK_SAMPLE_COUNT_1_BIT;
   image->vk.aspects = VK_IMAGE_ASPECT_DEPTH_BIT;
   check(query(image, &q) == VK_ERROR_FEATURE_NOT_PRESENT && zeroed_outputs(&q), "image: a depth aspect refused");
   image->vk.aspects = VK_IMAGE_ASPECT_COLOR_BIT;
   image->plane_count = 2;
   check(query(image, &q) == VK_ERROR_FEATURE_NOT_PRESENT && zeroed_outputs(&q), "image: two planes refused");
   image->plane_count = 1;
   image->vk.tiling = VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT;
   check(query(image, &q) == VK_ERROR_FEATURE_NOT_PRESENT && zeroed_outputs(&q), "image: a DRM modifier refused");
   image->vk.tiling = VK_IMAGE_TILING_OPTIMAL;
   image->planes[0].surface.surf_size += 65536;
   check(query(image, &q) == VK_ERROR_FEATURE_NOT_PRESENT && zeroed_outputs(&q),
         "image: a recorded size that addrlib does not give refused");
   image->planes[0].surface.surf_size -= 65536;
   const enum amd_gfx_level level = pdev->info.gfx_level;
   pdev->info.gfx_level = GFX9;
   check(query(image, &q) == VK_ERROR_FEATURE_NOT_PRESENT && zeroed_outputs(&q), "image: a GFX9 device refused");
   struct bc250_surface_equations other = info;
   other.count = 77;
   check(get_equations(pd, &other, NULL) == VK_ERROR_FEATURE_NOT_PRESENT && other.count == 0,
         "equations: a GFX9 device refused, count 0");
   pdev->info.gfx_level = level;

   /* Per-plane query argument validation and planar refusals. */
   uint32_t pcount = 99;
   check(get_plane_surface(VK_NULL_HANDLE, radv_image_to_handle(image), 0, &pcount, &q) ==
               VK_ERROR_INITIALIZATION_FAILED &&
            pcount == 99,
         "plane: NULL device refused, nothing written");
   check(query_plane(image, 0, &pcount, &q) == VK_SUCCESS && pcount == 1 && answer_matches_surface(image, &q),
         "plane: 1-plane image plane 0 succeeds with plane_count=1");
   pcount = 99;
   check(query_plane(image, 1, &pcount, &q) == VK_ERROR_FEATURE_NOT_PRESENT && pcount == 0 && zeroed_outputs(&q),
         "plane: out-of-range plane 1 on 1-plane image refused with zeroed outputs");

   /* Disjoint multi-plane image refused. */
   struct radv_image *disjoint_nv12 =
      make_planar_image(VK_FORMAT_G8_B8R8_2PLANE_420_UNORM, 64, 64, 1, 1, RADEON_SURF_MODE_2D, RADEON_SURF_ALIASED,
                        true);
   check(disjoint_nv12 != NULL, "plane: constructed disjoint NV12 image");
   if (disjoint_nv12) {
      pcount = 99;
      check(query_plane(disjoint_nv12, 0, &pcount, &q) == VK_ERROR_FEATURE_NOT_PRESENT && pcount == 0 &&
               zeroed_outputs(&q),
            "plane: disjoint NV12 refused with zeroed outputs");
      free(disjoint_nv12);
   }

   /* Metadata is reported, not refused. */
   image->planes[0].surface.meta_offset = 0x10000;
   image->planes[0].surface.cmask_offset = 0x20000;
   check(query(image, &q) == VK_SUCCESS &&
            q.metadata == (BC250_SURFACE_METADATA_DCC | BC250_SURFACE_METADATA_CMASK),
         "image: DCC and CMASK offsets give the two metadata bits");
   free(image);
}

struct gen_spec {
   const char *name;
   enum amd_gfx_level gfx_level;
   enum radeon_family family;
   uint32_t family_id;
   uint32_t chip_external_rev;
   uint32_t gb_addr_config;
};

static bool
setup_device_for_gen(const struct gen_spec *g)
{
   if (equations) {
      free(equations);
      equations = NULL;
      equation_count = 0;
   }
   if (pdev) {
      if (pdev->addrlib)
         ac_addrlib_destroy(pdev->addrlib);
      free(pdev);
   }
   free(device);

   pdev = calloc(1, sizeof(*pdev));
   pdev->vk.base.type = VK_OBJECT_TYPE_PHYSICAL_DEVICE;
   pdev->info.gfx_level = g->gfx_level;
   pdev->info.family = g->family;
   pdev->info.family_id = g->family_id;
   pdev->info.chip_external_rev = g->chip_external_rev;
   pdev->info.gb_addr_config = g->gb_addr_config;
   pdev->info.has_graphics = true;
   pdev->info.has_image_opcodes = true;
   pdev->addrlib = ac_addrlib_create(&pdev->info, NULL);
   if (!pdev->addrlib)
      return false;

   device = calloc(1, sizeof(*device));
   device->vk.base.type = VK_OBJECT_TYPE_DEVICE;
   device->vk.physical = &pdev->vk;

   struct bc250_surface_equations info = {BC250_SURFACE_REVISION, sizeof(info), 0, 0};
   if (get_equations(radv_physical_device_to_handle(pdev), &info, NULL) != VK_INCOMPLETE || !info.count)
      return false;
   equation_count = info.count;
   equations = calloc(equation_count, sizeof(*equations));
   info.capacity = equation_count;
   if (get_equations(radv_physical_device_to_handle(pdev), &info, equations) != VK_SUCCESS ||
       info.count != equation_count)
      return false;
   for (uint32_t i = 0; i < equation_count; i++) {
      if (equations[i].num_bits == 0 || equations[i].num_bits > BC250_SURFACE_EQUATION_BITS ||
          !equations[i].terms[0][0].valid)
         return false;
   }
   return true;
}

static void
check_planar_suite(const char *gen_name)
{
   static const struct {
      const char *name;
      VkFormat format;
      uint32_t expected_planes;
      unsigned bpe[3];
   } planar_formats[] = {
      {"NV12", VK_FORMAT_G8_B8R8_2PLANE_420_UNORM, 2, {1, 2, 0}},
      {"P010", VK_FORMAT_G10X6_B10X6R10X6_2PLANE_420_UNORM_3PACK16, 2, {2, 4, 0}},
      {"P016", VK_FORMAT_G16_B16R16_2PLANE_420_UNORM, 2, {2, 4, 0}},
      {"I420", VK_FORMAT_G8_B8_R8_3PLANE_420_UNORM, 3, {1, 1, 1}},
   };
   static const struct {
      unsigned w, h, layers, levels;
   } dims[] = {
      {64, 64, 1, 1},
      {128, 96, 1, 1},
      {64, 64, 3, 1},
      {64, 64, 1, 4},
      {34, 22, 1, 1},
   };
   static const enum radeon_surf_mode modes[] = {
      RADEON_SURF_MODE_2D,
      RADEON_SURF_MODE_LINEAR_ALIGNED,
   };

   unsigned planar_ok = 0, planar_fail = 0;
   for (unsigned fi = 0; fi < ARRAY_SIZE(planar_formats); fi++) {
      for (unsigned di = 0; di < ARRAY_SIZE(dims); di++) {
         for (unsigned mi = 0; mi < ARRAY_SIZE(modes); mi++) {
            struct radv_image *img =
               make_planar_image(planar_formats[fi].format, dims[di].w, dims[di].h, dims[di].layers, dims[di].levels,
                                 modes[mi], RADEON_SURF_ALIASED, false);
            if (!img) {
               planar_fail++;
               continue;
            }
            /* Legacy 1-plane query MUST still refuse multi-plane images for ABI safety. */
            struct bc250_image_surface legacy_q;
            if (query(img, &legacy_q) != VK_ERROR_FEATURE_NOT_PRESENT || !zeroed_outputs(&legacy_q)) {
               printf("FAIL %s %s: legacy 1-plane query did not refuse multi-plane image\n", gen_name,
                      planar_formats[fi].name);
               planar_fail++;
               free(img);
               continue;
            }
            uint64_t prev_end = 0;
            bool ok = true;
            for (uint32_t p = 0; ok && p < planar_formats[fi].expected_planes; p++) {
               struct bc250_image_surface q;
               uint32_t pcount = 0;
               const VkResult r = query_plane(img, p, &pcount, &q);
               char label[160];
               snprintf(label, sizeof(label), "%s %s %ux%u layers %u levels %u %s plane %u", gen_name,
                        planar_formats[fi].name, dims[di].w, dims[di].h, dims[di].layers, dims[di].levels,
                        modes[mi] == RADEON_SURF_MODE_LINEAR_ALIGNED ? "linear" : "tiled", p);
               if (r != VK_SUCCESS || pcount != planar_formats[fi].expected_planes ||
                   !answer_matches_plane_surface(img, p, &q) || q.bpe != planar_formats[fi].bpe[p] ||
                   q.tile_swizzle != 0 || (p == 0 && q.surface_offset != 0) ||
                   (p > 0 && q.surface_offset < prev_end)) {
                  printf("FAIL %s: r=%d pcount=%u bpe=%u offset=%llu prev_end=%llu\n", label, r, pcount, q.bpe,
                         (unsigned long long)q.surface_offset, (unsigned long long)prev_end);
                  ok = false;
                  break;
               }
               prev_end = q.surface_offset + q.surface_size;
               ok = check_plane_addresses(img, p, &q, label);
            }
            /* Plane index == expected_planes must be refused. */
            struct bc250_image_surface oob_q;
            uint32_t oob_count = 77;
            if (ok && (query_plane(img, planar_formats[fi].expected_planes, &oob_count, &oob_q) !=
                          VK_ERROR_FEATURE_NOT_PRESENT ||
                       oob_count != 0 || !zeroed_outputs(&oob_q))) {
               ok = false;
            }
            if (ok)
               planar_ok++;
            else
               planar_fail++;
            free(img);
         }
      }
   }
   char msg[128];
   snprintf(msg, sizeof(msg), "%s planar YUV (NV12/P010/P016/I420, tiled+linear): %u checked, %u failed", gen_name,
            planar_ok, planar_fail);
   check(planar_ok > 0 && planar_fail == 0, msg);
}

static void
check_multigen_matrix(void)
{
   static const struct gen_spec extra_gens[] = {
      {"gfx1030 (GFX10.3)", GFX10_3, CHIP_NAVI21, 0x8f, 0x29, 0x00000444},
      {"gfx1100 (GFX11)", GFX11, CHIP_NAVI31, 0x91, 0x01, 0x00000545},
      {"strix1 (GFX11.5)", GFX11_5, CHIP_STRIX1, 0x96, 0x01, 0x00000242},
      {"gfx1201 (GFX12)", GFX12, CHIP_GFX1201, 0x98, 0x51, 0x08200545},
   };
   static const struct shape gen_shapes[] = {
      {VK_IMAGE_TYPE_2D, false, 64, 64, 1, 1, 1},
      {VK_IMAGE_TYPE_2D, false, 129, 67, 1, 1, 8},
      {VK_IMAGE_TYPE_2D, false, 64, 64, 1, 3, 7},
      {VK_IMAGE_TYPE_2D, true, 32, 32, 1, 6, 6},
      {VK_IMAGE_TYPE_1D, false, 128, 1, 1, 2, 5},
      {VK_IMAGE_TYPE_3D, false, 16, 16, 16, 1, 5},
   };

   for (unsigned gi = 0; gi < ARRAY_SIZE(extra_gens); gi++) {
      const struct gen_spec *g = &extra_gens[gi];
      char msg[160];
      const bool init_ok = setup_device_for_gen(g);
      snprintf(msg, sizeof(msg), "%s: addrlib + equations (%u)", g->name, equation_count);
      check(init_ok, msg);
      if (!init_ok)
         continue;

      long long before_fail = images_failed;
      long long before_addr = address_mismatches;
      long long before_copy = copy_mismatches;
      long long before_out = copy_outside;
      long long before_checked = images_checked;

      for (unsigned fi = 0; fi < ARRAY_SIZE(formats); fi++) {
         for (unsigned si = 0; si < ARRAY_SIZE(gen_shapes); si++) {
            const struct shape *s = &gen_shapes[si];
            if (formats[fi].blk > 1 && s->type == VK_IMAGE_TYPE_1D)
               continue;
            check_image(&formats[fi], s, RADEON_SURF_MODE_2D, RADEON_SURF_DISABLE_DCC | RADEON_SURF_ALIASED, -1);
            if (formats[fi].blk == 1 && s->type != VK_IMAGE_TYPE_3D)
               check_image(&formats[fi], s, RADEON_SURF_MODE_LINEAR_ALIGNED, RADEON_SURF_DISABLE_DCC, -1);
         }
      }

      /* On GFX12, verify page-table DCC (gfx12_enable_dcc) sets BC250_SURFACE_METADATA_DCC,
       * and exercise non-aliased GFX12 tiled images so surf->tile_swizzle != 0 is tested. */
      if (g->gfx_level >= GFX12) {
         struct radv_image *dcc_img =
            make_image(&formats[2], &(struct shape){VK_IMAGE_TYPE_2D, false, 64, 64, 1, 1, 1}, RADEON_SURF_MODE_2D,
                       RADEON_SURF_ALIASED, -1);
         struct bc250_image_surface q;
         check(dcc_img != NULL && dcc_img->planes[0].surface.u.gfx9.gfx12_enable_dcc && query(dcc_img, &q) == VK_SUCCESS &&
                  (q.metadata & BC250_SURFACE_METADATA_DCC) != 0,
               "gfx1201 (GFX12): gfx12_enable_dcc reports BC250_SURFACE_METADATA_DCC");
         free(dcc_img);

         bool saw_nonzero_tile_swizzle = false;
         bool swizzle_addrs_ok = true;
         const struct shape swiz_shape = {VK_IMAGE_TYPE_2D, false, 128, 128, 1, 1, 1};
         for (unsigned attempt = 0; attempt < 4 && !saw_nonzero_tile_swizzle; attempt++) {
            struct radv_image *swiz_img =
               make_image(&formats[2], &swiz_shape, RADEON_SURF_MODE_2D, RADEON_SURF_DISABLE_DCC, -1);
            if (!swiz_img)
               continue;
            if (swiz_img->planes[0].surface.tile_swizzle != 0) {
               saw_nonzero_tile_swizzle = true;
               swizzle_addrs_ok = query(swiz_img, &q) == VK_SUCCESS && answer_matches_surface(swiz_img, &q) &&
                                  q.tile_swizzle == swiz_img->planes[0].surface.tile_swizzle &&
                                  check_addresses(swiz_img, &q, "gfx1201 non-aliased tile_swizzle");
            }
            free(swiz_img);
         }
         check(saw_nonzero_tile_swizzle && swizzle_addrs_ok,
               "gfx1201 (GFX12): non-aliased tiled image with tile_swizzle != 0 matches address oracle");
      }

      snprintf(msg, sizeof(msg), "%s single-plane matrix (%lld checked)", g->name, images_checked - before_checked);
      check(images_checked > before_checked && images_failed == before_fail && address_mismatches == before_addr &&
               copy_mismatches == before_copy && copy_outside == before_out,
            msg);

      check_planar_suite(g->name);
   }
}

int
main(void)
{
   setvbuf(stdout, NULL, _IONBF, 0);

   get_equations = (PFN_bc250_get_surface_equations)vk_icdGetInstanceProcAddr(NULL, BC250_SURFACE_EQUATIONS_QUERY_NAME);
   get_surface = (PFN_bc250_get_image_surface)vk_icdGetInstanceProcAddr(NULL, BC250_IMAGE_SURFACE_QUERY_NAME);
   get_plane_surface =
      (PFN_bc250_get_image_plane_surface)vk_icdGetInstanceProcAddr(NULL, BC250_IMAGE_PLANE_SURFACE_QUERY_NAME);
   check(get_equations != NULL, "vk_icdGetInstanceProcAddr(NULL, \"" BC250_SURFACE_EQUATIONS_QUERY_NAME "\")");
   check(get_surface != NULL, "vk_icdGetInstanceProcAddr(NULL, \"" BC250_IMAGE_SURFACE_QUERY_NAME "\")");
   check(get_plane_surface != NULL, "vk_icdGetInstanceProcAddr(NULL, \"" BC250_IMAGE_PLANE_SURFACE_QUERY_NAME "\")");
   check((void *)radv_GetInstanceProcAddr(NULL, BC250_SURFACE_EQUATIONS_QUERY_NAME) == (void *)get_equations &&
            (void *)radv_GetInstanceProcAddr(NULL, BC250_IMAGE_SURFACE_QUERY_NAME) == (void *)get_surface &&
            (void *)radv_GetInstanceProcAddr(NULL, BC250_IMAGE_PLANE_SURFACE_QUERY_NAME) == (void *)get_plane_surface,
         "radv_GetInstanceProcAddr gives the same entries");
   if (!get_equations || !get_surface || !get_plane_surface) {
      printf("radv_bc250_surface_query_test: checks=%d, failures=%d\n", checks, failures);
      return 1;
   }

   pdev = calloc(1, sizeof(*pdev));
   pdev->vk.base.type = VK_OBJECT_TYPE_PHYSICAL_DEVICE;
   pdev->info.gfx_level = GFX10;
   pdev->info.family = CHIP_GFX1013;
   pdev->info.family_id = 0x8f; /* FAMILY_NV */
   pdev->info.chip_external_rev = 0x84;
   pdev->info.gb_addr_config = 0x00100044;
   pdev->info.has_graphics = true;
   pdev->info.has_image_opcodes = true;
   pdev->addrlib = ac_addrlib_create(&pdev->info, NULL);
   check(pdev->addrlib != NULL, "ac_addrlib_create for gfx1013");
   if (!pdev->addrlib)
      return 1;
   device = calloc(1, sizeof(*device));
   device->vk.base.type = VK_OBJECT_TYPE_DEVICE;
   device->vk.physical = &pdev->vk;

   struct bc250_surface_equations info = {BC250_SURFACE_REVISION, sizeof(info), 0, 0};
   check(get_equations(radv_physical_device_to_handle(pdev), &info, NULL) == VK_INCOMPLETE && info.count > 0,
         "equations: the count with capacity 0");
   equation_count = info.count;
   printf("equations of gfx1013: %u\n", equation_count);
   equations = calloc(equation_count, sizeof(*equations));
   info.capacity = 3;
   check(get_equations(radv_physical_device_to_handle(pdev), &info, equations) == VK_INCOMPLETE &&
            info.count == equation_count && equations[2].num_bits && !equations[3].num_bits,
         "equations: VK_INCOMPLETE and three copied for capacity 3");
   info.capacity = equation_count;
   bool sane = get_equations(radv_physical_device_to_handle(pdev), &info, equations) == VK_SUCCESS &&
               info.count == equation_count;
   for (uint32_t i = 0; sane && i < equation_count; i++)
      sane = equations[i].num_bits > 0 && equations[i].num_bits <= BC250_SURFACE_EQUATION_BITS &&
             equations[i].terms[0][0].valid;
   check(sane, "equations: all copied, each with 1 to 20 bits and a valid bit 0");

   check_arguments();

   /* The images. */
   static const struct shape shapes[] = {
      {VK_IMAGE_TYPE_2D, false, 1, 1, 1, 1, 1},       {VK_IMAGE_TYPE_2D, false, 64, 64, 1, 1, 1},
      {VK_IMAGE_TYPE_2D, false, 7, 5, 1, 1, 3},       {VK_IMAGE_TYPE_2D, false, 129, 67, 1, 1, 8},
      {VK_IMAGE_TYPE_2D, false, 256, 256, 1, 1, 9},   {VK_IMAGE_TYPE_2D, false, 1024, 16, 1, 1, 11},
      {VK_IMAGE_TYPE_2D, false, 16, 520, 1, 1, 10},   {VK_IMAGE_TYPE_2D, false, 64, 64, 1, 3, 7},
      {VK_IMAGE_TYPE_2D, false, 33, 17, 1, 9, 6},     {VK_IMAGE_TYPE_2D, true, 32, 32, 1, 6, 6},
      {VK_IMAGE_TYPE_1D, false, 300, 1, 1, 1, 9},     {VK_IMAGE_TYPE_1D, false, 64, 1, 1, 4, 7},
      {VK_IMAGE_TYPE_3D, false, 16, 16, 16, 1, 5},    {VK_IMAGE_TYPE_3D, false, 33, 9, 7, 1, 6},
      {VK_IMAGE_TYPE_3D, false, 64, 32, 8, 1, 1},
   };
   static const uint64_t flag_sets[] = {
      RADEON_SURF_DISABLE_DCC,
      RADEON_SURF_DISABLE_DCC | RADEON_SURF_NO_RENDER_TARGET | RADEON_SURF_PREFER_4K_ALIGNMENT,
      RADEON_SURF_DISABLE_DCC | RADEON_SURF_VIEW_3D_AS_2D_ARRAY,
   };
   for (unsigned fi = 0; fi < ARRAY_SIZE(formats); fi++) {
      for (unsigned si = 0; si < ARRAY_SIZE(shapes); si++) {
         const struct shape *s = &shapes[si];
         if (formats[fi].blk > 1 && s->type == VK_IMAGE_TYPE_1D)
            continue;
         for (unsigned k = 0; k < ARRAY_SIZE(flag_sets); k++) {
            if ((flag_sets[k] & RADEON_SURF_VIEW_3D_AS_2D_ARRAY) && s->type != VK_IMAGE_TYPE_3D)
               continue;
            check_image(&formats[fi], s, RADEON_SURF_MODE_2D, flag_sets[k], -1);
         }
         if (formats[fi].blk == 1 && s->type != VK_IMAGE_TYPE_3D)
            check_image(&formats[fi], s, RADEON_SURF_MODE_LINEAR_ALIGNED, RADEON_SURF_DISABLE_DCC, -1);
         /* Every 4 KiB and 64 KiB mode. addrlib refuses the modes that the shape cannot have. */
         static const int modes[] = {
            ADDR_SW_4KB_Z,     ADDR_SW_4KB_S,     ADDR_SW_4KB_D,     ADDR_SW_4KB_R,    ADDR_SW_64KB_Z,
            ADDR_SW_64KB_S,    ADDR_SW_64KB_D,    ADDR_SW_64KB_R,    ADDR_SW_64KB_Z_T, ADDR_SW_64KB_S_T,
            ADDR_SW_64KB_D_T,  ADDR_SW_64KB_R_T,  ADDR_SW_4KB_Z_X,   ADDR_SW_4KB_S_X,  ADDR_SW_4KB_D_X,
            ADDR_SW_4KB_R_X,   ADDR_SW_64KB_Z_X,  ADDR_SW_64KB_S_X,  ADDR_SW_64KB_D_X, ADDR_SW_64KB_R_X,
         };
         /* Each mode twice: as a surface of its own, which ac_compute_surface may give a tile swizzle (the *_X and
          * *_T modes), and as an aliased surface, which it never does (use_tile_swizzle): the case of the D3D12
          * engine, whose textures on CPU-visible heaps have VK_IMAGE_CREATE_ALIAS_BIT. */
         for (unsigned mi = 0; mi < ARRAY_SIZE(modes); mi++) {
            check_image(&formats[fi], s, RADEON_SURF_MODE_2D, RADEON_SURF_DISABLE_DCC, modes[mi]);
            check_image(&formats[fi], s, RADEON_SURF_MODE_2D, RADEON_SURF_DISABLE_DCC | RADEON_SURF_ALIASED,
                        modes[mi]);
         }
      }
   }
   printf("images: %lld checked, %lld failed, %lld forced modes that addrlib refused, %lld refused for no equation; "
          "%lld elements, %lld address mismatches, %lld copy mismatches, %lld copies outside the surface, "
          "%lld elements with a tile swizzle not compared with the copy\n",
          images_checked, images_failed, modes_refused_by_addrlib, refused_without_equation, elements,
          address_mismatches, copy_mismatches, copy_outside, copies_not_compared);
   check(images_checked > 0 && images_failed == 0 && address_mismatches == 0 && copy_mismatches == 0 &&
            copy_outside == 0,
         "images: every element at the address of the answer");
   check(copies_not_compared > 0 && copies_not_compared < elements,
         "images: surfaces with and without a tile swizzle among them");

   check_planar_suite("gfx1013 (GFX10)");
   check_multigen_matrix();

   printf("radv_bc250_surface_query_test: checks=%d, failures=%d\n", checks, failures);
   return failures ? 1 : 0;
}
