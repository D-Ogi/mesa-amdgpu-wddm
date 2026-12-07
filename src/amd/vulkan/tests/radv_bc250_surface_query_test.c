/* SPDX-License-Identifier: MIT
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

/* Checks every element of every level and layer. Returns false at the first mismatch of the surface. */
static bool
check_addresses(struct radv_image *image, const struct bc250_image_surface *q, const char *name)
{
   const struct radeon_surf *surf = &image->planes[0].surface;
   const bool is_3d = image->vk.image_type == VK_IMAGE_TYPE_3D;
   const unsigned blk = surf->blk_w;
   struct ac_surf_info info = radv_get_ac_surf_info(device, image);
   /* A guard of one more surface after the surface: a copy that writes outside the surface is seen there and
    * counted, not a heap corruption. */
   const size_t guarded = (size_t)surf->surf_size * 2 + 65536;
   uint8_t *memory = calloc(1, guarded);
   ADDR_HANDLE addrlib = ac_addrlib_get_handle(pdev->addrlib);
   bool ok = true;

   surfaces++;
   for (unsigned level = 0; ok && level < image->vk.mip_levels; level++) {
      const unsigned ew = DIV_ROUND_UP(level_dim(image->vk.extent.width, level), blk);
      const unsigned eh = DIV_ROUND_UP(level_dim(image->vk.extent.height, level), blk);
      const unsigned ed = is_3d ? level_dim(image->vk.extent.depth, level) : 1;
      const unsigned layers = is_3d ? 1 : image->vk.array_layers;

      for (unsigned layer = 0; ok && layer < layers; layer++) {
         uint8_t *host = malloc((size_t)ew * eh * ed * q->bpe);
         for (unsigned z = 0; z < ed; z++)
            for (unsigned y = 0; y < eh; y++)
               for (unsigned x = 0; x < ew; x++) {
                  const uint32_t id = ((level * 64u + layer) * 4096u + z) * 4096u * 4096u + y * 4096u + x + 1u;
                  uint8_t *e = &host[(((size_t)z * eh + y) * ew + x) * q->bpe];
                  for (unsigned b = 0; b < q->bpe; b++)
                     e[b] = tag_byte(id, b);
               }
         const struct ac_surface_copy_region region = {
            .surf_ptr = memory,
            .host_ptr = host,
            .extent = {ew, eh, ed},
            .level = level,
            .base_layer = is_3d ? 0 : layer,
            .num_layers = 1,
            .mem_row_pitch = (uint64_t)ew * q->bpe, /* bytes, as radv_host_image_copy.c gives them */
            .mem_slice_pitch = (uint64_t)ew * eh * q->bpe,
         };
         if (!ac_surface_copy_mem_to_surface(pdev->addrlib, &pdev->info, surf, &info, &region)) {
            printf("FAIL %s: ac_surface_copy_mem_to_surface level %u layer %u\n", name, level, layer);
            free(host);
            ok = false;
            break;
         }
         for (size_t i = (size_t)surf->surf_size; !surf->tile_swizzle && i < guarded; i++) {
            if (memory[i]) {
               copy_outside++;
               printf("FAIL %s: level %u layer %u: the copy wrote at %llu, outside the surface of %llu bytes\n", name,
                      level, layer, (unsigned long long)i, (unsigned long long)surf->surf_size);
               ok = false;
               break;
            }
         }
         for (unsigned z = 0; ok && z < ed; z++)
            for (unsigned y = 0; ok && y < eh; y++)
               for (unsigned x = 0; ok && x < ew; x++) {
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
                  in.unalignedWidth = DIV_ROUND_UP(image->vk.extent.width, blk);
                  in.unalignedHeight = DIV_ROUND_UP(image->vk.extent.height, blk);
                  in.numSlices = is_3d ? image->vk.extent.depth : q->slice_count;
                  in.numMipLevels = image->vk.mip_levels;
                  in.numSamples = 1;
                  in.numFrags = 1;
                  in.pipeBankXor = surf->tile_swizzle;
                  const bool a_ok = Addr2ComputeSurfaceAddrFromCoord(addrlib, &in, &out) == ADDR_OK;
                  const uint64_t address = surface_address(q, level, x, y, is_3d ? z : layer);
                  const uint8_t *e = &host[(((size_t)z * eh + y) * ew + x) * q->bpe];
                  /* The copy oracle holds for a surface without a tile swizzle only: RADV never gives one to an
                   * image that it copies on the host (use_tile_swizzle of ac_surface.c leaves out
                   * RADEON_SURF_HOST_TRANSFER), and ac_surface gives addrlib's copy the tile swizzle in 256-byte
                   * units, which the copy XORs into the byte offset (addrswizzler.cpp). */
                  const bool copy_ok = surf->tile_swizzle ||
                                       (address + q->bpe <= surf->surf_size && !memcmp(&memory[address], e, q->bpe));
                  if (surf->tile_swizzle)
                     copies_not_compared++;
                  elements++;
                  if (!a_ok || out.addr != address) {
                     address_mismatches++;
                     ok = false;
                  }
                  if (!copy_ok) {
                     copy_mismatches++;
                     ok = false;
                  }
                  if (!ok) {
                     const struct bc250_surface_level *l = &q->levels[level];
                     printf("FAIL %s: level %u layer %u element (%u,%u,%u): addrlib %llu%s, answer %llu, copy %s "
                            "(the element's bytes first at %lld); level: macro block %llu, tail (%u,%u,%u), pitch %u; "
                            "surface: equation %u of %u bits, block %ux%ux%u, first in tail %u, size %llu\n",
                            name, level, layer, x, y, z, (unsigned long long)out.addr, a_ok ? "" : " (error)",
                            (unsigned long long)address, copy_ok ? "there" : "not there",
                            copy_ok ? (long long)address : find_element(memory, guarded, e, q->bpe),
                            (unsigned long long)l->macro_block_offset, l->mip_tail_x, l->mip_tail_y, l->mip_tail_z,
                            l->pitch, q->equation_index, equations[q->equation_index].num_bits, q->block_width,
                            q->block_height, q->block_slices, q->first_mip_in_tail,
                            (unsigned long long)q->surface_size);
                  }
               }
         free(host);
      }
   }
   free(memory);
   return ok;
}

static VkResult
query(struct radv_image *image, struct bc250_image_surface *q)
{
   memset(q, 0xa5, sizeof(*q));
   q->revision = BC250_SURFACE_REVISION;
   q->size = sizeof(*q);
   return get_surface(radv_device_to_handle(device), radv_image_to_handle(image), q);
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
answer_matches_surface(const struct radv_image *image, const struct bc250_image_surface *q)
{
   const struct radeon_surf *surf = &image->planes[0].surface;
   return q->revision == BC250_SURFACE_REVISION && q->size == sizeof(*q) &&
          q->swizzle_mode == surf->u.gfx9.swizzle_mode && q->resource_type == surf->u.gfx9.resource_type &&
          q->bpe == surf->bpe && q->element_width == surf->blk_w && q->element_height == surf->blk_h &&
          q->tile_swizzle == surf->tile_swizzle && q->level_count == image->vk.mip_levels &&
          q->surface_size == surf->surf_size && q->slice_size == surf->u.gfx9.surf_slice_size &&
          q->surface_offset == surf->u.gfx9.surf_offset && q->metadata == 0 &&
          (q->swizzle_mode == ADDR_SW_LINEAR ? q->equation_index == BC250_SURFACE_NO_EQUATION
                                             : q->equation_index < equation_count);
}

static long long images_checked, images_failed, modes_refused_by_addrlib, refused_without_equation;

/* True when addrlib gives no equation for the surface of the image (equationIndex ADDR_INVALID_EQUATION_INDEX with
 * needEquation): the one reason, apart from those of check_arguments, for which a query of a surface that
 * ac_compute_surface laid out may answer VK_ERROR_FEATURE_NOT_PRESENT. */
static bool
addrlib_has_no_equation(const struct radv_image *image, const struct shape *s)
{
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
   pdev->info.gfx_level = GFX11;
   check(query(image, &q) == VK_ERROR_FEATURE_NOT_PRESENT && zeroed_outputs(&q), "image: a GFX11 device refused");
   struct bc250_surface_equations other = info;
   other.count = 77;
   check(get_equations(pd, &other, NULL) == VK_ERROR_FEATURE_NOT_PRESENT && other.count == 0,
         "equations: a GFX11 device refused, count 0");
   pdev->info.gfx_level = level;

   /* Metadata is reported, not refused. */
   image->planes[0].surface.meta_offset = 0x10000;
   image->planes[0].surface.cmask_offset = 0x20000;
   check(query(image, &q) == VK_SUCCESS &&
            q.metadata == (BC250_SURFACE_METADATA_DCC | BC250_SURFACE_METADATA_CMASK),
         "image: DCC and CMASK offsets give the two metadata bits");
   free(image);
}

int
main(void)
{
   setvbuf(stdout, NULL, _IONBF, 0);

   get_equations = (PFN_bc250_get_surface_equations)vk_icdGetInstanceProcAddr(NULL, BC250_SURFACE_EQUATIONS_QUERY_NAME);
   get_surface = (PFN_bc250_get_image_surface)vk_icdGetInstanceProcAddr(NULL, BC250_IMAGE_SURFACE_QUERY_NAME);
   check(get_equations != NULL, "vk_icdGetInstanceProcAddr(NULL, \"" BC250_SURFACE_EQUATIONS_QUERY_NAME "\")");
   check(get_surface != NULL, "vk_icdGetInstanceProcAddr(NULL, \"" BC250_IMAGE_SURFACE_QUERY_NAME "\")");
   check((void *)radv_GetInstanceProcAddr(NULL, BC250_SURFACE_EQUATIONS_QUERY_NAME) == (void *)get_equations &&
            (void *)radv_GetInstanceProcAddr(NULL, BC250_IMAGE_SURFACE_QUERY_NAME) == (void *)get_surface,
         "radv_GetInstanceProcAddr gives the same entries");
   if (!get_equations || !get_surface) {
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

   printf("radv_bc250_surface_query_test: checks=%d, failures=%d\n", checks, failures);
   return failures ? 1 : 0;
}
