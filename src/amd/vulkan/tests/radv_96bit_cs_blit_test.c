/* Copyright (c) 2026 D-Ogi */
/* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 */
/* Host unit tests for 96-bit compute blit/clear addressing and per-level stride:
 * 1. radv_meta_get_96bit_slice_va across GFX8, GFX10, GFX10.3, GFX11, GFX12 for
 *    non-zero surf_offset, mip levels, and array/3D layers (copy and clear paths).
 * 2. ac_prepare_compute_blit 96-bit per-level dword stride selection for copy,
 *    clear, and 1D_ARRAY paths across GFX8, GFX10, GFX11, and GFX12.
 */
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "ac_gpu_info.h"
#include "ac_nir_meta.h"
#include "ac_surface.h"
#include "meta/radv_meta.h"

static unsigned checks, failures;

#define CHECK(cond)                                                                                \
   do {                                                                                            \
      checks++;                                                                                    \
      if (!(cond)) {                                                                               \
         failures++;                                                                               \
         fprintf(stderr, "FAIL %s:%u: %s\n", __func__, __LINE__, #cond);                           \
      }                                                                                            \
   } while (0)

static void
init_96bit_linear_surf(enum amd_gfx_level gfx_level, struct radeon_surf *surf,
                       uint64_t surf_offset, uint64_t slice_size,
                       const uint32_t level_offsets[3], const uint32_t level_pitch_dw[3])
{
   memset(surf, 0, sizeof(*surf));
   surf->bpe = 12;
   surf->is_linear = true;
   surf->blk_w = 1;
   surf->blk_h = 1;
   surf->block256B_extent = (ac_block_extent){ .width = 64, .height = 1, .depth = 1 };

   if (gfx_level >= GFX9) {
      surf->u.gfx9.surf_offset = surf_offset;
      surf->u.gfx9.surf_slice_size = slice_size;
      for (unsigned lvl = 0; lvl < 3; lvl++) {
         surf->u.gfx9.offset[lvl] = level_offsets[lvl];
         surf->u.gfx9.pitch[lvl] = level_pitch_dw[lvl];
      }
   } else {
      for (unsigned lvl = 0; lvl < 3; lvl++) {
         surf->u.legacy.level[lvl].offset_256B = level_offsets[lvl] / 256;
         surf->u.legacy.level[lvl].slice_size_dw = (uint32_t)(slice_size / 4);
         surf->u.legacy.level[lvl].nblk_x = level_pitch_dw[lvl] / 3;
      }
   }
}

static void
test_96bit_slice_va_gfx9_plus(void)
{
   const enum amd_gfx_level levels[] = { GFX10, GFX10_3, GFX11, GFX12 };
   const uint64_t base_addr = 0x100000000ull;
   const uint64_t surf_offset = 0x1000ull;
   const uint64_t slice_size = 0x20000ull;
   const uint32_t level_offsets[3] = { 0x0, 0x12000, 0x18000 };
   const uint32_t level_pitch_dw[3] = { 384, 192, 96 };

   for (unsigned i = 0; i < ARRAY_SIZE(levels); i++) {
      struct radeon_surf surf;
      init_96bit_linear_surf(levels[i], &surf, surf_offset, slice_size, level_offsets, level_pitch_dw);

      /* Copy SrcSubres=0 (level 0, layer 0) -> DestSubres=3 (level 0, layer 3). */
      const uint64_t src_va = radv_meta_get_96bit_slice_va(levels[i], base_addr, &surf, 0, 0);
      const uint64_t dst_va = radv_meta_get_96bit_slice_va(levels[i], base_addr, &surf, 0, 3);
      CHECK(src_va == base_addr + surf_offset);
      CHECK(dst_va == base_addr + surf_offset + 3 * slice_size);
      CHECK(src_va != dst_va);

      /* Non-zero mip level and non-zero layer (copy & clear). */
      const uint64_t mip1_layer2 = radv_meta_get_96bit_slice_va(levels[i], base_addr, &surf, 1, 2);
      const uint64_t mip2_layer5 = radv_meta_get_96bit_slice_va(levels[i], base_addr, &surf, 2, 5);
      CHECK(mip1_layer2 == base_addr + surf_offset + level_offsets[1] + 2 * slice_size);
      CHECK(mip2_layer5 == base_addr + surf_offset + level_offsets[2] + 5 * slice_size);
   }

   printf("ok  test_96bit_slice_va_gfx9_plus (GFX10/10.3/11/12)\n");
}

static void
test_96bit_slice_va_gfx8(void)
{
   const uint64_t base_addr = 0x200000000ull;
   const uint64_t slice_size = 0x10000ull;
   const uint32_t level_offsets[3] = { 0x400, 0x8000, 0xc000 };
   const uint32_t level_pitch_dw[3] = { 384, 192, 96 };

   struct radeon_surf surf;
   init_96bit_linear_surf(GFX8, &surf, 0, slice_size, level_offsets, level_pitch_dw);

   CHECK(radv_meta_get_96bit_slice_va(GFX8, base_addr, &surf, 0, 0) == base_addr + 0x400ull);
   CHECK(radv_meta_get_96bit_slice_va(GFX8, base_addr, &surf, 0, 3) ==
         base_addr + 0x400ull + 3 * slice_size);
   CHECK(radv_meta_get_96bit_slice_va(GFX8, base_addr, &surf, 1, 2) ==
         base_addr + 0x8000ull + 2 * slice_size);
   CHECK(radv_meta_get_96bit_slice_va(GFX8, base_addr, &surf, 2, 4) ==
         base_addr + 0xc000ull + 4 * slice_size);

   printf("ok  test_96bit_slice_va_gfx8\n");
}

static void
test_ac_prepare_compute_blit_96bit_level_stride(void)
{
   const enum amd_gfx_level levels[] = { GFX8, GFX10, GFX11, GFX12 };
   const uint32_t level_offsets[3] = { 0x0, 0x12000, 0x18000 };
   const uint32_t dst_pitch_dw[3] = { 384, 192, 96 };
   const uint32_t src_pitch_dw[3] = { 576, 240, 120 };

   for (unsigned i = 0; i < ARRAY_SIZE(levels); i++) {
      struct radeon_info info = {0};
      info.gfx_level = levels[i];
      info.num_cu = 24;

      ac_cs_blit_options options = {
         .info = &info,
         .use_aco = true,
      };

      struct radeon_surf dst_surf, src_surf;
      init_96bit_linear_surf(levels[i], &dst_surf, 0x1000, 0x20000, level_offsets, dst_pitch_dw);
      init_96bit_linear_surf(levels[i], &src_surf, 0x2000, 0x20000, level_offsets, src_pitch_dw);

      /* 1. Copy path: src level 1 -> dst level 2, single layer (box.z = 0, depth = 1). */
      ac_cs_blit_description copy_blit = {0};
      copy_blit.format_is_96bit = true;
      copy_blit.dst.surf = &dst_surf;
      copy_blit.dst.dim = 2;
      copy_blit.dst.is_array = true;
      copy_blit.dst.width0 = 64;
      copy_blit.dst.height0 = 64;
      copy_blit.dst.depth0 = 1;
      copy_blit.dst.num_samples = 1;
      copy_blit.dst.level = 2;
      copy_blit.dst.format = PIPE_FORMAT_R32G32B32_FLOAT;
      copy_blit.dst.box = (struct pipe_box){ .x = 0, .y = 0, .z = 0, .width = 16 * 3, .height = 16, .depth = 1 };

      copy_blit.src.surf = &src_surf;
      copy_blit.src.dim = 2;
      copy_blit.src.is_array = true;
      copy_blit.src.width0 = 64;
      copy_blit.src.height0 = 64;
      copy_blit.src.depth0 = 1;
      copy_blit.src.num_samples = 1;
      copy_blit.src.level = 1;
      copy_blit.src.format = PIPE_FORMAT_R32G32B32_FLOAT;
      copy_blit.src.box = (struct pipe_box){ .x = 0, .y = 0, .z = 0, .width = 16 * 3, .height = 16, .depth = 1 };

      ac_cs_blit_dispatches copy_dispatches = {0};
      ac_prepare_compute_blit(&options, &copy_blit, &copy_dispatches);
      CHECK(copy_dispatches.num_dispatches == 1);
      CHECK(copy_dispatches.dispatches[0].shader_key.format_is_96bit);
      CHECK(!copy_dispatches.dispatches[0].shader_key.is_clear);
      CHECK((copy_dispatches.dispatches[0].user_data[0] & 0x3ffff) == dst_pitch_dw[2]);
      CHECK(copy_dispatches.dispatches[0].user_data[4] == src_pitch_dw[1]);

      /* 2. Clear path: dst level 2, src.surf = NULL. */
      ac_cs_blit_description clear_blit = copy_blit;
      clear_blit.src.surf = NULL;
      clear_blit.src.level = 0;
      clear_blit.src.box = (struct pipe_box){0};
      clear_blit.clear_color.ui[0] = 0x3f800000u;
      clear_blit.clear_color.ui[1] = 0x40000000u;
      clear_blit.clear_color.ui[2] = 0x40400000u;

      ac_cs_blit_dispatches clear_dispatches = {0};
      ac_prepare_compute_blit(&options, &clear_blit, &clear_dispatches);
      CHECK(clear_dispatches.num_dispatches == 1);
      CHECK(clear_dispatches.dispatches[0].shader_key.format_is_96bit);
      CHECK(clear_dispatches.dispatches[0].shader_key.is_clear);
      CHECK((clear_dispatches.dispatches[0].user_data[0] & 0x3ffff) == dst_pitch_dw[2]);
      CHECK(clear_dispatches.dispatches[0].user_data[3] == 0x3f800000u);
      CHECK(clear_dispatches.dispatches[0].user_data[4] == 0x40000000u);
      CHECK(clear_dispatches.dispatches[0].user_data[5] == 0x40400000u);

      /* 3. 1D_ARRAY copy path: src level 0 -> dst level 1, box.z = 0, box.height = 1. */
      ac_cs_blit_description arr1d_blit = copy_blit;
      arr1d_blit.dst.dim = 1;
      arr1d_blit.dst.height0 = 1;
      arr1d_blit.dst.level = 1;
      arr1d_blit.dst.box = (struct pipe_box){ .x = 0, .y = 0, .z = 0, .width = 32 * 3, .height = 1, .depth = 1 };
      arr1d_blit.src.dim = 1;
      arr1d_blit.src.height0 = 1;
      arr1d_blit.src.level = 0;
      arr1d_blit.src.box = (struct pipe_box){ .x = 0, .y = 0, .z = 0, .width = 32 * 3, .height = 1, .depth = 1 };

      ac_cs_blit_dispatches arr1d_dispatches = {0};
      ac_prepare_compute_blit(&options, &arr1d_blit, &arr1d_dispatches);
      CHECK(arr1d_dispatches.num_dispatches == 1);
      CHECK(arr1d_dispatches.dispatches[0].shader_key.format_is_96bit);
      CHECK((arr1d_dispatches.dispatches[0].user_data[0] & 0x3ffff) == dst_pitch_dw[1]);
      CHECK(arr1d_dispatches.dispatches[0].user_data[4] == src_pitch_dw[0]);
   }

   printf("ok  test_ac_prepare_compute_blit_96bit_level_stride (GFX8/10/11/12)\n");
}

int
main(void)
{
   test_96bit_slice_va_gfx9_plus();
   test_96bit_slice_va_gfx8();
   test_ac_prepare_compute_blit_96bit_level_stride();

   if (failures) {
      fprintf(stderr, "radv_96bit_cs_blit_test: %u/%u checks failed\n", failures, checks);
      return 1;
   }
   printf("radv_96bit_cs_blit_test: %u checks passed\n", checks);
   return 0;
}
