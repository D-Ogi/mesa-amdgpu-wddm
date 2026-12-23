/* Copyright (c) 2026 D-Ogi */
/* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 */
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "bvh/bvh_defines.h"
#include "compiler/spirv/nir_spirv.h"
#include "compiler/spirv/spirv_info.h"
#include "nir.h"
#include "radv_rtas_tools_vis.h"

extern VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL vk_icdGetInstanceProcAddr(VkInstance instance, const char *pName);

static const uint32_t tools_decode_spv[] = {
#include "bvh/tools_decode.spv.h"
};

static const uint32_t radv_leaf_spv[] = {
#include "bvh/radv_leaf.spv.h"
};

static const uint32_t encode_spv[] = {
#include "bvh/encode.spv.h"
};

static const uint32_t encode_gfx12_spv[] = {
#include "bvh/encode_gfx12.spv.h"
};

static unsigned checks;

#define CHECK(condition)                                                                                               \
   do {                                                                                                                \
      checks++;                                                                                                        \
      if (!(condition)) {                                                                                              \
         fprintf(stderr, "FAIL line %u: %s\n", __LINE__, #condition);                                                  \
         exit(1);                                                                                                      \
      }                                                                                                                \
   } while (0)

/* Minimal bit reader/writer mirroring tools_decode.comp and encode.h/encode_triangles_gfx12.comp. */
struct bit_buf {
   uint32_t dw[32];
   uint32_t bit_pos;
};

static void
bw_write(struct bit_buf *b, uint32_t val, uint32_t bits)
{
   for (uint32_t i = 0; i < bits; i++) {
      if ((val >> i) & 1u)
         b->dw[b->bit_pos >> 5] |= (1u << (b->bit_pos & 31u));
      b->bit_pos++;
   }
}

static uint32_t
br_read(const uint32_t dw[32], uint32_t bit_pos, uint32_t bit_count)
{
   if (bit_count == 0u)
      return 0u;
   uint32_t idx = bit_pos >> 5u;
   uint32_t shift = bit_pos & 31u;
   uint32_t val = dw[idx] >> shift;
   if (shift + bit_count > 32u)
      val |= dw[idx + 1u] << (32u - shift);
   if (bit_count < 32u)
      val &= (1u << bit_count) - 1u;
   return val;
}

static uint32_t
f2u(float f)
{
   uint32_t u;
   memcpy(&u, &f, sizeof(u));
   return u;
}

static void
test_layouts_and_sizes(void)
{
   CHECK(sizeof(struct radv_accel_struct_geometry_info) == 16);
   CHECK(offsetof(struct radv_accel_struct_geometry_info, first_primitive) == 12);
   CHECK(sizeof(struct radv_accel_struct_header) == 152);
   CHECK(sizeof(struct radv_accel_struct_header) % 8 == 0);
   CHECK(sizeof(struct radv_accel_struct_header_gfx12) == 216);
   CHECK(sizeof(struct radv_accel_struct_header_gfx12) % 8 == 0);
   CHECK(offsetof(struct radv_accel_struct_header, tools_visualization_size) == 120);
   CHECK(offsetof(struct radv_accel_struct_header, geometry_info_offset) == 128);
   CHECK(offsetof(struct radv_accel_struct_header, prim_nodes_offset) == 132);
   CHECK(offsetof(struct radv_accel_struct_header, prim_nodes_count) == 136);
   CHECK(offsetof(struct radv_accel_struct_header, tools_prim_dispatch_size) == 140);
   CHECK(sizeof(struct radv_header_init_data) == 64);
   CHECK(sizeof(struct tools_decode_args) == 24);

   /* TLAS size = 8 + instance_count * 64 */
   CHECK(radv_rtas_tools_visualization_size(VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR,
                                            VK_GEOMETRY_TYPE_INSTANCES_KHR, 1, 0) == 8);
   CHECK(radv_rtas_tools_visualization_size(VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR,
                                            VK_GEOMETRY_TYPE_INSTANCES_KHR, 1, 1) == 72);
   CHECK(radv_rtas_tools_visualization_size(VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR,
                                            VK_GEOMETRY_TYPE_INSTANCES_KHR, 1, 100) == 8 + 100 * 64);

   /* BLAS triangles = 8 + geom_count * 56 + prim_count * 36 */
   CHECK(radv_rtas_tools_visualization_size(VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
                                            VK_GEOMETRY_TYPE_TRIANGLES_KHR, 0, 0) == 8);
   CHECK(radv_rtas_tools_visualization_size(VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
                                            VK_GEOMETRY_TYPE_TRIANGLES_KHR, 3, 17) == 8 + 3 * 56 + 17 * 36);

   /* BLAS AABBs = 8 + geom_count * 56 + prim_count * 24 */
   CHECK(radv_rtas_tools_visualization_size(VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
                                            VK_GEOMETRY_TYPE_AABBS_KHR, 2, 11) == 8 + 2 * 56 + 11 * 24);

   /* OMM array returns 0 */
   CHECK(radv_rtas_tools_visualization_size(VK_ACCELERATION_STRUCTURE_TYPE_OPACITY_MICROMAP_KHR,
                                            VK_GEOMETRY_TYPE_TRIANGLES_KHR, 1, 10) == 0);
}

static void
test_spirv_parse_shader(const uint32_t *words, size_t word_count, uint32_t build_flags, const char *name)
{
   CHECK(word_count > 5);
   CHECK(words[0] == 0x07230203u);

   struct nir_spirv_specialization *spec = vtn_alloc_specialization(2);
   CHECK(spec != NULL);
   uint32_t subgroup_size = 64u;
   CHECK(vtn_add_specialization_entry(spec, 0, SUBGROUP_SIZE_ID, sizeof(subgroup_size), &subgroup_size, false));
   CHECK(vtn_add_specialization_entry(spec, 1, BUILD_FLAGS_ID, sizeof(build_flags), &build_flags, false));

   const struct spirv_capabilities caps = {
      .Shader = true,
      .Matrix = true,
      .Int64 = true,
      .Int8 = true,
      .Int16 = true,
      .Float16 = true,
      .PhysicalStorageBufferAddresses = true,
      .WorkgroupMemoryExplicitLayoutKHR = true,
      .GroupNonUniform = true,
      .GroupNonUniformVote = true,
      .GroupNonUniformArithmetic = true,
      .GroupNonUniformBallot = true,
      .GroupNonUniformShuffle = true,
      .GroupNonUniformClustered = true,
      .SignedZeroInfNanPreserve = true,
      .VulkanMemoryModel = true,
      .VulkanMemoryModelDeviceScope = true,
   };

   const struct spirv_to_nir_options spirv_opts = {
      .environment = NIR_SPIRV_VULKAN,
      .capabilities = &caps,
      .ubo_addr_format = nir_address_format_vec2_index_32bit_offset,
      .ssbo_addr_format = nir_address_format_vec2_index_32bit_offset,
      .phys_ssbo_addr_format = nir_address_format_64bit_global,
      .push_const_addr_format = nir_address_format_logical,
      .shared_addr_format = nir_address_format_32bit_offset,
   };

   const struct nir_shader_compiler_options nir_opts = {0};

   nir_shader *nir = spirv_to_nir(words, word_count, spec, MESA_SHADER_COMPUTE, "main", &spirv_opts, &nir_opts);
   vtn_free_specialization(spec);
   CHECK(nir != NULL);
   nir_validate_shader(nir, name);
   ralloc_free(nir);
}

static uint64_t
sim_addr_to_node(uint64_t addr)
{
   return (addr >> 3) & ((1ull << 45) - 1ull);
}

static uint64_t
sim_node_to_addr(uint64_t node)
{
   node &= ~7ull;
   node <<= 19;
   return (uint64_t)((int64_t)node >> 16);
}

struct dxr_inst_desc_64 {
   float transform[3][4];
   uint32_t instance_id_and_mask;
   uint32_t sbt_offset_and_flags;
   uint64_t acceleration_structure;
};

static void
sim_leaf_build_instance(const struct dxr_inst_desc_64 *src_ptr, bool blas_empty_nan, uint32_t global_id,
                        struct vk_ir_instance_node *ir, bool *is_active)
{
   memset(ir, 0xcd, sizeof(*ir));
   if (!src_ptr) {
      float qnan = NAN;
      ir->base.aabb.min = (vec3){qnan, qnan, qnan};
      ir->base.aabb.max = (vec3){qnan, qnan, qnan};
      ir->base_ptr = 0;
      memset(&ir->otw_matrix, 0, sizeof(ir->otw_matrix));
      ir->custom_instance_and_mask = 0;
      ir->sbt_offset_and_flags = 0;
      ir->instance_id = VK_BVH_INVALID_NODE;
      ir->root_flags = 0;
      *is_active = false;
      return;
   }

   ir->base_ptr = src_ptr->acceleration_structure;
   memcpy(&ir->otw_matrix, src_ptr->transform, sizeof(ir->otw_matrix));
   ir->custom_instance_and_mask = src_ptr->instance_id_and_mask;
   ir->sbt_offset_and_flags = src_ptr->sbt_offset_and_flags;

   if (src_ptr->acceleration_structure == 0 || src_ptr->instance_id_and_mask < (1u << 24u) || blas_empty_nan) {
      float qnan = NAN;
      ir->base.aabb.min = (vec3){qnan, qnan, qnan};
      ir->base.aabb.max = (vec3){qnan, qnan, qnan};
      ir->instance_id = VK_BVH_INVALID_NODE;
      ir->root_flags = 0;
      *is_active = false;
      return;
   }

   ir->base.aabb.min = (vec3){-1.0f, -1.0f, -1.0f};
   ir->base.aabb.max = (vec3){1.0f, 1.0f, 1.0f};
   ir->instance_id = global_id;
   ir->root_flags = 0;
   *is_active = true;
}

static void
sim_bvh4_encode_decode(const struct vk_ir_instance_node *ir, uint32_t blas_bvh_offset, struct dxr_inst_desc_64 *out)
{
   struct radv_bvh_instance_node hw;
   memset(&hw, 0, sizeof(hw));

   if (ir->instance_id == VK_BVH_INVALID_NODE) {
      hw.bvh_ptr = ir->base_ptr ? sim_addr_to_node(ir->base_ptr) : 0ull;
      hw.custom_instance_and_mask = ir->custom_instance_and_mask;
      hw.sbt_offset_and_flags = ir->sbt_offset_and_flags & 0xffffffu;
      hw.instance_id = VK_BVH_INVALID_NODE;
      hw.bvh_offset = 0u;
      hw.reserved[0] = ir->sbt_offset_and_flags >> 24;
      hw.reserved[1] = (uint32_t)(ir->base_ptr & 0x3full) | ((uint32_t)((ir->base_ptr >> 48) & 0xffffull) << 8u);
      hw.otw_matrix = ir->otw_matrix;
   } else {
      hw.bvh_ptr = sim_addr_to_node(ir->base_ptr + blas_bvh_offset) | (1ull << 54);
      hw.custom_instance_and_mask = ir->custom_instance_and_mask;
      hw.sbt_offset_and_flags = (ir->sbt_offset_and_flags & 0xffffffu) | RADV_INSTANCE_FORCE_OPAQUE;
      hw.instance_id = ir->instance_id;
      hw.bvh_offset = blas_bvh_offset;
      hw.reserved[0] = ir->sbt_offset_and_flags >> 24;
      hw.reserved[1] = 0u;
      hw.otw_matrix = ir->otw_matrix;
   }

   /* Mirror tools_decode.comp BVH4 path */
   memcpy(out->transform, &hw.otw_matrix, sizeof(out->transform));
   out->instance_id_and_mask = hw.custom_instance_and_mask;
   out->sbt_offset_and_flags = (hw.sbt_offset_and_flags & 0xffffffu) | ((hw.reserved[0] & 0xffu) << 24u);
   if (hw.instance_id == VK_BVH_INVALID_NODE) {
      uint64_t mid = sim_node_to_addr(hw.bvh_ptr) & 0x0000ffffffffffc0ull;
      uint64_t low = (uint64_t)(hw.reserved[1] & 0x3fu);
      uint64_t high = (uint64_t)((hw.reserved[1] >> 8u) & 0xffffu) << 48ull;
      out->acceleration_structure = high | mid | low;
   } else {
      out->acceleration_structure = sim_node_to_addr(hw.bvh_ptr) - hw.bvh_offset;
   }
}

static void
sim_bvh8_encode_decode(const struct vk_ir_instance_node *ir, uint32_t blas_bvh_offset, struct dxr_inst_desc_64 *out)
{
   struct radv_gfx12_instance_node hw;
   struct radv_gfx12_instance_node_user_data ud;
   memset(&hw, 0, sizeof(hw));
   memset(&ud, 0, sizeof(ud));

   if (ir->instance_id == VK_BVH_INVALID_NODE) {
      hw.pointer_flags_bvh_addr = ir->base_ptr ? sim_addr_to_node(ir->base_ptr) : 0ull;
      hw.parent_id = RADV_BVH_INVALID_NODE;
      hw.cull_mask_user_data = (ir->sbt_offset_and_flags & 0xffffffu) | (ir->custom_instance_and_mask & 0xff000000u);
      ud.otw_matrix = ir->otw_matrix;
      ud.custom_instance = ir->custom_instance_and_mask & 0xffffffu;
      ud.instance_index = VK_BVH_INVALID_NODE;
      ud.bvh_offset = 0u;
      ud.unused[0] = ir->sbt_offset_and_flags >> 24;
      ud.unused[1] = (uint32_t)(ir->base_ptr & 0x3full) | ((uint32_t)((ir->base_ptr >> 48) & 0xffffull) << 8u);
   } else {
      hw.pointer_flags_bvh_addr = sim_addr_to_node(ir->base_ptr + blas_bvh_offset) | (1ull << 54);
      hw.cull_mask_user_data = (ir->sbt_offset_and_flags & 0xffffffu) | (ir->custom_instance_and_mask & 0xff000000u);
      ud.otw_matrix = ir->otw_matrix;
      ud.custom_instance = ir->custom_instance_and_mask & 0xffffffu;
      ud.instance_index = ir->instance_id;
      ud.bvh_offset = blas_bvh_offset;
      ud.unused[0] = ir->sbt_offset_and_flags >> 24;
      ud.unused[1] = 0u;
   }

   /* Mirror tools_decode.comp BVH8 path */
   memcpy(out->transform, &ud.otw_matrix, sizeof(out->transform));
   out->instance_id_and_mask = (ud.custom_instance & 0xffffffu) | (hw.cull_mask_user_data & 0xff000000u);
   out->sbt_offset_and_flags = (hw.cull_mask_user_data & 0xffffffu) | ((ud.unused[0] & 0xffu) << 24u);
   if (ud.instance_index == VK_BVH_INVALID_NODE) {
      uint64_t mid = sim_node_to_addr(hw.pointer_flags_bvh_addr) & 0x0000ffffffffffc0ull;
      uint64_t low = (uint64_t)(ud.unused[1] & 0x3fu);
      uint64_t high = (uint64_t)((ud.unused[1] >> 8u) & 0xffffu) << 48ull;
      out->acceleration_structure = high | mid | low;
   } else {
      out->acceleration_structure = sim_node_to_addr(hw.pointer_flags_bvh_addr) - ud.bvh_offset;
   }
}

static void
test_tlas_inactive_instances_bvh4_and_bvh8(void)
{
   CHECK(sizeof(struct dxr_inst_desc_64) == 64);

   const struct dxr_inst_desc_64 cases[5] = {
      /* 0: active instance */
      {
         .transform = {{1.0f, 0.0f, 0.0f, 10.0f}, {0.0f, 1.0f, 0.0f, -20.0f}, {0.0f, 0.0f, 1.0f, 30.0f}},
         .instance_id_and_mask = 0x123456u | (0xffu << 24),
         .sbt_offset_and_flags = 0x000abcdu | (0x05u << 24),
         .acceleration_structure = 0x0000001234567800ull,
      },
      /* 1: mask == 0 with non-zero BLAS VA, matrix (including -0.0f), ID, SBT, flags */
      {
         .transform = {{2.0f, -0.0f, 0.5f, 4.0f}, {0.0f, 3.0f, 0.0f, 5.0f}, {-1.0f, 0.0f, 4.0f, 6.0f}},
         .instance_id_and_mask = 0x654321u | (0x00u << 24),
         .sbt_offset_and_flags = 0x00deadbu | (0x0bu << 24),
         .acceleration_structure = 0x0000002345678900ull,
      },
      /* 2: AccelerationStructure == 0 with non-zero matrix, mask, ID, SBT, flags */
      {
         .transform = {{0.5f, 0.25f, 0.0f, -1.0f}, {0.0f, 0.5f, 0.0f, -2.0f}, {0.0f, 0.0f, 0.5f, -3.0f}},
         .instance_id_and_mask = 0x00cafe0u | (0x5au << 24),
         .sbt_offset_and_flags = 0x0011223u | (0x07u << 24),
         .acceleration_structure = 0ull,
      },
      /* 3: empty BLAS (NaN bounds) with non-zero BLAS VA, matrix, mask, ID, SBT, flags */
      {
         .transform = {{1.0f, 2.0f, 3.0f, 4.0f}, {5.0f, 6.0f, 7.0f, 8.0f}, {9.0f, 10.0f, 11.0f, 12.0f}},
         .instance_id_and_mask = 0x00beef1u | (0x80u << 24),
         .sbt_offset_and_flags = 0x0044556u | (0x03u << 24),
         .acceleration_structure = 0x0000003456789a00ull,
      },
      /* 4: mask == 0 with arbitrary unaligned full 64-bit sentinel VA */
      {
         .transform = {{-1.0f, 0.0f, 0.0f, 0.0f}, {0.0f, -1.0f, 0.0f, 0.0f}, {0.0f, 0.0f, -1.0f, 0.0f}},
         .instance_id_and_mask = 0x0000007u | (0x00u << 24),
         .sbt_offset_and_flags = 0x0000009u | (0x0fu << 24),
         .acceleration_structure = 0xdeadbeefcafebabeull,
      },
   };
   const bool expect_active[5] = {true, false, false, false, false};
   const bool empty_blas[5] = {false, false, false, true, false};

   for (uint32_t i = 0; i < 5; i++) {
      struct vk_ir_instance_node ir;
      bool is_active = false;
      sim_leaf_build_instance(&cases[i], empty_blas[i], i, &ir, &is_active);
      CHECK(is_active == expect_active[i]);
      if (!expect_active[i]) {
         CHECK(isnan(ir.base.aabb.min.x));
         CHECK(isnan(ir.base.aabb.max.z));
         CHECK(ir.instance_id == VK_BVH_INVALID_NODE);
      } else {
         CHECK(ir.instance_id == i);
      }

      struct dxr_inst_desc_64 out4, out8;
      sim_bvh4_encode_decode(&ir, 256u, &out4);
      sim_bvh8_encode_decode(&ir, 384u, &out8);
      CHECK(memcmp(&out4, &cases[i], sizeof(out4)) == 0);
      CHECK(memcmp(&out8, &cases[i], sizeof(out8)) == 0);
   }

   /* ARRAY_OF_POINTERS NULL entry (src_ptr == 0): must decode to 64 zero bytes without dereference. */
   struct vk_ir_instance_node null_ir;
   bool null_active = true;
   sim_leaf_build_instance(NULL, false, 5, &null_ir, &null_active);
   CHECK(!null_active);
   CHECK(isnan(null_ir.base.aabb.min.x));
   CHECK(null_ir.instance_id == VK_BVH_INVALID_NODE);

   struct dxr_inst_desc_64 zero_ref, null_out4, null_out8;
   memset(&zero_ref, 0, sizeof(zero_ref));
   sim_bvh4_encode_decode(&null_ir, 256u, &null_out4);
   sim_bvh8_encode_decode(&null_ir, 384u, &null_out8);
   CHECK(memcmp(&null_out4, &zero_ref, sizeof(zero_ref)) == 0);
   CHECK(memcmp(&null_out8, &zero_ref, sizeof(zero_ref)) == 0);

   /* Verify GFX12 TLAS encode dispatch coverage and leaf buffer sizing for all leaf_node_count values. */
   const uint32_t counts[] = {0, 1, 2, 3, 4, 7, 8, 63, 64, 65, 1000};
   for (uint32_t c = 0; c < ARRAY_SIZE(counts); c++) {
      uint32_t leaf_count = counts[c];
      uint32_t internal_count = (leaf_count > 2u ? leaf_count : 2u) - 1u;
      uint32_t dispatch_threads = ((internal_count * 8u + 63u) / 64u) * 64u;
      CHECK(dispatch_threads >= leaf_count);
      /* Leaf region holds leaf_count * 256B on BVH8 (all active + inactive fit exactly). */
      uint64_t bvh8_leaf_bytes = (uint64_t)leaf_count * (sizeof(struct radv_gfx12_instance_node) +
                                                         sizeof(struct radv_gfx12_instance_node_user_data));
      CHECK(bvh8_leaf_bytes == (uint64_t)leaf_count * 256ull);
   }
}

static void
test_gfx12_prim_node_bit_roundtrip(void)
{
   /* Encode a 2-pair GFX12 compressed node (3 triangles: pair 0 has tri0+tri1, pair 1 has tri0 only)
    * with shared vertex prefix, trailing_zero_bits = 4, and distinct geometry/primitive IDs,
    * then decode with the exact same algorithm as tools_decode.comp.
    */
   struct bit_buf b;
   memset(&b, 0, sizeof(b));

   /* Construct 4 vertices sharing top 8 bits (0x40xxxxxx) and bottom 4 zero bits (0x.......0). */
   const uint32_t vx[4] = {0x40100010u, 0x40200020u, 0x40300030u, 0x40400040u};
   const uint32_t vy[4] = {0x41100010u, 0x41200020u, 0x41300030u, 0x41400040u};
   const uint32_t vz[4] = {0x42100010u, 0x42200020u, 0x42300030u, 0x42400040u};
   const uint32_t v_bits = 20u;
   const uint32_t tz = 4u;
   const uint32_t base_bits = 32u - tz - v_bits; /* 8 */

   const uint32_t gids[4] = {10u, 11u, 12u, 10u};
   const uint32_t pids[4] = {100u, 101u, 102u, 100u};
   const uint32_t gid_base_bits = 4u;
   const uint32_t gid_payload_bits = 4u;
   const uint32_t pid_base_bits = 8u;
   const uint32_t pid_payload_bits = 4u;
   const uint32_t pair_count = 2u;

   const uint32_t vert_array_pos = 52u + 3u * base_bits;
   const uint32_t midpoint = vert_array_pos + 4u * (3u * v_bits) + gid_base_bits + 3u * gid_payload_bits;

   /* Header (52 bits) */
   bw_write(&b, v_bits - 1u, 5);
   bw_write(&b, v_bits - 1u, 5);
   bw_write(&b, v_bits - 1u, 5);
   bw_write(&b, tz, 5);
   bw_write(&b, gid_base_bits / 2u, 4);
   bw_write(&b, gid_payload_bits / 2u, 4);
   bw_write(&b, pair_count - 1u, 3);
   bw_write(&b, 0u, 1);
   bw_write(&b, pid_base_bits, 5);
   bw_write(&b, pid_payload_bits, 5);
   bw_write(&b, midpoint, 10);
   CHECK(b.bit_pos == 52u);

   /* Prefixes */
   bw_write(&b, vx[0] >> (tz + v_bits), base_bits);
   bw_write(&b, vy[0] >> (tz + v_bits), base_bits);
   bw_write(&b, vz[0] >> (tz + v_bits), base_bits);
   CHECK(b.bit_pos == vert_array_pos);

   /* 4 vertices */
   for (uint32_t i = 0; i < 4; i++) {
      bw_write(&b, (vx[i] >> tz) & ((1u << v_bits) - 1u), v_bits);
      bw_write(&b, (vy[i] >> tz) & ((1u << v_bits) - 1u), v_bits);
      bw_write(&b, (vz[i] >> tz) & ((1u << v_bits) - 1u), v_bits);
   }

   /* Geometry IDs (reverse order: s=3, s=2, s=1, then base s=0 right before midpoint) */
   bw_write(&b, gids[3] & 0xfu, gid_payload_bits);
   bw_write(&b, gids[2] & 0xfu, gid_payload_bits);
   bw_write(&b, gids[1] & 0xfu, gid_payload_bits);
   bw_write(&b, gids[0], gid_base_bits);
   CHECK(b.bit_pos == midpoint);

   /* Primitive IDs (forward order: base s=0, s=1, s=2, s=3) */
   bw_write(&b, pids[0], pid_base_bits);
   bw_write(&b, pids[1] & 0xfu, pid_payload_bits);
   bw_write(&b, pids[2] & 0xfu, pid_payload_bits);
   bw_write(&b, pids[3] & 0xfu, pid_payload_bits);

   /* Pair descs at end in reverse pair order: pair 1 (single tri: v0=1,v1=2,v2=3), then pair 0 (tri0: 0,1,2; tri1: 0,2,3) */
   b.bit_pos = 1024u - 2u * 29u;
   /* pair 1 */
   bw_write(&b, 1u, 1);
   bw_write(&b, 0u, 1);
   bw_write(&b, 0u, 1);
   bw_write(&b, 0u, 12); /* no tri1 */
   bw_write(&b, 0u, 1);
   bw_write(&b, 1u, 1);
   bw_write(&b, 1u | (2u << 4) | (3u << 8), 12);
   /* pair 0 */
   bw_write(&b, 1u, 1);
   bw_write(&b, 0u, 1);
   bw_write(&b, 1u, 1);
   bw_write(&b, 0u | (2u << 4) | (3u << 8), 12); /* tri1 */
   bw_write(&b, 0u, 1);
   bw_write(&b, 1u, 1);
   bw_write(&b, 0u | (1u << 4) | (2u << 8), 12); /* tri0 */
   CHECK(b.bit_pos == 1024u);

   /* Decode identically to tools_decode.comp */
   uint32_t dec_mid = br_read(b.dw, 42u, 10u);
   uint32_t dec_gid_base = br_read(b.dw, dec_mid - gid_base_bits, gid_base_bits);
   uint32_t dec_pid_base = br_read(b.dw, dec_mid, pid_base_bits);
   uint32_t dec_px = br_read(b.dw, 52u, base_bits) << (tz + v_bits);
   uint32_t dec_py = br_read(b.dw, 52u + base_bits, base_bits) << (tz + v_bits);
   uint32_t dec_pz = br_read(b.dw, 52u + 2u * base_bits, base_bits) << (tz + v_bits);

   CHECK(dec_mid == midpoint);
   CHECK(dec_gid_base == gids[0]);
   CHECK(dec_pid_base == pids[0]);

   for (uint32_t i = 0; i < 4; i++) {
      uint32_t vp = vert_array_pos + i * 3u * v_bits;
      CHECK((dec_px | (br_read(b.dw, vp, v_bits) << tz)) == vx[i]);
      CHECK((dec_py | (br_read(b.dw, vp + v_bits, v_bits) << tz)) == vy[i]);
      CHECK((dec_pz | (br_read(b.dw, vp + 2u * v_bits, v_bits) << tz)) == vz[i]);
   }

   /* Verify pair 0 (tri0 + tri1) and pair 1 (tri0 only) */
   uint32_t pd0 = br_read(b.dw, 1024u - 29u, 29u);
   CHECK(((pd0 >> 3u) & 0xfffu) == (0u | (2u << 4) | (3u << 8)));
   CHECK(((pd0 >> 17u) & 0xfffu) == (0u | (1u << 4) | (2u << 8)));
   uint32_t gid1 = (dec_gid_base & ~0xfu) | br_read(b.dw, dec_mid - gid_base_bits - 1u * gid_payload_bits, gid_payload_bits);
   uint32_t pid1 = (dec_pid_base & ~0xfu) | br_read(b.dw, dec_mid + pid_base_bits + 0u * pid_payload_bits, pid_payload_bits);
   CHECK(gid1 == gids[1]);
   CHECK(pid1 == pids[1]);

   uint32_t pd1 = br_read(b.dw, 1024u - 2u * 29u, 29u);
   CHECK(((pd1 >> 3u) & 0xfffu) == 0u);
   CHECK(((pd1 >> 17u) & 0xfffu) == (1u | (2u << 4) | (3u << 8)));
   uint32_t gid2 = (dec_gid_base & ~0xfu) | br_read(b.dw, dec_mid - gid_base_bits - 2u * gid_payload_bits, gid_payload_bits);
   uint32_t pid2 = (dec_pid_base & ~0xfu) | br_read(b.dw, dec_mid + pid_base_bits + 1u * pid_payload_bits, pid_payload_bits);
   CHECK(gid2 == gids[2]);
   CHECK(pid2 == pids[2]);

   /* Also verify AABB encoding layout at bit 52 and midpoint. */
   struct bit_buf ab;
   memset(&ab, 0, sizeof(ab));
   const uint32_t aabb_mid = 88u * 8u;
   ab.bit_pos = 42u;
   bw_write(&ab, aabb_mid, 10);
   CHECK(ab.bit_pos == 52u);
   const float box[6] = {-1.5f, -2.25f, 0.0f, 3.5f, 4.75f, 9.0f};
   for (uint32_t i = 0; i < 6; i++)
      bw_write(&ab, f2u(box[i]), 32);
   ab.bit_pos = aabb_mid - 28u;
   bw_write(&ab, 7u, 28);
   bw_write(&ab, 42u, 28);
   CHECK(br_read(ab.dw, 42u, 10u) == aabb_mid);
   for (uint32_t i = 0; i < 6; i++)
      CHECK(br_read(ab.dw, 52u + i * 32u, 32u) == f2u(box[i]));
   CHECK(br_read(ab.dw, aabb_mid - 28u, 28u) == 7u);
   CHECK(br_read(ab.dw, aabb_mid, 28u) == 42u);
}

static void
test_private_hook_abi(void)
{
   PFN_bc250GetRtasToolsVisualizationProcs get_procs =
      (PFN_bc250GetRtasToolsVisualizationProcs)vk_icdGetInstanceProcAddr(NULL,
                                                                         BC250_RTAS_TOOLS_VISUALIZATION_QUERY_NAME);
   CHECK(get_procs != NULL);

   VkDevice fake_dev = (VkDevice)(uintptr_t)0x1234;
   Bc250RtasToolsVisualizationProcs procs;

   /* Reject NULL device or NULL out_procs. */
   memset(&procs, 0, sizeof(procs));
   procs.abi_version = BC250_RTAS_TOOLS_VISUALIZATION_ABI_VERSION;
   CHECK(get_procs(VK_NULL_HANDLE, &procs) == VK_FALSE);
   CHECK(get_procs(fake_dev, NULL) == VK_FALSE);

   /* Reject mismatched ABI versions (0 and 2). */
   procs.abi_version = 0u;
   CHECK(get_procs(fake_dev, &procs) == VK_FALSE);
   procs.abi_version = 2u;
   CHECK(get_procs(fake_dev, &procs) == VK_FALSE);

   /* Accept ABI version 1 and populate both command entrypoints. */
   memset(&procs, 0xaa, sizeof(procs));
   procs.abi_version = BC250_RTAS_TOOLS_VISUALIZATION_ABI_VERSION;
   CHECK(get_procs(fake_dev, &procs) == VK_TRUE);
   CHECK(procs.abi_version == BC250_RTAS_TOOLS_VISUALIZATION_ABI_VERSION);
   CHECK(procs.reserved == 0u);
   CHECK(procs.cmd_write_size != NULL);
   CHECK(procs.cmd_copy != NULL);
}

int
main(void)
{
   glsl_type_singleton_init_or_ref();
   test_layouts_and_sizes();
   test_spirv_parse_shader(tools_decode_spv, ARRAY_SIZE(tools_decode_spv), 0u, "tools_decode_bvh4");
   test_spirv_parse_shader(tools_decode_spv, ARRAY_SIZE(tools_decode_spv), RADV_BUILD_FLAG_BVH8, "tools_decode_bvh8");
   test_spirv_parse_shader(radv_leaf_spv, ARRAY_SIZE(radv_leaf_spv), 0u, "radv_leaf");
   test_spirv_parse_shader(encode_spv, ARRAY_SIZE(encode_spv), 0u, "encode_bvh4");
   test_spirv_parse_shader(encode_gfx12_spv, ARRAY_SIZE(encode_gfx12_spv),
                           RADV_BUILD_FLAG_WRITE_LEAF_NODE_OFFSETS, "encode_bvh8");
   test_gfx12_prim_node_bit_roundtrip();
   test_tlas_inactive_instances_bvh4_and_bvh8();
   test_private_hook_abi();
   glsl_type_singleton_decref();

   printf("radv_rtas_tools_vis_test: PASS (%u checks)\n", checks);
   return 0;
}
