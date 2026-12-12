/* SPDX-License-Identifier: MIT */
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
test_spirv_parse(uint32_t build_flags)
{
   CHECK(ARRAY_SIZE(tools_decode_spv) > 5);
   CHECK(tools_decode_spv[0] == 0x07230203u);

   struct nir_spirv_specialization *spec = vtn_alloc_specialization(1);
   CHECK(spec != NULL);
   CHECK(vtn_add_specialization_entry(spec, 0, BUILD_FLAGS_ID, sizeof(build_flags), &build_flags, false));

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
      .GroupNonUniformBallot = true,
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

   nir_shader *nir = spirv_to_nir(tools_decode_spv, ARRAY_SIZE(tools_decode_spv), spec, MESA_SHADER_COMPUTE, "main",
                                  &spirv_opts, &nir_opts);
   vtn_free_specialization(spec);
   CHECK(nir != NULL);
   nir_validate_shader(nir, "tools_decode.spv.h");
   ralloc_free(nir);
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
   test_spirv_parse(0u);
   test_spirv_parse(RADV_BUILD_FLAG_BVH8);
   test_gfx12_prim_node_bit_roundtrip();
   test_private_hook_abi();
   glsl_type_singleton_decref();

   printf("radv_rtas_tools_vis_test: PASS (%u checks)\n", checks);
   return 0;
}
