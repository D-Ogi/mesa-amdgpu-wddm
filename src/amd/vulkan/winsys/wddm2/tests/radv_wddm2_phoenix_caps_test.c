/* Copyright (c) 2026 D-Ogi */
/* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 */
/*
 * Host unit tests verifying multi-GPU RADV WDDM2 caps parsing for Phoenix
 * (1002:15BF, GC 11.0.1 / GFX11) and Cyan Skillfish (1002:13FE, GC 10.1.3 / GFX10):
 *   - GFX11 attribute ring sizing (ac_fill_attribute_ring_info, mandatory on GFX11+)
 *   - Family-agnostic compute node gating via submittable_node_mask
 *   - Marketing name preservation on non-0x13FE adapters
 *   - Default max_submitted_ibs fallback when blob leaves entries zero
 *   - Negative controls (unshifted ip_discovery_version, zero gl2c_cache_size, bad magic/version)
 */

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "ac_cmdbuf.h"
#include "ac_cmdbuf_cp.h"
#include "amdgfxregs.h"
#include "../radv_wddm2_bc250_caps.h"

static unsigned g_checks = 0;
static unsigned g_failures = 0;

#define CHECK(expr)                                                              \
   do {                                                                          \
      g_checks++;                                                                \
      if (!(expr)) {                                                             \
         g_failures++;                                                           \
         fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #expr);         \
      }                                                                          \
   } while (0)

static void
wr32(uint8_t *p, uint32_t off, uint32_t v)
{
   memcpy(p + off, &v, sizeof(v));
}

static void
wr64(uint8_t *p, uint32_t off, uint64_t v)
{
   memcpy(p + off, &v, sizeof(v));
}

static void
build_phoenix_blob(uint8_t blob[1472], bool compute_open, bool zero_max_ibs, bool zero_gl2c,
                   uint32_t gfx_ip_disc_ver)
{
   struct drm_amdgpu_info_device dev;
   memset(blob, 0, 1472);
   memset(&dev, 0, sizeof(dev));

   wr32(blob, 0, BC250_CAPS_MAGIC);
   wr32(blob, 4, 3u);
   wr32(blob, 8, 1472u);
   wr32(blob, 12, BC250_CAPS_F_MULTI_IB_SUBMIT);

   /* Phoenix 1002:15BF (Lenovo Legion Go, GC 11.0.1, 1 SE / 2 SA / 6 CU per SA = 12 CUs, 4 RB, 4 TCC). */
   dev.device_id = 0x15bfu;
   dev.chip_rev = 0x04u;
   dev.external_rev = 0x01u; /* PHOENIX1 */
   dev.pci_rev = 0x04u;
   dev.family = FAMILY_PHX;
   dev.num_shader_engines = 1u;
   dev.num_shader_arrays_per_engine = 2u;
   dev.gpu_counter_freq = 100000u; /* 100 MHz */
   dev.max_engine_clock = 2700000u;
   dev.max_memory_clock = 3200000u;
   dev.cu_active_number = 12u;
   dev.cu_ao_mask = 0x0fffu;
   dev.cu_bitmap[0][0] = 0x3fu;
   dev.cu_bitmap[0][1] = 0x3fu;
   dev.cu_ao_bitmap[0][0] = 0x3fu;
   dev.cu_ao_bitmap[0][1] = 0x3fu;
   dev.enabled_rb_pipes_mask = 0x0fu;
   dev.num_rb_pipes = 4u;
   dev.num_hw_gfx_contexts = 8u;
   dev.ids_flags = AMDGPU_IDS_FLAGS_FUSION;
   dev.virtual_address_offset = 0x200000ull;
   dev.virtual_address_max = 0x0000ffff80000000ull;
   dev.virtual_address_alignment = 4096u;
   dev.pte_fragment_size = 2u * 1024u * 1024u;
   dev.gart_page_size = 4096u;
   dev.vram_type = AMDGPU_VRAM_TYPE_DDR5;
   dev.vram_bit_width = 128u;
   dev.num_tcc_blocks = 4u;
   dev.tcp_cache_size = 32u;
   dev.gl1c_cache_size = 256u;
   dev.gl2c_cache_size = zero_gl2c ? 0u : 2048u;
   dev.mall_size = 0u;
   dev.pcie_gen = 4u;
   dev.pcie_num_lanes = 16u;
   memcpy(blob + BC250_OFF_DEVICE, &dev, sizeof(dev));

   wr64(blob, BC250_OFF_MEMORY + 0 * 32, 3ull << 30);
   wr64(blob, BC250_OFF_MEMORY + 1 * 32, 256ull << 20);
   wr64(blob, BC250_OFF_MEMORY + 2 * 32, 8ull << 30);

   /* GFX (0), COMPUTE (1), DMA (2) */
   wr32(blob, BC250_OFF_HW_IP_MASK, (1u << AMD_IP_GFX) | (1u << AMD_IP_COMPUTE) | (1u << AMD_IP_SDMA));
   /* GFX 11.0.1 */
   wr32(blob, BC250_OFF_HW_IP + AMD_IP_GFX * 40u + 0, 11u);
   wr32(blob, BC250_OFF_HW_IP + AMD_IP_GFX * 40u + 4, 0u);
   wr32(blob, BC250_OFF_HW_IP + AMD_IP_GFX * 40u + 16, 256u);
   wr32(blob, BC250_OFF_HW_IP + AMD_IP_GFX * 40u + 20, 4u);
   wr32(blob, BC250_OFF_HW_IP + AMD_IP_GFX * 40u + 24, 1u);
   wr32(blob, BC250_OFF_HW_IP + AMD_IP_GFX * 40u + 28, gfx_ip_disc_ver);
   wr32(blob, BC250_OFF_HW_IP_INST + AMD_IP_GFX * 4u, 1u);
   /* COMPUTE 11.0.1 */
   wr32(blob, BC250_OFF_HW_IP + AMD_IP_COMPUTE * 40u + 0, 11u);
   wr32(blob, BC250_OFF_HW_IP + AMD_IP_COMPUTE * 40u + 4, 0u);
   wr32(blob, BC250_OFF_HW_IP + AMD_IP_COMPUTE * 40u + 16, 256u);
   wr32(blob, BC250_OFF_HW_IP + AMD_IP_COMPUTE * 40u + 20, 4u);
   wr32(blob, BC250_OFF_HW_IP + AMD_IP_COMPUTE * 40u + 24, 0x0fu);
   wr32(blob, BC250_OFF_HW_IP + AMD_IP_COMPUTE * 40u + 28, gfx_ip_disc_ver);
   wr32(blob, BC250_OFF_HW_IP_INST + AMD_IP_COMPUTE * 4u, 1u);
   /* SDMA 6.0.1 */
   wr32(blob, BC250_OFF_HW_IP + AMD_IP_SDMA * 40u + 0, 6u);
   wr32(blob, BC250_OFF_HW_IP + AMD_IP_SDMA * 40u + 4, 0u);
   wr32(blob, BC250_OFF_HW_IP + AMD_IP_SDMA * 40u + 16, 256u);
   wr32(blob, BC250_OFF_HW_IP + AMD_IP_SDMA * 40u + 20, 4u);
   wr32(blob, BC250_OFF_HW_IP + AMD_IP_SDMA * 40u + 24, 1u);
   wr32(blob, BC250_OFF_HW_IP + AMD_IP_SDMA * 40u + 28, 0x060001u);
   wr32(blob, BC250_OFF_HW_IP_INST + AMD_IP_SDMA * 4u, 1u);

   wr32(blob, BC250_OFF_GB_ADDR, 0x00000042u);
   wr32(blob, BC250_OFF_DRM_MAJOR, 3u);
   wr32(blob, BC250_OFF_DRM_MAJOR + 4, 57u);
   wr32(blob, BC250_OFF_DRM_MAJOR + 8, 0u);

   if (!zero_max_ibs) {
      wr32(blob, BC250_OFF_MAX_IBS + AMD_IP_GFX * 4u, 16u);
      wr32(blob, BC250_OFF_MAX_IBS + AMD_IP_COMPUTE * 4u, 16u);
      wr32(blob, BC250_OFF_MAX_IBS + AMD_IP_SDMA * 4u, 4u);
   }
   wr32(blob, BC250_OFF_NODE_MASK, compute_open ? 0x7u : 0x3u);
}

static void
build_bc250_blob(uint8_t blob[1472], bool compute_open)
{
   struct drm_amdgpu_info_device dev;
   memset(blob, 0, 1472);
   memset(&dev, 0, sizeof(dev));

   wr32(blob, 0, BC250_CAPS_MAGIC);
   wr32(blob, 4, 3u);
   wr32(blob, 8, 1472u);
   wr32(blob, 12, BC250_CAPS_F_MULTI_IB_SUBMIT);

   dev.device_id = 0x13feu;
   dev.chip_rev = 0x00u;
   dev.external_rev = 0x84u; /* GFX1013 */
   dev.family = FAMILY_NV;
   dev.num_shader_engines = 2u;
   dev.num_shader_arrays_per_engine = 2u;
   dev.gpu_counter_freq = 100000u;
   dev.max_engine_clock = 2000000u;
   dev.max_memory_clock = 1000000u;
   dev.cu_active_number = 24u;
   dev.cu_bitmap[0][0] = 0x3fu;
   dev.cu_bitmap[0][1] = 0x3fu;
   dev.cu_bitmap[1][0] = 0x3fu;
   dev.cu_bitmap[1][1] = 0x3fu;
   dev.cu_ao_bitmap[0][0] = 0x3fu;
   dev.cu_ao_bitmap[0][1] = 0x3fu;
   dev.cu_ao_bitmap[1][0] = 0x3fu;
   dev.cu_ao_bitmap[1][1] = 0x3fu;
   dev.enabled_rb_pipes_mask = 0xffffu;
   dev.num_rb_pipes = 16u;
   dev.num_hw_gfx_contexts = 8u;
   dev.virtual_address_offset = 0x200000ull;
   dev.virtual_address_max = 0x0000ffff80000000ull;
   dev.virtual_address_alignment = 4096u;
   dev.pte_fragment_size = 2u * 1024u * 1024u;
   dev.gart_page_size = 4096u;
   dev.num_tcc_blocks = 8u;
   dev.vram_type = AMDGPU_VRAM_TYPE_GDDR6;
   dev.vram_bit_width = 256u;
   memcpy(blob + BC250_OFF_DEVICE, &dev, sizeof(dev));

   wr64(blob, BC250_OFF_MEMORY + 0 * 32, 12ull << 30);
   wr64(blob, BC250_OFF_MEMORY + 1 * 32, 12ull << 30);
   wr64(blob, BC250_OFF_MEMORY + 2 * 32, 4ull << 30);

   wr32(blob, BC250_OFF_HW_IP_MASK, (1u << AMD_IP_GFX) | (1u << AMD_IP_COMPUTE) | (1u << AMD_IP_SDMA));
   wr32(blob, BC250_OFF_HW_IP + AMD_IP_GFX * 40u + 0, 10u);
   wr32(blob, BC250_OFF_HW_IP + AMD_IP_GFX * 40u + 4, 1u);
   wr32(blob, BC250_OFF_HW_IP + AMD_IP_GFX * 40u + 24, 1u);
   wr32(blob, BC250_OFF_HW_IP + AMD_IP_GFX * 40u + 28, 0x0a0103u);
   wr32(blob, BC250_OFF_HW_IP_INST + AMD_IP_GFX * 4u, 1u);
   wr32(blob, BC250_OFF_HW_IP + AMD_IP_COMPUTE * 40u + 0, 10u);
   wr32(blob, BC250_OFF_HW_IP + AMD_IP_COMPUTE * 40u + 4, 1u);
   wr32(blob, BC250_OFF_HW_IP + AMD_IP_COMPUTE * 40u + 24, 1u);
   wr32(blob, BC250_OFF_HW_IP + AMD_IP_COMPUTE * 40u + 28, 0x0a0103u);
   wr32(blob, BC250_OFF_HW_IP_INST + AMD_IP_COMPUTE * 4u, 1u);
   wr32(blob, BC250_OFF_MAX_IBS + AMD_IP_GFX * 4u, 16u);
   wr32(blob, BC250_OFF_MAX_IBS + AMD_IP_COMPUTE * 4u, 16u);
   wr32(blob, BC250_OFF_GB_ADDR, 0x00100044u);
   wr32(blob, BC250_OFF_NODE_MASK, compute_open ? 0x7u : 0x3u);
}

static void
test_phoenix_gfx1103_caps(void)
{
   uint8_t blob[1472];
   struct drm_amdgpu_info_device dev;
   struct drm_amdgpu_memory_info mem;
   struct radeon_info info;
   bool multi_ib = false;

   /* Case 1: Phoenix with compute node closed + default max_submitted_ibs fallback. */
   build_phoenix_blob(blob, false, true, false, 0x0b0001u);
   memset(&dev, 0, sizeof(dev));
   memset(&mem, 0, sizeof(mem));
   memset(&info, 0, sizeof(info));
   CHECK(!radv_wddm2_parse_bc250_caps_blob(blob, sizeof(blob) - 1, false, true, 1u, 46u, &dev, &mem, &info, NULL));
   CHECK(radv_wddm2_parse_bc250_caps_blob(blob, sizeof(blob), false, true, 1u, 46u, &dev, &mem, &info, &multi_ib));
   CHECK(multi_ib);
   CHECK(info.family == CHIP_PHOENIX);
   CHECK(info.gfx_level == GFX11);
   CHECK(info.pci_id == 0x15bfu);
   CHECK(info.num_se == 1u);
   CHECK(info.num_cu == 12u);
   CHECK(info.max_gflops == (256u * 12u * 2700u) / 1000u);
   CHECK(info.l2_cache_size == 2u * 1024u * 1024u);
   CHECK(info.attribute_ring_size_per_se == 1408u * 1024u);
   CHECK(info.total_attribute_pos_prim_ring_size == 1408u * 1024u);
   CHECK(info.ip[AMD_IP_GFX].ver_major == 11u && info.ip[AMD_IP_GFX].ver_minor == 0u &&
         info.ip[AMD_IP_GFX].ver_rev == 1u);
   CHECK(info.ip[AMD_IP_COMPUTE].num_queues == 0u);
   CHECK(info.max_submitted_ibs[AMD_IP_GFX] > 0u);
   CHECK(info.max_submitted_ibs[AMD_IP_COMPUTE] == 0u);
   CHECK(info.instr_prefetch_distance == 3u);

   /* Case 2: Phoenix with compute node OPEN -> exposes exactly 1 compute queue. */
   build_phoenix_blob(blob, true, false, false, 0x0b0001u);
   memset(&dev, 0, sizeof(dev));
   memset(&mem, 0, sizeof(mem));
   memset(&info, 0, sizeof(info));
   CHECK(radv_wddm2_parse_bc250_caps_blob(blob, sizeof(blob), false, true, 1u, 46u, &dev, &mem, &info, &multi_ib));
   CHECK(info.family == CHIP_PHOENIX);
   CHECK(info.gfx_level == GFX11);
   CHECK(info.ip[AMD_IP_COMPUTE].num_queues == 1u);
   CHECK(info.max_submitted_ibs[AMD_IP_GFX] == 16u);
   CHECK(info.max_submitted_ibs[AMD_IP_COMPUTE] == 16u);
   CHECK(info.attribute_ring_size_per_se == 1408u * 1024u);

   /* Case 3: has_os_gtt preserves OS GTT query result (both non-zero and zero). */
   build_phoenix_blob(blob, false, false, false, 0x0b0001u);
   memset(&dev, 0, sizeof(dev));
   memset(&mem, 0, sizeof(mem));
   memset(&info, 0, sizeof(info));
   mem.gtt.total_heap_size = 6ull * 1024ull * 1024ull * 1024ull;
   CHECK(radv_wddm2_parse_bc250_caps_blob(blob, sizeof(blob), true, true, 1u, 46u, &dev, &mem, &info, NULL));
   CHECK(mem.gtt.total_heap_size == 6ull * 1024ull * 1024ull * 1024ull);

   memset(&dev, 0, sizeof(dev));
   memset(&mem, 0, sizeof(mem));
   memset(&info, 0, sizeof(info));
   mem.gtt.total_heap_size = 0ull;
   CHECK(radv_wddm2_parse_bc250_caps_blob(blob, sizeof(blob), true, true, 1u, 46u, &dev, &mem, &info, NULL));
   CHECK(mem.gtt.total_heap_size == 0ull);
}

static void
test_phoenix_negative_controls(void)
{
   uint8_t blob[1472];
   struct drm_amdgpu_info_device dev;
   struct drm_amdgpu_memory_info mem;
   struct radeon_info info;

   /* Negative 1: unshifted 32-bit IP version (0x0B000100) puts 0 into ver_major -> rejected, not GFX11. */
   build_phoenix_blob(blob, false, false, false, 0x0b000100u);
   memset(&dev, 0, sizeof(dev));
   memset(&mem, 0, sizeof(mem));
   memset(&info, 0, sizeof(info));
   bool ok = radv_wddm2_parse_bc250_caps_blob(blob, sizeof(blob), false, true, 1u, 46u, &dev, &mem, &info, NULL);
   CHECK(!ok);
   CHECK(info.ip[AMD_IP_GFX].ver_major == 0u);
   CHECK(info.gfx_level != GFX11);

   /* Negative 2: zero gl2c_cache_size produces zero attribute ring (proves KMD MUST populate gl2c_cache_size). */
   build_phoenix_blob(blob, false, false, true, 0x0b0001u);
   memset(&dev, 0, sizeof(dev));
   memset(&mem, 0, sizeof(mem));
   memset(&info, 0, sizeof(info));
   CHECK(radv_wddm2_parse_bc250_caps_blob(blob, sizeof(blob), false, true, 1u, 46u, &dev, &mem, &info, NULL));
   CHECK(info.l2_cache_size == 0u);
   CHECK(info.attribute_ring_size_per_se == 0u);

   /* Negative 3: bad magic or unsupported version (only v3 and v4 are accepted) rejected cleanly. */
   build_phoenix_blob(blob, false, false, false, 0x0b0001u);
   wr32(blob, 0, 0x12345678u);
   CHECK(!radv_wddm2_parse_bc250_caps_blob(blob, sizeof(blob), false, true, 1u, 46u, &dev, &mem, &info, NULL));
   wr32(blob, 0, BC250_CAPS_MAGIC);
   const uint32_t bad_versions[] = { 0u, 1u, 2u, 5u, UINT32_MAX };
   for (size_t vi = 0; vi < sizeof(bad_versions) / sizeof(bad_versions[0]); ++vi) {
      CHECK(!bc250_umd_private_version_supported(bad_versions[vi]));
      wr32(blob, 4, bad_versions[vi]);
      CHECK(!radv_wddm2_parse_bc250_caps_blob(blob, sizeof(blob), false, true, 1u, 46u, &dev, &mem, &info, NULL));
   }
   CHECK(bc250_umd_private_version_supported(BC250_UMD_PRIVATE_VERSION));
   CHECK(bc250_umd_private_version_supported(BC250_UMD_PRIVATE_VERSION_VCN));
   wr32(blob, 4, BC250_UMD_PRIVATE_VERSION_VCN);
   memset(&dev, 0, sizeof(dev));
   memset(&mem, 0, sizeof(mem));
   memset(&info, 0, sizeof(info));
   CHECK(radv_wddm2_parse_bc250_caps_blob(blob, sizeof(blob), false, true, 1u, 46u, &dev, &mem, &info, NULL));
   wr32(blob, 4, BC250_UMD_PRIVATE_VERSION);
   memset(&dev, 0, sizeof(dev));
   memset(&mem, 0, sizeof(mem));
   memset(&info, 0, sizeof(info));
   CHECK(radv_wddm2_parse_bc250_caps_blob(blob, sizeof(blob), false, true, 1u, 46u, &dev, &mem, &info, NULL));

   /* Negative 4: unsupported graphics family (GFX1200 > GFX11 and Vega10 GFX9 < GFX10)
    * both pass ac_identify_chip and must fail closed at the GFX10..GFX11 family gate. */
   build_phoenix_blob(blob, false, false, false, 0x0c0000u);
   wr32(blob, BC250_OFF_DEVICE + offsetof(struct drm_amdgpu_info_device, family), FAMILY_NV4);
   wr32(blob, BC250_OFF_DEVICE + offsetof(struct drm_amdgpu_info_device, external_rev), 0x40u);
   wr32(blob, BC250_OFF_HW_IP + 0, 12u);
   memset(&dev, 0, sizeof(dev));
   memset(&mem, 0, sizeof(mem));
   memset(&info, 0, sizeof(info));
   CHECK(!radv_wddm2_parse_bc250_caps_blob(blob, sizeof(blob), false, true, 1u, 46u, &dev, &mem, &info, NULL));
   CHECK(info.family == CHIP_GFX1200 && info.gfx_level == GFX12);

   build_phoenix_blob(blob, false, false, false, 0x090000u);
   wr32(blob, BC250_OFF_DEVICE + offsetof(struct drm_amdgpu_info_device, family), FAMILY_AI);
   wr32(blob, BC250_OFF_DEVICE + offsetof(struct drm_amdgpu_info_device, external_rev), 0x01u);
   wr32(blob, BC250_OFF_HW_IP + 0, 9u);
   memset(&dev, 0, sizeof(dev));
   memset(&mem, 0, sizeof(mem));
   memset(&info, 0, sizeof(info));
   CHECK(!radv_wddm2_parse_bc250_caps_blob(blob, sizeof(blob), false, true, 1u, 46u, &dev, &mem, &info, NULL));
   CHECK(info.family == CHIP_VEGA10 && info.gfx_level == GFX9);

   /* Adjacent excluded levels: GFX10_3 (Navi 21) and GFX11_5 (Strix Point) also fail closed. */
   build_phoenix_blob(blob, false, false, false, 0x0a0300u);
   wr32(blob, BC250_OFF_DEVICE + offsetof(struct drm_amdgpu_info_device, family), FAMILY_NV);
   wr32(blob, BC250_OFF_DEVICE + offsetof(struct drm_amdgpu_info_device, external_rev), 0x28u);
   wr32(blob, BC250_OFF_HW_IP + 0, 10u);
   wr32(blob, BC250_OFF_HW_IP + 4, 3u);
   memset(&dev, 0, sizeof(dev));
   memset(&mem, 0, sizeof(mem));
   memset(&info, 0, sizeof(info));
   CHECK(!radv_wddm2_parse_bc250_caps_blob(blob, sizeof(blob), false, true, 1u, 46u, &dev, &mem, &info, NULL));
   CHECK(info.family == CHIP_NAVI21 && info.gfx_level == GFX10_3);

   build_phoenix_blob(blob, false, false, false, 0x0b0500u);
   wr32(blob, BC250_OFF_DEVICE + offsetof(struct drm_amdgpu_info_device, family), FAMILY_STX);
   wr32(blob, BC250_OFF_DEVICE + offsetof(struct drm_amdgpu_info_device, external_rev), 0x01u);
   wr32(blob, BC250_OFF_HW_IP + 0, 11u);
   wr32(blob, BC250_OFF_HW_IP + 4, 5u);
   memset(&dev, 0, sizeof(dev));
   memset(&mem, 0, sizeof(mem));
   memset(&info, 0, sizeof(info));
   CHECK(!radv_wddm2_parse_bc250_caps_blob(blob, sizeof(blob), false, true, 1u, 46u, &dev, &mem, &info, NULL));
   CHECK(info.family == CHIP_STRIX1 && info.gfx_level == GFX11_5);
}

static void
test_bc250_invariance_and_marketing_name(void)
{
   uint8_t blob[1472];
   struct drm_amdgpu_info_device dev;
   struct drm_amdgpu_memory_info mem;
   struct radeon_info info;
   char name[128];

   build_bc250_blob(blob, true);
   memset(&dev, 0, sizeof(dev));
   memset(&mem, 0, sizeof(mem));
   memset(&info, 0, sizeof(info));
   CHECK(radv_wddm2_parse_bc250_caps_blob(blob, sizeof(blob), false, true, 1u, 46u, &dev, &mem, &info, NULL));
   CHECK(info.family == CHIP_GFX1013);
   CHECK(info.gfx_level == GFX10);
   CHECK(info.pci_id == 0x13feu);
   CHECK(info.attribute_ring_size_per_se == 0u);
   CHECK(info.ip[AMD_IP_COMPUTE].num_queues == 1u);
   CHECK(info.max_gflops == (128u * 24u * 2000u) / 1000u);

   build_bc250_blob(blob, false);
   memset(&dev, 0, sizeof(dev));
   memset(&mem, 0, sizeof(mem));
   memset(&info, 0, sizeof(info));
   CHECK(radv_wddm2_parse_bc250_caps_blob(blob, sizeof(blob), false, true, 1u, 46u, &dev, &mem, &info, NULL));
   CHECK(info.family == CHIP_GFX1013);
   CHECK(info.ip[AMD_IP_COMPUTE].num_queues == 0u);
   CHECK(info.max_submitted_ibs[AMD_IP_COMPUTE] == 0u);

   /* Marketing name: 0x13FE always reports AMD BC-250; 0x15BF preserves genuine KMD AdapterString. */
   snprintf(name, sizeof(name), "Microsoft Basic Display Adapter");
   radv_wddm2_select_bc250_marketing_name(0x13feu, true, name, sizeof(name));
   CHECK(strcmp(name, "AMD BC-250") == 0);

   snprintf(name, sizeof(name), "AMD Radeon Graphics");
   radv_wddm2_select_bc250_marketing_name(0x15bfu, true, name, sizeof(name));
   CHECK(strcmp(name, "AMD Radeon Graphics") == 0);

   snprintf(name, sizeof(name), "Microsoft Basic Display Adapter");
   radv_wddm2_select_bc250_marketing_name(0x15bfu, true, name, sizeof(name));
   CHECK(strcmp(name, "AMD Radeon Graphics (0x15BF)") == 0);

   name[0] = '\0';
   radv_wddm2_select_bc250_marketing_name(0x15bfu, false, name, sizeof(name));
   CHECK(strcmp(name, "AMD Radeon Graphics (0x15BF)") == 0);
}

static uint32_t
emit_gfx11_attr_ring_mem_size(const struct radeon_info *info)
{
   uint32_t dw[16];
   memset(dw, 0, sizeof(dw));
   struct ac_cmdbuf cs = {
      .cdw = 0,
      .max_dw = 16,
      .reserved_dw = 16,
      .buf = dw,
   };
   const uint64_t va = ((uint64_t)info->address32_hi << 32) | 0x00100000ull;
   ac_emit_cp_gfx11_ge_rings(&cs, info, va, false);
   CHECK(cs.cdw >= 6u);
   return G_03111C_MEM_SIZE(dw[5]);
}

static void
test_phoenix_attr_ring_sizing(void)
{
   struct radeon_info info;

   /* 1. Phoenix with 2 MiB L2, 1 SE, no L3 -> 1408 KiB (1400 KiB aligned to 64 KiB, MEM_SIZE=21). */
   memset(&info, 0, sizeof(info));
   info.family = CHIP_PHOENIX;
   info.gfx_level = GFX11;
   info.num_se = 1u;
   info.max_se = 1u;
   info.l3_cache_size_mb = 0u;
   info.l2_cache_size = 2u * 1024u * 1024u;
   info.address32_hi = 1u;
   ac_fill_attribute_ring_info(&info);
   CHECK(info.attribute_ring_size_per_se == 1408u * 1024u);
   CHECK(info.total_attribute_pos_prim_ring_size == 1408u * 1024u);
   CHECK(((info.attribute_ring_size_per_se >> 16) - 1u) == 21u);
   CHECK(emit_gfx11_attr_ring_mem_size(&info) == 21u);

   /* 1b. Phoenix2 with 2 MiB L2 -> also 1408 KiB (MEM_SIZE=21). */
   memset(&info, 0, sizeof(info));
   info.family = CHIP_PHOENIX2;
   info.gfx_level = GFX11;
   info.num_se = 1u;
   info.max_se = 1u;
   info.l3_cache_size_mb = 0u;
   info.l2_cache_size = 2u * 1024u * 1024u;
   info.address32_hi = 1u;
   ac_fill_attribute_ring_info(&info);
   CHECK(info.attribute_ring_size_per_se == 1408u * 1024u);
   CHECK(info.total_attribute_pos_prim_ring_size == 1408u * 1024u);
   CHECK(emit_gfx11_attr_ring_mem_size(&info) == 21u);

   /* 1c. Hawk Point 1 (FAMILY_PHX, external_rev 0xC0 -> CHIP_PHOENIX, 2 MiB L2, no L3)
    * through the full caps blob parser -> 1408 KiB (MEM_SIZE=21). */
   {
      uint8_t hp_blob[1472];
      struct drm_amdgpu_info_device hp_dev;
      struct drm_amdgpu_memory_info hp_mem;
      struct radeon_info hp_info;
      build_phoenix_blob(hp_blob, false, false, false, 0x0b0001u);
      memcpy(&hp_dev, hp_blob + BC250_OFF_DEVICE, sizeof(hp_dev));
      hp_dev.device_id = 0x1900u;
      hp_dev.external_rev = 0xc0u; /* HAWK_POINT1 */
      memcpy(hp_blob + BC250_OFF_DEVICE, &hp_dev, sizeof(hp_dev));
      memset(&hp_dev, 0, sizeof(hp_dev));
      memset(&hp_mem, 0, sizeof(hp_mem));
      memset(&hp_info, 0, sizeof(hp_info));
      CHECK(radv_wddm2_parse_bc250_caps_blob(hp_blob, sizeof(hp_blob), false, true, 1u, 46u,
                                             &hp_dev, &hp_mem, &hp_info, NULL));
      CHECK(hp_info.family == CHIP_PHOENIX);
      CHECK(hp_info.l2_cache_size == 2u * 1024u * 1024u);
      CHECK(hp_info.l3_cache_size_mb == 0u);
      CHECK(hp_info.attribute_ring_size_per_se == 1408u * 1024u);
      CHECK(hp_info.total_attribute_pos_prim_ring_size == 1408u * 1024u);
      CHECK(emit_gfx11_attr_ring_mem_size(&hp_info) == 21u);
   }

   /* 2. Phoenix / Phoenix2 with < 2 MiB L2 (1 MiB) -> stays l2 / 2 (512 KiB, MEM_SIZE=7). */
   static const enum radeon_family phx_families[] = { CHIP_PHOENIX, CHIP_PHOENIX2 };
   for (size_t i = 0; i < sizeof(phx_families) / sizeof(phx_families[0]); i++) {
      memset(&info, 0, sizeof(info));
      info.family = phx_families[i];
      info.gfx_level = GFX11;
      info.num_se = 1u;
      info.max_se = 1u;
      info.l3_cache_size_mb = 0u;
      info.l2_cache_size = 1u * 1024u * 1024u;
      info.address32_hi = 1u;
      ac_fill_attribute_ring_info(&info);
      CHECK(info.attribute_ring_size_per_se == 512u * 1024u);
      CHECK(info.total_attribute_pos_prim_ring_size == 512u * 1024u);
      CHECK(emit_gfx11_attr_ring_mem_size(&info) == 7u);
   }

   /* 3. Non-Phoenix GFX11 APU without L3 (2 MiB L2) -> stays 768 KiB (MEM_SIZE=11). */
   memset(&info, 0, sizeof(info));
   info.family = CHIP_STRIX1;
   info.gfx_level = GFX11_5;
   info.num_se = 1u;
   info.max_se = 1u;
   info.l3_cache_size_mb = 0u;
   info.l2_cache_size = 2u * 1024u * 1024u;
   info.address32_hi = 1u;
   ac_fill_attribute_ring_info(&info);
   CHECK(info.attribute_ring_size_per_se == 768u * 1024u);
   CHECK(info.total_attribute_pos_prim_ring_size == 768u * 1024u);
   CHECK(emit_gfx11_attr_ring_mem_size(&info) == 11u);

   /* 4a. GFX11 with L3 (Navi31) -> stays 1408 KiB (MEM_SIZE=21). */
   memset(&info, 0, sizeof(info));
   info.family = CHIP_NAVI31;
   info.gfx_level = GFX11;
   info.num_se = 6u;
   info.max_se = 6u;
   info.l3_cache_size_mb = 96u;
   info.l2_cache_size = 6u * 1024u * 1024u;
   info.address32_hi = 1u;
   ac_fill_attribute_ring_info(&info);
   CHECK(info.attribute_ring_size_per_se == 1408u * 1024u);
   CHECK(info.total_attribute_pos_prim_ring_size == 1408u * 1024u * 6u);
   CHECK(emit_gfx11_attr_ring_mem_size(&info) == 21u);

   /* 4b. GFX12 (Navi48) -> stays 1408 KiB per SE (MEM_SIZE=21). */
   memset(&info, 0, sizeof(info));
   info.family = CHIP_GFX1201;
   info.gfx_level = GFX12;
   info.num_se = 4u;
   info.max_se = 4u;
   info.l3_cache_size_mb = 64u;
   info.l2_cache_size = 8u * 1024u * 1024u;
   info.address32_hi = 1u;
   ac_fill_attribute_ring_info(&info);
   CHECK(info.attribute_ring_size_per_se == 1408u * 1024u);
   CHECK(emit_gfx11_attr_ring_mem_size(&info) == 21u);

   /* 5. BC-250 GFX10 (CHIP_GFX1013) -> untouched (0). */
   memset(&info, 0, sizeof(info));
   info.family = CHIP_GFX1013;
   info.gfx_level = GFX10;
   info.num_se = 2u;
   info.max_se = 2u;
   info.l2_cache_size = 4u * 1024u * 1024u;
   ac_fill_attribute_ring_info(&info);
   CHECK(info.attribute_ring_size_per_se == 0u);
   CHECK(info.total_attribute_pos_prim_ring_size == 0u);
}

int
main(void)
{
   test_phoenix_gfx1103_caps();
   test_phoenix_negative_controls();
   test_bc250_invariance_and_marketing_name();
   test_phoenix_attr_ring_sizing();
   printf("radv_wddm2_phoenix_caps_test: checks=%u failures=%u\n", g_checks, g_failures);
   return g_failures ? 1 : 0;
}
