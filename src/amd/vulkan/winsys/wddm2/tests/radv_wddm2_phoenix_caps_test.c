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
   CHECK(radv_wddm2_parse_bc250_caps_blob(blob, false, true, 1u, 46u, &dev, &mem, &info, &multi_ib));
   CHECK(multi_ib);
   CHECK(info.family == CHIP_PHOENIX);
   CHECK(info.gfx_level == GFX11);
   CHECK(info.pci_id == 0x15bfu);
   CHECK(info.num_se == 1u);
   CHECK(info.num_cu == 12u);
   CHECK(info.max_gflops == (256u * 12u * 2700u) / 1000u);
   CHECK(info.l2_cache_size == 2u * 1024u * 1024u);
   CHECK(info.attribute_ring_size_per_se == 768u * 1024u);
   CHECK(info.total_attribute_pos_prim_ring_size == 768u * 1024u);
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
   CHECK(radv_wddm2_parse_bc250_caps_blob(blob, false, true, 1u, 46u, &dev, &mem, &info, &multi_ib));
   CHECK(info.family == CHIP_PHOENIX);
   CHECK(info.gfx_level == GFX11);
   CHECK(info.ip[AMD_IP_COMPUTE].num_queues == 1u);
   CHECK(info.max_submitted_ibs[AMD_IP_GFX] == 16u);
   CHECK(info.max_submitted_ibs[AMD_IP_COMPUTE] == 16u);
   CHECK(info.attribute_ring_size_per_se == 768u * 1024u);

   /* Case 3: has_os_gtt preserves OS GTT query result (both non-zero and zero). */
   build_phoenix_blob(blob, false, false, false, 0x0b0001u);
   memset(&dev, 0, sizeof(dev));
   memset(&mem, 0, sizeof(mem));
   memset(&info, 0, sizeof(info));
   mem.gtt.total_heap_size = 6ull * 1024ull * 1024ull * 1024ull;
   CHECK(radv_wddm2_parse_bc250_caps_blob(blob, true, true, 1u, 46u, &dev, &mem, &info, NULL));
   CHECK(mem.gtt.total_heap_size == 6ull * 1024ull * 1024ull * 1024ull);

   memset(&dev, 0, sizeof(dev));
   memset(&mem, 0, sizeof(mem));
   memset(&info, 0, sizeof(info));
   mem.gtt.total_heap_size = 0ull;
   CHECK(radv_wddm2_parse_bc250_caps_blob(blob, true, true, 1u, 46u, &dev, &mem, &info, NULL));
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
   bool ok = radv_wddm2_parse_bc250_caps_blob(blob, false, true, 1u, 46u, &dev, &mem, &info, NULL);
   CHECK(!ok);
   CHECK(info.ip[AMD_IP_GFX].ver_major == 0u);
   CHECK(info.gfx_level != GFX11);

   /* Negative 2: zero gl2c_cache_size produces zero attribute ring (proves KMD MUST populate gl2c_cache_size). */
   build_phoenix_blob(blob, false, false, true, 0x0b0001u);
   memset(&dev, 0, sizeof(dev));
   memset(&mem, 0, sizeof(mem));
   memset(&info, 0, sizeof(info));
   CHECK(radv_wddm2_parse_bc250_caps_blob(blob, false, true, 1u, 46u, &dev, &mem, &info, NULL));
   CHECK(info.l2_cache_size == 0u);
   CHECK(info.attribute_ring_size_per_se == 0u);

   /* Negative 3: bad magic or version < 3 rejected cleanly. */
   build_phoenix_blob(blob, false, false, false, 0x0b0001u);
   wr32(blob, 0, 0x12345678u);
   CHECK(!radv_wddm2_parse_bc250_caps_blob(blob, false, true, 1u, 46u, &dev, &mem, &info, NULL));
   wr32(blob, 0, BC250_CAPS_MAGIC);
   wr32(blob, 4, 2u);
   CHECK(!radv_wddm2_parse_bc250_caps_blob(blob, false, true, 1u, 46u, &dev, &mem, &info, NULL));

   /* Negative 4: unsupported graphics family (GFX1200 > GFX11 and Vega10 GFX9 < GFX10)
    * both pass ac_identify_chip and must fail closed at the GFX10..GFX11 family gate. */
   build_phoenix_blob(blob, false, false, false, 0x0c0000u);
   wr32(blob, BC250_OFF_DEVICE + offsetof(struct drm_amdgpu_info_device, family), FAMILY_NV4);
   wr32(blob, BC250_OFF_DEVICE + offsetof(struct drm_amdgpu_info_device, external_rev), 0x40u);
   wr32(blob, BC250_OFF_HW_IP + 0, 12u);
   memset(&dev, 0, sizeof(dev));
   memset(&mem, 0, sizeof(mem));
   memset(&info, 0, sizeof(info));
   CHECK(!radv_wddm2_parse_bc250_caps_blob(blob, false, true, 1u, 46u, &dev, &mem, &info, NULL));
   CHECK(info.family == CHIP_GFX1200 && info.gfx_level == GFX12);

   build_phoenix_blob(blob, false, false, false, 0x090000u);
   wr32(blob, BC250_OFF_DEVICE + offsetof(struct drm_amdgpu_info_device, family), FAMILY_AI);
   wr32(blob, BC250_OFF_DEVICE + offsetof(struct drm_amdgpu_info_device, external_rev), 0x01u);
   wr32(blob, BC250_OFF_HW_IP + 0, 9u);
   memset(&dev, 0, sizeof(dev));
   memset(&mem, 0, sizeof(mem));
   memset(&info, 0, sizeof(info));
   CHECK(!radv_wddm2_parse_bc250_caps_blob(blob, false, true, 1u, 46u, &dev, &mem, &info, NULL));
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
   CHECK(!radv_wddm2_parse_bc250_caps_blob(blob, false, true, 1u, 46u, &dev, &mem, &info, NULL));
   CHECK(info.family == CHIP_NAVI21 && info.gfx_level == GFX10_3);

   build_phoenix_blob(blob, false, false, false, 0x0b0500u);
   wr32(blob, BC250_OFF_DEVICE + offsetof(struct drm_amdgpu_info_device, family), FAMILY_STX);
   wr32(blob, BC250_OFF_DEVICE + offsetof(struct drm_amdgpu_info_device, external_rev), 0x01u);
   wr32(blob, BC250_OFF_HW_IP + 0, 11u);
   wr32(blob, BC250_OFF_HW_IP + 4, 5u);
   memset(&dev, 0, sizeof(dev));
   memset(&mem, 0, sizeof(mem));
   memset(&info, 0, sizeof(info));
   CHECK(!radv_wddm2_parse_bc250_caps_blob(blob, false, true, 1u, 46u, &dev, &mem, &info, NULL));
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
   CHECK(radv_wddm2_parse_bc250_caps_blob(blob, false, true, 1u, 46u, &dev, &mem, &info, NULL));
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
   CHECK(radv_wddm2_parse_bc250_caps_blob(blob, false, true, 1u, 46u, &dev, &mem, &info, NULL));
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

int
main(void)
{
   test_phoenix_gfx1103_caps();
   test_phoenix_negative_controls();
   test_bc250_invariance_and_marketing_name();
   printf("radv_wddm2_phoenix_caps_test: checks=%u failures=%u\n", g_checks, g_failures);
   return g_failures ? 1 : 0;
}
