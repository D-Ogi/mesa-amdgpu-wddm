/* SPDX-License-Identifier: MIT */
/*
 * Copyright 2026 D-Ogi
 *
 * Host unit tests for Mesa RADV WDDM2 VCN 4.0.2 unified video support:
 *   1. BC25 v4 caps parsing on Phoenix (1002:15BF, VCN 4.0.2):
 *      - vcn_fw_version=0x09118022 -> dec=9, enc_major=1, enc_minor=24, rev=34
 *      - info->vcn_ip_version == VCN_4_0_2, ip[AMD_IP_VCN_UNIFIED].num_queues == 1
 *      - reject inconsistent queue counts or ring masks
 *      - ac_fill_video_info(info, NULL) populates H.264/HEVC/AV1/VP9 decode and
 *        H.264/HEVC/AV1 encode caps and write_memory_supported (PCIE_ATOMICS)
 *      - Hosted / bound-queue devices do NOT advertise VCN video queues or extensions
 *   2. Negative controls (strict fail-closed for BC-250 / v3 KMD / disabled VCN):
 *      - BC25 v3 on BC-250 (0x13FE) and Phoenix -> 0 VCN queues
 *      - BC25 v4 with truncated size < 1432 -> 0 VCN queues
 *      - BC25 v4 with vcn_fw_version == 0 -> 0 VCN queues
 *      - BC25 v4 with vcn_unified_queues == 0 -> 0 VCN queues
 *      - BC25 v4 with node_mask = 0x5 (bit 3 clear) -> 0 VCN queues
 *      - BC25 v4 with wrong vcn_node_ordinal = 2 -> 0 VCN queues
 *      - BC25 v4 with pre-VCN4 IP version (VCN 3.0.0) or unknown IP version ->
 *        0 VCN queues, 0 instances, VCN_UNKNOWN, no decoded FW versions, no crash
 *   3. WDDM2 VCN context & command-stream submission path:
 *      - ctx_create lazily defers Node 3 (zero VCN context created for 3D-only apps)
 *      - First AMD_IP_VCN_ENC submit lazily opens Node 3 with BC2C ip_type=7, node=3
 *        and bc250_progress_va == 0 (kernel monitored fence, zero PM4 RELEASE_MEM)
 *      - VCN CS recording/finalize emits zero PM4 NOPs and zero IB chaining
 *      - bc250_multi_ib_submit == true: 2-IB single batch (num_ibs=2) and 18-IB
 *        multi-batch split (16 + 2), ip_type=7, flags=0 (no BC250_S_NO_MEM_SYNC)
 *      - bc250_multi_ib_submit == false: 2-IB VCN submit uses PM4-free native path
 *        capped at num_ibs == 1 per BC2S submission (2 submits of 1 IB each)
 *      - VCN wait + signal semaphores: WaitForSynchronizationObjectFromGpu on Node 3
 *        and merge_progress coalescing progress fence into SignalSynchronizationObjectFromGpu2
 *      - Failed lazy Node 3 creation (and missing progress value_map) returns
 *        VK_ERROR_DEVICE_LOST cleanly without leaking or crashing
 *      - Independent decode/encode winsys contexts create distinct Node 3 contexts
 */
#undef VK_USE_PLATFORM_WAYLAND_KHR
#undef VK_USE_PLATFORM_XLIB_KHR
#undef VK_USE_PLATFORM_XLIB_XRANDR_EXT

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ac_video.h"
#include "radv_device.h"
#include "radv_entrypoints.h"
#include "radv_instance.h"
#include "radv_physical_device.h"
#include "radv_video.h"
#include "util/bc250_host_bootstrap.h"
#include "util/macros.h"
#include "vk_wddm2_monitored_fence.h"
#include "winsys/common/radv_winsys_cs.h"
#include "winsys/wddm2/radv_wddm2_bc250.h"
#include "winsys/wddm2/radv_wddm2_bc250_caps.h"
#include "winsys/wddm2/radv_wddm2_bo.h"
#include "winsys/wddm2/radv_wddm2_cs.h"
#include "winsys/wddm2/radv_wddm2_winsys.h"

static unsigned g_checks = 0;
static unsigned g_failures = 0;

#define CHECK(expr)                                                              \
   do {                                                                          \
      g_checks++;                                                                \
      if (!(expr)) {                                                             \
         g_failures++;                                                           \
         fprintf(stderr, "FAIL %s:%d: %s\n", __func__, __LINE__, #expr);         \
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
build_phoenix_vcn_blob_ex(uint8_t blob[1472], uint32_t version, uint32_t blob_size, uint32_t node_mask,
                          uint32_t vcn_fw_version, uint32_t vcn_queues, uint32_t vcn_available_rings,
                          uint32_t vcn_node_ordinal, uint32_t vcn_ip_disc_ver)
{
   struct drm_amdgpu_info_device dev;
   memset(blob, 0, 1472);
   memset(&dev, 0, sizeof(dev));

   wr32(blob, 0, BC250_CAPS_MAGIC);
   wr32(blob, 4, version);
   wr32(blob, 8, blob_size);
   wr32(blob, 12, BC250_CAPS_F_MULTI_IB_SUBMIT);

   /* Phoenix 1002:15BF (GC 11.0.1, VCN 4.0.2). */
   dev.device_id = 0x15bfu;
   dev.chip_rev = 0x04u;
   dev.external_rev = 0x01u;
   dev.pci_rev = 0x04u;
   dev.family = FAMILY_PHX;
   dev.num_shader_engines = 1u;
   dev.num_shader_arrays_per_engine = 2u;
   dev.gpu_counter_freq = 100000u;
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
   dev.gl2c_cache_size = 2048u;
   dev.pcie_gen = 4u;
   dev.pcie_num_lanes = 16u;
   memcpy(blob + BC250_OFF_DEVICE, &dev, sizeof(dev));

   wr64(blob, BC250_OFF_MEMORY + 0 * 32, 3ull << 30);
   wr64(blob, BC250_OFF_MEMORY + 1 * 32, 256ull << 20);
   wr64(blob, BC250_OFF_MEMORY + 2 * 32, 8ull << 30);

   wr32(blob, BC250_OFF_HW_IP_MASK,
        (1u << AMD_IP_GFX) | (1u << AMD_IP_COMPUTE) | (1u << AMD_IP_SDMA) | (1u << AMD_IP_VCN_ENC));
   /* GFX 11.0.1 */
   wr32(blob, BC250_OFF_HW_IP + AMD_IP_GFX * 40u + 0, 11u);
   wr32(blob, BC250_OFF_HW_IP + AMD_IP_GFX * 40u + 4, 0u);
   wr32(blob, BC250_OFF_HW_IP + AMD_IP_GFX * 40u + 16, 256u);
   wr32(blob, BC250_OFF_HW_IP + AMD_IP_GFX * 40u + 20, 4u);
   wr32(blob, BC250_OFF_HW_IP + AMD_IP_GFX * 40u + 24, 1u);
   wr32(blob, BC250_OFF_HW_IP + AMD_IP_GFX * 40u + 28, 0x0b0001u);
   wr32(blob, BC250_OFF_HW_IP_INST + AMD_IP_GFX * 4u, 1u);
   /* COMPUTE 11.0.1 */
   wr32(blob, BC250_OFF_HW_IP + AMD_IP_COMPUTE * 40u + 0, 11u);
   wr32(blob, BC250_OFF_HW_IP + AMD_IP_COMPUTE * 40u + 4, 0u);
   wr32(blob, BC250_OFF_HW_IP + AMD_IP_COMPUTE * 40u + 16, 256u);
   wr32(blob, BC250_OFF_HW_IP + AMD_IP_COMPUTE * 40u + 20, 4u);
   wr32(blob, BC250_OFF_HW_IP + AMD_IP_COMPUTE * 40u + 24, 1u);
   wr32(blob, BC250_OFF_HW_IP + AMD_IP_COMPUTE * 40u + 28, 0x0b0001u);
   wr32(blob, BC250_OFF_HW_IP_INST + AMD_IP_COMPUTE * 4u, 1u);
   /* VCN unified (index 7) */
   wr32(blob, BC250_OFF_HW_IP + AMD_IP_VCN_ENC * 40u + 0, (vcn_ip_disc_ver >> 16) & 0xffu);
   wr32(blob, BC250_OFF_HW_IP + AMD_IP_VCN_ENC * 40u + 4, (vcn_ip_disc_ver >> 8) & 0xffu);
   wr32(blob, BC250_OFF_HW_IP + AMD_IP_VCN_ENC * 40u + 16, 256u);
   wr32(blob, BC250_OFF_HW_IP + AMD_IP_VCN_ENC * 40u + 20, 4u);
   wr32(blob, BC250_OFF_HW_IP + AMD_IP_VCN_ENC * 40u + 24, vcn_available_rings);
   wr32(blob, BC250_OFF_HW_IP + AMD_IP_VCN_ENC * 40u + 28, vcn_ip_disc_ver);
   wr32(blob, BC250_OFF_HW_IP_INST + AMD_IP_VCN_ENC * 4u, 1u);

   wr32(blob, BC250_OFF_GB_ADDR, 0x00000042u);
   wr32(blob, BC250_OFF_DRM_MAJOR, 3u);
   wr32(blob, BC250_OFF_DRM_MAJOR + 4, 59u);
   wr32(blob, BC250_OFF_DRM_MAJOR + 8, 0u);
   wr32(blob, BC250_OFF_MAX_IBS + AMD_IP_GFX * 4u, 16u);
   wr32(blob, BC250_OFF_MAX_IBS + AMD_IP_COMPUTE * 4u, 16u);
   wr32(blob, BC250_OFF_MAX_IBS + AMD_IP_VCN_ENC * 4u, 16u);
   wr32(blob, BC250_OFF_NODE_MASK, node_mask);

   wr32(blob, BC250_OFF_VCN_FW_VERSION, vcn_fw_version);
   wr32(blob, BC250_OFF_VCN_DEC_VERSION, (vcn_fw_version & 0x0F000000u) >> 24);
   wr32(blob, BC250_OFF_VCN_ENC_VERSION, (vcn_fw_version & 0x00FFF000u) >> 12);
   wr32(blob, BC250_OFF_VCN_UNIFIED_QUEUES, vcn_queues);
   wr32(blob, BC250_OFF_VCN_NODE_ORDINAL, vcn_node_ordinal);
}

static void
build_phoenix_vcn_blob(uint8_t blob[1472], uint32_t version, uint32_t node_mask, uint32_t vcn_fw_version,
                       uint32_t vcn_queues, uint32_t vcn_node_ordinal, uint32_t vcn_ip_disc_ver)
{
   build_phoenix_vcn_blob_ex(blob, version, 1472u, node_mask, vcn_fw_version, vcn_queues, 1u, vcn_node_ordinal,
                             vcn_ip_disc_ver);
}

static void
build_bc250_v3_blob(uint8_t blob[1472])
{
   struct drm_amdgpu_info_device dev;
   memset(blob, 0, 1472);
   memset(&dev, 0, sizeof(dev));

   wr32(blob, 0, BC250_CAPS_MAGIC);
   wr32(blob, 4, 3u);
   wr32(blob, 8, 1472u);
   wr32(blob, 12, BC250_CAPS_F_MULTI_IB_SUBMIT);

   dev.device_id = 0x13feu;
   dev.external_rev = 0x84u;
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

   /* Even if hw_ip_mask sets VCN bits or reserved_v3 carries nonzero garbage, v3 must expose 0 VCN queues. */
   wr32(blob, BC250_OFF_HW_IP_MASK,
        (1u << AMD_IP_GFX) | (1u << AMD_IP_COMPUTE) | (1u << AMD_IP_VCN_DEC) | (1u << AMD_IP_VCN_ENC));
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
   wr32(blob, BC250_OFF_HW_IP + AMD_IP_VCN_ENC * 40u + 0, 2u);
   wr32(blob, BC250_OFF_HW_IP + AMD_IP_VCN_ENC * 40u + 24, 1u);
   wr32(blob, BC250_OFF_HW_IP + AMD_IP_VCN_ENC * 40u + 28, 0x020000u);
   wr32(blob, BC250_OFF_GB_ADDR, 0x00100044u);
   wr32(blob, BC250_OFF_NODE_MASK, 0xdu);
   wr32(blob, BC250_OFF_VCN_FW_VERSION, 0x09118022u);
   wr32(blob, BC250_OFF_VCN_UNIFIED_QUEUES, 1u);
   wr32(blob, BC250_OFF_VCN_NODE_ORDINAL, 3u);
}

static VkResult
dummy_ctx_create_bindable(struct radeon_winsys *ws, enum radeon_ctx_priority priority,
                          struct radeon_winsys_ctx **ctx)
{
   (void)ws;
   (void)priority;
   (void)ctx;
   return VK_ERROR_FEATURE_NOT_PRESENT;
}

static void
test_caps_v4_phoenix_vcn402(void)
{
   uint8_t blob[1472];
   struct drm_amdgpu_info_device dev;
   struct drm_amdgpu_memory_info mem;
   struct radeon_info info;
   bool multi_ib = false;

   _Static_assert(AMD_IP_VCN_UNIFIED == AMD_IP_VCN_ENC, "VCN unified aliases AMD_IP_VCN_ENC");
   _Static_assert(AMD_IP_VCN_UNIFIED == BC250_IP_VCN_UNIFIED, "wire IP type matches AMD_IP_VCN_UNIFIED");

   build_phoenix_vcn_blob(blob, BC250_UMD_PRIVATE_VERSION_VCN, 0xdu, 0x09118022u, 1u, BC250_VCN_NODE, 0x040002u);
   memset(&dev, 0, sizeof(dev));
   memset(&mem, 0, sizeof(mem));
   memset(&info, 0, sizeof(info));

   CHECK(radv_wddm2_parse_bc250_caps_blob(blob, sizeof(blob), false, true, 1u, 46u, &dev, &mem, &info, &multi_ib));
   CHECK(multi_ib);
   CHECK(info.family == CHIP_PHOENIX);
   CHECK(info.gfx_level == GFX11);
   CHECK(info.vcn_ip_version == VCN_4_0_2);
   CHECK(info.vcn_dec_version == 9u);
   CHECK(info.vcn_enc_major_version == 1u);
   CHECK(info.vcn_enc_minor_version == 24u);
   CHECK(info.vcn_fw_revision == 34u);
   CHECK(info.ip[AMD_IP_VCN_UNIFIED].num_queues == 1u);
   CHECK(info.ip[AMD_IP_VCN_UNIFIED].num_instances == 1u);
   CHECK(info.ip[AMD_IP_VCN_UNIFIED].ver_major == 4u && info.ip[AMD_IP_VCN_UNIFIED].ver_minor == 0u &&
         info.ip[AMD_IP_VCN_UNIFIED].ver_rev == 2u);
   CHECK(info.ip[AMD_IP_VCN_DEC].num_queues == 0u);
   CHECK(info.ip[AMD_IP_VCN_JPEG].num_queues == 0u);
   CHECK(info.max_submitted_ibs[AMD_IP_VCN_UNIFIED] == 16u);

   /* Verify ac_fill_video_info(info, NULL) populated queue + decode + encode caps cleanly. */
   const struct ac_video_queue_caps *qcap = &info.video_caps.queue[AMD_IP_VCN_UNIFIED];
   CHECK(qcap->dec == 1u);
   CHECK(qcap->enc == 1u);
   CHECK(qcap->timestamp);
   CHECK(qcap->write_memory == AC_VIDEO_WRITE_MEMORY_SUPPORT_PCIE_ATOMICS);

   /* Decode codecs: H.264, HEVC, AV1, VP9 */
   CHECK(info.video_caps.dec[AC_VIDEO_CODEC_AVC].supported);
   CHECK(info.video_caps.dec[AC_VIDEO_CODEC_AVC].ip_type == AMD_IP_VCN_UNIFIED);
   CHECK(info.video_caps.dec[AC_VIDEO_CODEC_HEVC].supported);
   CHECK(info.video_caps.dec[AC_VIDEO_CODEC_HEVC].ip_type == AMD_IP_VCN_UNIFIED);
   CHECK(info.video_caps.dec[AC_VIDEO_CODEC_AV1].supported);
   CHECK(info.video_caps.dec[AC_VIDEO_CODEC_AV1].ip_type == AMD_IP_VCN_UNIFIED);
   CHECK(info.video_caps.dec[AC_VIDEO_CODEC_VP9].supported);
   CHECK(info.video_caps.dec[AC_VIDEO_CODEC_VP9].ip_type == AMD_IP_VCN_UNIFIED);
   CHECK(info.video_caps.dec[AC_VIDEO_CODEC_VP9].vp9.uncompressed_header_offset);

   /* Encode codecs: H.264, HEVC, AV1 */
   CHECK(info.video_caps.enc[AC_VIDEO_CODEC_AVC].supported);
   CHECK(info.video_caps.enc[AC_VIDEO_CODEC_AVC].ip_type == AMD_IP_VCN_UNIFIED);
   CHECK(info.video_caps.enc[AC_VIDEO_CODEC_HEVC].supported);
   CHECK(info.video_caps.enc[AC_VIDEO_CODEC_HEVC].ip_type == AMD_IP_VCN_UNIFIED);
   CHECK(info.video_caps.enc[AC_VIDEO_CODEC_AV1].supported);
   CHECK(info.video_caps.enc[AC_VIDEO_CODEC_AV1].ip_type == AMD_IP_VCN_UNIFIED);

   /* Verify RADV physical device video probe enables decode & encode on standalone device. */
   struct radv_instance inst = {0};
   struct radeon_winsys fake_ws = {0};
   struct radv_physical_device pdev = {0};
   pdev.vk.instance = &inst.vk;
   pdev.ws = &fake_ws;
   pdev.info = info;
   radv_init_physical_device_decoder(&pdev);
   radv_probe_video_decode(&pdev);
   radv_probe_video_encode(&pdev);
   CHECK(pdev.vid_decode_ip == AMD_IP_VCN_UNIFIED);
   CHECK(pdev.video_decode_enabled);
   CHECK(pdev.video_encode_enabled);

   /* Hosted / bound-queue devices must NOT enable video decode/encode or advertise video queues. */
   inst.bc250_bound_queues = true;
   fake_ws.ctx_create_bindable = dummy_ctx_create_bindable;
   CHECK(radv_bound_queues_enabled(&pdev));
   radv_probe_video_decode(&pdev);
   radv_probe_video_encode(&pdev);
   CHECK(!pdev.video_decode_enabled);
   CHECK(!pdev.video_encode_enabled);

   /* Even if video_*_enabled were forced on, queue family enumeration must still exclude VCN on bound devices. */
   pdev.video_decode_enabled = true;
   pdev.video_encode_enabled = true;
   uint32_t qf_count = 0;
   radv_GetPhysicalDeviceQueueFamilyProperties2(radv_physical_device_to_handle(&pdev), &qf_count, NULL);
   CHECK(qf_count > 0 && qf_count <= 8);
   VkQueueFamilyProperties2 qf_props[8];
   memset(qf_props, 0, sizeof(qf_props));
   for (uint32_t q = 0; q < qf_count; q++)
      qf_props[q].sType = VK_STRUCTURE_TYPE_QUEUE_FAMILY_PROPERTIES_2;
   radv_GetPhysicalDeviceQueueFamilyProperties2(radv_physical_device_to_handle(&pdev), &qf_count, qf_props);
   for (uint32_t q = 0; q < qf_count; q++) {
      CHECK((qf_props[q].queueFamilyProperties.queueFlags &
             (VK_QUEUE_VIDEO_DECODE_BIT_KHR | VK_QUEUE_VIDEO_ENCODE_BIT_KHR)) == 0u);
   }
}

static void
test_caps_negative_controls(void)
{
   uint8_t blob[1472];
   struct drm_amdgpu_info_device dev;
   struct drm_amdgpu_memory_info mem;
   struct radeon_info info;

   /* Reject inconsistent counts and limits without hiding graphics or compute. */
   const uint32_t vcn = BC250_OFF_HW_IP + AMD_IP_VCN_ENC * 40u;
   const uint32_t inst = BC250_OFF_HW_IP_INST + AMD_IP_VCN_ENC * 4u;
   const uint32_t ibs = BC250_OFF_MAX_IBS + AMD_IP_VCN_ENC * 4u;
   const uint32_t invalid[][2] = {
      {8, 1431}, {8, 1473}, {BC250_OFF_VCN_UNIFIED_QUEUES, 2}, {vcn + 24, 2}, {vcn + 24, 3},
      {vcn + 28, 0x040003}, {inst, 0}, {inst, 2}, {ibs, 0}, {ibs, 17},
   };
   for (unsigned i = 0; i < ARRAY_SIZE(invalid); ++i) {
      build_phoenix_vcn_blob(blob, BC250_UMD_PRIVATE_VERSION_VCN, 0xdu, 0x09118022u, 1u, BC250_VCN_NODE, 0x040002u);
      wr32(blob, invalid[i][0], invalid[i][1]);
      memset(&dev, 0, sizeof(dev));
      memset(&mem, 0, sizeof(mem));
      memset(&info, 0, sizeof(info));
      CHECK(radv_wddm2_parse_bc250_caps_blob(blob, sizeof(blob), false, true, 1u, 46u, &dev, &mem, &info, NULL));
      CHECK(info.ip[AMD_IP_VCN_ENC].num_queues == 0u);
      CHECK(info.max_submitted_ibs[AMD_IP_VCN_ENC] == 0u);
      CHECK(info.ip[AMD_IP_GFX].num_queues > 0u && info.ip[AMD_IP_COMPUTE].num_queues == 1u);
   }
   build_phoenix_vcn_blob(blob, BC250_UMD_PRIVATE_VERSION_VCN, 0xdu, 0x09118022u, 1u, BC250_VCN_NODE, 0x040002u);
   wr32(blob, ibs, 1u);
   wr32(blob, 8, 1432u);
   memset(&dev, 0, sizeof(dev));
   memset(&mem, 0, sizeof(mem));
   memset(&info, 0, sizeof(info));
   CHECK(radv_wddm2_parse_bc250_caps_blob(blob, sizeof(blob), false, true, 1u, 46u, &dev, &mem, &info, NULL));
   CHECK(info.max_submitted_ibs[AMD_IP_VCN_ENC] == 1u);

   /* 1. BC-250 (0x13FE) v3 blob -> 0 VCN queues even if reserved tail or VCN IP bits are non-zero. */
   build_bc250_v3_blob(blob);
   memset(&dev, 0, sizeof(dev));
   memset(&mem, 0, sizeof(mem));
   memset(&info, 0, sizeof(info));
   CHECK(radv_wddm2_parse_bc250_caps_blob(blob, sizeof(blob), false, true, 1u, 46u, &dev, &mem, &info, NULL));
   CHECK(info.family == CHIP_GFX1013);
   CHECK(info.ip[AMD_IP_VCN_UNIFIED].num_queues == 0u);
   CHECK(info.ip[AMD_IP_VCN_DEC].num_queues == 0u);
   CHECK(info.vcn_ip_version == VCN_UNKNOWN);
   CHECK(info.video_caps.queue[AMD_IP_VCN_UNIFIED].supported == 0u);

   /* 2. Phoenix v3 blob -> 0 VCN queues. */
   build_phoenix_vcn_blob(blob, 3u, 0xdu, 0x09118022u, 1u, BC250_VCN_NODE, 0x040002u);
   memset(&dev, 0, sizeof(dev));
   memset(&mem, 0, sizeof(mem));
   memset(&info, 0, sizeof(info));
   CHECK(radv_wddm2_parse_bc250_caps_blob(blob, sizeof(blob), false, true, 1u, 46u, &dev, &mem, &info, NULL));
   CHECK(info.ip[AMD_IP_VCN_UNIFIED].num_queues == 0u);
   CHECK(info.vcn_ip_version == VCN_UNKNOWN);
   CHECK(info.video_caps.queue[AMD_IP_VCN_UNIFIED].supported == 0u);

   /* 3. BC25 v4 with truncated blob size < 1432 -> 0 VCN queues. */
   build_phoenix_vcn_blob_ex(blob, BC250_UMD_PRIVATE_VERSION_VCN, 1428u, 0xdu, 0x09118022u, 1u, 1u, BC250_VCN_NODE,
                             0x040002u);
   memset(&dev, 0, sizeof(dev));
   memset(&mem, 0, sizeof(mem));
   memset(&info, 0, sizeof(info));
   CHECK(radv_wddm2_parse_bc250_caps_blob(blob, sizeof(blob), false, true, 1u, 46u, &dev, &mem, &info, NULL));
   CHECK(info.ip[AMD_IP_VCN_UNIFIED].num_queues == 0u);
   CHECK(info.vcn_ip_version == VCN_UNKNOWN);

   /* 4. BC25 v4 with vcn_fw_version == 0 -> 0 VCN queues. */
   build_phoenix_vcn_blob(blob, BC250_UMD_PRIVATE_VERSION_VCN, 0xdu, 0u, 1u, BC250_VCN_NODE, 0x040002u);
   memset(&dev, 0, sizeof(dev));
   memset(&mem, 0, sizeof(mem));
   memset(&info, 0, sizeof(info));
   CHECK(radv_wddm2_parse_bc250_caps_blob(blob, sizeof(blob), false, true, 1u, 46u, &dev, &mem, &info, NULL));
   CHECK(info.ip[AMD_IP_VCN_UNIFIED].num_queues == 0u);
   CHECK(info.vcn_ip_version == VCN_UNKNOWN);

   /* 5. BC25 v4 with vcn_unified_queues == 0 -> 0 VCN queues. */
   build_phoenix_vcn_blob(blob, BC250_UMD_PRIVATE_VERSION_VCN, 0xdu, 0x09118022u, 0u, BC250_VCN_NODE, 0x040002u);
   memset(&dev, 0, sizeof(dev));
   memset(&mem, 0, sizeof(mem));
   memset(&info, 0, sizeof(info));
   CHECK(radv_wddm2_parse_bc250_caps_blob(blob, sizeof(blob), false, true, 1u, 46u, &dev, &mem, &info, NULL));
   CHECK(info.ip[AMD_IP_VCN_UNIFIED].num_queues == 0u);

   /* 6. BC25 v4 with node_mask = 0x5 (bit 3 clear) -> 0 VCN queues. */
   build_phoenix_vcn_blob(blob, BC250_UMD_PRIVATE_VERSION_VCN, 0x5u, 0x09118022u, 1u, BC250_VCN_NODE, 0x040002u);
   memset(&dev, 0, sizeof(dev));
   memset(&mem, 0, sizeof(mem));
   memset(&info, 0, sizeof(info));
   CHECK(radv_wddm2_parse_bc250_caps_blob(blob, sizeof(blob), false, true, 1u, 46u, &dev, &mem, &info, NULL));
   CHECK(info.ip[AMD_IP_VCN_UNIFIED].num_queues == 0u);

   /* 7. BC25 v4 with wrong vcn_node_ordinal = 2 -> 0 VCN queues. */
   build_phoenix_vcn_blob(blob, BC250_UMD_PRIVATE_VERSION_VCN, 0xdu, 0x09118022u, 1u, 2u, 0x040002u);
   memset(&dev, 0, sizeof(dev));
   memset(&mem, 0, sizeof(mem));
   memset(&info, 0, sizeof(info));
   CHECK(radv_wddm2_parse_bc250_caps_blob(blob, sizeof(blob), false, true, 1u, 46u, &dev, &mem, &info, NULL));
   CHECK(info.ip[AMD_IP_VCN_UNIFIED].num_queues == 0u);

   /* 8. BC25 v4 with pre-VCN4 IP version (VCN 3.0.0) -> fails closed cleanly. */
   build_phoenix_vcn_blob(blob, BC250_UMD_PRIVATE_VERSION_VCN, 0xdu, 0x09118022u, 1u, BC250_VCN_NODE, 0x030000u);
   memset(&dev, 0, sizeof(dev));
   memset(&mem, 0, sizeof(mem));
   memset(&info, 0, sizeof(info));
   CHECK(radv_wddm2_parse_bc250_caps_blob(blob, sizeof(blob), false, true, 1u, 46u, &dev, &mem, &info, NULL));
   CHECK(info.vcn_ip_version == VCN_UNKNOWN);
   CHECK(info.ip[AMD_IP_VCN_UNIFIED].num_queues == 0u);
   CHECK(info.ip[AMD_IP_VCN_UNIFIED].num_instances == 0u);
   CHECK(info.max_submitted_ibs[AMD_IP_VCN_UNIFIED] == 0u);
   CHECK(info.vcn_dec_version == 0u);
   CHECK(info.vcn_enc_minor_version == 0u);
   CHECK(info.video_caps.queue[AMD_IP_VCN_UNIFIED].supported == 0u);

   /* 9. BC25 v4 with unrecognized VCN IP discovery version -> fails closed without crashing ac_fill_video_info. */
   build_phoenix_vcn_blob(blob, BC250_UMD_PRIVATE_VERSION_VCN, 0xdu, 0x09118022u, 1u, BC250_VCN_NODE, 0x090909u);
   memset(&dev, 0, sizeof(dev));
   memset(&mem, 0, sizeof(mem));
   memset(&info, 0, sizeof(info));
   CHECK(radv_wddm2_parse_bc250_caps_blob(blob, sizeof(blob), false, true, 1u, 46u, &dev, &mem, &info, NULL));
   CHECK(info.vcn_ip_version == VCN_UNKNOWN);
   CHECK(info.ip[AMD_IP_VCN_UNIFIED].num_queues == 0u);
   CHECK(info.ip[AMD_IP_VCN_UNIFIED].num_instances == 0u);
   CHECK(info.max_submitted_ibs[AMD_IP_VCN_UNIFIED] == 0u);
   CHECK(info.vcn_dec_version == 0u);
   CHECK(info.video_caps.queue[AMD_IP_VCN_UNIFIED].supported == 0u);
}

/* Mock WDDM2 host harness for testing radv_wddm2_ctx_create / cs_create / cs_submit on VCN. */
struct mock_alloc {
   uint32_t handle;
   uint64_t va;
   uint64_t size;
   void *cpu_mem;
};

struct mock_ctx_record {
   uint32_t handle;
   uint32_t node_ordinal;
   struct bc250_context_blob blob;
   bool has_blob;
};

struct mock_submit_record {
   uint32_t context_h;
   uint64_t commands;
   uint32_t command_length;
   struct bc250_submit_blob blob;
   bool has_blob;
};

struct mock_wait_record {
   uint32_t context_h;
   uint32_t object_count;
   uint32_t handles[8];
   uint64_t values[8];
};

struct mock_signal_record {
   uint32_t context_h;
   uint32_t object_count;
   uint32_t handles[8];
   uint64_t values[8];
};

struct mock_host {
   uint32_t next_handle;
   uint64_t next_va;
   struct mock_alloc allocs[64];
   unsigned alloc_count;
   uint64_t fence_values[32];
   uint64_t fence_gpu_vas[32];
   uint32_t fence_handles[32];
   unsigned fence_count;
   unsigned null_fence_number;
   unsigned fail_fence_number;
   unsigned destroyed_contexts;
   unsigned destroyed_fences;

   struct mock_ctx_record ctxs[16];
   unsigned ctx_count;
   bool fail_vcn_ctx_create;

   struct mock_submit_record submits[32];
   unsigned submit_count;

   struct mock_wait_record waits[16];
   unsigned wait_count;

   struct mock_signal_record signals[16];
   unsigned signal_count;
};

static struct mock_alloc *
mock_find_alloc(struct mock_host *m, uint32_t handle)
{
   for (unsigned i = 0; i < m->alloc_count; i++) {
      if (m->allocs[i].handle == handle)
         return &m->allocs[i];
   }
   return NULL;
}

static int32_t
mock_dispatch(void *userdata, uint32_t op, void *arg)
{
   struct mock_host *m = (struct mock_host *)userdata;

   switch (op) {
   case BC250_HOST_CHECK_STATUS:
   case BC250_HOST_PUBLISH_PROGRESS:
   case BC250_HOST_REPORT_LOST:
      return STATUS_SUCCESS;

   case BC250_HOST_CreateAllocation2: {
      D3DKMT_CREATEALLOCATION *ca = (D3DKMT_CREATEALLOCATION *)arg;
      if (m->alloc_count >= ARRAY_SIZE(m->allocs))
         return STATUS_NO_MEMORY;
      struct mock_alloc *a = &m->allocs[m->alloc_count++];
      memset(a, 0, sizeof(*a));
      a->handle = ++m->next_handle;
      if (ca->pAllocationInfo2 && ca->pAllocationInfo2[0].PrivateDriverDataSize == sizeof(struct bc250_alloc_blob)) {
         struct bc250_alloc_blob ab;
         memcpy(&ab, ca->pAllocationInfo2[0].pPrivateDriverData, sizeof(ab));
         a->size = ab.alloc_size;
      } else {
         a->size = 65536;
      }
      a->cpu_mem = calloc(1, (size_t)MAX2(a->size, 4096ull));
      if (!a->cpu_mem)
         return STATUS_NO_MEMORY;
      ca->pAllocationInfo2[0].hAllocation = a->handle;
      return STATUS_SUCCESS;
   }

   case BC250_HOST_DestroyAllocation2:
   case BC250_HOST_FreeGpuVirtualAddress:
   case BC250_HOST_MakeResident:
   case BC250_HOST_Evict:
   case BC250_HOST_Unlock2:
   case BC250_HOST_WaitForSynchronizationObjectFromCpu:
   case BC250_HOST_SignalSynchronizationObjectFromCpu:
      return STATUS_SUCCESS;

   case BC250_HOST_MapGpuVirtualAddress: {
      D3DDDI_MAPGPUVIRTUALADDRESS *mv = (D3DDDI_MAPGPUVIRTUALADDRESS *)arg;
      struct mock_alloc *a = mock_find_alloc(m, mv->hAllocation);
      uint64_t bytes = mv->SizeInPages * 4096ull;
      uint64_t va = mv->BaseAddress ? mv->BaseAddress : m->next_va;
      if (!mv->BaseAddress)
         m->next_va += (bytes + 0xffffull) & ~0xffffull;
      if (a)
         a->va = va;
      mv->VirtualAddress = va;
      mv->PagingFenceValue = 1;
      return STATUS_SUCCESS;
   }

   case BC250_HOST_Lock2: {
      D3DKMT_LOCK2 *lk = (D3DKMT_LOCK2 *)arg;
      struct mock_alloc *a = mock_find_alloc(m, lk->hAllocation);
      if (!a || !a->cpu_mem)
         return STATUS_INVALID_PARAMETER;
      lk->pData = a->cpu_mem;
      return STATUS_SUCCESS;
   }

   case BC250_HOST_CreateContextVirtual: {
      D3DKMT_CREATECONTEXTVIRTUAL *cc = (D3DKMT_CREATECONTEXTVIRTUAL *)arg;
      if (m->fail_vcn_ctx_create && cc->NodeOrdinal == BC250_VCN_NODE)
         return STATUS_UNSUCCESSFUL;
      cc->hContext = ++m->next_handle;
      if (m->ctx_count < ARRAY_SIZE(m->ctxs)) {
         struct mock_ctx_record *rec = &m->ctxs[m->ctx_count++];
         memset(rec, 0, sizeof(*rec));
         rec->handle = cc->hContext;
         rec->node_ordinal = cc->NodeOrdinal;
         if (cc->pPrivateDriverData && cc->PrivateDriverDataSize == sizeof(rec->blob)) {
            memcpy(&rec->blob, cc->pPrivateDriverData, sizeof(rec->blob));
            rec->has_blob = (rec->blob.magic == BC250_CONTEXT_MAGIC);
         }
      }
      return STATUS_SUCCESS;
   }

   case BC250_HOST_DestroyContext:
      m->destroyed_contexts++;
      return STATUS_SUCCESS;
   case BC250_HOST_DestroySynchronizationObject:
      m->destroyed_fences++;
      return STATUS_SUCCESS;

   case BC250_HOST_CreateSynchronizationObject2: {
      if (m->fence_count + 1 == m->fail_fence_number)
         return STATUS_NO_MEMORY;
      D3DKMT_CREATESYNCHRONIZATIONOBJECT2 *cs = (D3DKMT_CREATESYNCHRONIZATIONOBJECT2 *)arg;
      if (m->fence_count >= ARRAY_SIZE(m->fence_values))
         return STATUS_NO_MEMORY;
      unsigned idx = m->fence_count++;
      m->fence_values[idx] = cs->Info.MonitoredFence.InitialFenceValue;
      m->fence_handles[idx] = ++m->next_handle;
      m->fence_gpu_vas[idx] = 0x300000000ull + (uint64_t)idx * 4096ull;
      cs->hSyncObject = m->fence_handles[idx];
      cs->Info.MonitoredFence.FenceValueCPUVirtualAddress =
         m->null_fence_number == idx + 1 ? NULL : &m->fence_values[idx];
      cs->Info.MonitoredFence.FenceValueGPUVirtualAddress = m->fence_gpu_vas[idx];
      return STATUS_SUCCESS;
   }

   case BC250_HOST_WaitForSynchronizationObjectFromGpu: {
      const D3DKMT_WAITFORSYNCHRONIZATIONOBJECTFROMGPU *w =
         (const D3DKMT_WAITFORSYNCHRONIZATIONOBJECTFROMGPU *)arg;
      if (w && m->wait_count < ARRAY_SIZE(m->waits)) {
         struct mock_wait_record *rec = &m->waits[m->wait_count++];
         memset(rec, 0, sizeof(*rec));
         rec->context_h = w->hContext;
         rec->object_count = w->ObjectCount;
         for (unsigned i = 0; i < MIN2(w->ObjectCount, (uint32_t)ARRAY_SIZE(rec->handles)); i++) {
            rec->handles[i] = w->ObjectHandleArray[i];
            rec->values[i] = w->MonitoredFenceValueArray[i];
         }
      }
      return STATUS_SUCCESS;
   }

   case BC250_HOST_SignalSynchronizationObjectFromGpu2: {
      const D3DKMT_SIGNALSYNCHRONIZATIONOBJECTFROMGPU2 *sig =
         (const D3DKMT_SIGNALSYNCHRONIZATIONOBJECTFROMGPU2 *)arg;
      if (sig && m->signal_count < ARRAY_SIZE(m->signals)) {
         struct mock_signal_record *rec = &m->signals[m->signal_count++];
         memset(rec, 0, sizeof(*rec));
         rec->context_h =
            (sig->BroadcastContextCount > 0 && sig->BroadcastContextArray) ? sig->BroadcastContextArray[0] : 0u;
         rec->object_count = sig->ObjectCount;
         for (unsigned i = 0; i < MIN2(sig->ObjectCount, (uint32_t)ARRAY_SIZE(rec->handles)); i++) {
            rec->handles[i] = sig->ObjectHandleArray[i];
            rec->values[i] = sig->MonitoredFenceValueArray[i];
         }
      }
      return STATUS_SUCCESS;
   }

   case BC250_HOST_SubmitCommand: {
      const D3DKMT_SUBMITCOMMAND *cmd = (const D3DKMT_SUBMITCOMMAND *)arg;
      if (cmd && m->submit_count < ARRAY_SIZE(m->submits)) {
         struct mock_submit_record *rec = &m->submits[m->submit_count++];
         memset(rec, 0, sizeof(*rec));
         rec->context_h = cmd->BroadcastContext[0];
         rec->commands = cmd->Commands;
         rec->command_length = cmd->CommandLength;
         if (cmd->pPrivateDriverData && cmd->PrivateDriverDataSize >= 40u &&
             cmd->PrivateDriverDataSize <= sizeof(rec->blob)) {
            memcpy(&rec->blob, cmd->pPrivateDriverData, cmd->PrivateDriverDataSize);
            rec->has_blob = (rec->blob.magic == BC250_SUBMIT_MAGIC);
         }
      }
      return STATUS_SUCCESS;
   }

   default:
      return STATUS_NOT_IMPLEMENTED;
   }
}

static struct radeon_info *
mock_query_info(struct radeon_winsys *_ws)
{
   return &radv_wddm2_winsys(_ws)->gpu_info;
}

static struct radv_wddm2_winsys *
create_mock_vcn_winsys(struct mock_host *m)
{
   memset(m, 0, sizeof(*m));
   m->next_handle = 0x100u;
   m->next_va = RADV_WDDM2_HEAP_START;

   struct radv_wddm2_winsys *ws = calloc(1, sizeof(*ws));
   if (!ws)
      return NULL;

   uint8_t blob[1472];
   struct drm_amdgpu_info_device dev = {0};
   struct drm_amdgpu_memory_info mem = {0};
   build_phoenix_vcn_blob(blob, BC250_UMD_PRIVATE_VERSION_VCN, 0xdu, 0x09118022u, 1u, BC250_VCN_NODE, 0x040002u);
   CHECK(radv_wddm2_parse_bc250_caps_blob(blob, sizeof(blob), false, true, 1u, 46u, &dev, &mem, &ws->gpu_info,
                                          &ws->bc250_multi_ib_submit));

   ws->refcount = 1;
   ws->bc250 = true;
   ws->chain_ib = true;
   ws->adapter_h = 0x10u;
   ws->device_h = 0x20u;
   ws->paging_queue_h = 0x30u;
   ws->paging_fence_h = 0x34u;
   ws->host.sType = BC250_HOST_STYPE;
   ws->host.version = BC250_HOST_VERSION;
   ws->host.size = sizeof(ws->host);
   ws->host.identity = (void *)0xdeadbeef;
   ws->host.userdata = m;
   ws->host.dispatch = mock_dispatch;
   ws->base.query_info = mock_query_info;

   radv_winsys_bo_list_init(&ws->global_bo_list);
   radv_wddm2_bo_init_functions(ws);
   radv_wddm2_cs_init_functions(ws);

   ws->bc250_gather_slots = 16;
   ws->bc250_progress_gpu = true;
   ws->bc250_no_mem_sync = true;
   ws->bc250_merge_signals = true;
   ws->bc250_ib_dwords_cap = 0;
   ws->bc250_gather_copy = false;
   ws->bc250_drop_waits = true;
   ws->deferred.enabled = false;
   ws->deferred.witness = false;
   return ws;
}

static void
destroy_mock_vcn_winsys(struct mock_host *m, struct radv_wddm2_winsys *ws)
{
   radv_winsys_bo_list_destroy(&ws->global_bo_list);
   simple_mtx_destroy(&ws->deferred.lock);
   simple_mtx_destroy(&ws->deferred.pool_lock);
   simple_mtx_destroy(&ws->active_primaries.lock);
   simple_mtx_destroy(&ws->bo_cache.lock);
   simple_mtx_destroy(&ws->summary.lock);
#ifdef AMDGPU_WDDM_LAB_FLAVOUR
   simple_mtx_destroy(&ws->omitted_primaries.lock);
#endif
   for (unsigned i = 0; i < m->alloc_count; i++)
      free(m->allocs[i].cpu_mem);
   free(ws);
}

static void
retire_ctx_fences(struct radv_wddm2_ctx *ctx)
{
   for (unsigned ip = 0; ip < AMD_NUM_IP_TYPES; ip++) {
      struct radv_wddm2_queue *q = &ctx->per_ip[ip].queue;
      if (q->bc250_progress.value_map)
         *q->bc250_progress.value_map = q->bc250_progress.wait_value;
   }
}

static struct ac_cmdbuf *
make_vcn_cs(struct radv_wddm2_winsys *ws, const uint32_t *payload, unsigned count)
{
   struct ac_cmdbuf *cs = ws->base.cs_create(&ws->base, AMD_IP_VCN_ENC, false);
   CHECK(cs != NULL);
   if (!cs)
      return NULL;
   struct radv_winsys_cs *wcs = radv_winsys_cs(cs);
   CHECK(!wcs->chain_ib);
   cs->reserved_dw = count;
   memcpy(cs->buf, payload, (size_t)count * sizeof(uint32_t));
   cs->cdw = count;
   CHECK(ws->base.cs_finalize(cs) == VK_SUCCESS);
   CHECK(wcs->num_ib_buffers == 1u);
   CHECK(wcs->ib_buffers[0].cdw == count);
   CHECK(!wcs->ib_buffers[0].chains_out);
   return cs;
}

static void
test_vcn_lazy_ctx_and_submit(void)
{
   struct mock_host m;
   struct radv_wddm2_winsys *ws = create_mock_vcn_winsys(&m);
   CHECK(ws != NULL);

   struct radeon_winsys_ctx *rctx = NULL;
   CHECK(ws->base.ctx_create(&ws->base, RADEON_CTX_PRIORITY_MEDIUM, &rctx) == VK_SUCCESS);
   CHECK(rctx != NULL);

   /* 1. Lazy deferral: ctx_create MUST create only Node 0 (GFX), never Node 2 or Node 3 (VCN). */
   CHECK(m.ctx_count == 1u);
   CHECK(m.ctxs[0].node_ordinal == 0u);
   struct radv_wddm2_ctx *ctx = radv_wddm2_ctx(rctx);
   CHECK(ctx->per_ip[AMD_IP_VCN_ENC].queue.context_h == 0u);

   /* 2. VCN CS creation/finalize: no IB chaining, zero PM4 NOP padding. */
   const uint32_t vcn_payload0[5] = {0x00000010u, 0x00000001u, 0x00000003u, 0x00000014u, 0xCAFEBABEu};
   const uint32_t vcn_payload1[3] = {0x0000000cu, 0x00000002u, 0xDEADBEEFu};
   struct ac_cmdbuf *cs0 = make_vcn_cs(ws, vcn_payload0, ARRAY_SIZE(vcn_payload0));
   struct ac_cmdbuf *cs1 = make_vcn_cs(ws, vcn_payload1, ARRAY_SIZE(vcn_payload1));
   struct radv_winsys_cs *wcs0 = radv_winsys_cs(cs0);
   struct radv_winsys_cs *wcs1 = radv_winsys_cs(cs1);

   /* 3a. Multi-IB mode (bc250_multi_ib_submit=true) with adversarial flags (no_mem_sync/gather_copy/cap):
    *     VCN MUST still submit natively with num_ibs=2, ip_type=7, flags=0, zero gather BOs. */
   ws->bc250_no_mem_sync = true;
   ws->bc250_gather_copy = true;
   ws->bc250_multi_ib_submit = true;
   ws->bc250_ib_dwords_cap = 4;

   const unsigned allocs_before_submit = m.alloc_count;
   struct ac_cmdbuf *cs_arr[2] = {cs0, cs1};
   struct radv_winsys_submit_info submit = {
      .ip_type = AMD_IP_VCN_ENC,
      .cs_array = cs_arr,
      .cs_count = 2,
   };
   CHECK(ws->base.cs_submit(rctx, &submit, 0, NULL, 0, NULL) == VK_SUCCESS);

   /* Verify lazy Node 3 context creation with BC2C ip_type=7, node_ordinal=3, progress_va=0. */
   CHECK(m.ctx_count == 2u);
   CHECK(m.ctxs[1].node_ordinal == BC250_VCN_NODE);
   CHECK(m.ctxs[1].has_blob);
   CHECK(m.ctxs[1].blob.ip_type == BC250_IP_VCN_UNIFIED);
   CHECK(m.ctxs[1].blob.node_ordinal == BC250_VCN_NODE);
   CHECK(ctx->per_ip[AMD_IP_VCN_ENC].queue.context_h == m.ctxs[1].handle);
   CHECK(ctx->per_ip[AMD_IP_VCN_ENC].queue.bc250_progress_va == 0ull);
   CHECK(ctx->per_ip[AMD_IP_VCN_ENC].queue.bc250_progress.wait_value == 1ull);

   /* Verify zero gather BOs allocated during VCN submit. */
   CHECK(m.alloc_count == allocs_before_submit);
   CHECK(ctx->per_ip[AMD_IP_VCN_ENC].queue.bc250_gather[0].bo == NULL);

   /* Verify native multi-IB BC2S blob with ip_type=7, num_ibs=2, flags=0 (no BC250_S_NO_MEM_SYNC). */
   CHECK(m.submit_count == 1u);
   CHECK(m.submits[0].context_h == m.ctxs[1].handle);
   CHECK(m.submits[0].has_blob);
   CHECK(m.submits[0].blob.ip_type == BC250_IP_VCN_UNIFIED);
   CHECK(m.submits[0].blob.flags == 0u);
   CHECK(m.submits[0].blob.num_ibs == 2u);
   CHECK(m.submits[0].blob.ib[0].ip_type == BC250_IP_VCN_UNIFIED);
   CHECK(m.submits[0].blob.ib[0].va_start == wcs0->ib_buffers[0].va);
   CHECK(m.submits[0].blob.ib[0].ib_bytes == 5u * 4u);
   CHECK(m.submits[0].blob.ib[1].ip_type == BC250_IP_VCN_UNIFIED);
   CHECK(m.submits[0].blob.ib[1].va_start == wcs1->ib_buffers[0].va);
   CHECK(m.submits[0].blob.ib[1].ib_bytes == 3u * 4u);

   /* Verify kernel monitored fence signal was issued on Node 3 context (no PM4 RELEASE_MEM). */
   CHECK(m.signal_count == 1u);
   CHECK(m.signals[0].context_h == m.ctxs[1].handle);
   CHECK(m.signals[0].object_count == 1u);
   CHECK(m.signals[0].handles[0] == ctx->per_ip[AMD_IP_VCN_ENC].queue.bc250_progress.handle);
   CHECK(m.signals[0].values[0] == 1ull);

   /* 3b. >16-IB multi-batch VCN submit (18 IBs) with bc250_multi_ib_submit=true -> 16 + 2 batches. */
   struct ac_cmdbuf *cs18[18];
   for (unsigned i = 0; i < 18; i++)
      cs18[i] = (i & 1u) ? cs1 : cs0;
   struct radv_winsys_submit_info submit18 = {
      .ip_type = AMD_IP_VCN_ENC,
      .cs_array = cs18,
      .cs_count = 18,
   };
   const unsigned submits_before_18 = m.submit_count;
   CHECK(ws->base.cs_submit(rctx, &submit18, 0, NULL, 0, NULL) == VK_SUCCESS);
   CHECK(m.submit_count == submits_before_18 + 2u);
   CHECK(m.submits[submits_before_18 + 0].blob.num_ibs == 16u);
   CHECK(m.submits[submits_before_18 + 0].blob.ip_type == BC250_IP_VCN_UNIFIED);
   CHECK(m.submits[submits_before_18 + 0].blob.flags == 0u);
   CHECK(m.submits[submits_before_18 + 1].blob.num_ibs == 2u);
   CHECK(m.submits[submits_before_18 + 1].blob.ip_type == BC250_IP_VCN_UNIFIED);
   CHECK(m.submits[submits_before_18 + 1].blob.flags == 0u);
   CHECK(m.alloc_count == allocs_before_submit);

   /* A video limit of one also applies when the general multi-IB flag is set. */
   ws->gpu_info.max_submitted_ibs[AMD_IP_VCN_ENC] = 1u;
   const unsigned before_limit = m.submit_count;
   CHECK(ws->base.cs_submit(rctx, &submit, 0, NULL, 0, NULL) == VK_SUCCESS);
   CHECK(m.submit_count == before_limit + 2u);
   CHECK(m.submits[before_limit].blob.num_ibs == 1u);
   CHECK(m.submits[before_limit + 1].blob.num_ibs == 1u);
   ws->gpu_info.max_submitted_ibs[AMD_IP_VCN_ENC] = 16u;

   /* 3c. Single-IB KMD mode (bc250_multi_ib_submit=false): 2-IB VCN submit uses PM4-free native path
    *     capped at num_ibs == 1 per BC2S submission (2 SubmitCommand calls, zero gather BOs). */
   ws->bc250_multi_ib_submit = false;
   const unsigned submits_before_single = m.submit_count;
   CHECK(ws->base.cs_submit(rctx, &submit, 0, NULL, 0, NULL) == VK_SUCCESS);
   CHECK(m.submit_count == submits_before_single + 2u);
   CHECK(m.submits[submits_before_single + 0].blob.num_ibs == 1u);
   CHECK(m.submits[submits_before_single + 0].blob.ip_type == BC250_IP_VCN_UNIFIED);
   CHECK(m.submits[submits_before_single + 0].blob.flags == 0u);
   CHECK(m.submits[submits_before_single + 0].blob.ib[0].va_start == wcs0->ib_buffers[0].va);
   CHECK(m.submits[submits_before_single + 1].blob.num_ibs == 1u);
   CHECK(m.submits[submits_before_single + 1].blob.ip_type == BC250_IP_VCN_UNIFIED);
   CHECK(m.submits[submits_before_single + 1].blob.flags == 0u);
   CHECK(m.submits[submits_before_single + 1].blob.ib[0].va_start == wcs1->ib_buffers[0].va);
   CHECK(m.alloc_count == allocs_before_submit);
   ws->bc250_multi_ib_submit = true;

   /* 4. VCN wait + signal semaphores: WaitForSynchronizationObjectFromGpu on Node 3 and
    *    merge_progress coalescing queue progress fence into the app signal call. */
   uint64_t wait_val = 2ull;
   uint64_t sig_val = 0ull;
   struct vk_wddm2_monitored_fence app_wait_fence = {
      .base = { .type = &vk_wddm2_monitored_fence_hosted_type },
      .handle = 0x7777u,
      .value_map = &wait_val,
   };
   struct vk_wddm2_monitored_fence app_sig_fence = {
      .base = { .type = &vk_wddm2_monitored_fence_hosted_type },
      .handle = 0x8888u,
      .value_map = &sig_val,
   };
   const struct vk_sync_wait vcn_wait = {
      .sync = &app_wait_fence.base,
      .wait_value = 5ull,
   };
   const struct vk_sync_signal vcn_sig = {
      .sync = &app_sig_fence.base,
      .signal_value = 9ull,
   };
   const unsigned waits_before = m.wait_count;
   const unsigned sigs_before = m.signal_count;
   const uint64_t expected_prog = ctx->per_ip[AMD_IP_VCN_ENC].queue.bc250_progress.wait_value + 1ull;
   struct radv_winsys_submit_info sync_submit = {
      .ip_type = AMD_IP_VCN_ENC,
      .cs_array = &cs0,
      .cs_count = 1,
   };
   CHECK(ws->base.cs_submit(rctx, &sync_submit, 1, &vcn_wait, 1, &vcn_sig) == VK_SUCCESS);
   CHECK(m.wait_count == waits_before + 1u);
   CHECK(m.waits[waits_before].context_h == m.ctxs[1].handle);
   CHECK(m.waits[waits_before].object_count == 1u);
   CHECK(m.waits[waits_before].handles[0] == 0x7777u);
   CHECK(m.waits[waits_before].values[0] == 5ull);
   /* Single merged SignalSynchronizationObjectFromGpu2 call with app fence + progress fence. */
   CHECK(m.signal_count == sigs_before + 1u);
   CHECK(m.signals[sigs_before].context_h == m.ctxs[1].handle);
   CHECK(m.signals[sigs_before].object_count == 2u);
   CHECK(m.signals[sigs_before].handles[0] == 0x8888u);
   CHECK(m.signals[sigs_before].values[0] == 9ull);
   CHECK(m.signals[sigs_before].handles[1] == ctx->per_ip[AMD_IP_VCN_ENC].queue.bc250_progress.handle);
   CHECK(m.signals[sigs_before].values[1] == expected_prog);

   /* 5. Concurrent decode + encode contexts: second ctx gets its own independent Node 3 context. */
   struct radeon_winsys_ctx *rctx_enc = NULL;
   CHECK(ws->base.ctx_create(&ws->base, RADEON_CTX_PRIORITY_MEDIUM, &rctx_enc) == VK_SUCCESS);
   CHECK(rctx_enc != NULL);
   struct radv_wddm2_ctx *ctx_enc = radv_wddm2_ctx(rctx_enc);
   CHECK(ctx_enc->per_ip[AMD_IP_VCN_ENC].queue.context_h == 0u);

   const unsigned submits_before_enc = m.submit_count;
   CHECK(ws->base.cs_submit(rctx_enc, &sync_submit, 0, NULL, 0, NULL) == VK_SUCCESS);
   CHECK(ctx_enc->per_ip[AMD_IP_VCN_ENC].queue.context_h != 0u);
   CHECK(ctx_enc->per_ip[AMD_IP_VCN_ENC].queue.context_h != ctx->per_ip[AMD_IP_VCN_ENC].queue.context_h);
   CHECK(m.submit_count == submits_before_enc + 1u);
   CHECK(m.submits[submits_before_enc].context_h == ctx_enc->per_ip[AMD_IP_VCN_ENC].queue.context_h);
   CHECK(m.submits[submits_before_enc].blob.ip_type == BC250_IP_VCN_UNIFIED);
   CHECK(m.submits[submits_before_enc].blob.flags == 0u);

   /* 6. Failed lazy Node 3 context creation returns VK_ERROR_DEVICE_LOST cleanly. */
   struct radeon_winsys_ctx *rctx_fail = NULL;
   CHECK(ws->base.ctx_create(&ws->base, RADEON_CTX_PRIORITY_MEDIUM, &rctx_fail) == VK_SUCCESS);
   m.fail_vcn_ctx_create = true;
   CHECK(ws->base.cs_submit(rctx_fail, &sync_submit, 0, NULL, 0, NULL) == VK_ERROR_DEVICE_LOST);
   CHECK(radv_wddm2_ctx(rctx_fail)->per_ip[AMD_IP_VCN_ENC].queue.context_h == 0u);
   m.fail_vcn_ctx_create = false;

   const unsigned before_retry = m.ctx_count;
   CHECK(ws->base.cs_submit(rctx_fail, &sync_submit, 0, NULL, 0, NULL) == VK_ERROR_DEVICE_LOST);
   CHECK(m.ctx_count == before_retry);

   /* 7. Fail either fence creation or mapping, before any work. */
   for (unsigned step = 1; step <= 2; ++step) {
      for (unsigned missing_map = 0; missing_map <= 1; ++missing_map) {
         struct radeon_winsys_ctx *bad = NULL;
         CHECK(ws->base.ctx_create(&ws->base, RADEON_CTX_PRIORITY_MEDIUM, &bad) == VK_SUCCESS);
         const unsigned count = m.ctx_count, sent = m.submit_count;
         const unsigned released = m.destroyed_contexts, fences = m.destroyed_fences;
         if (missing_map)
            m.null_fence_number = m.fence_count + step;
         else
            m.fail_fence_number = m.fence_count + step;
         CHECK(ws->base.cs_submit(bad, &sync_submit, 0, NULL, 0, NULL) == VK_ERROR_DEVICE_LOST);
         CHECK(m.destroyed_contexts == released + 1);
         CHECK(m.destroyed_fences == fences + step - 1 + missing_map);
         m.null_fence_number = m.fail_fence_number = 0;
         CHECK(ws->base.cs_submit(bad, &sync_submit, 0, NULL, 0, NULL) == VK_ERROR_DEVICE_LOST);
         CHECK(m.ctx_count == count + 1 && m.submit_count == sent);
         ws->base.ctx_destroy(bad);
      }
   }

   ws->base.cs_destroy(cs0);
   ws->base.cs_destroy(cs1);
   retire_ctx_fences(ctx);
   retire_ctx_fences(ctx_enc);
   retire_ctx_fences(radv_wddm2_ctx(rctx_fail));
   ws->base.ctx_destroy(rctx);
   ws->base.ctx_destroy(rctx_enc);
   ws->base.ctx_destroy(rctx_fail);
   CHECK(m.ctx_count == m.destroyed_contexts);
   CHECK(m.fence_count == m.destroyed_fences);
   destroy_mock_vcn_winsys(&m, ws);
}

int
main(void)
{
   test_caps_v4_phoenix_vcn402();
   test_caps_negative_controls();
   test_vcn_lazy_ctx_and_submit();
   printf("radv_wddm2_vcn_test: checks=%u failures=%u\n", g_checks, g_failures);
   return g_failures ? 1 : 0;
}
