/* Copyright (c) 2026 D-Ogi */
/* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 */
/*
 * Pure parser for the 1472-byte version-3 KMD caps blob (BC25) and marketing
 * name selector shared by radv_wddm2_winsys.c and host unit tests.
 */
#ifndef RADV_WDDM2_BC250_CAPS_H
#define RADV_WDDM2_BC250_CAPS_H

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "ac_gpu_info.h"
#include "ac_linux_drm.h"
#include "ac_video.h"
#include "addrlib/src/amdgpu_asic_addr.h"
#include "amd_family.h"
#include "radv_wddm2_bc250.h"
#include "util/macros.h"

/* Byte offsets within the 1472-byte version-3 BC25 KMD caps blob. */
#define BC250_OFF_DEVICE 16u
#define BC250_OFF_MEMORY 464u
#define BC250_OFF_HW_IP 560u
#define BC250_OFF_HW_IP_MASK 960u
#define BC250_OFF_HW_IP_INST 964u
#define BC250_OFF_GB_ADDR 1008u
#define BC250_OFF_MC_ARB 1012u
#define BC250_OFF_FW_ME 1208u
#define BC250_OFF_FW_PFP 1216u
#define BC250_OFF_FW_MEC 1232u
#define BC250_OFF_DRM_MAJOR 1272u
#define BC250_OFF_ADDR32 1284u
#define BC250_OFF_MAX_IBS 1344u
#define BC250_OFF_NODE_MASK 1408u /* submittable_node_mask, version 3 */

static inline uint32_t
bc250_rd32(const uint8_t *p, uint32_t off)
{
   uint32_t v;
   memcpy(&v, p + off, sizeof(v));
   return v;
}

static inline uint64_t
bc250_rd64(const uint8_t *p, uint32_t off)
{
   uint64_t v;
   memcpy(&v, p + off, sizeof(v));
   return v;
}

/* Parse a 1472-byte KMD v3 or v4 caps blob into Mesa's radeon_info for the AMD families
 * served by the BC25 WDDM2 KMD contract (GFX10 and GFX11: Cyan Skillfish and Phoenix).
 * When has_os_gtt is true, mem->gtt.total_heap_size already holds the OS query
 * result and is preserved (including zero).
 */
static inline bool
radv_wddm2_parse_bc250_caps_blob(const uint8_t *blob, size_t capacity, bool has_os_gtt,
                                 bool compiler_compat_mode, uint32_t address32_hi,
                                 uint32_t prt_wa_control_bit,
                                 struct drm_amdgpu_info_device *dev,
                                 struct drm_amdgpu_memory_info *mem,
                                 struct radeon_info *info,
                                 bool *out_multi_ib_submit)
{
   struct amdgpu_gpu_info amdinfo = {0};
   uint32_t mask, i;

   _Static_assert(sizeof(*dev) == 448, "BC-250 device blob is the kernel's 448-byte structure");

   if (!blob || capacity < 1472u || !dev || !mem || !info)
      return false;

   const uint32_t version = bc250_rd32(blob, 4);
   if (bc250_rd32(blob, 0) != BC250_CAPS_MAGIC || !bc250_umd_private_version_supported(version))
      return false;

   memcpy(dev, blob + BC250_OFF_DEVICE, sizeof(*dev));
   mem->vram.total_heap_size = bc250_rd64(blob, BC250_OFF_MEMORY + 0 * 32);
   mem->cpu_accessible_vram.total_heap_size = bc250_rd64(blob, BC250_OFF_MEMORY + 1 * 32);
   if (!has_os_gtt)
      mem->gtt.total_heap_size = bc250_rd64(blob, BC250_OFF_MEMORY + 2 * 32);

   info->drm_major = bc250_rd32(blob, BC250_OFF_DRM_MAJOR);
   info->drm_minor = bc250_rd32(blob, BC250_OFF_DRM_MAJOR + 4);
   info->drm_patchlevel = bc250_rd32(blob, BC250_OFF_DRM_MAJOR + 8);
   info->is_amdgpu = true;
   /* WDDM allocates 32-bit BOs in RADV_WDDM2_32BIT_HEAP_START. */
   info->address32_hi = address32_hi;
   info->userq_ip_mask = 0;
   /* Bit 2 of submittable_node_mask: node 2 (compute) is open. Apply this gate
    * across every family on this KMD contract so compute queues are never exposed
    * before node 2 is submittable. */
   const uint32_t node_mask = bc250_rd32(blob, BC250_OFF_NODE_MASK);
   info->has_bc250_compute_node = (node_mask & (1u << BC250_COMPUTE_NODE)) != 0;
   /* The video extension is optional. Reject inconsistent fields before
    * deriving IP state. Graphics and compute use the existing v3 fields. */
   const uint32_t blob_size = bc250_rd32(blob, 8);
   const uint32_t vcn_ibs = bc250_rd32(blob, BC250_OFF_MAX_IBS + AMD_IP_VCN_ENC * 4u);
   const uint32_t vcn_fw_version = bc250_rd32(blob, BC250_OFF_VCN_FW_VERSION);
   const bool has_bc250_vcn_node =
      version == BC250_UMD_PRIVATE_VERSION_VCN && blob_size >= 1432u && blob_size <= 1472u &&
      dev->family == FAMILY_PHX && ASICREV_IS(dev->external_rev, PHOENIX1) &&
      vcn_fw_version != 0u && vcn_ibs > 0u && vcn_ibs <= BC250_SUBMIT_MAX_IBS &&
      bc250_rd32(blob, BC250_OFF_VCN_UNIFIED_QUEUES) == 1u &&
      bc250_rd32(blob, BC250_OFF_VCN_NODE_ORDINAL) == BC250_VCN_NODE &&
      (node_mask & (1u << BC250_VCN_NODE)) != 0u;
   if (out_multi_ib_submit)
      *out_multi_ib_submit = (bc250_rd32(blob, 12u) & BC250_CAPS_F_MULTI_IB_SUBMIT) != 0;

   mask = bc250_rd32(blob, BC250_OFF_HW_IP_MASK);
   for (i = 0; i < 10 && i < AMD_NUM_IP_TYPES; i++) {
      struct drm_amdgpu_info_hw_ip ip;
      uint32_t base;
      if (!(mask & (1u << i)))
         continue;
      if (i == AMD_IP_COMPUTE && !info->has_bc250_compute_node &&
          !(dev->family == FAMILY_NV && ASICREV_IS(dev->external_rev, GFX1013)))
         continue;
      if (i == AMD_IP_VCN_DEC || i == AMD_IP_VCN_JPEG)
         continue;
      if (i == AMD_IP_VCN_ENC && !has_bc250_vcn_node)
         continue;
      base = BC250_OFF_HW_IP + i * 40u;
      memset(&ip, 0, sizeof(ip));
      ip.hw_ip_version_major = bc250_rd32(blob, base + 0);
      ip.hw_ip_version_minor = bc250_rd32(blob, base + 4);
      /* kernel +8 is capabilities_flags (u64); Mesa's struct has no such field */
      ip.ib_start_alignment = bc250_rd32(blob, base + 16);
      ip.ib_size_alignment = bc250_rd32(blob, base + 20);
      ip.available_rings = bc250_rd32(blob, base + 24);
      ip.ip_discovery_version = bc250_rd32(blob, base + 28);
      if (i == AMD_IP_VCN_ENC &&
          (ip.hw_ip_version_major != 4u || ip.hw_ip_version_minor != 0u ||
           ip.ip_discovery_version != 0x040002u || ip.available_rings != 1u ||
           bc250_rd32(blob, BC250_OFF_HW_IP_INST + i * 4u) != 1u))
         continue;
      if (ac_fill_hw_ip_info(info, dev, i, &ip))
         info->ip[i].num_instances = bc250_rd32(blob, BC250_OFF_HW_IP_INST + i * 4);
   }
   for (i = 0; i < 10 && i < AMD_NUM_IP_TYPES; i++) {
      info->max_submitted_ibs[i] = info->ip[i].num_queues ? bc250_rd32(blob, BC250_OFF_MAX_IBS + i * 4) : 0;
   }
   if (info->ip[AMD_IP_COMPUTE].num_queues)
      info->ip[AMD_IP_COMPUTE].num_queues = 1;

   info->me_fw_version = bc250_rd32(blob, BC250_OFF_FW_ME);
   info->me_fw_feature = bc250_rd32(blob, BC250_OFF_FW_ME + 4);
   info->pfp_fw_version = bc250_rd32(blob, BC250_OFF_FW_PFP);
   info->pfp_fw_feature = bc250_rd32(blob, BC250_OFF_FW_PFP + 4);
   info->mec_fw_version = bc250_rd32(blob, BC250_OFF_FW_MEC);
   info->mec_fw_feature = bc250_rd32(blob, BC250_OFF_FW_MEC + 4);

   if (!ac_identify_chip(info, dev))
      return false;
   if (info->gfx_level != GFX10 && info->gfx_level != GFX11)
      return false;

   ac_fill_memory_info(info, dev, mem);
   ac_fill_hw_info(info, dev);
   amdinfo.gb_addr_cfg = bc250_rd32(blob, BC250_OFF_GB_ADDR);
   amdinfo.mc_arb_ramcfg = bc250_rd32(blob, BC250_OFF_MC_ARB);
   ac_fill_tiling_info(info, &amdinfo);
   ac_fill_feature_info(info, dev);
   ac_fill_bug_info(info);
   ac_fill_tess_info(info);
   ac_fill_compiler_info(info, dev, compiler_compat_mode);
   if (info->max_submitted_ibs[AMD_IP_GFX] == 0)
      ac_get_default_max_submitted_ibs(info);
   /* Generic defaults can replace an explicit limit of one. */
   info->max_submitted_ibs[AMD_IP_VCN_ENC] = info->ip[AMD_IP_VCN_ENC].num_queues ? vcn_ibs : 0;
   if (info->ip[AMD_IP_VCN_ENC].num_queues) {
      info->vcn_dec_version = (vcn_fw_version & 0x0F000000u) >> 24;
      info->vcn_enc_major_version = (vcn_fw_version & 0x00F00000u) >> 20;
      info->vcn_enc_minor_version = (vcn_fw_version & 0x000FF000u) >> 12;
      info->vcn_fw_revision = vcn_fw_version & 0x00000FFFu;
      ac_fill_video_info(info, NULL);
   }
   /* Required on GFX11+ (e.g. Phoenix GC 11.0.1) so radv_queue_init allocates a non-zero
    * attribute ring; strict no-op on GFX10 (Cyan Skillfish). */
   ac_fill_attribute_ring_info(info);
   ac_fill_raster_config(info);
   ac_fill_scratch_info(info);

   info->address_prt_wa_control_bit = prt_wa_control_bit;
   const uint64_t prt_wa_half = 1ull << info->address_prt_wa_control_bit;
   if (info->compiler_info.has_smem_with_null_prt_bug && info->sparse_va_size > prt_wa_half)
      info->sparse_va_size -= prt_wa_half;
   info->has_sparse = false;
   info->has_userptr = false;
   info->has_vm_always_valid = true;
   info->has_timeline_syncobj = true;
   info->spi_cu_en = ~0u;
   info->pcie_gen = dev->pcie_gen;
   info->pcie_num_lanes = dev->pcie_num_lanes;
   info->max_gflops = (info->gfx_level >= GFX11 ? 256 : 128) * info->num_cu * info->max_gpu_freq_mhz / 1000;
   info->memory_bandwidth_gbps =
      (uint32_t)DIV_ROUND_UP((uint64_t)info->memory_freq_mhz_effective * info->memory_bus_width / 8, 1000);
   info->instr_prefetch_distance = !info->has_graphics && info->family >= CHIP_MI200 ? 16 :
                                   info->gfx_level >= GFX10 ? 3 : 0;
   return true;
}

/* Preserve the genuine KMD AdapterString on multi-GPU families (such as Phoenix 0x15BF).
 * Keep the historical "AMD BC-250" substitution strictly for PCI 0x13FE.
 */
static inline void
radv_wddm2_select_bc250_marketing_name(uint32_t pci_id, bool registry_ok, char *name, size_t name_len)
{
   if (!name || name_len == 0)
      return;
   if (pci_id == 0x13fe) {
      snprintf(name, name_len, "AMD BC-250");
   } else if (!registry_ok || name[0] == '\0' ||
              strncmp(name, "Microsoft Basic", strlen("Microsoft Basic")) == 0) {
      snprintf(name, name_len, "AMD Radeon Graphics (0x%04X)", pci_id);
   }
}

#endif /* RADV_WDDM2_BC250_CAPS_H */
