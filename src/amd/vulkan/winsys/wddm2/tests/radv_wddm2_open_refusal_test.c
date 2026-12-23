/* SPDX-License-Identifier: MIT */
/*
 * Copyright 2026 D-Ogi
 *
 * Host test of radv_wddm2_winsys_create() refusal and cleanup paths (BD-611, P007 r2 section 11.4).
 * Compiles the real radv_wddm2_winsys.c against mock_OpenAdapterFromLuid / mock_QueryAdapterInfo /
 * mock_CloseAdapter / mock_CreateDevice and verifies that every refused adapter is closed exactly
 * once with its exact opened hAdapter handle, zero devices are created on query refusal, and
 * foreign or unsupported adapters answer VK_ERROR_INCOMPATIBLE_DRIVER.
 */

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "util/bitset.h"
#include "radv_instance.h"
#include "radv_wddm2_winsys.h"
#include "radv_wddm2_winsys_public.h"
#include "radv_wddm2_bc250_caps.h"
#include "vk_dx_adapter_info.h"
#include "vk_sync_binary.h"
#include "vk_wddm2_monitored_fence.h"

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

/* ---- Minimal stubs for post-create symbols referenced by radv_wddm2_winsys.c ---- */

const struct vk_sync_type vk_wddm2_monitored_fence_type = { .size = 16 };
const struct vk_sync_type vk_wddm2_monitored_fence_hosted_type = { .size = 16 };
const struct vk_sync_type vk_wddm2_monitored_fence_hosted_bound_type = { .size = 16 };

struct vk_sync_binary_type
vk_sync_binary_get_type(const struct vk_sync_type *timeline_type)
{
   struct vk_sync_binary_type t;
   memset(&t, 0, sizeof(t));
   t.sync.size = 16;
   t.timeline_type = timeline_type;
   return t;
}

void radv_wddm2_bo_init_functions(struct radv_wddm2_winsys *ws);
void radv_wddm2_cs_init_functions(struct radv_wddm2_winsys *ws);
VkResult radv_wddm2_wsi_init(struct radeon_winsys *rws);
void radv_wddm2_wsi_finish(struct radv_wddm2_winsys *ws);
void radv_wddm2_deferred_finish(struct radv_wddm2_winsys *ws);
void radv_wddm2_bo_pool_finish(struct radv_wddm2_winsys *ws);
void radv_wddm2_bo_init_functions(struct radv_wddm2_winsys *ws) { (void)ws; }
void radv_wddm2_cs_init_functions(struct radv_wddm2_winsys *ws) { (void)ws; }
VkResult radv_wddm2_wsi_init(struct radeon_winsys *rws) { (void)rws; return VK_SUCCESS; }
void radv_wddm2_wsi_finish(struct radv_wddm2_winsys *ws) { (void)ws; }
void radv_wddm2_deferred_finish(struct radv_wddm2_winsys *ws) { (void)ws; }
void radv_wddm2_bo_pool_finish(struct radv_wddm2_winsys *ws) { (void)ws; }

/* ---- Mock D3DKMT kernel dispatch ---- */

enum blob_mode {
   BLOB_REFUSE_QUERY = 0,
   BLOB_FOREIGN_MAGIC,
   BLOB_UNTOUCHED_SUCCESS,
   BLOB_UNSUPPORTED_GFX12,
   BLOB_VALID_PHOENIX,
};

struct mock_state {
   NTSTATUS open_status;
   D3DKMT_HANDLE next_adapter;
   D3DKMT_HANDLE next_device;
   D3DKMT_HANDLE next_paging;
   NTSTATUS dev_ids_status;
   enum blob_mode blob_mode;
   NTSTATUS create_device_status;
   NTSTATUS create_paging_status;

   unsigned open_calls;
   unsigned close_calls;
   D3DKMT_HANDLE closed_handles[8];
   unsigned create_device_calls;
   unsigned destroy_device_calls;
   D3DKMT_HANDLE destroyed_devices[8];
   unsigned create_paging_calls;
   unsigned destroy_paging_calls;
   D3DKMT_HANDLE destroyed_pagings[8];
   unsigned um_input_nonzero_count;
};

static struct mock_state g_mock;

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
fill_phoenix_blob(uint8_t blob[1472], bool gfx12)
{
   struct drm_amdgpu_info_device dev;
   memset(blob, 0, 1472);
   memset(&dev, 0, sizeof(dev));

   wr32(blob, 0, BC250_CAPS_MAGIC);
   wr32(blob, 4, 3u);
   wr32(blob, 8, 1472u);
   wr32(blob, 12, BC250_CAPS_F_MULTI_IB_SUBMIT);

   dev.device_id = 0x15bfu;
   dev.chip_rev = 0x04u;
   dev.external_rev = gfx12 ? 0x40u : 0x01u;
   dev.pci_rev = 0x04u;
   dev.family = gfx12 ? FAMILY_NV4 : FAMILY_PHX;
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
   dev.pte_fragment_size = 2097152u;
   dev.gart_page_size = 4096u;
   dev.vram_type = AMDGPU_VRAM_TYPE_LPDDR5;
   dev.vram_bit_width = 128u;
   dev.num_shader_visible_vgprs = 1536u;
   dev.num_cu_per_sh = 6u;
   dev.num_tcc_blocks = 4u;
   dev.gs_vgt_table_depth = 32u;
   dev.gs_prim_buffer_depth = 1792u;
   dev.max_gs_waves_per_vgt = 32u;
   dev.num_sqc_per_wgp = 1u;
   dev.sqc_data_cache_size = 16u;
   dev.sqc_inst_cache_size = 32u;
   dev.tcp_cache_size = 32u;
   dev.gl1c_cache_size = 256u;
   dev.gl2c_cache_size = 2048u;
   dev.mall_size = 0ull;
   dev.pcie_gen = 4u;
   dev.pcie_num_lanes = 16u;

   memcpy(blob + BC250_OFF_DEVICE, &dev, sizeof(dev));
   wr64(blob, BC250_OFF_MEMORY + 0u * 32u, 4ull << 30);
   wr64(blob, BC250_OFF_MEMORY + 1u * 32u, 4ull << 30);
   wr64(blob, BC250_OFF_MEMORY + 2u * 32u, 8ull << 30);

   wr32(blob, BC250_OFF_HW_IP_MASK, 1u << AMD_IP_GFX);
   wr32(blob, BC250_OFF_HW_IP + AMD_IP_GFX * 40u + 0u, gfx12 ? 12u : 11u);
   wr32(blob, BC250_OFF_HW_IP + AMD_IP_GFX * 40u + 4u, 0u);
   wr32(blob, BC250_OFF_HW_IP + AMD_IP_GFX * 40u + 16u, 256u);
   wr32(blob, BC250_OFF_HW_IP + AMD_IP_GFX * 40u + 20u, 4u);
   wr32(blob, BC250_OFF_HW_IP + AMD_IP_GFX * 40u + 24u, 1u);
   wr32(blob, BC250_OFF_HW_IP + AMD_IP_GFX * 40u + 28u, gfx12 ? 0x0c0000u : 0x0b0001u);
   wr32(blob, BC250_OFF_HW_IP_INST + AMD_IP_GFX * 4u, 1u);
   wr32(blob, BC250_OFF_GB_ADDR, 0x00000042u);
   wr32(blob, BC250_OFF_DRM_MAJOR, 3u);
   wr32(blob, BC250_OFF_DRM_MAJOR + 4u, 60u);
   wr32(blob, BC250_OFF_MAX_IBS + AMD_IP_GFX * 4u, 16u);
   wr32(blob, BC250_OFF_NODE_MASK, 1u);
}

NTSTATUS APIENTRY
mock_OpenAdapterFromLuid(D3DKMT_OPENADAPTERFROMLUID *arg)
{
   g_mock.open_calls++;
   if (!NT_SUCCESS(g_mock.open_status))
      return g_mock.open_status;
   arg->hAdapter = g_mock.next_adapter;
   return STATUS_SUCCESS;
}

NTSTATUS APIENTRY
mock_CloseAdapter(const D3DKMT_CLOSEADAPTER *arg)
{
   if (g_mock.close_calls < 8u)
      g_mock.closed_handles[g_mock.close_calls] = arg->hAdapter;
   g_mock.close_calls++;
   return STATUS_SUCCESS;
}

NTSTATUS APIENTRY
mock_QueryAdapterInfo(const D3DKMT_QUERYADAPTERINFO *arg)
{
   if (arg->Type == KMTQAITYPE_PHYSICALADAPTERDEVICEIDS) {
      if (!NT_SUCCESS(g_mock.dev_ids_status))
         return g_mock.dev_ids_status;
      D3DKMT_QUERY_DEVICE_IDS *ids = (D3DKMT_QUERY_DEVICE_IDS *)arg->pPrivateDriverData;
      ids->DeviceIds.VendorID = 0x1002u;
      ids->DeviceIds.DeviceID = 0x15bfu;
      ids->DeviceIds.RevisionID = 0x04u;
      return STATUS_SUCCESS;
   }
   if (arg->Type == KMTQAITYPE_ADAPTERADDRESS) {
      D3DKMT_ADAPTERADDRESS *addr = (D3DKMT_ADAPTERADDRESS *)arg->pPrivateDriverData;
      memset(addr, 0, sizeof(*addr));
      return STATUS_SUCCESS;
   }
   if (arg->Type == KMTQAITYPE_GETSEGMENTSIZE) {
      D3DKMT_SEGMENTSIZEINFO *seg = (D3DKMT_SEGMENTSIZEINFO *)arg->pPrivateDriverData;
      memset(seg, 0, sizeof(*seg));
      seg->SharedSystemMemorySize = 8ull << 30;
      return STATUS_SUCCESS;
   }
   if (arg->Type == KMTQAITYPE_UMDRIVERPRIVATE) {
      if (g_mock.blob_mode == BLOB_REFUSE_QUERY)
         return STATUS_NOT_SUPPORTED;
      if (arg->PrivateDriverDataSize < 1472u)
         return STATUS_INVALID_PARAMETER;
      uint8_t *blob = (uint8_t *)arg->pPrivateDriverData;
      for (unsigned i = 0; i < 1472u; i++) {
         if (blob[i] != 0u) {
            g_mock.um_input_nonzero_count++;
            break;
         }
      }
      if (g_mock.blob_mode == BLOB_UNTOUCHED_SUCCESS)
         return STATUS_SUCCESS;
      if (g_mock.blob_mode == BLOB_FOREIGN_MAGIC) {
         memset(blob, 0, 1472u);
         wr32(blob, 0, 0x414D4421u); /* non-BC25 foreign driver payload */
         return STATUS_SUCCESS;
      }
      fill_phoenix_blob(blob, g_mock.blob_mode == BLOB_UNSUPPORTED_GFX12);
      return STATUS_SUCCESS;
   }
   if (arg->Type == KMTQAITYPE_ADAPTERREGISTRYINFO_RENDER) {
      D3DKMT_ADAPTERREGISTRYINFO *reg = (D3DKMT_ADAPTERREGISTRYINFO *)arg->pPrivateDriverData;
      memset(reg, 0, sizeof(*reg));
      const wchar_t name[] = L"AMD Radeon 780M Graphics";
      memcpy(reg->AdapterString, name, sizeof(name));
      return STATUS_SUCCESS;
   }
   return STATUS_NOT_SUPPORTED;
}

NTSTATUS APIENTRY
mock_QueryStatistics(D3DKMT_QUERYSTATISTICS *arg)
{
   memset(&arg->QueryResult, 0, sizeof(arg->QueryResult));
   return STATUS_SUCCESS;
}

NTSTATUS APIENTRY
mock_QueryVideoMemoryInfo(D3DKMT_QUERYVIDEOMEMORYINFO *arg)
{
   (void)arg;
   return STATUS_NOT_SUPPORTED;
}

NTSTATUS APIENTRY
mock_CreateDevice(D3DKMT_CREATEDEVICE *arg)
{
   g_mock.create_device_calls++;
   if (!NT_SUCCESS(g_mock.create_device_status))
      return g_mock.create_device_status;
   arg->hDevice = g_mock.next_device;
   return STATUS_SUCCESS;
}

NTSTATUS APIENTRY
mock_DestroyDevice(const D3DKMT_DESTROYDEVICE *arg)
{
   if (g_mock.destroy_device_calls < 8u)
      g_mock.destroyed_devices[g_mock.destroy_device_calls] = arg->hDevice;
   g_mock.destroy_device_calls++;
   return STATUS_SUCCESS;
}

NTSTATUS APIENTRY
mock_CreatePagingQueue(D3DKMT_CREATEPAGINGQUEUE *arg)
{
   static uint64_t dummy_fence = 0;
   g_mock.create_paging_calls++;
   if (!NT_SUCCESS(g_mock.create_paging_status))
      return g_mock.create_paging_status;
   arg->hPagingQueue = g_mock.next_paging;
   arg->hSyncObject = 0x55550001u;
   arg->FenceValueCPUVirtualAddress = &dummy_fence;
   return STATUS_SUCCESS;
}

NTSTATUS APIENTRY
mock_DestroyPagingQueue(D3DDDI_DESTROYPAGINGQUEUE *arg)
{
   if (g_mock.destroy_paging_calls < 8u)
      g_mock.destroyed_pagings[g_mock.destroy_paging_calls] = arg->hPagingQueue;
   g_mock.destroy_paging_calls++;
   return STATUS_SUCCESS;
}

NTSTATUS APIENTRY
mock_GetDeviceState(D3DKMT_GETDEVICESTATE *arg)
{
   (void)arg;
   return STATUS_NOT_SUPPORTED;
}

/* ---- Test scenarios ---- */

static void
reset_mock(D3DKMT_HANDLE adapter_h)
{
   memset(&g_mock, 0, sizeof(g_mock));
   g_mock.open_status = STATUS_SUCCESS;
   g_mock.next_adapter = adapter_h;
   g_mock.next_device = 0xD3D00001u;
   g_mock.next_paging = 0xF00D0001u;
   g_mock.dev_ids_status = STATUS_SUCCESS;
   g_mock.blob_mode = BLOB_VALID_PHOENIX;
   g_mock.create_device_status = STATUS_SUCCESS;
   g_mock.create_paging_status = STATUS_SUCCESS;
}

static struct vk_dx_adapter_info
make_adapter_info(DWORD low_luid)
{
   struct vk_dx_adapter_info info;
   memset(&info, 0, sizeof(info));
   info.adapter_luid.LowPart = low_luid;
   info.adapter_luid.HighPart = 0x10u;
   info.physical_adapter_index = 0u;
   return info;
}

static void
test_open_adapter_failure(void)
{
   BITSET_DECLARE(flags, RADV_DEBUG_COUNT);
   BITSET_ZERO(flags);
   struct radeon_winsys *ws = NULL;
   struct vk_dx_adapter_info ai = make_adapter_info(1u);

   reset_mock(0xB11D0000u);
   g_mock.open_status = STATUS_UNSUCCESSFUL;

   VkResult r = radv_wddm2_winsys_create(&ai, flags, NULL, NULL, false, &ws);
   CHECK(r == VK_ERROR_INITIALIZATION_FAILED);
   CHECK(ws == NULL);
   CHECK(g_mock.open_calls == 1u);
   CHECK(g_mock.close_calls == 0u);
   CHECK(g_mock.create_device_calls == 0u);
}

static void
test_bd611_query_device_ids_refused(void)
{
   BITSET_DECLARE(flags, RADV_DEBUG_COUNT);
   BITSET_ZERO(flags);
   struct radeon_winsys *ws = NULL;
   struct vk_dx_adapter_info ai = make_adapter_info(2u);

   reset_mock(0xB11D0001u);
   g_mock.dev_ids_status = STATUS_NOT_SUPPORTED;

   VkResult r = radv_wddm2_winsys_create(&ai, flags, NULL, NULL, false, &ws);
   CHECK(r == VK_ERROR_INCOMPATIBLE_DRIVER);
   CHECK(ws == NULL);
   CHECK(g_mock.open_calls == 1u);
   CHECK(g_mock.close_calls == 1u);
   CHECK(g_mock.closed_handles[0] == 0xB11D0001u);
   CHECK(g_mock.create_device_calls == 0u);
}

static void
test_bd611_foreign_adapter_magic_refused(void)
{
   BITSET_DECLARE(flags, RADV_DEBUG_COUNT);
   BITSET_ZERO(flags);
   struct radeon_winsys *ws = NULL;
   struct vk_dx_adapter_info ai = make_adapter_info(3u);

   reset_mock(0xB11D0002u);
   g_mock.blob_mode = BLOB_FOREIGN_MAGIC;

   VkResult r = radv_wddm2_winsys_create(&ai, flags, NULL, NULL, false, &ws);
   CHECK(r == VK_ERROR_INCOMPATIBLE_DRIVER);
   CHECK(ws == NULL);
   CHECK(g_mock.close_calls == 1u);
   CHECK(g_mock.closed_handles[0] == 0xB11D0002u);
   CHECK(g_mock.create_device_calls == 0u);
}

static void
test_bd611_umdriverprivate_query_refused(void)
{
   BITSET_DECLARE(flags, RADV_DEBUG_COUNT);
   BITSET_ZERO(flags);
   struct radeon_winsys *ws = NULL;
   struct vk_dx_adapter_info ai = make_adapter_info(4u);

   reset_mock(0xB11D0003u);
   g_mock.blob_mode = BLOB_REFUSE_QUERY;

   VkResult r = radv_wddm2_winsys_create(&ai, flags, NULL, NULL, false, &ws);
   CHECK(r == VK_ERROR_INCOMPATIBLE_DRIVER);
   CHECK(ws == NULL);
   CHECK(g_mock.close_calls == 1u);
   CHECK(g_mock.closed_handles[0] == 0xB11D0003u);
   CHECK(g_mock.create_device_calls == 0u);
}

static void
test_bd611_unsupported_family_gfx12_refused(void)
{
   BITSET_DECLARE(flags, RADV_DEBUG_COUNT);
   BITSET_ZERO(flags);
   struct radeon_winsys *ws = NULL;
   struct vk_dx_adapter_info ai = make_adapter_info(5u);

   reset_mock(0xB11D0004u);
   g_mock.blob_mode = BLOB_UNSUPPORTED_GFX12;

   VkResult r = radv_wddm2_winsys_create(&ai, flags, NULL, NULL, false, &ws);
   CHECK(r == VK_ERROR_INCOMPATIBLE_DRIVER);
   CHECK(ws == NULL);
   CHECK(g_mock.close_calls == 1u);
   CHECK(g_mock.closed_handles[0] == 0xB11D0004u);
   CHECK(g_mock.create_device_calls == 0u);
}

static void
test_create_device_and_paging_unwind(void)
{
   BITSET_DECLARE(flags, RADV_DEBUG_COUNT);
   BITSET_ZERO(flags);
   struct radeon_winsys *ws = NULL;
   struct vk_dx_adapter_info ai = make_adapter_info(6u);

   reset_mock(0xB11D0005u);
   g_mock.create_device_status = STATUS_UNSUCCESSFUL;
   VkResult r = radv_wddm2_winsys_create(&ai, flags, NULL, NULL, false, &ws);
   CHECK(r == VK_ERROR_INITIALIZATION_FAILED);
   CHECK(ws == NULL);
   CHECK(g_mock.create_device_calls == 1u);
   CHECK(g_mock.destroy_device_calls == 0u);
   CHECK(g_mock.close_calls == 1u);
   CHECK(g_mock.closed_handles[0] == 0xB11D0005u);

   ai = make_adapter_info(7u);
   reset_mock(0xB11D0006u);
   g_mock.create_paging_status = STATUS_UNSUCCESSFUL;
   r = radv_wddm2_winsys_create(&ai, flags, NULL, NULL, false, &ws);
   CHECK(r == VK_ERROR_INITIALIZATION_FAILED);
   CHECK(ws == NULL);
   CHECK(g_mock.create_device_calls == 1u);
   CHECK(g_mock.destroy_device_calls == 1u);
   CHECK(g_mock.destroyed_devices[0] == 0xD3D00001u);
   CHECK(g_mock.close_calls == 1u);
   CHECK(g_mock.closed_handles[0] == 0xB11D0006u);
}

static void
test_valid_phoenix_open_and_destroy(void)
{
   BITSET_DECLARE(flags, RADV_DEBUG_COUNT);
   BITSET_ZERO(flags);
   struct radeon_winsys *ws = NULL;
   struct vk_dx_adapter_info ai = make_adapter_info(8u);

   reset_mock(0xB11D0007u);
   VkResult r = radv_wddm2_winsys_create(&ai, flags, NULL, NULL, false, &ws);
   CHECK(r == VK_SUCCESS);
   CHECK(ws != NULL);
   CHECK(g_mock.close_calls == 0u);
   CHECK(g_mock.create_device_calls == 1u);
   CHECK(g_mock.create_paging_calls == 1u);
   if (ws) {
      const struct radeon_info *info = ws->query_info(ws);
      CHECK(info->gfx_level == GFX11);
      CHECK(info->attribute_ring_size_per_se > 0u);
      CHECK(strcmp(info->marketing_name, "AMD Radeon 780M Graphics") == 0);
      ws->destroy(ws);
      CHECK(g_mock.destroy_paging_calls == 1u);
      CHECK(g_mock.destroyed_pagings[0] == 0xF00D0001u);
      CHECK(g_mock.destroy_device_calls == 1u);
      CHECK(g_mock.destroyed_devices[0] == 0xD3D00001u);
      CHECK(g_mock.close_calls == 1u);
      CHECK(g_mock.closed_handles[0] == 0xB11D0007u);
   }
}

static void
test_b15_two_adapter_both_orders(void)
{
   BITSET_DECLARE(flags, RADV_DEBUG_COUNT);
   BITSET_ZERO(flags);
   struct radeon_winsys *ws_bad = NULL;
   struct radeon_winsys *ws_live = NULL;
   struct vk_dx_adapter_info ai_bad, ai_good;
   VkResult r;

   /* Order 1: refused foreign adapter first, then valid Phoenix adapter second. */
   reset_mock(0xB11D00A1u);
   g_mock.blob_mode = BLOB_FOREIGN_MAGIC;
   ai_bad = make_adapter_info(101u);
   r = radv_wddm2_winsys_create(&ai_bad, flags, NULL, NULL, false, &ws_bad);
   CHECK(r == VK_ERROR_INCOMPATIBLE_DRIVER);
   CHECK(ws_bad == NULL);
   CHECK(g_mock.close_calls == 1u);
   CHECK(g_mock.closed_handles[0] == 0xB11D00A1u);
   CHECK(g_mock.um_input_nonzero_count == 0u);

   g_mock.next_adapter = 0xB11D00B2u;
   g_mock.next_device = 0xD3D000B2u;
   g_mock.next_paging = 0xF00D00B2u;
   g_mock.blob_mode = BLOB_VALID_PHOENIX;
   ai_good = make_adapter_info(102u);
   r = radv_wddm2_winsys_create(&ai_good, flags, NULL, NULL, false, &ws_live);
   CHECK(r == VK_SUCCESS);
   CHECK(ws_live != NULL);
   CHECK(g_mock.close_calls == 1u);
   if (ws_live) {
      CHECK(ws_live->query_info(ws_live)->gfx_level == GFX11);
      ws_live->destroy(ws_live);
      ws_live = NULL;
      CHECK(g_mock.close_calls == 2u);
      CHECK(g_mock.closed_handles[1] == 0xB11D00B2u);
   }

   /* Order 2: valid Phoenix adapter first (kept live), then foreign adapter whose KMD
    * returns STATUS_SUCCESS without writing pOutputData. Verifies zero-initialized input
    * blob (no stack residue from Phoenix), refusal of foreign adapter, exact close of
    * only the foreign handle, and undisturbed live Phoenix winsys. */
   reset_mock(0xB11D00C3u);
   g_mock.next_device = 0xD3D000C3u;
   g_mock.next_paging = 0xF00D00C3u;
   g_mock.blob_mode = BLOB_VALID_PHOENIX;
   ai_good = make_adapter_info(201u);
   r = radv_wddm2_winsys_create(&ai_good, flags, NULL, NULL, false, &ws_live);
   CHECK(r == VK_SUCCESS);
   CHECK(ws_live != NULL);
   CHECK(g_mock.close_calls == 0u);

   g_mock.next_adapter = 0xB11D00D4u;
   g_mock.blob_mode = BLOB_UNTOUCHED_SUCCESS;
   ai_bad = make_adapter_info(202u);
   r = radv_wddm2_winsys_create(&ai_bad, flags, NULL, NULL, false, &ws_bad);
   CHECK(r == VK_ERROR_INCOMPATIBLE_DRIVER);
   CHECK(ws_bad == NULL);
   CHECK(g_mock.um_input_nonzero_count == 0u);
   CHECK(g_mock.close_calls == 1u);
   CHECK(g_mock.closed_handles[0] == 0xB11D00D4u);
   CHECK(g_mock.destroy_device_calls == 0u);
   CHECK(g_mock.destroy_paging_calls == 0u);

   if (ws_live) {
      CHECK(ws_live->query_info(ws_live)->gfx_level == GFX11);
      ws_live->destroy(ws_live);
      CHECK(g_mock.destroy_paging_calls == 1u);
      CHECK(g_mock.destroyed_pagings[0] == 0xF00D00C3u);
      CHECK(g_mock.destroy_device_calls == 1u);
      CHECK(g_mock.destroyed_devices[0] == 0xD3D000C3u);
      CHECK(g_mock.close_calls == 2u);
      CHECK(g_mock.closed_handles[1] == 0xB11D00C3u);
   }
}

int
main(void)
{
   test_open_adapter_failure();
   test_bd611_query_device_ids_refused();
   test_bd611_foreign_adapter_magic_refused();
   test_bd611_umdriverprivate_query_refused();
   test_bd611_unsupported_family_gfx12_refused();
   test_create_device_and_paging_unwind();
   test_valid_phoenix_open_and_destroy();
   test_b15_two_adapter_both_orders();
   printf("radv_wddm2_open_refusal_test: checks=%u failures=%u\n", g_checks, g_failures);
   return g_failures ? 1 : 0;
}
