/* Copyright (c) 2026 D-Ogi */
/* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 */
/* Host unit tests for VK_AMDGPU_conditional_loop PM4 packet generation:
 * 1. Extension advertisement (GFX10/GFX11 expose VK_AMDGPU_conditional_loop v1; GFX9 hides it)
 *    and proc resolution via radv_GetDeviceProcAddr / vk_icdGetInstanceProcAddr.
 * 2. Exact PM4 packets across GFX10 (gfx1013) and GFX11 (gfx1103), both AMD_IP_GFX and
 *    AMD_IP_COMPUTE (MEC), and both chain_ib=true and chain_ib=false:
 *    - Chunk 0: unpredicated WRITE_DATA seeding trailerVa -> CHAIN(exit_va, exit_cdw),
 *      ACQUIRE_MEM (GL2_WB|GL2_INV|GLM_WB|GLM_INV|GL1_INV|GLV_INV|GLK_INV; PFP on GFX, 0 on MEC),
 *      PFP_SYNC_ME on GFX (0 on MEC), trailing CHAIN(loop_va, loop_cdw).
 *    - Chunk 1 (loop body): CS_PARTIAL_FLUSH + ACQUIRE_MEM + PFP_SYNC_ME (GFX only) +
 *      trailing CHAIN(trailerVa, trailer_cdw).
 *    - Chunk 2 (exit bridge): fixed 8-dw IB (4-dw NOP + CHAIN(chunk3_va, chunk3_cdw)).
 *    - Chunk 3 (post-loop): chained_from_prev=true, chains_out=false; num_entry_ibs == 1.
 * 3. SetPredication (cond_render.enabled=true): Chunk 0 WRITE_DATA stays unpredicated (bit 0 == 0).
 * 4. Loop body cs_grow (even under chain_ib=false): Chunk 1a chains into Chunk 1b -> trailerVa.
 * 5. 16-byte trailer fallback (maxTrailerBytes == 16): 4-dw trailer_cdw at trailerVa + 0.
 * 6. Validation failures (trailerVa=0, unaligned, maxTrailerBytes<16, nested Begin, End without
 *    Begin, secondary cmdbuf, active render pass, GFX9).
 */
#undef VK_USE_PLATFORM_WAYLAND_KHR
#undef VK_USE_PLATFORM_XLIB_KHR
#undef VK_USE_PLATFORM_XLIB_XRANDR_EXT

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ac_barrier.h"
#include "ac_cmdbuf.h"
#include "sid.h"
#include "radv_cmd_buffer.h"
#include "radv_conditional_loop.h"
#include "radv_cs.h"
#include "radv_device.h"
#include "radv_entrypoints.h"
#include "radv_instance.h"
#include "radv_physical_device.h"
#include "radv_radeon_winsys.h"
#include "util/macros.h"
#include "winsys/common/radv_winsys_cs.h"

extern VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL vk_icdGetInstanceProcAddr(VkInstance instance, const char *pName);

static unsigned checks, failures;
static bool dump_pm4 = false;

#define CHECK(cond)                                                                                \
   do {                                                                                            \
      checks++;                                                                                    \
      if (!(cond)) {                                                                               \
         failures++;                                                                               \
         fprintf(stderr, "FAIL %s:%u: %s\n", __func__, __LINE__, #cond);                           \
      }                                                                                            \
   } while (0)

struct test_bo {
   struct radeon_winsys_bo base;
   uint8_t *cpu;
};

struct test_ws {
   struct radeon_winsys base;
   struct radeon_info info;
   uint64_t next_va;
   bool chain_ib;
};

static struct test_ws *
to_test_ws(struct radeon_winsys *rws)
{
   return (struct test_ws *)rws;
}

static struct radeon_info *
test_query_info(struct radeon_winsys *rws)
{
   return &to_test_ws(rws)->info;
}

static enum radeon_bo_domain
test_cs_domain(const struct radeon_winsys *rws)
{
   (void)rws;
   return RADEON_DOMAIN_GTT;
}

static VkResult
test_buffer_create(struct radeon_winsys *rws, uint64_t size, unsigned alignment, enum radeon_bo_domain domain,
                   enum radeon_bo_flag flags, unsigned priority, uint64_t address, struct radv_image *img,
                   struct radeon_winsys_bo **out_bo)
{
   (void)domain;
   (void)flags;
   (void)priority;
   (void)address;
   (void)img;
   struct test_ws *tws = to_test_ws(rws);
   struct test_bo *bo = calloc(1, sizeof(*bo));
   if (!bo)
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   bo->cpu = calloc(1, (size_t)size);
   if (!bo->cpu) {
      free(bo);
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   }
   const uint64_t align_val = MAX2((uint64_t)alignment, 256ull);
   tws->next_va = align64(tws->next_va, align_val);
   bo->base.va = tws->next_va;
   bo->base.size = size;
   bo->base.use_global_list = true;
   tws->next_va += align64(size, 4096ull);
   *out_bo = &bo->base;
   return VK_SUCCESS;
}

static void
test_buffer_destroy(struct radeon_winsys *rws, struct radeon_winsys_bo *_bo)
{
   (void)rws;
   struct test_bo *bo = (struct test_bo *)_bo;
   if (!bo)
      return;
   free(bo->cpu);
   free(bo);
}

static void *
test_buffer_map(struct radeon_winsys *rws, struct radeon_winsys_bo *_bo, bool is_fixed, void *fixed_addr)
{
   (void)rws;
   (void)is_fixed;
   (void)fixed_addr;
   return ((struct test_bo *)_bo)->cpu;
}

static struct ac_cmdbuf *
test_cs_create(struct radeon_winsys *rws, enum amd_ip_type ip_type, bool is_secondary)
{
   struct test_ws *tws = to_test_ws(rws);
   struct radv_winsys_cs *cs = calloc(1, sizeof(*cs));
   if (!cs)
      return NULL;
   if (radv_winsys_cs_init(cs, rws, ip_type, is_secondary, tws->chain_ib) != VK_SUCCESS) {
      free(cs);
      return NULL;
   }
   return &cs->base;
}

static void
test_cs_destroy(struct ac_cmdbuf *_cs)
{
   struct radv_winsys_cs *cs = radv_winsys_cs(_cs);
   radv_winsys_cs_destroy(cs);
   free(cs);
}

static void
test_cs_reset(struct ac_cmdbuf *_cs)
{
   radv_winsys_cs_reset(radv_winsys_cs(_cs));
}

struct test_env {
   struct radv_instance inst;
   struct radv_physical_device pdev;
   struct radv_device dev;
   struct test_ws ws;
   struct radv_cmd_buffer cmd;
   struct radv_cmd_stream cs;
};

static struct test_env *
create_env(enum amd_gfx_level gfx_level, enum amd_ip_type ip_type, bool chain_ib)
{
   struct test_env *e = calloc(1, sizeof(*e));
   if (!e)
      return NULL;

   e->ws.next_va = 0x100000000ull;
   e->ws.chain_ib = chain_ib;
   e->ws.info.gfx_level = gfx_level;
   e->ws.info.family = gfx_level >= GFX11 ? CHIP_PHOENIX : (gfx_level >= GFX10 ? CHIP_GFX1013 : CHIP_VEGA10);
   e->ws.info.can_chain_ib2 = true;
   e->ws.info.ip[AMD_IP_GFX].num_queues = 1;
   e->ws.info.ip[AMD_IP_GFX].ib_alignment = 256;
   e->ws.info.ip[AMD_IP_GFX].ib_pad_dw_mask = 7;
   e->ws.info.ip[AMD_IP_COMPUTE].num_queues = 1;
   e->ws.info.ip[AMD_IP_COMPUTE].ib_alignment = 256;
   e->ws.info.ip[AMD_IP_COMPUTE].ib_pad_dw_mask = 7;

   e->ws.base.query_info = test_query_info;
   e->ws.base.cs_domain = test_cs_domain;
   e->ws.base.buffer_create = test_buffer_create;
   e->ws.base.buffer_destroy = test_buffer_destroy;
   e->ws.base.buffer_map = test_buffer_map;
   e->ws.base.cs_create = test_cs_create;
   e->ws.base.cs_destroy = test_cs_destroy;
   e->ws.base.cs_reset = test_cs_reset;
   e->ws.base.cs_finalize = radv_winsys_cs_finalize;
   e->ws.base.cs_grow = radv_winsys_cs_grow;
   e->ws.base.cs_set_last_cp_dma_header = radv_winsys_cs_set_last_cp_dma_header;
   e->ws.base.cs_get_last_cp_dma_header = radv_winsys_cs_get_last_cp_dma_header;
   e->ws.base.cs_begin_conditional_loop = radv_winsys_cs_begin_conditional_loop;
   e->ws.base.cs_end_conditional_loop = radv_winsys_cs_end_conditional_loop;

   list_inithead(&e->inst.vk.debug_utils.callbacks);
   mtx_init(&e->inst.vk.debug_utils.callbacks_mutex, mtx_plain);
   list_inithead(&e->inst.vk.debug_report.callbacks);
   mtx_init(&e->inst.vk.debug_report.callbacks_mutex, mtx_plain);

   e->pdev.vk.base.type = VK_OBJECT_TYPE_PHYSICAL_DEVICE;
   e->pdev.vk.instance = &e->inst.vk;
   e->pdev.ws = &e->ws.base;
   e->pdev.info = e->ws.info;

   e->dev.vk.base.type = VK_OBJECT_TYPE_DEVICE;
   e->dev.vk.physical = &e->pdev.vk;
   e->dev.ws = &e->ws.base;

   e->cmd.vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
   e->cmd.vk.base.device = &e->dev.vk;
   e->cmd.vk.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
   e->cmd.qf = (ip_type == AMD_IP_COMPUTE) ? RADV_QUEUE_COMPUTE : RADV_QUEUE_GENERAL;
   e->cmd.is_mec = (ip_type == AMD_IP_COMPUTE);
   e->cmd.cs = &e->cs;
   radv_init_cmd_stream(&e->dev, &e->cs, ip_type);
   e->cs.b = e->ws.base.cs_create(&e->ws.base, ip_type, false);
   return e;
}

static void
destroy_env(struct test_env *e)
{
   if (!e)
      return;
   if (e->cs.b)
      e->ws.base.cs_destroy(e->cs.b);
   free(e);
}

static int
find_pkt3(const uint32_t *words, uint32_t ndw, uint32_t target_op, uint32_t start)
{
   uint32_t i = start;
   while (i < ndw) {
      const uint32_t hdr = words[i];
      if (PKT_TYPE_G(hdr) != 3u)
         return -1;
      const uint32_t cnt = PKT_COUNT_G(hdr);
      const uint32_t len = (cnt == 0x3fffu) ? 1u : (cnt + 2u);
      if (i + len > ndw)
         return -1;
      if (PKT3_IT_OPCODE_G(hdr) == target_op)
         return (int)i;
      i += len;
   }
   return -1;
}

static void
dump_chunk(const char *label, const uint32_t *w, uint32_t cdw, uint64_t va)
{
   if (!dump_pm4)
      return;
   printf("  %s (va=0x%012llx, cdw=%u):\n", label, (unsigned long long)va, cdw);
   for (uint32_t i = 0; i < cdw; i += 8) {
      printf("    +%03u:", i);
      for (uint32_t j = 0; j < 8 && i + j < cdw; j++)
         printf(" %08x", w[i + j]);
      printf("\n");
   }
}

static void
test_extension_and_procs(void)
{
   struct test_env *e10 = create_env(GFX10, AMD_IP_GFX, true);
   struct test_env *e11 = create_env(GFX11, AMD_IP_GFX, true);
   struct test_env *e9 = create_env(GFX9, AMD_IP_GFX, true);
   CHECK(e10 && e11 && e9);

   const struct test_env *cases[3] = {e10, e11, e9};
   const bool expect[3] = {true, true, false};
   for (unsigned c = 0; c < 3; c++) {
      VkPhysicalDevice pd = radv_physical_device_to_handle((struct radv_physical_device *)&cases[c]->pdev);
      uint32_t count = 0;
      CHECK(radv_EnumerateDeviceExtensionProperties(pd, NULL, &count, NULL) == VK_SUCCESS);
      VkExtensionProperties *props = calloc(count ? count : 1, sizeof(*props));
      CHECK(radv_EnumerateDeviceExtensionProperties(pd, NULL, &count, props) == VK_SUCCESS);
      bool found = false;
      for (uint32_t i = 0; i < count; i++) {
         if (!strcmp(props[i].extensionName, VK_AMDGPU_CONDITIONAL_LOOP_EXTENSION_NAME)) {
            found = true;
            CHECK(props[i].specVersion == VK_AMDGPU_CONDITIONAL_LOOP_SPEC_VERSION);
         }
      }
      CHECK(found == expect[c]);
      free(props);
   }

   VkDevice dev = radv_device_to_handle(&e10->dev);
   CHECK(radv_GetDeviceProcAddr(dev, VK_AMDGPU_CMD_BEGIN_CONDITIONAL_LOOP_NAME) ==
         (PFN_vkVoidFunction)radv_CmdBeginConditionalLoopAMDGPU);
   CHECK(radv_GetDeviceProcAddr(dev, VK_AMDGPU_CMD_END_CONDITIONAL_LOOP_NAME) ==
         (PFN_vkVoidFunction)radv_CmdEndConditionalLoopAMDGPU);
   CHECK(vk_icdGetInstanceProcAddr(VK_NULL_HANDLE, VK_AMDGPU_CMD_BEGIN_CONDITIONAL_LOOP_NAME) ==
         (PFN_vkVoidFunction)radv_CmdBeginConditionalLoopAMDGPU);
   CHECK(vk_icdGetInstanceProcAddr(VK_NULL_HANDLE, VK_AMDGPU_CMD_END_CONDITIONAL_LOOP_NAME) ==
         (PFN_vkVoidFunction)radv_CmdEndConditionalLoopAMDGPU);

   destroy_env(e10);
   destroy_env(e11);
   destroy_env(e9);
}

static void
test_loop_packets(enum amd_gfx_level gfx_level, enum amd_ip_type ip_type, bool chain_ib, bool cond_pred)
{
   struct test_env *e = create_env(gfx_level, ip_type, chain_ib);
   CHECK(e != NULL);
   if (!e)
      return;

   const uint64_t trailer_va = 0x200001000ull;
   e->cmd.state.cond_render.enabled = cond_pred;

   VkCommandBuffer cb = radv_cmd_buffer_to_handle(&e->cmd);
   radv_CmdBeginConditionalLoopAMDGPU(cb, trailer_va, 32u);
   CHECK(e->cmd.vk.record_result == VK_SUCCESS);
   CHECK(e->cmd.state.conditional_loop.active);
   CHECK((e->cmd.state.dirty & RADV_CMD_DIRTY(COMPUTE_PIPELINE)) != 0);

   /* Emit a marker NOP inside the loop body (simulating dispatch work). */
   {
      radeon_check_space(&e->ws.base, e->cs.b, 2);
      radeon_begin(&e->cs);
      radeon_emit(PKT3(PKT3_NOP, 0, 0));
      radeon_emit(0xCAFEBABEu);
      radeon_end();
   }

   VkDeviceAddress loop_va = 0, exit_va = 0;
   uint32_t loop_cdw = 0, exit_cdw = 0;
   radv_CmdEndConditionalLoopAMDGPU(cb, &loop_va, &loop_cdw, &exit_va, &exit_cdw);
   CHECK(e->cmd.vk.record_result == VK_SUCCESS);
   CHECK(!e->cmd.state.conditional_loop.active);
   CHECK(loop_va != 0 && (loop_va & 255u) == 0);
   CHECK(loop_cdw >= 16u && (loop_cdw & 7u) == 0);
   CHECK(exit_va != 0 && (exit_va & 255u) == 0 && exit_va != loop_va);
   CHECK(exit_cdw == 8u);

   /* Emit a post-loop marker and finalize stream. */
   {
      radeon_check_space(&e->ws.base, e->cs.b, 2);
      radeon_begin(&e->cs);
      radeon_emit(PKT3(PKT3_NOP, 0, 0));
      radeon_emit(0xDEADBEEFu);
      radeon_end();
   }
   CHECK(e->ws.base.cs_finalize(e->cs.b) == VK_SUCCESS);

   struct radv_winsys_cs *wcs = radv_winsys_cs(e->cs.b);
   CHECK(wcs->num_ib_buffers == 4u);
   CHECK(wcs->calls_ib2);
   CHECK(radv_winsys_cs_num_entry_ibs(wcs) == 1u);

   const uint32_t *c0 = (const uint32_t *)((struct test_bo *)wcs->ib_buffers[0].bo)->cpu;
   const uint32_t *c1 = (const uint32_t *)((struct test_bo *)wcs->ib_buffers[1].bo)->cpu;
   const uint32_t *c2 = (const uint32_t *)((struct test_bo *)wcs->ib_buffers[2].bo)->cpu;
   const uint32_t *c3 = (const uint32_t *)((struct test_bo *)wcs->ib_buffers[3].bo)->cpu;
   const uint32_t c0_dw = wcs->ib_buffers[0].cdw;
   const uint32_t c1_dw = wcs->ib_buffers[1].cdw;
   const uint32_t c2_dw = wcs->ib_buffers[2].cdw;
   const uint32_t c3_dw = wcs->ib_buffers[3].cdw;

   if (dump_pm4 && chain_ib && !cond_pred) {
      printf("\n=== PM4 Dump: %s %s ===\n", gfx_level == GFX10 ? "GFX10 (gfx1013)" : "GFX11 (gfx1103)",
             ip_type == AMD_IP_GFX ? "GFX ring" : "Compute MEC ring");
      dump_chunk("Chunk 0 (pre-loop)", c0, c0_dw, wcs->ib_buffers[0].va);
      dump_chunk("Chunk 1 (loop body)", c1, c1_dw, wcs->ib_buffers[1].va);
      dump_chunk("Chunk 2 (exit bridge)", c2, c2_dw, wcs->ib_buffers[2].va);
      dump_chunk("Chunk 3 (post-loop)", c3, c3_dw, wcs->ib_buffers[3].va);
   }

   /* Chunk 0: unpredicated WRITE_DATA seeding trailerVa -> CHAIN(exit_va, 8). */
   CHECK(!wcs->ib_buffers[0].chained_from_prev && wcs->ib_buffers[0].chains_out);
   int wd_pos = find_pkt3(c0, c0_dw, PKT3_WRITE_DATA, 0);
   CHECK(wd_pos >= 0);
   if (wd_pos >= 0) {
      CHECK(c0[wd_pos] == PKT3(PKT3_WRITE_DATA, 10, 0));
      CHECK((c0[wd_pos] & 1u) == 0u); /* Unpredicated even when SetPredication is active! */
      CHECK(c0[wd_pos + 1] == (S_371_DST_SEL(V_371_MEMORY) | S_371_WR_CONFIRM(1) | S_371_ENGINE_SEL(V_371_MICRO_ENGINE)));
      CHECK(c0[wd_pos + 2] == (uint32_t)trailer_va);
      CHECK(c0[wd_pos + 3] == (uint32_t)(trailer_va >> 32));
      CHECK(c0[wd_pos + 4] == PKT3(PKT3_NOP, 2, 0));
      CHECK(c0[wd_pos + 8] == PKT3(PKT3_INDIRECT_BUFFER, 2, 0));
      CHECK(c0[wd_pos + 9] == (uint32_t)exit_va);
      CHECK(c0[wd_pos + 10] == (uint32_t)(exit_va >> 32));
      CHECK(c0[wd_pos + 11] == (S_3F3_CHAIN(1) | S_3F3_VALID(1) | exit_cdw));
   }

   /* Chunk 0: ACQUIRE_MEM + PFP_SYNC_ME (GFX only) + trailing CHAIN(loop_va, loop_cdw). */
   const uint32_t expect_gcr = S_587_GL2_INV(1) | S_587_GL2_WB(1) | S_587_GLM_INV(1) | S_587_GLM_WB(1) |
                               S_587_GL1_INV(1) | S_587_GLV_INV(1) | S_587_GLK_INV(1);
   const uint32_t expect_eng = (ip_type == AMD_IP_GFX) ? S_581A_ENGINE_SEL(V_581A_PREFETCH_PARSER) : 0u;
   const uint32_t expect_sz_hi = (gfx_level >= GFX11 && ip_type == AMD_IP_GFX) ? 0xffffffu : 0xffu;

   int acq0 = find_pkt3(c0, c0_dw, PKT3_ACQUIRE_MEM, 0);
   CHECK(acq0 > wd_pos);
   if (acq0 >= 0) {
      CHECK(c0[acq0 + 1] == expect_eng);
      CHECK(c0[acq0 + 3] == expect_sz_hi);
      CHECK(c0[acq0 + 7] == expect_gcr);
   }
   int pfp0 = find_pkt3(c0, c0_dw, PKT3_PFP_SYNC_ME, 0);
   if (ip_type == AMD_IP_GFX)
      CHECK(pfp0 > acq0);
   else
      CHECK(pfp0 < 0);

   CHECK(c0[c0_dw - 4] == PKT3(PKT3_INDIRECT_BUFFER, 2, 0));
   CHECK(c0[c0_dw - 3] == (uint32_t)loop_va);
   CHECK(c0[c0_dw - 2] == (uint32_t)(loop_va >> 32));
   CHECK(c0[c0_dw - 1] == (S_3F3_CHAIN(1) | S_3F3_VALID(1) | loop_cdw));

   /* Chunk 1 (loop body): CS_PARTIAL_FLUSH + ACQUIRE_MEM + PFP_SYNC_ME (GFX only) + CHAIN(trailer_va, 8). */
   CHECK(wcs->ib_buffers[1].va == loop_va && c1_dw == loop_cdw);
   CHECK(wcs->ib_buffers[1].chained_from_prev && wcs->ib_buffers[1].chains_out);
   int ev1 = find_pkt3(c1, c1_dw, PKT3_EVENT_WRITE, 0);
   CHECK(ev1 >= 0 && c1[ev1 + 1] == (EVENT_TYPE(V_028A90_CS_PARTIAL_FLUSH) | EVENT_INDEX(4)));
   int acq1 = find_pkt3(c1, c1_dw, PKT3_ACQUIRE_MEM, 0);
   CHECK(acq1 > ev1);
   if (acq1 >= 0) {
      CHECK(c1[acq1 + 1] == expect_eng);
      CHECK(c1[acq1 + 3] == expect_sz_hi);
      CHECK(c1[acq1 + 7] == expect_gcr);
   }
   int pfp1 = find_pkt3(c1, c1_dw, PKT3_PFP_SYNC_ME, 0);
   if (ip_type == AMD_IP_GFX)
      CHECK(pfp1 > acq1);
   else
      CHECK(pfp1 < 0);

   CHECK(c1[c1_dw - 4] == PKT3(PKT3_INDIRECT_BUFFER, 2, 0));
   CHECK(c1[c1_dw - 3] == (uint32_t)trailer_va);
   CHECK(c1[c1_dw - 2] == (uint32_t)(trailer_va >> 32));
   CHECK(c1[c1_dw - 1] == (S_3F3_CHAIN(1) | S_3F3_VALID(1) | 8u));

   /* Chunk 2 (exit bridge): 8 dwords, NOP prefix + CHAIN(chunk3_va, chunk3_cdw). */
   CHECK(wcs->ib_buffers[2].va == exit_va && c2_dw == 8u);
   CHECK(wcs->ib_buffers[2].chained_from_prev && wcs->ib_buffers[2].chains_out);
   CHECK(c2[0] == PKT3(PKT3_NOP, 2, 0));
   CHECK(c2[4] == PKT3(PKT3_INDIRECT_BUFFER, 2, 0));
   CHECK(c2[5] == (uint32_t)wcs->ib_buffers[3].va);
   CHECK(c2[6] == (uint32_t)(wcs->ib_buffers[3].va >> 32));
   CHECK(c2[7] == (S_3F3_CHAIN(1) | S_3F3_VALID(1) | c3_dw));

   /* Chunk 3 (post-loop): chained_from_prev=true, chains_out=false. */
   CHECK(wcs->ib_buffers[3].chained_from_prev && !wcs->ib_buffers[3].chains_out);
   CHECK(c3[1] == 0xDEADBEEFu);

   destroy_env(e);
}

static void
test_loop_cs_grow_and_small_trailer(void)
{
   /* 1. Large loop body triggering cs_grow under chain_ib=false. */
   struct test_env *e = create_env(GFX10, AMD_IP_GFX, false);
   CHECK(e != NULL);
   const uint64_t trailer_va = 0x300001000ull;
   VkCommandBuffer cb = radv_cmd_buffer_to_handle(&e->cmd);
   radv_CmdBeginConditionalLoopAMDGPU(cb, trailer_va, 32u);
   CHECK(e->cmd.vk.record_result == VK_SUCCESS);

   /* Force cs_grow inside the loop body. */
   e->ws.base.cs_grow(e->cs.b, 64);

   VkDeviceAddress loop_va = 0, exit_va = 0;
   uint32_t loop_cdw = 0, exit_cdw = 0;
   radv_CmdEndConditionalLoopAMDGPU(cb, &loop_va, &loop_cdw, &exit_va, &exit_cdw);
   CHECK(e->cmd.vk.record_result == VK_SUCCESS);
   CHECK(e->ws.base.cs_finalize(e->cs.b) == VK_SUCCESS);

   struct radv_winsys_cs *wcs = radv_winsys_cs(e->cs.b);
   CHECK(wcs->num_ib_buffers == 5u);
   CHECK(radv_winsys_cs_num_entry_ibs(wcs) == 1u);
   CHECK(wcs->ib_buffers[1].va == loop_va && wcs->ib_buffers[1].cdw == loop_cdw);
   CHECK(wcs->ib_buffers[1].chains_out && wcs->ib_buffers[2].chained_from_prev);
   const uint32_t *c1a = (const uint32_t *)((struct test_bo *)wcs->ib_buffers[1].bo)->cpu;
   const uint32_t *c1b = (const uint32_t *)((struct test_bo *)wcs->ib_buffers[2].bo)->cpu;
   CHECK(c1a[loop_cdw - 3] == (uint32_t)wcs->ib_buffers[2].va);
   CHECK(c1a[loop_cdw - 1] == (S_3F3_CHAIN(1) | S_3F3_VALID(1) | wcs->ib_buffers[2].cdw));
   CHECK(c1b[wcs->ib_buffers[2].cdw - 3] == (uint32_t)trailer_va);
   destroy_env(e);

   /* 2. 16-byte trailer fallback (maxTrailerBytes == 16 -> trailer_cdw == 4). */
   struct test_env *e16 = create_env(GFX11, AMD_IP_COMPUTE, true);
   CHECK(e16 != NULL);
   cb = radv_cmd_buffer_to_handle(&e16->cmd);
   radv_CmdBeginConditionalLoopAMDGPU(cb, trailer_va, 16u);
   radv_CmdEndConditionalLoopAMDGPU(cb, &loop_va, &loop_cdw, &exit_va, &exit_cdw);
   CHECK(e16->cmd.vk.record_result == VK_SUCCESS);
   CHECK(e16->ws.base.cs_finalize(e16->cs.b) == VK_SUCCESS);
   wcs = radv_winsys_cs(e16->cs.b);
   const uint32_t *c1 = (const uint32_t *)((struct test_bo *)wcs->ib_buffers[1].bo)->cpu;
   CHECK(c1[loop_cdw - 1] == (S_3F3_CHAIN(1) | S_3F3_VALID(1) | 4u));
   destroy_env(e16);
}

static void
test_validation_errors(void)
{
   /* trailerVa == 0 */
   struct test_env *e = create_env(GFX10, AMD_IP_GFX, true);
   radv_CmdBeginConditionalLoopAMDGPU(radv_cmd_buffer_to_handle(&e->cmd), 0, 32u);
   CHECK(e->cmd.vk.record_result != VK_SUCCESS);
   destroy_env(e);

   /* unaligned trailerVa */
   e = create_env(GFX10, AMD_IP_GFX, true);
   radv_CmdBeginConditionalLoopAMDGPU(radv_cmd_buffer_to_handle(&e->cmd), 0x1002ull, 32u);
   CHECK(e->cmd.vk.record_result != VK_SUCCESS);
   destroy_env(e);

   /* maxTrailerBytes < 16 */
   e = create_env(GFX10, AMD_IP_GFX, true);
   radv_CmdBeginConditionalLoopAMDGPU(radv_cmd_buffer_to_handle(&e->cmd), 0x1000ull, 12u);
   CHECK(e->cmd.vk.record_result != VK_SUCCESS);
   destroy_env(e);

   /* End without Begin */
   e = create_env(GFX10, AMD_IP_GFX, true);
   VkDeviceAddress va = 1;
   uint32_t cdw = 1;
   radv_CmdEndConditionalLoopAMDGPU(radv_cmd_buffer_to_handle(&e->cmd), &va, &cdw, &va, &cdw);
   CHECK(e->cmd.vk.record_result != VK_SUCCESS && va == 0 && cdw == 0);
   destroy_env(e);

   /* Nested Begin */
   e = create_env(GFX10, AMD_IP_GFX, true);
   radv_CmdBeginConditionalLoopAMDGPU(radv_cmd_buffer_to_handle(&e->cmd), 0x1000ull, 32u);
   CHECK(e->cmd.vk.record_result == VK_SUCCESS);
   radv_CmdBeginConditionalLoopAMDGPU(radv_cmd_buffer_to_handle(&e->cmd), 0x2000ull, 32u);
   CHECK(e->cmd.vk.record_result != VK_SUCCESS);
   destroy_env(e);

   /* Secondary command buffer rejected */
   e = create_env(GFX10, AMD_IP_GFX, true);
   e->cmd.vk.level = VK_COMMAND_BUFFER_LEVEL_SECONDARY;
   radv_CmdBeginConditionalLoopAMDGPU(radv_cmd_buffer_to_handle(&e->cmd), 0x1000ull, 32u);
   CHECK(e->cmd.vk.record_result != VK_SUCCESS);
   destroy_env(e);

   /* Inside render pass rejected */
   e = create_env(GFX10, AMD_IP_GFX, true);
   e->cmd.state.render.active = true;
   radv_CmdBeginConditionalLoopAMDGPU(radv_cmd_buffer_to_handle(&e->cmd), 0x1000ull, 32u);
   CHECK(e->cmd.vk.record_result != VK_SUCCESS);
   destroy_env(e);

   /* GFX9 rejected */
   e = create_env(GFX9, AMD_IP_GFX, true);
   radv_CmdBeginConditionalLoopAMDGPU(radv_cmd_buffer_to_handle(&e->cmd), 0x1000ull, 32u);
   CHECK(e->cmd.vk.record_result != VK_SUCCESS);
   destroy_env(e);
}

int
main(int argc, char **argv)
{
   for (int i = 1; i < argc; i++) {
      if (!strcmp(argv[i], "--dump"))
         dump_pm4 = true;
   }

   test_extension_and_procs();

   const enum amd_gfx_level gens[2] = {GFX10, GFX11};
   const enum amd_ip_type ips[2] = {AMD_IP_GFX, AMD_IP_COMPUTE};
   for (unsigned g = 0; g < 2; g++) {
      for (unsigned ip = 0; ip < 2; ip++) {
         test_loop_packets(gens[g], ips[ip], true, false);
         test_loop_packets(gens[g], ips[ip], false, false);
         test_loop_packets(gens[g], ips[ip], true, true);
      }
   }

   test_loop_cs_grow_and_small_trailer();
   test_validation_errors();

   printf("radv_wddm2_conditional_loop_test: %u checks, %u failures\n", checks, failures);
   return failures ? 1 : 0;
}
