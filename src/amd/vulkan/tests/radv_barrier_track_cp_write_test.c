/* Copyright (c) 2026 D-Ogi */
/* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 */
/*
 * Copyright 2026 amdgpu-wddm contributors
 *
 * Host unit tests for BD-588 (radv_barrier_track xfer_l2_inv coherency for non-L2 CP writes):
 *   1. radv_update_memory_cp (< 1024 B, e.g. DXVK 4-byte UAV counter) under radv_barrier_track
 *      emits a pre-write L2 WB+INV packet strictly BEFORE PKT3_WRITE_DATA, marks state.xfer_l2_inv,
 *      and causes the next barrier without an image (TRANSFER_WRITE, MEMORY_WRITE,
 *      VkBufferMemoryBarrier2, ACCELERATION_STRUCTURE_WRITE, MICROMAP_WRITE, SHADER_WRITE) to emit
 *      AC_BARRIER_INV_L2.
 *   2. After that barrier flushes L2, xfer_l2_inv clears and a subsequent pure buffer barrier
 *      without another non-L2 CP write still skips AC_BARRIER_INV_L2 (preserving BC250_BARRIER_TRACK).
 *   3. radv_EndCommandBuffer after radv_update_memory_cp flushes L2 with ZERO spurious EOP drain
 *      (no RELEASE_MEM / WAIT_ON_EOP_TS), whereas radv_EndCommandBuffer after an EOP marker flushes
 *      BOTH EOP (RELEASE_MEM) and L2 WB+INV.
 *   4. radv_CmdWriteMarkerToMemoryAMD (TOP_OF_PIPE COPY_DATA_DST_MEM, BOTTOM_OF_PIPE EOP_DST_SEL_MEM,
 *      and RADV_QUEUE_TRANSFER SDMA early return): pre-write L2 WB+INV precedes the marker packet;
 *      a non-EOP AC_BARRIER_INV_L2 flush while xfer_eop_pending is still set does NOT prematurely
 *      clear xfer_l2_inv; compute-queue HOST_BIT barrier still waits for EOP (SHOULD-FIX-2).
 *   5. radv_bc250_cmd_write_rtas_tools_visualization_size emits pre-write L2 WB+INV strictly before
 *      PKT3_COPY_DATA and sets xfer_l2_inv.
 *   6. radv_CmdExecuteCommands flushes primary xfer_l2_inv (and xfer_eop_pending) before executing
 *      secondaries BOTH outside and inside an active render pass.
 *   7. MEC compute queue (is_mec = true) tracks xfer_l2_inv identically.
 *   8. GFX11/GFX11_5 PWS deferred acquire (PRE_DEPTH) vs ME/PFP, non-EOP L2 invalidation,
 *      steady-state buffer barrier skip, and compute queue tracking.
 *   9. Negative controls: barrier_track = false, tcc_rb_non_coherent = true, and GFX12 keep
 *      radv_barrier_track() == false and do not inject extra pre-write L2 flushes.
 */
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ac_gpu_info.h"
#include "amdgfxregs.h"
#include "meta/radv_meta.h"
#include "radv_cmd_buffer.h"
#include "radv_device.h"
#include "radv_entrypoints.h"
#include "radv_physical_device.h"
#include "radv_radeon_winsys.h"
#include "sid.h"
#include "vk_acceleration_structure.h"

extern VKAPI_ATTR void VKAPI_CALL
radv_bc250_cmd_write_rtas_tools_visualization_size(VkCommandBuffer commandBuffer,
                                                   VkAccelerationStructureKHR accelerationStructure,
                                                   VkDeviceAddress dstAddress);

static unsigned checks, failures;

#define CHECK(cond)                                                                                \
   do {                                                                                            \
      checks++;                                                                                    \
      if (!(cond)) {                                                                               \
         failures++;                                                                               \
         fprintf(stderr, "FAIL %s:%u: %s\n", __func__, __LINE__, #cond);                           \
      }                                                                                            \
   } while (0)

struct test_cs {
   struct ac_cmdbuf base;
   uint32_t words[4096];
};

static void
test_cs_grow(struct ac_cmdbuf *cs, size_t min_size)
{
   (void)cs;
   (void)min_size;
}

static VkResult
test_cs_finalize(struct ac_cmdbuf *cs)
{
   (void)cs;
   return VK_SUCCESS;
}

static void
test_cs_add_buffer(struct ac_cmdbuf *cs, struct radeon_winsys_bo *bo)
{
   (void)cs;
   (void)bo;
}

static void
test_cs_execute_secondary(struct ac_cmdbuf *parent, struct ac_cmdbuf *child, bool allow_ib2)
{
   (void)parent;
   (void)child;
   (void)allow_ib2;
}

static void
test_cs_set_last_cp_dma_header(struct ac_cmdbuf *cs, uint32_t *header)
{
   (void)cs;
   (void)header;
}

struct test_harness {
   struct radv_instance instance;
   struct radv_physical_device pdev;
   struct radv_device device;
   struct radeon_winsys ws;
   struct radv_cmd_buffer cmd;
   struct radv_cmd_stream cs_stream;
   struct test_cs cs;
};

static void
reset_cs(struct test_harness *h)
{
   memset(&h->cs, 0, sizeof(h->cs));
   h->cs.base.buf = h->cs.words;
   h->cs.base.cdw = 0;
   h->cs.base.max_dw = ARRAY_SIZE(h->cs.words);
   h->cs_stream.b = &h->cs.base;
   h->cs_stream.hw_ip = h->cmd.qf == RADV_QUEUE_COMPUTE ? AMD_IP_COMPUTE : AMD_IP_GFX;
   h->cmd.cs = &h->cs_stream;
   h->cmd.state.rgp_flush_bits = 0;
   h->cmd.state.flush_bits = 0;
}

static void
init_harness(struct test_harness *h, enum amd_gfx_level gfx_level, bool barrier_track,
             enum radv_queue_family qf)
{
   memset(h, 0, sizeof(*h));

   h->ws.barrier_track = barrier_track;
   h->ws.cs_grow = test_cs_grow;
   h->ws.cs_finalize = test_cs_finalize;
   h->ws.cs_add_buffer = test_cs_add_buffer;
   h->ws.cs_execute_secondary = test_cs_execute_secondary;
   h->ws.cs_set_last_cp_dma_header = test_cs_set_last_cp_dma_header;

   h->pdev.vk.instance = &h->instance.vk;
   h->pdev.ws = &h->ws;
   h->pdev.info.gfx_level = gfx_level;
   h->pdev.info.tcc_rb_non_coherent = false;
   h->pdev.info.has_cp_dma_unaligned_copy_perf_issue = false;

   h->device.vk.physical = &h->pdev.vk;
   h->device.ws = &h->ws;

   h->cmd.vk.base.device = &h->device.vk;
   h->cmd.vk.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
   h->cmd.qf = qf;
   h->cmd.is_mec = (qf == RADV_QUEUE_COMPUTE);
   h->cmd.eop_fence_va = 0x10000000ULL;
   h->cmd.eop_fence_idx = 0;

   /* Replicate radv_BeginCommandBuffer's initial radv_barrier_track state. */
   h->cmd.state.xfer_cb_inv = true;
   h->cmd.state.xfer_db_inv = true;
   h->cmd.state.xfer_eop_pending = false;
   h->cmd.state.xfer_l2_inv = false;

   reset_cs(h);
}

static void
emit_memory_barrier(struct test_harness *h, VkPipelineStageFlags2 src_stage,
                    VkAccessFlags2 src_access, VkPipelineStageFlags2 dst_stage,
                    VkAccessFlags2 dst_access)
{
   const VkMemoryBarrier2 mb = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = src_stage,
      .srcAccessMask = src_access,
      .dstStageMask = dst_stage,
      .dstAccessMask = dst_access,
   };
   const VkDependencyInfo dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &mb,
   };
   radv_CmdPipelineBarrier2(radv_cmd_buffer_to_handle(&h->cmd), &dep);
}

static void
emit_transfer_memory_barrier(struct test_harness *h)
{
   emit_memory_barrier(h, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                       VK_PIPELINE_STAGE_2_COPY_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                       VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_SHADER_READ_BIT);
}

/* Properly framed PM4 Type-3 packet scanner (advances by PKT_COUNT_G(hdr) + 2 so payload
 * dwords cannot trigger false positives). Returns packet dword offset or -1 if absent. */
static int
cs_find_pkt(const struct test_harness *h, uint32_t start_dw, uint32_t opcode,
            int expected_dst_sel, bool require_gl2_wb_inv)
{
   uint32_t i = start_dw;
   while (i < h->cs.base.cdw) {
      const uint32_t hdr = h->cs.words[i];
      if (PKT_TYPE_G(hdr) != 3u)
         return -1;
      const uint32_t count = PKT_COUNT_G(hdr);
      const uint32_t pkt_len = count + 2u;
      if (i + pkt_len > h->cs.base.cdw)
         return -1;

      const uint32_t op = PKT3_IT_OPCODE_G(hdr);
      if (op == opcode) {
         if (opcode == PKT3_WRITE_DATA) {
            if (expected_dst_sel < 0 ||
                (pkt_len >= 4u && G_371_DST_SEL(h->cs.words[i + 1]) == (uint32_t)expected_dst_sel))
               return (int)i;
         } else if (opcode == PKT3_ACQUIRE_MEM) {
            /* GFX10 ACQUIRE_MEM has count == 6 (8 dwords total); GCR_CNTL is at dword +7. */
            if (!require_gl2_wb_inv)
               return (int)i;
            if (count == 6u) {
               const uint32_t gcr = h->cs.words[i + 7];
               if ((gcr & S_587_GL2_INV(1)) && (gcr & S_587_GL2_WB(1)))
                  return (int)i;
            }
         } else if (opcode == PKT3_RELEASE_MEM) {
            /* GFX10 RELEASE_MEM has count == 6 (8 dwords total); event/GCR is at dword +1. */
            if (!require_gl2_wb_inv)
               return (int)i;
            if (count == 6u && G_491_GL2_INV(h->cs.words[i + 1]) && G_491_GL2_WB(h->cs.words[i + 1]))
               return (int)i;
         } else if (opcode == PKT3_COPY_DATA) {
            if (expected_dst_sel < 0 ||
                (pkt_len >= 6u && ((h->cs.words[i + 1] >> 8) & 0xfu) == (uint32_t)expected_dst_sel))
               return (int)i;
         } else {
            return (int)i;
         }
      }
      i += pkt_len;
   }
   return -1;
}

static int
cs_find_gl2_wb_inv(const struct test_harness *h, uint32_t start_dw)
{
   int acq = cs_find_pkt(h, start_dw, PKT3_ACQUIRE_MEM, -1, true);
   int rel = cs_find_pkt(h, start_dw, PKT3_RELEASE_MEM, -1, true);
   if (acq >= 0 && (rel < 0 || acq < rel))
      return acq;
   return rel;
}

static void
test_update_memory_cp_and_barriers(void)
{
   struct test_harness h;
   init_harness(&h, GFX10, true, RADV_QUEUE_GENERAL);

   CHECK(radv_barrier_track(&h.device));
   CHECK(!h.cmd.state.xfer_l2_inv);
   CHECK(!h.cmd.state.xfer_eop_pending);

   /* 1. 4-byte UAV counter update (DXVK CopyStructureCount path) on GFX queue. */
   const uint32_t dw0 = h.cs.base.cdw;
   const uint32_t counter_val = 1u;
   radv_update_memory_cp(&h.cmd, 0x20000000ULL, &counter_val, sizeof(counter_val));

   /* Pre-write GL2 WB+INV must precede PKT3_WRITE_DATA(V_371_MEM_GRBM) in the PM4 stream. */
   const int l2_pos = cs_find_gl2_wb_inv(&h, dw0);
   const int wd_pos = cs_find_pkt(&h, dw0, PKT3_WRITE_DATA, V_371_MEM_GRBM, false);
   CHECK(l2_pos >= 0);
   CHECK(wd_pos > l2_pos);
   CHECK(h.cmd.state.xfer_l2_inv);

   /* 2. Subsequent TRANSFER_WRITE -> TRANSFER_READ memory barrier must request AC_BARRIER_INV_L2. */
   h.cmd.state.rgp_flush_bits = 0;
   emit_transfer_memory_barrier(&h);
   CHECK((h.cmd.state.flush_bits & AC_BARRIER_INV_L2) != 0);

   /* Emitting the barrier flush clears xfer_l2_inv (xfer_eop_pending is false). */
   radv_emit_cache_flush(&h.cmd, false);
   CHECK((h.cmd.state.rgp_flush_bits & AC_RGP_FLUSH_INVAL_L2) != 0);
   CHECK(!h.cmd.state.xfer_l2_inv);

   /* 3. Negative control: pure CP_DMA/compute transfer barrier skips AC_BARRIER_INV_L2. */
   h.cmd.state.flush_bits = 0;
   emit_transfer_memory_barrier(&h);
   CHECK((h.cmd.state.flush_bits & AC_BARRIER_INV_L2) == 0);

   /* 4. Non-transfer write barriers (AS build, micromap build, shader write, memory write,
    *    buffer barrier) must also emit AC_BARRIER_INV_L2 after radv_update_memory_cp (BLOCKER-2). */
   radv_update_memory_cp(&h.cmd, 0x20000010ULL, &counter_val, sizeof(counter_val));
   h.cmd.state.flush_bits = 0;
   emit_memory_barrier(&h, VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                       VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
                       VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR,
                       VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR);
   CHECK((h.cmd.state.flush_bits & AC_BARRIER_INV_L2) != 0);
   radv_emit_cache_flush(&h.cmd, false);
   CHECK(!h.cmd.state.xfer_l2_inv);

   radv_update_memory_cp(&h.cmd, 0x20000020ULL, &counter_val, sizeof(counter_val));
   h.cmd.state.flush_bits = 0;
   emit_memory_barrier(&h, VK_PIPELINE_STAGE_2_MICROMAP_BUILD_BIT_EXT,
                       VK_ACCESS_2_MICROMAP_WRITE_BIT_EXT,
                       VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                       VK_ACCESS_2_MICROMAP_READ_BIT_EXT);
   CHECK((h.cmd.state.flush_bits & AC_BARRIER_INV_L2) != 0);
   radv_emit_cache_flush(&h.cmd, false);
   CHECK(!h.cmd.state.xfer_l2_inv);

   radv_update_memory_cp(&h.cmd, 0x20000030ULL, &counter_val, sizeof(counter_val));
   h.cmd.state.flush_bits = 0;
   emit_memory_barrier(&h, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_WRITE_BIT,
                       VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_READ_BIT);
   CHECK((h.cmd.state.flush_bits & AC_BARRIER_INV_L2) != 0);
   radv_emit_cache_flush(&h.cmd, false);
   CHECK(!h.cmd.state.xfer_l2_inv);

   radv_update_memory_cp(&h.cmd, 0x20000040ULL, &counter_val, sizeof(counter_val));
   h.cmd.state.flush_bits = 0;
   emit_memory_barrier(&h, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT,
                       VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_READ_BIT);
   CHECK((h.cmd.state.flush_bits & AC_BARRIER_INV_L2) != 0);
   radv_emit_cache_flush(&h.cmd, false);
   CHECK(!h.cmd.state.xfer_l2_inv);

   radv_update_memory_cp(&h.cmd, 0x20000050ULL, &counter_val, sizeof(counter_val));
   h.cmd.state.flush_bits = 0;
   const VkBufferMemoryBarrier2 bmb = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
      .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
      .dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT,
   };
   const VkDependencyInfo bdep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .bufferMemoryBarrierCount = 1,
      .pBufferMemoryBarriers = &bmb,
   };
   radv_CmdPipelineBarrier2(radv_cmd_buffer_to_handle(&h.cmd), &bdep);
   CHECK((h.cmd.state.flush_bits & AC_BARRIER_INV_L2) != 0);
   radv_emit_cache_flush(&h.cmd, false);
   CHECK(!h.cmd.state.xfer_l2_inv);
}

static void
test_end_cmd_buffer_cp_write_vs_eop_marker(void)
{
   /* A. DXVK InitBuffer: radv_update_memory_cp -> vkEndCommandBuffer with NO EOP marker
    *    must emit ACQUIRE_MEM(GL2_INV|GL2_WB) and NO spurious RELEASE_MEM / WAIT_ON_EOP_TS. */
   struct test_harness h;
   init_harness(&h, GFX10, true, RADV_QUEUE_GENERAL);

   const uint32_t counter_val = 7u;
   radv_update_memory_cp(&h.cmd, 0x20000100ULL, &counter_val, sizeof(counter_val));
   CHECK(h.cmd.state.xfer_l2_inv);
   CHECK(!h.cmd.state.xfer_eop_pending);

   const uint32_t dw_end = h.cs.base.cdw;
   h.cmd.state.rgp_flush_bits = 0;
   CHECK(radv_EndCommandBuffer(radv_cmd_buffer_to_handle(&h.cmd)) == VK_SUCCESS);
   CHECK(cs_find_pkt(&h, dw_end, PKT3_ACQUIRE_MEM, -1, true) >= 0);
   CHECK(cs_find_pkt(&h, dw_end, PKT3_RELEASE_MEM, -1, false) < 0);
   CHECK((h.cmd.state.rgp_flush_bits & AC_RGP_FLUSH_WAIT_ON_EOP_TS) == 0);
   CHECK(!h.cmd.state.xfer_l2_inv);

   /* B. EOP marker -> vkEndCommandBuffer must emit RELEASE_MEM(GL2_INV|GL2_WB) + WAIT_ON_EOP_TS. */
   struct test_harness h_eop;
   init_harness(&h_eop, GFX10, true, RADV_QUEUE_GENERAL);
   const VkMemoryMarkerInfoAMD eop_info = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_MARKER_INFO_AMD,
      .stage = VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT,
      .dstRange = { .address = 0x30000004ULL, .size = 4u },
      .marker = 0xdeadbeefu,
   };
   radv_CmdWriteMarkerToMemoryAMD(radv_cmd_buffer_to_handle(&h_eop.cmd), &eop_info);
   CHECK(h_eop.cmd.state.xfer_eop_pending);
   CHECK(h_eop.cmd.state.xfer_l2_inv);

   const uint32_t dw_eop_end = h_eop.cs.base.cdw;
   h_eop.cmd.state.rgp_flush_bits = 0;
   CHECK(radv_EndCommandBuffer(radv_cmd_buffer_to_handle(&h_eop.cmd)) == VK_SUCCESS);
   CHECK(cs_find_pkt(&h_eop, dw_eop_end, PKT3_RELEASE_MEM, -1, true) >= 0);
   CHECK((h_eop.cmd.state.rgp_flush_bits & AC_RGP_FLUSH_WAIT_ON_EOP_TS) != 0);
   CHECK(!h_eop.cmd.state.xfer_eop_pending);
   CHECK(!h_eop.cmd.state.xfer_l2_inv);
}

static void
test_marker_eop_compute_host_and_sdma(void)
{
   struct test_harness h;
   init_harness(&h, GFX10, true, RADV_QUEUE_GENERAL);

   /* TOP_OF_PIPE marker (COPY_DATA_DST_MEM): pre-write GL2 WB+INV strictly before COPY_DATA. */
   const uint32_t dw0 = h.cs.base.cdw;
   const VkMemoryMarkerInfoAMD top_info = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_MARKER_INFO_AMD,
      .stage = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
      .dstRange = { .address = 0x30000000ULL, .size = 4u },
      .marker = 0x12345678u,
   };
   radv_CmdWriteMarkerToMemoryAMD(radv_cmd_buffer_to_handle(&h.cmd), &top_info);
   const int top_l2 = cs_find_gl2_wb_inv(&h, dw0);
   const int top_cp = cs_find_pkt(&h, dw0, PKT3_COPY_DATA, COPY_DATA_DST_MEM, false);
   CHECK(top_l2 >= 0);
   CHECK(top_cp > top_l2);
   CHECK(h.cmd.state.xfer_l2_inv);
   CHECK(!h.cmd.state.xfer_eop_pending);

   emit_transfer_memory_barrier(&h);
   CHECK((h.cmd.state.flush_bits & AC_BARRIER_INV_L2) != 0);
   radv_emit_cache_flush(&h.cmd, false);
   CHECK(!h.cmd.state.xfer_l2_inv);

   /* EOP marker (EOP_DST_SEL_MEM): pre-write GL2 WB+INV strictly before RELEASE_MEM. */
   const uint32_t dw1 = h.cs.base.cdw;
   const VkMemoryMarkerInfoAMD eop_info = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_MARKER_INFO_AMD,
      .stage = VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT,
      .dstRange = { .address = 0x30000004ULL, .size = 4u },
      .marker = 0xdeadbeefu,
   };
   radv_CmdWriteMarkerToMemoryAMD(radv_cmd_buffer_to_handle(&h.cmd), &eop_info);
   const int eop_l2 = cs_find_gl2_wb_inv(&h, dw1);
   const int eop_rel = cs_find_pkt(&h, dw1, PKT3_RELEASE_MEM, -1, false);
   CHECK(eop_l2 >= 0);
   CHECK(eop_rel > eop_l2);
   CHECK(h.cmd.state.xfer_eop_pending);
   CHECK(h.cmd.state.xfer_l2_inv);

   /* Non-EOP AC_BARRIER_INV_L2 flush while EOP marker is in flight must NOT clear xfer_l2_inv. */
   h.cmd.state.flush_bits = AC_BARRIER_INV_L2;
   radv_emit_cache_flush(&h.cmd, false);
   CHECK(h.cmd.state.xfer_eop_pending);
   CHECK(h.cmd.state.xfer_l2_inv);

   /* Barrier emits both SYNC_BOTTOM_OF_PIPE and INV_L2, clearing both on flush. */
   emit_transfer_memory_barrier(&h);
   CHECK((h.cmd.state.flush_bits & AC_BARRIER_SYNC_BOTTOM_OF_PIPE) != 0);
   CHECK((h.cmd.state.flush_bits & AC_BARRIER_INV_L2) != 0);
   radv_emit_cache_flush(&h.cmd, false);
   CHECK(!h.cmd.state.xfer_eop_pending);
   CHECK(!h.cmd.state.xfer_l2_inv);

   /* Compute queue EOP marker + HOST_BIT barrier (tracked == false) must still sync EOP (SHOULD-FIX-2). */
   struct test_harness hc;
   init_harness(&hc, GFX10, true, RADV_QUEUE_COMPUTE);
   radv_CmdWriteMarkerToMemoryAMD(radv_cmd_buffer_to_handle(&hc.cmd), &eop_info);
   CHECK(hc.cmd.state.xfer_eop_pending);
   emit_memory_barrier(&hc, VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                       VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_READ_BIT);
   CHECK((hc.cmd.state.flush_bits & AC_BARRIER_SYNC_BOTTOM_OF_PIPE) != 0);
   CHECK((hc.cmd.state.flush_bits & AC_BARRIER_INV_L2) != 0);

   /* RADV_QUEUE_TRANSFER (SDMA): early return must not set xfer_l2_inv or emit GFX flushes. */
   struct test_harness ht;
   init_harness(&ht, GFX10, true, RADV_QUEUE_TRANSFER);
   ht.cs_stream.hw_ip = AMD_IP_SDMA;
   radv_CmdWriteMarkerToMemoryAMD(radv_cmd_buffer_to_handle(&ht.cmd), &eop_info);
   CHECK(!ht.cmd.state.xfer_l2_inv);
   CHECK(!ht.cmd.state.xfer_eop_pending);
   CHECK(ht.cmd.state.rgp_flush_bits == 0);
}

static void
test_rtas_tools_visualization_size_cp_write(void)
{
   struct test_harness h;
   init_harness(&h, GFX10, true, RADV_QUEUE_GENERAL);

   struct vk_acceleration_structure fake_as;
   memset(&fake_as, 0, sizeof(fake_as));
   fake_as.buffer = VK_NULL_HANDLE;
   fake_as.offset = 0;

   const uint32_t dw0 = h.cs.base.cdw;
   radv_bc250_cmd_write_rtas_tools_visualization_size(
      radv_cmd_buffer_to_handle(&h.cmd), vk_acceleration_structure_to_handle(&fake_as),
      0x40000000ULL);

   const int l2_pos = cs_find_gl2_wb_inv(&h, dw0);
   const int cp_pos = cs_find_pkt(&h, dw0, PKT3_COPY_DATA, COPY_DATA_DST_MEM, false);
   CHECK(l2_pos >= 0);
   CHECK(cp_pos > l2_pos);
   CHECK(h.cmd.state.xfer_l2_inv);
}

static void
test_execute_commands_boundary_outside_and_inside_rp(void)
{
   struct test_harness primary_h, secondary_h;
   init_harness(&primary_h, GFX10, true, RADV_QUEUE_GENERAL);
   init_harness(&secondary_h, GFX10, true, RADV_QUEUE_GENERAL);
   secondary_h.cmd.vk.level = VK_COMMAND_BUFFER_LEVEL_SECONDARY;
   secondary_h.cmd.vk.base.device = &primary_h.device.vk;
   VkCommandBuffer sec_handle = radv_cmd_buffer_to_handle(&secondary_h.cmd);

   /* 1. Outside render pass: primary with xfer_l2_inv flushes L2 before executing secondary
    *    without spurious EOP drain. */
   const uint32_t v = 42u;
   radv_update_memory_cp(&primary_h.cmd, 0x20000200ULL, &v, sizeof(v));
   CHECK(primary_h.cmd.state.xfer_l2_inv);
   const uint32_t dw_out = primary_h.cs.base.cdw;
   radv_CmdExecuteCommands(radv_cmd_buffer_to_handle(&primary_h.cmd), 1, &sec_handle);
   CHECK(cs_find_pkt(&primary_h, dw_out, PKT3_ACQUIRE_MEM, -1, true) >= 0);
   CHECK(cs_find_pkt(&primary_h, dw_out, PKT3_RELEASE_MEM, -1, false) < 0);
   CHECK(!primary_h.cmd.state.xfer_l2_inv);
   CHECK(!primary_h.cmd.state.xfer_eop_pending);

   /* 2. Inside active render pass: primary with xfer_l2_inv + xfer_eop_pending MUST still flush
    *    before executing secondary because secondaries start with xfer_l2_inv == false (BLOCKER-1). */
   primary_h.cmd.state.render.active = true;
   const VkMemoryMarkerInfoAMD eop_info = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_MARKER_INFO_AMD,
      .stage = VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT,
      .dstRange = { .address = 0x30000010ULL, .size = 4u },
      .marker = 0x55aa55aau,
   };
   radv_CmdWriteMarkerToMemoryAMD(radv_cmd_buffer_to_handle(&primary_h.cmd), &eop_info);
   CHECK(primary_h.cmd.state.xfer_l2_inv);
   CHECK(primary_h.cmd.state.xfer_eop_pending);
   const uint32_t dw_in_rp = primary_h.cs.base.cdw;
   radv_CmdExecuteCommands(radv_cmd_buffer_to_handle(&primary_h.cmd), 1, &sec_handle);
   CHECK(cs_find_pkt(&primary_h, dw_in_rp, PKT3_RELEASE_MEM, -1, true) >= 0);
   CHECK(!primary_h.cmd.state.xfer_l2_inv);
   CHECK(!primary_h.cmd.state.xfer_eop_pending);
}

static void
test_mec_compute_queue(void)
{
   struct test_harness h;
   init_harness(&h, GFX10, true, RADV_QUEUE_COMPUTE);

   const uint32_t dw0 = h.cs.base.cdw;
   const uint32_t v = 99u;
   radv_update_memory_cp(&h.cmd, 0x20000300ULL, &v, sizeof(v));
   const int l2_pos = cs_find_gl2_wb_inv(&h, dw0);
   const int wd_pos = cs_find_pkt(&h, dw0, PKT3_WRITE_DATA, V_371_MEMORY, false);
   CHECK(l2_pos >= 0);
   CHECK(wd_pos > l2_pos);
   CHECK(h.cmd.state.xfer_l2_inv);

   emit_transfer_memory_barrier(&h);
   CHECK((h.cmd.state.flush_bits & AC_BARRIER_INV_L2) != 0);
}

static void
test_gfx11_pws_deferred_and_barrier_track(void)
{
   /* 1. GFX11 and GFX11_5 enable radv_barrier_track when coherent. */
   struct test_harness h11, h115;
   init_harness(&h11, GFX11, true, RADV_QUEUE_GENERAL);
   init_harness(&h115, GFX11_5, true, RADV_QUEUE_GENERAL);
   CHECK(radv_barrier_track(&h11.device));
   CHECK(radv_barrier_track(&h115.device));

   /* 2. PWS deferred acquire (PRE_DEPTH) with EOP flush MUST keep all 5 tracking flags set
    *    so later ME/VS/CS/CP-DMA barriers or vkEndCommandBuffer still drain synchronously at ME. */
   h11.cmd.state.xfer_cb_inv = true;
   h11.cmd.state.xfer_db_inv = true;
   h11.cmd.state.rb_misaligned_dirty = true;
   h11.cmd.state.xfer_eop_pending = true;
   h11.cmd.state.xfer_l2_inv = true;
   h11.cmd.state.flush_bits = AC_BARRIER_SYNC_AND_INV_CB | AC_BARRIER_SYNC_AND_INV_CB_META |
                              AC_BARRIER_SYNC_AND_INV_DB | AC_BARRIER_SYNC_BOTTOM_OF_PIPE |
                              AC_BARRIER_INV_L2;
   h11.cmd.state.pws_acquire_point = AC_PWS_ACQUIRE_POINT_PRE_DEPTH;
   radv_emit_cache_flush(&h11.cmd, true /* pws_defer_allowed */);
   CHECK(h11.cmd.state.xfer_cb_inv);
   CHECK(h11.cmd.state.xfer_db_inv);
   CHECK(h11.cmd.state.rb_misaligned_dirty);
   CHECK(h11.cmd.state.xfer_eop_pending);
   CHECK(h11.cmd.state.xfer_l2_inv);
   CHECK(h11.cmd.state.flush_bits == 0);
   CHECK(h11.cmd.state.pws_acquire_point == AC_PWS_ACQUIRE_POINT_NONE);

   /* 3. Same flush with pws_defer_allowed = false (e.g. vkEndCommandBuffer / vkCmdExecuteCommands)
    *    clamps PRE_DEPTH -> ME and clears all 5 tracking flags. */
   h11.cmd.state.flush_bits = AC_BARRIER_SYNC_AND_INV_CB | AC_BARRIER_SYNC_AND_INV_CB_META |
                              AC_BARRIER_SYNC_AND_INV_DB | AC_BARRIER_SYNC_BOTTOM_OF_PIPE |
                              AC_BARRIER_INV_L2;
   h11.cmd.state.pws_acquire_point = AC_PWS_ACQUIRE_POINT_PRE_DEPTH;
   radv_emit_cache_flush(&h11.cmd, false);
   CHECK(!h11.cmd.state.xfer_cb_inv);
   CHECK(!h11.cmd.state.xfer_db_inv);
   CHECK(!h11.cmd.state.rb_misaligned_dirty);
   CHECK(!h11.cmd.state.xfer_eop_pending);
   CHECK(!h11.cmd.state.xfer_l2_inv);

   /* 4. Explicit ME acquire (e.g. TRANSFER_WRITE -> COMPUTE_SHADER) clears flags even when
    *    pws_defer_allowed = true. */
   h11.cmd.state.xfer_cb_inv = true;
   h11.cmd.state.xfer_db_inv = true;
   h11.cmd.state.rb_misaligned_dirty = true;
   h11.cmd.state.xfer_eop_pending = true;
   h11.cmd.state.xfer_l2_inv = true;
   h11.cmd.state.flush_bits = AC_BARRIER_SYNC_AND_INV_CB | AC_BARRIER_SYNC_AND_INV_CB_META |
                              AC_BARRIER_SYNC_AND_INV_DB | AC_BARRIER_INV_L2;
   h11.cmd.state.pws_acquire_point = AC_PWS_ACQUIRE_POINT_ME;
   radv_emit_cache_flush(&h11.cmd, true);
   CHECK(!h11.cmd.state.xfer_cb_inv);
   CHECK(!h11.cmd.state.xfer_db_inv);
   CHECK(!h11.cmd.state.rb_misaligned_dirty);
   CHECK(!h11.cmd.state.xfer_eop_pending);
   CHECK(!h11.cmd.state.xfer_l2_inv);

   /* 5. Steady-state GFX11 buffer barrier (all flags clean) skips AC_BARRIER_INV_L2, CB, and DB. */
   h11.cmd.state.flush_bits = 0;
   emit_transfer_memory_barrier(&h11);
   CHECK((h11.cmd.state.flush_bits &
          (AC_BARRIER_INV_L2 | AC_BARRIER_SYNC_AND_INV_CB | AC_BARRIER_SYNC_AND_INV_DB)) == 0);
   h11.cmd.state.flush_bits = 0;

   /* 6. Non-EOP L2 invalidation on GFX11 with PRE_DEPTH (no CB/DB/BOTTOM_OF_PIPE) runs synchronously
    *    via ACQUIRE_MEM at ME, so xfer_l2_inv clears cleanly even with pws_defer_allowed = true. */
   const uint32_t v = 0x11u;
   const uint32_t dw_cp = h11.cs.base.cdw;
   radv_update_memory_cp(&h11.cmd, 0x20000500ULL, &v, sizeof(v));
   CHECK(cs_find_gl2_wb_inv(&h11, dw_cp) >= 0);
   CHECK(h11.cmd.state.xfer_l2_inv);
   CHECK(!h11.cmd.state.xfer_eop_pending);
   emit_memory_barrier(&h11, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                       VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_READ_BIT);
   CHECK((h11.cmd.state.flush_bits & AC_BARRIER_INV_L2) != 0);
   CHECK((h11.cmd.state.flush_bits &
          (AC_BARRIER_SYNC_AND_INV_CB | AC_BARRIER_SYNC_AND_INV_DB | AC_BARRIER_SYNC_BOTTOM_OF_PIPE)) == 0);
   CHECK(h11.cmd.state.pws_acquire_point == AC_PWS_ACQUIRE_POINT_PRE_DEPTH);
   radv_emit_cache_flush(&h11.cmd, true);
   CHECK(!h11.cmd.state.xfer_l2_inv);

   /* 7. End-to-end EOP marker -> PRE_DEPTH fragment barrier -> vkEndCommandBuffer:
    *    the PRE_DEPTH draw flush must NOT clear xfer_eop_pending or xfer_l2_inv, so
    *    vkEndCommandBuffer still drains EOP + L2 synchronously at ME. */
   const VkMemoryMarkerInfoAMD eop_info = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_MARKER_INFO_AMD,
      .stage = VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT,
      .dstRange = { .address = 0x30000020ULL, .size = 4u },
      .marker = 0x11223344u,
   };
   radv_CmdWriteMarkerToMemoryAMD(radv_cmd_buffer_to_handle(&h11.cmd), &eop_info);
   CHECK(h11.cmd.state.xfer_eop_pending && h11.cmd.state.xfer_l2_inv);
   emit_memory_barrier(&h11, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                       VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_READ_BIT);
   CHECK((h11.cmd.state.flush_bits & (AC_BARRIER_SYNC_BOTTOM_OF_PIPE | AC_BARRIER_INV_L2)) ==
         (AC_BARRIER_SYNC_BOTTOM_OF_PIPE | AC_BARRIER_INV_L2));
   CHECK(h11.cmd.state.pws_acquire_point == AC_PWS_ACQUIRE_POINT_PRE_DEPTH);
   radv_emit_cache_flush(&h11.cmd, true);
   CHECK(h11.cmd.state.xfer_eop_pending && h11.cmd.state.xfer_l2_inv);
   radv_EndCommandBuffer(radv_cmd_buffer_to_handle(&h11.cmd));
   CHECK(!h11.cmd.state.xfer_eop_pending && !h11.cmd.state.xfer_l2_inv);

   /* 8. GFX11 MEC compute queue never uses PWS PRE_DEPTH deferral: EOP flush clears flags even with
    *    pws_defer_allowed = true and pws_acquire_point = PRE_DEPTH. */
   struct test_harness h11c;
   init_harness(&h11c, GFX11, true, RADV_QUEUE_COMPUTE);
   CHECK(radv_barrier_track(&h11c.device));
   h11c.cmd.state.xfer_eop_pending = true;
   h11c.cmd.state.xfer_l2_inv = true;
   h11c.cmd.state.flush_bits = AC_BARRIER_SYNC_BOTTOM_OF_PIPE | AC_BARRIER_INV_L2;
   h11c.cmd.state.pws_acquire_point = AC_PWS_ACQUIRE_POINT_PRE_DEPTH;
   radv_emit_cache_flush(&h11c.cmd, true);
   CHECK(!h11c.cmd.state.xfer_eop_pending);
   CHECK(!h11c.cmd.state.xfer_l2_inv);
}

static void
test_negative_controls_untracked_and_gfx12(void)
{
   struct test_harness h_off, h_noncoh, h_gfx12;
   init_harness(&h_off, GFX10, false, RADV_QUEUE_GENERAL);
   init_harness(&h_noncoh, GFX11, true, RADV_QUEUE_GENERAL);
   h_noncoh.pdev.info.tcc_rb_non_coherent = true;
   init_harness(&h_gfx12, GFX12, true, RADV_QUEUE_GENERAL);

   CHECK(!radv_barrier_track(&h_off.device));
   CHECK(!radv_barrier_track(&h_noncoh.device));
   CHECK(!radv_barrier_track(&h_gfx12.device));

   const uint32_t v = 5u;
   const uint32_t dw_off = h_off.cs.base.cdw;
   radv_update_memory_cp(&h_off.cmd, 0x20000400ULL, &v, sizeof(v));
   CHECK(cs_find_gl2_wb_inv(&h_off, dw_off) < 0);

   const uint32_t dw_g12 = h_gfx12.cs.base.cdw;
   radv_update_memory_cp(&h_gfx12.cmd, 0x20000404ULL, &v, sizeof(v));
   CHECK(cs_find_gl2_wb_inv(&h_gfx12, dw_g12) < 0);
}

int
main(void)
{
   test_update_memory_cp_and_barriers();
   test_end_cmd_buffer_cp_write_vs_eop_marker();
   test_marker_eop_compute_host_and_sdma();
   test_rtas_tools_visualization_size_cp_write();
   test_execute_commands_boundary_outside_and_inside_rp();
   test_mec_compute_queue();
   test_gfx11_pws_deferred_and_barrier_track();
   test_negative_controls_untracked_and_gfx12();

   printf("radv_barrier_track_cp_write_test: %u checks, %u failures\n", checks, failures);
   return failures ? 1 : 0;
}
