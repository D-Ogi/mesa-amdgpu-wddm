/* SPDX-License-Identifier: MIT */
/*
 * Host regression tests for skipping VK_ACCELERATION_STRUCTURE_TYPE_OPACITY_MICROMAP_KHR
 * in BVH build, scratch-init, encode, header-init, and geometry-info paths:
 *   1. OMM-only direct calls to radv_init_scratch and radv_encode with
 *      state.build_range_infos == NULL and geometryCount >= 1 must not crash
 *      and must emit zero PM4 packets, zero flush bits, zero barriers, and
 *      zero compute dispatches (GFX10, GFX11, GFX12).
 *   2. OMM-only vk_cmd_build_acceleration_structures with ppBuildRangeInfos[0] == NULL
 *      must not crash and must emit zero scratch fills, zero barriers, zero dispatches,
 *      and zero CS words.
 *   3. Mixed OMM + BLAS batches (both [OMM, BLAS] and [BLAS, OMM] orderings,
 *      on GFX11 and GFX10 with ALLOW_UPDATE so RADV_ENCODE_BUILD_FLAGS == 0)
 *      must completely skip the OMM entry in morton/scratch fills,
 *      radv_init_scratch, radv_encode_as, radv_init_header, and
 *      radv_init_geometry_infos, while executing the BLAS entry normally.
 */
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ac_gpu_info.h"
#include "amdgfxregs.h"
#include "bvh/bvh_defines.h"
#include "meta/radv_meta.h"
#include "radv_cmd_buffer.h"
#include "radv_device.h"
#include "radv_physical_device.h"
#include "radv_pipeline_compute.h"
#include "radv_radeon_winsys.h"
#include "radv_shader.h"
#include "sid.h"
#include "vk_acceleration_structure.h"
#include "vk_object.h"

static unsigned checks, failures;

#define CHECK(cond)                                                                                \
   do {                                                                                            \
      checks++;                                                                                    \
      if (!(cond)) {                                                                               \
         failures++;                                                                               \
         fprintf(stderr, "FAIL %s:%d: %s\n", __func__, __LINE__, #cond);                           \
      }                                                                                            \
   } while (0)

#define OMM_AS_VA       0x50000000ULL
#define OMM_SCRATCH_VA  0x60000000ULL
#define BLAS_AS_VA      0x30000000ULL
#define BLAS_SCRATCH_VA 0x40000000ULL
#define BLAS_VTX_VA     0x20000000ULL
#define UPLOAD_BO_VA    0x70000000ULL
#define VA_RANGE_SPAN   0x01000000ULL

struct test_cs {
   struct ac_cmdbuf base;
   uint32_t words[4096];
};

struct fill_record {
   uint64_t addr;
   uint64_t size;
   uint32_t data;
};

struct write_data_record {
   uint64_t dst_va;
   uint32_t dword_count;
   uint32_t first_dwords[8];
};

struct test_harness {
   struct radv_instance instance;
   struct radv_physical_device pdev;
   struct radv_device device;
   struct radeon_winsys ws;
   struct radv_cmd_buffer cmd;
   struct radv_cmd_stream cs_stream;
   struct test_cs cs;
   struct radv_shader fake_cs_shader;
   struct radv_compute_pipeline fake_compute_pipeline;
   struct radeon_winsys_bo upload_bo;
   uint8_t upload_mem[4096];

   unsigned barrier_calls;
   unsigned bind_pipeline_calls;
   unsigned dispatch_calls;
   unsigned unaligned_dispatch_calls;
   unsigned push_constant_calls;
   unsigned fill_addr_calls;
   struct fill_record fills[16];
};

static struct test_harness *active_harness;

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
test_cs_set_last_cp_dma_header(struct ac_cmdbuf *cs, uint32_t *header)
{
   (void)cs;
   (void)header;
}

static VKAPI_ATTR VkResult VKAPI_CALL
stub_create_pipeline_layout(VkDevice device, const VkPipelineLayoutCreateInfo *pCreateInfo,
                            const VkAllocationCallbacks *pAllocator,
                            VkPipelineLayout *pPipelineLayout)
{
   (void)device;
   (void)pCreateInfo;
   (void)pAllocator;

   struct vk_object_base *obj = calloc(1, sizeof(*obj));
   if (!obj)
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   obj->type = VK_OBJECT_TYPE_PIPELINE_LAYOUT;
   *pPipelineLayout = (VkPipelineLayout)(uintptr_t)obj;
   return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL
stub_destroy_pipeline_layout(VkDevice device, VkPipelineLayout pipelineLayout,
                             const VkAllocationCallbacks *pAllocator)
{
   (void)device;
   (void)pAllocator;
   free((void *)(uintptr_t)pipelineLayout);
}

static VKAPI_ATTR VkResult VKAPI_CALL
stub_create_compute_pipelines(VkDevice device, VkPipelineCache pipelineCache,
                              uint32_t createInfoCount,
                              const VkComputePipelineCreateInfo *pCreateInfos,
                              const VkAllocationCallbacks *pAllocator, VkPipeline *pPipelines)
{
   (void)device;
   (void)pipelineCache;
   (void)pCreateInfos;
   (void)pAllocator;

   for (uint32_t i = 0; i < createInfoCount; i++) {
      struct vk_object_base *obj = calloc(1, sizeof(*obj));
      if (!obj)
         return VK_ERROR_OUT_OF_HOST_MEMORY;
      obj->type = VK_OBJECT_TYPE_PIPELINE;
      pPipelines[i] = (VkPipeline)(uintptr_t)obj;
   }
   return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL
stub_destroy_pipeline(VkDevice device, VkPipeline pipeline,
                      const VkAllocationCallbacks *pAllocator)
{
   (void)device;
   (void)pAllocator;
   free((void *)(uintptr_t)pipeline);
}

static VKAPI_ATTR void VKAPI_CALL
stub_cmd_bind_pipeline(VkCommandBuffer commandBuffer, VkPipelineBindPoint bindPoint,
                       VkPipeline pipeline)
{
   (void)commandBuffer;
   (void)bindPoint;
   (void)pipeline;
   active_harness->bind_pipeline_calls++;
}

static VKAPI_ATTR void VKAPI_CALL
stub_cmd_push_constants(VkCommandBuffer commandBuffer, VkPipelineLayout layout,
                        VkShaderStageFlags stageFlags, uint32_t offset, uint32_t size,
                        const void *pValues)
{
   (void)commandBuffer;
   (void)layout;
   (void)stageFlags;
   (void)offset;
   (void)size;
   (void)pValues;
   active_harness->push_constant_calls++;
}

static VKAPI_ATTR void VKAPI_CALL
stub_cmd_dispatch(VkCommandBuffer commandBuffer, uint32_t x, uint32_t y, uint32_t z)
{
   (void)commandBuffer;
   (void)x;
   (void)y;
   (void)z;
   active_harness->dispatch_calls++;
}

static VKAPI_ATTR void VKAPI_CALL
stub_cmd_pipeline_barrier2(VkCommandBuffer commandBuffer, const VkDependencyInfo *pDependencyInfo)
{
   (void)commandBuffer;
   (void)pDependencyInfo;
   active_harness->barrier_calls++;
}

static void
stub_cmd_fill_buffer_addr(VkCommandBuffer commandBuffer, VkDeviceAddress addr, VkDeviceSize size,
                          uint32_t data)
{
   (void)commandBuffer;
   if (active_harness->fill_addr_calls < ARRAY_SIZE(active_harness->fills)) {
      active_harness->fills[active_harness->fill_addr_calls] = (struct fill_record){
         .addr = addr,
         .size = size,
         .data = data,
      };
   }
   active_harness->fill_addr_calls++;
}

static void
stub_cmd_dispatch_unaligned(VkCommandBuffer commandBuffer, uint32_t x, uint32_t y, uint32_t z)
{
   (void)commandBuffer;
   (void)x;
   (void)y;
   (void)z;
   active_harness->unaligned_dispatch_calls++;
}

static void
reset_harness_recording(struct test_harness *h)
{
   memset(&h->cs, 0, sizeof(h->cs));
   h->cs.base.buf = h->cs.words;
   h->cs.base.cdw = 0;
   h->cs.base.max_dw = ARRAY_SIZE(h->cs.words);
   h->cs_stream.b = &h->cs.base;
   h->cs_stream.hw_ip = AMD_IP_GFX;
   h->cmd.cs = &h->cs_stream;

   h->cmd.state.flush_bits = 0;
   h->cmd.state.rgp_flush_bits = 0;
   h->cmd.state.xfer_l2_inv = false;
   h->cmd.state.xfer_eop_pending = false;
   h->cmd.state.dirty = 0;
   h->cmd.state.prefetch_L2_mask = 0;
   h->cmd.push_constant_stages = 0;

   memset(h->upload_mem, 0xaa, sizeof(h->upload_mem));
   h->cmd.linear_suballocators[RADV_SUBALLOCATOR_CPU_UPLOAD].bo = &h->upload_bo;
   h->cmd.linear_suballocators[RADV_SUBALLOCATOR_CPU_UPLOAD].size = sizeof(h->upload_mem);
   h->cmd.linear_suballocators[RADV_SUBALLOCATOR_CPU_UPLOAD].offset = 0;
   h->cmd.linear_suballocators[RADV_SUBALLOCATOR_CPU_UPLOAD].cpu_map = h->upload_mem;

   h->barrier_calls = 0;
   h->bind_pipeline_calls = 0;
   h->dispatch_calls = 0;
   h->unaligned_dispatch_calls = 0;
   h->push_constant_calls = 0;
   h->fill_addr_calls = 0;
   memset(h->fills, 0, sizeof(h->fills));
}

static void
init_harness(struct test_harness *h, enum amd_gfx_level gfx_level)
{
   memset(h, 0, sizeof(*h));

   h->ws.cs_grow = test_cs_grow;
   h->ws.cs_finalize = test_cs_finalize;
   h->ws.cs_add_buffer = test_cs_add_buffer;
   h->ws.cs_set_last_cp_dma_header = test_cs_set_last_cp_dma_header;

   h->instance.vk.base.type = VK_OBJECT_TYPE_INSTANCE;
   h->pdev.vk.base.type = VK_OBJECT_TYPE_PHYSICAL_DEVICE;
   h->pdev.vk.instance = &h->instance.vk;
   h->pdev.ws = &h->ws;
   h->pdev.info.gfx_level = gfx_level;
   h->pdev.info.smem_cache_line_size = 64;
   h->pdev.info.has_dedicated_vram = false;
   h->pdev.info.compiler_info.has_image_bvh_intersect_ray = true;

   h->device.vk.base.type = VK_OBJECT_TYPE_DEVICE;
   h->device.vk.physical = &h->pdev.vk;
   h->device.ws = &h->ws;

   CHECK(vk_meta_device_init(&h->device.vk, &h->device.meta_state.device) == VK_SUCCESS);

   h->device.vk.dispatch_table.CreatePipelineLayout = stub_create_pipeline_layout;
   h->device.vk.dispatch_table.DestroyPipelineLayout = stub_destroy_pipeline_layout;
   h->device.vk.dispatch_table.CreateComputePipelines = stub_create_compute_pipelines;
   h->device.vk.dispatch_table.DestroyPipeline = stub_destroy_pipeline;
   h->device.vk.dispatch_table.CmdBindPipeline = stub_cmd_bind_pipeline;
   h->device.vk.dispatch_table.CmdPushConstants = stub_cmd_push_constants;
   h->device.vk.dispatch_table.CmdDispatch = stub_cmd_dispatch;
   h->device.vk.dispatch_table.CmdPipelineBarrier2 = stub_cmd_pipeline_barrier2;

   radv_device_init_accel_struct_build_state(&h->device);
   h->device.vk.cmd_fill_buffer_addr = stub_cmd_fill_buffer_addr;
   h->device.vk.cmd_dispatch_unaligned = stub_cmd_dispatch_unaligned;

   h->fake_cs_shader.info.wave_size = 64;
   h->fake_cs_shader.info.cs.block_size[0] = 64;
   h->fake_cs_shader.info.cs.block_size[1] = 1;
   h->fake_cs_shader.info.cs.block_size[2] = 1;
   for (unsigned i = 0; i < ARRAY_SIZE(h->fake_cs_shader.info.user_sgprs_locs.shader_data); i++)
      h->fake_cs_shader.info.user_sgprs_locs.shader_data[i].sgpr_idx = -1;

   h->upload_bo.va = UPLOAD_BO_VA;
   h->upload_bo.size = sizeof(h->upload_mem);

   h->cmd.vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
   h->cmd.vk.base.device = &h->device.vk;
   h->cmd.vk.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
   h->cmd.qf = RADV_QUEUE_GENERAL;
   h->cmd.state.compute_pipeline = &h->fake_compute_pipeline;
   h->cmd.state.shaders[MESA_SHADER_COMPUTE] = &h->fake_cs_shader;
   h->cmd.state.meta.inside_meta_op = true;

   active_harness = h;
   reset_harness_recording(h);
}

static void
finish_harness(struct test_harness *h)
{
   vk_meta_device_finish(&h->device.vk, &h->device.meta_state.device);
   active_harness = NULL;
}

static void
scan_cs_packets(const struct test_harness *h, struct write_data_record *writes,
                unsigned max_writes, unsigned *write_count_out, unsigned *dispatch_direct_out)
{
   unsigned write_count = 0;
   unsigned dispatch_direct = 0;
   uint32_t i = 0;

   while (i < h->cs.base.cdw) {
      const uint32_t hdr = h->cs.words[i];
      CHECK(PKT_TYPE_G(hdr) == 3u);
      if (PKT_TYPE_G(hdr) != 3u)
         break;
      const uint32_t pkt_len = PKT_COUNT_G(hdr) + 2u;
      CHECK(i + pkt_len <= h->cs.base.cdw);
      if (i + pkt_len > h->cs.base.cdw)
         break;

      const uint32_t op = PKT3_IT_OPCODE_G(hdr);
      if (op == PKT3_WRITE_DATA && pkt_len >= 4u) {
         const uint64_t dst_va =
            (uint64_t)h->cs.words[i + 2] | ((uint64_t)h->cs.words[i + 3] << 32);
         const uint32_t dwords = pkt_len - 4u;
         if (write_count < max_writes) {
            writes[write_count].dst_va = dst_va;
            writes[write_count].dword_count = dwords;
            const uint32_t copy_n = dwords < 8u ? dwords : 8u;
            for (uint32_t k = 0; k < copy_n; k++)
               writes[write_count].first_dwords[k] = h->cs.words[i + 4u + k];
         }
         write_count++;
      } else if (op == PKT3_DISPATCH_DIRECT) {
         dispatch_direct++;
      }

      i += pkt_len;
   }

   *write_count_out = write_count;
   *dispatch_direct_out = dispatch_direct;
}

static bool
va_in_range(uint64_t va, uint64_t base)
{
   return va >= base && va < base + VA_RANGE_SPAN;
}

static void
init_omm_build_info(struct vk_acceleration_structure *omm_as,
                    VkAccelerationStructureGeometryMicromapDataKHR *omm_data,
                    VkAccelerationStructureGeometryKHR *omm_geom,
                    VkAccelerationStructureBuildGeometryInfoKHR *omm_info)
{
   memset(omm_as, 0, sizeof(*omm_as));
   omm_as->base.type = VK_OBJECT_TYPE_ACCELERATION_STRUCTURE_KHR;
   omm_as->addr = OMM_AS_VA;
   omm_as->size = 4096;

   memset(omm_data, 0, sizeof(*omm_data));
   omm_data->sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_MICROMAP_DATA_KHR;

   memset(omm_geom, 0, sizeof(*omm_geom));
   omm_geom->sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR;
   omm_geom->pNext = omm_data;
   omm_geom->geometryType = VK_GEOMETRY_TYPE_MICROMAP_KHR;

   memset(omm_info, 0, sizeof(*omm_info));
   omm_info->sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR;
   omm_info->type = VK_ACCELERATION_STRUCTURE_TYPE_OPACITY_MICROMAP_KHR;
   omm_info->mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
   omm_info->dstAccelerationStructure = vk_acceleration_structure_to_handle(omm_as);
   omm_info->geometryCount = 1;
   omm_info->pGeometries = omm_geom;
   omm_info->scratchData.deviceAddress = OMM_SCRATCH_VA;
}

static void
init_blas_build_info(struct vk_acceleration_structure *blas_as,
                     VkAccelerationStructureGeometryKHR *blas_geom,
                     VkAccelerationStructureBuildGeometryInfoKHR *blas_info,
                     VkAccelerationStructureBuildRangeInfoKHR *blas_range,
                     VkBuildAccelerationStructureFlagsKHR flags)
{
   memset(blas_as, 0, sizeof(*blas_as));
   blas_as->base.type = VK_OBJECT_TYPE_ACCELERATION_STRUCTURE_KHR;
   blas_as->addr = BLAS_AS_VA;
   blas_as->size = 65536;

   memset(blas_geom, 0, sizeof(*blas_geom));
   blas_geom->sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR;
   blas_geom->geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
   blas_geom->flags = VK_GEOMETRY_OPAQUE_BIT_KHR;
   blas_geom->geometry.triangles.sType =
      VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR;
   blas_geom->geometry.triangles.vertexFormat = VK_FORMAT_R32G32B32_SFLOAT;
   blas_geom->geometry.triangles.vertexData.deviceAddress = BLAS_VTX_VA;
   blas_geom->geometry.triangles.vertexStride = 12;
   blas_geom->geometry.triangles.maxVertex = 8;
   blas_geom->geometry.triangles.indexType = VK_INDEX_TYPE_NONE_KHR;

   memset(blas_info, 0, sizeof(*blas_info));
   blas_info->sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR;
   blas_info->type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
   blas_info->flags = flags;
   blas_info->mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
   blas_info->dstAccelerationStructure = vk_acceleration_structure_to_handle(blas_as);
   blas_info->geometryCount = 1;
   blas_info->pGeometries = blas_geom;
   blas_info->scratchData.deviceAddress = BLAS_SCRATCH_VA;

   memset(blas_range, 0, sizeof(*blas_range));
   blas_range->primitiveCount = 3;
   blas_range->primitiveOffset = 0;
   blas_range->firstVertex = 0;
   blas_range->transformOffset = 0;
}

static void
test_omm_only_direct_ops(enum amd_gfx_level gfx_level)
{
   struct test_harness h;
   init_harness(&h, gfx_level);

   struct vk_acceleration_structure omm_as;
   VkAccelerationStructureGeometryMicromapDataKHR omm_data;
   VkAccelerationStructureGeometryKHR omm_geom;
   VkAccelerationStructureBuildGeometryInfoKHR omm_info;
   init_omm_build_info(&omm_as, &omm_data, &omm_geom, &omm_info);

   /* Mirror vk_cmd_build_acceleration_structures: zeroed state except build_info. */
   struct vk_acceleration_structure_build_state states[1];
   memset(states, 0, sizeof(states));
   states[0].build_info = &omm_info;
   CHECK(states[0].build_range_infos == NULL);

   VkCommandBuffer cmd = radv_cmd_buffer_to_handle(&h.cmd);
   const struct vk_acceleration_structure_build_ops *ops = h.device.vk.as_build_ops;
   const struct vk_acceleration_structure_build_args *build_args =
      &h.device.meta_state.accel_struct_build.build_args;

   ops->init_scratch(cmd, states, 1);
   CHECK(h.cs.base.cdw == 0);
   CHECK(h.cmd.state.flush_bits == 0);
   CHECK(!h.cmd.state.xfer_l2_inv);
   CHECK(h.barrier_calls == 0);
   CHECK(h.bind_pipeline_calls == 0);
   CHECK(h.cmd.linear_suballocators[RADV_SUBALLOCATOR_CPU_UPLOAD].offset == 0);

   ops->encode(cmd, &h.device.vk, &h.device.meta_state.device, build_args, states, 1, false);
   CHECK(h.cs.base.cdw == 0);
   CHECK(h.cmd.state.flush_bits == 0);
   CHECK(!h.cmd.state.xfer_l2_inv);
   CHECK(h.barrier_calls == 0);
   CHECK(h.bind_pipeline_calls == 0);
   CHECK(h.dispatch_calls == 0);
   CHECK(h.cmd.linear_suballocators[RADV_SUBALLOCATOR_CPU_UPLOAD].offset == 0);

   finish_harness(&h);
}

static void
test_omm_only_vk_cmd_build(enum amd_gfx_level gfx_level)
{
   struct test_harness h;
   init_harness(&h, gfx_level);

   struct vk_acceleration_structure omm_as;
   VkAccelerationStructureGeometryMicromapDataKHR omm_data;
   VkAccelerationStructureGeometryKHR omm_geom;
   VkAccelerationStructureBuildGeometryInfoKHR omm_info;
   init_omm_build_info(&omm_as, &omm_data, &omm_geom, &omm_info);

   const VkAccelerationStructureBuildRangeInfoKHR *ranges[1] = {NULL};

   vk_cmd_build_acceleration_structures(radv_cmd_buffer_to_handle(&h.cmd), &h.device.vk,
                                        &h.device.meta_state.device, 1, &omm_info, ranges,
                                        &h.device.meta_state.accel_struct_build.build_args);

   CHECK(h.fill_addr_calls == 0);
   CHECK(h.cs.base.cdw == 0);
   CHECK(h.cmd.state.flush_bits == 0);
   CHECK(h.barrier_calls == 0);
   CHECK(h.bind_pipeline_calls == 0);
   CHECK(h.dispatch_calls == 0);
   CHECK(h.unaligned_dispatch_calls == 0);
   CHECK(h.cmd.linear_suballocators[RADV_SUBALLOCATOR_CPU_UPLOAD].offset == 0);

   finish_harness(&h);
}

static void
test_mixed_omm_and_blas(enum amd_gfx_level gfx_level, bool omm_first,
                        VkBuildAccelerationStructureFlagsKHR blas_flags)
{
   struct test_harness h;
   init_harness(&h, gfx_level);

   struct vk_acceleration_structure omm_as, blas_as;
   VkAccelerationStructureGeometryMicromapDataKHR omm_data;
   VkAccelerationStructureGeometryKHR omm_geom, blas_geom;
   VkAccelerationStructureBuildGeometryInfoKHR omm_info, blas_info;
   VkAccelerationStructureBuildRangeInfoKHR blas_range;

   init_omm_build_info(&omm_as, &omm_data, &omm_geom, &omm_info);
   init_blas_build_info(&blas_as, &blas_geom, &blas_info, &blas_range, blas_flags);

   VkAccelerationStructureBuildGeometryInfoKHR infos[2];
   const VkAccelerationStructureBuildRangeInfoKHR *ranges[2];
   if (omm_first) {
      infos[0] = omm_info;
      ranges[0] = NULL;
      infos[1] = blas_info;
      ranges[1] = &blas_range;
   } else {
      infos[0] = blas_info;
      ranges[0] = &blas_range;
      infos[1] = omm_info;
      ranges[1] = NULL;
   }

   vk_cmd_build_acceleration_structures(radv_cmd_buffer_to_handle(&h.cmd), &h.device.vk,
                                        &h.device.meta_state.device, 2, infos, ranges,
                                        &h.device.meta_state.accel_struct_build.build_args);

   /* 1. Morton sort scratch fill must run ONLY for the BLAS, never for the OMM. */
   CHECK(h.fill_addr_calls == 1);
   CHECK(va_in_range(h.fills[0].addr, BLAS_SCRATCH_VA));
   CHECK(!va_in_range(h.fills[0].addr, OMM_SCRATCH_VA));
   CHECK(h.fills[0].size > 0);

   /* 2. Common-runtime stages (build_leaves, lbvh_main, lbvh_generate_ir, morton_generate)
    *    must dispatch once each for the single BLAS and never for the OMM. */
   CHECK(h.unaligned_dispatch_calls == 3);
   CHECK(h.dispatch_calls == 1);

   /* 3. Inspect RADV PM4 packets emitted by radv_init_scratch, radv_encode_as,
    *    radv_init_header, and radv_init_geometry_infos. */
   struct write_data_record writes[16] = {0};
   unsigned write_count = 0;
   unsigned dispatch_direct_count = 0;
   scan_cs_packets(&h, writes, ARRAY_SIZE(writes), &write_count, &dispatch_direct_count);

   /* Exactly 2 direct compute dispatches in RADV CS: radv_encode_as + radv_init_header. */
   CHECK(dispatch_direct_count == 2);

   /* Exactly 2 PKT3_WRITE_DATA packets:
    *   [0] radv_init_scratch IR header write to BLAS scratch offset 0
    *   [1] radv_init_geometry_infos write to BLAS AS + sizeof(radv_accel_struct_header)
    * Neither may touch OMM scratch or OMM destination VA. */
   CHECK(write_count == 2);
   for (unsigned i = 0; i < write_count && i < ARRAY_SIZE(writes); i++) {
      CHECK(!va_in_range(writes[i].dst_va, OMM_SCRATCH_VA));
      CHECK(!va_in_range(writes[i].dst_va, OMM_AS_VA));
   }

   if (write_count >= 2) {
      CHECK(writes[0].dst_va == BLAS_SCRATCH_VA);
      CHECK(writes[0].dword_count == sizeof(struct vk_ir_header) / sizeof(uint32_t));

      CHECK(writes[1].dst_va == BLAS_AS_VA + sizeof(struct radv_accel_struct_header));
      CHECK(writes[1].dword_count == sizeof(struct radv_accel_struct_geometry_info) / sizeof(uint32_t));
      struct radv_accel_struct_geometry_info geom_info;
      memcpy(&geom_info, writes[1].first_dwords, sizeof(geom_info));
      CHECK(geom_info.primitive_count == 3);
      CHECK(geom_info.first_primitive == 0);
      CHECK(geom_info.type == VK_GEOMETRY_TYPE_TRIANGLES_KHR);
      CHECK(geom_info.flags == VK_GEOMETRY_OPAQUE_BIT_KHR);
   }

   /* 4. radv_init_header must upload exactly ONE radv_header_init_data entry for the BLAS. */
   CHECK(h.cmd.linear_suballocators[RADV_SUBALLOCATOR_CPU_UPLOAD].offset ==
         sizeof(struct radv_header_init_data));
   struct radv_header_init_data hdr_init;
   memcpy(&hdr_init, h.upload_mem, sizeof(hdr_init));
   CHECK(hdr_init.dst == BLAS_AS_VA);
   CHECK(hdr_init.src == BLAS_SCRATCH_VA);
   CHECK(hdr_init.type == VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR);
   CHECK(hdr_init.geometry_type == VK_GEOMETRY_TYPE_TRIANGLES_KHR);
   CHECK(hdr_init.primitive_count == 3);
   CHECK(hdr_init.geometry_count == 1);
   CHECK(hdr_init.geometry_info_offset == sizeof(struct radv_accel_struct_header));

   finish_harness(&h);
}

int
main(void)
{
   test_omm_only_direct_ops(GFX10);
   test_omm_only_direct_ops(GFX11);
   test_omm_only_direct_ops(GFX12);

   test_omm_only_vk_cmd_build(GFX10);
   test_omm_only_vk_cmd_build(GFX11);
   test_omm_only_vk_cmd_build(GFX12);

   /* GFX11 (Phoenix / Legion Go) mixed OMM + BLAS in both orders. */
   test_mixed_omm_and_blas(GFX11, true, 0);
   test_mixed_omm_and_blas(GFX11, false, 0);

   /* GFX10 (BC-250) with ALLOW_UPDATE so RADV_ENCODE_BUILD_FLAGS == 0 and
    * RADV_HEADER_BUILD_FLAGS == 0, matching zero-initialized OMM build_flags. */
   test_mixed_omm_and_blas(GFX10, true, VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR);
   test_mixed_omm_and_blas(GFX10, false, VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR);

   if (failures) {
      fprintf(stderr, "radv_omm_build_skip_test: FAIL (%u/%u checks failed)\n", failures, checks);
      return 1;
   }

   printf("radv_omm_build_skip_test: PASS (%u checks)\n", checks);
   return 0;
}
