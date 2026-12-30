/*
 * Copyright © 2016 Red Hat.
 * Copyright © 2016 Bas Nieuwenhuizen
 *
 * based in part on anv driver which is:
 * Copyright © 2015 Intel Corporation
 *
 * SPDX-License-Identifier: MIT
 */
/* Changes for Nagi (amdgpu-wddm): Copyright (c) 2026 D-Ogi. PolyForm Noncommercial License 1.0.0, see NOTICE. */

#ifndef RADV_QUERY_H
#define RADV_QUERY_H

#include "amd_family.h"

#include "vk_query_pool.h"

struct radv_cmd_buffer;
struct radv_physical_device;

#define RADV_BC250_MESH_HW_WG_LEAK_STATS                                                                               \
   (VK_QUERY_PIPELINE_STATISTIC_INPUT_ASSEMBLY_VERTICES_BIT |                                                          \
    VK_QUERY_PIPELINE_STATISTIC_INPUT_ASSEMBLY_PRIMITIVES_BIT |                                                        \
    VK_QUERY_PIPELINE_STATISTIC_VERTEX_SHADER_INVOCATIONS_BIT |                                                        \
    VK_QUERY_PIPELINE_STATISTIC_GEOMETRY_SHADER_INVOCATIONS_BIT)

/* Push-constant bitmask in slot 8 (offset 32) of pipeline_statistics_query shader. */
#define RADV_PIPELINE_STAT_EMU_GS_PRIM_BIT      (1u << 0)
#define RADV_PIPELINE_STAT_EMU_BC250_HW_WG_BIT  (1u << 1)
#define RADV_PIPELINE_STAT_EMU_BC250_PS_VRS_BIT (1u << 2)

struct radv_query_pool {
   struct vk_query_pool vk;
   struct radeon_winsys_bo *bo;
   uint32_t stride;
   uint32_t availability_offset;
   uint64_t size;
   char *ptr;
   bool uses_emulated_queries;
   bool uses_bc250_mesh_hw_wg;    /* BC250: subtract HW NGG mesh workgroup count from IA/VS/GS stats */
   bool uses_bc250_ps_vrs_skipped; /* BC250: subtract SW VRS skipped fine PS lanes from PSInvocations */
   bool uses_ace;                  /* For task shader invocations on GFX10.3+ */
   bool uses_shader_query_buf;     /* For emulated shader queries on GFX11+ and GDS-free GFX10/GFX10.3 */

   struct {
      uint32_t status_offset;
      uint32_t statistics_offset;
      bool needs_skip;
   } encode_feedback;
};

static inline uint32_t
radv_pipeline_stat_query_hw_wg_offset(uint32_t pipelinestat_block_size, bool uses_emulated_queries)
{
   return pipelinestat_block_size * 2 + (uses_emulated_queries ? 16u : 0u);
}

static inline uint32_t
radv_pipeline_stat_query_ps_vrs_offset(uint32_t pipelinestat_block_size, bool uses_emulated_queries,
                                       bool uses_bc250_mesh_hw_wg)
{
   return pipelinestat_block_size * 2 + (uses_emulated_queries ? 16u : 0u) + (uses_bc250_mesh_hw_wg ? 16u : 0u);
}

static inline uint32_t
radv_pipeline_stat_query_stride(uint32_t pipelinestat_block_size, bool uses_emulated_queries,
                                bool uses_bc250_mesh_hw_wg, bool uses_bc250_ps_vrs_skipped)
{
   return pipelinestat_block_size * 2 + (uses_emulated_queries ? 16u : 0u) + (uses_bc250_mesh_hw_wg ? 16u : 0u) +
          (uses_bc250_ps_vrs_skipped ? 16u : 0u);
}

static inline uint32_t
radv_pipeline_stat_query_emu_flags(bool uses_emulated_queries, bool uses_bc250_mesh_hw_wg,
                                   bool uses_bc250_ps_vrs_skipped)
{
   return (uses_emulated_queries ? RADV_PIPELINE_STAT_EMU_GS_PRIM_BIT : 0u) |
          (uses_bc250_mesh_hw_wg ? RADV_PIPELINE_STAT_EMU_BC250_HW_WG_BIT : 0u) |
          (uses_bc250_ps_vrs_skipped ? RADV_PIPELINE_STAT_EMU_BC250_PS_VRS_BIT : 0u);
}

void radv_init_query_pool_flags(const struct radv_physical_device *pdev, VkQueryType query_type,
                                VkQueryPipelineStatisticFlags pipeline_statistics, struct radv_query_pool *pool);

VK_DEFINE_NONDISP_HANDLE_CASTS(radv_query_pool, vk.base, VkQueryPool, VK_OBJECT_TYPE_QUERY_POOL)

static inline uint64_t
radv_get_tdr_timeout_for_ip(enum amd_ip_type ip_type)
{
   const uint64_t compute_tdr_duration_ns = 60000000000ull; /* 1 minute (default in kernel) */
   const uint64_t other_tdr_duration_ns = 10000000000ull;   /* 10 seconds (default in kernel) */

   return ip_type == AMD_IP_COMPUTE ? compute_tdr_duration_ns : other_tdr_duration_ns;
}

void radv_write_timestamp(struct radv_cmd_buffer *cmd_buffer, uint64_t va, VkPipelineStageFlags2 stage);

#endif /* RADV_QUERY_H */
