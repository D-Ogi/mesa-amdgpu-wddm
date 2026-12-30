/*
 * Copyright (c) 2026 D-Ogi
 * SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
 */

/* The private-data blobs bc250kmd reads. Layout is driver/contract/bc250_umd_submit.h and
 * bc250_umd_private.h. Offsets below were printed from that header (scratch/tmp/blob_off.c).
 * This file does not include the contract header: Mesa's own amdgpu_drm.h is a different copy.
 */
#ifndef RADV_WDDM2_BC250_H
#define RADV_WDDM2_BC250_H

#include <stdbool.h>
#include <stdint.h>

#define BC250_ALLOC_MAGIC   0x41324342u /* "BC2A" */
#define BC250_CONTEXT_MAGIC 0x43324342u /* "BC2C" */
#define BC250_SUBMIT_MAGIC  0x53324342u /* "BC2S" */
#define BC250_CAPS_MAGIC    0x35324342u /* "BC25" */

/* bc250_umd_private::flags (offset 12) */
#define BC250_CAPS_F_MULTI_IB_SUBMIT 0x00000010u /* KMD accepts 1..16 IBs in BC2S */
#define BC250_SUBMIT_MAX_IBS         16u

/* bc250_umd_context_private::flags. Version 3 keeps the version 2 layout. */
#define BC250_CONTEXT_VERSION_COMPUTE 3u
#define BC250_C_COMPUTE               0x00000004u

/* bc250_umd_submit_private::flags (offset 12) */
#define BC250_S_PREAMBLE_FIRST        0x00000001u
#define BC250_S_NEED_CTX_SWITCH       0x00000002u
#define BC250_S_NO_MEM_SYNC           0x00000004u /* UMD guarantees GL2_BYPASS & CPU-coherent BOs are MTYPE_UC GTT */
#define BC250_SUBMIT_FLAG_NO_MEM_SYNC BC250_S_NO_MEM_SYNC

#define BC250_HEAP_GTT       0x2u
#define BC250_HEAP_VRAM      0x4u
#define BC250_IP_GFX         0u
#define BC250_IP_COMPUTE     1u /* AMDGPU_HW_IP_COMPUTE */
#define BC250_IP_VCN_UNIFIED 7u /* AMDGPU_HW_IP_VCN_ENC (unified queue) */

/* WDDM node 2: bc250kmd's compute node, one MEC queue. It takes BC2C and BC2S blobs
 * of BC250_IP_COMPUTE only, and node 0 takes BC250_IP_GFX only.
 * WDDM node 3: bc250kmd's VCN unified video node (decode + encode, BC250_IP_VCN_UNIFIED). */
#define BC250_COMPUTE_NODE 2u
#define BC250_VCN_NODE     3u

/* BC25 caps v3/v4 contract versions (exact wire offsets inside the 1472-byte struct). */
#define BC250_UMD_PRIVATE_VERSION     3u
#define BC250_UMD_PRIVATE_VERSION_VCN 4u
#define BC250_OFF_VCN_FW_VERSION      1412u
#define BC250_OFF_VCN_DEC_VERSION     1416u
#define BC250_OFF_VCN_ENC_VERSION     1420u
#define BC250_OFF_VCN_UNIFIED_QUEUES  1424u
#define BC250_OFF_VCN_NODE_ORDINAL    1428u

static inline bool
bc250_umd_private_version_supported(uint32_t version)
{
   return version == BC250_UMD_PRIVATE_VERSION || version == BC250_UMD_PRIVATE_VERSION_VCN;
}

#define BC250_A_EXACT_VA                   0x01u
#define BC250_A_SHARED                     0x08u
#define BC250_A_SCANOUT                    0x10u
#define BC250_A_HISTORY_BUFFER             0x20u
#define BC250_ALLOC_VERSION_HISTORY_BUFFER 4u

struct bc250_alloc_blob {
   uint32_t magic, version, size, flags;
   uint64_t alloc_size;
   uint64_t phys_alignment;
   uint32_t preferred_heap;
   uint32_t reserved0;
   uint64_t gem_flags;
   uint64_t requested_va;
   uint64_t va_size;
   uint64_t va_flags;
   uint64_t va_offset;
   uint32_t metadata_size;
   uint32_t metadata[16];
   uint32_t reserved[11];
};

struct bc250_context_blob {
   uint32_t magic, version, size, flags;
   uint32_t ip_type, ip_instance, ring, priority, stable_pstate;
   uint32_t reserved[7];
   uint32_t node_ordinal;
   uint32_t reserved_v2[3];
};

struct bc250_ib_blob {
   uint64_t va_start;
   uint32_t ib_bytes;
   uint32_t ip_type;
   uint32_t ip_instance;
   uint32_t ring;
   uint32_t ib_flags;
   uint32_t reserved;
};

struct bc250_submit_blob {
   uint32_t magic, version, size, flags;
   uint32_t ip_type;
   uint32_t num_ibs;
   uint64_t fence_va;
   uint64_t fence_value;
   struct bc250_ib_blob ib[16];
};

#endif
