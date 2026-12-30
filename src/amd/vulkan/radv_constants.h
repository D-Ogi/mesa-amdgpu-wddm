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

#ifndef RADV_CONSTANTS_H
#define RADV_CONSTANTS_H

#define ATI_VENDOR_ID 0x1002
#ifdef HAVE_AMDGPU_VIRTIO
#define VIRTGPU_PCI_VENDOR_ID 0x1af4
#endif

#define MAX_VBS                        32
#define MAX_VERTEX_ATTRIBS             32
#define MAX_RTS                        8
#define MAX_VIEWPORTS                  16
#define MAX_SCISSORS                   16
#define MAX_DISCARD_RECTANGLES         4
#define MAX_SAMPLE_LOCATIONS           32
#define MAX_PUSH_CONSTANTS_SIZE        256
/* Push data of VK_EXT_descriptor_heap (maxPushDataSize). Push constants and push data are one space of the command
 * buffer, so it has this size, and push constants (maxPushConstantsSize) use the first MAX_PUSH_CONSTANTS_SIZE bytes
 * of it.
 * A D3D12 driver must accept root signatures of up to 128 DWORDs: 64 for the application and up to 64 more that the
 * system adds for instrumentation. A D3D12 implementation on descriptor heaps keeps the root arguments in push data,
 * so the push data holds 512 bytes.
 */
#define MAX_PUSH_DATA_SIZE             512
#if MAX_PUSH_DATA_SIZE < MAX_PUSH_CONSTANTS_SIZE
#error "maxPushDataSize must be at least maxPushConstantsSize"
#endif
#define MAX_PUSH_DESCRIPTORS           32
#define MAX_DYNAMIC_UNIFORM_BUFFERS    16
#define MAX_DYNAMIC_STORAGE_BUFFERS    8
#define MAX_DYNAMIC_BUFFERS            (MAX_DYNAMIC_UNIFORM_BUFFERS + MAX_DYNAMIC_STORAGE_BUFFERS)
#define MAX_SAMPLES_LOG2               4
#define NUM_META_FS_KEYS               12
#define MAX_SO_STREAMS                 4
#define MAX_SO_BUFFERS                 4
#define MAX_SO_OUTPUTS                 128
#define MAX_INLINE_UNIFORM_BLOCK_SIZE  (4ull * 1024 * 1024)
#define MAX_INLINE_UNIFORM_BLOCK_COUNT 64
#define MAX_BIND_POINTS                3 /* compute + graphics + raytracing */

#define NUM_DEPTH_CLEAR_PIPELINES      2
#define NUM_DEPTH_DECOMPRESS_PIPELINES 3
#define MAX_FRAMEBUFFER_WIDTH          (1u << 14)
#define MAX_FRAMEBUFFER_HEIGHT         (1u << 14)

#define RADV_BUFFER_UPDATE_THRESHOLD 1024

/* descriptor index into scratch ring offsets */
#define RING_SCRATCH             0
#define RING_ESGS_VS             1
#define RING_ESGS_GS             2
#define RING_GSVS_VS             3
#define RING_GSVS_GS             4
#define RING_HS_TESS_FACTOR      5
#define RING_HS_TESS_OFFCHIP     6
#define RING_TS_DRAW             7
#define RING_TS_PAYLOAD          8
#define RING_MS_SCRATCH          9
#define RING_PS_ATTR             10
#define RING_PS_SAMPLE_POSITIONS 11

#define SI_GS_PER_ES 128

/* max number of descriptor sets */
#define MAX_SETS 32

/* Make sure everything is addressable by a signed 32-bit int, and
 * our largest descriptors are 96 bytes.
 */
#define RADV_MAX_PER_SET_DESCRIPTORS ((1ull << 31) / 96)

/* Our buffer size fields allow only 2**32 - 1. We round that down to a multiple
 * of 4 bytes so we can align buffer sizes up.
 */
#define RADV_MAX_MEMORY_ALLOCATION_SIZE 0xFFFFFFFCull

/* VK_EXT_shader_long_vector: vtn lowers vectors with more than four components to arrays. */
#define RADV_MAX_VECTOR_COMPONENTS 1024

/* Number of invocations in each subgroup. */
#define RADV_SUBGROUP_SIZE 64

/* The spec requires this to be 32. */
#define RADV_RT_HANDLE_SIZE 32

#define RADV_MAX_HIT_ATTRIB_SIZE   32
#define RADV_MAX_HIT_ATTRIB_DWORDS (RADV_MAX_HIT_ATTRIB_SIZE / 4)

/* A hit object trace (VK_EXT_ray_tracing_invocation_reorder) sets this internal ray flag. The traversal shader then
 * writes the hit or the miss to the hit attribute storage and does not call a closest-hit or miss shader. The API
 * ray flags use bits 0-10 and the cull mask uses bits 24-31.
 */
#define RADV_RAY_FLAG_HIT_OBJECT_RECORD (1u << 23)
#define RADV_RAY_FLAGS_API_MASK         0x7fffffu

/* Kinds of a hit object. */
#define RADV_HIT_OBJECT_KIND_EMPTY 0
#define RADV_HIT_OBJECT_KIND_HIT   1
#define RADV_HIT_OBJECT_KIND_MISS  2

/* Hit attribute storage dwords that a hit object trace returns, after the attribute dwords. Only the kind is valid
 * for a miss.
 */
enum radv_hit_object_record_dword {
   RADV_HIT_OBJECT_RECORD_KIND = RADV_MAX_HIT_ATTRIB_DWORDS,
   RADV_HIT_OBJECT_RECORD_SBT_INDEX,
   RADV_HIT_OBJECT_RECORD_TMAX,
   RADV_HIT_OBJECT_RECORD_PRIMITIVE_ADDR_LO,
   RADV_HIT_OBJECT_RECORD_PRIMITIVE_ADDR_HI,
   RADV_HIT_OBJECT_RECORD_PRIMITIVE_ID,
   RADV_HIT_OBJECT_RECORD_INSTANCE_ADDR_LO,
   RADV_HIT_OBJECT_RECORD_INSTANCE_ADDR_HI,
   RADV_HIT_OBJECT_RECORD_GEOMETRY_ID_AND_FLAGS,
   RADV_HIT_OBJECT_RECORD_HIT_KIND,
   RADV_HIT_OBJECT_RECORD_END,
};

#define RADV_SHADER_ALLOC_ALIGNMENT      256
#define RADV_SHADER_ALLOC_MIN_ARENA_SIZE (256 * 1024)
/* 256 KiB << 5 = 8 MiB */
#define RADV_SHADER_ALLOC_MAX_ARENA_SIZE_SHIFT 5u
#define RADV_SHADER_ALLOC_MIN_SIZE_CLASS       8
#define RADV_SHADER_ALLOC_MAX_SIZE_CLASS       15
#define RADV_SHADER_ALLOC_NUM_FREE_LISTS       (RADV_SHADER_ALLOC_MAX_SIZE_CLASS - RADV_SHADER_ALLOC_MIN_SIZE_CLASS + 1)

#define PERF_CTR_MAX_PASSES      512
#define PERF_CTR_BO_PASS_OFFSET  16
#define PERF_CTR_BO_LOCK_OFFSET  0
#define PERF_CTR_BO_FENCE_OFFSET 8

/* The maximum number of in-flight uploads (radv_shader_dma_submission) when asynchronous shader
 * upload is used.
 */
#define RADV_SHADER_UPLOAD_CS_COUNT 32

/* Shader GDS counters:
 *   offset 0            - number of primitives generated by geometry shader invocations
 *   offset 4            - number of geometry shader invocations
 *   offset 8 |12|16|20  - generated primitive counter for stream 0|1|2|3
 *   offset 24|28|32|36  - written primitive counter for stream 0|1|2|3
 *
 * Mesh shader GDS counters:
 *   offset 40 - number of mesh shader invocations
 *   offset 44 - number of mesh shader generated primitives
 *
 * Task shader GDS counter:
 *   offset 48 - number of task shader invocations
 *
 * BC-250 (GFX1013) HW NGG mesh workgroup counter:
 *   offset 52 - number of HW NGG mesh workgroups (cancels IA/VS/GS stat leak)
 *
 * BC-250 (GFX1013) software VRS Tier 1 skipped fine-pixel PS invocation counter:
 *   offset 56 - number of skipped fine PS invocations (subtracted from PSInvocations)
 */
#define RADV_SHADER_QUERY_GS_PRIM_EMIT_OFFSET     0
#define RADV_SHADER_QUERY_GS_INVOCATION_OFFSET    4
#define RADV_SHADER_QUERY_PRIM_GEN_OFFSET(stream) (8 + stream * 4)
#define RADV_SHADER_QUERY_PRIM_XFB_OFFSET(stream) (24 + stream * 4)
#define RADV_SHADER_QUERY_MS_INVOCATION_OFFSET    40
#define RADV_SHADER_QUERY_MS_PRIM_GEN_OFFSET      44
#define RADV_SHADER_QUERY_TS_INVOCATION_OFFSET    48
#define RADV_SHADER_QUERY_BC250_MESH_HW_WG_OFFSET 52
#define RADV_SHADER_QUERY_PS_VRS_SKIPPED_OFFSET   56

/* Size of the buffer for emulated queries using SSBO atomics on GFX11+ and GDS-free GFX10/GFX10.3. */
#define RADV_SHADER_QUERY_BUF_SIZE (RADV_SHADER_QUERY_PS_VRS_SKIPPED_OFFSET + 4)

/* Number of samples for line smooth lowering (hw requirement). */
#define RADV_NUM_SMOOTH_AA_SAMPLES 4

/* Size of the temporary buffer allocated for transfer queue copy command workarounds.
 * The size is chosen so that it can fit two lines of (1 << 14) blocks at 16 bytes per pixel.
 */
#define RADV_SDMA_TRANSFER_TEMP_BYTES (2 * (1 << 14) * 16)

/* Padding for the temporary buffer size before the actual contents on SDMA2-3.
 * The size is chosen to be 1 microtile at 16 bytes per pixel.
 */
#define RADV_SDMA_TRANSFER_TEMP_PAD_BYTES_SDMA2 (8 * 8 * 16)

#define RADV_VERT_ATTRIB_MAX MAX2(VERT_ATTRIB_MAX, VERT_ATTRIB_GENERIC0 + MAX_VERTEX_ATTRIBS)

/* Descriptor sizes */
#define RADV_SAMPLER_DESC_SIZE            16
#define RADV_STORAGE_IMAGE_DESC_SIZE      32
#define RADV_BUFFER_DESC_SIZE             16
#define RADV_TEXEL_BUFFER_DESC_SIZE_GFX13 32 /* 5 DWORDs padded to 8 DWORDs for alignment */
#define RADV_ACCEL_STRUCT_DESC_SIZE       16

/* Descriptor heaps */
#define RADV_HEAP_RESOURCE 0
#define RADV_HEAP_SAMPLER  1

/* Number of descriptor heaps */
#define RADV_MAX_HEAPS (RADV_HEAP_SAMPLER + 1)

#define RADV_MAX_SHADER_ABORT_MESSAGE_SIZE 65536

/* Don't use 4K alignment for sparse because 4K pages (both sparse and non-sparse) are super slow. */
#define RADV_SPARSE_BUFFER_ALIGNMENT (64 * 1024)

#endif /* RADV_CONSTANTS_H */
