/* Copyright (c) 2026 D-Ogi */
/* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
 * Private hosted-driver contract (BD-430): the address equations of a device and the layout of an image.
 *
 * This is not a Vulkan extension. The D3D12 driver of this project keeps a texture that the CPU can see in the
 * tiling that the GPU uses, and describes that tiling to the D3D12 runtime as swizzle patterns
 * (D3D12DDI_SWIZZLE_PATTERN_DESC_0022), so that the runtime can copy the bytes of the texture itself. The
 * vkd3d-proton engine of that driver reads the tiling through these queries, which it gets with
 * vk_icdGetInstanceProcAddr and a NULL instance. The engine keeps its own copy of these declarations; the names,
 * the revision and the layouts are the contract. The layouts have no pointer, so they are the same for x86 and
 * x64 (the static asserts at the end).
 *
 * bc250GetSurfaceEquations(physical_device, info, equations):
 *   The equation table of the addrlib of the device. The first info->capacity equations go to equations, which
 *   may be NULL when info->capacity is 0. info->count receives the number of equations of the device.
 *   VK_SUCCESS                      every equation was copied.
 *   VK_INCOMPLETE                   info->capacity is smaller than info->count; capacity equations were copied.
 *   VK_ERROR_FEATURE_NOT_PRESENT    the device is below GFX10 or has no addrlib equations; info->count is 0.
 *   VK_ERROR_INITIALIZATION_FAILED  a NULL argument (equations only when info->capacity is not 0), or
 *                                   info->revision or info->size other than BC250_SURFACE_REVISION and
 *                                   sizeof(*info). Nothing is written.
 *
 * bc250GetImageSurface(device, image, out):
 *   The layout of the single-plane colour surface of the image as addrlib computes it: the swizzle mode, the
 *   swizzle block, the equation (an index into the table of bc250GetSurfaceEquations), the pipe and bank XOR,
 *   the ADDR2_MIP_INFO / ADDR3_MIP_INFO of each mip level, and the compression metadata that the image has.
 *   Address bit b of an element in its swizzle block is the XOR of the valid terms of bit b, with X in bytes
 *   (x times bpe), Y in element rows and Z the array layer or the depth slice.
 *   VK_SUCCESS                      out is the layout of the image.
 *   VK_ERROR_FEATURE_NOT_PRESENT    the image has more than one plane, a depth or stencil aspect, more than one
 *                                   sample or a DRM format modifier; or addrlib does not give the layout that
 *                                   the image has, or no equation for a mode other than LINEAR; or the device
 *                                   is below GFX10. The outputs are 0.
 *   VK_ERROR_INITIALIZATION_FAILED  a NULL argument, or out->revision or out->size other than
 *                                   BC250_SURFACE_REVISION and sizeof(*out). Nothing is written.
 *
 * bc250GetImagePlaneSurface(device, image, plane, out_plane_count, out):
 *   Per-plane extension of bc250GetImageSurface supporting 1..BC250_SURFACE_MAX_PLANES contiguous colour planes
 *   (e.g. NV12, P010, P016, 3-plane YUV, as well as single-plane formats). Uses the identical bc250_image_surface
 *   structure (revision 1, 904 bytes) with per-plane surface_offset, dimensions, swizzle, equation and metadata.
 *   When out_plane_count is non-NULL it receives image->plane_count on VK_SUCCESS and 0 on failure.
 *   Refuses disjoint multi-plane images and plane >= image->plane_count with VK_ERROR_FEATURE_NOT_PRESENT.
 *
 * Supported across GFX10, GFX10.3, GFX11, GFX11.5, GFX12 and newer (Addr2 on GFX10..GFX11.x, Addr3 on GFX12+).
 * All three queries read state only: no kernel call, no lock that a submission holds.
 */
#ifndef RADV_BC250_SURFACE_H
#define RADV_BC250_SURFACE_H

#include <stddef.h>
#include <stdint.h>
#include <vulkan/vulkan_core.h>

#define BC250_SURFACE_EQUATIONS_QUERY_NAME   "bc250GetSurfaceEquations"
#define BC250_IMAGE_SURFACE_QUERY_NAME       "bc250GetImageSurface"
#define BC250_IMAGE_PLANE_SURFACE_QUERY_NAME "bc250GetImagePlaneSurface"
#define BC250_SURFACE_REVISION               1u
#define BC250_SURFACE_EQUATION_BITS          20u /* ADDR_MAX_EQUATION_BIT */
#define BC250_SURFACE_EQUATION_TERMS         5u  /* ADDR_MAX_EQUATION_COMP: the address bit and four XOR terms */
#define BC250_SURFACE_MAX_LEVELS             17u /* RADEON_SURF_MAX_LEVELS */
#define BC250_SURFACE_MAX_PLANES             3u  /* 1..3 contiguous colour planes (e.g. NV12, P010, P016, I420) */
#define BC250_SURFACE_NO_EQUATION            0xffffffffu

#define BC250_SURFACE_EQUATION_STACKED_DEPTH_SLICES 0x1u

#define BC250_SURFACE_METADATA_DCC   0x1u
#define BC250_SURFACE_METADATA_CMASK 0x2u
#define BC250_SURFACE_METADATA_FMASK 0x4u
#define BC250_SURFACE_METADATA_HTILE 0x8u

/* One source bit: channel 0 X in bytes, 1 Y, 2 Z, 3 the sample; index is the bit of that coordinate. */
struct bc250_surface_term {
   uint8_t valid;
   uint8_t channel;
   uint8_t index;
   uint8_t reserved;
};

struct bc250_surface_equation {
   uint32_t num_bits;
   uint32_t flags; /* BC250_SURFACE_EQUATION_* */
   struct bc250_surface_term terms[BC250_SURFACE_EQUATION_TERMS][BC250_SURFACE_EQUATION_BITS];
};

struct bc250_surface_equations {
   uint32_t revision; /* in: BC250_SURFACE_REVISION */
   uint32_t size;     /* in: sizeof(struct bc250_surface_equations) */
   uint32_t capacity; /* in: entries of the equations array */
   uint32_t count;    /* out: the equations of the device */
};

/* ADDR2_MIP_INFO of one mip level. */
struct bc250_surface_level {
   uint64_t offset;             /* of the level in the surface (a LINEAR surface) */
   uint64_t macro_block_offset; /* of the swizzle block that holds the level, or of its mip tail */
   uint32_t pitch;              /* elements */
   uint32_t height;             /* elements */
   uint32_t depth;
   uint32_t mip_tail_offset;    /* bytes, in the mip tail */
   uint32_t mip_tail_x;         /* elements, in the mip tail */
   uint32_t mip_tail_y;
   uint32_t mip_tail_z;
   uint32_t reserved;
};

struct bc250_image_surface {
   uint32_t revision;          /* in: BC250_SURFACE_REVISION */
   uint32_t size;              /* in: sizeof(struct bc250_image_surface) */
   uint32_t swizzle_mode;      /* AddrSwizzleMode; 0 is LINEAR */
   uint32_t resource_type;     /* AddrResourceType: 0 1D, 1 2D, 2 3D */
   uint32_t bpe;               /* bytes of one element */
   uint32_t element_width;     /* texels of one element: 4 x 4 for a block-compressed format */
   uint32_t element_height;
   uint32_t equation_index;    /* in the table of bc250GetSurfaceEquations, or BC250_SURFACE_NO_EQUATION */
   uint32_t tile_swizzle;      /* the pipe and bank XOR of the surface (radeon_surf::tile_swizzle) */
   uint32_t block_width;       /* the swizzle block: elements, rows and slices */
   uint32_t block_height;
   uint32_t block_slices;
   uint32_t first_mip_in_tail; /* level_count when no level is in a mip tail */
   uint32_t level_count;
   uint32_t slice_count;       /* array layers, or the depth of a 3D image */
   uint32_t metadata;          /* BC250_SURFACE_METADATA_* that the image has */
   uint64_t surface_size;
   uint64_t slice_size;
   uint64_t surface_offset;    /* of the main surface in the memory of the image */
   struct bc250_surface_level levels[BC250_SURFACE_MAX_LEVELS];
};

#if defined(__cplusplus)
#define BC250_SURFACE_STATIC_ASSERT static_assert
#else
#define BC250_SURFACE_STATIC_ASSERT _Static_assert
#endif
BC250_SURFACE_STATIC_ASSERT(sizeof(struct bc250_surface_term) == 4, "bc250_surface_term layout");
BC250_SURFACE_STATIC_ASSERT(sizeof(struct bc250_surface_equation) == 408, "bc250_surface_equation layout");
BC250_SURFACE_STATIC_ASSERT(sizeof(struct bc250_surface_equations) == 16, "bc250_surface_equations layout");
BC250_SURFACE_STATIC_ASSERT(sizeof(struct bc250_surface_level) == 48, "bc250_surface_level layout");
BC250_SURFACE_STATIC_ASSERT(offsetof(struct bc250_image_surface, surface_size) == 64, "bc250_image_surface layout");
BC250_SURFACE_STATIC_ASSERT(offsetof(struct bc250_image_surface, levels) == 88, "bc250_image_surface layout");
BC250_SURFACE_STATIC_ASSERT(sizeof(struct bc250_image_surface) == 904, "bc250_image_surface layout");
#undef BC250_SURFACE_STATIC_ASSERT

typedef VkResult (VKAPI_PTR *PFN_bc250_get_surface_equations)(VkPhysicalDevice physical_device,
                                                              struct bc250_surface_equations *info,
                                                              struct bc250_surface_equation *equations);
typedef VkResult (VKAPI_PTR *PFN_bc250_get_image_surface)(VkDevice device, VkImage image,
                                                          struct bc250_image_surface *out);
typedef VkResult (VKAPI_PTR *PFN_bc250_get_image_plane_surface)(VkDevice device, VkImage image, uint32_t plane,
                                                                uint32_t *out_plane_count,
                                                                struct bc250_image_surface *out);

#if defined(AMDGPU_WDDM_LAB_FLAVOUR) && defined(_WIN64) && defined(__x86_64__)
/* Private x64 hosted contract. Prepend the same node to the image description
 * for creation and the device memory query. A successful surface query is
 * required on each image before sharing. Ordinary creation is not a receipt.
 */
#define BC250_WINDOW_IMAGE_TYPE ((VkStructureType)0x7fbc2526)
#define BC250_WINDOW_IMAGE_QUERY_NAME "bc250GetWindowImageSurfaceV1"

struct bc250_window_image {
   VkStructureType sType;
   const void *pNext;
   uint32_t revision;
   uint32_t size;
};

#ifdef __cplusplus
static_assert(sizeof(struct bc250_window_image) == 24, "window image request size");
#else
_Static_assert(sizeof(struct bc250_window_image) == 24, "window image request size");
#endif

VKAPI_ATTR VkResult VKAPI_CALL radv_bc250_get_window_image_surface(VkDevice device, VkImage image,
                                                                    struct bc250_image_surface *out);
#endif

/* RADV's entries (radv_bc250_surface.c), which radv_GetInstanceProcAddr gives for the three names. */
VKAPI_ATTR VkResult VKAPI_CALL radv_bc250_get_surface_equations(VkPhysicalDevice physical_device,
                                                                struct bc250_surface_equations *info,
                                                                struct bc250_surface_equation *equations);
VKAPI_ATTR VkResult VKAPI_CALL radv_bc250_get_image_surface(VkDevice device, VkImage image,
                                                            struct bc250_image_surface *out);
VKAPI_ATTR VkResult VKAPI_CALL radv_bc250_get_image_plane_surface(VkDevice device, VkImage image, uint32_t plane,
                                                                  uint32_t *out_plane_count,
                                                                  struct bc250_image_surface *out);

#endif
