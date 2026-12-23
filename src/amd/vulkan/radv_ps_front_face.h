/*
 * Copyright 2026 amdgpu-wddm contributors
 *
/* Copyright (c) 2026 D-Ogi */
 * SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
 */

#ifndef RADV_PS_FRONT_FACE_H
#define RADV_PS_FRONT_FACE_H

#include <vulkan/vulkan_core.h>

/* The front face value that the fragment shader reads: the hardware input, or a constant. The values are those
 * of PS_STATE_FRONT_FACE_SELECT (radv_shader.h) and of ac_nir_lower_ps_early_options::force_front_face
 * (radv_shader_graphics.c), where the input value means that the draw-time selection decides.
 */
enum radv_ps_front_face {
   RADV_PS_FRONT_FACE_INPUT = 0,
   RADV_PS_FRONT_FACE_FRONT = 1,
   RADV_PS_FRONT_FACE_BACK = -1,
};

/* prim_vertices: the vertices per primitive that the last pre-rasterization stage emits (1 point, 2 line,
 * 3 triangle), 0 when unknown.
 *
 * Points and lines read TRUE. A triangle reads its face in every polygon mode: the polygon mode changes only the
 * final rasterization (Vulkan "Polygon Mode"; D3D11.3 15.12 and 15.13, wireframe), so it is not an input here.
 * The rasterizer gives the face of the triangle also for its edges and vertices, as radeonsi assumes for polygon
 * mode LINE and POINT on every generation. A constant replaces the input only when the cull mode leaves one face.
 */
static inline enum radv_ps_front_face
radv_ps_front_face_select(unsigned prim_vertices, VkCullModeFlags cull_mode)
{
   switch (prim_vertices) {
   case 1:
   case 2:
      return RADV_PS_FRONT_FACE_FRONT;
   case 3:
      if (cull_mode == VK_CULL_MODE_BACK_BIT)
         return RADV_PS_FRONT_FACE_FRONT;
      if (cull_mode == VK_CULL_MODE_FRONT_BIT)
         return RADV_PS_FRONT_FACE_BACK;
      return RADV_PS_FRONT_FACE_INPUT;
   default:
      return RADV_PS_FRONT_FACE_INPUT;
   }
}

#endif /* RADV_PS_FRONT_FACE_H */
