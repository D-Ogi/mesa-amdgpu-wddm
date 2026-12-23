/* Copyright (c) 2026 D-Ogi */
/* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 */
/*
 * Copyright 2026 amdgpu-wddm contributors
 *
 * Host test of radv_ps_front_face.h (BD-431): the front face value of the fragment shader. No GPU, no Vulkan
 * device.
 *
 * Contract:
 * - Vulkan FrontFacing (chapters/interfaces.adoc): non-zero for a front-facing polygon primitive or for a
 *   non-polygon primitive, zero for a back-facing polygon primitive. The polygon mode changes only the final
 *   rasterization of a polygon (chapters/primsrast.adoc, Polygon Mode): a triangle drawn as lines or points
 *   stays a polygon primitive.
 * - D3D11.3 functional specification 15.12 and 15.13: lines and points give TRUE; a triangle in wireframe mode
 *   gives the same IsFrontFace as in solid mode.
 * The hardware input is correct for a triangle in each polygon mode; for points and lines the driver gives the
 * constant TRUE. A constant replaces the input of a triangle only when the cull mode leaves one face.
 * In the static selection the input value means "decide at draw time" (PS_STATE_FRONT_FACE_SELECT).
 *
 * Usage: radv_ps_front_face_test [test] [--negative-control]
 * No test name runs all tests. The negative control inverts each expectation; every check must then fail.
 */
#include "../radv_ps_front_face.h"

#include <stdbool.h>
#include <stdio.h>
#include <string.h>

static int failures;
static int checks;
static bool invert;

#define ARRAY_LEN(a) (sizeof(a) / sizeof((a)[0]))

/* The vertices per primitive that the polygon mode makes from a triangle: 0 unknown (dynamic state), 1 point,
 * 2 line, 3 fill. The polygon mode is a dimension of the contract, not an input of the selection.
 */
static const unsigned polygon_modes[] = {0, 1, 2, 3};

static const VkCullModeFlags cull_modes[] = {VK_CULL_MODE_NONE, VK_CULL_MODE_FRONT_BIT, VK_CULL_MODE_BACK_BIT,
                                             VK_CULL_MODE_FRONT_AND_BACK};

static enum radv_ps_front_face
select_face(unsigned prim_vertices, unsigned polygon_vertices, VkCullModeFlags cull_mode)
{
   (void)polygon_vertices;
   return radv_ps_front_face_select(prim_vertices, cull_mode);
}

static void
report(bool ok, const char *what, unsigned prim_vertices, unsigned polygon_vertices, VkCullModeFlags cull_mode,
       enum radv_ps_front_face got)
{
   checks++;
   if (ok == invert) {
      failures++;
      printf("FAIL %s prim_vertices=%u polygon_vertices=%u cull=%u: got %d\n", what, prim_vertices,
             polygon_vertices, (unsigned)cull_mode, (int)got);
   } else {
      printf("PASS %s prim_vertices=%u polygon_vertices=%u cull=%u: %d\n", what, prim_vertices, polygon_vertices,
             (unsigned)cull_mode, (int)got);
   }
}

/* What the contract allows for a primitive class and a cull mode. */
static bool
contract_allows(unsigned prim_vertices, VkCullModeFlags cull_mode, enum radv_ps_front_face got)
{
   switch (prim_vertices) {
   case 1:
   case 2:
      return got == RADV_PS_FRONT_FACE_FRONT;
   case 3:
      switch (cull_mode) {
      case VK_CULL_MODE_NONE:
         return got == RADV_PS_FRONT_FACE_INPUT; /* both faces reach the fragment shader */
      case VK_CULL_MODE_FRONT_BIT:
         return got == RADV_PS_FRONT_FACE_INPUT || got == RADV_PS_FRONT_FACE_BACK;
      case VK_CULL_MODE_BACK_BIT:
         return got == RADV_PS_FRONT_FACE_INPUT || got == RADV_PS_FRONT_FACE_FRONT;
      default:
         return true; /* no fragment */
      }
   default:
      return got == RADV_PS_FRONT_FACE_INPUT; /* unknown class: decided at draw time */
   }
}

static void
check_contract(unsigned prim_vertices, unsigned polygon_vertices)
{
   for (unsigned c = 0; c < ARRAY_LEN(cull_modes); c++) {
      const enum radv_ps_front_face got = select_face(prim_vertices, polygon_vertices, cull_modes[c]);
      report(contract_allows(prim_vertices, cull_modes[c], got), "contract", prim_vertices, polygon_vertices,
             cull_modes[c], got);
   }
}

/* Points and lines: TRUE, whatever the cull mode (it does not apply to them) and the polygon mode. */
static void
test_points_and_lines(void)
{
   for (unsigned prim_vertices = 1; prim_vertices <= 2; prim_vertices++)
      for (unsigned p = 0; p < ARRAY_LEN(polygon_modes); p++)
         check_contract(prim_vertices, polygon_modes[p]);
}

/* Triangles in solid mode and with a polygon mode that is dynamic state. */
static void
test_triangles_solid(void)
{
   check_contract(3, 3);
   check_contract(3, 0);
}

/* BD-431: a triangle in wireframe mode (polygon mode LINE) or in point mode gives the face of the triangle, as
 * in solid mode. HLK "WGF11 Pixel Shader", group IsFrontFace: FillMode WIREFRAME with CullMode NONE or FRONT
 * read TRUE for a back face.
 */
static void
test_triangles_wireframe_and_points(void)
{
   check_contract(3, 2);
   check_contract(3, 1);
}

/* A pipeline library without the pre-rasterization stages does not know the class: decide at draw time. */
static void
test_unknown_primitive(void)
{
   for (unsigned p = 0; p < ARRAY_LEN(polygon_modes); p++)
      check_contract(0, polygon_modes[p]);
}

/* Design, within the contract: when the cull mode leaves one face of a triangle, the selection is that constant
 * in every polygon mode, so that the compiler removes the load of the input.
 */
static void
test_constant_when_one_face_culled(void)
{
   for (unsigned p = 0; p < ARRAY_LEN(polygon_modes); p++) {
      enum radv_ps_front_face got = select_face(3, polygon_modes[p], VK_CULL_MODE_BACK_BIT);
      report(got == RADV_PS_FRONT_FACE_FRONT, "constant", 3, polygon_modes[p], VK_CULL_MODE_BACK_BIT, got);
      got = select_face(3, polygon_modes[p], VK_CULL_MODE_FRONT_BIT);
      report(got == RADV_PS_FRONT_FACE_BACK, "constant", 3, polygon_modes[p], VK_CULL_MODE_FRONT_BIT, got);
   }
}

/* The values are those of the PS_STATE field and of the static selection: 0 input, 1 front, -1 back. */
static void
test_encoding(void)
{
   report(RADV_PS_FRONT_FACE_INPUT == 0, "encoding input", 0, 0, 0, RADV_PS_FRONT_FACE_INPUT);
   report(RADV_PS_FRONT_FACE_FRONT == 1, "encoding front", 0, 0, 0, RADV_PS_FRONT_FACE_FRONT);
   report(RADV_PS_FRONT_FACE_BACK == -1, "encoding back", 0, 0, 0, RADV_PS_FRONT_FACE_BACK);
}

static const struct {
   const char *name;
   void (*fn)(void);
} tests[] = {
   {"points_and_lines", test_points_and_lines},
   {"triangles_solid", test_triangles_solid},
   {"triangles_wireframe_and_points", test_triangles_wireframe_and_points},
   {"unknown_primitive", test_unknown_primitive},
   {"constant_when_one_face_culled", test_constant_when_one_face_culled},
   {"encoding", test_encoding},
};

int
main(int argc, char **argv)
{
   const char *only = NULL;
   for (int i = 1; i < argc; i++) {
      if (!strcmp(argv[i], "--negative-control"))
         invert = true;
      else
         only = argv[i];
   }
   int failed_tests = 0, run = 0;
   for (unsigned i = 0; i < ARRAY_LEN(tests); i++) {
      if (only && strcmp(only, tests[i].name))
         continue;
      const int before = failures;
      tests[i].fn();
      run++;
      if (failures != before)
         failed_tests++;
   }
   if (!run) {
      printf("FAIL no test named %s\n", only);
      return 2;
   }
   printf("radv_ps_front_face_test: tests=%d, checks=%d, failures=%d%s\n", run, checks, failures,
          invert ? " (negative control)" : "");
   if (invert)
      return failures == checks ? 0 : 1;
   return failed_tests ? 1 : 0;
}
