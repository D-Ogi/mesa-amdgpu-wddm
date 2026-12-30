/* Copyright (c) 2026 D-Ogi */
/* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 */
/*
 * Host tests of the RADV cooperative matrix support on each AMD IP level, in wave32 and wave64.
 *
 * 1. The extension, feature, SPIR-V capability and matrix property tables that a synthetic physical device
 *    reports for each IP level.
 * 2. radv_nir_lower_cooperative_matrix(): a lockstep evaluator runs the lowered shader for one subgroup. It checks
 *    that load, store, get_coordinate, use conversion and transpose agree on the row and the column of each element.
 * 3. The lane masks of the lowering have the ballot size of the API subgroup, which nir_lower_subgroups() expects.
 * 4. ACO selection of WMMA, transposed loads and float atomics on the IP levels that ACO supports.
 */

#include <stdarg.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ac_gpu_info.h"
#include "ac_nir.h"
#include "aco_interface.h"
#include "nir.h"
#include "nir_builder.h"
#include "nir_constant_expressions.h"
#include "radv_entrypoints.h"
#include "radv_instance.h"
#include "radv_nir.h"
#include "radv_physical_device.h"
#include "radv_shader.h"
#include "vk_physical_device.h"

static unsigned checks, failures;

#define CHECK(cond)                                                                                                    \
   do {                                                                                                                \
      checks++;                                                                                                        \
      if (!(cond)) {                                                                                                   \
         failures++;                                                                                                   \
         fprintf(stderr, "FAIL %s:%u: %s\n", __func__, __LINE__, #cond);                                               \
      }                                                                                                                \
   } while (0)

/* Prints the summary line of a test: "ok" when no check failed since the test started, else "FAIL". */
static void PRINTFLIKE(2, 3) report(unsigned failures_at_start, const char *format, ...)
{
   va_list args;
   va_start(args, format);
   printf("%s  ", failures == failures_at_start ? "ok" : "FAIL");
   vprintf(format, args);
   putchar('\n');
   va_end(args);
}

/* CHECK with a context line, for checks inside loops over IP levels and shapes. */
#define CHECKF(cond, ...)                                                                                              \
   do {                                                                                                                \
      checks++;                                                                                                        \
      if (!(cond)) {                                                                                                   \
         failures++;                                                                                                   \
         fprintf(stderr, "FAIL %s:%u: %s: ", __func__, __LINE__, #cond);                                               \
         fprintf(stderr, __VA_ARGS__);                                                                                 \
         fputc('\n', stderr);                                                                                          \
      }                                                                                                                \
   } while (0)

struct ip_level {
   const char *name;
   enum amd_gfx_level gfx_level;
   enum radeon_family family;
};

/* The IP levels with cooperative matrix support (radv_cooperative_matrix_enabled: GFX11 and later). RADV does not
 * accept GFX12_1 and GFX13 devices (radv_is_gpu_supported), but the lowering selects its layout from the IP level
 * alone, so the lowering tests include them.
 */
static const struct ip_level cmat_levels[] = {
   {"GFX11", GFX11, CHIP_NAVI31},  {"GFX11_5", GFX11_5, CHIP_STRIX_HALO}, {"GFX11_7", GFX11_7, CHIP_GFX1170},
   {"GFX12", GFX12, CHIP_GFX1201}, {"GFX12_1", GFX12_1, CHIP_GFX1210},    {"GFX13", GFX13, CHIP_GFX1310},
};

/* The IP levels with cooperative matrix support that ACO compiles for (aco_is_gpu_supported). */
static const struct ip_level aco_cmat_levels[] = {
   {"GFX11", GFX11, CHIP_NAVI31},
   {"GFX11_5", GFX11_5, CHIP_STRIX_HALO},
   {"GFX11_7", GFX11_7, CHIP_GFX1170},
   {"GFX12", GFX12, CHIP_GFX1201},
};

/*
 * 1. Extension, feature, SPIR-V capability and property tables.
 */

struct synthetic_pdev {
   struct radv_instance instance;
   struct radeon_winsys ws;
   struct radv_physical_device pdev;
};

static struct synthetic_pdev *
create_synthetic_pdev(enum amd_gfx_level gfx_level, enum radeon_family family, bool use_llvm,
                      uint64_t experimental_flags)
{
   struct synthetic_pdev *sp = calloc(1, sizeof(*sp));
   if (!sp)
      return NULL;

   sp->instance.vk.app_info.api_version = VK_API_VERSION_1_4;
   sp->instance.experimental_flags = experimental_flags;

   sp->pdev.vk.instance = &sp->instance.vk;
   sp->pdev.ws = &sp->ws;
   sp->pdev.use_llvm = use_llvm;
   sp->pdev.info.gfx_level = gfx_level;
   sp->pdev.info.family = family;
   sp->pdev.info.has_graphics = true;
   sp->pdev.info.ip[AMD_IP_GFX].num_queues = 1;
   sp->pdev.info.ip[AMD_IP_COMPUTE].num_queues = 1;
   /* force_vk_devicename is a char pointer, which driParseConfigFiles sets to the empty string on a real
    * device. radv_physical_device_get_properties calls strlen on it, so a null pointer faults there.
    */
   sp->pdev.drirc.debug.force_vk_devicename = (char *)"";
   ac_fill_compiler_info(&sp->pdev.info, NULL, false);

   radv_physical_device_get_supported_extensions(&sp->pdev, &sp->pdev.vk.supported_extensions);
   radv_physical_device_get_features(&sp->pdev, &sp->pdev.vk.supported_features);
   radv_physical_device_get_properties(&sp->pdev);
   return sp;
}

static bool
has_khr_prop(const VkCooperativeMatrixPropertiesKHR *props, uint32_t count, VkComponentTypeKHR a, VkComponentTypeKHR b,
             VkComponentTypeKHR c, bool saturate)
{
   for (uint32_t i = 0; i < count; i++) {
      if (props[i].MSize == 16 && props[i].NSize == 16 && props[i].KSize == 16 &&
          props[i].scope == VK_SCOPE_SUBGROUP_KHR && props[i].AType == a && props[i].BType == b &&
          props[i].CType == c && props[i].ResultType == c && !!props[i].saturatingAccumulation == saturate)
         return true;
   }
   return false;
}

struct ip_table_case {
   const char *name;
   enum amd_gfx_level gfx_level;
   enum radeon_family family;
   bool use_llvm;
   uint64_t experimental_flags;

   /* Extensions. */
   bool cmat; /* VK_KHR_cooperative_matrix and VK_EXT_cooperative_matrix_maintenance1 */
   bool float8;
   bool bfloat16;
   bool mixed_dot;

   /* VK_EXT_shader_atomic_float and VK_EXT_shader_atomic_float2 are exposed on every level. */
   bool buffer_f32_add;
   bool image_f32_add;
   bool buffer_f32_minmax;
   bool buffer_f64_minmax;
   bool image_f32_minmax;

   /* vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR and ...Properties2EXT counts. */
   uint32_t khr_count;
   uint32_t ext2_count;
   uint32_t ext2_saturating_count;
};

static void
test_ip_tables(void)
{
   const unsigned failures_at_start = failures;
   /* Per level: 12 int8 entries (4 of them saturating), 2 float16 entries, 2 more with bfloat16 and 4 float8
    * entries from GFX11_7 (fill_array_sizes_structs). The atomic float rows follow the ACO opcode tables:
    * global/buffer_atomic_add_f32 from GFX11, image_atomic_add_flt from GFX12, buffer/global_atomic_fmin from GFX10
    * (the _x2 forms not on GFX11 and later), image_atomic_fmin on GFX10, GFX10_3 and from GFX12.
    */
   static const struct ip_table_case cases[] = {
      {"GFX10 (gfx1013)", GFX10, CHIP_GFX1013, false, 0, false, false, false, false, false, false, true, true, true, 0,
       0, 0},
      /* A second family of the same level: the answers come from the IP level, not from the board. */
      {"GFX10 (navi10)", GFX10, CHIP_NAVI10, false, 0, false, false, false, false, false, false, true, true, true, 0, 0,
       0},
      {"GFX10_3", GFX10_3, CHIP_NAVI21, false, 0, false, false, false, true, false, false, true, true, true, 0, 0, 0},
      {"GFX11", GFX11, CHIP_NAVI31, false, 0, true, false, false, true, true, false, true, false, false, 14, 10, 4},
      {"GFX11_5", GFX11_5, CHIP_STRIX_HALO, false, 0, true, false, false, true, true, false, true, false, false, 14, 10,
       4},
      {"GFX11_7", GFX11_7, CHIP_GFX1170, false, 0, true, true, false, true, true, false, true, false, false, 18, 14, 4},
      {"GFX12", GFX12, CHIP_GFX1201, false, 0, true, true, true, true, true, true, true, false, true, 20, 16, 4},
      {"GFX12_1", GFX12_1, CHIP_GFX1210, false, 0, true, true, true, true, true, true, true, false, true, 20, 16, 4},
      {"GFX13", GFX13, CHIP_GFX1310, false, 0, true, true, true, true, true, true, true, false, true, 20, 16, 4},
      {"GFX12 with LLVM", GFX12, CHIP_GFX1201, true, 0, false, false, true, true, true, false, true, false, true, 0, 0,
       0},
      {"GFX11 with experimental bfloat16", GFX11, CHIP_NAVI31, false, RADV_EXPERIMENTAL_BFLOAT16, true, false, true,
       true, true, false, true, false, false, 16, 12, 4},
   };

   for (unsigned i = 0; i < ARRAY_SIZE(cases); i++) {
      const struct ip_table_case *c = &cases[i];
      struct synthetic_pdev *sp = create_synthetic_pdev(c->gfx_level, c->family, c->use_llvm, c->experimental_flags);
      CHECK(sp != NULL);
      if (!sp)
         continue;

      const struct vk_device_extension_table *ext = &sp->pdev.vk.supported_extensions;
      const struct vk_features *feat = &sp->pdev.vk.supported_features;
      const struct vk_properties *prop = &sp->pdev.vk.properties;
      const struct spirv_capabilities caps = vk_physical_device_get_spirv_capabilities(&sp->pdev.vk);

      CHECKF(ext->KHR_cooperative_matrix == c->cmat, "%s", c->name);
      CHECKF(ext->EXT_cooperative_matrix_maintenance1 == c->cmat, "%s", c->name);
      CHECKF(ext->EXT_shader_float8 == c->float8, "%s", c->name);
      CHECKF(ext->KHR_shader_bfloat16 == c->bfloat16, "%s", c->name);
      CHECKF(ext->VALVE_shader_mixed_float_dot_product == c->mixed_dot, "%s", c->name);
      CHECKF(ext->EXT_shader_atomic_float && ext->EXT_shader_atomic_float2, "%s", c->name);

      /* VK_EXT_shader_long_vector: the vector a thread multiplies a matrix by, in the Linear Algebra
       * interfaces of shader model 6.10, is a vector of more than four components. The D3D12 engine
       * asks for the feature for that shader model, and for 1024 components for shader model 6.9,
       * which 6.10 builds on (vkd3d-proton: libs/vkd3d/linear_algebra.c and libs/vkd3d/device.c, the
       * shader model 6.9 condition). The extension does not depend on the IP level, and the SPIR-V
       * capability follows the feature through vk.xml, so each level gets the same four answers. A
       * level that loses one of them loses the shader model.
       */
      CHECKF(ext->EXT_shader_long_vector, "%s", c->name);
      CHECKF(feat->longVector, "%s", c->name);
      CHECKF(caps.LongVectorEXT, "%s", c->name);
      CHECKF(prop->maxVectorComponents >= 1024, "%s: %u components", c->name, prop->maxVectorComponents);

      /* A feature structure of an extension that the device does not support is not valid in a query
       * (Vulkan fundamentals, "Each structure included in the pNext chain must be defined at runtime by ...
       * a supported device extension"), so the features are checked only where the extension is exposed.
       */
      if (c->cmat) {
         CHECKF(feat->cooperativeMatrix && !feat->cooperativeMatrixRobustBufferAccess, "%s", c->name);
         CHECKF(feat->cooperativeMatrixProperties2 && feat->cooperativeMatrixReductions &&
                   feat->cooperativeMatrixConversions && feat->cooperativeMatrixPerElementOperations &&
                   feat->cooperativeMatrixGetCoordinate,
                "%s", c->name);
         CHECKF(caps.CooperativeMatrixKHR && caps.CooperativeMatrixGetCoordinateEXT &&
                   caps.CooperativeMatrixConversionsEXT && caps.CooperativeMatrixReductionsEXT &&
                   caps.CooperativeMatrixPerElementOperationsEXT,
                "%s", c->name);
      }
      if (c->float8) {
         CHECKF(feat->shaderFloat8 && caps.Float8EXT, "%s", c->name);
         CHECKF(feat->shaderFloat8CooperativeMatrix == c->cmat, "%s", c->name);
      }
      if (c->bfloat16) {
         CHECKF(feat->shaderBFloat16Type && caps.BFloat16TypeKHR, "%s", c->name);
         CHECKF(feat->shaderBFloat16DotProduct == (c->gfx_level >= GFX12), "%s", c->name);
         CHECKF(feat->shaderBFloat16CooperativeMatrix == c->cmat, "%s", c->name);
      }
      if (c->mixed_dot) {
         CHECKF(feat->shaderMixedFloatDotProductFloat16AccFloat32, "%s", c->name);
         CHECKF(feat->shaderMixedFloatDotProductFloat16AccFloat16 == (c->gfx_level >= GFX11), "%s", c->name);
         CHECKF(feat->shaderMixedFloatDotProductBFloat16Acc == c->bfloat16, "%s", c->name);
         CHECKF(feat->shaderMixedFloatDotProductFloat8AccFloat32 == (c->gfx_level >= GFX11_7), "%s", c->name);
      }

      CHECKF(feat->shaderBufferFloat32Atomics && feat->shaderSharedFloat32Atomics && feat->shaderImageFloat32Atomics,
             "%s", c->name);
      CHECKF(feat->shaderBufferFloat32AtomicAdd == c->buffer_f32_add, "%s", c->name);
      CHECKF(feat->shaderSharedFloat32AtomicAdd, "%s", c->name);
      CHECKF(feat->shaderImageFloat32AtomicAdd == c->image_f32_add, "%s", c->name);
      CHECKF(!feat->shaderBufferFloat64AtomicAdd && !feat->shaderSharedFloat64AtomicAdd, "%s", c->name);
      CHECKF(!feat->shaderBufferFloat16Atomics && !feat->shaderSharedFloat16Atomics, "%s", c->name);
      CHECKF(feat->shaderBufferFloat32AtomicMinMax == c->buffer_f32_minmax, "%s", c->name);
      CHECKF(feat->shaderBufferFloat64AtomicMinMax == c->buffer_f64_minmax, "%s", c->name);
      CHECKF(feat->shaderSharedFloat32AtomicMinMax && feat->shaderSharedFloat64AtomicMinMax, "%s", c->name);
      CHECKF(feat->shaderImageFloat32AtomicMinMax == c->image_f32_minmax, "%s", c->name);
      CHECKF(caps.AtomicFloat32AddEXT, "%s", c->name);

      if (c->cmat) {
         VkPhysicalDevice handle = radv_physical_device_to_handle(&sp->pdev);
         VkCooperativeMatrixPropertiesKHR props[32];
         uint32_t count = 0;
         CHECK(radv_GetPhysicalDeviceCooperativeMatrixPropertiesKHR(handle, &count, NULL) == VK_SUCCESS);
         CHECKF(count == c->khr_count, "%s: %u entries", c->name, count);

         for (unsigned p = 0; p < ARRAY_SIZE(props); p++)
            props[p] = (VkCooperativeMatrixPropertiesKHR){.sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR};
         count = ARRAY_SIZE(props);
         CHECK(radv_GetPhysicalDeviceCooperativeMatrixPropertiesKHR(handle, &count, props) == VK_SUCCESS);

         CHECKF(has_khr_prop(props, count, VK_COMPONENT_TYPE_FLOAT16_KHR, VK_COMPONENT_TYPE_FLOAT16_KHR,
                             VK_COMPONENT_TYPE_FLOAT16_KHR, false),
                "%s", c->name);
         CHECKF(has_khr_prop(props, count, VK_COMPONENT_TYPE_FLOAT16_KHR, VK_COMPONENT_TYPE_FLOAT16_KHR,
                             VK_COMPONENT_TYPE_FLOAT32_KHR, false),
                "%s", c->name);
         CHECKF(has_khr_prop(props, count, VK_COMPONENT_TYPE_SINT8_KHR, VK_COMPONENT_TYPE_UINT8_KHR,
                             VK_COMPONENT_TYPE_SINT32_KHR, true),
                "%s", c->name);
         CHECKF(has_khr_prop(props, count, VK_COMPONENT_TYPE_UINT8_KHR, VK_COMPONENT_TYPE_UINT8_KHR,
                             VK_COMPONENT_TYPE_UINT32_KHR, false),
                "%s", c->name);
         /* The hardware saturates only a signed accumulator. */
         CHECKF(!has_khr_prop(props, count, VK_COMPONENT_TYPE_UINT8_KHR, VK_COMPONENT_TYPE_UINT8_KHR,
                              VK_COMPONENT_TYPE_UINT32_KHR, true),
                "%s", c->name);
         CHECKF(has_khr_prop(props, count, VK_COMPONENT_TYPE_FLOAT8_E4M3_EXT, VK_COMPONENT_TYPE_FLOAT8_E5M2_EXT,
                             VK_COMPONENT_TYPE_FLOAT32_KHR, false) == c->float8,
                "%s", c->name);
         CHECKF(has_khr_prop(props, count, VK_COMPONENT_TYPE_BFLOAT16_KHR, VK_COMPONENT_TYPE_BFLOAT16_KHR,
                             VK_COMPONENT_TYPE_FLOAT32_KHR, false) == c->bfloat16,
                "%s", c->name);

         VkPhysicalDeviceCooperativeMatrixInfo2EXT info2 = {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_INFO_2_EXT,
            .scope = VK_SCOPE_SUBGROUP_KHR,
         };
         count = 0;
         CHECK(radv_GetPhysicalDeviceCooperativeMatrixProperties2EXT(handle, &info2, &count, NULL) == VK_SUCCESS);
         CHECKF(count == c->ext2_count, "%s: %u entries", c->name, count);

         info2.flags = VK_COOPERATIVE_MATRIX_SATURATING_ACCUMULATION_BIT_EXT;
         count = 0;
         CHECK(radv_GetPhysicalDeviceCooperativeMatrixProperties2EXT(handle, &info2, &count, NULL) == VK_SUCCESS);
         CHECKF(count == c->ext2_saturating_count, "%s: %u entries", c->name, count);

         info2.flags = 0;
         info2.scope = VK_SCOPE_WORKGROUP_KHR;
         count = 0;
         CHECK(radv_GetPhysicalDeviceCooperativeMatrixProperties2EXT(handle, &info2, &count, NULL) == VK_SUCCESS);
         CHECKF(count == 0, "%s: %u workgroup entries", c->name, count);
      }

      free(sp);
   }
   report(failures_at_start, "extension, feature and property tables (%u levels)", (unsigned)ARRAY_SIZE(cases));
}

/*
 * 2. Lockstep evaluator of one subgroup.
 *
 * It runs the NIR that radv_nir_lower_cooperative_matrix() makes, after the shared memory and the function
 * temporaries are lowered: ALU instructions through nir_eval_const_opcode(), the cross-lane intrinsics of the
 * lowering with the semantics that ACO selects for them, shared memory, and if/else with a mask of active lanes.
 * Loops and other intrinsics are an error, never an approximation.
 */

#define EVAL_MAX_LANES 64

struct cmat_eval {
   unsigned wave_size;
   unsigned float_controls;
   nir_const_value *values; /* [def index][lane][component] */
   nir_block *last_block[EVAL_MAX_LANES];

   uint8_t *shared;
   uint8_t *shared_writes; /* number of writes per byte, saturated at 255 */
   unsigned shared_size;
   unsigned conflicting_writes;

   bool failed;
   char error[256];
};

static void
eval_fail(struct cmat_eval *e, const char *fmt, ...)
{
   if (e->failed)
      return;
   e->failed = true;
   va_list args;
   va_start(args, fmt);
   vsnprintf(e->error, sizeof(e->error), fmt, args);
   va_end(args);
}

static nir_const_value *
eval_value(struct cmat_eval *e, const nir_def *def, unsigned lane)
{
   return &e->values[((size_t)def->index * EVAL_MAX_LANES + lane) * NIR_MAX_VEC_COMPONENTS];
}

static uint64_t
eval_src(struct cmat_eval *e, nir_src src, unsigned lane, unsigned comp)
{
   return nir_const_value_as_uint(eval_value(e, src.ssa, lane)[comp], src.ssa->bit_size);
}

#define foreach_active_lane(lane, mask)                                                                                \
   for (unsigned lane = 0; lane < EVAL_MAX_LANES; lane++)                                                              \
      if ((mask) & (UINT64_C(1) << lane))

static void
eval_alu(struct cmat_eval *e, nir_alu_instr *alu, uint64_t active)
{
   const nir_op_info *info = &nir_op_infos[alu->op];

   /* The bit size argument of nir_eval_const_opcode() as nir_try_constant_fold_alu() computes it. */
   unsigned bit_size = 0;
   if (!nir_alu_type_get_type_size(info->output_type))
      bit_size = alu->def.bit_size;
   for (unsigned i = 0; i < info->num_inputs && !bit_size; i++) {
      if (!nir_alu_type_get_type_size(info->input_types[i]))
         bit_size = alu->src[i].src.ssa->bit_size;
   }
   if (!bit_size)
      bit_size = 32;

   foreach_active_lane(lane, active)
   {
      nir_const_value src[NIR_ALU_MAX_INPUTS][NIR_MAX_VEC_COMPONENTS];
      nir_const_value *srcs[NIR_ALU_MAX_INPUTS];
      memset(src, 0, sizeof(src));
      for (unsigned i = 0; i < info->num_inputs; i++) {
         const nir_const_value *v = eval_value(e, alu->src[i].src.ssa, lane);
         for (unsigned j = 0; j < nir_ssa_alu_instr_src_components(alu, i); j++)
            src[i][j] = v[alu->src[i].swizzle[j]];
         srcs[i] = src[i];
      }

      nir_const_value dest[NIR_MAX_VEC_COMPONENTS];
      memset(dest, 0, sizeof(dest));
      nir_eval_const_opcode(alu->op, dest, NULL, alu->def.num_components, bit_size, srcs, e->float_controls);
      memcpy(eval_value(e, &alu->def, lane), dest, sizeof(dest));
   }
}

static bool
eval_shared_range(struct cmat_eval *e, uint64_t offset, unsigned bytes)
{
   if (offset + bytes > e->shared_size) {
      eval_fail(e, "shared access at %u (%u bytes) is out of bounds", (unsigned)offset, bytes);
      return false;
   }
   return true;
}

/* Copies the value of each active lane from the lane that src_lane() names. */
static void
eval_cross_lane(struct cmat_eval *e, nir_intrinsic_instr *intr, uint64_t active, const unsigned *src_lane)
{
   nir_const_value tmp[EVAL_MAX_LANES][NIR_MAX_VEC_COMPONENTS];
   foreach_active_lane(lane, active)
   {
      if (src_lane[lane] >= e->wave_size) {
         eval_fail(e, "%s: lane %u reads lane %u of a wave%u", nir_intrinsic_infos[intr->intrinsic].name, lane,
                   src_lane[lane], e->wave_size);
         return;
      }
      memcpy(tmp[lane], eval_value(e, intr->src[0].ssa, src_lane[lane]), sizeof(tmp[lane]));
   }
   foreach_active_lane(lane, active) memcpy(eval_value(e, &intr->def, lane), tmp[lane], sizeof(tmp[lane]));
}

static void
eval_intrinsic(struct cmat_eval *e, nir_intrinsic_instr *intr, uint64_t active)
{
   unsigned src_lane[EVAL_MAX_LANES] = {0};

   switch (intr->intrinsic) {
   case nir_intrinsic_load_subgroup_invocation:
      foreach_active_lane(lane, active) eval_value(e, &intr->def, lane)[0] =
         nir_const_value_for_raw_uint(lane, intr->def.bit_size);
      break;

   case nir_intrinsic_inverse_ballot: {
      const unsigned mask_bits = intr->src[0].ssa->bit_size * intr->src[0].ssa->num_components;
      foreach_active_lane(lane, active)
      {
         if (lane >= mask_bits) {
            eval_fail(e, "inverse_ballot: %u-bit mask in lane %u", mask_bits, lane);
            return;
         }
         const unsigned comp_bits = intr->src[0].ssa->bit_size;
         const uint64_t mask = eval_src(e, intr->src[0], lane, lane / comp_bits);
         nir_const_value v;
         memset(&v, 0, sizeof(v));
         v.b = (mask >> (lane % comp_bits)) & 1;
         eval_value(e, &intr->def, lane)[0] = v;
      }
      break;
   }

   case nir_intrinsic_masked_swizzle_amd: {
      /* ds_swizzle bit mode within each group of 32 lanes, as emit_masked_swizzle() in ACO selects it. */
      const unsigned mask = nir_intrinsic_swizzle_mask(intr);
      const unsigned and_mask = mask & 0x1f, or_mask = (mask >> 5) & 0x1f, xor_mask = (mask >> 10) & 0x1f;
      foreach_active_lane(lane, active) src_lane[lane] =
         (lane & ~0x1fu) | ((((lane & 0x1f) & and_mask) | or_mask) ^ xor_mask);
      eval_cross_lane(e, intr, active, src_lane);
      break;
   }

   case nir_intrinsic_rotate: {
      /* The lane index of nir_lower_subgroups() for rotate. */
      unsigned cluster = nir_intrinsic_cluster_size(intr);
      if (!cluster)
         cluster = e->wave_size;
      foreach_active_lane(lane, active)
      {
         const unsigned delta = (unsigned)eval_src(e, intr->src[1], lane, 0);
         src_lane[lane] = ((lane + delta) & (cluster - 1)) + (lane & ~(cluster - 1));
      }
      eval_cross_lane(e, intr, active, src_lane);
      break;
   }

   case nir_intrinsic_load_shared: {
      const unsigned bytes = intr->def.bit_size / 8;
      foreach_active_lane(lane, active)
      {
         const uint64_t offset = eval_src(e, intr->src[0], lane, 0) + nir_intrinsic_base(intr);
         if (!eval_shared_range(e, offset, bytes * intr->def.num_components))
            return;
         for (unsigned c = 0; c < intr->def.num_components; c++) {
            uint64_t v = 0;
            memcpy(&v, e->shared + offset + c * bytes, bytes);
            eval_value(e, &intr->def, lane)[c] = nir_const_value_for_raw_uint(v, intr->def.bit_size);
         }
      }
      break;
   }

   case nir_intrinsic_store_shared: {
      const unsigned bytes = intr->src[0].ssa->bit_size / 8;
      const unsigned write_mask = nir_intrinsic_write_mask(intr);
      foreach_active_lane(lane, active)
      {
         const uint64_t offset = eval_src(e, intr->src[1], lane, 0) + nir_intrinsic_base(intr);
         if (!eval_shared_range(e, offset, bytes * intr->src[0].ssa->num_components))
            return;
         for (unsigned c = 0; c < intr->src[0].ssa->num_components; c++) {
            if (!(write_mask & (1u << c)))
               continue;
            const uint64_t v = eval_src(e, intr->src[0], lane, c);
            uint8_t *dst = e->shared + offset + c * bytes;
            uint8_t *writes = e->shared_writes + offset + c * bytes;
            if (writes[0] && memcmp(dst, &v, bytes))
               e->conflicting_writes++;
            memcpy(dst, &v, bytes);
            for (unsigned i = 0; i < bytes; i++)
               writes[i] = MIN2(writes[i] + 1, 255);
         }
      }
      break;
   }

   default:
      eval_fail(e, "unsupported intrinsic %s", nir_intrinsic_infos[intr->intrinsic].name);
      break;
   }
}

static void eval_cf_list(struct cmat_eval *e, struct exec_list *list, uint64_t active);

static void
eval_block(struct cmat_eval *e, nir_block *block, uint64_t active)
{
   /* Phis read the value of the predecessor that each lane came from, all phis at the same time. */
   unsigned num_phis = 0;
   nir_foreach_phi (phi, block)
      num_phis++;
   if (num_phis) {
      nir_const_value(*tmp)[EVAL_MAX_LANES][NIR_MAX_VEC_COMPONENTS] = calloc(num_phis, sizeof(*tmp));
      unsigned p = 0;
      nir_foreach_phi (phi, block) {
         foreach_active_lane(lane, active)
         {
            bool found = false;
            nir_foreach_phi_src (src, phi) {
               if (src->pred == e->last_block[lane]) {
                  memcpy(tmp[p][lane], eval_value(e, src->src.ssa, lane), sizeof(tmp[p][lane]));
                  found = true;
               }
            }
            if (!found)
               eval_fail(e, "phi without a source for lane %u", lane);
         }
         p++;
      }
      p = 0;
      nir_foreach_phi (phi, block) {
         foreach_active_lane(lane, active) memcpy(eval_value(e, &phi->def, lane), tmp[p][lane], sizeof(tmp[p][lane]));
         p++;
      }
      free(tmp);
   }

   foreach_active_lane(lane, active) e->last_block[lane] = block;

   nir_foreach_instr (instr, block) {
      if (e->failed)
         return;
      switch (instr->type) {
      case nir_instr_type_phi:
         break;
      case nir_instr_type_load_const: {
         nir_load_const_instr *load = nir_instr_as_load_const(instr);
         foreach_active_lane(lane, active)
            memcpy(eval_value(e, &load->def, lane), load->value, sizeof(load->value[0]) * load->def.num_components);
         break;
      }
      case nir_instr_type_undef:
         break;
      case nir_instr_type_alu:
         eval_alu(e, nir_instr_as_alu(instr), active);
         break;
      case nir_instr_type_intrinsic:
         eval_intrinsic(e, nir_instr_as_intrinsic(instr), active);
         break;
      default:
         eval_fail(e, "unsupported instruction type %u", (unsigned)instr->type);
         break;
      }
   }
}

static void
eval_cf_list(struct cmat_eval *e, struct exec_list *list, uint64_t active)
{
   foreach_list_typed (nir_cf_node, node, node, list) {
      if (e->failed)
         return;
      switch (node->type) {
      case nir_cf_node_block:
         eval_block(e, nir_cf_node_as_block(node), active);
         break;
      case nir_cf_node_if: {
         nir_if *nif = nir_cf_node_as_if(node);
         uint64_t then_mask = 0;
         foreach_active_lane(lane, active)
         {
            if (nir_const_value_as_bool(eval_value(e, nif->condition.ssa, lane)[0], nif->condition.ssa->bit_size))
               then_mask |= UINT64_C(1) << lane;
         }
         eval_cf_list(e, &nif->then_list, then_mask);
         eval_cf_list(e, &nif->else_list, active & ~then_mask);
         break;
      }
      default:
         eval_fail(e, "loops are not supported");
         break;
      }
   }
}

/* Runs one subgroup. shared/shared_writes have shader->info.shared_size bytes. */
static bool
cmat_eval_run(nir_shader *shader, unsigned wave_size, uint8_t *shared, uint8_t *shared_writes, unsigned *conflicts,
              char *error, size_t error_size)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(shader);
   nir_index_ssa_defs(impl);

   struct cmat_eval *e = calloc(1, sizeof(*e));
   if (!e)
      return false;
   e->wave_size = wave_size;
   e->float_controls = shader->info.float_controls_execution_mode;
   e->values = calloc((size_t)impl->ssa_alloc * EVAL_MAX_LANES * NIR_MAX_VEC_COMPONENTS, sizeof(nir_const_value));
   e->shared = shared;
   e->shared_writes = shared_writes;
   e->shared_size = shader->info.shared_size;
   if (!e->values)
      eval_fail(e, "out of memory");

   const uint64_t all_lanes = wave_size == 64 ? UINT64_MAX : BITFIELD64_MASK(wave_size);
   if (!e->failed)
      eval_cf_list(e, &impl->body, all_lanes);

   const bool ok = !e->failed;
   if (!ok)
      snprintf(error, error_size, "%s", e->error);
   *conflicts = e->conflicting_writes;
   free(e->values);
   free(e);
   return ok;
}

/*
 * Lowering tests on the evaluator.
 */

#define CMAT_MAX_LENGTH 16

static const nir_shader_compiler_options lowering_nir_options = {0};

/* A compute shader of one wave. api_subgroup_size can be larger than the wave size, as
 * radv_shader_choose_subgroup_size() permits.
 */
static nir_builder
compute_builder(const nir_shader_compiler_options *options, const char *name, unsigned wave_size,
                unsigned api_subgroup_size, bool has_cooperative_matrix)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, options, "%s", name);
   b.shader->info.workgroup_size[0] = wave_size;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.api_subgroup_size = api_subgroup_size;
   b.shader->info.min_subgroup_size = wave_size;
   b.shader->info.max_subgroup_size = wave_size;
   b.shader->info.cs.has_cooperative_matrix = has_cooperative_matrix;
   return b;
}

static nir_builder
cmat_builder(const char *name, unsigned wave_size, unsigned api_subgroup_size)
{
   return compute_builder(&lowering_nir_options, name, wave_size, api_subgroup_size, true);
}

static struct glsl_cmat_description
cmat_desc(enum glsl_cmat_use use, enum glsl_base_type element_type)
{
   struct glsl_cmat_description desc = {
      .rows = 16,
      .cols = 16,
      .element_type = element_type,
      .scope = SCOPE_SUBGROUP,
      .use = use,
   };
   return desc;
}

static enum glsl_base_type
uint_type(unsigned bits)
{
   return bits == 8 ? GLSL_TYPE_UINT8 : bits == 16 ? GLSL_TYPE_UINT16 : GLSL_TYPE_UINT;
}

static const char *
use_name(enum glsl_cmat_use use)
{
   return use == GLSL_CMAT_USE_A ? "A" : use == GLSL_CMAT_USE_B ? "B" : "Acc";
}

/* The number of elements per invocation: the value that the lowering gives to cmat_length. */
static unsigned
lowered_cmat_length(struct glsl_cmat_description desc, enum amd_gfx_level gfx_level, unsigned wave_size)
{
   nir_builder b = cmat_builder("cmat_length", wave_size, wave_size);
   nir_store_shared(&b, nir_cmat_length(&b, .cmat_desc = desc), nir_imm_int(&b, 0), .write_mask = 1, .align_mul = 4);
   radv_nir_lower_cooperative_matrix(b.shader, gfx_level, wave_size);

   unsigned length = 0;
   nir_foreach_function_impl (impl, b.shader) {
      nir_foreach_block (block, impl) {
         nir_foreach_instr (instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_store_shared && nir_src_is_const(intr->src[0]))
               length = nir_src_as_uint(intr->src[0]);
         }
      }
   }
   ralloc_free(b.shader);
   return length;
}

struct layout_shader {
   nir_builder b;
   nir_variable *mem; /* a 16 x 16 matrix, 16 elements per row or column */
   nir_variable *out; /* (value, row, column) for each lane and element */
};

static struct layout_shader
layout_shader_begin(const char *name, unsigned wave_size, unsigned api_subgroup_size, unsigned mem_bits)
{
   struct layout_shader s;
   s.b = cmat_builder(name, wave_size, api_subgroup_size);
   s.mem = nir_variable_create(s.b.shader, nir_var_mem_shared,
                               glsl_array_type(glsl_scalar_type(uint_type(mem_bits)), 256, 0), "mem");
   s.out = nir_variable_create(s.b.shader, nir_var_mem_shared,
                               glsl_array_type(glsl_uint_type(), EVAL_MAX_LANES * CMAT_MAX_LENGTH * 3, 0), "out");
   return s;
}

static nir_deref_instr *
layout_shader_mem_ptr(struct layout_shader *s)
{
   return nir_build_deref_array_imm(&s->b, nir_build_deref_var(&s->b, s->mem), 0);
}

/* Records (value, row, column) of each element of the matrix in "out". */
static void
record_elements(struct layout_shader *s, nir_deref_instr *mat, struct glsl_cmat_description desc, unsigned length)
{
   nir_builder *b = &s->b;
   nir_def *lane = nir_load_subgroup_invocation(b);
   for (unsigned i = 0; i < length; i++) {
      nir_def *coord = nir_cmat_get_coordinate(b, nir_imm_int(b, i), .cmat_desc = desc);
      nir_def *elem = nir_cmat_extract(b, glsl_base_type_bit_size(desc.element_type), &mat->def, nir_imm_int(b, i));
      nir_def *base = nir_imul_imm(b, nir_iadd_imm(b, nir_imul_imm(b, lane, CMAT_MAX_LENGTH), i), 3);
      nir_def *values[3] = {nir_u2u32(b, elem), nir_channel(b, coord, 0), nir_channel(b, coord, 1)};
      for (unsigned v = 0; v < 3; v++) {
         nir_deref_instr *dst = nir_build_deref_array(b, nir_build_deref_var(b, s->out), nir_iadd_imm(b, base, v));
         nir_store_deref(b, dst, values[v], 1);
      }
   }
}

/* Lowers the matrices, the function temporaries and the shared memory, as RADV does before ACO. */
static bool
lower_for_eval(nir_shader *shader, enum amd_gfx_level gfx_level, unsigned wave_size)
{
   const bool progress = radv_nir_lower_cooperative_matrix(shader, gfx_level, wave_size);
   nir_lower_vars_to_ssa(shader);
   nir_remove_dead_variables(shader, nir_var_function_temp, NULL);
   nir_lower_vars_to_explicit_types(shader, nir_var_mem_shared, glsl_get_natural_size_align_bytes);
   nir_lower_explicit_io(shader, nir_var_mem_shared, nir_address_format_32bit_offset);
   /* Folding uses the same nir_eval_const_opcode() as the evaluator. It only makes the shader smaller. */
   nir_opt_constant_folding(shader);
   nir_opt_copy_prop(shader);
   nir_opt_dce(shader);
   return progress;
}

struct eval_memory {
   uint8_t *shared;
   uint8_t *writes;
   unsigned mem_offset;
   unsigned out_offset;
};

static bool
eval_memory_init(struct eval_memory *m, struct layout_shader *s, unsigned mem_bits, bool fill_matrix)
{
   const unsigned size = s->b.shader->info.shared_size;
   m->shared = calloc(1, size);
   m->writes = calloc(1, size);
   m->mem_offset = s->mem->data.driver_location;
   m->out_offset = s->out->data.driver_location;
   if (!m->shared || !m->writes)
      return false;
   if (fill_matrix) {
      /* Element k of the matrix in memory has the value k. */
      for (unsigned k = 0; k < 256; k++)
         memcpy(m->shared + m->mem_offset + k * (mem_bits / 8), &k, mem_bits / 8);
   }
   return true;
}

static void
eval_memory_finish(struct eval_memory *m)
{
   free(m->shared);
   free(m->writes);
}

static uint32_t
out_word(const struct eval_memory *m, unsigned lane, unsigned elem, unsigned v)
{
   uint32_t w;
   memcpy(&w, m->shared + m->out_offset + ((lane * CMAT_MAX_LENGTH + elem) * 3 + v) * 4, 4);
   return w;
}

/* Checks the (value, row, column) records: each value is expected(row, column), and the lanes hold each of the 256
 * elements the same number of times.
 */
static void
check_records(const struct eval_memory *m, unsigned wave_size, unsigned length, bool transposed_value, const char *what)
{
   unsigned count[256] = {0};
   unsigned bad = 0;
   for (unsigned lane = 0; lane < wave_size; lane++) {
      for (unsigned i = 0; i < length; i++) {
         const uint32_t value = out_word(m, lane, i, 0), row = out_word(m, lane, i, 1), col = out_word(m, lane, i, 2);
         if (row >= 16 || col >= 16) {
            if (!bad++)
               fprintf(stderr, "  %s: lane %u element %u has coordinate (%u, %u)\n", what, lane, i, row, col);
            continue;
         }
         const uint32_t expected = transposed_value ? col * 16 + row : row * 16 + col;
         if (value != expected) {
            if (!bad++)
               fprintf(stderr, "  %s: lane %u element %u at (%u, %u) has %u, expected %u\n", what, lane, i, row, col,
                       value, expected);
         }
         count[row * 16 + col]++;
      }
   }
   const unsigned copies = count[0];
   unsigned uneven = 0;
   for (unsigned k = 0; k < 256; k++)
      uneven += count[k] != copies;
   CHECKF(bad == 0, "%s: %u wrong elements", what, bad);
   CHECKF(copies > 0 && uneven == 0 && copies * 256 == wave_size * length, "%s: element %u held %u times", what, 0u,
          copies);
}

static void
test_load_store_layout(void)
{
   const unsigned failures_at_start = failures;
   static const enum glsl_cmat_use uses[] = {GLSL_CMAT_USE_A, GLSL_CMAT_USE_B, GLSL_CMAT_USE_ACCUMULATOR};
   static const unsigned bit_sizes[] = {8, 16, 32};
   static const enum glsl_matrix_layout layouts[] = {GLSL_MATRIX_LAYOUT_ROW_MAJOR, GLSL_MATRIX_LAYOUT_COLUMN_MAJOR};
   unsigned shaders = 0;

   for (unsigned l = 0; l < ARRAY_SIZE(cmat_levels); l++) {
      for (unsigned wave_size = 32; wave_size <= 64; wave_size *= 2) {
         for (unsigned u = 0; u < ARRAY_SIZE(uses); u++) {
            for (unsigned bs = 0; bs < ARRAY_SIZE(bit_sizes); bs++) {
               for (unsigned lo = 0; lo < ARRAY_SIZE(layouts); lo++) {
                  const unsigned bits = bit_sizes[bs];
                  const bool col_major = layouts[lo] == GLSL_MATRIX_LAYOUT_COLUMN_MAJOR;
                  const struct glsl_cmat_description desc = cmat_desc(uses[u], uint_type(bits));
                  const unsigned length = lowered_cmat_length(desc, cmat_levels[l].gfx_level, wave_size);
                  char what[128];
                  snprintf(what, sizeof(what), "%s wave%u %s u%u %s", cmat_levels[l].name, wave_size, use_name(uses[u]),
                           bits, col_major ? "column-major" : "row-major");
                  CHECKF(length > 0 && length <= CMAT_MAX_LENGTH, "%s: length %u", what, length);
                  if (length == 0 || length > CMAT_MAX_LENGTH)
                     continue;

                  /* Load: element k of memory has the value k, so element (r, c) has r * 16 + c in a row-major
                   * matrix and c * 16 + r in a column-major one.
                   */
                  {
                     struct layout_shader s = layout_shader_begin("cmat_load_layout", wave_size, wave_size, bits);
                     nir_variable *var = nir_local_variable_create(s.b.impl, glsl_cmat_type(&desc), "m");
                     nir_deref_instr *mat = nir_build_deref_var(&s.b, var);
                     nir_cmat_load(&s.b, &mat->def, &layout_shader_mem_ptr(&s)->def, nir_imm_int(&s.b, 16),
                                   .matrix_layout = layouts[lo]);
                     record_elements(&s, mat, desc, length);
                     CHECKF(lower_for_eval(s.b.shader, cmat_levels[l].gfx_level, wave_size), "%s load", what);

                     struct eval_memory m;
                     char error[256] = "";
                     unsigned conflicts = 0;
                     if (eval_memory_init(&m, &s, bits, true) &&
                         cmat_eval_run(s.b.shader, wave_size, m.shared, m.writes, &conflicts, error, sizeof(error))) {
                        char load_what[160];
                        snprintf(load_what, sizeof(load_what), "%s load", what);
                        check_records(&m, wave_size, length, col_major, load_what);
                     } else {
                        CHECKF(false, "%s load: %s", what, error);
                     }
                     eval_memory_finish(&m);
                     ralloc_free(s.b.shader);
                     shaders++;
                  }

                  /* Store: each element gets the value r * 16 + c of its coordinate (r, c). */
                  {
                     struct layout_shader s = layout_shader_begin("cmat_store_layout", wave_size, wave_size, bits);
                     nir_variable *var = nir_local_variable_create(s.b.impl, glsl_cmat_type(&desc), "m");
                     nir_deref_instr *mat = nir_build_deref_var(&s.b, var);
                     nir_cmat_construct(&s.b, &mat->def, nir_imm_intN_t(&s.b, 0, bits));
                     for (unsigned i = 0; i < length; i++) {
                        nir_def *coord = nir_cmat_get_coordinate(&s.b, nir_imm_int(&s.b, i), .cmat_desc = desc);
                        nir_def *value = nir_iadd(&s.b, nir_imul_imm(&s.b, nir_channel(&s.b, coord, 0), 16),
                                                  nir_channel(&s.b, coord, 1));
                        nir_cmat_insert(&s.b, &mat->def, nir_u2uN(&s.b, value, bits), &mat->def, nir_imm_int(&s.b, i));
                     }
                     nir_cmat_store(&s.b, &layout_shader_mem_ptr(&s)->def, &mat->def, nir_imm_int(&s.b, 16),
                                    .matrix_layout = layouts[lo]);
                     CHECKF(lower_for_eval(s.b.shader, cmat_levels[l].gfx_level, wave_size), "%s store", what);

                     struct eval_memory m;
                     char error[256] = "";
                     unsigned conflicts = 0;
                     if (eval_memory_init(&m, &s, bits, false) &&
                         cmat_eval_run(s.b.shader, wave_size, m.shared, m.writes, &conflicts, error, sizeof(error))) {
                        unsigned unwritten = 0, wrong = 0;
                        for (unsigned k = 0; k < 256; k++) {
                           uint32_t v = 0;
                           memcpy(&v, m.shared + m.mem_offset + k * (bits / 8), bits / 8);
                           const uint32_t expected = col_major ? (k % 16) * 16 + k / 16 : k;
                           unwritten += m.writes[m.mem_offset + k * (bits / 8)] == 0;
                           wrong += v != expected;
                        }
                        CHECKF(unwritten == 0 && wrong == 0 && conflicts == 0,
                               "%s store: %u unwritten, %u wrong, %u conflicting writes", what, unwritten, wrong,
                               conflicts);
                     } else {
                        CHECKF(false, "%s store: %s", what, error);
                     }
                     eval_memory_finish(&m);
                     ralloc_free(s.b.shader);
                     shaders++;
                  }
               }
            }
         }
      }
   }
   report(failures_at_start, "load/store layout matches get_coordinate (%u shaders)", shaders);
}

struct convert_case {
   enum glsl_cmat_use src_use;
   enum glsl_cmat_use dst_use;
   bool transpose;
};

static void
run_convert_case(const struct ip_level *level, unsigned wave_size, unsigned api_subgroup_size,
                 const struct convert_case *cc, unsigned src_bits, unsigned dst_bits)
{
   const struct glsl_cmat_description src_desc = cmat_desc(cc->src_use, uint_type(src_bits));
   const struct glsl_cmat_description dst_desc = cmat_desc(cc->dst_use, uint_type(dst_bits));
   const unsigned length = lowered_cmat_length(dst_desc, level->gfx_level, wave_size);
   char what[160];
   snprintf(what, sizeof(what), "%s wave%u (API %u) %s u%u -> %s u%u%s", level->name, wave_size, api_subgroup_size,
            use_name(cc->src_use), src_bits, use_name(cc->dst_use), dst_bits, cc->transpose ? " transposed" : "");
   CHECKF(length > 0 && length <= CMAT_MAX_LENGTH, "%s: length %u", what, length);
   if (length == 0 || length > CMAT_MAX_LENGTH)
      return;

   struct layout_shader s = layout_shader_begin("cmat_convert_layout", wave_size, api_subgroup_size, src_bits);
   nir_deref_instr *src =
      nir_build_deref_var(&s.b, nir_local_variable_create(s.b.impl, glsl_cmat_type(&src_desc), "s"));
   nir_deref_instr *dst =
      nir_build_deref_var(&s.b, nir_local_variable_create(s.b.impl, glsl_cmat_type(&dst_desc), "d"));
   nir_cmat_load(&s.b, &src->def, &layout_shader_mem_ptr(&s)->def, nir_imm_int(&s.b, 16),
                 .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);
   if (cc->transpose)
      nir_cmat_transpose(&s.b, &dst->def, &src->def);
   else
      nir_cmat_convert(&s.b, &dst->def, &src->def);
   record_elements(&s, dst, dst_desc, length);
   CHECKF(lower_for_eval(s.b.shader, level->gfx_level, wave_size), "%s", what);

   struct eval_memory m;
   char error[256] = "";
   unsigned conflicts = 0;
   if (eval_memory_init(&m, &s, src_bits, true) &&
       cmat_eval_run(s.b.shader, wave_size, m.shared, m.writes, &conflicts, error, sizeof(error))) {
      check_records(&m, wave_size, length, cc->transpose, what);
   } else {
      CHECKF(false, "%s: %s", what, error);
   }
   eval_memory_finish(&m);
   ralloc_free(s.b.shader);
}

static void
test_convert_layout(void)
{
   const unsigned failures_at_start = failures;
   /* Every use conversion, and the transposes that the lowering accepts (lower_cmat_convert_transpose). */
   static const struct convert_case cases[] = {
      {GLSL_CMAT_USE_A, GLSL_CMAT_USE_B, false},           {GLSL_CMAT_USE_B, GLSL_CMAT_USE_A, false},
      {GLSL_CMAT_USE_A, GLSL_CMAT_USE_ACCUMULATOR, false}, {GLSL_CMAT_USE_ACCUMULATOR, GLSL_CMAT_USE_A, false},
      {GLSL_CMAT_USE_B, GLSL_CMAT_USE_ACCUMULATOR, false}, {GLSL_CMAT_USE_ACCUMULATOR, GLSL_CMAT_USE_B, false},
      {GLSL_CMAT_USE_ACCUMULATOR, GLSL_CMAT_USE_A, true},  {GLSL_CMAT_USE_ACCUMULATOR, GLSL_CMAT_USE_B, true},
      {GLSL_CMAT_USE_A, GLSL_CMAT_USE_ACCUMULATOR, true},  {GLSL_CMAT_USE_B, GLSL_CMAT_USE_ACCUMULATOR, true},
   };
   static const unsigned bit_sizes[] = {8, 16, 32};
   unsigned shaders = 0;

   for (unsigned l = 0; l < ARRAY_SIZE(cmat_levels); l++) {
      for (unsigned wave_size = 32; wave_size <= 64; wave_size *= 2) {
         for (unsigned c = 0; c < ARRAY_SIZE(cases); c++) {
            for (unsigned sb = 0; sb < ARRAY_SIZE(bit_sizes); sb++) {
               for (unsigned db = 0; db < ARRAY_SIZE(bit_sizes); db++) {
                  run_convert_case(&cmat_levels[l], wave_size, wave_size, &cases[c], bit_sizes[sb], bit_sizes[db]);
                  shaders++;
               }
            }
            /* A wave32 shader can have a 64-invocation API subgroup (radv_shader_choose_subgroup_size). */
            if (wave_size == 32) {
               run_convert_case(&cmat_levels[l], 32, 64, &cases[c], 16, 16);
               shaders++;
            }
         }
      }
   }
   report(failures_at_start, "use conversion and transpose keep the element positions (%u shaders)", shaders);
}

/*
 * 3. Lane masks have the ballot size of the API subgroup.
 *
 * RADV runs nir_lower_subgroups() with ballot_bit_size = api_subgroup_size. A wave32 shader can have
 * api_subgroup_size = 64 (radv_shader_choose_subgroup_size() keeps the API size of vk_set_subgroup_size() and selects
 * wave32 for small workgroups). nir_lower_subgroups() passes an inverse_ballot source of another size to
 * ballot_type_to_uint(), which accepts only a uvec4 and otherwise reads past its single source.
 */

static nir_deref_instr *
global_matrix_ptr(nir_builder *b, enum glsl_base_type element_type)
{
   nir_def *addr = nir_pack_64_2x32_split(b, nir_imm_int(b, 0x1000), nir_imm_int(b, 0));
   return nir_build_deref_cast(b, addr, nir_var_mem_global, glsl_scalar_type(element_type),
                               glsl_base_type_bit_size(element_type) / 8);
}

/* Returns the number of inverse_ballot instructions. *wrong_size gets the number of them whose source is not one
 * value of api_subgroup_size bits.
 */
static unsigned
count_lane_masks(nir_shader *shader, unsigned *wrong_size)
{
   const unsigned api_size = shader->info.api_subgroup_size;
   unsigned masks = 0;
   *wrong_size = 0;
   nir_foreach_function_impl (impl, shader) {
      nir_foreach_block (block, impl) {
         nir_foreach_instr (instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_inverse_ballot)
               continue;
            masks++;
            if (intr->src[0].ssa->num_components != 1 || intr->src[0].ssa->bit_size != api_size)
               (*wrong_size)++;
         }
      }
   }
   return masks;
}

/* The reduction function of a 2x2 reduction: (return deref, a, b), with no body. */
static nir_function *
create_reduce_function(nir_shader *shader, enum glsl_base_type type)
{
   nir_function *fn = nir_function_create(shader, "cmat_reduce_op");
   fn->num_params = 3;
   fn->params = rzalloc_array(shader, nir_parameter, 3);
   fn->params[0] =
      (nir_parameter){.num_components = 1, .bit_size = 32, .is_return = true, .type = glsl_scalar_type(type)};
   fn->params[1] =
      (nir_parameter){.num_components = 1, .bit_size = glsl_base_type_bit_size(type), .type = glsl_scalar_type(type)};
   fn->params[2] = fn->params[1];
   return fn;
}

/* Every use conversion of every element size, and row-major loads, which use transposed loads from GFX12. The
 * matrices are in global memory at a constant address. with_reductions adds 2x2 reductions of accumulators
 * (cooperativeMatrixReductions). They call a function without a body, so such a shader is not for ACO.
 */
static nir_shader *
build_lane_mask_shader(const nir_shader_compiler_options *options, unsigned wave_size, unsigned api_subgroup_size,
                       bool with_reductions)
{
   static const struct convert_case cases[] = {
      {GLSL_CMAT_USE_A, GLSL_CMAT_USE_B, false},           {GLSL_CMAT_USE_B, GLSL_CMAT_USE_A, false},
      {GLSL_CMAT_USE_A, GLSL_CMAT_USE_ACCUMULATOR, false}, {GLSL_CMAT_USE_ACCUMULATOR, GLSL_CMAT_USE_A, false},
      {GLSL_CMAT_USE_B, GLSL_CMAT_USE_ACCUMULATOR, false}, {GLSL_CMAT_USE_ACCUMULATOR, GLSL_CMAT_USE_B, false},
   };
   static const unsigned bit_sizes[] = {8, 16, 32};

   nir_builder b = compute_builder(options, "cmat_lane_masks", wave_size, api_subgroup_size, true);
   for (unsigned c = 0; c < ARRAY_SIZE(cases); c++) {
      for (unsigned bs = 0; bs < ARRAY_SIZE(bit_sizes); bs++) {
         const struct glsl_cmat_description src_desc = cmat_desc(cases[c].src_use, uint_type(bit_sizes[bs]));
         const struct glsl_cmat_description dst_desc = cmat_desc(cases[c].dst_use, uint_type(bit_sizes[bs]));
         nir_deref_instr *src =
            nir_build_deref_var(&b, nir_local_variable_create(b.impl, glsl_cmat_type(&src_desc), "s"));
         nir_deref_instr *dst =
            nir_build_deref_var(&b, nir_local_variable_create(b.impl, glsl_cmat_type(&dst_desc), "d"));
         nir_cmat_load(&b, &src->def, &global_matrix_ptr(&b, src_desc.element_type)->def, nir_imm_int(&b, 16),
                       .matrix_layout = GLSL_MATRIX_LAYOUT_COLUMN_MAJOR);
         nir_cmat_convert(&b, &dst->def, &src->def);
         nir_cmat_store(&b, &global_matrix_ptr(&b, dst_desc.element_type)->def, &dst->def, nir_imm_int(&b, 16),
                        .matrix_layout = GLSL_MATRIX_LAYOUT_COLUMN_MAJOR);
      }
   }
   for (unsigned bits = 8; bits <= 16; bits *= 2) {
      const struct glsl_cmat_description desc = cmat_desc(GLSL_CMAT_USE_B, uint_type(bits));
      nir_deref_instr *mat = nir_build_deref_var(&b, nir_local_variable_create(b.impl, glsl_cmat_type(&desc), "t"));
      nir_cmat_load(&b, &mat->def, &global_matrix_ptr(&b, desc.element_type)->def, nir_imm_int(&b, 16),
                    .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);
      nir_cmat_store(&b, &global_matrix_ptr(&b, desc.element_type)->def, &mat->def, nir_imm_int(&b, 16),
                     .matrix_layout = GLSL_MATRIX_LAYOUT_COLUMN_MAJOR);
   }
   for (unsigned bits = 16; bits <= 32 && with_reductions; bits *= 2) {
      const struct glsl_cmat_description desc = cmat_desc(GLSL_CMAT_USE_ACCUMULATOR, uint_type(bits));
      nir_function *fn = create_reduce_function(b.shader, desc.element_type);
      nir_deref_instr *dst = nir_build_deref_var(&b, nir_local_variable_create(b.impl, glsl_cmat_type(&desc), "r"));
      nir_cmat_call_instr *call = nir_cmat_call_instr_create(b.shader, nir_cmat_call_op_reduce_2x2, fn, NULL);
      call->params[0] = nir_src_for_ssa(&dst->def);
      for (unsigned m = 0; m < 4; m++) {
         nir_deref_instr *src = nir_build_deref_var(&b, nir_local_variable_create(b.impl, glsl_cmat_type(&desc), "q"));
         nir_cmat_load(&b, &src->def, &global_matrix_ptr(&b, desc.element_type)->def, nir_imm_int(&b, 16),
                       .matrix_layout = GLSL_MATRIX_LAYOUT_COLUMN_MAJOR);
         call->params[1 + m] = nir_src_for_ssa(&src->def);
      }
      nir_builder_instr_insert(&b, &call->instr);
      nir_cmat_store(&b, &global_matrix_ptr(&b, desc.element_type)->def, &dst->def, nir_imm_int(&b, 16),
                     .matrix_layout = GLSL_MATRIX_LAYOUT_COLUMN_MAJOR);
   }
   return b.shader;
}

static const struct {
   unsigned wave_size, api_subgroup_size;
} lane_mask_waves[] = {{32, 32}, {32, 64}, {64, 64}};

static void
test_lane_mask_ballot_size(void)
{
   const unsigned failures_at_start = failures;
   unsigned total_masks = 0;

   for (unsigned l = 0; l < ARRAY_SIZE(cmat_levels); l++) {
      for (unsigned w = 0; w < ARRAY_SIZE(lane_mask_waves); w++) {
         const unsigned wave_size = lane_mask_waves[w].wave_size;
         const unsigned api_size = lane_mask_waves[w].api_subgroup_size;
         nir_shader *s = build_lane_mask_shader(&lowering_nir_options, wave_size, api_size, true);
         const bool progress = radv_nir_lower_cooperative_matrix(s, cmat_levels[l].gfx_level, wave_size);

         unsigned wrong = 0;
         const unsigned masks = count_lane_masks(s, &wrong);
         CHECKF(progress && masks > 0 && wrong == 0, "%s wave%u API %u: %u of %u lane masks do not have %u bits",
                cmat_levels[l].name, wave_size, api_size, wrong, masks, api_size);
         total_masks += masks;
         ralloc_free(s);
      }
   }
   report(failures_at_start, "lane masks have the API ballot size (%u masks)", total_masks);
}

/*
 * 4. ACO.
 */

struct aco_result {
   uint32_t code_dw;
   char *ir;
};

static void
collect_aco_result(void **priv_ptr, const aco_callback_params *params)
{
   struct aco_result *res = (struct aco_result *)*priv_ptr;
   res->code_dw = params->code_dw;
   if (params->ir_str && params->ir_size) {
      res->ir = malloc(params->ir_size + 1);
      if (res->ir) {
         memcpy(res->ir, params->ir_str, params->ir_size);
         res->ir[params->ir_size] = '\0';
      }
   }
}

static void
init_radeon_info(struct radeon_info *info, enum amd_gfx_level gfx_level, enum radeon_family family)
{
   memset(info, 0, sizeof(*info));
   info->gfx_level = gfx_level;
   info->family = family;
   info->has_graphics = true;
   ac_fill_compiler_info(info, NULL, false);
}

/* The NIR passes that RADV runs between the cooperative matrix lowering and ACO (radv_shader.c), reduced to the
 * ones that these shaders need. Scalar arguments 0..3 are 64-bit addresses.
 */
static bool
compile_with_aco(nir_shader *shader, const struct radeon_info *info, unsigned wave_size, struct aco_result *res,
                 const char *what)
{
   const enum amd_gfx_level gfx_level = info->gfx_level;
   memset(res, 0, sizeof(*res));

   /* A crash in the compiler then names the shader. */
   printf("    compile %s\n", what);

   if (shader->info.cs.has_cooperative_matrix) {
      radv_nir_lower_cooperative_matrix(shader, gfx_level, wave_size);

      /* nir_lower_subgroups() reads past a lane mask of another size than the ballot (test_lane_mask_ballot_size),
       * so such a shader is a failure here, not undefined behaviour.
       */
      unsigned wrong = 0;
      count_lane_masks(shader, &wrong);
      if (wrong)
         return false;
   }
   nir_lower_vars_to_ssa(shader);
   nir_remove_dead_variables(shader, nir_var_function_temp, NULL);
   nir_lower_vars_to_explicit_types(shader, nir_var_mem_shared, glsl_get_natural_size_align_bytes);
   nir_lower_explicit_io(shader, nir_var_mem_shared, nir_address_format_32bit_offset);
   nir_lower_explicit_io(shader, nir_var_mem_global, nir_address_format_64bit_global);

   const nir_lower_subgroups_options subgroup_options = {
      .subgroup_size = shader->info.api_subgroup_size,
      .ballot_bit_size = shader->info.api_subgroup_size,
      .ballot_components = 1,
      .lower_to_scalar = 1,
      .lower_subgroup_masks = 1,
      .lower_relative_shuffle = 1,
      .lower_shuffle_to_32bit = 1,
      .lower_vote_feq = 1,
      .lower_vote_ieq = 1,
      .lower_vote_bool_eq = 1,
      .lower_quad_broadcast_dynamic = 1,
      .lower_shuffle_to_swizzle_amd = 1,
      .lower_ballot_bit_count_to_mbcnt_amd = 1,
      .lower_boolean_reduce = 1,
      .lower_boolean_shuffle = 1,
   };
   nir_lower_subgroups(shader, &subgroup_options);
   radv_optimize_nir(shader, false);

   struct ac_shader_args args;
   memset(&args, 0, sizeof(args));
   struct ac_arg ptr_args[4];
   for (unsigned i = 0; i < ARRAY_SIZE(ptr_args); i++)
      ac_add_arg(&args, AC_ARG_SGPR, 2, AC_ARG_VALUE, &ptr_args[i]);

   /* ACO has no load_subgroup_invocation: RADV replaces it with mbcnt_amd here (radv_postprocess_nir). */
   ac_nir_lower_intrinsics_to_args(shader, &args,
                                   &(ac_nir_lower_intrinsics_to_args_options){
                                      .gfx_level = gfx_level,
                                      .hw_stage = AC_HW_COMPUTE_SHADER,
                                      .wave_size = wave_size,
                                      .workgroup_size = wave_size,
                                   });

   ac_nir_lower_mem_access_bit_sizes(shader, gfx_level, false);
   ac_nir_lower_global_access(shader, gfx_level);
   nir_lower_int64(shader);
   radv_optimize_nir_algebraic(shader, true, gfx_level >= GFX8, gfx_level);
   if (shader->info.cs.has_cooperative_matrix)
      radv_nir_opt_cooperative_matrix(shader, gfx_level);

   nir_lower_fp16_casts(shader, nir_lower_fp16_split_fp64);
   if (ac_nir_might_lower_bit_size(shader)) {
      nir_divergence_analysis(shader);
      nir_lower_bit_size(shader, ac_nir_lower_bit_size_callback, (void *)&gfx_level);
   }
   nir_lower_alu_width(shader, ac_nir_opt_vectorize_cb, &gfx_level);
   nir_lower_load_const_to_scalar(shader);
   nir_opt_copy_prop(shader);
   nir_opt_dce(shader);

   struct aco_compiler_options options;
   memset(&options, 0, sizeof(options));
   options.compiler_info = &info->compiler_info;
   options.family = info->family;
   options.gfx_level = gfx_level;
   options.record_ir = true;

   struct aco_shader_info aco_info;
   memset(&aco_info, 0, sizeof(aco_info));
   aco_info.hw_stage = AC_HW_COMPUTE_SHADER;
   aco_info.wave_size = wave_size;
   aco_info.workgroup_size = wave_size;

   void *priv = res;
   aco_compile_shader(&options, &aco_info, 1, &shader, &args, collect_aco_result, &priv);
   return res->code_dw > 0 && res->ir;
}

static nir_deref_instr *
arg_matrix_ptr(nir_builder *b, unsigned arg, enum glsl_base_type element_type)
{
   nir_def *v = nir_load_scalar_arg_amd(b, 2, .base = arg);
   nir_def *addr = nir_pack_64_2x32_split(b, nir_channel(b, v, 0), nir_channel(b, v, 1));
   return nir_build_deref_cast(b, addr, nir_var_mem_global, glsl_scalar_type(element_type),
                               glsl_base_type_bit_size(element_type) / 8);
}

/* Finds the line of the first instruction with this opcode and returns its operand "index", or "" when there is no
 * such line or operand.
 */
static void
ir_operand(const char *ir, const char *opcode, unsigned index, char *operand, size_t size)
{
   operand[0] = '\0';
   const char *line = ir ? strstr(ir, opcode) : NULL;
   if (!line)
      return;
   const char *p = line + strlen(opcode);
   const char *eol = strchr(p, '\n');
   if (!eol)
      eol = p + strlen(p);
   for (unsigned i = 0; i < index && p < eol; i++) {
      p = memchr(p, ',', eol - p);
      if (!p)
         return;
      p++;
   }
   while (p < eol && *p == ' ')
      p++;
   size_t len = 0;
   while (p + len < eol && p[len] != ',' && p[len] != ' ')
      len++;
   len = MIN2(len, size - 1);
   memcpy(operand, p, len);
   operand[len] = '\0';
}

struct wmma_case {
   enum glsl_base_type a, b, c;
   const char *opcode;
   enum amd_gfx_level min_gfx_level; /* the first column of the opcode in aco_opcodes.py */
};

static nir_shader *
build_wmma_shader(const nir_shader_compiler_options *options, unsigned wave_size, const struct wmma_case *wc,
                  bool constant_c, bool uniform_c)
{
   nir_builder b = compute_builder(options, "cmat_wmma", wave_size, wave_size, true);

   const struct glsl_cmat_description da = cmat_desc(GLSL_CMAT_USE_A, wc->a);
   const struct glsl_cmat_description db = cmat_desc(GLSL_CMAT_USE_B, wc->b);
   const struct glsl_cmat_description dc = cmat_desc(GLSL_CMAT_USE_ACCUMULATOR, wc->c);
   nir_deref_instr *ma = nir_build_deref_var(&b, nir_local_variable_create(b.impl, glsl_cmat_type(&da), "a"));
   nir_deref_instr *mb = nir_build_deref_var(&b, nir_local_variable_create(b.impl, glsl_cmat_type(&db), "b"));
   nir_deref_instr *mc = nir_build_deref_var(&b, nir_local_variable_create(b.impl, glsl_cmat_type(&dc), "c"));
   nir_deref_instr *md = nir_build_deref_var(&b, nir_local_variable_create(b.impl, glsl_cmat_type(&dc), "d"));

   nir_cmat_load(&b, &ma->def, &arg_matrix_ptr(&b, 0, wc->a)->def, nir_imm_int(&b, 16),
                 .matrix_layout = GLSL_MATRIX_LAYOUT_COLUMN_MAJOR);
   nir_cmat_load(&b, &mb->def, &arg_matrix_ptr(&b, 1, wc->b)->def, nir_imm_int(&b, 16),
                 .matrix_layout = GLSL_MATRIX_LAYOUT_COLUMN_MAJOR);

   const unsigned c_bits = glsl_base_type_bit_size(wc->c);
   if (!constant_c) {
      nir_cmat_load(&b, &mc->def, &arg_matrix_ptr(&b, 2, wc->c)->def, nir_imm_int(&b, 16),
                    .matrix_layout = GLSL_MATRIX_LAYOUT_COLUMN_MAJOR);
   } else {
      /* C is 1.0 everywhere, or 1.0 in its odd elements and 0.0 in its even elements. */
      const bool is_float = wc->c == GLSL_TYPE_FLOAT || wc->c == GLSL_TYPE_FLOAT16;
      nir_def *one = is_float ? nir_imm_floatN_t(&b, 1.0, c_bits) : nir_imm_intN_t(&b, 1, c_bits);
      nir_def *zero = nir_imm_zero(&b, 1, c_bits);
      nir_cmat_construct(&b, &mc->def, uniform_c ? one : zero);
      if (!uniform_c) {
         for (unsigned i = 1; i < 256 / wave_size; i += 2)
            nir_cmat_insert(&b, &mc->def, one, &mc->def, nir_imm_int(&b, i));
      }
   }

   const bool int8 = wc->a == GLSL_TYPE_INT8 || wc->a == GLSL_TYPE_UINT8;
   nir_cmat_muladd(&b, &md->def, &ma->def, &mb->def, &mc->def,
                   .cmat_signed_mask = int8 ? (NIR_CMAT_A_SIGNED | NIR_CMAT_C_SIGNED | NIR_CMAT_RESULT_SIGNED) : 0);
   nir_cmat_store(&b, &arg_matrix_ptr(&b, 3, wc->c)->def, &md->def, nir_imm_int(&b, 16),
                  .matrix_layout = GLSL_MATRIX_LAYOUT_COLUMN_MAJOR);
   return b.shader;
}

static void
test_aco_wmma(void)
{
   const unsigned failures_at_start = failures;
   /* The opcodes of visit_cmat_muladd() for each element type, and their first IP level in aco_opcodes.py. */
   static const struct wmma_case cases[] = {
      {GLSL_TYPE_FLOAT16, GLSL_TYPE_FLOAT16, GLSL_TYPE_FLOAT, "v_wmma_f32_16x16x16_f16", GFX11},
      {GLSL_TYPE_FLOAT16, GLSL_TYPE_FLOAT16, GLSL_TYPE_FLOAT16, "v_wmma_f16_16x16x16_f16", GFX11},
      {GLSL_TYPE_BFLOAT16, GLSL_TYPE_BFLOAT16, GLSL_TYPE_FLOAT, "v_wmma_f32_16x16x16_bf16", GFX11},
      {GLSL_TYPE_BFLOAT16, GLSL_TYPE_BFLOAT16, GLSL_TYPE_BFLOAT16, "v_wmma_bf16_16x16x16_bf16", GFX11},
      {GLSL_TYPE_INT8, GLSL_TYPE_UINT8, GLSL_TYPE_INT, "v_wmma_i32_16x16x16_iu8", GFX11},
      {GLSL_TYPE_FLOAT_E4M3FN, GLSL_TYPE_FLOAT_E4M3FN, GLSL_TYPE_FLOAT, "v_wmma_f32_16x16x16_fp8_fp8", GFX11_7},
      {GLSL_TYPE_FLOAT_E4M3FN, GLSL_TYPE_FLOAT_E5M2, GLSL_TYPE_FLOAT, "v_wmma_f32_16x16x16_fp8_bf8", GFX11_7},
      {GLSL_TYPE_FLOAT_E5M2, GLSL_TYPE_FLOAT_E4M3FN, GLSL_TYPE_FLOAT, "v_wmma_f32_16x16x16_bf8_fp8", GFX11_7},
      {GLSL_TYPE_FLOAT_E5M2, GLSL_TYPE_FLOAT_E5M2, GLSL_TYPE_FLOAT, "v_wmma_f32_16x16x16_bf8_bf8", GFX11_7},
   };
   unsigned shaders = 0;

   for (unsigned l = 0; l < ARRAY_SIZE(aco_cmat_levels); l++) {
      struct radeon_info info;
      init_radeon_info(&info, aco_cmat_levels[l].gfx_level, aco_cmat_levels[l].family);
      nir_shader_compiler_options options;
      ac_nir_set_options(&info.compiler_info, false, &options);

      for (unsigned wave_size = 32; wave_size <= 64; wave_size *= 2) {
         for (unsigned c = 0; c < ARRAY_SIZE(cases); c++) {
            if (info.gfx_level < cases[c].min_gfx_level)
               continue;
            char what[160];
            snprintf(what, sizeof(what), "%s wave%u %s", aco_cmat_levels[l].name, wave_size, cases[c].opcode);
            nir_shader *s = build_wmma_shader(&options, wave_size, &cases[c], false, false);
            struct aco_result res;
            const bool ok = compile_with_aco(s, &info, wave_size, &res, what);
            CHECKF(ok && strstr(res.ir, cases[c].opcode), "%s", what);
            free(res.ir);
            ralloc_free(s);
            shaders++;
         }

         /* The C operand of WMMA: a C with one value in all elements is an inline constant
          * (get_replicated_constant() in visit_cmat_muladd()), a C with different values stays in registers. The 16-bit
          * accumulator has one element per register on GFX11 and GFX11_5, and two from GFX11_7
          * (radv_nir_cmat_length_mul()).
          */
         for (unsigned c = 0; c < 2; c++) {
            for (unsigned uniform = 0; uniform < 2; uniform++) {
               char what[160];
               snprintf(what, sizeof(what), "%s wave%u %s with %s C", aco_cmat_levels[l].name, wave_size,
                        cases[c].opcode, uniform ? "uniform" : "non-uniform");
               nir_shader *s = build_wmma_shader(&options, wave_size, &cases[c], true, uniform);
               struct aco_result res;
               char operand[64];
               const bool ok = compile_with_aco(s, &info, wave_size, &res, what);
               ir_operand(ok ? res.ir : NULL, cases[c].opcode, 2, operand, sizeof(operand));
               const bool is_register = strchr(operand, '%') != NULL;
               CHECKF(ok && operand[0] && is_register == !uniform, "%s: C operand \"%s\"", what, operand);
               free(res.ir);
               ralloc_free(s);
               shaders++;
            }
         }
      }
   }
   report(failures_at_start, "ACO WMMA selection and C operand (%u shaders)", shaders);
}

static void
test_aco_transposed_load(void)
{
   const unsigned failures_at_start = failures;
   unsigned shaders = 0;
   for (unsigned l = 0; l < ARRAY_SIZE(aco_cmat_levels); l++) {
      struct radeon_info info;
      init_radeon_info(&info, aco_cmat_levels[l].gfx_level, aco_cmat_levels[l].family);
      nir_shader_compiler_options options;
      ac_nir_set_options(&info.compiler_info, false, &options);

      for (unsigned wave_size = 32; wave_size <= 64; wave_size *= 2) {
         for (unsigned bits = 8; bits <= 16; bits *= 2) {
            nir_builder b = compute_builder(&options, "cmat_tr_load", wave_size, wave_size, true);

            const struct glsl_cmat_description desc = cmat_desc(GLSL_CMAT_USE_B, uint_type(bits));
            nir_deref_instr *mat =
               nir_build_deref_var(&b, nir_local_variable_create(b.impl, glsl_cmat_type(&desc), "m"));
            nir_cmat_load(&b, &mat->def, &arg_matrix_ptr(&b, 0, desc.element_type)->def, nir_imm_int(&b, 16),
                          .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);
            nir_cmat_store(&b, &arg_matrix_ptr(&b, 1, desc.element_type)->def, &mat->def, nir_imm_int(&b, 16),
                           .matrix_layout = GLSL_MATRIX_LAYOUT_COLUMN_MAJOR);

            char what[160];
            snprintf(what, sizeof(what), "%s wave%u u%u row-major load", aco_cmat_levels[l].name, wave_size, bits);
            struct aco_result res;
            const bool ok = compile_with_aco(b.shader, &info, wave_size, &res, what);
            /* lower_cmat_load_store() uses transposed loads from GFX12. visit_load_global_tr() selects _b128 for
             * 16-bit and _b64 for 8-bit elements.
             */
            const bool want_tr = info.gfx_level >= GFX12;
            const char *opcode = bits == 16 ? "global_load_tr_b128" : "global_load_tr_b64";
            CHECKF(ok && !!strstr(res.ir, "global_load_tr") == want_tr && (!want_tr || strstr(res.ir, opcode)), "%s",
                   what);
            free(res.ir);
            ralloc_free(b.shader);
            shaders++;
         }
      }
   }
   report(failures_at_start, "ACO transposed loads (%u shaders)", shaders);
}

/* The use conversions compile in wave32 with a 64-invocation API subgroup: nir_lower_subgroups() gets lane masks of
 * the ballot size, and ACO selects inverse_ballot with a 64-bit mask in wave32.
 */
static void
test_aco_conversions(void)
{
   const unsigned failures_at_start = failures;
   unsigned shaders = 0;
   for (unsigned l = 0; l < ARRAY_SIZE(aco_cmat_levels); l++) {
      struct radeon_info info;
      init_radeon_info(&info, aco_cmat_levels[l].gfx_level, aco_cmat_levels[l].family);
      nir_shader_compiler_options options;
      ac_nir_set_options(&info.compiler_info, false, &options);

      for (unsigned w = 0; w < ARRAY_SIZE(lane_mask_waves); w++) {
         const unsigned wave_size = lane_mask_waves[w].wave_size;
         const unsigned api_size = lane_mask_waves[w].api_subgroup_size;
         char what[160];
         snprintf(what, sizeof(what), "%s wave%u API %u use conversions", aco_cmat_levels[l].name, wave_size, api_size);
         nir_shader *s = build_lane_mask_shader(&options, wave_size, api_size, false);
         struct aco_result res;
         const bool ok = compile_with_aco(s, &info, wave_size, &res, what);
         CHECKF(ok, "%s do not compile", what);
         free(res.ir);
         ralloc_free(s);
         shaders++;
      }
   }
   report(failures_at_start, "ACO compiles the use conversions (%u shaders)", shaders);
}

static void
test_aco_float_atomics(void)
{
   const unsigned failures_at_start = failures;
   /* Each row: the IP level, a memory, an atomic, the opcode that ACO selects (aco_select_nir_intrinsics.cpp) and
    * the feature that exposes it (radv_physical_device_get_features()).
    */
   static const struct {
      const char *name;
      enum amd_gfx_level gfx_level;
      enum radeon_family family;
      bool global;
      nir_atomic_op op;
      unsigned bit_size;
      const char *opcode;
   } cases[] = {
      {"GFX10 (gfx1013) shared fadd", GFX10, CHIP_GFX1013, false, nir_atomic_op_fadd, 32, "ds_add_f32"},
      {"GFX10 (gfx1013) global fmin", GFX10, CHIP_GFX1013, true, nir_atomic_op_fmin, 32, "global_atomic_fmin"},
      {"GFX10 (gfx1013) global fmax 64", GFX10, CHIP_GFX1013, true, nir_atomic_op_fmax, 64, "global_atomic_fmax_x2"},
      {"GFX10_3 global fmin", GFX10_3, CHIP_NAVI21, true, nir_atomic_op_fmin, 32, "global_atomic_fmin"},
      {"GFX11 global fadd", GFX11, CHIP_NAVI31, true, nir_atomic_op_fadd, 32, "global_atomic_add_f32"},
      {"GFX11_5 global fadd", GFX11_5, CHIP_STRIX_HALO, true, nir_atomic_op_fadd, 32, "global_atomic_add_f32"},
      {"GFX11_7 global fadd", GFX11_7, CHIP_GFX1170, true, nir_atomic_op_fadd, 32, "global_atomic_add_f32"},
      {"GFX12 global fadd", GFX12, CHIP_GFX1201, true, nir_atomic_op_fadd, 32, "global_atomic_add_f32"},
      {"GFX12 global fmin", GFX12, CHIP_GFX1201, true, nir_atomic_op_fmin, 32, "global_atomic_fmin"},
   };
   unsigned shaders = 0;

   for (unsigned c = 0; c < ARRAY_SIZE(cases); c++) {
      struct radeon_info info;
      init_radeon_info(&info, cases[c].gfx_level, cases[c].family);
      nir_shader_compiler_options options;
      ac_nir_set_options(&info.compiler_info, false, &options);

      for (unsigned wave_size = 32; wave_size <= 64; wave_size *= 2) {
         nir_builder b = compute_builder(&options, "float_atomic", wave_size, wave_size, false);

         nir_def *lane = nir_load_subgroup_invocation(&b);
         nir_def *data = cases[c].bit_size == 64 ? nir_u2f64(&b, lane) : nir_u2f32(&b, lane);
         if (cases[c].global) {
            nir_def *v = nir_load_scalar_arg_amd(&b, 2, .base = 0);
            nir_def *addr = nir_pack_64_2x32_split(&b, nir_channel(&b, v, 0), nir_channel(&b, v, 1));
            addr = nir_iadd(&b, addr, nir_u2u64(&b, nir_imul_imm(&b, lane, cases[c].bit_size / 8)));
            nir_global_atomic(&b, cases[c].bit_size, addr, data, .atomic_op = cases[c].op);
         } else {
            b.shader->info.shared_size = 256;
            nir_shared_atomic(&b, cases[c].bit_size, nir_imul_imm(&b, lane, 4), data, .atomic_op = cases[c].op);
         }

         char what[160];
         snprintf(what, sizeof(what), "%s wave%u %s", cases[c].name, wave_size, cases[c].opcode);
         struct aco_result res;
         const bool ok = compile_with_aco(b.shader, &info, wave_size, &res, what);
         CHECKF(ok && strstr(res.ir, cases[c].opcode), "%s", what);
         free(res.ir);
         ralloc_free(b.shader);
         shaders++;
      }
   }
   report(failures_at_start, "ACO float atomics (%u shaders)", shaders);
}

int
main(void)
{
   /* Unbuffered, so that the last line before a crash is in the log. */
   setvbuf(stdout, NULL, _IONBF, 0);
   glsl_type_singleton_init_or_ref();

   test_ip_tables();
   test_load_store_layout();
   test_convert_layout();
   test_lane_mask_ballot_size();
   test_aco_wmma();
   test_aco_transposed_load();
   test_aco_conversions();
   test_aco_float_atomics();

   glsl_type_singleton_decref();

   if (failures) {
      fprintf(stderr, "radv_cmat_ip_table_test: FAIL (%u of %u checks)\n", failures, checks);
      return 1;
   }
   printf("radv_cmat_ip_table_test: PASS (%u checks)\n", checks);
   return 0;
}
