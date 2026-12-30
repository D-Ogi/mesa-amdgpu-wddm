/* Copyright (c) 2026 D-Ogi */
/* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 */
/* Host unit tests for range-proven 24-bit multiply-add lowering
 * (v_mad_i32_i24 / v_mad_u32_u24) in NIR range analysis + ACO across GFX10..GFX12.
 *
 * Covers:
 * 1. Bit-exact 24-bit MAD arithmetic equivalence across signed/unsigned boundaries and
 *    32-bit accumulator wraparound (and divergence at 25+ bits).
 * 2. nir_analyze_signed_range() bounds for ibfe (including >= 32 and dynamic width),
 *    subgroup lane-permutation intrinsics (shuffle, read_invocation, quad_broadcast,
 *    masked_swizzle_amd, write_invocation_amd), and compute workgroup-private 32-bit
 *    shared memory (including all safety bailouts: non-compute, full 32-bit store,
 *    non-32-bit type-punning store, misaligned store, shared_atomic, and cyclic store).
 * 3. End-to-end ACO ISA selection and MAD fusion across GFX10 (gfx1013), GFX10.3,
 *    GFX11, and GFX12: proves v_mad_i32_i24 / v_mad_u32_u24 emission (and zero v_dot*
 *    on gfx1013) for ibfe/ubfe <= 16b, shuffled i8/u8, and bounded 32-bit LDS, and
 *    proves p_v_mad_u32 fallback for > 24b, dynamic width, and unsafe LDS patterns.
 */

#include <limits.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ac_gpu_info.h"
#include "ac_nir.h"
#include "aco_interface.h"
#include "compiler/spirv/nir_spirv.h"
#include "nir.h"
#include "nir_builder.h"
#include "nir_range_analysis.h"
#include "radv_nir.h"
#include "radv_nir_optimize.h"
#include "radv_shader.h"

static unsigned checks, failures;

#define CHECK(cond)                                                                                                    \
   do {                                                                                                                \
      checks++;                                                                                                        \
      if (!(cond)) {                                                                                                   \
         failures++;                                                                                                   \
         fprintf(stderr, "FAIL %s:%u: %s\n", __func__, __LINE__, #cond);                                               \
      }                                                                                                                \
   } while (0)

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

struct aco_out {
   uint32_t code_dw;
   char *ir;
   uint32_t num_vgprs;
   uint32_t num_sgprs;
};

static void
collect_aco_out(void **priv_ptr, const aco_callback_params *params)
{
   struct aco_out *out = *priv_ptr;
   out->code_dw = params->code_dw;
   out->num_vgprs = params->config.num_vgprs;
   out->num_sgprs = params->config.num_sgprs;
   if (params->ir_str && params->ir_size) {
      out->ir = malloc(params->ir_size + 1);
      if (out->ir) {
         memcpy(out->ir, params->ir_str, params->ir_size);
         out->ir[params->ir_size] = '\0';
      }
   }
}

static void
init_target_info(struct radeon_info *info, enum amd_gfx_level gfx_level, enum radeon_family family)
{
   memset(info, 0, sizeof(*info));
   info->gfx_level = gfx_level;
   info->family = family;
   ac_fill_compiler_info(info, NULL, false);
}

static unsigned
count_substring(const char *haystack, const char *needle)
{
   if (!haystack || !needle || !needle[0])
      return 0;
   unsigned n = 0;
   const size_t len = strlen(needle);
   for (const char *p = strstr(haystack, needle); p; p = strstr(p + len, needle))
      n++;
   return n;
}

/* --------------------------------------------------------------------------
 * 1. Bit-exact software model of v_mad_i32_i24 / v_mad_u32_u24 (clamp = 0).
 * -------------------------------------------------------------------------- */
static uint32_t
hw_v_mad_i32_i24(uint32_t a, uint32_t b, uint32_t c)
{
   int32_t sa = (int32_t)((a & 0x00ffffffu) << 8) >> 8;
   int32_t sb = (int32_t)((b & 0x00ffffffu) << 8) >> 8;
   int64_t prod = (int64_t)sa * (int64_t)sb;
   return (uint32_t)((uint64_t)prod + (uint64_t)c);
}

static uint32_t
hw_v_mad_u32_u24(uint32_t a, uint32_t b, uint32_t c)
{
   uint64_t ua = (uint64_t)(a & 0x00ffffffu);
   uint64_t ub = (uint64_t)(b & 0x00ffffffu);
   return (uint32_t)(ua * ub + (uint64_t)c);
}

static void
test_mad24_arithmetic_equivalence(void)
{
   static const int32_t signed_vals[] = {
      -8388608, -32768, -32767, -128, -127, -1, 0, 1, 127, 32767, 8388607,
   };
   static const uint32_t unsigned_vals[] = {
      0u, 1u, 127u, 128u, 255u, 32767u, 32768u, 65535u, 0x00ffffffu,
   };
   static const uint32_t acc_vals[] = {
      0u, 1u, 0x7fffffffu, 0x80000000u, 0xfffffffeu, 0xffffffffu,
   };

   for (unsigned i = 0; i < ARRAY_SIZE(signed_vals); i++) {
      for (unsigned j = 0; j < ARRAY_SIZE(signed_vals); j++) {
         for (unsigned k = 0; k < ARRAY_SIZE(acc_vals); k++) {
            uint32_t a = (uint32_t)signed_vals[i];
            uint32_t b = (uint32_t)signed_vals[j];
            uint32_t c = acc_vals[k];
            uint32_t exact = a * b + c;
            CHECK(hw_v_mad_i32_i24(a, b, c) == exact);
         }
      }
   }

   for (unsigned i = 0; i < ARRAY_SIZE(unsigned_vals); i++) {
      for (unsigned j = 0; j < ARRAY_SIZE(unsigned_vals); j++) {
         for (unsigned k = 0; k < ARRAY_SIZE(acc_vals); k++) {
            uint32_t a = unsigned_vals[i];
            uint32_t b = unsigned_vals[j];
            uint32_t c = acc_vals[k];
            uint32_t exact = a * b + c;
            CHECK(hw_v_mad_u32_u24(a, b, c) == exact);
         }
      }
   }

   /* Negative controls: 25-bit values exceed 24-bit range and diverge from 32-bit mul. */
   CHECK(hw_v_mad_i32_i24(0x00800000u, 1u, 0u) != 0x00800000u);
   CHECK(hw_v_mad_u32_u24(0x01000000u, 1u, 0u) != 0x01000000u);
   printf("ok  test_mad24_arithmetic_equivalence\n");
}

/* --------------------------------------------------------------------------
 * 2. Direct nir_analyze_signed_range() tests.
 * -------------------------------------------------------------------------- */
static nir_signed_range
query_signed_range(nir_shader *shader, nir_def *def)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(shader);
   struct hash_table *uub_ht = _mesa_pointer_hash_table_create(NULL);
   nir_signed_range_state *st = nir_create_signed_analysis_state(impl, uub_ht, NULL);
   nir_signed_range r = nir_analyze_signed_range(st, nir_get_scalar(def, 0));
   ralloc_free(st);
   _mesa_hash_table_destroy(uub_ht, NULL);
   return r;
}

static void
test_signed_range_ibfe_and_subgroups(void)
{
   nir_shader_compiler_options opts = {0};
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &opts, "signed_range_ops");

   nir_def *x = nir_load_vector_arg_amd(&b, 1, .base = 0);
   nir_def *dyn = nir_load_vector_arg_amd(&b, 1, .base = 1);
   nir_def *lane = nir_load_vector_arg_amd(&b, 1, .base = 2);

   nir_def *ibfe8 = nir_ibfe(&b, x, nir_imm_int(&b, 4), nir_imm_int(&b, 8));
   nir_def *ibfe16 = nir_ibfe(&b, x, nir_imm_int(&b, 4), nir_imm_int(&b, 16));
   nir_def *ibfe24 = nir_ibfe(&b, x, nir_imm_int(&b, 0), nir_imm_int(&b, 24));
   nir_def *ibfe25 = nir_ibfe(&b, x, nir_imm_int(&b, 0), nir_imm_int(&b, 25));
   nir_def *ibfe32 = nir_ibfe(&b, x, nir_imm_int(&b, 0), nir_imm_int(&b, 32));
   nir_def *ibfe_dyn = nir_ibfe(&b, x, nir_imm_int(&b, 0), dyn);

   nir_def *shuf = nir_shuffle(&b, ibfe8, lane);
   nir_def *read_inv = nir_read_invocation(&b, ibfe16, lane);
   nir_def *read_first = nir_read_first_invocation(&b, ibfe8);
   nir_def *qbc = nir_quad_broadcast(&b, ibfe8, nir_imm_int(&b, 0));
   nir_def *qsh = nir_quad_swap_horizontal(&b, ibfe8);
   nir_def *mswiz = nir_masked_swizzle_amd(&b, ibfe8, .swizzle_mask = 0x1f);
   nir_def *winv = nir_write_invocation_amd(&b, ibfe8, ibfe16, lane);

   nir_signed_range r;
   r = query_signed_range(b.shader, ibfe8);
   CHECK(r.lower_bound == -128 && r.upper_bound == 127);

   r = query_signed_range(b.shader, ibfe16);
   CHECK(r.lower_bound == -32768 && r.upper_bound == 32767);

   r = query_signed_range(b.shader, ibfe24);
   CHECK(r.lower_bound == -8388608 && r.upper_bound == 8388607);

   r = query_signed_range(b.shader, ibfe25);
   CHECK(r.lower_bound == -16777216 && r.upper_bound == 16777215);

   /* Must NOT clamp to 31 bits on 32-bit or dynamic width. */
   r = query_signed_range(b.shader, ibfe32);
   CHECK(r.lower_bound == INT32_MIN && r.upper_bound == INT32_MAX);

   r = query_signed_range(b.shader, ibfe_dyn);
   CHECK(r.lower_bound == INT32_MIN && r.upper_bound == INT32_MAX);

   /* Subgroup lane-permutation intrinsics preserve signed range. */
   r = query_signed_range(b.shader, shuf);
   CHECK(r.lower_bound == -128 && r.upper_bound == 127);

   r = query_signed_range(b.shader, read_inv);
   CHECK(r.lower_bound == -32768 && r.upper_bound == 32767);

   r = query_signed_range(b.shader, read_first);
   CHECK(r.lower_bound == -128 && r.upper_bound == 127);

   r = query_signed_range(b.shader, qbc);
   CHECK(r.lower_bound == -128 && r.upper_bound == 127);

   r = query_signed_range(b.shader, qsh);
   CHECK(r.lower_bound == -128 && r.upper_bound == 127);

   r = query_signed_range(b.shader, mswiz);
   CHECK(r.lower_bound == -128 && r.upper_bound == 127);

   r = query_signed_range(b.shader, winv);
   CHECK(r.lower_bound == -32768 && r.upper_bound == 32767);

   /* masked_swizzle_amd on strictly positive [5, 8] includes 0 for bound_ctrl safety. */
   nir_def *pos = nir_iadd_imm(&b, nir_iand_imm(&b, x, 3), 5);
   nir_def *mswiz_pos = nir_masked_swizzle_amd(&b, pos, .swizzle_mask = 0x1f);
   r = query_signed_range(b.shader, mswiz_pos);
   CHECK(r.lower_bound == 0 && r.upper_bound == 8);

   ralloc_free(b.shader);
   printf("ok  test_signed_range_ibfe_and_subgroups\n");
}

enum shared_range_case {
   SHARED_SAFE_I8,
   SHARED_SAFE_U16,
   SHARED_UNSAFE_NON_COMPUTE,
   SHARED_UNSAFE_FULL_32BIT,
   SHARED_UNSAFE_TYPE_PUN_16BIT,
   SHARED_UNSAFE_MISALIGNED_ALIGN,
   SHARED_UNSAFE_MISALIGNED_BASE,
   SHARED_UNSAFE_ATOMIC,
   SHARED_UNSAFE_CYCLIC,
   SHARED_UNSAFE_ZERO_WRMASK,
};

static void
test_signed_range_shared_memory(void)
{
   nir_shader_compiler_options opts = {0};

   static const struct {
      enum shared_range_case kind;
      const char *name;
      int32_t expect_lb;
      int32_t expect_ub;
   } cases[] = {
      {SHARED_SAFE_I8, "safe_i8", -128, 127},
      {SHARED_SAFE_U16, "safe_u16", 0, 65535},
      {SHARED_UNSAFE_NON_COMPUTE, "non_compute", INT32_MIN, INT32_MAX},
      {SHARED_UNSAFE_FULL_32BIT, "full_32bit", INT32_MIN, INT32_MAX},
      {SHARED_UNSAFE_TYPE_PUN_16BIT, "type_pun_16bit", INT32_MIN, INT32_MAX},
      {SHARED_UNSAFE_MISALIGNED_ALIGN, "misaligned_align", INT32_MIN, INT32_MAX},
      {SHARED_UNSAFE_MISALIGNED_BASE, "misaligned_base", INT32_MIN, INT32_MAX},
      {SHARED_UNSAFE_ATOMIC, "shared_atomic", INT32_MIN, INT32_MAX},
      {SHARED_UNSAFE_CYCLIC, "cyclic_store", INT32_MIN, INT32_MAX},
      {SHARED_UNSAFE_ZERO_WRMASK, "zero_wrmask", INT32_MIN, INT32_MAX},
   };

   for (unsigned i = 0; i < ARRAY_SIZE(cases); i++) {
      mesa_shader_stage stage =
         cases[i].kind == SHARED_UNSAFE_NON_COMPUTE ? MESA_SHADER_TESS_CTRL : MESA_SHADER_COMPUTE;
      nir_builder b = nir_builder_init_simple_shader(stage, &opts, "%s", cases[i].name);

      nir_def *x = nir_load_vector_arg_amd(&b, 1, .base = 0);
      nir_def *off = nir_ishl_imm(&b, nir_load_vector_arg_amd(&b, 1, .base = 1), 2);
      nir_def *val_i8 = nir_ibfe(&b, x, nir_imm_int(&b, 0), nir_imm_int(&b, 8));
      nir_def *val_u16 = nir_ubfe(&b, x, nir_imm_int(&b, 0), nir_imm_int(&b, 16));

      switch (cases[i].kind) {
      case SHARED_SAFE_I8:
      case SHARED_UNSAFE_NON_COMPUTE:
         nir_store_shared(&b, val_i8, off, .write_mask = 1, .align_mul = 4);
         break;
      case SHARED_SAFE_U16:
         nir_store_shared(&b, val_u16, off, .write_mask = 1, .align_mul = 4);
         break;
      case SHARED_UNSAFE_FULL_32BIT:
         nir_store_shared(&b, val_i8, off, .write_mask = 1, .align_mul = 4);
         nir_store_shared(&b, x, nir_iadd_imm(&b, off, 4), .write_mask = 1, .align_mul = 4);
         break;
      case SHARED_UNSAFE_TYPE_PUN_16BIT:
         nir_store_shared(&b, val_i8, off, .write_mask = 1, .align_mul = 4);
         nir_store_shared(&b, nir_u2u16(&b, x), off, .write_mask = 1, .align_mul = 2);
         break;
      case SHARED_UNSAFE_MISALIGNED_ALIGN:
         nir_store_shared(&b, val_i8, off, .write_mask = 1, .align_mul = 2);
         break;
      case SHARED_UNSAFE_MISALIGNED_BASE:
         nir_store_shared(&b, val_i8, off, .base = 2, .write_mask = 1, .align_mul = 4);
         break;
      case SHARED_UNSAFE_ATOMIC:
         nir_store_shared(&b, val_i8, off, .write_mask = 1, .align_mul = 4);
         nir_shared_atomic(&b, 32, off, nir_imm_int(&b, 1), .atomic_op = nir_atomic_op_iadd);
         break;
      case SHARED_UNSAFE_CYCLIC: {
         nir_store_shared(&b, val_i8, off, .write_mask = 1, .align_mul = 4);
         nir_def *prev = nir_load_shared(&b, 1, 32, off, .align_mul = 4);
         nir_store_shared(&b, nir_iadd_imm(&b, prev, 1), off, .write_mask = 1, .align_mul = 4);
         break;
      }
      case SHARED_UNSAFE_ZERO_WRMASK: {
         nir_intrinsic_instr *st = nir_store_shared(&b, val_i8, off, .write_mask = 1, .align_mul = 4);
         nir_intrinsic_set_write_mask(st, 0);
         break;
      }
      }

      nir_def *loaded = nir_load_shared(&b, 1, 32, off, .align_mul = 4);
      nir_signed_range r = query_signed_range(b.shader, loaded);
      CHECKF(r.lower_bound == cases[i].expect_lb && r.upper_bound == cases[i].expect_ub,
             "%s: got [%d, %d], want [%d, %d]", cases[i].name, r.lower_bound, r.upper_bound,
             cases[i].expect_lb, cases[i].expect_ub);

      ralloc_free(b.shader);
   }

   printf("ok  test_signed_range_shared_memory\n");
}

/* --------------------------------------------------------------------------
 * 3. End-to-end ACO ISA selection & MAD fusion tests across GFX10..GFX12.
 * -------------------------------------------------------------------------- */
enum aco_mad_case {
   ACO_IBFE_8,
   ACO_IBFE_16,
   ACO_UBFE_8,
   ACO_UBFE_16,
   ACO_SHUFFLE_I8,
   ACO_SHUFFLE_U8,
   ACO_SHARED_I8,
   ACO_SHARED_U16,
   ACO_REJECT_IBFE_25,
   ACO_REJECT_IBFE_DYN,
   ACO_REJECT_UBFE_25,
   ACO_REJECT_UBFE_DYN,
   ACO_REJECT_SHARED_ATOMIC,
};

static bool
compile_synthetic_mad_case(const struct radeon_info *info, enum aco_mad_case kind, struct aco_out *out)
{
   memset(out, 0, sizeof(*out));
   nir_shader_compiler_options nir_opts;
   ac_nir_set_options(&info->compiler_info, false, &nir_opts);

   const unsigned wave_size = 32;
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &nir_opts, "mad24_test");
   b.shader->info.workgroup_size[0] = wave_size;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.api_subgroup_size = wave_size;
   b.shader->info.min_subgroup_size = wave_size;
   b.shader->info.max_subgroup_size = wave_size;
   b.shader->info.shared_size = 256;

   nir_def *a_in = nir_load_vector_arg_amd(&b, 1, .base = 0);
   nir_def *b_in = nir_load_vector_arg_amd(&b, 1, .base = 1);
   nir_def *acc = nir_load_vector_arg_amd(&b, 1, .base = 2);
   nir_def *extra = nir_load_vector_arg_amd(&b, 1, .base = 3);
   nir_def *out_ptr_v = nir_load_scalar_arg_amd(&b, 2, .base = 0);
   nir_def *out_addr = nir_pack_64_2x32_split(&b, nir_channel(&b, out_ptr_v, 0), nir_channel(&b, out_ptr_v, 1));

   nir_def *lhs = NULL;
   nir_def *rhs = NULL;
   switch (kind) {
   case ACO_IBFE_8:
      lhs = nir_ibfe(&b, a_in, nir_imm_int(&b, 4), nir_imm_int(&b, 8));
      rhs = nir_ibfe(&b, b_in, nir_imm_int(&b, 4), nir_imm_int(&b, 8));
      break;
   case ACO_IBFE_16:
      lhs = nir_ibfe(&b, a_in, nir_imm_int(&b, 4), nir_imm_int(&b, 16));
      rhs = nir_ibfe(&b, b_in, nir_imm_int(&b, 4), nir_imm_int(&b, 16));
      break;
   case ACO_UBFE_8:
      lhs = nir_ubfe(&b, a_in, nir_imm_int(&b, 4), nir_imm_int(&b, 8));
      rhs = nir_ubfe(&b, b_in, nir_imm_int(&b, 4), nir_imm_int(&b, 8));
      break;
   case ACO_UBFE_16:
      lhs = nir_ubfe(&b, a_in, nir_imm_int(&b, 4), nir_imm_int(&b, 16));
      rhs = nir_ubfe(&b, b_in, nir_imm_int(&b, 4), nir_imm_int(&b, 16));
      break;
   case ACO_SHUFFLE_I8: {
      nir_def *a8 = nir_ibfe(&b, a_in, nir_imm_int(&b, 4), nir_imm_int(&b, 8));
      nir_def *b8 = nir_ibfe(&b, b_in, nir_imm_int(&b, 4), nir_imm_int(&b, 8));
      lhs = nir_shuffle(&b, a8, extra);
      rhs = nir_shuffle(&b, b8, extra);
      break;
   }
   case ACO_SHUFFLE_U8: {
      nir_def *a8 = nir_ubfe(&b, a_in, nir_imm_int(&b, 4), nir_imm_int(&b, 8));
      nir_def *b8 = nir_ubfe(&b, b_in, nir_imm_int(&b, 4), nir_imm_int(&b, 8));
      lhs = nir_shuffle(&b, a8, extra);
      rhs = nir_shuffle(&b, b8, extra);
      break;
   }
   case ACO_SHARED_I8:
   case ACO_SHARED_U16:
   case ACO_REJECT_SHARED_ATOMIC: {
      nir_def *off_a = nir_ishl_imm(&b, nir_iand_imm(&b, extra, 15), 2);
      nir_def *off_b = nir_iadd_imm(&b, off_a, 64);
      nir_def *va = (kind == ACO_SHARED_U16)
                       ? nir_ubfe(&b, a_in, nir_imm_int(&b, 4), nir_imm_int(&b, 16))
                       : nir_ibfe(&b, a_in, nir_imm_int(&b, 4), nir_imm_int(&b, 8));
      nir_def *vb = (kind == ACO_SHARED_U16)
                       ? nir_ubfe(&b, b_in, nir_imm_int(&b, 4), nir_imm_int(&b, 16))
                       : nir_ibfe(&b, b_in, nir_imm_int(&b, 4), nir_imm_int(&b, 8));
      nir_store_shared(&b, va, off_a, .write_mask = 1, .align_mul = 4);
      nir_store_shared(&b, vb, off_b, .write_mask = 1, .align_mul = 4);
      if (kind == ACO_REJECT_SHARED_ATOMIC)
         nir_shared_atomic(&b, 32, off_a, nir_imm_int(&b, 1), .atomic_op = nir_atomic_op_iadd);
      nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP, .memory_scope = SCOPE_WORKGROUP,
                  .memory_semantics = NIR_MEMORY_ACQ_REL, .memory_modes = nir_var_mem_shared);
      lhs = nir_load_shared(&b, 1, 32, off_a, .align_mul = 4);
      rhs = nir_load_shared(&b, 1, 32, off_b, .align_mul = 4);
      break;
   }
   case ACO_REJECT_IBFE_25:
      lhs = nir_ibfe(&b, a_in, nir_imm_int(&b, 0), nir_imm_int(&b, 25));
      rhs = nir_ibfe(&b, b_in, nir_imm_int(&b, 0), nir_imm_int(&b, 25));
      break;
   case ACO_REJECT_IBFE_DYN:
      lhs = nir_ibfe(&b, a_in, nir_imm_int(&b, 0), extra);
      rhs = nir_ibfe(&b, b_in, nir_imm_int(&b, 0), extra);
      break;
   case ACO_REJECT_UBFE_25:
      lhs = nir_ubfe(&b, a_in, nir_imm_int(&b, 0), nir_imm_int(&b, 25));
      rhs = nir_ubfe(&b, b_in, nir_imm_int(&b, 0), nir_imm_int(&b, 25));
      break;
   case ACO_REJECT_UBFE_DYN:
      lhs = nir_ubfe(&b, a_in, nir_imm_int(&b, 0), extra);
      rhs = nir_ubfe(&b, b_in, nir_imm_int(&b, 0), extra);
      break;
   }

   nir_def *res = nir_iadd(&b, acc, nir_imul(&b, lhs, rhs));
   nir_store_global(&b, res, out_addr, .write_mask = 1, .align_mul = 4);

   ac_nir_lower_global_access(b.shader, info->gfx_level);
   nir_opt_copy_prop(b.shader);
   nir_opt_dce(b.shader);
   nir_opt_uub(b.shader, &(nir_opt_uub_options){0});
   radv_optimize_nir_algebraic(b.shader, true, true, info->gfx_level);
   nir_lower_load_const_to_scalar(b.shader);
   ac_nir_lower_global_access(b.shader, info->gfx_level);
   nir_opt_copy_prop(b.shader);
   nir_opt_dce(b.shader);

   struct ac_shader_args args;
   memset(&args, 0, sizeof(args));
   struct ac_arg sptr, va, vb, vc, vd;
   ac_add_arg(&args, AC_ARG_SGPR, 2, AC_ARG_VALUE, &sptr);
   ac_add_arg(&args, AC_ARG_VGPR, 1, AC_ARG_VALUE, &va);
   ac_add_arg(&args, AC_ARG_VGPR, 1, AC_ARG_VALUE, &vb);
   ac_add_arg(&args, AC_ARG_VGPR, 1, AC_ARG_VALUE, &vc);
   ac_add_arg(&args, AC_ARG_VGPR, 1, AC_ARG_VALUE, &vd);

   struct aco_compiler_options aco_opts = {
      .compiler_info = &info->compiler_info,
      .family = info->family,
      .gfx_level = info->gfx_level,
      .record_ir = true,
   };
   struct aco_shader_info aco_info = {
      .hw_stage = AC_HW_COMPUTE_SHADER,
      .wave_size = wave_size,
      .workgroup_size = wave_size,
   };
   void *priv = out;
   aco_compile_shader(&aco_opts, &aco_info, 1, &b.shader, &args, collect_aco_out, &priv);
   ralloc_free(b.shader);
   return out->code_dw > 0 && out->ir != NULL;
}

static void
test_aco_mad24_multi_gpu(void)
{
   static const struct {
      const char *name;
      enum amd_gfx_level gfx_level;
      enum radeon_family family;
   } targets[] = {
      {"GFX10 (gfx1013)", GFX10, CHIP_GFX1013},
      {"GFX10.3 (Navi21)", GFX10_3, CHIP_NAVI21},
      {"GFX11 (Navi31)", GFX11, CHIP_NAVI31},
      {"GFX12 (GFX1201)", GFX12, CHIP_GFX1201},
   };

   static const struct {
      enum aco_mad_case kind;
      const char *name;
      const char *expect_op;
      const char *forbid_op;
   } cases[] = {
      {ACO_IBFE_8, "ibfe8", "v_mad_i32_i24", "p_v_mad_u32"},
      {ACO_IBFE_16, "ibfe16", "v_mad_i32_i24", "p_v_mad_u32"},
      {ACO_UBFE_8, "ubfe8", "v_mad_u32_u24", "p_v_mad_u32"},
      {ACO_UBFE_16, "ubfe16", "v_mad_u32_u24", "p_v_mad_u32"},
      {ACO_SHUFFLE_I8, "shuffle_i8", "v_mad_i32_i24", "p_v_mad_u32"},
      {ACO_SHUFFLE_U8, "shuffle_u8", "v_mad_u32_u24", "p_v_mad_u32"},
      {ACO_SHARED_I8, "shared_i8", "v_mad_i32_i24", "p_v_mad_u32"},
      {ACO_SHARED_U16, "shared_u16", "v_mad_u32_u24", "p_v_mad_u32"},
      {ACO_REJECT_IBFE_25, "reject_ibfe25", "p_v_mad_u32", "v_mad_i32_i24"},
      {ACO_REJECT_IBFE_DYN, "reject_ibfe_dyn", "p_v_mad_u32", "v_mad_i32_i24"},
      {ACO_REJECT_UBFE_25, "reject_ubfe25", "p_v_mad_u32", "v_mad_u32_u24"},
      {ACO_REJECT_UBFE_DYN, "reject_ubfe_dyn", "p_v_mad_u32", "v_mad_u32_u24"},
      {ACO_REJECT_SHARED_ATOMIC, "reject_shared_atomic", "p_v_mad_u32", "v_mad_i32_i24"},
   };

   for (unsigned t = 0; t < ARRAY_SIZE(targets); t++) {
      struct radeon_info info;
      init_target_info(&info, targets[t].gfx_level, targets[t].family);

      for (unsigned c = 0; c < ARRAY_SIZE(cases); c++) {
         struct aco_out out;
         bool ok = compile_synthetic_mad_case(&info, cases[c].kind, &out);
         CHECKF(ok, "%s %s compile failed", targets[t].name, cases[c].name);
         if (ok) {
            unsigned got_expect = count_substring(out.ir, cases[c].expect_op);
            unsigned got_forbid = count_substring(out.ir, cases[c].forbid_op);
            CHECKF(got_expect >= 1 && got_forbid == 0, "%s %s: %s=%u, %s=%u", targets[t].name, cases[c].name,
                   cases[c].expect_op, got_expect, cases[c].forbid_op, got_forbid);
            if (targets[t].family == CHIP_GFX1013) {
               CHECKF(count_substring(out.ir, "v_dot") == 0, "%s %s emitted forbidden v_dot", targets[t].name,
                      cases[c].name);
            }
         }
         free(out.ir);
      }
   }

   printf("ok  test_aco_mad24_multi_gpu (%zu targets x %zu cases)\n", ARRAY_SIZE(targets), ARRAY_SIZE(cases));
}

/* --------------------------------------------------------------------------
 * 4. GFX1013 default INT8 sdot_4x8_iadd mad3 lowering tests.
 * -------------------------------------------------------------------------- */
static uint32_t
ref_sdot_4x8_iadd(uint32_t a, uint32_t b, uint32_t acc)
{
   int64_t sum = 0;
   for (unsigned lane = 0; lane < 4; lane++) {
      int8_t sa = (int8_t)((a >> (lane * 8)) & 0xffu);
      int8_t sb = (int8_t)((b >> (lane * 8)) & 0xffu);
      sum += (int64_t)sa * (int64_t)sb;
   }
   return (uint32_t)((uint64_t)sum + (uint64_t)acc);
}

static uint32_t
hw_sdot_4x8_mad3(uint32_t a, uint32_t b, uint32_t acc)
{
   uint32_t sa0 = (uint32_t)(int32_t)(int8_t)(a & 0xffu);
   uint32_t sb0 = (uint32_t)(int32_t)(int8_t)(b & 0xffu);
   uint32_t r = hw_v_mad_i32_i24(sa0, sb0, 0u);
   for (unsigned lane = 1; lane < 4; lane++) {
      uint32_t sal = (uint32_t)(int32_t)(int8_t)((a >> (lane * 8)) & 0xffu);
      uint32_t sbl = (uint32_t)(int32_t)(int8_t)((b >> (lane * 8)) & 0xffu);
      r = hw_v_mad_i32_i24(sal, sbl, r);
   }
   return r + acc;
}

static void
test_gfx1013_sdot_mad3_default(void)
{
   /* 4a. Bit-exact INT8 dot4 mad3 semantics across extreme & random vectors. */
   static const uint32_t vec_edges[] = {
      0x00000000u, 0x80808080u, 0x7f7f7f7fu, 0xffffffffu,
      0x807f807fu, 0x7f807f80u, 0x81807e7fu, 0x01ff01ffu,
   };
   static const uint32_t acc_edges[] = {
      0u, 1u, 0x7fffffffu, 0x80000000u, 0xffff0000u, 0xffffffffu,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(vec_edges); i++) {
      for (unsigned j = 0; j < ARRAY_SIZE(vec_edges); j++) {
         for (unsigned k = 0; k < ARRAY_SIZE(acc_edges); k++) {
            CHECK(hw_sdot_4x8_mad3(vec_edges[i], vec_edges[j], acc_edges[k]) ==
                  ref_sdot_4x8_iadd(vec_edges[i], vec_edges[j], acc_edges[k]));
         }
      }
   }
   uint64_t rng = 0xb0c2500c0deULL;
   for (unsigned i = 0; i < 4096; i++) {
      rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
      uint32_t a = (uint32_t)(rng >> 32);
      rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
      uint32_t b = (uint32_t)(rng >> 32);
      rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
      uint32_t c = (uint32_t)(rng >> 32);
      CHECK(hw_sdot_4x8_mad3(a, b, c) == ref_sdot_4x8_iadd(a, b, c));
   }

   /* 4b. GFX1013: dynamic sdot_4x8_iadd lowers via mad3 -> >=3 v_mad_i32_i24, 0 v_dot. */
   struct radeon_info gfx1013;
   init_target_info(&gfx1013, GFX10, CHIP_GFX1013);
   CHECK(!gfx1013.compiler_info.has_accelerated_dot_product);

   nir_shader_compiler_options opts1013;
   ac_nir_set_options(&gfx1013.compiler_info, false, &opts1013);
   CHECK(!opts1013.has_sdot_4x8 && opts1013.has_imad24_ir3);

   {
      const unsigned wave_size = 64;
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &opts1013, "sdot_mad3_dyn");
      b.shader->info.workgroup_size[0] = wave_size;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;
      b.shader->info.api_subgroup_size = wave_size;
      b.shader->info.min_subgroup_size = wave_size;
      b.shader->info.max_subgroup_size = wave_size;

      nir_def *a_in = nir_load_vector_arg_amd(&b, 1, .base = 0);
      nir_def *b_in = nir_load_vector_arg_amd(&b, 1, .base = 1);
      nir_def *acc = nir_load_vector_arg_amd(&b, 1, .base = 2);
      nir_def *out_ptr_v = nir_load_scalar_arg_amd(&b, 2, .base = 0);
      nir_def *out_addr = nir_pack_64_2x32_split(&b, nir_channel(&b, out_ptr_v, 0), nir_channel(&b, out_ptr_v, 1));

      nir_def *res = nir_sdot_4x8_iadd(&b, a_in, b_in, acc);
      nir_store_global(&b, res, out_addr, .write_mask = 1, .align_mul = 4);

      radv_optimize_nir_defer_sdot(b.shader);
      bool lowered = radv_nir_lower_sdot_4x8_mad3(b.shader);
      CHECK(lowered);
      radv_optimize_nir(b.shader, false);

      ac_nir_lower_global_access(b.shader, gfx1013.gfx_level);
      radv_optimize_nir_algebraic(b.shader, true, true, gfx1013.gfx_level);
      nir_lower_load_const_to_scalar(b.shader);
      nir_opt_copy_prop(b.shader);
      nir_opt_dce(b.shader);

      struct ac_shader_args args;
      memset(&args, 0, sizeof(args));
      struct ac_arg sptr, va, vb, vc;
      ac_add_arg(&args, AC_ARG_SGPR, 2, AC_ARG_VALUE, &sptr);
      ac_add_arg(&args, AC_ARG_VGPR, 1, AC_ARG_VALUE, &va);
      ac_add_arg(&args, AC_ARG_VGPR, 1, AC_ARG_VALUE, &vb);
      ac_add_arg(&args, AC_ARG_VGPR, 1, AC_ARG_VALUE, &vc);

      struct aco_compiler_options aco_opts = {
         .compiler_info = &gfx1013.compiler_info,
         .family = gfx1013.family,
         .gfx_level = gfx1013.gfx_level,
         .record_ir = true,
      };
      struct aco_shader_info aco_info = {
         .hw_stage = AC_HW_COMPUTE_SHADER,
         .wave_size = wave_size,
         .workgroup_size = wave_size,
      };
      struct aco_out out = {0};
      void *priv = &out;
      aco_compile_shader(&aco_opts, &aco_info, 1, &b.shader, &args, collect_aco_out, &priv);
      CHECK(out.code_dw > 0 && out.ir != NULL);
      if (out.ir) {
         CHECKF(count_substring(out.ir, "v_mad_i32_i24") >= 3, "expected >=3 v_mad_i32_i24, got %u",
                count_substring(out.ir, "v_mad_i32_i24"));
         CHECKF(count_substring(out.ir, "v_mul_i32_i24") >= 1, "expected >=1 v_mul_i32_i24, got %u",
                count_substring(out.ir, "v_mul_i32_i24"));
         CHECKF(count_substring(out.ir, "v_dot") == 0, "gfx1013 emitted forbidden v_dot");
      }
      free(out.ir);
      ralloc_free(b.shader);
   }

   /* 4c. Constant-weight sdot_4x8_iadd and saturating sdot_4x8_iadd_sat are left untouched. */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &opts1013, "sdot_skip");
      nir_def *a_in = nir_load_vector_arg_amd(&b, 1, .base = 0);
      nir_def *b_in = nir_load_vector_arg_amd(&b, 1, .base = 1);
      nir_def *acc = nir_load_vector_arg_amd(&b, 1, .base = 2);
      nir_def *r1 = nir_sdot_4x8_iadd(&b, a_in, nir_imm_int(&b, 0x05030201), acc);
      nir_def *r2 = nir_sdot_4x8_iadd_sat(&b, a_in, b_in, r1);
      nir_def *out_ptr_v = nir_load_scalar_arg_amd(&b, 2, .base = 0);
      nir_def *out_addr = nir_pack_64_2x32_split(&b, nir_channel(&b, out_ptr_v, 0), nir_channel(&b, out_ptr_v, 1));
      nir_store_global(&b, r2, out_addr, .write_mask = 1, .align_mul = 4);
      CHECK(!radv_nir_lower_sdot_4x8_mad3(b.shader));
      ralloc_free(b.shader);
   }

   /* 4d. Non-gfx1013 targets with hardware dot4 (GFX10.3/GFX11/GFX12) are untouched. */
   static const struct {
      enum amd_gfx_level gfx_level;
      enum radeon_family family;
   } hw_dot_targets[] = {
      {GFX10_3, CHIP_NAVI21},
      {GFX11, CHIP_NAVI31},
      {GFX12, CHIP_GFX1201},
   };
   for (unsigned t = 0; t < ARRAY_SIZE(hw_dot_targets); t++) {
      struct radeon_info other;
      init_target_info(&other, hw_dot_targets[t].gfx_level, hw_dot_targets[t].family);
      nir_shader_compiler_options other_opts;
      ac_nir_set_options(&other.compiler_info, false, &other_opts);
      CHECK(other_opts.has_sdot_4x8);

      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &other_opts, "sdot_other_gpu");
      nir_def *a_in = nir_load_vector_arg_amd(&b, 1, .base = 0);
      nir_def *b_in = nir_load_vector_arg_amd(&b, 1, .base = 1);
      nir_def *acc = nir_load_vector_arg_amd(&b, 1, .base = 2);
      nir_def *res = nir_sdot_4x8_iadd(&b, a_in, b_in, acc);
      nir_def *out_ptr_v = nir_load_scalar_arg_amd(&b, 2, .base = 0);
      nir_def *out_addr = nir_pack_64_2x32_split(&b, nir_channel(&b, out_ptr_v, 0), nir_channel(&b, out_ptr_v, 1));
      nir_store_global(&b, res, out_addr, .write_mask = 1, .align_mul = 4);
      CHECK(!radv_nir_lower_sdot_4x8_mad3(b.shader));
      ralloc_free(b.shader);
   }

   printf("ok  test_gfx1013_sdot_mad3_default\n");
}

/* --------------------------------------------------------------------------
 * Optional offline SPIR-V ISA inspector (--inspect [--ir] [--nir] <file.spv>...)
 * -------------------------------------------------------------------------- */
struct spv_desc_state {
   struct ac_arg desc_args[8];
   struct ac_arg pc_arg;
};

static bool
lower_spv_descriptors(nir_builder *b, nir_intrinsic_instr *intrin, void *data)
{
   struct spv_desc_state *st = data;
   b->cursor = nir_before_instr(&intrin->instr);

   switch (intrin->intrinsic) {
   case nir_intrinsic_vulkan_resource_index: {
      unsigned binding = nir_intrinsic_binding(intrin);
      if (binding >= ARRAY_SIZE(st->desc_args))
         binding = 0;
      nir_def *desc = nir_load_scalar_arg_amd(b, 4, .base = st->desc_args[binding].arg_index);
      nir_def_replace(&intrin->def, desc);
      return true;
   }
   case nir_intrinsic_load_vulkan_descriptor:
      nir_def_replace(&intrin->def, intrin->src[0].ssa);
      return true;
   case nir_intrinsic_load_push_constant: {
      nir_def *pc_ptr = nir_load_scalar_arg_amd(b, 2, .base = st->pc_arg.arg_index);
      nir_def *addr = nir_pack_64_2x32_split(b, nir_channel(b, pc_ptr, 0), nir_channel(b, pc_ptr, 1));
      nir_def *off = nir_iadd_imm(b, intrin->src[0].ssa, nir_intrinsic_base(intrin));
      addr = nir_iadd(b, addr, nir_u2u64(b, off));
      nir_def *val = nir_load_global(b, intrin->def.num_components, intrin->def.bit_size, addr, .align_mul = 4);
      nir_def_replace(&intrin->def, val);
      return true;
   }
   default:
      return false;
   }
}

static bool
inspect_spirv_file(const char *path, bool dump_ir, bool dump_nir)
{
   FILE *f = fopen(path, "rb");
   if (!f) {
      fprintf(stderr, "cannot open %s\n", path);
      return false;
   }
   fseek(f, 0, SEEK_END);
   long fsz = ftell(f);
   fseek(f, 0, SEEK_SET);
   if (fsz <= 0 || (fsz % 4) != 0) {
      fclose(f);
      return false;
   }
   size_t nwords = (size_t)fsz / 4;
   uint32_t *words = malloc((size_t)fsz);
   if (!words || fread(words, 4, nwords, f) != nwords) {
      fclose(f);
      free(words);
      return false;
   }
   fclose(f);

   struct radeon_info info;
   init_target_info(&info, GFX10, CHIP_GFX1013);
   nir_shader_compiler_options nir_opts;
   ac_nir_set_options(&info.compiler_info, false, &nir_opts);
   nir_opts.max_unroll_iterations = 32;

   struct spirv_to_nir_options spv_opts = {
      .environment = NIR_SPIRV_VULKAN,
      .ubo_addr_format = nir_address_format_vec2_index_32bit_offset,
      .ssbo_addr_format = nir_address_format_vec2_index_32bit_offset,
      .phys_ssbo_addr_format = nir_address_format_64bit_global,
      .push_const_addr_format = nir_address_format_logical,
      .shared_addr_format = nir_address_format_32bit_offset,
      .constant_addr_format = nir_address_format_64bit_global,
      .skip_os_break_in_debug_build = true,
   };

   nir_shader *s = spirv_to_nir(words, nwords, NULL, MESA_SHADER_COMPUTE, "main", &spv_opts, &nir_opts);
   free(words);
   if (!s)
      return false;

   const unsigned wave_size = 32;
   const unsigned wg_size = s->info.workgroup_size[0] * s->info.workgroup_size[1] * s->info.workgroup_size[2];
   s->info.api_subgroup_size = wave_size;
   s->info.min_subgroup_size = wave_size;
   s->info.max_subgroup_size = wave_size;

   nir_lower_variable_initializers(s, nir_var_function_temp);
   nir_lower_returns(s);
   nir_inline_functions(s);
   nir_remove_non_cmat_call_entrypoints(s);
   nir_opt_deref(s);
   nir_lower_variable_initializers(s, ~0);
   nir_split_per_member_structs(s);
   nir_lower_global_vars_to_local(s);
   nir_lower_vars_to_ssa(s);
   nir_lower_system_values(s);
   nir_lower_compute_system_values(s, &(nir_lower_compute_system_values_options){0});

   const nir_lower_subgroups_options sg = {
      .subgroup_size = wave_size,
      .ballot_bit_size = wave_size,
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
   nir_lower_subgroups(s, &sg);
   nir_lower_load_const_to_scalar(s);
   nir_opt_shrink_stores(s, true);
   nir_opt_find_array_copies(s);
   nir_lower_vars_to_ssa(s);
   radv_optimize_nir(s, false);
   nir_lower_var_copies(s);
   nir_lower_memcpy(s);
   ac_nir_lower_indirect_derefs(s);
   radv_optimize_nir(s, false);

   nir_lower_explicit_io(s, nir_var_mem_push_const, nir_address_format_32bit_offset);
   nir_lower_explicit_io(s, nir_var_mem_ubo | nir_var_mem_ssbo, nir_address_format_vec2_index_32bit_offset);
   nir_lower_vars_to_explicit_types(s, nir_var_mem_shared, glsl_get_natural_size_align_bytes);
   nir_lower_explicit_io(s, nir_var_mem_shared, nir_address_format_32bit_offset);
   nir_lower_vars_to_explicit_types(s, nir_var_function_temp, glsl_get_natural_size_align_bytes);
   nir_lower_explicit_io(s, nir_var_function_temp, nir_address_format_32bit_offset);

   struct ac_shader_args args;
   memset(&args, 0, sizeof(args));
   struct spv_desc_state st;
   memset(&st, 0, sizeof(st));
   for (unsigned i = 0; i < 4; i++)
      ac_add_arg(&args, AC_ARG_SGPR, 4, AC_ARG_VALUE, &st.desc_args[i]);
   ac_add_arg(&args, AC_ARG_SGPR, 2, AC_ARG_VALUE, &st.pc_arg);
   for (unsigned i = 0; i < 3; i++)
      ac_add_arg(&args, AC_ARG_SGPR, 1, AC_ARG_VALUE, &args.workgroup_ids[i]);
   ac_add_arg(&args, AC_ARG_VGPR, 1, AC_ARG_VALUE, &args.local_invocation_id_x);
   ac_add_arg(&args, AC_ARG_VGPR, 1, AC_ARG_VALUE, &args.local_invocation_id_y);
   ac_add_arg(&args, AC_ARG_VGPR, 1, AC_ARG_VALUE, &args.local_invocation_id_z);

   nir_shader_intrinsics_pass(s, lower_spv_descriptors, nir_metadata_control_flow, &st);
   ac_nir_lower_intrinsics_to_args(s, &args,
                                   &(ac_nir_lower_intrinsics_to_args_options){
                                      .gfx_level = info.gfx_level,
                                      .hw_stage = AC_HW_COMPUTE_SHADER,
                                      .wave_size = wave_size,
                                      .workgroup_size = wg_size ? wg_size : wave_size,
                                   });

   ac_nir_lower_mem_access_bit_sizes(s, info.gfx_level, false);
   {
      struct ac_nir_config cfg = {info.gfx_level, true};
      nir_load_store_vectorize_options late_vec = {
         .modes = nir_var_mem_global | nir_var_mem_shared | nir_var_shader_out | nir_var_mem_task_payload |
                  nir_var_shader_in,
         .callback = ac_nir_mem_vectorize_callback,
         .cb_data = &cfg,
         .robust_modes = 0,
         .bounds_checked_modes = nir_var_mem_ssbo | nir_var_mem_ubo | nir_var_mem_shared,
         .has_shared2_amd = true,
      };
      nir_opt_load_store_vectorize(s, &late_vec);
   }
   ac_nir_lower_mem_access_bit_sizes(s, info.gfx_level, false);
   ac_nir_lower_global_access(s, info.gfx_level);
   nir_lower_int64(s);
   nir_opt_uub(s, &(nir_opt_uub_options){0});
   radv_optimize_nir_algebraic(s, true, true, info.gfx_level);
   nir_lower_fp16_casts(s, nir_lower_fp16_split_fp64);
   if (ac_nir_might_lower_bit_size(s)) {
      nir_divergence_analysis(s);
      nir_lower_bit_size(s, ac_nir_lower_bit_size_callback, &info.gfx_level);
   }
   nir_opt_vectorize(s, ac_nir_opt_vectorize_cb, &info.gfx_level);
   nir_lower_alu_width(s, ac_nir_opt_vectorize_cb, &info.gfx_level);
   nir_lower_load_const_to_scalar(s);
   nir_opt_copy_prop(s);
   nir_opt_dce(s);

   if (dump_nir)
      nir_print_shader(s, stdout);

   struct aco_compiler_options aco_opts = {
      .compiler_info = &info.compiler_info,
      .family = info.family,
      .gfx_level = info.gfx_level,
      .record_ir = true,
   };
   struct aco_shader_info aco_info = {
      .hw_stage = AC_HW_COMPUTE_SHADER,
      .wave_size = wave_size,
      .workgroup_size = wg_size ? wg_size : wave_size,
   };
   struct aco_out out = {0};
   void *priv = &out;
   aco_compile_shader(&aco_opts, &aco_info, 1, &s, &args, collect_aco_out, &priv);

   const char *base = strrchr(path, '\\');
   if (!base)
      base = strrchr(path, '/');
   base = base ? base + 1 : path;

   printf("=== %s (gfx1013 wave32, wg=%u, lds=%u B) ===\n", base, wg_size, s->info.shared_size);
   printf("  code_dw=%u vgprs=%u sgprs=%u\n", out.code_dw, out.num_vgprs, out.num_sgprs);
   printf("  p_v_mad_u32=%u  v_mad_i32_i24=%u  v_mul_i32_i24=%u  v_mad_u32_u24=%u  v_mul_u32_u24=%u\n",
          count_substring(out.ir, "p_v_mad_u32 "), count_substring(out.ir, "v_mad_i32_i24"),
          count_substring(out.ir, "v_mul_i32_i24"), count_substring(out.ir, "v_mad_u32_u24"),
          count_substring(out.ir, "v_mul_u32_u24"));
   printf("  v_fma_mix_f32=%u  v_mad_f32=%u  v_cvt_f32_f16=%u  v_pk_fma_f16=%u  v_dot=%u\n",
          count_substring(out.ir, "v_fma_mix_f32"), count_substring(out.ir, "v_mad_f32"),
          count_substring(out.ir, "v_cvt_f32_f16"), count_substring(out.ir, "v_pk_fma_f16"),
          count_substring(out.ir, "v_dot"));
   if (dump_ir && out.ir)
      printf("%s\n", out.ir);

   free(out.ir);
   ralloc_free(s);
   return true;
}

int
main(int argc, char **argv)
{
   setvbuf(stdout, NULL, _IONBF, 0);
   glsl_type_singleton_init_or_ref();

   if (argc >= 3 && strcmp(argv[1], "--inspect") == 0) {
      bool dump = false;
      bool dump_nir = false;
      int start = 2;
      while (start < argc && argv[start][0] == '-') {
         if (strcmp(argv[start], "--ir") == 0)
            dump = true;
         else if (strcmp(argv[start], "--nir") == 0)
            dump_nir = true;
         else
            break;
         start++;
      }
      for (int i = start; i < argc; i++)
         inspect_spirv_file(argv[i], dump, dump_nir);
      glsl_type_singleton_decref();
      return 0;
   }

   test_mad24_arithmetic_equivalence();
   test_signed_range_ibfe_and_subgroups();
   test_signed_range_shared_memory();
   test_aco_mad24_multi_gpu();
   test_gfx1013_sdot_mad3_default();

   glsl_type_singleton_decref();

   if (failures) {
      fprintf(stderr, "radv_aco_mad24_test: FAIL (%u/%u checks failed)\n", failures, checks);
      return 1;
   }
   printf("radv_aco_mad24_test: PASS (%u checks)\n", checks);
   return 0;
}
