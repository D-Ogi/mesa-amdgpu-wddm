// Copyright (c) 2026 D-Ogi
/* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <string>

#include "ac_gpu_info.h"
#include "ac_nir.h"
#include "aco_interface.h"
#include "nir.h"
#include "nir_builder.h"

static unsigned checks;

#define CHECK(condition)                                                                                               \
   do {                                                                                                                \
      checks++;                                                                                                        \
      if (!(condition)) {                                                                                              \
         fprintf(stderr, "FAIL line %u: %s\n", __LINE__, #condition);                                                  \
         exit(1);                                                                                                      \
      }                                                                                                                \
   } while (0)

struct compile_result {
   uint32_t code_dw;
   std::string ir;
};

static void
collect_binary(void **priv_ptr, const aco_callback_params *params)
{
   compile_result *res = static_cast<compile_result *>(*priv_ptr);
   res->code_dw = params->code_dw;
   if (params->ir_str && params->ir_size)
      res->ir.assign(params->ir_str, params->ir_size);
}

static bool
shader_has_alu_op(nir_shader *shader, nir_op op, unsigned bit_size)
{
   nir_foreach_function_impl (impl, shader) {
      nir_foreach_block (block, impl) {
         nir_foreach_instr (instr, block) {
            if (instr->type == nir_instr_type_alu) {
               nir_alu_instr *alu = nir_instr_as_alu(instr);
               if (alu->op == op && alu->def.bit_size == bit_size)
                  return true;
            }
         }
      }
   }
   return false;
}

static nir_shader *
build_fdiv64_shader(const nir_shader_compiler_options *nir_opts, bool test_rcp)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, nir_opts, test_rcp ? "frcp64_cs" : "fdiv64_cs");
   b.shader->info.workgroup_size[0] = 64;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   /* Load two 64-bit floats from vector args 0 and 1, compute fdiv or frcp, store to LDS. */
   nir_def *va_v2 = nir_load_vector_arg_amd(&b, 2, 32, .base = 0);
   nir_def *vb_v2 = nir_load_vector_arg_amd(&b, 2, 32, .base = 1);
   nir_def *va = nir_pack_64_2x32_split(&b, nir_channel(&b, va_v2, 0), nir_channel(&b, va_v2, 1));
   nir_def *vb = nir_pack_64_2x32_split(&b, nir_channel(&b, vb_v2, 0), nir_channel(&b, vb_v2, 1));
   nir_def *res = test_rcp ? nir_frcp(&b, vb) : nir_fdiv(&b, va, vb);
   nir_store_shared(&b, res, nir_imm_int(&b, 0), .write_mask = 1, .align_mul = 8);

   nir_validate_shader(b.shader, "fdiv64 shader before opt");
   return b.shader;
}

static void
test_target(enum amd_gfx_level gfx_level, enum radeon_family family, const char *name)
{
   struct radeon_info rad_info;
   memset(&rad_info, 0, sizeof(rad_info));
   rad_info.gfx_level = gfx_level;
   rad_info.family = family;
   ac_fill_compiler_info(&rad_info, NULL, false);

   nir_shader_compiler_options nir_opts;
   ac_nir_set_options(&rad_info.compiler_info, false, &nir_opts);
   nir_opts.lower_fdiv = true;
   nir_opts.has_fdiv64 = true;
   nir_opts.lower_doubles_options = (nir_lower_doubles_options)(nir_lower_dsqrt | nir_lower_drsq);

   for (unsigned wave_size = 32; wave_size <= 64; wave_size *= 2) {
      for (int pass = 0; pass < 2; pass++) {
         bool is_rcp = (pass == 1);
         nir_shader *shader = build_fdiv64_shader(&nir_opts, is_rcp);

         /* Verify nir_opt_algebraic preserves 64-bit fdiv when has_fdiv64 is set. */
         nir_opt_algebraic(shader);
         nir_validate_shader(shader, "fdiv64 shader after opt_algebraic");
         if (!is_rcp)
            CHECK(shader_has_alu_op(shader, nir_op_fdiv, 64));
         else
            CHECK(shader_has_alu_op(shader, nir_op_frcp, 64));

         nir_lower_doubles(shader, NULL, nir_opts.lower_doubles_options);
         nir_opt_dce(shader);
         nir_convert_to_lcssa(shader, true, true);
         nir_divergence_analysis(shader);

         struct ac_shader_args args;
         memset(&args, 0, sizeof(args));
         struct ac_arg a_arg;
         struct ac_arg b_arg;
         ac_add_arg(&args, AC_ARG_VGPR, 2, AC_ARG_VALUE, &a_arg);
         ac_add_arg(&args, AC_ARG_VGPR, 2, AC_ARG_VALUE, &b_arg);

         struct aco_compiler_options aco_opts;
         memset(&aco_opts, 0, sizeof(aco_opts));
         aco_opts.compiler_info = &rad_info.compiler_info;
         aco_opts.family = family;
         aco_opts.gfx_level = gfx_level;
         aco_opts.record_ir = true;

         struct aco_shader_info aco_info;
         memset(&aco_info, 0, sizeof(aco_info));
         aco_info.hw_stage = AC_HW_COMPUTE_SHADER;
         aco_info.wave_size = wave_size;
         aco_info.workgroup_size = 64;

         compile_result res = {};
         void *priv = &res;
         aco_compile_shader(&aco_opts, &aco_info, 1, &shader, &args, collect_binary, &priv);

         if (res.code_dw == 0 || res.ir.find("v_div_scale_f64") == std::string::npos ||
             res.ir.find("v_rcp_f64") == std::string::npos ||
             res.ir.find("v_div_fmas_f64") == std::string::npos ||
             res.ir.find("v_div_fixup_f64") == std::string::npos) {
            fprintf(stderr, "FAIL %s w%u (%s): code_dw=%u\nIR:\n%s\n", name, wave_size,
                    is_rcp ? "frcp64" : "fdiv64", res.code_dw, res.ir.c_str());
            exit(1);
         }

         CHECK(res.code_dw > 0);
         CHECK(res.ir.find("v_div_scale_f64") != std::string::npos);
         CHECK(res.ir.find("v_rcp_f64") != std::string::npos);
         CHECK(res.ir.find("v_fma_f64") != std::string::npos);
         CHECK(res.ir.find("v_div_fmas_f64") != std::string::npos);
         CHECK(res.ir.find("v_div_fixup_f64") != std::string::npos);

         ralloc_free(shader);
      }
   }
}

int
main(void)
{
   glsl_type_singleton_init_or_ref();
   test_target(GFX10, CHIP_NAVI10, "GFX10");
   test_target(GFX10_3, CHIP_NAVI21, "GFX10_3");
   test_target(GFX11, CHIP_NAVI31, "GFX11");
   test_target(GFX12, CHIP_GFX1201, "GFX12");
   glsl_type_singleton_decref();

   printf("radv_aco_fdiv64_test: PASS (%u checks)\n", checks);
   return 0;
}
