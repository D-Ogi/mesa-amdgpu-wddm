/* Copyright (c) 2026 D-Ogi */
/* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
 *
 * Host verification for BD-451 (RADV GPL attachment info + PS-specified stencil ref)
 * and BD-452 (RADV TIR GFX10+ generalization + DB_EQAA OVERRASTERIZATION_AMOUNT).
 *
 * Links against the compiled vulkan_radeon.dll objects and Mesa static libraries
 * via radv-d3d11-test.py. No GPU is required.
 */
#include "radv_device.h"
#include "radv_instance.h"
#include "radv_physical_device.h"
#include "radv_pipeline_graphics.h"
#include "radv_pipeline_layout.h"
#include "radv_shader.h"
#include "radv_shader_args.h"
#include "radv_shader_info.h"
#include "radv_tir.h"
#include "radv_aco_shader_info.h"

#include "ac_gpu_info.h"
#include "ac_nir.h"
#include "ac_shader_util.h"
#include "aco_interface.h"
#include "amdgfxregs.h"
#include "compiler/glsl_types.h"
#include "nir/nir.h"
#include "nir/nir_builder.h"
#include "vk_alloc.h"
#include "vk_graphics_state.h"

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL radv_GetInstanceProcAddr(VkInstance instance, const char *pName);

static unsigned checks, failures;

#define CHECK(cond, ...)                                                                                               \
   do {                                                                                                                \
      checks++;                                                                                                        \
      if (!(cond)) {                                                                                                   \
         failures++;                                                                                                   \
         printf("FAIL %s:%d: %s: ", __func__, __LINE__, #cond);                                                        \
         printf(__VA_ARGS__);                                                                                          \
         printf("\n");                                                                                                 \
      } else {                                                                                                         \
         printf("PASS %s:%d: ", __func__, __LINE__);                                                                   \
         printf(__VA_ARGS__);                                                                                          \
         printf("\n");                                                                                                 \
      }                                                                                                                \
   } while (0)

struct test_env {
   struct radv_instance instance;
   struct radv_physical_device pdev;
   struct radv_device device;
   struct radv_pipeline_layout layout;
};

static void
init_test_env(struct test_env *env, enum amd_gfx_level gfx_level, enum radeon_family family)
{
   memset(env, 0, sizeof(*env));
   env->instance.vk.base.type = VK_OBJECT_TYPE_INSTANCE;
   env->instance.vk.alloc = *vk_default_allocator();

   env->pdev.vk.base.type = VK_OBJECT_TYPE_PHYSICAL_DEVICE;
   env->pdev.vk.instance = &env->instance.vk;
   env->pdev.info.gfx_level = gfx_level;
   env->pdev.info.family = family;
   ac_fill_compiler_info(&env->pdev.info, NULL, false);

   env->device.vk.base.type = VK_OBJECT_TYPE_DEVICE;
   env->device.vk.physical = &env->pdev.vk;
   env->device.vk.alloc = *vk_default_allocator();
   env->device.compiler_info.ac = &env->pdev.info.compiler_info;
   env->device.compiler_info.key.ps_wave_size = 64;
   env->device.compiler_info.debug.family = family;

   radv_pipeline_layout_init(&env->device, &env->layout, false);
}

static const nir_shader_compiler_options test_nir_options = {0};

static nir_shader *
build_stencil_ref_fs(bool with_color)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, &test_nir_options, "ps_stencil_ref");

   nir_io_semantics st_sem = {0};
   st_sem.location = FRAG_RESULT_STENCIL;
   st_sem.num_slots = 1;
   nir_store_output(&b, nir_imm_int(&b, 1), nir_imm_int(&b, 0), .base = 0, .write_mask = 0x1,
                    .src_type = nir_type_uint32, .io_semantics = st_sem);
   b.shader->info.outputs_written |= BITFIELD64_BIT(FRAG_RESULT_STENCIL);

   if (with_color) {
      nir_def *c = nir_imm_vec4(&b, 1.0f, 0.0f, 0.0f, 1.0f);
      nir_io_semantics col_sem = {0};
      col_sem.location = FRAG_RESULT_DATA0;
      col_sem.num_slots = 1;
      nir_store_output(&b, c, nir_imm_int(&b, 0), .base = 1, .write_mask = 0xf,
                       .src_type = nir_type_float32, .io_semantics = col_sem);
      b.shader->info.outputs_written |= BITFIELD64_BIT(FRAG_RESULT_DATA0);
   }

   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));
   return b.shader;
}

static void
build_aco_part_cb(void **priv_ptr, const aco_callback_params *params)
{
   *(uint32_t *)(*priv_ptr) = params->code_dw;
}

static void
test_bd451_gpl_stencil_export(void)
{
   struct test_env env;
   init_test_env(&env, GFX10, CHIP_GFX1013);

   /* 1. Exact DXVK GPL fragment shader library (dxvk_shader.cpp:540):
    *    VkPipelineRenderingCreateInfo with all formats VK_FORMAT_UNDEFINED,
    *    FRAGMENT_SHADER_BIT_EXT only (no FRAGMENT_OUTPUT_INTERFACE_BIT_EXT),
    *    dynamic depth/stencil test enable. */
   static const VkDynamicState dyn_states[] = {
      VK_DYNAMIC_STATE_DEPTH_TEST_ENABLE,
      VK_DYNAMIC_STATE_DEPTH_WRITE_ENABLE,
      VK_DYNAMIC_STATE_DEPTH_COMPARE_OP,
      VK_DYNAMIC_STATE_STENCIL_COMPARE_MASK,
      VK_DYNAMIC_STATE_STENCIL_WRITE_MASK,
      VK_DYNAMIC_STATE_STENCIL_REFERENCE,
      VK_DYNAMIC_STATE_STENCIL_TEST_ENABLE,
      VK_DYNAMIC_STATE_STENCIL_OP,
   };
   VkPipelineDynamicStateCreateInfo dy_info = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
      .dynamicStateCount = ARRAY_SIZE(dyn_states),
      .pDynamicStates = dyn_states,
   };
   VkPipelineDepthStencilStateCreateInfo ds_info = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
   };
   VkPipelineRenderingCreateInfo rt_info = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
   };
   VkPipelineCreateFlags2CreateInfo flags_info = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_CREATE_FLAGS_2_CREATE_INFO,
      .pNext = &rt_info,
      .flags = VK_PIPELINE_CREATE_2_LIBRARY_BIT_KHR,
   };
   VkGraphicsPipelineLibraryCreateInfoEXT lib_info = {
      .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_LIBRARY_CREATE_INFO_EXT,
      .pNext = &flags_info,
      .flags = VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_SHADER_BIT_EXT,
   };
   VkPipelineShaderStageCreateInfo fs_stage = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
      .stage = VK_SHADER_STAGE_FRAGMENT_BIT,
      .pName = "main",
   };
   VkGraphicsPipelineCreateInfo pci = {
      .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
      .pNext = &lib_info,
      .stageCount = 1,
      .pStages = &fs_stage,
      .pDepthStencilState = &ds_info,
      .pDynamicState = &dy_info,
      .layout = radv_pipeline_layout_to_handle(&env.layout),
      .basePipelineIndex = -1,
   };

   struct radv_graphics_pipeline_state gfx_state;
   VkResult vr = radv_generate_graphics_pipeline_state(&env.device, &pci, &gfx_state);
   CHECK(vr == VK_SUCCESS, "BD-451 GPL FS library state generation succeeds (vr=%d)", vr);
   CHECK(gfx_state.vk.rp != NULL, "BD-451 GPL FS library has non-NULL state->rp");
   CHECK(gfx_state.vk.rp && !vk_render_pass_state_has_attachment_info(gfx_state.vk.rp),
         "BD-451 GPL FS library state->rp has MESA_VK_RP_ATTACHMENT_INFO_INVALID");

   const struct radv_graphics_state_key *gkey = &gfx_state.key.gfx_state;
   CHECK(!gkey->ps.epilog.ignore_stencil_output,
         "BD-451 GPL FS library does not set ignore_stencil_output (got %u)", gkey->ps.epilog.ignore_stencil_output);
   CHECK(!gkey->ps.epilog.ignore_depth_output,
         "BD-451 GPL FS library does not set ignore_depth_output (got %u)", gkey->ps.epilog.ignore_depth_output);
   CHECK(gkey->ps.stencil_output_needs_epilog,
         "BD-451 GPL FS library sets stencil_output_needs_epilog (got %u)", gkey->ps.stencil_output_needs_epilog);
   CHECK(gkey->ps.depth_output_needs_epilog,
         "BD-451 GPL FS library sets depth_output_needs_epilog (got %u)", gkey->ps.depth_output_needs_epilog);

   /* Feed the GPL graphics state key into radv_nir_shader_info_pass for a PS writing
    * ONLY FRAG_RESULT_STENCIL (colors_written == 0) and one writing color + stencil. */
   for (int with_color = 0; with_color <= 1; with_color++) {
      nir_shader *fs = build_stencil_ref_fs(with_color != 0);
      struct radv_shader_layout shader_layout = {0};
      struct radv_shader_stage_key stage_key = {0};
      struct radv_shader_info info = {0};
      radv_nir_shader_info_init(MESA_SHADER_FRAGMENT, MESA_SHADER_NONE, &info);
      radv_nir_shader_info_pass(&env.device.compiler_info, fs, &shader_layout, &stage_key, gkey,
                                false, &info);
      CHECK(info.ps.writes_stencil, "BD-451 PS (with_color=%d) writes_stencil=1", with_color);
      CHECK(info.ps.has_epilog, "BD-451 GPL PS (with_color=%d) has_epilog=1 (got %u)", with_color,
            info.ps.has_epilog);
      ralloc_free(fs);
   }

   radv_graphics_pipeline_state_finish(&env.device, &gfx_state);

   /* 2. GPL FS library WITHOUT dynamic stencil test enable (static stencilTestEnable=TRUE,
    *    attachment info still INVALID): stencil_output_needs_epilog must still be true! */
   ds_info.stencilTestEnable = VK_TRUE;
   ds_info.depthTestEnable = VK_TRUE;
   pci.pDynamicState = NULL;
   vr = radv_generate_graphics_pipeline_state(&env.device, &pci, &gfx_state);
   CHECK(vr == VK_SUCCESS, "BD-451 GPL FS library (static DS) succeeds (vr=%d)", vr);
   CHECK(!gfx_state.key.gfx_state.ps.epilog.ignore_stencil_output,
         "BD-451 GPL FS library (static DS) ignore_stencil_output=0");
   CHECK(gfx_state.key.gfx_state.ps.stencil_output_needs_epilog,
         "BD-451 GPL FS library (static DS) stencil_output_needs_epilog=1");
   CHECK(gfx_state.key.gfx_state.ps.depth_output_needs_epilog,
         "BD-451 GPL FS library (static DS) depth_output_needs_epilog=1");
   radv_graphics_pipeline_state_finish(&env.device, &gfx_state);

   /* 3. Negative control: complete pipeline with valid attachment info and NO stencil attachment.
    *    ignore_stencil_output MUST be true and stencil_output_needs_epilog MUST be false. */
   VkFormat color_fmt = VK_FORMAT_R8G8B8A8_UNORM;
   VkPipelineRenderingCreateInfo full_rt_no_ds = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
      .colorAttachmentCount = 1,
      .pColorAttachmentFormats = &color_fmt,
      .depthAttachmentFormat = VK_FORMAT_UNDEFINED,
      .stencilAttachmentFormat = VK_FORMAT_UNDEFINED,
   };
   VkPipelineVertexInputStateCreateInfo vi = {.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
   VkPipelineInputAssemblyStateCreateInfo ia = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
      .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
   };
   VkPipelineViewportStateCreateInfo vp = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
      .viewportCount = 1,
      .scissorCount = 1,
   };
   VkPipelineRasterizationStateCreateInfo rs = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
      .polygonMode = VK_POLYGON_MODE_FILL,
      .lineWidth = 1.0f,
   };
   VkPipelineMultisampleStateCreateInfo ms = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
      .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
   };
   VkPipelineColorBlendAttachmentState cba = {.colorWriteMask = 0xf};
   VkPipelineColorBlendStateCreateInfo cb = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
      .attachmentCount = 1,
      .pAttachments = &cba,
   };
   VkPipelineShaderStageCreateInfo full_stages[2] = {
      {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_VERTEX_BIT, .pName = "main"},
      {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_FRAGMENT_BIT, .pName = "main"},
   };
   VkGraphicsPipelineCreateInfo full_pci = {
      .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
      .pNext = &full_rt_no_ds,
      .stageCount = 2,
      .pStages = full_stages,
      .pVertexInputState = &vi,
      .pInputAssemblyState = &ia,
      .pViewportState = &vp,
      .pRasterizationState = &rs,
      .pMultisampleState = &ms,
      .pDepthStencilState = &ds_info,
      .pColorBlendState = &cb,
      .pDynamicState = &dy_info,
      .layout = radv_pipeline_layout_to_handle(&env.layout),
      .basePipelineIndex = -1,
   };
   vr = radv_generate_graphics_pipeline_state(&env.device, &full_pci, &gfx_state);
   CHECK(vr == VK_SUCCESS, "BD-451 full pipeline (no DS) succeeds (vr=%d)", vr);
   CHECK(gfx_state.vk.rp && vk_render_pass_state_has_attachment_info(gfx_state.vk.rp),
         "BD-451 full pipeline (no DS) has valid attachment info");
   CHECK(gfx_state.key.gfx_state.ps.epilog.ignore_stencil_output,
         "BD-451 full pipeline (no DS) sets ignore_stencil_output=1");
   CHECK(!gfx_state.key.gfx_state.ps.stencil_output_needs_epilog,
         "BD-451 full pipeline (no DS) sets stencil_output_needs_epilog=0");
   radv_graphics_pipeline_state_finish(&env.device, &gfx_state);

   /* 4. Draw-time PS epilog key + ACO compile for stencil-only PS export:
    *    Verify SPI_SHADER_Z_FORMAT = SPI_SHADER_32_GR, DB_SHADER_CONTROL.STENCIL_TEST_VAL_EXPORT_ENABLE = 1,
    *    and ACO emits non-empty epilog code without errors. */
   struct radv_ps_epilog_state ep_state = {0};
   ep_state.has_stencil_output = true;
   ep_state.ignore_stencil_output = false;
   struct radv_ps_epilog_key ep_key = radv_generate_ps_epilog_key(&env.device.compiler_info, &ep_state);
   CHECK(ep_key.spi_shader_z_format == V_028710_SPI_SHADER_32_GR,
         "BD-451 PS epilog spi_shader_z_format == SPI_SHADER_32_GR (got %u)", ep_key.spi_shader_z_format);
   CHECK(!ep_key.ignore_stencil_output && ep_key.has_stencil_output,
         "BD-451 PS epilog key preserves stencil export");

   uint32_t db_shader_control =
      S_02880C_Z_EXPORT_ENABLE(ep_key.has_depth_output && !ep_key.ignore_depth_output) |
      S_02880C_STENCIL_TEST_VAL_EXPORT_ENABLE(ep_key.has_stencil_output && !ep_key.ignore_stencil_output);
   CHECK(G_02880C_STENCIL_TEST_VAL_EXPORT_ENABLE(db_shader_control) == 1,
         "BD-451 PS epilog DB_SHADER_CONTROL.STENCIL_TEST_VAL_EXPORT_ENABLE == 1");

   struct radv_shader_info ep_sinfo = {0};
   ep_sinfo.stage = MESA_SHADER_FRAGMENT;
   ep_sinfo.wave_size = 64;
   ep_sinfo.workgroup_size = 64;
   struct radv_shader_args ep_args = {0};
   radv_declare_ps_epilog_args(&env.device.compiler_info, &ep_key, &ep_args);

   struct aco_shader_info ac_info = {0};
   struct aco_ps_epilog_info ac_epilog_info = {0};
   struct aco_compiler_options ac_opts = {0};
   ac_opts.compiler_info = env.device.compiler_info.ac;
   ac_opts.gfx_level = env.device.compiler_info.ac->gfx_level;
   ac_opts.family = env.device.compiler_info.debug.family;
   ac_opts.address32_hi = env.device.compiler_info.hw.address32_hi;
   radv_aco_convert_shader_info(&ac_info, &ep_sinfo, &ep_args, &env.device.compiler_info);
   radv_aco_convert_ps_epilog_key(&ac_epilog_info, &ep_key, &ep_args);
   CHECK(!ac_epilog_info.kill_stencil && ac_epilog_info.stencil.used,
         "BD-451 ACO epilog info has stencil.used=1 kill_stencil=0");

   uint32_t code_size = 0;
   void *priv = &code_size;
   aco_compile_ps_epilog(&ac_opts, &ac_info, &ac_epilog_info, &ep_args.ac, build_aco_part_cb, &priv);
   CHECK(code_size > 0, "BD-451 ACO compiled stencil-only PS epilog (%u dwords)", code_size);
}

static void
test_bd452_tir_gfx_levels_and_overrast(void)
{
   PFN_bc250_tir_query tir_query =
      (PFN_bc250_tir_query)radv_GetInstanceProcAddr(VK_NULL_HANDLE, BC250_TIR_QUERY_NAME);
   CHECK(tir_query != NULL, "BD-452 radv_GetInstanceProcAddr resolves %s", BC250_TIR_QUERY_NAME);
   if (!tir_query)
      return;

   /* GFX9 refused; GFX10, GFX10_3, GFX11, GFX11_5, GFX12 all supported. */
   static const struct {
      enum amd_gfx_level level;
      enum radeon_family family;
      const char *name;
      bool expect_ok;
   } gpus[] = {
      {GFX9, CHIP_VEGA10, "GFX9", false},
      {GFX10, CHIP_GFX1013, "GFX10", true},
      {GFX10_3, CHIP_NAVI21, "GFX10_3", true},
      {GFX11, CHIP_NAVI31, "GFX11", true},
      {GFX11_5, CHIP_STRIX1, "GFX11_5", true},
      {GFX12, CHIP_GFX1200, "GFX12", true},
   };

   for (unsigned i = 0; i < ARRAY_SIZE(gpus); i++) {
      struct test_env env;
      init_test_env(&env, gpus[i].level, gpus[i].family);

      VkResult q = tir_query(radv_physical_device_to_handle(&env.pdev), BC250_TIR_REVISION,
                             sizeof(struct bc250_tir_pipeline));
      CHECK((q == VK_SUCCESS) == gpus[i].expect_ok,
            "BD-452 tir_query(%s, rev1) expected %s got %d", gpus[i].name,
            gpus[i].expect_ok ? "VK_SUCCESS" : "refused", q);

      /* Complete monolithic pipeline with 1x RTV + ForcedSampleCount=8 TIR + Conservative Raster OVERESTIMATE. */
      VkFormat color_fmt = VK_FORMAT_R32_UINT;
      struct bc250_tir_pipeline tir = {
         .sType = BC250_STRUCTURE_TYPE_TIR,
         .pNext = NULL,
         .revision = BC250_TIR_REVISION,
         .forced_samples = 8,
         .output_samples = 1,
         .output_mask = 1,
      };
      VkPipelineRenderingCreateInfo rt_info = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
         .pNext = &tir,
         .colorAttachmentCount = 1,
         .pColorAttachmentFormats = &color_fmt,
      };
      VkPipelineVertexInputStateCreateInfo vi = {.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
      VkPipelineInputAssemblyStateCreateInfo ia = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
         .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
      };
      VkPipelineViewportStateCreateInfo vp = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
         .viewportCount = 1,
         .scissorCount = 1,
      };
      VkPipelineRasterizationConservativeStateCreateInfoEXT cr = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_CONSERVATIVE_STATE_CREATE_INFO_EXT,
         .conservativeRasterizationMode = VK_CONSERVATIVE_RASTERIZATION_MODE_OVERESTIMATE_EXT,
      };
      VkPipelineRasterizationStateCreateInfo rs = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
         .pNext = &cr,
         .polygonMode = VK_POLYGON_MODE_FILL,
         .lineWidth = 1.0f,
      };
      VkSampleMask smask = 1;
      VkPipelineMultisampleStateCreateInfo ms = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
         .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
         .pSampleMask = &smask,
      };
      VkPipelineDepthStencilStateCreateInfo ds = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
      };
      VkPipelineColorBlendAttachmentState cba = {.colorWriteMask = 0xf};
      VkPipelineColorBlendStateCreateInfo cb = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
         .attachmentCount = 1,
         .pAttachments = &cba,
      };
      VkPipelineShaderStageCreateInfo stages[2] = {
         {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_VERTEX_BIT, .pName = "main"},
         {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_FRAGMENT_BIT, .pName = "main"},
      };
      VkGraphicsPipelineCreateInfo pci = {
         .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
         .pNext = &rt_info,
         .stageCount = 2,
         .pStages = stages,
         .pVertexInputState = &vi,
         .pInputAssemblyState = &ia,
         .pViewportState = &vp,
         .pRasterizationState = &rs,
         .pMultisampleState = &ms,
         .pDepthStencilState = &ds,
         .pColorBlendState = &cb,
         .layout = radv_pipeline_layout_to_handle(&env.layout),
         .basePipelineIndex = -1,
      };

      struct radv_graphics_pipeline_state gfx_state;
      VkResult vr = radv_generate_graphics_pipeline_state(&env.device, &pci, &gfx_state);
      CHECK((vr == VK_SUCCESS) == gpus[i].expect_ok,
            "BD-452 TIR 8x+CR pipeline state (%s) expected %s got %d", gpus[i].name,
            gpus[i].expect_ok ? "VK_SUCCESS" : "refused", vr);
      if (vr == VK_SUCCESS) {
         CHECK(gfx_state.key.gfx_state.tir_forced_samples == 8,
               "BD-452 TIR 8x+CR (%s) tir_forced_samples == 8 (got %u)", gpus[i].name,
               gfx_state.key.gfx_state.tir_forced_samples);
         CHECK(gfx_state.key.gfx_state.ms.rasterization_samples == 8,
               "BD-452 TIR 8x+CR (%s) key.ms.rasterization_samples == 8 (got %u)", gpus[i].name,
               gfx_state.key.gfx_state.ms.rasterization_samples);
         radv_graphics_pipeline_state_finish(&env.device, &gfx_state);
      }
   }

#ifdef BC250_TIR_HAS_OVERRAST_HELPER
   /* DB_EQAA OVERRASTERIZATION_AMOUNT contract (PAL gfx9MsaaState.cpp):
    * conservative rasterization always uses 4 (never ORed with TIR log_samples). */
   CHECK(bc250_tir_overrasterization_amount(true, true, false, 3) == 4,
         "BD-452 OVERRASTERIZATION_AMOUNT(CR=1, TIR=8x) == 4 (not 4|3=7)");
   CHECK(bc250_tir_overrasterization_amount(true, true, false, 2) == 4,
         "BD-452 OVERRASTERIZATION_AMOUNT(CR=1, TIR=4x) == 4 (not 4|2=6)");
   CHECK(bc250_tir_overrasterization_amount(true, true, false, 4) == 4,
         "BD-452 OVERRASTERIZATION_AMOUNT(CR=1, TIR=16x) == 4");
   CHECK(bc250_tir_overrasterization_amount(false, true, false, 3) == 3,
         "BD-452 OVERRASTERIZATION_AMOUNT(CR=0, TIR=8x) == 3");
   CHECK(bc250_tir_overrasterization_amount(false, true, false, 2) == 2,
         "BD-452 OVERRASTERIZATION_AMOUNT(CR=0, TIR=4x) == 2");
   CHECK(bc250_tir_overrasterization_amount(false, false, true, 3) == 3,
         "BD-452 OVERRASTERIZATION_AMOUNT(CR=0, smooth_line=8x) == 3");
   CHECK(bc250_tir_overrasterization_amount(true, false, true, 3) == 4,
         "BD-452 OVERRASTERIZATION_AMOUNT(CR=1, smooth_line=8x) == 4");
   CHECK(bc250_tir_overrasterization_amount(false, false, false, 3) == 0,
         "BD-452 OVERRASTERIZATION_AMOUNT(CR=0, TIR=0, smooth=0) == 0");
#else
   CHECK(false, "BD-452 BC250_TIR_HAS_OVERRAST_HELPER not defined yet (expected RED before fix)");
#endif
}

int
main(void)
{
   glsl_type_singleton_init_or_ref();
   test_bd451_gpl_stencil_export();
   test_bd452_tir_gfx_levels_and_overrast();
   glsl_type_singleton_decref();

   printf("radv_d3d11_stencil_tir_test: checks=%u, failures=%u\n", checks, failures);
   return failures ? 1 : 0;
}
