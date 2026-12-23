/* Copyright (c) 2026 D-Ogi */
/* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 */
/* Host test for BD-480: spirv_to_nir failure handling and error callback delivery in NDEBUG builds.
 *
 * Verifies that malformed SPIR-V inputs return NULL cleanly from spirv_to_nir() without crashing,
 * deliver NIR_SPIRV_DEBUG_LEVEL_ERROR diagnostics to the debug callback even when built with NDEBUG,
 * and can be logged through amdgpu_wddm_log() with safe cleanup of specialization state.
 */
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "compiler/nir/nir.h"
#include "compiler/spirv/nir_spirv.h"
#include "util/amdgpu_wddm_stdio.h"
#include "util/ralloc.h"

struct fail_capture {
   unsigned error_count;
   size_t last_offset;
   char last_message[256];
};

static void
capture_debug(void *private_data, enum nir_spirv_debug_level level, size_t spirv_offset, const char *message)
{
   struct fail_capture *cap = private_data;
   if (level == NIR_SPIRV_DEBUG_LEVEL_ERROR) {
      cap->error_count++;
      cap->last_offset = spirv_offset;
      snprintf(cap->last_message, sizeof(cap->last_message), "%s", message ? message : "");
      amdgpu_wddm_log("radv: spirv_to_nir error: SPIR-V offset %lu: %s\n", (unsigned long)spirv_offset,
                      message ? message : "");
   }
}

static unsigned checks, failures;

#define CHECK(cond)                                                                                \
   do {                                                                                            \
      checks++;                                                                                    \
      if (!(cond)) {                                                                               \
         failures++;                                                                               \
         fprintf(stderr, "FAIL line %u: %s\n", __LINE__, #cond);                                   \
      }                                                                                            \
   } while (0)

static void
run_invalid_case(const char *name, const uint32_t *words, size_t word_count, bool expect_vtn_error)
{
   struct fail_capture cap = {0};
   struct spirv_to_nir_options spirv_options = {
      .debug = {
         .func = capture_debug,
         .private_data = &cap,
      },
   };
   nir_shader_compiler_options nir_options = {0};

   nir_shader *nir = spirv_to_nir(words, word_count, NULL, MESA_SHADER_FRAGMENT, "main",
                                  &spirv_options, &nir_options);
   CHECK(nir == NULL);
   if (expect_vtn_error) {
      CHECK(cap.error_count > 0);
      CHECK(cap.last_message[0] != '\0');
   }
   vtn_free_specialization(NULL);
   if (nir)
      ralloc_free(nir);
   printf("ok  %s (errors=%u, offset=%lu)\n", name, cap.error_count, (unsigned long)cap.last_offset);
}

int
main(void)
{
   glsl_type_singleton_init_or_ref();

   /* 1. Invalid SPIR-V magic number (rejected in header validation before vtn_fail). */
   const uint32_t bad_magic[] = { 0xdeadbeefu, 0x00010000u, 0u, 1u, 0u };
   run_invalid_case("bad_magic", bad_magic, sizeof(bad_magic) / sizeof(bad_magic[0]), false);

   /* 2. Valid SPIR-V header with truncated instruction (word_count claims 4, only 1 word present). */
   const uint32_t truncated_instr[] = { 0x07230203u, 0x00010000u, 0u, 4u, 0u, (4u << 16) | 17u };
   run_invalid_case("truncated_instr", truncated_instr, sizeof(truncated_instr) / sizeof(truncated_instr[0]), true);

   /* 3. Valid SPIR-V header with missing entry point ("main" not declared). */
   const uint32_t missing_entry[] = {
      0x07230203u, 0x00010000u, 0u, 2u, 0u,
      (2u << 16) | 17u, 1u, /* OpCapability Shader */
   };
   run_invalid_case("missing_entry", missing_entry, sizeof(missing_entry) / sizeof(missing_entry[0]), true);

   /* 4. Valid SPIR-V header with unsupported capability triggering vtn_fail. */
   const uint32_t bad_cap[] = {
      0x07230203u, 0x00010000u, 0u, 2u, 0u,
      (2u << 16) | 17u, 0x7fffu, /* OpCapability <invalid> */
   };
   run_invalid_case("bad_capability", bad_cap, sizeof(bad_cap) / sizeof(bad_cap[0]), true);

   glsl_type_singleton_decref();

   if (failures) {
      fprintf(stderr, "radv_spirv_fail_test: %u/%u checks failed\n", failures, checks);
      return 1;
   }
   printf("radv_spirv_fail_test: %u checks passed\n", checks);
   return 0;
}
