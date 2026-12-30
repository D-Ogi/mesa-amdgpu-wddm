/*
 * Copyright © 2016 Red Hat.
 * Copyright © 2016 Bas Nieuwenhuizen
 *
 * based in part on anv driver which is:
 * Copyright © 2015 Intel Corporation
 *
 * Copyright © 2025 Valve Corporation
 * Copyright (c) 2026 D-Ogi
 *
 * SPDX-License-Identifier: MIT AND PolyForm-Noncommercial-1.0.0
 */

#ifndef RADV_NIR_OPTIMIZE_H
#define RADV_NIR_OPTIMIZE_H

#include "amd_family.h"
#include "nir.h"

#ifdef __cplusplus
extern "C" {
#endif

nir_function_impl *radv_get_rt_shader_entrypoint(nir_shader *shader);
void radv_optimize_nir_defer_sdot(nir_shader *nir);
bool radv_nir_lower_sdot_4x8_mad3(nir_shader *shader);
void radv_optimize_nir(struct nir_shader *shader, bool optimize_conservatively);
void radv_optimize_nir_algebraic_early(nir_shader *shader);
void radv_optimize_nir_algebraic_late(nir_shader *shader);
void radv_optimize_nir_algebraic(nir_shader *shader, bool opt_offsets, bool opt_mqsad, enum amd_gfx_level gfx_level);

#ifdef __cplusplus
}
#endif

#endif
