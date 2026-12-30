/* Copyright (c) 2026 D-Ogi */
/* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 */
#ifndef RADV_NIR_DOT4_LAB_H
#define RADV_NIR_DOT4_LAB_H

#include "nir.h"

#ifdef __cplusplus
extern "C" {
#endif

enum radv_dot4_variant {
   RADV_DOT4_DEFAULT = 0,
   RADV_DOT4_EARLY = 1,
   RADV_DOT4_MAD3 = 2,
   RADV_DOT4_TWOCHAIN = 3,
};

/* Caller selects this instead of the two initial RADV optimizer calls. */
void radv_nir_dot4_initial(nir_shader *s, enum radv_dot4_variant variant);

#ifdef __cplusplus
}
#endif

#endif
