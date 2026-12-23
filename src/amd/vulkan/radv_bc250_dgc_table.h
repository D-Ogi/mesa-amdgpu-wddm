/* Copyright (c) 2026 D-Ogi */
/* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 */
#ifndef RADV_BC250_DGC_TABLE_H
#define RADV_BC250_DGC_TABLE_H

#include "nir/nir_builder.h"
#include "util/bitset.h"

#ifdef __cplusplus
extern "C" {
#endif

/* The push tokens of a layout of the BC-250 mesh DGC route (radv_bc250_dgc.c): the dwords that a token writes,
 * the dwords that receive the sequence index, and the offset in the sequence of the value of each other written
 * dword.
 */
struct radv_bc250_dgc_push_tokens {
   const BITSET_WORD *written;
   const BITSET_WORD *sequence_index;
   const uint32_t *offsets;
};

/* Writes the application constant table of one sequence: each dword is the value of its token, or the dword of
 * the initial table that the capture recorded. The table has the dwords of the whole push space, and each of the
 * lanes of the workgroup writes one dword of each group of lanes dwords.
 *
 * lane: the local invocation index. seq: the sequence index. stream: the sequence in the indirect stream.
 * initial, table: the addresses of the initial table and of the table to write.
 */
static inline void
radv_bc250_dgc_build_push_table(nir_builder *b, nir_def *lane, unsigned lanes, unsigned dwords, nir_def *seq,
                                nir_def *stream, nir_def *initial, nir_def *table,
                                const struct radv_bc250_dgc_push_tokens *tokens)
{
   for (unsigned first = 0; first < dwords; first += lanes) {
      nir_def *dw = nir_iadd_imm(b, lane, first);
      nir_push_if(b, nir_ult_imm(b, dw, dwords));
      nir_def *offset = nir_u2u64(b, nir_imul_imm(b, dw, 4));
      nir_def *value = nir_load_global(b, 1, 32, nir_iadd(b, initial, offset), .align_mul = 4);
      unsigned i;
      BITSET_FOREACH_SET (i, tokens->written, dwords) {
         if (i < first || i >= first + lanes)
            continue;
         nir_def *token = BITSET_TEST(tokens->sequence_index, i)
                             ? seq
                             : nir_load_global(b, 1, 32, nir_iadd_imm(b, stream, tokens->offsets[i]), .align_mul = 4);
         value = nir_bcsel(b, nir_ieq_imm(b, dw, i), token, value);
      }
      nir_store_global(b, value, nir_iadd(b, table, offset), .align_mul = 4);
      nir_pop_if(b, NULL);
   }
}

#ifdef __cplusplus
}
#endif

#endif /* RADV_BC250_DGC_TABLE_H */
