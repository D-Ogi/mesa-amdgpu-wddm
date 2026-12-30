// Copyright (c) 2026 D-Ogi
/* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 */
#include "bc250_nir_interpreter.h"
#include "tests/nir_test.h"
#include "radv_bc250_dgc_table.h"
#include "radv_constants.h"

#include <vector>

/* The application constant table that the prepare shader of the BC-250 mesh DGC route writes for each sequence, run
 * on the CPU for every lane of its workgroup of 64. The table has the dwords of the whole push space
 * (BC250_APPLICATION_CONSTANT_BYTES of radv_bc250.h, MAX_PUSH_DATA_SIZE): with the push data of a D3D12 root
 * signature of 128 DWORDs, tokens write dwords past the 64 lanes.
 */
class radv_bc250_dgc_table_test : public nir_test {
protected:
   radv_bc250_dgc_table_test() : nir_test("radv_bc250_dgc_table_test")
   {
   }
};

static const unsigned root_signature_dwords = 128;
static const uint64_t stream_va = 0x100000, initial_va = 0x200000, table_va = 0x300000;
static const unsigned stream_stride = 1024;

TEST_F(radv_bc250_dgc_table_test, tokens_in_the_whole_push_space)
{
   /* Tokens write dwords 0, 63, 64, 96, 97 and 127; dword 126 receives the sequence index. The value of token dword
    * d is at byte 16 + 4 * d of the sequence.
    */
   BITSET_DECLARE(written, root_signature_dwords) = {};
   BITSET_DECLARE(sequence_index, root_signature_dwords) = {};
   uint32_t offsets[root_signature_dwords] = {};
   for (unsigned d : {0u, 63u, 64u, 96u, 97u, 126u, 127u}) {
      BITSET_SET(written, d);
      offsets[d] = 16 + 4 * d;
   }
   BITSET_SET(sequence_index, 126);
   const radv_bc250_dgc_push_tokens tokens = {written, sequence_index, offsets};

   b->shader->info.workgroup_size[0] = 64;
   nir_def *seq = nir_channel(b, nir_load_workgroup_id(b), 0);
   nir_def *stream = nir_iadd(b, nir_imm_int64(b, stream_va), nir_u2u64(b, nir_imul_imm(b, seq, stream_stride)));
   radv_bc250_dgc_build_push_table(b, nir_load_local_invocation_index(b), 64, MAX_PUSH_DATA_SIZE / 4, seq, stream,
                                   nir_imm_int64(b, initial_va), nir_imm_int64(b, table_va), &tokens);
   nir_validate_shader(b->shader, "BC-250 DGC application constant table");

   std::vector<uint32_t> stream_data(2 * stream_stride / 4), initial(root_signature_dwords), table;
   for (unsigned i = 0; i < stream_data.size(); i++)
      stream_data[i] = 0x50000000u + i;
   for (unsigned d = 0; d < root_signature_dwords; d++)
      initial[d] = 0x1000u + d;

   bc250_dgc_nir_interpreter vm(b->shader);
   for (unsigned s = 0; s < 2; s++) {
      table.assign(root_signature_dwords, 0);
      vm.mappings = {
         {stream_va, stream_data.size() * 4, (uint8_t *)stream_data.data()},
         {initial_va, initial.size() * 4, (uint8_t *)initial.data()},
         {table_va, table.size() * 4, (uint8_t *)table.data()},
      };
      for (unsigned lane = 0; lane < 64; lane++)
         vm.run(b->shader, s, lane);

      for (unsigned d = 0; d < root_signature_dwords; d++) {
         uint32_t expected = initial[d];
         if (BITSET_TEST(sequence_index, d))
            expected = s;
         else if (BITSET_TEST(written, d))
            expected = stream_data[(s * stream_stride + offsets[d]) / 4];
         EXPECT_EQ(table[d], expected) << "sequence " << s << " dword " << d;
      }
   }
}
