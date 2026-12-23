/* Copyright (c) 2026 D-Ogi */
/* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 */
#include <stdio.h>
#include <string.h>

#include "ac_pgp_so.h"

static unsigned checks = 0;
static unsigned failures = 0;

static void
check(bool cond, const char *name)
{
   checks++;
   if (!cond) {
      fprintf(stderr, "FAIL: %s\n", name);
      failures++;
   }
}

static void
init_table(struct bc250_pgp_so_table *t)
{
   memset(t, 0, sizeof(*t));
   t->rasterized_stream = 0;
   memset(t->head, 0xff, sizeof(t->head));
   memset(t->buffer_stream, 0xff, sizeof(t->buffer_stream));
   memset(t->raster_source, 0xff, sizeof(t->raster_source));
   memset(t->raster_system_param, 0xff, sizeof(t->raster_system_param));
}

int
main(void)
{
   struct bc250_pgp_so_table t;

   /* Max D3D11/D3D12 stride 2048 with destination offset 2044 must pass. */
   init_table(&t);
   t.buffer_mask = 1u << 0;
   t.buffer_stream[0] = 0;
   t.stride[0] = 2048;
   t.destination_count = 1;
   t.head[0] = 0;
   t.destinations[0] = (struct bc250_pgp_so_destination){0, 2044, BC250_PGP_SO_END};
   check(bc250_pgp_so_table_valid(&t), "offset 2044 with stride 2048 accepted");

   /* Offset 512 (previously rejected by 508 cap) must pass when within stride. */
   init_table(&t);
   t.buffer_mask = 1u << 0;
   t.buffer_stream[0] = 0;
   t.stride[0] = 1024;
   t.destination_count = 1;
   t.head[0] = 0;
   t.destinations[0] = (struct bc250_pgp_so_destination){0, 512, BC250_PGP_SO_END};
   check(bc250_pgp_so_table_valid(&t), "offset 512 with stride 1024 accepted");

   /* Offset exceeding stride must be rejected. */
   t.destinations[0].offset = 1024;
   check(!bc250_pgp_so_table_valid(&t), "offset equal to stride rejected");

   /* Offset > 2044 must be rejected even if stride check is tested. */
   init_table(&t);
   t.buffer_mask = 1u << 0;
   t.buffer_stream[0] = 0;
   t.stride[0] = 2048;
   t.destination_count = 1;
   t.head[0] = 0;
   t.destinations[0] = (struct bc250_pgp_so_destination){0, 2048, BC250_PGP_SO_END};
   check(!bc250_pgp_so_table_valid(&t), "offset 2048 rejected");

   /* Gap-only declaration (destination_count == 0, non-zero buffer_mask and stride) must pass. */
   init_table(&t);
   t.buffer_mask = 1u << 0;
   t.buffer_stream[0] = 0;
   t.stride[0] = 16;
   t.destination_count = 0;
   check(bc250_pgp_so_table_valid(&t), "gap-only slot with destination_count 0 accepted");

   /* Gap-only slot without stride must still be rejected. */
   t.stride[0] = 0;
   check(!bc250_pgp_so_table_valid(&t), "buffer_mask slot with zero stride rejected");

   /* Destination referencing inactive buffer_mask bit must still be rejected. */
   init_table(&t);
   t.buffer_mask = 1u << 0;
   t.buffer_stream[0] = 0;
   t.stride[0] = 16;
   t.buffer_stream[1] = 0;
   t.stride[1] = 16;
   t.destination_count = 1;
   t.head[0] = 0;
   t.destinations[0] = (struct bc250_pgp_so_destination){1, 0, BC250_PGP_SO_END};
   check(!bc250_pgp_so_table_valid(&t), "destination targeting inactive buffer rejected");

   printf("radv_pgp_so_table_test: %u checks, %u failures\n", checks, failures);
   return failures ? 1 : 0;
}
