/*
 * Copyright © 2020 Valve Corporation
 *
 * Permission is hereby granted, free of charge, to any person obtaining a
 * copy of this software and associated documentation files (the "Software"),
 * to deal in the Software without restriction, including without limitation
 * the rights to use, copy, modify, merge, publish, distribute, sublicense,
 * and/or sell copies of the Software, and to permit persons to whom the
 * Software is furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice (including the next
 * paragraph) shall be included in all copies or substantial portions of the
 * Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL
 * THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
 * FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS
 * IN THE SOFTWARE.
 */

/* This is a basic c implementation of a fossilize db like format intended for
 * use with the Mesa shader cache.
 *
 * The format is compatible enough to allow the fossilize db tools to be used
 * to do things like merge db collections, but unlike fossilize db which uses
 * a zlib implementation for compression of data entries, we use zstd for
 * compression.
 */
/* Changes for Nagi (amdgpu-wddm): Copyright (c) 2026 D-Ogi. PolyForm Noncommercial License 1.0.0, see NOTICE. */

#ifndef FOSSILIZE_DB_H
#define FOSSILIZE_DB_H

#include "detect_os.h"

/* amdgpu-wddm BD-216: Windows has no flock(); fossilize_db.c emulates it with a byte-range lock. */
#if defined(HAVE_FLOCK) || DETECT_OS_WINDOWS
#define FOZ_DB_UTIL 1
#endif

#ifdef HAVE_SYS_INOTIFY_H
#define FOZ_DB_UTIL_DYNAMIC_LIST 1
#endif

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>

#include "mesa-blake3.h"
#include "simple_mtx.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Max number of DBs our implementation can read from at once */
#define FOZ_MAX_DBS 9 /* Default DB + 8 Read only DBs */

#define FOSSILIZE_BLOB_HASH_LENGTH 40 /* SHA1 hexadecimal string length */

enum {
   FOSSILIZE_COMPRESSION_NONE = 1,
   FOSSILIZE_COMPRESSION_DEFLATE = 2
};

enum {
   FOSSILIZE_FORMAT_VERSION = 6,
   FOSSILIZE_FORMAT_MIN_COMPAT_VERSION = 5
};

struct foz_payload_header {
   uint32_t payload_size;
   uint32_t format;
   uint32_t crc;
   uint32_t uncompressed_size;
};

struct foz_db_entry {
   uint64_t hash;                    /* The key of the index: the first 64 bits of key */
   uint64_t offset;                  /* Offset of the entry's payload header in file[file_idx] */
   uint8_t key[BLAKE3_KEY_LEN];
   uint8_t file_idx;
};

struct foz_dbs_list_updater {
   int inotify_fd;
   int inotify_wd; /* watch descriptor */
   const char *list_filename;
   thrd_t thrd;
};

#if DETECT_OS_WINDOWS
struct foz_gen_slot {
   uint64_t gen;                 /* 0 = legacy foz_cache.foz, >= 1 = foz_g<N>.foz; UINT64_MAX = closed */
   void *data_handle;            /* Win32 HANDLE */
   void *idx_handle;             /* Win32 HANDLE */
   uint64_t idx_parsed_offset;   /* Byte offset parsed in idx_handle */
   void *mem_ctx;                /* Per-generation ralloc context for index entries */
   struct hash_table *index_db;  /* Per-generation hash table (key = &foz_db_entry::hash) */
};
#endif

struct foz_db {
   FILE *file[FOZ_MAX_DBS];          /* An array of all foz dbs */
   FILE *db_idx;                     /* The default writable foz db idx */
   simple_mtx_t mtx;                 /* Mutex for file/hash table read/writes */
   simple_mtx_t flock_mtx;           /* Mutex for flocking the file for writes */
   void *mem_ctx;
   struct hash_table *index_db;      /* All foz db entries, by &foz_db_entry::hash */
   bool alive;
   const char *cache_path;
   /* Size bound of the writable database on Windows (0: unbounded), from foz_open(). */
   uint64_t max_size;
   unsigned writes_refused_full;
   struct foz_dbs_list_updater updater;

#if DETECT_OS_WINDOWS
   void *state_handle;               /* Win32 HANDLE for foz_state coordination and locking */
   int64_t last_state_check_ns;      /* Monotonic timestamp of last foz_state read-side refresh */
   struct foz_gen_slot active;       /* Active read-write generation (g<N>) */
   struct foz_gen_slot prev;         /* Previous read-only generation (g<N-1>, or g0 legacy) */
#endif

   /* What the open read from the environment besides the path and the bound. Opens share a database only when
    * all of it is the same. */
   bool writable;
   const char *ro_dbs;
   const char *dbs_list;

   unsigned refcount;                /* The foz_open() calls that hold this database */
   struct foz_db *next;              /* The next database that this process has open */
};

/* Opens the database in cache_path. The opens of a process share one database for the same path, bound and
 * environment: the first open loads the index, and every later open takes a reference to it until the last
 * foz_close(). Returns NULL on failure.
 */
struct foz_db *
foz_open(const char *cache_path, uint64_t max_size);

void
foz_close(struct foz_db *foz_db);

void *
foz_read_entry(struct foz_db *foz_db, const uint8_t *cache_key_160bit,
               size_t *size);

void *
foz_read_entry_ex(struct foz_db *foz_db, const uint8_t *cache_key_160bit,
                  size_t *size, bool *from_prev);

bool
foz_write_entry(struct foz_db *foz_db, const uint8_t *cache_key_160bit,
                const void *blob, size_t size);

bool
foz_write_entry_ex(struct foz_db *foz_db, const uint8_t *cache_key_160bit,
                   const void *blob, size_t size, bool is_promotion);

#if DETECT_OS_WINDOWS
#ifdef AMDGPU_WDDM_LAB_FLAVOUR
typedef bool (*foz_write_fail_hook_fn)(const char *cache_path, uint64_t offset, uint32_t len);

void
foz_set_write_fail_hook(foz_write_fail_hook_fn hook);
#endif
#endif

/* The index records that a read of the index from offset to len parses: the complete ones, or none when there are
 * more than the count of one allocation (an unsigned int) holds.
 */
uint64_t
foz_index_records_to_parse(uint64_t offset, uint64_t len);

#ifdef __cplusplus
}
#endif

#endif /* FOSSILIZE_DB_H */
