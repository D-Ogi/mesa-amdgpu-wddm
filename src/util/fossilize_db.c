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
 * to do things like merge db collections.
 */
/* Changes for Nagi (amdgpu-wddm): Copyright (c) 2026 D-Ogi. PolyForm Noncommercial License 1.0.0, see NOTICE. */

#include "fossilize_db.h"

#ifdef FOZ_DB_UTIL

#include <assert.h>
#include <errno.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/types.h>

#if DETECT_OS_WINDOWS
#include <windows.h>
#include <io.h>
#include <share.h>
#else
#include <sys/file.h>
#include <unistd.h>
#endif

#ifdef FOZ_DB_UTIL_DYNAMIC_LIST
#include <sys/inotify.h>
#endif

#include "util/u_debug.h"

#include "crc32.h"
#include "hash_table.h"
#include "hex.h"
#include "mesa-blake3.h"
#include "ralloc.h"

#if DETECT_OS_WINDOWS
#include <inttypes.h>

#include "log.h"
#include "os_time.h"
#include "strndup.h"
#include "u_string.h"

/* Windows numbered-generation Fossilize database.
 *
 * Keeps a small fixed set of persistent Win32 HANDLEs opened with
 * FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE and positional
 * OVERLAPPED ReadFile / WriteFile I/O:
 *   - foz_state: 40-byte state record + byte-range lock past EOF
 *   - active (g<N>): read-write generation capped at max_size / 2
 *   - prev (g<N-1>, or legacy foz_cache.foz as g0): read-only generation
 *
 * Generations never truncate in place and never rename. Rollover commits new
 * flushed v6 headers for g<N+1>, updates foz_state with FlushFileBuffers, and
 * unlinks g<N-1> using POSIX delete semantics with DeleteFileW fallback.
 */
#define FOZ_GEN_NONE UINT64_MAX
#define FOZ_STATE_LOCK_OFFSET_HIGH 0x40000000u
#define FOZ_STATE_VERSION 1u

struct foz_state_record {
   char magic[8];
   uint32_t version;
   uint32_t reserved;
   uint64_t active_gen;
   uint64_t prev_gen;
   uint32_t crc32;
   uint32_t pad;
};
static_assert(sizeof(struct foz_state_record) == 40, "foz_state_record size");

#ifdef AMDGPU_WDDM_LAB_FLAVOUR
static foz_write_fail_hook_fn foz_write_fail_hook;

void
foz_set_write_fail_hook(foz_write_fail_hook_fn hook)
{
   foz_write_fail_hook = hook;
}
#endif

static inline bool
foz_handle_valid(void *h)
{
   return h != NULL && h != INVALID_HANDLE_VALUE;
}

static wchar_t *
foz_wide_path(const char *path)
{
   int len = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, path, -1, NULL, 0);
   if (len <= 0)
      return NULL;

   wchar_t *wpath = malloc((size_t)len * sizeof(wchar_t));
   if (wpath && !MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, path, -1, wpath, len)) {
      free(wpath);
      return NULL;
   }

   return wpath;
}

static HANDLE
foz_win_open_checked(const char *path, DWORD access, DWORD disp, DWORD *out_err)
{
   if (out_err)
      *out_err = ERROR_SUCCESS;

   wchar_t *wpath = foz_wide_path(path);
   if (!wpath) {
      if (out_err)
         *out_err = ERROR_OUTOFMEMORY;
      return INVALID_HANDLE_VALUE;
   }

   HANDLE h = INVALID_HANDLE_VALUE;
   DWORD err = ERROR_SUCCESS;
   const DWORD share = FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE;
   int64_t deadline = os_time_get_nano() + 100 * 1000000ll;

   for (;;) {
      h = CreateFileW(wpath, access, share, NULL, disp, FILE_ATTRIBUTE_NORMAL, NULL);
      if (h != INVALID_HANDLE_VALUE) {
         err = ERROR_SUCCESS;
         break;
      }
      err = GetLastError();
      if (err != ERROR_SHARING_VIOLATION || os_time_get_nano() >= deadline)
         break;
      Sleep(1);
   }

   free(wpath);
   if (out_err)
      *out_err = err;
   return h;
}

static HANDLE
foz_win_open(const char *path, DWORD access, DWORD disp)
{
   return foz_win_open_checked(path, access, disp, NULL);
}

static void
foz_win_close(void **slot_handle)
{
   if (foz_handle_valid(*slot_handle))
      CloseHandle((HANDLE)*slot_handle);
   *slot_handle = NULL;
}

static bool
foz_win_filesize(void *h, uint64_t *out_size)
{
   LARGE_INTEGER li;
   if (!foz_handle_valid(h) || !GetFileSizeEx((HANDLE)h, &li) || li.QuadPart < 0)
      return false;
   *out_size = (uint64_t)li.QuadPart;
   return true;
}

static bool
foz_win_truncate(void *h, uint64_t size)
{
   LARGE_INTEGER li;
   li.QuadPart = (LONGLONG)size;
   return foz_handle_valid(h) && SetFilePointerEx((HANDLE)h, li, NULL, FILE_BEGIN) &&
          SetEndOfFile((HANDLE)h);
}

static uint32_t
foz_win_pread_checked(void *h, uint64_t off, void *buf, uint32_t len, bool *io_err)
{
   if (io_err)
      *io_err = false;

   uint8_t *dst = (uint8_t *)buf;
   uint32_t total = 0;

   while (total < len) {
      OVERLAPPED ov = { 0 };
      uint64_t pos = off + total;
      ov.Offset = (DWORD)(pos & 0xFFFFFFFFu);
      ov.OffsetHigh = (DWORD)(pos >> 32);

      DWORD got = 0;
      BOOL ok = ReadFile((HANDLE)h, dst + total, len - total, &got, &ov);
      if (!ok) {
         DWORD err = GetLastError();
         if (err != ERROR_HANDLE_EOF && io_err)
            *io_err = true;
         break;
      }
      if (got == 0)
         break;
      total += got;
   }
   return total;
}

static uint32_t
foz_win_pread(void *h, uint64_t off, void *buf, uint32_t len)
{
   return foz_win_pread_checked(h, off, buf, len, NULL);
}

static bool
foz_win_pwrite(const char *cache_path, void *h, uint64_t off, const void *buf, uint32_t len)
{
#ifdef AMDGPU_WDDM_LAB_FLAVOUR
   if (foz_write_fail_hook && foz_write_fail_hook(cache_path, off, len)) {
      SetLastError(ERROR_DISK_FULL);
      return false;
   }
#else
   (void)cache_path;
#endif

   const uint8_t *src = (const uint8_t *)buf;
   uint32_t total = 0;

   while (total < len) {
      OVERLAPPED ov = { 0 };
      uint64_t pos = off + total;
      ov.Offset = (DWORD)(pos & 0xFFFFFFFFu);
      ov.OffsetHigh = (DWORD)(pos >> 32);

      DWORD written = 0;
      if (!WriteFile((HANDLE)h, src + total, len - total, &written, &ov) || written == 0)
         return false;
      total += written;
   }
   return true;
}

static bool
foz_win_state_lock(void *state_handle, int64_t timeout_ns)
{
   if (!foz_handle_valid(state_handle))
      return false;

   int64_t deadline = os_time_get_nano() + timeout_ns;
   for (;;) {
      OVERLAPPED ov = { 0 };
      ov.Offset = 0;
      ov.OffsetHigh = FOZ_STATE_LOCK_OFFSET_HIGH;
      if (LockFileEx((HANDLE)state_handle, LOCKFILE_EXCLUSIVE_LOCK | LOCKFILE_FAIL_IMMEDIATELY, 0, 1, 0, &ov))
         return true;
      DWORD err = GetLastError();
      if (err != ERROR_LOCK_VIOLATION || os_time_get_nano() >= deadline)
         return false;
      Sleep(1);
   }
}

static void
foz_win_state_unlock(void *state_handle)
{
   if (!foz_handle_valid(state_handle))
      return;
   OVERLAPPED ov = { 0 };
   ov.Offset = 0;
   ov.OffsetHigh = FOZ_STATE_LOCK_OFFSET_HIGH;
   UnlockFileEx((HANDLE)state_handle, 0, 1, 0, &ov);
}

static void
foz_win_unlink_path(const char *path)
{
   wchar_t *wpath = foz_wide_path(path);
   if (!wpath)
      return;

   bool unlinked = false;
#ifdef FILE_DISPOSITION_FLAG_POSIX_SEMANTICS
   HANDLE h = CreateFileW(wpath, DELETE, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, NULL,
                          OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
   if (h != INVALID_HANDLE_VALUE) {
      FILE_DISPOSITION_INFO_EX info = { FILE_DISPOSITION_FLAG_DELETE | FILE_DISPOSITION_FLAG_POSIX_SEMANTICS };
      unlinked = SetFileInformationByHandle(h, FileDispositionInfoEx, &info, sizeof(info)) != FALSE;
      CloseHandle(h);
   } else if (GetLastError() == ERROR_FILE_NOT_FOUND) {
      unlinked = true;
   }
#endif
   if (!unlinked)
      DeleteFileW(wpath);

   free(wpath);
}

static bool
foz_win_path_exists(const char *path)
{
   wchar_t *wpath = foz_wide_path(path);
   if (!wpath)
      return false;
   DWORD attrs = GetFileAttributesW(wpath);
   free(wpath);
   return attrs != INVALID_FILE_ATTRIBUTES;
}

static bool
foz_win_gen_paths(const char *cache_path, uint64_t gen, char **data_path, char **idx_path)
{
   if (gen == 0) {
      if (asprintf(data_path, "%s/foz_cache.foz", cache_path) == -1)
         return false;
      if (asprintf(idx_path, "%s/foz_cache_idx.foz", cache_path) == -1) {
         free(*data_path);
         return false;
      }
      return true;
   }

   if (asprintf(data_path, "%s/foz_g%" PRIu64 ".foz", cache_path, gen) == -1)
      return false;
   if (asprintf(idx_path, "%s/foz_g%" PRIu64 "_idx.foz", cache_path, gen) == -1) {
      free(*data_path);
      return false;
   }
   return true;
}

static void
foz_win_unlink_gen(const char *cache_path, uint64_t gen)
{
   char *data_path = NULL;
   char *idx_path = NULL;
   if (foz_win_gen_paths(cache_path, gen, &data_path, &idx_path)) {
      foz_win_unlink_path(idx_path);
      foz_win_unlink_path(data_path);
      free(data_path);
      free(idx_path);
   }
   if (gen == 0) {
      char *marker = NULL;
      if (asprintf(&marker, "%s/foz_cache.foz.full", cache_path) != -1) {
         if (foz_win_path_exists(marker))
            foz_win_unlink_path(marker);
         free(marker);
      }
   }
}
#else
#define foz_fopen(path, mode) fopen(path, mode)
#endif

#define FOZ_REF_MAGIC_SIZE 16

static const uint8_t stream_reference_magic_and_version[FOZ_REF_MAGIC_SIZE] = {
   0x81, 'F', 'O', 'S',
   'S', 'I', 'L', 'I',
   'Z', 'E', 'D', 'B',
   0, 0, 0, FOSSILIZE_FORMAT_VERSION, /* 4 bytes to use for versioning. */
};

/* Mesa uses 160bit hashes to identify cache entries, a hash of this size
 * makes collisions virtually impossible for our use case. However the foz db
 * format uses a 64bit hash table to lookup file offsets for reading cache
 * entries so we must shorten our hash.
 */
static uint64_t
truncate_hash_to_64bits(const uint8_t *cache_key)
{
   uint64_t hash = 0;
   unsigned shift = 7;
   for (unsigned i = 0; i < 8; i++) {
      hash |= ((uint64_t)cache_key[i]) << shift * 8;
      shift--;
   }
   return hash;
}

#if !DETECT_OS_WINDOWS
static bool
check_files_opened_successfully(FILE *file, FILE *db_idx)
{
   if (!file) {
      if (db_idx)
         fclose(db_idx);
      return false;
   }

   if (!db_idx) {
      if (file)
         fclose(file);
      return false;
   }

   return true;
}

static bool
create_foz_db_filenames(const char *cache_path,
                        const char *name,
                        char **filename,
                        char **idx_filename)
{
   if (asprintf(filename, "%s/%s.foz", cache_path, name) == -1)
      return false;

   if (asprintf(idx_filename, "%s/%s_idx.foz", cache_path, name) == -1) {
      free(*filename);
      return false;
   }

   return true;
}
#endif


/* An index record: the entry's key as FOSSILIZE_BLOB_HASH_LENGTH lower case hex digits, a payload header, and the
 * payload, which is the offset of the entry's payload header in the data file.
 */
#define FOZ_INDEX_RECORD_SIZE \
   (FOSSILIZE_BLOB_HASH_LENGTH + sizeof(struct foz_payload_header) + sizeof(uint64_t))

/* The records that one read of the index file takes (256 KiB). */
#define FOZ_INDEX_RECORDS_PER_READ 4096

static void
init_foz_db_entry(struct foz_db_entry *entry, const char *hash_str, uint64_t offset, unsigned file_idx)
{
   static_assert(FOSSILIZE_BLOB_HASH_LENGTH / 2 <= BLAKE3_KEY_LEN, "");

   memset(entry->key, 0, sizeof(entry->key));
   mesa_hex_to_bytes(entry->key, hash_str, FOSSILIZE_BLOB_HASH_LENGTH / 2);

   /* The index looks entries up by the first 64 bits of their key, as truncate_hash_to_64bits() gives them for a
    * cache key.
    */
   entry->hash = truncate_hash_to_64bits(entry->key);
   entry->offset = offset;
   entry->file_idx = file_idx;
}

#if !DETECT_OS_WINDOWS
static struct foz_db_entry *
find_foz_db_entry(struct foz_db *foz_db, uint64_t hash)
{
   struct hash_entry *found = _mesa_hash_table_search(foz_db->index_db, &hash);
   return found ? found->data : NULL;
}
#endif

uint64_t
foz_index_records_to_parse(uint64_t offset, uint64_t len)
{
   /* A record that is not complete yet stays for a later call: another process may still be writing it, or ours
    * may have been killed before it could write all data.
    */
   uint64_t records = len > offset ? (len - offset) / FOZ_INDEX_RECORD_SIZE : 0;

   /* The entries of one parse are one allocation, whose count is an unsigned int. A cache does not write an index
    * that large (256 GiB of records), and none of it is parsed.
    */
   return records <= UINT32_MAX ? records : 0;
}

/* Gives the payload of an index record: the offset of the entry's payload header in the data file. Returns false for
 * a corrupt record, whose payload is not an offset.
 */
static bool
foz_index_record_offset(const uint8_t *record, uint64_t *cache_offset)
{
   struct foz_payload_header header;
   memcpy(&header, record + FOSSILIZE_BLOB_HASH_LENGTH, sizeof(header));
   if (header.payload_size != sizeof(uint64_t))
      return false;

   memcpy(cache_offset, record + FOSSILIZE_BLOB_HASH_LENGTH + sizeof(header), sizeof(*cache_offset));
   return true;
}

#if !DETECT_OS_WINDOWS
/* This looks at stuff that was added to the index since the last time we looked at it. This is safe
 * to do without locking the file as we assume the file is append only.
 *
 * The first call reads a whole index, which can hold hundreds of thousands of records, and every lookup that misses
 * and every write calls it again for the records that other processes added. So the records are read in large
 * blocks, and the entries of one call share one allocation: an allocation per entry costs much more than the parse
 * where the heap is instrumented (Application Verifier), and so does its free when the database closes.
 */
static void
update_foz_index(struct foz_db *foz_db, FILE *db_idx, unsigned file_idx)
{
   uint64_t offset = ftell(db_idx);
   fseek(db_idx, 0, SEEK_END);
   uint64_t len = ftell(db_idx);
   uint64_t parsed_offset = offset;

   uint64_t records = foz_index_records_to_parse(offset, len);
   if (!records) {
      fseek(db_idx, parsed_offset, SEEK_SET);
      return;
   }

   /* A corrupt record stops the parse, and the next call starts at it again. A process that was killed while it
    * wrote a record leaves a part of it, and every record that is appended after the part is out of step, so in that
    * state each lookup that misses comes here. The first record is checked before the buffer and the entries for the
    * records after it are allocated: such a call reads one record.
    */
   uint8_t first[FOZ_INDEX_RECORD_SIZE];
   uint64_t first_offset;
   if (fseek(db_idx, offset, SEEK_SET) != 0 || fread(first, sizeof(first), 1, db_idx) != 1 ||
       !foz_index_record_offset(first, &first_offset)) {
      fseek(db_idx, parsed_offset, SEEK_SET);
      return;
   }

   unsigned records_per_read = MIN2(records, FOZ_INDEX_RECORDS_PER_READ);
   uint8_t *buffer = malloc(records_per_read * FOZ_INDEX_RECORD_SIZE);
   struct foz_db_entry *entries = ralloc_array(foz_db->mem_ctx, struct foz_db_entry, records);
   if (!buffer || !entries) {
      free(buffer);
      ralloc_free(entries);
      fseek(db_idx, parsed_offset, SEEK_SET);
      return;
   }

   _mesa_hash_table_reserve(foz_db->index_db,
                            MIN2(_mesa_hash_table_num_entries(foz_db->index_db) + records, UINT32_MAX));

   fseek(db_idx, offset, SEEK_SET);

   uint64_t parsed = 0;
   bool corrupt = false;
   while (parsed < records && !corrupt) {
      size_t wanted = MIN2(records - parsed, records_per_read);
      size_t got = fread(buffer, FOZ_INDEX_RECORD_SIZE, wanted, db_idx);
      uint64_t block_start = parsed;

      /* The records of the block are parsed first and inserted after. In a loop that only inserts, the processor
       * can wait for the cache misses of several inserts at the same time; on a desktop CPU this halves the time
       * of a large load.
       */
      for (size_t i = 0; i < got; i++) {
         const uint8_t *record = buffer + i * FOZ_INDEX_RECORD_SIZE;
         uint64_t cache_offset;

         /* Corrupt entry: nothing after it is read. */
         if (!foz_index_record_offset(record, &cache_offset)) {
            corrupt = true;
            break;
         }

         init_foz_db_entry(&entries[parsed++], (const char *)record, cache_offset, file_idx);
         parsed_offset += FOZ_INDEX_RECORD_SIZE;
      }

      /* In file order: a later record of the same key replaces the earlier one. */
      for (uint64_t i = block_start; i < parsed; i++)
         _mesa_hash_table_insert(foz_db->index_db, &entries[i].hash, &entries[i]);

      if (got < wanted)
         break;
   }

   free(buffer);
   if (!parsed)
      ralloc_free(entries);
   fseek(db_idx, parsed_offset, SEEK_SET);
}

/* exclusive flock with timeout. timeout is in nanoseconds */
#if DETECT_OS_WINDOWS
/* amdgpu-wddm BD-216: Sleep(1) can last a whole timer tick (15.6 ms by default), so a count of sleeps would stretch
 * the timeout up to 15 times; the bound is a deadline instead. */
static int lock_file_with_timeout(FILE *f, int64_t timeout)
{
   int64_t deadline = os_time_get_nano() + timeout;

   for (;;) {
      int err = flock(fileno(f), LOCK_EX | LOCK_NB);
      if (err == 0 || errno != EAGAIN || os_time_get_nano() >= deadline)
         return err;
      Sleep(1);
   }
}
#else
static int lock_file_with_timeout(FILE *f, int64_t timeout)
{
   int err;
   int fd = fileno(f);
   int64_t iterations = MAX2(DIV_ROUND_UP(timeout, 1000000), 1);

   /* Since there is no blocking flock with timeout and we don't want to totally spin on getting the
    * lock, use a nonblocking method and retry every millisecond. */
   for (int64_t iter = 0; iter < iterations; ++iter) {
      err = flock(fd, LOCK_EX | LOCK_NB);
      if (err == 0 || errno != EAGAIN)
         break;
      usleep(1000);
   }
   return err;
}
#endif

static bool
load_foz_dbs(struct foz_db *foz_db, FILE *db_idx, uint8_t file_idx,
             bool read_only)
{
   /* Scan through the archive and get the list of cache entries. */
   fseek(db_idx, 0, SEEK_END);
   size_t len = ftell(db_idx);
   rewind(db_idx);

   /* Try not to take the lock if len >= the size of the header, but if it is smaller we take the
    * lock to potentially initialize the files. */
   if (len < sizeof(stream_reference_magic_and_version)) {
      /* Wait for 100 ms in case of contention, after that we prioritize getting the app started. */
      int err = lock_file_with_timeout(foz_db->file[file_idx], 100000000);
      if (err == -1)
         goto fail;

      /* Compute length again so we know nobody else did it in the meantime */
      fseek(db_idx, 0, SEEK_END);
      len = ftell(db_idx);
      rewind(db_idx);
   }

   if (len != 0) {
      uint8_t magic[FOZ_REF_MAGIC_SIZE];
      if (fread(magic, 1, FOZ_REF_MAGIC_SIZE, db_idx) != FOZ_REF_MAGIC_SIZE)
         goto fail;

      if (memcmp(magic, stream_reference_magic_and_version,
                 FOZ_REF_MAGIC_SIZE - 1))
         goto fail;

      int version = magic[FOZ_REF_MAGIC_SIZE - 1];
      if (version > FOSSILIZE_FORMAT_VERSION ||
          version < FOSSILIZE_FORMAT_MIN_COMPAT_VERSION)
         goto fail;

   } else {
      /* Appending to a fresh file. Make sure we have the magic. */
      if (fwrite(stream_reference_magic_and_version, 1,
                 sizeof(stream_reference_magic_and_version), foz_db->file[file_idx]) !=
          sizeof(stream_reference_magic_and_version))
         goto fail;

      if (fwrite(stream_reference_magic_and_version, 1,
                 sizeof(stream_reference_magic_and_version), db_idx) !=
          sizeof(stream_reference_magic_and_version))
         goto fail;

      fflush(foz_db->file[file_idx]);
      fflush(db_idx);
   }

   flock(fileno(foz_db->file[file_idx]), LOCK_UN);

#ifdef FOZ_DB_UTIL_DYNAMIC_LIST
   /* amdgpu-wddm BD-216: the updater thread exists only with the dynamic list (inotify), and on Windows thrd_t
    * is a structure, not a scalar that can be tested. */
   if (foz_db->updater.thrd) {
   /* If MESA_DISK_CACHE_READ_ONLY_FOZ_DBS_DYNAMIC_LIST is enabled, access to
    * the foz_db hash table requires locking to prevent racing between this
    * updated thread loading DBs at runtime and cache entry read/writes. */
      simple_mtx_lock(&foz_db->mtx);
      update_foz_index(foz_db, db_idx, file_idx);
      simple_mtx_unlock(&foz_db->mtx);
   } else
#endif
   {
      update_foz_index(foz_db, db_idx, file_idx);
   }

   foz_db->alive = true;
   return true;

fail:
   flock(fileno(foz_db->file[file_idx]), LOCK_UN);
   return false;
}

static void
load_foz_dbs_ro(struct foz_db *foz_db, const char *foz_dbs_ro)
{
   uint8_t file_idx = 1;
   char *filename = NULL;
   char *idx_filename = NULL;

   for (unsigned n; n = strcspn(foz_dbs_ro, ","), *foz_dbs_ro;
        foz_dbs_ro += MAX2(1, n)) {
      char *foz_db_filename = strndup(foz_dbs_ro, n);

      filename = NULL;
      idx_filename = NULL;
      if (!create_foz_db_filenames(foz_db->cache_path, foz_db_filename,
                                   &filename, &idx_filename)) {
         free(foz_db_filename);
         continue; /* Ignore invalid user provided filename and continue */
      }
      free(foz_db_filename);

      /* Open files as read only */
      foz_db->file[file_idx] = foz_fopen(filename, "rb");
      FILE *db_idx = foz_fopen(idx_filename, "rb");

      free(filename);
      free(idx_filename);

      if (!check_files_opened_successfully(foz_db->file[file_idx], db_idx)) {
         /* Prevent foz_free from closing it a second time. */
         foz_db->file[file_idx] = NULL;

         continue; /* Ignore invalid user provided filename and continue */
      }

      if (!load_foz_dbs(foz_db, db_idx, file_idx, true)) {
         fclose(db_idx);
         fclose(foz_db->file[file_idx]);
         foz_db->file[file_idx] = NULL;

         continue; /* Ignore invalid user provided foz db */
      }

      fclose(db_idx);
      file_idx++;

      if (file_idx >= FOZ_MAX_DBS)
         break;
   }
}

#ifdef FOZ_DB_UTIL_DYNAMIC_LIST
static bool
check_file_already_loaded(struct foz_db *foz_db,
                          FILE *db_file,
                          uint8_t max_file_idx)
{
   struct stat new_file_stat;

   if (fstat(fileno(db_file), &new_file_stat) == -1)
      return false;

   for (int i = 0; i < max_file_idx; i++) {
      struct stat loaded_file_stat;

      if (fstat(fileno(foz_db->file[i]), &loaded_file_stat) == -1)
         continue;

      if ((loaded_file_stat.st_dev == new_file_stat.st_dev) &&
          (loaded_file_stat.st_ino == new_file_stat.st_ino))
         return true;
   }

   return false;
}

static bool
load_from_list_file(struct foz_db *foz_db, const char *foz_dbs_list_filename)
{
   uint8_t file_idx;
   char list_entry[PATH_MAX];

   /* Find the first empty file idx slot */
   for (file_idx = 0; file_idx < FOZ_MAX_DBS; file_idx++) {
      if (!foz_db->file[file_idx])
         break;
   }

   if (file_idx >= FOZ_MAX_DBS)
      return false;

   FILE *foz_dbs_list_file = fopen(foz_dbs_list_filename, "rb");
   if (!foz_dbs_list_file)
      return false;

   while (fgets(list_entry, sizeof(list_entry), foz_dbs_list_file)) {
      char *db_filename = NULL;
      char *idx_filename = NULL;
      FILE *db_file = NULL;
      FILE *idx_file = NULL;

      list_entry[strcspn(list_entry, "\n")] = '\0';

      if (!create_foz_db_filenames(foz_db->cache_path, list_entry,
                                   &db_filename, &idx_filename))
         continue;

      db_file = fopen(db_filename, "rb");
      idx_file = fopen(idx_filename, "rb");

      free(db_filename);
      free(idx_filename);

      if (!check_files_opened_successfully(db_file, idx_file))
         continue;

      if (check_file_already_loaded(foz_db, db_file, file_idx)) {
         fclose(db_file);
         fclose(idx_file);

         continue;
      }

      /* Must be set before calling load_foz_dbs() */
      foz_db->file[file_idx] = db_file;

      if (!load_foz_dbs(foz_db, idx_file, file_idx, true)) {
         fclose(db_file);
         fclose(idx_file);
         foz_db->file[file_idx] = NULL;

         continue;
      }

      fclose(idx_file);
      file_idx++;

      if (file_idx >= FOZ_MAX_DBS)
         break;
   }

   fclose(foz_dbs_list_file);
   return true;
}

static int
foz_dbs_list_updater_thrd(void *data)
{
   char buf[10 * (sizeof(struct inotify_event) + NAME_MAX + 1)];
   struct foz_db *foz_db = data;
   struct foz_dbs_list_updater *updater = &foz_db->updater;

   while (1) {
      int len = read(updater->inotify_fd, buf, sizeof(buf));

      if (len == -1 && errno != EAGAIN)
         return errno;

      int i = 0;
      while (i < len) {
         struct inotify_event *event = (struct inotify_event *)&buf[i];

         i += sizeof(struct inotify_event) + event->len;

         if (event->mask & IN_CLOSE_WRITE)
            load_from_list_file(foz_db, foz_db->updater.list_filename);

         /* List file deleted or watch removed by foz destroy */
         if ((event->mask & IN_DELETE_SELF) || (event->mask & IN_IGNORED))
            return 0;
      }
   }

   return 0;
}

static bool
foz_dbs_list_updater_init(struct foz_db *foz_db, const char *list_filename)
{
   struct foz_dbs_list_updater *updater = &foz_db->updater;

   /* Initial load */
   if (!load_from_list_file(foz_db, list_filename))
      return false;

   updater->list_filename = list_filename;

   int fd = inotify_init1(IN_CLOEXEC);
   if (fd < 0)
      return false;

   int wd = inotify_add_watch(fd, foz_db->updater.list_filename,
                              IN_CLOSE_WRITE | IN_DELETE_SELF);
   if (wd < 0) {
      close(fd);
      return false;
   }

   updater->inotify_fd = fd;
   updater->inotify_wd = wd;

   if (thrd_create(&updater->thrd, foz_dbs_list_updater_thrd, foz_db)) {
      inotify_rm_watch(fd, wd);
      close(fd);

      return false;
   }

   return true;
}
#endif

/* Here we open mesa cache foz dbs files. If the files exist we load the index
 * db into a hash table. The index db contains the offsets needed to later
 * read cache entries from the foz db containing the actual cache entries.
 */
static bool
foz_load(struct foz_db *foz_db)
{
   char *filename = NULL;
   char *idx_filename = NULL;

   /* Open the default foz dbs for read/write. If the files didn't already exist
    * create them.
    */
   if (foz_db->writable) {
      if (!create_foz_db_filenames(foz_db->cache_path, "foz_cache",
                                   &filename, &idx_filename))
         return false;

      foz_db->file[0] = foz_fopen(filename, "a+b");
      foz_db->db_idx = foz_fopen(idx_filename, "a+b");

      free(filename);
      free(idx_filename);

      if (foz_db->file[0] == NULL || foz_db->db_idx == NULL)
         return false;

      if (!load_foz_dbs(foz_db, foz_db->db_idx, 0, false))
         return false;
   }

   if (foz_db->ro_dbs)
      load_foz_dbs_ro(foz_db, foz_db->ro_dbs);

#ifdef FOZ_DB_UTIL_DYNAMIC_LIST
   if (foz_db->dbs_list)
      foz_dbs_list_updater_init(foz_db, foz_db->dbs_list);
#endif

   return true;
}

#else /* DETECT_OS_WINDOWS */

static bool
foz_win_header_valid(const uint8_t magic[FOZ_REF_MAGIC_SIZE])
{
   if (memcmp(magic, stream_reference_magic_and_version, FOZ_REF_MAGIC_SIZE - 1) != 0)
      return false;
   int version = magic[FOZ_REF_MAGIC_SIZE - 1];
   return version >= FOSSILIZE_FORMAT_MIN_COMPAT_VERSION && version <= FOSSILIZE_FORMAT_VERSION;
}

static bool
foz_win_state_read(void *state_handle, struct foz_state_record *out)
{
   struct foz_state_record rec;
   if (foz_win_pread(state_handle, 0, &rec, sizeof(rec)) != sizeof(rec))
      return false;
   if (memcmp(rec.magic, "FOZSTATE", 8) != 0 || rec.version != FOZ_STATE_VERSION || rec.active_gen == 0)
      return false;
   uint32_t expected_crc = util_hash_crc32(&rec, offsetof(struct foz_state_record, crc32));
   if (rec.crc32 != expected_crc)
      return false;
   *out = rec;
   return true;
}

static bool
foz_win_state_write(const char *cache_path, void *state_handle, uint64_t active_gen, uint64_t prev_gen)
{
   struct foz_state_record rec;
   memset(&rec, 0, sizeof(rec));
   memcpy(rec.magic, "FOZSTATE", 8);
   rec.version = FOZ_STATE_VERSION;
   rec.active_gen = active_gen;
   rec.prev_gen = prev_gen;
   rec.crc32 = util_hash_crc32(&rec, offsetof(struct foz_state_record, crc32));

   if (!foz_win_pwrite(cache_path, state_handle, 0, &rec, sizeof(rec)))
      return false;
   return FlushFileBuffers((HANDLE)state_handle) != FALSE;
}

static void
foz_win_slot_init_empty(struct foz_gen_slot *slot)
{
   memset(slot, 0, sizeof(*slot));
   slot->gen = FOZ_GEN_NONE;
}

static void
foz_win_slot_close(struct foz_gen_slot *slot)
{
   foz_win_close(&slot->idx_handle);
   foz_win_close(&slot->data_handle);
   if (slot->mem_ctx) {
      ralloc_free(slot->mem_ctx);
      slot->mem_ctx = NULL;
   }
   slot->index_db = NULL;
   slot->idx_parsed_offset = 0;
   slot->gen = FOZ_GEN_NONE;
}

static struct foz_db_entry *
foz_win_slot_find(struct foz_gen_slot *slot, uint64_t hash)
{
   if (!slot->index_db)
      return NULL;
   struct hash_entry *found = _mesa_hash_table_search(slot->index_db, &hash);
   return found ? found->data : NULL;
}

enum foz_open_status {
   FOZ_OPEN_OK = 0,
   FOZ_OPEN_MISSING_OR_CORRUPT_HEADER,
   FOZ_OPEN_TRANSIENT_ERROR,
};

enum foz_idx_status {
   FOZ_IDX_OK = 0,
   FOZ_IDX_TAIL_CORRUPT,
   FOZ_IDX_IO_OR_OOM_ERROR,
};

static enum foz_idx_status
foz_win_slot_update_index(struct foz_gen_slot *slot)
{
   if (!foz_handle_valid(slot->idx_handle) || !slot->index_db)
      return FOZ_IDX_IO_OR_OOM_ERROR;

   uint64_t len = 0;
   if (!foz_win_filesize(slot->idx_handle, &len))
      return FOZ_IDX_IO_OR_OOM_ERROR;

   uint64_t offset = slot->idx_parsed_offset;
   if (len < offset)
      return FOZ_IDX_TAIL_CORRUPT;

   uint64_t records = foz_index_records_to_parse(offset, len);
   if (!records) {
      if (len > offset && (len - offset) < FOZ_INDEX_RECORD_SIZE)
         return FOZ_IDX_TAIL_CORRUPT;
      return FOZ_IDX_OK;
   }

   uint8_t first[FOZ_INDEX_RECORD_SIZE];
   uint64_t first_offset = 0;
   bool io_err = false;
   uint32_t first_got = foz_win_pread_checked(slot->idx_handle, offset, first, sizeof(first), &io_err);
   if (io_err)
      return FOZ_IDX_IO_OR_OOM_ERROR;
   if (first_got != sizeof(first) || !foz_index_record_offset(first, &first_offset))
      return FOZ_IDX_TAIL_CORRUPT;

   unsigned records_per_read = MIN2(records, FOZ_INDEX_RECORDS_PER_READ);
   uint8_t *buffer = malloc((size_t)records_per_read * FOZ_INDEX_RECORD_SIZE);
   struct foz_db_entry *entries = ralloc_array(slot->mem_ctx, struct foz_db_entry, (size_t)records);
   if (!buffer || !entries) {
      free(buffer);
      ralloc_free(entries);
      return FOZ_IDX_IO_OR_OOM_ERROR;
   }

   _mesa_hash_table_reserve(slot->index_db,
                            MIN2(_mesa_hash_table_num_entries(slot->index_db) + records, UINT32_MAX));

   uint64_t parsed = 0;
   uint64_t parsed_offset = offset;
   bool corrupt = false;
   while (parsed < records && !corrupt) {
      size_t wanted = MIN2(records - parsed, (uint64_t)records_per_read);
      uint32_t want_bytes = (uint32_t)(wanted * FOZ_INDEX_RECORD_SIZE);
      uint32_t got_bytes = foz_win_pread_checked(slot->idx_handle, parsed_offset, buffer, want_bytes, &io_err);
      if (io_err) {
         free(buffer);
         if (!parsed)
            ralloc_free(entries);
         slot->idx_parsed_offset = parsed_offset;
         return FOZ_IDX_IO_OR_OOM_ERROR;
      }
      size_t got = got_bytes / FOZ_INDEX_RECORD_SIZE;
      uint64_t block_start = parsed;

      for (size_t i = 0; i < got; i++) {
         const uint8_t *record = buffer + i * FOZ_INDEX_RECORD_SIZE;
         uint64_t cache_offset = 0;

         if (!foz_index_record_offset(record, &cache_offset)) {
            corrupt = true;
            break;
         }

         init_foz_db_entry(&entries[parsed++], (const char *)record, cache_offset, 0);
         parsed_offset += FOZ_INDEX_RECORD_SIZE;
      }

      for (uint64_t i = block_start; i < parsed; i++)
         _mesa_hash_table_insert(slot->index_db, &entries[i].hash, &entries[i]);

      if (got < wanted) {
         corrupt = true;
         break;
      }
   }

   free(buffer);
   if (!parsed)
      ralloc_free(entries);
   slot->idx_parsed_offset = parsed_offset;

   if (corrupt || parsed_offset < len)
      return FOZ_IDX_TAIL_CORRUPT;
   return FOZ_IDX_OK;
}

static enum foz_open_status
foz_win_slot_open(struct foz_gen_slot *slot, const char *cache_path, uint64_t gen, bool writable)
{
   foz_win_slot_init_empty(slot);

   char *data_path = NULL;
   char *idx_path = NULL;
   if (!foz_win_gen_paths(cache_path, gen, &data_path, &idx_path))
      return FOZ_OPEN_TRANSIENT_ERROR;

   DWORD access = writable ? (GENERIC_READ | GENERIC_WRITE) : GENERIC_READ;
   DWORD data_err = ERROR_SUCCESS;
   DWORD idx_err = ERROR_SUCCESS;
   HANDLE data_h = foz_win_open_checked(data_path, access, OPEN_EXISTING, &data_err);
   HANDLE idx_h = INVALID_HANDLE_VALUE;
   if (data_h != INVALID_HANDLE_VALUE)
      idx_h = foz_win_open_checked(idx_path, access, OPEN_EXISTING, &idx_err);

   free(data_path);
   free(idx_path);

   if (data_h == INVALID_HANDLE_VALUE) {
      if (data_err == ERROR_FILE_NOT_FOUND || data_err == ERROR_PATH_NOT_FOUND)
         return FOZ_OPEN_MISSING_OR_CORRUPT_HEADER;
      return FOZ_OPEN_TRANSIENT_ERROR;
   }
   if (idx_h == INVALID_HANDLE_VALUE) {
      CloseHandle(data_h);
      if (idx_err == ERROR_FILE_NOT_FOUND || idx_err == ERROR_PATH_NOT_FOUND)
         return FOZ_OPEN_MISSING_OR_CORRUPT_HEADER;
      return FOZ_OPEN_TRANSIENT_ERROR;
   }

   uint8_t data_magic[FOZ_REF_MAGIC_SIZE];
   uint8_t idx_magic[FOZ_REF_MAGIC_SIZE];
   bool data_io_err = false;
   bool idx_io_err = false;
   uint32_t data_got = foz_win_pread_checked(data_h, 0, data_magic, FOZ_REF_MAGIC_SIZE, &data_io_err);
   uint32_t idx_got = foz_win_pread_checked(idx_h, 0, idx_magic, FOZ_REF_MAGIC_SIZE, &idx_io_err);
   if (data_io_err || idx_io_err) {
      CloseHandle(idx_h);
      CloseHandle(data_h);
      return FOZ_OPEN_TRANSIENT_ERROR;
   }
   if (data_got != FOZ_REF_MAGIC_SIZE || idx_got != FOZ_REF_MAGIC_SIZE ||
       !foz_win_header_valid(data_magic) || !foz_win_header_valid(idx_magic)) {
      CloseHandle(idx_h);
      CloseHandle(data_h);
      return FOZ_OPEN_MISSING_OR_CORRUPT_HEADER;
   }

   slot->mem_ctx = ralloc_context(NULL);
   if (slot->mem_ctx)
      slot->index_db = _mesa_hash_table_create(slot->mem_ctx, _mesa_hash_u64, _mesa_key_u64_equal);
   if (!slot->mem_ctx || !slot->index_db) {
      CloseHandle(idx_h);
      CloseHandle(data_h);
      if (slot->mem_ctx)
         ralloc_free(slot->mem_ctx);
      foz_win_slot_init_empty(slot);
      return FOZ_OPEN_TRANSIENT_ERROR;
   }

   slot->gen = gen;
   slot->data_handle = data_h;
   slot->idx_handle = idx_h;
   slot->idx_parsed_offset = FOZ_REF_MAGIC_SIZE;
   if (foz_win_slot_update_index(slot) == FOZ_IDX_IO_OR_OOM_ERROR) {
      foz_win_slot_close(slot);
      return FOZ_OPEN_TRANSIENT_ERROR;
   }
   return FOZ_OPEN_OK;
}

static bool
foz_win_slot_create(struct foz_gen_slot *slot, const char *cache_path, uint64_t gen)
{
   foz_win_slot_init_empty(slot);

   char *data_path = NULL;
   char *idx_path = NULL;
   if (!foz_win_gen_paths(cache_path, gen, &data_path, &idx_path))
      return false;

   bool created_data = false;
   bool created_idx = false;
   HANDLE data_h = foz_win_open(data_path, GENERIC_READ | GENERIC_WRITE, CREATE_ALWAYS);
   HANDLE idx_h = INVALID_HANDLE_VALUE;
   if (data_h != INVALID_HANDLE_VALUE) {
      created_data = true;
      if (!foz_win_pwrite(cache_path, data_h, 0, stream_reference_magic_and_version, FOZ_REF_MAGIC_SIZE) ||
          !FlushFileBuffers(data_h)) {
         CloseHandle(data_h);
         data_h = INVALID_HANDLE_VALUE;
      } else {
         idx_h = foz_win_open(idx_path, GENERIC_READ | GENERIC_WRITE, CREATE_ALWAYS);
         if (idx_h != INVALID_HANDLE_VALUE) {
            created_idx = true;
            if (!foz_win_pwrite(cache_path, idx_h, 0, stream_reference_magic_and_version, FOZ_REF_MAGIC_SIZE) ||
                !FlushFileBuffers(idx_h)) {
               CloseHandle(idx_h);
               idx_h = INVALID_HANDLE_VALUE;
            }
         }
      }
   }

   if (data_h == INVALID_HANDLE_VALUE || idx_h == INVALID_HANDLE_VALUE) {
      if (data_h != INVALID_HANDLE_VALUE)
         CloseHandle(data_h);
      if (idx_h != INVALID_HANDLE_VALUE)
         CloseHandle(idx_h);
      if (created_idx)
         foz_win_unlink_path(idx_path);
      if (created_data)
         foz_win_unlink_path(data_path);
      free(data_path);
      free(idx_path);
      return false;
   }

   slot->mem_ctx = ralloc_context(NULL);
   if (slot->mem_ctx)
      slot->index_db = _mesa_hash_table_create(slot->mem_ctx, _mesa_hash_u64, _mesa_key_u64_equal);
   if (!slot->mem_ctx || !slot->index_db) {
      CloseHandle(idx_h);
      CloseHandle(data_h);
      foz_win_unlink_path(idx_path);
      foz_win_unlink_path(data_path);
      free(data_path);
      free(idx_path);
      if (slot->mem_ctx)
         ralloc_free(slot->mem_ctx);
      foz_win_slot_init_empty(slot);
      return false;
   }

   free(data_path);
   free(idx_path);
   slot->gen = gen;
   slot->data_handle = data_h;
   slot->idx_handle = idx_h;
   slot->idx_parsed_offset = FOZ_REF_MAGIC_SIZE;
   return true;
}

static bool
foz_win_parse_gen_filename(const wchar_t *name, uint64_t *out_gen, bool *is_idx)
{
   if (wcsncmp(name, L"foz_g", 5) != 0)
      return false;
   const wchar_t *p = name + 5;
   if (*p < L'0' || *p > L'9')
      return false;

   uint64_t gen = 0;
   while (*p >= L'0' && *p <= L'9') {
      uint64_t digit = (uint64_t)(*p - L'0');
      if (gen > (UINT64_MAX - digit) / 10)
         return false;
      gen = gen * 10 + digit;
      p++;
   }
   if (gen == 0)
      return false;

   if (wcscmp(p, L".foz") == 0) {
      *out_gen = gen;
      if (is_idx)
         *is_idx = false;
      return true;
   }
   if (wcscmp(p, L"_idx.foz") == 0) {
      *out_gen = gen;
      if (is_idx)
         *is_idx = true;
      return true;
   }
   return false;
}

static void
foz_win_sweep_obsolete(const char *cache_path, uint64_t min_keep_gen)
{
   char *pattern = NULL;
   if (asprintf(&pattern, "%s/foz_g*.foz", cache_path) == -1)
      return;
   wchar_t *wpattern = foz_wide_path(pattern);
   free(pattern);
   if (!wpattern)
      return;

   WIN32_FIND_DATAW fd;
   HANDLE find = FindFirstFileW(wpattern, &fd);
   free(wpattern);
   if (find != INVALID_HANDLE_VALUE) {
      do {
         uint64_t gen = 0;
         bool is_idx = false;
         if (foz_win_parse_gen_filename(fd.cFileName, &gen, &is_idx) && gen < min_keep_gen) {
            char *full = NULL;
            if (is_idx) {
               if (asprintf(&full, "%s/foz_g%" PRIu64 "_idx.foz", cache_path, gen) != -1) {
                  foz_win_unlink_path(full);
                  free(full);
               }
            } else {
               if (asprintf(&full, "%s/foz_g%" PRIu64 ".foz", cache_path, gen) != -1) {
                  foz_win_unlink_path(full);
                  free(full);
               }
            }
         }
      } while (FindNextFileW(find, &fd));
      FindClose(find);
   }

   /* Always clear any obsolete .full marker once numbered generations are active. */
   char *marker = NULL;
   if (asprintf(&marker, "%s/foz_cache.foz.full", cache_path) != -1) {
      if (foz_win_path_exists(marker))
         foz_win_unlink_path(marker);
      free(marker);
   }

   if (min_keep_gen >= 1) {
      char *legacy_data = NULL;
      char *legacy_idx = NULL;
      if (foz_win_gen_paths(cache_path, 0, &legacy_data, &legacy_idx)) {
         if (foz_win_path_exists(legacy_idx))
            foz_win_unlink_path(legacy_idx);
         if (foz_win_path_exists(legacy_data))
            foz_win_unlink_path(legacy_data);
         free(legacy_data);
         free(legacy_idx);
      }
   }
}

static int
foz_cmp_u64_desc(const void *a, const void *b)
{
   uint64_t va = *(const uint64_t *)a;
   uint64_t vb = *(const uint64_t *)b;
   return (va < vb) ? 1 : (va > vb ? -1 : 0);
}

static bool
foz_win_recover_without_state(struct foz_db *foz_db)
{
   char *pattern = NULL;
   if (asprintf(&pattern, "%s/foz_g*.foz", foz_db->cache_path) == -1)
      return false;
   wchar_t *wpattern = foz_wide_path(pattern);
   free(pattern);
   if (!wpattern)
      return false;

   uint64_t *cands = NULL;
   size_t cand_count = 0;
   size_t cand_cap = 0;

   WIN32_FIND_DATAW fd;
   HANDLE find = FindFirstFileW(wpattern, &fd);
   free(wpattern);
   if (find != INVALID_HANDLE_VALUE) {
      do {
         uint64_t gen = 0;
         bool is_idx = false;
         if (!foz_win_parse_gen_filename(fd.cFileName, &gen, &is_idx) || is_idx)
            continue;
         if (cand_count == cand_cap) {
            size_t new_cap = cand_cap ? cand_cap * 2 : 8;
            uint64_t *next = realloc(cands, new_cap * sizeof(*next));
            if (!next)
               break;
            cands = next;
            cand_cap = new_cap;
         }
         cands[cand_count++] = gen;
      } while (FindNextFileW(find, &fd));
      FindClose(find);
   }

   if (cand_count > 1)
      qsort(cands, cand_count, sizeof(*cands), foz_cmp_u64_desc);

   /* Validate candidates from highest generation downward, stopping as soon as
    * the top two valid generations are found so older DELETE_PENDING files are
    * never opened.
    */
   bool found_active = false;
   bool found_prev = false;
   for (size_t i = 0; i < cand_count; i++) {
      if (i > 0 && cands[i] == cands[i - 1])
         continue;
      if (!found_active) {
         enum foz_open_status st = foz_win_slot_open(&foz_db->active, foz_db->cache_path, cands[i], true);
         if (st == FOZ_OPEN_OK) {
            found_active = true;
         } else if (st == FOZ_OPEN_TRANSIENT_ERROR) {
            free(cands);
            return false;
         }
      } else if (!found_prev) {
         enum foz_open_status st = foz_win_slot_open(&foz_db->prev, foz_db->cache_path, cands[i], false);
         if (st == FOZ_OPEN_OK) {
            found_prev = true;
            break;
         }
      }
   }
   free(cands);

   if (found_active) {
      if (!found_prev && foz_db->active.gen == 1) {
         char *legacy_data = NULL;
         char *legacy_idx = NULL;
         if (foz_win_gen_paths(foz_db->cache_path, 0, &legacy_data, &legacy_idx)) {
            if (foz_win_path_exists(legacy_data) && foz_win_path_exists(legacy_idx))
               foz_win_slot_open(&foz_db->prev, foz_db->cache_path, 0, false);
            free(legacy_data);
            free(legacy_idx);
         }
      }
      uint64_t prev_gen = foz_db->prev.gen;
      if (!foz_win_state_write(foz_db->cache_path, foz_db->state_handle, foz_db->active.gen, prev_gen))
         return false;
      foz_win_sweep_obsolete(foz_db->cache_path, prev_gen != FOZ_GEN_NONE ? prev_gen : foz_db->active.gen);
      return true;
   }

   /* No numbered generation exists yet: check whether legacy foz_cache.foz is
    * present and valid, and if so adopt it read-only as g0 while creating g1 RW.
    */
   bool has_legacy = false;
   char *legacy_data = NULL;
   char *legacy_idx = NULL;
   if (foz_win_gen_paths(foz_db->cache_path, 0, &legacy_data, &legacy_idx)) {
      if (foz_win_path_exists(legacy_data) && foz_win_path_exists(legacy_idx)) {
         enum foz_open_status st = foz_win_slot_open(&foz_db->prev, foz_db->cache_path, 0, false);
         if (st == FOZ_OPEN_TRANSIENT_ERROR) {
            free(legacy_data);
            free(legacy_idx);
            return false;
         }
         has_legacy = (st == FOZ_OPEN_OK);
      }
      free(legacy_data);
      free(legacy_idx);
   }

   if (!foz_win_slot_create(&foz_db->active, foz_db->cache_path, 1))
      return false;

   uint64_t prev_gen = has_legacy ? 0 : FOZ_GEN_NONE;
   if (!foz_win_state_write(foz_db->cache_path, foz_db->state_handle, 1, prev_gen)) {
      foz_win_slot_close(&foz_db->active);
      foz_win_unlink_gen(foz_db->cache_path, 1);
      return false;
   }

   /* Clean up any stale .full marker immediately once g1 is committed. */
   char *marker = NULL;
   if (asprintf(&marker, "%s/foz_cache.foz.full", foz_db->cache_path) != -1) {
      if (foz_win_path_exists(marker))
         foz_win_unlink_path(marker);
      free(marker);
   }
   return true;
}

static bool
foz_win_sync_state_locked(struct foz_db *foz_db)
{
   foz_db->last_state_check_ns = os_time_get_nano();

   struct foz_state_record state;
   if (!foz_win_state_read(foz_db->state_handle, &state))
      return false;
   if (state.active_gen == foz_db->active.gen)
      return false;

   struct foz_gen_slot new_active;
   if (foz_win_slot_open(&new_active, foz_db->cache_path, state.active_gen, true) != FOZ_OPEN_OK)
      return false;

   if (state.prev_gen == foz_db->active.gen) {
      foz_win_slot_close(&foz_db->prev);
      foz_db->prev = foz_db->active;
      foz_db->active = new_active;
   } else {
      foz_win_slot_close(&foz_db->prev);
      foz_win_slot_close(&foz_db->active);
      foz_db->active = new_active;
      if (state.prev_gen != FOZ_GEN_NONE)
         foz_win_slot_open(&foz_db->prev, foz_db->cache_path, state.prev_gen, false);
   }
   return true;
}

static bool
foz_win_rollover_locked(struct foz_db *foz_db)
{
   uint64_t next_gen = foz_db->active.gen + 1;
   uint64_t prev_gen = foz_db->active.gen;
   uint64_t retire_gen = foz_db->prev.gen;

   struct foz_gen_slot next_slot;
   if (!foz_win_slot_create(&next_slot, foz_db->cache_path, next_gen))
      return false;

   if (!foz_win_state_write(foz_db->cache_path, foz_db->state_handle, next_gen, prev_gen)) {
      foz_win_slot_close(&next_slot);
      foz_win_unlink_gen(foz_db->cache_path, next_gen);
      return false;
   }

   foz_db->last_state_check_ns = os_time_get_nano();
   foz_win_slot_close(&foz_db->prev);
   foz_db->prev = foz_db->active;
   foz_db->active = next_slot;

   if (retire_gen != FOZ_GEN_NONE)
      foz_win_unlink_gen(foz_db->cache_path, retire_gen);
   foz_win_sweep_obsolete(foz_db->cache_path, prev_gen);
   return true;
}

static bool
foz_load(struct foz_db *foz_db)
{
   foz_win_slot_init_empty(&foz_db->active);
   foz_win_slot_init_empty(&foz_db->prev);

   if (!foz_db->writable)
      return false;

   char *state_path = NULL;
   if (asprintf(&state_path, "%s/foz_state", foz_db->cache_path) == -1)
      return false;

   foz_db->state_handle = foz_win_open(state_path, GENERIC_READ | GENERIC_WRITE, OPEN_ALWAYS);
   free(state_path);
   if (!foz_handle_valid(foz_db->state_handle)) {
      foz_db->state_handle = NULL;
      return false;
   }

   if (!foz_win_state_lock(foz_db->state_handle, 5000000000ll))
      return false;

   bool ok = false;
   struct foz_state_record state;
   if (foz_win_state_read(foz_db->state_handle, &state)) {
      enum foz_open_status active_st = foz_win_slot_open(&foz_db->active, foz_db->cache_path, state.active_gen, true);
      if (active_st == FOZ_OPEN_OK) {
         ok = true;
         if (state.prev_gen != FOZ_GEN_NONE)
            foz_win_slot_open(&foz_db->prev, foz_db->cache_path, state.prev_gen, false);
         uint64_t min_keep = state.prev_gen != FOZ_GEN_NONE ? state.prev_gen : state.active_gen;
         foz_win_sweep_obsolete(foz_db->cache_path, min_keep);
      } else if (active_st == FOZ_OPEN_MISSING_OR_CORRUPT_HEADER) {
         /* Active generation is genuinely missing or has a corrupt header: advance
          * to a new generation (active_gen + 1) instead of overwriting active_gen in place.
          */
         uint64_t keep_prev = FOZ_GEN_NONE;
         if (state.prev_gen != FOZ_GEN_NONE) {
            enum foz_open_status prev_st = foz_win_slot_open(&foz_db->prev, foz_db->cache_path, state.prev_gen, false);
            if (prev_st == FOZ_OPEN_TRANSIENT_ERROR) {
               ok = false;
            } else {
               if (prev_st == FOZ_OPEN_OK)
                  keep_prev = state.prev_gen;
               uint64_t next_gen = state.active_gen + 1;
               if (foz_win_slot_create(&foz_db->active, foz_db->cache_path, next_gen)) {
                  if (foz_win_state_write(foz_db->cache_path, foz_db->state_handle, next_gen, keep_prev)) {
                     foz_win_unlink_gen(foz_db->cache_path, state.active_gen);
                     uint64_t min_keep = keep_prev != FOZ_GEN_NONE ? keep_prev : next_gen;
                     foz_win_sweep_obsolete(foz_db->cache_path, min_keep);
                     ok = true;
                  } else {
                     foz_win_slot_close(&foz_db->active);
                     foz_win_unlink_gen(foz_db->cache_path, next_gen);
                  }
               }
            }
         } else {
            uint64_t next_gen = state.active_gen + 1;
            if (foz_win_slot_create(&foz_db->active, foz_db->cache_path, next_gen)) {
               if (foz_win_state_write(foz_db->cache_path, foz_db->state_handle, next_gen, FOZ_GEN_NONE)) {
                  foz_win_unlink_gen(foz_db->cache_path, state.active_gen);
                  foz_win_sweep_obsolete(foz_db->cache_path, next_gen);
                  ok = true;
               } else {
                  foz_win_slot_close(&foz_db->active);
                  foz_win_unlink_gen(foz_db->cache_path, next_gen);
               }
            }
         }
      }
      /* FOZ_OPEN_TRANSIENT_ERROR: fail closed without touching or truncating any file. */
   } else {
      ok = foz_win_recover_without_state(foz_db);
   }

   foz_win_state_unlock(foz_db->state_handle);

   if (ok) {
      foz_db->last_state_check_ns = os_time_get_nano();
      foz_db->alive = true;
   }
   return ok;
}
#endif /* !DETECT_OS_WINDOWS */

static void
foz_free(struct foz_db *foz_db)
{
#ifdef FOZ_DB_UTIL_DYNAMIC_LIST
   struct foz_dbs_list_updater *updater = &foz_db->updater;
   if (updater->thrd) {
      inotify_rm_watch(updater->inotify_fd, updater->inotify_wd);
      /* inotify_rm_watch() triggers the IN_IGNORE event for the thread
       * to exit.
       */
      thrd_join(updater->thrd, NULL);
      close(updater->inotify_fd);
   }
#endif

   if (foz_db->db_idx)
      fclose(foz_db->db_idx);
   for (unsigned i = 0; i < FOZ_MAX_DBS; i++) {
      if (foz_db->file[i])
         fclose(foz_db->file[i]);
   }
#if DETECT_OS_WINDOWS
   foz_win_slot_close(&foz_db->prev);
   foz_win_slot_close(&foz_db->active);
   foz_win_close(&foz_db->state_handle);
#endif

   ralloc_free(foz_db->mem_ctx);
   simple_mtx_destroy(&foz_db->flock_mtx);
   simple_mtx_destroy(&foz_db->mtx);
   free(foz_db);
}

static struct foz_db *
foz_create(const char *cache_path, uint64_t max_size, bool writable,
           const char *ro_dbs, const char *dbs_list)
{
   struct foz_db *foz_db = calloc(1, sizeof(*foz_db));
   if (!foz_db)
      return NULL;

   simple_mtx_init(&foz_db->mtx, mtx_plain);
   simple_mtx_init(&foz_db->flock_mtx, mtx_plain);
   foz_db->mem_ctx = ralloc_context(NULL);
   foz_db->max_size = max_size;
   foz_db->writable = writable;
   foz_db->refcount = 1;

   /* The database can outlive the cache whose open created it: it keeps its own copies of the strings.
    * On Windows, each generation slot owns its own index_db; ro_dbs is unused on Windows and kept in
    * lab builds for release-flavour option coverage checks.
    */
   if (foz_db->mem_ctx) {
#if !DETECT_OS_WINDOWS
      foz_db->index_db = _mesa_hash_table_create(foz_db->mem_ctx, _mesa_hash_u64, _mesa_key_u64_equal);
#endif
      foz_db->cache_path = ralloc_strdup(foz_db->mem_ctx, cache_path);
      foz_db->ro_dbs = ro_dbs ? ralloc_strdup(foz_db->mem_ctx, ro_dbs) : NULL;
      foz_db->dbs_list = dbs_list ? ralloc_strdup(foz_db->mem_ctx, dbs_list) : NULL;
   }

   if (
#if !DETECT_OS_WINDOWS
       !foz_db->index_db ||
#endif
       !foz_db->cache_path || (ro_dbs && !foz_db->ro_dbs) ||
       (dbs_list && !foz_db->dbs_list) || !foz_load(foz_db)) {
      foz_free(foz_db);
      return NULL;
   }

   return foz_db;
}

/* The databases that this process has open. A process can create many caches of one directory: RADV creates them
 * for each physical device of each Vulkan instance, and a D3D12 runtime on Vulkan can create an instance for each
 * device and each query. Each separate database would read the whole index of the directory again and hold its
 * own copy of it.
 *
 * The lock also covers the load of a new database and the close of the last reference: an open of a path that
 * another thread is loading waits and shares that database, and an open after the last close finds the files
 * closed (on Windows, foz_reset_if_full() can then empty a full database).
 */
static simple_mtx_t foz_dbs_mtx = SIMPLE_MTX_INITIALIZER;
static struct foz_db *foz_dbs;

static bool
same_option(const char *a, const char *b)
{
   return a == b || (a && b && strcmp(a, b) == 0);
}

struct foz_db *
foz_open(const char *cache_path, uint64_t max_size)
{
#if DETECT_OS_WINDOWS
   /* amdgpu-wddm BD-216: the single-file database is the cache type the Windows driver chooses itself
    * (disk_cache_create), not one a variable selects; every cache that gets here has a writable database. */
   bool writable = true;
#else
   bool writable = debug_get_bool_option("MESA_DISK_CACHE_SINGLE_FILE", false);
#endif

#ifdef AMDGPU_WDDM_LAB_FLAVOUR
   const char *ro_dbs = os_get_option("MESA_DISK_CACHE_READ_ONLY_FOZ_DBS");
#else
   const char *ro_dbs = NULL;   /* amdgpu-wddm BD-167: no read-only databases from the environment */
#endif

   /* amdgpu-wddm BD-167: no database list from the environment in the release flavour */
   const char *dbs_list = NULL;
#ifdef FOZ_DB_UTIL_DYNAMIC_LIST
#ifdef AMDGPU_WDDM_LAB_FLAVOUR
   dbs_list = os_get_option("MESA_DISK_CACHE_READ_ONLY_FOZ_DBS_DYNAMIC_LIST");
#endif
#endif

   simple_mtx_lock(&foz_dbs_mtx);

   struct foz_db *foz_db;
   for (foz_db = foz_dbs; foz_db; foz_db = foz_db->next) {
      if (strcmp(foz_db->cache_path, cache_path) == 0 && foz_db->max_size == max_size &&
          foz_db->writable == writable && same_option(foz_db->ro_dbs, ro_dbs) &&
          same_option(foz_db->dbs_list, dbs_list))
         break;
   }

   if (foz_db) {
      foz_db->refcount++;
   } else {
      foz_db = foz_create(cache_path, max_size, writable, ro_dbs, dbs_list);
      if (foz_db) {
         foz_db->next = foz_dbs;
         foz_dbs = foz_db;
      }
   }

   simple_mtx_unlock(&foz_dbs_mtx);

   return foz_db;
}

void
foz_close(struct foz_db *foz_db)
{
   if (!foz_db)
      return;

   simple_mtx_lock(&foz_dbs_mtx);

   assert(foz_db->refcount > 0);
   if (--foz_db->refcount == 0) {
      for (struct foz_db **link = &foz_dbs; *link; link = &(*link)->next) {
         if (*link == foz_db) {
            *link = foz_db->next;
            break;
         }
      }
      foz_free(foz_db);
   }

   simple_mtx_unlock(&foz_dbs_mtx);
}

/* Here we lookup a cache entry in the index hash table. If an entry is found
 * we use the retrieved offset to read the cache entry from disk.
 */
#if DETECT_OS_WINDOWS
static void *
foz_win_read_from_slot(struct foz_gen_slot *slot, const uint8_t *cache_key_160bit,
                       struct foz_db_entry *entry, size_t *size)
{
   uint64_t file_size = 0;
   if (!foz_win_filesize(slot->data_handle, &file_size))
      return NULL;

   struct foz_payload_header header;
   if (entry->offset > file_size || sizeof(header) > file_size - entry->offset)
      return NULL;

   if (foz_win_pread(slot->data_handle, entry->offset, &header, sizeof(header)) != sizeof(header))
      return NULL;

   for (int i = 0; i < 20; i++) {
      if (cache_key_160bit[i] != entry->key[i])
         return NULL;
   }

   uint32_t data_sz = header.payload_size;
   uint64_t data_off = entry->offset + sizeof(header);
   if (data_sz > file_size - data_off)
      return NULL;

   void *data = malloc(data_sz ? data_sz : 1);
   if (!data)
      return NULL;

   if (data_sz > 0 && foz_win_pread(slot->data_handle, data_off, data, data_sz) != data_sz) {
      free(data);
      return NULL;
   }

   if (util_hash_crc32(data, data_sz) != header.crc) {
      free(data);
      return NULL;
   }

   if (size)
      *size = data_sz;
   return data;
}

void *
foz_read_entry_ex(struct foz_db *foz_db, const uint8_t *cache_key_160bit,
                  size_t *size, bool *from_prev)
{
   if (from_prev)
      *from_prev = false;

   if (!foz_db || !foz_db->alive)
      return NULL;

   uint64_t hash = truncate_hash_to_64bits(cache_key_160bit);
   void *data = NULL;

   simple_mtx_lock(&foz_db->mtx);

   /* Periodically refresh foz_state on reads so a process lagging one generation
    * behind discovers a rollover even when all lookups hit its stale active slot.
    */
   int64_t now_ns = os_time_get_nano();
   if (now_ns - foz_db->last_state_check_ns >= 1000000000ll)
      foz_win_sync_state_locked(foz_db);

   struct foz_gen_slot *slot = &foz_db->active;
   struct foz_db_entry *entry = foz_win_slot_find(slot, hash);
   if (!entry) {
      foz_win_slot_update_index(slot);
      entry = foz_win_slot_find(slot, hash);
   }

   if (!entry && foz_db->prev.gen != FOZ_GEN_NONE) {
      slot = &foz_db->prev;
      entry = foz_win_slot_find(slot, hash);
      if (!entry) {
         foz_win_slot_update_index(slot);
         entry = foz_win_slot_find(slot, hash);
      }
   }

   /* If another process rolled over to a newer generation, sync local handles
    * from foz_state (using the already-open handle) and search again.
    */
   if (!entry && foz_win_sync_state_locked(foz_db)) {
      slot = &foz_db->active;
      entry = foz_win_slot_find(slot, hash);
      if (!entry && foz_db->prev.gen != FOZ_GEN_NONE) {
         slot = &foz_db->prev;
         entry = foz_win_slot_find(slot, hash);
      }
   }

   if (entry) {
      data = foz_win_read_from_slot(slot, cache_key_160bit, entry, size);
      if (data && from_prev)
         *from_prev = (slot == &foz_db->prev);
   }

   simple_mtx_unlock(&foz_db->mtx);
   return data;
}

void *
foz_read_entry(struct foz_db *foz_db, const uint8_t *cache_key_160bit,
               size_t *size)
{
   return foz_read_entry_ex(foz_db, cache_key_160bit, size, NULL);
}

bool
foz_write_entry_ex(struct foz_db *foz_db, const uint8_t *cache_key_160bit,
                   const void *blob, size_t blob_size, bool is_promotion)
{
   if (!foz_db || !foz_db->alive || !foz_handle_valid(foz_db->state_handle) || blob_size > UINT32_MAX)
      return false;

   uint64_t hash = truncate_hash_to_64bits(cache_key_160bit);

   simple_mtx_lock(&foz_db->flock_mtx);
   if (!foz_win_state_lock(foz_db->state_handle, 5000000000ll)) {
      simple_mtx_unlock(&foz_db->flock_mtx);
      return false;
   }

   simple_mtx_lock(&foz_db->mtx);

   foz_win_sync_state_locked(foz_db);

   if (!foz_handle_valid(foz_db->active.data_handle) || !foz_handle_valid(foz_db->active.idx_handle))
      goto fail;

   enum foz_idx_status idx_st = foz_win_slot_update_index(&foz_db->active);
   if (idx_st == FOZ_IDX_IO_OR_OOM_ERROR)
      goto fail;

   if (foz_win_slot_find(&foz_db->active, hash))
      goto fail;

   uint64_t saved_data_eof = 0;
   uint64_t saved_idx_eof = 0;
   if (!foz_win_filesize(foz_db->active.data_handle, &saved_data_eof) ||
       !foz_win_filesize(foz_db->active.idx_handle, &saved_idx_eof))
      goto fail;

   /* Under the exclusive foz_state lock no other writer is in flight; if a prior
    * crash left a truncated or corrupt index tail, truncate back to the last valid
    * parsed record before appending so new entries remain reachable.
    */
   if (idx_st == FOZ_IDX_TAIL_CORRUPT || saved_idx_eof > foz_db->active.idx_parsed_offset) {
      if (!foz_win_truncate(foz_db->active.idx_handle, foz_db->active.idx_parsed_offset))
         goto fail;
      saved_idx_eof = foz_db->active.idx_parsed_offset;
   }

   uint64_t entry_bytes = FOSSILIZE_BLOB_HASH_LENGTH + sizeof(struct foz_payload_header) + (uint64_t)blob_size;
   if (foz_db->max_size) {
      uint64_t gen_limit = MAX2(foz_db->max_size / 2, (uint64_t)FOZ_REF_MAGIC_SIZE);
      bool active_empty = saved_data_eof <= FOZ_REF_MAGIC_SIZE;
      bool fits_current = active_empty
                             ? (FOZ_REF_MAGIC_SIZE + entry_bytes <= foz_db->max_size)
                             : (saved_data_eof + entry_bytes <= gen_limit);
      if (!fits_current) {
         if (is_promotion)
            goto fail;
         if (FOZ_REF_MAGIC_SIZE + entry_bytes > foz_db->max_size)
            goto fail;
         if (!foz_win_rollover_locked(foz_db))
            goto fail;
         if (!foz_win_filesize(foz_db->active.data_handle, &saved_data_eof) ||
             !foz_win_filesize(foz_db->active.idx_handle, &saved_idx_eof))
            goto fail;
      }
   }

   char hash_str[BLAKE3_HEX_LEN];
   _mesa_blake3_format(hash_str, cache_key_160bit);

   struct foz_payload_header header;
   header.uncompressed_size = (uint32_t)blob_size;
   header.format = FOSSILIZE_COMPRESSION_NONE;
   header.payload_size = (uint32_t)blob_size;
   header.crc = util_hash_crc32(blob, blob_size);

   uint8_t prefix[FOSSILIZE_BLOB_HASH_LENGTH + sizeof(struct foz_payload_header)];
   memcpy(prefix, hash_str, FOSSILIZE_BLOB_HASH_LENGTH);
   memcpy(prefix + FOSSILIZE_BLOB_HASH_LENGTH, &header, sizeof(header));

   uint64_t offset = saved_data_eof + FOSSILIZE_BLOB_HASH_LENGTH;
   if (!foz_win_pwrite(foz_db->cache_path, foz_db->active.data_handle, saved_data_eof, prefix, sizeof(prefix)) ||
       (blob_size > 0 && !foz_win_pwrite(foz_db->cache_path, foz_db->active.data_handle,
                                         saved_data_eof + sizeof(prefix), blob, (uint32_t)blob_size))) {
      foz_win_truncate(foz_db->active.data_handle, saved_data_eof);
      goto fail;
   }

   struct foz_payload_header idx_header;
   idx_header.uncompressed_size = sizeof(uint64_t);
   idx_header.format = FOSSILIZE_COMPRESSION_NONE;
   idx_header.payload_size = sizeof(uint64_t);
   idx_header.crc = 0;

   uint8_t idx_rec[FOZ_INDEX_RECORD_SIZE];
   memcpy(idx_rec, hash_str, FOSSILIZE_BLOB_HASH_LENGTH);
   memcpy(idx_rec + FOSSILIZE_BLOB_HASH_LENGTH, &idx_header, sizeof(idx_header));
   memcpy(idx_rec + FOSSILIZE_BLOB_HASH_LENGTH + sizeof(idx_header), &offset, sizeof(offset));

   if (!foz_win_pwrite(foz_db->cache_path, foz_db->active.idx_handle, saved_idx_eof, idx_rec, sizeof(idx_rec))) {
      foz_win_truncate(foz_db->active.idx_handle, saved_idx_eof);
      foz_win_truncate(foz_db->active.data_handle, saved_data_eof);
      goto fail;
   }

   struct foz_db_entry *entry = ralloc(foz_db->active.mem_ctx, struct foz_db_entry);
   if (entry) {
      init_foz_db_entry(entry, hash_str, offset, 0);
      _mesa_hash_table_insert(foz_db->active.index_db, &entry->hash, entry);
      foz_db->active.idx_parsed_offset = saved_idx_eof + FOZ_INDEX_RECORD_SIZE;
   }

   simple_mtx_unlock(&foz_db->mtx);
   foz_win_state_unlock(foz_db->state_handle);
   simple_mtx_unlock(&foz_db->flock_mtx);
   return true;

fail:
   simple_mtx_unlock(&foz_db->mtx);
   foz_win_state_unlock(foz_db->state_handle);
   simple_mtx_unlock(&foz_db->flock_mtx);
   return false;
}

bool
foz_write_entry(struct foz_db *foz_db, const uint8_t *cache_key_160bit,
                const void *blob, size_t blob_size)
{
   return foz_write_entry_ex(foz_db, cache_key_160bit, blob, blob_size, false);
}

#else /* !DETECT_OS_WINDOWS */

void *
foz_read_entry(struct foz_db *foz_db, const uint8_t *cache_key_160bit,
               size_t *size)
{
   uint64_t hash = truncate_hash_to_64bits(cache_key_160bit);

   void *data = NULL;

   if (!foz_db->alive)
      return NULL;

   simple_mtx_lock(&foz_db->mtx);

   struct foz_db_entry *entry = find_foz_db_entry(foz_db, hash);
   if (!entry && foz_db->db_idx) {
      update_foz_index(foz_db, foz_db->db_idx, 0);
      entry = find_foz_db_entry(foz_db, hash);
   }
   if (!entry) {
      simple_mtx_unlock(&foz_db->mtx);
      return NULL;
   }

   uint8_t file_idx = entry->file_idx;
   if (fseek(foz_db->file[file_idx], entry->offset, SEEK_SET) < 0)
      goto fail;

   struct foz_payload_header header;
   uint32_t header_size = sizeof(header);
   if (fread(&header, 1, header_size, foz_db->file[file_idx]) !=
       header_size)
      goto fail;

   /* Check for collision using full 160bit hash for increased assurance
    * against potential collisions.
    */
   for (int i = 0; i < 20; i++) {
      if (cache_key_160bit[i] != entry->key[i])
         goto fail;
   }

   uint32_t data_sz = header.payload_size;
   data = malloc(data_sz);
   if (!data || fread(data, 1, data_sz, foz_db->file[file_idx]) != data_sz)
      goto fail;

   /* verify checksum */
   if (header.crc != 0) {
      if (util_hash_crc32(data, data_sz) != header.crc)
         goto fail;
   }

   simple_mtx_unlock(&foz_db->mtx);

   if (size)
      *size = data_sz;

   return data;

fail:
   free(data);

   /* reading db entry failed. reset the file offset */
   simple_mtx_unlock(&foz_db->mtx);

   return NULL;
}

void *
foz_read_entry_ex(struct foz_db *foz_db, const uint8_t *cache_key_160bit,
                  size_t *size, bool *from_prev)
{
   if (from_prev)
      *from_prev = false;
   return foz_read_entry(foz_db, cache_key_160bit, size);
}

/* Here we write the cache entry to disk and store its offset in the index db.
 */
bool
foz_write_entry(struct foz_db *foz_db, const uint8_t *cache_key_160bit,
                const void *blob, size_t blob_size)
{
   uint64_t hash = truncate_hash_to_64bits(cache_key_160bit);

   if (!foz_db->alive || !foz_db->file[0])
      return false;

   /* The flock is per-fd, not per thread, we do it outside of the main mutex to avoid having to
    * wait in the mutex potentially blocking reads. We use the secondary flock_mtx to stop race
    * conditions between the write threads sharing the same file descriptor. */
   simple_mtx_lock(&foz_db->flock_mtx);

   /* Wait for 1 second. This is done outside of the main mutex as I believe there is more potential
    * for file contention than mtx contention of significant length. */
   int err = lock_file_with_timeout(foz_db->file[0], 1000000000);
   if (err == -1)
      goto fail_file;

   simple_mtx_lock(&foz_db->mtx);

   update_foz_index(foz_db, foz_db->db_idx, 0);

   struct foz_db_entry *entry = find_foz_db_entry(foz_db, hash);
   if (entry) {
      simple_mtx_unlock(&foz_db->mtx);
      flock(fileno(foz_db->file[0]), LOCK_UN);
      simple_mtx_unlock(&foz_db->flock_mtx);
      return NULL;
   }

   /* Prepare db entry header and blob ready for writing */
   struct foz_payload_header header;
   header.uncompressed_size = blob_size;
   header.format = FOSSILIZE_COMPRESSION_NONE;
   header.payload_size = blob_size;
   header.crc = util_hash_crc32(blob, blob_size);

   fseek(foz_db->file[0], 0, SEEK_END);

   /* Write hash header to db */
   char hash_str[BLAKE3_HEX_LEN];
   _mesa_blake3_format(hash_str, cache_key_160bit);
   if (fwrite(hash_str, 1, FOSSILIZE_BLOB_HASH_LENGTH, foz_db->file[0]) !=
       FOSSILIZE_BLOB_HASH_LENGTH)
      goto fail;

   uint64_t offset = ftell(foz_db->file[0]);

   /* Write db entry header */
   if (fwrite(&header, 1, sizeof(header), foz_db->file[0]) != sizeof(header))
      goto fail;

   /* Now write the db entry blob */
   if (fwrite(blob, 1, blob_size, foz_db->file[0]) != blob_size)
      goto fail;

   /* Flush everything to file to reduce chance of cache corruption */
   fflush(foz_db->file[0]);

   /* Write hash header to index db */
   if (fwrite(hash_str, 1, FOSSILIZE_BLOB_HASH_LENGTH, foz_db->db_idx) !=
       FOSSILIZE_BLOB_HASH_LENGTH)
      goto fail;

   header.uncompressed_size = sizeof(uint64_t);
   header.format = FOSSILIZE_COMPRESSION_NONE;
   header.payload_size = sizeof(uint64_t);
   header.crc = 0;

   if (fwrite(&header, 1, sizeof(header), foz_db->db_idx) !=
       sizeof(header))
      goto fail;

   if (fwrite(&offset, 1, sizeof(uint64_t), foz_db->db_idx) !=
       sizeof(uint64_t))
      goto fail;

   /* Flush everything to file to reduce chance of cache corruption */
   fflush(foz_db->db_idx);

   entry = ralloc(foz_db->mem_ctx, struct foz_db_entry);
   init_foz_db_entry(entry, hash_str, offset, 0);
   _mesa_hash_table_insert(foz_db->index_db, &entry->hash, entry);

   simple_mtx_unlock(&foz_db->mtx);
   flock(fileno(foz_db->file[0]), LOCK_UN);
   simple_mtx_unlock(&foz_db->flock_mtx);

   return true;

fail:
   simple_mtx_unlock(&foz_db->mtx);
fail_file:
   flock(fileno(foz_db->file[0]), LOCK_UN);
   simple_mtx_unlock(&foz_db->flock_mtx);
   return false;
}

bool
foz_write_entry_ex(struct foz_db *foz_db, const uint8_t *cache_key_160bit,
                   const void *blob, size_t blob_size, bool is_promotion)
{
   (void)is_promotion;
   return foz_write_entry(foz_db, cache_key_160bit, blob, blob_size);
}
#endif /* DETECT_OS_WINDOWS */
#else

struct foz_db *
foz_open(const char *cache_path, uint64_t max_size)
{
   fprintf(stderr, "Warning: Mesa single file cache selected but Mesa wasn't "
           "built with single cache file support. Shader cache will be disabled"
           "!\n");
   return NULL;
}

void
foz_close(struct foz_db *foz_db)
{
}

void *
foz_read_entry(struct foz_db *foz_db, const uint8_t *cache_key_160bit,
               size_t *size)
{
   return NULL;
}

void *
foz_read_entry_ex(struct foz_db *foz_db, const uint8_t *cache_key_160bit,
                  size_t *size, bool *from_prev)
{
   if (from_prev)
      *from_prev = false;
   return NULL;
}

bool
foz_write_entry(struct foz_db *foz_db, const uint8_t *cache_key_160bit,
                const void *blob, size_t size)
{
   return false;
}

bool
foz_write_entry_ex(struct foz_db *foz_db, const uint8_t *cache_key_160bit,
                   const void *blob, size_t size, bool is_promotion)
{
   (void)is_promotion;
   return false;
}

#endif
