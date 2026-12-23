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

/* amdgpu-wddm BD-216: the Windows port of the single-file cache.
 *
 * The multi-file cache opens one file for each entry it reads or writes, and on Windows the real-time scanner of
 * an antivirus product (Microsoft Defender's WdFilter) scans the file at each of those opens: about 7 ms each on the
 * BC-250, where a CS2 start opened thousands of them inside pipeline compiles. This database is two files that a
 * process opens once and then reads and appends to through the open handles.
 *
 * - Paths are UTF-8, as elsewhere in Mesa, and are widened for the file system: a profile path need not fit the
 *   ANSI code page.
 * - ftell() and fseek() take a 32-bit long on Windows; the offsets below are 64-bit.
 * - flock() is an exclusive byte-range lock of one byte far past the end of the data file. A range lock on
 *   Windows is mandatory, not advisory, so a lock inside the file would refuse the reads of other processes; past
 *   the end it guards nothing but itself. Like flock(), it excludes another handle of the same process too.
 * - The upstream format has no eviction. Here the database has a size bound (foz_db::max_size): foz_write_entry()
 *   adds nothing past it and leaves a marker file at the first refusal, and the first open of a process empties a
 *   full database while no other process has it open.
 */
#define ftell(f) _ftelli64(f)
#define fseek(f, offset, whence) _fseeki64(f, offset, whence)

#define LOCK_EX 2
#define LOCK_NB 4
#define LOCK_UN 8

/* 2^62: no database gets there, and NTFS allows a lock past the end of a file. */
#define FOZ_LOCK_OFFSET_HIGH 0x40000000u

static int
flock(int fd, int op)
{
   HANDLE handle = (HANDLE)_get_osfhandle(fd);
   OVERLAPPED range = { .Offset = 0, .OffsetHigh = FOZ_LOCK_OFFSET_HIGH };

   if (handle == INVALID_HANDLE_VALUE) {
      errno = EBADF;
      return -1;
   }

   if (op & LOCK_UN) {
      /* As flock(), unlocking a lock this handle does not hold is not an error the callers act on */
      return UnlockFileEx(handle, 0, 1, 0, &range) ? 0 : -1;
   }

   DWORD flags = LOCKFILE_EXCLUSIVE_LOCK | ((op & LOCK_NB) ? LOCKFILE_FAIL_IMMEDIATELY : 0);
   if (LockFileEx(handle, flags, 0, 1, 0, &range))
      return 0;

   errno = GetLastError() == ERROR_LOCK_VIOLATION ? EAGAIN : EIO;
   return -1;
}

static wchar_t *
foz_wide_path(const char *path)
{
   int len = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, path, -1, NULL, 0);
   if (len <= 0)
      return NULL;

   wchar_t *wpath = malloc(len * sizeof(wchar_t));
   if (wpath && !MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, path, -1, wpath, len)) {
      free(wpath);
      return NULL;
   }

   return wpath;
}

/* fopen() of a UTF-8 path. Another process's foz_reset_if_full() holds the files without sharing for a moment:
 * a sharing violation is retried for up to 100 ms. */
static FILE *
foz_fopen(const char *path, const char *mode)
{
   wchar_t wmode[8];
   size_t i;

   for (i = 0; mode[i] && i < ARRAY_SIZE(wmode) - 1; i++)
      wmode[i] = mode[i];
   wmode[i] = L'\0';

   wchar_t *wpath = foz_wide_path(path);
   if (!wpath)
      return NULL;

   FILE *file = NULL;
   int64_t deadline = os_time_get_nano() + 100 * 1000000ll;

   for (;;) {
      file = _wfsopen(wpath, wmode, _SH_DENYNO);
      if (file || errno != EACCES || os_time_get_nano() >= deadline)
         break;
      Sleep(1);
   }

   free(wpath);
   return file;
}

static bool
foz_truncate_handle(HANDLE handle)
{
   LARGE_INTEGER zero = { 0 };
   return SetFilePointerEx(handle, zero, NULL, FILE_BEGIN) && SetEndOfFile(handle);
}

/* The marker of a full database: an empty file next to the data file, made when foz_write_entry() refuses an entry
 * for the size bound. The data file of a full database is smaller than the bound by less than one entry, so its size
 * alone does not tell a full database from one that still takes entries. */
static wchar_t *
foz_full_marker_path(const char *filename)
{
   char *marker = NULL;
   if (asprintf(&marker, "%s.full", filename) == -1)
      return NULL;

   wchar_t *wmarker = foz_wide_path(marker);
   free(marker);
   return wmarker;
}

static void
foz_mark_full(const char *cache_path)
{
   char *filename = NULL;
   if (asprintf(&filename, "%s/foz_cache.foz", cache_path) == -1)
      return;

   wchar_t *wmarker = foz_full_marker_path(filename);
   free(filename);
   if (!wmarker)
      return;

   HANDLE marker = CreateFileW(wmarker, GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, NULL,
                               OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, NULL);
   if (marker != INVALID_HANDLE_VALUE)
      CloseHandle(marker);
   free(wmarker);
}

/* Empties the database at the two paths if it is full (its marker, or a data file at max_size) and no other process
 * has either file open: both opens here share nothing, so they fail while any other handle is open. The index goes
 * first and the marker last; a process stopped between the steps leaves an empty index beside a full data file, or
 * an empty database with its marker, and the next start empties it again. A database that is still in use stays as
 * it is, and foz_write_entry() adds nothing to it. */
static void
foz_reset_if_full(const char *filename, const char *idx_filename, uint64_t max_size)
{
   WIN32_FILE_ATTRIBUTE_DATA attributes;
   wchar_t *wdata = foz_wide_path(filename);
   wchar_t *widx = foz_wide_path(idx_filename);
   wchar_t *wmarker = foz_full_marker_path(filename);
   HANDLE data = INVALID_HANDLE_VALUE, idx = INVALID_HANDLE_VALUE;

   if (!max_size || !wdata || !widx || !wmarker ||
       !GetFileAttributesExW(wdata, GetFileExInfoStandard, &attributes))
      goto done;

   uint64_t size = ((uint64_t)attributes.nFileSizeHigh << 32) | attributes.nFileSizeLow;
   if (size < max_size && GetFileAttributesW(wmarker) == INVALID_FILE_ATTRIBUTES)
      goto done;

   data = CreateFileW(wdata, GENERIC_READ | GENERIC_WRITE, 0, NULL, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
   if (data == INVALID_HANDLE_VALUE)
      goto done;

   idx = CreateFileW(widx, GENERIC_READ | GENERIC_WRITE, 0, NULL, OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, NULL);
   if (idx == INVALID_HANDLE_VALUE)
      goto done;

   if (foz_truncate_handle(idx) && foz_truncate_handle(data))
      DeleteFileW(wmarker);

done:
   if (idx != INVALID_HANDLE_VALUE)
      CloseHandle(idx);
   if (data != INVALID_HANDLE_VALUE)
      CloseHandle(data);
   free(wmarker);
   free(widx);
   free(wdata);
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

static struct foz_db_entry *
find_foz_db_entry(struct foz_db *foz_db, uint64_t hash)
{
   struct hash_entry *found = _mesa_hash_table_search(foz_db->index_db, &hash);
   return found ? found->data : NULL;
}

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

#if DETECT_OS_WINDOWS
      foz_reset_if_full(filename, idx_filename, foz_db->max_size);
#endif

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

   /* The database can outlive the cache whose open created it: it keeps its own copies of the strings. */
   if (foz_db->mem_ctx) {
      foz_db->index_db = _mesa_hash_table_create(foz_db->mem_ctx, _mesa_hash_u64, _mesa_key_u64_equal);
      foz_db->cache_path = ralloc_strdup(foz_db->mem_ctx, cache_path);
      foz_db->ro_dbs = ro_dbs ? ralloc_strdup(foz_db->mem_ctx, ro_dbs) : NULL;
      foz_db->dbs_list = dbs_list ? ralloc_strdup(foz_db->mem_ctx, dbs_list) : NULL;
   }

   if (!foz_db->index_db || !foz_db->cache_path || (ro_dbs && !foz_db->ro_dbs) ||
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
#if defined(FOZ_DB_UTIL_DYNAMIC_LIST) && defined(AMDGPU_WDDM_LAB_FLAVOUR)
   dbs_list = os_get_option("MESA_DISK_CACHE_READ_ONLY_FOZ_DBS_DYNAMIC_LIST");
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
   if (fread(data, 1, data_sz, foz_db->file[file_idx]) != data_sz)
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

#if DETECT_OS_WINDOWS
   /* amdgpu-wddm BD-216: the size bound (foz_reset_if_full empties the database at a later start) */
   if (foz_db->max_size &&
       (uint64_t)ftell(foz_db->file[0]) + FOSSILIZE_BLOB_HASH_LENGTH + sizeof(header) + blob_size >
          foz_db->max_size) {
      if (foz_db->writes_refused_full++ == 0) {
         foz_mark_full(foz_db->cache_path);
         mesa_logw("shader cache %s is full (%" PRIu64 " bytes): no new entries until a start empties it",
                   foz_db->cache_path, foz_db->max_size);
      }
      goto fail;
   }
#endif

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
   return false;
}

bool
foz_write_entry(struct foz_db *foz_db, const uint8_t *cache_key_160bit,
                const void *blob, size_t size)
{
   return false;
}

#endif
