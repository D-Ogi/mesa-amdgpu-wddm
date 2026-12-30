// Copyright (c) 2026 D-Ogi
/* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
 *
 * Tests of the Windows implementation of the disk cache (disk_cache_os.c and
 * the single-file port in fossilize_db.c), for what cache_test.cpp does not
 * reach there or reaches only within one process.
 *
 * The multi-file cache (the lab flavour's choice under
 * MESA_DISK_CACHE_MULTI_FILE=true, which the CacheWin32 fixture sets):
 *
 * - two cache instances share entries and the size in the index;
 * - the size in the index equals the entries on the disk after writes,
 *   removals and evictions, and eviction holds the cache to
 *   MESA_SHADER_CACHE_MAX_SIZE;
 * - several processes put the same entries at once: each entry is written
 *   once, reads back whole and is counted once, and no temporary file stays;
 * - the temporary file of an entry is its write lock while a writer holds it,
 *   and no lock once the writer is gone;
 * - an entry that does not read back is deleted, so the next put writes it;
 * - a directory without write access leaves the cache off;
 * - a cache directory whose name the ANSI code page cannot hold;
 * - the default directory: %LOCALAPPDATA% for a user account only;
 * - the module identity: one for copies of a build, another for a rebuild,
 *   and the loaded build's own when the file at its path is replaced;
 * - the writer threads run at the lowest priority.
 *
 * The single-file cache, the type the driver chooses itself (amdgpu-wddm
 * BD-216, CacheWin32SingleFile):
 *
 * - it is the type without a variable, in mesa_shader_cache_sf/<gpu name>,
 *   also in a directory whose name the ANSI code page cannot hold;
 * - a cache of the database type, such as a driver's custom cache, is a
 *   single-file cache in its own directory;
 * - any number of puts and gets opens its two files once per instance, where
 *   the multi-file cache opens files for each entry: an antivirus product's
 *   real-time scanner scans a file at each open;
 * - several processes put the same entries at once into a database that
 *   another process holds open: each entry is written once, and the open
 *   instance reads them all;
 * - threads of one instance put and get at once;
 * - the size bound: no entry past MESA_SHADER_CACHE_MAX_SIZE, and a full
 *   database emptied at the next start when no other instance has it open;
 * - an index of many records opens without an allocation for each record,
 *   and a lookup that misses reads the records that others added since;
 * - after the part of a record that a killed writer left, a lookup that
 *   misses reads one record and allocates nothing, and an index with more
 *   records than one allocation can count is refused;
 * - the caches of one directory in a process share one database, also when
 *   threads open and close them at the same time.
 *
 * Every test works in a directory of its own under the current directory.
 */

#include <gtest/gtest.h>

#include <windows.h>
#include <aclapi.h>
#include <sddl.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cwctype>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "util/crc32.h"
#include "util/disk_cache.h"
#include "util/disk_cache_os.h"
#include "util/mesa-blake3.h"
#include "util/os_misc.h"

namespace fs = std::filesystem;

namespace {

const char *const gpu_name = "win32_test";
const char *const driver_id = "make_check";

void
set_env(const wchar_t *name, const std::wstring &value)
{
   SetEnvironmentVariableW(name, value.c_str());
}

void
unset_env(const wchar_t *name)
{
   SetEnvironmentVariableW(name, NULL);
}

std::wstring
get_env(const wchar_t *name)
{
   std::vector<wchar_t> buf(32768);
   DWORD len = GetEnvironmentVariableW(name, buf.data(), (DWORD)buf.size());
   return len && len < buf.size() ? std::wstring(buf.data(), len) : std::wstring();
}

/* Incompressible data, the same for the same seed in every process. */
std::vector<uint8_t>
make_data(uint32_t seed, size_t size)
{
   std::vector<uint8_t> data(size);
   uint32_t x = seed * 2654435761u + 1;
   for (uint8_t &byte : data) {
      x ^= x << 13;
      x ^= x >> 17;
      x ^= x << 5;
      byte = x >> 24;
   }
   return data;
}

void
put(struct disk_cache *cache, const std::vector<uint8_t> &data, cache_key key)
{
   disk_cache_compute_key(cache, data.data(), data.size(), key);
   disk_cache_put(cache, key, data.data(), data.size(), NULL);
}

::testing::AssertionResult
holds(struct disk_cache *cache, const cache_key key, const std::vector<uint8_t> &data)
{
   size_t size = 0;
   void *result = disk_cache_get(cache, key, &size);
   if (!result)
      return ::testing::AssertionFailure() << "entry missing";

   bool same = size == data.size() && memcmp(result, data.data(), size) == 0;
   free(result);
   if (!same)
      return ::testing::AssertionFailure() << "entry differs (" << size << " bytes)";

   return ::testing::AssertionSuccess();
}

/* The size the index counts for an entry file of this length. */
uint64_t
counted_size(uint64_t length)
{
   return (length + 4095) & ~(uint64_t)4095;
}

struct dir_stats {
   unsigned entries = 0;
   unsigned tmp_files = 0;
   uint64_t size = 0;
};

dir_stats
scan(const fs::path &cache_dir)
{
   dir_stats stats;
   std::error_code ec;
   for (const fs::directory_entry &sub : fs::directory_iterator(cache_dir, ec)) {
      if (!sub.is_directory(ec) || sub.path().filename().wstring().size() != 2)
         continue;

      for (const fs::directory_entry &file : fs::directory_iterator(sub.path(), ec)) {
         if (file.path().extension() == L".tmp") {
            stats.tmp_files++;
         } else {
            stats.entries++;
            stats.size += counted_size(file.file_size(ec));
         }
      }
   }
   return stats;
}

fs::path
entry_path(struct disk_cache *cache, const cache_key key)
{
   char *filename = disk_cache_get_cache_filename(cache, key);
   fs::path path = filename ? fs::u8path(filename) : fs::path();
   free(filename);
   return path;
}

std::wstring
current_user_sid()
{
   union {
      TOKEN_USER user;
      uint8_t data[sizeof(TOKEN_USER) + SECURITY_MAX_SID_SIZE];
   } info;
   DWORD size;
   wchar_t *sid = NULL;
   if (!GetTokenInformation(GetCurrentProcessToken(), TokenUser, &info, sizeof(info), &size) ||
       !ConvertSidToStringSidW(info.user.User.Sid, &sid))
      return std::wstring();

   std::wstring result(sid);
   LocalFree(sid);
   return result;
}

/* Gives the directory, and through inheritance everything in it, a protected
 * DACL that grants the current user these rights and nobody anything else.
 */
bool
set_dacl(const fs::path &path, const wchar_t *rights)
{
   std::wstring sddl = std::wstring(L"D:P(A;OICI;") + rights + L";;;" + current_user_sid() + L")";
   PSECURITY_DESCRIPTOR sd = NULL;
   if (!ConvertStringSecurityDescriptorToSecurityDescriptorW(sddl.c_str(), SDDL_REVISION_1, &sd, NULL))
      return false;

   BOOL present = FALSE, defaulted = FALSE;
   PACL dacl = NULL;
   DWORD err = ERROR_INVALID_SECURITY_DESCR;
   if (GetSecurityDescriptorDacl(sd, &present, &dacl, &defaulted) && present) {
      err = SetNamedSecurityInfoW((LPWSTR)path.c_str(), SE_FILE_OBJECT,
                                  DACL_SECURITY_INFORMATION | PROTECTED_DACL_SECURITY_INFORMATION,
                                  NULL, NULL, dacl, NULL);
   }
   LocalFree(sd);
   return err == ERROR_SUCCESS;
}

class CacheWin32 : public ::testing::Test {
protected:
   fs::path dir;

   void SetUp() override
   {
      dir = fs::current_path() / "cache-win32-tmp" /
            ::testing::UnitTest::GetInstance()->current_test_info()->name();
      std::error_code ec;
      fs::remove_all(dir, ec);
      fs::create_directories(dir, ec);
      ASSERT_FALSE(ec) << dir << ": " << ec.message();

      for (const char *name : { "MESA_SHADER_CACHE_DISABLE", "MESA_SHADER_CACHE_MAX_SIZE",
                                "MESA_DISK_CACHE_SINGLE_FILE", "MESA_DISK_CACHE_DATABASE",
                                "MESA_DISK_CACHE_MULTI_FILE", "MESA_DISK_CACHE_COMBINE_RW_WITH_RO_FOZ",
                                "MESA_GLSL_CACHE_DIR", "XDG_CACHE_HOME" })
         os_unset_option(name);
      set_env(L"MESA_SHADER_CACHE_DIR", dir.wstring());
      /* The driver chooses the single-file cache; these tests are of the
       * multi-file one, which the lab flavour gives on this variable.
       */
      os_set_option("MESA_DISK_CACHE_MULTI_FILE", "true", true);
   }

   void TearDown() override
   {
      os_unset_option("MESA_SHADER_CACHE_DIR");
      os_unset_option("MESA_DISK_CACHE_MULTI_FILE");
      if (!HasFailure()) {
         std::error_code ec;
         fs::remove_all(dir, ec);
      }
   }

   fs::path cache_dir() const
   {
      return dir / CACHE_DIR_NAME;
   }
};

/* The single-file cache: the type without MESA_DISK_CACHE_MULTI_FILE. */
class CacheWin32SingleFile : public CacheWin32 {
protected:
   void SetUp() override
   {
      CacheWin32::SetUp();
      os_unset_option("MESA_DISK_CACHE_MULTI_FILE");
   }

   fs::path sf_dir(const char *name = gpu_name) const
   {
      return dir / CACHE_DIR_NAME_SF / name;
   }
};

/* The size of a single-file database's files: the magic and version at the
 * start, and for each entry its hash in hex, a payload header and, in the
 * index, the entry's offset (fossilize_db.c).
 */
const uint64_t foz_magic_size = 16;
const uint64_t foz_index_record_size = FOSSILIZE_BLOB_HASH_LENGTH + sizeof(struct foz_payload_header) + 8;

uint64_t
size_on_disk(const fs::path &path)
{
   std::error_code ec;
   uint64_t size = fs::file_size(path, ec);
   return ec ? 0 : size;
}

/* Counts the files this process opens under one directory: the CreateFileW
 * and CreateFile2 calls of this executable for a path there. Mesa's util
 * library and the static CRT are linked into the executable, so their calls go
 * through its import address table, which the counter patches once.
 */
namespace open_counter {

std::atomic<unsigned> opens { 0 };
std::mutex dir_mutex;
std::wstring dir; /* lower case, with backslashes */
std::vector<std::wstring> first_paths; /* the first opens, for a failure message */

decltype(&CreateFileW) real_create_file_w;
decltype(&CreateFile2) real_create_file_2;

std::wstring
normalized(std::wstring path)
{
   for (wchar_t &c : path)
      c = c == L'/' ? L'\\' : (wchar_t)std::towlower(c);
   return path;
}

void
count(const wchar_t *name)
{
   if (!name)
      return;

   std::lock_guard<std::mutex> lock(dir_mutex);
   if (!dir.empty() && normalized(name).find(dir) != std::wstring::npos) {
      if (opens++ < 8)
         first_paths.push_back(name);
   }
}

/* The first opens since start(), one per line. */
std::string
paths()
{
   std::lock_guard<std::mutex> lock(dir_mutex);
   std::string text;
   for (const std::wstring &path : first_paths)
      text += fs::path(path).u8string() + "\n";
   return text;
}

HANDLE WINAPI
create_file_w(LPCWSTR name, DWORD access, DWORD share, LPSECURITY_ATTRIBUTES security, DWORD disposition,
              DWORD flags, HANDLE template_file)
{
   count(name);
   return real_create_file_w(name, access, share, security, disposition, flags, template_file);
}

HANDLE WINAPI
create_file_2(LPCWSTR name, DWORD access, DWORD share, DWORD disposition,
              LPCREATEFILE2_EXTENDED_PARAMETERS parameters)
{
   count(name);
   return real_create_file_2(name, access, share, disposition, parameters);
}

/* Points each import of this executable that resolves to one of targets at
 * hook. Returns the number of import slots changed.
 */
unsigned
patch(const std::vector<void *> &targets, void *hook)
{
   uint8_t *base = (uint8_t *)GetModuleHandleW(NULL);
   const IMAGE_NT_HEADERS *nt = (const IMAGE_NT_HEADERS *)(base + ((const IMAGE_DOS_HEADER *)base)->e_lfanew);
   const IMAGE_DATA_DIRECTORY &imports = nt->OptionalHeader.DataDirectory[IMAGE_DIRECTORY_ENTRY_IMPORT];
   if (!imports.VirtualAddress)
      return 0;

   unsigned patched = 0;
   for (const IMAGE_IMPORT_DESCRIPTOR *module = (const IMAGE_IMPORT_DESCRIPTOR *)(base + imports.VirtualAddress);
        module->Name; module++) {
      for (IMAGE_THUNK_DATA *slot = (IMAGE_THUNK_DATA *)(base + module->FirstThunk); slot->u1.Function; slot++) {
         if (std::find(targets.begin(), targets.end(), (void *)slot->u1.Function) == targets.end())
            continue;

         DWORD protection;
         if (!VirtualProtect(&slot->u1.Function, sizeof(slot->u1.Function), PAGE_READWRITE, &protection))
            continue;
         slot->u1.Function = (ULONG_PTR)hook;
         VirtualProtect(&slot->u1.Function, sizeof(slot->u1.Function), protection, &protection);
         patched++;
      }
   }
   return patched;
}

/* Returns false if no import was found, so that the counter would see nothing. */
bool
install()
{
   static std::once_flag once;
   static bool installed = false;

   std::call_once(once, [] {
      std::vector<void *> create_file_w_targets, create_file_2_targets;
      for (const wchar_t *module : { L"kernel32.dll", L"kernelbase.dll" }) {
         HMODULE handle = GetModuleHandleW(module);
         if (!handle)
            continue;
         create_file_w_targets.push_back((void *)GetProcAddress(handle, "CreateFileW"));
         create_file_2_targets.push_back((void *)GetProcAddress(handle, "CreateFile2"));
      }
      real_create_file_w = (decltype(&CreateFileW))create_file_w_targets.front();
      real_create_file_2 = (decltype(&CreateFile2))create_file_2_targets.front();

      unsigned patched = patch(create_file_w_targets, (void *)create_file_w);
      patched += patch(create_file_2_targets, (void *)create_file_2);
      installed = patched > 0;
   });
   return installed;
}

/* Counts from zero the opens under path. */
void
start(const fs::path &path)
{
   std::lock_guard<std::mutex> lock(dir_mutex);
   dir = normalized(fs::absolute(path).wstring());
   opens = 0;
   first_paths.clear();
}

unsigned
stop()
{
   std::lock_guard<std::mutex> lock(dir_mutex);
   dir.clear();
   return opens.load();
}

} /* namespace open_counter */

/* Counts the heap bytes that this process asks for and the file bytes that it reads between start() and stop(): the
 * HeapAlloc, HeapReAlloc and ReadFile calls of this executable, which malloc(), realloc() and fread() of the static
 * CRT make (see open_counter). Calls of every thread count.
 */
namespace work_counter {

std::atomic<bool> counting { false };
std::atomic<uint64_t> heap_bytes { 0 }, read_bytes { 0 };

decltype(&HeapAlloc) real_heap_alloc;
decltype(&HeapReAlloc) real_heap_re_alloc;
decltype(&ReadFile) real_read_file;

LPVOID WINAPI
heap_alloc(HANDLE heap, DWORD flags, SIZE_T bytes)
{
   if (counting)
      heap_bytes += bytes;
   return real_heap_alloc(heap, flags, bytes);
}

LPVOID WINAPI
heap_re_alloc(HANDLE heap, DWORD flags, LPVOID memory, SIZE_T bytes)
{
   if (counting)
      heap_bytes += bytes;
   return real_heap_re_alloc(heap, flags, memory, bytes);
}

BOOL WINAPI
read_file(HANDLE file, LPVOID buffer, DWORD bytes, LPDWORD bytes_read, LPOVERLAPPED overlapped)
{
   BOOL ok = real_read_file(file, buffer, bytes, bytes_read, overlapped);
   if (counting && ok && bytes_read)
      read_bytes += *bytes_read;
   return ok;
}

/* Returns false unless all three imports were found. */
bool
install()
{
   static std::once_flag once;
   static bool installed = false;

   std::call_once(once, [] {
      std::vector<void *> heap_alloc_targets, heap_re_alloc_targets, read_file_targets;
      for (const wchar_t *module : { L"kernel32.dll", L"kernelbase.dll" }) {
         HMODULE handle = GetModuleHandleW(module);
         if (!handle)
            continue;
         heap_alloc_targets.push_back((void *)GetProcAddress(handle, "HeapAlloc"));
         heap_re_alloc_targets.push_back((void *)GetProcAddress(handle, "HeapReAlloc"));
         read_file_targets.push_back((void *)GetProcAddress(handle, "ReadFile"));
      }
      real_heap_alloc = (decltype(&HeapAlloc))heap_alloc_targets.front();
      real_heap_re_alloc = (decltype(&HeapReAlloc))heap_re_alloc_targets.front();
      real_read_file = (decltype(&ReadFile))read_file_targets.front();

      installed = open_counter::patch(heap_alloc_targets, (void *)heap_alloc) > 0 &&
                  open_counter::patch(heap_re_alloc_targets, (void *)heap_re_alloc) > 0 &&
                  open_counter::patch(read_file_targets, (void *)read_file) > 0;
   });
   return installed;
}

void
start()
{
   heap_bytes = 0;
   read_bytes = 0;
   counting = true;
}

void
stop()
{
   counting = false;
}

} /* namespace work_counter */

const unsigned num_shared = 200;
const unsigned num_unique = 50;

std::vector<uint8_t>
shared_data(unsigned i)
{
   return make_data(0x5000 + i, 1000 + (i * 37) % 7000);
}

std::vector<uint8_t>
unique_data(unsigned child, unsigned i)
{
   return make_data(0x10000 * (child + 1) + i, 1000 + (i * 53) % 7000);
}

/* A module's identity, as RADV hashes it into its cache UUID. */
std::array<uint8_t, BLAKE3_OUT_LEN>
identity_of(const void *address)
{
   blake3_hasher hasher;
   _mesa_blake3_init(&hasher);
   EXPECT_TRUE(disk_cache_get_function_identifier((void *)address, &hasher));

   std::array<uint8_t, BLAKE3_OUT_LEN> id;
   _mesa_blake3_final(&hasher, id.data());
   return id;
}

/* Copies a PE file and changes in the copy what a rebuild changes: the link
 * time stamp, or the GUID of the PDB it names.
 */
bool
copy_as_rebuilt(const fs::path &from, const fs::path &to, bool pdb_guid)
{
   std::ifstream in(from, std::ios::binary);
   std::vector<char> image((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
   if (image.size() < sizeof(IMAGE_DOS_HEADER))
      return false;

   IMAGE_DOS_HEADER dos;
   memcpy(&dos, image.data(), sizeof(dos));
   IMAGE_NT_HEADERS nt;
   if ((size_t)dos.e_lfanew + sizeof(nt) > image.size())
      return false;
   memcpy(&nt, image.data() + dos.e_lfanew, sizeof(nt));

   if (!pdb_guid) {
      image[dos.e_lfanew + offsetof(IMAGE_NT_HEADERS, FileHeader.TimeDateStamp)] ^= 1;
   } else {
      /* The debug directory's RVA, to a file offset through the section table. */
      const IMAGE_DATA_DIRECTORY &debug = nt.OptionalHeader.DataDirectory[IMAGE_DIRECTORY_ENTRY_DEBUG];
      size_t sections = dos.e_lfanew + offsetof(IMAGE_NT_HEADERS, OptionalHeader) +
                        nt.FileHeader.SizeOfOptionalHeader;
      size_t debug_offset = 0;
      for (unsigned i = 0; i < nt.FileHeader.NumberOfSections; i++) {
         IMAGE_SECTION_HEADER section;
         memcpy(&section, image.data() + sections + i * sizeof(section), sizeof(section));
         if (debug.VirtualAddress >= section.VirtualAddress &&
             debug.VirtualAddress < section.VirtualAddress + section.SizeOfRawData)
            debug_offset = debug.VirtualAddress - section.VirtualAddress + section.PointerToRawData;
      }

      bool patched = false;
      for (unsigned i = 0; debug_offset && i < debug.Size / sizeof(IMAGE_DEBUG_DIRECTORY); i++) {
         IMAGE_DEBUG_DIRECTORY entry;
         memcpy(&entry, image.data() + debug_offset + i * sizeof(entry), sizeof(entry));
         if (entry.Type == IMAGE_DEBUG_TYPE_CODEVIEW &&
             memcmp(image.data() + entry.PointerToRawData, "RSDS", 4) == 0) {
            image[entry.PointerToRawData + 4] ^= 1;
            patched = true;
         }
      }
      if (!patched)
         return false;
   }

   std::ofstream out(to, std::ios::binary | std::ios::trunc);
   out.write(image.data(), image.size());
   return out.good();
}

/* The single-file database of a cache. */
struct foz_db *
foz_of(struct disk_cache *cache)
{
   return cache->foz_db;
}

/* The blocks of the process heap, which the C runtime's malloc() uses, that are in use now. */
unsigned
heap_busy_blocks()
{
   HANDLE heap = GetProcessHeap();
   PROCESS_HEAP_ENTRY entry = {};
   unsigned busy = 0;
   HeapLock(heap);
   while (HeapWalk(heap, &entry)) {
      if (entry.wFlags & PROCESS_HEAP_ENTRY_BUSY)
         busy++;
   }
   HeapUnlock(heap);
   return busy;
}

/* Whether no handle has the file open: the open shares nothing, so it fails while another handle is open. */
bool
nobody_has_open(const fs::path &file)
{
   HANDLE handle = CreateFileW(file.c_str(), GENERIC_READ | GENERIC_WRITE, 0, NULL, OPEN_EXISTING,
                               FILE_ATTRIBUTE_NORMAL, NULL);
   if (handle == INVALID_HANDLE_VALUE)
      return false;
   CloseHandle(handle);
   return true;
}

/* Entries of a single-file database written the way foz_write_entry() writes them, without a cache in between: the
 * test of the index load needs more entries than the cache's writer thread puts in a test's time. Entry i has a
 * key whose first 64 bits are distinct for each i, and a payload that names i.
 */
namespace foz_file {

typedef std::array<uint8_t, FOSSILIZE_BLOB_HASH_LENGTH / 2> key;

const uint8_t magic[16] = { 0x81, 'F', 'O', 'S', 'S', 'I', 'L', 'I', 'Z', 'E', 'D', 'B', 0, 0, 0,
                            FOSSILIZE_FORMAT_VERSION };

uint64_t
mix(uint64_t x)
{
   /* A bijection (the splitmix64 finalizer). */
   x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
   x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
   return x ^ (x >> 31);
}

key
key_of(uint64_t i)
{
   key k;
   uint64_t words[3] = { mix(i), mix(i + 0x100000000ull), mix(i + 0x200000000ull) };
   for (unsigned b = 0; b < k.size(); b++)
      k[b] = (uint8_t)(words[b / 8] >> (56 - 8 * (b % 8)));
   return k;
}

std::array<uint64_t, 2>
payload_of(uint64_t i)
{
   return { i, ~i };
}

std::string
hex_of(const key &k)
{
   static const char digits[] = "0123456789abcdef";
   std::string hex;
   for (uint8_t byte : k) {
      hex += digits[byte >> 4];
      hex += digits[byte & 0xf];
   }
   return hex;
}

/* The index record of an entry whose payload header is at offset in the data file. */
std::string
index_record(const key &k, uint64_t offset, uint32_t payload_size = sizeof(uint64_t))
{
   struct foz_payload_header header = { payload_size, FOSSILIZE_COMPRESSION_NONE, 0, payload_size };
   std::string record = hex_of(k);
   record.append((const char *)&header, sizeof(header));
   record.append((const char *)&offset, sizeof(offset));
   return record;
}

/* Appends entries first .. first + count - 1 to the data file and their records to the index (in one write, or in
 * the pieces of index_bytes when it is given); makes the files with their magic if they do not exist.
 */
void
append(const fs::path &dir, uint64_t first, uint64_t count, std::string *index_bytes = nullptr,
       const char *prefix = "foz_g1")
{
   fs::path data_path = dir / (std::string(prefix) + ".foz");
   fs::path index_path = dir / (std::string(prefix) + "_idx.foz");
   std::error_code ec;
   bool exists = fs::exists(data_path, ec);
   uint64_t offset = exists ? fs::file_size(data_path, ec) : 0;

   std::string data, index;
   if (!exists) {
      data.append((const char *)magic, sizeof(magic));
      index.append((const char *)magic, sizeof(magic));
      offset = sizeof(magic);
   }
   for (uint64_t i = first; i < first + count; i++) {
      std::array<uint64_t, 2> payload = payload_of(i);
      struct foz_payload_header header = { sizeof(payload), FOSSILIZE_COMPRESSION_NONE,
                                           util_hash_crc32(payload.data(), sizeof(payload)), sizeof(payload) };
      std::string hex = hex_of(key_of(i));
      data += hex;
      offset += hex.size();
      index += index_record(key_of(i), offset);
      data.append((const char *)&header, sizeof(header));
      data.append((const char *)payload.data(), sizeof(payload));
      offset += sizeof(header) + sizeof(payload);
   }

   std::ofstream(data_path, std::ios::binary | std::ios::app).write(data.data(), data.size());
   if (index_bytes)
      *index_bytes = index;
   else
      std::ofstream(index_path, std::ios::binary | std::ios::app).write(index.data(), index.size());
}

void
append_index_bytes(const fs::path &dir, const std::string &bytes, const char *prefix = "foz_g1")
{
   std::ofstream(dir / (std::string(prefix) + "_idx.foz"), std::ios::binary | std::ios::app)
      .write(bytes.data(), bytes.size());
}

/* Whether the database holds entry i with its payload. */
::testing::AssertionResult
holds_entry(struct foz_db *db, uint64_t i)
{
   key k = key_of(i);
   uint8_t cache_key[BLAKE3_KEY_LEN] = {};
   memcpy(cache_key, k.data(), k.size());

   size_t size = 0;
   void *data = foz_read_entry(db, cache_key, &size);
   if (!data)
      return ::testing::AssertionFailure() << "entry " << i << " missing";

   std::array<uint64_t, 2> payload = payload_of(i);
   bool same = size == sizeof(payload) && memcmp(data, payload.data(), size) == 0;
   free(data);
   if (!same)
      return ::testing::AssertionFailure() << "entry " << i << " differs (" << size << " bytes)";
   return ::testing::AssertionSuccess();
}

/* Whether the database finds the key of entry i, with no allocation besides the lookup's own. */
bool
finds(struct foz_db *db, uint64_t i)
{
   key k = key_of(i);
   uint8_t cache_key[BLAKE3_KEY_LEN] = {};
   memcpy(cache_key, k.data(), k.size());

   size_t size = 0;
   void *data = foz_read_entry(db, cache_key, &size);
   bool found = data != NULL;
   free(data);
   return found;
}

} /* namespace foz_file */

} /* namespace */

TEST_F(CacheWin32, TwoInstancesShareEntriesAndSize)
{
   struct disk_cache *a = disk_cache_create(gpu_name, driver_id, 0);
   struct disk_cache *b = disk_cache_create(gpu_name, driver_id, 0);
   ASSERT_TRUE(a && !a->path_init_failed && b && !b->path_init_failed);
   EXPECT_EQ(a->max_size, 1024ull * 1024 * 1024) << "upstream's default limit";

   std::vector<uint8_t> data = make_data(1, 3000);
   cache_key key;
   put(a, data, key);
   disk_cache_wait_for_idle(a);

   EXPECT_TRUE(holds(b, key, data));
   EXPECT_GT(a->size->value, 0u);
   EXPECT_EQ(a->size->value, b->size->value);
   EXPECT_EQ(a->size->value, scan(cache_dir()).size);

   disk_cache_destroy(a);
   disk_cache_destroy(b);
}

TEST_F(CacheWin32, SizeMatchesEntries)
{
   struct disk_cache *cache = disk_cache_create(gpu_name, driver_id, 0);
   ASSERT_TRUE(cache && !cache->path_init_failed);

   std::vector<std::vector<uint8_t>> data;
   std::vector<std::array<uint8_t, CACHE_KEY_SIZE>> keys(20);
   for (unsigned i = 0; i < keys.size(); i++) {
      data.push_back(make_data(100 + i, 100 + i * 1000));
      put(cache, data[i], keys[i].data());
   }
   disk_cache_wait_for_idle(cache);

   dir_stats stats = scan(cache_dir());
   EXPECT_EQ(stats.entries, 20u);
   EXPECT_EQ(stats.tmp_files, 0u);
   EXPECT_EQ(cache->size->value, stats.size);

   for (unsigned i = 0; i < 5; i++)
      disk_cache_remove(cache, keys[i].data());

   stats = scan(cache_dir());
   EXPECT_EQ(stats.entries, 15u);
   EXPECT_EQ(cache->size->value, stats.size);

   /* Putting all of them again writes the five removed ones and skips the rest. */
   for (unsigned i = 0; i < keys.size(); i++)
      disk_cache_put(cache, keys[i].data(), data[i].data(), data[i].size(), NULL);
   disk_cache_wait_for_idle(cache);

   stats = scan(cache_dir());
   EXPECT_EQ(stats.entries, 20u);
   EXPECT_EQ(stats.tmp_files, 0u);
   EXPECT_EQ(cache->size->value, stats.size);
   for (unsigned i = 0; i < keys.size(); i++)
      EXPECT_TRUE(holds(cache, keys[i].data(), data[i])) << "entry " << i;

   disk_cache_destroy(cache);
}

TEST_F(CacheWin32, EvictionHoldsMaxSize)
{
   os_set_option("MESA_SHADER_CACHE_MAX_SIZE", "256K", true);
   struct disk_cache *cache = disk_cache_create(gpu_name, driver_id, 0);
   ASSERT_TRUE(cache && !cache->path_init_failed);
   EXPECT_EQ(cache->max_size, 256u * 1024);

   uint64_t largest = 0;
   std::vector<uint8_t> data;
   cache_key key;
   for (unsigned i = 0; i < 200; i++) {
      data = make_data(1000 + i, 6000);
      put(cache, data, key);
      disk_cache_wait_for_idle(cache);
      largest = std::max<uint64_t>(largest, cache->size->value);
   }

   dir_stats stats = scan(cache_dir());
   EXPECT_EQ(cache->size->value, stats.size);
   EXPECT_EQ(stats.tmp_files, 0u);
   EXPECT_LT(stats.entries, 200u);
   /* Evictions make room for an entry's data before it is compressed and
    * written, so the cache can pass the limit by what the entry takes on the
    * disk beyond that: here less than one 8 KiB entry.
    */
   EXPECT_LE(largest, cache->max_size + 8192);
   EXPECT_TRUE(holds(cache, key, data)) << "the last entry";

   disk_cache_destroy(cache);
   os_unset_option("MESA_SHADER_CACHE_MAX_SIZE");
}

const unsigned num_writers = 4;

/* Starts num_writers processes of CacheWin32Child.DISABLED_Writer, which open
 * the cache the environment gives, lets them put their entries at once and
 * waits until each has ended with success. Their output goes to log_dir.
 */
void
run_writers(const fs::path &log_dir)
{
   const unsigned num_children = num_writers;
   const std::wstring suffix = std::to_wstring(GetCurrentProcessId());
   const std::wstring ready_name = L"Local\\mesa-cache-win32-ready-" + suffix;
   const std::wstring start_name = L"Local\\mesa-cache-win32-start-" + suffix;
   HANDLE ready = CreateSemaphoreW(NULL, 0, num_children, ready_name.c_str());
   HANDLE start = CreateEventW(NULL, TRUE, FALSE, start_name.c_str());
   ASSERT_TRUE(ready && start);
   set_env(L"CACHE_WIN32_READY", ready_name);
   set_env(L"CACHE_WIN32_START", start_name);

   wchar_t exe[MAX_PATH];
   DWORD exe_len = GetModuleFileNameW(NULL, exe, MAX_PATH);
   ASSERT_TRUE(exe_len > 0 && exe_len < MAX_PATH);

   struct children {
      std::vector<HANDLE> processes;
      ~children()
      {
         for (HANDLE process : processes) {
            if (WaitForSingleObject(process, 0) == WAIT_TIMEOUT)
               TerminateProcess(process, 1);
            CloseHandle(process);
         }
      }
   } children;

   for (unsigned i = 0; i < num_children; i++) {
      set_env(L"CACHE_WIN32_CHILD", std::to_wstring(i));

      SECURITY_ATTRIBUTES inherit = { sizeof(inherit), NULL, TRUE };
      fs::path log = log_dir / ("child-" + std::to_string(i) + ".log");
      HANDLE out = CreateFileW(log.c_str(), GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE, &inherit,
                               CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, NULL);
      ASSERT_NE(out, INVALID_HANDLE_VALUE);

      STARTUPINFOW si = {};
      si.cb = sizeof(si);
      si.dwFlags = STARTF_USESTDHANDLES;
      si.hStdOutput = out;
      si.hStdError = out;
      std::wstring cmd = L"\"" + std::wstring(exe) +
                         L"\" --gtest_filter=CacheWin32Child.DISABLED_Writer --gtest_also_run_disabled_tests";
      PROCESS_INFORMATION pi;
      BOOL created = CreateProcessW(exe, cmd.data(), NULL, NULL, TRUE, CREATE_NO_WINDOW, NULL, NULL, &si, &pi);
      CloseHandle(out);
      ASSERT_TRUE(created) << "CreateProcess: error " << GetLastError();

      CloseHandle(pi.hThread);
      children.processes.push_back(pi.hProcess);
   }
   unset_env(L"CACHE_WIN32_CHILD");

   for (unsigned i = 0; i < num_children; i++)
      ASSERT_EQ(WaitForSingleObject(ready, 60000), WAIT_OBJECT_0) << "a child did not open its cache";
   SetEvent(start);

   DWORD waited = WaitForMultipleObjects(num_children, children.processes.data(), TRUE, 120000);
   ASSERT_LT(waited, WAIT_OBJECT_0 + num_children) << "the children did not finish";

   for (unsigned i = 0; i < num_children; i++) {
      DWORD code = 1;
      GetExitCodeProcess(children.processes[i], &code);
      EXPECT_EQ(code, 0u) << "child " << i << ", output in " << (log_dir / ("child-" + std::to_string(i) + ".log"));
   }

   unset_env(L"CACHE_WIN32_READY");
   unset_env(L"CACHE_WIN32_START");
   CloseHandle(ready);
   CloseHandle(start);
}

TEST_F(CacheWin32, ProcessesWriteAtOnce)
{
   const unsigned num_children = num_writers;
   run_writers(dir);
   ASSERT_FALSE(HasFailure());

   struct disk_cache *cache = disk_cache_create(gpu_name, driver_id, 0);
   ASSERT_TRUE(cache && !cache->path_init_failed);

   cache_key key;
   for (unsigned i = 0; i < num_shared; i++) {
      std::vector<uint8_t> data = shared_data(i);
      disk_cache_compute_key(cache, data.data(), data.size(), key);
      EXPECT_TRUE(holds(cache, key, data)) << "shared entry " << i;
   }
   for (unsigned child = 0; child < num_children; child++) {
      for (unsigned i = 0; i < num_unique; i++) {
         std::vector<uint8_t> data = unique_data(child, i);
         disk_cache_compute_key(cache, data.data(), data.size(), key);
         EXPECT_TRUE(holds(cache, key, data)) << "child " << child << " entry " << i;
      }
   }

   dir_stats stats = scan(cache_dir());
   EXPECT_EQ(stats.entries, num_shared + num_children * num_unique);
   EXPECT_EQ(stats.tmp_files, 0u);
   EXPECT_EQ(cache->size->value, stats.size) << "each entry counted once";

   disk_cache_destroy(cache);
}

/* A writer process of ProcessesWriteAtOnce, which starts it with the cache
 * directory, its index and the names of a semaphore and an event in its
 * environment. Its own entries it checks itself; the shared ones may still be
 * in another writer's hands when it is done.
 */
TEST(CacheWin32Child, DISABLED_Writer)
{
   std::wstring child = get_env(L"CACHE_WIN32_CHILD");
   if (child.empty())
      GTEST_SKIP() << "started by CacheWin32.ProcessesWriteAtOnce";
   unsigned index = wcstoul(child.c_str(), NULL, 10);

   struct disk_cache *cache = disk_cache_create(gpu_name, driver_id, 0);
   ASSERT_TRUE(cache && !cache->path_init_failed);

   HANDLE ready = OpenSemaphoreW(SEMAPHORE_MODIFY_STATE, FALSE, get_env(L"CACHE_WIN32_READY").c_str());
   HANDLE start = OpenEventW(SYNCHRONIZE, FALSE, get_env(L"CACHE_WIN32_START").c_str());
   ASSERT_TRUE(ready && start);
   ReleaseSemaphore(ready, 1, NULL);
   ASSERT_EQ(WaitForSingleObject(start, 60000), WAIT_OBJECT_0);

   /* Half the writers take the shared entries backwards, to meet the others
    * in the middle as well as at the ends.
    */
   cache_key key;
   for (unsigned n = 0; n < num_shared; n++) {
      put(cache, shared_data(index % 2 ? num_shared - 1 - n : n), key);
      if (n < num_unique)
         put(cache, unique_data(index, n), key);
   }
   disk_cache_wait_for_idle(cache);

   for (unsigned i = 0; i < num_unique; i++) {
      std::vector<uint8_t> data = unique_data(index, i);
      disk_cache_compute_key(cache, data.data(), data.size(), key);
      EXPECT_TRUE(holds(cache, key, data)) << "entry " << i;
   }

   disk_cache_destroy(cache);
   CloseHandle(ready);
   CloseHandle(start);
}

TEST(CacheWin32Child, DISABLED_HoldOpen)
{
   std::wstring ready_name = get_env(L"CACHE_WIN32_READY");
   std::wstring stop_name = get_env(L"CACHE_WIN32_START");
   if (ready_name.empty() || stop_name.empty())
      GTEST_SKIP() << "started by a parent multi-process test";

   std::wstring raw_file = get_env(L"CACHE_WIN32_HOLD_RAW");
   if (!raw_file.empty()) {
      HANDLE h = CreateFileW(raw_file.c_str(), GENERIC_READ,
                             FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, NULL, OPEN_EXISTING,
                             FILE_ATTRIBUTE_NORMAL, NULL);
      ASSERT_NE(h, INVALID_HANDLE_VALUE);
      HANDLE ready = OpenEventW(EVENT_MODIFY_STATE, FALSE, ready_name.c_str());
      HANDLE stop = OpenEventW(SYNCHRONIZE, FALSE, stop_name.c_str());
      ASSERT_TRUE(ready && stop);
      SetEvent(ready);
      ASSERT_EQ(WaitForSingleObject(stop, 60000), WAIT_OBJECT_0);
      CloseHandle(h);
      CloseHandle(ready);
      CloseHandle(stop);
      return;
   }

   struct disk_cache *cache = disk_cache_create(gpu_name, driver_id, 0);
   ASSERT_TRUE(cache && !cache->path_init_failed);

   HANDLE ready = OpenEventW(EVENT_MODIFY_STATE, FALSE, ready_name.c_str());
   HANDLE stop = OpenEventW(SYNCHRONIZE, FALSE, stop_name.c_str());
   ASSERT_TRUE(ready && stop);
   SetEvent(ready);
   ASSERT_EQ(WaitForSingleObject(stop, 60000), WAIT_OBJECT_0);

   /* Verify an entry that existed before rotation stays readable while held. */
   std::wstring check_seed = get_env(L"CACHE_WIN32_CHECK_SEED");
   if (!check_seed.empty()) {
      unsigned seed = wcstoul(check_seed.c_str(), NULL, 10);
      std::vector<uint8_t> data = make_data(seed, 4 * 1024);
      cache_key key;
      disk_cache_compute_key(cache, data.data(), data.size(), key);
      EXPECT_TRUE(holds(cache, key, data)) << "held process must keep reading its opened generation";
   }

   disk_cache_destroy(cache);
   CloseHandle(ready);
   CloseHandle(stop);
}

TEST(CacheWin32Child, DISABLED_RolloverRacer)
{
   std::wstring child = get_env(L"CACHE_WIN32_CHILD");
   std::wstring ready_name = get_env(L"CACHE_WIN32_READY");
   std::wstring start_name = get_env(L"CACHE_WIN32_START");
   if (child.empty() || ready_name.empty() || start_name.empty())
      GTEST_SKIP() << "started by ConcurrentDualProcessRolloverRace";

   unsigned index = wcstoul(child.c_str(), NULL, 10);
   struct disk_cache *cache = disk_cache_create(gpu_name, driver_id, 0);
   ASSERT_TRUE(cache && !cache->path_init_failed);

   HANDLE ready = OpenSemaphoreW(SEMAPHORE_MODIFY_STATE, FALSE, ready_name.c_str());
   HANDLE start = OpenEventW(SYNCHRONIZE, FALSE, start_name.c_str());
   ASSERT_TRUE(ready && start);
   ReleaseSemaphore(ready, 1, NULL);
   ASSERT_EQ(WaitForSingleObject(start, 60000), WAIT_OBJECT_0);

   /* Both racers simultaneously push entries across the 32 KiB generation boundary. */
   cache_key key;
   for (unsigned i = 0; i < 3; i++)
      put(cache, make_data(0xF100 + index * 16 + i, 5 * 1024), key);
   disk_cache_wait_for_idle(cache);

   for (unsigned i = 0; i < 3; i++) {
      std::vector<uint8_t> data = make_data(0xF100 + index * 16 + i, 5 * 1024);
      disk_cache_compute_key(cache, data.data(), data.size(), key);
      EXPECT_TRUE(holds(cache, key, data)) << "racer " << index << " entry " << i;
   }

   disk_cache_destroy(cache);
   CloseHandle(ready);
   CloseHandle(start);
}

TEST(CacheWin32Child, DISABLED_FreshChecker)
{
   std::wstring seed_str = get_env(L"CACHE_WIN32_CHECK_SEED");
   if (seed_str.empty())
      GTEST_SKIP() << "started by ThreeProcessDeletePendingImmunity";

   unsigned seed = wcstoul(seed_str.c_str(), NULL, 10);
   struct disk_cache *cache = disk_cache_create(gpu_name, driver_id, 0);
   ASSERT_TRUE(cache && !cache->path_init_failed);

   std::vector<uint8_t> data = make_data(seed, 6 * 1024);
   cache_key key;
   disk_cache_compute_key(cache, data.data(), data.size(), key);
   EXPECT_TRUE(holds(cache, key, data)) << "fresh Process C must open active generation cleanly";

   disk_cache_destroy(cache);
}

TEST(CacheWin32Child, DISABLED_ExclusiveHoldTimed)
{
   std::wstring raw_file = get_env(L"CACHE_WIN32_HOLD_RAW");
   std::wstring ready_name = get_env(L"CACHE_WIN32_READY");
   std::wstring ms_str = get_env(L"CACHE_WIN32_HOLD_MS");
   if (raw_file.empty() || ready_name.empty())
      GTEST_SKIP() << "started by TransientExclusiveHoldDoesNotWipeActiveGen";

   DWORD hold_ms = ms_str.empty() ? 300u : wcstoul(ms_str.c_str(), NULL, 10);
   HANDLE h = CreateFileW(raw_file.c_str(), GENERIC_READ | GENERIC_WRITE, 0 /* exclusive */, NULL, OPEN_EXISTING,
                          FILE_ATTRIBUTE_NORMAL, NULL);
   ASSERT_NE(h, INVALID_HANDLE_VALUE) << "exclusive open error " << GetLastError();

   HANDLE ready = OpenEventW(EVENT_MODIFY_STATE, FALSE, ready_name.c_str());
   ASSERT_TRUE(ready);
   SetEvent(ready);
   Sleep(hold_ms);

   CloseHandle(h);
   CloseHandle(ready);
}

TEST(CacheWin32Child, DISABLED_ReadLoop)
{
   std::wstring ready_name = get_env(L"CACHE_WIN32_READY");
   std::wstring stop_name = get_env(L"CACHE_WIN32_START");
   if (ready_name.empty() || stop_name.empty())
      GTEST_SKIP() << "started by ConcurrentReadLoopWhileRollingG1ToG5";

   struct disk_cache *cache = disk_cache_create(gpu_name, driver_id, 0);
   ASSERT_TRUE(cache && !cache->path_init_failed);

   HANDLE ready = OpenEventW(EVENT_MODIFY_STATE, FALSE, ready_name.c_str());
   HANDLE stop = OpenEventW(SYNCHRONIZE, FALSE, stop_name.c_str());
   ASSERT_TRUE(ready && stop);
   SetEvent(ready);

   /* Tight read loop while parent rolls g1 -> g5 concurrently: every returned
    * payload must match its expected bytes with zero crashes or corruption.
    */
   cache_key key;
   while (WaitForSingleObject(stop, 0) == WAIT_TIMEOUT) {
      for (unsigned i = 0; i < 4; i++) {
         std::vector<uint8_t> expected = make_data(0xFB00 + i, 3 * 1024);
         disk_cache_compute_key(cache, expected.data(), expected.size(), key);
         size_t got_size = 0;
         void *got = disk_cache_get(cache, key, &got_size);
         if (got) {
            EXPECT_EQ(got_size, expected.size());
            EXPECT_EQ(memcmp(got, expected.data(), expected.size()), 0) << "corrupt read during rollover";
            free(got);
         }
      }
   }

   disk_cache_destroy(cache);
   CloseHandle(ready);
   CloseHandle(stop);
}

TEST_F(CacheWin32SingleFile, TransientExclusiveHoldDoesNotWipeActiveGen)
{
   os_set_option("MESA_SHADER_CACHE_MAX_SIZE", "64K", true);

   const unsigned count = 6;
   std::vector<std::vector<uint8_t>> payloads;
   std::vector<std::array<uint8_t, CACHE_KEY_SIZE>> keys(count);
   {
      struct disk_cache *seed = disk_cache_create(gpu_name, driver_id, 0);
      ASSERT_TRUE(seed && !seed->path_init_failed);
      for (unsigned i = 0; i < count; i++) {
         payloads.push_back(make_data(0xFC00 + i, 4 * 1024));
         put(seed, payloads.back(), keys[i].data());
      }
      disk_cache_wait_for_idle(seed);
      disk_cache_destroy(seed);
   }

   wchar_t exe[MAX_PATH];
   DWORD exe_len = GetModuleFileNameW(NULL, exe, MAX_PATH);
   ASSERT_TRUE(exe_len > 0 && exe_len < MAX_PATH);

   /* Phase 1: 300 ms exclusive hold (> 100 ms open retry): Process 3 must fail closed
    * without truncating g1.
    * Phase 2: 140 ms exclusive hold (releases right after OPEN_EXISTING 100 ms timeout):
    * must STILL fail closed rather than falling through to CREATE_ALWAYS and wiping g1.
    */
   for (unsigned hold_ms : { 300u, 140u }) {
      const std::wstring suffix = std::to_wstring(GetCurrentProcessId()) + L"-ex-" + std::to_wstring(hold_ms);
      const std::wstring ready_name = L"Local\\mesa-cache-ex-ready-" + suffix;
      HANDLE ready = CreateEventW(NULL, TRUE, FALSE, ready_name.c_str());
      ASSERT_TRUE(ready);
      set_env(L"CACHE_WIN32_READY", ready_name);
      set_env(L"CACHE_WIN32_HOLD_RAW", (sf_dir() / "foz_g1.foz").wstring());
      set_env(L"CACHE_WIN32_HOLD_MS", std::to_wstring(hold_ms));

      STARTUPINFOW si = {};
      si.cb = sizeof(si);
      std::wstring cmd = L"\"" + std::wstring(exe) +
                         L"\" --gtest_filter=CacheWin32Child.DISABLED_ExclusiveHoldTimed --gtest_also_run_disabled_tests";
      PROCESS_INFORMATION pi = {};
      ASSERT_TRUE(CreateProcessW(exe, cmd.data(), NULL, NULL, FALSE, CREATE_NO_WINDOW, NULL, NULL, &si, &pi));
      CloseHandle(pi.hThread);
      ASSERT_EQ(WaitForSingleObject(ready, 30000), WAIT_OBJECT_0);

      struct disk_cache *blocked = disk_cache_create(gpu_name, driver_id, 0);
      ASSERT_NE(blocked, nullptr);
      EXPECT_TRUE(blocked->path_init_failed) << "transient exclusive lock (" << hold_ms << " ms) must fail closed";
      disk_cache_destroy(blocked);

      ASSERT_EQ(WaitForSingleObject(pi.hProcess, 30000), WAIT_OBJECT_0);
      CloseHandle(pi.hProcess);
      CloseHandle(ready);
   }
   unset_env(L"CACHE_WIN32_READY");
   unset_env(L"CACHE_WIN32_HOLD_RAW");
   unset_env(L"CACHE_WIN32_HOLD_MS");

   /* After exclusive holds release, 100% of g1 entries must still be alive and readable. */
   struct disk_cache *after = disk_cache_create(gpu_name, driver_id, 0);
   ASSERT_TRUE(after && !after->path_init_failed);
   unsigned alive = 0;
   for (unsigned i = 0; i < count; i++) {
      if (holds(after, keys[i].data(), payloads[i]))
         alive++;
   }
   EXPECT_EQ(alive, count) << "transient open failure must never wipe live g1 entries";
   disk_cache_destroy(after);

   os_unset_option("MESA_SHADER_CACHE_MAX_SIZE");
}

TEST_F(CacheWin32SingleFile, CorruptActiveGenAdvancesToNextGen)
{
   os_set_option("MESA_SHADER_CACHE_MAX_SIZE", "64K", true);

   /* Seed g1 (4 entries) and roll to g2 (keeping g1 as prev). */
   std::vector<std::vector<uint8_t>> g1_data;
   std::vector<std::array<uint8_t, CACHE_KEY_SIZE>> g1_keys(4);
   {
      struct disk_cache *c = disk_cache_create(gpu_name, driver_id, 0);
      ASSERT_TRUE(c && !c->path_init_failed);
      for (unsigned i = 0; i < 4; i++) {
         g1_data.push_back(make_data(0xFD00 + i, 7 * 1024));
         put(c, g1_data.back(), g1_keys[i].data());
      }
      disk_cache_wait_for_idle(c);
      cache_key roll_k;
      put(c, make_data(0xFD10, 7 * 1024), roll_k);
      disk_cache_wait_for_idle(c);
      ASSERT_EQ(foz_of(c)->active.gen, 2u);
      disk_cache_destroy(c);
   }

   /* Corrupt active g2 header (truncate to 4 bytes) while foz_state still points to active_gen=2, prev_gen=1. */
   {
      std::ofstream f(sf_dir() / "foz_g2.foz", std::ios::binary | std::ios::trunc);
      f.write("BAD!", 4);
   }

   /* Reopen must advance to a NEW generation (g3) rather than truncating/overwriting g2 in place,
    * while preserving g1 entries in prev.
    */
   std::vector<uint8_t> g3_entry = make_data(0xFD20, 4 * 1024);
   cache_key g3_key;
   {
      struct disk_cache *c = disk_cache_create(gpu_name, driver_id, 0);
      ASSERT_TRUE(c && !c->path_init_failed);
      EXPECT_EQ(foz_of(c)->active.gen, 3u) << "corrupt active g2 must advance to new g3";
      put(c, g3_entry, g3_key);
      disk_cache_wait_for_idle(c);
      EXPECT_TRUE(holds(c, g3_key, g3_entry));
      for (unsigned i = 0; i < 4; i++)
         EXPECT_TRUE(holds(c, g1_keys[i].data(), g1_data[i])) << "prev g1 entry " << i;
      disk_cache_wait_for_idle(c);
      EXPECT_EQ(foz_of(c)->active.gen, 3u) << "promotions alone must not roll g3 -> g4";
      disk_cache_destroy(c);
   }

   /* Also verify corrupt foz_state recovery finds the highest valid numbered generation (g3). */
   {
      std::ofstream f(sf_dir() / "foz_state", std::ios::binary | std::ios::trunc);
      f.write("CORRUPT", 7);
   }
   {
      struct disk_cache *c = disk_cache_create(gpu_name, driver_id, 0);
      ASSERT_TRUE(c && !c->path_init_failed);
      EXPECT_EQ(foz_of(c)->active.gen, 3u);
      EXPECT_TRUE(holds(c, g3_key, g3_entry));
      disk_cache_destroy(c);
   }

   os_unset_option("MESA_SHADER_CACHE_MAX_SIZE");
}

TEST_F(CacheWin32SingleFile, TornIndexTailRepairedBeforeNextWrite)
{
   os_set_option("MESA_SHADER_CACHE_MAX_SIZE", "64K", true);

   const unsigned prior_count = 4;
   std::vector<std::vector<uint8_t>> prior_data;
   std::vector<std::array<uint8_t, CACHE_KEY_SIZE>> prior_keys(prior_count);
   {
      struct disk_cache *c = disk_cache_create(gpu_name, driver_id, 0);
      ASSERT_TRUE(c && !c->path_init_failed);
      for (unsigned i = 0; i < prior_count; i++) {
         prior_data.push_back(make_data(0xFE00 + i, 3 * 1024));
         put(c, prior_data.back(), prior_keys[i].data());
      }
      disk_cache_wait_for_idle(c);
      disk_cache_destroy(c);
   }

   /* Simulate power-cut torn tail: append 50 zero bytes to foz_g1_idx.foz. */
   {
      std::string zeros(50, '\0');
      std::ofstream(sf_dir() / "foz_g1_idx.foz", std::ios::binary | std::ios::app).write(zeros.data(), zeros.size());
   }

   /* Write a new entry after the torn tail: write path must truncate the torn tail first. */
   std::vector<uint8_t> new_data = make_data(0xFE10, 3 * 1024);
   cache_key new_key;
   {
      struct disk_cache *c = disk_cache_create(gpu_name, driver_id, 0);
      ASSERT_TRUE(c && !c->path_init_failed);
      put(c, new_data, new_key);
      disk_cache_wait_for_idle(c);
      disk_cache_destroy(c);
   }

   /* Fresh open must read ALL prior entries AND the new entry written after the torn tail. */
   {
      struct disk_cache *fresh = disk_cache_create(gpu_name, driver_id, 0);
      ASSERT_TRUE(fresh && !fresh->path_init_failed);
      for (unsigned i = 0; i < prior_count; i++)
         EXPECT_TRUE(holds(fresh, prior_keys[i].data(), prior_data[i])) << "prior entry " << i;
      EXPECT_TRUE(holds(fresh, new_key, new_data))
         << "entry written after 50-byte torn index tail must be readable on fresh open";
      disk_cache_destroy(fresh);
   }

   os_unset_option("MESA_SHADER_CACHE_MAX_SIZE");
}

TEST_F(CacheWin32SingleFile, ConcurrentReadLoopWhileRollingG1ToG5)
{
   os_set_option("MESA_SHADER_CACHE_MAX_SIZE", "64K", true);
   set_env(L"MESA_SHADER_CACHE_MAX_SIZE", L"64K");

   /* Part A: Cross-process promotion starvation check (Process B lags 1 generation behind,
    * hits hot entries in stale active g1 after > 1 s without any miss -> must sync foz_state,
    * demote g1 -> prev, and promote hot entries into g2 so they survive g2 -> g3).
    */
   const unsigned hot_count = 4;
   std::vector<std::vector<uint8_t>> hot_data;
   std::vector<std::array<uint8_t, CACHE_KEY_SIZE>> hot_keys(hot_count);
   {
      struct disk_cache *seed = disk_cache_create(gpu_name, driver_id, 0);
      ASSERT_TRUE(seed && !seed->path_init_failed);
      for (unsigned i = 0; i < hot_count; i++) {
         hot_data.push_back(make_data(0xFB00 + i, 3 * 1024));
         put(seed, hot_data.back(), hot_keys[i].data());
      }
      /* Add padding entries so g1 is near 32 KiB. */
      cache_key pad;
      for (unsigned i = 0; i < 4; i++)
         put(seed, make_data(0xFB20 + i, 4 * 1024), pad);
      disk_cache_wait_for_idle(seed);
      disk_cache_destroy(seed);
   }

   /* Simulate Process B opening the cache at g1, then a separate database handle (different cap
    * or child process) rolling g1 -> g2; here spawn a child for Part B after checking periodic
    * sync on a separate process rolling g1 -> g2.
    */
   struct disk_cache *reader_b = disk_cache_create(gpu_name, driver_id, 0);
   ASSERT_TRUE(reader_b && !reader_b->path_init_failed);
   ASSERT_EQ(foz_of(reader_b)->active.gen, 1u);

   /* Child rolls g1 -> g2 while reader_b stays open at g1. */
   wchar_t exe[MAX_PATH];
   DWORD exe_len = GetModuleFileNameW(NULL, exe, MAX_PATH);
   ASSERT_TRUE(exe_len > 0 && exe_len < MAX_PATH);
   {
      const std::wstring suffix = std::to_wstring(GetCurrentProcessId()) + L"-syncroll";
      const std::wstring ready_name = L"Local\\mesa-cache-sr-ready-" + suffix;
      const std::wstring start_name = L"Local\\mesa-cache-sr-start-" + suffix;
      HANDLE ready = CreateSemaphoreW(NULL, 0, 1, ready_name.c_str());
      HANDLE start = CreateEventW(NULL, TRUE, FALSE, start_name.c_str());
      ASSERT_TRUE(ready && start);
      set_env(L"CACHE_WIN32_CHILD", L"0");
      set_env(L"CACHE_WIN32_READY", ready_name);
      set_env(L"CACHE_WIN32_START", start_name);
      STARTUPINFOW si = {};
      si.cb = sizeof(si);
      std::wstring cmd = L"\"" + std::wstring(exe) +
                         L"\" --gtest_filter=CacheWin32Child.DISABLED_RolloverRacer --gtest_also_run_disabled_tests";
      PROCESS_INFORMATION pi = {};
      ASSERT_TRUE(CreateProcessW(exe, cmd.data(), NULL, NULL, FALSE, CREATE_NO_WINDOW, NULL, NULL, &si, &pi));
      CloseHandle(pi.hThread);
      ASSERT_EQ(WaitForSingleObject(ready, 30000), WAIT_OBJECT_0);
      SetEvent(start);
      ASSERT_EQ(WaitForSingleObject(pi.hProcess, 30000), WAIT_OBJECT_0);
      CloseHandle(pi.hProcess);
      CloseHandle(ready);
      CloseHandle(start);
      unset_env(L"CACHE_WIN32_CHILD");
      unset_env(L"CACHE_WIN32_READY");
      unset_env(L"CACHE_WIN32_START");
   }

   /* Wait past the 1 s periodic state-check window, then reader_b reads ONLY hot_keys (all hits!). */
   Sleep(1100);
   for (unsigned i = 0; i < hot_count; i++)
      EXPECT_TRUE(holds(reader_b, hot_keys[i].data(), hot_data[i])) << "reader_b hit " << i;
   disk_cache_wait_for_idle(reader_b);
   EXPECT_GE(foz_of(reader_b)->active.gen, 2u)
      << "reader_b must periodically sync foz_state on hits so g1 demotes to prev and promotes hot entries";

   /* Roll g2 -> g3: hot entries promoted by reader_b must survive g1 retirement. */
   cache_key roll_k;
   for (unsigned i = 0; i < 6; i++)
      put(reader_b, make_data(0xFB40 + i, 5 * 1024), roll_k);
   disk_cache_wait_for_idle(reader_b);
   EXPECT_GE(foz_of(reader_b)->active.gen, 3u);
   unsigned promoted_survived = 0;
   for (unsigned i = 0; i < hot_count; i++) {
      if (holds(reader_b, hot_keys[i].data(), hot_data[i]))
         promoted_survived++;
   }
   EXPECT_EQ(promoted_survived, hot_count) << "hot entries promoted after periodic sync must survive g2 -> g3";
   disk_cache_destroy(reader_b);

   /* Part B: Tight concurrent read loop in child Process B while Process A rolls up through >= g5. */
   const std::wstring suffix = std::to_wstring(GetCurrentProcessId()) + L"-stress";
   const std::wstring ready_name = L"Local\\mesa-cache-st-ready-" + suffix;
   const std::wstring stop_name = L"Local\\mesa-cache-st-stop-" + suffix;
   HANDLE ready = CreateEventW(NULL, TRUE, FALSE, ready_name.c_str());
   HANDLE stop = CreateEventW(NULL, TRUE, FALSE, stop_name.c_str());
   ASSERT_TRUE(ready && stop);
   set_env(L"CACHE_WIN32_READY", ready_name);
   set_env(L"CACHE_WIN32_START", stop_name);
   STARTUPINFOW si = {};
   si.cb = sizeof(si);
   std::wstring cmd = L"\"" + std::wstring(exe) +
                      L"\" --gtest_filter=CacheWin32Child.DISABLED_ReadLoop --gtest_also_run_disabled_tests";
   PROCESS_INFORMATION pi = {};
   ASSERT_TRUE(CreateProcessW(exe, cmd.data(), NULL, NULL, FALSE, CREATE_NO_WINDOW, NULL, NULL, &si, &pi));
   CloseHandle(pi.hThread);
   ASSERT_EQ(WaitForSingleObject(ready, 30000), WAIT_OBJECT_0);

   struct disk_cache *writer_a = disk_cache_create(gpu_name, driver_id, 0);
   ASSERT_TRUE(writer_a && !writer_a->path_init_failed);
   for (unsigned i = 0; i < 24; i++) {
      put(writer_a, make_data(0xFB60 + i, 5 * 1024), roll_k);
      if (i % 4 == 3)
         disk_cache_wait_for_idle(writer_a);
   }
   disk_cache_wait_for_idle(writer_a);
   EXPECT_GE(foz_of(writer_a)->active.gen, 5u) << "rolled through at least g5 under concurrent reads";

   SetEvent(stop);
   ASSERT_EQ(WaitForSingleObject(pi.hProcess, 30000), WAIT_OBJECT_0);
   DWORD child_code = 1;
   GetExitCodeProcess(pi.hProcess, &child_code);
   EXPECT_EQ(child_code, 0u) << "concurrent reader child had zero errors/corruption";
   CloseHandle(pi.hProcess);
   CloseHandle(ready);
   CloseHandle(stop);
   unset_env(L"CACHE_WIN32_READY");
   unset_env(L"CACHE_WIN32_START");
   unset_env(L"MESA_SHADER_CACHE_MAX_SIZE");

   EXPECT_TRUE(holds(writer_a, roll_k, make_data(0xFB60 + 23, 5 * 1024)));
   disk_cache_destroy(writer_a);
   os_unset_option("MESA_SHADER_CACHE_MAX_SIZE");
}

TEST_F(CacheWin32SingleFile, LegacyFullCacheTakeoverAndNoWipe)
{
   /* Oversized legacy foz_cache.foz (> 64 KiB) + .full marker + Process B holding
    * legacy foz_cache.foz open: Process A adopts legacy as g0 RO without wiping,
    * writes immediately into g1 RW, removes .full, and retires legacy after g1 -> g2.
    */
   const unsigned legacy_count = 12;
   const size_t blob_size = 6 * 1024;
   std::vector<std::vector<uint8_t>> legacy_data;
   std::vector<std::array<uint8_t, CACHE_KEY_SIZE>> legacy_keys(legacy_count);
   {
      os_set_option("MESA_SHADER_CACHE_MAX_SIZE", "1M", true);
      struct disk_cache *seed = disk_cache_create(gpu_name, driver_id, 0);
      ASSERT_TRUE(seed && !seed->path_init_failed);
      for (unsigned i = 0; i < legacy_count; i++) {
         legacy_data.push_back(make_data(0xE100 + i, blob_size));
         put(seed, legacy_data.back(), legacy_keys[i].data());
      }
      disk_cache_wait_for_idle(seed);
      disk_cache_destroy(seed);
   }
   /* Convert seeded g1 into an exact legacy v10 directory (foz_cache.foz + .full, no foz_state). */
   std::error_code ec;
   fs::rename(sf_dir() / "foz_g1.foz", sf_dir() / "foz_cache.foz", ec);
   ASSERT_FALSE(ec) << ec.message();
   fs::rename(sf_dir() / "foz_g1_idx.foz", sf_dir() / "foz_cache_idx.foz", ec);
   ASSERT_FALSE(ec) << ec.message();
   fs::remove(sf_dir() / "foz_state", ec);
   ASSERT_GT(size_on_disk(sf_dir() / "foz_cache.foz"), 64u * 1024);
   {
      std::ofstream marker(sf_dir() / "foz_cache.foz.full", std::ios::binary | std::ios::trunc);
      ASSERT_TRUE(marker.good());
   }

   /* Spawn child Process B holding legacy foz_cache.foz open directly. */
   const std::wstring suffix = std::to_wstring(GetCurrentProcessId()) + L"-hold";
   const std::wstring ready_name = L"Local\\mesa-cache-hold-ready-" + suffix;
   const std::wstring stop_name = L"Local\\mesa-cache-hold-stop-" + suffix;
   HANDLE ready = CreateEventW(NULL, TRUE, FALSE, ready_name.c_str());
   HANDLE stop = CreateEventW(NULL, TRUE, FALSE, stop_name.c_str());
   ASSERT_TRUE(ready && stop);
   set_env(L"CACHE_WIN32_READY", ready_name);
   set_env(L"CACHE_WIN32_START", stop_name);
   set_env(L"CACHE_WIN32_HOLD_RAW", (sf_dir() / "foz_cache.foz").wstring());

   wchar_t exe[MAX_PATH];
   DWORD exe_len = GetModuleFileNameW(NULL, exe, MAX_PATH);
   ASSERT_TRUE(exe_len > 0 && exe_len < MAX_PATH);
   STARTUPINFOW si = {};
   si.cb = sizeof(si);
   std::wstring cmd = L"\"" + std::wstring(exe) +
                      L"\" --gtest_filter=CacheWin32Child.DISABLED_HoldOpen --gtest_also_run_disabled_tests";
   PROCESS_INFORMATION pi = {};
   ASSERT_TRUE(CreateProcessW(exe, cmd.data(), NULL, NULL, FALSE, CREATE_NO_WINDOW, NULL, NULL, &si, &pi));
   CloseHandle(pi.hThread);
   ASSERT_EQ(WaitForSingleObject(ready, 30000), WAIT_OBJECT_0);
   unset_env(L"CACHE_WIN32_HOLD_RAW");

   os_set_option("MESA_SHADER_CACHE_MAX_SIZE", "64K", true);
   ASSERT_TRUE(open_counter::install());
   open_counter::start(sf_dir());

   std::vector<uint8_t> new_data = make_data(0xE200, 4 * 1024);
   cache_key new_key;
   {
      struct disk_cache *a = disk_cache_create(gpu_name, driver_id, 0);
      unsigned adoption_opens = open_counter::stop();
      ASSERT_TRUE(a && !a->path_init_failed);
      EXPECT_LE(adoption_opens, 8u) << "legacy adoption open budget";
      EXPECT_FALSE(fs::exists(sf_dir() / "foz_cache.foz.full", ec)) << "stale .full marker removed";
      EXPECT_TRUE(fs::is_regular_file(sf_dir() / "foz_g1.foz", ec));

      put(a, new_data, new_key);
      disk_cache_wait_for_idle(a);
      EXPECT_TRUE(holds(a, new_key, new_data))
         << "new writes succeed immediately while Process B holds oversized legacy foz_cache.foz";

      /* Read all 12 legacy entries: anti-cascade keeps promotions from rolling g1 -> g2. */
      unsigned legacy_hits = 0;
      for (unsigned i = 0; i < legacy_count; i++) {
         if (holds(a, legacy_keys[i].data(), legacy_data[i]))
            legacy_hits++;
      }
      disk_cache_wait_for_idle(a);
      EXPECT_EQ(legacy_hits, legacy_count) << "all legacy entries stay readable on takeover";
      EXPECT_EQ(foz_of(a)->active.gen, 1u) << "promotions alone must not cascade a rollover";
      disk_cache_destroy(a);
   }

   /* Close Process B, then verify restart preserves legacy g0 + new g1, and g1 -> g2 retires legacy. */
   SetEvent(stop);
   ASSERT_EQ(WaitForSingleObject(pi.hProcess, 30000), WAIT_OBJECT_0);
   CloseHandle(pi.hProcess);
   CloseHandle(ready);
   CloseHandle(stop);
   unset_env(L"CACHE_WIN32_READY");
   unset_env(L"CACHE_WIN32_START");

   {
      struct disk_cache *a2 = disk_cache_create(gpu_name, driver_id, 0);
      ASSERT_TRUE(a2 && !a2->path_init_failed);
      unsigned survived = 0;
      for (unsigned i = 0; i < legacy_count; i++) {
         if (holds(a2, legacy_keys[i].data(), legacy_data[i]))
            survived++;
      }
      EXPECT_EQ(survived, legacy_count) << "legacy entries survive restart without full wipe";
      EXPECT_TRUE(holds(a2, new_key, new_data)) << "new entry written in g1 survives restart";

      /* Write genuine new entries past 32 KiB to trigger g1 -> g2 rollover, retiring legacy g0. */
      cache_key fill_key;
      for (unsigned i = 0; i < 2; i++)
         put(a2, make_data(0xE300 + i, 6 * 1024), fill_key);
      disk_cache_wait_for_idle(a2);
      EXPECT_EQ(foz_of(a2)->active.gen, 2u);
      disk_cache_destroy(a2);
   }

   EXPECT_TRUE(fs::is_regular_file(sf_dir() / "foz_g2.foz", ec));
   EXPECT_FALSE(fs::exists(sf_dir() / "foz_cache.foz", ec)) << "legacy foz_cache.foz retired after g1 -> g2";
   EXPECT_FALSE(fs::exists(sf_dir() / "foz_cache_idx.foz", ec)) << "legacy foz_cache_idx.foz retired";

   os_unset_option("MESA_SHADER_CACHE_MAX_SIZE");
}

TEST_F(CacheWin32SingleFile, ConcurrentDualProcessRolloverRace)
{
   os_set_option("MESA_SHADER_CACHE_MAX_SIZE", "64K", true);
   set_env(L"MESA_SHADER_CACHE_MAX_SIZE", L"64K");

   /* Fill g1 close to its 32 KiB generation limit (5 x 5 KiB = ~25 KiB). */
   {
      struct disk_cache *seed = disk_cache_create(gpu_name, driver_id, 0);
      ASSERT_TRUE(seed && !seed->path_init_failed);
      cache_key k;
      for (unsigned i = 0; i < 5; i++)
         put(seed, make_data(0xF000 + i, 5 * 1024), k);
      disk_cache_wait_for_idle(seed);
      disk_cache_destroy(seed);
   }

   const std::wstring suffix = std::to_wstring(GetCurrentProcessId()) + L"-race";
   const std::wstring ready_name = L"Local\\mesa-cache-race-ready-" + suffix;
   const std::wstring start_name = L"Local\\mesa-cache-race-start-" + suffix;
   HANDLE ready = CreateSemaphoreW(NULL, 0, 2, ready_name.c_str());
   HANDLE start = CreateEventW(NULL, TRUE, FALSE, start_name.c_str());
   ASSERT_TRUE(ready && start);
   set_env(L"CACHE_WIN32_READY", ready_name);
   set_env(L"CACHE_WIN32_START", start_name);

   wchar_t exe[MAX_PATH];
   DWORD exe_len = GetModuleFileNameW(NULL, exe, MAX_PATH);
   ASSERT_TRUE(exe_len > 0 && exe_len < MAX_PATH);

   HANDLE procs[2] = {};
   for (unsigned i = 0; i < 2; i++) {
      set_env(L"CACHE_WIN32_CHILD", std::to_wstring(i));
      STARTUPINFOW si = {};
      si.cb = sizeof(si);
      std::wstring cmd = L"\"" + std::wstring(exe) +
                         L"\" --gtest_filter=CacheWin32Child.DISABLED_RolloverRacer --gtest_also_run_disabled_tests";
      PROCESS_INFORMATION pi = {};
      ASSERT_TRUE(CreateProcessW(exe, cmd.data(), NULL, NULL, FALSE, CREATE_NO_WINDOW, NULL, NULL, &si, &pi));
      CloseHandle(pi.hThread);
      procs[i] = pi.hProcess;
   }
   unset_env(L"CACHE_WIN32_CHILD");

   for (unsigned i = 0; i < 2; i++)
      ASSERT_EQ(WaitForSingleObject(ready, 30000), WAIT_OBJECT_0);
   SetEvent(start);

   ASSERT_EQ(WaitForMultipleObjects(2, procs, TRUE, 60000), WAIT_OBJECT_0);
   for (unsigned i = 0; i < 2; i++) {
      DWORD code = 1;
      GetExitCodeProcess(procs[i], &code);
      EXPECT_EQ(code, 0u) << "racer " << i;
      CloseHandle(procs[i]);
   }
   CloseHandle(ready);
   CloseHandle(start);
   unset_env(L"CACHE_WIN32_READY");
   unset_env(L"CACHE_WIN32_START");
   unset_env(L"MESA_SHADER_CACHE_MAX_SIZE");

   std::error_code ec;
   EXPECT_TRUE(fs::is_regular_file(sf_dir() / "foz_g2.foz", ec));
   EXPECT_FALSE(fs::exists(sf_dir() / "foz_g3.foz", ec)) << "no double-rollover g3";

   struct disk_cache *check = disk_cache_create(gpu_name, driver_id, 0);
   ASSERT_TRUE(check && !check->path_init_failed);
   cache_key key;
   for (unsigned c = 0; c < 2; c++) {
      for (unsigned i = 0; i < 3; i++) {
         std::vector<uint8_t> data = make_data(0xF100 + c * 16 + i, 5 * 1024);
         disk_cache_compute_key(check, data.data(), data.size(), key);
         EXPECT_TRUE(holds(check, key, data)) << "racer " << c << " entry " << i;
      }
   }
   disk_cache_destroy(check);
   os_unset_option("MESA_SHADER_CACHE_MAX_SIZE");
}

TEST_F(CacheWin32SingleFile, MidCreationCrashRecovery)
{
   os_set_option("MESA_SHADER_CACHE_MAX_SIZE", "64K", true);

   /* Seed g1 with 4 entries (~20 KiB). */
   std::vector<std::vector<uint8_t>> g1_data;
   std::vector<std::array<uint8_t, CACHE_KEY_SIZE>> g1_keys(4);
   {
      struct disk_cache *c = disk_cache_create(gpu_name, driver_id, 0);
      ASSERT_TRUE(c && !c->path_init_failed);
      for (unsigned i = 0; i < 4; i++) {
         g1_data.push_back(make_data(0xF200 + i, 5 * 1024));
         put(c, g1_data.back(), g1_keys[i].data());
      }
      disk_cache_wait_for_idle(c);
      disk_cache_destroy(c);
   }

   /* Case A (pre-commit): 0-byte foz_g2.foz without _idx, while foz_state is still at g1. */
   {
      std::ofstream(sf_dir() / "foz_g2.foz", std::ios::binary | std::ios::trunc);
      struct disk_cache *c = disk_cache_create(gpu_name, driver_id, 0);
      ASSERT_TRUE(c && !c->path_init_failed);
      for (unsigned i = 0; i < 4; i++)
         EXPECT_TRUE(holds(c, g1_keys[i].data(), g1_data[i])) << "case A entry " << i;
      disk_cache_destroy(c);
   }

   /* Case B (pre-commit): valid 16-byte foz_g2.foz without _idx, then trigger real rollover to g2. */
   {
      std::ofstream f(sf_dir() / "foz_g2.foz", std::ios::binary | std::ios::trunc);
      f.write((const char *)foz_file::magic, sizeof(foz_file::magic));
   }
   /* Case C (pre-commit): truncated 8-byte foz_g2_idx.foz. */
   {
      std::ofstream f(sf_dir() / "foz_g2_idx.foz", std::ios::binary | std::ios::trunc);
      f.write((const char *)foz_file::magic, 8);
   }
   {
      struct disk_cache *c = disk_cache_create(gpu_name, driver_id, 0);
      ASSERT_TRUE(c && !c->path_init_failed);
      for (unsigned i = 0; i < 4; i++)
         EXPECT_TRUE(holds(c, g1_keys[i].data(), g1_data[i])) << "case B/C entry " << i;

      /* Push past 32 KiB: must cleanly recreate g2 with valid headers and preserve g1 as prev. */
      cache_key k;
      for (unsigned i = 0; i < 4; i++)
         put(c, make_data(0xF300 + i, 5 * 1024), k);
      disk_cache_wait_for_idle(c);
      for (unsigned i = 0; i < 4; i++)
         EXPECT_TRUE(holds(c, g1_keys[i].data(), g1_data[i])) << "g1 preserved after clean g2 rollover " << i;
      EXPECT_TRUE(holds(c, k, make_data(0xF303, 5 * 1024)));
      disk_cache_destroy(c);
   }

   /* Case D (post-commit): foz_state is at g2, simulate un-deleted stray legacy foz_cache.foz. */
   {
      std::ofstream(sf_dir() / "foz_cache.foz", std::ios::binary | std::ios::trunc)
         .write((const char *)foz_file::magic, sizeof(foz_file::magic));
      std::ofstream(sf_dir() / "foz_cache_idx.foz", std::ios::binary | std::ios::trunc)
         .write((const char *)foz_file::magic, sizeof(foz_file::magic));
      struct disk_cache *c = disk_cache_create(gpu_name, driver_id, 0);
      ASSERT_TRUE(c && !c->path_init_failed);
      for (unsigned i = 0; i < 4; i++)
         EXPECT_TRUE(holds(c, g1_keys[i].data(), g1_data[i])) << "case D g1 entry " << i;
      disk_cache_destroy(c);
   }
   std::error_code ec;
   EXPECT_FALSE(fs::exists(sf_dir() / "foz_cache.foz", ec)) << "post-commit startup swept stray g0";
   os_unset_option("MESA_SHADER_CACHE_MAX_SIZE");
}

TEST_F(CacheWin32SingleFile, MeasuredRetentionAcrossTwoRollovers)
{
   os_set_option("MESA_SHADER_CACHE_MAX_SIZE", "64K", true);

   const unsigned hot_count = 4;
   const unsigned cold_count = 6;
   const size_t hot_size = 3 * 1024;
   const size_t cold_size = 3 * 1024;
   std::vector<std::vector<uint8_t>> hot_data, cold_data, g2_data;
   std::vector<std::array<uint8_t, CACHE_KEY_SIZE>> hot_keys(hot_count), cold_keys(cold_count);

   struct disk_cache *c = disk_cache_create(gpu_name, driver_id, 0);
   ASSERT_TRUE(c && !c->path_init_failed);

   /* Populate g1 with 4 hot + 6 cold entries (~30 KiB <= 32 KiB). */
   for (unsigned i = 0; i < hot_count; i++) {
      hot_data.push_back(make_data(0xF400 + i, hot_size));
      put(c, hot_data.back(), hot_keys[i].data());
   }
   for (unsigned i = 0; i < cold_count; i++) {
      cold_data.push_back(make_data(0xF500 + i, cold_size));
      put(c, cold_data.back(), cold_keys[i].data());
   }
   disk_cache_wait_for_idle(c);

   /* Trigger rollover #1 (g1 -> g2) with one new entry. */
   cache_key roll1_key;
   std::vector<uint8_t> roll1_data = make_data(0xF600, 4 * 1024);
   put(c, roll1_data, roll1_key);
   disk_cache_wait_for_idle(c);
   ASSERT_EQ(foz_of(c)->active.gen, 2u);

   /* Touch hot entries during g2 (triggering async promotion g1 -> g2), leave cold entries untouched. */
   for (unsigned i = 0; i < hot_count; i++)
      EXPECT_TRUE(holds(c, hot_keys[i].data(), hot_data[i])) << "hot entry " << i << " readable in g2";
   disk_cache_wait_for_idle(c);

   /* Fill remaining g2 headroom to trigger rollover #2 (g2 -> g3, retiring g1). */
   std::vector<std::array<uint8_t, CACHE_KEY_SIZE>> g2_keys;
   for (unsigned i = 0; i < 6; i++) {
      g2_data.push_back(make_data(0xF700 + i, 4 * 1024));
      g2_keys.emplace_back();
      put(c, g2_data.back(), g2_keys.back().data());
   }
   disk_cache_wait_for_idle(c);
   EXPECT_GE(foz_of(c)->active.gen, 3u);
   disk_cache_destroy(c);

   /* Reopen fresh and measure exact survival counts across two rollovers. */
   struct disk_cache *fresh = disk_cache_create(gpu_name, driver_id, 0);
   ASSERT_TRUE(fresh && !fresh->path_init_failed);

   unsigned hot_survived = 0, cold_survived = 0, g2_survived = 0;
   for (unsigned i = 0; i < hot_count; i++) {
      if (holds(fresh, hot_keys[i].data(), hot_data[i]))
         hot_survived++;
   }
   for (unsigned i = 0; i < cold_count; i++) {
      if (holds(fresh, cold_keys[i].data(), cold_data[i]))
         cold_survived++;
   }
   for (unsigned i = 0; i < g2_data.size(); i++) {
      if (holds(fresh, g2_keys[i].data(), g2_data[i]))
         g2_survived++;
   }
   disk_cache_destroy(fresh);

   uint64_t total_data_bytes = 0;
   std::error_code ec;
   for (const fs::directory_entry &e : fs::directory_iterator(sf_dir(), ec)) {
      std::string name = e.path().filename().string();
      if (name.rfind("foz_g", 0) == 0 && name.find("_idx") == std::string::npos)
         total_data_bytes += e.file_size(ec);
   }

   printf("numbered-gen retention after 2 rollovers: hot %u/%u, cold %u/%u, g2 %u/%zu, total_data_bytes=%llu\n",
          hot_survived, hot_count, cold_survived, cold_count, g2_survived, g2_data.size(),
          (unsigned long long)total_data_bytes);
   RecordProperty("retention_hot", std::to_string(hot_survived) + "/" + std::to_string(hot_count));
   RecordProperty("retention_cold", std::to_string(cold_survived) + "/" + std::to_string(cold_count));
   RecordProperty("retention_g2", std::to_string(g2_survived) + "/" + std::to_string(g2_data.size()));

   EXPECT_EQ(hot_survived, hot_count) << "all promoted hot entries survive g1 retirement";
   EXPECT_EQ(cold_survived, 0u) << "untouched cold entries retired with g1";
   EXPECT_EQ(g2_survived, g2_data.size()) << "all g2/g3 entries survive";
   EXPECT_LE(total_data_bytes, 64u * 1024) << "total on-disk generation data stays within max_size";
   EXPECT_FALSE(fs::exists(sf_dir() / "foz_g1.foz", ec)) << "g1 retired after g2 -> g3";

   os_unset_option("MESA_SHADER_CACHE_MAX_SIZE");
}

TEST_F(CacheWin32SingleFile, ThreeProcessDeletePendingImmunity)
{
   os_set_option("MESA_SHADER_CACHE_MAX_SIZE", "64K", true);
   set_env(L"MESA_SHADER_CACHE_MAX_SIZE", L"64K");

   /* Seed g1 with an entry that Process B will keep reading. */
   const unsigned held_seed = 0xF800;
   {
      struct disk_cache *seed = disk_cache_create(gpu_name, driver_id, 0);
      ASSERT_TRUE(seed && !seed->path_init_failed);
      cache_key k;
      put(seed, make_data(held_seed, 4 * 1024), k);
      disk_cache_wait_for_idle(seed);
      disk_cache_destroy(seed);
   }

   /* Spawn Process B holding g1 open. */
   const std::wstring suffix = std::to_wstring(GetCurrentProcessId()) + L"-delpend";
   const std::wstring ready_name = L"Local\\mesa-cache-dp-ready-" + suffix;
   const std::wstring stop_name = L"Local\\mesa-cache-dp-stop-" + suffix;
   HANDLE ready = CreateEventW(NULL, TRUE, FALSE, ready_name.c_str());
   HANDLE stop = CreateEventW(NULL, TRUE, FALSE, stop_name.c_str());
   ASSERT_TRUE(ready && stop);
   set_env(L"CACHE_WIN32_READY", ready_name);
   set_env(L"CACHE_WIN32_START", stop_name);
   set_env(L"CACHE_WIN32_CHECK_SEED", std::to_wstring(held_seed));

   wchar_t exe[MAX_PATH];
   DWORD exe_len = GetModuleFileNameW(NULL, exe, MAX_PATH);
   ASSERT_TRUE(exe_len > 0 && exe_len < MAX_PATH);
   STARTUPINFOW si = {};
   si.cb = sizeof(si);
   std::wstring cmdB = L"\"" + std::wstring(exe) +
                       L"\" --gtest_filter=CacheWin32Child.DISABLED_HoldOpen --gtest_also_run_disabled_tests";
   PROCESS_INFORMATION piB = {};
   ASSERT_TRUE(CreateProcessW(exe, cmdB.data(), NULL, NULL, FALSE, CREATE_NO_WINDOW, NULL, NULL, &si, &piB));
   CloseHandle(piB.hThread);
   ASSERT_EQ(WaitForSingleObject(ready, 30000), WAIT_OBJECT_0);

   /* Process A rolls g1 -> g2 -> g3 while Process B still holds g1 open (g1 unlinked/DELETE_PENDING). */
   const unsigned latest_seed = 0xF910;
   {
      struct disk_cache *a = disk_cache_create(gpu_name, driver_id, 0);
      ASSERT_TRUE(a && !a->path_init_failed);
      cache_key k;
      for (unsigned i = 0; i < 16; i++)
         put(a, make_data(0xF900 + i, 6 * 1024), k);
      put(a, make_data(latest_seed, 6 * 1024), k);
      disk_cache_wait_for_idle(a);
      EXPECT_GE(foz_of(a)->active.gen, 3u);
      disk_cache_destroy(a);
   }

   /* Launch fresh Process C while Process B STILL holds unlinked g1 open. */
   set_env(L"CACHE_WIN32_CHECK_SEED", std::to_wstring(latest_seed));
   std::wstring cmdC = L"\"" + std::wstring(exe) +
                       L"\" --gtest_filter=CacheWin32Child.DISABLED_FreshChecker --gtest_also_run_disabled_tests";
   PROCESS_INFORMATION piC = {};
   ASSERT_TRUE(CreateProcessW(exe, cmdC.data(), NULL, NULL, FALSE, CREATE_NO_WINDOW, NULL, NULL, &si, &piC));
   CloseHandle(piC.hThread);
   ASSERT_EQ(WaitForSingleObject(piC.hProcess, 30000), WAIT_OBJECT_0);
   DWORD codeC = 1;
   GetExitCodeProcess(piC.hProcess, &codeC);
   EXPECT_EQ(codeC, 0u) << "Process C must start and read cleanly despite DELETE_PENDING g1";
   CloseHandle(piC.hProcess);

   /* Release Process B: it verifies g1 stayed readable, then exits, letting NTFS reclaim g1. */
   SetEvent(stop);
   ASSERT_EQ(WaitForSingleObject(piB.hProcess, 30000), WAIT_OBJECT_0);
   DWORD codeB = 1;
   GetExitCodeProcess(piB.hProcess, &codeB);
   EXPECT_EQ(codeB, 0u) << "Process B must keep reading held g1 without error";
   CloseHandle(piB.hProcess);
   CloseHandle(ready);
   CloseHandle(stop);
   unset_env(L"CACHE_WIN32_READY");
   unset_env(L"CACHE_WIN32_START");
   unset_env(L"CACHE_WIN32_CHECK_SEED");
   unset_env(L"MESA_SHADER_CACHE_MAX_SIZE");

   std::error_code ec;
   EXPECT_FALSE(fs::exists(sf_dir() / "foz_g1.foz", ec)) << "g1 disappears once Process B closes";
   os_unset_option("MESA_SHADER_CACHE_MAX_SIZE");
}

static std::atomic<bool> g_fail_next_write { false };

static bool
test_enospc_hook(const char *cache_path, uint64_t offset, uint32_t len)
{
   (void)cache_path;
   (void)offset;
   (void)len;
   return g_fail_next_write.load();
}

TEST_F(CacheWin32SingleFile, TornTailEnospcRollbackAndReadHardening)
{
   os_set_option("MESA_SHADER_CACHE_MAX_SIZE", "64K", true);

   struct disk_cache *c = disk_cache_create(gpu_name, driver_id, 0);
   ASSERT_TRUE(c && !c->path_init_failed);

   std::vector<uint8_t> d0 = make_data(0xFA00, 3 * 1024);
   std::vector<uint8_t> d1 = make_data(0xFA01, 3 * 1024);
   cache_key k0, k1;
   put(c, d0, k0);
   put(c, d1, k1);
   disk_cache_wait_for_idle(c);

   const uint64_t data_eof_before = size_on_disk(sf_dir() / "foz_g1.foz");
   const uint64_t idx_eof_before = size_on_disk(sf_dir() / "foz_g1_idx.foz");

   /* Simulated ENOSPC: write fails cleanly, EOF rolls back, no .full, 100% prior entries stay. */
   foz_set_write_fail_hook(test_enospc_hook);
   g_fail_next_write.store(true);
   std::vector<uint8_t> d_fail = make_data(0xFA02, 3 * 1024);
   cache_key k_fail;
   put(c, d_fail, k_fail);
   disk_cache_wait_for_idle(c);
   g_fail_next_write.store(false);
   foz_set_write_fail_hook(NULL);

   EXPECT_EQ(disk_cache_get(c, k_fail, NULL), nullptr);
   EXPECT_EQ(size_on_disk(sf_dir() / "foz_g1.foz"), data_eof_before) << "data EOF rolled back on ENOSPC";
   EXPECT_EQ(size_on_disk(sf_dir() / "foz_g1_idx.foz"), idx_eof_before) << "index EOF rolled back on ENOSPC";
   std::error_code ec;
   EXPECT_FALSE(fs::exists(sf_dir() / "foz_cache.foz.full", ec)) << "never emit .full";
   EXPECT_TRUE(holds(c, k0, d0));
   EXPECT_TRUE(holds(c, k1, d1));
   disk_cache_destroy(c);

   /* Torn tail (half-written data + half-written index) ignored cleanly on reopen. */
   {
      std::ofstream(sf_dir() / "foz_g1.foz", std::ios::binary | std::ios::app).write("TORN_DATA", 9);
      std::ofstream(sf_dir() / "foz_g1_idx.foz", std::ios::binary | std::ios::app).write("TORN_IDX", 8);
   }
   c = disk_cache_create(gpu_name, driver_id, 0);
   ASSERT_TRUE(c && !c->path_init_failed);
   EXPECT_TRUE(holds(c, k0, d0));
   EXPECT_TRUE(holds(c, k1, d1));
   disk_cache_destroy(c);

   /* Read hardening: corrupt header.crc == 0 and oversize payload_size both fail cleanly. */
   fs::path hard_dir = dir / "read_hardening";
   fs::create_directories(hard_dir, ec);
   foz_file::append(hard_dir, 0, 2, nullptr, "foz_g1");
   {
      std::fstream f(hard_dir / "foz_g1.foz", std::ios::binary | std::ios::in | std::ios::out);
      /* Entry 0 payload header starts at magic(16) + hex(40) = 56; zero header.crc at offset 56 + 8. */
      uint32_t zero = 0;
      f.seekp(16 + FOSSILIZE_BLOB_HASH_LENGTH + offsetof(struct foz_payload_header, crc));
      f.write((const char *)&zero, sizeof(zero));

      /* Entry 1 payload header: set payload_size to 0x7FFFFFFF (past EOF). */
      const uint64_t entry0_len = FOSSILIZE_BLOB_HASH_LENGTH + sizeof(struct foz_payload_header) + 16;
      uint32_t huge = 0x7FFFFFFFu;
      f.seekp(16 + entry0_len + FOSSILIZE_BLOB_HASH_LENGTH + offsetof(struct foz_payload_header, payload_size));
      f.write((const char *)&huge, sizeof(huge));
   }
   struct foz_db *hdb = foz_open(hard_dir.string().c_str(), 64 * 1024);
   ASSERT_NE(hdb, nullptr);
   EXPECT_FALSE(foz_file::finds(hdb, 0)) << "zeroed header.crc must NOT bypass CRC check";
   EXPECT_FALSE(foz_file::finds(hdb, 1)) << "oversize payload_size must fail bounds check without OOM";
   foz_close(hdb);

   os_unset_option("MESA_SHADER_CACHE_MAX_SIZE");
}

TEST_F(CacheWin32SingleFile, DefaultCapAnd64BitSizeParsing)
{
   /* Default cap scales to free space within [64 MiB, 4 GiB]. */
   struct disk_cache *def = disk_cache_create(gpu_name, driver_id, 0);
   ASSERT_TRUE(def && !def->path_init_failed);
   EXPECT_GE(def->max_size, 64ull * 1024 * 1024);
   EXPECT_LE(def->max_size, 4ull * 1024 * 1024 * 1024);
   EXPECT_EQ(foz_of(def)->max_size, def->max_size);
   disk_cache_destroy(def);

   /* 64-bit strtoull parsing: 4096M must not overflow 32-bit unsigned long on Windows. */
   os_set_option("MESA_SHADER_CACHE_MAX_SIZE", "4096M", true);
   struct disk_cache *big = disk_cache_create(gpu_name, driver_id, 0);
   os_unset_option("MESA_SHADER_CACHE_MAX_SIZE");
   ASSERT_TRUE(big && !big->path_init_failed);
   EXPECT_EQ(big->max_size, 4096ull * 1024 * 1024);
   disk_cache_destroy(big);
}

TEST_F(CacheWin32, TemporaryFileIsTheWriteLock)
{
   struct disk_cache *cache = disk_cache_create(gpu_name, driver_id, 0);
   ASSERT_TRUE(cache && !cache->path_init_failed);

   std::vector<uint8_t> data = make_data(7, 5000);
   cache_key key;
   disk_cache_compute_key(cache, data.data(), data.size(), key);
   fs::path entry = entry_path(cache, key);
   fs::path tmp = entry;
   tmp += L".tmp";
   std::error_code ec;
   fs::create_directories(entry.parent_path(), ec);

   /* Another writer holds the temporary file: this one leaves the entry to it. */
   HANDLE held = CreateFileW(tmp.c_str(), GENERIC_WRITE | DELETE, FILE_SHARE_READ, NULL, CREATE_ALWAYS,
                             FILE_ATTRIBUTE_NORMAL, NULL);
   ASSERT_NE(held, INVALID_HANDLE_VALUE);
   disk_cache_put(cache, key, data.data(), data.size(), NULL);
   disk_cache_wait_for_idle(cache);
   EXPECT_FALSE(fs::exists(entry, ec));
   EXPECT_EQ(cache->size->value, 0u);

   /* The writer died halfway: its temporary file stays and is no lock any more. */
   DWORD written;
   WriteFile(held, "partial", 7, &written, NULL);
   CloseHandle(held);
   disk_cache_put(cache, key, data.data(), data.size(), NULL);
   disk_cache_wait_for_idle(cache);

   EXPECT_TRUE(holds(cache, key, data));
   EXPECT_FALSE(fs::exists(tmp, ec));
   EXPECT_EQ(cache->size->value, scan(cache_dir()).size);

   disk_cache_destroy(cache);
}

TEST_F(CacheWin32, UnreadableEntryIsDeleted)
{
   struct disk_cache *cache = disk_cache_create(gpu_name, driver_id, 0);
   ASSERT_TRUE(cache && !cache->path_init_failed);

   std::vector<uint8_t> data = make_data(11, 5000);
   cache_key key;
   put(cache, data, key);
   disk_cache_wait_for_idle(cache);
   fs::path entry = entry_path(cache, key);
   ASSERT_TRUE(holds(cache, key, data));

   /* A damaged payload: its CRC no longer matches. */
   {
      std::fstream file(entry, std::ios::binary | std::ios::in | std::ios::out);
      file.seekg(-1, std::ios::end);
      char last = (char)file.get();
      file.seekp(-1, std::ios::end);
      file.put((char)(last ^ 0xff));
   }
   std::error_code ec;
   EXPECT_EQ(disk_cache_get(cache, key, NULL), nullptr);
   EXPECT_FALSE(fs::exists(entry, ec));
   EXPECT_EQ(cache->size->value, 0u);

   disk_cache_put(cache, key, data.data(), data.size(), NULL);
   disk_cache_wait_for_idle(cache);
   EXPECT_TRUE(holds(cache, key, data)) << "written again";
   EXPECT_EQ(cache->size->value, scan(cache_dir()).size);

   /* An entry cut to nothing goes as well. Its counted size, taken from the
    * length it has now, leaves the difference in the index.
    */
   fs::resize_file(entry, 0, ec);
   EXPECT_EQ(disk_cache_get(cache, key, NULL), nullptr);
   EXPECT_FALSE(fs::exists(entry, ec));

   disk_cache_put(cache, key, data.data(), data.size(), NULL);
   disk_cache_wait_for_idle(cache);
   EXPECT_TRUE(holds(cache, key, data)) << "written again";

   disk_cache_destroy(cache);
}

TEST_F(CacheWin32, DirectoryWithoutWriteAccessLeavesCacheOff)
{
   std::error_code ec;
   std::vector<uint8_t> data = make_data(13, 2000);
   cache_key key;

   /* The cache directory cannot be made. */
   fs::path read_only = dir / "read-only";
   fs::create_directories(read_only, ec);
   ASSERT_TRUE(set_dacl(read_only, L"FRFX"));
   set_env(L"MESA_SHADER_CACHE_DIR", read_only.wstring());

   struct disk_cache *cache = disk_cache_create(gpu_name, driver_id, 0);
   ASSERT_NE(cache, nullptr);
   EXPECT_TRUE(cache->path_init_failed);
   EXPECT_EQ(cache->type, DISK_CACHE_NONE);
   put(cache, data, key);
   disk_cache_wait_for_idle(cache);
   EXPECT_EQ(disk_cache_get(cache, key, NULL), nullptr);
   EXPECT_FALSE(fs::exists(read_only / CACHE_DIR_NAME, ec));
   disk_cache_destroy(cache);

   /* A cache that loses write access keeps its entries, unused: as on POSIX,
    * an index that does not open for writing leaves the cache off.
    */
   fs::path was_writable = dir / "was-writable";
   set_env(L"MESA_SHADER_CACHE_DIR", was_writable.wstring());
   cache = disk_cache_create(gpu_name, driver_id, 0);
   ASSERT_TRUE(cache && !cache->path_init_failed);
   put(cache, data, key);
   disk_cache_wait_for_idle(cache);
   ASSERT_TRUE(holds(cache, key, data));
   disk_cache_destroy(cache);

   ASSERT_TRUE(set_dacl(was_writable, L"FRFX"));
   cache = disk_cache_create(gpu_name, driver_id, 0);
   ASSERT_NE(cache, nullptr);
   EXPECT_TRUE(cache->path_init_failed);
   EXPECT_EQ(disk_cache_get(cache, key, NULL), nullptr);
   disk_cache_put(cache, key, data.data(), data.size(), NULL);
   disk_cache_wait_for_idle(cache);
   disk_cache_destroy(cache);

   EXPECT_TRUE(set_dacl(read_only, L"FA"));
   EXPECT_TRUE(set_dacl(was_writable, L"FA"));
}

TEST_F(CacheWin32, DirectoryNameOutsideAnsiCodePage)
{
   /* "zażółć-キャッシュ": the Polish letters fit code page 1250, the Japanese
    * ones no single-byte code page.
    */
   fs::path named = dir / L"zażółć-キャッシュ";
   set_env(L"MESA_SHADER_CACHE_DIR", named.wstring());

   struct disk_cache *cache = disk_cache_create(gpu_name, driver_id, 0);
   ASSERT_TRUE(cache && !cache->path_init_failed);

   std::vector<uint8_t> data = make_data(17, 2000);
   cache_key key;
   put(cache, data, key);
   disk_cache_wait_for_idle(cache);
   EXPECT_TRUE(holds(cache, key, data));

   std::error_code ec;
   EXPECT_TRUE(fs::is_directory(named / CACHE_DIR_NAME, ec));
   EXPECT_TRUE(fs::equivalent(fs::u8path(cache->path), named / CACHE_DIR_NAME, ec));
   EXPECT_EQ(scan(named / CACHE_DIR_NAME).entries, 1u);

   disk_cache_destroy(cache);
}

TEST_F(CacheWin32SingleFile, DatabaseTypeIsSingleFile)
{
   /* RADV keeps its built-in shaders in a custom cache of the database type. */
   struct disk_cache *custom = disk_cache_create_custom(gpu_name, driver_id, 0, "custom_cache", 64 * 1024);
   ASSERT_TRUE(custom && !custom->path_init_failed);
   EXPECT_EQ(custom->type, DISK_CACHE_SINGLE_FILE);
   EXPECT_EQ(custom->max_size, 64u * 1024);
   EXPECT_EQ(foz_of(custom)->max_size, 64u * 1024) << "the bound of the database";

   std::error_code ec;
   EXPECT_TRUE(fs::equivalent(fs::u8path(custom->path), dir / "custom_cache", ec));

   std::vector<uint8_t> data = make_data(19, 3000);
   cache_key key;
   put(custom, data, key);
   disk_cache_wait_for_idle(custom);
   EXPECT_TRUE(holds(custom, key, data));
   EXPECT_EQ(size_on_disk(dir / "custom_cache" / "foz_g1_idx.foz"), foz_magic_size + foz_index_record_size);

   /* The variables of the other types choose nothing on Windows: the
    * database type asked for by name is the default single-file cache, a
    * cache of its own.
    */
   os_set_option("MESA_DISK_CACHE_DATABASE", "true", true);
   struct disk_cache *cache = disk_cache_create(gpu_name, driver_id, 0);
   os_unset_option("MESA_DISK_CACHE_DATABASE");
   ASSERT_TRUE(cache && !cache->path_init_failed);
   EXPECT_EQ(cache->type, DISK_CACHE_SINGLE_FILE);
   EXPECT_TRUE(fs::equivalent(fs::u8path(cache->path), sf_dir(), ec));
   EXPECT_EQ(disk_cache_get(cache, key, NULL), nullptr) << "a cache of its own";
   disk_cache_destroy(cache);

   os_set_option("MESA_DISK_CACHE_SINGLE_FILE", "false", true);
   cache = disk_cache_create(gpu_name, driver_id, 0);
   os_unset_option("MESA_DISK_CACHE_SINGLE_FILE");
   ASSERT_TRUE(cache && !cache->path_init_failed);
   EXPECT_EQ(cache->type, DISK_CACHE_SINGLE_FILE) << "MESA_DISK_CACHE_SINGLE_FILE=false";
   disk_cache_destroy(cache);

   disk_cache_destroy(custom);
}

TEST_F(CacheWin32SingleFile, IsTheDefault)
{
   struct disk_cache *cache = disk_cache_create(gpu_name, driver_id, 0);
   ASSERT_TRUE(cache && !cache->path_init_failed);
   EXPECT_EQ(cache->type, DISK_CACHE_SINGLE_FILE);
   EXPECT_GE(foz_of(cache)->max_size, 64ull * 1024 * 1024) << "free-space scaled default floor";
   EXPECT_LE(foz_of(cache)->max_size, 4ull * 1024 * 1024 * 1024) << "free-space scaled default ceiling";

   std::error_code ec;
   EXPECT_TRUE(fs::equivalent(fs::u8path(cache->path), sf_dir(), ec)) << cache->path;
   EXPECT_TRUE(fs::is_regular_file(sf_dir() / "foz_state", ec));
   EXPECT_TRUE(fs::is_regular_file(sf_dir() / "foz_g1.foz", ec));
   EXPECT_TRUE(fs::is_regular_file(sf_dir() / "foz_g1_idx.foz", ec));

   std::vector<uint8_t> data = make_data(21, 5000);
   cache_key key;
   put(cache, data, key);
   disk_cache_wait_for_idle(cache);
   EXPECT_TRUE(holds(cache, key, data));
   disk_cache_destroy(cache);

   /* No multi-file cache beside it. */
   EXPECT_FALSE(fs::exists(dir / CACHE_DIR_NAME, ec));

   /* The GPU name is a directory name: what a file name cannot hold becomes '_'. */
   cache = disk_cache_create("AMD Radeon (TM) Graphics/x:1", driver_id, 0);
   ASSERT_TRUE(cache && !cache->path_init_failed);
   EXPECT_TRUE(fs::equivalent(fs::u8path(cache->path), sf_dir("AMD_Radeon__TM__Graphics_x_1"), ec))
      << cache->path;
   disk_cache_destroy(cache);

   /* The default directory, as for the multi-file cache. */
   const std::wstring saved = get_env(L"LOCALAPPDATA");
   fs::path local_app_data = dir / "LocalAppData";
   fs::create_directories(local_app_data, ec);
   unset_env(L"MESA_SHADER_CACHE_DIR");
   set_env(L"LOCALAPPDATA", local_app_data.wstring());
   cache = disk_cache_create(gpu_name, driver_id, 0);
   if (!saved.empty())
      set_env(L"LOCALAPPDATA", saved);
   else
      unset_env(L"LOCALAPPDATA");
   ASSERT_TRUE(cache && !cache->path_init_failed);
   EXPECT_TRUE(fs::equivalent(fs::u8path(cache->path), local_app_data / CACHE_DIR_NAME_SF / gpu_name, ec))
      << cache->path;
   disk_cache_destroy(cache);

   /* A directory name that no single-byte code page holds. */
   fs::path named = dir / L"シェーダー-šéδ";
   set_env(L"MESA_SHADER_CACHE_DIR", named.wstring());
   cache = disk_cache_create(gpu_name, driver_id, 0);
   ASSERT_TRUE(cache && !cache->path_init_failed);
   put(cache, data, key);
   disk_cache_wait_for_idle(cache);
   EXPECT_TRUE(holds(cache, key, data));
   disk_cache_destroy(cache);
   EXPECT_EQ(size_on_disk(named / CACHE_DIR_NAME_SF / gpu_name / "foz_g1_idx.foz"),
             foz_magic_size + foz_index_record_size);
}

/* amdgpu-wddm BD-216: the cost that the single-file cache removes. A
 * multi-file cache opens a file for each entry it reads or writes; Microsoft
 * Defender scans a file at each open (about 7 ms each on the BC-250, 7179
 * opens at a CS2 start). The single-file cache opens its files when an
 * instance starts and none after, for any number of entries.
 */
TEST_F(CacheWin32SingleFile, OpensItsFilesOncePerInstance)
{
   ASSERT_TRUE(open_counter::install()) << "no CreateFileW import in this executable to count";

   /* The counter sees the CRT's opens. */
   open_counter::start(dir);
   FILE *probe = _wfopen((dir / "probe").c_str(), L"wb");
   ASSERT_NE(probe, nullptr);
   fclose(probe);
   ASSERT_EQ(open_counter::stop(), 1u) << "the counter's positive control";

   const unsigned num_entries = 500;
   std::vector<std::vector<uint8_t>> entries;
   for (unsigned i = 0; i < num_entries; i++)
      entries.push_back(make_data(0x7000 + i, 2000 + (i * 41) % 6000));

   /* What N compiles do: N misses, N puts, and N hits after them. */
   std::string sf_paths;
   auto workload = [&](unsigned *first_instance, unsigned *second_instance, const fs::path &counted) {
      cache_key key;
      open_counter::start(counted);
      struct disk_cache *cache = disk_cache_create(gpu_name, driver_id, 0);
      ASSERT_TRUE(cache && !cache->path_init_failed);
      for (const std::vector<uint8_t> &data : entries) {
         disk_cache_compute_key(cache, data.data(), data.size(), key);
         EXPECT_EQ(disk_cache_get(cache, key, NULL), nullptr);
         disk_cache_put(cache, key, data.data(), data.size(), NULL);
      }
      disk_cache_wait_for_idle(cache);
      for (const std::vector<uint8_t> &data : entries) {
         disk_cache_compute_key(cache, data.data(), data.size(), key);
         EXPECT_TRUE(holds(cache, key, data));
      }
      disk_cache_destroy(cache);
      sf_paths = open_counter::paths();
      *first_instance = open_counter::stop();

      /* The next start of the application: N hits. */
      open_counter::start(counted);
      cache = disk_cache_create(gpu_name, driver_id, 0);
      ASSERT_TRUE(cache && !cache->path_init_failed);
      for (const std::vector<uint8_t> &data : entries) {
         disk_cache_compute_key(cache, data.data(), data.size(), key);
         EXPECT_TRUE(holds(cache, key, data));
      }
      disk_cache_destroy(cache);
      *second_instance = open_counter::stop();
   };

   unsigned sf_first = 0, sf_second = 0;
   workload(&sf_first, &sf_second, dir / CACHE_DIR_NAME_SF);
   ASSERT_FALSE(HasFailure());
   const std::string sf_first_paths = sf_paths;

   os_set_option("MESA_DISK_CACHE_MULTI_FILE", "true", true);
   unsigned mf_first = 0, mf_second = 0;
   workload(&mf_first, &mf_second, dir / CACHE_DIR_NAME);
   os_unset_option("MESA_DISK_CACHE_MULTI_FILE");

   printf("BD-216 file opens for %u entries: single-file %u then %u, multi-file %u then %u\n", num_entries,
          sf_first, sf_second, mf_first, mf_second);
   RecordProperty("single_file_opens", std::to_string(sf_first) + "," + std::to_string(sf_second));
   RecordProperty("multi_file_opens", std::to_string(mf_first) + "," + std::to_string(mf_second));

   /* foz_state, active data+idx (and prev data+idx if present), plus shared index: <= 6 opens. */
   EXPECT_LE(sf_first, 6u) << "foz_state, g1 data+idx and index, once; opened:\n" << sf_first_paths;
   EXPECT_LE(sf_second, 6u) << "foz_state, g1 data+idx and index, once";
   EXPECT_GE(mf_first, 2 * num_entries) << "the control: a file for each put and each hit";
   EXPECT_GE(mf_second, num_entries) << "the control: a file for each hit";
}

TEST_F(CacheWin32SingleFile, ProcessesWriteAtOnceIntoAnOpenDatabase)
{
   /* This instance stays open while the writers put their entries; it reads
    * what they wrote through the index it already holds.
    */
   struct disk_cache *held = disk_cache_create(gpu_name, driver_id, 0);
   ASSERT_TRUE(held && !held->path_init_failed);
   ASSERT_EQ(held->type, DISK_CACHE_SINGLE_FILE);

   run_writers(dir);
   ASSERT_FALSE(HasFailure());

   struct disk_cache *fresh = disk_cache_create(gpu_name, driver_id, 0);
   ASSERT_TRUE(fresh && !fresh->path_init_failed);

   cache_key key;
   for (struct disk_cache *cache : { held, fresh }) {
      const char *which = cache == held ? "held instance" : "new instance";
      for (unsigned i = 0; i < num_shared; i++) {
         std::vector<uint8_t> data = shared_data(i);
         disk_cache_compute_key(cache, data.data(), data.size(), key);
         EXPECT_TRUE(holds(cache, key, data)) << which << ", shared entry " << i;
      }
      for (unsigned child = 0; child < num_writers; child++) {
         for (unsigned i = 0; i < num_unique; i++) {
            std::vector<uint8_t> data = unique_data(child, i);
            disk_cache_compute_key(cache, data.data(), data.size(), key);
            EXPECT_TRUE(holds(cache, key, data)) << which << ", child " << child << " entry " << i;
         }
      }
   }

   EXPECT_EQ(size_on_disk(sf_dir() / "foz_g1_idx.foz"),
             foz_magic_size + (num_shared + num_writers * num_unique) * foz_index_record_size)
      << "each entry written once";

   disk_cache_destroy(fresh);
   disk_cache_destroy(held);
}

TEST_F(CacheWin32SingleFile, ThreadsOfOneInstance)
{
   struct disk_cache *cache = disk_cache_create(gpu_name, driver_id, 0);
   ASSERT_TRUE(cache && !cache->path_init_failed);

   const unsigned num_threads = 8, per_thread = 40;
   std::atomic<unsigned> missing { 0 };
   std::atomic<unsigned> arrived { 0 };
   std::vector<std::thread> threads;
   for (unsigned t = 0; t < num_threads; t++) {
      threads.emplace_back([&, t] {
         cache_key key;
         for (unsigned i = 0; i < per_thread; i++)
            put(cache, make_data(0x9000 + t * per_thread + i, 1500 + i * 97), key);
         disk_cache_wait_for_idle(cache);

         /* Everyone's entries, once all have put theirs. */
         arrived++;
         while (arrived.load() < num_threads)
            std::this_thread::yield();
         disk_cache_wait_for_idle(cache);
         for (unsigned j = 0; j < num_threads * per_thread; j++) {
            std::vector<uint8_t> data = make_data(0x9000 + j, 1500 + (j % per_thread) * 97);
            disk_cache_compute_key(cache, data.data(), data.size(), key);
            if (!holds(cache, key, data))
               missing++;
         }
      });
   }
   for (std::thread &thread : threads)
      thread.join();

   EXPECT_EQ(missing.load(), 0u);
   EXPECT_EQ(size_on_disk(sf_dir() / "foz_g1_idx.foz"),
             foz_magic_size + num_threads * per_thread * foz_index_record_size);
   disk_cache_destroy(cache);
}

TEST_F(CacheWin32SingleFile, SizeBound)
{
   os_set_option("MESA_SHADER_CACHE_MAX_SIZE", "1M", true);
   const uint64_t bound = 1024 * 1024;
   const size_t entry_size = 64 * 1024;
   const unsigned num_entries = 40;

   struct disk_cache *a = disk_cache_create(gpu_name, driver_id, 0);
   ASSERT_TRUE(a && !a->path_init_failed);
   ASSERT_EQ(foz_of(a)->max_size, bound);

   cache_key key;
   std::vector<std::array<uint8_t, CACHE_KEY_SIZE>> keys;
   for (unsigned i = 0; i < num_entries; i++) {
      put(a, make_data(0xA000 + i, entry_size), key);
      keys.emplace_back();
      memcpy(keys.back().data(), key, CACHE_KEY_SIZE);
   }
   disk_cache_wait_for_idle(a);

   /* With numbered generations, writes past the bound roll over instead of refusing writes or wiping to zero. */
   EXPECT_GE(foz_of(a)->active.gen, 3u) << "rolled through multiple generations";
   EXPECT_TRUE(holds(a, keys.back().data(), make_data(0xA000 + num_entries - 1, entry_size)))
      << "most recent entry stays readable";
   std::error_code ec;
   EXPECT_FALSE(fs::exists(sf_dir() / "foz_cache.foz.full", ec)) << "no .full lockout marker";

   uint64_t total_data = 0;
   for (const fs::directory_entry &e : fs::directory_iterator(sf_dir(), ec)) {
      std::string name = e.path().filename().string();
      if (name.rfind("foz_g", 0) == 0 && name.find("_idx") == std::string::npos)
         total_data += e.file_size(ec);
   }
   EXPECT_LE(total_data, bound) << "active + prev stay within max_size";

   disk_cache_destroy(a);

   /* Reopening preserves active + prev generations rather than wiping to zero. */
   struct disk_cache *c = disk_cache_create(gpu_name, driver_id, 0);
   ASSERT_TRUE(c && !c->path_init_failed);
   EXPECT_TRUE(holds(c, keys.back().data(), make_data(0xA000 + num_entries - 1, entry_size)))
      << "recent entries survive restart";
   disk_cache_destroy(c);

   os_unset_option("MESA_SHADER_CACHE_MAX_SIZE");
}

/* A database that many programs and driver builds have filled has hundreds of thousands of index records (650,000 in
 * the account of a test machine), and each cache open reads all of them. An allocation for each record made that
 * open slow where the heap is instrumented (Application Verifier: 47 s for a D3D12 device), and its close as slow.
 */
TEST_F(CacheWin32SingleFile, LargeIndexOpensWithoutAnAllocationPerRecord)
{
   const uint64_t num_entries = 100000;
   std::error_code ec;
   fs::create_directories(sf_dir(), ec);
   foz_file::append(sf_dir(), 0, num_entries);
   ASSERT_EQ(size_on_disk(sf_dir() / "foz_g1_idx.foz"), foz_magic_size + num_entries * foz_index_record_size);

   unsigned before = heap_busy_blocks();
   struct disk_cache *cache = disk_cache_create(gpu_name, driver_id, 0);
   unsigned held = heap_busy_blocks() - before;
   ASSERT_TRUE(cache && !cache->path_init_failed);
   ASSERT_EQ(cache->type, DISK_CACHE_SINGLE_FILE);

   RecordProperty("heap_blocks_held", std::to_string(held));
   EXPECT_LT(held, 1000u) << "heap blocks that the open of " << num_entries << " index records holds";

   struct foz_db *db = foz_of(cache);
   for (uint64_t i = 0; i < num_entries; i += 997)
      EXPECT_TRUE(foz_file::holds_entry(db, i));
   EXPECT_TRUE(foz_file::holds_entry(db, num_entries - 1)) << "the last record";
   EXPECT_FALSE(foz_file::holds_entry(db, num_entries)) << "a key that the index does not have";

   disk_cache_destroy(cache);
}

/* The records that other processes add while the database is open: every lookup that misses reads them, a record
 * that is not complete yet waits for its end, a corrupt record stops the parse, and of two records with one key
 * the later one counts.
 */
TEST_F(CacheWin32SingleFile, IndexRecordsAddedWhileOpen)
{
   struct disk_cache *cache = disk_cache_create(gpu_name, driver_id, 0);
   ASSERT_TRUE(cache && !cache->path_init_failed);
   struct foz_db *db = foz_of(cache);

   /* Another writer's entries, one record cut in two. */
   foz_file::append(sf_dir(), 100, 10);
   std::string record;
   foz_file::append(sf_dir(), 110, 1, &record);
   foz_file::append_index_bytes(sf_dir(), record.substr(0, 30));
   for (uint64_t i = 100; i < 110; i++)
      EXPECT_TRUE(foz_file::holds_entry(db, i)) << "a record added while open";
   EXPECT_FALSE(foz_file::holds_entry(db, 110)) << "a record without its end";
   foz_file::append_index_bytes(sf_dir(), record.substr(30));
   EXPECT_TRUE(foz_file::holds_entry(db, 110)) << "the same record, complete";

   /* A later record of entry 101's key points at entry 120's payload. */
   std::string later;
   foz_file::append(sf_dir(), 120, 1, &later);
   uint64_t offset;
   memcpy(&offset, later.data() + later.size() - sizeof(offset), sizeof(offset));
   foz_file::append_index_bytes(sf_dir(), foz_file::index_record(foz_file::key_of(101), offset));
   EXPECT_FALSE(foz_file::holds_entry(db, 999)) << "a miss, which reads the new record";
   size_t size = 0;
   uint8_t cache_key[BLAKE3_KEY_LEN] = {};
   memcpy(cache_key, foz_file::key_of(101).data(), foz_file::key_of(101).size());
   void *data = foz_read_entry(db, cache_key, &size);
   const std::array<uint64_t, 2> payload_120 = foz_file::payload_of(120);
   EXPECT_TRUE(data && size == sizeof(payload_120) && memcmp(data, payload_120.data(), size) == 0)
      << "the later record of a key counts";
   free(data);

   /* A corrupt record (a payload that is not an offset) and a good one after it. */
   foz_file::append_index_bytes(sf_dir(), foz_file::index_record(foz_file::key_of(130), 16, 4));
   foz_file::append(sf_dir(), 131, 1);
   EXPECT_FALSE(foz_file::holds_entry(db, 131)) << "nothing after a corrupt record";
   EXPECT_TRUE(foz_file::holds_entry(db, 100)) << "the entries before it stay";

   disk_cache_destroy(cache);
}

/* A process killed while it writes an index record leaves a part of the record, and the records that later writers
 * append after it are out of step: the parse stops at the part, and every lookup that misses starts the parse there
 * again. Each such lookup reads one record, as before the index loaded in blocks, and allocates nothing.
 */
TEST_F(CacheWin32SingleFile, DamagedIndexKeepsLookupsCheap)
{
   ASSERT_TRUE(work_counter::install()) << "no HeapAlloc, HeapReAlloc or ReadFile import in this executable to count";
   std::error_code ec;
   fs::create_directories(sf_dir(), ec);
   foz_file::append(sf_dir(), 0, 100);
   struct disk_cache *cache = disk_cache_create(gpu_name, driver_id, 0);
   ASSERT_TRUE(cache && !cache->path_init_failed);
   struct foz_db *db = foz_of(cache);

   /* The positive control of the counter: a lookup that misses reads the records that another writer added, and
    * their entries.
    */
   const uint64_t added = 2048;
   foz_file::append(sf_dir(), 100, added);
   work_counter::start();
   bool found = foz_file::finds(db, 1000000);
   work_counter::stop();
   EXPECT_FALSE(found);
   EXPECT_GE(work_counter::heap_bytes.load(), added * sizeof(struct foz_db_entry));
   EXPECT_GE(work_counter::read_bytes.load(), added * foz_index_record_size);
   EXPECT_TRUE(foz_file::holds_entry(db, 100 + added - 1));

   /* The part of a record, and many records after it. */
   const uint64_t first_after = 100 + added + 1, num_after = 20000;
   std::string record;
   foz_file::append(sf_dir(), 100 + added, 1, &record);
   foz_file::append_index_bytes(sf_dir(), record.substr(0, 30));
   foz_file::append(sf_dir(), first_after, num_after);

   const unsigned misses = 50;
   unsigned hits = 0;
   work_counter::start();
   for (unsigned i = 0; i < misses; i++)
      hits += foz_file::finds(db, 2000000 + i);
   work_counter::stop();
   const uint64_t miss_heap = work_counter::heap_bytes, miss_read = work_counter::read_bytes;
   RecordProperty("heap_bytes_per_miss", std::to_string(miss_heap / misses));
   RecordProperty("read_bytes_per_miss", std::to_string(miss_read / misses));
   EXPECT_EQ(hits, 0u);
   EXPECT_LT(miss_heap, misses * 1024ull) << "heap bytes of " << misses << " lookups that miss";
   EXPECT_LT(miss_read, misses * 8192ull) << "bytes read from the index by " << misses << " lookups that miss";

   EXPECT_TRUE(foz_file::holds_entry(db, 0)) << "the entries before the part stay";
   EXPECT_FALSE(foz_file::holds_entry(db, first_after)) << "the records after the part are out of step";

   /* A write starts with the same parse. */
   const std::array<uint64_t, 2> blob = { 1, 2 };
   const foz_file::key k = foz_file::key_of(3000000);
   uint8_t cache_key[BLAKE3_KEY_LEN] = {};
   memcpy(cache_key, k.data(), k.size());
   work_counter::start();
   bool written = foz_write_entry(db, cache_key, blob.data(), sizeof(blob));
   work_counter::stop();
   EXPECT_TRUE(written);
   EXPECT_LT(work_counter::heap_bytes.load(), 512u * 1024) << "heap bytes of a write";
   EXPECT_LT(work_counter::read_bytes.load(), 64u * 1024) << "bytes read by a write";

   disk_cache_destroy(cache);
}

/* The entries of one parse of the index are one allocation, whose count is an unsigned int. A count past it, which
 * needs 256 GiB of records after the parse position, is refused.
 */
TEST(CacheWin32FozIndex, RecordCountFitsOneAllocation)
{
   const uint64_t start = foz_magic_size, record = foz_index_record_size;
   EXPECT_EQ(foz_index_records_to_parse(start, start), 0u);
   EXPECT_EQ(foz_index_records_to_parse(start, start + 5 * record + 30), 5u) << "a record without its end waits";
   EXPECT_EQ(foz_index_records_to_parse(start + record, start), 0u) << "a position past the end";
   EXPECT_EQ(foz_index_records_to_parse(start, start + UINT32_MAX * record), (uint64_t)UINT32_MAX);
   EXPECT_EQ(foz_index_records_to_parse(start, start + (UINT32_MAX + 1ull) * record), 0u);
   EXPECT_EQ(foz_index_records_to_parse(start, start + (UINT32_MAX + 6ull) * record), 0u)
      << "a count that an unsigned int would hold as 5";
}

/* RADV opens a cache for each physical device of each Vulkan instance, and the D3D12 driver on it creates an instance
 * for each device and each adapter query: one process opens the same directory many times, often at the same time.
 * Those opens share one database, whose files open once and whose index loads once.
 */
TEST_F(CacheWin32SingleFile, CachesOfAProcessShareTheDatabase)
{
   ASSERT_TRUE(open_counter::install()) << "no CreateFileW import in this executable to count";
   std::error_code ec;
   fs::create_directories(sf_dir(), ec);
   foz_file::append(sf_dir(), 0, 20000);
   const fs::path data_file = sf_dir() / "foz_g1.foz", index_file = sf_dir() / "foz_g1_idx.foz";

   open_counter::start(sf_dir());
   struct disk_cache *a = disk_cache_create(gpu_name, driver_id, 0);
   unsigned first_opens = open_counter::stop();
   ASSERT_TRUE(a && !a->path_init_failed);

   open_counter::start(sf_dir());
   struct disk_cache *b = disk_cache_create(gpu_name, driver_id, 0);
   std::string second_paths = open_counter::paths();
   unsigned second_opens = open_counter::stop();
   ASSERT_TRUE(b && !b->path_init_failed);

   EXPECT_LE(first_opens, 6u) << "foz_state, g1 data+idx and index";
   EXPECT_EQ(second_opens, 1u) << "only the index that each cache maps; opened:\n" << second_paths;
   EXPECT_EQ(foz_of(a), foz_of(b)) << "one database";
   EXPECT_TRUE(foz_file::holds_entry(foz_of(b), 19999));

   /* The entries of one cache are the other's at once. */
   std::vector<uint8_t> data = make_data(0xD000, 3000);
   cache_key key;
   put(a, data, key);
   disk_cache_wait_for_idle(a);
   EXPECT_TRUE(holds(b, key, data));

   /* The database stays open for the caches that still hold it. */
   disk_cache_destroy(a);
   std::vector<uint8_t> data2 = make_data(0xD001, 3000);
   cache_key key2;
   put(b, data2, key2);
   disk_cache_wait_for_idle(b);
   EXPECT_TRUE(holds(b, key2, data2));
   EXPECT_TRUE(holds(b, key, data));
   EXPECT_FALSE(nobody_has_open(index_file)) << "the check's positive control: the open cache holds the file";

   /* The last close closes the files, and the next open loads the database again. */
   disk_cache_destroy(b);
   EXPECT_TRUE(nobody_has_open(index_file)) << "foz_g1_idx.foz still open";
   EXPECT_TRUE(nobody_has_open(data_file)) << "foz_g1.foz still open";

   open_counter::start(sf_dir());
   struct disk_cache *c = disk_cache_create(gpu_name, driver_id, 0);
   unsigned third_opens = open_counter::stop();
   ASSERT_TRUE(c && !c->path_init_failed);
   EXPECT_LE(third_opens, 6u) << "an open after the last close";
   EXPECT_TRUE(holds(c, key, data));
   EXPECT_TRUE(holds(c, key2, data2));

   /* A cache with another bound has a database of its own. */
   std::string same_str = std::to_string(c->max_size / (1024ull * 1024)) + "M";
   os_set_option("MESA_SHADER_CACHE_MAX_SIZE", same_str.c_str(), true);
   struct disk_cache *same_bound = disk_cache_create(gpu_name, driver_id, 0);
   os_set_option("MESA_SHADER_CACHE_MAX_SIZE", "1M", true);
   struct disk_cache *other_bound = disk_cache_create(gpu_name, driver_id, 0);
   os_unset_option("MESA_SHADER_CACHE_MAX_SIZE");
   ASSERT_TRUE(same_bound && !same_bound->path_init_failed && other_bound && !other_bound->path_init_failed);
   EXPECT_EQ(foz_of(same_bound), foz_of(c)) << "the default bound, given by its value";
   EXPECT_NE(foz_of(other_bound), foz_of(c));
   EXPECT_EQ(foz_of(other_bound)->max_size, 1024u * 1024);
   EXPECT_TRUE(holds(other_bound, key, data));

   disk_cache_destroy(other_bound);
   disk_cache_destroy(same_bound);
   disk_cache_destroy(c);
   EXPECT_TRUE(nobody_has_open(index_file));
}

/* Threads that open and close caches of one directory at the same time, as instances of several threads do. */
TEST_F(CacheWin32SingleFile, ThreadsOpenAndCloseOneDatabase)
{
   const unsigned num_threads = 8, rounds = 20;
   std::atomic<unsigned> failures { 0 };
   std::vector<std::thread> threads;
   for (unsigned t = 0; t < num_threads; t++) {
      threads.emplace_back([&, t] {
         cache_key key;
         for (unsigned r = 0; r < rounds; r++) {
            struct disk_cache *cache = disk_cache_create(gpu_name, driver_id, 0);
            if (!cache || cache->path_init_failed) {
               failures++;
               disk_cache_destroy(cache);
               continue;
            }
            std::vector<uint8_t> data = make_data(0xC000 + t * rounds + r, 700 + r * 13);
            put(cache, data, key);
            disk_cache_wait_for_idle(cache);
            if (!holds(cache, key, data))
               failures++;
            disk_cache_destroy(cache);
         }
      });
   }
   for (std::thread &thread : threads)
      thread.join();
   EXPECT_EQ(failures.load(), 0u);

   struct disk_cache *cache = disk_cache_create(gpu_name, driver_id, 0);
   ASSERT_TRUE(cache && !cache->path_init_failed);
   unsigned missing = 0;
   cache_key key;
   for (unsigned t = 0; t < num_threads; t++) {
      for (unsigned r = 0; r < rounds; r++) {
         std::vector<uint8_t> data = make_data(0xC000 + t * rounds + r, 700 + r * 13);
         disk_cache_compute_key(cache, data.data(), data.size(), key);
         if (!holds(cache, key, data))
            missing++;
      }
   }
   EXPECT_EQ(missing, 0u);
   EXPECT_EQ(size_on_disk(sf_dir() / "foz_g1_idx.foz"), foz_magic_size + num_threads * rounds * foz_index_record_size)
      << "each entry written once";
   disk_cache_destroy(cache);
   EXPECT_TRUE(nobody_has_open(sf_dir() / "foz_g1_idx.foz")) << "a reference that no close dropped";
}

TEST_F(CacheWin32, DefaultDirectoryForUserAccountsOnly)
{
   const std::wstring saved = get_env(L"LOCALAPPDATA");
   fs::path local_app_data = dir / "LocalAppData";
   std::error_code ec;
   fs::create_directories(local_app_data, ec);
   unset_env(L"MESA_SHADER_CACHE_DIR");

   /* This test runs as a user account, which gets %LOCALAPPDATA%. */
   set_env(L"LOCALAPPDATA", local_app_data.wstring());
   struct disk_cache *cache = disk_cache_create(gpu_name, driver_id, 0);
   ASSERT_TRUE(cache && !cache->path_init_failed);
   EXPECT_TRUE(fs::equivalent(fs::u8path(cache->path), local_app_data / CACHE_DIR_NAME, ec));
   disk_cache_destroy(cache);

   /* Without %LOCALAPPDATA% the cache is off, unless XDG_CACHE_HOME names a directory. */
   unset_env(L"LOCALAPPDATA");
   cache = disk_cache_create(gpu_name, driver_id, 0);
   ASSERT_NE(cache, nullptr);
   EXPECT_TRUE(cache->path_init_failed);
   disk_cache_destroy(cache);

   set_env(L"XDG_CACHE_HOME", (dir / "xdg").wstring());
   cache = disk_cache_create(gpu_name, driver_id, 0);
   ASSERT_TRUE(cache && !cache->path_init_failed);
   EXPECT_TRUE(fs::equivalent(fs::u8path(cache->path), dir / "xdg" / CACHE_DIR_NAME, ec));
   disk_cache_destroy(cache);
   unset_env(L"XDG_CACHE_HOME");

   if (!saved.empty())
      set_env(L"LOCALAPPDATA", saved);

   /* The accounts that get a default directory, and those that get none. */
   const struct {
      const wchar_t *sid;
      bool has_default_dir;
   } accounts[] = {
      { L"S-1-5-21-1004336348-1177238915-682003330-1001", true }, /* a local or domain user */
      { L"S-1-12-1-1234567890-1234567890-1234567890-1234567890", true }, /* a Microsoft Entra ID user */
      { L"S-1-5-18", false },          /* LocalSystem */
      { L"S-1-5-19", false },          /* LocalService */
      { L"S-1-5-20", false },          /* NetworkService */
      { L"S-1-5-90-0-1", false },      /* Window Manager\DWM-1 */
      { L"S-1-5-96-0-1", false },      /* Font Driver Host\UMFD-1 */
      { L"S-1-5-80-956008885-3418522649-1831038044-1853292631-2271478464", false }, /* NT SERVICE\TrustedInstaller */
      { L"S-1-5-82-1036420768-1044797643-1061213386-2937092688-4282445334", false }, /* an IIS application pool */
      { L"S-1-1-0", false },           /* Everyone */
   };
   for (const auto &account : accounts) {
      PSID sid = NULL;
      ASSERT_TRUE(ConvertStringSidToSidW(account.sid, &sid));
      EXPECT_EQ(disk_cache_account_has_default_dir(sid), account.has_default_dir)
         << fs::path(account.sid);
      LocalFree(sid);
   }
}

TEST_F(CacheWin32, ModuleIdentity)
{
   const std::array<uint8_t, BLAKE3_OUT_LEN> self = identity_of((const void *)disk_cache_create);
   EXPECT_EQ(identity_of((const void *)identity_of), self) << "one module, one identity";

   wchar_t exe[MAX_PATH];
   DWORD exe_len = GetModuleFileNameW(NULL, exe, MAX_PATH);
   ASSERT_TRUE(exe_len > 0 && exe_len < MAX_PATH);

   /* Copies of this executable, mapped as images without running anything. */
   fs::path copy = dir / "copy.exe";
   fs::path new_stamp = dir / "new-stamp.exe";
   fs::path new_pdb = dir / "new-pdb.exe";
   std::error_code ec;
   ASSERT_TRUE(fs::copy_file(exe, copy, ec)) << ec.message();
   ASSERT_TRUE(copy_as_rebuilt(exe, new_stamp, false));
   ASSERT_TRUE(copy_as_rebuilt(exe, new_pdb, true));

   HMODULE same = LoadLibraryExW(copy.c_str(), NULL, DONT_RESOLVE_DLL_REFERENCES);
   HMODULE stamp = LoadLibraryExW(new_stamp.c_str(), NULL, DONT_RESOLVE_DLL_REFERENCES);
   HMODULE pdb = LoadLibraryExW(new_pdb.c_str(), NULL, DONT_RESOLVE_DLL_REFERENCES);
   ASSERT_TRUE(same && stamp && pdb) << "LoadLibraryEx: error " << GetLastError();
   ASSERT_NE(same, GetModuleHandleW(NULL));

   const uint8_t *in_same = (const uint8_t *)same + 0x10;
   EXPECT_EQ(identity_of(in_same), self) << "a copy of the same build";
   EXPECT_NE(identity_of((const uint8_t *)stamp + 0x10), self) << "a new link time stamp";
   EXPECT_NE(identity_of((const uint8_t *)pdb + 0x10), self) << "a new PDB GUID";

   /* A driver in use is replaced by renaming it aside and putting the next
    * build at its path. The loaded build keeps its own identity.
    */
   fs::path held = dir / "copy.exe.held";
   fs::rename(copy, held, ec);
   ASSERT_FALSE(ec) << "renaming a loaded image: " << ec.message();
   ASSERT_TRUE(fs::copy_file(new_stamp, copy, ec)) << ec.message();
   EXPECT_EQ(identity_of(in_same), self) << "after its file was replaced";

   FreeLibrary(same);
   FreeLibrary(stamp);
   FreeLibrary(pdb);
}

TEST_F(CacheWin32, WriterThreadsRunAtLowestPriority)
{
   struct disk_cache *cache = disk_cache_create(gpu_name, driver_id, 0);
   ASSERT_TRUE(cache && !cache->path_init_failed);

   cache_key key;
   for (unsigned i = 0; i < 64; i++)
      put(cache, make_data(2000 + i, 20000), key);
   /* The finish barrier runs a job on every thread the queue has started. */
   disk_cache_wait_for_idle(cache);

   ASSERT_GT(cache->cache_queue.num_threads, 0u);
   for (unsigned i = 0; i < cache->cache_queue.num_threads; i++)
      EXPECT_EQ(GetThreadPriority(cache->cache_queue.threads[i].handle), THREAD_PRIORITY_LOWEST)
         << "thread " << i;

   disk_cache_destroy(cache);
}
