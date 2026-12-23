# SPDX-License-Identifier: MIT
"""Host test of the generated WDDM2 dispatch table (gdi32.dll -> win32u.dll fallback and Escape).

  python run_wddm2_dispatch_table.py --compiler <clang.exe> --python-path <dir with mako> --out <dir>

Generates vk_wddm2_dispatch_table.{h,c} with vk_wddm2_dispatch_table_gen.py, compiles the generated C
together with wddm2_dispatch_table_test.c against the Windows SDK (mocking util_dl_open and
util_dl_get_proc_address), and runs all selection cases:
  - full gdi32.dll set (win32u.dll never opened)
  - single missing export for each of the four WinPE-verified functions
  - single missing export for a non-WinPE function (win32u.dll never opened)
  - missing or empty gdi32.dll with win32u.dll present
  - missing export in both DLLs, and both DLLs missing
  - timed thunk wrapping over a win32u-resolved Escape
No real graphics DLL is loaded and no kernel call is made.
"""
import argparse
import os
import pathlib
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True)
    parser.add_argument('--compiler', required=True)
    parser.add_argument('--python-path', required=True, help='directory that holds mako (the Mesa build PYTHONPATH)')
    args = parser.parse_args()
    here = pathlib.Path(__file__).resolve().parent
    runtime = here.parent
    repo = here.parents[3]
    out = pathlib.Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env['TMP'] = env['TEMP'] = str(out)

    gen_env = dict(env, PYTHONPATH=args.python_path)
    gen = repo / 'src/vulkan/util/vk_wddm2_dispatch_table_gen.py'
    h = out / 'vk_wddm2_dispatch_table.h'
    c = out / 'vk_wddm2_dispatch_table.c'
    rendered = subprocess.run([sys.executable, str(gen), '--out-h', str(h), '--out-c', str(c)],
                              capture_output=True, text=True, env=gen_env, timeout=60)
    if rendered.returncode:
        print(rendered.stdout + rendered.stderr)
        return rendered.returncode

    includes = ['-I' + str(out), '-I' + str(runtime), '-I' + str(repo / 'src'), '-I' + str(repo / 'include')]
    warn = ['-std=c11', '-O1', '-Wall', '-Wextra', '-Werror',
            '-Wno-missing-field-initializers', '-Wno-unused-parameter',
            '-Wno-microsoft-include', '-Wno-macro-redefined', '-Wno-invalid-noreturn',
            '-DHAVE_STRUCT_TIMESPEC']
    exe = out / 'wddm2-dispatch-table-test.exe'
    command = [args.compiler, *warn, *includes,
               str(here / 'wddm2_dispatch_table_test.c'),
               str(c),
               str(repo / 'src/c11/impl/threads_win32.c'),
               str(repo / 'src/c11/impl/time.c'),
               '-o', str(exe)]
    build = subprocess.run(command, capture_output=True, text=True, env=env, timeout=120)
    if build.returncode:
        print(build.stdout + build.stderr)
        return build.returncode

    run = subprocess.run([str(exe)], capture_output=True, text=True, env=env, timeout=60)
    print(run.stdout + run.stderr, end='')
    return run.returncode


if __name__ == '__main__':
    raise SystemExit(main())
