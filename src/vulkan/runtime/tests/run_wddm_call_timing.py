# Copyright (c) 2026 D-Ogi
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Host checks of the D3DKMT call timing (BD-226).

  python run_wddm_call_timing.py --compiler <clang.exe> --python-path <dir with mako> --out <dir>

1. wddm_call_timing_test.c with vk_wddm2_call_timing.c: the 10 ms threshold, the line (qpc, tid, class, call,
   ms, status, suppressed) and the limit of lines per second.
2. The dispatch table generator is rendered with mako; every entry of the generated table must have a class and
   a timed thunk that forwards all of its arguments, the thunk goes into the table only under the switch read once
   (off: the table holds the kernel function), and the generated C must compile (-fsyntax-only) against the
   Windows SDK. No kernel call is made.
Exit 0 when both pass.
"""
import argparse
import os
import pathlib
import re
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
    includes = ['-I' + str(runtime), '-I' + str(repo / 'src'), '-I' + str(repo / 'include'), '-I' + str(out)]
    warn = ['-std=c11', '-O1', '-Wall', '-Wextra', '-Werror', '-Wno-missing-field-initializers',
            '-Wno-unused-parameter', '-Wno-invalid-noreturn', '-DHAVE_STRUCT_TIMESPEC']
    report = []

    # 1. The timing module.
    stub = out / 'log_stub.c'
    stub.write_text(
        '#include <stdarg.h>\n#include <stdio.h>\n'
        'int amdgpu_wddm_log(const char *f, ...) { va_list a; va_start(a, f); int n = vfprintf(__acrt_iob_func(1), f, a);'
        ' va_end(a); return n; }\n'
        'FILE *amdgpu_wddm_stdio(int fd) { return __acrt_iob_func(fd); }\n', encoding='utf-8')
    exe = out / 'wddm-call-timing-test.exe'
    command = [args.compiler, *warn, *includes, str(here / 'wddm_call_timing_test.c'),
               str(runtime / 'vk_wddm2_call_timing.c'), str(stub), str(repo / 'src/c11/impl/threads_win32.c'),
               str(repo / 'src/c11/impl/time.c'), '-o', str(exe)]
    build = subprocess.run(command, capture_output=True, text=True, env=env, timeout=120)
    if build.returncode:
        print(build.stdout + build.stderr)
        return 1
    run = subprocess.run([str(exe)], capture_output=True, text=True, env=env, timeout=60)
    print(run.stdout + run.stderr, end='')
    report.append(run.returncode == 0)

    # 2. The generator.
    gen_env = dict(env, PYTHONPATH=args.python_path)
    gen = repo / 'src/vulkan/util/vk_wddm2_dispatch_table_gen.py'
    h, c = out / 'vk_wddm2_dispatch_table.h', out / 'vk_wddm2_dispatch_table.c'
    rendered = subprocess.run([sys.executable, str(gen), '--out-h', str(h), '--out-c', str(c)],
                              capture_output=True, text=True, env=gen_env, timeout=60)
    if rendered.returncode:
        print(rendered.stdout + rendered.stderr)
        return 1
    source = c.read_text(encoding='utf-8')
    names = re.findall(r'(?m)^\s*PFND3DKMT_\w+ (\w+);', h.read_text(encoding='utf-8'))
    problems = []
    for name in names:
        thunk = re.search(r'timed_%s\(([^)]*)\)\s*\{(.*?)\n\}' % name, source, re.S)
        if not thunk:
            problems.append(name + ': no timed thunk')
            continue
        params = [p.strip().split()[-1].lstrip('*') for p in thunk.group(1).split(',') if p.strip()]
        call = re.search(r'real_%s\(([^)]*)\)' % name, thunk.group(2))
        forwarded = [a.strip() for a in call.group(1).split(',')] if call else []
        if forwarded != params:
            problems.append('%s: forwards %s, takes %s' % (name, forwarded, params))
        cls = re.search(r'vk_wddm2_call_timing_end\("%s", "(\w+)"' % name, thunk.group(2))
        if not cls or cls.group(1) not in ('query', 'adapter', 'allocation', 'va', 'residency', 'map', 'submit',
                                           'sync', 'wait'):
            problems.append(name + ': no known class')
        if not re.search(r'if \(timed\) \{\s*real_%s = table\.%s;\s*table\.%s = timed_%s;\s*\}'
                         % (name, name, name, name), source):
            problems.append(name + ': the thunk is not installed under the switch')
    if len(re.findall(r'const bool timed = vk_wddm2_call_timing_enabled\(\);', source)) != 1:
        problems.append('the switch is not read exactly once in initialize_dispatch_table')
    syntax = subprocess.run([args.compiler, '-fsyntax-only', '-std=c11', '-Wall', '-Werror',
                             '-Wno-microsoft-include', '-Wno-macro-redefined', '-DHAVE_STRUCT_TIMESPEC', *includes,
                             str(c)],
                            capture_output=True, text=True, env=env, timeout=120)
    if syntax.returncode:
        problems.append('generated C does not compile:\n' + syntax.stdout + syntax.stderr)
    for p in problems:
        print('  FAIL ' + p)
    print('%s generator (%d entries, every one timed under the switch)' % ('FAIL' if problems else 'PASS', len(names)))
    report.append(not problems and len(names) > 30)
    return 0 if all(report) else 1


if __name__ == '__main__':
    raise SystemExit(main())
