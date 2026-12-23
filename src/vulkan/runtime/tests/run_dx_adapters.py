# Copyright (c) 2026 D-Ogi
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Run the host test of vk_dx_adapters.c (BD-331): the adapters of a Vulkan
instance bound to one adapter LUID are described through D3DKMT, and DXGI
(which fails, lists nothing or lists another adapter) is not asked.

  python run_dx_adapters.py --compiler <clang.exe> --out <dir>             must exit 0
  python run_dx_adapters.py --compiler <clang.exe> --out <dir> --baseline  must exit 1

--baseline replaces vk_dx_adapters.c with the enumeration before BD-331
(every instance through DXGI): the bound cases fail (negative control).
The unit loads no graphics DLL and calls no kernel thunk.
"""
import argparse
import hashlib
import json
import os
import pathlib
import subprocess


def sha(path):
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True)
    parser.add_argument('--compiler', required=True)
    parser.add_argument('--baseline', action='store_true')
    args = parser.parse_args()
    here = pathlib.Path(__file__).resolve().parent
    runtime = here.parent
    repo = here.parents[3]
    out = pathlib.Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)

    sources = [here / 'dx_adapters_test.c']
    defines = []
    if args.baseline:
        defines.append('-DDX_ADAPTERS_BASELINE')
    else:
        sources.append(runtime / 'vk_dx_adapters.c')
    # The mock directory comes first: its vk_wddm2_dispatch_table.h replaces the generated one.
    includes = ['-I' + str(here / 'dx_adapters_mock'), '-I' + str(runtime), '-I' + str(repo / 'src'),
                '-I' + str(repo / 'include')]
    exe = out / ('dx-adapters-baseline.exe' if args.baseline else 'dx-adapters-test.exe')
    command = [args.compiler, '-std=c11', '-O1', '-Wall', '-Wextra', '-Werror',
               '-Wno-missing-field-initializers', '-Wno-unused-parameter',
               *defines, *includes, *map(str, sources), '-o', str(exe)]
    env = os.environ.copy()
    env['TMP'] = env['TEMP'] = str(out)
    build = subprocess.run(command, capture_output=True, text=True, env=env, timeout=120)
    (out / 'build.txt').write_text(build.stdout + build.stderr, encoding='utf-8')
    if build.returncode:
        print(build.stdout + build.stderr)
        return build.returncode
    run = subprocess.run([str(exe)], capture_output=True, text=True, env=env, timeout=60)
    output = run.stdout + run.stderr
    (out / 'result.txt').write_text(output, encoding='utf-8')
    manifest = {
        'mode': 'baseline' if args.baseline else 'working',
        'sources_sha256': {p.name: sha(p) for p in sources},
        'fixture_sha256': {name: sha(here / name) for name in (
            'run_dx_adapters.py', 'dx_adapters_mock/vk_wddm2_dispatch_table.h', 'dx_adapters_mock/wsl/winadapter.h')},
        'artifact_sha256': sha(exe),
        'compiler_sha256': sha(args.compiler),
        'exit': run.returncode, 'command': command,
    }
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print(output, end='')
    return run.returncode


if __name__ == '__main__':
    raise SystemExit(main())
