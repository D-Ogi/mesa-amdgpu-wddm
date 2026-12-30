# Copyright (c) 2026 D-Ogi
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Compile a complete corpus on gfx1013, compare ACO binaries and costs."""
import argparse
import csv
import hashlib
import io
from pathlib import Path
import shutil
import subprocess as sp
import tempfile

import corpus

HERE = Path(__file__).resolve().parent
MODES = {'default': [], 'early': ['--no-defer-sdot'],
         'mad3': ['--dense-prepass', 'mad3'], 'twochain': ['--dense-prepass', 'twochain']}
MINIMIZE = ('spilled_vgprs', 'spilled_sgprs', 'scratch_bytes_per_wave', 'lds_bytes',
            'vgprs', 'sgprs', 'valu', 'salu', 'vmem', 'smem', 'instrs', 'exec_bytes',
            'code_bytes', 'latency', 'inv_throughput')
MAXIMIZE = ('aco_waves', 'waves_per_simd')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    with path.open(newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def write(path, rows):
    require(rows, f'empty output {path}')
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def run(exe, *args, status=0, msg='', checks=None):
    cmd = [str(x) for x in (exe,) + args]
    proc = sp.run(cmd, text=True, capture_output=True, timeout=600)
    require(proc.returncode == status and msg in proc.stderr,
            f'{cmd}: exit {proc.returncode}, expected {status} {msg!r}\n{proc.stderr[-1800:]}')
    if checks is not None:
        require(proc.stderr.count('public ACO binary/config match') == checks,
                f'{cmd}: missing public ACO comparison')
    return proc.stdout


def synthetic(exe, dest):
    for option, msg in [('gate', 'has_accelerated_dot_product is true'),
                        ('opcode', 'v_dot4_i32_i8 emitted'), ('nir', 'is left in the NIR')]:
        run(exe, '--selftest-' + option, status=9, msg=msg)
    for args in [('--wave', '32x'), ('--wave', '0'), ('--entry', 'main'),
                 ('--spirv', 'x', '--no-defer-sdot', '--dense-prepass', 'mad3'),
                 ('--only', 'nothing-matches'), ('--no-defer-sdot', '--defer-sdot'),
                 ('--pipeline', 'simple', '--dense-prepass', 'mad3'),
                 ('--spirv', 'x', '--suite', 'basic'), ('--dump-code', 'x')]:
        run(exe, *args, status=1)
    results = {}
    for suite, count in [('basic', 24), ('dense', 15)]:
        for pipe in ('simple', 'radv'):
            text = run(exe, '--suite', suite, '--pipeline', pipe, '--metrics', '--verify-aco',
                       checks=count * (2 if suite == 'basic' else 1))
            rows = list(csv.DictReader(io.StringIO(text)))
            require(len(rows) == count == len({row['case'] for row in rows}), (suite, pipe))
            require(all(int(r['exec_bytes']) > 0 and int(r['aco_waves']) > 0 for r in rows),
                    f'{suite}/{pipe} missing metrics')
            results[suite, pipe] = rows
            write(dest / f'{suite}-{pipe}.csv', rows)
    require(results['dense', 'simple'] != results['dense', 'radv'], 'dense ignored --pipeline')
    basic = results['basic', 'radv'][0]
    require(float(basic['valu_per_dot']) <= 6 and int(basic['add3']) == 18 and
            int(basic['mul_i24']) == 36, 'sdot baseline codegen')
    require(len(run(exe, '--nopow2-weights', '--only', 'data_data').splitlines()) == 7,
            'weight or case filter')
    print('3 negative gates, CLI and 78 synthetic rows passed (126 public ACO comparisons)')


def inputs(folder, fsr):
    if not fsr:
        return [(folder / (c.name + '.spv'), c.name, c.m * c.k,
                 c.m * c.k if c.weights != 'dynamic' else 0) for c in corpus.CASES]
    rows = read(HERE / 'fsr412.csv')
    require(len(rows) == len({r['file'] for r in rows}) == 14, 'incomplete FSR manifest')
    shaders = []
    for r in rows:
        path = folder / r['file']
        require(path.is_file() and sha(path) == r['sha256'], f'missing or changed FSR shader {path}')
        shaders.append((path, r['family'], int(r['dots']), int(r['constant'])))
    return shaders


def profile(exe, path, family, wave, mode, dots, const, root, entry):
    code = root / 'code.bin'
    text = run(exe, '--spirv', path, '--entry', entry, '--wave', wave, '--metrics',
               '--corpus-header', '--dump-code', code, '--verify-aco', *MODES[mode], checks=1)
    rows = list(csv.DictReader(io.StringIO(text)))
    require(len(rows) == 1 and rows[0]['file'] == path.name, (path, rows))
    r = rows[0]
    require(int(r['dots_spirv']) == dots and int(r['dots_const_spirv']) == const and
            int(r['wave']) == wave, f'{path}: wrong case {r}')
    require(code.stat().st_size == int(r['code_bytes']) >= int(r['exec_bytes']) > 0 and
            int(r['aco_waves']) > 0 and int(r['latency']) > 0, f'{path}: invalid size/stats')
    digest = sha(code)
    code.unlink()
    return dict(family=family, mode=mode, spv_sha256=sha(path), code_sha256=digest, **r)


def cost(row):
    return tuple(int(row[x]) for x in MINIMIZE) + tuple(-int(row[x]) for x in MAXIMIZE)


def select(group):
    # No static trade-off is treated as an improvement. Never choose by name.
    base = group[0]
    require([r['mode'] for r in group] == list(MODES), 'unpaired strategy set')
    allowed = [r for r in group if all(a <= b for a, b in zip(cost(r), cost(base)))]
    best = min(allowed, key=cost)
    return dict(file=base['file'], wave=base['wave'], candidate=best['mode'],
                delta_valu=int(best['valu'])-int(base['valu']),
                delta_vgprs=int(best['vgprs'])-int(base['vgprs']),
                delta_exec_bytes=int(best['exec_bytes'])-int(base['exec_bytes']))


def compare(before, after, strict):
    def index(rows):
        result = {(r['file'], r['wave'], r['mode']): r for r in rows}
        require(len(result) == len(rows) > 0, 'missing/duplicate measurement')
        return result
    old, new = index(before), index(after)
    require(old.keys() == new.keys(), 'different shader, wave or mode set')
    changes = []
    for key, a in old.items():
        b = new[key]
        for field in ('spv_sha256', 'workgroup', 'dots_spirv', 'dots_const_spirv'):
            require(a[field] == b[field], f'{key}: changed {field}')
        if strict and a['code_sha256'] != b['code_sha256']:
            changes.append(f'{key}: binary changed')
        for field, x, y in zip(MINIMIZE + MAXIMIZE, cost(a), cost(b)):
            if y > x:
                changes.append(f"{key}: {field} {a[field]} -> {b[field]}")
    require(not changes, 'regressions:\n' + '\n'.join(changes))


def controls(exe, root, folder):
    path = folder / 'sdot.spv'
    odd = root / 'comma,test.spv'
    shutil.copyfile(path, odd)
    args = ('--spirv', odd, '--corpus-header')
    text = run(exe, *args)
    r = next(csv.DictReader(io.StringIO(text)))
    require(len(r) == 23 and r['file'] == odd.name, 'legacy CSV')
    require(run(exe, *args, '--defer-sdot') == text, 'wrong deferral default')
    require(run(exe, '--corpus-header') == text.splitlines(keepends=True)[0], 'legacy header')
    run(exe, *args, '--wave', '64x', status=1)
    run(exe, *args, '--entry', 'absent', status=3)
    run(exe, *args, '--dump-code', odd, status=1)
    require(sha(odd) == sha(path), 'dump overwrote an existing file')
    for bad in [b'', b'X'*20, path.read_bytes() + b'X']:
        odd.write_bytes(bad)
        run(exe, *args, status=1)


def check_codegen(group):
    r, early, mad, two = group
    name = r['family']
    if name in ('sdot', 'sudot', 'udot'):
        mul = 'mul_u24' if name == 'udot' else 'mul_i24'
        require(int(r[mul]) == 4 and int(r['add3']) == 2, f'missing MUL24+ADD3: {r}')
    if name == 'sdot':
        require(int(mad['mad_i24']) == 3 and int(two['mad_i24']) == 2, 'missing MAD24 variants')
    if name in ('shared-1', 'shared-2'):
        require(int(r['mad_i24']) == 0, 'premature MAD24')
    if name in ('shared-3', 'shared-8', 'constant-left'):
        require(int(r['mad_i24']) == 4 * int(r['dots_spirv']), 'missing shared MAD24')
    if name in ('udot', 'sudot', 'udot-sat', 'sudot-sat', 'shared-3'):
        require(r['code_sha256'] == mad['code_sha256'] == two['code_sha256'],
                'signed runtime prepass changed ineligible shader')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('exe', type=Path)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--baseline', type=Path)
    parser.add_argument('--strict-isa', action='store_true')
    parser.add_argument('--validator', default='spirv-val')
    parser.add_argument('--fsr-dir', type=Path)
    parser.add_argument('--entry', default='main')
    parser.add_argument('--synthetic', action='store_true')
    args = parser.parse_args()
    require(not args.strict_isa or args.baseline, 'strict ISA requires a baseline')
    require(not args.synthetic or not (args.fsr_dir or args.baseline), 'incompatible options')
    exe = args.exe.resolve(strict=True)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        dest = args.out or root / 'report'
        dest.mkdir(parents=True, exist_ok=False)
        if args.synthetic:
            synthetic(exe, dest)
            return
        folder = args.fsr_dir or root / 'modules'
        if not args.fsr_dir:
            corpus.generate(folder, args.validator)
            controls(exe, root, folder)
        shaders = inputs(folder, args.fsr_dir is not None)
        rows, choices = [], []
        for path, family, dots, const in shaders:
            if args.fsr_dir:
                sp.run([args.validator, '--target-env', 'vulkan1.3', path], check=True, timeout=60)
            for wave in (32, 64):
                group = [profile(exe, path, family, wave, mode, dots, const, root, args.entry)
                         for mode in MODES]
                if not args.fsr_dir:
                    check_codegen(group)
                rows.extend(group)
                choices.append(select(group))
        write(dest / 'profiles.csv', rows)
        write(dest / 'candidates.csv', choices)
        if args.baseline:
            compare(read(args.baseline), rows, args.strict_isa)
        print(f'{len(shaders)} SPIR-V files, {len(rows)} public ACO comparisons, '
              f'{sum(c["candidate"] != "default" for c in choices)} offline alternatives')


if __name__ == '__main__':
    main()
