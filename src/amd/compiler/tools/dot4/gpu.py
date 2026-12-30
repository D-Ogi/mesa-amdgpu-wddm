# Copyright (c) 2026 D-Ogi
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Compile the same modules through an installed Vulkan ICD and check all words."""
import argparse
from itertools import product
from pathlib import Path
import random
import struct
import subprocess as sp
import tempfile

from corpus import CASES, EDGE, MASK, generate, weight


def reference(case, x, y, c):
    def lane(v, i, signed):
        b = (v >> i) & 255
        return b - 256 if signed and b >= 128 else b
    signed = case.op != 1
    total = c - (1 << 32) if signed and c >= 1 << 31 else c
    total += sum(lane(x, i, signed) * lane(y, i, case.op == 0) for i in range(0, 32, 8))
    if case.sat:
        lo, hi = (-(1 << 31), (1 << 31) - 1) if signed else (0, MASK)
        total = min(hi, max(lo, total))
    return total & MASK


def vectors(case, folder):
    rng = random.Random(0x2501013)
    triples = list(product(EDGE, repeat=3)) if case.m == case.k == 1 else []
    size = ((len(triples) + 2 * case.local - 1) // case.local + 1) * case.local
    enc = struct.Struct(f'<{case.stride}I')
    data, expected = bytearray(), bytearray()
    for idx in range(size):
        row = [rng.getrandbits(32) for _ in range(case.stride)]
        if idx < len(triples):
            row[:3] = triples[idx]
        start = case.k * (case.m + 1)
        for j in range(case.m):
            row[start + case.m + j] = 0xdeadbeef
        data.extend(enc.pack(*row))
        for j in range(case.m):
            acc = row[start + j]
            for i in range(case.k):
                n = j * case.k + i
                a = row[i]
                if case.weights == 'left':
                    a, b = weight(n), a
                elif case.weights == 'right':
                    b = weight(n)
                else:
                    b = row[case.k + n]
                acc = reference(case, a, b, acc)
            row[start + case.m + j] = acc
        expected.extend(enc.pack(*row))
    (folder / 'in.bin').write_bytes(data)
    (folder / 'expected.bin').write_bytes(expected)
    return size


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runner', type=Path)
    parser.add_argument('device', choices=('bc250', 'software'))
    args = parser.parse_args()
    outputs = 0
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        generate(folder)
        for case in CASES:
            size = vectors(case, folder)
            sp.run([args.runner.resolve(strict=True), args.device, case.name + '.spv',
                    str(size // case.local)], check=True, timeout=180, cwd=folder)
            outputs += size * case.m
    print(f'Device class {args.device}, {len(CASES)} modules, {outputs} outputs, 0 mismatches')


if __name__ == '__main__':
    main()
