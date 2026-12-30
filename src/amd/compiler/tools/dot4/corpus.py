# Copyright (c) 2026 D-Ogi
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Deterministic SPIR-V 1.6 compute inputs, no third-party shader content."""
from dataclasses import dataclass
from pathlib import Path
import struct
import subprocess
import sys

MASK = (1 << 32) - 1
EDGE = (0, 1, MASK, 0x7f7f7f7f, 0x80808080, 0x80000000, 0x7fffffff, 0x80ff017f,
        0x7ffeffff, 0x7fff0000, 0x8000fdff, 0x8000fe00, 0x8001fdff, 0x8001fe00,
        0x7ffe05fb, 0x7ffe05fc, 0xfffc07fb, 0xfffc07fc)


@dataclass(frozen=True)
class Case:
    name: str
    op: int = 0  # signed, unsigned, mixed
    sat: bool = False
    m: int = 1
    k: int = 1
    weights: str = 'dynamic'
    local: int = 64

    @property
    def stride(self):
        return self.k * (1 + self.m) + 2 * self.m


CASES = [Case(name + ('-sat' if sat else ''), i, sat)
         for i, name in enumerate(('sdot', 'udot', 'sudot')) for sat in (False, True)]
CASES += [Case(f'shared-{m}', m=m, weights='right') for m in (1, 2, 3, 8)]
CASES += [Case('constant-left', m=4, weights='left'),
          Case('mixed-left-sat', 2, True, 4, weights='left'),
          Case('mixed-right', 2, False, 4, weights='right'),
          Case('small-wg', local=32),
          Case('chain-84', m=4, k=21),
          Case('dense-256', m=16, k=16),
          Case('dense-400', m=16, k=25),
          Case('weights-400', m=16, k=25, weights='right')]


def weight(i):
    # Odd stride gives distinct coefficients. First vectors cover byte endpoints.
    if i < 4:
        return (0x7f800502, 0x234efbf0, 0x05060708, 0x80027f05)[i]
    return (0x9e3779b9 * (i + 1) + 0x7f930183) & MASK


def spirv(case):
    # Layout of the one std430 SSBO at set 0, binding 0 per invocation:
    # X[K], Y[M][K], initial[M], output[M]. Const weights replace Y.
    # Small binary writer, all generated modules are validated before use.
    def inst(op, *args):
        return [(len(args) + 1) << 16 | op, *args]

    ids = iter(range(1, 1 << 22))
    void, fn, u, s, vec, arr, block, ptr, pu, pi, gid, buf, main = [next(ids) for _ in range(13)]
    head = (inst(17, 1) + inst(17, 6019) + inst(17, 6018) + inst(14, 0, 1) +
            inst(15, 5, main, 0x6e69616d, 0, gid, buf) + inst(16, main, 17, case.local, 1, 1))
    deco = (inst(71, gid, 11, 28) + inst(71, arr, 6, 4) + inst(71, block, 2) +
            inst(72, block, 0, 35, 0) + inst(71, buf, 34, 0) + inst(71, buf, 33, 0))
    decl = (inst(19, void) + inst(33, fn, void) + inst(21, u, 32, 0) + inst(21, s, 32, 1) +
            inst(23, vec, u, 3) + inst(29, arr, u) + inst(30, block, arr) +
            inst(32, ptr, 12, block) + inst(32, pu, 12, u) + inst(32, pi, 1, vec) +
            inst(59, pi, gid, 1) + inst(59, ptr, buf, 12))
    body = inst(54, void, main, 0, fn) + inst(248, next(ids))
    constants = {}

    def imm(value, typ=u):
        if (value, typ) not in constants:
            idx = next(ids)
            decl.extend(inst(43, typ, idx, value))
            constants[value, typ] = idx
        return constants[value, typ]

    def op(code, typ, *args):
        idx = next(ids)
        body.extend(inst(code, typ, idx, *args))
        return idx

    x = op(81, u, op(61, vec, gid), 0)
    base = op(132, u, x, imm(case.stride))

    def address(i):
        return op(65, pu, buf, imm(0), op(128, u, base, imm(i)))

    def load(i, typ):
        word = op(61, u, address(i))
        return word if typ == u else op(124, s, word)

    typ = u if case.op == 1 else s
    second = s if case.op == 0 else u
    xs = [load(i, second if case.weights == 'left' else typ) for i in range(case.k)]
    start = case.k * (case.m + 1)
    acc = [load(start + j, typ) for j in range(case.m)]
    for i in range(case.k):
        for j in range(case.m):
            pos = j * case.k + i
            a, b = xs[i], None
            if case.weights == 'left':
                a, b = imm(weight(pos), typ), a
            elif case.weights == 'right':
                b = imm(weight(pos), second)
            else:
                b = load(case.k + pos, second)
            # Op[SU]Dot[AccSat], PackedVectorFormat4x8Bit
            if case.sat:
                acc[j] = op(4453 + case.op, typ, a, b, acc[j], 0)
            else:
                dot = op(4450 + case.op, typ, a, b, 0)
                acc[j] = op(128, typ, op(128, typ, imm(0, typ), dot), acc[j])
    for j, value in enumerate(acc):
        dst = address(start + case.m + j)
        body.extend(inst(62, dst, value if typ == u else op(124, u, value)))
    words = [0x07230203, 0x00010600, 0, next(ids), 0] + head + deco + decl + body + inst(253) + inst(56)
    return struct.pack(f'<{len(words)}I', *words)


def generate(folder, validator='spirv-val'):
    folder.mkdir(parents=True, exist_ok=True)
    for case in CASES:
        path = folder / (case.name + '.spv')
        path.write_bytes(spirv(case))
        subprocess.run([validator, '--target-env', 'vulkan1.3', path], check=True, timeout=30)


if __name__ == '__main__':
    generate(Path(sys.argv[1]))
    print(len(CASES), 'validated Vulkan 1.3 shaders')
