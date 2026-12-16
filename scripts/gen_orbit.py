#!/usr/bin/env python3
"""Compile an exported tlx orbit table (orbit.bin) into straight-line CUDA.

usage: gen_orbit.py orbit.bin out.cuh

The generated `orb_canon_gen(s, best)` (and `orb_canon_gen_sync`, the same
with a block barrier after each permutation) is the same computation as
`orb_canonicalize` in orbit_dev.cuh (itself bit-exact with tlx's
SmallOrbitTable::canonicalize): permutations in table order, word groups
first with pruning, then plan groups compared word by word; only the
interpretation of the table is replaced by code with the table's constants
in it.
"""
import struct
import sys

data = open(sys.argv[1], 'rb').read()
T = struct.unpack('<%dQ' % (len(data) // 8), data)
i = 0


def tok():
    global i
    v = T[i]
    i += 1
    return v


P, W, G, PG = tok(), tok(), tok(), tok()
word_offsets = [tok() for _ in range(G)]


def blob():
    global i
    n = tok()
    b = data[i * 8:i * 8 + n]
    i += (n + 7) // 8
    return b


word_perms_b, shifts_b, lut8s_b, lut8data_b, wide_b, widedata_b = (blob() for _ in range(6))
word_perms = [struct.unpack_from('<QIIIBBBB', word_perms_b, k * 24) for k in range(len(word_perms_b) // 24)]
shifts = [struct.unpack_from('<Qb7x', shifts_b, k * 16) for k in range(len(shifts_b) // 16)]
lut8s = [struct.unpack_from('<IBBBx', lut8s_b, k * 8) for k in range(len(lut8s_b) // 8)]
lut8data = [lut8data_b[k * 256:(k + 1) * 256] for k in range(len(lut8data_b) // 256)]
wides = [struct.unpack_from('<QIIBB6x', wide_b, k * 24) for k in range(len(wide_b) // 24)]
widedata = struct.unpack('<%dQ' % (len(widedata_b) // 8), widedata_b) if widedata_b else ()


def parse_plan():
    k = tok()
    if k == 0:
        return ('copy', tok())
    if k == 1:
        n = tok()
        return ('atom', [tok() for _ in range(n)])
    if k == 2:
        n = tok()
        ops = []
        for _ in range(n):
            op = tok()
            if op == 0:
                ops.append(('zero', tok(), tok()))
            elif op == 1:
                ops.append(('copy', tok(), tok(), tok()))
            elif op == 2:
                s_, d_, l_ = tok(), tok(), tok()
                ops.append(('atom', s_, d_, [tok() for _ in range(l_)]))
            else:
                src = (tok(), tok(), tok())
                dst = (tok(), tok(), tok())
                if op == 3:
                    ops.append(('bitcopy', src, dst))
                else:
                    l_ = tok()
                    m = [tok() for _ in range(l_)]
                    ops.append(('bitatom' if op == 4 else 'bitperm', src, dst, m))
        return ('flat', ops)
    if k == 3:
        words, n = tok(), tok()
        return ('bitset', words, [tok() for _ in range(n)])
    if k == 4:
        n = tok()
        return ('slots', [(tok(), tok(), parse_plan()) for _ in range(n)])
    if k == 5:
        words, n = tok(), tok()
        return ('union', words, [parse_plan() for _ in range(n)])
    raise SystemExit(f'bad plan kind {k}')


groups = []
for _ in range(PG):
    off, w = tok(), tok()
    groups.append((off, w, [parse_plan() for _ in range(P)]))
assert i == len(T), (i, len(T))

tables = []


table_names = {}


def table(vals, ty='uint64_t'):
    # Equal tables (the same byte permutation under many group elements)
    # are emitted once.
    key = (ty, tuple(vals))
    if key in table_names:
        return table_names[key]
    name = f'ot{len(tables)}'
    tables.append(f'__device__ static const {ty} {name}[{len(vals)}] = {{{", ".join(f"{v}ULL" if ty == "uint64_t" else str(v) for v in vals)}}};')
    table_names[key] = name
    return name


uid = [0]


def fresh(p='v'):
    uid[0] += 1
    return f'{p}{uid[0]}'


def mask(bits):
    return f'0x{(1 << bits) - 1:x}ULL'


def moves(pairs):
    """{shift: source mask} for (source bit, destination bit) pairs."""
    out = {}
    for r, to in pairs:
        out[to - r] = out.get(to - r, 0) | (1 << r)
    return out


def shifted(x, d):
    return f'({x} << {d})' if d > 0 else f'({x} >> {-d})' if d < 0 else x


def emit_plan(p, src, dst, ind):
    """Code applying plan p: src/dst are C expressions of `const uint64_t *`/`uint64_t *`."""
    k = p[0]
    out = []
    if k == 'copy':
        for j in range(p[1]):
            out.append(f'{ind}{dst}[{j}] = {src}[{j}];')
    elif k == 'atom':
        t = table(p[1])
        out.append(f'{ind}{dst}[0] = {t}[{src}[0]];')
    elif k == 'flat':
        for op in p[1]:
            if op[0] == 'zero':
                for j in range(op[2]):
                    out.append(f'{ind}{dst}[{op[1] + j}] = 0;')
            elif op[0] == 'copy':
                for j in range(op[3]):
                    out.append(f'{ind}{dst}[{op[2] + j}] = {src}[{op[1] + j}];')
            elif op[0] == 'atom':
                t = table(op[3])
                out.append(f'{ind}{dst}[{op[2]}] = {t}[{src}[{op[1]}]];')
            else:
                (sw, ss, sb), (dw, ds, db) = op[1], op[2]
                v = f'(({src}[{sw}] >> {ss}) & {mask(sb)})'
                if op[0] == 'bitcopy':
                    r = v
                elif op[0] == 'bitatom':
                    r = f'{table(op[3])}[{v}]'
                else:
                    x, b, r_ = fresh('b'), fresh('x'), fresh('r')
                    out.append(f'{ind}uint64_t {b} = {v}, {r_} = 0;')
                    for d, m in moves(enumerate(op[3])).items():
                        out.append(f'{ind}{r_} |= {shifted(f"({b} & 0x{m:x}ULL)", d)};')
                    r = r_
                out.append(f'{ind}{dst}[{dw}] |= (({r}) & {mask(db)}) << {ds};')
    elif k == 'bitset':
        words, m = p[1], p[2]
        for j in range(words):
            out.append(f'{ind}{dst}[{j}] = 0;')
        # Bits moving by the same distance between the same pair of words
        # move with one mask and one shift.
        by_words = {}
        for r, to in enumerate(m):
            by_words.setdefault((r // 64, to // 64), []).append((r % 64, to % 64))
        for (sw, dw), pairs in sorted(by_words.items()):
            for d, mk in moves(pairs).items():
                out.append(f'{ind}{dst}[{dw}] |= {shifted(f"({src}[{sw}] & 0x{mk:x}ULL)", d)};')
    elif k == 'slots':
        for s_, d_, q in p[1]:
            out += emit_plan(q, f'({src} + {s_})', f'({dst} + {d_})', ind)
    elif k == 'union':
        words, arms = p[1], p[2]
        for j in range(words):
            out.append(f'{ind}{dst}[{j}] = 0;')
        out.append(f'{ind}{dst}[0] = {src}[0];')
        out.append(f'{ind}switch ({src}[0]) {{')
        for a, q in enumerate(arms):
            body = emit_plan(q, f'({src} + 1)', f'({dst} + 1)', ind + '  ')
            out.append(f'{ind}case {a}: {{')
            out += body
            out.append(f'{ind}  break; }}')
        out.append(f'{ind}}}')
    return out


def emit_wordperm(wp, srcv):
    fixed, s_off, l_off, w_off, s_len, l_len, w_len, _ = wp
    parts = [f'({srcv} & 0x{fixed:x}ULL)']
    for k in range(s_len):
        m, sh = shifts[s_off + k]
        b = f'({srcv} & 0x{m:x}ULL)'
        parts.append(f'({b} << {sh})' if sh > 0 else f'({b} >> {-sh})' if sh < 0 else b)
    for k in range(l_len):
        idx, ss, mk, ds = lut8s[l_off + k]
        t = table(list(lut8data[idx]), 'uint8_t')
        parts.append(f'((uint64_t){t}[(uint8_t)(({srcv} >> {ss}) & {mk})] << {ds})')
    for k in range(w_len):
        m, doff, dlen, ss, ds = wides[w_off + k]
        t = table(list(widedata[doff:doff + dlen]))
        x = f'(({srcv} >> {ss}) & 0x{m:x}ULL)'
        parts.append(f'(({x} < {dlen}ULL ? {t}[{x}] : 0ULL) << {ds})')
    return ' | '.join(parts)


act = sorted(set(word_offsets) | {off + j for off, w, _ in groups for j in range(w)})
body = []
body.append('  for (uint32_t i = 0; i < %d; i++) best[i] = s[i];' % W)
body.append('  uint64_t cand[%d];' % W)
for p in range(P):
    body.append(f'  do {{  // permutation {p}')
    body.append('    bool less = false;')
    for gi, off in enumerate(word_offsets):
        expr = emit_wordperm(word_perms[gi * P + p], f's[{off}]')
        body.append(f'    {{ uint64_t c = {expr};')
        body.append(f'      if (!less) {{ if (c > best[{off}]) break; less = c < best[{off}]; }}')
        body.append(f'      cand[{off}] = c; }}')
    for off, w, plans in groups:
        for j in range(w):
            body.append(f'    cand[{off + j}] = 0;')
        body += emit_plan(plans[p], f'(s + {off})', f'(cand + {off})', '    ')
        body.append('    if (!less) {')
        for j in range(w):
            body.append(f'      if (cand[{off + j}] != best[{off + j}]) {{ if (cand[{off + j}] > best[{off + j}]) break; less = true; goto lt{p}_{off}; }}')
        body.append(f'    }}\n    lt{p}_{off}:;')
    body.append('    if (!less) break;')
    body.append('    ' + ' '.join(f'best[{o}] = cand[{o}];' for o in act))
    body.append('  } while (0);')

with open(sys.argv[2], 'w') as f:
    f.write('// Generated by gen_orbit.py from orbit.bin: do not edit.\n#pragma once\n#include <stdint.h>\n')
    f.write(f'#define ORB_GEN_WORDS {W}\n')
    f.write('\n'.join(tables) + '\n')
    f.write('__device__ static void orb_canon_gen(const uint64_t *s, uint64_t *best) {\n')
    f.write('\n'.join(body) + '\n}\n')
    # The same canonicalizer with a block barrier after each permutation: the
    # warps of a block then run one permutation's code at a time, which keeps
    # it in the instruction cache (the code of all permutations does not fit).
    # Every thread of the block must call it (the explorer's k_fp_sync does).
    sync = []
    for line in body:
        line = line.replace('goto lt', 'goto slt').replace('    lt', '    slt')
        sync.append(line + '\n  __syncthreads();' if line == '  } while (0);' else line)
    f.write('__device__ static void orb_canon_gen_sync(const uint64_t *s, uint64_t *best) {\n')
    f.write('\n'.join(sync) + '\n}\n')
print(f'perms={P} words={W} word_groups={G} plan_groups={PG} tables={len(tables)} lines={len(body)}')
