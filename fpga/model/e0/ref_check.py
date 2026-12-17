#!/usr/bin/env python3
"""Tile reference of mx storage (LBM_MX_REF).

    ref_check.py WORK      WORK of e0_check.py (gen, run) with the mx_ref* configs

X1: fields and probe of every reference run byte-identical to mx (mx_k12_ref
to mx_k12; mx_base, if present, is mx run by the model before the change).
Then e/eps, bits per population, bytes per update (packed rows), mass drift, failures.
"""
import os, sys, filecmp, re
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e0_check as E
work = sys.argv[1]
CS = list(E.C.CASES)

def same(a, b):
    """fields/ and probe.csv byte-identical"""
    if not (E.ok(a) and E.ok(b)):
        return None
    fa, fb = os.path.join(a, 'fields'), os.path.join(b, 'fields')
    its = sorted(os.listdir(fa))
    if its != sorted(os.listdir(fb)):
        return False
    for it in its:
        for f in os.listdir(os.path.join(fa, it)):
            if not filecmp.cmp(os.path.join(fa, it, f), os.path.join(fb, it, f), shallow=False):
                return False
    pa, pb = os.path.join(a, 'probe.csv'), os.path.join(b, 'probe.csv')
    if os.path.exists(pa) and not filecmp.cmp(pa, pb, shallow=False):
        return False
    return True

def summ(d):
    try:
        l = [x for x in open(os.path.join(d, 'run.log')) if x.startswith('SUMMARY')][-1]
    except (OSError, IndexError):
        return {}
    return dict(re.findall(r'(\w+)=(\S+)', l))

print('X1: identity of the fields and the probe')
pairs = [('mx_base', 'mx', 'key off = model before'), ('mx_ref', 'mx', 'ref EQ B4 K4'),
         ('mx_ref_k1', 'mx', 'ref EQ K1'), ('mx_ref_b2', 'mx', 'ref EQ B2'), ('mx_ref_rand', 'mx', 'ref random'),
         ('mx_ref_pack', 'mx', 'ref + packed rows'), ('mx_pack', 'mx', 'packed rows'),
         ('mx_k12_ref', 'mx_k12', 'K12 ref = K12')]
bad = 0
for c in CS:
    for a, b, lab in pairs:
        if a == 'mx_base' and not os.path.isdir(os.path.join(work, c, a)):
            continue
        v = same(os.path.join(work, c, a), os.path.join(work, c, b))
        print('%-13s %-26s %s' % (c, lab, {None: 'missing', True: 'yes', False: 'NO'}[v]))
        bad += v is not True
print('all identical' if not bad else '%d not identical or missing' % bad)

cfgs = ['mx', 'mx_ref', 'mx_ref_k1', 'mx_ref_b2', 'mx_ref_rand', 'mx_k12', 'mx_k12_ref']
print('\ne/eps')
print('| run | ' + ' | '.join(CS) + ' |')
for g in cfgs:
    row = []
    for c in CS:
        v = E.verdict(work, c, g)
        row.append('–' if v is None else '%.3g' % v[0])
    print('| %s | %s |' % (g, ' | '.join(row)))
for key, lab in (('bits_per_pop', 'bits per population (fluid cells: width + 4-bit tag)'),
                 ('pack_bytes_per_update', 'bytes per update, packed rows (F4)'),
                 ('mass_int_drift', 'integer mass drift'), ('enc_fail', 'encoder failures')):
    print('\n' + lab)
    print('| run | ' + ' | '.join(CS) + ' | mean |')
    for g in cfgs + ['mx_pack', 'mx_ref_pack']:
        vals = [summ(os.path.join(work, c, g)).get(key) for c in CS]
        if not any(vals):
            continue
        try:
            m = '%.2f' % (sum(float(v) for v in vals) / len(vals))
        except (TypeError, ValueError):
            m = ''
        print('| %s | %s | %s |' % (g, ' | '.join(v or '–' for v in vals), m))
