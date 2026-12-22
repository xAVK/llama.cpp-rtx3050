#!/usr/bin/env python3
"""Count GGUF tensor types in the first shard (pure stdlib)."""
import struct, sys, collections

TYPES = {0:"F32",1:"F16",2:"Q4_0",3:"Q4_1",6:"Q5_0",7:"Q5_1",8:"Q8_0",9:"Q8_1",10:"Q2_K",11:"Q3_K",12:"Q4_K",13:"Q5_K",14:"Q6_K",15:"Q8_K",16:"IQ2_XXS",17:"IQ2_XS",18:"IQ3_XXS",19:"IQ1_S",20:"IQ4_NL",21:"IQ3_S",22:"IQ2_S",23:"IQ4_XS",24:"I8",25:"I16",26:"I32",27:"I64",28:"F64",29:"IQ1_M",30:"BF16",31:"Q4_0_4_4",32:"Q4_0_4_8",33:"Q4_0_8_8",34:"TQ1_0",35:"TQ2_0",36:"IQ4_NL_4_4",39:"MXFP4",40:"Q1_0"}
SCALAR = {0:"<B",1:"<b",2:"<H",3:"<h",4:"<I",5:"<i",6:"<f",7:"?",10:"<Q",11:"<q",12:"<d"}

path = sys.argv[1]
f = open(path, 'rb')
def rd(n): return f.read(n)
def r_u32(): return struct.unpack('<I', rd(4))[0]
def r_u64(): return struct.unpack('<Q', rd(8))[0]
def r_str():
    n = r_u64(); return rd(n).decode('utf-8', 'replace')
def r_val(t):
    if t == 8:  # string
        return r_str()
    if t == 9:  # array
        et = r_u32(); n = r_u64()
        for _ in range(n):
            r_val(et)
        return None
    fmt = SCALAR.get(t)
    if fmt is None:
        raise ValueError(f"bad value type {t}")
    return struct.unpack(fmt, rd(struct.calcsize(fmt)))[0]

magic = rd(4)
if magic != b'GGUF':
    raise SystemExit(f"not gguf: {magic!r}")
version = r_u32(); n_tensors = r_u64(); n_kv = r_u64()
for _ in range(n_kv):
    key = r_str(); vt = r_u32(); r_val(vt)
counts = collections.Counter(); sizes = collections.defaultdict(int)
for _ in range(n_tensors):
    name = r_str(); nd = r_u32(); dims = [r_u64() for _ in range(nd)]
    tt = r_u32(); off = r_u64()
    counts[TYPES.get(tt, str(tt))] += 1
    if name.startswith('blk.'):
        layer = int(name.split('.')[1])
        if layer < 36:
            sizes[TYPES.get(tt, str(tt))] += 1
    if 'per_layer_token_embd' in name:
        print("PLE tensor:", name, TYPES.get(tt, str(tt)), dims)
print(f"version={version} tensors={n_tensors} kv={n_kv}")
print("ALL:", dict(counts.most_common()))
print("in blk.<36:", dict(sorted(sizes.items())))
# show non-expert tensors in a sample layer (blk.0) with types
f.seek(0)
