
# -*- coding: utf-8 -*-
"""Repack the fused predictor.onnx into pred.bin, the weight file npred.dll reads.

    python export_npred.py <predictor.onnx> <pred.bin>

int4 weights are re-laid for the AVX2 kernel (low/high nibbles of two blocks share a byte row),
per-block scales are kept in fp16 and fp32, norms/heads/embeddings are fp32.
File: "NPRD0001", int32 count, then per tensor: int32 name length, name, int32 dtype code,
int32 byte count, zero padding to a 64-byte boundary, the bytes.
"""
import struct
import sys

import numpy as np
import onnx
from onnx import numpy_helper as nh

SRC, OUT = sys.argv[1], sys.argv[2]
m = onnx.load(SRC)
g = m.graph
init = {i.name:i for i in g.initializer}
A=lambda n: nh.to_array(init[n])
T=[]  # (name, array)
def add(name,a):
    T.append((name,np.ascontiguousarray(a)))
def mat(prefix,node):
    at={a.name:a.i for a in node.attribute}
    K,N=at["K"],at["N"]; nb=K//32
    assert at["bits"]==4 and at["block_size"]==32 and len(node.input)<=3 or node.input[3]==""
    blob=A(node.input[1]).reshape(N,nb,16); sc=A(node.input[2]).reshape(N,nb).astype(np.float32)
    w=np.empty((N,nb,32),np.uint8); w[:,:,0::2]=blob&15; w[:,:,1::2]=blob>>4
    assert nb%2==0
    lo=w[:,0::2,:]; hi=w[:,1::2,:]
    qs=(lo|(hi<<4)).astype(np.uint8)   # [N, nb/2, 32]
    add(prefix+".qs",qs); add(prefix+".d",sc.astype(np.float16)); add(prefix+".s",sc)
    add(prefix+".dim",np.array([K,N],np.int32))
mm=[n for n in g.node if n.op_type=="MatMulNBits"]
mat("proj",mm[0]); add("proj.b",A("proj.b"))
names=["qkv1","q2","k2","v2","o1","o2","gu1","g2","u2","d1","d2"]
assert len(mm)==1+55
for l in range(5):
    for j,nm in enumerate(names):
        mat("L%d.%s"%(l,nm),mm[1+l*11+j])
norms=[n for n in g.node if n.op_type in("SimplifiedLayerNormalization","SkipSimplifiedLayerNormalization")]
assert len(norms)==1+5*4
add("ln1_0",A(norms[0].input[1] if norms[0].op_type=="SimplifiedLayerNormalization" else norms[0].input[2]))
for l in range(5):
    q,k,s1,s2=norms[1+l*4:5+l*4]
    assert q.op_type==k.op_type=="SimplifiedLayerNormalization" and s1.op_type==s2.op_type=="SkipSimplifiedLayerNormalization"
    add("L%d.qn"%l,A(q.input[1])); add("L%d.kn"%l,A(k.input[1])); add("L%d.ln2"%l,A(s1.input[2])); add("L%d.nxt"%l,A(s2.input[2]))
for n in ["cos_cache_9","sin_cache_10","codec_emb.W","eA","eB","hV","hU"]:
    add(n,A(n).astype(np.float32))
with open(OUT,"wb") as f:
    f.write(b"NPRD0001"); f.write(struct.pack("<i",len(T)))
    pos=12
    for name,a in T:
        nb=name.encode(); code={np.dtype(np.uint8):0,np.dtype(np.float16):1,np.dtype(np.float32):2,np.dtype(np.int32):3}[a.dtype]
        hdr=struct.pack("<i",len(nb))+nb+struct.pack("<ii",code,a.nbytes)
        pos+=len(hdr); pad=(-pos)%64
        f.write(hdr); f.write(b"\0"*pad); f.write(a.tobytes()); pos+=pad+a.nbytes
print(len(T),"tensors", sum(a.nbytes for _,a in T)/1e6,"MB")
print([ (i.name,[d.dim_value for d in i.type.tensor_type.shape.dim]) for i in g.input])
