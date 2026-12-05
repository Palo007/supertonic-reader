# -*- coding: utf-8 -*-
"""ONNX graph transforms that turn the stock Libra-TTS graphs into the fast CPU set.

Build-time only (needs `onnx`); the app never imports this. Each function maps
one .onnx file to another and is a cleaned copy of a script proven in the P0
scratch work (quant3 / batchify / talkerize / stepgraph2):

  quantize()    weight-only MatMulNBits (bits, block 32, accuracy_level 4)
  batchify()    predictor: batch dimension B (reshapes keep dim 0)
  talkerize()   talker: explicit `pos` + additive `bias` inputs, batch dim B
  stepgraph()   talker step graph with one past/present pair per layer, so a
                step returns only the new k/v row and no cache is copied
  slim()        smaller file and RAM: fp32 lookup tables (Gather data) stored as
                fp16 with a Cast after the Gather; optional tables cut to 1 row
"""

from __future__ import annotations

import numpy as np
import onnx
from onnx import TensorProto as TP
from onnx import helper as hp
from onnx import numpy_helper as nh


def _const_value(node):
    return [a for a in node.attribute if a.name == "value"][0].t


def quantize(src: str, dst: str, bits: int, block: int = 32, accuracy: int | None = 4) -> None:
    """MatMul -> MatMulNBits, symmetric, every MatMul that has a constant weight."""
    from onnxruntime.quantization.matmul_nbits_quantizer import (
        DefaultWeightOnlyQuantConfig, MatMulNBitsQuantizer)

    m = onnx.load(src)
    cfg = DefaultWeightOnlyQuantConfig(block_size=block, is_symmetric=True,
                                       accuracy_level=accuracy, bits=bits,
                                       op_types_to_quantize=("MatMul",))
    q = MatMulNBitsQuantizer(m, nodes_to_exclude=[], algo_config=cfg)
    q.process()
    q.model.save_model_to_file(dst, False)


def slim(src: str, dst: str, one_row: tuple[str, ...] = (), min_bytes: int = 1 << 20) -> dict:
    """Store every large fp32 initializer that is only ever the data input of Gather as fp16,
    and cast each Gather's (small) output back to fp32. Only gathered rows are cast at run time,
    so no full fp32 copy comes back at load. Tables named in `one_row` keep only row 0: for the
    step graph's text embedding, which is gathered with zero text tokens and so never read.
    Returns {table: (old_bytes, new_bytes)}."""
    m = onnx.load(src)
    g = m.graph
    cons: dict[str, list] = {}
    for n in g.node:
        for k, i in enumerate(n.input):
            cons.setdefault(i, []).append((n, k))
    report = {}
    for t in g.initializer:
        users = cons.get(t.name, [])
        if t.data_type != TP.FLOAT or not users or any(n.op_type != "Gather" or k != 0 for n, k in users):
            continue
        a = nh.to_array(t)
        if t.name in one_row:
            a = a[:1]
        elif a.nbytes < min_bytes:
            continue
        old = int(np.prod(t.dims)) * 4
        t.CopyFrom(nh.from_array(a.astype(np.float16), t.name))
        report[t.name] = (old, a.size * 2)
        for n, _ in users:
            out = n.output[0]
            n.output[0] = out + "__f16"
            g.node.append(hp.make_node("Cast", [out + "__f16"], [out], to=TP.FLOAT, name=n.name + "__cast"))
    # a Cast appended at the end must come after its producer and before its users: re-sort
    order, seen, avail = [], set(), {i.name for i in g.input} | {t.name for t in g.initializer} | {""}
    nodes = list(g.node)
    while nodes:
        rest = []
        for n in nodes:
            if all(i in avail for i in n.input):
                order.append(n)
                avail.update(n.output)
            else:
                rest.append(n)
        if len(rest) == len(nodes):
            raise RuntimeError("slim: graph has a cycle or a missing input")
        nodes = rest
    del g.node[:]
    g.node.extend(order)
    onnx.save(m, dst)
    return report


def batchify(src: str, dst: str) -> None:
    """Predictor with a batch dimension: Reshape targets that start with 1 start with 0."""
    m = onnx.load(src, load_external_data=False)
    g = m.graph
    cn = {n.output[0]: n for n in g.node if n.op_type == "Constant"}
    ini = {i.name: i for i in g.initializer}
    cnt = 0
    for n in g.node:
        if n.op_type != "Reshape":
            continue
        nm = n.input[1]
        if nm in cn:
            t = _const_value(cn[nm])
            arr = nh.to_array(t).copy()
            if arr.size and arr[0] == 1:
                arr[0] = 0
                t.CopyFrom(nh.from_array(arr, t.name))
                cnt += 1
        elif nm in ini:
            arr = nh.to_array(ini[nm]).copy()
            if arr.size and arr[0] == 1:
                arr[0] = 0
                ini[nm].CopyFrom(nh.from_array(arr, nm))
                cnt += 1
    print("batchify: patched reshapes", cnt)

    def setb(vi, axis):
        d = vi.type.tensor_type.shape.dim[axis]
        d.ClearField("dim_value")
        d.dim_param = "B"

    for i in g.input:
        if i.name in ("h", "code"):
            setb(i, 0)
        if i.name in ("past_k", "past_v"):
            setb(i, 1)
    for o in g.output:
        if o.name == "logits":
            setb(o, 0)
        if o.name in ("present_k", "present_v"):
            setb(o, 1)
    for vi in list(g.value_info):
        g.value_info.remove(vi)
    onnx.save(m, dst)


def talkerize(src: str, dst: str) -> None:
    """Talker taking `pos` [B,F] and `bias` [B,1,F,T], batched over B."""
    m = onnx.load(src, load_external_data=False)
    g = m.graph
    byo, cn = {}, {}
    for n in g.node:
        for o in n.output:
            byo[o] = n
        if n.op_type == "Constant":
            cn[n.output[0]] = n
    cnt = 0
    for n in g.node:
        if n.op_type == "Reshape" and n.input[1] in byo and byo[n.input[1]].op_type == "Concat":
            f = byo[n.input[1]].input[0]
            if f in cn:
                t = _const_value(cn[f])
                arr = nh.to_array(t).copy()
                if arr.size == 1 and arr[0] == 1:
                    t.CopyFrom(nh.from_array(np.array([0], arr.dtype), t.name))
                    cnt += 1
    print("talkerize: patched reshape concats", cnt)
    # rope positions come from `pos`; the causal mask becomes the `bias` input
    for n in g.node:
        if n.name == "/stack/Cast_4":
            n.input[0] = "pos"
    t = _const_value(cn["/stack/Constant_149_output_0"])
    t.CopyFrom(nh.from_array(np.array([1, 3], np.int64), t.name))
    k = 0
    for n in g.node:
        for i, x in enumerate(n.input):
            if x == "/stack/Where_output_0":
                n.input[i] = "bias"
                k += 1
    print("talkerize: bias uses", k)
    for i in g.input:
        d = i.type.tensor_type.shape.dim[0]
        if i.name in ("text_ids", "text_mask", "codec_ids", "codec_mask", "codes"):
            d.ClearField("dim_value")
            d.dim_param = "B"
        if i.name in ("past_k", "past_v"):
            d = i.type.tensor_type.shape.dim[1]
            d.ClearField("dim_value")
            d.dim_param = "B"
    g.input.append(hp.make_tensor_value_info("pos", TP.INT64, ["B", "F"]))
    g.input.append(hp.make_tensor_value_info("bias", TP.FLOAT, ["B", 1, "F", "T"]))
    for o in g.output:
        if o.name in ("h", "logits"):
            d = o.type.tensor_type.shape.dim[0]
            d.ClearField("dim_value")
            d.dim_param = "B"
        if o.name in ("present_k", "present_v"):
            d = o.type.tensor_type.shape.dim[1]
            d.ClearField("dim_value")
            d.dim_param = "B"
    for vi in list(g.value_info):
        g.value_info.remove(vi)
    onnx.save(m, dst)


def stepgraph(src: str, dst: str) -> None:
    """Step graph of a talkerized talker: past_k0..13 / past_v0..13 in, present_k*/present_v* (one row) out."""
    m = onnx.load(src, load_external_data=False)
    g = m.graph
    byo, cons = {}, {}
    for n in g.node:
        for o in n.output:
            byo[o] = n
        for i in n.input:
            cons.setdefault(i, []).append(n)

    def const_i(name):
        c = [x for x in g.node if x.op_type == "Constant" and x.output[0] == name][0]
        return int(nh.to_array(_const_value(c)))

    for nm, arr in (("qg_shape", [0, 8, 2, 128]), ("s0", [0]), ("sm1", [-1]),
                    ("sbig", [2 ** 31 - 1]), ("ax3", [3])):
        g.initializer.append(nh.from_array(np.array(arr, np.int64), nm))
    g.initializer.append(nh.from_array(np.array(2, np.int64), "idx2"))
    gl = {}
    for n in g.node:
        if n.op_type == "Gather" and n.input[0] in ("past_k", "past_v"):
            gl[n.output[0]] = f"{n.input[0]}{const_i(n.input[1])}"
    kn, vn, new, drop = [], [], [], set()
    for n in list(g.node):
        if n.op_type != "MatMul" or n.input[1] not in byo:
            continue
        p = byo[n.input[1]]
        if p.op_type == "Transpose" and byo[p.input[0]].op_type == "Reshape":
            rs = byo[p.input[0]]
            tile = byo[rs.input[0]]
            un = byo[tile.input[0]]
            kc = byo[un.input[0]]
            assert kc.op_type == "Concat" and kc.input[0] in gl
            pk, knew = gl[kc.input[0]], kc.input[1]
            li = int(pk[6:])
            kn.append(li)
            q = n.input[0]
            qg, t1, t2, sp, sn = q + "_g", q + "_tp", q + "_tn", q + "_sp", q + "_sn"
            new += [hp.make_node("Reshape", [q, "qg_shape"], [qg]),
                    hp.make_node("Transpose", [pk], [t1], perm=[0, 1, 3, 2]),
                    hp.make_node("Transpose", [knew], [t2], perm=[0, 1, 3, 2]),
                    hp.make_node("MatMul", [qg, t1], [sp]),
                    hp.make_node("MatMul", [qg, t2], [sn]),
                    hp.make_node("Concat", [sp, sn], [n.output[0]], axis=-1),
                    hp.make_node("Identity", [knew], [f"present_k{li}"])]
            drop.add(id(n))
        elif (p.op_type == "Reshape" and byo[p.input[0]].op_type == "Tile"
              and byo[n.input[0]].op_type == "Softmax"):
            un = byo[byo[p.input[0]].input[0]]
            vc = byo[un.input[0]]
            assert vc.op_type == "Concat" and vc.input[0] in gl
            pv, vnew = gl[vc.input[0]], vc.input[1]
            li = int(pv[6:])
            vn.append(li)
            pr = n.input[0]
            tr = cons[n.output[0]][0]
            rr = cons[tr.output[0]][0]
            rr.input[0] = n.output[0]
            a, b, o1, o2 = pr + "_a", pr + "_b", pr + "_o1", pr + "_o2"
            new += [hp.make_node("Slice", [pr, "s0", "sm1", "ax3"], [a]),
                    hp.make_node("Slice", [pr, "sm1", "sbig", "ax3"], [b]),
                    hp.make_node("MatMul", [a, pv], [o1]),
                    hp.make_node("Mul", [b, vnew], [o2]),
                    hp.make_node("Add", [o1, o2], [n.output[0]]),
                    hp.make_node("Identity", [vnew], [f"present_v{li}"])]
            drop.add(id(n))
    assert len(kn) == 14 and len(vn) == 14 and sorted(kn) == list(range(14)), (len(kn), len(vn))
    keep = [n for n in g.node if id(n) not in drop
            and not (n.op_type == "Gather" and n.input[0] in ("past_k", "past_v"))]
    del g.node[:]
    g.node.extend(keep + new)
    for n in g.node:
        for i, x in enumerate(n.input):
            if x in ("past_k", "past_v"):
                assert n.op_type == "Shape"
                n.input[i] = "past_k0"
                for c in cons[n.output[0]]:
                    c.input[1] = "idx2"
    for nm in ("past_k", "past_v"):
        for i in list(g.input):
            if i.name == nm:
                g.input.remove(i)
    for nm in [f"past_{x}{i}" for x in "kv" for i in range(14)]:
        g.input.append(hp.make_tensor_value_info(nm, TP.FLOAT, ["B", 8, "S", 128]))
    for o in list(g.output):
        if o.name in ("present_k", "present_v"):
            g.output.remove(o)
    for li in range(14):
        for x in "kv":
            g.output.append(hp.make_tensor_value_info(f"present_{x}{li}", TP.FLOAT, ["B", 8, 1, 128]))
    # topological sort + prune what no output needs
    nodes = list(g.node)
    prod = {}
    for i, n in enumerate(nodes):
        for o in n.output:
            prod[o] = i
    need, st = set(), [prod[o.name] for o in g.output]
    while st:
        j = st.pop()
        if j in need:
            continue
        need.add(j)
        for x in nodes[j].input:
            if x in prod:
                st.append(prod[x])
    order, done = [], set()
    for i in sorted(need):
        stack = [(i, 0)]
        while stack:
            j, s = stack.pop()
            if j in done:
                continue
            if s == 0:
                stack.append((j, 1))
                for x in nodes[j].input:
                    if x in prod and prod[x] not in done:
                        stack.append((prod[x], 0))
            else:
                done.add(j)
                order.append(nodes[j])
    print("stepgraph: nodes", len(nodes), "->", len(order))
    del g.node[:]
    g.node.extend(order)
    for vi in list(g.value_info):
        g.value_info.remove(vi)
    onnx.save(m, dst)


def fuse_predictor(src: str, dst: str) -> dict:
    """Rebuild the batched Libra predictor step graph with far fewer nodes, same weights and I/O.

    The quantized blobs are reused as they are. q/k/v and gate/up first-stage MatMulNBits (same input) are
    concatenated along N and split again; RMS norms become SimplifiedLayerNormalization /
    SkipSimplifiedLayerNormalization (residual add + norm); per-layer attention is one GroupQueryAttention
    (rotary, GQA, past/present) with the external [5, B, 8, S, 128] cache layout kept; SiLU is QuickGelu.
    Needs onnx opset 17 + com.microsoft."""
    m = onnx.load(src)
    g = m.graph
    init = {i.name: i for i in g.initializer}
    prod = {o: n for n in g.node for o in n.output}
    cons: dict = {}
    for n in g.node:
        for x in n.input:
            cons.setdefault(x, []).append(n)
    byname = {n.name: n for n in g.node}
    arr = lambda nm: nh.to_array(init[nm])  # noqa: E731

    def cval(nm):  # value of a Constant node output
        return nh.to_array(next(a.t for a in prod[nm].attribute if a.name == "value"))

    def sfx(i):
        return "" if i == 0 else "_%d" % i

    def mnb(base):  # (Q4 name, scales name, K, N) of a /stack/<base>/MatMul(_1)_Q4 node
        n = byname[base]
        at = {a.name: a.i for a in n.attribute}
        return n.input[1], n.input[2], at["K"], at["N"]

    def lead_w(nm):  # the Mul(x, w) weight reached from tensor nm through Reshape -> Mul(*Div) -> Mul(w)
        r = next(c for c in cons[nm] if c.op_type == "Reshape")
        mul = next(c for c in cons[r.output[0]] if c.op_type == "Mul")
        return next(c for c in cons[mul.output[0]] if c.op_type == "Mul").input[1]

    cfg = dict(H=16, KV=8, hd=128, eps=1e-6, L=5, theta=1e6)
    nodes, inits = [], []
    cnt = [0]

    def name(p):
        cnt[0] += 1
        return "%s_%d" % (p, cnt[0])

    def const(p, a):
        nm = name(p)
        inits.append(nh.from_array(np.asarray(a), nm))
        return nm

    def op(t, ins, n_out=1, domain="", **kw):
        outs = [name(t.lower()) for _ in range(n_out)]
        nodes.append(hp.make_node(t, list(ins), outs, name=outs[0] + "_n", domain=domain, **kw))
        return outs[0] if n_out == 1 else outs

    def keep(nm):  # reuse an original initializer unchanged
        inits.append(init[nm])
        return nm

    def nbits(a, b, s, K, N, bias=None):
        return op("MatMulNBits", [a, b, s, "", "", bias or ""] if bias else [a, b, s], domain="com.microsoft",
                  K=K, N=N, bits=4, block_size=32, accuracy_level=4)

    def sln(x, w):
        return op("SimplifiedLayerNormalization", [x, w], axis=-1, epsilon=cfg["eps"])

    def skip_sln(x, skip, w):
        o = op("SkipSimplifiedLayerNormalization", [x, skip, w], n_out=4, domain="com.microsoft", epsilon=cfg["eps"])
        return o[0], o[3]

    # ---- the step index S (cache length) and the position-independent constants
    shp = op("Shape", ["past_k"])
    S = op("Gather", [shp, const("i3", np.array(3, np.int64))], axis=0)
    S32 = op("Cast", [S], to=TP.INT32)
    tot = op("Add", [S32, const("one32", np.array(1, np.int32))])
    seqk = op("Expand", [S32, op("Shape", ["code"])])
    hd2 = cfg["hd"] // 2
    inv = (1.0 / (np.float32(cfg["theta"]) ** (np.arange(0, cfg["hd"], 2, dtype=np.float32) / np.float32(cfg["hd"])))).astype(np.float32)
    ang = np.arange(64, dtype=np.float32)[:, None] * inv[None, :]
    cos_c, sin_c = const("cos_cache", np.cos(ang).astype(np.float32)), const("sin_cache", np.sin(ang).astype(np.float32))

    # ---- input embedding: S == 0 -> h; S == 1 -> codec_emb[code]; S >= 2 -> low-rank group embedding of code
    gi = op("Clip", [op("Sub", [S, const("two", np.array(2, np.int64))]), const("c0", np.array(0, np.int64)),
                     const("c14", np.array(14, np.int64))])
    ce = op("Gather", [keep("codec_emb.W"), "code"], axis=0)
    ea = op("Gather", [op("Gather", [keep("eA"), gi], axis=0), "code"], axis=0)
    lr = op("MatMul", [ea, op("Gather", [keep("eB"), gi], axis=0)])
    e1 = op("Where", [op("Equal", [S, const("one64", np.array(1, np.int64))]), ce, lr])
    x0 = op("Where", [op("Equal", [S, const("zero64", np.array(0, np.int64))]), "h", e1])
    x0 = op("Unsqueeze", [x0, const("ax1", np.array([1], np.int64))])
    pn = byname["/proj/MatMul_Q4"]
    pat = {a.name: a.i for a in pn.attribute}
    x = nbits(x0, keep(pn.input[1]), keep(pn.input[2]), pat["K"], pat["N"], bias=keep("proj.b"))

    # ---- stack
    pk, pv = [], []
    xn = sln(x, keep(prod[byname["/stack/q/MatMul_Q4"].input[0]].input[1]))
    res = x
    for l in range(cfg["L"]):
        s = sfx(l)
        q1, qs1, K1, rq = mnb("/stack/q%s/MatMul_Q4" % s)
        k1, ks1, _, rk = mnb("/stack/k%s/MatMul_Q4" % s)
        v1, vs1, _, rv = mnb("/stack/v%s/MatMul_Q4" % s)
        q2, qs2, _, Nq = mnb("/stack/q%s/MatMul_1_Q4" % s)
        k2, ks2, _, Nk = mnb("/stack/k%s/MatMul_1_Q4" % s)
        v2, vs2, _, Nv = mnb("/stack/v%s/MatMul_1_Q4" % s)
        # fused first stage: B [N, blocks, blob] and scales [N, blocks] concatenated along N
        qkvB = const("qkvB", np.concatenate([arr(q1), arr(k1), arr(v1)], 0))
        qkvS = const("qkvS", np.concatenate([arr(qs1), arr(ks1), arr(vs1)], 0))
        r = nbits(xn, qkvB, qkvS, K1, rq + rk + rv)
        rqo, rko, rvo = op("Split", [r, const("split3", np.array([rq, rk, rv], np.int64))], n_out=3, axis=-1)
        q = nbits(rqo, keep(q2), keep(qs2), rq, Nq)
        k = nbits(rko, keep(k2), keep(ks2), rk, Nk)
        v = nbits(rvo, keep(v2), keep(vs2), rv, Nv)
        qn = lead_w(byname["/stack/q%s/MatMul_1_Q4" % s].output[0])
        kn = lead_w(byname["/stack/k%s/MatMul_1_Q4" % s].output[0])
        qh = op("Reshape", [q, const("shq", np.array([0, 1, cfg["H"], cfg["hd"]], np.int64))])
        kh = op("Reshape", [k, const("shk", np.array([0, 1, cfg["KV"], cfg["hd"]], np.int64))])
        qh = sln(qh, keep(qn))
        kh = sln(kh, keep(kn))
        qf = op("Reshape", [qh, const("shqf", np.array([0, 1, cfg["H"] * cfg["hd"]], np.int64))])
        kf = op("Reshape", [kh, const("shkf", np.array([0, 1, cfg["KV"] * cfg["hd"]], np.int64))])
        a, pkl, pvl = op("GroupQueryAttention", [qf, kf, v, op("Gather", ["past_k", const("li", np.array(l, np.int64))], axis=0),
                                                 op("Gather", ["past_v", const("li", np.array(l, np.int64))], axis=0),
                                                 seqk, tot, cos_c, sin_c], n_out=3, domain="com.microsoft",
                         num_heads=cfg["H"], kv_num_heads=cfg["KV"], do_rotary=1, rotary_interleaved=0)
        ax0 = const("ax0", np.array([0], np.int64))
        pk.append(op("Unsqueeze", [pkl, ax0]))
        pv.append(op("Unsqueeze", [pvl, ax0]))
        o1, os1, Ko, _ = mnb("/stack/o%s/MatMul_Q4" % s)
        o2, os2, _, No = mnb("/stack/o%s/MatMul_1_Q4" % s)
        y = nbits(nbits(a, keep(o1), keep(os1), Ko, 192), keep(o2), keep(os2), 192, No)
        ln2 = prod[byname["/stack/gate%s/MatMul_Q4" % s].input[0]].input[1]
        xn, res = skip_sln(y, res, keep(ln2))
        g1, gs1, Kg, rg = mnb("/stack/gate%s/MatMul_Q4" % s)
        u1, us1, _, ru = mnb("/stack/up%s/MatMul_Q4" % s)
        g2, gs2, _, Ng = mnb("/stack/gate%s/MatMul_1_Q4" % s)
        u2, us2, _, Nu = mnb("/stack/up%s/MatMul_1_Q4" % s)
        guB = const("guB", np.concatenate([arr(g1), arr(u1)], 0))
        guS = const("guS", np.concatenate([arr(gs1), arr(us1)], 0))
        r = nbits(xn, guB, guS, Kg, rg + ru)
        rgo, ruo = op("Split", [r, const("split2", np.array([rg, ru], np.int64))], n_out=2, axis=-1)
        ge = op("QuickGelu", [nbits(rgo, keep(g2), keep(gs2), rg, Ng)], domain="com.microsoft", alpha=1.0)
        mid = op("Mul", [ge, nbits(ruo, keep(u2), keep(us2), ru, Nu)])
        d1, ds1, Kd, _ = mnb("/stack/down%s/MatMul_Q4" % s)
        d2, ds2, _, Nd = mnb("/stack/down%s/MatMul_1_Q4" % s)
        dn = nbits(nbits(mid, keep(d1), keep(ds1), Kd, 192), keep(d2), keep(ds2), 192, Nd)
        if l + 1 < cfg["L"]:
            nxt = prod[byname["/stack/q_%d/MatMul_Q4" % (l + 1)].input[0]].input[1]
        else:
            nxt = "stack.norm"
        xn, res = skip_sln(dn, res, keep(nxt))
    inits_out = [op("Concat", pk, axis=0), op("Concat", pv, axis=0)]

    # ---- output head: low-rank per-group matrix, group = clip(S - 1)
    g1_ = op("Clip", [op("Sub", [S, const("one64b", np.array(1, np.int64))]), const("c0", np.array(0, np.int64)),
                      const("c14", np.array(14, np.int64))])
    h2 = op("Reshape", [xn, const("shh", np.array([-1, 1024], np.int64))])
    t = op("Gemm", [h2, op("Gather", [keep("hV"), g1_], axis=0)], transB=1)
    logits = op("Gemm", [t, op("Gather", [keep("hU"), g1_], axis=0)], transB=1)

    # ---- assemble (outputs renamed to the original output names)
    outmap = {"logits": logits, "present_k": inits_out[0], "present_v": inits_out[1]}
    for n in nodes:
        for i, o in enumerate(n.output):
            for k_, v_ in outmap.items():
                if o == v_:
                    n.output[i] = k_
    seen, uniq = set(), []
    for t_ in inits:
        if t_.name not in seen:
            seen.add(t_.name)
            uniq.append(t_)
    ng = hp.make_graph(nodes, g.name, list(g.input), list(g.output), uniq)
    nm = hp.make_model(ng, opset_imports=list(m.opset_import))
    nm.ir_version = m.ir_version
    # no onnx.checker: SimplifiedLayerNormalization is an ORT op in the default domain, unknown to onnx
    onnx.save(nm, dst)
    print("fuse_predictor: nodes", len(g.node), "->", len(nodes))
    return {"nodes": len(nodes)}


def snakeify(src: str, dec_dst: str, snake_dst: str, data_name: str = "decoder.data") -> int:
    """Split the codec decoder into one external weight file and two small graphs.

    `src` is the stock fp32 decoder (weights inline). Writes, in one folder,
    data_name (all weights, once), dec_dst (the original nodes) and snake_dst (the same graph
    with every Snake activation x + ib[c]*sin(a[c]*x)^2, written as Mul -> Sin -> Pow 2 -> Mul ->
    Add over channels-last x, replaced by one custom-op node libra::Snake(x, a, ib), see
    native/snake.dll). The rotary-embedding Sin nodes of the pre-transformer are left alone.
    Both graphs point at the same weights, so the disk cost is one copy. Returns the number of
    Snake nodes (29 for the pinned decoder)."""
    import copy
    from pathlib import Path
    from onnx import external_data_helper as edh

    m = onnx.load(src)
    out_dir = Path(dec_dst).parent
    assert Path(snake_dst).parent == out_dir
    edh.convert_model_to_external_data(m, all_tensors_to_one_file=True, location=data_name,
                                       size_threshold=1024)
    onnx.save_model(m, dec_dst)                       # writes data_name, clears raw_data in m
    g = m.graph
    prod = {o: n for n in g.node for o in n.output}
    cons: dict = {}
    for n in g.node:
        for i in n.input:
            cons.setdefault(i, []).append(n)
    gouts = {o.name for o in g.output}
    dead, new_nodes, n_snake = set(), [], 0
    consts = {t.name: t for t in g.initializer}
    consts.update({c.output[0]: _const_value(c) for c in g.node if c.op_type == "Constant"})

    def sole(t, op):
        c = cons.get(t, [])
        return c[0] if len(c) == 1 and c[0].op_type == op and t not in gouts else None

    for sin in g.node:
        if sin.op_type != "Sin":
            continue
        mul_in = prod.get(sin.input[0])
        pw = sole(sin.output[0], "Pow")
        if mul_in is None or mul_in.op_type != "Mul" or pw is None or sole(sin.input[0], "Sin") is None:
            continue
        mb = sole(pw.output[0], "Mul")
        ad = sole(mb.output[0], "Add") if mb is not None else None
        if ad is None or pw.input[0] != sin.output[0]:
            continue
        x, a = mul_in.input[0], mul_in.input[1]
        ib = [i for i in mb.input if i != pw.output[0]]
        if len(ib) != 1 or sorted(ad.input) != sorted([x, mb.output[0]]):
            continue
        two = pw.input[1]            # the exponent must be the constant 2
        tv = nh.to_array(consts[two]) if two in consts else None
        if tv is None or tv.size != 1 or float(tv.ravel()[0]) != 2.0:
            continue
        dead.update(id(n) for n in (mul_in, sin, pw, mb, ad))
        new_nodes.append((ad, hp.make_node("Snake", [x, a, ib[0]], [ad.output[0]],
                                           name=ad.name + "_snake", domain="libra")))
        n_snake += 1
    snake = copy.deepcopy(m)
    sg = snake.graph
    repl = {ad.output[0]: nn for ad, nn in new_nodes}
    kept = []
    dead_out = set()
    for n in g.node:
        if id(n) in dead:
            dead_out.add(n.output[0])
    for n in sg.node:
        o = n.output[0] if n.output else None
        if o in repl:
            kept.append(repl[o])
        elif o in dead_out:
            continue
        else:
            kept.append(n)
    del sg.node[:]
    sg.node.extend(kept)
    snake.opset_import.append(hp.make_opsetid("libra", 1))
    onnx.save_model(snake, snake_dst)
    return n_snake
