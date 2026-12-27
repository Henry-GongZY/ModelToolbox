"""Multi-architecture & Transformer test suite for ModelToolbox.

Covers matching, diff semantics, common-subgraph folding invariants, API
payloads (output tensor maps for unnamed/duplicate-named models), and PyTorch
module-tree import across diverse modern architectures:
  - ViT / BERT Pre-LN Multi-Head Self-Attention Transformer (normal, unnamed,
    duplicate-named, activation swap, resolution/shape change)
  - LLaMA / Qwen / Mistral style LLM block (RMSNorm + RoPE + GQA + SwiGLU +
    causal mask), LoRA adapter injection, and depth scaling
  - Encoder-Decoder Transformer with Cross-Attention (T5 / Whisper / BART)
  - Mixture-of-Experts (MoE) FFN block (distinct & symmetric experts)
  - ResNet Skip-Connection CNN vs ResNet + SE block
  - MobileNetV2 Depthwise Separable Inverted Residual (ReLU6 vs SiLU)
  - MLP-Mixer (token-mixing + channel-mixing)
  - GRU sequence model
"""

from __future__ import annotations

import base64
import inspect
import io
import json
import textwrap
import threading
import urllib.request
from http.server import ThreadingHTTPServer

import onnx
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from modeltoolbox.diff_engine import build_diff_ir, diff_models
from modeltoolbox.folding import apply_folding, find_common_groups
from modeltoolbox.matcher import match_graphs
from modeltoolbox.onnx_importer import load_onnx_bytes
from modeltoolbox.pytorch_importer import PyTorchImportSpec, load_pytorch_module
from modeltoolbox.server import Handler


def _export_onnx_bytes(
    model: nn.Module,
    args: tuple,
    input_names: list[str],
    output_names: list[str],
    *,
    strip_names: bool = False,
    dup_names: bool = False,
    prefix_names: str = "",
) -> bytes:
    model = model.eval()
    buf = io.BytesIO()
    kw = dict(
        opset_version=17,
        do_constant_folding=True,
        input_names=input_names,
        output_names=output_names,
    )
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        kw["dynamo"] = False
    with torch.no_grad():
        torch.onnx.export(model, args, buf, **kw)
    raw = buf.getvalue()
    if strip_names or dup_names or prefix_names:
        m = onnx.load_from_string(raw)
        for n in m.graph.node:
            if strip_names:
                n.name = ""
            elif dup_names:
                n.name = n.op_type
            elif prefix_names:
                n.name = prefix_names + (n.name or n.op_type)
        raw = m.SerializeToString()
    return raw


def _check_fold_no_loss(ir, folding, folded_ids: set[str], side: str) -> None:
    view = apply_folding(ir, folding, folded_ids, side)
    mapping = folding.node_to_group.get(side, {})
    all_nodes = {n.id for n in ir.nodes}
    displayed = set()
    for dn in view.display_nodes:
        if dn["kind"] == "node":
            displayed.update(dn["orig_node_ids"])
        else:
            assert set(dn["orig_node_ids"]) <= set(view.hidden_nodes)
            assert dn["orig_node_ids"]
    assert displayed == all_nodes - set(view.hidden_nodes)
    assert set(view.hidden_nodes) == {
        nid for nid in all_nodes if mapping.get(nid) in folded_ids
    }
    internal = set()
    for g in folding.groups:
        if g.group_id in folded_ids:
            ids = set(g.node_ids_a if side == "a" else g.node_ids_b)
            internal.update(e.id for e in ir.edges if e.src in ids and e.dst in ids)
    view_edge_ids = [e["id"] for e in view.display_edges]
    assert len(view_edge_ids) == len(set(view_edge_ids))
    assert set(view_edge_ids) == {e.id for e in ir.edges} - internal


def _assert_folding_invariants(a, b, match) -> object:
    folding = find_common_groups(a, b, match.matches)
    assert folding.groups, "expected at least one common fold group"
    all_gids = {g.group_id for g in folding.groups}
    for state in (set(), {folding.groups[0].group_id}, all_gids):
        _check_fold_no_loss(a, folding, state, "a")
        _check_fold_no_loss(b, folding, state, "b")
    return folding


def _flatten_tree(tree: dict) -> dict[str, dict]:
    out: dict[str, dict] = {}

    def walk(n: dict) -> None:
        item = dict(n)
        item.pop("children", None)
        out[n["path"]] = item
        for c in n.get("children", []) or []:
            walk(c)

    walk(tree)
    return out


# ---- model definitions -----------------------------------------------------


class MHABlock(nn.Module):
    def __init__(self, d: int = 32, heads: int = 4, act: str = "gelu"):
        super().__init__()
        self.heads = heads
        self.hd = d // heads
        self.ln1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.ln2 = nn.LayerNorm(d)
        self.fc1 = nn.Linear(d, d * 2)
        self.act = nn.GELU() if act == "gelu" else nn.SiLU()
        self.fc2 = nn.Linear(d * 2, d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, c = x.shape
        h = self.ln1(x)
        qkv = self.qkv(h).reshape(b, t, 3, self.heads, self.hd).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = torch.matmul(q, k.transpose(-2, -1)) * (self.hd ** -0.5)
        attn = F.softmax(attn, dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).reshape(b, t, c)
        x = x + self.proj(out)
        h2 = self.ln2(x)
        return x + self.fc2(self.act(self.fc1(h2)))


class MiniViT(nn.Module):
    def __init__(self, n_layers: int = 2, last_act: str = "gelu", extra_head: bool = False, img_size: int = 16):
        super().__init__()
        self.patch = nn.Conv2d(3, 32, kernel_size=4, stride=4)
        n_patches = (img_size // 4) ** 2
        self.pos = nn.Parameter(torch.zeros(1, n_patches, 32))
        self.blocks = nn.ModuleList([
            MHABlock(32, 4, act=(last_act if i == n_layers - 1 else "gelu"))
            for i in range(n_layers)
        ])
        self.norm = nn.LayerNorm(32)
        self.head = nn.Linear(32, 10)
        self.extra_head = nn.Sequential(nn.ReLU(), nn.Linear(10, 10)) if extra_head else None

    def forward(self, img: torch.Tensor) -> torch.Tensor:
        x = self.patch(img).flatten(2).transpose(1, 2) + self.pos
        for blk in self.blocks:
            x = blk(x)
        y = self.head(self.norm(x).mean(dim=1))
        if self.extra_head is not None:
            y = self.extra_head(y)
        return y


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.w = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.w


class LlamaBlock(nn.Module):
    def __init__(self, d: int = 32, heads: int = 4, kv_heads: int = 2, use_lora: bool = False):
        super().__init__()
        self.heads = heads
        self.kv_heads = kv_heads
        self.hd = d // heads
        self.norm1 = RMSNorm(d)
        self.q_proj = nn.Linear(d, heads * self.hd, bias=False)
        self.k_proj = nn.Linear(d, kv_heads * self.hd, bias=False)
        self.v_proj = nn.Linear(d, kv_heads * self.hd, bias=False)
        self.o_proj = nn.Linear(heads * self.hd, d, bias=False)
        self.use_lora = use_lora
        if use_lora:
            self.lora_a = nn.Linear(d, 4, bias=False)
            self.lora_b = nn.Linear(4, heads * self.hd, bias=False)
        self.norm2 = RMSNorm(d)
        self.gate = nn.Linear(d, d * 2, bias=False)
        self.up = nn.Linear(d, d * 2, bias=False)
        self.down = nn.Linear(d * 2, d, bias=False)

    def _rope(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        half = x.shape[-1] // 2
        x1, x2 = x[..., :half], x[..., half:]
        rot = torch.cat((-x2, x1), dim=-1)
        return x * cos + rot * sin

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        b, t, c = x.shape
        h = self.norm1(x)
        q = self.q_proj(h)
        if self.use_lora:
            q = q + self.lora_b(self.lora_a(h))
        q = q.reshape(b, t, self.heads, self.hd).transpose(1, 2)
        k = self.k_proj(h).reshape(b, t, self.kv_heads, self.hd).transpose(1, 2)
        v = self.v_proj(h).reshape(b, t, self.kv_heads, self.hd).transpose(1, 2)
        q = self._rope(q, cos, sin)
        k = self._rope(k, cos, sin)
        rep = self.heads // self.kv_heads
        k = k.unsqueeze(2).expand(b, self.kv_heads, rep, t, self.hd).reshape(b, self.heads, t, self.hd)
        v = v.unsqueeze(2).expand(b, self.kv_heads, rep, t, self.hd).reshape(b, self.heads, t, self.hd)
        scores = torch.matmul(q, k.transpose(-2, -1)) * (self.hd ** -0.5) + mask
        attn = F.softmax(scores, dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).reshape(b, t, c)
        x = x + self.o_proj(out)
        h2 = self.norm2(x)
        return x + self.down(F.silu(self.gate(h2)) * self.up(h2))


class MiniLlama(nn.Module):
    def __init__(self, n_layers: int = 2, lora_last: bool = False):
        super().__init__()
        self.layers = nn.ModuleList([
            LlamaBlock(32, 4, 2, use_lora=(lora_last and i == n_layers - 1))
            for i in range(n_layers)
        ])
        self.final_norm = RMSNorm(32)
        self.lm_head = nn.Linear(32, 64, bias=False)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x, cos, sin, mask)
        return self.lm_head(self.final_norm(x))


class CrossAttnBlock(nn.Module):
    def __init__(self, d: int = 32, heads: int = 4):
        super().__init__()
        self.heads = heads
        self.hd = d // heads
        self.ln1 = nn.LayerNorm(d)
        self.q = nn.Linear(d, d)
        self.k = nn.Linear(d, d)
        self.v = nn.Linear(d, d)
        self.o = nn.Linear(d, d)
        self.ln2 = nn.LayerNorm(d)
        self.fc1 = nn.Linear(d, d * 2)
        self.fc2 = nn.Linear(d * 2, d)

    def forward(self, tgt: torch.Tensor, mem: torch.Tensor) -> torch.Tensor:
        b, t, c = tgt.shape
        s = mem.shape[1]
        h = self.ln1(tgt)
        q = self.q(h).reshape(b, t, self.heads, self.hd).transpose(1, 2)
        k = self.k(mem).reshape(b, s, self.heads, self.hd).transpose(1, 2)
        v = self.v(mem).reshape(b, s, self.heads, self.hd).transpose(1, 2)
        attn = F.softmax(torch.matmul(q, k.transpose(-2, -1)) * (self.hd ** -0.5), dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).reshape(b, t, c)
        tgt = tgt + self.o(out)
        return tgt + self.fc2(F.gelu(self.fc1(self.ln2(tgt))))


class MiniEncDec(nn.Module):
    def __init__(self, dec_layers: int = 2, extra_proj: bool = False):
        super().__init__()
        self.enc = MHABlock(32, 4)
        self.dec = nn.ModuleList([CrossAttnBlock(32, 4) for _ in range(dec_layers)])
        self.out = nn.Linear(32, 16)
        self.extra = nn.Linear(16, 16) if extra_proj else None

    def forward(self, src: torch.Tensor, tgt: torch.Tensor) -> torch.Tensor:
        mem = self.enc(src)
        h = tgt
        for d in self.dec:
            h = d(h, mem)
        y = self.out(h)
        return self.extra(y) if self.extra is not None else y


class MiniMoE(nn.Module):
    def __init__(self, d: int = 32, symmetric: bool = False, extra_norm: bool = False):
        super().__init__()
        self.ln = nn.LayerNorm(d)
        self.router = nn.Linear(d, 2)
        widths = (d * 2, d * 2) if symmetric else (d * 2, d * 3)
        self.experts = nn.ModuleList([
            nn.Sequential(nn.Linear(d, w), nn.GELU(), nn.Linear(w, d))
            for w in widths
        ])
        self.post = nn.LayerNorm(d) if extra_norm else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.ln(x)
        gates = F.softmax(self.router(h), dim=-1)
        y = torch.zeros_like(h)
        for i, exp in enumerate(self.experts):
            y = y + gates[..., i:i + 1] * exp(h)
        out = x + y
        return self.post(out) if self.post is not None else out


class MiniResNetBlock(nn.Module):
    def __init__(self, c: int = 16, with_se: bool = False):
        super().__init__()
        self.conv1 = nn.Conv2d(c, c // 2, 1, bias=False)
        self.conv2 = nn.Conv2d(c // 2, c // 2, 3, padding=1, bias=False)
        self.conv3 = nn.Conv2d(c // 2, c, 1, bias=False)
        self.with_se = with_se
        if with_se:
            self.se = nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Conv2d(c, c // 4, 1),
                nn.ReLU(),
                nn.Conv2d(c // 4, c, 1),
                nn.Sigmoid(),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.conv1(x))
        h = F.relu(self.conv2(h))
        h = self.conv3(h)
        if self.with_se:
            h = h * self.se(h)
        return F.relu(x + h)


class MiniMobileNetV2Block(nn.Module):
    def __init__(self, c: int = 16, expand: int = 2, act: str = "relu6"):
        super().__init__()
        mid = c * expand
        self.pw1 = nn.Conv2d(c, mid, 1, bias=False)
        self.dw = nn.Conv2d(mid, mid, 3, padding=1, groups=mid, bias=False)
        self.pw2 = nn.Conv2d(mid, c, 1, bias=False)
        self.act = nn.ReLU6() if act == "relu6" else nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.pw1(x))
        h = self.act(self.dw(h))
        return x + self.pw2(h)


class MixerBlock(nn.Module):
    def __init__(self, tokens: int = 8, channels: int = 16):
        super().__init__()
        self.norm1 = nn.LayerNorm(channels)
        self.tok = nn.Sequential(nn.Linear(tokens, tokens * 2), nn.GELU(), nn.Linear(tokens * 2, tokens))
        self.norm2 = nn.LayerNorm(channels)
        self.ch = nn.Sequential(nn.Linear(channels, channels * 2), nn.GELU(), nn.Linear(channels * 2, channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x).transpose(1, 2)
        x = x + self.tok(h).transpose(1, 2)
        return x + self.ch(self.norm2(x))


class MiniMLPMixer(nn.Module):
    def __init__(self, n_blocks: int = 2):
        super().__init__()
        self.blocks = nn.ModuleList([MixerBlock(8, 16) for _ in range(n_blocks)])
        self.norm = nn.LayerNorm(16)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for b in self.blocks:
            x = b(x)
        return self.norm(x)


class MiniGRUModel(nn.Module):
    def __init__(self, extra_head: bool = False):
        super().__init__()
        self.gru = nn.GRU(input_size=16, hidden_size=24, batch_first=True)
        self.head = nn.Linear(24, 8)
        self.extra = nn.Sequential(nn.Tanh(), nn.Linear(8, 8)) if extra_head else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y, _ = self.gru(x)
        out = self.head(y[:, -1, :])
        return self.extra(out) if self.extra is not None else out


# ---- 1. ViT / BERT Pre-LN Transformer --------------------------------------


def test_vit_extra_head_match_diff_fold():
    torch.manual_seed(0)
    x = torch.randn(1, 3, 16, 16)
    a = load_onnx_bytes(_export_onnx_bytes(MiniViT(2, "gelu", False), (x,), ["img"], ["logits"]), "vit_a")
    b = load_onnx_bytes(_export_onnx_bytes(MiniViT(2, "gelu", True), (x,), ["img"], ["logits"]), "vit_b")
    match = match_graphs(a, b)
    diff = build_diff_ir(a, b, match)
    assert match.summary["ambiguous_count"] == 0
    assert diff.summary["added"] == 2
    assert diff.summary["removed"] == 0
    assert diff.summary["op_changed"] == 0
    folding = _assert_folding_invariants(a, b, match)
    assert max(len(g.node_ids_a) for g in folding.groups) >= 60


def test_vit_unnamed_and_dupnames_api_outputs():
    torch.manual_seed(0)
    x = torch.randn(1, 3, 16, 16)
    raw_unnamed_a = _export_onnx_bytes(MiniViT(2, "gelu", False), (x,), ["img"], ["logits"], strip_names=True)
    raw_unnamed_b = _export_onnx_bytes(MiniViT(2, "gelu", True), (x,), ["img"], ["logits"], strip_names=True)
    ua = load_onnx_bytes(raw_unnamed_a, "ua")
    ub = load_onnx_bytes(raw_unnamed_b, "ub")
    assert all(n.name == "" and n.id.startswith("n") for n in ua.nodes)
    assert all(n.outputs for n in ua.nodes)
    um = match_graphs(ua, ub)
    ud = build_diff_ir(ua, ub, um)
    assert ud.summary["added"] == 2
    _assert_folding_invariants(ua, ub, um)

    raw_dup_a = _export_onnx_bytes(MiniViT(2, "gelu", False), (x,), ["img"], ["logits"], dup_names=True)
    raw_dup_b = _export_onnx_bytes(MiniViT(2, "gelu", True), (x,), ["img"], ["logits"], dup_names=True)
    da = load_onnx_bytes(raw_dup_a, "da")
    db = load_onnx_bytes(raw_dup_b, "db")
    assert any("#" in n.id for n in da.nodes), "expected deduplicated #k IDs for duplicate names"
    dm = match_graphs(da, db)
    dd = build_diff_ir(da, db, dm)
    assert dd.summary["added"] == 2
    _assert_folding_invariants(da, db, dm)

    # Verify /api/diff payload exposes non-empty outputs for every node on both sides
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    try:
        payload = json.dumps({
            "name_a": "vit_unnamed_a.onnx",
            "data_a": base64.b64encode(raw_unnamed_a).decode(),
            "name_b": "vit_unnamed_b.onnx",
            "data_b": base64.b64encode(raw_unnamed_b).decode(),
        }).encode()
        req = urllib.request.Request(
            f"http://127.0.0.1:{httpd.server_address[1]}/api/diff",
            data=payload,
            method="POST",
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            assert resp.status == 200
            body = json.loads(resp.read())
        assert len(body["nodes_a"]) == len(ua.nodes)
        assert len(body["nodes_b"]) == len(ub.nodes)
        assert all(meta["outputs"] for meta in body["nodes_a"].values())
        assert all(meta["outputs"] for meta in body["nodes_b"].values())
        assert body["folding"]["groups"]
    finally:
        httpd.shutdown()


def test_vit_activation_swap_and_resolution_change():
    torch.manual_seed(0)
    x16 = torch.randn(1, 3, 16, 16)
    x24 = torch.randn(1, 3, 24, 24)
    a = load_onnx_bytes(_export_onnx_bytes(MiniViT(2, "gelu", False, 16), (x16,), ["img"], ["logits"]), "va")
    b_silu = load_onnx_bytes(_export_onnx_bytes(MiniViT(2, "silu", False, 16), (x16,), ["img"], ["logits"]), "vb")
    m_act = match_graphs(a, b_silu)
    d_act = build_diff_ir(a, b_silu, m_act)
    assert d_act.summary["removed"] > 0 or d_act.summary["op_changed"] > 0
    _assert_folding_invariants(a, b_silu, m_act)

    b_res = load_onnx_bytes(_export_onnx_bytes(MiniViT(2, "gelu", False, 24), (x24,), ["img"], ["logits"]), "vr")
    d_res = diff_models(a, b_res)
    assert d_res.summary["shape_changed"] > 0
    assert d_res.summary["op_changed"] == 0


# ---- 2. LLaMA (RMSNorm + RoPE + GQA + SwiGLU + LoRA) -----------------------


def test_llama_lora_adapter_no_shifted_anchor_cascade():
    torch.manual_seed(0)
    args = (
        torch.randn(1, 8, 32),
        torch.randn(1, 1, 8, 8),
        torch.randn(1, 1, 8, 8),
        torch.zeros(1, 1, 8, 8),
    )
    a = load_onnx_bytes(_export_onnx_bytes(MiniLlama(2, False), args, ["x", "cos", "sin", "mask"], ["logits"]), "la")
    b = load_onnx_bytes(_export_onnx_bytes(MiniLlama(2, True), args, ["x", "cos", "sin", "mask"], ["logits"]), "lb")
    match = match_graphs(a, b)
    diff = build_diff_ir(a, b, match)
    assert match.summary["ambiguous_count"] == 0
    assert diff.summary["added"] == 3
    assert diff.summary["removed"] == 0
    assert diff.summary["connection_changed"] <= 2, (
        f"unexpected connection_changed cascade: {[(nd.a_node_id, nd.b_node_id) for nd in diff.node_diffs if nd.kind == 'connection_changed']}"
    )
    final_norm_diffs = [nd for nd in diff.node_diffs if (nd.a_node_id or "").startswith("/final_norm/")]
    assert final_norm_diffs and all(nd.kind == "unchanged" for nd in final_norm_diffs), (
        f"/final_norm/* should be unchanged, got: {[(nd.a_node_id, nd.kind) for nd in final_norm_diffs]}"
    )
    folding = _assert_folding_invariants(a, b, match)
    folded_a = {nid for g in folding.groups for nid in g.node_ids_a}
    assert any(nid.startswith("/layers.0/") for nid in folded_a)
    assert any(nid.startswith("/layers.1/") for nid in folded_a)


def test_llama_depth_scaling():
    torch.manual_seed(0)
    args = (
        torch.randn(1, 8, 32),
        torch.randn(1, 1, 8, 8),
        torch.randn(1, 1, 8, 8),
        torch.zeros(1, 1, 8, 8),
    )
    a = load_onnx_bytes(_export_onnx_bytes(MiniLlama(2, False), args, ["x", "cos", "sin", "mask"], ["logits"]), "ld2")
    b = load_onnx_bytes(_export_onnx_bytes(MiniLlama(3, False), args, ["x", "cos", "sin", "mask"], ["logits"]), "ld3")
    match = match_graphs(a, b)
    diff = build_diff_ir(a, b, match)
    assert diff.summary["added"] > 0
    assert diff.summary["removed"] == 0
    assert diff.summary["matched_count"] if "matched_count" in diff.summary else match.summary["matched_count"] >= len(a.nodes)
    _assert_folding_invariants(a, b, match)


# ---- 3. Encoder-Decoder Cross-Attention ------------------------------------


def test_encdec_cross_attention_and_renamed_prefix():
    torch.manual_seed(0)
    args = (torch.randn(1, 6, 32), torch.randn(1, 4, 32))
    a = load_onnx_bytes(_export_onnx_bytes(MiniEncDec(2, False), args, ["src", "tgt"], ["out"]), "ea")
    b = load_onnx_bytes(_export_onnx_bytes(MiniEncDec(2, True), args, ["src", "tgt"], ["out"]), "eb")
    match = match_graphs(a, b)
    diff = build_diff_ir(a, b, match)
    assert match.summary["ambiguous_count"] == 0
    assert diff.summary["added"] == 2
    assert diff.summary["removed"] == 0
    _assert_folding_invariants(a, b, match)

    b_ren = load_onnx_bytes(
        _export_onnx_bytes(MiniEncDec(2, False), args, ["src", "tgt"], ["out"], prefix_names="/wrapped/"),
        "er",
    )
    d_ren = diff_models(a, b_ren)
    assert d_ren.summary["unchanged"] == len(a.nodes)
    assert d_ren.topology_identical is True


# ---- 4. Mixture-of-Experts (MoE) -------------------------------------------


def test_moe_distinct_experts_and_symmetric_ambiguity():
    torch.manual_seed(0)
    x = torch.randn(1, 6, 32)
    a = load_onnx_bytes(_export_onnx_bytes(MiniMoE(32, False, False), (x,), ["x"], ["y"]), "ma")
    b = load_onnx_bytes(_export_onnx_bytes(MiniMoE(32, False, True), (x,), ["x"], ["y"]), "mb")
    match = match_graphs(a, b)
    diff = build_diff_ir(a, b, match)
    assert match.summary["ambiguous_count"] == 0
    assert diff.summary["added"] == 3  # LayerNorm decomposes or adds nodes in opset 17
    assert diff.summary["removed"] == 0
    _assert_folding_invariants(a, b, match)

    # Symmetric identical experts with stripped names: must honestly report ambiguity
    sa_raw = _export_onnx_bytes(MiniMoE(32, True, False), (x,), ["x"], ["y"], strip_names=True)
    sb_raw = _export_onnx_bytes(MiniMoE(32, True, False), (x,), ["x"], ["y"], strip_names=True)
    sa_ir = load_onnx_bytes(sa_raw, "sa")
    sb_ir = load_onnx_bytes(sb_raw, "sb")
    sm = match_graphs(sa_ir, sb_ir)
    assert sm.summary["ambiguous_count"] > 0


# ---- 5. Diverse Non-Transformer Architectures ------------------------------


def test_resnet_se_mobilenet_mlpmixer_gru():
    torch.manual_seed(0)
    img = torch.randn(1, 16, 16, 16)

    # ResNet skip block vs ResNet + SE block
    ra = load_onnx_bytes(_export_onnx_bytes(MiniResNetBlock(16, False), (img,), ["x"], ["y"]), "ra")
    rb = load_onnx_bytes(_export_onnx_bytes(MiniResNetBlock(16, True), (img,), ["x"], ["y"]), "rb")
    rm = match_graphs(ra, rb)
    rd = build_diff_ir(ra, rb, rm)
    assert rd.summary["added"] >= 5  # GAP, Conv, Relu, Conv, Sigmoid, Mul
    assert rd.summary["removed"] == 0
    _assert_folding_invariants(ra, rb, rm)

    # MobileNetV2 depthwise separable inverted residual: ReLU6 vs SiLU
    ma = load_onnx_bytes(_export_onnx_bytes(MiniMobileNetV2Block(16, 2, "relu6"), (img,), ["x"], ["y"]), "mna")
    mb = load_onnx_bytes(_export_onnx_bytes(MiniMobileNetV2Block(16, 2, "silu"), (img,), ["x"], ["y"]), "mnb")
    md = diff_models(ma, mb)
    assert md.summary["op_changed"] > 0 or md.summary["added"] > 0

    # MLP-Mixer: 2 blocks vs 3 blocks
    mx = torch.randn(1, 8, 16)
    xa = load_onnx_bytes(_export_onnx_bytes(MiniMLPMixer(2), (mx,), ["x"], ["y"]), "xa")
    xb = load_onnx_bytes(_export_onnx_bytes(MiniMLPMixer(3), (mx,), ["x"], ["y"]), "xb")
    xm = match_graphs(xa, xb)
    xd = build_diff_ir(xa, xb, xm)
    assert xd.summary["added"] > 0
    assert xd.summary["removed"] == 0
    _assert_folding_invariants(xa, xb, xm)

    # GRU sequence model: baseline vs extra head
    gx = torch.randn(1, 6, 16)
    ga = load_onnx_bytes(_export_onnx_bytes(MiniGRUModel(False), (gx,), ["x"], ["y"]), "ga")
    gb = load_onnx_bytes(_export_onnx_bytes(MiniGRUModel(True), (gx,), ["x"], ["y"]), "gb")
    gm = match_graphs(ga, gb)
    gd = build_diff_ir(ga, gb, gm)
    assert gd.summary["added"] == 2
    assert gd.summary["removed"] == 0
    assert any(n.op_type == "GRU" for n in ga.nodes)


# ---- 6. PyTorch module-tree importer on Transformer module -----------------


def test_pytorch_transformer_module_tree(tmp_path):
    mod_file = tmp_path / "mini_tf_mod.py"
    mod_file.write_text(textwrap.dedent("""
        import torch
        import torch.nn as nn

        class MiniAttention(nn.Module):
            def __init__(self, d=16):
                super().__init__()
                self.qkv = nn.Linear(d, d * 3)
                self.proj = nn.Linear(d, d)
            def forward(self, x):
                q, k, v = self.qkv(x).chunk(3, dim=-1)
                attn = torch.matmul(q, k.transpose(-2, -1)).softmax(dim=-1)
                return self.proj(torch.matmul(attn, v))

        class MiniTFBlock(nn.Module):
            def __init__(self, d=16):
                super().__init__()
                self.norm1 = nn.LayerNorm(d)
                self.attn = MiniAttention(d)
                self.norm2 = nn.LayerNorm(d)
                self.ffn = nn.Sequential(nn.Linear(d, d * 2), nn.GELU(), nn.Linear(d * 2, d))
            def forward(self, x):
                x = x + self.attn(self.norm1(x))
                return x + self.ffn(self.norm2(x))

        class TinyTransformer(nn.Module):
            def __init__(self):
                super().__init__()
                self.blk0 = MiniTFBlock(16)
                self.blk1 = MiniTFBlock(16)
                self.head = nn.Linear(16, 4)
            def forward(self, x):
                return self.head(self.blk1(self.blk0(x)))
    """), encoding="utf-8")

    res = load_pytorch_module(PyTorchImportSpec(
        project_path=str(tmp_path),
        import_path="mini_tf_mod",
        class_name="TinyTransformer",
        timeout_s=60,
    ))
    assert res.ok, res.error
    flat = _flatten_tree(res.module_tree)
    for path in ("blk0", "blk0.attn", "blk0.attn.qkv", "blk0.ffn", "blk1", "blk1.attn", "head"):
        assert path in flat, f"missing module path '{path}' in {sorted(flat)}"
    assert flat["blk0.attn"]["class_name"] == "MiniAttention"
    assert flat["blk0.ffn"]["param_count"] == 0  # container holds no direct params
    assert flat["blk0.ffn.0"]["param_count"] > 0
    assert flat["blk0.attn.qkv"]["param_count"] > 0
