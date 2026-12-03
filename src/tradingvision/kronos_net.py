"""Kronos, the inference half, ported: the network the `kronos` study samples from.

**What it is.** Kronos (Shi et al. 2025, arXiv 2508.02739, https://github.com/shiyu-coder/Kronos) is
a decoder-only transformer pre-trained on candles from 45+ exchanges, crypto among them. A tokenizer
turns each normalised candle (open, high, low, close, volume, amount) into two tokens, a coarse s1
and a fine s2, by binary spherical quantisation of a causal transformer's output; the model predicts
the next s1 from the sequence so far, then the next s2 from the sequence and the s1 it drew. Paths
are sampled token by token and decoded back to candles. Three checkpoints are public (`REPOS`).

**Why a port and not the package.** Upstream is not on PyPI, imports `einops`, `huggingface_hub`,
`safetensors` and `tqdm`, and its sampler has two properties the study cannot use:

- `auto_regressive_inference` returns the **mean** of the sampled paths and drops the paths. Any
  quantity that is not linear in the path (the share of paths that close up, their dispersion, a
  pivot on them) computed on the mean is a different quantity.
- It recomputes the whole window at every generated token. With rotary positions and causal
  attention a key/value cache is exact as long as the window does not slide, so the study keeps
  lookback + horizon within the 512-token context and caches (`generate`).

**What the cache had to be, measured** (random weights at the three checkpoints' sizes — the
configurations d 256 / 4 layers, 512 / 8, 832 / 12 give exactly 4.1M, 24.7M and 102.3M — 464 bars of
context, 48 steps, 16 paths, 4 vCPU, 2026-12-01). Small: a cache appended with `torch.cat` copied
itself at every token, ~1 GB a step, and cost 5.3 s an origin; written in place, 1.9; with the
tokenizer's decoder continuing a context decoded once per origin instead of 16 times, 1.3; with the
16 paths reading the one copy of the prompt's keys their origin holds (`SelfAttention._shared`), 0.86,
and 0.67 at 8 origins a batch. mini and base at batch 4: 0.32 and 2.1 s. One loss window (`nll`,
512 tokens): 0.04 / 0.12 / 0.46 s.

So this module holds the classes the checkpoints need, under the same parameter names (the
state dict loads strict), and nothing for training. The weights come from Hugging Face over plain
HTTPS and are read by a twenty-line safetensors reader (`read_safetensors`): no new dependency, and
the project's lockfile, which this container cannot regenerate, stays as it is.

**Held to upstream.** As `features._psar` is held to `ta`: the fixture in `tests/fixtures/kronos/`
is a tiny tokenizer and model at random weights, written by upstream's own `save_pretrained` at
`COMMIT`, with what upstream's own code returns on them (`make.py` there writes it). The self-check
loads them through this module and asserts the tokens **equal**, the decoded candles, the s1 logits
(with fixed and learned time embeddings) and the s2 logits close, and the cached generation equal to
upstream's `auto_regressive_inference` on the same uniforms. A reader that changes a line here and
breaks the equivalence breaks the self-check.

**Three facts of upstream that the port keeps, and that matter.**

- The s2 head at inference attends from the drawn s1's embedding to *every* position of the context
  with no mask and, because its query has length one, no rotation (`MultiHeadCrossAttentionWithRoPE`
  sizes the rotary table on the query). In training the same layer is causal; upstream's
  teacher-forced `forward` in eval mode would let each position's s2 see the future. `nll` builds the
  inference semantics with a causal mask instead.
- The normalisation is a z-score over the context window, clipped at 5 (`normalize`): a target bar
  for `nll` is normalised with its context's statistics, never its own.
- Tokens are contextual: the tokenizer's encoder is a causal transformer, so a candle's tokens depend
  on the candles before it. Encoding context + targets in one pass gives the context the tokens it
  has alone.

**Sampling.** `draw` is upstream's temperature and nucleus filter followed by an inverse-CDF draw on
uniforms the caller passes, instead of `torch.multinomial`: the same distribution, but the stream is
the caller's (one seeded generator per origin in `kronos`), so a path does not depend on the batch
it was drawn in or on the torch version.
"""

from __future__ import annotations

import json
import math
import struct
import tempfile
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

UPSTREAM = "https://github.com/shiyu-coder/Kronos"
COMMIT = "67b630e67f6a18c9e9be918d9b4337c960db1e9a"  # upstream's HEAD when ported, 2026-04-13
HUB = "https://huggingface.co"
# (model, tokenizer). Kronos-large (499M) is not public. mini's context is 2048, small's and base's 512.
REPOS = {
    "mini": ("NeoQuasar/Kronos-mini", "NeoQuasar/Kronos-Tokenizer-2k"),
    "small": ("NeoQuasar/Kronos-small", "NeoQuasar/Kronos-Tokenizer-base"),
    "base": ("NeoQuasar/Kronos-base", "NeoQuasar/Kronos-Tokenizer-base"),
}
CONTEXT = 512  # the shortest max_context of the three: the window the study never lets slide
CLIP = 5.0  # upstream's clip of the normalised input
FIXTURE = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "kronos"


# --- the network, under upstream's parameter names ------------------------------------------------


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        y = x.float()
        return (y * torch.rsqrt(torch.mean(y * y, dim=-1, keepdim=True) + self.eps)).type_as(x) * self.weight


class FeedForward(nn.Module):
    def __init__(self, d_model: int, ff_dim: int):
        super().__init__()
        self.w1 = nn.Linear(d_model, ff_dim, bias=False)
        self.w3 = nn.Linear(d_model, ff_dim, bias=False)
        self.w2 = nn.Linear(ff_dim, d_model, bias=False)

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class Rotary(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.register_buffer("inv_freq", 1.0 / (10000 ** (torch.arange(0, dim, 2).float() / dim)))

    def table(self, n: int) -> tuple[torch.Tensor, torch.Tensor]:
        """cos and sin for positions 0..n-1, computed as upstream does for a sequence of length n."""
        t = torch.arange(n, device=self.inv_freq.device).type_as(self.inv_freq)
        emb = torch.cat((torch.einsum("i,j->ij", t, self.inv_freq),) * 2, dim=-1)
        return emb.cos(), emb.sin()


def _rotate(x, cos, sin):
    x1, x2 = x.chunk(2, dim=-1)
    return x * cos + torch.cat((-x2, x1), dim=-1) * sin


class SelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int):
        super().__init__()
        self.n_heads, self.head_dim = n_heads, d_model // n_heads
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.rotary = Rotary(self.head_dim)

    def _split(self, x):
        b, n, _ = x.shape
        return x.view(b, n, self.n_heads, self.head_dim).transpose(1, 2)

    def forward(self, x, cache: dict | None = None):
        """Causal self-attention. With `cache`, the keys and values of the positions already seen are
        read from it and this call's written after them. The cache is a buffer of `cache["cap"]`
        positions written in place — appending by concatenation copied the whole cache at every
        token, which was most of the time spent."""
        b, n, d = x.shape
        q, k, v = self._split(self.q_proj(x)), self._split(self.k_proj(x)), self._split(self.v_proj(x))
        start = 0 if cache is None else cache.get("n", 0)
        cos, sin = self.rotary.table(start + n)
        q, k = _rotate(q, cos[start:], sin[start:]), _rotate(k, cos[start:], sin[start:])
        if cache is not None and "paths" in cache:
            return self.out_proj(self._shared(q, k, v, cache).transpose(1, 2).contiguous().view(b, n, d))
        if cache is not None:
            if "k" not in cache:
                shape = (b, self.n_heads, cache.get("cap", n), self.head_dim)
                cache["k"], cache["v"] = k.new_empty(shape), v.new_empty(shape)
            cache["k"][:, :, start : start + n], cache["v"][:, :, start : start + n] = k, v
            cache["n"] = start + n
            k, v = cache["k"][:, :, : start + n], cache["v"][:, :, : start + n]
        if start and n > 1:  # several tokens after a cached prefix: causal from where they start
            mask = torch.arange(n, device=x.device)[:, None] + start >= torch.arange(start + n, device=x.device)
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        else:
            out = F.scaled_dot_product_attention(q, k, v, is_causal=n > 1)
        return self.out_proj(out.transpose(1, 2).contiguous().view(b, n, d))

    def _shared(self, q, k, v, cache: dict):
        """One token per path, after a prompt cached once per origin (`share`): the scores over the
        prompt's keys are read from the origin's single copy, those over the path's own tokens from its
        buffer, and one softmax runs over both — what attention over the prompt repeated per path
        computes, without reading the prompt's keys once per path, which bound every step."""
        rows, h, n, hd = q.shape
        assert n == 1, "a shared prompt is continued one token at a time"
        p, n0, m = cache["paths"], cache["n0"], cache["n"] - cache["n0"]
        if "gk" not in cache:
            shape = (rows, h, cache["cap"] - n0, hd)
            cache["gk"], cache["gv"] = k.new_empty(shape), v.new_empty(shape)
        cache["gk"][:, :, m : m + 1], cache["gv"][:, :, m : m + 1] = k, v
        cache["n"] += 1
        qb = q.view(rows // p, p, h, hd)
        gk = cache["gk"][:, :, : m + 1].view(rows // p, p, h, m + 1, hd)
        gv = cache["gv"][:, :, : m + 1].view(rows // p, p, h, m + 1, hd)
        kp, vp = cache["k"][:, :, :n0], cache["v"][:, :, :n0]
        scores = torch.cat(
            [torch.einsum("bphd,bhnd->bphn", qb, kp), torch.einsum("bphd,bphnd->bphn", qb, gk)], dim=-1
        ) / math.sqrt(hd)
        w = scores.softmax(-1)
        out = torch.einsum("bphn,bhnd->bphd", w[..., :n0], vp) + torch.einsum("bphn,bphnd->bphd", w[..., n0:], gv)
        return out.reshape(rows, h, 1, hd)


def share(caches: list[dict], paths: int) -> None:
    """Turn prompt caches (one row per origin) into caches that `paths` rows per origin continue."""
    for c in caches:
        c["paths"], c["n0"] = paths, c["n"]


class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, ff_dim: int):
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.self_attn = SelfAttention(d_model, n_heads)
        self.norm2 = RMSNorm(d_model)
        self.ffn = FeedForward(d_model, ff_dim)

    def forward(self, x, cache: dict | None = None):
        x = x + self.self_attn(self.norm1(x), cache)
        return x + self.ffn(self.norm2(x))


class CrossAttention(nn.Module):
    """The s2 head's attention at inference: a query of length one, so upstream's rotary table has one
    row, cos 1 and sin 0, and rotates nothing; no mask unless the caller passes one (`nll`)."""

    def __init__(self, d_model: int, n_heads: int):
        super().__init__()
        self.n_heads, self.head_dim = n_heads, d_model // n_heads
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.rotary = Rotary(self.head_dim)  # loaded and unused, as upstream's is at inference

    def split(self, x):
        b, n, _ = x.shape
        return x.view(b, n, self.n_heads, self.head_dim).transpose(1, 2)

    def forward(self, query, k, v, causal: bool = False):
        b, n, d = query.shape
        out = F.scaled_dot_product_attention(self.split(self.q_proj(query)), k, v, is_causal=causal)
        return self.out_proj(out.transpose(1, 2).contiguous().view(b, n, d))


class DependencyAwareLayer(nn.Module):
    def __init__(self, d_model: int, n_heads: int = 4):  # upstream builds it with the default, 4
        super().__init__()
        self.cross_attn = CrossAttention(d_model, n_heads)
        self.norm = RMSNorm(d_model)

    def kv(self, hidden):
        a = self.cross_attn
        return a.split(a.k_proj(hidden)), a.split(a.v_proj(hidden))


class HierarchicalEmbedding(nn.Module):
    def __init__(self, s1_bits: int, s2_bits: int, d_model: int):
        super().__init__()
        self.d_model = d_model
        self.emb_s1 = nn.Embedding(2**s1_bits, d_model)
        self.emb_s2 = nn.Embedding(2**s2_bits, d_model)
        self.fusion_proj = nn.Linear(2 * d_model, d_model)

    def forward(self, s1, s2):
        scale = math.sqrt(self.d_model)
        return self.fusion_proj(torch.cat([self.emb_s1(s1) * scale, self.emb_s2(s2) * scale], dim=-1))


class FixedEmbedding(nn.Module):
    def __init__(self, c_in: int, d_model: int):
        super().__init__()
        self.emb = nn.Embedding(c_in, d_model)  # upstream's sinusoid table, read from the checkpoint

    def forward(self, x):
        return self.emb(x)


class TemporalEmbedding(nn.Module):
    """minute, hour, weekday, day, month, in `stamps`' column order, summed in upstream's order."""

    def __init__(self, d_model: int, learn_te: bool):
        super().__init__()
        embed = nn.Embedding if learn_te else FixedEmbedding
        self.minute_embed = embed(60, d_model)
        self.hour_embed = embed(24, d_model)
        self.weekday_embed = embed(7, d_model)
        self.day_embed = embed(32, d_model)
        self.month_embed = embed(13, d_model)

    def forward(self, x):
        x = x.long()
        return (
            self.hour_embed(x[..., 1])
            + self.weekday_embed(x[..., 2])
            + self.day_embed(x[..., 3])
            + self.month_embed(x[..., 4])
            + self.minute_embed(x[..., 0])
        )


class DualHead(nn.Module):
    def __init__(self, s1_bits: int, s2_bits: int, d_model: int):
        super().__init__()
        self.proj_s1 = nn.Linear(d_model, 2**s1_bits)
        self.proj_s2 = nn.Linear(d_model, 2**s2_bits)


class Kronos(nn.Module):
    def __init__(self, s1_bits, s2_bits, n_layers, d_model, n_heads, ff_dim, learn_te, **_dropouts):
        super().__init__()
        self.embedding = HierarchicalEmbedding(s1_bits, s2_bits, d_model)
        self.time_emb = TemporalEmbedding(d_model, learn_te)
        self.transformer = nn.ModuleList(TransformerBlock(d_model, n_heads, ff_dim) for _ in range(n_layers))
        self.norm = RMSNorm(d_model)
        self.dep_layer = DependencyAwareLayer(d_model)
        self.head = DualHead(s1_bits, s2_bits, d_model)

    def trunk(self, s1, s2, stamp, caches: list[dict] | None = None):
        """The normalised hidden state at each position (upstream's `decode_s1` context)."""
        x = self.embedding(s1, s2) + self.time_emb(stamp)
        for i, layer in enumerate(self.transformer):
            x = layer(x, None if caches is None else caches[i])
        return self.norm(x)

    def s2_logits(self, hidden_last, s1_next, k, v):
        """Upstream's `decode_s2` at inference, last position: the drawn s1 attends to the context."""
        q = self.embedding.emb_s1(s1_next)
        return self.head.proj_s2(self.dep_layer.norm(hidden_last + self.dep_layer.cross_attn(q, k, v)))


class Tokenizer(nn.Module):
    def __init__(self, d_in, d_model, n_heads, ff_dim, n_enc_layers, n_dec_layers, s1_bits, s2_bits, **cfg):
        super().__init__()
        assert s1_bits == s2_bits, "upstream's `indices_to_bits` reads both halves at codebook_dim // 2"
        self.s1_bits, self.s2_bits = s1_bits, s2_bits
        self.embed = nn.Linear(d_in, d_model)
        self.head = nn.Linear(d_model, d_in)
        self.encoder = nn.ModuleList(TransformerBlock(d_model, n_heads, ff_dim) for _ in range(n_enc_layers - 1))
        self.decoder = nn.ModuleList(TransformerBlock(d_model, n_heads, ff_dim) for _ in range(n_dec_layers - 1))
        self.quant_embed = nn.Linear(d_model, s1_bits + s2_bits)
        self.post_quant_embed_pre = nn.Linear(s1_bits, d_model)  # the s1-only decoder, a training aid
        self.post_quant_embed = nn.Linear(s1_bits + s2_bits, d_model)
        # The quantiser's two buffers, in the checkpoint and unused: the indices are computed below.
        self.tokenizer = nn.Module()
        self.tokenizer.bsq = nn.Module()
        dim, group = s1_bits + s2_bits, cfg.get("group_size", 9)
        self.tokenizer.bsq.register_buffer("basis", 2 ** torch.arange(dim - 1, -1, -1))
        self.tokenizer.bsq.register_buffer("group_basis", 2 ** torch.arange(group - 1, -1, -1))

    def encode(self, x) -> tuple[torch.Tensor, torch.Tensor]:
        """(s1, s2) for a (B, T, 6) normalised window. A bit is set where the normalised code is
        positive (upstream's straight-through sign, read by `bits_to_indices` at >= 0), little-endian."""
        z = self.embed(x)
        for layer in self.encoder:
            z = layer(z)
        bits = (F.normalize(self.quant_embed(z), dim=-1) > 0).long()
        w1 = 2 ** torch.arange(self.s1_bits, device=x.device)
        w2 = 2 ** torch.arange(self.s2_bits, device=x.device)
        return (bits[..., : self.s1_bits] * w1).sum(-1), (bits[..., self.s1_bits :] * w2).sum(-1)

    def decode(self, s1, s2, caches: list[dict] | None = None):
        """Candles from tokens. The decoder is causal, so with `caches` a prefix decoded once can be
        continued: `generate` decodes each origin's context once and only the paths' tokens after it."""
        dim = self.s1_bits + self.s2_bits
        mask = 2 ** torch.arange(dim // 2, device=s1.device)
        bits = torch.cat([(s1.unsqueeze(-1) & mask) != 0, (s2.unsqueeze(-1) & mask) != 0], dim=-1)
        z = self.post_quant_embed((bits.float() * 2 - 1) / dim**0.5)
        for i, layer in enumerate(self.decoder):
            z = layer(z, None if caches is None else caches[i])
        return self.head(z)


# --- loading -------------------------------------------------------------------------------------

_DTYPES = {
    "F64": torch.float64,
    "F32": torch.float32,
    "F16": torch.float16,
    "BF16": torch.bfloat16,
    "I64": torch.int64,
    "I32": torch.int32,
    "BOOL": torch.bool,
}


def read_safetensors(path: Path) -> dict[str, torch.Tensor]:
    """A safetensors file: 8 bytes of little-endian header length, a JSON header naming each tensor's
    dtype, shape and byte span, then the raw buffer."""
    raw = Path(path).read_bytes()
    (n,) = struct.unpack("<Q", raw[:8])
    header = json.loads(raw[8 : 8 + n])
    header.pop("__metadata__", None)
    body = memoryview(raw)[8 + n :]
    out = {}
    for name, t in header.items():
        a, b = t["data_offsets"]
        flat = torch.frombuffer(bytearray(body[a:b]), dtype=_DTYPES[t["dtype"]]) if b > a else torch.empty(0)
        out[name] = flat.reshape(t["shape"]).clone()
    return out


def load_dir(path: Path, cls: type[nn.Module]) -> nn.Module:
    """A module from a directory holding `config.json` and `model.safetensors`, strict."""
    net = cls(**json.loads((Path(path) / "config.json").read_text()))
    net.load_state_dict(read_safetensors(Path(path) / "model.safetensors"), strict=True)
    return net.eval()


def _get(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "tradingvision"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read()


def info(repo: str, revision: str = "main", store: Path | None = None) -> dict:
    """The hub's record of `repo` at `revision`: its commit `sha` and `lastModified`, the date of that
    commit, which bounds the training data from above — nothing after it can be in the weights.

    `fetch` keeps the record beside the weights, and with `store` a call falls back to that copy when
    the hub cannot be reached. The weights of one commit carry one record, so the fallback is the
    same answer rather than a guess — and the study must not need the network it used in its first
    second: a run samples for hours after it, and `--report` reads only what is already on disk,
    asking the hub for nothing but the cutoff date. It refuses when the store holds more than one
    commit of the repo, because then the date would be a choice.
    """
    try:
        return json.loads(_get(f"{HUB}/api/models/{repo}/revision/{revision}"))
    except OSError:
        kept = sorted(store.glob(f"{repo.replace('/', '--')}/*/meta.json")) if store else []
        if len(kept) != 1:
            raise
        return json.loads(kept[0].read_text())


def fetch(repo: str, revision: str, store: Path) -> tuple[Path, dict]:
    """The checkpoint's directory under `store`, downloaded once per commit, and the hub's record."""
    meta = info(repo, revision, store)
    path = store / repo.replace("/", "--") / meta["sha"]
    for name in ("config.json", "model.safetensors"):
        if not (path / name).exists():
            path.mkdir(parents=True, exist_ok=True)
            tmp = path / f"{name}.part"
            tmp.write_bytes(_get(f"{HUB}/{repo}/resolve/{meta['sha']}/{name}"))
            tmp.rename(path / name)
    (path / "meta.json").write_text(json.dumps(meta))  # what `info` reads back when the hub is away
    return path, meta


def load(model: str, revision: str, store: Path, device: str = "cpu") -> tuple[Tokenizer, Kronos, dict]:
    """Tokenizer and model of `REPOS[model]` at `revision` (the same revision name for both), on
    `device`, and what the study stamps: each repo's commit and date."""
    repo_m, repo_t = REPOS[model]
    path_m, meta_m = fetch(repo_m, revision, store)
    path_t, meta_t = fetch(repo_t, revision, store)
    meta = {
        "model": repo_m,
        "model_sha": meta_m["sha"],
        "model_date": meta_m.get("lastModified"),
        "tokenizer": repo_t,
        "tokenizer_sha": meta_t["sha"],
        "tokenizer_date": meta_t.get("lastModified"),
    }
    return load_dir(path_t, Tokenizer).to(device), load_dir(path_m, Kronos).to(device), meta


def device(name: str = "auto") -> str:
    if name != "auto":
        return name
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


# --- inference -----------------------------------------------------------------------------------


def normalize(x: np.ndarray, context: int | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Upstream's `KronosPredictor` normalisation over the last axis-0 window: z-score per column on
    the first `context` rows (all of them by default), clipped at `CLIP`. Returns (z, mean, std).
    Works on (..., T, 6): the statistics are per window."""
    base = x[..., :context, :] if context is not None else x
    mean, std = base.mean(axis=-2, keepdims=True), base.std(axis=-2, keepdims=True)
    return np.clip((x - mean) / (std + 1e-5), -CLIP, CLIP).astype(np.float32), mean, std


def top_p_filter(logits, top_p: float):
    """Upstream's nucleus filter: keep the most likely tokens up to and including the one that
    crosses `top_p`."""
    if top_p >= 1.0:
        return logits
    sorted_logits, order = torch.sort(logits, descending=True)
    remove = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1) > top_p
    remove[..., 1:] = remove[..., :-1].clone()
    remove[..., 0] = False
    return logits.masked_fill(remove.scatter(1, order, remove), -float("inf"))


def draw(logits, u, temperature: float, top_p: float):
    """One token per row: upstream's temperature and nucleus filter, then the inverse CDF at `u`."""
    cdf = torch.cumsum(F.softmax(top_p_filter(logits / temperature, top_p), dim=-1), dim=-1)
    return (cdf < u[:, None]).sum(-1).clamp(max=logits.shape[-1] - 1)


@torch.no_grad()
def generate(
    tok: Tokenizer,
    net: Kronos,
    x: torch.Tensor,
    x_stamp: torch.Tensor,
    y_stamp: torch.Tensor,
    u: torch.Tensor,
    temperature: float = 1.0,
    top_p: float = 0.9,
    cached: bool = True,
) -> torch.Tensor:
    """Sampled paths: (B, P, H, 6), normalised, for contexts `x` (B, L, 6) already normalised,
    their stamps (B, L, 5), the H future stamps (B, H, 5) and uniforms `u` (B, P, H, 2), one for
    each path's s1 and s2 at each step. Rows are path-major within an origin, as upstream's.

    `cached=False` is upstream's loop transcribed — the whole sequence through the trunk at every
    step — and exists for the self-check, which asserts the two equal.
    """
    b, n, _ = x.shape
    p, h = u.shape[1], u.shape[2]
    assert n + h <= CONTEXT, f"lookback {n} + horizon {h} would slide the window past {CONTEXT}"
    s1, s2 = tok.encode(x)
    s1, s2 = s1.repeat_interleave(p, 0), s2.repeat_interleave(p, 0)
    stamp = torch.cat([x_stamp, y_stamp], dim=1).repeat_interleave(p, 0)
    uu = u.reshape(b * p, h, 2)
    out1, out2 = [], []
    if cached:
        caches = [{"cap": n + h} for _ in net.transformer]
        hidden = net.trunk(s1[::p], s2[::p], x_stamp, caches)  # the prompt once per origin
        share(caches, p)
        hidden = hidden.repeat_interleave(p, 0)
        k0, v0 = net.dep_layer.kv(hidden)
        dk, dv = k0.new_empty(*k0.shape[:2], n + h, k0.shape[3]), v0.new_empty(*v0.shape[:2], n + h, v0.shape[3])
        dk[:, :, :n], dv[:, :, :n] = k0, v0
        k, v = dk[:, :, :n], dv[:, :, :n]
        last = hidden[:, -1:]
    for i in range(h):
        if not cached:
            ids1, ids2 = torch.cat([s1, *out1], 1), torch.cat([s2, *out2], 1)
            hidden = net.trunk(ids1, ids2, stamp[:, : n + i])
            k, v = net.dep_layer.kv(hidden)
            last = hidden[:, -1:]
        t1 = draw(net.head.proj_s1(last)[:, -1], uu[:, i, 0], temperature, top_p)[:, None]
        t2 = draw(net.s2_logits(last, t1, k, v)[:, -1], uu[:, i, 1], temperature, top_p)[:, None]
        out1.append(t1)
        out2.append(t2)
        if cached and i < h - 1:
            last = net.trunk(t1, t2, stamp[:, n + i : n + i + 1], caches)
            dk[:, :, n + i : n + i + 1], dv[:, :, n + i : n + i + 1] = net.dep_layer.kv(last)
            k, v = dk[:, :, : n + i + 1], dv[:, :, : n + i + 1]
    if cached:
        caches = [{"cap": n + h} for _ in tok.decoder]
        tok.decode(s1[::p], s2[::p], caches)  # the context once per origin
        for c in caches:
            c["k"], c["v"] = c["k"].repeat_interleave(p, 0), c["v"].repeat_interleave(p, 0)
        z = tok.decode(torch.cat(out1, 1), torch.cat(out2, 1), caches)
    else:
        z = tok.decode(torch.cat([s1, *out1], 1), torch.cat([s2, *out2], 1))[:, -h:]
    return z.reshape(b, p, h, z.shape[-1])


def nll(tok: Tokenizer, net: Kronos, x: torch.Tensor, stamp: torch.Tensor, context: int) -> torch.Tensor:
    """Mean negative log-likelihood, per window, of the true tokens after the first `context`, each
    predicted from the ones before it, s2 given its true s1 — upstream's inference semantics in one
    pass: the trunk is causal, and the s2 head gets the causal mask it has at inference by
    construction (a query of length one over the past). `x` (B, T, 6) must be normalised on its
    first `context` rows (`normalize(..., context)`), so the targets do not see their own statistics.

    Grad mode is the caller's, not this function's: every reader here wraps it in `torch.no_grad()`,
    and `kronos_tune` differentiates it. No gradient reaches `tok` in either case — `encode`
    quantises with `> 0`."""
    s1, s2 = tok.encode(x)
    hidden = net.trunk(s1, s2, stamp)
    past = hidden[:, :-1]
    k, v = net.dep_layer.kv(past)
    q = net.embedding.emb_s1(s1[:, 1:])
    l2 = net.head.proj_s2(net.dep_layer.norm(past + net.dep_layer.cross_attn(q, k, v, causal=True)))
    l1 = net.head.proj_s1(past)
    lp = F.log_softmax(l1, -1).gather(-1, s1[:, 1:, None]) + F.log_softmax(l2, -1).gather(-1, s2[:, 1:, None])
    return -lp[:, context - 1 :, 0].mean(1)


def _selfcheck() -> None:
    """The port against upstream's outputs on the fixture, and the cache against the full loop."""
    e = np.load(FIXTURE / "expected.npz")
    tok = load_dir(FIXTURE / "tokenizer", Tokenizer)
    net = load_dir(FIXTURE / "model", Kronos)
    net_te = load_dir(FIXTURE / "model-te", Kronos)
    n, h, p = e["x"].shape[0], e["u"].shape[0], e["u"].shape[2]
    x, st = torch.from_numpy(e["x"])[None], torch.from_numpy(e["stamp"])[None]

    with torch.no_grad():
        s1, s2 = tok.encode(x)
        assert (s1.numpy() == e["s1"]).all() and (s2.numpy() == e["s2"]).all(), "tokens differ from upstream"
        assert np.allclose(tok.decode(s1, s2).numpy(), e["dec"], atol=1e-5)
        hidden = net.trunk(s1, s2, st[:, :n])
        assert np.allclose(net.head.proj_s1(hidden).numpy(), e["logits1"], atol=1e-5)
        assert np.allclose(net_te.head.proj_s1(net_te.trunk(s1, s2, st[:, :n])).numpy(), e["logits1_te"], atol=1e-5)
        # token p's s2 from the context up to p - 1, every p at once under the causal mask
        past = hidden[:, :-1]
        k, v = net.dep_layer.kv(past)
        q = net.embedding.emb_s1(s1[:, 1:])
        l2 = net.head.proj_s2(net.dep_layer.norm(past + net.dep_layer.cross_attn(q, k, v, causal=True)))
        assert np.allclose(l2[0].numpy(), e["logits2"], atol=1e-5)

    # the same uniforms upstream drew on: fixture (H, 2, P) -> (1, P, H, 2)
    u = torch.from_numpy(e["u"]).permute(2, 0, 1)[None]
    paths = generate(tok, net, x, st[:, :n], st[:, n:], u)
    assert np.allclose(paths.mean(1).numpy(), e["gen"], atol=1e-5), "cached generation differs from upstream"
    full = generate(tok, net, x, st[:, :n], st[:, n:], u, cached=False)
    assert torch.allclose(paths, full, atol=1e-5)

    with torch.no_grad():
        nl = nll(tok, net, x, st[:, :n], context=n // 2)
    assert nl.shape == (1,) and torch.isfinite(nl).all() and nl.item() > 0
    # a target window's statistics never reach its loss: change the targets' scale, keep their tokens' context
    z, _, _ = normalize(e["x"][None] * 1.0, context=n // 2)
    z2, _, _ = normalize(np.concatenate([e["x"][: n // 2], e["x"][n // 2 :] * 3.0])[None], context=n // 2)
    assert np.allclose(z[0, : n // 2], z2[0, : n // 2]), "context normalisation must not read the targets"

    # the cache never runs past the window
    try:
        generate(tok, net, x, st[:, :n], st[:, n:], torch.zeros(1, p, CONTEXT, 2))
    except AssertionError:
        pass
    else:
        raise AssertionError("a sliding window was accepted")

    # safetensors reader against a file whose layout is known
    w = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    head = json.dumps({"w": {"dtype": "F32", "shape": [2, 3], "data_offsets": [0, 24]}}).encode()
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / "w.safetensors").write_bytes(struct.pack("<Q", len(head)) + head + w.numpy().tobytes())
        assert torch.equal(read_safetensors(Path(d) / "w.safetensors")["w"], w)
    # the hub's record read back without the hub: the study's cutoff must not need the network
    kept, down = _get, lambda url: (_ for _ in ()).throw(urllib.error.URLError("no network"))
    try:
        globals()["_get"] = down
        with tempfile.TemporaryDirectory() as d:
            store, record = Path(d), {"sha": "a" * 40, "lastModified": "2025-09-09T14:10:26.000Z"}
            one = store / "NeoQuasar--Kronos-small" / record["sha"]
            one.mkdir(parents=True)
            (one / "meta.json").write_text(json.dumps(record))
            assert info("NeoQuasar/Kronos-small", "main", store) == record
            two = store / "NeoQuasar--Kronos-small" / ("b" * 40)
            two.mkdir()
            (two / "meta.json").write_text(json.dumps(record | {"sha": "b" * 40}))
            try:  # two commits of one repo: the date would be a choice, so it refuses rather than pick
                info("NeoQuasar/Kronos-small", "main", store)
            except urllib.error.URLError:
                pass
            else:
                raise AssertionError("a second commit in the store was picked over an error")
            try:  # and with no store at all it is the hub's error, unchanged
                info("NeoQuasar/Kronos-small")
            except urllib.error.URLError:
                pass
            else:
                raise AssertionError("the hub's failure was swallowed")
    finally:
        globals()["_get"] = kept

    print(f"kronos_net self-check passed ({h} steps x {p} paths equal to upstream at {COMMIT[:7]})")


if __name__ == "__main__":
    _selfcheck()
