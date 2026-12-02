"""The port against upstream on the real weights: what the fixture cannot show (the fixture is a tiny
model at random weights). Run once, on a machine that reaches huggingface.co, after the store exists:

    git clone https://github.com/shiyu-coder/Kronos /path/to/Kronos   # then: git -C /path/to/Kronos checkout 67b630e
    uv run --no-project --with torch --with numpy --with pandas --with pyarrow --with einops \\
        --with huggingface_hub --with safetensors --with tqdm \\
        python tests/fixtures/kronos/compare_real.py /path/to/Kronos small

It loads the same checkpoint twice — upstream's `from_pretrained`, the port's `kronos_net.fetch` +
`load_dir` — on one real window (BTC, the last 464 + 48 15m bars of the store), and asserts the
tokens equal, the s1 and s2 logits close, and the cached generation equal to upstream's
`auto_regressive_inference` on the same uniforms (upstream's multinomial swapped for the port's
inverse-CDF draw, as in `make.py`). It prints the checkpoints' configs, which `kronos_net`'s docstring
guessed from the parameter counts.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from tradingvision import kronos_net  # noqa: E402

L, H, P = 464, 48, 4


def main(upstream: str, size: str) -> None:
    sys.path.insert(0, upstream)
    import model.kronos as uk
    from model import Kronos, KronosTokenizer

    repo_m, repo_t = kronos_net.REPOS[size]
    up_tok, up_net = KronosTokenizer.from_pretrained(repo_t).eval(), Kronos.from_pretrained(repo_m).eval()
    path_m, meta_m = kronos_net.fetch(repo_m, "main", ROOT / "data" / "kronos" / "hub")
    path_t, meta_t = kronos_net.fetch(repo_t, "main", ROOT / "data" / "kronos" / "hub")
    tok, net = kronos_net.load_dir(path_t, kronos_net.Tokenizer), kronos_net.load_dir(path_m, kronos_net.Kronos)
    print(repo_m, meta_m["sha"], meta_m.get("lastModified"), (path_m / "config.json").read_text())
    print(repo_t, meta_t["sha"], meta_t.get("lastModified"), (path_t / "config.json").read_text())

    df = pd.read_parquet(ROOT / "data" / "BTCUSDT-5m.parquet")
    df = df.resample("15min").agg({"open": "first", "high": "max", "low": "min", "close": "last",
                                   "volume": "sum", "quote_volume": "sum"}).dropna().iloc[-(L + H):]  # fmt: skip
    raw = df[["open", "high", "low", "close", "volume", "quote_volume"]].to_numpy(np.float64)
    x = kronos_net.normalize(raw[:L])[0]
    t = df.index
    stamp = np.c_[t.minute, t.hour, t.day_of_week, t.day, t.month].astype(np.float32)
    xt, st = torch.from_numpy(x)[None], torch.from_numpy(stamp)[None]

    with torch.no_grad():
        s1, s2 = up_tok.encode(xt, half=True)
        p1, p2 = tok.encode(xt)
        assert torch.equal(s1, p1) and torch.equal(s2, p2), "tokens differ"
        d = (up_tok.decode([s1, s2], half=True) - tok.decode(p1, p2)).abs().max().item()
        l1, ctx = up_net.decode_s1(s1, s2, st[:, :L])
        hidden = net.trunk(p1, p2, st[:, :L])
        d1 = (l1 - net.head.proj_s1(hidden)).abs().max().item()
        nxt = torch.tensor([[int(s1[0, -1])]])
        d2 = up_net.decode_s2(ctx, nxt)[:, -1] - net.s2_logits(hidden[:, -1:], nxt, *net.dep_layer.kv(hidden))[:, -1]
        d2 = d2.abs().max().item()
    print(f"decode {d:.2e}, s1 logits {d1:.2e}, s2 logits {d2:.2e}")
    assert max(d, d1, d2) < 1e-3

    u = np.random.default_rng(0).uniform(size=(H, 2, P)).astype(np.float32)
    draws = iter(torch.from_numpy(u.reshape(2 * H, P)))

    def inverse_cdf(logits, temperature=1.0, top_k=None, top_p=None, sample_logits=True):
        logits = uk.top_k_top_p_filtering(logits / temperature, top_k=top_k, top_p=top_p)
        cdf = torch.cumsum(F.softmax(logits, dim=-1), dim=-1)
        return (cdf < next(draws)[:, None]).sum(-1, keepdim=True).clamp(max=logits.shape[-1] - 1)

    uk.sample_from_logits = inverse_cdf
    gen = uk.auto_regressive_inference(up_tok, up_net, xt, st[:, :L], st[:, L:], 512, H, 5, 1.0, 0, 0.9, P)[:, -H:]
    mine = kronos_net.generate(tok, net, xt, st[:, :L], st[:, L:], torch.from_numpy(u).permute(2, 0, 1)[None])
    dg = np.abs(mine.mean(1).numpy() - gen).max()
    print(f"generation, mean of {P} paths over {H} steps: max difference {dg:.2e}")
    assert dg < 1e-3, "the cached generation differs from upstream on the real weights"
    print("the port equals upstream on", repo_m)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "small")
