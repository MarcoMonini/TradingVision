"""Writes the fixture `kronos_net`'s self-check holds the port to: a tiny Kronos and tokenizer at
random weights, saved by upstream's own `save_pretrained` the way the Hugging Face checkpoints are,
and what upstream's own code returns on them.

Run once, against upstream at `COMMIT`, with upstream's dependencies, none of which the project has:

    uv run --no-project --with torch --with numpy --with pandas --with einops --with huggingface_hub \\
        --with safetensors --with tqdm python tests/fixtures/kronos/make.py /path/to/Kronos

The sampler is the one thing replaced: upstream draws with `torch.multinomial`, whose stream is not
promised across torch versions, so `sample_from_logits` is swapped for the inverse-CDF draw the port
uses, on uniforms written into the fixture. Everything else is upstream's code as it is.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

COMMIT = "67b630e67f6a18c9e9be918d9b4337c960db1e9a"
HERE = Path(__file__).parent
L, H, S = 40, 8, 3  # context, horizon, paths


def main(upstream: str) -> None:
    sys.path.insert(0, upstream)
    import model.kronos as uk
    from model import Kronos, KronosTokenizer

    torch.manual_seed(0)
    tok = KronosTokenizer(6, 16, 2, 32, 3, 3, 0.0, 0.0, 0.0, 4, 4, 0.05, 1.0, 1.1, 0.05, 4).eval()
    net = Kronos(4, 4, 2, 16, 2, 32, 0.0, 0.0, 0.0, 0.0, False).eval()
    net_te = Kronos(4, 4, 2, 16, 2, 32, 0.0, 0.0, 0.0, 0.0, True).eval()

    rng = np.random.default_rng(0)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, L)))
    open_ = np.r_[100.0, close[:-1]]
    high = np.maximum(open_, close) * (1 + rng.uniform(0, 0.005, L))
    low = np.minimum(open_, close) * (1 - rng.uniform(0, 0.005, L))
    vol = rng.lognormal(3, 1, L)
    raw = np.c_[open_, high, low, close, vol, vol * close].astype(np.float32)
    x = np.clip((raw - raw.mean(0)) / (raw.std(0) + 1e-5), -5, 5).astype(np.float32)
    when = pd.date_range("2025-01-31 21:00", periods=L + H, freq="15min", tz="UTC")
    stamp = np.c_[when.minute, when.hour, when.day_of_week, when.day, when.month].astype(np.float32)
    xt, st = torch.from_numpy(x)[None], torch.from_numpy(stamp)[None]

    with torch.no_grad():
        s1, s2 = tok.encode(xt, half=True)
        dec = tok.decode([s1, s2], half=True)
        logits1, _ = net.decode_s1(s1, s2, st[:, :L])
        logits1_te, _ = net_te.decode_s1(s1, s2, st[:, :L])
        logits2 = []
        for p in range(1, L):  # token p's s2, from the context up to p - 1 and token p's s1
            _, c = net.decode_s1(s1[:, :p], s2[:, :p], st[:, :p])
            logits2.append(net.decode_s2(c, s1[:, p : p + 1])[:, -1])
        logits2 = torch.cat(logits2)

    u = rng.uniform(size=(H, 2, S)).astype(np.float32)
    draws = iter(torch.from_numpy(u.reshape(2 * H, S)))

    def inverse_cdf(logits, temperature=1.0, top_k=None, top_p=None, sample_logits=True):
        logits = uk.top_k_top_p_filtering(logits / temperature, top_k=top_k, top_p=top_p)
        cdf = torch.cumsum(F.softmax(logits, dim=-1), dim=-1)
        return (cdf < next(draws)[:, None]).sum(-1, keepdim=True).clamp(max=logits.shape[-1] - 1)

    uk.sample_from_logits = inverse_cdf
    gen = uk.auto_regressive_inference(tok, net, xt, st[:, :L], st[:, L:], 512, H, 5, 1.0, 0, 0.9, S)[:, -H:]

    tok.save_pretrained(HERE / "tokenizer")
    net.save_pretrained(HERE / "model")
    net_te.save_pretrained(HERE / "model-te")
    for card in HERE.glob("*/README.md"):  # the hub's model card, boilerplate the port never reads
        card.unlink()
    np.savez_compressed(
        HERE / "expected.npz",
        x=x,
        stamp=stamp,
        s1=s1.numpy(),
        s2=s2.numpy(),
        dec=dec.numpy(),
        logits1=logits1.numpy(),
        logits1_te=logits1_te.numpy(),
        logits2=logits2.numpy(),
        u=u,
        gen=gen,
    )


if __name__ == "__main__":
    main(sys.argv[1])
