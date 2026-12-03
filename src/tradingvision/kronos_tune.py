"""Route 9, the weights moved: does training Kronos on our own candles buy an IC the fee can pay?

**The question.** `kronos` measures Kronos zero-shot, and the first lever anyone reaches for next is
the weights themselves. A changed weight only carries a number if nothing it was changed on lies in
the window the number is read on — otherwise the IC is a fit, and `false_alarms.html` part I is not
even the right bound for it: a model tuned on the bars it is then scored on will clear any criterion
and mean nothing. So this module trains on candles whose last bar is **before `kronos.start_of`**,
the day after the hub's commits and the study's first origin, and `kronos --weights` then reads the
untouched window with the protocol unchanged.

**What it trains, and what it cannot.** The Kronos decoder alone, on its own pre-training objective
(`kronos_net.nll`): the cross-entropy of the next token over the `HORIZON` bars that follow
`LOOKBACK` of context, s2 given its true s1, with the window normalised on its context exactly as
the study normalises it. The tokenizer is frozen and not by choice — `Tokenizer.encode` quantises
with `> 0`, so no gradient reaches it. The token alphabet is therefore fixed, which is what makes
this domain adaptation and not a new model: the same 2^10 x 2^10 vocabulary, the same decoder, moved
towards 15-minute crypto.

**Both slices are before the window.** The origins run from each asset's first bar to
`start - (HORIZON + 1)` bars, so the furthest bar any training window reads is the one before
`start`. The last `VALID_DAYS` of that period are held out and decide when to stop and which
checkpoint to keep (CLAUDE.md: anything that decides something is measured on the train side). The
learning rate and the step budget are read off the same valid curve, never off the window.

**Which model gets tuned.** `--pick` prints each checkpoint's valid loss on that held-out slice, so
the choice of model is a train-side decision too. Choosing the one with the best IC *on the window*
would be selection on the test slice, and the study's verdict stays Kronos-small either way
(`kronos`, "Modelli diversi da small sono secondari").

**What it found.** Not measured yet.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from tradingvision import kronos_net
from tradingvision.data.binance import TRADABLE
from tradingvision.kronos import BAR, COLUMNS, HORIZON, LOOKBACK, OUT, STRIDE, bars, origins, stamps, start_of

VALID_DAYS = 90  # the last three months before the window: enough origins to rank checkpoints
LR = 1e-5  # upstream publishes no fine-tuning recipe; this is the usual decade for a 25M decoder
STEPS = 2000
BATCH = 8
EVERY = 100  # steps between valid readings
PATIENCE = 4  # valid readings without an improvement before stopping
VALID_BATCHES = 48  # fixed batches, the same ones at every reading


# --- the training side of the clock ---------------------------------------------------------------


def slices(symbols: list[str], start: pd.Timestamp, stride: int = STRIDE) -> tuple[dict, dict, dict]:
    """Frames, and the train and valid origins. Every window ends before `start`: the last origin is
    `HORIZON + 1` bars earlier, and valid is the last `VALID_DAYS` of what is left."""
    frames = {s: bars(s) for s in symbols}
    last = start - (HORIZON + 1) * BAR
    cut = last - pd.Timedelta(days=VALID_DAYS)
    train = {s: origins(df, df.index[0], cut, stride) for s, df in frames.items()}
    valid = {s: origins(df, cut + BAR, last, stride) for s, df in frames.items()}
    return frames, train, valid


def cache_of(frames: dict) -> dict:
    """Candles and stamps as arrays once per asset: a batch is then a fancy index, not a reparse."""
    return {s: (df[COLUMNS].to_numpy(np.float64), stamps(df.index)) for s, df in frames.items()}


def batch_at(cache: dict, symbol: str, pos: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """One batch: (B, LOOKBACK + HORIZON, 6) normalised on the context, and its stamps."""
    arr, st = cache[symbol]
    i = pos[:, None] + np.arange(-LOOKBACK + 1, HORIZON + 1)
    x, _, _ = kronos_net.normalize(arr[i], LOOKBACK)
    return x, st[i]


def plan(pos: dict, rng: np.random.Generator, batch: int, n: int) -> list[tuple[str, np.ndarray]]:
    """`n` batches, each from one asset: the asset drawn in proportion to the origins it has."""
    names = [s for s, p in pos.items() if len(p) >= batch]
    weight = np.array([len(pos[s]) for s in names], float)
    out = []
    for s in rng.choice(names, n, p=weight / weight.sum()):
        out.append((str(s), rng.choice(pos[str(s)], batch, replace=False)))
    return out


# --- the loss -------------------------------------------------------------------------------------


def loss_of(tok, net, cache: dict, work: list[tuple[str, np.ndarray]], dev: str):
    """Mean `kronos_net.nll` over `work`, under whatever grad mode the caller is in."""
    import torch

    total = 0.0
    for symbol, pos in work:
        x, st = batch_at(cache, symbol, pos)
        xt = torch.from_numpy(np.ascontiguousarray(x)).to(dev)
        stt = torch.from_numpy(np.ascontiguousarray(st)).to(dev)
        total = total + kronos_net.nll(tok, net, xt, stt, LOOKBACK).mean()
    return total / len(work)


def tag_of(meta: dict, lr: float, steps: int, start: pd.Timestamp) -> str:
    """A name for the weights that the study's stamp and run directory can carry."""
    key = f"{meta['model_sha']}-{meta['tokenizer_sha']}-{lr}-{steps}-{VALID_DAYS}-{start.date()}"
    return "tuned" + hashlib.sha1(key.encode()).hexdigest()[:8]


# --- the run --------------------------------------------------------------------------------------


def tune(args, log=print) -> dict:
    """Train on the pre-window origins, stop on the held-out ones, save the best state dict."""
    import torch

    dev = kronos_net.device(args.device)
    tok, net, meta = kronos_net.load(args.model, args.revision, args.out / "hub", dev)
    start = pd.Timestamp(args.start, tz="UTC") if args.start else start_of(meta)
    frames, train, valid = slices(args.symbols, start, args.stride)
    cache = cache_of(frames)
    n_train, n_valid = sum(len(p) for p in train.values()), sum(len(p) for p in valid.values())
    log(f"{args.model} on {dev}: train to {start - pd.Timedelta(days=VALID_DAYS)}, valid to {start}")
    log(f"{n_train} train origins, {n_valid} valid, batch {args.batch}, lr {args.lr}, up to {args.steps} steps")

    rng = np.random.default_rng(args.seed)
    held = plan(valid, np.random.default_rng(0), args.batch, VALID_BATCHES)
    tok.eval()
    for p in tok.parameters():
        p.requires_grad_(False)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=0.01)

    def read() -> float:
        net.eval()
        with torch.no_grad():
            v = float(loss_of(tok, net, cache, held, dev))
        net.train()
        return v

    best, curve, bad, t0 = read(), [], 0, time.time()
    log(f"step 0: valid {best:.4f} (zero-shot)")
    curve.append({"step": 0, "valid": best})
    state = {k: v.detach().clone() for k, v in net.state_dict().items()}
    net.train()
    for step in range(1, args.steps + 1):
        opt.zero_grad(set_to_none=True)
        loss = loss_of(tok, net, cache, plan(train, rng, args.batch, 1), dev)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        if step % EVERY:
            continue
        v = read()
        train = float(loss.detach())
        curve.append({"step": step, "valid": v, "train": train})
        better = v < best - 1e-4
        log(f"step {step}: train {train:.4f}, valid {v:.4f}{' *' if better else ''}, {time.time() - t0:.0f} s")
        if better:
            best, bad = v, 0
            state = {k: w.detach().clone() for k, w in net.state_dict().items()}
        else:
            bad += 1
            if bad >= PATIENCE:
                log(f"no improvement in {PATIENCE} readings: stop")
                break

    tag = tag_of(meta, args.lr, args.steps, start)
    out = args.out / f"{tag}.pt"
    torch.save({"model": {k: w.cpu() for k, w in state.items()}, "tag": tag, "meta": meta}, out)
    record = {
        "tag": tag,
        "base": args.model,
        "model_sha": meta["model_sha"],
        "tokenizer_sha": meta["tokenizer_sha"],
        "start": str(start),
        "valid_days": VALID_DAYS,
        "lr": args.lr,
        "batch": args.batch,
        "stride": args.stride,
        "steps_run": curve[-1]["step"],
        "zero_shot_valid": curve[0]["valid"],
        "best_valid": best,
        "train_origins": n_train,
        "valid_origins": n_valid,
        "curve": curve,
        "port": kronos_net.COMMIT,
    }
    (args.out / f"{tag}.json").write_text(json.dumps(record, indent=1))
    log(f"valid {curve[0]['valid']:.4f} -> {best:.4f}; weights in {out}")
    return record


def pick(args, log=print) -> pd.DataFrame:
    """Each checkpoint's loss on the held-out pre-window slice: the train-side choice of model."""
    import torch

    rows = []
    for name in args.models:
        dev = kronos_net.device(args.device)
        tok, net, meta = kronos_net.load(name, args.revision, args.out / "hub", dev)
        start = pd.Timestamp(args.start, tz="UTC") if args.start else start_of(meta)
        frames, _, valid = slices(args.symbols, start, args.stride)
        cache = cache_of(frames)
        held = plan(valid, np.random.default_rng(0), args.batch, VALID_BATCHES)
        net.eval()
        with torch.no_grad():
            v = float(loss_of(tok, net, cache, held, dev))
        rows.append({"model": name, "valid_nll": v, "sha": meta["model_sha"][:8]})
        log(f"{name}: valid {v:.4f}")
    return pd.DataFrame(rows).set_index("model")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pick", action="store_true", help="only the checkpoints' held-out loss")
    ap.add_argument("--model", default="small", choices=["mini", "small", "base"])
    ap.add_argument("--models", nargs="+", default=["mini", "small", "base"], help="--pick's list")
    ap.add_argument("--revision", default="main")
    ap.add_argument("--symbols", nargs="+", default=TRADABLE)
    ap.add_argument("--start", help="the window's first origin (default: the day after the commits)")
    ap.add_argument("--stride", type=int, default=STRIDE)
    ap.add_argument("--lr", type=float, default=LR)
    ap.add_argument("--steps", type=int, default=STEPS)
    ap.add_argument("--batch", type=int, default=BATCH)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.pick:
        print(pick(args).round(4).to_string())
    else:
        tune(args)


def _selfcheck() -> None:
    """On the fixture's tiny model: the window stops before `start`, and a step lowers the loss."""
    import torch

    rng = np.random.default_rng(0)
    tok = kronos_net.load_dir(kronos_net.FIXTURE / "tokenizer", kronos_net.Tokenizer)
    net = kronos_net.load_dir(kronos_net.FIXTURE / "model", kronos_net.Kronos)
    n = LOOKBACK + HORIZON + 4 * STRIDE
    index = pd.date_range("2024-01-01", periods=n, freq="15min", tz="UTC")
    price = 100 * np.exp(np.cumsum(rng.normal(0, 0.002, n)))
    df = pd.DataFrame(
        {
            "open": price,
            "high": price * 1.001,
            "low": price * 0.999,
            "close": price,
            "volume": rng.lognormal(0, 0.3, n),
            "amount": rng.lognormal(0, 0.3, n),
        },
        index=index,
    )
    start = index[-1] + BAR
    frames = {"X": df}
    cache = cache_of(frames)
    last = start - (HORIZON + 1) * BAR
    pos = origins(df, df.index[0], last)
    assert len(pos) >= 1, "the fixture window has to hold at least one origin"
    reach = index[pos.max() + HORIZON]
    assert reach < start, f"a training window reads {reach}, at or after the window's start {start}"

    x, st = batch_at(cache, "X", pos[:1])
    assert x.shape == (1, LOOKBACK + HORIZON, 6) and st.shape == (1, LOOKBACK + HORIZON, 5)
    assert abs(float(x[0, :LOOKBACK, 3].mean())) < 1e-3, "the context is normalised on itself"

    work = [("X", pos[:1])]
    before = float(loss_of(tok, net, cache, work, "cpu").detach())
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3)
    for _ in range(3):
        opt.zero_grad(set_to_none=True)
        loss = loss_of(tok, net, cache, work, "cpu")
        loss.backward()
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in net.parameters()), "no gradient"
        assert all(p.grad is None for p in tok.parameters()), "the tokenizer must stay frozen"
        opt.step()
    after = float(loss_of(tok, net, cache, work, "cpu").detach())
    assert after < before, f"three steps did not lower the loss: {before:.4f} -> {after:.4f}"
    print(f"kronos_tune selfcheck ok: loss {before:.4f} -> {after:.4f} on the fixture")


if __name__ == "__main__":
    main()
