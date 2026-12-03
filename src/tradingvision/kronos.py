"""Route 9: Kronos zero-shot — does a pre-trained candle model's forecast carry an IC that pays the fee?

**The question.** Kronos (`kronos_net`) is a transformer pre-trained on candles from 45+ exchanges,
crypto among them; its authors report an IC on price forecasts well above other foundation models.
It reads the price's past and nothing else (open, high, low, close, volume, amount and the clock),
so it is exactly the kind of filter `false_alarms.html` part I bounds: under optional stopping a
causal reader of a martingale buys precision with payoff, P·W = (1−P)·L, and the only number that
moves the gross is the IC with the return over the period held. A forecast's MSE, its pictures, its
correlation with `swing_leg_target` are beside the point. Route 9 asks for that IC and nothing else,
zero-shot: no fine-tuning, so nothing here is fitted on our data and no fold is a development fold.

**Where it can be measured.** The weights have seen the training data, and the training data are
very likely to include Binance's BTC, ETH and SOL. An IC on bars the model was trained on is memory.
The hub dates each checkpoint's commit (`kronos_net.info`): nothing after it can be in the weights,
so the study starts the day after the later of the model's and the tokenizer's commits (`start`),
and every target return lies after it. `--nll` checks the date from the data: the model's loss on
the true next tokens against its loss on the same candles with each bar mirrored at random
(`flipped`), month by month since 2019. Memorisation shows as a gap that shrinks at the cutoff.

**The protocol** (fixed before any IC was seen, 2026-12-01):

- 13 `TRADABLE`, 15m bars, the period from `start` to the store's end cut into `FOLDS` = 4 equal
  folds.
- An origin every `STRIDE` = 48 bars, the bar whose close is on a 12-hour boundary, with
  `LOOKBACK` = 464 bars of context and `HORIZON` = 48 after it, all present (a missing bar refuses
  the window). 464 + 48 = 512 is the context of small and base: the window never slides, which is
  what lets `kronos_net.generate` cache keys and values exactly.
- Kronos-small (`MODEL`), temperature 1.0 and nucleus 0.9 (upstream's README), `PATHS` = 16 paths
  per origin, each drawn from its own seeded stream (`uniforms`), so a path does not depend on the
  batch it ran in.
- Two scores, from the paths' close at h = 12, 24, 48 bars: `mu` the mean log return of the paths,
  `pup` the share that close above the origin, less 0.5. Target: the true log return over h.
- Rank IC: ranks per asset and fold, standardised, multiplied and pooled over the assets
  (`flow.rank_ic`), the error from clock blocks, which hold the market's move the assets share at an
  origin. The origins are 48 bars apart, so no two of an asset's targets overlap at any h.

**The criterion**, for each score and h: in every one of the four folds the IC is above two errors,
above rho_min = 2·FEE / (0.8·sigma·sqrt h) in size (`flow.rho_min`, `false_alarms.html` #soglia;
sigma is the assets' mean 15m dispersion over the 365 days before `start`), and of one sign.

**What is printed beside it, and decides nothing unless the criterion passes:**

- the same IC for an RSI at 12 and for the past h-bar return on the same origins — a model that does
  not beat one indicator is not a model (CLAUDE.md);
- the partial IC: the score's ranks less their projection on those two, per asset and fold — what
  Kronos knows that momentum and the RSI do not;
- the money: trade the sign of `mu`, hold h bars, pay 2·FEE; bp per trade with the blocked error, on
  every origin and on the top tenth of |mu| (the threshold from the origins before, never the fold's);
- the size, not the sign: the IC of the paths' dispersion with |return| against the trailing day's
  realised volatility — the size of a candle is predictable where its sign is not (commit 3b04f21),
  and this is what route 9's second point would build on;
- `--null`: the same run on candles mirrored at random, fold 1: whatever IC survives there is the
  model's, not the market's.

**`--power` runs first**: scores simulated with a known IC against the true returns at the origins,
with a market factor in the noise at the assets' own cross-correlation, through the criterion.

**Running it.** On a machine that reaches huggingface.co (`uv sync` installs nothing new):

    uv run python -m tradingvision.data.binance                  # bring the store up to date
    uv run python -m tradingvision.kronos --bench                # seconds per origin here, and the projection
    uv run python -m tradingvision.kronos --power
    uv run python -m tradingvision.kronos --nll
    uv run python -m tradingvision.kronos --run                  # resumable: a file per asset and month
    uv run python -m tradingvision.kronos --null
    uv run python -m tradingvision.kronos --report

The checkpoints land in `data/kronos/hub/`, the paths in `data/kronos/<run>/`, stamped: a run with
other parameters refuses the directory. On Linux `uv sync` installs torch's CPU wheel
(`[tool.uv.sources]`); to use an NVIDIA card, install a CUDA build of torch into the venv and raise
`--batch` (32-64). `--bench` prints the hours each mode takes on the machine it runs on.

**What it costs**, from `kronos_net`'s timings on 4 vCPU (small, batch 8: 0.67 s an origin, 0.12 s a
loss window): with the period from 2025-08 to 2026-12, ~12,500 origins, `--run` ~2.3 h, `--null`
(three mirrors of fold 1) ~1.7 h, `--nll` (~19,000 windows) ~0.6 h. mini is ~2.5 times faster, base
~2.5 times slower. Memory is not the limit: base's weights are 0.4 GB and its caches at batch 8 a
few hundred MB.

**What it found** (run 2026-12-02/03 on an M-series Mac over MPS; every table is in
`results/kronos/`, one parquet of per-origin scores per run, so no table here has to be sampled
again — `data/` is gitignored and the paths themselves are 109 MB a run).

The window is 2025-09-10 → 2026-12-01, 11,635 origins over the 13 pairs, 2,899 to 2,912 a fold.

*The cutoff holds, which is what makes the rest readable.* `--nll` puts the loss gap between true
and mirrored candles at +0.1779 ± 0.0668 over the year before the weights' commit and
−0.0220 ± 0.0691 after it: the model tells a real candle from a false one only on bars it was
trained on. Nothing measured inside the window is memory. `--null` agrees from the other side — on
mirrored candles the ICs run +0.001 to +0.048 against a real +0.068, one of eighteen null cells at
2.7 errors, about what eighteen draws give.

*No checkpoint passes the criterion*, at any h, on either score. Pooled over the window the ICs are
of one sign and above two errors; the criterion asks every fold, and fold 3 is weak.

*How much that failure says, from `--power`, which should have run first and ran last.* With these
11,635 origins and the assets' own cross-correlation, a score whose true IC sits exactly at rho_min
passes the criterion 9.5% of the time at 12 bars, 6.5% at 24 and 0.5% at 48; at 1.5·rho_min, 83%,
52% and 25%. The criterion was written to let through only what is comfortably above the fee, and
that is what it does — so its failure is not evidence that the IC is zero, and should never be
quoted as if it were. What closes route 9 is not the criterion but the money below, which is
measured and not inferred.

*Direction, pooled over the window, rank IC:*

    h   score         mini     small      base   small fine-tuned
    12  mu          −0.010    +0.068    +0.064             +0.014
    24  mu          −0.018    +0.062    +0.056             +0.026
    48  mu          −0.026    +0.062    +0.062             −0.002
    48  partial_mu  −0.019    +0.074    +0.076             +0.004

Every pooled cell of small is positive, at 2.0 to 3.4 errors, and the residual against the RSI and
the past return is the largest: +0.074 at 48 bars, 2.9 errors, 1.01·rho_min. It is real and it is
not an indicator read back. It is also under half the fee's threshold at 12 bars, and the sign
traded loses at every h and in every fold: −8.6 to −27.7 bp a trade for small, −5.2 to −31.2 for
base. rho_min is a necessary condition drawn from an approximation, not a sufficient one, and
clearing it at 1.01 does not pay 20 bp. The project has written this down before in other words
(CLAUDE.md, "correlation with the label is not the objective"); here it is measured on a signal
that is real.

*Size buys nothing.* base is 102.3M parameters against small's 24.7M (d_model 832 and 12 layers
against 512 and 8) and its direction is small's to within a tenth of an error at every h. The two
read the same uniform stream at each origin (`uniforms` is keyed on asset and time, not on the
model), so the comparison is paired and the difference is the model rather than the draw — their
`mu48` correlate 0.973. mini (4.1M) is nothing at all: negative at every h, never past 1.3 errors.
Whatever is there appears between mini and small and then stops. The ceiling is what 464 candles
hold, not the capacity reading them, so there is no larger checkpoint worth renting a GPU for.

*The fine-tune answers the obvious next question, and the answer is no* (`kronos_tune`, weights
`data/kronos/tunedd37a607c.pt`, curve in `results/kronos/tunedd37a607c.json`). Trained on 54,196
origins that all end before `start`, the last 90 days of them held out for stopping, tokenizer
frozen, 2,000 steps: the held-out loss falls 5.385 → 3.556, −34%, better at all twenty readings and
never early-stopped, so the budget bound it and not the data. The direction goes with it:
+0.068 → +0.014 at 12 bars, +0.062 → −0.002 at 48. What rises is the size — the paths' dispersion
against |return| goes +0.136 → +0.203 at 12 bars and +0.138 → +0.265 at 24 — and it is the only
Kronos here that beats a plain trailing-day realised volatility, by +0.0297 ± 0.0134 at 12 bars and
+0.0284 ± 0.0144 at 24, paired row by row against `rv` on the same origins; at 48 bars it loses, and
every zero-shot checkpoint loses at 24 and 48. Maximum likelihood on crypto candles buys
distributional skill and spends directional skill, because the probability mass is in a bar's width
and not in its sign. Fitting the label harder has cost this project money twice before (the ridge at
0.62 correlation, the archived policy stage); this is the first time with one thing changed and
everything else held fixed.

*What follows.* Route 9 fails its criterion and is closed. Two by-products are worth their own
pre-registered tests, and neither is this one: a directional IC at half to one rho_min is the size
of signal route 6 wants for timing a slow base's trades, where the fee is paid anyway and the
signal only chooses *when*; and a volatility forecast that beats realised volatility at 12 and 24
bars is what route 5 sizes with. The fine-tune's gain was not pre-registered, so it is a lead and
not a result.
"""

from __future__ import annotations

import argparse
import json
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

from tradingvision import flow, strategy
from tradingvision.data.binance import STORE, TRADABLE
from tradingvision.data.binance import load as candles
from tradingvision.oracle import FEE

BAR = pd.Timedelta("15min")
LOOKBACK = 464
HORIZON = 48
HORIZONS = (12, 24, 48)
STRIDE = 48
PATHS = 16
TEMPERATURE = 1.0
TOP_P = 0.9
MODEL = "small"
FOLDS = 4
SIGMA_DAYS = 365
RV_BARS = 96  # the realised volatility the paths' dispersion is held against: the trailing day
TOP = 0.9  # the money's top tenth of |mu|
TOP_MIN = 200  # origins before the first threshold is read
NLL_FROM = pd.Timestamp("2019-01-01", tz="UTC")
NLL_STRIDE = 384  # every four days: 13 assets x ~1,400 windows since 2019, a forward each
OUT = STORE / "kronos"
COLUMNS = ["open", "high", "low", "close", "volume", "amount"]
PRICES = ["open", "high", "low", "close"]


# --- candles -------------------------------------------------------------------------------------


def bars(symbol: str, flip: int | None = None) -> pd.DataFrame:
    """One asset's 15m candles on the full grid, a missing bar a row of NaN (so a window over it is
    refused, never filled), `amount` the quote volume, Kronos' turnover column. `flip` returns the
    candles mirrored at random with that seed (`flipped`)."""
    df = candles(symbol, "15m")
    df = df.assign(amount=df.quote_volume)[COLUMNS].astype("float64")
    df = df.reindex(pd.date_range(df.index[0], df.index[-1], freq=BAR, name="when"))
    return df if flip is None else flipped(df, flip, symbol)


def flipped(df: pd.DataFrame, seed: int, symbol: str) -> pd.DataFrame:
    """The candles rebuilt with each bar's moves from the previous close mirrored with probability
    one half: open and close change sign, and high and low swap and change sign, so every candle stays
    a candle. `strategy.signflip` for a whole bar: the sizes, the clusters and the tails stay, any
    direction goes, and no reader can predict the path. Volume stays; the amount follows the price."""
    rng = np.random.default_rng([seed, zlib.crc32(symbol.encode())])
    logp = np.log(df[PRICES])
    rel = logp.sub(logp.close.shift().ffill(), axis=0)
    m = rng.choice([-1.0, 1.0], len(df)) < 0
    o = np.where(m, -rel.open, rel.open)
    hi = np.where(m, -rel.low, rel.high)
    lo = np.where(m, -rel.high, rel.low)
    c = np.where(m, -rel.close, rel.close)
    walk = logp.close.iloc[0] + np.cumsum(np.nan_to_num(c))  # a gap moves nothing
    base = np.r_[logp.close.iloc[0], walk[:-1]]
    out = df.copy()
    for col, r in (("open", o), ("high", hi), ("low", lo), ("close", c)):
        out[col] = np.where(np.isnan(r), df[col], np.exp(base + r))
    out.iloc[0] = df.iloc[0]
    out["amount"] = df.amount * out[PRICES].mean(axis=1) / df[PRICES].mean(axis=1)
    return out


def stamps(index: pd.DatetimeIndex) -> np.ndarray:
    """Kronos' clock: minute, hour, weekday, day, month of each bar's open time."""
    return np.c_[index.minute, index.hour, index.day_of_week, index.day, index.month].astype(np.float32)


def origins(df: pd.DataFrame, start: pd.Timestamp, last: pd.Timestamp, stride: int = STRIDE) -> np.ndarray:
    """Row positions of the origins: bars whose close falls on a `stride`-bar boundary of the clock,
    between `start` and `last`, with `LOOKBACK` bars up to them and `HORIZON` after all present."""
    valid = np.r_[0, np.cumsum(df.close.notna().to_numpy())]
    i = np.arange(len(df))
    lo, hi = i - LOOKBACK + 1, i + HORIZON + 1
    full = np.zeros(len(df), bool)
    inside = (lo >= 0) & (hi <= len(df))
    full[inside] = valid[hi[inside]] - valid[lo[inside]] == LOOKBACK + HORIZON
    grid = (df.index + BAR).asi8 % (stride * BAR).value == 0
    return np.flatnonzero(full & grid & (df.index >= start) & (df.index <= last))


def windows(df: pd.DataFrame, pos: np.ndarray, st: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """The model's inputs at each origin (context rows up to and including the origin bar, its
    stamps, the future bars' stamps) and the truth after it (the future candles)."""
    st = stamps(df.index) if st is None else st
    arr = df[COLUMNS].to_numpy(np.float64)
    back = pos[:, None] + np.arange(-LOOKBACK + 1, 1)
    ahead = pos[:, None] + np.arange(1, HORIZON + 1)
    return {
        "x": arr[back],
        "x_stamp": st[back],
        "y_stamp": st[ahead],
        "future": arr[ahead][..., :4].astype(np.float32),
        "close0": arr[pos, 3],
    }


def uniforms(symbol: str, when: pd.Timestamp, paths: int, flip: int | None) -> np.ndarray:
    """The draws of one origin's paths, (paths, HORIZON, 2), from a stream of its own."""
    seed = [zlib.crc32(symbol.encode()), int(when.value // 10**9), 0 if flip is None else flip + 1]
    return np.random.default_rng(seed).random((paths, HORIZON, 2), dtype=np.float32)


# --- the run -------------------------------------------------------------------------------------


def stamp_of(meta: dict, paths: int, flip: int | None) -> dict:
    from tradingvision import kronos_net

    keep = ("model", "model_sha", "tokenizer", "tokenizer_sha")
    return {k: meta[k] for k in keep} | {
        "lookback": LOOKBACK,
        "horizon": HORIZON,
        "stride": STRIDE,
        "paths": paths,
        "temperature": TEMPERATURE,
        "top_p": TOP_P,
        "flip": flip,
        "port": kronos_net.COMMIT,
    }


def claim(tag: Path, stamp: dict) -> None:
    """The directory belongs to these parameters, or the call refuses it (as `swing.cached`)."""
    tag.mkdir(parents=True, exist_ok=True)
    f = tag / "stamp.json"
    if f.exists() and json.loads(f.read_text()) != stamp:
        raise SystemExit(f"{tag} was built with other parameters: delete it or pass another --out\n{f.read_text()}")
    f.write_text(json.dumps(stamp, indent=1))


def tag_name(model: str, sha: str, paths: int, flip: int | None) -> str:
    return f"{model}-{sha[:8]}-L{LOOKBACK}-s{STRIDE}-p{paths}" + ("" if flip is None else f"-flip{flip}")


def months(frames: dict[str, pd.DataFrame], start, last, tag: Path, sampler, flip=None, log=print) -> None:
    """Fill `tag` with one file per asset and month: the origins, their close, the sampled paths'
    candles (n, paths, HORIZON, 4) and the true ones. A month is redone until it is complete (its
    end before `last`), so a rerun after the store grows picks up where the last one stopped."""
    todo = {s: origins(df, start, last) for s, df in frames.items()}
    total, done, t0 = sum(len(p) for p in todo.values()), 0, time.time()
    for symbol, df in frames.items():
        st, pos = stamps(df.index), todo[symbol]
        month_of = df.index[pos].tz_localize(None).to_period("M")
        for month in pd.unique(month_of):
            sel = pos[month_of == month]
            path = tag / f"{symbol}-{month}.npz"
            if path.exists() and bool(np.load(path)["complete"]):
                done += len(sel)
                continue
            w = windows(df, sel, st)
            u = np.stack([uniforms(symbol, t, sampler.paths, flip) for t in df.index[sel]])
            paths = sampler(w, u)
            complete = month.end_time.tz_localize("UTC") <= last
            np.savez_compressed(
                path,
                when=df.index[sel].asi8,
                close0=w["close0"],
                paths=paths,
                future=w["future"],
                complete=complete,
            )
            done += len(sel)
            rate = (time.time() - t0) / max(done, 1)
            log(f"{symbol} {month}: {len(sel)} origins, {done}/{total}, eta {rate * (total - done) / 3600:.1f} h")


class Sampler:
    """`kronos_net.generate` over batches of origins: normalise each context, draw, denormalise."""

    def __init__(self, tok, net, device: str, batch: int, paths: int):
        self.tok, self.net, self.device, self.batch, self.paths = tok, net, device, batch, paths

    def __call__(self, w: dict, u: np.ndarray) -> np.ndarray:
        import torch

        from tradingvision import kronos_net

        out = []
        for a in range(0, len(w["x"]), self.batch):
            sl = slice(a, a + self.batch)
            z, mean, std = kronos_net.normalize(w["x"][sl])
            pairs = (("x", z), ("xs", w["x_stamp"][sl]), ("ys", w["y_stamp"][sl]), ("u", u[sl]))
            t = {k: torch.from_numpy(np.ascontiguousarray(v)).to(self.device) for k, v in pairs}
            gen = kronos_net.generate(self.tok, self.net, t["x"], t["xs"], t["ys"], t["u"], TEMPERATURE, TOP_P)
            gen = gen.float().cpu().numpy() * (std[:, None] + 1e-5) + mean[:, None]  # (b, P, H, 6)
            out.append(gen[..., :4].astype(np.float32))
        return np.concatenate(out)


def load_weights(net, path: Path, dev: str) -> dict:
    """Fine-tuned weights (`kronos_tune`) into `net`, and what the stamp has to carry: the tune's tag
    stands in for the hub's sha, so the run gets a directory of its own and its paths can never be
    pooled with the zero-shot ones."""
    import torch

    blob = torch.load(path, map_location=dev, weights_only=True)
    if blob["tag"] != tuned_tag(path):
        raise SystemExit(f"{path} holds the weights of {blob['tag']}: the run directory would be wrong")
    net.load_state_dict(blob["model"])
    return {"model_sha": blob["tag"]}


def load_model(args) -> tuple[Sampler, dict]:
    from tradingvision import kronos_net

    dev = kronos_net.device(args.device)
    tok, net, meta = kronos_net.load(args.model, args.revision, args.out / "hub", dev)
    if getattr(args, "weights", None):
        meta = meta | load_weights(net, args.weights, dev)
    return Sampler(tok, net, dev, args.batch, args.paths), meta


# --- the period ----------------------------------------------------------------------------------


def start_of(meta: dict) -> pd.Timestamp:
    """The day after the later of the model's and the tokenizer's commits on the hub."""
    dates = [pd.Timestamp(meta[k]) for k in ("model_date", "tokenizer_date") if meta.get(k)]
    if not dates:
        raise SystemExit("the hub gave no commit date: pass --start")
    return max(dates).tz_convert("UTC").floor("D") + pd.Timedelta("1D")


def last_origin(frames: dict[str, pd.DataFrame], end: pd.Timestamp | None) -> pd.Timestamp:
    """The last origin every asset can have: `HORIZON` bars before the earliest store end."""
    common = min(df.close.last_valid_index() for df in frames.values())
    common = common if end is None else min(common, end)
    return common - HORIZON * BAR


def edges(start: pd.Timestamp, last: pd.Timestamp) -> pd.DatetimeIndex:
    return pd.DatetimeIndex([start + (last + BAR - start) * i / FOLDS for i in range(FOLDS + 1)])


def fold_of(when: pd.DatetimeIndex, e: pd.DatetimeIndex) -> np.ndarray:
    return np.searchsorted(e[1:-1], when, side="right") + 1


def sigma_before(frames: dict[str, pd.DataFrame], start: pd.Timestamp) -> float:
    """The assets' mean 15m log-return dispersion over the `SIGMA_DAYS` before `start`."""
    lo = start - pd.Timedelta(days=SIGMA_DAYS)
    return float(np.mean([np.log(df.close[lo:start]).diff().std() for df in frames.values()]))


# --- the reading ---------------------------------------------------------------------------------


def frame(tag: Path, frames: dict[str, pd.DataFrame], e: pd.DatetimeIndex) -> pd.DataFrame:
    """One row per origin in the period: fold, scores, targets and references."""
    rows = []
    for symbol, df in frames.items():
        files = sorted(tag.glob(f"{symbol}-*.npz"))
        if not files:
            continue
        parts = [np.load(f) for f in files]
        when = pd.DatetimeIndex(np.concatenate([p["when"] for p in parts]), tz="UTC")
        close0 = np.concatenate([p["close0"] for p in parts])
        paths = np.concatenate([p["paths"] for p in parts])[..., 3]  # (n, P, H) close
        future = np.concatenate([p["future"] for p in parts])[..., 3]
        keep = (when >= e[0]) & (when < e[-1])
        when, close0, paths, future = when[keep], close0[keep], paths[keep], future[keep]
        r = pd.DataFrame({"when": when, "symbol": symbol})
        logc = np.log(df.close)
        ret = logc.diff()
        rv = ret.rolling(RV_BARS, min_periods=RV_BARS // 2).std()
        for h in HORIZONS:
            lr = np.log(paths[:, :, h - 1] / close0[:, None])
            r[f"mu{h}"] = lr.mean(1)
            r[f"pup{h}"] = (lr > 0).mean(1) - 0.5
            r[f"disp{h}"] = lr.std(1)
            r[f"y{h}"] = np.log(future[:, h - 1] / close0)
            r[f"past{h}"] = (logc - logc.shift(h)).reindex(when).to_numpy()
        r["rv"] = rv.reindex(when).to_numpy()
        idx = pd.MultiIndex.from_arrays([df.index, [symbol] * len(df)], names=["when", "symbol"])
        close = pd.Series(df.close.ffill().to_numpy(), index=idx).dropna()
        at = pd.MultiIndex.from_arrays([when, [symbol] * len(when)], names=["when", "symbol"])
        r["rsi"] = strategy.rsi(at, 12, close=close).to_numpy()
        rows.append(r)
    out = pd.concat(rows, ignore_index=True)
    out["fold"] = fold_of(pd.DatetimeIndex(out.when), e)
    return out.sort_values(["when", "symbol"], ignore_index=True)


def keep_frame(rows: pd.DataFrame, where: Path | None, name: str) -> None:
    """The per-origin table beside the repository, not in `data/`: it is what every table in the
    report is computed from, so a reader never has to sample 11,635 origins again. 0.6 MB against
    the run's 108 MB of paths, which stay in `data/` for anything that needs a path itself. The
    first origin is in the name: `frame` keeps only the rows of the period, so a report read with
    `--start` is a different table and must not overwrite the full one."""
    if where is None:
        return
    f = where / f"{name}-from{pd.Timestamp(rows.when.iloc[0]):%Y%m%d}.parquet"
    rows.to_parquet(f, index=False)
    print(f"wrote {f} ({len(rows)} origins)")


def ics(rows: pd.DataFrame, columns, h: int) -> pd.DataFrame:
    """`flow.rank_ic` of each column with the h-bar return, one row per (column, fold)."""
    return pd.concat({c: flow.rank_ic(rows, c, h) for c in columns}, names=["column"])


def passes(ic: np.ndarray, se: np.ndarray, rho: float) -> bool:
    """Above two errors and above `rho` in every fold, and of one sign."""
    ic, se = np.asarray(ic, float), np.asarray(se, float)
    return bool((np.abs(ic) > 2 * se).all() and (np.abs(ic) > rho).all() and (np.sign(ic) == np.sign(ic[0])).all())


def partial(rows: pd.DataFrame, column: str, h: int) -> pd.Series:
    """`column`'s standardised ranks less their least-squares projection on the RSI's and the past
    h-bar return's, per asset and fold: what the column knows that the two indicators do not."""
    cols = [column, "rsi", f"past{h}", f"y{h}"]
    g = rows.dropna(subset=cols)
    out = pd.Series(np.nan, index=rows.index)
    for _, part in g.groupby(["symbol", "fold"]):
        z = part[cols[:3]].rank()
        z = ((z - z.mean()) / z.std(ddof=0)).fillna(0.0).to_numpy()
        a = np.c_[np.ones(len(z)), z[:, 1:]]
        beta = np.linalg.lstsq(a, z[:, 0], rcond=None)[0]
        out[part.index] = z[:, 0] - a @ beta
    return out


def causal_top(rows: pd.DataFrame, column: str, q: float = TOP, minimum: int = TOP_MIN) -> np.ndarray:
    """Rows whose |column| is above the `q` quantile of |column| over every origin strictly before
    theirs, all assets pooled; none until `minimum` origins came before."""
    v = rows[column].abs().to_numpy()
    when = rows.when.to_numpy()
    out = np.zeros(len(rows), bool)
    for t in np.unique(when):
        prior = v[when < t]
        prior = prior[np.isfinite(prior)]
        if len(prior) >= minimum:
            now = when == t
            out[now] = v[now] > np.quantile(prior, q)
    return out


def money(rows: pd.DataFrame, h: int, top: bool = False) -> pd.DataFrame:
    """Per fold, the sign of `mu` traded for h bars at 2·FEE: bp per trade and its blocked error."""
    g = rows.dropna(subset=[f"mu{h}", f"y{h}"])
    if top:
        g = g[causal_top(g, f"mu{h}")]
    pnl = pd.Series((np.sign(g[f"mu{h}"]) * g[f"y{h}"] - 2 * FEE).to_numpy() * 1e4, index=pd.DatetimeIndex(g.when))
    out = {}
    for k in sorted(g.fold.unique()):
        b = flow.pooled(pnl[(g.fold == k).to_numpy()], STRIDE * BAR)
        out[int(k)] = {"bp": b["mean"], "se": b["se"], "trades": int((g.fold == k).sum())}
    return pd.DataFrame(out).T.rename_axis("fold")


def table(rows: pd.DataFrame, sigma: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    """`(ic, verdict)`: every column's IC per (h, fold), and the criterion on the two scores."""
    out, verdict = [], []
    for h in HORIZONS:
        r = rows.copy()
        r[f"partial_mu{h}"] = partial(r, f"mu{h}", h)
        r[f"partial_pup{h}"] = partial(r, f"pup{h}", h)
        cols = [f"mu{h}", f"pup{h}", f"partial_mu{h}", f"partial_pup{h}", "rsi", f"past{h}"]
        t = ics(r, cols, h)
        rho = flow.rho_min(sigma, h)
        for score in ("mu", "pup"):
            f = t.xs(f"{score}{h}", level="column")
            verdict.append({"h": h, "score": score, "rho_min": rho, "passes": passes(f.ic, f.se, rho)})
        names = t.index.get_level_values("column").str.replace(str(h), "", regex=False)
        out.append(t.reset_index(level="column", drop=True).assign(column=names, h=h).reset_index())
        size = r.assign(**{f"y{h}": r[f"y{h}"].abs()})
        s = ics(size, [f"disp{h}", "rv"], h)
        names = ["|y| ~ " + c.replace(str(h), "") for c in s.index.get_level_values("column")]
        out.append(s.reset_index(level="column", drop=True).assign(column=names, h=h).reset_index())
    return pd.concat(out, ignore_index=True), pd.DataFrame(verdict)


def wide(t: pd.DataFrame) -> pd.DataFrame:
    """IC +- error per fold, one line per (h, column)."""
    t = t.assign(cell=[f"{a:+.3f} ± {b:.3f}" for a, b in zip(t.ic, t.se)])
    return t.pivot_table(index=["h", "column"], columns="fold", values="cell", aggfunc="first", sort=False)


# --- power ---------------------------------------------------------------------------------------


def truth(frames: dict[str, pd.DataFrame], start, last) -> pd.DataFrame:
    """The origins and their true returns, without the model: what `power` simulates against."""
    rows = []
    for symbol, df in frames.items():
        pos = origins(df, start, last)
        c = df.close.to_numpy()
        r = pd.DataFrame({"when": df.index[pos], "symbol": symbol})
        for h in HORIZONS:
            r[f"y{h}"] = np.log(c[pos + h] / c[pos])
        rows.append(r)
    out = pd.concat(rows, ignore_index=True)
    out["fold"] = fold_of(pd.DatetimeIndex(out.when), edges(start, last))
    return out


def power(rows: pd.DataFrame, sigma: float, reps: int = 200, seed: int = 0) -> pd.DataFrame:
    """How often `passes` holds for a score with a known IC, on the origins the run will hold.

    The score is r·z(y) + sqrt(1−r²)·noise, z the standardised ranks per asset and fold, r the Pearson
    whose normal Spearman is the target IC. The noise has a factor common to the assets at an origin,
    at the cross-correlation the returns themselves have there: a model that reads charts which move
    together errs together, and the blocked error has to see it.
    """
    rng = np.random.default_rng(seed)
    out = []
    for h in HORIZONS:
        y = f"y{h}"
        g = rows.dropna(subset=[y]).reset_index(drop=True)
        z = g.groupby(["symbol", "fold"])[y].rank()
        z = (z - z.groupby([g.symbol, g.fold]).transform("mean")) / z.groupby([g.symbol, g.fold]).transform("std")
        wide_z = z.groupby([g.when, g.symbol]).first().unstack()
        cm = wide_z.corr().to_numpy()
        c = float(np.clip(np.nanmean(cm[np.triu_indices_from(cm, 1)]), 0.0, 0.99))
        t_code = pd.factorize(g.when)[0]
        rho = flow.rho_min(sigma, h)
        for mult in (0.0, 0.5, 1.0, 1.5, 2.0):
            r = 2 * np.sin(np.pi * mult * rho / 6)
            hits, real = 0, []
            for _ in range(reps):
                noise = np.sqrt(c) * rng.standard_normal(t_code.max() + 1)[t_code]
                noise += np.sqrt(1 - c) * rng.standard_normal(len(g))
                sim = g.assign(score=r * z.to_numpy() + np.sqrt(1 - r**2) * noise)
                f = flow.rank_ic(sim, "score", h)
                hits += passes(f.ic, f.se, rho)
                real.append(f.ic.mean())
            row = {"h": h, "effect": f"{mult:g} rho_min", "ic": mult * rho, "mean_ic": np.mean(real)}
            out.append(row | {"passes": hits / reps, "factor": c})
    return pd.DataFrame(out).set_index(["h", "effect"])


# --- memorisation --------------------------------------------------------------------------------


def nll_run(frames_real, frames_flip, tok, net, device: str, batch: int, tag: Path, log=print) -> None:
    """The model's loss on the true tokens after each window's context, on the real candles and on the
    mirrored ones, every `NLL_STRIDE` bars since `NLL_FROM`; a parquet per asset."""
    import torch

    from tradingvision import kronos_net

    for symbol, df in frames_real.items():
        path = tag / f"nll-{symbol}.parquet"
        if path.exists():
            continue
        pos = origins(df, NLL_FROM, df.close.last_valid_index() - HORIZON * BAR, NLL_STRIDE)
        st = stamps(df.index)
        res = {}
        for name, d in (("real", df), ("flip", frames_flip[symbol])):
            arr = d[COLUMNS].to_numpy(np.float64)
            vals = []
            for a in range(0, len(pos), batch):
                p = pos[a : a + batch]
                win = p[:, None] + np.arange(-LOOKBACK + 1, HORIZON + 1)
                z, _, _ = kronos_net.normalize(arr[win], context=LOOKBACK)
                x = torch.from_numpy(z).to(device)
                s = torch.from_numpy(np.ascontiguousarray(st[win])).to(device)
                with torch.no_grad():
                    vals.append(kronos_net.nll(tok, net, x, s, LOOKBACK).float().cpu().numpy())
            res[name] = np.concatenate(vals)
        pd.DataFrame({"when": df.index[pos], "real": res["real"], "flip": res["flip"]}).to_parquet(path)
        log(f"nll {symbol}: {len(pos)} windows")


def nll_report(tag: Path, start: pd.Timestamp) -> tuple[pd.DataFrame, pd.DataFrame]:
    """`(by quarter, around start)`: the mean loss on real and mirrored candles and their gap
    (mirrored less real), over the assets; and the gap in the year before `start` against after,
    with errors from weekly blocks."""
    d = pd.concat([pd.read_parquet(f).assign(symbol=f.stem[4:]) for f in sorted(tag.glob("nll-*.parquet"))])
    d["gap"] = d.flip - d.real
    when = pd.DatetimeIndex(d.when)
    q = d.groupby(when.tz_localize(None).to_period("Q"))[["real", "flip", "gap"]].mean()
    around = {}
    for name, sel in (
        ("year before", (when >= start - pd.Timedelta("365D")) & (when < start)),
        ("after", when >= start),
    ):
        b = flow.pooled(pd.Series(d.gap.to_numpy()[sel], index=when[sel]), pd.Timedelta("7D"))
        around[name] = {"gap": b["mean"], "se": b["se"], "windows": int(sel.sum())}
    return q, pd.DataFrame(around).T


# --- cli -----------------------------------------------------------------------------------------


def _frames(symbols, flip=None) -> dict[str, pd.DataFrame]:
    return {s: bars(s, flip) for s in symbols}


def _period(args, frames) -> tuple[pd.Timestamp, pd.Timestamp, str]:
    if args.start:
        start, why = pd.Timestamp(args.start, tz="UTC"), "--start"
    else:
        from tradingvision import kronos_net

        repo_m, repo_t = kronos_net.REPOS[args.model]
        hub = args.out / "hub"
        mm, mt = kronos_net.info(repo_m, args.revision, hub), kronos_net.info(repo_t, args.revision, hub)
        start = start_of({"model_date": mm.get("lastModified"), "tokenizer_date": mt.get("lastModified")})
        why = f"the day after the hub's commits ({mm.get('lastModified')}, {mt.get('lastModified')})"
    last = last_origin(frames, pd.Timestamp(args.end, tz="UTC") if args.end else None)
    return start, last, why


def _find(args, flip=None) -> Path:
    """The run directory for these parameters (any commit, if only one is there). With `--weights` it
    is the tuned run's and only that one; without, the hub's and never a tuned one, so a tuned run
    beside a zero-shot one leaves both readable."""
    suffix = "" if flip is None else f"-flip{flip}"
    sha = tuned_tag(args.weights)[:8] if getattr(args, "weights", None) else "*"
    found = sorted(args.out.glob(f"{args.model}-{sha}-L{LOOKBACK}-s{STRIDE}-p{args.paths}{suffix}"))
    if sha == "*":
        found = [f for f in found if not f.name.startswith(f"{args.model}-tuned")]
    if len(found) != 1:
        raise SystemExit(f"{len(found)} run directories match in {args.out}: run --run first, or keep one")
    return found[0]


def tuned_tag(path: Path) -> str:
    """The tune's tag: `kronos_tune` names the file after it, and `load_weights` checks the blob's own
    tag against it, so a renamed file is caught there rather than read as another run."""
    return Path(path).stem


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawTextHelpFormatter)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--bench", action="store_true", help="time a few batches here and project every run")
    mode.add_argument("--power", action="store_true", help="the criterion's detection rate on the run's origins")
    mode.add_argument("--nll", action="store_true", help="the memorisation check, since 2019")
    mode.add_argument("--run", action="store_true", help="sample the paths at every origin of the period")
    mode.add_argument("--null", action="store_true", help="the same on mirrored candles, fold 1, --seeds")
    mode.add_argument("--report", action="store_true", help="read whatever has been run")
    ap.add_argument("--model", default=MODEL, choices=["mini", "small", "base"])
    ap.add_argument("--revision", default="main", help="hub revision of model and tokenizer; the commit is stamped")
    ap.add_argument("--weights", type=Path, help="a state dict from kronos_tune, in place of the hub's")
    ap.add_argument("--symbols", nargs="+", default=TRADABLE)
    ap.add_argument("--start", help="first origin (default: the day after the checkpoints' commits)")
    ap.add_argument("--end", help="cut the store here")
    ap.add_argument("--device", default="auto", help="auto, cpu, cuda, mps")
    ap.add_argument("--batch", type=int, default=8, help="origins per forward (x paths rows); raise it on a GPU")
    ap.add_argument("--paths", type=int, default=PATHS)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2], help="--null's mirrors")
    ap.add_argument("--reps", type=int, default=200, help="--power's simulations a cell")
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument(
        "--export",
        type=Path,
        help="with --report: write each frame `frame()` builds as a parquet here, so every table can "
        "be read again without the sampled paths (`data/` is gitignored and 108 MB a run)",
    )
    args = ap.parse_args()
    pd.set_option("display.width", 200)

    frames = _frames(args.symbols)
    start, last, why = _period(args, frames)
    e = edges(start, last)
    sigma = sigma_before(frames, start)
    cuts = ", ".join(f"{x:%Y-%m-%d}" for x in e[1:-1])
    print(f"period {start:%Y-%m-%d} → {last + BAR:%Y-%m-%d %H:%M} ({why}); folds from {cuts}")
    print(f"sigma {sigma:.5f}; rho_min " + ", ".join(f"h {h}: {flow.rho_min(sigma, h):.3f}" for h in HORIZONS))

    if args.power:
        print(power(truth(frames, start, last), sigma, args.reps).round(3).to_string())
        return

    if args.report:
        if args.export:
            args.export.mkdir(parents=True, exist_ok=True)
        try:
            tag = _find(args)
            rows = frame(tag, frames, e)
            keep_frame(rows, args.export, tag.name)
            t, verdict = table(rows, sigma)
            print(f"\n{len(rows)} origins, {rows.groupby('fold').size().to_dict()} by fold\n")
            print(wide(t).to_string())
            print("\n" + verdict.round(3).to_string(index=False))
            for h in HORIZONS:
                m = pd.concat({"all": money(rows, h), "top": money(rows, h, top=True)}, axis=1)
                print(f"\nsign(mu{h}) held {h} bars, net of {2 * FEE:.2%}, bp per trade\n" + m.round(1).to_string())
        except SystemExit as err:
            print(err)
        for seed in args.seeds:
            try:
                tag = _find(args, seed)
            except SystemExit:
                continue
            nrows = frame(tag, _frames(args.symbols, seed), e[:2])
            keep_frame(nrows, args.export, tag.name)
            nt, _ = table(nrows, sigma)
            keep = nt.column.isin(["mu", "pup"])
            print(f"\nnull, mirror {seed}, fold 1\n" + wide(nt[keep]).to_string())
        for tag in sorted(args.out.glob(f"{args.model}-*-nll-L{LOOKBACK}-s{NLL_STRIDE}")):
            q, around = nll_report(tag, start)
            print(f"\n{tag.name}: loss on real and mirrored candles\n" + q.round(4).to_string())
            print(around.round(4).to_string())
        return

    sampler, meta = load_model(args)
    for k in ("model", "tokenizer"):
        print(f"{meta[k]} at {meta[k + '_sha'][:8]}, committed {meta[k + '_date']}")
    print(f"on {sampler.device}")

    if args.bench:
        import torch

        from tradingvision import kronos_net

        df = frames[args.symbols[0]]
        pos = origins(df, start, last)[: args.batch * 3]
        w = windows(df, pos)
        u = np.stack([uniforms(args.symbols[0], t, args.paths, None) for t in df.index[pos]])
        sampler({k: v[: args.batch] for k, v in w.items()}, u[: args.batch])  # warm-up
        t0 = time.time()
        sampler(w, u)
        per = (time.time() - t0) / len(pos)
        win = pos[: args.batch, None] + np.arange(-LOOKBACK + 1, HORIZON + 1)
        zz, _, _ = kronos_net.normalize(df[COLUMNS].to_numpy()[win], context=LOOKBACK)
        t0 = time.time()
        for _ in range(3):
            x = torch.from_numpy(zz).to(sampler.device)
            st = torch.from_numpy(np.ascontiguousarray(stamps(df.index)[win])).to(sampler.device)
            with torch.no_grad():
                kronos_net.nll(sampler.tok, sampler.net, x, st, LOOKBACK)
        per_nll = (time.time() - t0) / (3 * len(win))
        n_run = sum(len(origins(d, start, last)) for d in frames.values())
        n_null = sum(len(origins(d, start, e[1] - BAR)) for d in frames.values()) * len(args.seeds)
        n_nll = 2 * sum(len(origins(d, NLL_FROM, last, NLL_STRIDE)) for d in frames.values())
        print(f"{per:.2f} s an origin ({args.paths} paths, batch {args.batch}), {per_nll:.3f} s a loss window")
        for name, n, s in (("--run", n_run, per), ("--null", n_null, per), ("--nll", n_nll, per_nll)):
            print(f"{name:7s} {n:6d} {'windows' if name == '--nll' else 'origins'}  ≈ {n * s / 3600:.1f} h")
        return

    if args.nll:
        tag = args.out / f"{args.model}-{meta['model_sha'][:8]}-nll-L{LOOKBACK}-s{NLL_STRIDE}"
        claim(tag, {k: meta[k] for k in ("model", "model_sha", "tokenizer", "tokenizer_sha")} | {"stride": NLL_STRIDE})
        nll_run(frames, _frames(args.symbols, 0), sampler.tok, sampler.net, sampler.device, args.batch * 4, tag)
        q, around = nll_report(tag, start)
        print(q.round(4).to_string() + "\n" + around.round(4).to_string())
        return

    if args.run:
        tag = args.out / tag_name(args.model, meta["model_sha"], args.paths, None)
        claim(tag, stamp_of(meta, args.paths, None))
        months(frames, start, last, tag, sampler)
        return

    if args.null:
        for seed in args.seeds:
            tag = args.out / tag_name(args.model, meta["model_sha"], args.paths, seed)
            claim(tag, stamp_of(meta, args.paths, seed))
            months(_frames(args.symbols, seed), start, e[1] - BAR, tag, sampler, flip=seed)


# --- self-check ----------------------------------------------------------------------------------


def _synthetic(n: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2025-01-01", periods=n, freq=BAR, tz="UTC", name="when")
    c = 100 * np.exp(np.cumsum(rng.normal(0, 0.004, n)))
    o = np.r_[100.0, c[:-1]]
    hi = np.maximum(o, c) * np.exp(rng.uniform(0, 0.002, n))
    lo = np.minimum(o, c) * np.exp(-rng.uniform(0, 0.002, n))
    v = rng.lognormal(5, 1, n)
    return pd.DataFrame({"open": o, "high": hi, "low": lo, "close": c, "volume": v, "amount": v * c}, index=idx)


class _Oracle:
    """A stand-in for the model that the reading must find: paths = the truth plus noise of size
    `noise` in log price (0 is perfect knowledge, large is none)."""

    def __init__(self, noise: float, paths: int = 4, seed: int = 0):
        self.noise, self.paths, self.rng = noise, paths, np.random.default_rng(seed)

    def __call__(self, w, u):
        assert u.shape[1:] == (self.paths, HORIZON, 2)
        f = np.log(w["future"])[:, None]
        jitter = self.noise * self.rng.standard_normal((len(f), self.paths, HORIZON, 1))
        return np.exp(f + jitter).astype(np.float32)


def _selfcheck() -> None:
    import tempfile

    df = _synthetic(20_000, 0)

    # mirrored candles are candles, of the same sizes, and the seed decides them
    fl = flipped(df, 3, "X")
    assert (fl.high >= fl[["open", "close"]].max(axis=1) - 1e-9).all()
    assert (fl.low <= fl[["open", "close"]].min(axis=1) + 1e-9).all()
    assert np.allclose(np.log(fl.close).diff().abs()[1:], np.log(df.close).diff().abs()[1:])
    assert flipped(df, 3, "X").equals(fl) and not flipped(df, 4, "X").close.equals(fl.close)
    gappy = df.copy()
    gappy.iloc[5000:5003] = np.nan
    assert flipped(gappy, 3, "X").close.iloc[5000:5003].isna().all()

    # origins: on the 12-hour grid, whole windows only, a gap refuses every window over it
    start, last = df.index[1000], df.index[-HORIZON - 1]
    pos = origins(gappy, start, last)
    assert ((gappy.index[pos] + BAR).hour % 12 == 0).all() and ((gappy.index[pos] + BAR).minute == 0).all()
    assert not ((pos >= 5000 - HORIZON) & (pos < 5003 + LOOKBACK - 1)).any()
    assert ((pos < 5000 - HORIZON) | (pos >= 5003 + LOOKBACK - 1)).all()
    w = windows(df, pos[:3])
    assert (w["x"][:, -1, 3] == df.close.to_numpy()[pos[:3]]).all()
    assert (w["future"][:, 0, 3] == df.close.to_numpy()[pos[:3] + 1].astype(np.float32)).all()
    assert (w["y_stamp"][:, 0] == stamps(df.index[pos[:3] + 1])).all()

    # draws: one stream per origin, whatever batch it runs in
    t = df.index[pos[0]]
    assert np.array_equal(uniforms("X", t, 4, None), uniforms("X", t, 4, None))
    assert not np.array_equal(uniforms("X", t, 4, None), uniforms("X", t, 4, 0))

    # the criterion
    assert passes([0.2, 0.2, 0.3, 0.25], [0.05] * 4, 0.1)
    assert not passes([0.2, -0.2, 0.3, 0.25], [0.05] * 4, 0.1)  # a sign flips
    assert not passes([0.2, 0.08, 0.3, 0.25], [0.01] * 4, 0.1)  # one fold under rho_min
    assert not passes([0.2, 0.2, 0.3, 0.25], [0.05, 0.11, 0.05, 0.05], 0.1)  # one fold within two errors

    # the reading end to end: the truth is found, noise is not, a mirrored run is a run
    frames = {"A": df, "B": _synthetic(20_000, 1), "C": _synthetic(20_000, 2)}
    last = last_origin(frames, None)
    e = edges(start, last)
    with tempfile.TemporaryDirectory() as d:
        for name, noise in (("oracle", 0.0), ("blind", 10.0)):
            tag = Path(d) / name
            claim(tag, {"name": name})
            months(frames, start, last, tag, _Oracle(noise), log=lambda *_: None)
            rows = frame(tag, frames, e)
            assert set(rows.fold) == {1, 2, 3, 4} and rows.when.is_monotonic_increasing
            t, verdict = table(rows, 0.004)
            mu48 = t[(t.h == 48) & (t.column == "mu")]
            if noise == 0:
                assert (mu48.ic > 0.99).all() and verdict.passes.all()
                assert (money(rows, 48).bp > 0).all()  # knowing the sign pays
            else:
                assert (mu48.ic.abs() < 4 * mu48.se + 0.05).all() and not verdict.passes.any()
        # a complete month is kept on a rerun, the last one (cut by the store's end) is redone
        files = sorted((Path(d) / "oracle").glob("*.npz"))
        done = {f.name: (f.stat().st_mtime_ns, bool(np.load(f)["complete"])) for f in files}
        assert sum(not c for _, c in done.values()) == len(frames)  # one open month per asset
        time.sleep(0.01)
        months(frames, start, last, Path(d) / "oracle", _Oracle(0.0), log=lambda *_: None)
        for f in files:
            assert (f.stat().st_mtime_ns == done[f.name][0]) == done[f.name][1]
        try:
            claim(Path(d) / "oracle", {"name": "other"})
        except SystemExit:
            pass
        else:
            raise AssertionError("the stamp accepted other parameters")

    # partial: a score that is the RSI knows nothing past it
    rows = rows.assign(mu48=rows.rsi + 1e-9 * np.arange(len(rows)))
    assert partial(rows, "mu48", 48).abs().max() < 1e-6

    # the top tenth's threshold reads only earlier origins
    r = pd.DataFrame({"when": np.repeat(np.arange(400), 2), "x": np.arange(800.0)})  # each origin above all before
    top = causal_top(r, "x", 0.9, 200)
    assert not top[:200].any() and top[200:].all()

    # power: no effect passes rarely
    tr = truth(frames, start, last)
    p = power(tr, 0.004, reps=20)
    assert (p.xs("0 rho_min", level="effect").passes <= 0.1).all()

    # the real sampler, on the fixture's tiny network over the full 512-token window: candles out,
    # and a path that does not depend on the batch it was drawn in
    from tradingvision import kronos_net

    tok = kronos_net.load_dir(kronos_net.FIXTURE / "tokenizer", kronos_net.Tokenizer)
    net = kronos_net.load_dir(kronos_net.FIXTURE / "model", kronos_net.Kronos)
    w = windows(df, pos[:5])
    u = np.stack([uniforms("A", t, 4, None) for t in df.index[pos[:5]]])
    a, b = Sampler(tok, net, "cpu", 2, 4)(w, u), Sampler(tok, net, "cpu", 5, 4)(w, u)
    assert a.shape == (5, 4, HORIZON, 4) and np.isfinite(a).all() and np.allclose(a, b, rtol=1e-4)
    with tempfile.TemporaryDirectory() as d:
        small = {"A": df.iloc[:6000]}
        nll_run(small, {"A": flipped(small["A"], 0, "A")}, tok, net, "cpu", 8, Path(d), log=lambda *_: None)
        loss = pd.read_parquet(Path(d) / "nll-A.parquet")
        assert len(loss) > 5 and np.isfinite(loss[["real", "flip"]]).all().all()
    print("kronos self-check passed")


if __name__ == "__main__":
    main()
