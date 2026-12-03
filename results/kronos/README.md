# Route 9 — Kronos, the run of 2026-12-02/03

What `kronos --report --export results/kronos` wrote, so no table in HANDOFF §23 or in
`kronos.py`'s docstring has to be sampled again. The sampled paths themselves (109 MB a run) stay
in `data/kronos/`, which is gitignored; these parquets are the per-origin scores the paths were
reduced to, and every number in the write-ups is read from them.

| file | what it is |
|---|---|
| `small-901c26c1-…-from20250910.parquet` | Kronos-small zero-shot, the study's model: 11,635 origins |
| `base-2b554741-…` | Kronos-base zero-shot, 102.3M parameters |
| `mini-f4e68697-…` | Kronos-mini zero-shot, 4.1M |
| `small-tunedd37-…` | small with the weights of `data/kronos/tunedd37a607c.pt` |
| `…-flip0/1/2-…` | the null: fold 1 on candles mirrored at random, three mirrors |
| `…-from20260101.parquet` | small again on the 2026 window alone, the cutoff check |
| `report-*.txt` | the printed tables, one per checkpoint; `report-power.txt` is the criterion's power |
| `tunedd37a607c.json` | the fine-tune's full loss curve and its parameters |

One row per (origin, asset). `when`, `symbol`, `fold`, then for each h in 12/24/48: `mu{h}` the
paths' mean log return, `pup{h}` the share closing up less a half, `disp{h}` their spread, `y{h}`
the realised log return, `past{h}` the past return over the same length; plus `rv`, the trailing
day's realised volatility, and `rsi`, an RSI at 12. The four checkpoints read the same uniform
stream at each origin, so a comparison between them is paired.

To read a table again:

    uv run python -m tradingvision.kronos --report --export results/kronos
    uv run python -m tradingvision.kronos --report --model base --export results/kronos
    uv run python -m tradingvision.kronos --report --weights data/kronos/tunedd37a607c.pt --export results/kronos

They run without the network: the hub's record sits beside the weights in `data/kronos/hub/`.
