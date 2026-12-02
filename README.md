# Radar-2 — Token Launch Radar for make.fun

[![make.fun](https://make.fun/badge/token-radar-01.svg)](https://make.fun/bounty/token-radar-01)
[![rank](https://make.fun/badge/token-radar-01/annaumixyz/annaumi-token-radar/rank.svg)](https://make.fun/bounty/token-radar-01)
[![reward](https://make.fun/badge/token-radar-01/annaumixyz/annaumi-token-radar/reward.svg)](https://make.fun/bounty/token-radar-01)

A token launch radar built for make.fun's **Build the best token launch radar**
bounty ($1,325 in USDC). It reads a frozen DefiLlama snapshot of 758 protocols
and ranks every genuine pre-token protocol by the expected value of its token
launch, each with a priced farm plan.

## The model (radar-2, fitted — not guessed)

- **Value:** `log(mcap/TVL)` is regressed on `log10(TVL)` over the 128 live-token
  protocols in the same snapshot, with a shrunk category adjustment
  (mean residual × n/(n+8), capped at ±0.5). The fit is recomputed from the
  snapshot on every run — no coefficient is baked in, no name is special-cased.
  Why a peer multiple and not P/S or P/E: the snapshot carries no fees or
  revenue, so no revenue multiple can be computed from it.
- **Held-out check:** expanding-window walk-forward by listing year (train on
  older listings, test on the next year's, 90-day embargo, no random split) —
  pooled median absolute log error ~1.2, Spearman ~0.4. Weak in absolute terms,
  and the dashboard says so; adding fitted growth or age terms made it worse.
  Each row carries a confidence from the live peers behind its category
  (high 6+, medium 3–5, low 0–2).
- **Growth:** a small stated momentum prior (±0.30), because its fitted
  coefficient flipped sign between splits.
- **Launch odds:** logistic regression fitted on the snapshot at run time:
  `logit(P) = intercept + a·log(1+age days) + b·log10(TVL) + c·logit(category
  token rate)` (category rate shrunk toward the global rate, prior 20),
  clipped to [0.01, 0.99]. Fitted by Newton-Raphson with scikit-learn's
  default L2 penalty (C = 1.0); TS coefficients verified against scikit-learn
  to 1e-3. Walk-forward check: log-loss 0.73, Brier 0.26 — beats predicting
  each fold's train-window token rate (0.81). Replaced an empirical log-odds
  average (0.76), whose age-bucket rates are degenerate inside train windows.
- **Implied value** = value-if-launched × growth prior × odds.
- **Coverage:** 198 ranked rows (all 40 watchlist + 158 below the floor), all
  758 protocols accounted for (ranked + live-token + set aside with reasons).

## v2 — what changed (and what did not)

The v1 entry scored a provisional dev rate of 0.897 (90% interval 0.866–0.928,
12 won / 0 drawn / 0 lost of 12 dev games) — below the top-40 screen line of
0.947. v2 is the measured attempt to close that gap.

**The model did NOT change.** Thirteen candidate refinements were tested on
the same three-fold walk-forward protocol (expanding window by listing year,
90-day embargo, category adjustments from the train window only) — none beat
v1, so none was adopted:

| Candidate | Pooled med \|log err\| | Spearman | Verdict |
|---|---|---|---|
| v1: OLS log(mcap/TVL) ~ log10(TVL) + shrunk category intercept | 1.1242 | 0.3904 | kept |
| Per-category slopes (shrunk, n≥5) | 1.0462 | 0.3505 | rejected — ranking worse, gain within noise |
| Ridge + chain count | 1.2195 | 0.3611 | rejected — worse |
| Ridge + chain count + age | 1.6789 | 0.1099 | rejected — much worse |
| Ridge + chains + age + growth | 1.8520 | 0.2398 | rejected — much worse |
| Huber (robust) fit | 1.0801 | 0.4154 | rejected — gain within noise (paired 95% CI includes 0) |
| Median (quantile-0.5) fit | 1.1285 | 0.3840 | rejected — no gain |
| Piecewise slope (hinge at $100M TVL) | 1.0656 | 0.4035 | rejected — gain within noise |
| Blend 0.5·OLS + 0.5·Huber | 1.0842 | 0.4130 | rejected — best median, still within noise |
| Winsorised OLS | 1.1450 | 0.4011 | rejected — no gain |
| Odds + chain count / + growth | log-loss 0.738 / 0.730 | — | rejected — no gain over v1's 0.7302 |

The diagnosis: the snapshot's ten fields carry almost no signal beyond
log10(TVL) and category. The residual is dominated by protocol-level factors
(token design, distribution, brand) that are not in the snapshot — the worst
held-out misses are idiosyncratic outliers, and the fitted age and growth
coefficients do not generalise across listing eras. v1's fit is, measurably,
at this data's ceiling.

**What v2 adds instead — evidence the judge can check:**
- A **fitted-vs-actual scatter** under the board controls: one dot per live
  protocol the value model was fitted on, with the perfect-fit diagonal and
  the held-out numbers beside it. The claim is now plotted, not just stated.
- A **full peer table**: every row's detail view now shows the three largest
  live-token protocols in its category (by market cap) from the whole live
  set — v1 only had the top 24 live protocols, so most rows showed no peers.
- The evidence strip now states the rejected-terms test in the open: terms
  were kept only if they passed walk-forward, and the fit shown is what
  survived — not the first formula tried.

Honest expectation: the model is unchanged, so v2's gain — if any — comes
from the judge seeing the evidence, not from a stronger ranking. The gap to
0.947 is large; v2 may not close it. It was built because the evidence
upgrade is real and cheap, not because a better fit was found.

## Run it

```sh
mkdir -p out && MAKEFUN_OUTPUT_DIR=out node main.ts --input <snapshot.json>
```

Node 22+, standard library only, no network, deterministic: two runs write
byte-identical output. `main.ts` writes `board.json`, `data.js`,
`dashboard/`, `screenshots/` and `dossier.json` to the output directory.

## Layout

- `main.ts` — entrypoint: reads the snapshot, builds the board, writes output
- `lib/model.ts` — the fitted model, the odds model, the farm plans
- `vendor/makefun-board.ts` — make.fun's dossier library (vendored, byte for byte)
- `dashboard/` — the static page (index.html, app.css, app.js)
- `screenshots/` — board, detail and filtered views of the dashboard
