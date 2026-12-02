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
