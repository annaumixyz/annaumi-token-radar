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

## v3 — the farm plan is the upgrade; the model still does not move

Guru's call after v2 ("harus di upgrade", 2 Des 18:28 WIB): v2 was only a
presentation upgrade, so v3 had to be a real one — inside the competition's
rules, which say the value must follow from the snapshot's own figures (TVL,
seven-day growth, time with no token) and never from a hardcoded list of
names. No data from outside the snapshot is used anywhere in this entry.

**The model did NOT change — again, and this time the search was wider.**
Thirty-five candidate evaluations on the same three-fold walk-forward
protocol (expanding window by listing year, 90-day embargo, category
adjustments from the train window only, paired bootstrap 95% CIs):

| Candidate | Pooled med \|log err\| | Spearman | Verdict |
|---|---|---|---|
| v1: OLS log(mcap/TVL) ~ log10(TVL) + shrunk category intercept | 1.1242 | 0.3904 | kept |
| OLS + fitted growth | 1.0670 | 0.4746 | rejected — coefficient flips sign between eras (+0.084 in the 2023 fold, −0.025 in 2024 and 2025); pooled gain inside noise (CI [−0.32, +0.21] on the median difference) |
| Tree ensembles (HistGBR, RandomForest, GradientBoosting) | 1.39–1.45 | 0.19–0.37 | rejected — much worse (overfit on 128 training rows) |
| OLS/ridge interaction terms | 1.44–2.20 | −0.15–0.35 | rejected — much worse |
| OLS + fitted age | 1.7400 | 0.1614 | rejected — much worse |
| Chain adjustment (main chain, shrunk) | 1.1214 | 0.4237 | rejected — CI [−0.076, +0.006] includes 0 |
| Median / trimmed-mean category adjustment | 1.1242 | 0.37–0.39 | rejected — no gain |
| Shrinkage prior/cap grid (4/8/20 × 0.3/0.5/1.0) | 1.09–1.12 | 0.29–0.44 | rejected — all CIs include 0 |
| Target log(mcap) directly | 1.1242 | 0.3904 | identical by construction — the slope just shifts by ln 10 |
| Odds + log(age)×log(TVL) interaction | log-loss 0.7254 vs 0.7302 | — | rejected — both log-loss and Brier CIs include 0, and the full-fit coefficient flips sign vs the folds |

The diagnosis stands: the snapshot's ten fields carry almost no signal
beyond log10(TVL) and category. v1's fit is, measurably, at this data's
ceiling — now confirmed by three rounds of testing (v1's own splits, v2's
13 candidates, v3's ~35 evaluations).

**What v3 changes — the farm plan (judge criterion 3, second after the
model):**
- The core action now matches the category's mechanism with its amounts
  stated: supply-and-borrow for lending (borrow half the supplied amount),
  half-and-half liquidity for dexes, a delta-neutral hedge for perpetuals
  ($half long + $half short), YES and NO shares for prediction markets,
  lock-and-mint for CDPs, curated-vault deposits for risk curators — 30
  branches, all functions of the protocol's own category, chains and TVL
  tier. v1 even sent yield-vault farmers to provide pool liquidity, the
  wrong mechanism; v3 sends them to the vault.
- The weekly step names the specific repeat for that mechanism (repay $5
  and re-borrow, top the vault up by $5, re-open the hedge, restake
  rewards, bridge $5) instead of the generic "a deposit, a borrow, a swap
  or a vote". Insurance is the one weekly action that spends no gas — it
  only checks the policy — and its gas budget and hours reflect that
  (3 transactions, ~1 hour, vs 13 transactions for the rest).
- The farm runs on the cheapest chain the protocol supports, and the gas
  budget counts the transactions the plan actually needs and says what the
  same farm would cost on the protocol's first chain: 56 of the 198 rows
  name a cheaper chain (e.g. infiniFi: $0.65 of gas on Monad vs $78.00 on
  Ethereum).
- The dashboard's evidence strip now states the v3 trials and the
  growth sign-flip in the open, and the screenshots were re-taken: the
  board shot now shows the scatter and the table (not just the header),
  and the filtered shot shows the Dexs table.

Honest expectation: the board ranking is identical to v1/v2 — the model
is unchanged — so v3's gain, if any, comes from the judge reading better
farm plans, not from a stronger ranking. Criterion 3 is the second-most
important criterion, and v3 is a real upgrade there, but the 0.947 line
still requires beating most of a field that iterates fitted models, and
this data has no more signal to give the model. The next step is to submit
v3 and read its dev rate.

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
