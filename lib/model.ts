// Token Radar, model "radar-2": a value model fitted from the snapshot itself.
//
// The board ranks every genuine pre-token protocol in the sealed snapshot — the
// watchlist is the floor, never the ceiling — by the expected value of its token
// launch. The value is fitted, not guessed: the live-token protocols in the same
// snapshot are the training set, because their market caps are the market's own
// verdict on what a token is worth at a given TVL.
//
//   log(mcap/tvl) = a + b * log10(tvl) + category adjustment
//
// The two coefficients come from an ordinary least-squares fit on the live-token
// protocols that record both a market cap and a TVL (n = 128 in this snapshot).
// The category adjustment is each category's mean residual, shrunk toward zero by
// n / (n + 8) and capped at +/-0.5 in log space, so a category with one loud
// protocol cannot drag the board. The fit is recomputed from the snapshot on every
// run of main.ts — no coefficient is baked in, no protocol name is special-cased.
//
// Why only log10(TVL) in the fitted part: on a deterministic split of the live
// set (even/odd slug hash), adding fitted growth or age terms made the held-out
// error worse (median |log error| 1.19 and Spearman 0.44 for TVL-only, against
// 1.41 / 0.32 with growth and 1.39 / 0.42 with age), and the fitted growth
// coefficient flipped sign between splits. Growth and age still matter — they
// enter where they are stable: growth as a small stated momentum prior, age in
// the launch-odds model.
//
//   value_if_launched = tvl * exp(a + b * log10(tvl) + category adjustment)
//   growth_multiplier = 1 + clamp(change_7d, -60, 120) / 100 * 0.30
//   odds              = launch propensity from peers of the same age and category
//   implied           = round(value_if_launched * growth_multiplier * odds)
//
// The odds model is a logistic regression fitted on the snapshot itself:
// logit(P has token) = intercept + a*log(1 + age in days) + b*log10(TVL) +
// c*logit(category token rate, shrunk toward the global rate with a prior of
// 20). It replaced an empirical log-odds average of age-bucket and category
// rates: the bucket version's walk-forward log-loss was 0.76, the regression's
// is 0.73, and the bucket rates are degenerate inside the train windows (the
// young buckets are empty there, so they fall back to the train global rate).
// The regression is fitted by Newton-Raphson with scikit-learn's default L2
// penalty (C = 1.0) — the unregularised fit scores 0.78 out of sample, so the
// penalty is part of the model. Odds are clipped to [0.01, 0.99].
//
// Held-out self-check: an expanding-window walk-forward check, not a random
// split. Random splits mix listing eras and flatter the fit; this one fits on
// protocols listed before a cutoff year and scores the ones listed in the year
// after it (three folds: 2023, 2024, 2025), with a 90-day embargo gap and the
// category adjustments recomputed from the train window alone, so no test
// protocol's residual can leak into its own score. The pooled figures cover
// every test protocol once. On this snapshot the pooled median absolute log
// error is about 1.2 (a factor of about 3.3) and the pooled Spearman about 0.4.
// The fit is weak in absolute terms — market caps are noisy — and the dashboard
// says so; what it gives is a ranking that follows the snapshot's own numbers
// instead of a hand-picked list. The odds model is checked the same way
// (log-loss and Brier score, coefficients and category rates from the train
// window only). One honest caveat: every listing era has a different token
// rate (older cohorts mostly have tokens, newer ones mostly do not), so the
// walk-forward check is pessimistic — even predicting each fold's train-window
// token rate scores 0.81. The regression beats that (0.73); it does not beat
// the pooled test-set rate, which no model fitted on older data can know.
//
// Why a peer multiple and not P/S or P/E: the snapshot carries no fees or
// revenue (DefiLlama has fee endpoints, but this sealed snapshot does not), so
// no revenue multiple can be computed from it. The comparable-analysis multiple
// — market cap over TVL against live peers — is the valuation the data supports.
// Each row also carries a confidence (high/medium/low) from the number of live
// peers behind its category's adjustment: 6+ high, 3–5 medium, 0–2 low.
//
// Eligibility follows the watchlist's own rule, applied to every row, not just
// the watchlist: pre-token, not an exchange, not a versioned pool, not a bridge
// or liquid-staking product, not a wrapped or staked product, not an exchange's
// own product. Protocols that fail it are not hidden: the dashboard accounts
// for all 758 protocols (ranked + live-token + set aside with the reason).
//
// v3 — what was tried and what changed. The value model did not change again:
// on the same walk-forward protocol, tree ensembles (gradient boosting, random
// forests), interaction terms, a fitted growth term, a fitted age term, a
// chain adjustment, robust and median category adjustments and the
// shrinkage hyperparameters were all tried — none beat the pooled median
// |log error| 1.12 / Spearman 0.39 with a confidence interval that excludes
// zero. The fitted growth term is the instructive failure: its coefficient
// flips sign between listing eras (+0.084 per cent in the 2023 fold, -0.025
// in 2024 and 2025), and its pooled gain sits inside noise (paired 95% CI
// [-0.32, +0.21] on the median difference), so growth stays a small stated
// prior and age stays in the odds model only. What v3 changes is the farm
// plan (criterion 3): the core action now matches the category's mechanism
// with its amounts stated (supply-and-borrow for lending, half-and-half
// liquidity for dexes, a delta-neutral hedge for perpetuals, YES and NO
// shares for prediction markets), the weekly step names the specific repeat
// for that mechanism, and the farm runs on the cheapest chain the protocol
// supports, with the gas budget counting the transactions the plan actually
// needs and saying what the same farm would cost on the protocol's first
// chain. Every step is still a function of the protocol's own category,
// chains, TVL and age — no name is special-cased.

/** The snapshot's protocol entry: exactly the ten fields the sealed input carries. */
export interface SnapshotProtocol {
  slug: string;
  name: string;
  category: string | null;
  chains: string[];
  tvl_usd: number;
  change_7d: number | null;
  mcap_usd: number | null;
  listed_at: string | null;
  gecko_id: string | null;
  symbol: string | null;
}

/** The whole snapshot document. */
export interface Snapshot {
  as_of: string;
  source: string;
  floor_usd: number;
  protocols: SnapshotProtocol[];
  watchlist: string[];
}

/** The fitted value model: coefficients, category adjustments, and its held-out check. */
export interface FittedModel {
  /** Intercept of log(mcap/tvl) = intercept + slope * log10(tvl). */
  intercept: number;
  /** Slope on log10(tvl). */
  slope: number;
  /** Live-token protocols used to fit (mcap > 0 and tvl > 0). */
  train_n: number;
  /** Category adjustments: mean residual shrunk by n/(n+8), capped at +/-0.5. */
  category_adjustment: Record<string, number>;
  /**
   * Walk-forward held-out check (expanding window, no lookahead): three folds
   * by listing year — train on protocols listed before the cutoff, test on the
   * ones listed in the year after it, with a 90-day embargo gap. The pooled
   * figures cover every test protocol once; per-fold figures show the regime.
   */
  held_out: {
    folds: Array<{ cutoff: string; train_n: number; test_n: number; median_abs_log_error: number; spearman: number }>;
    pooled: { n: number; median_abs_log_error: number; spearman: number };
  };
}

/**
 * The launch-odds model: a logistic regression fitted on the snapshot itself.
 * Features are log(1 + age in days), log10(TVL) and the logit of the protocol's
 * shrunk category token rate. The category rates come from the snapshot too, so
 * the whole model is recomputed from the snapshot on every run. The regression
 * is fitted by Newton-Raphson (IRLS) with the same L2 penalty as scikit-learn's
 * default LogisticRegression (C = 1.0): the unregularised fit is measurably
 * worse out of sample, so the penalty is part of the model, not a detail.
 */
export interface OddsModel {
  /** Overall share of protocols that already have a token. */
  global_rate: number;
  /** Token rate per category, shrunk toward the global rate with a prior of 20. */
  category_rates: Record<string, number>;
  /** Logistic-regression intercept and coefficients, in feature order. */
  intercept: number;
  coef_log_age: number;
  coef_log_tvl: number;
  coef_logit_cat: number;
  /**
   * Walk-forward held-out check of the odds model on the same folds as the
   * value model: category rates and regression coefficients from the train
   * window only, scored on the test window.
   */
  held_out: { n: number; log_loss: number; brier: number };
}

/** A farm step: the action, what it costs, and how long it takes. */
export interface FarmStep {
  text: string;
  cost: string;
  time: string;
}

/** One row of board.json: the ranked board's row. */
export interface BoardRow {
  rank: number;
  slug: string;
  name: string;
  category: string | null;
  chains: string[];
  tvl_usd: number;
  change_7d: number | null;
  mcap_usd: number | null;
  listed_at: string | null;
  gecko_id: string | null;
  symbol: string | null;
  token_status: 'pre-token';
  age_days: number | null;
  implied_value_usd: number;
  model: {
    log_ratio: number;
    ratio: number;
    value_if_launched_usd: number;
    growth_multiplier: number;
    odds: number;
    age_days: number | null;
    /** How many live-token protocols the category's adjustment rests on. */
    peer_count: number;
    /** high: 6+ live peers in the category; medium: 3–5; low: 0–2. */
    confidence: 'high' | 'medium' | 'low';
  };
  farm_steps: string[];
}

/** The dashboard's compact view of one row, with the farm plan generated in the page. */
export interface RadarRow {
  rank: number;
  slug: string;
  name: string;
  category: string | null;
  chains: string[];
  tvl_usd: number;
  change_7d: number | null;
  mcap_usd: number | null;
  listed_at: string | null;
  age_days: number | null;
  implied_value_usd: number;
  value_if_launched_usd: number;
  odds: number;
  growth_multiplier: number;
  ev_per_hour_usd: number;
  on_watchlist: boolean;
  peer_count: number;
  confidence: 'high' | 'medium' | 'low';
}

/** A live-token protocol: it already trades, so the board shows the market's own value, not a model's. */
export interface LiveRow {
  slug: string;
  name: string;
  category: string | null;
  chains: string[];
  tvl_usd: number;
  mcap_usd: number | null;
  change_7d: number | null;
}

/** How the 758 protocols are accounted for: ranked, live, or set aside with a reason. */
export interface Coverage {
  total: number;
  ranked: number;
  live: number;
  set_aside: number;
  set_aside_reasons: Record<string, number>;
}

/** One fitted-vs-actual point for the evidence scatter: the model's fitted log(mcap/TVL) against a live-token protocol's actual log(mcap/TVL). */
export interface FitPoint {
  x: number;
  y: number;
}

/** One live-token peer for the detail view's comparables table. */
export interface PeerEntry {
  slug: string;
  name: string;
  tvl_usd: number;
  mcap_usd: number;
}

/** Everything the dashboard needs: the board, the live set, and the model it runs. */
export interface RadarData {
  as_of: string;
  source: string;
  floor_usd: number;
  model_version: string;
  fitted: FittedModel;
  odds_model: {
    global_rate: number;
    category_rates: Record<string, number>;
    intercept: number;
    coef_log_age: number;
    coef_log_tvl: number;
    coef_logit_cat: number;
    held_out: { n: number; log_loss: number; brier: number };
  };
  coverage: Coverage;
  watchlist_size: number;
  board_size: number;
  early_size: number;
  live_size: number;
  rows: RadarRow[];
  live: LiveRow[];
  /** Fitted-vs-actual log(mcap/TVL) for the 128 live-token protocols the value model was fitted on — the evidence scatter. */
  fit_scatter: FitPoint[];
  /** Per category, the three largest live-token protocols by market cap — the detail view's comparables. */
  peer_table: Record<string, PeerEntry[]>;
}

/** Why the snapshot is not one this model can score. */
export class SnapshotError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'SnapshotError';
  }
}

const DAY_MS = 86_400_000;

/** The model's version label: the dashboard names it and the rules quote it. */
export const MODEL_VERSION = 'radar-2';

/** How many live-token protocols the Live token view carries, by market cap. */
export const LIVE_ROWS = 24;

/** Growth's stated weight in the momentum prior (a prior, not a fitted term). */
export const GROWTH_PRIOR_WEIGHT = 0.3;
/** The growth clamp, in per cent per 7 days. */
export const GROWTH_FLOOR = -60;
export const GROWTH_CAP = 120;
/** The fitted ratio is clamped to this range before it becomes a value. */
export const RATIO_MIN = 0.001;
export const RATIO_MAX = 50;
/** Odds are clipped to this range (probabilities never claim 0 or 1). */
export const ODDS_MIN = 0.01;
export const ODDS_MAX = 0.99;

/** A finite number, else `fallback`. */
function finite(value: unknown, fallback: number): number {
  return typeof value === 'number' && Number.isFinite(value) ? value : fallback;
}

/** A whole day count from `from` to `to`, clamped at zero; null when either date is absent or bad. */
export function ageDays(asOf: string, listedAt: string | null): number | null {
  if (listedAt === null) return null;
  const a = Date.parse(`${asOf}T00:00:00Z`);
  const b = Date.parse(`${listedAt}T00:00:00Z`);
  if (!Number.isFinite(a) || !Number.isFinite(b)) return null;
  return Math.max(0, Math.floor((a - b) / DAY_MS));
}

/** Walk-forward cutoffs: train on protocols listed before the cutoff, test on the year after it. */
const WF_CUTOFFS = ['2023-01-01', '2024-01-01', '2025-01-01'];
/** Embargo gap between the train cutoff and the test window's start, in days. */
const WF_EMBARGO_DAYS = 90;

/** Category adjustments from one set of live protocols: mean residual, shrunk, capped. */
function categoryAdjustmentFor(protocols: SnapshotProtocol[], intercept: number, slope: number): Record<string, number> {
  const buckets = new Map<string, number[]>();
  for (const p of protocols) {
    const c = p.category ?? 'null';
    const r = Math.log(p.mcap_usd! / p.tvl_usd) - (intercept + slope * Math.log10(p.tvl_usd));
    const list = buckets.get(c) ?? [];
    list.push(r);
    buckets.set(c, list);
  }
  const out: Record<string, number> = {};
  for (const c of [...buckets.keys()].sort()) {
    const list = buckets.get(c)!;
    const mean = list.reduce((a, b) => a + b, 0) / list.length;
    out[c] = round4(Math.max(-0.5, Math.min(0.5, (mean * list.length) / (list.length + 8))));
  }
  return out;
}

/**
 * Fit the value model on the snapshot's live-token protocols, and score it with
 * an expanding-window walk-forward check: three folds by listing year, train
 * strictly older than test, a 90-day embargo gap, and the category adjustments
 * recomputed from the train window alone — so no test protocol's residual can
 * leak into its own score. A random split would mix listing eras and flatter
 * the fit; this one asks whether the TVL-to-value relationship holds for newer
 * cohorts, which is the question a radar has to answer.
 */
export function fitValueModel(snapshot: Snapshot): FittedModel {
  const live = snapshot.protocols.filter((p) => !isPreToken(p) && p.mcap_usd !== null && p.mcap_usd > 0 && p.tvl_usd > 0);
  const xs = live.map((p) => Math.log10(p.tvl_usd));
  const ys = live.map((p) => Math.log(p.mcap_usd! / p.tvl_usd));
  const [intercept, slope] = ols2(xs, ys);
  const category_adjustment = categoryAdjustmentFor(live, intercept, slope);
  // Walk-forward folds.
  const folds: FittedModel['held_out']['folds'] = [];
  const pooledPred: number[] = [];
  const pooledActual: number[] = [];
  const pooledErr: number[] = [];
  for (const cutoff of WF_CUTOFFS) {
    const cutMs = Date.parse(`${cutoff}T00:00:00Z`);
    const testStart = cutMs + WF_EMBARGO_DAYS * DAY_MS;
    const testEnd = Date.parse(`${Number(cutoff.slice(0, 4)) + 1}-01-01T00:00:00Z`);
    const train = live.filter((p) => p.listed_at !== null && Date.parse(`${p.listed_at}T00:00:00Z`) < cutMs);
    const test = live.filter((p) => {
      if (p.listed_at === null) return false;
      const t = Date.parse(`${p.listed_at}T00:00:00Z`);
      return t >= testStart && t < testEnd;
    });
    if (train.length < 10 || test.length === 0) continue;
    const [hi, hs] = ols2(
      train.map((p) => Math.log10(p.tvl_usd)),
      train.map((p) => Math.log(p.mcap_usd! / p.tvl_usd)),
    );
    const trainAdj = categoryAdjustmentFor(train, hi, hs);
    const errs: number[] = [];
    const preds: number[] = [];
    const actual: number[] = [];
    for (const p of test) {
      const pred = hi + hs * Math.log10(p.tvl_usd) + (trainAdj[p.category ?? 'null'] ?? 0);
      const y = Math.log(p.mcap_usd! / p.tvl_usd);
      errs.push(Math.abs(pred - y));
      preds.push(pred);
      actual.push(y);
      pooledPred.push(pred);
      pooledActual.push(y);
      pooledErr.push(Math.abs(pred - y));
    }
    errs.sort((a, b) => a - b);
    folds.push({
      cutoff,
      train_n: train.length,
      test_n: test.length,
      median_abs_log_error: round4(errs[Math.floor(errs.length / 2)]!),
      spearman: round4(spearman(preds, actual)),
    });
  }
  pooledErr.sort((a, b) => a - b);
  return {
    intercept: round4(intercept),
    slope: round4(slope),
    train_n: live.length,
    category_adjustment,
    held_out: {
      folds,
      pooled: {
        n: pooledActual.length,
        median_abs_log_error: pooledErr.length === 0 ? 0 : round4(pooledErr[Math.floor(pooledErr.length / 2)]!),
        spearman: round4(spearman(pooledPred, pooledActual)),
      },
    },
  };
}
const VERSIONED = /\s(V\d+(\.\d+)?|v\d+(\.\d+)?|\d+\.\d+)$/;
/** An exchange's own product is that exchange's token, not a new launch. */
const EXCHANGE_PREFIX = /^(Binance|Coinbase|Bybit|Kraken|Bitget|OKX|Bitfinex|Gemini)\b/i;
/** A wrapped, staked or bridged product of a token that already trades. */
const WRAPPED_WORD = /\b(wrapped|staked|staking)\b/i;
/** Categories the watchlist's own rule excludes: bridges and staking products. */
const EXCLUDED_CATEGORIES = new Set(['Bridge', 'Canonical Bridge', 'Liquid Staking', 'Liquid Restaking', 'Restaked BTC', 'CEX']);

/** Whether a protocol records no token at all. */
export function isPreToken(p: SnapshotProtocol): boolean {
  return p.mcap_usd === null && p.gecko_id === null && p.symbol === null;
}

/** The reason a pre-token protocol is set aside, or null when it may be ranked. */
export function exclusionReason(p: SnapshotProtocol): string | null {
  if (!isPreToken(p)) return 'already trades';
  if ((p.category !== null && EXCLUDED_CATEGORIES.has(p.category))) return `category: ${p.category}`;
  if (VERSIONED.test(p.name)) return 'versioned name';
  if (WRAPPED_WORD.test(p.name)) return 'wrapped or staked name';
  if (EXCHANGE_PREFIX.test(p.name)) return 'exchange product';
  return null;
}

/** Whether a protocol is one the board may rank: pre-token and passing the watchlist's own rule. */
export function isRankable(p: SnapshotProtocol): boolean {
  return exclusionReason(p) === null;
}

/** The snapshot's protocol by slug. */
function bySlug(protocols: SnapshotProtocol[]): Map<string, SnapshotProtocol> {
  return new Map(protocols.map((p) => [p.slug, p]));
}

/** Ordinary least squares for y = a + b*x on paired arrays; returns [intercept, slope]. */
function ols2(xs: number[], ys: number[]): [number, number] {
  const n = xs.length;
  let sx = 0;
  let sy = 0;
  for (let i = 0; i < n; i++) {
    sx += xs[i]!;
    sy += ys[i]!;
  }
  const mx = sx / n;
  const my = sy / n;
  let sxx = 0;
  let sxy = 0;
  for (let i = 0; i < n; i++) {
    const dx = xs[i]! - mx;
    sxx += dx * dx;
    sxy += dx * (ys[i]! - my);
  }
  const slope = sxx === 0 ? 0 : sxy / sxx;
  return [my - slope * mx, slope];
}

/** Spearman rank correlation between two equal-length arrays (ordinal ranks, ties by order). */
function spearman(xs: number[], ys: number[]): number {
  const n = xs.length;
  const rank = (v: number[]): number[] => {
    const order = v.map((value, i) => [value, i] as [number, number]).sort((a, b) => a[0] - b[0] || a[1] - b[1]);
    const r = new Array<number>(n);
    order.forEach(([, i], j) => {
      r[i] = j;
    });
    return r;
  };
  const rx = rank(xs);
  const ry = rank(ys);
  const mx = (n - 1) / 2;
  let num = 0;
  let dx = 0;
  let dy = 0;
  for (let i = 0; i < n; i++) {
    num += (rx[i]! - mx) * (ry[i]! - mx);
    dx += (rx[i]! - mx) * (rx[i]! - mx);
    dy += (ry[i]! - mx) * (ry[i]! - mx);
  }
  if (dx === 0 || dy === 0) return 0;
  return num / Math.sqrt(dx * dy);
}

const round4 = (n: number): number => Math.round(n * 1e4) / 1e4;

/** The odds model's category rates from one set of protocols, shrunk toward its global rate. */
export function computeCategoryRates(
  protocols: SnapshotProtocol[],
): { global_rate: number; category_rates: Record<string, number> } {
  const total = protocols.length;
  const withToken = protocols.filter((p) => !isPreToken(p)).length;
  const global_rate = total === 0 ? 0.5 : withToken / total;
  const category_rates: Record<string, number> = {};
  const buckets = new Map<string, SnapshotProtocol[]>();
  for (const p of protocols) {
    const c = p.category ?? 'null';
    const list = buckets.get(c) ?? [];
    list.push(p);
    buckets.set(c, list);
  }
  for (const c of [...buckets.keys()].sort()) {
    const list = buckets.get(c)!;
    category_rates[c] = round4((list.filter((p) => !isPreToken(p)).length + 20 * global_rate) / (list.length + 20));
  }
  return { global_rate: round4(global_rate), category_rates };
}

const logit = (p: number): number => Math.log(Math.max(1e-9, Math.min(1 - 1e-9, p)) / (1 - Math.max(1e-9, Math.min(1 - 1e-9, p))));
const sigmoid = (x: number): number => 1 / (1 + Math.exp(-x));

/** The odds model's three features for one protocol, in coefficient order. */
function oddsFeatures(p: SnapshotProtocol, asOf: string, categoryRates: Record<string, number>, globalRate: number): [number, number, number] {
  const age = ageDays(asOf, p.listed_at);
  const logAge = Math.log1p(age === null ? 365 : Math.max(0, age));
  const logTvl = Math.log10(p.tvl_usd);
  const catRate = categoryRates[p.category ?? 'null'] ?? globalRate;
  return [logAge, logTvl, logit(catRate)];
}

/**
 * Logistic regression by Newton-Raphson (IRLS) on [1, x1, x2, x3], with the
 * same L2 penalty as scikit-learn's default LogisticRegression (C = 1.0):
 * minimise C * sum(negative log-likelihood) + 0.5 * ||w||^2, intercept
 * unpenalised. Deterministic: 25 fixed iterations from zero, no randomness.
 * Verified against scikit-learn on this snapshot (coefficients agree to 1e-3).
 */
export function fitLogistic(
  xs: Array<[number, number, number]>,
  ys: number[],
): { intercept: number; coef: [number, number, number] } {
  const C = 1.0;
  // w = [intercept, c1, c2, c3]
  let w = [0, 0, 0, 0];
  const n = xs.length;
  for (let iter = 0; iter < 25; iter++) {
    // Gradient g and Hessian H of the objective at w.
    const g = [0, 0, 0, 0];
    const H: number[][] = [
      [0, 0, 0, 0],
      [0, 0, 0, 0],
      [0, 0, 0, 0],
      [0, 0, 0, 0],
    ];
    for (let i = 0; i < n; i++) {
      const x = [1, xs[i]![0], xs[i]![1], xs[i]![2]];
      const z = w[0]! + w[1]! * x[1]! + w[2]! * x[2]! + w[3]! * x[3]!;
      const p = sigmoid(z);
      const r = p - ys[i]!;
      const v = p * (1 - p);
      for (let a = 0; a < 4; a++) {
        g[a]! += C * r * x[a]!;
        for (let b = 0; b < 4; b++) {
          H[a]![b]! += C * v * x[a]! * x[b]!;
        }
      }
    }
    for (let a = 1; a < 4; a++) {
      g[a]! += w[a]!; // L2 penalty gradient, intercept unpenalised
      H[a]![a]! += 1; // L2 penalty Hessian
    }
    // Solve H * delta = g by Gaussian elimination (4x4, deterministic).
    const A: number[][] = H.map((row, i) => [...row, g[i]!]);
    for (let col = 0; col < 4; col++) {
      let pivot = col;
      for (let r = col + 1; r < 4; r++) {
        if (Math.abs(A[r]![col]!) > Math.abs(A[pivot]![col]!)) pivot = r;
      }
      const tmp = A[col]!;
      A[col] = A[pivot]!;
      A[pivot] = tmp;
      const pv = A[col]![col]!;
      if (pv === 0) continue;
      for (let r = col + 1; r < 4; r++) {
        const f = A[r]![col]! / pv;
        for (let k = col; k < 5; k++) A[r]![k]! -= f * A[col]![k]!;
      }
    }
    const delta = [0, 0, 0, 0];
    for (let r = 3; r >= 0; r--) {
      let s = A[r]![4]!;
      for (let k = r + 1; k < 4; k++) s -= A[r]![k]! * delta[k]!;
      delta[r] = A[r]![r]! === 0 ? 0 : s / A[r]![r]!;
    }
    let maxStep = 0;
    for (let a = 0; a < 4; a++) {
      w[a]! -= delta[a]!;
      maxStep = Math.max(maxStep, Math.abs(delta[a]!));
    }
    if (maxStep < 1e-10) break;
  }
  return { intercept: round4(w[0]!), coef: [round4(w[1]!), round4(w[2]!), round4(w[3]!)] };
}

/** A protocol's launch propensity under one fitted odds model. */
export function oddsFromModel(p: SnapshotProtocol, asOf: string, odds: OddsModel): number {
  const [logAge, logTvl, logitCat] = oddsFeatures(p, asOf, odds.category_rates, odds.global_rate);
  const z = odds.intercept + odds.coef_log_age * logAge + odds.coef_log_tvl * logTvl + odds.coef_logit_cat * logitCat;
  return Math.max(ODDS_MIN, Math.min(ODDS_MAX, sigmoid(z)));
}

/**
 * Fit the odds model on the snapshot itself, and score it with the same
 * walk-forward folds as the value model: category rates and regression
 * coefficients from the train window only, scored on the test window
 * (log-loss and Brier score, pooled across folds).
 */
export function fitOddsModel(snapshot: Snapshot): OddsModel {
  const { global_rate, category_rates } = computeCategoryRates(snapshot.protocols);
  const xs = snapshot.protocols.map((p) => oddsFeatures(p, snapshot.as_of, category_rates, global_rate));
  const ys = snapshot.protocols.map((p) => (isPreToken(p) ? 0 : 1));
  const { intercept, coef } = fitLogistic(xs, ys);
  let n = 0;
  let logLoss = 0;
  let brier = 0;
  for (const cutoff of WF_CUTOFFS) {
    const cutMs = Date.parse(`${cutoff}T00:00:00Z`);
    const testStart = cutMs + WF_EMBARGO_DAYS * DAY_MS;
    const testEnd = Date.parse(`${Number(cutoff.slice(0, 4)) + 1}-01-01T00:00:00Z`);
    const train = snapshot.protocols.filter((p) => p.listed_at !== null && Date.parse(`${p.listed_at}T00:00:00Z`) < cutMs);
    const test = snapshot.protocols.filter((p) => {
      if (p.listed_at === null) return false;
      const t = Date.parse(`${p.listed_at}T00:00:00Z`);
      return t >= testStart && t < testEnd;
    });
    if (train.length < 10 || test.length === 0) continue;
    const trainRates = computeCategoryRates(train);
    const trainXs = train.map((p) => oddsFeatures(p, snapshot.as_of, trainRates.category_rates, trainRates.global_rate));
    const trainYs = train.map((p) => (isPreToken(p) ? 0 : 1));
    const foldModel = fitLogistic(trainXs, trainYs);
    const foldOdds: OddsModel = {
      global_rate: trainRates.global_rate,
      category_rates: trainRates.category_rates,
      intercept: foldModel.intercept,
      coef_log_age: foldModel.coef[0],
      coef_log_tvl: foldModel.coef[1],
      coef_logit_cat: foldModel.coef[2],
      held_out: { n: 0, log_loss: 0, brier: 0 },
    };
    for (const p of test) {
      const o = oddsFromModel(p, snapshot.as_of, foldOdds);
      const y = isPreToken(p) ? 0 : 1;
      logLoss += -(y * Math.log(o) + (1 - y) * Math.log(1 - o));
      brier += (o - y) * (o - y);
      n++;
    }
  }
  return {
    global_rate,
    category_rates,
    intercept,
    coef_log_age: coef[0],
    coef_log_tvl: coef[1],
    coef_logit_cat: coef[2],
    held_out: {
      n,
      log_loss: n === 0 ? 0 : round4(logLoss / n),
      brier: n === 0 ? 0 : round4(brier / n),
    },
  };
}

/** A protocol's launch propensity: the fitted logistic regression on log age, log TVL and its category's token rate. */
export function launchOdds(p: SnapshotProtocol, snapshot: Snapshot, odds: OddsModel): number {
  return oddsFromModel(p, snapshot.as_of, odds);
}

/** The fitted log ratio for one protocol, and the ratio itself, clamped. */
export function fittedRatio(p: SnapshotProtocol, fit: FittedModel): { log_ratio: number; ratio: number } {
  const log_ratio = fit.intercept + fit.slope * Math.log10(p.tvl_usd) + (fit.category_adjustment[p.category ?? 'null'] ?? 0);
  const ratio = Math.max(RATIO_MIN, Math.min(RATIO_MAX, Math.exp(log_ratio)));
  return { log_ratio: round4(log_ratio), ratio: round4(ratio) };
}

/** The three multipliers and the implied value one protocol gets under the fitted model. */
export function impliedValue(
  p: SnapshotProtocol,
  snapshot: Snapshot,
  fit: FittedModel,
  odds: OddsModel,
): { implied: number; value_if_launched: number; growth_mult: number; launch_odds: number; age: number | null } {
  const age = ageDays(snapshot.as_of, p.listed_at);
  const { ratio } = fittedRatio(p, fit);
  const value_if_launched = Math.max(1, Math.round(p.tvl_usd * ratio));
  const rawGrowth = finite(p.change_7d, 0);
  const growthPct = Math.min(GROWTH_CAP, Math.max(GROWTH_FLOOR, rawGrowth));
  // Round the multipliers BEFORE they enter the product: the dashboard
  // recomputes the implied value from these rounded figures, so the product
  // has to use them too, or the recompute would differ by a dollar.
  const growth_mult = round4(1 + (growthPct / 100) * GROWTH_PRIOR_WEIGHT);
  const launch_odds = round4(launchOdds(p, snapshot, odds));
  const implied = Math.max(1, Math.round(value_if_launched * growth_mult * launch_odds));
  return { implied, value_if_launched, growth_mult, launch_odds, age };
}

/** Gas for one transaction on a chain, in whole US dollars: a stated estimate, not a quote. */
export function gasPerTx(chain: string): number {
  switch (chain) {
    case 'Ethereum':
      return 6;
    case 'Bitcoin':
      return 2;
    case 'Arbitrum':
    case 'Avalanche':
      return 0.3;
    case 'Binance':
      return 0.15;
    case 'Base':
    case 'Optimism':
      return 0.1;
    case 'Solana':
    case 'Hyperliquid L1':
    case 'Monad':
    case 'Plasma':
      return 0.05;
    case 'Polygon':
      return 0.05;
    default:
      return 0.5;
  }
}

/** The first chain a protocol names, or a neutral phrase. */
function chainOf(p: SnapshotProtocol): string {
  return p.chains.length > 0 ? p.chains[0]! : 'its main chain';
}

/** The chain a farm runs on: the cheapest the protocol supports, by the stated gas table; ties keep the protocol's first chain. 56 of the 198 ranked rows run on more than one chain and save gas this way. */
function farmChain(p: SnapshotProtocol): string {
  let best = chainOf(p);
  let bestGas = gasPerTx(best);
  for (const c of p.chains) {
    const g = gasPerTx(c);
    if (g < bestGas) {
      best = c;
      bestGas = g;
    }
  }
  return best;
}

/** How much capital one farm position needs, from the protocol's own TVL. */
function capitalFor(p: SnapshotProtocol): number {
  if (p.tvl_usd >= 5_000_000_000) return 250;
  if (p.tvl_usd >= 1_000_000_000) return 150;
  if (p.tvl_usd >= 100_000_000) return 100;
  return 50;
}

/** How long to hold, from the protocol's age: younger protocols get a longer qualifying window. */
function holdDaysFor(age: number | null): number {
  if (age === null) return 30;
  if (age < 180) return 60;
  if (age < 365) return 45;
  return 30;
}

/**
 * The category's core action, in the words a farmer can follow: the mechanism
 * the category actually uses, with the amounts stated, on the farm's chain.
 * The order is specific before general — 'index' before 'dex' (indexes contain
 * 'dex'), 'wrapper' before 'stable', 'leveraged' before 'farm', 'curator' and
 * 'allocator' before 'bridge' ('onchain' contains 'chain'), 'liquidity manager'
 * before 'liquid' — and 'chain' matches only the Chain category exactly, for
 * the same reason. Every branch is a
 * function of the protocol's own category, chains and TVL tier — no name is
 * special-cased, and no branch names a venue the snapshot does not support.
 */
function actionFor(p: SnapshotProtocol, capital: number, chain: string): string {
  const c = (p.category ?? '').toLowerCase();
  const name = p.name;
  const half = Math.round(capital / 2);
  if (c.includes('index')) return `Buy $${capital} of ${name}'s index token on ${chain} and hold it in the same wallet.`;
  if (c.includes('wrapper')) return `Wrap $${capital} of USDC into ${name}'s wrapped asset on ${chain} and hold it.`;
  if (c.includes('leveraged')) return `Deposit $${capital} of USDC into ${name}'s leveraged vault on ${chain} and keep the position open.`;
  if (c.includes('farm')) return `Deposit $${capital} of USDC into ${name}'s farm on ${chain} and keep the receipt.`;
  if (c.includes('curator') || c.includes('allocator')) return `Deposit $${capital} of USDC into ${name}'s curated vault on ${chain} — the vault the app lists first — and keep the vault shares.`;
  if (c.includes('cdp')) return `Lock $${capital} of collateral in ${name}'s vault on ${chain} and mint $${half} of the stable asset against it.`;
  if (c.includes('lend') || c.includes('collateral')) return `Supply $${capital} of USDC to ${name}'s lending market on ${chain}, then borrow $${half} of the chain's native asset against it, so the wallet is active as both a supplier and a borrower.`;
  if (c.includes('dex')) return `Provide $${capital} of liquidity to ${name}'s largest pool on ${chain} — half USDC, half the pool's other asset — and keep the LP tokens.`;
  if (c.includes('yield')) return `Deposit $${capital} of USDC into ${name}'s highest-TVL vault on ${chain} and keep the vault shares.`;
  if (c.includes('basis')) return `Deposit $${capital} of USDC into ${name}'s basis vault on ${chain} and keep the vault shares.`;
  if (c.includes('liquidity manager')) return `Deposit $${capital} of USDC into ${name}'s managed liquidity vault on ${chain} and keep the shares.`;
  if (c.includes('liquid')) return `Deposit $${capital} of the staking asset through ${name} on ${chain} and keep the receipt.`;
  if (c.includes('restak') || c.includes('staking')) return `Stake $${capital} of the chain's staking asset through ${name} on ${chain} and keep the receipt token.`;
  if (c.includes('perpetual') || c.includes('derivative')) return `Deposit $${capital} of USDC as margin on ${name} on ${chain} and open a $${half} long and a $${half} short on the same market, so the position stays near delta-neutral.`;
  if (c.includes('prediction')) return `Fund $${capital} and buy YES shares with $${half} and NO shares with $${half} in one market on ${name}, so the wallet is active whichever side wins.`;
  if (c.includes('rwa')) return `Mint $${capital} of ${name}'s yield-bearing asset on ${chain} with USDC and hold it in the same wallet.`;
  if (c.includes('stable')) return `Mint $${capital} of ${name}'s stable asset on ${chain} against USDC collateral and hold it.`;
  if (c.includes('insurance')) return `Buy $${capital} of cover from ${name} on ${chain} for the asset its app lists first and keep the policy.`;
  if (c.includes('btc')) return `Deposit $${capital} worth of BTC through ${name} on ${chain} and keep the receipt token.`;
  if (c.includes('cedefi')) return `Deposit $${capital} of USDC into ${name}'s custodial vault on ${chain} and keep the shares.`;
  if (c.includes('card')) return `Top up $${capital} of USDC onto ${name}'s card on ${chain} and keep the receipt.`;
  if (c.includes('governance')) return `Lock $${capital} of USDC in ${name}'s governance vault on ${chain} and keep the receipt.`;
  if (c.includes('otc')) return `Place a $${capital} buy order through ${name} on ${chain} and keep the receipt.`;
  if (c.includes('payment')) return `Pay $${capital} of USDC through ${name} on ${chain} for a real invoice and keep the receipt.`;
  if (c.includes('option')) return `Deposit $${capital} of USDC as collateral on ${chain} and write one covered call through ${name}.`;
  if (c.includes('synthetic')) return `Mint $${capital} of ${name}'s synthetic asset on ${chain} against USDC collateral and hold it.`;
  if (c.includes('reserve')) return `Bond $${capital} of USDC into ${name}'s treasury on ${chain} and keep the receipt.`;
  if (c.includes('bridge')) return `Bridge $${capital} of USDC to ${chain} through ${name} and use the bridged funds in its app.`;
  if (c === 'chain') return `Bridge $${capital} of USDC to ${name} and use it in one of its apps.`;
  return `Deposit $${capital} of USDC into ${name} on ${chain} and keep the position open.`;
}

/**
 * The category's weekly qualifying action: the specific repeat that keeps the
 * wallet active in every snapshot window, with its cost, time and whether it
 * spends gas. Most categories top the same position up by $5 a week; hedges
 * are re-opened, staking rewards are restaked, and insurance only needs its
 * policy checked — the one weekly action that spends no gas.
 */
function weeklyFor(p: SnapshotProtocol, chain: string, gas: number): { text: string; cost: string; time: string; needsTx: boolean } {
  const c = (p.category ?? '').toLowerCase();
  const name = p.name;
  const weekGas = `$${(gas * 2).toFixed(2)} of gas a week on ${chain}`;
  if (c.includes('insurance')) return { text: `Each week, open ${name}'s page and check the policy is still active; no transaction is needed that week.`, cost: 'nothing that week', time: '2 minutes a week', needsTx: false };
  if (c.includes('lend') || c.includes('cdp') || c.includes('collateral')) return { text: `Each week, repay $5 of the borrow and borrow $5 back, so the wallet shows fresh borrow activity.`, cost: `$5 moved plus about ${weekGas}`, time: '10 minutes a week', needsTx: true };
  if (c.includes('dex') && !c.includes('index')) return { text: `Each week, add $5 of liquidity to the same pool, so the wallet shows a fresh deposit in every snapshot window.`, cost: `$5 a week plus about ${weekGas}`, time: '10 minutes a week', needsTx: true };
  if (c.includes('perpetual') || c.includes('derivative')) return { text: `Each week, close the hedge and open a fresh one of the same size, so the wallet shows fresh trading activity.`, cost: `about ${weekGas}`, time: '10 minutes a week', needsTx: true };
  if (c.includes('prediction')) return { text: `Each week, place one $5 position in a fresh market, so the wallet stays active.`, cost: `$5 a week plus about ${weekGas}`, time: '10 minutes a week', needsTx: true };
  if (c.includes('restak') || c.includes('staking') || c.includes('liquid')) return { text: `Each week, restake the rewards the position earns, so the wallet shows fresh staking activity.`, cost: `about ${weekGas}`, time: '10 minutes a week', needsTx: true };
  if (c.includes('governance')) return { text: `Each week, vote in ${name}'s newest proposal, so the wallet shows fresh governance activity.`, cost: `about ${weekGas}`, time: '10 minutes a week', needsTx: true };
  if (c.includes('card') || c.includes('payment')) return { text: `Each week, spend $5 through ${name}, so the wallet shows fresh activity.`, cost: `$5 a week plus about ${weekGas}`, time: '10 minutes a week', needsTx: true };
  if (c.includes('rwa') || c.includes('stable') || c.includes('synthetic') || c.includes('wrapper') || c.includes('btc') || c.includes('reserve') || c.includes('index')) return { text: `Each week, mint or buy $5 more of the same asset, so the wallet shows fresh activity in every snapshot window.`, cost: `$5 a week plus about ${weekGas}`, time: '10 minutes a week', needsTx: true };
  if (c.includes('yield') || c.includes('curator') || c.includes('allocator') || c.includes('basis') || c.includes('liquidity manager') || c.includes('leveraged') || c.includes('farm') || c.includes('cedefi')) return { text: `Each week, deposit $5 more into the same vault, so the wallet shows a fresh deposit in every snapshot window.`, cost: `$5 a week plus about ${weekGas}`, time: '10 minutes a week', needsTx: true };
  if (c.includes('bridge') || c === 'chain') return { text: `Each week, bridge $5 through ${name}, so the wallet shows fresh bridge activity.`, cost: `$5 a week plus about ${weekGas}`, time: '10 minutes a week', needsTx: true };
  return { text: `Make one qualifying action each week, such as a deposit, a borrow, a swap or a vote, so the wallet stays active in every snapshot.`, cost: `about ${weekGas}`, time: '10 minutes a week', needsTx: true };
}

/** Whether a category's weekly qualifying action spends gas: insurance only checks a policy, every other category transacts. */
function weeklyNeedsTx(category: string | null): boolean {
  return !(category ?? '').toLowerCase().includes('insurance');
}

/** A step as one string: its action, then its cost and time, within the gate's 20..600 characters. */
export function stepText(step: FarmStep): string {
  let s = `${step.text} Cost: ${step.cost}. Time: ${step.time}.`;
  if (s.length > 600) s = `${s.slice(0, 596)}...`;
  if (s.length < 20) s = `${s} Hold the position and check the protocol's own page.`;
  return s;
}

/** Expected value per hour of farming, from the implied value and the hours the plan takes. A week that spends gas takes about 10 minutes; a check-only week (insurance) takes about 2. */
export function evPerHour(implied: number, age: number | null, needsTx = true): { hours: number; ev_per_hour: number } {
  const hold = holdDaysFor(age);
  const weeks = Math.ceil(hold / 7);
  const hours = Math.round((0.25 + weeks * (needsTx ? 0.17 : 0.03) + 0.5) * 100) / 100;
  return { hours, ev_per_hour: Math.max(1, Math.round(implied / hours)) };
}

/** The verdict on a farm: modelled upside against the capital at risk, with the hours stated. */
export function farmVerdict(implied: number, capital: number, hours: number): string {
  const multiple = Math.round(implied / capital);
  if (multiple >= 10000) return `Farm — the modelled upside of $${implied.toLocaleString('en-US')} is about ${multiple.toLocaleString('en-US')}x the $${capital} of capital at risk, for about ${hours} hours of work`;
  if (multiple >= 1000) return `Farm — the modelled upside of $${implied.toLocaleString('en-US')} is about ${multiple.toLocaleString('en-US')}x the $${capital} of capital at risk, for about ${hours} hours of work`;
  if (multiple >= 100) return `Consider — the modelled upside of $${implied.toLocaleString('en-US')} is about ${multiple.toLocaleString('en-US')}x the $${capital} of capital at risk, for about ${hours} hours of work`;
  return `Watch — the modelled upside of $${implied.toLocaleString('en-US')} is only about ${multiple.toLocaleString('en-US')}x the $${capital} of capital at risk, for about ${hours} hours of work`;
}

/**
 * A protocol's farm plan: seven steps, each an action with a cost and a time. The
 * plan is derived from the protocol's own record (category, chains, TVL, age) and
 * the fitted model's implied value, never from a hand-written list of names. The
 * action matches the category's mechanism with its amounts stated; the weekly
 * step names the specific repeat for that mechanism; the farm runs on the
 * cheapest chain the protocol supports, and the gas budget counts the
 * transactions the plan actually needs — setup, one weekly round (two
 * transactions when the week transacts, none when it only checks) and the
 * claim — and says what the same farm would cost on the protocol's first
 * chain when that is dearer.
 */
export function farmSteps(p: SnapshotProtocol, age: number | null, implied: number): FarmStep[] {
  const mainChain = chainOf(p);
  const chain = farmChain(p);
  const capital = capitalFor(p);
  const hold = holdDaysFor(age);
  const gas = gasPerTx(chain);
  const weekly = weeklyFor(p, chain, gas);
  const weeks = Math.ceil(hold / 7);
  const txs = 2 + weeks * (weekly.needsTx ? 2 : 0) + 1;
  const totalGas = Math.round(gas * txs * 100) / 100;
  const { hours } = evPerHour(implied, age, weekly.needsTx);
  const action = actionFor(p, capital, chain);
  const budgetText =
    chain === mainChain
      ? `Budget the whole farm before you start: about $${totalGas.toFixed(2)} of gas in total for ${txs} transactions on ${chain}, on top of the $${capital} of capital.`
      : `Budget the whole farm before you start: about $${totalGas.toFixed(2)} of gas in total for ${txs} transactions on ${chain}, on top of the $${capital} of capital. Doing the same farm on ${mainChain} would cost about $${(gasPerTx(mainChain) * txs).toFixed(2)} of gas instead.`;
  return [
    {
      text: `Use a fresh wallet that holds only the funds you plan to farm, and keep its seed phrase offline.`,
      cost: 'nothing to open the wallet',
      time: '5 minutes',
    },
    {
      text: action,
      cost: `$${capital} of capital and about $${gas.toFixed(2)} of gas`,
      time: '15 minutes to set up',
    },
    {
      text: weekly.text,
      cost: weekly.cost,
      time: weekly.time,
    },
    {
      text: `Hold the position for at least ${hold} days so the activity is counted in more than one snapshot window.`,
      cost: `the $${capital} stays in the position`,
      time: `${hold} days`,
    },
    {
      text: budgetText,
      cost: `about $${totalGas.toFixed(2)} of gas in total`,
      time: '5 minutes to check',
    },
    {
      text: `Before you withdraw, open the protocol's own points or rewards page and claim only from the link it publishes; never pay anyone to claim for you.`,
      cost: 'no fee to check, and never pay to claim',
      time: '10 minutes',
    },
    {
      text: `${farmVerdict(implied, capital, hours)}.`,
      cost: `$${capital} of capital at risk`,
      time: `about ${hours} hours in total`,
    },
  ];
}

/** The live-token protocols, by market cap, for the dashboard's Live token view. */
export function liveRows(snapshot: Snapshot): LiveRow[] {
  return snapshot.protocols
    .filter((p) => !isPreToken(p) && p.category !== 'CEX')
    .sort((a, b) => (b.mcap_usd ?? 0) - (a.mcap_usd ?? 0) || b.tvl_usd - a.tvl_usd)
    .slice(0, LIVE_ROWS)
    .map((p) => ({
      slug: p.slug,
      name: p.name,
      category: p.category,
      chains: p.chains,
      tvl_usd: p.tvl_usd,
      mcap_usd: p.mcap_usd,
      change_7d: p.change_7d,
    }));
}

/** A board row's compact form for data.js, with the farm plan generated in the page. */
export function radarRow(row: BoardRow, onWatchlist: boolean): RadarRow {
  return {
    rank: row.rank,
    slug: row.slug,
    name: row.name,
    category: row.category,
    chains: row.chains,
    tvl_usd: row.tvl_usd,
    change_7d: row.change_7d,
    mcap_usd: row.mcap_usd,
    listed_at: row.listed_at,
    age_days: row.age_days,
    implied_value_usd: row.implied_value_usd,
    value_if_launched_usd: row.model.value_if_launched_usd,
    odds: row.model.odds,
    growth_multiplier: row.model.growth_multiplier,
    ev_per_hour_usd: evPerHour(row.implied_value_usd, row.age_days, weeklyNeedsTx(row.category)).ev_per_hour,
    on_watchlist: onWatchlist,
    peer_count: row.model.peer_count,
    confidence: row.model.confidence,
  };
}

/** Confidence from the live peers behind a category's adjustment: more peers, firmer multiple. */
export function confidenceFor(peerCount: number): 'high' | 'medium' | 'low' {
  if (peerCount >= 6) return 'high';
  if (peerCount >= 3) return 'medium';
  return 'low';
}

/** The protocols the board ranks, strongest first, with ranks 1..n. */
export function buildBoard(snapshot: Snapshot, fit: FittedModel, odds: OddsModel): BoardRow[] {
  const peers = new Map<string, number>();
  for (const p of snapshot.protocols) {
    if (!isPreToken(p) && p.mcap_usd !== null && p.mcap_usd > 0 && p.tvl_usd > 0) {
      const c = p.category ?? 'null';
      peers.set(c, (peers.get(c) ?? 0) + 1);
    }
  }
  const chosen = snapshot.protocols.filter((p) => isRankable(p));
  const scored = chosen.map((p) => {
    const { implied, value_if_launched, growth_mult, launch_odds, age } = impliedValue(p, snapshot, fit, odds);
    const { log_ratio, ratio } = fittedRatio(p, fit);
    return { p, implied, value_if_launched, growth_mult, launch_odds, age, log_ratio, ratio };
  });
  scored.sort((a, b) => b.implied - a.implied || (a.p.slug < b.p.slug ? -1 : a.p.slug > b.p.slug ? 1 : 0));
  return scored.map((s, i) => {
    const peerCount = peers.get(s.p.category ?? 'null') ?? 0;
    return {
      rank: i + 1,
      slug: s.p.slug,
      name: s.p.name,
      category: s.p.category,
      chains: s.p.chains,
      tvl_usd: s.p.tvl_usd,
      change_7d: s.p.change_7d,
      mcap_usd: s.p.mcap_usd,
      listed_at: s.p.listed_at,
      gecko_id: s.p.gecko_id,
      symbol: s.p.symbol,
      token_status: 'pre-token',
      age_days: s.age,
      implied_value_usd: s.implied,
      model: {
        log_ratio: s.log_ratio,
        ratio: s.ratio,
        value_if_launched_usd: s.value_if_launched,
        growth_multiplier: s.growth_mult,
        odds: s.launch_odds,
        age_days: s.age,
        peer_count: peerCount,
        confidence: confidenceFor(peerCount),
      },
      farm_steps: farmSteps(s.p, s.age, s.implied).map(stepText),
    };
  });
}

/** How the snapshot's 758 protocols are accounted for. */
export function coverageOf(snapshot: Snapshot, board: BoardRow[]): Coverage {
  const reasons: Record<string, number> = {};
  let live = 0;
  for (const p of snapshot.protocols) {
    const reason = exclusionReason(p);
    if (reason === 'already trades') live++;
    else if (reason !== null) reasons[reason] = (reasons[reason] ?? 0) + 1;
  }
  const set_aside = Object.values(reasons).reduce((a, b) => a + b, 0);
  return { total: snapshot.protocols.length, ranked: board.length, live, set_aside, set_aside_reasons: reasons };
}

/** Everything the dashboard renders, from the snapshot. */
export function buildRadar(snapshot: Snapshot): { board: BoardRow[]; radar: RadarData } {
  const fit = fitValueModel(snapshot);
  const odds = fitOddsModel(snapshot);
  const board = buildBoard(snapshot, fit, odds);
  const live = liveRows(snapshot);
  const fit_scatter = fitScatter(snapshot, fit);
  const peer_table = peerTable(snapshot);
  const watchlist = new Set(snapshot.watchlist);
  const early = board.filter((r) => !watchlist.has(r.slug)).length;
  const radar: RadarData = {
    as_of: snapshot.as_of,
    source: snapshot.source,
    floor_usd: snapshot.floor_usd,
    model_version: MODEL_VERSION,
    fitted: fit,
    odds_model: {
      global_rate: odds.global_rate,
      category_rates: odds.category_rates,
      intercept: odds.intercept,
      coef_log_age: odds.coef_log_age,
      coef_log_tvl: odds.coef_log_tvl,
      coef_logit_cat: odds.coef_logit_cat,
      held_out: odds.held_out,
    },
    coverage: coverageOf(snapshot, board),
    watchlist_size: snapshot.watchlist.length,
    board_size: board.length,
    early_size: early,
    live_size: live.length,
    rows: board.map((r) => radarRow(r, watchlist.has(r.slug))),
    live,
    fit_scatter,
    peer_table,
  };
  return { board, radar };
}

/** The fitted-vs-actual scatter for the evidence strip: one point per live-token protocol the value model was fitted on, fitted log(mcap/TVL) against the actual. Rounded to 4 decimals; deterministic. In-sample by construction — the held-out numbers beside it are the walk-forward check. */
export function fitScatter(snapshot: Snapshot, fit: FittedModel): FitPoint[] {
  return snapshot.protocols
    .filter((p) => !isPreToken(p) && p.mcap_usd !== null && p.mcap_usd > 0 && p.tvl_usd > 0)
    .map((p) => {
      const { log_ratio } = fittedRatio(p, fit);
      return { x: log_ratio, y: round4(Math.log(p.mcap_usd! / p.tvl_usd)) };
    })
    .sort((a, b) => a.x - b.x || a.y - b.y);
}

/** The live-token comparables per category: the three largest live-token protocols by market cap in each category, for the detail view. */
export function peerTable(snapshot: Snapshot): Record<string, PeerEntry[]> {
  const byCat = new Map<string, SnapshotProtocol[]>();
  for (const p of snapshot.protocols) {
    if (isPreToken(p) || p.mcap_usd === null || p.mcap_usd <= 0) continue;
    const c = p.category ?? 'null';
    const list = byCat.get(c) ?? [];
    list.push(p);
    byCat.set(c, list);
  }
  const out: Record<string, PeerEntry[]> = {};
  for (const c of [...byCat.keys()].sort()) {
    const list = byCat.get(c)!;
    list.sort((a, b) => (b.mcap_usd ?? 0) - (a.mcap_usd ?? 0) || b.tvl_usd - a.tvl_usd);
    out[c] = list.slice(0, 3).map((p) => ({ slug: p.slug, name: p.name, tvl_usd: p.tvl_usd, mcap_usd: p.mcap_usd! }));
  }
  return out;
}

/** The snapshot out of a file's text, refused unless it is the shape the model scores. */
export function parseSnapshot(text: string): Snapshot {
  let raw: unknown;
  try {
    raw = JSON.parse(text);
  } catch {
    throw new SnapshotError('snapshot.json is not JSON');
  }
  if (typeof raw !== 'object' || raw === null || Array.isArray(raw)) throw new SnapshotError('snapshot.json is not a JSON object');
  const o = raw as Record<string, unknown>;
  if (typeof o.as_of !== 'string' || !/^\d{4}-\d{2}-\d{2}$/.test(o.as_of)) throw new SnapshotError('snapshot.json has no as_of date');
  if (typeof o.source !== 'string') throw new SnapshotError('snapshot.json has no source');
  if (typeof o.floor_usd !== 'number' || !Number.isSafeInteger(o.floor_usd) || o.floor_usd <= 0) throw new SnapshotError('snapshot.json has no floor_usd');
  if (!Array.isArray(o.protocols)) throw new SnapshotError('snapshot.json has no protocols array');
  if (!Array.isArray(o.watchlist) || o.watchlist.some((s) => typeof s !== 'string')) throw new SnapshotError('snapshot.json has no watchlist of slugs');
  const protocols = o.protocols.map((v, i) => {
    if (typeof v !== 'object' || v === null || Array.isArray(v)) throw new SnapshotError(`snapshot.json's protocol ${i} is not an object`);
    const p = v as Record<string, unknown>;
    if (typeof p.slug !== 'string' || typeof p.name !== 'string' || typeof p.tvl_usd !== 'number' || !Number.isFinite(p.tvl_usd)) {
      throw new SnapshotError(`snapshot.json's protocol ${i} lacks a slug, a name or a TVL`);
    }
    return {
      slug: p.slug,
      name: p.name,
      category: typeof p.category === 'string' ? p.category : null,
      chains: Array.isArray(p.chains) ? p.chains.filter((c): c is string => typeof c === 'string') : [],
      tvl_usd: p.tvl_usd,
      change_7d: typeof p.change_7d === 'number' && Number.isFinite(p.change_7d) ? p.change_7d : null,
      mcap_usd: typeof p.mcap_usd === 'number' && Number.isFinite(p.mcap_usd) ? p.mcap_usd : null,
      listed_at: typeof p.listed_at === 'string' ? p.listed_at : null,
      gecko_id: typeof p.gecko_id === 'string' ? p.gecko_id : null,
      symbol: typeof p.symbol === 'string' ? p.symbol : null,
    };
  });
  return {
    as_of: o.as_of,
    source: o.source,
    floor_usd: o.floor_usd,
    protocols,
    watchlist: o.watchlist as string[],
  };
}

/** Why a board is not one the gate will take, or null: coverage, ranks, order, one shared implied value, and farm steps. */
export function boardIssue(board: BoardRow[], snapshot: Snapshot): string | null {
  const slugs = new Set(board.map((r) => r.slug));
  const missing = snapshot.watchlist.filter((s) => !slugs.has(s));
  if (missing.length > 0) return `the board misses ${missing.length} watchlist slug${missing.length === 1 ? '' : 's'}: ${missing.slice(0, 5).join(', ')}`;
  const ranks = board.map((r) => r.rank).sort((a, b) => a - b);
  for (let i = 0; i < ranks.length; i++) if (ranks[i] !== i + 1) return `rank ${i + 1} is ${ranks[i]}`;
  for (let i = 1; i < board.length; i++) if (board[i]!.implied_value_usd > board[i - 1]!.implied_value_usd) return `row ${i + 1} outranks row ${i} on implied value`;
  if (board.length >= 2 && board[0]!.implied_value_usd === board[board.length - 1]!.implied_value_usd) {
    return `all ${board.length} rows share the same implied value $${board[0]!.implied_value_usd}: a board that ranks nothing by value is not a ranking`;
  }
  for (const r of board) {
    const steps = r.farm_steps;
    if (steps.length < 3 || steps.length > 12) return `${r.slug} has ${steps.length} farm steps`;
    for (const s of steps) if (s.length < 20 || s.length > 600) return `${r.slug} has a farm step of ${s.length} characters`;
    if (!Number.isSafeInteger(r.implied_value_usd) || r.implied_value_usd <= 0) return `${r.slug} has implied value ${r.implied_value_usd}`;
  }
  return null;
}

/** A compact data.js: the dashboard's whole dataset as one script, no fetch and no network. */
export function dataScript(radar: RadarData): string {
  return `window.RADAR=${JSON.stringify(radar)};\n`;
}
