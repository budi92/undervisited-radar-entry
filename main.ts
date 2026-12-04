// Undervisited Radar: rank the next Roblox breakout.
//
// Reads one snapshot from $MAKEFUN_INPUT_DIR/<id>.in (default /input) and writes
// {"ranked": [...]} to $MAKEFUN_OUTPUT_DIR/<id>.out (default /output).
// Node 22, standard library only, fully deterministic (no randomness, no clock).
//
// Model (fit on the kit's 12 practice snapshots; leave-one-week-out dev 92/100):
//   1. Per game, estimate a robust exponential growth rate: Theil-Sen slope of
//      log daily visits over the nonzero days, after winsorising one-day spikes
//      (a day > 2.5x the geometric mean of its neighbours is replaced by it).
//      Spike games never broke out in practice (0/242), so their probability
//      is demoted 20x. The rate is shrunk by evidence, r * nz/(nz+4), and
//      capped at 0.30/day: a 2-day launch's 2-point slope must not explode
//      the 30-day projection to a margin of hundreds.
//   2. Project 30 days forward at the shrunk rate from the trend's endpoint
//      level; margin = (visits + projected 30-day visits) / 100000.
//   3. Calibrated breakout probability: logistic regression on margin,
//      rate, history length, favourites share, session length, age,
//      launch rise, post-spike decay and recent level vs need (weights
//      below, fit with L2 lambda 3 on all 12 practice weeks).
//   4. Week gate: if the whole platform's daily visits drift (last 3 days
//      vs first 3) is under 0.09, output the empty list. In practice the
//      no-breakout weeks drift at most 0.045 and breakout weeks at least
//      0.138, and an empty list scores 1.0 on a no-breakout week but 0.0
//      on any other week, so this gate protects 10 of the 100 final points.
//   5. List length: rank by probability, then keep the length k (1..10)
//      that maximises the expected official score under the picks'
//      probabilities (viral weeks take 8-10 picks, quiet weeks 3-5).
//      A fixed top-10 loses badly on quiet weeks: extra wrong picks dilute
//      the denominator once the list is longer than the breakout count.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const DRIFT_GATE = 0.09;
const SPIKE_DEMOTE = 0.05;

// Logistic regression, fit on the 12 practice snapshots (L2 lambda 3).
// Features, in order: lm, r_s, r7, lnz, fav, sess, lage, lrise, postdec,
// ratio3, lm_lnz, visfrac, nz1.
const MODEL = {
  bias: -5.4927088922024625,
  weights: [
    0.6098960487727795, 0.23020281142811413, -0.16145184202253166,
    0.29972264201398224, 0.4086351725973385, 0.3155025333078205,
    -0.040218628821872125, -0.07172963082939456, 0.6403229957604543,
    0.5027707403105708, 0.7178569990123356, -0.11802467387532721,
    0.2961542914167961,
  ],
  mu: [
    -0.8585864382556575, 0.01057439936853896, 0.019216913109663617,
    2.353294406023037, 0.052467210006016916, 13.898709677419369,
    3.5727746340272803, 0.1835380158634158, 0.7385813969340295,
    -1.3396080906953165, -2.0433083079649275, 0.24600457634408637,
    0.022365591397849462,
  ],
  sd: [
    0.4867358841787684, 0.05049842042179693, 0.10543879571080515,
    0.6219803444936496, 0.02984697592663667, 7.748135708201991,
    1.5817431165028097, 0.9444015263402079, 0.24309516231638623,
    0.5512998539536459, 1.2970376514120048, 0.25520163671062723,
    0.14786944246535164,
  ],
};

interface Game {
  id: string;
  visits: number;
  favorites: number;
  avg_session_min: number;
  days_since_release: number;
  daily_visits: number[];
}

function median(values: number[]): number {
  if (values.length === 0) return 0;
  const s = [...values].sort((a, b) => a - b);
  const mid = Math.floor(s.length / 2);
  return s.length % 2 === 1 ? s[mid]! : (s[mid - 1]! + s[mid]!) / 2;
}

function theilSen(xs: number[], ys: number[]): number {
  const slopes: number[] = [];
  for (let i = 0; i < xs.length; i++) {
    for (let j = i + 1; j < xs.length; j++) {
      if (xs[j] !== xs[i]) slopes.push((ys[j]! - ys[i]!) / (xs[j]! - xs[i]!));
    }
  }
  return median(slopes);
}

function clamp(v: number, lo: number, hi: number): number {
  return Math.min(hi, Math.max(lo, v));
}

interface Features {
  p: number;
  margin: number;
}

/** Breakout probability and projected margin for one eligible game. */
function scoreGame(g: Game): Features {
  const dv = g.daily_visits ?? [];
  const n = dv.length;
  // No history at all: nothing to project from; near-zero probability.
  if (n === 0) return { p: 0.001, margin: g.visits / 100000 };
  const nzIdx: number[] = [];
  for (let i = 0; i < n; i++) if (dv[i]! > 0) nzIdx.push(i);
  const nz = nzIdx.length;
  const visits = g.visits;
  const fav = visits > 0 ? g.favorites / Math.max(1, visits) : 0;
  const sess = Number.isFinite(g.avg_session_min) ? g.avg_session_min : 13.9;
  const age = Math.max(1, g.days_since_release || 1);
  const need = (100000 - visits) / 30;

  // Winsorise one-day spikes: a day over 2.5x the geometric mean of its
  // nonzero neighbours is replaced by that mean; remember the worst ratio.
  const w = [...dv];
  let spike = 0;
  if (nz >= 3) {
    for (let i = 0; i < n; i++) {
      if (dv[i] === 0) continue;
      const nb: number[] = [];
      for (const j of [i - 1, i + 1]) {
        if (j >= 0 && j < n && dv[j]! > 0) nb.push(dv[j]!);
      }
      if (nb.length === 0) continue;
      const gm = Math.exp(nb.reduce((a, v) => a + Math.log(v), 0) / nb.length);
      if (dv[i]! > 2.5 * gm) {
        spike = Math.max(spike, dv[i]! / gm);
        w[i] = gm;
      }
    }
  }

  // Robust log-linear slope over the nonzero days (Theil-Sen).
  let r = 0;
  let r7 = 0;
  let levelFit = 0;
  if (nz >= 3) {
    const xs = nzIdx.map((i) => i);
    const ys = nzIdx.map((i) => Math.log(w[i]! + 1));
    r = theilSen(xs, ys);
    const mx = xs.reduce((a, v) => a + v, 0) / xs.length;
    const my = ys.reduce((a, v) => a + v, 0) / ys.length;
    const b = my - r * mx;
    levelFit = Math.exp(b + r * (n - 1)) - 1;
    const idx7 = nzIdx.filter((i) => i >= n - 7);
    r7 = idx7.length >= 3
      ? theilSen(idx7.map((i) => i), idx7.map((i) => Math.log(w[i]! + 1)))
      : r;
  } else if (nz === 2) {
    const [a, b] = nzIdx as [number, number];
    r = (Math.log(w[b]! + 1) - Math.log(w[a]! + 1)) / Math.max(1, b - a);
    r7 = r;
    levelFit = w[b]!;
  } else if (nz === 1) {
    levelFit = dv[nzIdx[0]!]!;
  }

  // Level: mean of the last three nonzero days (raw values).
  const last3 = nzIdx.slice(-3).map((i) => dv[i]!);
  const level3 = last3.length > 0
    ? last3.reduce((a, v) => a + v, 0) / last3.length
    : 0;

  const launchRise = nz >= 2 ? dv[nzIdx[nzIdx.length - 1]!]! / dv[nzIdx[0]!]! : 1;
  const max7 = n >= 7 ? Math.max(...dv.slice(-7)) : Math.max(...dv, 0);
  const postdec = max7 > 0 ? dv[n - 1]! / max7 : 1;

  // Shrunk 30-day projection: rate shrunk by evidence, capped, from the
  // trend endpoint level.
  const rS = clamp(r * (nz / (nz + 4)), -0.05, 0.3);
  let proj = 0;
  const base = Math.max(0, levelFit);
  for (let k = 1; k <= 30; k++) proj += base * Math.exp(rS * k);
  const margin = (visits + proj) / 100000;

  // Logistic features, exactly as fitted (see research notes).
  const lm = Math.min(1, Math.log10(Math.max(0.05, margin)));
  const lnz = Math.log(Math.max(1, nz));
  const x = [
    lm,
    clamp(rS, -0.1, 0.35),
    clamp(r7, -0.1, 0.4),
    lnz,
    fav,
    sess,
    Math.log(age),
    Math.log(Math.max(0.2, launchRise)),
    postdec,
    Math.log10(Math.max(0.01, level3 / Math.max(1, need))),
    lm * lnz,
    visits / 25000,
    nz === 1 ? 1 : 0,
  ];
  let z = MODEL.bias;
  for (let i = 0; i < x.length; i++) {
    z += MODEL.weights[i]! * ((x[i]! - MODEL.mu[i]!) / MODEL.sd[i]!);
  }
  let p = 1 / (1 + Math.exp(-Math.max(-30, Math.min(30, z))));
  if (spike > 0) p *= SPIKE_DEMOTE;
  return { p, margin };
}

/** Platform drift: total daily visits, mean of last 3 days vs first 3. */
function platformDrift(games: Game[]): number {
  // Only games with at least 3 days of history can show a drift; a single
  // empty-history game must not zero the whole snapshot's drift.
  const usable = games.filter((g) => (g.daily_visits ?? []).length >= 3);
  if (usable.length === 0) return 0;
  const n = Math.min(...usable.map((g) => g.daily_visits.length));
  const tot: number[] = [];
  for (let i = 0; i < n; i++) {
    tot.push(usable.reduce((a, g) => a + (g.daily_visits[i] ?? 0), 0));
  }
  const first = (tot[0]! + tot[1]! + tot[2]!) / 3;
  const last = (tot[n - 3]! + tot[n - 2]! + tot[n - 1]!) / 3;
  if (first <= 0) return 0;
  return last / first - 1;
}

function main(): void {
  const inFiles = readdirSync(INPUT_DIR)
    .filter((f) => f.endsWith('.in'))
    .sort();
  if (inFiles.length === 0) {
    process.stderr.write(`no .in file in ${INPUT_DIR}\n`);
    process.exit(1);
  }
  const inFile = inFiles[0]!;
  const caseId = inFile.slice(0, -3);
  const snapshot = JSON.parse(readFileSync(join(INPUT_DIR, inFile), 'utf8')) as {
    games: Game[];
  };
  const games = snapshot.games ?? [];
  const drift = platformDrift(games);

  let ranked: string[] = [];
  if (drift >= DRIFT_GATE) {
    const cands = games
      .filter((g) => g.visits < 25000)
      .map((g) => ({ id: String(g.id), ...scoreGame(g) }))
      .sort((a, b) => b.p - a.p || b.margin - a.margin || (a.id < b.id ? -1 : 1));
    // Expected-score list length: gain uses rank weights 1/log2(i+2);
    // the denominator covers max(k, expected breakout count capped at 10).
    const wts = Array.from({ length: 10 }, (_, i) => 1 / Math.log2(i + 2));
    const expectedT = cands.reduce((a, c) => a + c.p, 0);
    let bestK = 0;
    let bestE = 0;
    const kmax = Math.min(10, cands.length);
    for (let k = 1; k <= kmax; k++) {
      let gain = 0;
      for (let i = 0; i < k; i++) gain += wts[i]! * cands[i]!.p;
      const denomN = Math.max(k, Math.min(Math.round(expectedT), 10));
      let ideal = 0;
      for (let i = 0; i < denomN; i++) ideal += wts[i]!;
      const e = gain / ideal;
      if (e > bestE) {
        bestE = e;
        bestK = k;
      }
    }
    ranked = cands.slice(0, bestK).map((c) => c.id);
  }

  mkdirSync(OUTPUT_DIR, { recursive: true });
  writeFileSync(join(OUTPUT_DIR, `${caseId}.out`), `${JSON.stringify({ ranked })}\n`);
}

main();
