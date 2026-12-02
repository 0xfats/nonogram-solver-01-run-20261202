// Nonogram solver: exact DP line solving + propagation + probing + BP batch decimation.
// Deterministic: budgets counted in work (line solves), never the clock.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
const IN = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const U = 0, F = 1, E = 2;
let w = 0, wi = 0, ab = false, ws = false;
const WI = 450000, WT = 1800000;
const MAXL = 70, MAXK = 40;
const nf = new Int32Array(MAXL + 1), ne = new Int32Array(MAXL + 1);
const fw = new Uint8Array((MAXK + 1) * (MAXL + 1));
const bw = new Uint8Array((MAXK + 1) * (MAXL + 2));
const ce = new Uint8Array(MAXL), fn = new Int32Array(MAXL + 1);
const lb = new Int8Array(MAXL), ob = new Int8Array(MAXL);
const rd = new Uint8Array(MAXL), cd = new Uint8Array(MAXL);
const fW = new Float64Array((MAXK + 1) * (MAXL + 1));
const bW = new Float64Array((MAXK + 1) * (MAXL + 2));
const p1 = new Float64Array(MAXL), p0 = new Float64Array(MAXL);
const mR = new Float64Array(MAXL * MAXL), mC = new Float64Array(MAXL * MAXL);
function sl(line, clue, out) {
  const L = line.length, k = clue.length, W1 = L + 1, W2 = L + 2;
  nf[0] = 0; ne[0] = 0;
  for (let i = 0; i < L; i++) { nf[i + 1] = nf[i] + (line[i] === F ? 1 : 0); ne[i + 1] = ne[i] + (line[i] === E ? 1 : 0); }
  const noF = (a, b) => nf[b] - nf[a] === 0, noE = (a, b) => ne[b] - ne[a] === 0;
  for (let i = 0; i <= L; i++) fw[i] = noF(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) fw[j * W1] = 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1], base = j * W1, prev = (j - 1) * W1;
    for (let i = 1; i <= L; i++) {
      let ok = fw[base + i - 1] === 1 && line[i - 1] !== F;
      const s = i - len;
      if (!ok && s >= 0 && noE(s, i)) ok = j === 1 ? fw[s] === 1 : (s >= 1 && line[s - 1] !== F && fw[prev + s - 1] === 1);
      fw[base + i] = ok ? 1 : 0;
    }
  }
  if (fw[k * W1 + L] !== 1) return false;
  for (let i = 0; i <= L; i++) bw[k * W2 + i] = noF(i, L) ? 1 : 0;
  for (let j = 0; j < k; j++) bw[j * W2 + L] = 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j], base = j * W2, next = (j + 1) * W2;
    for (let i = L - 1; i >= 0; i--) {
      let ok = line[i] !== F && bw[base + i + 1] === 1;
      const e = i + len;
      if (!ok && e <= L && noE(i, e)) ok = j === k - 1 ? bw[k * W2 + e] === 1 : (e < L && line[e] !== F && bw[next + e + 1] === 1);
      bw[base + i] = ok ? 1 : 0;
    }
  }
  for (let c = 0; c < L; c++) {
    ce[c] = 0;
    if (line[c] === F) continue;
    for (let j = 0; j <= k; j++) if (fw[j * W1 + c] === 1 && bw[j * W2 + c + 1] === 1) { ce[c] = 1; break; }
  }
  fn.fill(0, 0, L + 1);
  for (let j = 0; j < k; j++) {
    const len = clue[j], base = j * W1, next = (j + 1) * W2;
    for (let s = 0; s + len <= L; s++) {
      if (!noE(s, s + len)) continue;
      const left = j === 0 ? fw[s] === 1 : (s >= 1 && line[s - 1] !== F && fw[base + s - 1] === 1);
      if (!left) continue;
      const e = s + len;
      const right = j === k - 1 ? bw[k * W2 + e] === 1 : (e < L && line[e] !== F && bw[next + e + 1] === 1);
      if (!right) continue;
      fn[s]++; fn[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += fn[c];
    const f = run > 0, e = ce[c] === 1;
    if (!f && !e) return false;
    out[c] = f && e ? U : f ? F : E;
  }
  return true;
}
function wm(line, clue, w1, out) {
  const L = line.length, k = clue.length, W1 = L + 1, W2 = L + 2;
  nf[0] = 0; ne[0] = 0;
  for (let i = 0; i < L; i++) {
    nf[i + 1] = nf[i] + (line[i] === F ? 1 : 0);
    ne[i + 1] = ne[i] + (line[i] === E ? 1 : 0);
    p1[i] = line[i] === F ? 1 : line[i] === E ? 0 : w1[i];
    p0[i] = 1 - p1[i];
  }
  const noE = (a, b) => ne[b] - ne[a] === 0;
  const pr = (a, b) => { let v = 1; for (let i = a; i < b; i++) v *= p1[i]; return v; };
  fW[0] = 1;
  for (let i = 1; i <= L; i++) fW[i] = line[i - 1] !== F ? p0[i - 1] * fW[i - 1] : 0;
  for (let j = 1; j <= k; j++) fW[j * W1] = 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1], base = j * W1, prev = (j - 1) * W1;
    for (let i = 1; i <= L; i++) {
      let v = line[i - 1] !== F ? p0[i - 1] * fW[base + i - 1] : 0;
      const s = i - len;
      if (s >= 0 && noE(s, i)) v += pr(s, i) * (j === 1 ? fW[s] : (s >= 1 && line[s - 1] !== F ? p0[s - 1] * fW[prev + s - 1] : 0));
      fW[base + i] = v;
    }
  }
  const total = fW[k * W1 + L];
  if (total === 0) return false;
  bW[k * W2 + L] = 1;
  for (let i = L - 1; i >= 0; i--) bW[k * W2 + i] = line[i] !== F ? p0[i] * bW[k * W2 + i + 1] : 0;
  for (let j = 0; j < k; j++) bW[j * W2 + L] = 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j], base = j * W2, next = (j + 1) * W2;
    for (let i = L - 1; i >= 0; i--) {
      let v = line[i] !== F ? p0[i] * bW[base + i + 1] : 0;
      const e = i + len;
      if (e <= L && noE(i, e)) v += pr(i, e) * (j === k - 1 ? bW[k * W2 + e] : (e < L && line[e] !== F ? p0[e] * bW[next + e + 1] : 0));
      bW[base + i] = v;
    }
  }
  for (let c = 0; c < L; c++) out[c] = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j], base = j * W1, next = (j + 1) * W2;
    for (let s = 0; s + len <= L; s++) {
      if (!noE(s, s + len)) continue;
      const left = j === 0 ? fW[s] : (s >= 1 && line[s - 1] !== F ? p0[s - 1] * fW[base + s - 1] : 0);
      if (!left) continue;
      const e = s + len;
      const right = j === k - 1 ? bW[k * W2 + e] : (e < L && line[e] !== F ? p0[e] * bW[next + e + 1] : 0);
      if (!right) continue;
      const v = left * right * pr(s, e);
      for (let c = s; c < e; c++) out[c] += v;
    }
  }
  for (let c = 0; c < L; c++) out[c] /= total;
  return true;
}
function bp(g, P, rounds) {
  w += 250 * rounds;
  if (w - wi > WI || w > WT) { ab = true; return null; }
  const { W, H } = P, N = W * H;
  const R = ws ? 6 : rounds;
  if (!ws) { mR.fill(0.5, 0, N); mC.fill(0.5, 0, N); ws = true; }
  const marg = new Float64Array(MAXL), prior = new Float64Array(MAXL);
  const cl = (v) => v < 0.001 ? 0.001 : v > 0.999 ? 0.999 : v;
  for (let r = 0; r < R; r++) {
    for (let y = 0; y < H; y++) {
      let unk = 0;
      for (let x = 0; x < W; x++) { lb[x] = g[y * W + x]; if (lb[x] === U) unk++; }
      if (!unk) continue;
      for (let x = 0; x < W; x++) prior[x] = mC[y * W + x];
      if (!wm(lb.subarray(0, W), P.rows[y], prior, marg)) return null;
      for (let x = 0; x < W; x++) {
        if (lb[x] !== U) continue;
        const m = cl(marg[x]), pc = mC[y * W + x], od = (m / (1 - m)) / (pc / (1 - pc)), nr = od / (1 + od);
        mR[y * W + x] = cl(0.5 * mR[y * W + x] + 0.5 * nr);
      }
    }
    for (let x = 0; x < W; x++) {
      let unk = 0;
      for (let y = 0; y < H; y++) { lb[y] = g[y * W + x]; if (lb[y] === U) unk++; }
      if (!unk) continue;
      for (let y = 0; y < H; y++) prior[y] = mR[y * W + x];
      if (!wm(lb.subarray(0, H), P.cols[x], prior, marg)) return null;
      for (let y = 0; y < H; y++) {
        if (lb[y] !== U) continue;
        const m = cl(marg[y]), pr = mR[y * W + x], od = (m / (1 - m)) / (pr / (1 - pr)), nc = od / (1 + od);
        mC[y * W + x] = cl(0.5 * mC[y * W + x] + 0.5 * nc);
      }
    }
  }
  const picks = [];
  for (let i = 0; i < N; i++) {
    if (g[i] !== U) continue;
    const a = mR[i], b = mC[i], num = a * b, den = num + (1 - a) * (1 - b);
    if (den === 0) return null;
    const p = num / den;
    picks.push({ cell: i, p, cert: p >= 0.5 ? p : 1 - p });
  }
  picks.sort((a, b) => b.cert - a.cert);
  return picks;
}
function pp(text) {
  const lines = text.trim().split('\n');
  const [W, H] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(' ').map(Number));
  return { W, H, rows: lines.slice(1, 1 + H).map(clue), cols: lines.slice(1 + H, 1 + H + W).map(clue) };
}
function pg(g, P, mode = 0, r0 = 0, c0 = 0) {
  const { W, H } = P;
  rd.fill(0, 0, H); cd.fill(0, 0, W);
  if (mode === 0) { rd.fill(1, 0, H); cd.fill(1, 0, W); }
  else if (mode === 1) { rd[r0] = 1; cd.fill(1, 0, W); }
  else if (mode === 2) { cd[c0] = 1; rd.fill(1, 0, H); }
  else { rd[r0] = 1; cd[c0] = 1; }
  for (let more = true; more;) {
    more = false;
    for (let y = 0; y < H; y++) {
      if (!rd[y]) continue;
      rd[y] = 0;
      for (let x = 0; x < W; x++) lb[x] = g[y * W + x];
      if (++w - wi > WI || w > WT) { ab = true; return -2; }
      if (!sl(lb.subarray(0, W), P.rows[y], ob)) return -1;
      for (let x = 0; x < W; x++) if (ob[x] !== lb[x]) { g[y * W + x] = ob[x]; cd[x] = 1; more = true; }
    }
    for (let x = 0; x < W; x++) {
      if (!cd[x]) continue;
      cd[x] = 0;
      for (let y = 0; y < H; y++) lb[y] = g[y * W + x];
      if (++w - wi > WI || w > WT) { ab = true; return -2; }
      if (!sl(lb.subarray(0, H), P.cols[x], ob)) return -1;
      for (let y = 0; y < H; y++) if (ob[y] !== lb[y]) { g[y * W + x] = ob[y]; rd[y] = 1; more = true; }
    }
  }
  for (let i = 0; i < g.length; i++) if (g[i] === U) return 0;
  return 1;
}
function pr(g, P, maxTrials) {
  let st = pg(g, P);
  if (st !== 0) return st;
  const { W } = P;
  let trials = 0;
  for (let moved = true; moved;) {
    moved = false;
    for (let cell = 0; cell < g.length; cell++) {
      if (g[cell] !== U) continue;
      if (maxTrials !== undefined && ++trials > maxTrials) return 0;
      const y = (cell / W) | 0, x = cell % W;
      const gF = g.slice(); gF[cell] = F;
      const sF = pg(gF, P, 3, y, x);
      if (sF === 1) { g.set(gF); return 1; }
      if (sF === -2) return -2;
      const gE = g.slice(); gE[cell] = E;
      const sE = pg(gE, P, 3, y, x);
      if (sE === 1) { g.set(gE); return 1; }
      if (sE === -2) return -2;
      if (sF === -1 && sE === -1) return -1;
      if (sF === -1) { g.set(gE); moved = true; continue; }
      if (sE === -1) { g.set(gF); moved = true; continue; }
      let changed = false;
      for (let i = 0; i < g.length; i++) if (g[i] === U && gF[i] !== U && gF[i] === gE[i]) { g[i] = gF[i]; changed = true; }
      if (changed) { moved = true; st = pg(g, P); if (st !== 0) return st; }
    }
  }
  return 0;
}
function cu(g) { let n = 0; for (let i = 0; i < g.length; i++) if (g[i] === U) n++; return n; }
function df(g, P) {
  for (;;) {
    const st = pg(g, P);
    if (st === 1) return g;
    if (st !== 0) return null;
    const picks = bp(g, P, 12);
    if (!picks || ab) return null;
    if (picks.length === 0) return null;
    const batch = [];
    for (const pk of picks) {
      if (pk.cert < 0.97 || batch.length >= 64) break;
      if (g[pk.cell] === U) batch.push(pk);
    }
    if (batch.length > 0) {
      const g2 = g.slice();
      for (const b of batch) g2[b.cell] = b.p >= 0.5 ? F : E;
      const r = df(g2, P);
      if (r) return r;
      if (ab) return null;
      const u0 = cu(g), ps = pr(g, P, 2000);
      if (ps === 1) return g;
      if (ps !== 0) return null;
      if (cu(g) < u0) continue;
      const cul = batch[batch.length - 1];
      for (const v of cul.p >= 0.5 ? [F, E] : [E, F]) {
        const g3 = g.slice(); g3[cul.cell] = v;
        const r2 = df(g3, P);
        if (r2) return r2;
        if (ab) return null;
      }
      return null;
    }
    const u0 = cu(g), ps = pr(g, P, 2000);
    if (ps === 1) return g;
    if (ps !== 0) return null;
    if (cu(g) < u0) continue;
    const top = picks[0];
    for (const v of top.p >= 0.5 ? [F, E] : [E, F]) {
      const g2 = g.slice(); g2[top.cell] = v;
      const r = df(g2, P);
      if (r) return r;
      if (ab) return null;
    }
    return null;
  }
}
function si(P) {
  wi = w; ab = false; ws = false;
  const g = new Int8Array(P.W * P.H);
  const r = df(g, P);
  return r ?? g;
}
for (const id of readdirSync(IN).sort()) {
  const P = pp(readFileSync(join(IN, id, 'puzzle.txt'), 'utf8'));
  const g = si(P);
  const lines = [];
  for (let y = 0; y < P.H; y++) {
    let s = '';
    for (let x = 0; x < P.W; x++) s += g[y * P.W + x] === F ? '#' : '.';
    lines.push(s);
  }
  mkdirSync(join(OUT, id), { recursive: true });
  writeFileSync(join(OUT, id, 'solution.txt'), lines.join('\n') + '\n');
}
