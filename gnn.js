// The airfoil surrogate of airfrans_gnn.py (ShapeAwareGNN, 4 message-passing layers of 64 features, k = 12),
// run in the browser on the fixed graphs the designer saved: plain JavaScript, no library. It reproduces
// airfrans_gnn.make_graph (k nearest neighbours, node features) and the model's forward pass.
// One shortcut, exact up to rounding: each message is a linear layer applied to GELU(...) and then averaged
// over the k neighbours, so the average is taken first and the linear layer applied once per node.
(function (root) {
  'use strict';
  const H = 64;

  // ---------------------------------------------------------------- GELU, exact (erf) form, from a table
  function erfc(x) {            // Numerical Recipes' erfcc: fractional error below 1.2e-7
    const z = Math.abs(x), t = 1 / (1 + 0.5 * z);
    const r = t * Math.exp(-z * z - 1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418 + t * (-0.18628806 +
      t * (0.27886807 + t * (-1.13520398 + t * (1.48851587 + t * (-0.82215223 + t * 0.17087277)))))))));
    return x >= 0 ? r : 2 - r;
  }
  const GLIM = 10, GSTEP = 1 / 4096, GN = Math.round(2 * GLIM / GSTEP) + 2;
  const GT = new Float64Array(GN), GD = new Float64Array(GN), GINV = 1 / GSTEP;
  for (let i = 0; i < GN; i++) { const x = -GLIM + i * GSTEP; GT[i] = 0.5 * x * erfc(-x / Math.SQRT2); }
  for (let i = 0; i + 1 < GN; i++) GD[i] = GT[i + 1] - GT[i];
  function gelu(x) {
    if (x <= -GLIM) return 0;
    if (x >= GLIM) return x;
    const u = (x + GLIM) * GINV, i = u | 0;
    return GT[i] + (u - i) * GD[i];
  }

  // ---------------------------------------------------------------- k nearest neighbours (k-d tree)
  // For every point, its k+1 nearest points sorted by distance (itself first), as scipy's cKDTree.query.
  function knnSelf(px, py, k1) {
    const n = px.length, idx = new Int32Array(n), sdim = new Uint8Array(n);
    for (let i = 0; i < n; i++) idx[i] = i;
    const key = (p, d) => (d ? py[p] : px[p]);
    function select(lo, hi, m, d) {        // quickselect: idx[m] in place, smaller keys before it
      while (hi - lo > 1) {
        const pv = key(idx[(lo + hi) >> 1], d);
        let i = lo, j = hi - 1;
        while (i <= j) {
          while (key(idx[i], d) < pv) i++;
          while (key(idx[j], d) > pv) j--;
          if (i <= j) { const t = idx[i]; idx[i] = idx[j]; idx[j] = t; i++; j--; }
        }
        if (m <= j) hi = j + 1; else if (m >= i) lo = i; else return;
      }
    }
    (function build(lo, hi) {
      if (hi - lo <= 1) return;
      let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
      for (let i = lo; i < hi; i++) { const p = idx[i]; if (px[p] < x0) x0 = px[p]; if (px[p] > x1) x1 = px[p]; if (py[p] < y0) y0 = py[p]; if (py[p] > y1) y1 = py[p]; }
      const d = (y1 - y0) > (x1 - x0) ? 1 : 0, m = (lo + hi) >> 1;
      select(lo, hi, m, d);
      sdim[m] = d;
      build(lo, m); build(m + 1, hi);
    })(0, n);
    const nbr = new Int32Array(n * k1), dist = new Float64Array(n * k1);
    const hd = new Float64Array(k1), hp = new Int32Array(k1);
    let size = 0, qx = 0, qy = 0;
    function push(d2, p) {                  // max-heap of the k1 best so far
      if (size < k1) {
        let c = size++;
        while (c > 0) { const par = (c - 1) >> 1; if (hd[par] >= d2) break; hd[c] = hd[par]; hp[c] = hp[par]; c = par; }
        hd[c] = d2; hp[c] = p;
      } else if (d2 < hd[0]) {
        let c = 0;
        for (;;) {
          let l = 2 * c + 1, r = l + 1, big = c, bd = d2;
          if (l < k1 && hd[l] > bd) { big = l; bd = hd[l]; }
          if (r < k1 && hd[r] > bd) { big = r; bd = hd[r]; }
          if (big === c) break;
          hd[c] = hd[big]; hp[c] = hp[big]; c = big;
        }
        hd[c] = d2; hp[c] = p;
      }
    }
    function search(lo, hi) {
      if (lo >= hi) return;
      const m = (lo + hi) >> 1, p = idx[m], dx = px[p] - qx, dy = py[p] - qy;
      push(dx * dx + dy * dy, p);
      if (hi - lo === 1) return;
      const diff = sdim[m] ? qy - py[p] : qx - px[p];
      if (diff < 0) { search(lo, m); if (size < k1 || diff * diff < hd[0]) search(m + 1, hi); }
      else { search(m + 1, hi); if (size < k1 || diff * diff < hd[0]) search(lo, m); }
    }
    const ord = new Int32Array(k1);
    for (let q = 0; q < n; q++) {
      qx = px[q]; qy = py[q]; size = 0;
      search(0, n);
      for (let i = 0; i < k1; i++) ord[i] = i;
      ord.sort((a, b) => hd[a] - hd[b] || hp[a] - hp[b]);
      for (let i = 0; i < k1; i++) { nbr[q * k1 + i] = hp[ord[i]]; dist[q * k1 + i] = Math.sqrt(hd[ord[i]]); }
    }
    return { nbr, dist };
  }

  // ---------------------------------------------------------------- one graph's inputs, as make_graph
  // X7: Float32Array n*7 (x, y, Ux, Uy, wall distance, nx, ny) of the reduced mesh; idx: the graph's nodes,
  // wall nodes first. Returns node features (n*10), neighbours (n*k), scaled offsets (n*k*2), wall geometry.
  function makeGraph(X7, idx, nWall, k) {
    const n = idx.length, px = new Float64Array(n), py = new Float64Array(n);
    for (let r = 0; r < n; r++) { px[r] = X7[idx[r] * 7]; py[r] = X7[idx[r] * 7 + 1]; }
    const { nbr: nb1, dist } = knnSelf(px, py, k + 1);
    const nbr = new Int32Array(n * k), offs = new Float32Array(n * k * 2), x = new Float32Array(n * 10);
    const f = Math.fround;
    for (let r = 0; r < n; r++) {
      const radius = Math.max(dist[r * (k + 1) + k], 1e-9);
      for (let j = 0; j < k; j++) {
        const q = nb1[r * (k + 1) + j + 1];
        nbr[r * k + j] = q;
        offs[(r * k + j) * 2] = (px[q] - px[r]) / radius;
        offs[(r * k + j) * 2 + 1] = (py[q] - py[r]) / radius;
      }
      const b = idx[r] * 7, ux = X7[b + 2], uy = X7[b + 3], U = f(Math.hypot(ux, uy)), sdf = X7[b + 4];
      const o = r * 10;
      x[o] = X7[b]; x[o + 1] = X7[b + 1]; x[o + 2] = f(ux / U); x[o + 3] = f(uy / U);
      x[o + 4] = sdf; x[o + 5] = X7[b + 5]; x[o + 6] = X7[b + 6];
      x[o + 7] = Math.log10(f(Math.max(sdf, 0) + f(1e-6)));
      x[o + 8] = Math.log10(radius); x[o + 9] = Math.log10(U);
    }
    const wall = new Float32Array(nWall * 4);
    for (let r = 0; r < nWall; r++) {
      const b = idx[r] * 7;
      wall[r * 4] = X7[b]; wall[r * 4 + 1] = X7[b + 1]; wall[r * 4 + 2] = X7[b + 5]; wall[r * 4 + 3] = X7[b + 6];
    }
    return { n, k, nWall, x, nbr, offs, wall };
  }

  // ---------------------------------------------------------------- layers
  function linear(inp, n, din, W, b, dout, out, act) {     // out = act(inp W^T + b), row-major
    for (let r = 0; r < n; r++) {
      const io = r * din, oo = r * dout;
      for (let o = 0; o < dout; o++) {
        const wo = o * din;
        let s = b ? b[o] : 0, i = 0;
        for (; i + 3 < din; i += 4)
          s += W[wo + i] * inp[io + i] + W[wo + i + 1] * inp[io + i + 1] + W[wo + i + 2] * inp[io + i + 2] + W[wo + i + 3] * inp[io + i + 3];
        for (; i < din; i++) s += W[wo + i] * inp[io + i];
        out[oo + o] = act ? gelu(s) : s;
      }
    }
    return out;
  }
  function layerNorm(inp, n, w, b, out) {
    for (let r = 0; r < n; r++) {
      const o = r * H;
      let m = 0;
      for (let i = 0; i < H; i++) m += inp[o + i];
      m /= H;
      let v = 0;
      for (let i = 0; i < H; i++) { const d = inp[o + i] - m; v += d * d; }
      const s = 1 / Math.sqrt(v / H + 1e-5);
      for (let i = 0; i < H; i++) out[o + i] = (inp[o + i] - m) * s * w[i] + b[i];
    }
    return out;
  }
  function mlp(inp, n, din, W, p, nHidden, dout) {       // Linear, GELU, ..., Linear (airfrans_gnn.mlp)
    let cur = inp, d = din;
    for (let i = 0; i < nHidden; i++) {
      cur = linear(cur, n, d, W[`${p}.${2 * i}.weight`], W[`${p}.${2 * i}.bias`], H, new Float32Array(n * H), true);
      d = H;
    }
    return linear(cur, n, d, W[`${p}.${2 * nHidden}.weight`], W[`${p}.${2 * nHidden}.bias`], dout, new Float32Array(n * dout), false);
  }

  // ---------------------------------------------------------------- the model
  // W: weights by state_dict name (Float32Array), S: normalisation stats. Returns the normalised outputs:
  // fields (n*4: u/U, v/U, Cp, nu_t/(U c)) and forces (Cl, Cd), before y_std/y_mean and c_std/c_mean.
  function forward(W, S, g, layers, progress) {
    const { n, k, nWall } = g;
    const x = new Float32Array(n * 10);
    for (let r = 0; r < n; r++) for (let i = 0; i < 10; i++) x[r * 10 + i] = (g.x[r * 10 + i] - S.x_mean[i]) / S.x_std[i];
    const h = mlp(x, n, 10, W, 'encoder', 1, H);
    const code = mlp(g.wall, nWall, 4, W, 'shape_encoder', 2, H);
    const cmax = new Float64Array(H).fill(-Infinity);
    for (let r = 0; r < nWall; r++) for (let i = 0; i < H; i++) if (code[r * H + i] > cmax[i]) cmax[i] = code[r * H + i];
    for (let r = 0; r < n; r++) for (let i = 0; i < H; i++) h[r * H + i] += cmax[i];
    const hn = new Float32Array(n * H), HJ = new Float32Array(n * H), PI = new Float32Array(n * H);
    const acc = new Float64Array(H), cat = new Float32Array(2 * H), msg = new Float32Array(H), u1 = new Float32Array(H), u2 = new Float32Array(H);
    for (let l = 0; l < layers; l++) {
      const p = `layers.${l}`;
      layerNorm(h, n, W[`${p}.norm.weight`], W[`${p}.norm.bias`], hn);
      linear(hn, n, H, W[`${p}.lin_j.weight`], null, H, HJ, false);
      linear(hn, n, H, W[`${p}.lin_i.weight`], W[`${p}.lin_i.bias`], H, PI, false);
      const We = W[`${p}.lin_e.weight`], Wm = W[`${p}.msg_out.1.weight`], bm = W[`${p}.msg_out.1.bias`];
      const W1 = W[`${p}.update.0.weight`], b1 = W[`${p}.update.0.bias`], W2 = W[`${p}.update.2.weight`], b2 = W[`${p}.update.2.bias`];
      for (let r = 0; r < n; r++) {
        acc.fill(0);
        const pr = r * H;
        for (let j = 0; j < k; j++) {
          const q = g.nbr[r * k + j] * H, ox = g.offs[(r * k + j) * 2], oy = g.offs[(r * k + j) * 2 + 1];
          for (let o = 0; o < H; o++) {
            const v = PI[pr + o] + HJ[q + o] + We[2 * o] * ox + We[2 * o + 1] * oy;
            if (v <= -GLIM) continue;
            if (v >= GLIM) { acc[o] += v; continue; }
            const u = (v + GLIM) * GINV, i = u | 0;
            acc[o] += GT[i] + (u - i) * GD[i];
          }
        }
        for (let o = 0; o < H; o++) acc[o] /= k;
        for (let o = 0; o < H; o++) {                       // msg = Wm mean + bm
          let s = bm[o]; const wo = o * H;
          for (let i = 0; i < H; i++) s += Wm[wo + i] * acc[i];
          msg[o] = s;
        }
        for (let i = 0; i < H; i++) { cat[i] = hn[pr + i]; cat[H + i] = msg[i]; }
        linear(cat, 1, 2 * H, W1, b1, H, u1, true);
        linear(u1, 1, H, W2, b2, H, u2, false);
        for (let o = 0; o < H; o++) h[pr + o] += u2[o];
      }
      if (progress) progress((l + 1) / (layers + 1));
    }
    // forces: pool the wall nodes (mean, max) and all nodes (mean), as ShapeAwareGNN.forward
    const fn = layerNorm(h, n, W['force_norm.weight'], W['force_norm.bias'], new Float32Array(n * H));
    const pooled = new Float32Array(3 * H), wmax = new Float64Array(H).fill(-Infinity), wsum = new Float64Array(H), asum = new Float64Array(H);
    for (let r = 0; r < n; r++) for (let i = 0; i < H; i++) {
      const v = fn[r * H + i];
      asum[i] += v;
      if (r < nWall) { wsum[i] += v; if (v > wmax[i]) wmax[i] = v; }
    }
    for (let i = 0; i < H; i++) { pooled[i] = wsum[i] / nWall; pooled[H + i] = wmax[i]; pooled[2 * H + i] = asum[i] / n; }
    const forces = mlp(pooled, 1, 3 * H, W, 'force_head', 2, 2);
    // fields
    const dn = layerNorm(h, n, W['decoder.0.weight'], W['decoder.0.bias'], hn);
    const fields = mlp(dn, n, H, W, 'decoder.1', 1, 4);
    if (progress) progress(1);
    return { fields, forces };
  }

  // ---------------------------------------------------------------- data files
  function b64ToF32(s) {
    const bin = typeof atob === 'function' ? atob(s) : Buffer.from(s, 'base64').toString('binary');
    const u8 = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) u8[i] = bin.charCodeAt(i);
    return new Float32Array(u8.buffer);
  }
  // model/weights.json -> [{W: {name: Float32Array}, S: {...}}], config
  function unpackWeights(json) {
    const members = json.members.map(m => {
      const flat = b64ToF32(m.weights), W = {};
      for (const [name, off, len] of json.layout) W[name] = flat.subarray(off, off + len);
      const S = {};
      for (const [k, v] of Object.entries(m.stats)) S[k] = Float32Array.from(v);
      return { W, S };
    });
    return { members, config: json.config };
  }
  // graphs/<name>.json's data, inflated: header GNG1, n, nWall, h; x, y, wall distance (n each), wall normals
  // (nx, ny for the wall nodes), then the permutation of the 2h volume nodes (uint16, or uint32 if longer).
  function unpackGraphs(buf) {
    const dv = new DataView(buf);
    if (dv.getUint32(0, true) !== 0x31474e47) throw new Error('not a graph file');
    const n = dv.getUint32(4, true), nWall = dv.getUint32(8, true), h = dv.getUint32(12, true);
    let off = 16;
    const f32 = len => { const a = new Float32Array(buf, off, len); off += 4 * len; return a; };
    const xs = f32(n), ys = f32(n), sdf = f32(n), nx = f32(nWall), ny = f32(nWall);
    const perm = 2 * h < 65536 ? new Uint16Array(buf, off, 2 * h) : new Uint32Array(buf, off, 2 * h);
    return { n, nWall, h, xs, ys, sdf, nx, ny, perm };
  }
  // the reduced mesh at a Reynolds number and angle, and its 4 graphs (as surrogate_backend.fixed_graphs)
  function sectionInputs(G, Uin, aoaDeg) {
    const X7 = new Float32Array(G.n * 7), a = aoaDeg * Math.PI / 180, ux = Uin * Math.cos(a), uy = Uin * Math.sin(a);
    for (let i = 0; i < G.n; i++) {
      const b = i * 7;
      X7[b] = G.xs[i]; X7[b + 1] = G.ys[i]; X7[b + 2] = ux; X7[b + 3] = uy; X7[b + 4] = G.sdf[i];
      X7[b + 5] = i < G.nWall ? G.nx[i] : 0; X7[b + 6] = i < G.nWall ? G.ny[i] : 0;
    }
    const w = G.nWall, h = G.h, graphs = [];
    const mk = pick => { const idx = new Int32Array(w + h); for (let i = 0; i < w; i++) idx[i] = i; for (let i = 0; i < h; i++) idx[w + i] = w + pick(i); return idx; };
    graphs.push(mk(i => i), mk(i => h + i), mk(i => G.perm[i]), mk(i => G.perm[h + i]));
    return { X7, graphs };
  }

  const api = { gelu, erfc, knnSelf, makeGraph, forward, unpackWeights, unpackGraphs, sectionInputs, H };
  if (typeof module !== 'undefined' && module.exports) module.exports = api; else root.GNN = api;
})(typeof self !== 'undefined' ? self : this);
