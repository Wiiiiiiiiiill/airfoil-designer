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
    const nbr = new Int32Array(n * k), radius = new Float64Array(n);
    for (let r = 0; r < n; r++) {
      radius[r] = Math.max(dist[r * (k + 1) + k], 1e-9);
      for (let j = 0; j < k; j++) nbr[r * k + j] = nb1[r * (k + 1) + j + 1];
    }
    return graphFeatures(X7, idx, nWall, k, nbr, radius);
  }
  // node features, scaled neighbour offsets and wall geometry of a graph whose neighbours are given
  // (airfrans_gnn.make_graph); radius: distance to the k-th neighbour (computed here if not given)
  function graphFeatures(X7, idx, nWall, k, nbr, radius) {
    const n = idx.length, offs = new Float32Array(n * k * 2), x = new Float32Array(n * 10), f = Math.fround;
    const rad = radius || new Float64Array(n);
    for (let r = 0; r < n; r++) {
      const br = idx[r] * 7, X = X7[br], Y = X7[br + 1];
      if (!radius) { const bq = idx[nbr[r * k + k - 1]] * 7; rad[r] = Math.max(Math.hypot(X7[bq] - X, X7[bq + 1] - Y), 1e-9); }
      const R = rad[r];
      for (let j = 0; j < k; j++) {
        const bq = idx[nbr[r * k + j]] * 7;
        offs[(r * k + j) * 2] = (X7[bq] - X) / R;
        offs[(r * k + j) * 2 + 1] = (X7[bq + 1] - Y) / R;
      }
      const ux = X7[br + 2], uy = X7[br + 3], U = f(Math.hypot(ux, uy)), sdf = X7[br + 4];
      const o = r * 10;
      x[o] = X; x[o + 1] = Y; x[o + 2] = f(ux / U); x[o + 3] = f(uy / U);
      x[o + 4] = sdf; x[o + 5] = X7[br + 5]; x[o + 6] = X7[br + 6];
      x[o + 7] = Math.log10(f(Math.max(sdf, 0) + f(1e-6)));
      x[o + 8] = Math.log10(R); x[o + 9] = Math.log10(U);
    }
    const wall = new Float32Array(nWall * 4);
    for (let r = 0; r < nWall; r++) {
      const b = idx[r] * 7;
      wall[r * 4] = X7[b]; wall[r * 4 + 1] = X7[b + 1]; wall[r * 4 + 2] = X7[b + 5]; wall[r * 4 + 3] = X7[b + 6];
    }
    return { n, k, nWall, x, nbr, offs, wall, radius: rad, idx };
  }
  // the tangents of those inputs, in 3 directions, when the wall moves as tan (nacaTangents) says:
  // wall nodes move and turn, every node's wall distance changes, volume nodes stay where they are
  function graphTangents(X7, g, tan, nWallMesh) {
    const { n, k, nWall, idx, radius } = g, LN10 = Math.LN10;
    const dP = (node, d, c) => tan.dpos[node * 6 + c * 3 + d];
    const dx = [0, 1, 2].map(() => new Float32Array(n * 10)), doffs = [0, 1, 2].map(() => new Float32Array(n * k * 2));
    const dwall = [0, 1, 2].map(() => new Float32Array(nWall * 4));
    for (let r = 0; r < n; r++) {
      const node = idx[r], br = node * 7, X = X7[br], Y = X7[br + 1], R = radius[r];
      const qk = idx[g.nbr[r * k + k - 1]], bk = qk * 7, ex = X7[bk] - X, ey = X7[bk + 1] - Y;
      const sdf = X7[br + 4];
      for (let d = 0; d < 3; d++) {
        const dX = dP(node, d, 0), dY = dP(node, d, 1);
        const dR = (ex * (dP(qk, d, 0) - dX) + ey * (dP(qk, d, 1) - dY)) / R;
        for (let j = 0; j < k; j++) {
          const q = idx[g.nbr[r * k + j]], e = (r * k + j) * 2;
          doffs[d][e] = (dP(q, d, 0) - dX) / R - g.offs[e] * dR / R;
          doffs[d][e + 1] = (dP(q, d, 1) - dY) / R - g.offs[e + 1] * dR / R;
        }
        const o = r * 10, ds = node < nWallMesh ? 0 : tan.dsdf[node * 3 + d];
        dx[d][o] = dX; dx[d][o + 1] = dY;
        dx[d][o + 4] = ds;
        if (node < nWallMesh) { dx[d][o + 5] = tan.dnrm[node * 6 + d]; dx[d][o + 6] = tan.dnrm[node * 6 + 3 + d]; }
        dx[d][o + 7] = sdf > 0 ? ds / ((sdf + 1e-6) * LN10) : 0;
        dx[d][o + 8] = dR / (R * LN10);
      }
    }
    for (let r = 0; r < nWall; r++) {
      const node = idx[r];
      for (let d = 0; d < 3; d++) {
        dwall[d][r * 4] = dP(node, d, 0); dwall[d][r * 4 + 1] = dP(node, d, 1);
        dwall[d][r * 4 + 2] = tan.dnrm[node * 6 + d]; dwall[d][r * 4 + 3] = tan.dnrm[node * 6 + 3 + d];
      }
    }
    return { dx, doffs, dwall };
  }

  // ---------------------------------------------------------------- layers
  function linear(inp, n, din, W, b, dout, out, act) {     // out = act(inp W^T + b), row-major
    let r = 0;
    for (; r + 3 < n; r += 4) {             // 4 rows at a time: each weight is read once for the 4
      const i0 = r * din, i1 = i0 + din, i2 = i1 + din, i3 = i2 + din;
      const o0 = r * dout, o1 = o0 + dout, o2 = o1 + dout, o3 = o2 + dout;
      for (let o = 0; o < dout; o++) {
        const wo = o * din, bo = b ? b[o] : 0;
        let s0 = bo, s1 = bo, s2 = bo, s3 = bo;
        for (let i = 0; i < din; i++) {
          const w = W[wo + i];
          s0 += w * inp[i0 + i]; s1 += w * inp[i1 + i]; s2 += w * inp[i2 + i]; s3 += w * inp[i3 + i];
        }
        if (act) { out[o0 + o] = gelu(s0); out[o1 + o] = gelu(s1); out[o2 + o] = gelu(s2); out[o3 + o] = gelu(s3); }
        else { out[o0 + o] = s0; out[o1 + o] = s1; out[o2 + o] = s2; out[o3 + o] = s3; }
      }
    }
    for (; r < n; r++) {
      const io = r * din, oo = r * dout;
      for (let o = 0; o < dout; o++) {
        const wo = o * din;
        let s = b ? b[o] : 0;
        for (let i = 0; i < din; i++) s += W[wo + i] * inp[io + i];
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
    const ACC = new Float32Array(n * H), MSG = new Float32Array(n * H), CAT = new Float32Array(n * 2 * H);
    const U1 = new Float32Array(n * H), U2 = new Float32Array(n * H), acc = new Float64Array(H);
    for (let l = 0; l < layers; l++) {
      const p = `layers.${l}`;
      layerNorm(h, n, W[`${p}.norm.weight`], W[`${p}.norm.bias`], hn);
      linear(hn, n, H, W[`${p}.lin_j.weight`], null, H, HJ, false);
      linear(hn, n, H, W[`${p}.lin_i.weight`], W[`${p}.lin_i.bias`], H, PI, false);
      const We = W[`${p}.lin_e.weight`];
      // messages: mean over the k neighbours of GELU(lin_i h_i + lin_j h_j + lin_e offset)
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
        for (let o = 0; o < H; o++) ACC[pr + o] = acc[o] / k;
      }
      // then the message's linear layer, the update MLP on [h, message], and the residual, for all nodes at once
      linear(ACC, n, H, W[`${p}.msg_out.1.weight`], W[`${p}.msg_out.1.bias`], H, MSG, false);
      for (let r = 0; r < n; r++) {
        CAT.set(hn.subarray(r * H, r * H + H), 2 * r * H);
        CAT.set(MSG.subarray(r * H, r * H + H), 2 * r * H + H);
      }
      linear(CAT, n, 2 * H, W[`${p}.update.0.weight`], W[`${p}.update.0.bias`], H, U1, true);
      linear(U1, n, H, W[`${p}.update.2.weight`], W[`${p}.update.2.bias`], H, U2, false);
      for (let i = 0; i < n * H; i++) h[i] += U2[i];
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

  // ---------------------------------------------------------------- the forward pass with tangents
  // Forward-mode differentiation: the same pass, carrying the derivative of every activation in the 3
  // directions of T (graphTangents). Returns the forces and their derivatives. Nodes are processed in
  // chunks, so memory stays at a few arrays of n x 64 per direction.
  const gslope = v => (v <= -GLIM ? 0 : v >= GLIM ? 1 : GD[((v + GLIM) * GINV) | 0] * GINV);   // of the table GELU
  function lnT(inp, dinp, rows, r0, w, b, out, dout) {          // LayerNorm of rows [r0, r0 + rows), with tangents
    for (let rr = 0; rr < rows; rr++) {
      const o = (r0 + rr) * H, oo = rr * H;
      let m = 0;
      for (let i = 0; i < H; i++) m += inp[o + i];
      m /= H;
      let v = 0;
      for (let i = 0; i < H; i++) { const d = inp[o + i] - m; v += d * d; }
      const s = 1 / Math.sqrt(v / H + 1e-5);
      for (let i = 0; i < H; i++) out[oo + i] = (inp[o + i] - m) * s * w[i] + b[i];
      for (let d = 0; d < dinp.length; d++) {
        const di = dinp[d];
        let dm = 0, xd = 0;
        for (let i = 0; i < H; i++) { dm += di[o + i]; xd += (inp[o + i] - m) * s * di[o + i]; }
        dm /= H; xd /= H;
        for (let i = 0; i < H; i++) dout[d][oo + i] = w[i] * s * (di[o + i] - dm - (inp[o + i] - m) * s * xd);
      }
    }
  }
  function mlpT(inp, dinp, n, din, W, p, nHidden, dout) {
    let cur = inp, dcur = dinp, d = din;
    for (let i = 0; i <= nHidden; i++) {
      const last = i === nHidden, w = W[`${p}.${2 * i}.weight`], b = W[`${p}.${2 * i}.bias`], o = last ? dout : H;
      const pre = linear(cur, n, d, w, b, o, new Float32Array(n * o), false);
      const dpre = dcur.map(dc => linear(dc, n, d, w, null, o, new Float32Array(n * o), false));
      if (!last) {
        for (let j = 0; j < n * o; j++) {
          const sl = gslope(pre[j]);
          pre[j] = gelu(pre[j]);
          for (const dp of dpre) dp[j] *= sl;
        }
      }
      cur = pre; dcur = dpre; d = o;
    }
    return [cur, dcur];
  }
  function forwardT(W, S, g, T, layers, progress) {
    const { n, k, nWall } = g, ND = T.dx.length, CH = 256;
    const x = new Float32Array(n * 10), dx = T.dx.map(() => new Float32Array(n * 10));
    for (let r = 0; r < n; r++) for (let i = 0; i < 10; i++) {
      x[r * 10 + i] = (g.x[r * 10 + i] - S.x_mean[i]) / S.x_std[i];
      for (let d = 0; d < ND; d++) dx[d][r * 10 + i] = T.dx[d][r * 10 + i] / S.x_std[i];
    }
    const [h, dh] = mlpT(x, dx, n, 10, W, 'encoder', 1, H);
    const [code, dcode] = mlpT(g.wall, T.dwall, nWall, 4, W, 'shape_encoder', 2, H);
    for (let i = 0; i < H; i++) {                  // max over the wall nodes, added to every node
      let am = 0;
      for (let r = 1; r < nWall; r++) if (code[r * H + i] > code[am * H + i]) am = r;
      const c = code[am * H + i];
      for (let r = 0; r < n; r++) {
        h[r * H + i] += c;
        for (let d = 0; d < ND; d++) dh[d][r * H + i] += dcode[d][am * H + i];
      }
    }
    const HJ = new Float32Array(n * H), dHJ = dh.map(() => new Float32Array(n * H));
    const hn = new Float32Array(CH * H), dhn = dh.map(() => new Float32Array(CH * H));
    const PI = new Float32Array(CH * H), dPI = dh.map(() => new Float32Array(CH * H));
    const ACC = new Float32Array(CH * H), dACC = dh.map(() => new Float32Array(CH * H));
    const MSG = new Float32Array(CH * H), dMSG = dh.map(() => new Float32Array(CH * H));
    const CAT = new Float32Array(CH * 2 * H), dCAT = dh.map(() => new Float32Array(CH * 2 * H));
    const U1 = new Float32Array(CH * H), dU1 = dh.map(() => new Float32Array(CH * H));
    const U2 = new Float32Array(CH * H), dU2 = dh.map(() => new Float32Array(CH * H));
    const acc = new Float64Array(H), dacc = dh.map(() => new Float64Array(H));
    for (let l = 0; l < layers; l++) {
      const p = `layers.${l}`, nw_ = W[`${p}.norm.weight`], nb_ = W[`${p}.norm.bias`];
      const Wj = W[`${p}.lin_j.weight`], Wi = W[`${p}.lin_i.weight`], bi = W[`${p}.lin_i.bias`], We = W[`${p}.lin_e.weight`];
      const Wm = W[`${p}.msg_out.1.weight`], bm = W[`${p}.msg_out.1.bias`];
      const W1 = W[`${p}.update.0.weight`], b1 = W[`${p}.update.0.bias`], W2 = W[`${p}.update.2.weight`], b2 = W[`${p}.update.2.bias`];
      for (let r0 = 0; r0 < n; r0 += CH) {          // lin_j of every node first: the messages read their neighbours'
        const rows = Math.min(CH, n - r0);
        lnT(h, dh, rows, r0, nw_, nb_, hn, dhn);
        linear(hn, rows, H, Wj, null, H, HJ.subarray(r0 * H, (r0 + rows) * H), false);
        for (let d = 0; d < ND; d++) linear(dhn[d], rows, H, Wj, null, H, dHJ[d].subarray(r0 * H, (r0 + rows) * H), false);
      }
      for (let r0 = 0; r0 < n; r0 += CH) {          // then each chunk's messages and update, in place
        const rows = Math.min(CH, n - r0);
        lnT(h, dh, rows, r0, nw_, nb_, hn, dhn);
        linear(hn, rows, H, Wi, bi, H, PI, false);
        for (let d = 0; d < ND; d++) linear(dhn[d], rows, H, Wi, null, H, dPI[d], false);
        for (let rr = 0; rr < rows; rr++) {
          const r = r0 + rr, pr = rr * H;
          acc.fill(0); for (const a of dacc) a.fill(0);
          for (let j = 0; j < k; j++) {
            const e = (r * k + j) * 2, q = g.nbr[r * k + j] * H, ox = g.offs[e], oy = g.offs[e + 1];
            for (let o = 0; o < H; o++) {
              const v = PI[pr + o] + HJ[q + o] + We[2 * o] * ox + We[2 * o + 1] * oy;
              let gv, sl;
              if (v <= -GLIM) { gv = 0; sl = 0; } else if (v >= GLIM) { gv = v; sl = 1; }
              else { const u = (v + GLIM) * GINV, i = u | 0; gv = GT[i] + (u - i) * GD[i]; sl = GD[i] * GINV; }
              acc[o] += gv;
              if (sl !== 0) for (let d = 0; d < ND; d++) {
                const dv = dPI[d][pr + o] + dHJ[d][q + o] + We[2 * o] * T.doffs[d][e] + We[2 * o + 1] * T.doffs[d][e + 1];
                dacc[d][o] += sl * dv;
              }
            }
          }
          for (let o = 0; o < H; o++) { ACC[pr + o] = acc[o] / k; for (let d = 0; d < ND; d++) dACC[d][pr + o] = dacc[d][o] / k; }
        }
        linear(ACC, rows, H, Wm, bm, H, MSG, false);
        for (let d = 0; d < ND; d++) linear(dACC[d], rows, H, Wm, null, H, dMSG[d], false);
        for (let rr = 0; rr < rows; rr++) {
          CAT.set(hn.subarray(rr * H, rr * H + H), 2 * rr * H); CAT.set(MSG.subarray(rr * H, rr * H + H), 2 * rr * H + H);
          for (let d = 0; d < ND; d++) {
            dCAT[d].set(dhn[d].subarray(rr * H, rr * H + H), 2 * rr * H); dCAT[d].set(dMSG[d].subarray(rr * H, rr * H + H), 2 * rr * H + H);
          }
        }
        linear(CAT, rows, 2 * H, W1, b1, H, U1, false);
        for (let d = 0; d < ND; d++) linear(dCAT[d], rows, 2 * H, W1, null, H, dU1[d], false);
        for (let j = 0; j < rows * H; j++) {
          const sl = gslope(U1[j]);
          U1[j] = gelu(U1[j]);
          for (let d = 0; d < ND; d++) dU1[d][j] *= sl;
        }
        linear(U1, rows, H, W2, b2, H, U2, false);
        for (let d = 0; d < ND; d++) linear(dU1[d], rows, H, W2, null, H, dU2[d], false);
        for (let j = 0; j < rows * H; j++) {
          h[r0 * H + j] += U2[j];
          for (let d = 0; d < ND; d++) dh[d][r0 * H + j] += dU2[d][j];
        }
      }
      if (progress) progress((l + 1) / (layers + 1));
    }
    // forces: pool the normalised features over the wall (mean, max) and all nodes (mean)
    const fw = W['force_norm.weight'], fb = W['force_norm.bias'];
    const pooled = new Float32Array(3 * H), dpooled = dh.map(() => new Float32Array(3 * H));
    const wsum = new Float64Array(H), asum = new Float64Array(H), wmax = new Float64Array(H).fill(-Infinity), wam = new Int32Array(H);
    const dws = dh.map(() => new Float64Array(H)), das = dh.map(() => new Float64Array(H)), dwm = dh.map(() => new Float64Array(H));
    for (let r0 = 0; r0 < n; r0 += CH) {
      const rows = Math.min(CH, n - r0);
      lnT(h, dh, rows, r0, fw, fb, hn, dhn);
      for (let rr = 0; rr < rows; rr++) {
        const r = r0 + rr;
        for (let i = 0; i < H; i++) {
          const v = hn[rr * H + i];
          asum[i] += v; for (let d = 0; d < ND; d++) das[d][i] += dhn[d][rr * H + i];
          if (r < nWall) {
            wsum[i] += v; for (let d = 0; d < ND; d++) dws[d][i] += dhn[d][rr * H + i];
            if (v > wmax[i]) { wmax[i] = v; wam[i] = r; for (let d = 0; d < ND; d++) dwm[d][i] = dhn[d][rr * H + i]; }
          }
        }
      }
    }
    for (let i = 0; i < H; i++) {
      pooled[i] = wsum[i] / nWall; pooled[H + i] = wmax[i]; pooled[2 * H + i] = asum[i] / n;
      for (let d = 0; d < ND; d++) { dpooled[d][i] = dws[d][i] / nWall; dpooled[d][H + i] = dwm[d][i]; dpooled[d][2 * H + i] = das[d][i] / n; }
    }
    const [forces, dforces] = mlpT(pooled, dpooled, 1, 3 * H, W, 'force_head', 2, 2);
    return { forces, dforces: dforces.map(a => [a[0], a[1]]) };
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

  // ---------------------------------------------------------------- Stratford's separation criterion
  // A port of separation.stratford_risk (numpy): the risk that the turbulent boundary layer separates in the
  // pressure rise after the suction peak, from the wall Cp alone; 1 means Stratford says separated.
  const STRATFORD_BETA = 0.39, LE_REGION = 0.3;
  function searchsorted(a, v, right) {               // numpy.searchsorted on an ascending array
    let lo = 0, hi = a.length;
    while (lo < hi) { const m = (lo + hi) >> 1; if (right ? a[m] <= v : a[m] < v) lo = m + 1; else hi = m; }
    return lo;
  }
  function interp(x, xp, fp) {                       // numpy.interp, xp ascending
    const n = xp.length;
    if (!(x > xp[0])) return x === x ? fp[0] : NaN;
    if (x >= xp[n - 1]) return fp[n - 1];
    const j = searchsorted(xp, x, true) - 1;
    return (fp[j + 1] - fp[j]) / (xp[j + 1] - xp[j]) * (x - xp[j]) + fp[j];
  }
  function gradient(f, x) {                          // numpy.gradient(f, x), second order inside, first at the ends
    const n = f.length, d = new Float64Array(n);
    if (n < 2) return d;
    d[0] = (f[1] - f[0]) / (x[1] - x[0]);
    d[n - 1] = (f[n - 1] - f[n - 2]) / (x[n - 1] - x[n - 2]);
    for (let i = 1; i < n - 1; i++) {
      const h1 = x[i] - x[i - 1], h2 = x[i + 1] - x[i];
      d[i] = -h2 / (h1 * (h1 + h2)) * f[i - 1] + (h2 - h1) / (h1 * h2) * f[i] + h1 / (h2 * (h1 + h2)) * f[i + 1];
    }
    return d;
  }
  function logGridAverage(s, v, sEnd, n = 240, width = 0.06) {
    const g = new Float64Array(n), l0 = Math.log10(2e-4), l1 = Math.log10(sEnd);
    for (let i = 0; i < n; i++) g[i] = 10 ** (l0 + (l1 - l0) * i / (n - 1));
    g[0] = 2e-4; g[n - 1] = sEnd;
    const cs = new Float64Array(s.length + 1);
    for (let i = 0; i < s.length; i++) cs[i + 1] = cs[i] + v[i];
    const gx = [], av = [];
    for (let i = 0; i < n; i++) {
      const lo = searchsorted(s, g[i] / (1 + width), false), hi = searchsorted(s, g[i] * (1 + width), true);
      if (hi > lo) { gx.push(g[i]); av.push((cs[hi] - cs[lo]) / (hi - lo)); }
    }
    const out = new Float64Array(n).fill(NaN);
    if (gx.length >= 2) for (let i = 0; i < n; i++) out[i] = interp(g[i], gx, av);
    return [g, out];
  }
  function branchRisk(s0, cp0, x0, Uinf, nu, sStop) {
    const nan = { risk: NaN, risk_le: NaN, cp_min: NaN };
    const s = [], cp = [], xs = [];
    for (let i = 0; i < s0.length; i++) if (s0[i] > 0) { s.push(s0[i]); cp.push(cp0[i]); xs.push(x0[i]); }
    if (s.length < 10) return nan;
    const [g, cpg] = logGridAverage(s, cp, sStop);
    const n = g.length, ue = new Float64Array(n);
    let k = -1;
    for (let i = 0; i < n; i++) {
      ue[i] = Math.sqrt(Math.max(1 - cpg[i], 1e-6));
      if (cpg[i] === cpg[i] && (k < 0 || ue[i] > ue[k])) k = i;
    }
    if (k < 0) return nan;
    if (k >= n - 3) return { risk: 0, risk_le: 0, cp_min: cpg[k] };
    const u0 = ue[k];
    let xEq = 0, prevG = 0, prevF = 0;              // flat-plate length with the peak's momentum thickness
    for (let i = 0; i <= k; i++) {
      const f = (ue[i] / u0) ** 4;
      xEq += 0.5 * (f + prevF) * (g[i] - prevG);
      prevG = g[i]; prevF = f;
    }
    const m = n - k, x = new Float64Array(m), cpb = new Float64Array(m);
    for (let i = 0; i < m; i++) { x[i] = xEq + (g[k + i] - g[k]); cpb[i] = 1 - (ue[k + i] / u0) ** 2; }
    const dcpb = gradient(cpb, x);
    let risk = -Infinity, riskLe = -Infinity;
    for (let i = 0; i < m; i++) {
      const reX = u0 * Uinf * x[i] / nu;
      const r = cpb[i] * Math.sqrt(Math.max(x[i] * dcpb[i], 0)) * (1e-6 * reX) ** -0.1 / STRATFORD_BETA;
      if (!(r <= risk)) risk = r;                     // NaN wins, as numpy's max
      if (interp(g[k + i], s, xs) < LE_REGION && !(r <= riskLe)) riskLe = r;
    }
    return { risk, risk_le: riskLe === -Infinity ? 0 : riskLe, cp_min: cpg[k] };
  }
  // px, py, nx, ny, cp: wall nodes only (any order); normals point into the airfoil. Uinf in m/s, chord 1 m.
  function stratford(px, py, nx, ny, cp, Uinf, nu, teMargin = 0.02) {
    const nw = px.length, idx = Array.from({ length: nw }, (_, i) => i);
    const iu = idx.filter(i => ny[i] < 0).sort((a, b) => px[b] - px[a]);     // upper: trailing edge to nose
    const il = idx.filter(i => !(ny[i] < 0)).sort((a, b) => px[a] - px[b]);  // lower: nose to trailing edge
    const order = iu.concat(il), n = order.length;
    const s = new Float64Array(n), c = new Float64Array(n), x = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      const o = order[i];
      c[i] = cp[o]; x[i] = px[o];
      if (i) s[i] = s[i - 1] + Math.hypot(px[o] - px[order[i - 1]], py[o] - py[order[i - 1]]);
    }
    let k = -1;                                     // stagnation point: highest Cp near the nose
    for (let i = 0; i < n; i++) if (x[i] < 0.1 && (k < 0 || c[i] > c[k])) k = i;
    if (k < 0) for (let i = 0; i < n; i++) if (k < 0 || c[i] > c[k]) k = i;
    const out = {};
    for (const side of ['upper', 'lower']) {
      const ids = [];
      if (side === 'upper') for (let i = k; i >= 0; i--) ids.push(i); else for (let i = k; i < n; i++) ids.push(i);
      const sb = ids.map(i => Math.abs(s[i] - s[k])), xb = ids.map(i => x[i]), cb = ids.map(i => c[i]);
      let sStop = -Infinity, sMax = -Infinity;
      for (let j = 0; j < sb.length; j++) { sMax = Math.max(sMax, sb[j]); if (xb[j] <= 1 - teMargin) sStop = Math.max(sStop, sb[j]); }
      const res = branchRisk(sb, cb, xb, Uinf, nu, sStop === -Infinity ? sMax : sStop);
      for (const [key, v] of Object.entries(res)) out[`${key}_${side}`] = v;
    }
    out.risk = Math.max(...[out.risk_upper, out.risk_lower].filter(v => v === v));
    return out;
  }

  // ---------------------------------------------------------------- how the inputs move with the shape
  // For the gradient: the wall moves with the NACA 4-digit parameters (closed trailing edge, which the AirfRANS
  // meshes follow to 1e-8 chord) and the mesh is morphed with it, as a body-fitted mesh would be: each node moves
  // with its closest wall point, weighted by a smooth factor, 1 at the wall and 0 from MORPH_L chords away. So
  // boundary-layer nodes keep their wall distance and the far field stays put. A contour point is P(s), s in
  // [-1, 1], chordwise station s^2, upper side for s < 0. Port of naca_tangents.py; derivatives per % camber,
  // per tenth of camber position and per % thickness.
  function nacaPoint(M, P, T, s, out) {
    const xc = s * s, a = Math.abs(s);
    const yt = 5 * T * (0.2969 * a - 0.1260 * xc - 0.3516 * xc * xc + 0.2843 * xc * xc * xc - 0.1036 * xc * xc * xc * xc);
    let yc = 0, dyc = 0;
    if (M !== 0) {
      if (xc < P) { yc = M / (P * P) * (2 * P * xc - xc * xc); dyc = 2 * M / (P * P) * (P - xc); }
      else { yc = M / ((1 - P) * (1 - P)) * ((1 - 2 * P) + 2 * P * xc - xc * xc); dyc = 2 * M / ((1 - P) * (1 - P)) * (P - xc); }
    }
    const th = Math.atan(dyc), sg = s < 0 ? 1 : -1;
    out[0] = xc - sg * yt * Math.sin(th); out[1] = yc + sg * yt * Math.cos(th);
    return out;
  }
  function nacaParams(m, p, t) { return [m / 100, (m > 0 ? p : 4) / 10, t / 100]; }
  const NACA_SCALE = [100, 10, 100], NACA_H = 1e-6, MORPH_L = 0.5;
  const morphWeight = s => { if (s >= MORPH_L) return 0; const q = s / MORPH_L; return (1 - q) ** 3 * (1 + 3 * q); };   // Wendland C2
  function closestS(Q, px, py, s0, half) {          // golden-section search for the closest contour point
    const g = (Math.sqrt(5) - 1) / 2, pt = [0, 0];
    let a = Math.max(-1, s0 - half), b = Math.min(1, s0 + half);
    const d2 = s => { nacaPoint(Q[0], Q[1], Q[2], s, pt); return (pt[0] - px) ** 2 + (pt[1] - py) ** 2; };
    for (let it = 0; it < 80; it++) {
      const c = b - g * (b - a), d = a + g * (b - a);
      if (d2(c) < d2(d)) b = d; else a = c;
    }
    return 0.5 * (a + b);
  }
  // the mesh fields nacaTangents reads, from a section's inputs X7 (wall nodes first, nWall of them)
  function meshFromX7(X7, nWall) {
    const n = X7.length / 7, col = (c, len) => { const a = new Float32Array(len); for (let i = 0; i < len; i++) a[i] = X7[i * 7 + c]; return a; };
    return { n, nWall, xs: col(0, n), ys: col(1, n), sdf: col(4, n), nx: col(5, nWall), ny: col(6, nWall) };
  }
  function nacaTangents(G, m, p, t) {
    const n = G.n, nw = G.nWall, Q = nacaParams(m, p, t), pt = [0, 0], q1 = [0, 0], q2 = [0, 0];
    // 1. each wall node's parameter: nearest of a dense sampling, refined
    const NS = 40001, ss = new Float64Array(NS), sx = new Float64Array(NS), sy = new Float64Array(NS);
    for (let i = 0; i < NS; i++) {
      ss[i] = i < 20000 ? -(1 - i / 20000) : (i - 20000) / 20000;
      nacaPoint(Q[0], Q[1], Q[2], ss[i], pt); sx[i] = pt[0]; sy[i] = pt[1];
    }
    const sw = new Float64Array(nw);
    for (let w = 0; w < nw; w++) {
      const X = G.xs[w], Y = G.ys[w];
      let best = 0, bd = Infinity;
      for (let i = 0; i < NS; i++) { const d = (sx[i] - X) ** 2 + (sy[i] - Y) ** 2; if (d < bd) { bd = d; best = i; } }
      sw[w] = closestS(Q, X, Y, ss[best], 2e-4);
    }
    // 2. the contour's motion at fixed parameter, per unit of each parameter
    const moved = (s, k, out) => {
      const a = Q.slice(), b = Q.slice(); a[k] += NACA_H; b[k] -= NACA_H;
      nacaPoint(a[0], a[1], a[2], s, q1); nacaPoint(b[0], b[1], b[2], s, q2);
      out[0] = (q1[0] - q2[0]) / (2 * NACA_H) / NACA_SCALE[k]; out[1] = (q1[1] - q2[1]) / (2 * NACA_H) / NACA_SCALE[k];
      return out;
    };
    const normalAt = (R, s, nx0, ny0, out) => {
      nacaPoint(R[0], R[1], R[2], s + 1e-7, q1); nacaPoint(R[0], R[1], R[2], s - 1e-7, q2);
      let ax = -(q1[1] - q2[1]), ay = q1[0] - q2[0];
      const l = Math.hypot(ax, ay); ax /= l; ay /= l;
      if (ax * nx0 + ay * ny0 < 0) { ax = -ax; ay = -ay; }
      out[0] = ax; out[1] = ay; return out;
    };
    const dpos = new Float64Array(n * 6), dnrm = new Float64Array(nw * 6), na = [0, 0], nb = [0, 0];
    for (let w = 0; w < nw; w++) for (let k = 0; k < 3; k++) {
      if (k === 1 && m === 0) continue;                 // camber position means nothing without camber
      moved(sw[w], k, pt);
      dpos[w * 6 + k] = pt[0]; dpos[w * 6 + 3 + k] = pt[1];
      const a = Q.slice(), b = Q.slice(); a[k] += NACA_H; b[k] -= NACA_H;
      normalAt(a, sw[w], G.nx[w], G.ny[w], na); normalAt(b, sw[w], G.nx[w], G.ny[w], nb);
      dnrm[w * 6 + k] = (na[0] - nb[0]) / (2 * NACA_H) / NACA_SCALE[k];
      dnrm[w * 6 + 3 + k] = (na[1] - nb[1]) / (2 * NACA_H) / NACA_SCALE[k];
    }
    // 3. every other node: its closest wall point's motion dc, weighted by w(wall distance); its wall
    //    distance then changes by -(1 - w) times dc along the direction from the wall point to the node
    const ord = Array.from(sw.keys()).sort((a, b) => sw[a] - sw[b]), rank = new Int32Array(nw);
    ord.forEach((w, i) => { rank[w] = i; });
    const gapAt = w => {
      const i = rank[w], lo = i > 0 ? sw[w] - sw[ord[i - 1]] : 0, hi = i + 1 < nw ? sw[ord[i + 1]] - sw[w] : 0;
      return Math.max(lo, hi);
    };
    const dsdf = new Float64Array(n * 3);
    for (let r = nw; r < n; r++) {
      const X = G.xs[r], Y = G.ys[r];
      let best = 0, bd = Infinity;
      for (let w = 0; w < nw; w++) { const d = (G.xs[w] - X) ** 2 + (G.ys[w] - Y) ** 2; if (d < bd) { bd = d; best = w; } }
      const sc = closestS(Q, X, Y, sw[best], 1.5 * gapAt(best) + 1e-6);
      nacaPoint(Q[0], Q[1], Q[2], sc, pt);
      const ux = X - pt[0], uy = Y - pt[1], l = Math.hypot(ux, uy) || 1e-300, w = morphWeight(G.sdf[r]);
      for (let k = 0; k < 3; k++) {
        if (k === 1 && m === 0) continue;
        moved(sc, k, nb);
        dpos[r * 6 + k] = w * nb[0]; dpos[r * 6 + 3 + k] = w * nb[1];
        dsdf[r * 3 + k] = -(1 - w) * (ux * nb[0] + uy * nb[1]) / l;
      }
    }
    return { dpos, dnrm, dsdf, sWall: sw };
  }

  // ---------------------------------------------------------------- the ensemble and its trust check
  // outs[model][graph] = {forces, fields}, the network's normalised outputs; members[model] = its y/c stats.
  // Aggregates as surrogate_backend does (fields averaged over the graphs each node is in, forces over the
  // graphs, then the models) and runs the trust check of surrogate_backend._trust and designer._apply_trust.
  function ensemble(G, graphs, outs, members, cal, Uin, nu, te) {
    const n = G.n, nw = G.nWall, nm = members.length;
    const cnt = new Float64Array(n);
    graphs.forEach(idx => { for (let i = 0; i < idx.length; i++) cnt[idx[i]] += 1; });
    const per = [], P = [];
    for (let mi = 0; mi < nm; mi++) {
      const S = members[mi], T = new Float64Array(n * 4);
      let cl = 0, cd = 0;
      graphs.forEach((idx, gi) => {
        const o = outs[mi][gi], fl = o.fields;
        for (let r = 0; r < idx.length; r++) for (let c = 0; c < 4; c++) T[idx[r] * 4 + c] += fl[r * 4 + c] * S.y_std[c] + S.y_mean[c];
        cl += o.forces[0] * S.c_std[0] + S.c_mean[0];
        cd += o.forces[1] * S.c_std[1] + S.c_mean[1];
      });
      for (let i = 0; i < n; i++) for (let c = 0; c < 4; c++) T[i * 4 + c] /= cnt[i];
      for (let i = 0; i < nw; i++) { T[i * 4] = 0; T[i * 4 + 1] = 0; }      // no-slip at the wall
      for (let i = 0; i < n; i++) T[i * 4 + 3] = Math.max(T[i * 4 + 3], 0);
      per.push([cl / graphs.length, cd / graphs.length]);
      P.push(T);
    }
    const mean = a => a.reduce((s, v) => s + v, 0) / a.length;
    const std = a => { const m = mean(a); return Math.sqrt(mean(a.map(v => (v - m) ** 2))); };
    const cl = mean(per.map(x => x[0])), cd = mean(per.map(x => x[1]));
    let fsum = 0;
    for (let c = 0; c < 4; c++) {
      let num = 0, den = 0;
      for (let i = 0; i < n; i++) {
        let m1 = 0, m2 = 0;
        for (let k = 0; k < nm; k++) { const v = P[k][i * 4 + c]; m1 += v; m2 += v * v; }
        m1 /= nm; num += Math.max(m2 / nm - m1 * m1, 0); den += m1 * m1;
      }
      fsum += Math.sqrt(num) / Math.max(Math.sqrt(den), 1e-12);
    }
    const spreads = { cl: std(per.map(x => x[0])), cd: std(per.map(x => x[1])), fields: fsum / 4 };
    // Stratford on each model's wall Cp, averaged over the models, on the riskier surface
    const px = Array.from(G.xs.subarray(0, nw)), py = Array.from(G.ys.subarray(0, nw));
    const nx = Array.from(G.nx.subarray(0, nw)), ny = Array.from(G.ny.subarray(0, nw));
    const strat = P.map(T => stratford(px, py, nx, ny, Array.from({ length: nw }, (_, i) => T[i * 4 + 2]), Uin, nu));
    const le = { upper: mean(strat.map(x => x.risk_le_upper)), lower: mean(strat.map(x => x.risk_le_lower)) };
    const side = le.lower > le.upper ? 'lower' : 'upper';
    let cpMin = Infinity;
    for (let i = 0; i < nw; i++) cpMin = Math.min(cpMin, mean(P.map(T => T[i * 4 + 2])));
    const r = { cl, cd, cd_counts: cd * 1e4, ld: cl / cd, per_model: per, spread_cl: spreads.cl, spread_cd: spreads.cd,
                spread_fields: spreads.fields, le_risk: le[side], le_risk_side: side, cp_min: cpMin };
    // the models' mean pressure coefficient at every node (the targets are non-dimensional: p / (0.5 U^2)), and its
    // spread over the models at the wall: the web version's live designs draw their surface pressure and field from these
    const pMean = new Float64Array(n), pStdWall = new Float64Array(nw);
    for (let i = 0; i < n; i++) {
      let m1 = 0, m2 = 0;
      for (let k = 0; k < nm; k++) { const v = P[k][i * 4 + 2]; m1 += v; m2 += v * v; }
      m1 /= nm; pMean[i] = m1;
      if (i < nw) pStdWall[i] = Math.sqrt(Math.max(m2 / nm - m1 * m1, 0));
    }
    Object.defineProperty(r, 'cp_mean', { value: pMean, enumerable: false });       // kept off JSON and the table
    Object.defineProperty(r, 'cp_std_wall', { value: pStdWall, enumerable: false });
    // the flags, worded as the designer words them
    const near = (v, t) => { const s2 = v.toFixed(2); return +s2 === t && v !== t ? v.toFixed(3) : s2; };
    const flags = {};
    if (cal && cal.threshold) {
      const ratios = { cl: spreads.cl / Math.max(cal.cl, 1e-12), cd: spreads.cd / Math.max(cal.cd, 1e-12), fields: spreads.fields / Math.max(cal.fields, 1e-12) };
      const worst = Object.keys(ratios).reduce((a, b) => (ratios[b] > ratios[a] ? b : a));
      r.disagreement = Math.round(ratios[worst] * 1000) / 1000;
      r.disagreement_on = { cl: 'lift', cd: 'drag', fields: 'flow fields' }[worst];
      if (ratios[worst] > cal.threshold)
        flags.disagreement = `the models disagree ${near(ratios[worst], cal.threshold)} times as much as usual on ${r.disagreement_on} (flag above ${cal.threshold})`;
      // Stratford's leading-edge check no longer flags designs (le_risk is still reported)
    }
    // the trailing-edge check: the lift curve has bent over (designer._apply_trust)
    if (te && te.lift_slope_rel != null && isFinite(te.lift_slope_rel)) {
      r.lift_slope_rel = Math.round(te.lift_slope_rel * 1e4) / 1e4;
      const thr = (cal && cal.te_slope) || 0.8;
      if (r.lift_slope_rel < thr)
        flags.te_separation = `trailing-edge separation likely: the lift curve has bent over (its slope is ${near(r.lift_slope_rel, thr)} × 2π per radian, flag below ${thr})`;
    }
    Object.assign(r, { flags: Object.keys(flags), flag_reasons: flags, flag: Object.keys(flags).length > 0,
                       flag_reason: Object.values(flags).join('; ') });
    return r;
  }

  // the ensemble's gradient: outs[model][graph] = {forces, dforces} (forwardT), members[model] = its c stats;
  // Cl and Cd averaged over the graphs then the models, as the forces are; L/D = Cl / Cd of those averages
  function ensembleGrad(outs, members) {
    const nm = outs.length;
    let cl = 0, cd = 0;
    const dcl = [0, 0, 0], dcd = [0, 0, 0];
    outs.forEach((og, mi) => {
      const S = members[mi], ng = og.length;
      og.forEach(o => {
        cl += (o.forces[0] * S.c_std[0] + S.c_mean[0]) / ng / nm;
        cd += (o.forces[1] * S.c_std[1] + S.c_mean[1]) / ng / nm;
        for (let d = 0; d < 3; d++) { dcl[d] += o.dforces[d][0] * S.c_std[0] / ng / nm; dcd[d] += o.dforces[d][1] * S.c_std[1] / ng / nm; }
      });
    });
    const dld = dcl.map((v, d) => (v * cd - cl * dcd[d]) / (cd * cd));
    return { cl, cd, ld: cl / cd, dcl, dcd, dld };
  }

  const api = { gelu, erfc, knnSelf, makeGraph, forward, unpackWeights, unpackGraphs, sectionInputs, stratford, ensemble, nacaTangents, meshFromX7, graphFeatures, graphTangents, forwardT, ensembleGrad, H };
  if (typeof module !== 'undefined' && module.exports) module.exports = api; else root.GNN = api;
})(typeof self !== 'undefined' ? self : this);
