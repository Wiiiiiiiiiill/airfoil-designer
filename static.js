// Web version of the airfoil designer. The page is the app's own; this script, loaded first,
// answers the requests it would send to the designer's server, from files exported in advance
// (data/): a grid of designs scored by the surrogate, the designs checked in CFD, and the CFD runs
// behind the model. With model/ and graphs/ it can also run the surrogate itself (gnn.js, in Web
// Workers) on a section's saved mesh, and sweep the grid's sections over its angles and over Reynolds numbers (other
// Reynolds numbers run the model here on the same saved mesh). Nothing runs on a server, and nothing a visitor does
// leaves their browser, unless the remote compute server is named in data/service.json and answers
// (airfoil_service.py): then the page also sweeps at other angles (meshed there, the model still runs here) and
// queues real CFD checks. The designer itself always stays on the precomputed grid.
(function () {
  'use strict';
  window.STATIC = {};
  const VERSION = ((document.currentScript && document.currentScript.src) || '').split('?')[1] || '';   // ?v=... of this build
  const realFetch = window.fetch.bind(window);
  const D = {};                                   // exported data
  const cache = {};                               // lazily loaded files
  const st = {
    version: 1, designs: [], nextId: 1, last_error: null, session: new Set(), swept: new Set(),
    status: { text: 'Loading the precomputed designs', since: Date.now() / 1000, busy: true },
    optimiser: { running: false, evals: 0, budget: 0, message: '', stop: false, start_id: null, best_id: null, run: 0,
                 path_ids: [], tried_ids: [], escape: null, mode: 'local', best_flagged_id: null, explore_at: null, starts: [] },
  };
  // The leading-edge (Stratford) check no longer flags designs: drop its flag from answers saved before
  function dropLE(d) {
    if (!d || !(d.flags || []).includes('separation')) return d;
    d.flags = d.flags.filter(f => f !== 'separation');
    if (d.flag_reasons) delete d.flag_reasons.separation;
    d.flag = d.flags.length > 0;
    d.flag_reason = Object.values(d.flag_reasons || {}).join('; ');
    return d;
  }
  // Sites exported before the wall-shear data was kept have it only in the app's verdict, in words: rebuild it, so the
  // trailing-edge check is judged here as in the app (an app verdict on that check means the app had the data)
  function revFromWhy(c) {
    if (c.rev || !c.checks || !('te_separation' in c.checks)) return;
    const m = /reversed flow on the upper surface from ([\d.]+) % of the chord, over ([\d.]+) % of it/.exec(c.verdict_why || '');
    c.rev = m ? { rev_upper: +m[2] / 100, rev_upper_x0: +m[1] / 100 } : { rev_upper: 0, rev_upper_x0: null };
  }
  const bump = () => { st.version += 1; };
  const keyOf = (a, m, p, t) => `${(+a).toFixed(3)}|${(+m).toFixed(2)}|${(+p).toFixed(2)}|${(+t).toFixed(2)}`;
  const nearest = (list, v) => list.reduce((b, x) => (Math.abs(x - v) < Math.abs(b - v) ? x : b), list[0]);
  const sleep = ms => new Promise(r => setTimeout(r, ms));
  const json = (obj, status = 200) => new Response(JSON.stringify(obj), { status, headers: { 'Content-Type': 'application/json' } });
  const fail = (msg, status = 400) => json({ ok: false, error: msg }, status);

  // ---------------------------------------------------------------- the remote compute server (airfoil_service.py), if it answers
  // data/service.json (or ?service=<url>) names it. Connected, the page meshes other angles and sections there for the
  // sweeps, and queues real CFD checks; the model still runs in this browser. Not connected: the grid only.
  const REMOTE = 'the remote compute server';
  const SVC = { url: null, ok: false, health: null, error: null, jobs: [], paused: false, cfdMsg: '' };
  const CLIENT = (() => {
    try {
      let c = localStorage.getItem('airfoilClient');
      if (!c) { c = crypto.randomUUID ? crypto.randomUUID() : `${Date.now()}-${Math.random()}`; localStorage.setItem('airfoilClient', c); }
      return c;
    } catch (e) { return `tab-${Date.now()}-${Math.random()}`; }
  })();
  const LIVE = () => SVC.ok;
  async function svc(path, body, timeout = 30000) {
    const ctl = new AbortController(), timer = setTimeout(() => ctl.abort(), timeout);
    try {
      const r = await realFetch(SVC.url + path, body === undefined ? { signal: ctl.signal, cache: 'no-store' }
        : { method: 'POST', signal: ctl.signal, headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
      const j = await r.json().catch(() => ({ ok: false, error: `${REMOTE} answered ${r.status}` }));
      if (!r.ok || j.ok === false) throw new Error(j.error || `${REMOTE} answered ${r.status}`);
      return j;
    } catch (e) {
      if (e.name === 'AbortError') throw new Error(`${REMOTE} did not answer in time`);
      if (e instanceof TypeError) throw new Error(`${REMOTE} is not reachable right now`);
      throw e;
    } finally { clearTimeout(timer); }
  }
  async function svcInit() {
    let url = null;
    try { url = new URLSearchParams(location.search).get('service'); } catch (e) { /* no query string */ }
    if (!url) {
      try { const r = await realFetch('data/service.json', { cache: 'no-store' }); if (r.ok) url = (await r.json()).url; } catch (e) { /* none */ }
    }
    if (!url) return;
    SVC.url = String(url).replace(/\/+$/, '');
    try { SVC.health = await svc('/api/health', undefined, 6000); SVC.ok = !!SVC.health.ok; } catch (e) { SVC.error = e.message; }
  }
  // as the designer keys, labels and range-checks a design (designer.design_key, naca_label, _apply_trust)
  const py4g = v => {           // Python's '%.4g'
    const [mt, ex] = (+v).toExponential(3).split('e'), e = +ex;
    if (e < -4 || e >= 4) return `${mt.replace(/\.?0+$/, '')}e${e < 0 ? '-' : '+'}${String(Math.abs(e)).padStart(2, '0')}`;
    return String(+(+v).toPrecision(4));
  };
  const fmtG = v => String(+(+v).toPrecision(6));        // Python's '%g' for these values
  const designKey = (re, a, m, p, t) => `${py4g(re)}|${(+a).toFixed(3)}|${(+m).toFixed(2)}|${(+p).toFixed(2)}|${(+t).toFixed(2)}`;
  const nacaLabel = (m, p, t) => ([m, p, t].every(v => Math.abs(v - Math.round(v)) < 1e-9) && t < 100
    ? `NACA ${Math.round(m)}${Math.round(p)}${String(Math.round(t)).padStart(2, '0')}` : `NACA ${fmtG(m)}/${fmtG(p)}/${fmtG(t)}`);
  const BOUNDS = { m: [0, 7], p: [0, 7], t: [5, 20] }, RE_RANGE = [2e6, 6e6], AOA_RANGE = [-5, 15];   // designer.py
  const LIMITS = { m: [0, 9.5], p: [0, 9], t: [3, 30], aoa: [-10, 20], re: [2e5, 1e7] };           // airfoil_service.py
  const SWEEP = { max_designs: 8, max_values: 41, max_points: 400, aoa: [-10, 20], re: [0.2e6, 10e6] };
  const r2 = v => Math.round(v * 100) / 100, r3 = v => Math.round(v * 1000) / 1000, re4 = v => +(+v).toPrecision(4);
  function rangeFlag(d) {
    const out = [];
    for (const [k, name] of [['m', 'camber'], ['p', 'camber position'], ['t', 'thickness']]) {
      const [lo, hi] = BOUNDS[k];
      if (!(lo - 1e-9 <= d[k] && d[k] <= hi + 1e-9)) out.push(`${name} ${fmtG(d[k])} (range ${fmtG(lo)}–${fmtG(hi)})`);
    }
    if (!(RE_RANGE[0] <= d.re && d.re <= RE_RANGE[1])) out.push(`Re ${fmtG(d.re / 1e6)} million (range ${fmtG(RE_RANGE[0] / 1e6)}–${fmtG(RE_RANGE[1] / 1e6)})`);
    if (!(AOA_RANGE[0] <= d.aoa && d.aoa <= AOA_RANGE[1])) out.push(`α ${fmtG(d.aoa)}° (range ${fmtG(AOA_RANGE[0])} to ${fmtG(AOA_RANGE[1])})`);
    return out.length ? ('outside the training ranges: ' + out.join(', ')).replace(/-/g, '−') : null;
  }
  function checkSection(x) {    // what the remote compute server accepts
    for (const k of ['m', 'p', 't', 'aoa', 're']) {
      const v = x[k], [lo, hi] = LIMITS[k];
      if (!Number.isFinite(v) || v < lo || v > hi) throw new Error(`${{ m: 'camber', p: 'camber position', t: 'thickness', aoa: 'angle', re: 'Reynolds number' }[k]} must be between ${k === 're' ? `${lo / 1e6} and ${hi / 1e6} million` : `${lo} and ${hi}`}`);
    }
    if (x.m > 0 && x.p < 1) throw new Error('a cambered section needs a camber position of at least 1 tenth');
  }
  const file = async (name, kind = 'json') => {
    if (!cache[name]) cache[name] = realFetch('data/' + name).then(r => {
      if (!r.ok) throw new Error(`data/${name}: ${r.status}`);
      return kind === 'json' ? r.json() : r.arrayBuffer();
    });
    return cache[name];
  };

  const ready = (async () => {
    const [grid, examples, dataset] = await Promise.all([file('grid.json'), file('examples.json'), file('dataset.json')]);
    grid.designs.forEach(dropLE);
    (examples.designs || []).forEach(e => {
      dropLE(e);
      if (e.cfd && e.cfd.source) e.cfd.source = e.cfd.source.replace(/the Mac Pro/g, REMOTE);
      if (e.cfd) revFromWhy(e.cfd);
      if (e.cfd && e.cfd.state === 'done') judge(e, grid.limits);
    });
    D.grid = grid; D.examples = examples; D.dataset = dataset.cases || [];
    D.byKey = new Map(grid.designs.map(d => [keyOf(d.aoa, d.m, d.p, d.t), d]));
    st.settings = { re: grid.re, aoa: grid.aoas.includes(8) ? 8 : grid.aoas[0], limits: grid.limits };      // 8°, Re 2 million
    examples.designs.forEach((e, i) => {
      st.designs.push({ ...e, id: st.nextId++, backend: 'static', created: grid.built, seconds: 0, _src: { kind: 'example', i } });
    });
    st.status = { text: `Ready: ${grid.designs.length} designs precomputed`, since: Date.now() / 1000, busy: false };
    st.sweeps = { running: false, stop: false, done: 0, total: 0, new: 0, failed: 0, message: '', designs: [], polar: null, reynolds: null };
    await svcInit();
    if (LIVE()) {
      st.status = { text: `Ready: ${grid.designs.length} designs precomputed, and remote compute is connected: sweeps at any angle and CFD checks`,
                    since: Date.now() / 1000, busy: false };
      await pollJobs();
      setTimeout(jobsLoop, 10000);
    }
    bump();
  })();

  function addDesign(rec, source, seen = true) {     // seen: this visit reached it (a CFD job's design is not)
    const key = keyOf(rec.aoa, rec.m, rec.p, rec.t);
    const have = st.designs.find(d => d._src.kind === 'grid' && d._src.key === key);
    if (have) { if (seen) markSeen(have); return [have, false]; }
    // the same conditions already here from a CFD job's stored prediction: that design takes the precomputed
    // answer (keeping its number and CFD check), so the table and the sweeps hold one design per condition
    const fullKey = designKey(rec.re, rec.aoa, rec.m, rec.p, rec.t);
    const old = st.designs.find(d => d.key === fullKey && d._src.kind === 'cfd');
    if (old) {
      const keepId = old.id, keepCfd = old.cfd, keepSource = old.source;
      for (const k of Object.keys(old)) delete old[k];
      Object.assign(old, rec, { id: keepId, source: keepSource, backend: 'static', created: new Date().toISOString().slice(0, 19),
                                seconds: 0, _src: { kind: 'grid', key } });
      if (keepCfd) { old.cfd = keepCfd; judge(old, st.settings.limits); }
      if (seen) markSeen(old);
      bump();
      return [old, false];
    }
    const d = { ...rec, id: st.nextId++, source, backend: 'static', created: new Date().toISOString().slice(0, 19),
                seconds: 0, _src: { kind: 'grid', key } };
    st.designs.push(d);
    if (seen) markSeen(d);
    bump();
    return [d, true];
  }
  // the designs estimated, or reached by the optimiser, during this visit: the Optimiser tab's list holds only these
  function markSeen(d) { if (d && !d.error) st.session.add(d.id); }
  function snap(m, p, t, aoa) {
    const A = D.grid.axes;
    m = nearest(A.m, m);
    p = m === 0 ? 0 : nearest(A.p, p);
    t = nearest(A.t, t);
    return { m, p, t, aoa: nearest(D.grid.aoas, aoa) };
  }
  function setInputs(x) {
    for (const k of ['m', 'p', 't']) {
      const el = document.getElementById(k);
      if (el && +el.value !== x[k]) { el.value = x[k]; el.dispatchEvent(new Event('input')); }
    }
  }

  // ---------------------------------------------------------------- the optimiser, over the grid
  // Steepest ascent of L/D with the surrogate's own gradient (forward-mode differentiation through the 5 models,
  // gnn.js forwardT), in grid steps. From x, the ray along the gradient (in units of grid spacing) passes nearest
  // to a few grid sections within the step length; they are tried from the furthest to the nearest, and the search
  // moves to the first that is trusted and better, then lengthens the next step. If none is, it has converged:
  // no section along the gradient beats x. score(ix) gives a design (null off the grid), gradAt(design) its gradient.
  // A flagged start (its L/D cannot be trusted) first moves to the nearest section along its gradient, or against
  // it, that passes every check, whatever its L/D; failing that, to fallback(), the best trusted design known here.
  const SPACING = () => { const A = D.grid.axes, sp = v => (v.length > 1 ? (v[v.length - 1] - v[0]) / (v.length - 1) : 1); return [sp(A.m), sp(A.p), sp(A.t)]; };
  // explore: the climb past the trusted designs, from the best trusted one: it accepts flagged designs (never outside the
  // training ranges), adds to the path and leaves o.best_id alone
  async function ascend(ix, score, gradAt, budget, o, say, fallback, explore = false) {
    const A = D.grid.axes, axes = [A.m, A.p, A.t], feasible = d => d && !d.flag && d.ld != null;
    const ok = explore ? explorable : feasible;
    const counted = new Set(), path = [], steps = [];
    const visit = async c => { const d = await score(c); if (d) counted.add(d.key); return d; };
    const accept = d => { if (o) { d.accepted_run = o.run; if (!explore) o.best_id = d.id; if (!o.path_ids.includes(d.id)) o.path_ids.push(d.id); } };
    const stopped = () => o && o.stop;
    let best = await visit(ix), escape = null;
    if (!best) return { best, path, steps, evals: counted.size, status: 'start flagged' };
    if (o && !explore) o.path_ids = [best.id];
    path.push(best.naca);
    if (!explore && !feasible(best)) {
      const start = best, g = await gradAt(best);
      steps.push({ at: best.naca, ld: best.ld, grad: g.dld });
      const sp = SPACING(), gi = g.dld.map((v, k) => v * sp[k]);
      if (A.m[ix[0]] === 0) gi[1] = 0;
      const norm = Math.hypot(...gi), cands = [], seenC = new Set([ix.join()]);
      if (norm > 1e-9) {
        for (const [sign, reachE] of [[1, 2], [-1, 3]])           // nearest first: stay close to the chosen design
          for (let s = 0.5; s <= reachE + 1e-9; s += 0.01) {
            const c = ix.map((v, k) => Math.min(axes[k].length - 1, Math.max(0, Math.round(v + sign * s * gi[k] / norm))));
            if (!seenC.has(c.join())) { seenC.add(c.join()); cands.push({ c, s: sign * s }); }
          }
      }
      for (const { c, s } of cands) {
        if (counted.size >= budget || stopped()) break;
        if (say) say(best, c, g, s, true);
        const d = await visit(c);
        if (feasible(d)) { ix = c; best = d; escape = 'gradient'; break; }
      }
      if (!escape && stopped()) return { best: start, path, steps, evals: counted.size, status: 'stopped flagged' };
      if (!escape && fallback) {
        const fb = fallback(start);
        if (fb) { ix = fb.ix; best = fb.d; escape = 'best'; }
      }
      if (!escape) return { best: start, path, steps, evals: counted.size, status: 'start flagged' };
      if (o) o.escape = escape;
      path.push(best.naca);
    }
    accept(best);
    let reach = 1.5, status = 'converged';
    outer: while (counted.size < budget && !stopped()) {
      const g = await gradAt(best);
      if (stopped()) break;
      const sp = SPACING();
      const gi = g.dld.map((v, k) => v * sp[k]);                // per grid step
      if (A.m[ix[0]] === 0) gi[1] = 0;                          // no camber: its position does nothing
      gi.forEach((v, k) => { if ((ix[k] === 0 && v < 0) || (ix[k] === axes[k].length - 1 && v > 0)) gi[k] = 0; });
      const norm = Math.hypot(...gi);
      steps.push({ at: best.naca, ld: best.ld, grad: g.dld });
      if (norm < 1e-9) { status = 'stationary'; break; }
      const dir = gi.map(v => v / norm);
      // the sections the ray passes nearest, furthest first, each with the step length that reaches it
      const cands = [], seenC = new Set([ix.join()]);
      for (let s = reach; s > 0; s -= 0.01) {
        const c = ix.map((v, k) => Math.min(axes[k].length - 1, Math.max(0, Math.round(v + s * dir[k]))));
        if (!seenC.has(c.join())) { seenC.add(c.join()); cands.push({ c, s }); }
      }
      let moved = false;
      for (const { c, s } of cands) {
        if (counted.size >= budget || stopped()) { status = stopped() ? 'stopped' : 'budget'; break outer; }
        if (say) say(best, c, g, s);
        const d = await visit(c);
        if (ok(d) && d.ld > best.ld + 1e-6) {
          ix = c; best = d; path.push(d.naca); moved = true;
          reach = Math.min(3, Math.max(1.5, 1.5 * s));
          accept(d);
          break;
        }
      }
      if (!moved) { status = 'converged'; break; }
      status = 'budget';
    }
    if (stopped()) status = 'stopped';
    return { best, path, steps, evals: counted.size, status, escape };
  }
  const explorable = d => d && d.ld != null && !d.error && !(d.flags || []).includes('range');
  // the run's two answers, among every design it scored: the best that passes every check, and the best flagged one,
  // inside the training ranges, that beats it (a candidate for a CFD check)
  function answers(o) {
    const ids = new Set([...o.tried_ids, ...o.path_ids]);
    const ds = st.designs.filter(d => ids.has(d.id) && d.ld != null && !d.error);
    const max = list => list.reduce((b, d) => (!b || d.ld > b.ld ? d : b), null);
    const bt = max(ds.filter(d => !d.flag)), bf = max(ds.filter(d => d.flag && explorable(d) && (!bt || d.ld > bt.ld)));
    o.best_id = bt ? bt.id : null; o.best_flagged_id = bf ? bf.id : null;
    return [bt, bf];
  }
  function answerText(bt, bf) {
    let s = bt ? `Best trusted: ${bt.naca}, L/D ${bt.ld.toFixed(1)}.` : 'No design it scored passes every check.';
    if (bf) s += ` Best flagged, worth a CFD check: ${bf.naca}, L/D ${bf.ld.toFixed(1)} (${(bf.flags || []).map(k => FLAG_WORDS[k] || k).join(', ') || 'flagged'}` +
      (bt ? `; ${bf.ld >= bt.ld ? '+' : '−'}${Math.abs(bf.ld - bt.ld).toFixed(1)} on the trusted one` : '') + ').';
    else s += ' No flagged design it scored beats it.';
    return s;
  }
  const gridIndex = d => { const A = D.grid.axes; return [A.m.indexOf(nearest(A.m, d.m)), A.p.indexOf(nearest(A.p, d.m === 0 ? 4 : d.p)), A.t.indexOf(nearest(A.t, d.t))]; };
  const gridAt = (ix, a) => { const A = D.grid.axes; return D.byKey.get(keyOf(a, A.m[ix[0]], A.m[ix[0]] === 0 ? 0 : A.p[ix[1]], A.t[ix[2]])); };
  const nacaName = x => (x.m === 0 ? `NACA 00${String(Math.round(x.t)).padStart(2, '0')}`
    : [x.m, x.p, x.t].every(v => Math.abs(v - Math.round(v)) < 1e-9) ? `NACA ${Math.round(x.m)}${Math.round(x.p)}${String(Math.round(x.t)).padStart(2, '0')}`
    : `NACA ${+x.m}/${+x.p}/${+x.t}`);
  const FLAG_WORDS = { range: 'outside the training ranges', disagreement: 'the models disagree', separation: 'leading-edge separation risk' };
  const mmss = sec => (sec < 60 ? `${Math.round(sec)} s` : `${Math.floor(sec / 60)} min ${String(Math.round(sec % 60)).padStart(2, '0')} s`);
  const fmtGrad = g => `${g[0] >= 0 ? '+' : '−'}${Math.abs(g[0]).toFixed(2)} per % camber, ${g[1] >= 0 ? '+' : '−'}${Math.abs(g[1]).toFixed(2)} per tenth of position, ` +
    `${g[2] >= 0 ? '+' : '−'}${Math.abs(g[2]).toFixed(2)} per % thickness`;

  // The global search on the web version: 16 seeds spread over the precomputed grid, and a climb from each over the grid
  // itself, read from the saved answers (no model runs, so the whole search takes seconds). Each step moves to the best of
  // the neighbouring grid sections (one grid step in any of camber, position and thickness, diagonals included) that
  // passes every check and beats the section it is at; a climb ends at a local optimum of the grid. A flagged seed first
  // moves to its best neighbour that passes every check (no climb if none does). A climb that reaches a section on an
  // earlier climb's path joins it: from there it would follow that climb (the steps are deterministic), so it ends where
  // that climb ended. From the best end, the climb goes on past the trusted designs (flagged neighbours allowed, never
  // outside the training ranges): candidates for a CFD check.
  // Seeds: a Sobol sequence in 3 dimensions (Joe and Kuo's direction numbers) with a random digital shift (the
  // scramble), mapped to grid indices; a section met twice is skipped, so the seeds are 16 sections. Sample 1 has the
  // shift every run so far used; sample k the k-th shift of the same generator, so each sample is new and repeatable.
  const GLOBAL_SEEDS = 16;
  function sobol3(n, sample = 1) {
    const V = [[], [], []];
    for (let k = 0; k < 32; k++) V[0][k] = (2 ** (31 - k)) >>> 0;
    V[1][0] = 2 ** 31;
    for (let k = 1; k < 32; k++) V[1][k] = (V[1][k - 1] ^ (V[1][k - 1] >>> 1)) >>> 0;                    // s = 1, a = 0
    V[2][0] = 2 ** 31; V[2][1] = 3 * 2 ** 30;
    for (let k = 2; k < 32; k++) V[2][k] = (V[2][k - 2] ^ (V[2][k - 2] >>> 2) ^ V[2][k - 1]) >>> 0;     // s = 2, a = 1
    let seed = 0;
    const rnd = () => { seed = (seed + 0x6D2B79F5) | 0; let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return (t ^ (t >>> 14)) >>> 0; };
    for (let k = 1; k < sample; k++) { rnd(); rnd(); rnd(); }
    const shift = [rnd(), rnd(), rnd()], out = [];
    let x = [0, 0, 0];
    for (let i = 0; i < n; i++) {
      out.push(x.map((v, d) => ((v ^ shift[d]) >>> 0) / 4294967296));
      let c = 0, m = i;
      while (m & 1) { m >>= 1; c++; }
      x = x.map((v, d) => (v ^ V[d][c]) >>> 0);
    }
    return out;
  }
  async function globalGrid(o, a, sample = 1) {
    const A = D.grid.axes, axes = [A.m, A.p, A.t], t0 = Date.now();
    const all = D.grid.designs.filter(d => d.aoa === a && d.ld != null && !d.error);
    const trusted = d => d && !d.flag && d.ld != null && !d.error;
    const read = new Set(), recAt = ix => { const r = gridAt(ix, a); if (r && r.ld != null && !r.error) { read.add(r.key); return r; } return null; };
    o.budget = all.length;
    // the seeds
    const seeds = [], seen = new Set();
    for (const u of sobol3(4 * GLOBAL_SEEDS, sample)) {
      const ix = u.map((v, k) => Math.min(axes[k].length - 1, Math.floor(v * axes[k].length)));
      const r = recAt(ix);
      if (!r || seen.has(r.key)) continue;
      seen.add(r.key); seeds.push(r);
      if (seeds.length === GLOBAL_SEEDS) break;
    }
    const table = r => { const [d] = addDesign(r, 'optimiser'); if (!o.tried_ids.includes(d.id)) o.tried_ids.push(d.id); return d; };
    for (const [i, r] of seeds.entries()) {
      const d = table(r);
      o.seeds.push({ id: d.id, naca: d.naca, ld: Math.round(d.ld * 100) / 100, trusted: trusted(d), n: i + 1 });
      o.evals = read.size;
      o.message = `Global search over the grid (Sobol sample ${sample}): seed ${i + 1} of ${seeds.length}, ${d.naca}`;
      o.progress = 0.25 * (i + 1) / seeds.length;
      bump(); await sleep(40);
    }
    // the best neighbour of a section that ok() accepts and that beats it (any L/D with beat false)
    const neighbourBest = (r, ok, beat = true) => {
      const [i, j, k] = gridIndex(r), js = A.m[i] === 0 ? axes[1].map((_, q) => q) : [j - 1, j, j + 1];
      let best = null;
      for (let di = -1; di <= 1; di++) for (const jj of js) for (let dk = -1; dk <= 1; dk++) {
        const c = [i + di, jj, k + dk];
        if (c.some((v, q) => v < 0 || v >= axes[q].length)) continue;
        const n = recAt(c);
        if (!n || n.key === r.key || !ok(n) || (beat && n.ld <= r.ld + 1e-9)) continue;
        if (!best || n.ld > best.ld) best = n;
      }
      return best;
    };
    const onPath = new Map();                     // design id -> the climb whose path holds it
    const order = seeds.map((r, i) => i).sort((p, q) => (!trusted(seeds[p]) - !trusted(seeds[q])) || seeds[q].ld - seeds[p].ld);
    for (const si of order) {
      if (o.stop) break;
      const r0 = seeds[si], d0 = table(r0), ci = o.climbs.length;
      const c = { seed_id: d0.id, seed: d0.naca, seed_n: si + 1, path_ids: [d0.id], escape: null, status: 'running', joined: null,
                  end_id: null, reached_id: null, steps: 0, group: null };
      o.climbs.push(c); o.climb_now = ci; o.path_ids = c.path_ids; o.start_id = d0.id; o.escape = null;
      let cur = r0, curD = d0;
      const step = async r => { const d = table(r); c.path_ids.push(d.id); c.steps = c.path_ids.length - 1; cur = r; curD = d; o.evals = read.size;
        o.message = `Global search over the grid: climb ${ci + 1} of ${seeds.length}, from seed ${si + 1} (${d0.naca}), now at ${d.naca}, L/D ${d.ld.toFixed(1)}`;
        bump(); await sleep(90); };
      if (!trusted(r0)) {
        const e = neighbourBest(r0, trusted, false);
        if (!e) { c.status = 'no trusted design near it'; bump(); continue; }
        c.escape = o.escape = 'neighbour';
        await step(e);
      }
      while (!onPath.has(curD.id)) {
        const n = neighbourBest(cur, trusted);
        if (!n || o.stop) break;
        await step(n);
      }
      if (onPath.has(curD.id)) {
        const j = onPath.get(curD.id);
        Object.assign(c, { status: 'joined', joined: j, end_id: o.climbs[j].end_id, reached_id: curD.id });
      } else {
        Object.assign(c, { status: o.stop ? 'stopped' : 'converged', end_id: curD.id, reached_id: curD.id });
      }
      for (const id of c.escape ? c.path_ids.slice(1) : c.path_ids) if (!onPath.has(id)) onPath.set(id, ci);
      o.progress = 0.25 + 0.7 * o.climbs.length / seeds.length;
      bump();
    }
    o.climb_now = null;
    const done = o.climbs.filter(c => c.end_id != null), byId = id => st.designs.find(d => d.id === id);
    const ends = [...new Set(done.map(c => c.end_id))].sort((p, q) => byId(q).ld - byId(p).ld);
    o.groups = ends.map(e => ({ end_id: e, naca: byId(e).naca, ld: Math.round(byId(e).ld * 100) / 100, n: 0, converged: false }));
    const final = c => { while (c.status === 'joined') c = o.climbs[c.joined]; return c.status; };
    for (const c of done) { c.group = ends.indexOf(c.end_id); o.groups[c.group].n += 1; o.groups[c.group].converged ||= final(c) === 'converged'; }
    let tail = '';
    if (o.groups.length) {
      const winEnd = o.groups[0].end_id, wi = o.climbs.findIndex(c => c.reached_id === winEnd && c.status !== 'joined');
      o.win_climb = wi; o.path_ids = [...o.climbs[wi].path_ids]; o.start_id = o.climbs[wi].seed_id; o.escape = o.climbs[wi].escape;
      o.best_id = winEnd;
      // past the trusted designs, from the best end
      if (!o.stop) {
        o.explore_at = o.path_ids.length;
        const from = D.byKey.get(byId(winEnd)._src.key);
        let cur = from;
        for (;;) {
          const n = neighbourBest(cur, explorable);
          if (!n) break;
          const d = table(n); o.path_ids.push(d.id); cur = n; o.evals = read.size;
          o.message = `Global search over the grid: past the trusted designs, at ${d.naca}, L/D ${d.ld.toFixed(1)}`;
          bump(); await sleep(90);
        }
        const reached = cur === from ? null : cur;
        tail = reached ? ` Past the trusted designs the climb reached ${reached.naca}, L/D ${reached.ld.toFixed(1)}${reached.flag ? ' (flagged)' : ''}.`
          : ' Past the trusted designs, no neighbouring section was better.';
      }
    }
    const [bt, bf] = answers(o);
    const lost = o.climbs.filter(c => c.end_id == null).length, joined = done.filter(c => c.status === 'joined').length;
    const nFl = o.seeds.filter(s => !s.trusted).length;
    o.message = (o.stop ? 'Stopped. ' : '') + `Global search over the precomputed grid at α ${a}°: ${seeds.length} seeds (Sobol sample ${sample} over the grid), ` +
      `${nFl} of them flagged, and a climb from each over the grid, every step to the best neighbouring section that passes every check and beats it, ` +
      `read from the saved answers. ` + (o.groups.length ? `They ended at ${o.groups.length} section${o.groups.length === 1 ? '' : 's'}: ` +
      o.groups.map(g => `${g.naca} (L/D ${g.ld.toFixed(1)}): ${g.n} seed${g.n === 1 ? '' : 's'}`).join('; ') +
      (joined ? ` (${joined} climb${joined === 1 ? '' : 's'} joined an earlier one on the way)` : '') + '.' : 'No climb reached a section that passes every check.') +
      (lost ? ` ${lost} flagged seed${lost === 1 ? '' : 's'} had no neighbour passing every check.` : '') +
      `${tail} ${answerText(bt, bf)} ${read.size} of the ${all.length} sections read, in ${mmss((Date.now() - t0) / 1000)}.`;
    o.evals = read.size;
    if (!o.stop) o.progress = 1;
  }

  // Local search, from the saved answers (Optimise): one climb of the global search's kind, from the Designer tab's
  // section, each step to the best neighbouring grid section that passes every check and beats it, then on past the
  // trusted designs. No model runs, so it is instant; Run it in your browser follows the gradient instead (below).
  async function localGrid(o, a, from, note) {
    const A = D.grid.axes, axes = [A.m, A.p, A.t], t0 = Date.now();
    const all = D.grid.designs.filter(d => d.aoa === a && d.ld != null && !d.error);
    const trusted = d => d && !d.flag && d.ld != null && !d.error;
    const read = new Set(), recAt = ix => { const r = gridAt(ix, a); if (r && r.ld != null && !r.error) { read.add(r.key); return r; } return null; };
    const neighbourBest = (r, ok, beat = true) => {
      const [i, j, k] = gridIndex(r), js = A.m[i] === 0 ? axes[1].map((_, q) => q) : [j - 1, j, j + 1];
      let best = null;
      for (let di = -1; di <= 1; di++) for (const jj of js) for (let dk = -1; dk <= 1; dk++) {
        const c = [i + di, jj, k + dk];
        if (c.some((v, q) => v < 0 || v >= axes[q].length)) continue;
        const n = recAt(c);
        if (!n || n.key === r.key || !ok(n) || (beat && n.ld <= r.ld + 1e-9)) continue;
        if (!best || n.ld > best.ld) best = n;
      }
      return best;
    };
    o.budget = all.length;
    const table = r => { const [d] = addDesign(r, 'optimiser'); if (!o.tried_ids.includes(d.id)) o.tried_ids.push(d.id); return d; };
    const r0 = recAt(gridIndex(from));
    if (!r0) { o.message = `${note}${nacaName(from)} at ${a}° was not precomputed.`; return; }
    let cur = r0, d0 = table(r0);
    o.start_id = d0.id; o.path_ids = [d0.id]; o.evals = read.size;
    const step = async (r, what) => {
      const d = table(r); o.path_ids.push(d.id); cur = r; o.evals = read.size;
      o.progress = Math.min(0.92, 0.1 + 0.12 * o.path_ids.length);
      o.message = `Local search over the grid from ${d0.naca}: ${what} ${d.naca}, L/D ${d.ld.toFixed(1)}`;
      bump(); await sleep(250);
    };
    o.message = `${note}Local search over the grid from ${d0.naca}, L/D ${d0.ld.toFixed(1)}`; o.progress = 0.1; bump(); await sleep(250);
    let head = '';
    if (!trusted(r0)) {
      const e = neighbourBest(r0, trusted, false);
      if (!e) {
        o.message = `${note}${d0.naca} is flagged, and none of its neighbouring sections passes every check: start from a trusted design.`;
        return;
      }
      o.escape = 'neighbour';
      head = `${d0.naca} is flagged, so the climb first went to its best neighbour that passes every check, ${nacaName(e)}. `;
      await step(e, 'first to the best trusted neighbour,');
    }
    for (;;) {
      const n = neighbourBest(cur, trusted);
      if (!n || o.stop) break;
      await step(n, 'now at');
    }
    const best = st.designs.find(d => d.id === o.path_ids[o.path_ids.length - 1]);
    best.accepted_run = o.run; o.best_id = best.id;
    const pathTo = o.path_ids.length;
    let tail = '';
    if (!o.stop) {                       // past the trusted designs, from the best trusted one
      o.explore_at = pathTo;
      for (;;) {
        const n = neighbourBest(cur, explorable);
        if (!n || o.stop) break;
        await step(n, 'past the trusted designs, at');
      }
      const end = st.designs.find(d => d.id === o.path_ids[o.path_ids.length - 1]);
      tail = end.id === best.id ? ' Past the trusted designs, no neighbouring section was better.'
        : ` Past the trusted designs the climb reached ${end.naca}, L/D ${end.ld.toFixed(1)}${end.flag ? ' (flagged)' : ''}.`;
    }
    const [bt, bf] = answers(o), names = o.path_ids.map(id => st.designs.find(d => d.id === id).naca);
    const nSteps = pathTo - 1;
    o.message = (o.stop ? 'Stopped. ' : '') + note + head + `Local search over the precomputed grid at α ${a}°, from ${d0.naca}: ` +
      `${nSteps} step${nSteps === 1 ? '' : 's'}, each to the best neighbouring section that passes every check and beats it, read from the saved answers. ` +
      (o.stop ? `Best so far: ${best.naca}, L/D ${best.ld.toFixed(1)}.` : `Converged at ${best.naca}, L/D ${best.ld.toFixed(1)}: no neighbouring section is better and trusted.`) +
      `${tail} ${answerText(bt, bf)} Path: ${names.join(' → ')}; ${read.size} of the ${all.length} sections read, in ${mmss((Date.now() - t0) / 1000)}.`;
    if (!o.stop) o.progress = 1;
  }

  async function optimise(budget, live, from, mode = 'local', sample = 1) {
    const o = st.optimiser, a = st.settings.aoa;
    Object.assign(o, { running: true, evals: 0, budget, stop: false, message: 'Starting', start_id: null, best_id: null,
                       run: o.run + 1, live: !!live, frac: 0, started: Date.now(), reused: 0, finished: 0, phase: '', grad: null,
                       path_ids: [], tried_ids: [], escape: null, mode, best_flagged_id: null, explore_at: null, starts: [],
                       seeds: [], climbs: [], groups: [], win_climb: null, climb_now: null, progress: null,
                       sample: mode === 'global' ? sample : null });
    bump();
    if (mode === 'global') {
      st.status = { text: 'Optimiser: climbs over the precomputed grid', since: Date.now() / 1000, busy: true }; bump();
      try { await globalGrid(o, a, sample); } catch (e) { o.message = `The global search failed: ${e.message}`; }
      o.running = false;
      o.climb_now = null;
      st.status = { text: 'Optimiser finished (global search over the grid)', since: Date.now() / 1000, busy: false };
      bump();
      return;
    }
    const feasible = d => d && !d.flag && d.ld != null;
    const trustedHere = () => st.designs.filter(d => d._src.kind === 'grid' && d.aoa === a && feasible(d));
    const here = trustedHere();
    // the Designer tab's section, on the precomputed grid; else the best trusted design here, else NACA 2412
    let note = '';
    if (from && [from.m, from.p, from.t].every(v => Number.isFinite(+v))) {
      const want = { m: +from.m, p: +from.p, t: +from.t }, on = snap(want.m, want.p, want.t, a);
      const same = on.m === want.m && on.t === want.t && (want.m === 0 || on.p === want.p);
      if (!same) note = `${nacaName(want)} is not on the precomputed grid, so it starts from the nearest grid section, ${nacaName(on)}. `;
      from = on;
    } else {
      from = here.length ? here.reduce((b, d) => (d.ld > b.ld ? d : b)) : { m: 2, p: 4, t: 12 };
    }
    if (!live) {                         // Optimise: the saved answers only, no model runs
      st.status = { text: 'Optimiser: a climb over the precomputed grid', since: Date.now() / 1000, busy: true }; bump();
      try { await localGrid(o, a, from, note); } catch (e) { o.message = `The local search failed: ${e.message}`; }
      o.running = false;
      st.status = { text: 'Optimiser finished (local search over the grid)', since: Date.now() / 1000, busy: false };
      bump();
      return;
    }
    const start = gridIndex(from);
    const fallback = s => {
      const ok = trustedHere().filter(d => d.id !== s.id);
      if (ok.length) { const d = ok.reduce((b, x) => (x.ld > b.ld ? x : b)); return { ix: gridIndex(d), d }; }
      const ix = gridIndex({ m: 2, p: 4, t: 12 }), rec = gridAt(ix, a);
      if (rec && feasible(rec) && rec.key !== s.key) return { ix, d: addDesign(rec, 'optimiser')[0] };
      return null;
    };
    const seen = new Set();
    const score = async ix => {
      const rec = gridAt(ix, a);
      if (!rec) return null;
      if (!seen.has(rec.key)) { seen.add(rec.key); o.evals = seen.size; }
      const [d, isNew] = addDesign(rec, 'optimiser');
      if (o.start_id == null) o.start_id = d.id;
      if (!o.tried_ids.includes(d.id)) o.tried_ids.push(d.id);
      if (!live) { await sleep(isNew ? 350 : 60); return d; }          // paced, so the search can be watched
      o.phase = `computing ${rec.naca}`; o.frac = 0; bump();
      const res = await browserResult(rec, f => { o.frac = f; bump(); });
      if (res.cached) o.reused += 1; else markBrowser(d, res);
      o.finished += 1;
      return d;
    };
    const gradAt = async d => {
      const rec = D.byKey.get(d.key) || d;
      o.phase = `differentiating the models at ${d.naca}`; o.frac = 0;
      o.message = `At ${d.naca} (L/D ${d.ld.toFixed(1)}): computing the gradient of L/D in your browser`;
      bump();
      const g = await browserGradient(rec, f => { o.frac = f; bump(); });
      o.grad = { at: d.naca, dld: g.dld, seconds: g.cached ? null : g.seconds };
      bump();
      return g;
    };
    const say = (best, c, g, delta, escaping) => {
      const cand = gridAt(c, a);
      o.message = escaping
        ? `${best.naca} is flagged (${(best.flags || []).map(k => FLAG_WORDS[k] || k).join(', ') || 'flagged'}): ` +
          `${live ? 'computing' : 'trying'} ${cand ? cand.naca : '...'}, ${Math.abs(delta).toFixed(2)} grid steps ${delta > 0 ? 'along' : 'against'} its gradient, for a design that passes every check`
        : `At ${best.naca} (L/D ${best.ld.toFixed(1)}), gradient ${fmtGrad(g.dld)}. ` +
          `${live ? 'Computing' : 'Trying'} ${cand ? cand.naca : '...'}${live ? ' in your browser' : ''}, ${delta.toFixed(2)} grid steps along it`;
      bump();
    };
    st.status = { text: `Optimiser: gradients${live ? ' and designs' : ''} computed in your browser`, since: Date.now() / 1000, busy: true };
    let r, ex = null;
    try {
      o.message = `${note}Starting from ${nacaName(from)}`; bump();
      r = await ascend(start, score, gradAt, budget, o, say, fallback);
      // past the trusted designs, from the best trusted one: flagged designs are candidates for a CFD check
      if (!o.stop && r.best && (r.status === 'converged' || r.status === 'stationary') && r.evals < budget) {
        o.explore_at = o.path_ids.length;
        const say2 = (best, c, g, delta) => {
          const cand = gridAt(c, a);
          o.message = `Past the trusted designs, at ${best.naca} (L/D ${best.ld.toFixed(1)}): ${live ? 'computing' : 'trying'} ` +
            `${cand ? cand.naca : '...'}, ${delta.toFixed(2)} grid steps along the gradient`;
          bump();
        };
        ex = await ascend(gridIndex(r.best), score, gradAt, budget - r.evals, o, say2, null, true);
      }
    } catch (e) {
      r = { error: e };
    }
    const took = mmss((Date.now() - o.started) / 1000);
    if (r.error) {
      o.message = o.stop ? `Stopped after ${took}.` : `The model could not run here: ${r.error.message}.`;
    } else if (r.status === 'stopped flagged') {
      o.message = note + `Stopped at ${r.best.naca}, which is flagged, before finding a section that passes every check.`;
    } else if (r.status === 'start flagged') {
      o.message = note + `${r.best ? r.best.naca : 'The start design'} is flagged, and no design passing every check was found near it ` +
        'or at this angle: start from a trusted design, or raise the budget';
    } else {
      const b = r.best;
      b.accepted_run = o.run; o.best_id = b.id;
      if (r.escape) {
        const s0 = st.designs.find(d => d.id === o.start_id), e1 = st.designs.find(d => d.id === o.path_ids[1]);
        note += `${s0 ? s0.naca : 'The start'} is flagged, so the search went first to ${e1 ? e1.naca : '?'}, ` +
          (r.escape === 'gradient' ? 'the nearest section along its gradient that passes every check. '
            : 'the best trusted design at this angle (none along its gradient passed every check). ');
      }
      o.message = note + (r.status === 'stopped' ? `Stopped. Best: ${b.naca}, L/D ${b.ld.toFixed(1)}`
        : r.status === 'converged' ? `Converged on the grid: ${b.naca}, L/D ${b.ld.toFixed(1)}: no section along its gradient is better and trusted`
        : r.status === 'stationary' ? `Converged: ${b.naca}, L/D ${b.ld.toFixed(1)}, where the gradient points out of the grid's bounds`
        : `Budget used. Best: ${b.naca}, L/D ${b.ld.toFixed(1)}`);
      if (ex && ex.best) o.message += ex.best.key === b.key ? '. Past the trusted designs, no step along the gradient was better'
        : `. Past the trusted designs the climb reached ${ex.best.naca}, L/D ${ex.best.ld.toFixed(1)}${ex.best.flag ? ' (flagged)' : ''}`;
      const [bt, bf] = answers(o);
      o.message += `. ${answerText(bt, bf).replace(/\.$/, '')}`;
      const nSteps = r.steps.length + (ex ? ex.steps.length : 0), nEvals = r.evals + (ex ? ex.evals : 0);
      o.message += `. Path: ${r.path.concat(ex ? ex.path.slice(1) : []).join(' → ')}; ${nSteps} gradient${nSteps === 1 ? '' : 's'} and ${nEvals} design${nEvals === 1 ? '' : 's'}`;
      if (live) {
        o.message += `, all computed in your browser in ${took}` + (o.reused ? ` (${o.reused} design${o.reused === 1 ? '' : 's'} computed earlier in this visit).` : '.');
        if (r.status !== 'stopped') {         // the same search on the saved answers, with the same gradients
          try {
            const saved = await ascend(start, async ix => gridAt(ix, a), async d => {
              if (!grads.has(d.key)) throw new Error('uncached');
              return grads.get(d.key);
            }, budget, null, null, s => { const f = fallback(s); return f && { ix: f.ix, d: gridAt(f.ix, a) }; });
            o.message += saved.best && saved.best.key === b.key && saved.path.join() === r.path.join()
              ? ' Same path and same result as with the saved answers.'
              : ` With the saved answers the search goes ${saved.path.join(' → ')} instead.`;
          } catch (e) {
            o.message += ' With the saved answers the search would leave this path, so it was not compared.';
          }
        }
      } else {
        o.message += ` in ${took} (the gradients computed in your browser, the designs read from the saved answers).`;
      }
    }
    o.running = false; o.frac = 0; o.phase = '';
    st.status = { text: `Optimiser finished (${took})`, since: Date.now() / 1000, busy: false };
    bump();
  }

  // ---------------------------------------------------------------- designs off the saved answers: sweeps
  // A grid section at one of the grid's angles has a saved mesh (graphs/), which does not depend on Re: at another
  // Reynolds number the 5 models run here on it, with the trust check (browserDesign). Another angle or section is
  // meshed on the remote compute server (about a minute), which sends the web version's 4 graphs; the models again run
  // here (liveDesign). Connected, the remote compute server also draws the pressure field from the models' nodal Cp
  // (scipy, as the desktop app does). Designs on the precomputed grid are read as before.
  let liveBusy = false, liveStop = false;
  const macproSurfaces = new Map();                   // CFD job -> its surface pressure (a promise)
  const say = (text, busy = true) => { st.status = { text, since: Date.now() / 1000, busy }; bump(); };
  function gridRecord(x) {
    if (x.re !== D.grid.re || !D.grid.aoas.includes(x.aoa)) return null;
    const rec = D.byKey.get(keyOf(x.aoa, x.m, x.m === 0 ? 0 : x.p, x.t));
    return rec || null;
  }
  const onGridSection = x => {          // a section the grid has (any angle, any Re)
    const A = D.grid.axes;
    return A.m.includes(x.m) && A.t.includes(x.t) && (x.m === 0 || A.p.includes(x.p));
  };
  const savedMesh = x => !!D.grid.browser && D.grid.aoas.includes(x.aoa) && onGridSection(x);
  async function meshOnMacPro(x, tell) {
    let r = await svc('/api/mesh', { aoa: x.aoa, m: x.m, p: x.p, t: x.t });
    const t0 = Date.now(), name = r.name;
    while (r.state !== 'done') {
      if (liveStop) throw new Error('stopped');
      if (r.state === 'failed') throw new Error(`meshing ${x.naca} at ${fmtG(x.aoa)}° failed on ${REMOTE}: ${String(r.error || '').trim().split('\n').slice(-2).join(' ')}`);
      if (Date.now() - t0 > 20 * 60000) throw new Error(`meshing on ${REMOTE} took more than 20 minutes`);
      tell(`Meshing ${x.naca} at α ${fmtG(x.aoa)}° on ${REMOTE}: ${r.state === 'queued' ? 'waiting for a free slot' : 'blockMesh and conversion'}, ${Math.round((Date.now() - t0) / 1000)} s`);
      await sleep(1500);
      r = await svc(`/api/mesh/${encodeURIComponent(name)}`, undefined, 15000);
    }
    tell(`Downloading the mesh of ${x.naca} from ${REMOTE}`);
    const graphs = await svc(`/api/graphs/${encodeURIComponent(name)}.json`, undefined, 60000);
    return { graphs, mesh_s: (Date.now() - t0) / 1000 };
  }
  const b64f32 = a => {
    const u8 = new Uint8Array(Float32Array.from(a).buffer);
    let s = '';
    for (let i = 0; i < u8.length; i += 0x8000) s += String.fromCharCode.apply(null, u8.subarray(i, i + 0x8000));
    return btoa(s);
  };
  // dataset_view.surface_json: the wall as one contour, upper trailing edge -> leading edge -> lower trailing edge
  function wallOrder(G) {
    const iu = [], il = [];
    for (let i = 0; i < G.nWall; i++) (G.ny[i] < 0 ? iu : il).push(i);
    iu.sort((a, b) => G.xs[b] - G.xs[a]);
    il.sort((a, b) => G.xs[a] - G.xs[b]);
    return [iu.concat(il), iu.length];
  }
  async function liveSurfaceAndField(d, extra, picture = true) {
    const G = extra.mesh, cp = extra.cp_mean, rd = (v, k) => Math.round(v * 10 ** k) / 10 ** k;
    const [order, nUp] = wallOrder(G);
    Object.defineProperty(d, '_surface', { value: { x: order.map(i => rd(G.xs[i], 5)), y: order.map(i => rd(G.ys[i], 5)),
      cp: order.map(i => rd(cp[i], 4)), n_upper: nUp, std: order.map(i => rd(extra.cp_std_wall[i], 4)) }, writable: true });
    d.surface = true;
    if (!picture || !LIVE()) {   // the picture is drawn on the remote compute server; the numbers and the surface Cp stand without it
      d.field_error = picture ? 'not connected' : 'not drawn by a sweep';
      return;
    }
    const [x0, x1, y0, y1] = [-0.5, 1.5, -0.5, 0.5], pad = 0.05, xs = [], ys = [], cs = [];
    for (let i = 0; i < G.n; i++) {
      const x = G.xs[i], y = G.ys[i];
      if (x > x0 - pad && x < x1 + pad && y > y0 - pad && y < y1 + pad) { xs.push(x); ys.push(y); cs.push(cp[i]); }
    }
    try {
      const f = await svc('/api/field', { x: b64f32(xs), y: b64f32(ys), cp: b64f32(cs), outline_x: b64f32(order.map(i => G.xs[i])),
                                          outline_y: b64f32(order.map(i => G.ys[i])), nx: 320, ny: 160 }, 60000);
      const bin = atob(f.data), u8 = new Uint8Array(bin.length);
      for (let i = 0; i < bin.length; i++) u8[i] = bin.charCodeAt(i);
      Object.defineProperty(d, '_field', { value: u8.buffer, writable: true });
      d.field = f.meta;
    } catch (e) { d.field_error = e.message; }       // the numbers stand without the picture
  }
  // one design at (re, aoa, m, p, t): from the table, from the grid, from its saved mesh, or meshed on the remote
  // compute server; the last two computed here
  async function liveDesign(x, source, force, tell = text => say(text)) {
    checkSection(x);
    const key = designKey(x.re, x.aoa, x.m, x.p, x.t), naca = nacaLabel(x.m, x.p, x.t);
    const have = st.designs.find(d => d.key === key && !d.error && d.cl != null);
    if (have && !force) { markSeen(have); return [have, false]; }
    const grid = gridRecord(x);
    if (grid && !force) return addDesign(grid, source);
    if (savedMesh(x)) return browserDesign(x, source, tell, force);
    const t0 = performance.now();
    const m = await meshOnMacPro({ ...x, naca }, tell);
    if (liveStop) throw new Error('stopped');
    return computeHere(x, key, naca, source, { graphs: m.graphs }, m.mesh_s, t0, tell, force ? have : null);
  }
  // a grid section at a grid angle, at another Reynolds number: the 5 models here, on its saved mesh
  // force: score it again here even if the table or the precomputed grid has it (a sweep's first pass in a visit)
  async function browserDesign(x, source, tell = text => say(text), force = false) {
    const key = designKey(x.re, x.aoa, x.m, x.p, x.t), naca = nacaLabel(x.m, x.p, x.t);
    const have = st.designs.find(d => d.key === key && !d.error && d.cl != null);
    if (have && !force) { markSeen(have); return [have, false]; }
    const grid = gridRecord(x);
    if (grid && !force) return addDesign(grid, source);
    if (!savedMesh(x)) throw new Error(`${naca} at ${fmtG(x.aoa)}° has no saved mesh`);
    const into = grid ? addDesign(grid, source)[0] : have;   // the table's design, scored again in place
    return computeHere(x, key, naca, source, {}, 0, performance.now(), tell, into);
  }
  // A sweep's point, scored here: the 5 models on its 4 graphs only. It skips the trust check's runs at α ± 1° (it
  // keeps the trailing-edge result of the answer it replaces, worked out on the same mesh; a point with none has no
  // trailing-edge check) and the pressure-field picture, drawn on the remote compute server (the answer it replaces
  // keeps its picture). into: a design of the table to score again, which keeps its number, source, origin and CFD check
  async function computeHere(x, key, naca, source, more, meshS, t0, tell, into = null) {
    const rec = { key, naca, ...x, ...more };
    const res = await browserResult(rec, (f, msg) => tell(`${naca} at α ${fmtG(x.aoa)}°, Re ${fmtG(x.re / 1e6)} million: ${msg}`, f),
                                    { noSlope: true });
    const d = { key, naca, m: x.m, p: x.p, t: x.t, re: x.re, aoa: x.aoa, id: into ? into.id : st.nextId++, source, backend: 'static', computed: 'browser',
                created: new Date().toISOString().slice(0, 19), mesh_s: Math.round(meshS * 10) / 10, graphs: 4, graph_nodes: res.nodes,
                _src: { kind: 'live', key } };
    for (const k of BROWSER_KEYS) if (res[k] !== undefined) d[k] = res[k];
    d.flags = [...(d.flags || [])]; d.flag_reasons = { ...(d.flag_reasons || {}) };
    if (into && into.lift_slope_rel != null) {        // the trailing-edge result of the answer it replaces
      d.lift_slope_rel = into.lift_slope_rel;
      const why = (into.flag_reasons || {}).te_separation;
      if (why) { d.flag_reasons.te_separation = why; d.flags.push('te_separation'); }
    } else d.te_skipped = true;
    const rf = rangeFlag(d);                          // the trust check's input check (the browser ran the disagreement)
    d.in_range = !rf;
    if (rf) { d.flag_reasons = { range: rf, ...d.flag_reasons }; d.flags = ['range', ...d.flags.filter(f => f !== 'range')]; }
    d.flag = d.flags.length > 0; d.flag_reason = Object.values(d.flag_reasons).join('; ');
    await liveSurfaceAndField(d, res._extra, false);  // the surface Cp, worked out here; no picture
    d.seconds = Math.round((performance.now() - t0) / 100) / 10;
    if (into && st.designs.includes(into)) {
      const keep = { source: into.source, _src: into._src, cfd: into.cfd, accepted_run: into.accepted_run, field: into.field };
      if (into.field) delete d.field_error;
      for (const k of Object.keys(into)) delete into[k];
      Object.assign(into, d);
      for (const [k, v] of Object.entries(keep)) if (v !== undefined) into[k] = v;
      if ('_surface' in into) into._surface = d._surface;           // not enumerable: not copied by Object.assign
      else Object.defineProperty(into, '_surface', { value: d._surface, writable: true });
      if (into.cfd) judge(into, st.settings.limits);
      markSeen(into);
      bump();
      return [into, true];
    }
    st.designs.push(d);
    markSeen(d);
    bump();
    return [d, true];
  }
  // ---------------------------------------------------------------- connected: CFD checks on the remote compute server
  // Every visitor sees the same queue and results (kept there); the verdicts are worked out here, by the
  // desktop app's rules (cfd.judge), against the prediction stored with each run.
  const PRED_KEYS = ['cl', 'cd', 'cd_counts', 'ld', 'disagreement', 'disagreement_on', 'le_risk', 'le_risk_side', 'cp_min',
                     'spread_cl', 'spread_cd', 'spread_fields', 'flags', 'flag_reasons', 'flag_reason', 'naca', 'source', 'computed'];
  function judge(d, limits) {
    const c = d.cfd || {};
    if (c.state !== 'done' || d.error || c.cl == null) return;
    const unsteady = c.status === 'not converged', useMean = unsteady && c.cl_mean != null;
    const refCl = useMean ? c.cl_mean : c.cl, refCd = useMean ? c.cd_mean : c.cd;
    const errCl = Math.abs(d.cl - refCl), errCd = Math.abs(d.cd - refCd) * 1e4;
    const wrongCd = errCd > limits.cd_counts, wrongCl = errCl > limits.cl, wrong = wrongCd || wrongCl;
    const le = !!c.le_separation, checks = {}, fired = new Set(d.flags || []);
    for (const k of ['range', 'disagreement']) {          // the leading-edge check no longer flags designs
      const claim = wrong;
      if (fired.has(k)) checks[k] = claim ? 'warranted' : 'false alarm';
      else if (claim && k !== 'range') checks[k] = 'missed';
    }
    // the trailing-edge flag claims reversed flow on the upper surface behind 30 % of the chord (cfd.judge)
    const rev = c.rev || {}, teRev = rev.rev_upper || 0, teX0 = rev.rev_upper_x0;
    const teAny = teRev > 0 && teX0 != null && teX0 >= 0.3, teBig = teAny && teRev > 0.05;
    if (c.rev) {
      if (fired.has('te_separation')) checks.te_separation = teAny ? 'warranted' : 'false alarm';
      else if (teBig && d.lift_slope_rel != null) checks.te_separation = 'missed';
    }
    const teHit = fired.has('te_separation') && teAny;
    const verdict = d.flag ? (wrong || le || teHit ? 'warranted' : 'false alarm') : (wrong || le || teBig ? 'missed' : 'confirmed');
    const why = [];
    if (wrongCd) why.push(`drag off by ${errCd.toFixed(1)} counts (limit ${fmtG(limits.cd_counts)})`);
    if (wrongCl) why.push(`lift off by ${errCl.toFixed(3)} (limit ${fmtG(limits.cl)})`);
    if (le) why.push(`the CFD separates near the leading edge (${c.separation})`);
    if (teAny) why.push(`the CFD has reversed flow on the upper surface from ${Math.round(100 * teX0)} % of the chord, over ${(100 * teRev).toFixed(1)} % of it`);
    if (!why.length) why.push(`within the limits: drag off by ${errCd.toFixed(1)} counts, lift by ${errCl.toFixed(3)}, and no separation in the CFD`);
    Object.assign(c, { ref_cl: refCl, ref_cd: refCd, ref_is_mean: useMean, err_cl: Math.round(errCl * 1e4) / 1e4,
                       err_cd_counts: Math.round(errCd * 100) / 100, wrong, checks, verdict, verdict_why: why.join('; ') });
  }
  function jobCfd(j) {
    const c = { state: j.state, stage: j.stage, iteration: j.iteration, end_iter: j.end_iter, queued_at: j.queued_at,
                started: j.started, ended: j.ended, case: j.case, message: j.message || '', where: 'macpro', job: j.id, mine: !!j.mine, np: j.np };
    if (j.result) Object.assign(c, j.result);
    return c;
  }
  function mergeJobs(jobs) {
    let changed = false;
    for (const j of jobs) {
      if (st.designs.some(x => x.key === j.key && x._src.kind === 'example')) continue;     // checked with the desktop app
      let d = st.designs.find(x => x.key === j.key && !x.error);
      const grid = d ? null : gridRecord({ re: j.re, aoa: j.aoa, m: j.m, p: j.p, t: j.t });
      if (grid) [d] = addDesign(grid, 'cfd', false);   // a precomputed condition: judged against this version's answer
      if (!d) {
        const pr = j.prediction || {};
        if (pr.cl == null || pr.cd == null) continue;                                       // nothing to judge it against
        d = { ...pr, key: j.key, naca: j.naca, m: j.m, p: j.p, t: j.t, re: j.re, aoa: j.aoa, id: st.nextId++, backend: 'static',
              source: pr.source || 'cfd', created: new Date((j.queued_at || Date.now() / 1000) * 1000).toISOString().slice(0, 19), seconds: 0,
              flags: pr.flags || [], flag: !!(pr.flags || []).length, flag_reasons: pr.flag_reasons || {},
              flag_reason: Object.values(pr.flag_reasons || {}).join('; '), _src: { kind: 'cfd', job: j.id } };
        dropLE(d);
        if (d.cd_counts == null) d.cd_counts = d.cd * 1e4;
        if (d.ld == null) d.ld = d.cl / d.cd;
        st.designs.push(d);
        changed = true;
      }
      const prev = JSON.stringify(d.cfd || null);
      d.cfd = jobCfd(j);
      judge(d, st.settings.limits);
      if (JSON.stringify(d.cfd) !== prev) changed = true;
    }
    if (changed) bump();
  }
  async function pollJobs() {
    if (!LIVE()) return;
    try {
      const s = await svc(`/api/state?client=${encodeURIComponent(CLIENT)}`, undefined, 15000);
      SVC.jobs = s.jobs || []; SVC.paused = !!s.paused;
      if (SVC.error) { SVC.error = null; bump(); }
      mergeJobs(SVC.jobs);
    } catch (e) {
      if (SVC.error !== e.message) { SVC.error = e.message; bump(); }
    }
  }
  function jobsLoop() {
    const active = (SVC.jobs || []).some(j => ['queued', 'running', 'converting'].includes(j.state));
    pollJobs().finally(() => setTimeout(jobsLoop, active ? 10000 : 60000));
  }
  async function queueCfd(d) {
    const c = d.cfd || {};
    if (['queued', 'running', 'converting', 'done'].includes(c.state)) throw new Error(`${d.naca} is already ${c.state === 'done' ? 'checked' : 'in the CFD queue'}.`);
    if (d.cl == null) throw new Error('Estimate the design first.');
    const pred = {};
    for (const k of PRED_KEYS) if (d[k] !== undefined) pred[k] = d[k];
    const r = await svc('/api/cfd', { re: d.re, aoa: d.aoa, m: d.m, p: d.p, t: d.t, client: CLIENT, prediction: pred });
    SVC.jobs = SVC.jobs.filter(j => j.id !== r.job.id).concat([r.job]);
    mergeJobs([r.job]);
    return r.job;
  }
  function cfdMsg(text) { SVC.cfdMsg = text; bump(); }
  async function cfdRoute(path, body) {
    try {
      if (path === '/api/cfd/queue') {
        const d = designById(+body.id);
        if (!d) return fail('No such design.');
        const j = await queueCfd(d);
        cfdMsg(`CFD of ${d.naca} ${j.state === 'queued' ? `queued on ${REMOTE}` : `already on ${REMOTE} (${j.state})`}.`);
        setTimeout(pollJobs, 1500);
        return json({ ok: true });
      }
      if (path === '/api/cfd/cancel') {
        const d = designById(+body.id), c = (d && d.cfd) || {};
        if (!c.job) return fail('Nothing to cancel for this design.');
        const r = await svc(`/api/cfd/${c.job}/cancel`, { client: CLIENT });
        mergeJobs([r.job]);
        cfdMsg(`CFD of ${d.naca} cancelled.`);
        return json({ ok: true });
      }
      if (path === '/api/cfd/queue_flagged') {
        const items = flaggedOnSite().items, keys = Array.isArray(body.keys) ? body.keys : null;
        const picks = keys ? keys.map(k => items.find(x => x.key === k)).filter(Boolean) : items.slice(0, Math.max(1, Math.min(100, +body.n || 5)));
        let n = 0, stop = '';
        for (const rec of picks) {
          const [d] = addDesign(rec, 'flagged');
          try { await queueCfd(d); n += 1; } catch (e) { stop = e.message; if (/full|already have/.test(stop)) break; }
        }
        cfdMsg(`Queued ${n} flagged design${n === 1 ? '' : 's'} for CFD on ${REMOTE}` + (stop ? `. ${stop}` : '.'));
        setTimeout(pollJobs, 1500);
        return json({ ok: true });
      }
      if (path === '/api/cfd/scan') { await pollJobs(); return json({ ok: true }); }
      return fail('Not available in the web version.', 404);
    } catch (e) {
      return fail(e.message);
    }
  }

  // ---------------------------------------------------------------- sweeps (designer.py's, run here)
  // In this browser ('browser'): the grid's sections at the grid's angles only, the saved answers at its Reynolds number
  // and the 5 models on the saved meshes at others. On the remote compute server ('remote', when connected): any angle
  // and section, the new angles meshed there (the model still runs here). Designs and settings are kept in this browser.
  function sweepValues(lo, hi, step, what) {
    lo = +lo; hi = +hi; step = +step;
    if (!(step > 0)) throw new Error(`The ${what} step must be positive.`);
    if (!(hi > lo)) throw new Error(`The ${what} range must go from a lower value to a higher one.`);
    const n = Math.floor((hi - lo) / step + 1e-9), v = [];
    for (let i = 0; i <= n; i++) v.push(lo + i * step);
    if (hi - v[v.length - 1] > 1e-9 * Math.max(1, Math.abs(hi))) v.push(hi);
    if (v.length > SWEEP.max_values) throw new Error(`That is ${v.length} ${what} values: ${SWEEP.max_values} at most, so take a larger step.`);
    return v;
  }
  async function sweepRoute(path, body) {
    const w = st.sweeps, lst = w.designs;
    try {
      if (path === '/api/sweep/add') {
        for (const x of body.designs || []) {
          const m = r2(+x.m), p = m === 0 ? 0 : r2(+x.p), t = r2(+x.t);      // no camber: its position does nothing
          if (!(m >= 0 && m <= 9.5 && p >= 0 && p <= 9 && t >= 3 && t <= 30) || (m > 0 && p < 1))
            throw new Error(`${nacaLabel(m, p, t)} is not a NACA 4-digit section the mesher can make.`);
          if (!LIVE() && !onGridSection({ m, p, t }))
            throw new Error(`${nacaLabel(m, p, t)} is not one of the precomputed sections, so only remote compute can sweep it, and it is not connected.`);
          const k = `${m.toFixed(2)}|${p.toFixed(2)}|${t.toFixed(2)}`;
          if (lst.some(s => s.key === k)) continue;
          if (lst.length >= SWEEP.max_designs) throw new Error(`Up to ${SWEEP.max_designs} designs can be swept: remove one first.`);
          const used = new Set(lst.map(s => s.c));
          let c = 0; while (used.has(c)) c++;
          lst.push({ key: k, m, p, t, naca: nacaLabel(m, p, t), c, grid: onGridSection({ m, p, t }) });
        }
      } else if (path === '/api/sweep/remove' || path === '/api/sweep/clear') {
        if (w.running) throw new Error('Wait for the sweep to finish, or stop it.');
        w.designs = path === '/api/sweep/clear' ? [] : lst.filter(s => s.key !== body.key);
      } else if (path === '/api/sweep/run') {
        if (body.where === 'remote') {
          if (!LIVE()) throw new Error('Remote compute is not connected: reload the page later, or run the sweep in your browser.');
          startSweep(body);
        } else startBrowserSweep(body);
      } else return fail('Not available in the web version.', 404);
      bump();
      return json({ ok: true });
    } catch (e) {
      return fail(e.message);
    }
  }
  function sweepSettings(body) {         // the sweep's settings, checked: what designer.py accepts
    const kinds = ['polar', 'reynolds'].filter(k => (body.kinds || []).includes(k));
    if (!kinds.length) throw new Error('Tick the lift curve, the Reynolds sweep or both.');
    const cfg = {}, values = {};
    if (kinds.includes('polar')) {
      const pl = body.polar, re = re4(pl.re), a0 = +pl.aoa_from, a1 = +pl.aoa_to, da = +pl.aoa_step;
      if (!(SWEEP.re[0] <= re && re <= SWEEP.re[1])) throw new Error(`Reynolds number between ${SWEEP.re[0] / 1e6} and ${SWEEP.re[1] / 1e6} million.`);
      if (!(SWEEP.aoa[0] <= a0 && a1 <= SWEEP.aoa[1])) throw new Error(`Angles between ${SWEEP.aoa[0]} and ${SWEEP.aoa[1]}°.`);
      if (da < 0.25) throw new Error('An angle step of at least 0.25°: each angle needs its own mesh.');
      values.polar = sweepValues(a0, a1, da, 'angle').map(r3);
      cfg.polar = { re, aoa_from: r3(a0), aoa_to: r3(a1), aoa_step: r3(da) };
    }
    if (kinds.includes('reynolds')) {
      const rr = body.reynolds, aoa = r3(+rr.aoa), q0 = +rr.re_from, q1 = +rr.re_to, dq = +rr.re_step;
      if (!(SWEEP.aoa[0] <= aoa && aoa <= SWEEP.aoa[1])) throw new Error(`An angle between ${SWEEP.aoa[0]} and ${SWEEP.aoa[1]}°.`);
      if (!(SWEEP.re[0] <= q0 && q1 <= SWEEP.re[1])) throw new Error(`Reynolds numbers between ${SWEEP.re[0] / 1e6} and ${SWEEP.re[1] / 1e6} million.`);
      if (dq < 0.05e6) throw new Error('A Reynolds step of at least 0.05 million.');
      values.reynolds = [...new Set(sweepValues(q0, q1, dq, 'Reynolds').map(re4))].sort((a, b) => a - b);
      cfg.reynolds = { aoa, re_from: re4(q0), re_to: re4(q1), re_step: re4(dq) };
    }
    const st_ = st.sweeps;
    if (liveBusy || st_.running) throw new Error('Wait for the estimate or sweep under way to finish.');
    if (st.optimiser.running) throw new Error('Wait for the optimiser to finish.');
    if (browserBusy) throw new Error('The model is already running in your browser: wait for it to finish.');
    if (!st_.designs.length) throw new Error('Add designs to sweep first: Add to sweeps in the Designer tab, or the Optimiser tab\'s list.');
    return { cfg, values };
  }
  function sweepPlan(designs, cfg, values) {
    const plan = [], seen = new Set();
    for (const s of designs) {     // the Reynolds sweep first: one mesh at its angle, then only predictions
      const pts = (values.reynolds || []).map(r => [r, cfg.reynolds.aoa]).concat((values.polar || []).map(a => [cfg.polar.re, a]));
      for (const [re, aoa] of pts) {
        const k = designKey(re, aoa, s.m, s.p, s.t);
        if (!seen.has(k)) { seen.add(k); plan.push({ s, re, aoa }); }
      }
    }
    if (plan.length > SWEEP.max_points) throw new Error(`That is ${plan.length} designs to score: ${SWEEP.max_points} at most. Take larger steps.`);
    return plan;
  }
  function startSweep(body) {            // on the remote compute server
    const { cfg, values } = sweepSettings(body);
    const plan = sweepPlan(st.sweeps.designs, cfg, values);
    Object.assign(st.sweeps, { running: true, stop: false, done: 0, total: plan.length, new: 0, failed: 0, frac: 0, where: 'remote',
                               left: '', message: 'Starting', ...cfg });
    runSweep(plan, 'remote');
  }
  function startBrowserSweep(body) {     // in this browser, on the saved meshes only
    const { cfg, values } = sweepSettings(body), g = D.grid, list = g.aoas.map(a => fmtG(a)).join(', ');
    const left = [];
    if (values.polar) {
      const out = values.polar.filter(a => !g.aoas.includes(a));
      values.polar = values.polar.filter(a => g.aoas.includes(a));
      if (!values.polar.length) throw new Error(`None of those angles was precomputed: in your browser the lift curve takes ${list}°. Run on remote compute for the others.`);
      if (out.length) left.push(`α ${out.map(a => fmtG(a)).join(', ')}° (not precomputed)`);
    }
    if (values.reynolds && !g.aoas.includes(cfg.reynolds.aoa))
      throw new Error(`In your browser the Reynolds sweep runs at a precomputed angle: ${list}°. Run on remote compute for α ${fmtG(cfg.reynolds.aoa)}°.`);
    const designs = st.sweeps.designs.filter(onGridSection), off = st.sweeps.designs.filter(s => !onGridSection(s));
    if (!designs.length) throw new Error('None of the designs to sweep was precomputed: run on remote compute.');
    if (off.length) left.push(`${off.map(s => s.naca).join(', ')} (not precomputed)`);
    const plan = sweepPlan(designs, cfg, values);
    const model = plan.filter(q => !gridRecord({ re: q.re, aoa: q.aoa, m: q.s.m, p: q.s.m === 0 ? 0 : q.s.p, t: q.s.t })
      && !st.designs.some(d => d.key === designKey(q.re, q.aoa, q.s.m, q.s.m === 0 ? 0 : q.s.p, q.s.t) && !d.error && d.cl != null));
    if (model.length && !STATIC.canRunModel())
      throw new Error(`This browser cannot run the model, so only the saved answers at Re ${fmtG(g.re / 1e6)} million are available here.`);
    Object.assign(st.sweeps, { running: true, stop: false, done: 0, total: plan.length, new: 0, failed: 0, frac: 0, where: 'browser',
                               left: left.length ? `Left out in your browser: ${left.join('; ')}.` : '', message: 'Starting', ...cfg });
    runSweep(plan, 'browser');
  }
  async function runSweep(plan, where) {
    const w = st.sweeps;
    liveBusy = true; liveStop = false;
    const meshKey = q => `${q.aoa}|${q.s.m}|${q.s.p}|${q.s.t}`, asked = new Set();
    const ahead = i => {        // ask the remote compute server for the next few meshes now, so they are ready when the browser gets there
      for (let j = i; j < Math.min(plan.length, i + 6); j++) {
        const q = plan[j], k = meshKey(q);
        const x = { re: q.re, aoa: q.aoa, m: q.s.m, p: q.s.m === 0 ? 0 : q.s.p, t: q.s.t };
        if (asked.has(k) || gridRecord(x) || savedMesh(x) || st.designs.some(d => d.key === designKey(x.re, x.aoa, x.m, x.p, x.t) && st.swept.has(d.id))) continue;
        asked.add(k);
        svc('/api/mesh', { aoa: x.aoa, m: x.m, p: x.p, t: x.t }).catch(() => {});
      }
    };
    try {
      for (let i = 0; i < plan.length; i++) {
        if (w.stop) break;
        const { s, re, aoa } = plan[i], x = { re, aoa, m: s.m, p: s.m === 0 ? 0 : s.p, t: s.t };
        if (where === 'remote') ahead(i);
        const head = `${s.naca} at Re ${fmtG(re / 1e6)} million, α ${fmtG(aoa)}° (${i + 1} of ${plan.length})`;
        w.message = head; w.frac = 0;
        bump();
        const tell = (text, f) => { w.message = `${head}: ${text.replace(/^.*?million: /, '')}`; if (f != null) w.frac = f; say(text); };
        try {
          // the first time this visit sweeps the point, the 5 models score it again here (if this browser can run them),
          // even if the precomputed grid or the table has it
          const k = designKey(x.re, x.aoa, x.m, x.p, x.t);
          const old = st.designs.find(d => d.key === k && !d.error && d.cl != null);
          const again = !(old && st.swept.has(old.id)) && STATIC.canRunModel();
          const [d, isNew] = where === 'remote' ? await liveDesign(x, 'sweep', again, tell) : await browserDesign(x, 'sweep', tell, again);
          if (d && !d.error) st.swept.add(d.id);
          w.new += isNew ? 1 : 0;
        } catch (e) {
          if (e.message === 'stopped' || w.stop) break;
          w.failed += 1;
          st.last_error = `Sweep point ${s.naca} at ${fmtG(aoa)}°, Re ${fmtG(re / 1e6)} million: ${e.message}`;
        }
        w.done = i + 1; w.frac = 0;
        bump();
      }
      const nDes = new Set(plan.map(q => q.s.key)).size;
      w.message = `${w.stop ? 'Stopped' : 'Done'}${where === 'remote' ? ' on remote compute' : ' in your browser'}: ${w.done} of ${w.total} points for ` +
        `${nDes} design${nDes === 1 ? '' : 's'} (${w.new} newly scored${w.failed ? `, ${w.failed} failed` : ''}).` + (w.left ? ' ' + w.left : '');
    } finally {
      w.running = false; liveBusy = false; liveStop = false;
      say('Ready', false);
    }
  }

  // ---------------------------------------------------------------- the server's API, answered here
  function snapshot() {
    const g = D.grid, A = g.axes;
    return {
      version: st.version, settings: st.settings,
      backend: { ready: true, error: null, name: g.model.name, detail: g.browser ? 'answers saved; runs in your browser too' : 'answers computed in advance', kind: 'static', members: g.model.members },
      calibration: { state: 'done', ...g.calibration },
      status: { ...st.status, elapsed: st.optimiser.running ? (Date.now() - st.optimiser.started) / 1000
        : liveBusy ? (Date.now() / 1000 - st.status.since) : 0, evaluating: !!liveBusy },
      optimiser: st.optimiser, sensitivity: { running: false }, sens_params: {},
      cfd: LIVE() ? { kind: 'macpro', message: SVC.cfdMsg || (SVC.error ? `The remote compute server: ${SVC.error}` : ''), retrain: null, workdir: '',
                      user_cases: '', train_list: '', run: { host: 'macpro', np: SVC.health.cfd.np, jobs: SVC.health.cfd.jobs },
                      service: { max: SVC.health.cfd.max, per_browser: SVC.health.cfd.per_browser, paused: SVC.paused } }
        : { kind: 'static', message: '', retrain: null, workdir: '', user_cases: '', train_list: '' },
      flagged: flaggedOnSite(), flagq: { running: false, message: '' },
      last_error: st.last_error,
      // the designer stays on the grid; the ranges are the training data's (the sweeps shade what lies outside)
      bounds: { m: [Math.min(...A.m), Math.max(...A.m)], p: [Math.min(...A.p), Math.max(...A.p)], t: [Math.min(...A.t), Math.max(...A.t)] },
      re_range: RE_RANGE, aoa_range: AOA_RANGE,
      sweeps: st.sweeps, sweep_limits: { ...SWEEP, grid_re: g.re, grid_aoas: g.aoas, remote: LIVE() },
      opt_bounds: { m: [Math.min(...A.m), Math.max(...A.m)], p: [Math.min(...A.p), Math.max(...A.p)], t: [Math.min(...A.t), Math.max(...A.t)] },
      designs: st.designs, now: Date.now() / 1000, dataset_n: D.dataset.length, session_ids: [...st.session], sweep_ids: [...st.swept],
    };
  }
  // the grid's flagged designs that no CFD-checked example covers yet (the page sorts them)
  function flaggedOnSite() {
    const checked = new Set(D.examples.designs.map(e => keyOf(e.aoa, e.m, e.p, e.t)));
    const all = D.grid.designs.filter(d => d.flag);
    const left = all.filter(d => !checked.has(keyOf(d.aoa, d.m, d.p, d.t)))
      .map(d => ({ ...d, where: 'site' }))
      .sort((a, b) => (b.flags || []).length - (a.flags || []).length || (b.disagreement || 0) - (a.disagreement || 0));
    return { count: left.length, site: left.length, site_total: all.length, items: left, pick: LIVE() };
  }
  const designById = id => st.designs.find(d => d.id === id);

  // fields come as one greyscale PNG per angle, tiles of nx x ny pixels (255 = inside the airfoil)
  const atlases = {};
  function atlas(name) {
    if (!atlases[name]) atlases[name] = (async () => {
      st.status = { text: 'Loading the pressure fields...', since: Date.now() / 1000, busy: true }; bump();
      const blob = await (await realFetch('data/' + name)).blob();
      const bmp = await createImageBitmap(blob, { colorSpaceConversion: 'none', premultiplyAlpha: 'none' });
      const cv = document.createElement('canvas'); cv.width = bmp.width; cv.height = bmp.height;
      const ctx = cv.getContext('2d', { willReadFrequently: true });
      ctx.drawImage(bmp, 0, 0);
      st.status = { text: 'Ready', since: Date.now() / 1000, busy: false }; bump();
      return ctx;
    })();
    return atlases[name];
  }
  async function field(id) {
    const d = designById(id);
    if (!d || !d.field) return fail('no field', 404);
    if (d._field) return new Response(d._field.slice(0), { headers: { 'Content-Type': 'application/octet-stream' } });
    const f = d.field, ctx = await atlas(d._src.kind === 'example' ? 'examples_fields.png' : `fields_a${d.aoa}.png`);
    const cols = f.cols || 8, x = (f.i % cols) * f.nx, y = Math.floor(f.i / cols) * f.ny;
    const px = ctx.getImageData(x, y, f.nx, f.ny).data, n = f.nx * f.ny, q16 = new Uint16Array(n);
    for (let i = 0; i < n; i++) { const q = px[4 * i]; q16[i] = q === 255 ? 65535 : Math.round(q / 254 * 65534); }
    return new Response(q16.buffer, { headers: { 'Content-Type': 'application/octet-stream' } });
  }
  async function surface(part) {
    const cfd = part.endsWith('_cfd'), d = designById(parseInt(part, 10));
    if (!d) return fail('no such design', 404);
    if (cfd && d.cfd && d.cfd.job && d.cfd.surface && LIVE()) {      // a CFD check run on the remote compute server
      if (!macproSurfaces.has(d.cfd.job)) macproSurfaces.set(d.cfd.job, svc(`/api/cfd/${d.cfd.job}/surface`, undefined, 30000));
      try { return json(await macproSurfaces.get(d.cfd.job)); } catch (e) { macproSurfaces.delete(d.cfd.job); return fail(e.message, 404); }
    }
    if (d._src.kind === 'example') {
      const s = (cfd ? D.examples.cfd_surfaces : D.examples.surfaces)[String(d._src.i)];
      return s ? json(s) : fail('not exported', 404);
    }
    if (cfd) return fail('this design has no CFD check', 404);
    if (d._surface) return json(d._surface);
    if (d._src.kind !== 'grid') return fail('no surface pressure for this design', 404);
    const s = (await file(`surfaces_a${d.aoa}.json`))[d.key];
    return s ? json(s) : fail('not exported', 404);
  }

  async function route(url, opts) {
    await ready;
    const path = url.split('?')[0];
    const body = opts && opts.body ? JSON.parse(opts.body) : {};
    if (path === '/api/state') return json(snapshot());
    if (path === '/api/dataset') return json({ cases: D.dataset });
    if (path.startsWith('/api/field/')) return field(parseInt(path.split('/').pop(), 10));
    if (path.startsWith('/api/surface/')) return surface(path.split('/').pop());
    if (path.startsWith('/api/case/')) {
      const name = decodeURIComponent(path.split('/').pop()), all = await file('cases.json'), c = all[name];
      const meta = D.dataset.find(x => x.name === name);
      return c && meta ? json({ ...meta, ...c })
        : fail('The web version includes the surface pressure of the validation runs and the training runs near its angles, not of this one.');
    }
    if (path.startsWith('/api/sweep/')) return sweepRoute(path, body);
    if (path.startsWith('/api/cfd/') && LIVE()) return cfdRoute(path, body);
    if (path === '/api/evaluate') {            // the designer stays on the grid, connected or not
      if (liveBusy) return fail('Wait for the sweep under way to finish.');
      const x = snap(body.m, body.p, body.t, body.aoa != null ? body.aoa : st.settings.aoa);
      const rec = D.byKey.get(keyOf(x.aoa, x.m, x.p, x.t));
      if (!rec) return fail(`NACA ${x.m}/${x.p}/${x.t} at ${x.aoa}° was not precomputed (its meshing failed).`);
      setInputs(x);
      const [d] = addDesign(rec, 'manual');
      st.status = { text: `${d.naca}: precomputed answer (the nearest design on the grid)`, since: Date.now() / 1000, busy: false };
      bump();
      return json({ ok: true, id: d.id });
    }
    if (path === '/api/settings') {
      const a = nearest(D.grid.aoas, body.aoa);
      st.settings = { ...st.settings, aoa: a };
      st.status = { text: `α ${a}°: the web version has ${D.grid.aoas.join(', ')}° at Re ${(D.grid.re / 1e6).toFixed(1)} million`,
                    since: Date.now() / 1000, busy: false };
      bump();
      return json({ ok: true });
    }
    if (path === '/api/optimise') {
      if (st.optimiser.running) return fail('The optimiser is already running.');
      if (browserBusy) return fail('The model is already running in your browser.');
      const mode = body.mode === 'global' ? 'global' : 'local';
      if (mode === 'global' && body.live) return fail('The global search reads the saved answers: run it without the browser.');
      if (mode === 'local' && body.live && !STATIC.canRunModel()) return fail('Running it in your browser needs the model files, which this copy of the site does not have.');
      if (LIVE() && (st.settings.re !== D.grid.re || !D.grid.aoas.includes(st.settings.aoa)))
        return fail(`The optimiser searches the precomputed grid at Re ${fmtG(D.grid.re / 1e6)} million and α ${D.grid.aoas.join(', ')}°: set those conditions first.`);
      if (liveBusy) return fail('Wait for the estimate or sweep under way to finish.');
      optimise(Math.max(1, +body.budget || 30), !!body.live, body.start, mode, Math.max(1, Math.round(+body.sample || 1)));
      return json({ ok: true });
    }
    if (path === '/api/stop') {
      st.optimiser.stop = true;
      if (st.sweeps) st.sweeps.stop = true;
      if (liveBusy) liveStop = true;
      abortBrowser();
      return json({ ok: true });
    }
    if (path === '/api/dismiss') { st.last_error = null; bump(); return json({ ok: true }); }
    if (path.startsWith('/api/cfd/')) return fail('CFD checks need the full app with OpenFOAM; this web version shows the checks already done.');
    if (path === '/api/quit') return json({ ok: true });
    return fail('Not available in the web version.', 404);
  }

  window.fetch = (url, opts) => (typeof url === 'string' && url.startsWith('/api/')) ? route(url, opts) : realFetch(url, opts);

  // ---------------------------------------------------------------- the surrogate, run in this browser
  // The 5 models on the section's 4 fixed graphs (gnn.js, in Web Workers), aggregated as surrogate_backend
  // does: fields averaged over the graphs each node is in, forces over the 4 graphs, then the ensemble.
  let weightsText = null, pool = null;
  function workerPool() {
    if (pool) return pool;
    const n = Math.max(1, Math.min(8, navigator.hardwareConcurrency || 2));
    pool = Array.from({ length: n }, () => {
      const w = new Worker('gnn_worker.js' + (VERSION ? '?' + VERSION : ''));
      w.ready = new Promise((res, rej) => {
        w.onmessage = e => (e.data.cmd === 'ready' ? res() : rej(new Error(e.data.message || 'worker failed')));
        w.onerror = ev => rej(new Error(ev.message || 'the model could not start in this browser'));
      });
      w.postMessage({ cmd: 'weights', json: weightsText });
      return w;
    });
    return pool;
  }
  async function inflate(b64) {          // base64 of zlib-compressed bytes -> ArrayBuffer
    if (typeof DecompressionStream === 'undefined') throw new Error('this browser cannot unpack the model files (it needs Safari 16.4, Chrome 80 or Firefox 113, or later)');
    const bin = atob(b64), u8 = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) u8[i] = bin.charCodeAt(i);
    return new Response(new Blob([u8]).stream().pipeThrough(new DecompressionStream('deflate'))).arrayBuffer();
  }
  // One run at a time (they share the workers); abortBrowser() stops the one running and frees the workers.
  let browserBusy = false, abortRun = null, token = null;
  const results = new Map();                        // key -> this browser's answer, reused by the optimiser
  function abortBrowser() {
    if (!abortRun) return;
    token.aborted = true;
    if (pool) pool.forEach(w => w.terminate());
    pool = null;
    abortRun(new Error('stopped'));
  }
  // opts.noSlope: without the runs at α ± 1° (a sweep's point); a full answer computed earlier serves it too
  async function browserResult(rec, onProgress, opts = {}) {
    const c = results.get(rec.key);
    if (c && (opts.noSlope || !c.noSlope)) { onProgress(1, 'Done (computed earlier in this browser)'); return { ...c, cached: true }; }
    const res = await runInBrowser(rec, onProgress, 'run', opts);
    if (!(c && res.noSlope)) results.set(rec.key, res);
    return res;
  }
  // the gradient of L/D with respect to camber, camber position and thickness, computed here (cached)
  const grads = new Map();
  async function browserGradient(rec, onProgress) {
    if (grads.has(rec.key)) { onProgress(1, 'Done (computed earlier in this browser)'); return { ...grads.get(rec.key), cached: true }; }
    const res = await runInBrowser(rec, onProgress, 'grad');
    grads.set(rec.key, res);
    return res;
  }
  // a design on the table takes this browser's answer in place of the saved one (they agree to rounding)
  const BROWSER_KEYS = ['cl', 'cd', 'cd_counts', 'ld', 'disagreement', 'disagreement_on', 'le_risk', 'le_risk_side', 'cp_min',
                        'flags', 'flag_reasons', 'flag', 'flag_reason', 'spread_cl', 'spread_cd', 'spread_fields', 'lift_slope_rel'];
  function markBrowser(d, res) {
    for (const k of BROWSER_KEYS) if (res[k] !== undefined) d[k] = res[k];
    d.computed = 'browser';
    d.seconds = Math.round(res.seconds * 10) / 10;
    st.status = { text: `${d.naca}: computed in your browser in ${d.seconds.toFixed(0)} s`, since: Date.now() / 1000, busy: false };
    bump();
  }
  async function runInBrowser(rec, onProgress, cmd, opts = {}) {
    if (browserBusy) throw new Error('the model is already running in this browser');
    browserBusy = true;
    const tk = token = { aborted: false };
    try {
      return await new Promise((resolve, reject) => {
        abortRun = reject;
        runOnce(rec, onProgress, tk, cmd, opts).then(resolve, reject);
      });
    } finally {
      browserBusy = false; abortRun = null; token = null;
    }
  }
  async function runOnce(rec, onProgress, tk, cmd, opts = {}) {
    const live = () => { if (tk.aborted) throw new Error('stopped'); };
    const B = D.grid.browser;
    if (!B) throw new Error('this site was published without the model files');
    const t0 = performance.now();
    onProgress(0, 'Downloading the 5 models (about 4 MB, once)');
    if (!weightsText) {
      const r = await realFetch(B.weights);
      if (!r.ok) throw new Error('the model weights could not be loaded');
      weightsText = await r.text();
    }
    let gjson = rec.graphs;                         // a design meshed remotely brings the graphs made there
    if (!gjson) {
      onProgress(0, 'Downloading this section\'s mesh and graphs (about 0.8 MB)');
      const name = `a${rec.aoa}_m${rec.m}_p${rec.p}_t${rec.t}`;
      const r = await realFetch(`${B.graphs}${name}.json`);
      if (!r.ok) throw new Error(`no saved graphs for ${rec.naca}`);
      gjson = await r.json();
    }
    const G = GNN.unpackGraphs(await inflate(gjson.data));
    const Uin = Math.round((rec.re || D.grid.re) * B.nu * 1000) / 1000;
    const { X7, graphs } = GNN.sectionInputs(G, Uin, rec.aoa);
    live();
    const workers = workerPool();
    onProgress(0, `Starting ${workers.length} worker${workers.length === 1 ? '' : 's'}`);
    await Promise.all(workers.map(w => w.ready));
    live();
    // the lift-curve slope for the trailing-edge check (surrogate_backend._lift_slope): each model's lift on the first
    // graph with the inflow turned 1 degree down and up, the same mesh
    const turned = cmd === 'grad' || opts.noSlope ? [] : [-1, 1].map(dd => ({ dd, X7: GNN.sectionInputs(G, Uin, rec.aoa + dd).X7 }));
    const M = B.members, nPass = M.length * graphs.length + M.length * turned.length;
    const outs = M.map(() => []), lift = { '-1': [], '1': [] };
    let done = 0;
    const partial = new Map();
    const what = cmd === 'grad' ? 'Differentiating the 5 models on the 4 graphs'
      : turned.length ? 'Running the 5 models on the 4 graphs, and on one with the inflow turned ±1°' : 'Running the 5 models on the 4 graphs';
    const tell = () => {
      let f = done;
      for (const v of partial.values()) f += v;
      onProgress(f / nPass, `${what}: ${done} of ${nPass} done`);
    };
    // one job per graph and model, graph by graph, so a worker mostly reuses the graph it just built
    const run = Date.now(), queue = [];
    graphs.forEach((idx, gi) => M.forEach((_, mi) => queue.push({ X7, idx, gi, mi, key: `${run}/${gi}` })));
    turned.forEach(({ dd, X7: Xt }) => M.forEach((_, mi) => queue.push({ X7: Xt, idx: graphs[0], gi: 0, mi, dd, key: `${run}/turned${dd}` })));
    queue.forEach((q, j) => { q.job = j; });
    const jobs = [...queue];
    await Promise.all(workers.map(w => new Promise((resolve, reject) => {
      const next = () => {
        const q = tk.aborted ? null : queue.shift();
        if (!q) { resolve(); return; }
        w.onmessage = e => {
          const m = e.data;
          if (m.cmd === 'progress') { partial.set(`${m.job}/${m.member}`, m.frac); tell(); }
          else if (m.cmd === 'result') {
            const q = jobs[m.job];
            if (q.dd) lift[q.dd][q.mi] = m.forces[0] * M[q.mi].c_std[0] + M[q.mi].c_mean[0];
            else outs[m.member][q.gi] = cmd === 'grad'
              ? { forces: m.forces, dforces: m.dforces } : { forces: m.forces, fields: m.fields };
            partial.delete(`${m.job}/${m.member}`);
            done += 1; tell();
          } else if (m.cmd === 'done') next();
          else if (m.cmd === 'error') reject(new Error(m.message));
        };
        w.onerror = ev => reject(new Error(ev.message || 'a worker stopped'));
        w.postMessage({ cmd, job: q.job, graphKey: q.key, runKey: run, X7: q.X7, idx: q.idx, nWall: G.nWall,
                        members: [q.mi], m: rec.m, p: rec.p, t: rec.t });
      };
      next();
    })));
    onProgress(1, 'Done');
    const seconds = (performance.now() - t0) / 1000;
    if (cmd === 'grad') return { ...GNN.ensembleGrad(outs, M), seconds, workers: workers.length };
    // the ensemble and its trust check (gnn.js: surrogate_backend._trust, Stratford, designer._apply_trust)
    const avg = a => a.reduce((s, v) => s + v, 0) / a.length;
    const te = turned.length ? { lift_slope_rel: (avg(lift['1']) - avg(lift['-1'])) / 2 / (2 * Math.PI * Math.PI / 180) } : null;
    const res = GNN.ensemble(G, graphs, outs, M, D.grid.calibration || {}, Uin, B.nu, te);
    return { ...res, threshold: (D.grid.calibration || {}).threshold, seconds, workers: workers.length, nodes: G.n, noSlope: !turned.length,
             _extra: { cp_mean: res.cp_mean, cp_std_wall: res.cp_std_wall, mesh: G } };
  }

  // ---------------------------------------------------------------- helpers the page calls in the web version
  window.STATIC = {
    canRunModel: () => !!(D.grid && D.grid.browser) && typeof Worker !== 'undefined' && typeof GNN !== 'undefined',
    runInBrowser: browserResult,
    gradient: browserGradient,
    markBrowser: (m, p, t, res) => {
      const x = snap(m, p, t, st.settings.aoa), key = keyOf(x.aoa, x.m, x.p, x.t);
      const d = st.designs.find(e => e._src.kind === 'grid' && e._src.key === key);
      if (d) markBrowser(d, res);
    },
    browserBusy: () => browserBusy,
    selected: (m, p, t) => { const x = snap(m, p, t, st.settings.aoa); return D.byKey.get(keyOf(x.aoa, x.m, x.p, x.t)); },
    gridAt: aoa => (D.grid && (!LIVE() || st.settings.re === D.grid.re) ? D.grid.designs.filter(d => d.aoa === aoa) : []),
    grid: () => D.grid && { re: D.grid.re, aoas: D.grid.aoas, axes: D.grid.axes },
    connected: () => LIVE(),
    service: () => ({ url: SVC.url, ok: SVC.ok, error: SVC.error, paused: SVC.paused, health: SVC.health }),
    isOnTable: rec => st.designs.some(d => d._src.kind === 'grid' && d._src.key === keyOf(rec.aoa, rec.m, rec.p, rec.t)),
    info: () => D.grid,
    csv: () => {
      const cols = ['id', 'naca', 'm', 'p', 't', 're', 'aoa', 'cl', 'cd', 'cd_counts', 'ld', 'disagreement', 'le_risk', 'flag', 'flag_reason', 'source'];
      const esc = v => (v == null ? '' : /[",\n]/.test(String(v)) ? `"${String(v).replace(/"/g, '""')}"` : String(v));
      const rows = st.designs.map(d => cols.map(c => esc(d[c])).join(','));
      const text = cols.join(',') + '\n' + rows.join('\n') + '\n';
      const done = msg => { st.status = { text: msg, since: Date.now() / 1000, busy: false }; bump(); };
      // copied rather than downloaded: some hosts (sandboxed frames) block downloads
      (navigator.clipboard ? navigator.clipboard.writeText(text) : Promise.reject())
        .then(() => done(`Table copied to the clipboard as CSV (${st.designs.length} designs): paste it into a spreadsheet`))
        .catch(() => done('Could not copy the table here.'));
    },
  };
})();
