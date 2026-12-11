// Web version of the airfoil designer. The page is the app's own; this script, loaded first,
// answers the requests it would send to the designer's server, from files exported in advance
// (data/): a grid of designs scored by the surrogate, the designs checked in CFD, and the CFD runs
// behind the model. With model/ and graphs/ it can also run the surrogate itself (gnn.js, in Web
// Workers) on a section's saved mesh. Nothing runs on a server, and nothing a visitor does leaves their browser.
(function () {
  'use strict';
  window.STATIC = {};
  const VERSION = ((document.currentScript && document.currentScript.src) || '').split('?')[1] || '';   // ?v=... of this build
  const realFetch = window.fetch.bind(window);
  const D = {};                                   // exported data
  const cache = {};                               // lazily loaded files
  const st = {
    version: 1, designs: [], nextId: 1, last_error: null,
    status: { text: 'Loading the precomputed designs', since: Date.now() / 1000, busy: true },
    optimiser: { running: false, evals: 0, budget: 0, message: '', stop: false, start_id: null, best_id: null, run: 0 },
  };
  const bump = () => { st.version += 1; };
  const keyOf = (a, m, p, t) => `${(+a).toFixed(3)}|${(+m).toFixed(2)}|${(+p).toFixed(2)}|${(+t).toFixed(2)}`;
  const nearest = (list, v) => list.reduce((b, x) => (Math.abs(x - v) < Math.abs(b - v) ? x : b), list[0]);
  const sleep = ms => new Promise(r => setTimeout(r, ms));
  const json = (obj, status = 200) => new Response(JSON.stringify(obj), { status, headers: { 'Content-Type': 'application/json' } });
  const fail = (msg, status = 400) => json({ ok: false, error: msg }, status);
  const file = async (name, kind = 'json') => {
    if (!cache[name]) cache[name] = realFetch('data/' + name).then(r => {
      if (!r.ok) throw new Error(`data/${name}: ${r.status}`);
      return kind === 'json' ? r.json() : r.arrayBuffer();
    });
    return cache[name];
  };

  const ready = (async () => {
    const [grid, examples, dataset] = await Promise.all([file('grid.json'), file('examples.json'), file('dataset.json')]);
    D.grid = grid; D.examples = examples; D.dataset = dataset.cases || [];
    D.byKey = new Map(grid.designs.map(d => [keyOf(d.aoa, d.m, d.p, d.t), d]));
    st.settings = { re: grid.re, aoa: grid.aoas.includes(4) ? 4 : grid.aoas[0], limits: grid.limits };
    examples.designs.forEach((e, i) => {
      st.designs.push({ ...e, id: st.nextId++, backend: 'static', created: grid.built, seconds: 0, _src: { kind: 'example', i } });
    });
    st.status = { text: `Ready: ${grid.designs.length} designs precomputed`, since: Date.now() / 1000, busy: false };
    bump();
  })();

  function addDesign(rec, source) {
    const key = keyOf(rec.aoa, rec.m, rec.p, rec.t);
    const have = st.designs.find(d => d._src.kind === 'grid' && d._src.key === key);
    if (have) return [have, false];
    const d = { ...rec, id: st.nextId++, source, backend: 'static', created: new Date().toISOString().slice(0, 19),
                seconds: 0, _src: { kind: 'grid', key } };
    st.designs.push(d);
    bump();
    return [d, true];
  }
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
  const SPACING = () => { const A = D.grid.axes, sp = v => (v.length > 1 ? (v[v.length - 1] - v[0]) / (v.length - 1) : 1); return [sp(A.m), sp(A.p), sp(A.t)]; };
  async function ascend(ix, score, gradAt, budget, o, say) {
    const A = D.grid.axes, axes = [A.m, A.p, A.t], feasible = d => d && !d.flag && d.ld != null;
    const counted = new Set(), path = [], steps = [];
    const visit = async c => { const d = await score(c); if (d) counted.add(d.key); return d; };
    let best = await visit(ix);
    if (!feasible(best)) return { best, path, steps, evals: counted.size, status: 'start flagged' };
    path.push(best.naca);
    let reach = 1.5, status = 'converged';
    const stopped = () => o && o.stop;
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
        if (feasible(d) && d.ld > best.ld + 1e-6) {
          ix = c; best = d; path.push(d.naca); moved = true;
          reach = Math.min(3, Math.max(1.5, 1.5 * s));
          if (o) { d.accepted_run = o.run; o.best_id = d.id; }
          break;
        }
      }
      if (!moved) { status = 'converged'; break; }
      status = 'budget';
    }
    if (stopped()) status = 'stopped';
    return { best, path, steps, evals: counted.size, status };
  }
  const gridIndex = d => { const A = D.grid.axes; return [A.m.indexOf(nearest(A.m, d.m)), A.p.indexOf(nearest(A.p, d.m === 0 ? 4 : d.p)), A.t.indexOf(nearest(A.t, d.t))]; };
  const gridAt = (ix, a) => { const A = D.grid.axes; return D.byKey.get(keyOf(a, A.m[ix[0]], A.m[ix[0]] === 0 ? 0 : A.p[ix[1]], A.t[ix[2]])); };
  const mmss = sec => (sec < 60 ? `${Math.round(sec)} s` : `${Math.floor(sec / 60)} min ${String(Math.round(sec % 60)).padStart(2, '0')} s`);
  const fmtGrad = g => `${g[0] >= 0 ? '+' : '−'}${Math.abs(g[0]).toFixed(2)} per % camber, ${g[1] >= 0 ? '+' : '−'}${Math.abs(g[1]).toFixed(2)} per tenth of position, ` +
    `${g[2] >= 0 ? '+' : '−'}${Math.abs(g[2]).toFixed(2)} per % thickness`;

  async function optimise(budget, live) {
    const o = st.optimiser, a = st.settings.aoa;
    Object.assign(o, { running: true, evals: 0, budget, stop: false, message: 'Starting', start_id: null, best_id: null,
                       run: o.run + 1, live: !!live, frac: 0, started: Date.now(), reused: 0, finished: 0, phase: '', grad: null });
    bump();
    const feasible = d => d && !d.flag && d.ld != null;
    const here = st.designs.filter(d => d._src.kind === 'grid' && d.aoa === a && feasible(d));
    const start = gridIndex(here.length ? here.reduce((b, d) => (d.ld > b.ld ? d : b)) : { m: 2, p: 4, t: 12 });
    const seen = new Set();
    const score = async ix => {
      const rec = gridAt(ix, a);
      if (!rec) return null;
      if (!seen.has(rec.key)) { seen.add(rec.key); o.evals = seen.size; }
      const [d, isNew] = addDesign(rec, 'optimiser');
      if (o.start_id == null) o.start_id = d.id;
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
    const say = (best, c, g, delta) => {
      const cand = gridAt(c, a);
      o.message = `At ${best.naca} (L/D ${best.ld.toFixed(1)}), gradient ${fmtGrad(g.dld)}. ` +
        `${live ? 'Computing' : 'Trying'} ${cand ? cand.naca : '...'}${live ? ' in your browser' : ''}, ${delta.toFixed(2)} grid steps along it`;
      bump();
    };
    st.status = { text: `Optimiser: gradients${live ? ' and designs' : ''} computed in your browser`, since: Date.now() / 1000, busy: true };
    let r;
    try {
      r = await ascend(start, score, gradAt, budget, o, say);
    } catch (e) {
      r = { error: e };
    }
    const took = mmss((Date.now() - o.started) / 1000);
    if (r.error) {
      o.message = o.stop ? `Stopped after ${took}.` : `The model could not run here: ${r.error.message}.`;
    } else if (r.status === 'start flagged') {
      o.message = `${r.best ? r.best.naca : 'The start design'} is flagged: pick a trusted start design and try again`;
    } else {
      const b = r.best;
      b.accepted_run = o.run; o.best_id = b.id;
      o.message = r.status === 'stopped' ? `Stopped. Best: ${b.naca}, L/D ${b.ld.toFixed(1)}`
        : r.status === 'converged' ? `Converged on the grid: ${b.naca}, L/D ${b.ld.toFixed(1)}: no section along its gradient is better and trusted`
        : r.status === 'stationary' ? `Converged: ${b.naca}, L/D ${b.ld.toFixed(1)}, where the gradient points out of the grid's bounds`
        : `Budget used. Best: ${b.naca}, L/D ${b.ld.toFixed(1)}`;
      o.message += `. Path: ${r.path.join(' → ')}; ${r.steps.length} gradient${r.steps.length === 1 ? '' : 's'} and ${r.evals} design${r.evals === 1 ? '' : 's'}`;
      if (live) {
        o.message += `, all computed in your browser in ${took}` + (o.reused ? ` (${o.reused} design${o.reused === 1 ? '' : 's'} computed earlier in this visit).` : '.');
        if (r.status !== 'stopped') {         // the same search on the saved answers, with the same gradients
          try {
            const saved = await ascend(start, async ix => gridAt(ix, a), async d => {
              if (!grads.has(d.key)) throw new Error('uncached');
              return grads.get(d.key);
            }, budget, null, null);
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

  // ---------------------------------------------------------------- the server's API, answered here
  function snapshot() {
    const g = D.grid, A = g.axes;
    return {
      version: st.version, settings: st.settings,
      backend: { ready: true, error: null, name: g.model.name, detail: g.browser ? 'answers saved; runs in your browser too' : 'answers computed in advance', kind: 'static', members: g.model.members },
      calibration: { state: 'done', ...g.calibration },
      status: { ...st.status, elapsed: st.optimiser.running ? (Date.now() - st.optimiser.started) / 1000 : 0, evaluating: false },
      optimiser: st.optimiser, sensitivity: { running: false }, sens_params: {},
      cfd: { kind: 'static', message: '', retrain: null, workdir: '', user_cases: '', train_list: '' },
      flagged: flaggedOnSite(), flagq: { running: false, message: '' },
      last_error: st.last_error,
      bounds: { m: [Math.min(...A.m), Math.max(...A.m)], p: [Math.min(...A.p), Math.max(...A.p)], t: [Math.min(...A.t), Math.max(...A.t)] },
      re_range: [g.re, g.re], aoa_range: [Math.min(...g.aoas), Math.max(...g.aoas)],
      opt_bounds: { m: [Math.min(...A.m), Math.max(...A.m)], p: [Math.min(...A.p), Math.max(...A.p)], t: [Math.min(...A.t), Math.max(...A.t)] },
      designs: st.designs, now: Date.now() / 1000, dataset_n: D.dataset.length,
    };
  }
  // the grid's flagged designs that no CFD-checked example covers yet, strongest flags first
  function flaggedOnSite() {
    const checked = new Set(D.examples.designs.map(e => keyOf(e.aoa, e.m, e.p, e.t)));
    const all = D.grid.designs.filter(d => d.flag);
    const left = all.filter(d => !checked.has(keyOf(d.aoa, d.m, d.p, d.t)))
      .map(d => ({ ...d, where: 'site' }))
      .sort((a, b) => (b.flags || []).length - (a.flags || []).length || (b.disagreement || 0) - (a.disagreement || 0));
    return { count: left.length, site: left.length, site_total: all.length, items: left.slice(0, 15) };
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
    const f = d.field, ctx = await atlas(d._src.kind === 'example' ? 'examples_fields.png' : `fields_a${d.aoa}.png`);
    const cols = f.cols || 8, x = (f.i % cols) * f.nx, y = Math.floor(f.i / cols) * f.ny;
    const px = ctx.getImageData(x, y, f.nx, f.ny).data, n = f.nx * f.ny, q16 = new Uint16Array(n);
    for (let i = 0; i < n; i++) { const q = px[4 * i]; q16[i] = q === 255 ? 65535 : Math.round(q / 254 * 65534); }
    return new Response(q16.buffer, { headers: { 'Content-Type': 'application/octet-stream' } });
  }
  async function surface(part) {
    const cfd = part.endsWith('_cfd'), d = designById(parseInt(part, 10));
    if (!d) return fail('no such design', 404);
    if (d._src.kind === 'example') {
      const s = (cfd ? D.examples.cfd_surfaces : D.examples.surfaces)[String(d._src.i)];
      return s ? json(s) : fail('not exported', 404);
    }
    if (cfd) return fail('this design has no CFD check', 404);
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
        : fail('The web version includes the surface pressure of the validation runs, the separation study and the training runs near its angles, not of this one.');
    }
    if (path === '/api/evaluate') {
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
      if (!STATIC.canRunModel()) return fail('The optimiser needs the model files, which this copy of the site does not have.');
      optimise(Math.max(1, +body.budget || 30), !!body.live);
      return json({ ok: true });
    }
    if (path === '/api/stop') {
      st.optimiser.stop = true;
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
  async function browserResult(rec, onProgress) {
    if (results.has(rec.key)) { onProgress(1, 'Done (computed earlier in this browser)'); return { ...results.get(rec.key), cached: true }; }
    const res = await runInBrowser(rec, onProgress, 'run');
    results.set(rec.key, res);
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
                        'flags', 'flag_reasons', 'flag', 'flag_reason', 'spread_cl', 'spread_cd', 'spread_fields'];
  function markBrowser(d, res) {
    for (const k of BROWSER_KEYS) if (res[k] !== undefined) d[k] = res[k];
    d.computed = 'browser';
    d.seconds = Math.round(res.seconds * 10) / 10;
    st.status = { text: `${d.naca}: computed in your browser in ${d.seconds.toFixed(0)} s`, since: Date.now() / 1000, busy: false };
    bump();
  }
  async function runInBrowser(rec, onProgress, cmd) {
    if (browserBusy) throw new Error('the model is already running in this browser');
    browserBusy = true;
    const tk = token = { aborted: false };
    try {
      return await new Promise((resolve, reject) => {
        abortRun = reject;
        runOnce(rec, onProgress, tk, cmd).then(resolve, reject);
      });
    } finally {
      browserBusy = false; abortRun = null; token = null;
    }
  }
  async function runOnce(rec, onProgress, tk, cmd) {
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
    onProgress(0, 'Downloading this section\'s mesh and graphs (about 0.8 MB)');
    const name = `a${rec.aoa}_m${rec.m}_p${rec.p}_t${rec.t}`;
    const r = await realFetch(`${B.graphs}${name}.json`);
    if (!r.ok) throw new Error(`no saved graphs for ${rec.naca}`);
    const G = GNN.unpackGraphs(await inflate((await r.json()).data));
    const Uin = Math.round(D.grid.re * B.nu * 1000) / 1000;
    const { X7, graphs } = GNN.sectionInputs(G, Uin, rec.aoa);
    live();
    const workers = workerPool();
    onProgress(0, `Starting ${workers.length} worker${workers.length === 1 ? '' : 's'}`);
    await Promise.all(workers.map(w => w.ready));
    live();
    const M = B.members, nPass = M.length * graphs.length;
    const outs = M.map(() => []);
    let done = 0;
    const partial = new Map();
    const what = cmd === 'grad' ? 'Differentiating the 5 models on the 4 graphs' : 'Running the 5 models on the 4 graphs';
    const tell = () => {
      let f = done;
      for (const v of partial.values()) f += v;
      onProgress(f / nPass, `${what}: ${done} of ${nPass} done`);
    };
    // one job per graph and model, graph by graph, so a worker mostly reuses the graph it just built
    const run = Date.now(), queue = [];
    graphs.forEach((idx, gi) => M.forEach((_, mi) => queue.push({ idx, gi, mi, job: gi * M.length + mi })));
    await Promise.all(workers.map(w => new Promise((resolve, reject) => {
      const next = () => {
        const q = tk.aborted ? null : queue.shift();
        if (!q) { resolve(); return; }
        w.onmessage = e => {
          const m = e.data;
          if (m.cmd === 'progress') { partial.set(`${m.job}/${m.member}`, m.frac); tell(); }
          else if (m.cmd === 'result') {
            outs[m.member][Math.floor(m.job / M.length)] = cmd === 'grad'
              ? { forces: m.forces, dforces: m.dforces } : { forces: m.forces, fields: m.fields };
            partial.delete(`${m.job}/${m.member}`);
            done += 1; tell();
          } else if (m.cmd === 'done') next();
          else if (m.cmd === 'error') reject(new Error(m.message));
        };
        w.onerror = ev => reject(new Error(ev.message || 'a worker stopped'));
        w.postMessage({ cmd, job: q.job, graphKey: `${run}/${q.gi}`, runKey: run, X7, idx: q.idx, nWall: G.nWall,
                        members: [q.mi], m: rec.m, p: rec.p, t: rec.t });
      };
      next();
    })));
    onProgress(1, 'Done');
    const seconds = (performance.now() - t0) / 1000;
    if (cmd === 'grad') return { ...GNN.ensembleGrad(outs, M), seconds, workers: workers.length };
    // the ensemble and its trust check (gnn.js: surrogate_backend._trust, Stratford, designer._apply_trust)
    const res = GNN.ensemble(G, graphs, outs, M, D.grid.calibration || {}, Uin, B.nu);
    return { ...res, threshold: (D.grid.calibration || {}).threshold, seconds, workers: workers.length, nodes: G.n };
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
    gridAt: aoa => (D.grid ? D.grid.designs.filter(d => d.aoa === aoa) : []),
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
