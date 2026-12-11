// Read-only version of the airfoil designer. The page is the app's own; this script, loaded first,
// answers the requests it would send to the designer's server, from files exported in advance
// (data/): a grid of designs scored by the surrogate, the designs checked in CFD, and the CFD runs
// behind the model. Nothing runs on a server, and nothing a visitor does leaves their browser.
(function () {
  'use strict';
  window.STATIC = {};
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
  async function optimise(budget) {
    const o = st.optimiser, A = D.grid.axes, a = st.settings.aoa;
    Object.assign(o, { running: true, evals: 0, budget, stop: false, message: 'Starting', start_id: null, best_id: null, run: o.run + 1 });
    bump();
    const feasible = d => d && !d.flag && d.ld != null;
    const idx = d => [A.m.indexOf(nearest(A.m, d.m)), A.p.indexOf(nearest(A.p, d.m === 0 ? 4 : d.p)), A.t.indexOf(nearest(A.t, d.t))];
    const at = ix => D.byKey.get(keyOf(a, A.m[ix[0]], ix[0] === 0 || A.m[ix[0]] === 0 ? 0 : A.p[ix[1]], A.t[ix[2]]));
    const score = async ix => {
      const rec = at(ix);
      if (!rec) return null;
      const [d, isNew] = addDesign(rec, 'optimiser');
      if (isNew) o.evals += 1;
      await sleep(isNew ? 350 : 60);                       // paced, so the search can be watched
      return d;
    };
    const here = st.designs.filter(d => d._src.kind === 'grid' && d.aoa === a && feasible(d));
    let ix = idx(here.length ? here.reduce((b, d) => (d.ld > b.ld ? d : b)) : { m: 2, p: 4, t: 12 });
    let best = await score(ix);
    o.start_id = best && best.id;
    if (!feasible(best)) {
      o.message = `${best ? best.naca : 'The start design'} is flagged: pick a trusted start design and try again`;
    } else {
      best.accepted_run = o.run;
      o.best_id = best.id;
      let last = null, converged = false;
      while (o.evals < o.budget && !o.stop) {
        let moves = [[0, 1], [0, -1], [1, 1], [1, -1], [2, 1], [2, -1]];
        if (last) moves = [last, ...moves.filter(mv => mv[0] !== last[0] || mv[1] !== last[1])];
        let moved = false;
        for (const [k, s] of moves) {
          if (o.evals >= o.budget || o.stop) break;
          const c = [...ix];
          c[k] += s;
          if (c[k] < 0 || c[k] >= [A.m, A.p, A.t][k].length) continue;
          if (k === 1 && A.m[c[0]] === 0) continue;        // camber position means nothing without camber
          const cand = at(c);
          o.message = `Best so far ${best.naca} (L/D ${best.ld.toFixed(1)}); trying ${cand ? cand.naca : '...'}`;
          bump();
          const d = await score(c);
          if (feasible(d) && d.ld > best.ld + 1e-6) {
            ix = c; best = d; last = [k, s]; moved = true;
            d.accepted_run = o.run; o.best_id = d.id;
            break;
          }
        }
        if (!moved && !o.stop && o.evals < o.budget) { converged = true; break; }
      }
      o.message = o.stop ? `Stopped. Best: ${best.naca}, L/D ${best.ld.toFixed(1)}`
        : converged ? `Converged on the grid: ${best.naca}, L/D ${best.ld.toFixed(1)} (no better trusted neighbour)`
        : `Budget used. Best: ${best.naca}, L/D ${best.ld.toFixed(1)}`;
    }
    o.running = false;
    bump();
  }

  // ---------------------------------------------------------------- the server's API, answered here
  function snapshot() {
    const g = D.grid, A = g.axes;
    return {
      version: st.version, settings: st.settings,
      backend: { ready: true, error: null, name: g.model.name, detail: 'precomputed, read-only', kind: 'static', members: g.model.members },
      calibration: { state: 'done', ...g.calibration },
      status: { ...st.status, elapsed: 0, evaluating: false },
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
        : fail('The read-only version includes the surface pressure of the validation runs, the separation study and the training runs near its angles, not of this one.');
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
      st.status = { text: `α ${a}°: the read-only version has ${D.grid.aoas.join(', ')}° at Re ${(D.grid.re / 1e6).toFixed(1)} million`,
                    since: Date.now() / 1000, busy: false };
      bump();
      return json({ ok: true });
    }
    if (path === '/api/optimise') {
      if (st.optimiser.running) return fail('The optimiser is already running.');
      optimise(Math.max(1, +body.budget || 30));
      return json({ ok: true });
    }
    if (path === '/api/stop') { st.optimiser.stop = true; return json({ ok: true }); }
    if (path === '/api/dismiss') { st.last_error = null; bump(); return json({ ok: true }); }
    if (path.startsWith('/api/cfd/')) return fail('CFD checks need the full app with OpenFOAM; this read-only version shows the checks already done.');
    if (path === '/api/quit') return json({ ok: true });
    return fail('Not available in the read-only version.', 404);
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
      const w = new Worker('gnn_worker.js');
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
  async function runInBrowser(rec, onProgress) {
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
    const workers = workerPool();
    onProgress(0, `Starting ${workers.length} worker${workers.length === 1 ? '' : 's'}`);
    await Promise.all(workers.map(w => w.ready));
    const M = B.members, n = G.n, nPass = M.length * graphs.length;
    const tot = Array.from({ length: M.length }, () => new Float64Array(n * 4));
    const cnt = new Float64Array(n), forces = Array.from({ length: M.length }, () => [0, 0]);
    graphs.forEach(idx => { for (let i = 0; i < idx.length; i++) cnt[idx[i]] += 1; });
    let done = 0;
    const partial = new Map();
    const tell = () => {
      let f = done;
      for (const v of partial.values()) f += v;
      onProgress(f / nPass, `Running the 5 models on the 4 graphs: ${done} of ${nPass} done`);
    };
    // one job per graph and model, graph by graph, so a worker mostly reuses the graph it just built
    const run = Date.now(), queue = [];
    graphs.forEach((idx, gi) => M.forEach((_, mi) => queue.push({ idx, gi, mi, job: gi * M.length + mi })));
    await Promise.all(workers.map(w => new Promise((resolve, reject) => {
      const next = () => {
        const q = queue.shift();
        if (!q) { resolve(); return; }
        w.onmessage = e => {
          const m = e.data;
          if (m.cmd === 'progress') { partial.set(`${m.job}/${m.member}`, m.frac); tell(); }
          else if (m.cmd === 'result') {
            const S = M[m.member], T = tot[m.member], idx = graphs[Math.floor(m.job / M.length)], fl = m.fields;
            for (let r = 0; r < idx.length; r++) for (let c = 0; c < 4; c++)
              T[idx[r] * 4 + c] += fl[r * 4 + c] * S.y_std[c] + S.y_mean[c];
            forces[m.member][0] += m.forces[0] * S.c_std[0] + S.c_mean[0];
            forces[m.member][1] += m.forces[1] * S.c_std[1] + S.c_mean[1];
            partial.delete(`${m.job}/${m.member}`);
            done += 1; tell();
          } else if (m.cmd === 'done') next();
          else if (m.cmd === 'error') reject(new Error(m.message));
        };
        w.onerror = ev => reject(new Error(ev.message || 'a worker stopped'));
        w.postMessage({ cmd: 'run', job: q.job, graphKey: `${run}/${q.gi}`, X7, idx: q.idx, nWall: G.nWall, members: [q.mi] });
      };
      next();
    })));
    // the ensemble, and the trust check's spreads (surrogate_backend._trust)
    const nm = M.length, per = forces.map(f => [f[0] / graphs.length, f[1] / graphs.length]);
    const P = tot.map(T => {
      const out = new Float64Array(n * 4);
      for (let i = 0; i < n; i++) for (let c = 0; c < 4; c++) out[i * 4 + c] = T[i * 4 + c] / cnt[i];
      for (let i = 0; i < G.nWall; i++) { out[i * 4] = 0; out[i * 4 + 1] = 0; }      // no-slip at the wall
      for (let i = 0; i < n; i++) out[i * 4 + 3] = Math.max(out[i * 4 + 3], 0);
      return out;
    });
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
    const cal = D.grid.calibration || {};
    const ratios = Object.fromEntries(Object.entries(spreads).map(([k, v]) => [k, cal[k] ? v / cal[k] : null]));
    const worst = Object.keys(ratios).reduce((a, b) => ((ratios[b] || 0) > (ratios[a] || 0) ? b : a), 'cl');
    let cpMin = Infinity;
    for (let i = 0; i < G.nWall; i++) cpMin = Math.min(cpMin, mean(P.map(Pk => Pk[i * 4 + 2])));
    onProgress(1, 'Done');
    return { cl, cd, ld: cl / cd, per_model: per, spreads, disagreement: ratios[worst], disagreement_on: worst,
             threshold: cal.threshold, cp_min: cpMin, seconds: (performance.now() - t0) / 1000,
             workers: workers.length, nodes: n };
  }

  // ---------------------------------------------------------------- helpers the page calls in read-only mode
  window.STATIC = {
    canRunModel: () => !!(D.grid && D.grid.browser) && typeof Worker !== 'undefined' && typeof GNN !== 'undefined',
    runInBrowser,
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
