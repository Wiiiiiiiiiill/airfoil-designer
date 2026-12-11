// A Web Worker of the read-only site: runs the surrogate (gnn.js) on one fixed graph for the requested
// models, and sends back each model's forces and fields (normalised, as the network outputs them).
importScripts('gnn.js');
let M = null, cache = null;     // the graph last built, reused by the next model on it
onmessage = e => {
  const d = e.data;
  try {
    if (d.cmd === 'weights') {
      M = GNN.unpackWeights(JSON.parse(d.json));
      postMessage({ cmd: 'ready' });
      return;
    }
    if (d.cmd === 'run') {
      if (!cache || cache.key !== d.graphKey) cache = { key: d.graphKey, g: GNN.makeGraph(d.X7, d.idx, d.nWall, M.config.k) };
      const g = cache.g;
      for (const mi of d.members) {
        const out = GNN.forward(M.members[mi].W, M.members[mi].S, g, M.config.mp_layers,
          frac => postMessage({ cmd: 'progress', job: d.job, member: mi, frac }));
        postMessage({ cmd: 'result', job: d.job, member: mi, forces: Array.from(out.forces), fields: out.fields },
          [out.fields.buffer]);
      }
      postMessage({ cmd: 'done', job: d.job });
    }
  } catch (err) {
    postMessage({ cmd: 'error', job: d.job, message: String(err && err.message || err) });
  }
};
