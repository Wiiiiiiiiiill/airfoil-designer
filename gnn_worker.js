// A Web Worker of the web version: runs the surrogate (gnn.js) on one fixed graph for the requested models,
// and sends back each model's forces and fields (normalised, as the network outputs them). With cmd 'grad'
// it runs the forward pass with tangents instead: the forces and their derivatives with respect to camber,
// camber position and thickness, the mesh morphed with the wall (nacaTangents).
importScripts('gnn.js' + self.location.search);       // the same ?v=... as the page, so never an old copy
let M = null, cache = null, tcache = null;    // the graph last built (reused by the next model on it), the shape's tangents
onmessage = e => {
  const d = e.data;
  try {
    if (d.cmd === 'weights') {
      M = GNN.unpackWeights(JSON.parse(d.json));
      postMessage({ cmd: 'ready' });
      return;
    }
    if (d.cmd === 'run' || d.cmd === 'grad') {
      if (!cache || cache.key !== d.graphKey) cache = { key: d.graphKey, g: GNN.makeGraph(d.X7, d.idx, d.nWall, M.config.k), T: null };
      const g = cache.g;
      if (d.cmd === 'grad') {
        if (!tcache || tcache.key !== d.runKey)
          tcache = { key: d.runKey, tan: GNN.nacaTangents(GNN.meshFromX7(d.X7, d.nWall), d.m, d.p, d.t) };
        if (!cache.T) cache.T = GNN.graphTangents(d.X7, g, tcache.tan, d.nWall);
      }
      for (const mi of d.members) {
        const prog = frac => postMessage({ cmd: 'progress', job: d.job, member: mi, frac });
        if (d.cmd === 'grad') {
          const out = GNN.forwardT(M.members[mi].W, M.members[mi].S, g, cache.T, M.config.mp_layers, prog);
          postMessage({ cmd: 'result', job: d.job, member: mi, forces: Array.from(out.forces), dforces: out.dforces });
        } else {
          const out = GNN.forward(M.members[mi].W, M.members[mi].S, g, M.config.mp_layers, prog);
          postMessage({ cmd: 'result', job: d.job, member: mi, forces: Array.from(out.forces), fields: out.fields },
            [out.fields.buffer]);
        }
      }
      postMessage({ cmd: 'done', job: d.job });
    }
  } catch (err) {
    postMessage({ cmd: 'error', job: d.job, message: String(err && err.message || err) });
  }
};
