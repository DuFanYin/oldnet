'use strict';
// One moment of a run as every part of the page reads it: the fold's state at the clock's time (timeline.js), and what
// follows from it for all the parts alike. Each node is one kind of thing at a moment, and that is decided here and
// nowhere else: the figure draws the kind, the numbers count it, the words say it. Nothing is drawn here.
const View = (() => {
  // What a node is at a moment, by what its mark shows first: its process, then its weights, then its steps
  const KIND = {
    none: 0,        // no process of it has started
    gone: 1,        // its process ended
    stopped: 2,     // its process is stopped for a while
    coming: 3,      // it runs, and its shard's weights are not loaded
    catches: 4,     // its weights are loaded, and it computes the steps its stage is through already
    works: 5,       // it is at a step that its stage is at
    waits: 6,       // ... has done its part of it, and has waited for a sum for as long as a stage takes for a token
    serves: 7,      // its weights are loaded, and it is at no step
  };

  const buffers = new WeakMap();            // by run: the arrays a view is written into, the same every frame

  // p, c: a run prepared, and its cursor at the moment. played: {dt: seconds on the wall that the run played since the
  // frame before (0: it stands, or its clock was moved by hand), speed: the run's seconds a second on the wall}.
  // pointed: {hover, pinned}, each {node, shard} with -1 for none.
  function of(p, c, played, pointed) {
    const {N, S} = p, steps = p.recorded.steps;
    if (!buffers.has(p)) {
      buffers.set(p, {kind: new Uint8Array(N), share: new Float32Array(N), waited: new Float32Array(N),
                      flash: new Uint8Array(N)});
    }
    const {kind, share, waited, flash} = buffers.get(p);
    const r = c.current(), request = r && {r, ...c.state(r)}, front = request?.front;
    const since = c.t - played.dt * played.speed;         // the frame before: what was over since then is still to be seen
    let works = 0, waiting = 0, catching = 0, moved = 0, stopped = 0, hurt = 0, pulling = 0, least = 1;
    for (let n = 0; n < N; n++) {
      share[n] = -1; waited[n] = 0; flash[n] = 0;
      if (!c.on[n]) { kind[n] = c.offAt[n] < 0 ? KIND.none : KIND.gone; continue; }
      if (c.shard[n] >= 0 && c.shard[n] !== p.home[n]) moved++;
      if (c.hurt[n]) hurt++;
      if (c.pull[n]) pulling++;
      if (c.stopped[n]) { kind[n] = KIND.stopped; stopped++; continue; }
      if (!c.ready[n]) { kind[n] = KIND.coming; continue; }
      const has = c.share(n);
      if (has !== null) { kind[n] = KIND.catches; share[n] = has; catching++; least = Math.min(least, has); continue; }
      if (!c.atStep[n]) { kind[n] = KIND.serves; flash[n] = c.throughAt[n] > since ? 1 : 0; continue; }
      waited[n] = c.waited(n);
      kind[n] = waited[n] >= 1 ? KIND.waits : KIND.works;
      works++; waiting += kind[n] === KIND.waits;
    }
    // the shards that no node serves: none on its way; or one getting its weights, as those are that the request waits
    // for (none is lost before every shard has had a node)
    const lacks = new Set(front?.lacks);
    let none = 0, lacking = 0;
    for (let q = 0; c.full && q < S; q++) {
      if (!c.count[q] && !c.coming[q]) none++;
      else if (c.count[q] ? lacks.has(q) : c.coming[q] > 0) lacking++;
    }
    const i = p.blows.findLastIndex(b => b.t <= c.t), told = c.told(), resumed = p.resumed[told];
    return {
      p, c, t: c.t, dt: played.dt, speed: played.speed, request, lacks, cut: c.severed(),
      recovery: {...c.recovery(), stall: c.stall()},
      // the last blow while it is the last thing that happened; the recovery that is over, until the next token
      blow: i >= 0 && c.t < p.blowUntil[i] ? {...p.blows[i], i, of: p.blows.length} : null,
      resumed: resumed && c.t >= resumed[1] && c.t < resumed[2] ? {took: resumed[1] - resumed[0]} : null,
      lastBlow: i,
      kind, share, waited, flash, least: catching ? least : null,
      // (null: the run does not say its nodes' steps, or at which sum one waits)
      counts: {gone: N - c.alive, works: steps ? works : null, waiting: p.recorded.waits ? waiting : null,
               coming: c.alive - c.nReady, catching: steps ? catching : null, moved, stopped, hurt, pulling,
               cuts: c.cuts.size, none, lacks: lacking},
      hover: pointed.hover, pinned: pointed.pinned,
    };
  }

  return {KIND, of};
})();

if (typeof module !== 'undefined') module.exports = View;
