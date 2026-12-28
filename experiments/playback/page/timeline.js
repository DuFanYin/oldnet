'use strict';
// A timeline (../timeline.md) read, and folded into the state of its run at a time. The state is folded of the run's
// events and of nothing else: what a run did not say is not worked out some other way. `said` has what it did say of
// the things not every run says, and the page writes of the rest that the run did not say. Nothing is drawn here.
const Timeline = (() => {

  // text of a timeline -> what the page needs of it, worked out once
  function parse(text) {
    const lines = text.split('\n').filter(s => s.trim());
    const run = JSON.parse(lines[0]), events = lines.slice(1).map(s => JSON.parse(s));
    if (run.timeline === 1) return prepare(run, older(run, events));
    if (run.timeline !== 2) throw new Error('not a timeline of version 2, nor one of version 1');
    return prepare(run, events);
  }

  // A timeline of version 1, as the events say the same today. It took every node to run from the first moment on
  // its home shard (node n's is n mod the shards), and one restarted to start there: here the node's own events
  // say so. Its tokens are of no requester, and count those of all the requests.
  function older(run, events) {
    const S = run.stages * run.shards_per_stage, out = [];
    const starts = (t, n) => out.push({t, e: 'start', node: n}, {t, e: 'assigned', node: n, shard: n % S, was: -1});
    for (let n = 0; n < run.nodes; n++) starts(0, n);
    for (const e of events) {
      out.push(e);
      if (e.e === 'on') starts(e.t, e.node);
    }
    return out;
  }

  const median = xs => xs.length ? [...xs].sort((a, b) => a - b)[xs.length >> 1] : 0;

  function prepare(run, events) {
    const G = run.stages, P = run.shards_per_stage, S = G * P, N = run.nodes;
    // a node's place, for good: with the nodes of its home, the shard its process starts on (the layout's: n mod S)
    const home = Int32Array.from({length: N}, (_, n) => n % S), housed = Array.from({length: S}, () => []);
    for (let n = 0; n < N; n++) housed[home[n]].push(n);
    const place = Int32Array.from({length: N}, (_, n) => housed[home[n]].indexOf(n));

    const kinds = new Set(events.map(e => e.e));
    const p = {run, events, G, P, S, N, home, housed, place};
    // what this run says, of what not every run does: when its nodes begin each step and are through it; what their
    // storages hold
    p.recorded = {steps: kinds.has('step_started') && kinds.has('step_done'), stores: kinds.has('storage')};
    p.duration = events.length ? events[events.length - 1].t : 0;
    const asked = events.filter(e => e.e === 'request');
    p.requester = asked[0]?.requester ?? -1;
    p.requests = Math.max(1, asked.length);
    p.total = run.tokens ? run.tokens * p.requests : 0;         // the tokens asked for, of all the requests
    p.tokens = events.filter(e => e.e === 'token').map(e => e.t);
    p.usual = median(p.tokens.slice(1).map((x, i) => x - p.tokens[i]));

    // Folded once: the blows (nodes' processes ended within half a second of each other); how many shards had no node,
    // as it changed; when the last request was answered; when something else was done to the run (a process stopped
    // for a while or going on, a path cut or whole again); and the run's state every KEEP events, for going back
    p.blows = []; p.empty = []; p.others = []; p.kept = [];
    const c = new Cursor(p);
    let was = -1;
    for (const e of events) {
      if (c.i % KEEP === 0) p.kept.push(own(c));
      const ran = e.e === 'off' && e.node !== undefined && c.on[e.node];
      c.apply(e); c.i++;
      if (ran) {
        const b = p.blows[p.blows.length - 1];
        if (b && e.t - b.t < 0.5) b.n++; else p.blows.push({t: e.t, n: 1});
      }
      if (OTHERS.has(e.e)) p.others.push(e.t);
      if (c.done && p.doneAt === undefined) p.doneAt = e.t;
      if (c.empty !== was) {
        if (p.empty.length && p.empty[p.empty.length - 1][0] === e.t) p.empty[p.empty.length - 1][1] = c.empty;
        else p.empty.push([e.t, c.empty]);
        was = c.empty;
      }
    }

    // the pauses: between two tokens much further apart than usual
    p.pauses = p.tokens.slice(1).map((x, i) => [p.tokens[i], x]).filter(([a, b]) => b - a > 1.5 * p.usual);
    // the first instants, before the nodes are ready, are not shards lost: the axis starts at the first full moment
    const full = p.empty.findIndex(([, n]) => n === 0);
    p.empty = full < 0 ? [] : p.empty.slice(full);
    p.emptyMost = Math.max(1, ...p.empty.map(([, n]) => n));
    p.marks = [...new Set([0, ...p.blows.map(b => b.t), ...p.others, ...(p.tokens.length ? [p.tokens[0]] : []),
                           ...(p.doneAt !== undefined ? [p.doneAt] : []), p.duration])].sort((a, b) => a - b);
    return p;
  }

  const OTHERS = new Set(['stop', 'cont', 'cut', 'heal']);
  // A run's state is kept every so many events: to go back in time is to fold again from the last one kept, not from
  // the start. (From the start, 220,000 events of 1,600 nodes take 30 to 50 ms, two or three frames, each time the
  // clock is dragged back; from a state kept, 2 to 5 ms.)
  const KEEP = 4096;
  // a cursor's state, every part of it its own: the cursor but for the timeline it is of
  const own = v => ArrayBuffer.isView(v) ? v.slice() : Array.isArray(v) ? v.map(own)
    : v instanceof Map ? new Map([...v].map(([k, x]) => [k, own(x)]))
    : v instanceof Cursor ? Object.fromEntries(Object.entries(v).filter(([k]) => k !== 'p').map(([k, x]) => [k, own(x)]))
    : v && typeof v === 'object' ? Object.fromEntries(Object.entries(v).map(([k, x]) => [k, own(x)])) : v;

  // The run at a time: seek(t) applies the events up to t (when t is behind, from the last state kept before it).
  class Cursor {
    constructor(p) { this.p = p; this.reset(); }

    reset() {
      const {N, S, G, P, home, housed, place} = this.p;
      this.t = -1; this.i = 0;
      // A node. Its process runs from its `start` to its `off`; before its first it is in its home's cell, dark
      this.on = new Uint8Array(N);
      this.stopped = new Uint8Array(N);          // ... and is stopped for a while (stop, cont)
      this.ready = new Uint8Array(N);            // it has its shard's weights loaded; until then, on, it is getting them
      this.shard = Int32Array.from(home);        // the shard whose cell its mark is in: while it runs, the one it is on
                                                 // (-1: none, between its `start` and its first `assigned`)
      this.stored = Array.from({length: N}, () => []);    // the shards whose weights its storage holds, as it said
                                                 // since its process started (which says nothing of an empty one)
      this.pull = new Array(N).fill(null);       // the weights it pulls into its storage: {shard, done, of}, in ranges
      this.asks = new Int32Array(N).fill(-1);    // the requester whose request its lane computes (-1: none)
      this.through = new Int32Array(N).fill(-1); // the step of that request its KV cache includes
      this.computing = new Uint8Array(N);        // it has begun a step and is not through it
      this.throughAt = new Float64Array(N).fill(-1e9);    // when it was last through one
      this.readyAt = new Float64Array(N).fill(-1e9);
      this.offAt = new Float64Array(N).fill(-1e9);
      // a shard's cell, by room: the node there, dark once its process ended, until another takes the room; -1: it went
      // to another shard
      this.rooms = housed.map(nodes => [...nodes]);
      this.room = Int32Array.from(place);
      this.count = new Int32Array(S);            // a shard's nodes: on and ready
      this.coming = new Int32Array(S);           // ... on, and not ready yet
      this.lacks = new Int32Array(G).fill(P);    // a stage's shards with no node ready
      this.empty = S;                            // ... of all the stages
      this.filling = 0;                          // of these, those a node is getting the weights of
      this.full = false;                         // every shard has had a node: the run's start is over
      this.alive = 0; this.nReady = 0;
      this.working = new Int32Array(G);          // a stage's nodes that compute
      this.idleAt = new Float64Array(G).fill(-1e9);       // since when none of them does
      this.workedAt = new Float64Array(G).fill(-1e9);     // when one of them was last through a step
      // The requests, by requester: {requester, at: when it was asked, prompt: the steps of its prompt, steps: all
      // its steps, tokens: those its requester has, done, through: by stage the step the stage is through, throughAt:
      // since when}. A step is so many tokens of the prompt (the run's `chunk`), the last of which gives the first
      // token, or a token after it
      this.requests = new Map();
      this.requested = false; this.requestedAt = 0;
      this.answered = 0; this.done = false; this.doneAt = 0;            // how many requests are; all of them
      this.tokens = 0; this.tokenAt = -1e9;      // the tokens the requesters have, of all the requests
      this.longest = 0;                          // the longest time between two tokens so far
      this.cuts = new Map();                     // the paths cut now, by the cut's number: {a, b, oneway}
      this.hitAt = -1;                           // recovering since: a shard had no node, and its stage is not back
                                                 // where it was
      this.spent = [0, 0, 0]; this.last = 0;     // that recovery's time in each of its parts (part), up to `last`
    }

    // the part a recovery is in: 0 shards have no node and none is on its way (nobody has noticed yet), 1 nodes are getting
    // their weights, 2 every shard has one again and those that came catch up with their stage; -1 none of them
    part() {
      if (this.hitAt < 0) return -1;
      return this.empty ? (this.filling ? 1 : 0) : 2;
    }

    // the recovery's time in each part up to now; it stays after the recovery, until the next one
    parts() {
      const now = this.part(), spent = [...this.spent];
      if (now >= 0) spent[now] += this.t - this.last;
      return {now, spent};
    }

    // the request under way: the first asked that is not answered
    under() {
      for (const r of this.requests.values()) if (!r.done) return r;
      return null;
    }

    // the step shard q's nodes are through of a requester's request: the furthest of those ready on it
    best(q, requester) {
      let best = -1;
      for (const n of this.rooms[q]) {
        if (n >= 0 && this.on[n] && this.ready[n] && this.asks[n] === requester) best = Math.max(best, this.through[n]);
      }
      return best;
    }

    // how many shards with a node are behind their stage: their nodes through fewer steps of the request under way
    // than the stage had given its output. They compute those again before the stage goes on
    behind() {
      const {S, P} = this.p, r = this.under();
      let n = 0;
      for (let q = 0; r && q < S; q++) if (this.count[q] && this.best(q, r.requester) < r.through[Math.floor(q / P)]) n++;
      return n;
    }

    // Where the request stands: the stage its next step has come to (the stage before is through it; the first
    // stage's, once the request is asked, or the last stage is through the step before) and that does not compute it:
    // none of its nodes computes, or a shard of it has no node ready. {stage, step, lacks: a shard of it has none,
    // since}. null when it goes on (a stage that has not waited as long as a stage usually takes is on its way), when
    // no request is under way, and when the run does not say its nodes' steps
    stands() {
      const {G, recorded, usual} = this.p, r = recorded.steps ? this.under() : null;
      let found = null;
      for (let g = 0; r && g < G; g++) {
        const s = r.through[g] + 1;
        if (s >= r.steps || (found && found.step <= s)) continue;
        const from = g ? g - 1 : G - 1, came = g ? r.through[from] >= s : s < r.prompt || r.through[from] >= s - 1;
        if (!came || (!this.lacks[g] && this.working[g])) continue;
        const since = Math.max(g || s >= r.prompt ? r.throughAt[from] : r.at, this.idleAt[g]);
        if (this.lacks[g] || this.t - since > usual / G) found = {stage: g, step: s, lacks: this.lacks[g] > 0, since};
      }
      return found;
    }

    // node n's storage holds shard q's weights; null when the run does not say what the storages hold
    has(n, q) { return this.p.recorded.stores ? this.stored[n].includes(q) : null; }

    // how many nodes that run store each shard; null when the run does not say
    copies() {
      const {N, S, recorded} = this.p, copies = new Int32Array(S);
      if (!recorded.stores) return null;
      for (let n = 0; n < N; n++) if (this.on[n]) for (const q of this.stored[n]) copies[q]++;
      return copies;
    }

    // how much of its shard's weights node n, getting them, has in its storage: all, none, or as far as it has pulled
    // them; null when the run does not say
    way(n) {
      const q = this.shard[n], pull = this.pull[n];
      if (pull && pull.shard === q) return pull.done / pull.of;
      return this.has(n, q) === null ? null : Number(this.has(n, q));
    }

    // the endpoints (the nodes, and the requesters after them) on a side a cut names: both its sides, or the one when
    // the other is all the rest
    severed() {
      const all = this.p.N + this.p.requests, out = new Set();
      for (const {a, b} of this.cuts.values()) {
        for (const x of a) out.add(x);
        if (a.length + b.length < all) for (const x of b) out.add(x);
      }
      return out;
    }

    // f changes node n: what is counted of the shard it is on, before and after
    change(n, f) { this.tally(n, -1); f(); this.tally(n, 1); }
    tally(n, by) {
      const q = this.shard[n];
      if (!this.on[n] || q < 0) return;
      const lacked = !this.count[q], filled = lacked && this.coming[q] > 0;
      (this.ready[n] ? this.count : this.coming)[q] += by;
      if (this.ready[n]) this.nReady += by;
      const lacks = !this.count[q], now = lacks - lacked;
      this.empty += now; this.lacks[Math.floor(q / this.p.P)] += now;
      this.filling += (lacks && this.coming[q] > 0) - filled;
    }

    // node n's mark leaves the cell it is in (within change's f)
    vacate(n) {
      const q = this.shard[n];
      if (q < 0) return;
      const left = this.rooms[q];
      if (left[this.room[n]] === n) left[this.room[n]] = -1;
      while (left.length > this.p.housed[q].length && left[left.length - 1] < 0) left.pop();
      this.shard[n] = -1;
    }

    // ... and goes into shard q's: its own room there, or the first with nobody in it
    enter(n, q) {
      const {home, place} = this.p, to = this.rooms[q];
      const free = m => m === undefined || m < 0 || !this.on[m];
      let i = q === home[n] && free(to[place[n]]) ? place[n] : to.findIndex(free);
      if (i < 0) i = to.length;
      to[i] = n; this.room[n] = i; this.shard[n] = q;
    }

    // node n computes no more, if it did
    rest(n, t) {
      if (!this.computing[n]) return;
      const g = Math.floor(this.shard[n] / this.p.P);
      this.computing[n] = 0;
      if (--this.working[g] === 0) this.idleAt[g] = t;
    }

    apply(e) {
      const {G, P, run} = this.p, n = e.node, part = this.part();
      if (part >= 0) this.spent[part] += e.t - this.last;
      this.last = e.t;
      switch (e.e) {
        case 'start':                            // its process starts: nothing of one before is left
          this.rest(n, e.t);
          this.change(n, () => { this.vacate(n); this.ready[n] = 0; this.alive += !this.on[n]; this.on[n] = 1; });
          this.stopped[n] = 0; this.stored[n] = []; this.pull[n] = null; this.asks[n] = -1; this.through[n] = -1;
          break;
        case 'off':                              // (a requester's is not drawn. `on` is the experiment's mark only:
          if (n === undefined || !this.on[n]) break;                    // the node's own `start` follows it)
          this.rest(n, e.t);
          this.change(n, () => { this.on[n] = 0; this.ready[n] = 0; });
          this.alive--; this.offAt[n] = e.t; this.stopped[n] = 0; this.pull[n] = null;
          break;
        case 'assigned':
          this.rest(n, e.t);
          this.change(n, () => { this.vacate(n); this.enter(n, e.shard); this.ready[n] = 0; });
          break;
        case 'ready':
          this.change(n, () => {
            if (this.shard[n] !== e.shard) { this.vacate(n); this.enter(n, e.shard); }
            this.ready[n] = 1;
          });
          this.readyAt[n] = e.t;
          break;
        case 'storage': this.stored[n] = e.shards; break;
        case 'pulled': this.pull[n] = e.done < e.of ? {shard: e.shard, done: e.done, of: e.of} : null; break;
        case 'request_started': this.rest(n, e.t); this.asks[n] = e.requester; this.through[n] = -1; break;
        case 'dropped': this.rest(n, e.t); this.through[n] = -1; break;
        case 'step_started':
          if (this.computing[n] || this.shard[n] < 0) break;
          this.computing[n] = 1; this.working[Math.floor(this.shard[n] / P)]++;
          break;
        case 'step_done': {
          this.rest(n, e.t);
          this.through[n] = e.step; this.throughAt[n] = e.t;
          const g = Math.floor(this.shard[n] / P), r = this.requests.get(this.asks[n]);
          if (g < 0 || !r) break;
          this.workedAt[g] = e.t;
          // its stage is through the steps each of its shards has a node through
          let minStep = Infinity;
          for (let q = g * P; q < (g + 1) * P; q++) minStep = Math.min(minStep, this.best(q, r.requester));
          if (minStep > r.through[g]) { r.through[g] = minStep; r.throughAt[g] = e.t; }
          break;
        }
        case 'stop': if (n !== undefined) this.stopped[n] = 1; break;
        case 'cont': if (n !== undefined) this.stopped[n] = 0; break;
        case 'cut': this.cuts.set(e.id, {a: e.a, b: e.b, oneway: Boolean(e.oneway)}); break;
        case 'heal': this.cuts.delete(e.id); break;
        case 'request': {
          const of = e.prompt ?? run.prompt?.tokens ?? 0, prompt = run.chunk && of ? Math.ceil(of / run.chunk) : 1;
          this.requests.set(e.requester, {requester: e.requester, at: e.t, prompt, tokens: 0, done: false,
                                          steps: prompt + (e.tokens ?? run.tokens ?? Infinity) - 1,
                                          through: new Int32Array(G).fill(-1), throughAt: new Float64Array(G).fill(e.t)});
          if (!this.requested) this.requestedAt = e.t;
          this.requested = true;
          break;
        }
        case 'token': {
          const r = this.requests.get(e.requester);     // (none: a timeline whose tokens are of no requester)
          if (this.tokens) this.longest = Math.max(this.longest, e.t - this.tokenAt);
          this.tokens = r ? this.tokens + e.n - r.tokens : e.n; this.tokenAt = e.t;
          if (r) r.tokens = e.n;
          break;
        }
        case 'done': {
          const r = this.requests.get(e.requester) ?? this.under();
          if (r) r.done = true;
          if (++this.answered >= this.p.requests) { this.done = true; this.doneAt = e.t; }
          break;
        }
      }
      // a recovery: from when a shard has no node, while a request is asked and not answered, until every shard has
      // one and none is behind its stage
      if (!this.empty) this.full = true;
      const asked = this.requested && !this.done;
      if (this.hitAt < 0) {
        if (this.full && this.empty && asked) { this.hitAt = e.t; this.spent = [0, 0, 0]; }
      } else if (!asked || (!this.empty && n !== undefined && !this.behind())) {
        this.hitAt = -1;
      }
    }

    seek(t) {
      const ev = this.p.events, kept = this.p.kept;
      if (t < this.t) {
        let k = Math.min(kept.length - 1, Math.floor(this.i / KEEP));
        while (k > 0 && ev[k * KEEP - 1].t > t) k--;        // (the k-th was kept before event k * KEEP)
        Object.assign(this, own(kept[k]));
      }
      while (this.i < ev.length && ev[this.i].t <= t) this.apply(ev[this.i++]);
      this.t = t;
      return this;
    }
  }

  return {parse, prepare, Cursor};
})();

if (typeof module !== 'undefined') module.exports = Timeline;
