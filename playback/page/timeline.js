'use strict';
// A timeline (../timeline.md) read, and folded into the state of its run at a time. Nothing is drawn here.
// playback.fold (../__init__.py) folds the same way, for the converter's check.
const Timeline = (() => {

  // text of a timeline -> what the page needs of it, worked out once
  function parse(text) {
    const lines = text.split('\n').filter(s => s.trim());
    const run = JSON.parse(lines[0]);
    if (run.timeline !== 1) throw new Error('not a timeline of version 1');
    return prepare(run, lines.slice(1).map(s => JSON.parse(s)));
  }

  const median = xs => xs.length ? [...xs].sort((a, b) => a - b)[xs.length >> 1] : 0;

  // a number of the run: said in its first line, or by an argument of its command
  const said = (run, key, option) => run[key] ?? Number(option.exec(run.command ?? '')?.[1] ?? 0);

  function prepare(run, events) {
    const G = run.stages, P = run.shards_per_stage, S = G * P, N = run.nodes;
    // a node's place, for good: with the nodes that started on the same shard as it (its home), in their order. The
    // first coordinator is a node over the shards' own, and has none
    const first = events.find(e => e.e === 'coordinator')?.node ?? -1;
    if (first >= 0 && first < N && home[first] >= 0 && housed[home[first]].length > Math.floor(N / S)) {
      housed[home[first]] = housed[home[first]].filter(n => n !== first);
    }
    // a node's place, for good: with the nodes of its home, the shard it starts on each time it is started (the layout's)
    const home = Int32Array.from({length: N}, (_, n) => n % S), housed = Array.from({length: S}, () => []);
    for (let n = 0; n < N; n++) housed[home[n]].push(n);
    const place = Int32Array.from({length: N}, (_, n) => housed[home[n]].indexOf(n));
    // the shards a node stores by the layout, [the first, how many]: the block its home is in, of blocks as even as can
    // be; null when the run does not say how many a node stores at most
    const store = said(run, 'store', /--store[ =](\d+)/), blocks = store ? Math.ceil(S / store) : 0;
    const first = b => Math.floor(b * S / blocks);
    const stores = n => {
      if (!store) return null;
      const b = Math.floor(((home[n] + 1) * blocks - 1) / S);
      return [first(b), first(b + 1) - first(b)];
    };

    const p = {run, events, G, P, S, N, home, housed, place, stores, work: [], waits: []};
    p.duration = events.length ? events[events.length - 1].t : 0;
    const asked = events.filter(e => e.e === 'request');
    p.requester = asked[0]?.requester ?? -1;
    p.requests = Math.max(1, asked.length);
    p.total = run.tokens ? run.tokens * p.requests : 0;         // the tokens asked for, of all the requests
    p.tokens = events.filter(e => e.e === 'token').map(e => e.t);
    p.usual = median(p.tokens.slice(1).map((x, i) => x - p.tokens[i]));

    // Folded once: the blows (nodes stopped within half a second of each other); how many shards had no node, as it
    // changed; by stage, the times in which a shard of it had none (holes); and each time a node was getting a shard's
    // weights (gets): from its start, or its going to that shard, to its being ready there, or to what ended it before
    p.blows = []; p.empty = []; p.gets = [];
    const holes = Array.from({length: G}, () => []), open = new Map(), c = new Cursor(p);
    const begin = (n, t) => open.set(n, {node: n, shard: c.shard[n], t0: t, t1: Infinity, arrived: false, pulls: c.has(n, c.shard[n]) === false});
    const close = (n, t, arrived) => {
      if (open.has(n)) p.gets.push(Object.assign(open.get(n), {t1: t, arrived}));
      open.delete(n);
    };
    for (let n = 0; n < N; n++) begin(n, 0);
    for (let st = 0; st < G; st++) holes[st].push([0, Infinity]);
    let was = -1;
    for (const e of events) {
      const lacked = e.node === undefined ? null : c.lacks.slice(), on = lacked && c.on[e.node];
      c.apply(e);
      if (e.e === 'done') p.doneAt = e.t;
      if (!lacked) continue;
      if (e.e === 'off' && on) {
        const b = p.blows[p.blows.length - 1];
        if (b && e.t - b.t < 0.5) b.n++; else p.blows.push({t: e.t, n: 1});
      }
      close(e.node, e.t, e.e === 'ready');
      if (c.on[e.node] && !c.ready[e.node]) begin(e.node, e.t);
      for (let st = 0; st < G; st++) {
        if (!lacked[st] && c.lacks[st]) holes[st].push([e.t, Infinity]);
        if (lacked[st] && !c.lacks[st]) holes[st][holes[st].length - 1][1] = e.t;
      }
      if (c.empty !== was) {
        if (p.empty.length && p.empty[p.empty.length - 1][0] === e.t) p.empty[p.empty.length - 1][1] = c.empty;
        else p.empty.push([e.t, c.empty]);
        was = c.empty;
      }
    }
    p.gets.push(...open.values());
    // how long it takes, for one whose end the run does not have: of the run's own that ended, or as in the real runs
    const took = pulls => median(p.gets.filter(m => m.arrived && m.t0 > 0 && m.pulls === pulls).map(m => m.t1 - m.t0));
    p.usualGet = {load: took(false) || 5, pull: took(true) || 45};

    p.hasStages = events.some(e => e.e === 'stage');
    p.stagesEstimated = !p.hasStages && p.tokens.length > 0;
    if (p.hasStages) told(p, holes); else if (p.stagesEstimated) estimate(p, holes, asked.map(e => e.t));

    // the pauses: between two tokens much further apart than usual
    p.pauses = p.tokens.slice(1).map((x, i) => [p.tokens[i], x]).filter(([a, b]) => b - a > 1.5 * p.usual);
    // the first instants, before the nodes are ready, are not shards lost: the axis starts at the first full moment
    const full = p.empty.findIndex(([, n]) => n === 0);
    p.empty = full < 0 ? [] : p.empty.slice(full);
    p.emptyMost = Math.max(1, ...p.empty.map(([, n]) => n));
    p.marks = [0, ...p.blows.map(b => b.t), ...(p.tokens.length ? [p.tokens[0]] : []),
               ...(p.doneAt !== undefined ? [p.doneAt] : []), p.duration].sort((a, b) => a - b);
    return p;
  }

  // --- what the stages do: work, [{stage, from, to}], when each computes; and waits, [{stage, from, filled, to, last}], where
  // the request stands: it came to that stage at `from`, a shard of the stage having no node until `filled`, and the
  // stage went on at `to` (between the two the nodes that came compute again the steps the shard was through: those
  // ready since the stage last computed, at `last`)

  // of a run that says when each stage handed a token on
  function told(p, holes) {
    const pace = p.usual / p.G, last = new Float64Array(p.G).fill(-1);
    let token = 0, end = null;                // the last token's time (or the request's), and the last of these events
    for (const e of p.events) {
      if (e.e === 'token' || (e.e === 'request' && !end)) token = e.t;
      if (e.e !== 'stage') continue;
      const came = Math.max(token, e.stage ? last[e.stage - 1] : 0), from = e.t - pace;
      if (from - came > pace / 2) {
        const lacked = holes[e.stage].filter(([a, b]) => a < from && b > came && b <= e.t);
        const since = lacked.length ? Math.max(came, lacked[0][0]) : came;
        p.waits.push({stage: e.stage, from: since, filled: lacked.length ? lacked[lacked.length - 1][1] : since, to: from,
                      last: last[e.stage]});
      }
      p.work.push({stage: e.stage, from, to: e.t});
      last[e.stage] = e.t;
      end = e;
    }
    if (p.doneAt !== undefined) return;
    const stage = (end.stage + 1) % p.G, hole = holes[stage].find(([, b]) => b > end.t);
    if (hole) p.waits.push({stage, from: Math.max(end.t, hole[0]), filled: hole[1], to: hole[1], last: last[stage]});
  }

  // Of a run that says only when the tokens came: an estimate, by what the protocol has the stages do. A stage computes
  // a step once the stage before has handed it on and each of its own shards has a node ready; nothing waits for shards
  // of other stages. So from a token on, the next goes from stage to stage, as long in each as usual, and stands at one
  // with a shard no node serves until one does. The token's time says when the last stage was through: what is left over
  // is spent where it stood last, by the nodes that came there; if it stood nowhere, at the first stage that nodes came
  // to since it last computed, or else where a blow found it; or, with none of these, before the first stage: nothing
  // says what that wait was for. A prompt goes in pieces, one behind the other.
  function estimate(p, holes, asked) {
    const {G, run, tokens, usual} = p, each = run.tokens || Infinity;
    const piece = said(run, 'chunk', /chunk[_-]len[ =](\d+)/) || 8;             // (the protocol's, unless told otherwise)
    const pieces = Math.max(1, Math.ceil((run.prompt?.tokens ?? 1) / piece));

    const last = new Float64Array(G);           // when each stage last computed

    // pieces through the stages from a time on, `pace` in each; a hole that ends after `until` did not stop them.
    // fresh: the first stage they came to that had got nodes since it last computed, and when
    const wave = (from, pieces, pace, until) => {
      const work = [], waits = [], free = new Float64Array(G);
      let t = from, fresh = null;
      for (let j = 0; j < pieces; j++) {
        t = from;
        for (let stage = 0; stage < G; stage++) {
          t = Math.max(t, free[stage]);
          let stood = null;
          for (const [a, b] of holes[stage]) {
            if (a >= t + pace || b <= t || b > until) continue;
            if (a > t) work.push({stage, from: t, to: a});      // it had begun
            stood ??= {stage, from: Math.max(a, t), last: last[stage]};
            stood.filled = stood.to = t = b;
          }
          if (stood) waits.push(stood);
          else if (!j && !fresh && holes[stage].some(([, b]) => b > last[stage] && b <= t)) fresh = {stage, t};
          if (t === Infinity) return {work, waits, fresh, end: t};
          work.push({stage, from: t, to: t + pace});
          free[stage] = t += pace;
        }
      }
      return {work, waits, fresh, end: t};
    };

    for (let k = 0; k <= tokens.length; k++) {
      const i = each === Infinity ? 0 : Math.floor(k / each), opens = each === Infinity ? !k : k % each === 0;
      const until = tokens[k] ?? Infinity;
      if (until === Infinity && (!usual || p.doneAt !== undefined || i >= asked.length)) break;      // no more is asked for
      const from = Math.min(until, opens ? Math.max(asked[i] ?? 0, tokens[k - 1] ?? 0) : tokens[k - 1]), n = opens ? pieces : 1;
      let pace = usual / G;
      if (until < Infinity) {
        const lacked = Math.max(0, ...holes.map(h => h.reduce((sum, [a, b]) => b > until ? sum : sum + Math.max(0, b - Math.max(a, from)), 0)));
        const even = Math.max(1e-6, until - from - lacked) / (n + G - 1);
        pace = opens || !usual ? even : Math.min(pace, (until - from) / G);
      }
      let w = wave(from, n, pace, until);
      while (w.end > until + 1e-6 && pace > 1e-9) w = wave(from, n, pace *= 0.85, until);
      if (until < Infinity) {
        const spare = until - w.end, long = spare > 0.5 * usual / G;
        let stood = w.waits.length ? Math.max(...w.waits.map(x => x.to)) : from;
        if (long && !w.waits.length) {
          const blow = p.blows.find(b => b.t > from && b.t < w.end)?.t, at = w.work.find(x => x.from <= blow && blow < x.to);
          const it = w.fresh ?? (at && {stage: at.stage, t: blow});
          if (it) { stood = it.t; w.waits.push({stage: it.stage, from: it.t, filled: it.t, to: it.t, last: last[it.stage]}); }
        }
        for (const x of w.work) if (x.from >= stood - 1e-9) { x.from += spare; x.to += spare; }
        for (const x of w.waits) if (x.to >= stood - 1e-9) x.to += spare;
      }
      for (const x of w.work) last[x.stage] = Math.max(last[x.stage], x.to);
      p.work.push(...w.work);
      p.waits.push(...w.waits);
    }
    p.waits.sort((a, b) => a.from - b.from);
  }

  // The run at a time: seek(t) applies the events up to t (from the start again when t is behind).
  class Cursor {
    constructor(p) { this.p = p; this.reset(); }

    reset() {
      const {N, S, G, P, home, housed, place} = this.p;
      this.t = -1; this.i = 0;
      this.on = new Uint8Array(N).fill(1);
      this.ready = new Uint8Array(N);            // it has its shard's weights loaded; until then, on, it is getting them
      this.shard = Int32Array.from(home);        // the shard it is on: from when it goes there, not from when it is ready
      this.replaying = new Uint8Array(N);        // computing again the steps its shard was through
      this.readyAt = new Float64Array(N).fill(-1e9);
      this.offAt = new Float64Array(N).fill(-1e9);
      // a shard's cell, by room: the node there, dark once destroyed, until another takes the room; -1: it went to another shard
      this.rooms = housed.map(nodes => [...nodes]);
      this.room = Int32Array.from(place);
      this.count = new Int32Array(S);            // a shard's nodes: on, ready, and not the coordinator
      this.coordinator = -1;
      this.requested = false; this.admitted = false; this.done = false;
      this.coming = Int32Array.from(housed, nodes => nodes.length);     // ... on, and not ready yet
      this.lacks = new Int32Array(G).fill(P);    // a stage's shards with no node ready
      this.empty = S;                            // ... of all the stages
      this.filling = housed.filter(nodes => nodes.length).length;       // of these, those a node is getting the weights of
      this.full = false;                         // every shard has had a node: the run's start is over
      this.alive = N; this.nReady = 0;
      this.kept = new Uint8Array(N).fill(1);     // its storage has not been wiped
      this.more = new Map();                     // the shards its storage holds besides, that it was ready on
      this.wiped = false;                        // some storage was
      this.requested = false; this.requestedAt = 0;
      this.answered = 0; this.done = false; this.doneAt = 0;            // how many requests are; all of them
      this.tokens = 0; this.tokenAt = -1e9;
      this.longest = 0;                          // the longest time between two tokens so far
      this.hitAt = -1;                           // recovering since: a shard had no node, and no token came since of all the stages
      this.spent = [0, 0, 0]; this.last = 0;     // that recovery's time in each of its parts (part), up to `last`
    }

    // the part a recovery is in: 0 shards have no node and none is on its way (nobody has noticed yet), 1 nodes are getting
    // their weights, 2 every shard has one again and the computation catches up; -1 none of them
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

    waitsAt() { return this.empty && this.admitted && !this.done ? this.stop : -1; }
    // where the request stands now: {stage, last: when that stage last computed, lacks: a shard of it has no node still};
    // null when it goes on
    waitsAt() {
      const w = this.p.waits.find(w => w.from <= this.t && this.t < w.to);
      return w ? {stage: w.stage, last: w.last, lacks: this.t < w.filled} : null;
    }

    // node n's storage holds shard q's weights: by the layout, or since it was ready on it; null when the run does not say
    has(n, q) {
      if (this.more.get(n)?.has(q)) return true;
      const s = this.p.stores(n);
      if (!this.kept[n]) return false;
      return s && q >= s[0] && q < s[0] + s[1];
    }

    // how many nodes that run store each shard; null when the run does not say. No run says when a wiped storage holds
    // again what the layout has it hold: from then on they are at least so many
    copies() {
      const {N, S, stores} = this.p, copies = new Int32Array(S);
      for (let n = 0; n < N; n++) {
        const s = stores(n);
        if (!s) return null;
        if (!this.on[n]) continue;
        if (this.kept[n]) for (let q = s[0]; q < s[0] + s[1]; q++) copies[q]++;
        for (const q of this.more.get(n) ?? []) copies[q]++;
      }
      return copies;
    }

    counted(n) { return this.on[n] && this.ready[n] && this.shard[n] >= 0 && n !== this.coordinator; }
    // f changes node n: what is counted of the shard it is on, before and after
    change(n, f) { this.tally(n, -1); f(); this.tally(n, 1); }
    tally(n, by) {
      if (!this.on[n]) return;
      const q = this.shard[n], lacked = !this.count[q], filled = lacked && this.coming[q] > 0;
      (this.ready[n] ? this.count : this.coming)[q] += by;
      if (this.ready[n]) this.nReady += by;
      const lacks = !this.count[q], now = lacks - lacked;
      this.empty += now; this.lacks[Math.floor(q / this.p.P)] += now;
      this.filling += (lacks && this.coming[q] > 0) - filled;
    }

    // node n goes to shard q (change's f): out of its room, into its own there, or the first with nobody in it
    go(n, q) {
      const {home, place, housed} = this.p, from = this.shard[n], left = this.rooms[from], to = this.rooms[q];
      if (from === q && to[this.room[n]] === n) return;
      if (left[this.room[n]] === n) left[this.room[n]] = -1;
      while (left.length > housed[from].length && left[left.length - 1] < 0) left.pop();
      const free = m => m === undefined || m < 0 || !this.on[m];
      let i = q === home[n] && free(to[place[n]]) ? place[n] : to.findIndex(free);
      if (i < 0) i = to.length;
      to[i] = n; this.room[n] = i; this.shard[n] = q;
    }

    // the coordinator is not one of its shard's nodes: the counts of the old holder's shard and of the new one's
    // are taken with the old holder and put back with the new one
    coordinatorIs(n) {
      const touched = [...new Set([this.coordinator, n])].filter(x => x >= 0);
      for (const x of touched) if (this.counted(x) && --this.count[this.shard[x]] === 0) { this.empty++; this.lost(this.shard[x]); }
      this.coordinator = n;
      for (const x of touched) if (this.counted(x) && this.count[this.shard[x]]++ === 0 && --this.empty === 0) { this.resumed = this.stop; this.stop = -1; }
    }

    apply(e) {
      const n = e.node, part = this.part();
      if (part >= 0) this.spent[part] += e.t - this.last;
      this.last = e.t;
      switch (e.e) {
        case 'off':
          if (!this.on[n]) break;
          this.change(n, () => { this.on[n] = 0; this.ready[n] = 0; });
          this.alive--; this.offAt[n] = e.t; this.replaying[n] = 0;
          break;
        case 'on':                               // it starts on its home shard, wherever it was
          if (e.wiped) { this.kept[n] = 0; this.more.delete(n); this.wiped = true; }
          if (this.on[n]) break;
          this.change(n, () => { this.go(n, this.p.home[n]); this.on[n] = 1; });
          this.alive++;
          break;
        case 'ready': {
          this.change(n, () => { this.go(n, e.shard); this.ready[n] = 1; });
          this.readyAt[n] = e.t;
          if (!this.has(n, e.shard)) this.more.set(n, (this.more.get(n) ?? new Set()).add(e.shard));
          break;
        }
        case 'assigned':
          this.change(n, () => { this.go(n, e.shard); this.ready[n] = 0; });
          this.replaying[n] = 0;
          break;
        case 'coordinator': if (n < N) this.coordinatorIs(n); break;
        case 'steps_down': if (n === this.coordinator) this.coordinatorIs(-1); break;
        case 'request': if (!this.requested) this.requestedAt = e.t; this.requested = true; break;
        case 'admitted': this.admitted = true; break;
        case 'token':
          if (this.tokens) this.longest = Math.max(this.longest, e.t - this.tokenAt);
          this.tokens = e.n; this.tokenAt = e.t;
          // one that was past the lost shards already does not end it: the next still stands there
          if (!this.empty && !this.p.waits.some(w => w.from >= e.t && w.from < (this.p.tokens[e.n] ?? Infinity))) this.hitAt = -1;
          break;
        case 'done': if (++this.answered >= this.p.requests) { this.done = true; this.doneAt = e.t; this.hitAt = -1; } break;
        case 'replay': if (this.on[n]) this.replaying[n] = 1; break;
        case 'replayed': this.replaying[n] = 0; break;
      }
      if (!this.empty) this.full = true;
      if (this.full && this.empty && this.requested && !this.done && this.hitAt < 0) { this.hitAt = e.t; this.spent = [0, 0, 0]; }
    }

    seek(t) {
      if (t < this.t) this.reset();
      const ev = this.p.events;
      while (this.i < ev.length && ev[this.i].t <= t) this.apply(ev[this.i++]);
      this.t = t;
      return this;
    }
  }

  return {parse, prepare, Cursor};
})();

if (typeof module !== 'undefined') module.exports = Timeline;
