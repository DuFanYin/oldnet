'use strict';
// A timeline (../timeline.md) read, and folded into the state of its run at a time. The state is folded of the run's
// events and of nothing else: what a run did not say is not worked out some other way. `said` has what it did say of
// the things not every run says, and the page writes of the rest that the run did not say. Nothing is drawn here.
const Timeline = (() => {

  // text of a timeline -> what the page needs of it, worked out once
  function parse(text) {
    const lines = text.split('\n').filter(s => s.trim());
    const run = JSON.parse(lines[0]), events = lines.slice(1).map(s => JSON.parse(s));
    if (run.timeline !== 2) throw new Error('not a timeline of version 2');
    return prepare(run, events);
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
    // what this run says, of what not every run does: when its nodes begin each step and are through it; at which
    // all-reduce a step waits; what their storages hold
    p.recorded = {steps: kinds.has('step_started') && kinds.has('step_done'), waits: kinds.has('allreduce_started'),
                  stores: kinds.has('storage')};
    p.duration = events.length ? events[events.length - 1].t : 0;
    const asked = events.filter(e => e.e === 'request');
    p.requester = asked[0]?.requester ?? -1;
    p.requests = Math.max(1, asked.length);
    p.tokens = events.filter(e => e.e === 'token').map(e => e.t);
    // from each token to the next of the same request; how long that usually is; and the pauses, much longer ones
    const between = [], last = new Map();
    for (const e of events) {
      if (e.e !== 'token') continue;
      if (last.has(e.requester)) between.push([last.get(e.requester), e.t]);
      last.set(e.requester, e.t);
    }
    p.usual = median(between.map(([a, b]) => b - a));
    p.pauses = between.filter(([a, b]) => b - a > 1.5 * p.usual);

    // Folded once: the blows (nodes' processes ended within half a second of each other), and until when each is the
    // last thing that happened (a node goes to another shard, or a token comes); what else was done to the run (acts:
    // {t, what, n: to how many at that time}); how many shards had no node, as it changed; when the last request was
    // answered; and the run's state every KEEP events, for going back
    p.blows = []; p.blowUntil = []; p.acts = []; p.empty = []; p.kept = [];
    const c = new Cursor(p);
    let was = -1;
    for (const e of events) {
      if (c.i % KEEP === 0) p.kept.push(own(c));
      const ran = e.e === 'off' && e.node !== undefined && c.on[e.node], what = act(e);
      c.apply(e); c.i++;
      if (ran) {
        const b = p.blows[p.blows.length - 1];
        if (b && e.t - b.t < 0.5) b.n++; else { p.blows.push({t: e.t, n: 1}); p.blowUntil.push(Infinity); }
      }
      if (p.blows.length && p.blowUntil[p.blows.length - 1] === Infinity && !ran
          && (e.e === 'token' || (e.e === 'assigned' && e.was >= 0))) p.blowUntil[p.blows.length - 1] = e.t;
      if (what) {
        const a = p.acts[p.acts.length - 1];
        if (a && a.t === e.t && a.what === what) a.n++; else p.acts.push({t: e.t, what, n: 1});
      }
      if (c.done && p.doneAt === undefined) p.doneAt = e.t;
      if (c.empty !== was) {
        if (p.empty.length && p.empty[p.empty.length - 1][0] === e.t) p.empty[p.empty.length - 1][1] = c.empty;
        else p.empty.push([e.t, c.empty]);
        was = c.empty;
      }
    }

    // the first instants, before the nodes are ready, are not shards lost: the axis starts at the first full moment
    const full = p.empty.findIndex(([, n]) => n === 0);
    p.empty = full < 0 ? [] : p.empty.slice(full);
    p.emptyMost = Math.max(1, ...p.empty.map(([, n]) => n));
    p.marks = [...new Set([0, ...p.blows.map(b => b.t), ...p.acts.map(a => a.t), ...(p.tokens.length ? [p.tokens[0]] : []),
                           ...(p.doneAt !== undefined ? [p.doneAt] : []), p.duration])].sort((a, b) => a - b);
    // Of each recovery, as the first line gives them: when it ended and the first token from then on, between which
    // it is the last thing that happened ([begun, ended, the token's time]; null: it did not end); and the longest of
    // its stalls that a bound holds for ({since, until, limit}; null: none)
    const ends = r => r[r.length - 1][1] < 0 ? r[r.length - 1][0] : null;
    p.resumed = (run.recoveries ?? []).map(r => ends(r) === null ? null
      : [r[0][0], ends(r), p.tokens.find(t => t >= ends(r)) ?? Infinity]);
    p.bounds = (run.recoveries ?? []).map((_, i) => (run.stalls?.[i] ?? []).filter(s => s[2] !== null)
      .map(([since, until, limit]) => ({since, until: until ?? p.duration, limit}))
      .reduce((a, b) => a && a.until - a.since >= b.until - b.since ? a : b, null));
    return p;
  }

  // What the run did to a node that a node is not built to withstand, or that cost it its storage, by the event that
  // says it: a node's mark has it until its process starts again (Cursor.hurt: its place here; 0: nothing)
  const HURT = ['', 'corrupt', 'hang', 'forget', 'unreadable'];
  // what an event says was done to the run besides a node's process ended, as the time axis names it; null: nothing
  const act = e => e.e === 'on' ? (e.wiped ? 'WIPED' : 'RESTART') : e.e === 'stop' ? (e.frozen ? 'FREEZE' : 'STOP')
    : e.e === 'cont' ? 'CONT' : e.e === 'cut' ? (e.oneway ? 'ONE WAY' : 'CUT') : e.e === 'heal' ? 'HEAL'
    : e.e === 'off' && e.node === undefined ? 'REQUESTER OFF' : HURT.indexOf(e.e) > 0 ? e.e.toUpperCase() : null;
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
      this.stopped = new Uint8Array(N);          // ... and is stopped for a while (stop, cont): it serves nobody
      this.frozen = new Uint8Array(N);           // ... its kernel with it: what arrives meanwhile is lost
      this.hurt = new Uint8Array(N);             // what the run did to it since its process started (HURT; 0: nothing)
      this.ready = new Uint8Array(N);            // it has its shard's weights loaded; until then, on, it is getting them
      this.shard = Int32Array.from(home);        // the shard whose cell its mark is in: while it runs, the one it is on
                                                 // (-1: none, between its `start` and its first `assigned`)
      this.movedAt = new Float64Array(N).fill(-1e9);      // since when it is on it
      this.stored = Array.from({length: N}, () => []);    // the shards whose weights its storage holds, as it said
                                                 // since its process started (which says nothing of an empty one)
      this.pull = new Array(N).fill(null);       // the weights it pulls into its storage: {shard, done, of}, in ranges
      this.asks = new Int32Array(N).fill(-1);    // the requester whose request its lane computes (-1: none)
      this.through = new Int32Array(N).fill(-1); // the step of that request its KV cache includes
      this.joins = new Uint8Array(N);            // it began on it with no KV cache after its stage had gone on, and has
                                                 // not been level with its stage since
      this.installed = new Int32Array(N).fill(-1);        // the step of the snapshot its KV cache was made from (-1: none)
      this.atStep = new Uint8Array(N);           // it has begun a step and is not through it
      this.throughAt = new Float64Array(N).fill(-1e9);    // when it was last through one, but those it caught up by
      this.wait = new Int32Array(N).fill(-1);    // the all-reduce whose sum its step waits for (-1: none)
      this.waitAt = new Float64Array(N).fill(-1e9);       // ... and since when
      this.offAt = new Float64Array(N).fill(-1e9);
      // a shard's cell, by room: the node there, dark once its process ended, until another takes the room; -1: it went
      // to another shard
      this.rooms = housed.map(nodes => [...nodes]);
      this.room = Int32Array.from(place);
      this.count = new Int32Array(S);            // a shard's nodes that serve it
      this.coming = new Int32Array(S);           // ... that get its weights
      this.empty = S;                            // the shards that no node serves
      this.full = false;                         // every shard has had a node: the run's start is over
      this.alive = 0; this.nReady = 0;
      // The requests, by requester: {requester, at: when it was asked, promptTokens, asked: how many tokens it asks for (0:
      // the run does not say), prompt: the steps of its prompt, steps: all its steps, tokens: those its requester has,
      // tokenAt: when the last came, longest: the longest time between two so far, done, doneAt, through: by stage the
      // step the stage is through, throughAt: since when}. A step is so many tokens of the prompt (the run's `chunk`),
      // the last of which gives the first token, or a token after it
      this.requests = new Map();
      this.answered = 0; this.done = false;      // how many requests are; all of them
      this.cuts = new Map();                     // the paths cut now, by the cut's number: {a, b, oneway}
      this.gone = new Map();                     // the requesters whose processes ended: when
      this.held = new Map();                     // the requesters stopped for a while: since when
    }

    // which of the run's recoveries is told of at this time: the first begun that has not ended, or else the last
    // begun; -1: none has begun
    told() {
      const t = this.t, all = this.p.run.recoveries ?? [];
      let last = -1;
      for (let i = 0; i < all.length; i++) {
        const r = all[i], end = r[r.length - 1];
        if (r[0][0] > t) continue;
        if (!(end[1] < 0 && end[0] <= t)) return i;
        last = i;
      }
      return last;
    }

    // The recovery at this time, as the run's first line gives its recoveries (each [[t, the part it is in from t],
    // ...], the last with part -1 if it ended): the first begun that has not ended, or else the last begun. {since:
    // when it began (-1: none is under way), now: the part it is in (0 shards have no node and none is on its way, 1
    // nodes are getting their weights, 2 every shard has one again and those that came catch up with their stage; -1:
    // none), spent: its time in each part up to now, which stays after it until the next one}
    recovery() {
      const t = this.t, found = this.p.run.recoveries?.[this.told()], spent = [0, 0, 0];
      let now = -1;
      for (let i = 0; found && i < found.length && found[i][0] <= t; i++) {
        const [since, part] = found[i];
        now = part;
        if (part >= 0) spent[part] += Math.min(t, found[i + 1]?.[0] ?? t) - since;
      }
      return {since: now >= 0 ? found[0][0] : -1, now, spent};
    }

    // The stall to tell of, of that recovery, as the first line gives its stalls ([since, until, the longest the run's
    // bound lets the request stand; null: no bound holds]): the one the request is in, or its longest up to now once
    // the last of them is over. {since, stood: for how long up to now, limit}; null: the run gives none that has begun
    stall() {
      const t = this.t, begun = (this.p.run.stalls?.[this.told()] ?? []).filter(s => s[0] <= t);
      if (!begun.length) return null;
      const last = begun[begun.length - 1], stood = s => Math.min(s[1] ?? t, t) - s[0];
      const s = last[1] !== null && last[1] <= t ? begun.reduce((a, b) => stood(b) > stood(a) ? b : a) : last;
      return {since: s[0], stood: stood(s), limit: s[2]};
    }

    // the request the page tells of: the first asked that is not answered, or the last when all are; null before any
    current() {
      let r = null;
      for (r of this.requests.values()) if (!r.done) return r;
      return r;
    }

    // node n can compute on its shard, and give others what it has
    serves(n) { return this.on[n] && this.ready[n] && !this.stopped[n]; }

    // the step shard q's nodes are through of a requester's request: the furthest of those that serve it
    best(q, requester) {
      let best = -1;
      for (const n of this.rooms[q]) {
        if (n >= 0 && this.serves(n) && this.asks[n] === requester) best = Math.max(best, this.through[n]);
      }
      return best;
    }

    // How far node n, catching up, is: the share it has of the steps its stage is through. null when it does not catch up:
    // it is level with its stage, or was once since it began there
    share(n) {
      const r = this.joins[n] && this.serves(n) ? this.requests.get(this.asks[n]) : undefined;
      if (!r || r.done) return null;
      const has = this.through[n] + 1, all = r.through[Math.floor(this.shard[n] / this.p.P)] + 1;
      return has < all ? has / all : null;
    }

    // how long node n's step has waited for a sum, of the time a stage usually takes for a token: 0 to 1, that long or more
    waited(n) {
      const {usual, G} = this.p;
      return this.wait[n] < 0 || !usual ? 0 : Math.min(1, (this.t - this.waitAt[n]) * G / usual);
    }

    // Where request r is: the earliest of its steps that has come to a stage (the stage before is through it; to the first
    // stage, once the request is asked, or the last stage is through the step before) and that the stage is not through.
    // {stage, step, since: when it came there, choosing: the stage's nodes wait for the token to be chosen, of which every
    // shard of the layout gives a part, lacks: the shards it needs something of that cannot give it now, as no node serves
    // them or those that do are not that far}. null when the run does not say its nodes' steps, or no step is left
    front(r) {
      const {G, P, S, recorded, run} = this.p, before = g => g ? g - 1 : G - 1;
      let stage = -1, step = r.steps;
      for (let g = 0; recorded.steps && g < G; g++) {
        const s = r.through[g] + 1, given = r.through[before(g)];
        if (s < step && (g ? given >= s : s < r.prompt || given >= s - 1)) { stage = g; step = s; }
      }
      if (stage < 0) return null;
      const lacking = (first, count, through) => Array.from({length: count}, (_, i) => first + i)
        .filter(q => !this.count[q] || this.best(q, r.requester) < through);
      const waits = this.rooms.slice(stage * P, (stage + 1) * P).flat()
        .filter(n => n >= 0 && this.serves(n) && this.atStep[n] && this.asks[n] === r.requester && this.through[n] === step - 1)
        .map(n => this.wait[n]);
      const choosing = waits.includes(run.allreduces?.head), handoff = run.allreduces?.handoff;
      const lacks = choosing ? lacking(0, S, -1) : lacking(stage * P, P, step - 1);
      if (stage && waits.length && waits.every(at => at === handoff)) lacks.push(...lacking((stage - 1) * P, P, step));
      const came = stage || step >= r.prompt ? r.throughAt[before(stage)] : r.at;
      return {stage, step, since: Math.max(came, r.throughAt[stage]), choosing, lacks};
    }

    // the one state request r is in, and where it is: {is, front}
    state(r) {
      const front = r.done ? null : this.front(r);
      return {is: r.done ? 'done' : front?.lacks.length ? 'stalled' : r.tokens ? 'decode' : 'prefill', front};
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
      if (this.ready[n]) this.nReady += by;
      if (this.stopped[n]) return;
      const lacked = !this.count[q];
      (this.ready[n] ? this.count : this.coming)[q] += by;
      this.empty += !this.count[q] - lacked;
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

    // node n is at no step any more, if it was
    rest(n) { this.atStep[n] = 0; this.wait[n] = -1; }

    // node n has no KV cache of the request its lane computes
    empties(n, joins) { this.rest(n); this.through[n] = this.installed[n] = -1; this.joins[n] = joins; }

    apply(e) {
      const {G, P, run} = this.p, n = e.node;
      switch (e.e) {
        case 'start':                            // its process starts: nothing of one before is left
          this.change(n, () => {
            this.vacate(n); this.ready[n] = this.stopped[n] = 0; this.alive += !this.on[n]; this.on[n] = 1;
          });
          this.frozen[n] = this.hurt[n] = 0;
          this.stored[n] = []; this.pull[n] = null; this.asks[n] = -1; this.empties(n, 1);
          break;
        case 'off':                              // (`on` is the experiment's mark only: the node's own `start`
          if (n === undefined) this.gone.set(e.requester, e.t);         // follows it)
          if (n === undefined || !this.on[n]) break;
          this.rest(n);
          this.change(n, () => { this.on[n] = this.ready[n] = this.stopped[n] = this.frozen[n] = 0; });
          this.alive--; this.offAt[n] = e.t; this.pull[n] = null;
          break;
        case 'assigned':
          this.change(n, () => { this.vacate(n); this.enter(n, e.shard); this.ready[n] = 0; });
          this.empties(n, 1); this.movedAt[n] = e.t;
          break;
        case 'ready':
          this.change(n, () => {
            if (this.shard[n] !== e.shard) { this.vacate(n); this.enter(n, e.shard); }
            this.ready[n] = 1;
          });
          break;
        case 'storage': this.stored[n] = e.shards; break;
        case 'pulled': this.pull[n] = e.done < e.of ? {shard: e.shard, done: e.done, of: e.of} : null; break;
        case 'request_started':
          this.asks[n] = e.requester;
          this.empties(n, this.requests.get(e.requester)?.through[Math.floor(this.shard[n] / P)] >= 0);
          break;
        case 'dropped': this.empties(n, 1); break;
        case 'step_started': if (this.shard[n] >= 0) this.atStep[n] = 1; break;
        case 'allreduce_started': if (this.atStep[n]) { this.wait[n] = e.allreduce; this.waitAt[n] = e.t; } break;
        case 'allreduce_done': this.wait[n] = -1; break;
        case 'installed':
        case 'step_done': {
          this.rest(n);
          this.through[n] = e.step;
          if (!this.joins[n]) this.throughAt[n] = e.t;
          if (e.e === 'installed') this.installed[n] = e.step;
          const g = Math.floor(this.shard[n] / P), r = this.requests.get(this.asks[n]);
          if (g < 0 || !r) break;
          // its stage is through the steps each of its shards has a node through
          let minStep = Infinity;
          for (let q = g * P; q < (g + 1) * P; q++) minStep = Math.min(minStep, this.best(q, r.requester));
          if (minStep > r.through[g]) { r.through[g] = minStep; r.throughAt[g] = e.t; }
          if (e.step >= r.through[g]) this.joins[n] = 0;
          break;
        }
        case 'stop': case 'cont':
          if (n === undefined) { if (e.e === 'stop') this.held.set(e.requester, e.t); else this.held.delete(e.requester); break; }
          this.change(n, () => { this.stopped[n] = e.e === 'stop'; });
          this.frozen[n] = e.e === 'stop' && e.frozen ? 1 : 0;
          break;
        case 'corrupt': case 'hang': case 'forget': case 'unreadable':
          if (n !== undefined) this.hurt[n] = HURT.indexOf(e.e);
          break;
        case 'cut': this.cuts.set(e.id, {a: e.a, b: e.b, oneway: Boolean(e.oneway)}); break;
        case 'heal': this.cuts.delete(e.id); break;
        case 'request': {
          const promptTokens = e.prompt ?? run.prompt?.tokens ?? 0, asked = e.tokens ?? run.tokens ?? 0;
          const prompt = run.chunk && promptTokens ? Math.ceil(promptTokens / run.chunk) : 1;
          this.requests.set(e.requester, {requester: e.requester, at: e.t, promptTokens, asked, prompt,
                                          steps: prompt + (asked || Infinity) - 1, tokens: 0, tokenAt: -1e9, longest: 0,
                                          done: false, doneAt: -1e9,
                                          through: new Int32Array(G).fill(-1), throughAt: new Float64Array(G).fill(e.t)});
          break;
        }
        case 'token': {
          const r = this.requests.get(e.requester);
          if (!r) break;
          if (r.tokens) r.longest = Math.max(r.longest, e.t - r.tokenAt);
          r.tokens = e.n; r.tokenAt = e.t;
          break;
        }
        case 'done': {
          const r = this.requests.get(e.requester);
          if (r) { r.done = true; r.doneAt = e.t; }
          this.done = ++this.answered >= this.p.requests;
          break;
        }
      }
      if (!this.empty) this.full = true;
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

  // Node n's own part of the run, for whoever looks at that node alone: {runs: [[from, to]], while its process ran
  // (to the run's end, of one that did not end); stops: the same of when it was stopped; stays: [{shard, from, ready:
  // when its weights were loaded (null: never there), to}], a stay on a shard each; steps: when its KV cache came to
  // include a further step; events: its events but those of its sums, in order}
  function life(p, n) {
    const out = {runs: [], stops: [], stays: [], steps: [], events: []};
    const open = list => list.length && list[list.length - 1][1] === null ? list[list.length - 1] : null;
    const close = (list, t) => { const span = open(list); if (span) span[1] = t; };
    const leave = t => { const stay = out.stays[out.stays.length - 1]; if (stay && stay.to === null) stay.to = t; };
    for (const e of p.events) {
      if (e.node !== n) continue;
      if (e.e !== 'allreduce_started' && e.e !== 'allreduce_done') out.events.push(e);
      if (e.e === 'start') { close(out.runs, e.t); leave(e.t); out.runs.push([e.t, null]); }
      else if (e.e === 'off') { close(out.runs, e.t); close(out.stops, e.t); leave(e.t); }
      else if (e.e === 'stop') out.stops.push([e.t, null]);
      else if (e.e === 'cont') close(out.stops, e.t);
      else if (e.e === 'assigned') { leave(e.t); out.stays.push({shard: e.shard, from: e.t, ready: null, to: null}); }
      else if (e.e === 'ready') { const stay = out.stays[out.stays.length - 1]; if (stay && stay.to === null) stay.ready = e.t; }
      else if (e.e === 'step_done' || e.e === 'installed') out.steps.push(e.t);
    }
    close(out.runs, p.duration); close(out.stops, p.duration); leave(p.duration);
    return out;
  }

  // Shard q's own part of the run: [[t, how many nodes serve it from then, how many get its weights]], as either changed
  function served(p, q) {
    const c = new Cursor(p), out = [];
    for (const e of p.events) {
      c.apply(e);
      const last = out[out.length - 1];
      if (last && last[1] === c.count[q] && last[2] === c.coming[q]) continue;
      if (last && last[0] === e.t) { last[1] = c.count[q]; last[2] = c.coming[q]; } else out.push([e.t, c.count[q], c.coming[q]]);
    }
    return out;
  }

  return {parse, prepare, Cursor, HURT, life, served};
})();

if (typeof module !== 'undefined') module.exports = Timeline;
