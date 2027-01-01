'use strict';
// The choices: a run is chosen by what it is of, an option at a time; none is typed. They read as a sentence: a run
// with nothing done to it, or nodes destroyed, or another fault; a prompt of so many tokens, on so many nodes, so many
// of them destroyed, in so many blows; then whose data it is, the real processes' or the simulator's.
//
// What can be chosen is written here and not taken from the runs there are: every choice, and every option of it, is
// on the page whatever the runs are, and every option can be taken. What is chosen is therefore not a run but what a
// run is to be of, a value for each choice (`want`). The page then shows the run there is of that; where there is
// none, the run that is nearest to it, and says beside it in which choices that run is not what was chosen. Nearest
// keeps the choices that come first before those that come after, so whose data it is gives way first: a simulation
// stands in for the real processes' run of the same thing, and only then a run of something else. A run that is of
// something not written here has its option beside the others.
//
// What is chosen is worked out here, and choices.js draws it.
const Catalog = (() => {
  const short = n => n < 1000 ? String(n) : `${(n / 1000).toFixed(n < 10000 ? 1 : 0)}K`;
  // a timeline's source (timeline.md), as the page names it, and what it is
  const DATA = {processes: ['EMULATION', 'a run of the real processes'], simulator: ['SIMULATION', 'a run of the simulator']};
  const SCENES = {undisturbed: 'NO FAULT', destroyed: 'DESTROYED', faults: 'OTHER FAULTS'};
  // the faults besides nodes destroyed, as a timeline's scene names them: the page's name, and what is done
  const FAULTS = {
    restart: ['RESTARTED', 'a process ends, and starts again with its storage'],
    wipe: ['STORAGE WIPED', 'a process ends, and starts again with an empty storage'],
    stop: ['STOPPED', 'a process does not run for a while; its kernel still queues what arrives'],
    freeze: ['FROZEN', 'a process and its kernel do not run for a while: what arrives is lost'],
    cut: ['NETWORK CUT', 'a set of nodes cannot reach the others, nor they the set'],
    oneway: ['CUT ONE WAY', 'what one set of nodes sends another is lost'],
    unread: ['LOG UNREADABLE', 'a value of a node\'s logs cannot be read, and the node treats its storage as lost'],
    corrupt: ['KV CACHE CHANGED', 'a node\'s KV caches are changed: the protocol is not built to withstand it'],
    hang: ['COMPUTE HANGS', 'a node\'s compute side computes nothing more: the protocol is not built to withstand it'],
    forget: ['LOGS LOST UNTOLD', 'a node\'s storage loses its logs and the node is not told: the protocol is not built to withstand it'],
    requester: ['REQUESTER', 'the requester\'s process ends, or is stopped for a while'],
  };
  const upper = v => String(v).toUpperCase();

  // a choice: what a run is of by it (key), its name, how it is drawn, and the options it has whatever the runs are
  const AXES = [
    {key: 'scene', title: 'RUN', as: 'buttons', values: Object.keys(SCENES), label: v => SCENES[v] ?? upper(v)},
    {key: 'fault', title: 'FAULT', as: 'list', values: Object.keys(FAULTS), label: v => FAULTS[v]?.[0] ?? upper(v),
     what: v => FAULTS[v]?.[1] ?? ''},
    {key: 'layout', title: 'STAGES × SHARDS', as: 'list', values: [], label: String},       // (those the runs are of)
    {key: 'prompt', title: 'PROMPT TOKENS', as: 'buttons', values: [18, 256, 512], label: short},
    {key: 'nodes', title: 'NODES', as: 'bar', values: [1, 2, 3, 4, 5], label: v => `k=${v}`,      // by how many a shard has
     what: v => `${v} ${v === 1 ? 'node' : 'nodes'} a shard`},
    {key: 'destroyed', title: 'DESTROYED', as: 'bar', values: [0, 25, 50, 75, Infinity],           // a percent, or MAX
     label: v => v === Infinity ? 'MAX' : `${v}%`},
    {key: 'blows', title: 'IN', as: 'buttons', values: [1, 2], label: v => v === 1 ? 'ONE BLOW' : `${v} BLOWS`},
    {key: 'source', title: 'DATA', as: 'buttons', values: Object.keys(DATA), label: v => DATA[v]?.[0] ?? upper(v),
     what: v => DATA[v]?.[1] ?? ''},
  ];
  const KEYS = AXES.map(axis => axis.key);
  const NONE = 'no run of this yet: the nearest there is is shown in its place';

  // the percent of its nodes that a run's request can go on after at the most: a node is left for each shard; and the
  // same of any run with k nodes a shard
  const most = r => Math.round(100 * (r.nodes - r.stages * r.shards_per_stage) / r.nodes);
  const mostOf = k => Math.round(100 * (k - 1) / k);

  // What a run is of, by choice: a value, or undefined when the run has none of that choice; of `fault` the list of
  // its faults. Of an undisturbed run none of the nodes are destroyed, in no blow
  function of(r) {
    const name = r.scene?.name, quiet = name === 'undisturbed', destroyed = quiet ? 0 : r.scene?.destroyed;
    return {scene: name ?? 'other', fault: name === 'faults' ? r.scene.faults ?? [] : [],
            layout: `${r.stages} × ${r.shards_per_stage}`, prompt: r.prompt?.tokens || undefined,
            nodes: Math.floor(r.nodes / (r.stages * r.shards_per_stage)),
            destroyed: !quiet && destroyed === most(r) ? Infinity : destroyed, blows: r.scene?.blows, source: r.source};
  }
  // run r has value v of the choice `key` (undefined: it has none of that choice)
  const has = (r, key, v) => key !== 'fault' ? of(r)[key] === v : v === undefined ? !of(r).fault.length : of(r).fault.includes(v);
  // run r is of all that is wanted
  const is = (r, want) => KEYS.every(k => has(r, k, want[k]));

  // what is chosen when run r is: what it is of, and of a run with several faults the one given, if it has it
  function wantOf(r, fault) {
    const all = of(r);
    return {...all, fault: all.fault.includes(fault) ? fault : all.fault[0]};
  }

  // What is wanted, made whole: the choices that go with which run it is say the same as it does. changed: the choice
  // that was just taken, which is kept as it is
  function settle(want, changed) {
    const w = {...want}, limit = mostOf(w.nodes);
    // (the nodes changed to one a shard, of which none can go: nodes destroyed are then wanted no more)
    if (w.scene === 'destroyed' && limit === 0 && changed === 'nodes') w.scene = 'undisturbed';
    if (w.scene === 'undisturbed') Object.assign(w, {destroyed: 0, blows: undefined, fault: undefined});
    else if (w.scene === 'destroyed') {
      w.fault = undefined;
      w.blows ??= 1;
      // an amount that is the most for these nodes, or past it when the nodes were changed under it, is MAX
      if (!(w.destroyed > 0) || w.destroyed === limit || (changed === 'nodes' && w.destroyed > limit)) w.destroyed = Infinity;
    } else if (w.scene === 'faults') Object.assign(w, {destroyed: undefined, blows: undefined, fault: w.fault ?? AXES[1].values[0]});
    return w;
  }

  // an option taken: what is wanted then
  function take(want, key, v) {
    const w = {...want, [key]: v};
    if (key === 'destroyed') w.scene = v === 0 ? 'undisturbed' : 'destroyed';
    if (key === 'blows') w.scene = 'destroyed';
    if (key === 'fault') w.scene = 'faults';
    return settle(w, key);
  }

  // The run to show for what is wanted: the one that is of it, or else the nearest, which keeps the choices that come
  // first before those that come after; of several as near, the one shown now (`now`), if it is among them. {run,
  // lacks: the choices in which it is not what is wanted: [{title, wanted, shown: the two values as the page names
  // them}], none when it is a run of what is wanted}
  function show(runs, want, now) {
    const kept = r => KEYS.map(k => has(r, k, want[k]));
    const better = (a, b) => {
      const x = kept(a), y = kept(b), i = x.findIndex((same, i) => same !== y[i]);
      return i < 0 ? (b === now) - (a === now) : y[i] - x[i];
    };
    const run = [...runs].sort(better)[0], shown = wantOf(run, want.fault);
    const named = (axis, v) => v === undefined ? 'none' : axis.label(v);
    // (a choice that what is wanted has none of is not one the run lacks: it goes with which run it is)
    return {run, lacks: AXES.filter(axis => want[axis.key] !== undefined && !has(run, axis.key, want[axis.key]))
      .map(axis => ({title: axis.title, wanted: named(axis, want[axis.key]), shown: named(axis, shown[axis.key])}))};
  }

  const inOrder = (values, written) => [...new Set(values)].filter(v => v !== undefined).sort((a, b) => {
    const i = written.indexOf(a), j = written.indexOf(b);
    if (typeof a === 'number' && typeof b === 'number') return a - b;
    return i >= 0 && j >= 0 ? i - j : i >= 0 ? -1 : j >= 0 ? 1 : a > b ? 1 : a < b ? -1 : 0;
  });

  // The choices as they stand with what is wanted: [{key, title, as, now: its value (undefined: none of this choice
  // is wanted), options}], every one of AXES. An option: {v, label, what: what it is, has: there is a run of what is
  // wanted once it is taken, why: what to say of it when there is none}
  function groups(runs, want) {
    return AXES.map(({key, title, as, values, label, what}) => {
      const found = runs.flatMap(r => key === 'fault' ? of(r).fault : [of(r)[key]]);
      const options = inOrder([...values, ...found], values).map(v => {
        const then = take(want, key, v), there = runs.some(r => is(r, then));
        return {v, label: label(v), what: what?.(v) ?? '', has: there, why: there ? '' : NONE};
      });
      return {key, title, as, now: want[key], options};
    });
  }

  // The amounts destroyed as points of a bar, of the options of that choice and for the nodes wanted: {v, at: the
  // percent, has, why, max: it is the most the request can go on after, past: it is more than that}, in the bar's
  // order. MAX is at the percent that leaves a node for each shard: an amount that is that percent is MAX itself and
  // has no point of its own (with a node a shard that is none destroyed, which is then MAX's point). One past it is
  // not out of the question (the request stops), so it is there; it can be taken when there is a run of it
  function amounts(options, want) {
    const limit = mostOf(want.nodes);
    return options.map(x => ({...x, at: x.v === Infinity ? limit : x.v, max: x.v === Infinity || x.v === limit}))
      .filter(x => limit ? !(x.max && x.v !== Infinity) : x.v !== Infinity)
      .map(x => ({...x, past: x.at > limit, why: x.at > limit && !x.has ? 'more than the most the request can go on after, and no run of it' : x.why}))
      .sort((a, b) => a.at - b.at);
  }

  // the runs that the choices do not tell from run r (other seeds, other lengths of answer, a fault more), r among
  // them; fault: of a run with several faults, the one it is shown by
  function alikes(runs, r, fault) {
    const shown = wantOf(r, fault);
    return runs.filter(other => is(other, shown));
  }

  // the run the page opens with: a real one before a simulated one, then the most nodes, the most destroyed, in the
  // fewest blows
  const first = runs => [...runs].sort((a, b) => (b.source === 'processes') - (a.source === 'processes') || b.nodes - a.nodes
    || (b.scene?.destroyed ?? 0) - (a.scene?.destroyed ?? 0) || (a.scene?.blows ?? 0) - (b.scene?.blows ?? 0))[0];

  return {AXES, DATA, groups, amounts, alikes, first, most, mostOf, of, wantOf, take, show};
})();

if (typeof module !== 'undefined') module.exports = Catalog;
