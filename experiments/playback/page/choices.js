'use strict';
// The choices: a run is chosen by what it is of, an option at a time; none is typed. They read as a sentence: a request
// of so many tokens in and so many out, on so many nodes, so many of them destroyed, in so many blows; then whose data
// it is, the real processes' or the simulator's, when there is more than one. What is chosen is worked out here, and
// main.js draws it.
//
// A choice is there whatever the runs are, and so is each of its options: one that no run has, with the other choices
// as they are or at all, is an option that cannot be taken, and is not left out. So the column looks the same from run
// to run, and shows what there is no run of.
//
// Every run can be come to. An option takes, of the runs that have it, the one that keeps the most of the choices as
// they are, those that come first before those that come after: so whoever sets a run's choices one after another, in
// their order, arrives at it.
const Choices = (() => {
  const short = n => n < 1000 ? String(n) : `${(n / 1000).toFixed(n < 10000 ? 1 : 0)}K`;
  const MANY = 1e6;                         // a request's two lengths as one number, in order of the first
  // a timeline's source (timeline.md), as the page names it: its class, its name, and what it is
  const DATA = {simulator: ['simulation', 'SIMULATION', 'a run of the simulator'],
                processes: ['emulation', 'EMULATION', 'a run of the real processes']};
  const GROUPS = [
    ['scene', 'RUN', v => ({destroyed: 'DESTROYED', faults: 'OTHER FAULTS', undisturbed: 'NO FAULT'}[v]
                           || String(v).toUpperCase())],
    ['layout', 'STAGES × SHARDS', String],
    ['request', 'TOKENS IN → OUT', v => `${short(Math.floor(v / MANY))} → ${v % MANY}`],
    ['nodes', 'NODES', String],             // by how many a shard has; a bar, as the next
    ['destroyed', 'DESTROYED', String],     // a percent, or Infinity: MAX
    ['blows', 'IN', v => v === 1 ? 'ONE BLOW' : `${v} BLOWS`],
    ['source', 'DATA', v => DATA[v]?.[1] ?? String(v).toUpperCase()],
  ];
  const KEYS = GROUPS.map(([key]) => key);

  // the percent of its nodes that a run's request can go on after at the most: a node is left for each shard
  const most = r => Math.round(100 * (r.nodes - r.stages * r.shards_per_stage) / r.nodes);
  // what a run is of, by choice; of an undisturbed run none of the nodes are destroyed, in no blow
  function of(r) {
    const quiet = r.scene?.name === 'undisturbed', destroyed = quiet ? 0 : r.scene?.destroyed;
    return {scene: r.scene?.name ?? 'other', layout: `${r.stages} × ${r.shards_per_stage}`, source: r.source,
            request: r.prompt?.tokens && r.tokens ? r.prompt.tokens * MANY + r.tokens : undefined,
            nodes: Math.floor(r.nodes / (r.stages * r.shards_per_stage)),
            destroyed: !quiet && destroyed === most(r) ? Infinity : destroyed, blows: r.scene?.blows};
  }

  // the run that an option takes: of those with this value, the one that keeps the choices of `chosen` best
  function take(runs, chosen, key, value) {
    const now = of(chosen), real = r => r.source === 'processes';
    const kept = r => KEYS.filter(k => k !== key).map(k => of(r)[k] === now[k]);
    const better = (a, b) => {
      const x = kept(a), y = kept(b), i = x.findIndex((is, i) => is !== y[i]);
      return i < 0 ? real(b) - real(a) : y[i] - x[i];
    };
    return runs.filter(r => of(r)[key] === value).sort(better)[0];
  }
  // whether run r has the choices of `chosen` that come before this one, but which run it is: an amount destroyed says
  // that itself
  function keepsBefore(r, chosen, key) {
    const a = of(r), b = of(chosen);
    return KEYS.slice(0, KEYS.indexOf(key)).every(k => k === 'scene' || a[k] === b[k]);
  }

  // The choices as they stand with `chosen`: [{key, title, label, now: its value (undefined: the run has none of this
  // choice), options: [{v, run: the one it takes, undefined when there is none}]}], the options in order. An amount
  // destroyed is of the nodes chosen, and whose data it is is of the run chosen: each takes only a run that keeps the
  // choices before it; max is among the amounts whether or not a run has it, and both kinds of data are there. Only
  // which run and which layout are left out, when every run is of one.
  const ALWAYS = {destroyed: [Infinity], source: Object.keys(DATA)};
  function groups(runs, chosen) {
    const now = of(chosen), out = [];
    for (const [key, title, label] of GROUPS) {
      const values = [...new Set([...runs.map(r => of(r)[key]), ...(ALWAYS[key] ?? [])])]
        .filter(v => v !== undefined).sort((a, b) => a > b ? 1 : a < b ? -1 : 0);
      if (['scene', 'layout'].includes(key) && values.length < 2) continue;
      const options = values.map(v => ({v, run: take(runs, chosen, key, v)}));
      if (key in ALWAYS) for (const x of options) if (x.run && !keepsBefore(x.run, chosen, key)) x.run = undefined;
      out.push({key, title, label, now: now[key], options});
    }
    return out;
  }
  // the runs that the choices do not tell from `chosen` (other faults, other seeds), itself among them
  const alikes = (runs, chosen) => runs.filter(r => KEYS.every(k => of(r)[k] === of(chosen)[k]));

  // the run the page opens with: a real one before a simulated one, then the most nodes, the most destroyed, in the
  // fewest blows
  const first = runs => [...runs].sort((a, b) => (b.source === 'processes') - (a.source === 'processes') || b.nodes - a.nodes
    || (b.scene?.destroyed ?? 0) - (a.scene?.destroyed ?? 0) || (a.scene?.blows ?? 0) - (b.scene?.blows ?? 0))[0];

  return {DATA, groups, alikes, first, most};
})();

if (typeof module !== 'undefined') module.exports = Choices;
