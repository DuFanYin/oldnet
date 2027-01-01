'use strict';
// The page's fold of a timeline (experiments/playback/page/timeline.js): a run's state at a time, of its events alone.
// What every part reads of that state (view.js), and the line that says it in words (words.js).
// The choices: that each is there whatever the runs are, and the run that each takes (catalog.js).
// And the whole page run over a timeline with nothing to draw on, which shows that no frame of it fails.
//
//   node tests/experiments/playback/page_test.js [a.timeline ...]     (test_page.py runs it, with a simulated run's)
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const PAGE = path.join(__dirname, '..', '..', '..', 'experiments', 'playback', 'page');
const [Timeline, View, Words, Catalog] = ['timeline', 'view', 'words', 'catalog'].map(f => require(path.join(PAGE, `${f}.js`)));
Object.assign(globalThis, {Timeline, View});                // (the page's scripts name each other so)

// two stages of two shards, two nodes a shard: node n starts on shard n mod 4; the requester is endpoint 8. A prompt of
// one step and three more tokens: steps 0 to 3
const RUN = {timeline: 2, source: 'simulator', stages: 2, shards_per_stage: 2, nodes: 8, shards_per_node: 1, tokens: 4,
             prompt: {tokens: 7}, chunk: 8, allreduces: {handoff: 254, head: 255}};
const NODES = [0, 1, 2, 3, 4, 5, 6, 7], STAGE = [[0, 1, 4, 5], [2, 3, 6, 7]];
const ev = (t, e, carries = {}) => ({t, e, ...carries});
const up = () => NODES.flatMap(n => [
  ev(0.1, 'start', {node: n}), ev(0.1, 'assigned', {node: n, shard: n % 4, was: -1}),
  ev(0.1, 'storage', {node: n, shards: [n % 4]}), ev(0.5, 'ready', {node: n, shard: n % 4})]);
const asked = () => [ev(2, 'request', {requester: 8, tokens: 4, prompt: 7}),
                     ...NODES.map(n => ev(2.05, 'request_started', {node: n, requester: 8, request: 1}))];
// the nodes of a stage begin a step and are through it
const step = (stage, s, from, to, nodes = STAGE[stage]) => [
  ...nodes.map(n => ev(from, 'step_started', {node: n, step: s})), ...nodes.map(n => ev(to, 'step_done', {node: n, step: s}))];
const token = (t, n) => ev(t, 'token', {requester: 8, request: 1, n});
const waits = (t, allreduce, nodes) => nodes.map(n => ev(t, 'allreduce_started', {node: n, step: 0, allreduce}));
// the state of the request the page tells of: its word, the stage and the step it is at, the shards it waits for
const state = c => {
  const {is, front} = c.state(c.current());
  return front ? [is, front.stage, front.step, front.lacks] : [is];
};
const sorted = events => events.map((e, i) => [e, i]).sort(([a, i], [b, j]) => a.t - b.t || i - j).map(([e]) => e);
const at = (events, t, run = RUN) => {
  const p = Timeline.prepare(run, sorted(events));
  return [new Timeline.Cursor(p).seek(t), p];
};
// the moment as the page's parts read it, with the run standing and nothing pointed at
const NOTHING = {node: -1, shard: -1};
const view = (c, p) => View.of(p, c, {dt: 0, speed: 1}, {hover: NOTHING, pinned: NOTHING});
const kinds = v => [...v.kind].map(k => Object.keys(View.KIND).find(name => View.KIND[name] === k));
// a run as the list of a page's runs has it, for the choices
const listed = (file, scene, more = {}) => ({file, stages: 2, shards_per_stage: 2, nodes: 8, scene, source: 'simulator',
                                            prompt: {tokens: 18}, tokens: 20, ...more});

const tests = {
  'before any process starts nothing runs, and once each is ready every shard has its nodes'() {
    let [c, p] = at(up(), 0);
    assert.deepEqual([c.alive, c.nReady, c.empty, c.full], [0, 0, 4, false]);
    [c] = at(up(), 0.2);
    assert.deepEqual([c.alive, c.nReady, c.empty, [...c.coming]], [8, 0, 4, [2, 2, 2, 2]]);
    [c, p] = at(up(), 1);
    assert.deepEqual([c.alive, c.nReady, c.empty, c.full], [8, 8, 0, true]);
    assert.deepEqual([...c.count], [2, 2, 2, 2]);
    assert.deepEqual([...c.copies()], [2, 2, 2, 2]);
    assert.deepEqual([c.has(5, 1), c.has(5, 2)], [true, false]);
    assert.deepEqual(p.recorded, {steps: false, waits: false, stores: true});
    assert.equal(c.current(), null);
  },

  'a node is at a step from when it begins it until it is through it, and its stage with it'() {
    const events = [...up(), ...asked(), ...step(0, 0, 2.1, 2.5), ...step(1, 0, 2.6, 3.0), token(3.0, 1)];
    let [c] = at(events, 2.3);
    assert.deepEqual([...c.atStep], [1, 1, 0, 0, 1, 1, 0, 0]);
    assert.deepEqual(state(c), ['prefill', 0, 0, []]);
    [c] = at(events, 2.55);
    assert.deepEqual([[...c.atStep].includes(1), c.throughAt[0]], [false, 2.5]);
    assert.deepEqual([...c.current().through], [0, -1]);
    assert.deepEqual([...state(c), c.state(c.current()).front.since], ['prefill', 1, 0, [], 2.5]);
    [c] = at(events, 3.0);
    assert.deepEqual([[...c.current().through], c.current().tokens, c.current().steps], [[0, 0], 1, 4]);
    assert.deepEqual(state(c), ['decode', 0, 1, []]);
  },

  'a step waits for a sum from when it says so until it has it, or is over'() {
    // a stage usually takes half a second for a token
    const events = [...up(), ...asked(), ...step(0, 0, 2.1, 2.5), token(3, 1), token(4, 2), token(5, 3), ...step(0, 1, 5, 9),
                    ...waits(6, 0, [0, 1, 4]), ev(6.5, 'allreduce_done', {node: 0, step: 1, allreduce: 0}), ev(7.5, 'off', {node: 4})];
    const [c, p] = at(events, 6.2), of = [0, 1, 4, 5];
    assert.equal(p.recorded.waits, true);
    assert.deepEqual(of.map(n => Math.round(100 * c.waited(n))), [40, 40, 40, 0]);
    c.seek(7);
    assert.deepEqual(of.map(n => c.waited(n)), [0, 1, 1, 0]);
    assert.deepEqual(of.map(n => c.seek(7.6).wait[n]), [-1, 0, -1, -1]);
    assert.deepEqual(of.map(n => c.seek(9).wait[n]), [-1, -1, -1, -1]);
  },

  'every choice and every option of it is there and can be taken, whatever the runs are'() {
    // one run, of nodes destroyed: what no run is of is there all the same
    const one = listed('a', {name: 'destroyed', destroyed: 25, blows: 1}), want = Catalog.wantOf(one);
    const groups = Catalog.groups([one], want), by = Object.fromEntries(groups.map(g => [g.key, g]));
    assert.deepEqual(groups.map(g => g.key), ['scene', 'fault', 'layout', 'prompt', 'nodes', 'destroyed', 'blows', 'source']);
    const values = key => by[key].options.map(x => x.v), there = key => by[key].options.filter(x => x.has).map(x => x.v);
    assert.deepEqual([values('scene'), there('scene'), by.scene.now], [['undisturbed', 'destroyed', 'faults'], ['destroyed'], 'destroyed']);
    assert.deepEqual([values('fault').length, there('fault'), by.fault.now], [11, [], undefined]);
    assert.deepEqual([values('prompt'), there('prompt'), by.prompt.now], [[18, 256, 512], [18], 18]);
    assert.deepEqual([values('nodes'), there('nodes'), by.nodes.now], [[1, 2, 3, 4, 5], [2], 2]);
    assert.deepEqual([values('destroyed'), there('destroyed'), by.destroyed.now], [[0, 25, 50, 75, Infinity], [25], 25]);
    assert.deepEqual([values('blows'), there('blows')], [[1, 2], [1]]);
    assert.deepEqual([values('source'), there('source')], [['processes', 'simulator'], ['simulator']]);
    assert.deepEqual(by.prompt.options.map(x => x.why.slice(0, 18)), ['', 'no run of this yet', 'no run of this yet']);
    assert.deepEqual(Catalog.alikes([one], one), [one]);
    // what a run is of that is not written in the catalog has its option beside the others, in order
    const other = listed('b', {name: 'destroyed', destroyed: 25, blows: 3}, {prompt: {tokens: 64}, stages: 4, shards_per_stage: 1});
    const more = Object.fromEntries(Catalog.groups([one, other], want).map(g => [g.key, g.options.map(x => x.v)]));
    assert.deepEqual([more.prompt, more.blows, more.layout], [[18, 64, 256, 512], [1, 2, 3], ['2 × 2', '4 × 1']]);
  },

  'what is chosen is what a run is to be of: its run is shown, or the nearest there is, which says where it differs'() {
    const sim = listed('sim', {name: 'destroyed', destroyed: 50, blows: 1}), quiet = listed('quiet', {name: 'undisturbed'});
    const real = listed('real', {name: 'undisturbed'}, {source: 'processes'});
    const three = listed('three', {name: 'destroyed', destroyed: 25, blows: 1}, {nodes: 12});
    const runs = [sim, quiet, real, three];
    let want = Catalog.wantOf(real);
    assert.deepEqual(Catalog.show(runs, want), {run: real, lacks: []});
    // the real processes' run of nodes destroyed is wanted, and there is the simulator's: whose data it is gives way first
    want = Catalog.take(want, 'destroyed', Infinity);
    assert.deepEqual([want.scene, want.destroyed, want.blows, want.source], ['destroyed', Infinity, 1, 'processes']);
    assert.deepEqual(Catalog.show(runs, want), {run: sim, lacks: [{title: 'DATA', wanted: 'EMULATION', shown: 'SIMULATION'}]});
    // a prompt no run has: the run of all the rest stands in, and says so
    want = Catalog.take(Catalog.wantOf(sim), 'prompt', 512);
    assert.deepEqual(Catalog.show(runs, want), {run: sim, lacks: [{title: 'PROMPT TOKENS', wanted: '512', shown: '18'}]});
    // the choices that go with which run it is follow it: no fault is none destroyed, in no blow; a fault is no amount
    want = Catalog.take(want, 'scene', 'undisturbed');
    assert.deepEqual([want.destroyed, want.blows, want.prompt, Catalog.show(runs, want).run], [0, undefined, 512, quiet]);
    want = Catalog.take(want, 'fault', 'cut');
    assert.deepEqual([want.scene, want.fault, want.destroyed, want.blows], ['faults', 'cut', undefined, undefined]);
    assert.deepEqual(Catalog.show(runs, want).lacks.map(x => [x.title, x.wanted, x.shown]),
                     [['RUN', 'OTHER FAULTS', 'NO FAULT'], ['FAULT', 'NETWORK CUT', 'none'], ['PROMPT TOKENS', '512', '18']]);
    want = Catalog.take(want, 'blows', 2);
    assert.deepEqual([want.scene, want.fault, want.destroyed, want.blows], ['destroyed', undefined, Infinity, 2]);
    // MAX stays MAX as the nodes change, and an amount that is the most for the nodes chosen is MAX
    want = Catalog.take(Catalog.wantOf(three), 'nodes', 2);
    assert.deepEqual([want.destroyed, Catalog.take(want, 'destroyed', 50).destroyed, Catalog.take(want, 'nodes', 5).destroyed], [25, Infinity, 25]);
    assert.equal(Catalog.take(Catalog.take(Catalog.wantOf(three), 'destroyed', 50), 'nodes', 2).destroyed, Infinity);
    assert.equal(Catalog.take(Catalog.wantOf(sim), 'nodes', 1).scene, 'undisturbed');        // with a node a shard none can go
    // of several runs of what is wanted, the one shown now stays
    const again = {...sim, file: 'again'};
    assert.deepEqual([Catalog.show([sim, again], Catalog.wantOf(sim)).run, Catalog.show([sim, again], Catalog.wantOf(sim), again).run], [sim, again]);
  },

  'the amounts destroyed: MAX is at the most that leaves a node a shard, and what is past it is there'() {
    // two nodes a shard: half is the most. A run of half is MAX's; three quarters is past it, with no run
    const half = listed('a', {name: 'destroyed', destroyed: 50, blows: 1}), quiet = listed('q', {name: 'undisturbed'});
    const points = (runs, run) => Catalog.amounts(Catalog.groups(runs, Catalog.wantOf(run)).find(g => g.key === 'destroyed').options, Catalog.wantOf(run))
      .map(x => [x.at, x.max, x.has, x.past]);
    assert.deepEqual(points([half, quiet], half), [[0, false, true, false], [25, false, false, false], [50, true, true, false], [75, false, false, true]]);
    // one node a shard: none can be destroyed, and the run with nothing done to it is at that point
    const single = listed('s', {name: 'undisturbed'}, {nodes: 4});
    assert.deepEqual(points([single], single), [[0, true, true, false], [25, false, false, true], [50, false, false, true], [75, false, false, true]]);
    // a run past the most is one that there is
    const past = listed('p', {name: 'destroyed', destroyed: 75, blows: 1});
    assert.deepEqual(points([half, past], half).at(-1), [75, false, true, true]);
  },

  'a run with several faults is under each of them'() {
    const a = listed('a', {name: 'faults', faults: ['restart', 'cut']}), b = listed('b', {name: 'faults', faults: ['cut']});
    const quiet = listed('q', {name: 'undisturbed'}), runs = [a, b, quiet];
    assert.deepEqual([Catalog.wantOf(quiet).fault, Catalog.wantOf(a).fault, Catalog.wantOf(a, 'cut').fault], [undefined, 'restart', 'cut']);
    const fault = Catalog.groups(runs, Catalog.wantOf(quiet)).find(g => g.key === 'fault');
    assert.deepEqual(fault.options.filter(x => x.has).map(x => x.v), ['restart', 'cut']);
    assert.deepEqual(Catalog.show(runs, Catalog.take(Catalog.wantOf(quiet), 'fault', 'cut')), {run: a, lacks: []});
    // shown by the fault both have, neither is told from the other: both are among those alike
    assert.deepEqual(Catalog.alikes(runs, a, 'cut'), [a, b]);
    assert.deepEqual(Catalog.alikes(runs, a, 'restart'), [a]);
  },

  'every run can be come to from every other, by the choices alone'() {
    let seed = 1;
    const below = n => (seed = seed * 48271 % 2147483647) % n;       // the same lists each time
    const FAULTS = ['restart', 'stop', 'cut', 'hang'];
    for (let list = 0; list < 200; list++) {
      const runs = Array.from({length: 2 + below(12)}, (_, i) => {
        const [stages, shards_per_stage] = [[2, 2], [4, 1]][below(2)], nodes = 4 * (1 + below(4));
        const name = ['destroyed', 'destroyed', 'undisturbed', 'faults'][below(4)], some = 1 + below(7);
        const scene = name === 'destroyed' ? {name, destroyed: [25, 50, Catalog.most({nodes, stages, shards_per_stage}), 90][below(4)],
                                              blows: 1 + below(2)}
          : name === 'faults' ? {name, faults: FAULTS.filter((_, bit) => some >> bit & 1)} : {name};
        return {file: `${i}`, stages, shards_per_stage, nodes, scene, source: ['simulator', 'processes'][below(2)],
                prompt: {tokens: [7, 31][below(2)]}, tokens: 20};
      });
      // from any run, the choices set one after another to what another run is of come to it, or to one that they
      // do not tell from it; and on the way every option that says there is a run of it shows a run of it
      for (const from of runs) {
        for (const to of runs) {
          let want = Catalog.wantOf(from), shown = from;
          const is = Catalog.wantOf(to);
          for (const {key} of Catalog.AXES) {
            if (is[key] === undefined) continue;
            const option = Catalog.groups(runs, want).find(g => g.key === key).options.find(x => x.v === is[key]);
            assert.ok(option, `list ${list}: the option ${key} ${is[key]} is there`);
            want = Catalog.take(want, key, is[key]);
            const next = Catalog.show(runs, want, shown);
            assert.equal(option.has, next.lacks.length === 0, `list ${list}, ${from.file} to ${to.file}: ${key}`);
            shown = next.run;
          }
          assert.ok(Catalog.alikes(runs, shown, want.fault).includes(to), `list ${list}, from run ${from.file} to run ${to.file}`);
        }
      }
    }
  },

  'a stage is through a step once each of its shards has a node through it'() {
    // of stage 0, shard 0's nodes are through and shard 1's are not; then one of shard 1's is
    const events = [...up(), ...asked(), ...step(0, 0, 2.1, 2.5, [0, 4]), ...step(0, 0, 2.1, 2.9, [5])];
    assert.deepEqual([...at(events, 2.6)[0].current().through], [-1, -1]);
    assert.deepEqual([...at(events, 2.9)[0].current().through], [0, -1]);
  },

  'a stage that is late, with all its shards served, is no stall'() {
    const events = [...up(), ...asked(),
                    ...step(0, 0, 2.1, 2.5), ...step(1, 0, 2.6, 3.0), token(3.0, 1),
                    ...step(0, 1, 3.1, 3.5), ...step(1, 1, 3.6, 4.0), token(4.0, 2),
                    ...step(0, 2, 4.1, 4.5), ...step(1, 2, 4.6, 5.0), token(5.0, 3),
                    ...step(0, 3, 5.1, 5.5), ...step(1, 3, 6.6, 7.0), token(7.0, 4),
                    ev(7.0, 'done', {requester: 8, request: 1, tokens: 4})];
    const [c, p] = at(events, 6.3);
    assert.deepEqual([p.usual, p.pauses], [1, [[5.0, 7.0]]]);
    assert.deepEqual(state(c), ['decode', 1, 3, []]);
    assert.deepEqual([state(c.seek(7.0)), c.done, c.current().doneAt, c.current().tokens, c.current().longest], [['done'], true, 7.0, 4, 2]);
  },

  'the prompt is stalled as an answer is: at a stage with a shard that no node serves'() {
    // two steps of a prompt; shard 0's nodes end as stage 1 is at the first, and the second needs them
    const events = [...up(), ev(2, 'request', {requester: 8, tokens: 4, prompt: 12}),
                    ...NODES.map(n => ev(2.05, 'request_started', {node: n, requester: 8, request: 1})),
                    ...step(0, 0, 2.1, 2.5), ev(2.6, 'off', {node: 0}), ev(2.6, 'off', {node: 4}), ...step(1, 0, 2.55, 3.0),
                    ev(4, 'stop', {node: 1, frozen: 0}), ev(4, 'stop', {node: 5, frozen: 0})];
    const [c] = at(events, 2.7);
    assert.deepEqual(state(c), ['prefill', 1, 0, []]);      // that step goes on
    assert.deepEqual(state(c.seek(3.5)), ['stalled', 0, 1, [0]]);
    assert.deepEqual([state(c.seek(4.5)), c.empty], [['stalled', 0, 1, [0, 1]], 2]);           // a process stopped serves nobody
  },

  'a token is chosen by a part of every shard, and a stage begins with what the one before gives'() {
    // shard 0, of stage 0, has no node when stage 1 is to choose the first token; then when it waits for stage 0's sum
    const events = [...up(), ...asked(), ...step(0, 0, 2.1, 2.5), ev(2.6, 'off', {node: 0}), ev(2.6, 'off', {node: 4}),
                    ...step(1, 0, 2.55, 9)];
    let [c] = at([...events, ...waits(2.7, 0, STAGE[1]), ...waits(3, 255, [2, 3])], 2.8);
    assert.deepEqual(state(c), ['prefill', 1, 0, []]);
    assert.deepEqual([state(c.seek(3.5)), c.state(c.current()).front.choosing], [['stalled', 1, 0, [0]], true]);
    [c] = at([...events, ...waits(2.7, 254, STAGE[1]), ev(4, 'allreduce_done', {node: 6, step: 0, allreduce: 254})], 3);
    assert.deepEqual(state(c), ['stalled', 1, 0, [0]]);
    assert.deepEqual(state(c.seek(4)), ['prefill', 1, 0, []]);           // one node of the stage has it
  },

  'of two requests each has its own tokens, prompt and pauses'() {
    const of = (requester, t, n) => ev(t, 'token', {requester, request: 1, n});
    const events = [...up(), ev(2, 'request', {requester: 8, tokens: 3, prompt: 7}), ev(2, 'request', {requester: 9, tokens: 3, prompt: 150}),
                    of(8, 3, 1), of(8, 4, 2), of(8, 5, 3), ev(5, 'done', {requester: 8}), of(9, 30, 1), of(9, 31, 2), of(9, 32, 3)];
    const [c, p] = at(events, 4.5);
    assert.deepEqual([c.current().requester, c.current().tokens, p.usual, p.pauses], [8, 2, 1, []]);
    const r = c.seek(20).current();
    assert.deepEqual([r.requester, r.tokens, r.promptTokens, c.state(r).is, c.done], [9, 0, 150, 'prefill', false]);
  },

  'a blow, the node that comes, and its catching up: the three parts of a recovery'() {
    // shard 2's two nodes end as stage 1 is to compute step 2; node 4 goes there, pulls the weights, loads them, and
    // computes steps 0 and 1 again. The recovery's parts are the run's own account, which experiments.record.recoveries
    // gives of these events (tests/experiments/record/test_recoveries.py has the same run)
    const recoveries = [[[4.5, 0], [5.5, 1], [8.0, 2], [8.4, -1]]];
    const events = [...up(), ...asked(),
                    ...step(0, 0, 2.1, 2.5), ...step(1, 0, 2.6, 3.0), token(3.0, 1),
                    ...step(0, 1, 3.1, 3.5), ...step(1, 1, 3.6, 4.0), token(4.0, 2),
                    ...step(0, 2, 4.1, 4.5),
                    ev(4.5, 'off', {node: 2}), ev(4.5, 'off', {node: 6}),
                    ev(5.5, 'assigned', {node: 4, shard: 2, was: 0}), ev(5.5, 'dropped', {node: 4, cache: 2}),
                    ev(5.5, 'pulled', {node: 4, shard: 2, done: 0, of: 10}),
                    ev(6.5, 'pulled', {node: 4, shard: 2, done: 5, of: 10}),
                    ev(7.5, 'pulled', {node: 4, shard: 2, done: 10, of: 10}), ev(7.5, 'storage', {node: 4, shards: [0, 2]}),
                    ev(8.0, 'ready', {node: 4, shard: 2}),
                    ...step(1, 0, 8.0, 8.2, [4]), ...step(1, 1, 8.2, 8.4, [4]),
                    ...step(1, 2, 8.5, 9.0, [3, 7, 4]), token(9.0, 3)];
    const [c, p] = at(events, 4.4, {...RUN, recoveries});
    assert.deepEqual(c.recovery(), {since: -1, now: -1, spent: [0, 0, 0]});
    c.seek(5.0);
    assert.deepEqual(p.blows, [{t: 4.5, n: 2}]);
    assert.deepEqual([c.alive, c.empty, c.recovery().since, c.recovery().now], [6, 1, 4.5, 0]);
    assert.deepEqual([...state(c), c.state(c.current()).front.since], ['stalled', 1, 2, [2], 4.5]);
    c.seek(6.6);
    assert.deepEqual([c.recovery().now, c.coming[2], c.way(4), c.shard[4], c.ready[4], c.through[4]], [1, 1, 0.5, 2, 0, -1]);
    assert.deepEqual([...c.rooms[0]], [0, -1]);             // the room it left
    assert.deepEqual([...c.copies()], [2, 2, 0, 2]);
    c.seek(7.6);
    assert.deepEqual([c.way(4), [...c.copies()]], [1, [2, 2, 1, 2]]);
    c.seek(8.1);
    assert.deepEqual([c.empty, c.recovery().now, c.atStep[4], c.share(4), c.share(3)], [0, 2, 1, 0, null]);
    assert.deepEqual(state(c), ['stalled', 1, 2, [2]]);     // the node there computes the steps its stage was through
    assert.equal(c.seek(8.3).share(4), 0.5);
    c.seek(8.45);
    assert.deepEqual([c.recovery().since, c.recovery().now, c.share(4), c.throughAt[4]], [-1, -1, null, 4.5]);     // (4.5: before it came)
    assert.deepEqual(state(c), ['decode', 1, 2, []]);
    assert.deepEqual(c.recovery().spent.map(x => Math.round(10 * x) / 10), [1, 2.5, 0.4]);      // it stays
    // of two that are under way at once (two requests'), the first begun; and one that did not end goes on
    const two = new Timeline.Cursor({...p, run: {...RUN, recoveries: [[[4.5, 0], [6, -1]], [[5, 1]]]}});
    assert.deepEqual([two.seek(5.5).recovery().since, two.seek(7).recovery().since, two.seek(9).recovery().spent],
                     [4.5, 5, [0, 4, 0]]);
    assert.deepEqual([...c.seek(9.0).current().through], [2, 2]);
    assert.deepEqual(p.empty, [[0.5, 0], [4.5, 1], [8.0, 0]]);
  },

  'the moment as every part reads it: what each node is, the counts, and the line that says it'() {
    // the run above, with its stalls as the first line gives them: the request stood from the blow until a stage
    // went on, which the run's bound lets take 6 s
    const recoveries = [[[4.5, 0], [5.5, 1], [8.0, 2], [8.4, -1]]], stalls = [[[4.5, 8.5, 6]]];
    const events = [...up(), ...asked(),
                    ...step(0, 0, 2.1, 2.5), ...step(1, 0, 2.6, 3.0), token(3.0, 1),
                    ...step(0, 1, 3.1, 3.5), ...step(1, 1, 3.6, 4.0), token(4.0, 2),
                    ...step(0, 2, 4.1, 4.5),
                    ev(4.5, 'off', {node: 2}), ev(4.5, 'off', {node: 6}),
                    ev(5.5, 'assigned', {node: 4, shard: 2, was: 0}), ev(5.5, 'dropped', {node: 4, cache: 2}),
                    ev(5.5, 'pulled', {node: 4, shard: 2, done: 0, of: 10}),
                    ev(7.5, 'pulled', {node: 4, shard: 2, done: 10, of: 10}), ev(7.5, 'storage', {node: 4, shards: [0, 2]}),
                    ev(8.0, 'ready', {node: 4, shard: 2}),
                    ...step(1, 0, 8.0, 8.2, [4]), ...step(1, 1, 8.2, 8.4, [4]),
                    ...step(1, 2, 8.5, 9.0, [3, 7, 4]), token(9.0, 3),
                    ...step(0, 3, 9.1, 9.5, [0, 1, 5]), ...step(1, 3, 9.6, 10.0, [3, 7, 4]), token(10.0, 4),
                    ev(10.0, 'done', {requester: 8, request: 1, tokens: 4})];
    const [c, p] = at(events, 1, {...RUN, recoveries, stalls});
    const line = t => Words.line(view(c.seek(t), p));
    assert.equal(line(1), 'No request yet: 8 of 8 nodes run, 8 with their weights loaded.');
    let v = view(c.seek(2.3), p);
    assert.deepEqual(kinds(v), ['works', 'works', 'serves', 'serves', 'works', 'works', 'serves', 'serves']);
    assert.deepEqual([v.counts.works, v.counts.gone, v.counts.none, v.recovery.now, v.recovery.stall, v.blow], [4, 0, 0, -1, null, null]);
    assert.equal(Words.line(v), 'Reads the prompt: 0 of 7 tokens, at stage 0.');
    assert.equal(line(3.2), 'Answers: token 2 of 4, at stage 0.');
    // the blow is said while nothing has happened since; the shard has no node, and no node is on its way
    v = view(c.seek(5.0), p);
    assert.deepEqual(kinds(v), ['serves', 'serves', 'gone', 'serves', 'serves', 'serves', 'gone', 'serves']);
    assert.deepEqual([v.counts.gone, v.counts.none, v.counts.lacks, v.recovery.now, v.recovery.stall], [2, 1, 0, 0, {since: 4.5, stood: 0.5, limit: 6}]);
    assert.equal(Words.line(v), '2 nodes destroyed at 5 s, 25% of them. The request stands at stage 1, waiting for shard 2, ' +
      'for 0.5 s. 1 shard has no node, and no node is on its way to one.');
    // a node goes there: the blow is no more the last thing that happened
    v = view(c.seek(6.6), p);
    assert.deepEqual([kinds(v)[4], v.counts.coming, v.counts.pulling, v.counts.moved, v.counts.none, v.counts.lacks, v.blow], ['coming', 1, 1, 1, 0, 1, null]);
    assert.equal(Words.line(v), 'The request stands at stage 1, waiting for shard 2, for 2.1 s. 1 node gets its weights, ' +
      '1 of them pulling them first.');
    v = view(c.seek(8.3), p);
    assert.deepEqual([kinds(v)[4], v.share[4], v.counts.catching, v.least], ['catches', 0.5, 1, 0.5]);
    assert.equal(Words.line(v), 'The request stands at stage 1, waiting for shard 2, for 3.8 s. Every shard has a node. ' +
      '1 node catches up with its stage, the furthest behind at 50%.');
    // over: said until the next token comes; its longest stall stays, as its parts do
    v = view(c.seek(8.45), p);
    assert.deepEqual([v.recovery.now, v.resumed, v.recovery.stall], [-1, {took: 8.4 - 4.5}, {since: 4.5, stood: 8.45 - 4.5, limit: 6}]);
    assert.match(Words.line(v), /^Answers: token 3 of 4, at stage 1\. Every shard has a node level with its stage again, 3\.9 s after/);
    assert.equal(line(9.2), 'Answers: token 4 of 4, at stage 0.');
    assert.deepEqual(view(c.seek(9.2), p).recovery.stall, {since: 4.5, stood: 4, limit: 6});
    assert.equal(line(10), 'Answered: 4 tokens in 8.0 s.');
    assert.deepEqual([p.blowUntil, p.resumed, p.bounds], [[5.5], [[4.5, 8.4, 9.0]], [{since: 4.5, until: 8.5, limit: 6}]]);
    // one node's own part of the run, and one shard's
    const life = Timeline.life(p, 4);
    assert.deepEqual([life.runs, life.stays, life.steps], [[[0.1, 10]], [{shard: 0, from: 0.1, ready: 0.5, to: 5.5}, {shard: 2, from: 5.5, ready: 8, to: 10}],
                                                           [2.5, 3.5, 4.5, 8.2, 8.4, 9, 10]]);
    assert.equal(Words.event(life.events.find(e => e.e === 'assigned' && e.was >= 0)), 'goes from shard 0 to shard 2');
    assert.deepEqual(Timeline.served(p, 2), [[0.1, 0, 2], [0.5, 2, 0], [4.5, 0, 0], [5.5, 0, 1], [8, 1, 0]]);
  },

  'what is done to a run besides its nodes\' processes ended: to a requester, and to a node it damages'() {
    const events = [...up(), ev(2, 'request', {requester: 8, tokens: 4, prompt: 7}), ev(3, 'stop', {node: 1, frozen: 1}),
                    ev(3, 'stop', {requester: 8, frozen: 0}), ev(4, 'cont', {requester: 8}), ev(4, 'cont', {node: 1}),
                    ev(5, 'corrupt', {node: 2}), ev(5, 'hang', {node: 3}), ev(6, 'off', {node: 2}), ev(7, 'on', {node: 2, wiped: 1}),
                    ev(7.1, 'start', {node: 2}), ev(7.1, 'assigned', {node: 2, shard: 2, was: -1}), ev(8, 'off', {requester: 8})];
    const [c, p] = at(events, 3.5);
    assert.deepEqual([c.stopped[1], c.frozen[1], [...c.held.keys()], c.gone.size], [1, 1, [8], 0]);
    assert.match(Words.line(view(c, p)), /Also: 1 process stopped, 1 requester stopped\.$/);
    assert.deepEqual([c.seek(4.5).frozen[1], c.held.size], [0, 0]);
    c.seek(5.5);
    assert.deepEqual([[...c.hurt], view(c, p).counts.hurt, Words.hurt(view(c, p), 3)], [[0, 0, 1, 2, 0, 0, 0, 0], 2, 'its compute side computes nothing more']);
    assert.deepEqual([...c.seek(7.5).hurt], [0, 0, 0, 2, 0, 0, 0, 0]);          // its process started again
    assert.deepEqual([[...c.seek(8).gone], Words.line(view(c, p)).endsWith("Also: 1 node damaged, 1 requester's process ended.")], [[[8, 8]], true]);
    assert.deepEqual(p.acts, [{t: 3, what: 'FREEZE', n: 1}, {t: 3, what: 'STOP', n: 1}, {t: 4, what: 'CONT', n: 2}, {t: 5, what: 'CORRUPT', n: 1},
                              {t: 5, what: 'HANG', n: 1}, {t: 7, what: 'WIPED', n: 1}, {t: 8, what: 'REQUESTER OFF', n: 1}]);
  },

  'a KV cache made from a snapshot is as far as the snapshot, and catches up from there'() {
    const events = [...up(), ...asked(), ...[0, 1, 2].flatMap(s => step(0, s, 2.1 + s, 2.5 + s)), ev(5, 'dropped', {node: 0, cache: 2}),
                    ev(6, 'installed', {node: 0, step: 1}), ...step(0, 2, 6.1, 6.5, [0]), ev(7, 'dropped', {node: 0, cache: 2})];
    const [c] = at(events, 4.9);
    assert.equal(c.share(0), null);
    assert.equal(c.seek(5.5).share(0), 0);
    assert.deepEqual([c.seek(6.05).share(0), c.installed[0]], [2 / 3, 1]);
    assert.equal(c.seek(6.6).share(0), null);
    assert.deepEqual([c.seek(7).share(0), c.installed[0]], [0, -1]);
  },

  'a process started again begins as one that holds nothing, wherever the one before was'() {
    const events = [...up(), ev(2, 'assigned', {node: 1, shard: 3, was: 1}), ev(2.5, 'ready', {node: 1, shard: 3}),
                    ev(3, 'off', {node: 1}), ev(4, 'on', {node: 1, wiped: 1}), ev(4.1, 'start', {node: 1}),
                    ev(4.1, 'assigned', {node: 1, shard: 1, was: -1})];
    const [c] = at(events, 2.6);
    assert.deepEqual([c.shard[1], [...c.count], [...c.rooms[3]]], [3, [2, 1, 2, 3], [3, 7, 1]]);
    c.seek(3.5);                                            // dark, where it was
    assert.deepEqual([c.on[1], c.alive, [...c.count], [...c.rooms[3]]], [0, 7, [2, 1, 2, 2], [3, 7, 1]]);
    c.seek(4.05);                                           // the experiment's `on` is a mark: its own `start` counts
    assert.equal(c.on[1], 0);
    c.seek(4.2);
    assert.deepEqual([c.on[1], c.alive, c.ready[1], c.shard[1], [...c.coming], [...c.rooms[3]], [...c.rooms[1]]],
                     [1, 8, 0, 1, [0, 1, 0, 0], [3, 7], [1, 5]]);
    assert.deepEqual([c.has(1, 1), c.way(1), [...c.copies()]], [false, 0, [2, 1, 2, 2]]);
  },

  'a process stopped for a while, and a cut of the network'() {
    const events = [...up(), ev(2, 'stop', {node: 5, frozen: 0}), ev(3, 'cont', {node: 5}),
                    ev(4, 'cut', {id: 0, a: [3], b: [0, 1, 2, 4, 5, 6, 7, 8], oneway: 0, for_good: 0}),
                    ev(5, 'cut', {id: 1, a: [0, 8], b: [1], oneway: 1, for_good: 1}), ev(6, 'heal', {id: 0}),
                    ev(7, 'request', {requester: 8, tokens: 4, prompt: 7})];
    const [c, p] = at(events, 2.5);
    assert.deepEqual([c.stopped[5], c.on[5], c.ready[5], c.alive, c.count[1]], [1, 1, 1, 8, 1]);
    assert.deepEqual([c.seek(3.5).stopped[5], c.count[1]], [0, 2]);
    assert.deepEqual([...c.seek(4.5).severed()], [3]);      // the other side is all the rest
    assert.deepEqual([...c.seek(5.5).severed()].sort(), [0, 1, 3, 8]);
    assert.deepEqual([[...c.seek(7).severed()].sort(), c.cuts.get(1).oneway], [[0, 1, 8], true]);
    assert.deepEqual(p.marks, [0, 2, 3, 4, 5, 6, 7]);
  },

  'back in time is the same state as there from the start'() {
    // a run of more events than are between two states kept: 600 steps of 16 events
    const events = [...up(), ...asked(), ev(3.2, 'off', {node: 2}), ev(4, 'assigned', {node: 4, shard: 2, was: 0}),
                    ev(5, 'ready', {node: 4, shard: 2}), ev(5.5, 'stop', {node: 7, frozen: 0}),
                    ev(5.6, 'cut', {id: 0, a: [3], b: [0], oneway: 0, for_good: 1})];
    for (let s = 0; s < 600; s++) events.push(...step(0, s, 6 + s, 6.4 + s), ...step(1, s, 6.5 + s, 6.9 + s), token(6.9 + s, s + 1));
    const [c, p] = at(events, 700, {...RUN, tokens: 600});
    assert.ok(p.kept.length > 2 && c.current().tokens === 600);
    const whole = x => JSON.stringify(x, (k, v) => k === 'p' ? undefined : v instanceof Map ? [...v] : v);
    for (const t of [600.7, 300.2, 300.1, 4.5, 3.1, 0.3, 450, 449.95, 5.55]) {
      assert.equal(whole(c.seek(t)), whole(new Timeline.Cursor(p).seek(t)), `at ${t}`);
    }
    assert.equal(whole(c.seek(700)), whole(new Timeline.Cursor(p).seek(700)));         // the states kept are not changed
  },

  'a timeline of another version is refused'() {
    assert.throws(() => Timeline.parse('{"timeline":1}'), /version/);
    assert.throws(() => Timeline.parse('{"timeline":3}'), /version/);
  },
};

// A timeline a run made (experiments.playback.timeline): its fold comes to what the run says of its own end (a simulated
// run's `end`: the nodes that run, whether every request was answered); and every frame of the page is drawn over it,
// on nothing
function ofARun(file) {
  const text = fs.readFileSync(file, 'utf8'), p = Timeline.parse(text), c = new Timeline.Cursor(p).seek(p.duration);
  const end = p.events.findLast(e => e.e === 'end');
  assert.deepEqual(p.recorded, {steps: true, waits: true, stores: true}, file);
  if (end?.alive !== undefined) assert.equal(c.alive, Number(end.alive), `${file}: the nodes that run`);
  if (end?.done !== undefined) assert.equal(c.done, end.done === '1', `${file}: every request answered`);
  assert.equal([...c.requests.values()].reduce((sum, r) => sum + r.tokens, 0), p.tokens.length, `${file}: the tokens`);
  return `${p.events.length} events, the page played it in ${frames(text)} frames`;
}

// index.html's scripts run as in a browser, the timeline packed in the page, with a document and a canvas that
// take anything and hold nothing: how many frames were drawn, from PLAY pressed, until the run was played to its end
function frames(text) {
  const anything = () => new Proxy(function () {}, {
    get: (it, k) => k === Symbol.toPrimitive ? () => 0 : k === Symbol.iterator ? function* () {}
      : k in it ? it[k] : (it[k] = anything()),
    set: (it, k, v) => { it[k] = v; return true; },
    apply: () => anything(),
  });
  let frame = null;
  const document = anything(), elements = new Map();
  document.querySelector = s => elements.get(s) ?? elements.set(s, anything()).get(s);
  document.getElementById = id => id === 'packed' ? {textContent: text} : null;
  const page = vm.createContext({document, getComputedStyle: anything(), addEventListener() {}, visualViewport: undefined,
                                 requestAnimationFrame: f => { frame = f; }, performance: {now: () => 0},
                                 location: {hash: ''}, URLSearchParams, devicePixelRatio: 1, console});
  // the scripts index.html names, in its order
  const scripts = [...fs.readFileSync(path.join(PAGE, 'index.html'), 'utf8').matchAll(/<script src="([^"]+)"><\/script>/g)].map(m => m[1]);
  assert.ok(scripts.length > 1 && scripts.at(-1) === 'main.js', `index.html's scripts: ${scripts}`);
  for (const f of scripts) {
    vm.runInContext(fs.readFileSync(path.join(PAGE, f), 'utf8'), page, {filename: path.join(PAGE, f)});
  }
  // the choices are drawn of the one run there is: the column has been written
  assert.ok(elements.has('#choices'), 'the choices are drawn of a timeline packed in the page');
  // the page opens standing still: PLAY is pressed, and it plays until it stands again, at the run's end
  assert.equal(elements.get('#play span').textContent, 'PLAY', 'the page opens standing still');
  elements.get('#play').onclick();
  let n = 0;
  for (let now = 0; n < 100000 && elements.get('#play span').textContent !== 'PLAY'; n++) frame(now += 100);
  assert.ok(n > 10 && n < 100000, `the page played the run to its end, in ${n} frames`);
  return n;
}

let failed = 0;
for (const [name, test] of Object.entries(tests)) {
  try { test(); } catch (err) { failed++; console.log(`FAILED ${name}\n${err.stack}`); }
}
for (const file of process.argv.slice(2)) {
  try { console.log(`${file}: ${ofARun(file)}`); } catch (err) { failed++; console.log(`FAILED ${file}\n${err.stack}`); }
}
console.log(`page-tests: ${Object.keys(tests).length + process.argv.length - 2} tests, ${failed} failed`);
process.exit(failed ? 1 : 0);
