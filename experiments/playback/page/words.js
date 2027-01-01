'use strict';
// The page's sentences: a moment of a run (view.js) said in words. The line over the figure says the state the run is
// in: what the request does, which part a recovery is in, what else holds. Each clause is of one thing the view has,
// with its numbers, and says nothing of why.
const Words = (() => {
  const seconds = s => `${s < 100 ? s.toFixed(1) : s.toFixed(0)} s`;
  const outOf = (n, all) => all ? `${n} / ${all}` : String(n);
  const count = (n, one, many = `${one}s`) => `${n} ${n === 1 ? one : many}`;

  // numbers in ascending order, as text: those that follow each other as their first and last
  const ranges = xs => xs.reduce((out, x, i) => {
    if (i && x === xs[i - 1] + 1) out[out.length - 1][1] = x; else out.push([x, x]);
    return out;
  }, []).map(([a, b]) => a === b ? `${a}` : `${a} to ${b}`).join(', ');

  // shards, by name when they are no more than so many
  const shards = (qs, named) => qs.length > named ? `${qs.length} shards`
    : `${qs.length > 1 ? 'shards' : 'shard'} ${qs.join(', ')}`;

  // how many of its prompt's tokens a request's last stage has read
  const read = (p, r) => Math.min(r.promptTokens, (r.through[p.G - 1] + 1) * (p.run.chunk ?? 0));

  // what the request does
  function request(v) {
    const {p, c} = v;
    if (!v.request) return `No request yet: ${c.alive} of ${p.N} nodes run, ${c.nReady} with their weights loaded.`;
    const {r, is, front} = v.request;
    const at = !front ? '' : front.choosing ? ', being chosen' : `, at stage ${front.stage}`;
    if (is === 'done') return `Answered: ${count(r.tokens, 'token')} in ${seconds(r.doneAt - r.at)}.`;
    if (is === 'stalled') {
      return `The request stands ${front.choosing ? 'where its next token is chosen' : `at stage ${front.stage}`}, ` +
        `waiting for ${shards(front.lacks, 3)}, for ${seconds(c.t - front.since)}.`;
    }
    if (is === 'decode') return `Answers: token ${r.tokens + 1}${r.asked ? ` of ${r.asked}` : ''}${at}.`;
    return `Reads the prompt: ${read(p, r)} of ${r.promptTokens} tokens${at}.`;
  }

  // the part a recovery is in; nothing when none is under way
  function recovery(v) {
    const {counts} = v, none = counts.none, have = n => n === 1 ? 'has' : 'have';
    switch (v.recovery.now) {
      case 0:
        return none ? `${count(none, 'shard')} ${have(none)} no node, and no node is on its way to one.`
          : 'A shard has no node, and no node is on its way to it.';
      case 1:
        return `${count(counts.coming, 'node')} ${counts.coming === 1 ? 'gets its' : 'get their'} weights` +
          (counts.pulling ? `, ${counts.pulling} of them pulling them first` : '') +
          (none ? `; ${count(none, 'shard')} ${have(none)} none on the way.` : '.');
      case 2:
        return counts.catching ? `Every shard has a node. ${count(counts.catching, 'node')} ` +
          `${counts.catching === 1 ? 'catches up with its' : 'catch up with their'} stage, the furthest behind ` +
          `at ${Math.round(100 * v.least)}%.` : 'Every shard has a node, and some are behind their stage.';
    }
    return !v.resumed ? ''
      : `Every shard has a node level with its stage again, ${seconds(v.resumed.took)} after the first had none.`;
  }

  // what else holds of the run now
  function others(v) {
    const {c, counts} = v, out = [];
    if (counts.stopped) out.push(`${count(counts.stopped, 'process', 'processes')} stopped`);
    if (counts.cuts) out.push(`${count(counts.cuts, 'cut')} of the network`);
    if (counts.hurt) out.push(`${count(counts.hurt, 'node')} damaged`);
    if (c.gone.size) out.push(`${count(c.gone.size, "requester's process", "requesters' processes")} ended`);
    if (c.held.size) out.push(`${count(c.held.size, 'requester')} stopped`);
    return out.length ? `Also: ${out.join(', ')}.` : '';
  }

  // the line: the last blow while nothing has happened since, then the three above
  function line(v) {
    const b = v.blow;
    const blow = b ? `${count(b.n, 'node')} destroyed at ${b.t.toFixed(0)} s, ${Math.round(100 * b.n / v.p.N)}% of them` +
      `${b.of > 1 ? ` (blow ${b.i + 1} of ${b.of})` : ''}.` : '';
    return [blow, request(v), recovery(v), others(v)].filter(Boolean).join(' ');
  }

  // what node n does now
  function doing(v, n) {
    const {p, c} = v, q = c.shard[n], stage = Math.floor(q / p.P), at = `shard ${q}, stage ${stage}`;
    const pull = c.pull[n], has = c.has(n, q), own = c.through[n] + 1, waits = c.wait[n];
    const {handoff, head} = p.run.allreduces ?? {};
    if (!c.on[n]) return c.offAt[n] < 0 ? 'not started' : `its process ended at ${c.offAt[n].toFixed(1)} s`;
    if (q < 0) return 'starts';
    const held = c.frozen[n] ? ' (frozen for a while, its kernel too)' : c.stopped[n] ? ' (stopped for a while)' : '';
    if (!c.ready[n]) {
      if (pull && pull.shard === q) return `pulls the weights of ${at}: ${pull.done} of ${pull.of} parts${held}`;
      return `${has ? 'loads' : has === false ? 'is to pull' : 'gets'} the weights of ${at}${held}`;
    }
    const from = c.installed[n] < 0 ? '' : `, from a snapshot of step ${c.installed[n]}`;
    if (v.kind[n] === View.KIND.catches) {
      return `catches up on ${at}: at step ${own} of ${c.requests.get(c.asks[n]).through[stage] + 1}${from}`;
    }
    if (!c.atStep[n]) return `serves ${at}${held}`;
    return `is at step ${own} on ${at}` + (waits < 0 ? '' : waits === handoff ? `, and waits for what stage ${stage - 1} gives`
      : waits === head ? ', and waits for a part of every shard, to choose the token'
      : ', and waits for the other shards of the stage') + held;
  }

  // what the run did to node n since its process started; '' when nothing
  const HURT = {corrupt: 'its KV caches were changed', hang: 'its compute side computes nothing more',
                forget: 'its storage lost its logs, and it was not told', unreadable: 'a value of its logs could not be read'};
  const hurt = (v, n) => HURT[Timeline.HURT[v.c.hurt[n]]] ?? '';

  // one of a node's events, as a line of its own history
  function event(e) {
    switch (e.e) {
      case 'start': return 'its process starts';
      case 'off': return 'its process ends';
      case 'on': return e.wiped ? 'started again, its storage wiped' : 'started again';
      case 'stop': return e.frozen ? 'frozen' : 'stopped';
      case 'cont': return 'goes on';
      case 'assigned': return e.was >= 0 ? `goes from shard ${e.was} to shard ${e.shard}` : `is on shard ${e.shard}`;
      case 'pulled': return `has pulled ${e.done} of ${e.of} parts of shard ${e.shard}'s weights`;
      case 'storage': return `stores ${count(e.shards.length, 'shard')}`;
      case 'ready': return `has loaded shard ${e.shard}'s weights`;
      case 'request_started': return e.requester < 0 ? 'computes no request' : 'begins to compute the request';
      case 'dropped': return 'drops its KV cache';
      case 'step_started': return `begins step ${e.step}`;
      case 'step_done': return `is through step ${e.step}`;
      case 'installed': return `has a KV cache from a snapshot, through step ${e.step}`;
      case 'restarts': return 'gives up its storage and starts again';
    }
    return HURT[e.e] ?? e.e;
  }

  return {seconds, outOf, count, ranges, shards, read, line, doing, hurt, event};
})();

if (typeof module !== 'undefined') module.exports = Words;
