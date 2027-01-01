'use strict';
// The same moment in numbers, in the right column: the request, a recovery's three parts, how long the request has
// stood and the longest it may, and the nodes and the shards counted by their marks in the ring, each beside its
// mark. That is the ring's legend, and a line of it is lit while the ring has the mark.
const Numbers = (() => {
  const {$, text} = Dom, {seconds, outOf, shards} = Words;
  const UNSAID = 'this run did not say';

  function draw(view) {
    const {p, c, t, counts} = view, {r, is, front} = view.request ?? {}, {now, spent, stall} = view.recovery;
    const steps = p.recorded.steps, since = r?.tokens && !r.done ? t - r.tokenAt : 0;
    text('#c-tokens', r ? outOf(r.tokens, r.asked) : '–');
    text('#c-pause', since ? seconds(since) : '–');
    text('#c-longest', r?.tokens > 1 ? seconds(Math.max(r.longest, since)) : '–');
    $('#c-at i').className = !front ? '' : `${is} ${front.choosing ? 'circle' : 'stage'}`;             // its frame in the ring
    text('#c-at span', !steps ? UNSAID : !front ? '–' : front.choosing ? 'next token' : `stage ${String(front.stage).padStart(2, '0')}`);
    text('#c-waits', !steps ? UNSAID : front?.lacks.length ? shards(front.lacks, 2) : '–');

    // a recovery: its time in each part, which stays after it until the next one (with no steps said, none is seen
    // to catch up); and of its stall how long the request stood, with the longest the run's bound lets it
    for (let i = 0; i < 3; i++) {
      $(`#part-${i}`).parentElement.className = i === now ? 'now' : '';
      text(`#part-${i}`, i === 2 && !steps ? UNSAID : i === now || spent[i] > 0 ? seconds(spent[i]) : '–');
    }
    text('#c-stood', stall ? seconds(stall.stood) : '–');
    text('#c-bound', !stall ? '–' : stall.limit === null ? 'no bound holds' : seconds(stall.limit));

    text('#c-nodes', outOf(c.alive, p.N));
    for (const id of ['gone', 'works', 'waiting', 'coming', 'catching', 'moved', 'stopped', 'hurt', 'cuts', 'none', 'lacks']) {
      const n = counts[id];
      text(`#c-${id}`, n === null ? UNSAID : String(n));
      $(`#c-${id}`).parentElement.className = n ? 'on' : '';
    }
    const copies = c.copies();
    text('#c-copies', copies ? String(Math.min(...copies)) : UNSAID);
  }

  return {draw};
})();
