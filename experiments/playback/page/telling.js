'use strict';
// What is told of the request, over the figure, in one frame of the color of the state it is in: its lamp with the one
// word for that state, what it asks, its answer as it comes, and under them the line that says the run's state in
// words (words.js). And a blow, said beside the figure as it falls.
const Telling = (() => {
  const {$, text} = Dom, {seconds, outOf, shards} = Words;
  let said = null, got = null;              // whose request's text is shown; how many of the answer's pieces are lit

  // another run: its text is written anew
  function run() { said = got = null; }

  // the one state the request is in: a lamp, its word, and what goes with it; its color is the whole frame's
  function lamp(view) {
    const {p, t, request} = view;
    $('#request').className = request?.is ?? '';
    if (!request) return;
    const {r, is, front} = request;
    text('#lamp b', is.toUpperCase());
    text('#lamp span', is === 'done' ? `in ${seconds(r.doneAt - r.at)}`
      : is === 'stalled' ? `for ${seconds(t - front.since)}\nwaits for ${shards(front.lacks, 1)}`
      : is === 'decode' ? `token ${outOf(r.tokens + 1, r.asked)}` : `prompt ${outOf(Words.read(p, r), r.promptTokens)}`);
  }

  // What the request asks, and its answer a token a piece: the text when the run gives it, as it does of its first
  // request's (the answer is known before the run: a fault changes when a token comes, never which), else a blank each
  function prompt(p, r) {
    const whose = r?.requester ?? p.requester;
    if (whose === said) return;
    said = whose;
    const given = whose === p.requester ? p.run.prompt : undefined, tokens = r?.promptTokens || given?.tokens, words = given?.answer;
    $('#prompt').textContent = given?.text?.slice(0, 400).replace(/\s+/g, ' ') ?? 'the run does not give its text';
    $('#prompt-tokens').textContent = tokens ? `${tokens} TOKENS` : '';
    const answer = $('#answer');
    answer.textContent = '';
    for (let i = 0; i < (words?.length ?? r?.asked ?? p.run.tokens ?? 0); i++) {
      const s = document.createElement('span'), [, space, word] = (words?.[i] ?? '').match(/^(\s*)([^]*)$/);
      if (words) s.textContent = word; else s.className = 'blank';
      answer.append(i ? space.replace(/\n\s*\n/g, '\n') : '', s);        // (the space before a word is not in its frame)
    }
    got = null;
  }

  function answer(p, r) {
    prompt(p, r);
    const box = $('#answer'), pieces = [...box.children], n = r ? r.tokens : -1;      // (-1: nothing is asked yet)
    if (n === got) return;
    got = n;
    pieces.forEach((s, i) => { s.classList.toggle('got', i < n); s.classList.toggle('next', i === n); });
    const at = pieces[Math.min(Math.max(n, 0), pieces.length - 1)];                // the one it waits for is in sight
    if (at) box.scrollTop = Math.max(0, at.offsetTop - box.offsetTop - box.clientHeight + at.offsetHeight * 1.3);
  }

  // the last blow: it is there at once, stays, and fades where it is. That is for who watches, so its times are on the
  // wall, at the speed the run is watched at
  function blow(view) {
    const STAYS = 5, FADES = 0.8, {p, t} = view, b = p.blows[view.lastBlow], pop = $('#pop');
    const age = b ? (t - b.t) / (view.speed || Clock.fitRate()) : Infinity;
    pop.hidden = age >= STAYS + FADES;
    if (pop.hidden) return;
    pop.style.opacity = Math.min(1, (STAYS + FADES - age) / FADES);
    text('#pop b', `−${b.n} ${b.n === 1 ? 'NODE' : 'NODES'}`);
    text('#pop span', (p.blows.length > 1 ? `blow ${view.lastBlow + 1} of ${p.blows.length}\n` : '') +
      `${Math.round(100 * b.n / p.N)}% of them, at ${b.t.toFixed(0)} s`);
  }

  function draw(view) {
    lamp(view);
    answer(view.p, view.request?.r);
    text('#line', Words.line(view));
    blow(view);
  }

  return {run, draw};
})();
