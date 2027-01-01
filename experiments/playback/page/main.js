'use strict';
// The page: the choices (which run), the clock that plays it, the request (its state, its prompt and its answer), the
// state in numbers, the time axis.
(() => {
  const $ = s => document.querySelector(s);
  const ring = $('#ring'), axis = $('#axis'), tip = $('#tip'), note = $('#note'), pop = $('#pop');
  let runs = [], chosen = null;             // runs.json's list; the one that plays
  let p = null, c = null;                   // its timeline prepared, and the run at the clock's time
  let t = 0, playing = false, speed = 1, fit = true, axisHover = null;
  let moved = false;                        // the clock was moved by hand since the last frame
  let pointer = null;                       // where the pointer is on the figure: [x, y]
  let said = null, got = null;              // whose request's text is shown; how many of the answer's pieces are lit
  let opensAt = Number(new URLSearchParams(location.hash.slice(1)).get('t'));  // where the address says the first run opens

  // --- the choices (choices.js) ---------------------------------------------------------------------------------
  function button(label, on, run, why) {
    const b = document.createElement('button');
    b.textContent = label;
    b.className = on ? 'on' : '';
    b.disabled = !run;
    if (!run) b.title = why;
    b.onclick = () => play(run);
    return b;
  }

  // A choice that is an amount is a bar with the points there are runs of, at which it stops. points: {v, at (percent of
  // the bar), run, names: [text, where it is said, its title]}; now: the choice's value; at: where the bar is now
  const NONE = 'no run of this with the other choices as they are';
  let drag = null;                          // the bar's choice, points and place, while it is held
  function bar(key, now, points, at, beyond) {
    const box = document.createElement('div'), part = (name, style) => {
      const el = Object.assign(document.createElement('span'), {className: name});
      Object.assign(el.style, style);
      box.append(el);
      return el;
    };
    box.className = `bar ${key}`;
    part('track', {});
    part('fill', {width: `${at}%`});
    if (beyond !== undefined) part('beyond', {left: `${beyond}%`}).title = 'too few nodes would be left: the request could not be answered';
    for (const x of points) {
      part(`point${x.run ? '' : ' none'}`, {left: `${x.at}%`});
      for (const [text, where, title] of x.names) {
        const b = button(text, x.v === now, x.run, NONE);
        if (where) b.classList.add(where);
        if (title) b.title = title;
        b.style.left = `${x.at}%`;
        box.append(b);
      }
    }
    part('knob', {left: `${at}%`});
    box.onpointerdown = e => {
      if (e.target.tagName === 'BUTTON') return;
      const r = box.getBoundingClientRect();
      drag = {v: now, left: r.left, width: r.width, points: points.filter(x => x.run)};
      slide(e);
    };
    return box;
  }
  function slide(e) {
    if (!drag) return;
    const at = 100 * (e.clientX - drag.left) / drag.width;
    const x = drag.points.reduce((a, b) => Math.abs(b.at - at) < Math.abs(a.at - at) ? b : a);
    if (x.v === drag.v) return;
    drag.v = x.v;
    play(x.run);
  }
  addEventListener('pointermove', slide);
  for (const ends of ['pointerup', 'pointercancel']) addEventListener(ends, () => { drag = dragged = null; });

  // how many nodes there are, by how many a shard has (k)
  function nodesBar({now, options}) {
    const at = k => 100 * k / options.at(-1).v;
    return bar('nodes', now, options.map(({v, run}) => ({v, run, at: at(v),
      names: [[`k=${v}`, at(v) === 100 ? 'end' : '', `${v} ${v === 1 ? 'node' : 'nodes'} a shard`]]})), at(now));
  }

  // The share of them destroyed, of all of them. Past the most the request can go on after (max) the bar does not go,
  // but to a run that destroys more: that is a node left for each shard, which the layout and the number of nodes give,
  // whether or not a run here destroys so many (its point is then one with no run)
  function destroyedBar({now, options}) {
    const most = Choices.most(chosen);
    const points = options.map(({v, run}) => ({v, run, at: v === Infinity ? most : v}))
      .filter(x => x.v === Infinity || x.at < most || x.run);
    const MOST = 'the most the request can go on after: a node left for each shard';
    for (const x of points) {
      // its percent under it, aside from one that is too near for both, or none when no run has it; max has its name
      // over it as well
      const next = points.some(y => y.at > x.at && y.at - x.at < 13), last = points.some(y => y.at < x.at && x.at - y.at < 13);
      x.names = !x.run && x.v !== Infinity && (next || last) ? [] : [[`${x.at}%`, last ? 'after' : next ? 'before' : '', x.v === Infinity ? MOST : '']];
      if (x.v === Infinity) x.names.push(['MAX', 'over', MOST]);
    }
    return bar('destroyed', now, points, chosen.scene?.destroyed ?? 0, most);
  }

  function drawChoices() {
    const box = $('#choices');
    box.textContent = '';
    if (!runs.length) return;
    const add = (title, content) => {
      const group = Object.assign(document.createElement('div'), {className: 'choice', innerHTML: `<h3>${title}</h3>`});
      group.append(content);
      box.append(group);
    };
    const buttons = list => {
      const row = document.createElement('div');
      // to a line, when they are too many for one, or too long
      row.classList.toggle('two', list.length > 3 || (list.length > 2 && list.some(b => b.textContent.length > 9)));
      row.append(...list);
      return row;
    };
    for (const group of Choices.groups(runs, chosen)) {
      const {key, title, label, now, options} = group;
      if (key === 'nodes') add(`${title}<b>${chosen.nodes}</b>`, nodesBar(group));
      else if (key === 'destroyed') add(`${title}<b>${chosen.scene?.destroyed ?? 0}%</b>`, destroyedBar(group));
      else add(title, buttons(options.map(({v, run}) => button(label(v), v === now, run, NONE))));
    }
    // each by its number, its arguments when pointed at
    const alikes = Choices.alikes(runs, chosen);
    if (alikes.length > 1) add('OF THESE', buttons(alikes.map((r, i) => Object.assign(button(String(i + 1), r === chosen, r, ''), {title: r.command ?? r.file}))));
  }

  // Shows run r, whose timeline `read` gives. Until it is here the one before stands back; whichever was chosen last is
  // shown, however long another takes to come.
  async function show(r, read) {
    chosen = r;
    drawChoices();
    document.body.classList.add('loading');
    try {
      const text = await read();
      if (chosen === r) load(text);
    } catch (err) {
      if (chosen === r) say(`${r.file}: ${err.message}`);
    }
    if (chosen === r) document.body.classList.remove('loading');
  }
  const play = r => show(r, async () => {
    const answer = await fetch(r.file);
    if (!answer.ok) throw new Error(`the server answered ${answer.status} ${answer.statusText}`);
    return textOf(answer.body, r.file);
  });
  // a timeline's text, of the bytes of its file: compressed (a name that ends in .gz, as site.py writes them) or not
  const textOf = (bytes, name) =>
    new Response(name.endsWith('.gz') ? bytes.pipeThrough(new DecompressionStream('gzip')) : bytes).text();

  function load(text) {
    p = Timeline.parse(text);
    c = new Timeline.Cursor(p);
    note.hidden = true;
    document.body.classList.remove('no-run');
    $('#what').textContent = p.run.title || `${p.N} NODES · ${p.G} STAGES × ${p.P} SHARDS`;
    $('#what').title = [`from: ${p.run.source}`, p.run.version, p.run.command].filter(Boolean).join('\n');
    // whose data it is, at the foot of the left column: a simulation's, or an emulation's
    const [is, name, what] = Choices.DATA[p.run.source] ?? ['', String(p.run.source ?? 'unknown').toUpperCase(), ''];
    $('#data').className = is;
    $('#data').hidden = runs.length > 0;                    // (it is one of the choices then)
    $('#data b').textContent = name;
    $('#data').title = [what, p.run.version, p.run.command].filter(Boolean).join('\n');
    drawSpeed();
    said = null; drawn = null;
    for (const id of ['#c-stopped', '#c-cuts']) $(id).parentElement.hidden = !p.others.length;      // few runs have them
    // a run opens standing still, where the address says or else as its first request is made (its nodes are up by
    // then): PLAY plays it from there
    t = opensAt > 0 ? Math.min(opensAt, p.duration) : p.events.find(e => e.e === 'request')?.t ?? 0;
    opensAt = 0;
    playing = false;
    showPlaying();
  }

  // in place of a run
  function say(text) {
    p = c = null;
    $('#what').textContent = '';
    note.textContent = text;
    note.hidden = false;
    document.body.classList.add('no-run');
  }
  const UNSAID = 'this run did not say';

  // --- the clock ----------------------------------------------------------------------------------------------
  const TURN = 0.5;                         // s, a token's way round the ring at the speed that fits a run, whatever run
  const fitRate = () => p ? Math.max(1, p.usual ? p.usual / TURN : p.duration / 15) : 1;     // or 15 s, with no two tokens
  const rate = () => fit ? fitRate() : speed;

  // The speed is a bar, as a choice that is an amount is: from ×0, where the run stands still, to ×50 (to the speed
  // that fits the run, if that is more). It stops at 0, 5, 10, 25, 50 and at the speed that fits the run (FIT): a point
  // of the bar like the others, which goes with the run, and the bar with it while it is there. Between the stops it
  // is held anywhere
  const STOPS = [0, 5, 10, 25, 50], SNAP = 3;       // SNAP: percent of the bar; nearer a stop than that, it is at the stop
  const speeds = $('#speeds'), most = () => Math.max(STOPS.at(-1), fitRate());
  const along = x => 100 * x / most();      // where a speed is on the bar, in percent
  const mark = (tag, name) => speeds.appendChild(Object.assign(document.createElement(tag), {className: name}));
  mark('span', 'track');
  const speedFill = mark('span', 'fill');
  const stops = STOPS.map(v => {
    const point = mark('span', 'point'), name = mark('button', '');
    name.textContent = String(v);
    name.onclick = () => { fit = false; speed = v; drawSpeed(); };
    return {v, point, name};
  });
  const fitPoint = mark('span', 'point fit'), fitName = mark('button', 'over'), speedKnob = mark('span', 'knob');
  fitName.textContent = 'FIT';
  fitName.title = 'a token goes round the ring in half a second';
  fitName.onclick = () => { fit = true; drawSpeed(); };
  function drawSpeed() {
    if (!fit) speed = Math.min(speed, most());
    const place = (name, at) => {           // a stop's name by its point, inside the bar at its ends
      name.style.left = `${at}%`;
      name.classList.toggle('after', at < 8);
      name.classList.toggle('end', at > 92);
    };
    for (const s of stops) {
      s.point.style.left = `${along(s.v)}%`;
      place(s.name, along(s.v));
      s.name.classList.toggle('on', !fit && speed === s.v);
    }
    fitPoint.style.left = `${along(fitRate())}%`;
    place(fitName, along(fitRate()));
    fitName.classList.toggle('on', fit);
    speeds.classList.toggle('fit', fit);
    speedFill.style.width = speedKnob.style.left = `${along(rate())}%`;
  }
  let dragged = null;                          // the speed's bar while it is dragged: where it is on the page
  function slideSpeed(e) {
    if (!dragged) return;
    const at = Math.max(0, Math.min(100, 100 * (e.clientX - dragged.left) / dragged.width));
    const stop = [{fit: true, at: along(fitRate())}, ...STOPS.map(v => ({v, at: along(v)}))]
      .filter(x => Math.abs(x.at - at) < SNAP).sort((a, b) => Math.abs(a.at - at) - Math.abs(b.at - at))[0];
    fit = Boolean(stop?.fit);
    if (!fit) speed = stop ? stop.v : most() * at / 100;
    drawSpeed();
  }
  speeds.onpointerdown = e => {
    if (e.target.tagName === 'BUTTON') return;
    const r = speeds.getBoundingClientRect();
    dragged = {left: r.left, width: r.width};
    slideSpeed(e);
  };
  addEventListener('pointermove', slideSpeed);
  drawSpeed();

  function showPlaying() {
    $('#play').classList.toggle('playing', playing);
    $('#play span').textContent = playing ? 'PAUSE' : 'PLAY';
  }
  function toggle() {
    if (!p) return;
    if (!playing && t >= p.duration) t = 0;
    playing = !playing;
    showPlaying();
  }
  $('#play').onclick = toggle;
  addEventListener('keydown', e => {
    if (!p) return;
    if (e.key === ' ') { toggle(); e.preventDefault(); }
    moved ||= e.key.startsWith('Arrow');
    if (e.key === 'ArrowRight') t = p.marks.find(m => m > t + 1e-6) ?? p.duration;
    if (e.key === 'ArrowLeft') t = [...p.marks].reverse().find(m => m < t - 1e-6) ?? 0;
  });

  // --- the state, on the right --------------------------------------------------------------------------------
  function text(id, s) { const el = $(id); if (el.textContent !== s) el.textContent = s; }
  const seconds = s => `${s < 100 ? s.toFixed(1) : s.toFixed(0)} s`, of2 = (n, all) => all ? `${n} / ${all}` : String(n);

  // shards, by name when they are no more than so many
  const shardsOf = (qs, named) => qs.length > named ? `${qs.length} shards` : `${qs.length > 1 ? 'shards' : 'shard'} ${qs.join(', ')}`;

  // the one state the request is in: a lamp, its word, and what goes with it; its color is the whole frame's
  function drawLamp(request) {
    $('#request').className = request?.is ?? '';
    if (!request) return;
    const {r, is, front} = request, read = Math.min(r.promptTokens, (r.through[p.G - 1] + 1) * (p.run.chunk ?? 0));
    text('#lamp b', is.toUpperCase());
    text('#lamp span', is === 'done' ? `in ${seconds(r.doneAt - r.at)}`
      : is === 'stalled' ? `for ${seconds(c.t - front.since)}\nwaits for ${shardsOf(front.lacks, 1)}`
      : is === 'decode' ? `token ${of2(r.tokens + 1, r.asked)}` : `prompt ${of2(read, r.promptTokens)}`);
  }

  // the same moment in numbers, in the right column. The nodes and the shards are counted by their marks in the ring,
  // each beside its mark: that is the ring's legend, and a line of it is lit while the ring has the mark
  function drawState(request) {
    const {r, is, front} = request ?? {}, {now, spent} = c.recovery(), steps = p.recorded.steps;
    const since = r?.tokens && !r.done ? c.t - r.tokenAt : 0;
    text('#c-tokens', r ? of2(r.tokens, r.asked) : '–');
    text('#c-pause', since ? seconds(since) : '–');
    text('#c-longest', r?.tokens > 1 ? seconds(Math.max(r.longest, since)) : '–');
    $('#c-at i').className = !front ? '' : `${is} ${front.choosing ? 'circle' : 'stage'}`;             // its frame in the ring
    text('#c-at span', !steps ? UNSAID : !front ? '–' : front.choosing ? 'next token' : `stage ${String(front.stage).padStart(2, '0')}`);
    text('#c-waits', !steps ? UNSAID : front?.lacks.length ? shardsOf(front.lacks, 2) : '–');
    [...$('#parts').children].forEach((row, i) => {         // (with no steps said, none is seen to catch up)
      row.className = i === now ? 'now' : '';
      row.lastElementChild.textContent = i === 2 && !steps ? UNSAID : i === now || spent[i] > 0 ? seconds(spent[i]) : '–';
    });
    text('#c-nodes', of2(c.alive, p.N));
    const nodes = has => c.shard.reduce((sum, _, n) => sum + has(n), 0);
    const shards = has => c.full ? c.count.reduce((sum, serve, q) => sum + has(serve, q), 0) : 0;   // (none is lost before)
    const counts = {
      gone: p.N - c.alive, works: steps ? nodes(works) : null,
      waiting: p.recorded.waits ? nodes(n => works(n) && c.waited(n) === 1) : null, coming: c.alive - c.nReady,
      catching: steps ? nodes(n => c.share(n) !== null) : null,
      moved: nodes(n => c.on[n] && c.shard[n] >= 0 && c.shard[n] !== p.home[n]),
      stopped: nodes(n => c.stopped[n]), cuts: c.cuts.size,
      none: shards((serve, q) => !serve && !c.coming[q]),
      lacks: shards((serve, q) => serve ? Boolean(front?.lacks.includes(q)) : c.coming[q] > 0)};
    for (const [id, n] of Object.entries(counts)) {
      text(`#c-${id}`, n === null ? UNSAID : String(n));
      $(`#c-${id}`).parentElement.className = n ? 'on' : '';
    }
    const copies = c.copies();
    text('#c-copies', copies ? String(Math.min(...copies)) : UNSAID);
    for (const [id, a_second] of [['#at', 1], ['#wall', rate()]]) {             // the run's clock, and the one on the wall
      text(`${id} i`, a_second ? (c.t / a_second).toFixed(1) : '–');           // (at ×0 the wall's clock has no end)
      text(`${id} span`, a_second ? `/ ${(p.duration / a_second).toFixed(1)} s` : '/ – s');
    }
    text('#rate', `×${rate() < 10 ? Number(rate().toFixed(1)) : Math.round(rate())}`);
  }
  // node n is at a step that its stage is at
  const works = n => c.atStep[n] && c.serves(n) && c.share(n) === null;

  // the last blow, said as it falls: it is there at once, stays, and fades where it is. That is for who watches, so its
  // times are on the wall, at the speed the run is watched at
  function drawBlow() {
    const STAYS = 5, FADES = 0.8, i = p.blows.findLastIndex(b => b.t <= c.t), b = p.blows[i];
    const age = b ? (c.t - b.t) / (rate() || fitRate()) : Infinity;
    pop.hidden = age >= STAYS + FADES;
    if (pop.hidden) return;
    pop.style.opacity = Math.min(1, (STAYS + FADES - age) / FADES);
    text('#pop b', `−${b.n} ${b.n === 1 ? 'NODE' : 'NODES'}`);
    text('#pop span', (p.blows.length > 1 ? `blow ${i + 1} of ${p.blows.length}\n` : '') +
      `${Math.round(100 * b.n / p.N)}% of them, at ${b.t.toFixed(0)} s`);
  }

  // What the request asks, and its answer a token a piece: the text when the run gives it, as it does of its first
  // request's (the answer is known before the run: a fault changes when a token comes, never which), else a blank each
  function drawSaid(r) {
    const whose = r?.requester ?? p.requester;
    if (whose === said) return;
    said = whose;
    const prompt = whose === p.requester ? p.run.prompt : undefined, tokens = r?.promptTokens || prompt?.tokens, words = prompt?.answer;
    $('#prompt').textContent = prompt?.text?.slice(0, 400).replace(/\s+/g, ' ') ?? 'the run does not give its text';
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

  function drawAnswer(r) {
    drawSaid(r);
    const box = $('#answer'), pieces = [...box.children], n = r ? r.tokens : -1;      // (-1: nothing is asked yet)
    if (n === got) return;
    got = n;
    pieces.forEach((s, i) => { s.classList.toggle('got', i < n); s.classList.toggle('next', i === n); });
    const at = pieces[Math.min(Math.max(n, 0), pieces.length - 1)];                // the one it waits for is in sight
    if (at) box.scrollTop = Math.max(0, at.offsetTop - box.offsetTop - box.clientHeight + at.offsetHeight * 1.3);
  }

  // --- the time axis: the run's whole time as one line. Over it a bar as each token comes, a beat; under it, hanging
  // from it, how many shards have no node. A blow stops the beat and opens the hole; what the clock has passed is
  // bright and the rest dim ------------------------------------------------------------------------------------
  // a canvas's size, and how many of its pixels go to one of the page's: the screen's, and as many times more as the
  // page is pinched larger, so that it is drawn again and not stretched (up to MAX_MEMORY pixels)
  const MAX_PIXELS = 2.4e7;
  function size(canvas) {
    const w = canvas.clientWidth, h = canvas.clientHeight, own = devicePixelRatio || 1;
    const dpr = Math.max(own, Math.min(own * (visualViewport?.scale ?? 1), Math.sqrt(MAX_PIXELS / Math.max(1, w * h))));
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
      canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr);
    }
    return [w, h, dpr];
  }
  const LEFT = 104, RIGHT = 24, LINE = 42, BEAT = 16, HOLE = 20;      // px: the sides; the line, and what is over and under it
  const axisX = (time, w) => LEFT + (w - LEFT - RIGHT) * time / Math.max(p.duration, 1e-9);
  function drawAxis() {
    const [w, h, dpr] = size(axis), ctx = axis.getContext('2d'), k = Figure.colors();
    const X = time => axisX(time, w), now = X(c.t), end = w - RIGHT;
    const bar = (x, y, bw, bh, r = Math.min(bw, bh) / 2) => { ctx.beginPath(); ctx.roundRect(x, y, bw, bh, r); ctx.fill(); };
    const label = (x, y, s, fill, ink) => {             // a time on a small plate, kept within the axis
      const wide = ctx.measureText(s).width + 14, at = Math.min(Math.max(x - wide / 2, LEFT - 20), w - wide);
      ctx.fillStyle = fill; bar(at, y - 8, wide, 16, 3);
      ctx.fillStyle = ink; ctx.textAlign = 'center'; ctx.fillText(s, at + wide / 2, y + 0.5);
    };
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    ctx.textBaseline = 'middle'; ctx.font = `10px ${k.face}`; ctx.textAlign = 'left'; ctx.fillStyle = k.dim;
    ctx.fillText('TOKENS', 0, LINE - BEAT / 2 - 4);
    ctx.fillText('SHARDS EMPTY', 0, LINE + HOLE / 2);

    const space = p.tokens.length > 1 ? (X(p.usual) - LEFT) : 20, thick = Math.max(1, Math.min(3, space * 0.35));
    const hole = n => LINE + 1 + (n ? Math.max(1.5, HOLE * n / p.emptyMost) : 0);
    const paused = p.pauses.map(([a, b]) => [X(a), X(b)]);
    const story = () => {
      // the hole: as deep as there are shards with no node
      if (p.empty.length) {
        const path = close => {
          let last = 0;
          ctx.beginPath(); ctx.moveTo(X(p.empty[0][0]), hole(0));
          for (const [time, n] of p.empty) { ctx.lineTo(X(time), hole(last)); ctx.lineTo(X(time), hole(n)); last = n; }
          ctx.lineTo(end, hole(last));
          if (close) { ctx.lineTo(end, hole(0)); ctx.closePath(); }
        };
        const shade = ctx.createLinearGradient(0, LINE, 0, LINE + HOLE);
        shade.addColorStop(0, `color-mix(in srgb, ${k.rose} 75%, transparent)`);
        shade.addColorStop(1, `color-mix(in srgb, ${k.rose} 14%, transparent)`);
        path(true); ctx.fillStyle = shade; ctx.fill();
        if (p.empty.some(([, n]) => n)) {
          ctx.save();
          ctx.beginPath(); ctx.rect(0, LINE + 1.9, w, h); ctx.clip();       // its edge, not along the line itself
          path(false); ctx.strokeStyle = k.rose; ctx.lineWidth = 1.25; ctx.lineJoin = 'round'; ctx.stroke();
          ctx.restore();
        }
      }
      // the line, in rose where no token came for long
      ctx.fillStyle = k.lit; bar(LEFT, LINE - 1, end - LEFT, 2);
      ctx.fillStyle = k.rose; for (const [a, b] of paused) bar(a, LINE - 1, b - a, 2);
      // the beat
      ctx.fillStyle = k.mint;
      for (const time of p.tokens) bar(X(time) - thick / 2, LINE - 5 - BEAT, thick, BEAT);
    };
    for (const [from, to, alpha] of [[0, now, 1], [now, w, 0.32]]) {
      ctx.save();
      ctx.beginPath(); ctx.rect(from, 0, to - from, h); ctx.clip();
      ctx.globalAlpha = alpha; story();
      ctx.restore();
    }

    // how long each pause was, in its middle; the blows; the seconds
    ctx.textAlign = 'center';
    p.pauses.forEach(([a, b], i) => {
      const s = `${(b - a).toFixed(0)} s`, [x0, x1] = paused[i];
      ctx.font = `15px ${k.face}`;
      if (x1 - x0 < ctx.measureText(s).width + 16) return;
      ctx.fillStyle = c.t >= a ? k.text : k.faint; ctx.fillText(s, (x0 + x1) / 2, LINE - BEAT / 2 - 5);
    });
    ctx.font = `10px ${k.face}`;
    for (const b of p.blows) {
      const x = X(b.t), shade = ctx.createLinearGradient(0, 12, 0, LINE);
      shade.addColorStop(0, k.rose); shade.addColorStop(1, `color-mix(in srgb, ${k.rose} 25%, transparent)`);
      ctx.globalAlpha = b.t <= c.t ? 1 : 0.6;
      ctx.fillStyle = shade; ctx.fillRect(x - 0.75, 12, 1.5, LINE - 12);
      ctx.fillStyle = k.rose; bar(x - 0.75, 3, ctx.measureText(`−${b.n}`).width + 12, 15, 2);
      ctx.fillStyle = k.ground; ctx.textAlign = 'left'; ctx.fillText(`−${b.n}`, x + 5, 11);
      ctx.globalAlpha = 1;
    }
    const step = [1, 2, 5, 10, 20, 30, 60, 120, 300, 600, 1800, 3600].find(s => p.duration / s <= 9) || 7200;
    ctx.textAlign = 'center'; ctx.fillStyle = k.faint;
    for (let s = 0; s <= p.duration; s += step) ctx.fillText(`${s}`, X(s), h - 6);

    // the clock's place, and the pointer's
    if (axisHover !== null) {
      ctx.fillStyle = k.dim; ctx.fillRect(X(axisHover) - 0.5, 20, 1, LINE + HOLE - 16);
      label(X(axisHover), h - 6, `${axisHover.toFixed(1)} s`, k.strong, k.text);
    }
    ctx.fillStyle = k.text; ctx.fillRect(now - 0.75, 20, 1.5, LINE + HOLE - 16);
    ctx.shadowColor = k.lit; ctx.shadowBlur = 10;
    ctx.beginPath(); ctx.arc(now, LINE, 5, 0, 2 * Math.PI); ctx.fill();
    ctx.shadowBlur = 0;
  }
  const axisTime = e => {
    const r = axis.getBoundingClientRect();
    return Math.min(p.duration, Math.max(0, p.duration * (e.clientX - r.left - LEFT) / (r.width - LEFT - RIGHT)));
  };
  axis.onpointerdown = e => { if (p) { axis.setPointerCapture(e.pointerId); t = axisTime(e); moved = true; } };
  axis.onpointermove = e => { if (p) { axisHover = axisTime(e); if (e.buttons) { t = axisHover; moved = true; } } };
  axis.onpointerleave = () => { axisHover = null; };

  // --- the figure's pointer: what it is on, as that is now ---------------------------------------------------
  // numbers in ascending order, as text: those that follow each other as their first and last
  const ranges = xs => xs.reduce((out, x, i) => {
    if (i && x === xs[i - 1] + 1) out[out.length - 1][1] = x; else out.push([x, x]);
    return out;
  }, []).map(([a, b]) => a === b ? `${a}` : `${a} to ${b}`).join(', ');
  ring.onpointermove = e => { const r = ring.getBoundingClientRect(); pointer = [e.clientX - r.left, e.clientY - r.top]; };
  ring.onpointerleave = () => { pointer = null; };

  // what node n does now
  function doing(n) {
    const q = c.shard[n], stage = Math.floor(q / p.P), at = `shard ${q}, stage ${stage}`, pull = c.pull[n], has = c.has(n, q);
    const own = c.through[n] + 1, {handoff, head} = p.run.allreduces ?? {}, waits = c.wait[n];
    if (!c.on[n]) return c.offAt[n] < 0 ? 'not started' : `its process ended at ${c.offAt[n].toFixed(1)} s`;
    if (q < 0) return 'starts';
    if (!c.ready[n]) {
      if (pull && pull.shard === q) return `pulls the weights of ${at}: ${pull.done} of ${pull.of} parts`;
      return `${has ? 'loads' : has === false ? 'is to pull' : 'gets'} the weights of ${at}`;
    }
    const from = c.installed[n] < 0 ? '' : `, from a snapshot of step ${c.installed[n]}`;
    if (c.share(n) !== null) return `catches up on ${at}: at step ${own} of ${c.requests.get(c.asks[n]).through[stage] + 1}${from}`;
    if (!c.atStep[n]) return `serves ${at}`;
    return `is at step ${own} on ${at}` + (waits < 0 ? '' : waits === handoff ? `, and waits for what stage ${stage - 1} gives`
      : waits === head ? ', and waits for a part of every shard, to choose the token' : ', and waits for the other shards of the stage');
  }
  function drawTip(hover, w, h) {
    const n = hover.node, line = (name, what) => `<b>${name}</b> ${what}`;
    let lines;
    tip.hidden = n < 0 && hover.shard < 0;
    if (tip.hidden) return;
    if (n < 0) {
      const q = hover.shard, count = c.count[q], copies = c.copies();
      lines = [line('SHARD', `${q} · stage ${Math.floor(q / p.P)}`),
               line('SERVED BY', count ? `${count} ${count === 1 ? 'node' : 'nodes'}` : 'no node'),
               line('WEIGHTS STORED BY', copies ? `${copies[q]} ${copies[q] === 1 ? 'node' : 'nodes'}` : UNSAID)];
    } else {
      const sides = [...c.cuts].filter(([, x]) => x.a.includes(n) || x.b.includes(n))
        .map(([id, x]) => `cut ${id}: ${x.oneway ? (x.a.includes(n) ? 'what it sends to' : 'what is sent to it by') : 'from'} ${(x.a.includes(n) ? x.b : x.a).length} others`);
      lines = [line('NODE', n), line('NOW', doing(n) + (c.stopped[n] ? ' (stopped for a while)' : '')),
               ...(c.on[n] ? [line('STORES', p.recorded.stores ? (c.stored[n].length ? `shards ${ranges(c.stored[n])}` : 'no shard') : UNSAID)] : []),
               ...sides.map(s => line('PATHS', s))];
    }
    const html = lines.join('<br>');
    if (tip.innerHTML !== html) tip.innerHTML = html;
    tip.style.left = `${Math.min(pointer[0] + 14, w - tip.offsetWidth - 4)}px`;
    tip.style.top = `${Math.min(pointer[1] + 14, h - tip.offsetHeight - 4)}px`;
  }

  // --- every frame: drawn when what it shows is not what the frame before showed. A run that stands, with nothing
  // pointed at anew, is drawn once ---------------------------------------------------------------------------------
  let before = performance.now();
  let drawn = null;                         // what the last frame drawn was of (shows())
  const shows = plays => [t, plays, rate(), pointer, axisHover, ring.clientWidth, ring.clientHeight, axis.clientWidth,
                          axis.clientHeight, devicePixelRatio, visualViewport?.scale].join(' ');
  function step(now) {
    const dt = Math.min(0.1, Math.max(0, (now - before) / 1000));
    before = now;
    if (!p) return;
    const plays = playing && !moved;
    moved = false;
    if (!playing && shows(plays) === drawn) return;
    if (playing) {
      t += dt * rate();
      if (t >= p.duration) { t = p.duration; playing = false; showPlaying(); }
    }
    c.seek(t);
    const r = c.current(), request = r && {r, ...c.state(r)};
    const [w, h, dpr] = size(ring), hover = pointer ? Figure.hit(w, h, p, ...pointer) : {node: -1, shard: -1};
    Figure.draw(ring.getContext('2d'), w, h, dpr, p, c, {dt: plays && rate() ? dt : 0, speed: rate(), request, hover});
    drawTip(hover, w, h);
    drawLamp(request);
    drawState(request);
    drawBlow();
    drawAnswer(r);
    drawAxis();
    drawn = shows(plays);
  }
  requestAnimationFrame(function frame(now) { step(now); requestAnimationFrame(frame); });

  // --- the start: the timeline packed in the page (pack.py), or the runs this directory offers (site.py), or a
  // timeline dropped on the page ---------------------------------------------------------------------------
  addEventListener('dragover', e => e.preventDefault());
  addEventListener('drop', e => {
    e.preventDefault();
    const f = e.dataTransfer.files[0];
    if (!f) return;
    runs = [];                              // it is the one run now
    show({file: f.name}, () => textOf(f.stream(), f.name));
  });
  const packed = document.getElementById('packed');
  if (packed) {
    load(packed.textContent);
    chosen = p.run;
    step(performance.now());        // drawn at once: the page is whole as soon as it is read
    return;
  }
  fetch('runs.json').then(r => r.json()).then(list => {
    runs = list.runs;
    if (!runs.length) return say('This directory offers no timeline. Drop one on the page.');
    const want = new URLSearchParams(location.hash.slice(1)).get('run');
    play(runs.find(r => r.file === want) ?? Choices.first(runs));
  }).catch(() => say('No runs.json beside the page (it is opened as a file, not served). Drop a timeline on the page.'));
})();
