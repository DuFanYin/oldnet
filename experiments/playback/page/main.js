'use strict';
// The page: the choices (which run), the clock that plays it, the state's lamp and its numbers, the time axis.
(() => {
  const $ = s => document.querySelector(s);
  const ring = $('#ring'), axis = $('#axis'), tip = $('#tip'), note = $('#note'), pop = $('#pop');
  let runs = [], chosen = null;             // runs.json's list; the one that plays
  let p = null, c = null;                   // its timeline prepared, and the run at the clock's time
  let t = 0, playing = false, speed = 1, fit = true, hover = {node: -1, shard: -1}, axisHover = null;
  let got = 0;                              // how many of the answer's pieces are lit

  // --- the choices: a run is chosen by what it is of, an option at a time; none is typed. They read as a sentence:
  // a request of so many tokens in and so many out, on so many nodes, so many of them destroyed, in so many blows; then
  // whose data it is, the real processes' or the simulator's, when there is more than one. Every run can be
  // come to: a choice takes the run that is so and else the most like the one that plays ----------------------------
  const short = n => n < 1000 ? String(n) : `${(n / 1000).toFixed(n < 10000 ? 1 : 0)}K`;
  const MANY = 1e6;                         // a request's two lengths as one number, in order of the first
  const GROUPS = [
    ['scene', 'RUN', v => ({destroyed: 'DESTROYED', faults: 'OTHER FAULTS', undisturbed: 'NO FAULT'}[v]
                           || String(v).toUpperCase())],
    ['layout', 'STAGES × SHARDS'],
    ['request', 'TOKENS IN → OUT', v => `${short(Math.floor(v / MANY))} → ${v % MANY}`],
    ['nodes', 'NODES'],                     // by how many a shard has; a bar, as the next
    ['destroyed', 'DESTROYED'],             // a percent, or Infinity: max, as many as it can go on after
    ['blows', 'IN', v => v === 1 ? 'ONE BLOW' : `${v} BLOWS`],
    ['source', 'DATA', v => DATA[v]?.[1] ?? String(v).toUpperCase()],
  ];
  const of = r => ({scene: r.scene?.name ?? 'other', layout: `${r.stages} × ${r.shards_per_stage}`, source: r.source, nodes: Math.floor(r.nodes / (r.stages * r.shards_per_stage)),
                    request: r.prompt?.tokens && r.tokens ? r.prompt.tokens * MANY + r.tokens : undefined,
                    destroyed: r.scene?.max ? Infinity : r.scene?.destroyed, blows: r.scene?.blows});
  const prefer = r => ['simulator', 'processes'].indexOf(r.source);
  // the runs that are so in one choice: those as the one that plays in the most others first, and of these a real one
  const alike = (r, but) => GROUPS.filter(([k]) => k !== but && k !== 'source' && of(r)[k] === of(chosen)[k]).length;
  const like = (key, value) => runs.filter(r => of(r)[key] === value)
    .sort((a, b) => alike(b, key) - alike(a, key) || (b.source === chosen.source) - (a.source === chosen.source) || prefer(b) - prefer(a));
  // ... in all the others too
  const same = (key, value) => like(key, value).filter(r => alike(r, key) === GROUPS.length - 1 - (key !== 'source'));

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
  // the bar), run, names: [text, where it is said, its title]}; at: where the bar is now
  const NONE = 'no run of this with the other choices as they are';
  let drag = null;                          // the bar's choice, points and place, while it is held
  function bar(key, points, at, beyond) {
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
        const b = button(text, x.v === of(chosen)[key], x.run, NONE);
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
      drag = {key, left: r.left, width: r.width, points: points.filter(x => x.run)};
      slide(e);
    };
    return box;
  }
  function slide(e) {
    if (!drag) return;
    const at = 100 * (e.clientX - drag.left) / drag.width;
    const x = drag.points.reduce((a, b) => Math.abs(b.at - at) < Math.abs(a.at - at) ? b : a);
    if (x.v !== of(chosen)[drag.key]) play(x.run);
  }
  addEventListener('pointermove', slide);
  addEventListener('pointerup', () => { drag = null; });

  // how many nodes there are, by how many a shard has (k)
  function nodesBar(values) {
    const at = k => 100 * k / Math.max(...values);
    return bar('nodes', values.map(k => ({v: k, at: at(k), run: like('nodes', k)[0],
      names: [[`k=${k}`, at(k) === 100 ? 'end' : '', `${k} ${k === 1 ? 'node' : 'nodes'} a shard`]]})), at(of(chosen).nodes));
  }

  // the share of them destroyed, of all of them. Past the most the request can go on after (max) the bar does not go:
  // a node left for each shard, which the layout and the number of nodes give, whether or not a run here destroys so
  // many (its point is then one with no run)
  function destroyedBar(values) {
    const now = of(chosen), shards = chosen.stages * chosen.shards_per_stage;
    const most = Math.round(100 * (chosen.nodes - shards) / chosen.nodes);
    const atMost = runs.find(r => of(r).nodes === now.nodes && r.scene?.max)?.scene.destroyed ?? most;
    const points = [...new Set([...values, Infinity])].map(v => ({v, at: v === Infinity ? atMost : v, run: same('destroyed', v)[0]}))
      .filter(x => x.v === Infinity || x.at < most);
    const MOST = 'the most the request can go on after: a node left for each shard';
    for (const x of points) {
      // its percent under it, aside from one that is too near for both; max has its name over it as well
      const next = points.some(y => y.at > x.at && y.at - x.at < 13), last = points.some(y => y.at < x.at && x.at - y.at < 13);
      x.names = [[`${x.at}%`, last ? 'after' : next ? 'before' : '', x.v === Infinity ? MOST : '']];
      if (x.v === Infinity) x.names.push(['MAX', 'over', MOST]);
    }
    return bar('destroyed', points, chosen.scene.destroyed, most);
  }

  function drawChoices() {
    const now = of(chosen), box = $('#choices');
    box.textContent = '';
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
    for (const [key, title, label = String] of runs.length ? GROUPS : []) {
      const values = [...new Set(runs.map(r => of(r)[key]))].filter(v => v !== undefined)
        .sort((a, b) => a > b ? 1 : a < b ? -1 : 0);
      if (now[key] === undefined || (['scene', 'layout', 'source'].includes(key) && values.length < 2)) continue;
      if (key === 'nodes') add(`${title}<b>${chosen.nodes}</b>`, nodesBar(values));
      else if (key === 'destroyed') add(`${title}<b>${chosen.scene.destroyed}%</b>`, destroyedBar(values));
      else add(title, buttons(values.map(v => button(label(v), v === now[key], like(key, v)[0], NONE))));
    }
    // the runs these choices do not tell apart (other faults, other seeds): each by its number, its arguments when pointed at
    const alikes = runs.filter(r => r.source === chosen.source && alike(r) === GROUPS.length - 1);
    if (alikes.length > 1) add('OF THESE', buttons(alikes.map((r, i) => Object.assign(button(String(i + 1), r === chosen, r, ''), {title: r.command ?? r.file}))));
  }

  // a timeline's source (timeline.md), as the page names it: its class, its name, and what it is
  const DATA = {simulator: ['simulation', 'SIMULATION', 'a run of the simulator'],
                processes: ['emulation', 'EMULATION', 'a run of the real processes']};

  async function play(r) {
    chosen = r;
    drawChoices();
    try {
      load(await (await fetch(r.file)).text());
    } catch (err) { say(`${r.file}: ${err.message}`); }
  }

  function load(text) {
    p = Timeline.parse(text);
    c = new Timeline.Cursor(p);
    fell = {blow: -1, at: -Infinity};
    note.hidden = true;
    $('#what').textContent = p.run.title || `${p.N} NODES · ${p.G} STAGES × ${p.P} SHARDS`;
    $('#what').title = [`from: ${p.run.source}`, p.run.version, p.run.command].filter(Boolean).join('\n');
    // whose data it is, at the foot of the left column: a simulation's, or an emulation's
    const [is, name, what] = DATA[p.run.source] ?? ['', String(p.run.source ?? 'unknown').toUpperCase(), ''];
    $('#data').className = is;
    $('#data').hidden = new Set(runs.map(r => r.source)).size > 1;          // (it is one of the choices then)
    $('#data b').textContent = name;
    $('#data').title = [what, p.run.version, p.run.command].filter(Boolean).join('\n');
    drawSpeed();
    // what the request asks, and its answer a token a piece: the text when the run gives it (the answer is known
    // before the run: a fault changes when a token comes, never which), else a blank each; and of several requests, whose
    // tokens are of none in particular
    const prompt = p.run.prompt, words = p.requests > 1 ? undefined : prompt?.answer, answer = $('#answer');
    $('#prompt').textContent = prompt?.text?.slice(0, 400).replace(/\s+/g, ' ') ?? 'the run does not give its text';
    $('#prompt-tokens').textContent = prompt?.tokens ? `${prompt.tokens} TOKENS` : '';
    answer.textContent = '';
    for (let i = 0; i < (words?.length ?? p.total); i++) {
      const s = document.createElement('span');
      if (words) s.textContent = (i ? words[i] : words[i].trimStart()).replace(/\n\s*\n/g, '\n'); else s.className = 'blank';
      answer.append(s);
    }
    got = 0;
    // what this run did not say is said so, where it would be: its nodes' steps, what their storages hold
    $('#k-stage span').textContent = p.recorded.steps ? 'computing' : 'computing: ' + UNSAID;
    const at = Number(new URLSearchParams(location.hash.slice(1)).get('t'));
    // a run opens standing still, where the address says or else as its first request is made (its nodes are up by
    // then): PLAY plays it from there
    t = at > 0 ? Math.min(at, p.duration) : p.events.find(e => e.e === 'request')?.t ?? 0;
    playing = false;
    showPlaying();
  }

  function say(text) { note.textContent = text; note.hidden = false; }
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
  addEventListener('pointerup', () => { dragged = null; });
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
    if (e.key === 'ArrowRight') t = p.marks.find(m => m > t + 1e-6) ?? p.duration;
    if (e.key === 'ArrowLeft') t = [...p.marks].reverse().find(m => m < t - 1e-6) ?? 0;
  });

  // --- the state, on the right --------------------------------------------------------------------------------
  function text(id, s) { const el = $(id); if (el.textContent !== s) el.textContent = s; }
  const seconds = s => `${s < 100 ? s.toFixed(1) : s.toFixed(0)} s`, of2 = (n, all) => all ? `${n} / ${all}` : String(n);

  // the one state the request is in, beside the ring: a lamp, its word, and what goes with it
  function drawLamp() {
    const since = c.recovery().since, lamp = $('#lamp'), is = c.done ? 'answered' : since >= 0 ? 'recovering' : 'answering';
    lamp.hidden = !c.requested;
    lamp.className = is;
    text('#lamp b', is.toUpperCase());
    text('#lamp span', is === 'answered' ? `in ${seconds(c.doneAt - c.requestedAt)}`
      : is === 'recovering' ? `for ${seconds(c.t - since)}` : `token ${of2(c.tokens + 1, p.total)}`);
  }

  // the same moment in numbers, in the right column
  function drawState() {
    drawLamp();
    const since = !c.done && c.tokens ? c.t - c.tokenAt : 0, stands = c.stands(), {now, spent} = c.recovery();
    text('#c-tokens', of2(c.tokens, p.total));
    text('#c-pause', since ? seconds(since) : '–');
    text('#c-longest', c.tokens > 1 ? seconds(Math.max(c.longest, since)) : '–');
    text('#c-waits', !p.recorded.steps ? UNSAID : stands ? `stage ${String(stands.stage).padStart(2, '0')}` : '–');
    [...$('#parts').children].forEach((row, i) => {         // (with no steps said, none is seen to catch up)
      row.className = i === now ? 'now' : '';
      row.lastElementChild.textContent = i === 2 && !p.recorded.steps ? UNSAID : i === now || spent[i] > 0 ? seconds(spent[i]) : '–';
    });
    text('#c-nodes', of2(c.alive, p.N));
    text('#c-coming', String(c.alive - c.nReady));
    const copies = c.copies();
    text('#c-copies', copies ? String(Math.min(...copies)) : UNSAID);
    text('#c-stopped', String(c.stopped.reduce((sum, x) => sum + x, 0)));
    text('#c-cuts', String(c.cuts.size));
    for (const [id, a_second] of [['#at', 1], ['#wall', rate()]]) {             // the run's clock, and the one on the wall
      text(`${id} i`, a_second ? (c.t / a_second).toFixed(1) : '–');           // (at ×0 the wall's clock has no end)
      text(`${id} span`, a_second ? `/ ${(p.duration / a_second).toFixed(1)} s` : '/ – s');
    }
    text('#rate', `×${rate() < 10 ? Number(rate().toFixed(1)) : Math.round(rate())}`);
  }

  // the marks the ring has now: their lines of the legend are lit
  function drawLegend() {
    const moved = c.shard.some((q, n) => c.on[n] && q >= 0 && q !== p.home[n]), is = {
      'k-stage': c.computing.includes(1), 'k-coming': c.nReady < c.alive, 'k-gone': c.alive < p.N,
      'k-stopped': c.stopped.includes(1), 'k-cut': c.cuts.size > 0,
      'k-none': c.full && c.empty > 0, 'k-waits': c.stands() !== null, 'k-moved': moved, 'k-left': moved};
    for (const id in is) $(`#${id}`).classList.toggle('on', is[id]);
  }

  // a blow, said as it falls: it is there at once, stays, and fades where it is. That is for who watches, so it goes by the
  // clock on the wall, whatever the run's speed is
  let fell = {blow: -1, at: -Infinity};     // the last blow passed, and when it was, on the wall
  function drawBlow(wall) {
    const STAYS = 5, FADES = 0.8, i = p.blows.findLastIndex(b => b.t <= c.t), b = p.blows[i];
    if (i !== fell.blow) fell = {blow: i, at: i > fell.blow && c.t - b.t < Math.max(1, 0.2 * rate()) ? wall : -Infinity};
    const age = wall - fell.at;
    pop.hidden = age >= STAYS + FADES;
    if (pop.hidden) return;
    pop.style.opacity = Math.min(1, (STAYS + FADES - age) / FADES);
    text('#pop b', `−${b.n} ${b.n === 1 ? 'NODE' : 'NODES'}`);
    text('#pop span', (p.blows.length > 1 ? `blow ${i + 1} of ${p.blows.length}\n` : '') +
      `${Math.round(100 * b.n / p.N)}% of them, at ${b.t.toFixed(0)} s`);
  }

  function drawAnswer() {
    const pieces = $('#answer').children, n = Math.min(c.tokens, pieces.length);
    if (n === got) return;
    for (let i = Math.min(n, got); i < Math.max(n, got); i++) pieces[i].classList.toggle('got', i < n);
    got = n;
    const last = pieces[n - 1], box = $('#answer');
    box.scrollTop = last ? Math.max(0, last.offsetTop - box.offsetTop - box.clientHeight + last.offsetHeight * 1.6) : 0;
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
  axis.onpointerdown = e => { if (p) { axis.setPointerCapture(e.pointerId); t = axisTime(e); } };
  axis.onpointermove = e => { if (p) { axisHover = axisTime(e); if (e.buttons) t = axisHover; } };
  axis.onpointerleave = () => { axisHover = null; };

  // --- the figure's pointer: what a node is ---------------------------------------------------------------
  // numbers in ascending order, as text: those that follow each other as their first and last
  const ranges = xs => xs.reduce((out, x, i) => {
    if (i && x === xs[i - 1] + 1) out[out.length - 1][1] = x; else out.push([x, x]);
    return out;
  }, []).map(([a, b]) => a === b ? `${a}` : `${a} to ${b}`).join(', ');
  ring.onpointermove = e => {
    if (!p) return;
    const r = ring.getBoundingClientRect();
    hover = Figure.hit(e.clientX - r.left, e.clientY - r.top);
    const n = hover.node, line = (name, what) => `<b>${name}</b> ${what}`;
    if (n < 0 && hover.shard < 0) { tip.hidden = true; return; }
    if (n < 0) {
      const q = hover.shard, count = c.count[q], copies = c.copies();
      tip.innerHTML = [line('SHARD', `${q} · stage ${Math.floor(q / p.P)}`),
                       line('SERVED BY', count ? `${count} ${count === 1 ? 'node' : 'nodes'}` : 'no node'),
                       line('WEIGHTS STORED BY', copies ? `${copies[q]} ${copies[q] === 1 ? 'node' : 'nodes'}` : UNSAID)].join('<br>');
    } else {
      const q = c.shard[n], at = `shard ${q}, stage ${Math.floor(q / p.P)}`, pull = c.pull[n], has = c.has(n, q);
      const state = !c.on[n] ? (c.offAt[n] < 0 ? 'not started' : `its process ended at ${c.offAt[n].toFixed(1)} s`)
        : q < 0 ? 'starts'
        : c.ready[n] ? (c.computing[n] ? `computes step ${c.through[n] + 1} on ${at}` : `serves ${at}`)
        : pull && pull.shard === q ? `pulls the weights of ${at}: ${pull.done} of ${pull.of} parts`
        : `${has ? 'loads' : has === false ? 'is to pull' : 'gets'} the weights of ${at}`;
      const sides = [...c.cuts].filter(([, x]) => x.a.includes(n) || x.b.includes(n))
        .map(([id, x]) => `cut ${id}: ${x.oneway ? (x.a.includes(n) ? 'what it sends to' : 'what is sent to it by') : 'from'} ${(x.a.includes(n) ? x.b : x.a).length} others`);
      tip.innerHTML = [line('NODE', n), line('NOW', state + (c.stopped[n] ? ' (stopped for a while)' : '')),
                       ...(c.on[n] ? [line('STORES', p.recorded.stores ? (c.stored[n].length ? `shards ${ranges(c.stored[n])}` : 'no shard') : UNSAID)] : []),
                       ...sides.map(s => line('PATHS', s))].join('<br>');
    }
    tip.hidden = false;
    tip.style.left = `${Math.min(e.clientX - r.left + 14, r.width - 290)}px`;
    tip.style.top = `${e.clientY - r.top + 14}px`;
  };
  ring.onpointerleave = () => { hover = {node: -1, shard: -1}; tip.hidden = true; };

  // --- every frame --------------------------------------------------------------------------------------------
  let before = performance.now();
  function step(now) {
    const dt = Math.min(0.1, Math.max(0, (now - before) / 1000));
    before = now;
    if (!p) return;
    if (playing) {
      t += dt * rate();
      if (t >= p.duration) { t = p.duration; playing = false; showPlaying(); }
    }
    c.seek(t);
    const [w, h, dpr] = size(ring);
    Figure.draw(ring.getContext('2d'), w, h, dpr, p, c, {wall: now / 1000, speed: rate() || fitRate(), hover});
    drawState();
    drawBlow(now / 1000);
    drawLegend();
    drawAnswer();
    drawAxis();
  }
  requestAnimationFrame(function frame(now) { step(now); requestAnimationFrame(frame); });

  // --- the start: the timeline packed in the page (pack.py), or the runs this directory offers (site.py), or a
  // timeline dropped on the page ---------------------------------------------------------------------------
  addEventListener('dragover', e => e.preventDefault());
  addEventListener('drop', async e => {
    e.preventDefault();
    const f = e.dataTransfer.files[0];
    if (f) { $('#choices').textContent = ''; load(await f.text()); }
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
    play(runs.find(r => r.file === want) || [...runs].sort((a, b) => prefer(b) - prefer(a) || b.nodes - a.nodes
      || (b.scene?.destroyed ?? 0) - (a.scene?.destroyed ?? 0) || (a.scene?.blows ?? 0) - (b.scene?.blows ?? 0))[0]);
  }).catch(() => say('No runs.json beside the page (it is opened as a file, not served). Drop a timeline on the page.'));
})();
