'use strict';
// The page put together. It has the runs there are, what is chosen and the run shown for it, reads that run's timeline, and every
// frame makes the moment's view (view.js) and gives it to each part to draw: the figure, what is told of the request,
// the numbers, the card, the time axis, the clock. No part reads another's state; what they share is the view.
//
// The address is the shot: #run=<a timeline's file>&t=<where it opens>&to=<where it stops of itself>&x=<its speed>
// &play=1 (it plays at once) &view=film (the figure with the request and the axis, and nothing to choose). The page
// writes its own as it is changed, so an address copied is what is on the screen.
(() => {
  const {$} = Dom, ring = $('#ring'), note = $('#note');
  const NOTHING = {node: -1, shard: -1};
  let runs = [];                            // the runs there are
  let want = null, shown = null;            // what is chosen, a value a choice, and the run shown for it: {run, lacks}
                                            // (catalog.js: the run of it, or the nearest there is)
  let p = null, c = null;                   // its timeline prepared, and the run at the clock's time
  let pointer = null;                       // where the pointer is on the figure: [x, y]
  let pinned = NOTHING;                     // the node or the shard that was pressed, and is held
  const address = new URLSearchParams(location.hash.slice(1));
  let opens = {t: Number(address.get('t')), to: Number(address.get('to')), play: address.get('play') === '1',
               x: address.has('x') ? Number(address.get('x')) : undefined};       // of the first run, once
  document.body.classList.toggle('film', address.get('view') === 'film');

  // the page's address, of what is on it now
  function write() {
    if (!shown?.run.file || typeof history === 'undefined') return;
    const a = new URLSearchParams({run: shown.run.file, t: Clock.t.toFixed(1)});
    if (Clock.to < Infinity) a.set('to', String(Clock.to));
    if (!Clock.fit) a.set('x', String(Number(Clock.rate().toFixed(2))));
    if (document.body.classList.contains('film')) a.set('view', 'film');
    history.replaceState(null, '', `#${a}`);
  }
  Clock.changed = write;

  // --- which run -----------------------------------------------------------------------------------------------
  const choices = () => Choices.draw(runs, want, shown, take, pick);
  // an option is taken: what is chosen is another thing, and the run shown for it may be another
  function take(key, value) {
    want = Catalog.take(want, key, value);
    const next = Catalog.show(runs, want, shown.run);
    if (next.run === shown.run) { shown = next; choices(); } else play(next.run);
  }
  // one of the runs that the choices do not tell apart is chosen itself
  function pick(run) {
    if (run === shown.run) return;
    want = Catalog.wantOf(run, want.fault);
    play(run);
  }

  // Shows run r, whose timeline `read` gives. Until it is here the one before stands back; whichever was chosen last is
  // shown, however long another takes to come. With nothing chosen yet, what that run is of is what is chosen.
  async function show(r, read) {
    want ??= Catalog.wantOf(r);
    shown = runs.includes(r) ? Catalog.show(runs, want, r) : {run: r, lacks: []};
    if (runs.includes(r)) choices();
    document.body.classList.add('loading');
    try {
      const text = await read();
      if (shown.run === r) load(text);
    } catch (err) {
      if (shown.run === r) say(`${r.file}: ${err.message}`);
    }
    if (shown.run === r) document.body.classList.remove('loading');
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
    // a timeline that is not of the runs there are (packed in the page, or dropped on it) is the one run there is:
    // the choices are there all the same, with what it is of
    if (!runs.includes(shown?.run)) { runs = [p.run]; want = Catalog.wantOf(p.run); shown = Catalog.show(runs, want); }
    choices();
    note.hidden = true;
    document.body.classList.remove('no-run');
    $('#what').textContent = p.run.title || `${p.N} NODES · ${p.G} STAGES × ${p.P} SHARDS`;
    $('#what').title = [`from: ${p.run.source}`, p.run.version, p.run.command].filter(Boolean).join('\n');
    pin(NOTHING);
    Telling.run();
    Axis.run(p);
    Clock.run(p, opens);
    opens = {};
    drawn = null;
    write();
  }

  // in place of a run
  function say(text) {
    p = c = null;
    $('#what').textContent = '';
    note.textContent = text;
    note.hidden = false;
    document.body.classList.add('no-run');
  }

  // --- what is looked at, on the figure ------------------------------------------------------------------------
  const on = () => {
    if (!p || !pointer) return NOTHING;
    return Figure.hit(ring.clientWidth, ring.clientHeight, p, ...pointer);
  };
  function pin(what) {
    pinned = what;
    if (p) Card.hold(p, what);
    drawn = null;
  }
  ring.onpointermove = e => { const r = ring.getBoundingClientRect(); pointer = [e.clientX - r.left, e.clientY - r.top]; };
  ring.onpointerleave = () => { pointer = null; };
  // pressed: what is under the pointer is held; pressed again, or nothing pressed, it is let go
  ring.onclick = () => { const what = on(); pin(what.node === pinned.node && what.shard === pinned.shard ? NOTHING : what); };
  $('#card-close').onclick = () => pin(NOTHING);

  // --- every frame: drawn when what it shows is not what the frame before showed. A run that stands, with nothing
  // pointed at anew, is drawn once ---------------------------------------------------------------------------------
  let before = performance.now();
  let drawn = null;                         // what the last frame drawn was of (shows())
  const shows = () => [Clock.t, Clock.playing, Clock.rate(), pointer, pinned.node, pinned.shard, Axis.shows, ring.clientWidth,
                       ring.clientHeight, devicePixelRatio, visualViewport?.scale].join(' ');
  // draws the moment at the clock's time; played: the seconds on the wall that the run played since the frame before
  function draw(played) {
    c.seek(Clock.t);
    const [w, h, dpr] = Dom.size(ring);
    const view = View.of(p, c, {dt: played, speed: Clock.rate()}, {hover: on(), pinned});
    Figure.draw(ring.getContext('2d'), w, h, dpr, view);
    Card.point(view, pointer, w, h);
    Telling.draw(view);
    Numbers.draw(view);
    Card.draw(view);
    Axis.draw(view);
    Clock.draw(view);
    drawn = shows();
  }
  function step(now) {
    const dt = Math.min(0.1, Math.max(0, (now - before) / 1000));
    before = now;
    if (!p) return;
    const playing = Clock.playing, played = Clock.tick(dt);
    if (!playing && shows() === drawn) return;
    draw(played);
  }
  requestAnimationFrame(function frame(now) { step(now); requestAnimationFrame(frame); });
  // For whoever films the page a frame at a time: the moment t of the run that plays, drawn as `dt` seconds on the
  // wall after the frame before. Returns the run's length, or undefined while none is there
  globalThis.Playback = {frame(t, dt) { if (!p) return undefined; Clock.seek(t); Clock.tick(0); draw(dt); return p.duration; }};

  // --- the start: the timeline packed in the page (pack.py), or the runs this directory offers (site.py), or a
  // timeline dropped on the page ---------------------------------------------------------------------------
  addEventListener('dragover', e => e.preventDefault());
  addEventListener('drop', e => {
    e.preventDefault();
    const f = e.dataTransfer.files[0];
    if (!f) return;
    runs = []; want = null;                 // it is the one run now
    show({file: f.name}, () => textOf(f.stream(), f.name));
  });
  const packed = document.getElementById('packed');
  if (packed) {
    load(packed.textContent);
    step(performance.now());        // drawn at once: the page is whole as soon as it is read
    return;
  }
  fetch('runs.json').then(r => r.json()).then(list => {
    runs = list.runs;
    if (!runs.length) return say('This directory offers no timeline. Drop one on the page.');
    play(runs.find(r => r.file === address.get('run')) ?? Catalog.first(runs));
  }).catch(() => say('No runs.json beside the page (it is opened as a file, not served). Drop a timeline on the page.'));
})();
