'use strict';
// The clock that plays a run: its time, whether it plays, and at what speed; PLAY, the speed's bar, the keys, and the
// two times said (the run's own, and the one on the wall at this speed). The other parts read the time here and move
// it through here.
const Clock = (() => {
  const {$, text} = Dom;
  let p = null;                             // the run it plays (a timeline prepared)
  let t = 0, playing = false, speed = 1, fit = true;
  let moved = false;                        // the time was moved by hand since the last frame
  let to = Infinity;                        // where it stops of itself, before the run's end
  let changed = () => {};                   // told when it stands somewhere else, or plays at another speed

  const TURN = 0.5;                         // s, a token's way round the ring at the speed that fits a run, whatever run
  const fitRate = () => p ? Math.max(1, p.usual ? p.usual / TURN : p.duration / 15) : 1;     // or 15 s, with no two tokens
  const rate = () => fit ? fitRate() : speed;
  const end = () => Math.min(p.duration, to);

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
    name.onclick = () => setSpeed(v);
    return {v, point, name};
  });
  const fitPoint = mark('span', 'point fit'), fitName = mark('button', 'over'), speedKnob = mark('span', 'knob');
  fitName.textContent = 'FIT';
  fitName.title = 'a token goes round the ring in half a second';
  fitName.onclick = () => setSpeed(null);

  // another speed: so many of the run's seconds a second; null: the one that fits the run
  function speedTo(x) {
    fit = x === null;
    if (!fit) speed = x;
    drawSpeed();
  }
  function setSpeed(x) { speedTo(x); changed(); }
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
  let dragged = null;                       // the speed's bar while it is dragged: where it is on the page
  function slideSpeed(e) {
    if (!dragged) return;
    const at = Math.max(0, Math.min(100, 100 * (e.clientX - dragged.left) / dragged.width));
    const stop = [{fit: true, at: along(fitRate())}, ...STOPS.map(v => ({v, at: along(v)}))]
      .filter(x => Math.abs(x.at - at) < SNAP).sort((a, b) => Math.abs(a.at - at) - Math.abs(b.at - at))[0];
    speedTo(stop?.fit ? null : stop ? stop.v : most() * at / 100);
  }
  speeds.onpointerdown = e => {
    if (e.target.tagName === 'BUTTON') return;
    const r = speeds.getBoundingClientRect();
    dragged = {left: r.left, width: r.width};
    slideSpeed(e);
  };
  addEventListener('pointermove', slideSpeed);
  for (const ends of ['pointerup', 'pointercancel']) addEventListener(ends, () => { if (dragged) changed(); dragged = null; });
  drawSpeed();

  function showPlaying() {
    $('#play').classList.toggle('playing', playing);
    $('#play span').textContent = playing ? 'PAUSE' : 'PLAY';
  }
  function toggle() {
    if (!p) return;
    if (!playing && t >= end()) {           // from where it stopped of itself it goes on to the run's end; from there, again
      if (to < p.duration) to = Infinity; else t = 0;
    }
    playing = !playing;
    showPlaying();
    changed();
  }
  $('#play').onclick = toggle;
  addEventListener('keydown', e => {
    if (!p) return;
    if (e.key === ' ') { toggle(); e.preventDefault(); }
    if (e.key === 'ArrowRight') seek(p.marks.find(m => m > t + 1e-6) ?? p.duration);
    if (e.key === 'ArrowLeft') seek([...p.marks].reverse().find(m => m < t - 1e-6) ?? 0);
  });

  // Plays another run. It opens standing still, where `opens` says or else as its first request is made (its nodes
  // are up by then), until PLAY. opens: {t, to: where it stops of itself, x: its speed, play: it plays at once}, each
  // there or not
  function run(prepared, opens = {}) {
    p = prepared;
    t = opens.t > 0 ? Math.min(opens.t, p.duration) : p.events.find(e => e.e === 'request')?.t ?? 0;
    to = opens.to > t ? opens.to : Infinity;
    if (opens.x !== undefined) { fit = false; speed = opens.x; }
    playing = Boolean(opens.play);
    moved = true;
    drawSpeed();
    showPlaying();
  }

  // the time moved by hand
  function seek(time) { t = Math.max(0, Math.min(p.duration, time)); moved = true; }

  // A frame: the time goes on by dt seconds on the wall, while it plays. Returns how many of them the run played (0:
  // it stands, or its time was moved by hand since the frame before)
  function tick(dt) {
    const plays = playing && !moved;
    moved = false;
    if (playing) {
      t += dt * rate();
      if (t >= end()) { t = end(); playing = false; showPlaying(); changed(); }
    }
    return plays && rate() ? dt : 0;
  }

  // the run's clock, and the one on the wall
  function draw(view) {
    for (const [id, aSecond] of [['#at', 1], ['#wall', rate()]]) {
      text(`${id} i`, aSecond ? (view.t / aSecond).toFixed(1) : '–');          // (at ×0 the wall's clock has no end)
      text(`${id} span`, aSecond ? `/ ${(p.duration / aSecond).toFixed(1)} s` : '/ – s');
    }
    text('#rate', `×${rate() < 10 ? Number(rate().toFixed(1)) : Math.round(rate())}`);
  }

  return {run, seek, tick, draw, rate, fitRate,
          get t() { return t; }, get playing() { return playing; }, get fit() { return fit; },
          get to() { return to; }, set changed(f) { changed = f; }};
})();
