'use strict';
// The time axis: the run's whole time as one line. Over it a bar as each token comes, a beat; under it, hanging from
// it, how many shards have no node; and under that each recovery as a band, a color a part (rose: shards have no
// node and no node is on its way; grey: nodes get weights; green: they catch up), with a line from where the request
// stood longest to where the run's bound says it may stand at the most. On it, what was done to the run: the blows,
// and the other faults by name. A blow stops the beat and opens the hole; what the clock has passed is bright and the
// rest dim. The line is pressed and dragged to move the clock.
const Axis = (() => {
  const {$} = Dom, axis = $('#axis');
  let p = null, hover = null;               // the run; the time the pointer is at (null: not on the axis)

  const LEFT = 104, RIGHT = 24;             // px: the sides
  const LINE = 42, BEAT = 16, HOLE = 20;    // px: the line, and what is over and under it
  const BAND = 70, BOUND = 81;              // px: the recoveries, and the longest each may stand
  const X = (time, w) => LEFT + (w - LEFT - RIGHT) * time / Math.max(p.duration, 1e-9);

  function run(prepared) { p = prepared; hover = null; }

  function draw(view) {
    const [w, h, dpr] = Dom.size(axis), ctx = axis.getContext('2d'), k = Dom.colors(), t = view.t;
    const x = time => X(time, w), now = x(t), end = w - RIGHT;
    const bar = (x0, y, bw, bh, r = Math.min(bw, bh) / 2) => { ctx.beginPath(); ctx.roundRect(x0, y, bw, bh, r); ctx.fill(); };
    const label = (at, y, s, fill, ink) => {            // a time on a small plate, kept within the axis
      const wide = ctx.measureText(s).width + 14, x0 = Math.min(Math.max(at - wide / 2, LEFT - 20), w - wide);
      ctx.fillStyle = fill; bar(x0, y - 8, wide, 16, 3);
      ctx.fillStyle = ink; ctx.textAlign = 'center'; ctx.fillText(s, x0 + wide / 2, y + 0.5);
    };
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    ctx.textBaseline = 'middle'; ctx.font = `10px ${k.face}`; ctx.textAlign = 'left'; ctx.fillStyle = k.dim;
    ctx.fillText('TOKENS', 0, LINE - BEAT / 2 - 4);
    ctx.fillText('SHARDS EMPTY', 0, LINE + HOLE / 2);
    ctx.fillText('RECOVERY', 0, BAND + 3);

    const space = p.tokens.length > 1 ? (x(p.usual) - LEFT) : 20, thick = Math.max(1, Math.min(3, space * 0.35));
    const hole = n => LINE + 1 + (n ? Math.max(1.5, HOLE * n / p.emptyMost) : 0);
    const paused = p.pauses.map(([a, b]) => [x(a), x(b)]);
    const parts = [k.rose, k.dim, k.mint];
    const story = () => {
      // the hole: as deep as there are shards with no node
      if (p.empty.length) {
        const path = close => {
          let last = 0;
          ctx.beginPath(); ctx.moveTo(x(p.empty[0][0]), hole(0));
          for (const [time, n] of p.empty) { ctx.lineTo(x(time), hole(last)); ctx.lineTo(x(time), hole(n)); last = n; }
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
      for (const time of p.tokens) bar(x(time) - thick / 2, LINE - 5 - BEAT, thick, BEAT);
      // the recoveries: each part from when it began to when the next did (to the run's end, of one that did not end)
      for (const r of p.run.recoveries ?? []) {
        r.forEach(([since, part], i) => {
          if (part < 0) return;
          const x0 = x(since), x1 = x(r[i + 1]?.[0] ?? p.duration);
          ctx.fillStyle = parts[part]; ctx.fillRect(x0, BAND, Math.max(1, x1 - x0), 6);
        });
      }
    };
    for (const [from, to, alpha] of [[0, now, 1], [now, w, 0.32]]) {
      ctx.save();
      ctx.beginPath(); ctx.rect(from, 0, to - from, h); ctx.clip();
      ctx.globalAlpha = alpha; story();
      ctx.restore();
    }

    // of each recovery the stall that stood longest: how long it stood, bright, on a line as long as it may at the
    // most, which ends in a mark, or at the axis's end when the run is over before that
    ctx.font = `9px ${k.face}`;
    for (const b of p.bounds) {
      if (!b) continue;
      const x0 = x(b.since), x1 = x(b.until), within = b.since + b.limit <= p.duration, x2 = within ? x(b.since + b.limit) : end;
      const s = `AT MOST ${b.limit.toFixed(0)} s`;
      ctx.fillStyle = k.faint; ctx.fillRect(x0, BOUND, x2 - x0, 1);
      if (within) ctx.fillRect(x2 - 0.5, BOUND - 3, 1, 7);
      ctx.fillStyle = k.text; ctx.fillRect(x0, BOUND - 0.5, Math.max(1, x1 - x0), 2);
      const wide = ctx.measureText(s).width, right = within && x2 + 6 + wide <= w;
      ctx.fillStyle = k.faint; ctx.textAlign = right ? 'left' : 'right';
      ctx.fillText(s, right ? x2 + 6 : x0 - 6, BOUND + 1);
    }

    // how long each pause was, in its middle
    ctx.textAlign = 'center';
    p.pauses.forEach(([a, b], i) => {
      const s = `${(b - a).toFixed(0)} s`, [x0, x1] = paused[i];
      ctx.font = `15px ${k.face}`;
      if (x1 - x0 < ctx.measureText(s).width + 16) return;
      ctx.fillStyle = t >= a ? k.text : k.faint; ctx.fillText(s, (x0 + x1) / 2, LINE - BEAT / 2 - 5);
    });
    // what was done to the run: a blow on a rose plate with how many nodes; another fault by its name, where there
    // is room for the name after the one before
    ctx.font = `10px ${k.face}`;
    let room = 0;                           // up to where the plates go
    const done = [...p.blows.map(b => ({t: b.t, s: `−${b.n}`, blow: true})),
                  ...p.acts.map(a => ({t: a.t, s: a.n > 1 ? `${a.what} ×${a.n}` : a.what}))].sort((a, b) => a.t - b.t);
    for (const d of done) {
      const at = x(d.t), wide = ctx.measureText(d.s).width + 12, color = d.blow ? k.rose : k.dim;
      const shade = ctx.createLinearGradient(0, 12, 0, LINE);
      shade.addColorStop(0, color); shade.addColorStop(1, `color-mix(in srgb, ${color} 25%, transparent)`);
      ctx.globalAlpha = d.t <= t ? 1 : 0.6;
      ctx.fillStyle = shade; ctx.fillRect(at - 0.75, 12, 1.5, LINE - 12);
      if (d.blow || at >= room) {
        ctx.fillStyle = color; bar(at - 0.75, 3, wide, 15, 2);
        ctx.fillStyle = k.ground; ctx.textAlign = 'left'; ctx.fillText(d.s, at + 5, 11);
        room = at + wide + 4;
      }
      ctx.globalAlpha = 1;
    }
    // the seconds
    const step = [1, 2, 5, 10, 20, 30, 60, 120, 300, 600, 1800, 3600].find(s => p.duration / s <= 9) || 7200;
    ctx.textAlign = 'center'; ctx.fillStyle = k.faint;
    for (let s = 0; s <= p.duration; s += step) ctx.fillText(`${s}`, x(s), h - 6);

    // the clock's place, and the pointer's
    if (hover !== null) {
      ctx.fillStyle = k.dim; ctx.fillRect(x(hover) - 0.5, 20, 1, BOUND - 16);
      label(x(hover), h - 6, `${hover.toFixed(1)} s`, k.strong, k.text);
    }
    ctx.fillStyle = k.text; ctx.fillRect(now - 0.75, 20, 1.5, BOUND - 16);
    ctx.shadowColor = k.lit; ctx.shadowBlur = 10;
    ctx.beginPath(); ctx.arc(now, LINE, 5, 0, 2 * Math.PI); ctx.fill();
    ctx.shadowBlur = 0;
  }

  const timeAt = e => {
    const r = axis.getBoundingClientRect();
    return Math.min(p.duration, Math.max(0, p.duration * (e.clientX - r.left - LEFT) / (r.width - LEFT - RIGHT)));
  };
  axis.onpointerdown = e => { if (p) { axis.setPointerCapture(e.pointerId); Clock.seek(timeAt(e)); } };
  axis.onpointermove = e => { if (p) { hover = timeAt(e); if (e.buttons) Clock.seek(hover); } };
  axis.onpointerleave = () => { hover = null; };

  return {run, draw, get hover() { return hover; }, get shows() { return `${hover} ${axis.clientWidth} ${axis.clientHeight}`; }};
})();
