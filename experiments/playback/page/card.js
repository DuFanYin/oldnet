'use strict';
// One node, or one shard, looked at alone. What the pointer is on is said beside it, as it is now (the tip). What is
// pressed is held, and the right column is its card in place of the numbers: the same lines; its own part of the
// run's whole time as a strip (of a node: when its process ran, its stay on each shard with its weights, its steps;
// of a shard: how many nodes served it and how many were getting its weights), with the clock on it; and of a node
// the last things it said, up to the clock's time.
const Card = (() => {
  const {$, text, make} = Dom, {count, ranges} = Words;
  const tip = $('#tip'), strip = $('#life');
  const UNSAID = 'this run did not say';
  let held = null;                          // what the card is of: {p, node, shard, life or served (timeline.js)}
  let listed = null;                        // how many of the node's events the list was written up to

  // what is said of node n, or of shard q, at the view's moment: [[name, what]]
  function lines(view, {node: n, shard: q}) {
    const {p, c} = view;
    if (n < 0) {
      const served = c.count[q], copies = c.copies(), on = nodes => nodes.length ? ranges(nodes) : 'none';
      const there = c.rooms[q].filter(m => m >= 0 && c.on[m]);
      return [['SHARD', `${q} · stage ${Math.floor(q / p.P)}`],
              ['SERVED BY', served ? count(served, 'node') : 'no node'],
              ['NODES THERE', on(there.filter(m => c.ready[m]).sort((a, b) => a - b))],
              ['GETTING ITS WEIGHTS', on(there.filter(m => !c.ready[m]).sort((a, b) => a - b))],
              ['WEIGHTS STORED BY', copies ? count(copies[q], 'node') : UNSAID]];
    }
    const sides = [...c.cuts].filter(([, x]) => x.a.includes(n) || x.b.includes(n)).map(([id, x]) =>
      `cut ${id}: ${x.oneway ? (x.a.includes(n) ? 'what it sends to' : 'what is sent to it by') : 'from'} ${(x.a.includes(n) ? x.b : x.a).length} others`);
    const hurt = Words.hurt(view, n);
    return [['NODE', `${n} · started on shard ${p.home[n]}`], ['NOW', Words.doing(view, n)],
            ...(hurt ? [['DAMAGED', hurt]] : []),
            ...(c.on[n] ? [['STORES', p.recorded.stores ? (c.stored[n].length ? `shards ${ranges(c.stored[n])}` : 'no shard') : UNSAID]] : []),
            ...sides.map(s => ['PATHS', s])];
  }

  // beside the pointer, at [x, y] of the figure of w by h: what it is on; nothing when it is on nothing
  function point(view, pointer, w, h) {
    const on = view.hover;
    tip.hidden = on.node < 0 && on.shard < 0;
    if (tip.hidden) return;
    const html = lines(view, on).filter(([name]) => name !== 'NODES THERE' && name !== 'GETTING ITS WEIGHTS')
      .map(([name, what]) => `<b>${name}</b> ${what}`).join('<br>');
    if (tip.innerHTML !== html) tip.innerHTML = html;
    tip.style.left = `${Math.min(pointer[0] + 14, w - tip.offsetWidth - 4)}px`;
    tip.style.top = `${Math.min(pointer[1] + 14, h - tip.offsetHeight - 4)}px`;
  }

  // the strip: the run's whole time from left to right
  const LEFT = 52, ROW = 15;
  function life(view) {
    const [w, h, dpr] = Dom.size(strip), ctx = strip.getContext('2d'), k = Dom.colors(), {p, t} = view;
    const x = time => LEFT + (w - LEFT - 2) * time / Math.max(p.duration, 1e-9);
    const span = (row, from, to, color, alpha = 1, deep = 7) => {
      ctx.globalAlpha = alpha; ctx.fillStyle = color;
      ctx.fillRect(x(from), 4 + row * ROW + (7 - deep) / 2, Math.max(1, x(to) - x(from)), deep);
      ctx.globalAlpha = 1;
    };
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    ctx.font = `9px ${k.face}`; ctx.textBaseline = 'middle'; ctx.textAlign = 'left';
    const names = held.life ? ['RUNS', 'WEIGHTS', 'STEPS'] : ['SERVED', 'COMING'];
    names.forEach((name, row) => { ctx.fillStyle = k.dim; ctx.fillText(name, 0, 8 + row * ROW); span(row, 0, p.duration, k.line, 1, 1); });
    if (held.life) {
      const {runs, stops, stays, steps} = held.life;
      for (const [from, to] of runs) span(0, from, to, k.lit, 0.55);
      for (const [from, to] of stops) span(0, from, to, k.ground, 0.7, 3);
      // a stay on a shard: thin while its weights are got, full once they are loaded; a gap where it went to another
      for (const stay of stays) {
        span(1, stay.from, stay.ready ?? stay.to, k.lit, 0.4, 3);
        if (stay.ready !== null) span(1, stay.ready, stay.to, k.lit, 0.55);
        span(1, stay.from, stay.from, k.ground);
      }
      ctx.globalAlpha = 0.7; ctx.fillStyle = k.mint;
      for (const at of steps) ctx.fillRect(x(at), 4 + 2 * ROW, 1, 7);
      ctx.globalAlpha = 1;
    } else {
      // as deep as there are nodes, of the most there were
      const most = Math.max(1, ...held.served.map(([, served, coming]) => Math.max(served, coming)));
      held.served.forEach(([from, served, coming], i) => {
        const to = held.served[i + 1]?.[0] ?? p.duration;
        if (served) span(0, from, to, k.lit, 0.55, Math.max(1.5, 9 * served / most)); else span(0, from, to, k.rose, 0.9, 9);
        if (coming) span(1, from, to, k.lit, 0.4, Math.max(1.5, 9 * coming / most));
      });
    }
    ctx.fillStyle = k.text; ctx.fillRect(x(t) - 0.5, 0, 1, names.length * ROW + 2);
  }

  // a node's last events up to the clock's time, the latest first
  function events(view) {
    const all = held.life.events;
    let n = 0;
    while (n < all.length && all[n].t <= view.t) n++;       // (a node has some thousands at the most)
    if (n === listed) return;
    listed = n;
    $('#card-events').replaceChildren(...all.slice(Math.max(0, n - 8), n).reverse().map(e =>
      make('li', {}, make('b', {textContent: `${e.t.toFixed(1)} s`}), ` ${Words.event(e)}`)));
  }

  // holds what was pressed, or nothing ({node: -1, shard: -1}): of run p
  function hold(p, {node, shard}) {
    held = node < 0 && shard < 0 ? null
      : {p, node, shard, ...(node >= 0 ? {life: Timeline.life(p, node)} : {served: Timeline.served(p, shard)})};
    listed = null;
    $('#state').classList.toggle('held', Boolean(held));
    $('#card-events').textContent = '';
  }

  function draw(view) {
    if (!held || held.p !== view.p) return;
    text('#card-name', held.node >= 0 ? `NODE ${held.node}` : `SHARD ${held.shard}`);
    const html = lines(view, held).slice(1).map(([name, what]) => `<div><dt>${name}</dt><dd>${what}</dd></div>`).join('');
    if ($('#card-lines').innerHTML !== html) $('#card-lines').innerHTML = html;
    life(view);
    if (held.life) events(view);
  }

  return {point, hold, draw};
})();
