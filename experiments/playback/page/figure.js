'use strict';
// The figure. Every mark in it is a node, and a node looks the same wherever it is drawn. What it shows of a node is three
// things that do not depend on each other, each in a way of its own:
//   its process   a filled mark: it runs; dark: it does not; a broken edge: it is stopped for a while
//   its weights   grey; in a grey frame while it gets them, as much of it as its storage has, and brighter once loaded
//   its steps     green, and nothing else is green: it is at a step, paler the longer the step waits for a sum; in a green
//                 frame, as much of it as it has of the steps its stage is through: it catches up
// Rose is what is lacking: a shard that no node serves, only its edge once one is on its way or catches up for the
// request that waits for it; the stage where the request is stalled; the broken frame of a node whose path is cut; and
// the whole frame of one the run damaged (its KV caches, its compute side, its logs), until its process starts again.
// Which of these a node is at a moment is the view's to say (view.js: its kind), and the figure draws the kind.
//
// What lights does so at once, and what goes out fades for one short time, the same for every mark; only a process that
// ends is dark at once. That is while the run plays. While it stands, or the clock is moved by hand, the figure is the
// state at that moment and nothing else. Nothing in it moves but by the run's events.
//
// A node is drawn twice, in two rings. In the outer one it is in its place, which never changes: beside those that
// started on the same shard. In the inner one it is in the shard it serves now: a cell is a shard, with room for as
// many nodes as it started with, so what a shard has left is there to count; the room of one that went to serve another
// shard is only its outline, and a line joins that node's two marks. The circle inside them is lit while a token is
// chosen: that takes a part of every shard, whichever stage it is of.
//
// A stage is a sector of both rings, and the stages go round clockwise from the right, as a token does (the last
// stage's token is the first stage's next input). The requester is outside the rings where they close: its prompt goes
// into the first stage, the last stage gives it each token.
const Figure = (() => {

  const TAU = Math.PI * 2, K = View.KIND;
  const LACKS = 0.1, STORED = 0.32, REST = 0.55;      // how bright a node's weights are: not there, in its storage, loaded
  const WAITS = 0.4;                        // how green a node is whose step has waited for long
  const FADES = 0.15;                       // s on the wall: how long what goes out fades
  const EDGE = 25;                          // px, over the ring and under it, for the stages' numbers
  const REQUESTER = {w: 112, h: 56, of: 300, apart: 110};         // px, its box beside a ring of that radius (it goes with the
                                            // ring), and how far from the ring at most
  const BESIDE = 202;                       // px, on each side of the ring: the requester is on the right

  // where everything is, in a figure of w by h of run p: worked out when one of the three is another
  let laid = null;
  function geometry(w, h, p) {
    if (laid?.w === w && laid.h === h && laid.p === p) return laid;
    const r1 = Math.max(60, Math.min(h / 2 - EDGE, w / 2 - (w > 600 ? BESIDE : 40))), r0 = r1 * 0.678;      // the nodes' places
    const s1 = r1 * 0.644, s0 = r1 * 0.33;                                                     // the shards they serve
    const sector = TAU / p.G, gap = sector * 0.07;
    const cols = Math.ceil(Math.sqrt(p.P)), rows = Math.ceil(p.P / cols);
    const g = {w, h, p, cx: w / 2, cy: h / 2, r0, r1, s0, s1, sector, gap, cols, rows};
    g.start = stage => stage * sector + gap / 2;
    g.middle = stage => (stage + 0.5) * sector;
    // a box of a sector: row `row` of `rows` between two radii, and `col` of `cols` across: its radii and its angles
    const box = (stage, from, to, row, rows, col, cols) => {
      const deep = (to - from) / rows, apart = Math.min(3, deep * 0.22), inner = from + row * deep + apart / 2;
      const outer = inner + deep - apart, mid = (inner + outer) / 2, a = g.start(stage) + 3 / mid;
      const wide = (sector - gap - 6 / mid) / cols, half = 0.8 / mid;
      return [inner, outer, a + col * wide + half, a + (col + 1) * wide - half];
    };
    const nodes = Array.from({length: p.N}, (_, n) => {
      const q = p.home[n];
      return box(Math.floor(q / p.P), r0, r1, q % p.P, p.P, p.place[n], p.housed[q].length);
    });
    const shards = Array.from({length: p.S}, (_, q) =>
      box(Math.floor(q / p.P), s0, s1, Math.floor(q % p.P / cols), rows, q % p.P % cols, cols));
    g.node = n => nodes[n];
    g.shard = q => shards[q];
    g.centre = ([inner, outer, a0, a1]) => {
      const r = (inner + outer) / 2, a = (a0 + a1) / 2;
      return [g.cx + r * Math.cos(a), g.cy + r * Math.sin(a)];
    };
    g.room = ([inner, outer, a0, a1], i, rooms) => {             // the i-th node's in a shard's cell, from outside
      const deep = (outer - inner) / rooms, apart = Math.min(1, deep * 0.25);
      return [outer - (i + 1) * deep + apart / 2, outer - i * deep - apart / 2, a0, a1];
    };
    g.path = (ctx, [inner, outer, a0, a1], part = 1) => {        // part: how much of it, from its first edge
      const a = a0 + (a1 - a0) * part;
      ctx.beginPath(); ctx.arc(g.cx, g.cy, outer, a0, a); ctx.arc(g.cx, g.cy, inner, a, a0, true); ctx.closePath();
    };
    return laid = g;
  }

  function arrow(ctx, [x0, y0], [x1, y1], color, alpha) {
    const long = Math.hypot(x1 - x0, y1 - y0), ux = (x1 - x0) / long, uy = (y1 - y0) / long, bx = x1 - 7 * ux, by = y1 - 7 * uy;
    ctx.globalAlpha = alpha; ctx.strokeStyle = ctx.fillStyle = color;
    ctx.beginPath(); ctx.moveTo(x0, y0); ctx.lineTo(bx, by); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(bx - 4 * uy, by + 4 * ux); ctx.lineTo(bx + 4 * uy, by - 4 * ux); ctx.closePath(); ctx.fill();
    ctx.globalAlpha = 1;
  }

  // How bright each mark is, and was in the frame before while the run plays: {p, grey and green: by node, stage, token}
  let shown = null;
  function light(view) {
    const {p, c, kind} = view, {N, G, P} = p, {r, front} = view.request ?? {};
    if (!view.dt || shown?.p !== p) {
      shown = {p, grey: new Float32Array(N), green: new Float32Array(N), stage: new Float32Array(G), token: 0};
    }
    const fade = (was, is) => Math.max(is, was - view.dt / FADES);
    const working = new Uint8Array(G);
    for (let n = 0; n < N; n++) {
      if (kind[n] <= K.gone) { shown.grey[n] = shown.green[n] = 0; continue; }
      // at a step; or through one since the frame before, which is over already and still to be seen
      const works = kind[n] === K.works || kind[n] === K.waits || view.flash[n];
      shown.grey[n] = fade(shown.grey[n], c.ready[n] ? REST : 0);
      shown.green[n] = fade(shown.green[n], kind[n] === K.catches ? 1 : works ? 1 - (1 - WAITS) * view.waited[n] : 0);
      if (works) working[Math.floor(c.shard[n] / P)] = 1;
    }
    for (let g = 0; g < G; g++) shown.stage[g] = fade(shown.stage[g], working[g]);
    shown.token = fade(shown.token, front?.choosing || (r && r.tokenAt > view.t - view.dt * view.speed) ? 1 : 0);
    return shown;
  }

  // draws the moment `view` (view.js) on a canvas of w by h, dpr of its pixels to one of the page's
  function draw(ctx, w, h, dpr, view) {
    const {p, c, kind, lacks, cut} = view, k = Dom.colors(), g = geometry(w, h, p), lit = light(view);
    const {r, is, front} = view.request ?? {};
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    ctx.lineWidth = 1;

    const fill = (color, alpha) => { ctx.globalAlpha = alpha; ctx.fillStyle = color; ctx.fill(); ctx.globalAlpha = 1; };
    const edge = (color, width = 1, alpha = 1) => {
      ctx.globalAlpha = alpha; ctx.strokeStyle = color; ctx.lineWidth = width; ctx.stroke(); ctx.lineWidth = 1; ctx.globalAlpha = 1;
    };
    const broken = (dash, color, width) => { ctx.setLineDash(dash); edge(color, width); ctx.setLineDash([]); };

    // the stages: a sector each, its number outside; lit while its nodes are at a step, rose while the request is stalled there
    ctx.font = `10px ${k.face}`; ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
    for (let st = 0; st < p.G; st++) {
      const a0 = g.start(st), a1 = a0 + g.sector - g.gap, am = g.middle(st), stalled = is === 'stalled' && st === front.stage;
      const number = (color, alpha = 1) => {
        ctx.globalAlpha = alpha; ctx.fillStyle = color;
        ctx.fillText(String(st).padStart(2, '0'), g.cx + (g.r1 + 14) * Math.cos(am), g.cy + (g.r1 + 14) * Math.sin(am));
        ctx.globalAlpha = 1;
      };
      g.path(ctx, [g.r0 - 3, g.r1 + 3, a0, a1]); edge(k.line);
      g.path(ctx, [g.s0 - 3, g.s1 + 3, a0, a1]);
      fill(k.mint, 0.1 * lit.stage[st]);
      edge(k.line); number(k.dim);
      if (stalled) { edge(k.rose, 1.5); number(k.rose); } else { edge(k.mint, 1, lit.stage[st]); number(k.text, lit.stage[st]); }
    }
    ctx.beginPath(); ctx.arc(g.cx, g.cy, g.s0 - 10, 0, TAU);
    edge(k.line); edge(is === 'stalled' ? k.rose : k.mint, 2, lit.token);

    // a node's mark, the same in both rings; of a room its node left for another shard (-1), the outline
    const mark = (box, n) => {
      g.path(ctx, box);
      if (n < 0) { edge(k.line); return; }
      switch (kind[n]) {
        case K.none: case K.gone:
          fill(k.off, 0.6);
          return;
        case K.stopped:
          fill(k.lit, 0.15); broken([2, 2], k.lit);
          break;
        case K.coming:
          fill(k.ground, 1); fill(k.lit, Math.max(LACKS, lit.grey[n]));
          g.path(ctx, box, c.way(n) ?? 1); fill(k.lit, STORED);
          g.path(ctx, box); edge(k.lit, 1, REST);
          break;
        case K.catches:
          fill(k.ground, 1); fill(k.mint, 0.25);
          g.path(ctx, box, view.share[n]); fill(k.mint, 1);
          g.path(ctx, box); edge(k.mint);
          break;
        default:
          fill(k.lit, REST); fill(k.mint, lit.green[n]);
      }
      if (c.hurt[n]) { g.path(ctx, box); fill(k.rose, 0.3); edge(k.rose, 1.5); }
      if (cut.has(n)) { g.path(ctx, box); broken([3, 2], k.rose, 1.5); }
    };

    // where a node is in the inner ring: in its room in its shard's cell (Cursor.rooms)
    const inner = n => {
      const q = c.shard[n], rooms = c.rooms[q];
      return rooms && rooms[c.room[n]] === n ? g.room(g.shard(q), c.room[n], rooms.length) : null;
    };

    // what is looked at: what the pointer is on, or else what was pressed and is held (pinned)
    const hover = view.hover, pinned = view.pinned, pointing = hover.node >= 0 || hover.shard >= 0;
    const at = pointing ? hover : pinned;
    // the lines, over both rings: a node that serves another shard than it started on, from its place to its room there, to
    // which the line is drawn as the node goes; plainer until it is level with that shard's stage. own: only those of
    // what is looked at
    const lines = own => {
      for (let n = 0; n < p.N; n++) {
        const q = c.shard[n], looked = at.node === n || at.shard === q;
        if (!c.on[n] || q < 0 || q === p.home[n] || (own && !looked)) continue;
        const to = inner(n);
        if (!to) continue;
        const [x0, y0] = g.centre(g.node(n)), [x1, y1] = g.centre(to), catches = kind[n] === K.catches;
        const bx = g.cx + ((x0 + x1) / 2 - g.cx) * 0.18, by = g.cy + ((y0 + y1) / 2 - g.cy) * 0.18;
        const u = view.dt ? Math.min(1, (view.t - c.movedAt[n]) / view.speed / FADES) : 1, v = 1 - u;
        ctx.beginPath(); ctx.moveTo(x0, y0);
        ctx.quadraticCurveTo(v * x0 + u * bx, v * y0 + u * by,
          v * v * x0 + 2 * v * u * bx + u * u * x1, v * v * y0 + 2 * v * u * by + u * u * y1);
        edge(catches ? k.mint : k.lit, 1, looked ? 1 : c.ready[n] && !catches ? 0.08 : 0.45);
      }
    };
    for (let n = 0; n < p.N; n++) mark(g.node(n), n);

    // the shards: a cell of the nodes that serve it. One that no node serves, and none is on its way to, is rose; only its
    // edge is once one is, or while the request waits for those there to catch up
    const shard = q => {
      const cell = g.shard(q), none = c.full && !c.count[q], rooms = c.rooms[q];
      g.path(ctx, cell); fill(k.ground, 1);
      if (none && !c.coming[q]) { fill(k.rose, 0.9); return; }
      rooms.forEach((n, i) => mark(g.room(cell, i, rooms.length), n));
      if (none || lacks.has(q)) { g.path(ctx, cell); edge(k.rose); }
    };
    for (let q = 0; q < p.S; q++) shard(q);
    lines(false);

    // What is looked at. A node: in both rings, and the shards it stores; a shard: it, and in the outer ring the nodes
    // that store it, those that serve it framed. While the pointer is on it, all else is dimmed; what is held is only
    // framed, and the figure stays as it is
    const outline = box => { g.path(ctx, box); edge(k.text, 2); };
    if (pointing) { ctx.beginPath(); ctx.arc(g.cx, g.cy, g.r1 + 4, 0, TAU); fill(k.ground, 0.72); }
    if (at.node >= 0) {
      const n = at.node;
      if (pointing && c.on[n]) for (let q = 0; q < p.S; q++) if (c.has(n, q)) shard(q);
      mark(g.node(n), n); outline(g.node(n));
      if (inner(n)) { mark(inner(n), n); outline(inner(n)); }
    } else if (at.shard >= 0) {
      const q = at.shard;
      shard(q); outline(g.shard(q));
      for (let n = 0; n < p.N; n++) {
        if (!c.on[n]) continue;
        const serves = c.shard[n] === q;
        if (pointing && (serves || c.has(n, q))) mark(g.node(n), n);
        if (serves) outline(g.node(n));
      }
    }
    if (at.node >= 0 || at.shard >= 0) lines(true);

    // the requester: a box level with the ring's middle, where the ring closes; lit once it has them all, dark once
    // its process ended, in a broken frame while it is stopped. Its prompt goes to the first stage, under that level,
    // and the last stage's token comes to it over it: each arrow is lit while the request is at that
    if (p.requester >= 0) {
      const size = Math.max(0.85, Math.min(1.12, g.r1 / REQUESTER.of)), bw = REQUESTER.w * size, bh = REQUESTER.h * size;
      const rim = g.cx + g.r1 + 8, x0 = Math.min(w - 16 - bw, rim + REQUESTER.apart), y0 = g.cy - bh / 2;
      const bx = x0 + bw / 2, by = g.cy, mid = (rim + x0 - 6) / 2, SIDE = 13 * size;
      const coming = is === 'decode', asking = is === 'prefill', ended = c.gone.has(p.requester);
      arrow(ctx, [rim, by - SIDE], [x0 - 6, by - SIDE], coming ? k.mint : k.dim, coming ? 1 : 0.6);
      arrow(ctx, [x0 - 6, by + SIDE], [rim, by + SIDE], asking ? k.mint : k.dim, asking ? 1 : 0.6);
      ctx.fillStyle = k.dim; ctx.font = `10px ${k.face}`; ctx.textAlign = 'center';
      ctx.fillText('TOKEN', mid, by - SIDE - 10); ctx.fillText('PROMPT', mid, by + SIDE + 11);
      ctx.fillStyle = ended ? k.off : k.panel; ctx.fillRect(x0, y0, bw, bh);
      if (is === 'done') { ctx.globalAlpha = 0.2; ctx.fillStyle = k.lit; ctx.fillRect(x0, y0, bw, bh); ctx.globalAlpha = 1; }
      ctx.beginPath(); ctx.rect(x0, y0, bw, bh);
      if (c.held.has(p.requester)) broken([2, 2], k.lit, 1.5); else edge(r && !ended ? k.lit : k.strong, 1.5);
      if (cut.has(p.requester)) { ctx.beginPath(); ctx.rect(x0 - 4, y0 - 4, bw + 8, bh + 8); broken([3, 2], k.rose, 1.5); }
      ctx.textAlign = 'center';
      ctx.fillStyle = ended ? k.dim : k.text; ctx.font = `${11 * size}px ${k.face}`;
      ctx.fillText(ended ? 'REQUESTER ENDED' : 'REQUESTER', bx, by - 12 * size);
      ctx.font = `${19 * size}px ${k.face}`;
      ctx.fillText(r?.asked ? `${r.tokens} / ${r.asked}` : String(r?.tokens ?? 0), bx, by + 10 * size);
    }
  }

  // the node or the shard that (x, y) is on in run p's figure of w by h: {node, shard}, -1 for none
  function hit(w, h, p, x, y) {
    const none = {node: -1, shard: -1};
    const g = geometry(w, h, p), dx = x - g.cx, dy = y - g.cy, r = Math.hypot(dx, dy);
    const a = (Math.atan2(dy, dx) + TAU) % TAU;
    const first = Math.min(p.G - 1, Math.floor(a / g.sector)) * p.P;
    const on = ([inner, outer, a0, a1]) => r >= inner - 1.5 && r <= outer + 1.5 && a >= a0 && a <= a1;
    for (let q = first; q < first + p.P; q++) {
      if (r < g.r0 && on(g.shard(q))) return {node: -1, shard: q};
      const n = r >= g.r0 ? p.housed[q].find(n => on(g.node(n))) : undefined;
      if (n !== undefined) return {node: n, shard: -1};
    }
    return none;
  }

  return {draw, hit};
})();
