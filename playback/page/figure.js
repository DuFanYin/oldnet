'use strict';
// The figure. Every mark in it is a node, and a node looks the same wherever it is drawn: grey when it is ready, green
// at work (all of it as it computes; as it gets a shard's weights, as far as it has come), dark when it is destroyed.
// A colour has one meaning, and changes at once when the node does; only a stage that has just computed leaves a short
// trace, for the eye to follow the way the computation goes.
//
// It is drawn twice, in two rings. In the outer one a node is in its place, which never changes: beside those that
// started on the same shard. In the inner one it is in the shard it serves now: a cell is a shard, with room for as
// many nodes as it started with, so what a shard has left is there to count; the room of one that went to serve another
// shard is only its outline, and a line joins that node's two marks. A shard no node serves is what stops the request: its
// cell is rose, only its edge once a node there is getting the weights, and so is the frame of the stage where the request
// stands, green once each of its shards has a node again, until it goes on.
//
// A stage is a sector of both rings, and the stages go round clockwise from the right, as a token does (the last
// stage's token is the first stage's next input). The requester is outside the rings where they close: its prompt goes
// into the first stage, the last stage gives it each token.
const Figure = (() => {

  const TAU = Math.PI * 2, REST = 0.55;     // how bright what is there is while it does not compute
  const EDGE = 25;                          // px, over the ring and under it, for the stages' numbers
  const REQUESTER = {w: 112, h: 56, of: 300, apart: 110};         // px, its box beside a ring of that radius (it goes with the
                                            // ring), and how far from the ring at most
  const BESIDE = 202;                       // px, on each side of the ring: the requester is on the right
  let drawn = null;                         // the last drawing: its geometry and its run (hit)

  function colours() {
    const s = getComputedStyle(document.documentElement);
    const v = name => s.getPropertyValue(name).trim();
    return {ground: v('--ground'), panel: v('--panel'), line: v('--line'), strong: v('--line-strong'), text: v('--text'),
            dim: v('--dim'), faint: v('--faint'), lit: v('--lit'), off: v('--off'), rose: v('--rose'), mint: v('--mint'),
            face: v('--face')};
  }

  function geometry(w, h, p) {
    const r1 = Math.max(60, Math.min(h / 2 - EDGE, w / 2 - (w > 600 ? BESIDE : 40))), r0 = r1 * 0.678;      // the nodes' places
    const s1 = r1 * 0.644, s0 = r1 * 0.33;                                                     // the shards they serve
    const sector = TAU / p.G, gap = sector * 0.07;
    const cols = Math.ceil(Math.sqrt(p.P)), rows = Math.ceil(p.P / cols);
    const g = {cx: w / 2, cy: h / 2, r0, r1, s0, s1, sector, gap, cols, rows};
    g.start = stage => stage * sector + gap / 2;
    g.middle = stage => (stage + 0.5) * sector;
    // a box of a sector: row `row` of `rows` between two radii, and `col` of `cols` across: its radii and its angles
    const box = (stage, from, to, row, rows, col, cols) => {
      const deep = (to - from) / rows, apart = Math.min(3, deep * 0.22), inner = from + row * deep + apart / 2;
      const outer = inner + deep - apart, mid = (inner + outer) / 2, a = g.start(stage) + 3 / mid;
      const wide = (sector - gap - 6 / mid) / cols, half = 0.8 / mid;
      return [inner, outer, a + col * wide + half, a + (col + 1) * wide - half];
    };
    g.node = n => {
      const q = p.home[n];
      return box(Math.floor(q / p.P), r0, r1, q % p.P, p.P, p.place[n], p.housed[q].length);
    };
    g.shard = q => box(Math.floor(q / p.P), s0, s1, Math.floor(q % p.P / cols), rows, q % p.P % cols, cols);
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
    return g;
  }

  function arrow(ctx, [x0, y0], [x1, y1], colour, alpha) {
    const long = Math.hypot(x1 - x0, y1 - y0), ux = (x1 - x0) / long, uy = (y1 - y0) / long, bx = x1 - 7 * ux, by = y1 - 7 * uy;
    ctx.globalAlpha = alpha; ctx.strokeStyle = ctx.fillStyle = colour;
    ctx.beginPath(); ctx.moveTo(x0, y0); ctx.lineTo(bx, by); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(bx - 4 * uy, by + 4 * ux); ctx.lineTo(bx + 4 * uy, by - 4 * ux); ctx.closePath(); ctx.fill();
    ctx.globalAlpha = 1;
  }

  // view: {wall: seconds, speed: run seconds a wall second, hover: {node, shard}, -1 for none}
  function draw(ctx, w, h, dpr, p, c, view) {
    const k = colours(), g = geometry(w, h, p);
    const wallAge = t => (c.t - t) / view.speed;          // how long ago, in the watcher's seconds
    const left = (t, seconds) => Math.max(0, 1 - wallAge(t) / seconds);       // 1 as it happens, 0 after so long
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    ctx.lineWidth = 1;

    drawn = {g, p};
    const fill = (colour, alpha) => { ctx.globalAlpha = alpha; ctx.fillStyle = colour; ctx.fill(); ctx.globalAlpha = 1; };
    const edge = (colour, width = 1) => { ctx.strokeStyle = colour; ctx.lineWidth = width; ctx.stroke(); ctx.lineWidth = 1; };

    // the stages: a sector each, its number outside; the one that computes is lit, its shards and the nodes that
    // serve them with it, wherever they are, and leaves a trace of a tenth of a second
    const waits = c.waitsAt(), glow = new Float64Array(p.G);
    for (const x of p.work) {
      if (x.from <= c.t) glow[x.stage] = Math.max(glow[x.stage], c.t < x.to ? 1 : 0.6 * left(x.to, 0.1));
    }
    // where the request stands, its stage's shards served again: the nodes that came there since the stage last computed
    // are at work, on the steps the shard was through
    const again = n => waits && !waits.lacks && c.readyAt[n] > waits.last && Math.floor(c.shard[n] / p.P) === waits.stage;
    const lit = q => q >= 0 ? glow[Math.floor(q / p.P)] : 0;
    ctx.font = `10px ${k.face}`; ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
    for (let st = 0; st < p.G; st++) {
      const a0 = g.start(st), a1 = a0 + g.sector - g.gap, am = g.middle(st);
      g.path(ctx, [g.r0 - 3, g.r1 + 3, a0, a1]); edge(k.line);
      g.path(ctx, [g.s0 - 3, g.s1 + 3, a0, a1]);
      if (glow[st] > 0) fill(k.mint, 0.1 * glow[st]);
      const stands = st === waits?.stage, how = !stands ? k.line : waits.lacks ? k.rose : k.mint;
      edge(how, stands ? 1.5 : 1);
      const number = colour => {
        ctx.fillStyle = colour;
        ctx.fillText(String(st).padStart(2, '0'), g.cx + (g.r1 + 14) * Math.cos(am), g.cy + (g.r1 + 14) * Math.sin(am));
      };
      number(stands ? how : k.dim);
      if (glow[st] > 0 && !stands) {       // its frame and its number go out as its nodes do
        ctx.globalAlpha = glow[st]; edge(k.mint); number(k.text); ctx.globalAlpha = 1;
      }
    }

    // way: how much of its time a node getting its shard's weights has been at it (the run's own time for it, when it ended)
    const way = new Map();
    for (const m of p.gets) {
      if (m.t0 > c.t || c.t >= m.t1) continue;
      way.set(m.node, Math.min(m.arrived ? 1 : 0.95, (c.t - m.t0) / (m.arrived ? m.t1 - m.t0 : p.usualGet[m.pulls ? 'pull' : 'load'])));
    }

    // a node's mark, the same in both rings; of a room its node left for another shard (-1), the outline
    const mark = (box, n) => {
      g.path(ctx, box);
      if (n < 0) {
        edge(k.line);
      } else if (!c.on[n]) {
        fill(k.off, 0.6);
      } else if (!c.ready[n]) {
        fill(k.ground, 1); fill(k.mint, 0.3);
        g.path(ctx, box, way.get(n) ?? 0); fill(k.mint, 1);
      } else if (c.ready[n] && n !== c.coordinator) {
      } else {
        const bright = c.replaying[n] || again(n) ? 1 : lit(c.shard[n]);
        fill(k.lit, REST);
        if (bright > 0) fill(k.mint, bright);
      } else edge(k.dim);                     // there, and serving no shard: it starts, or it coordinates
      }
    };

      if (p.place[n] >= 0 && q === p.home[n]) { if (n !== c.coordinator) rooms[q][p.place[n]] = n; }
      else if (c.on[n] && q >= 0 && n !== c.coordinator) guests.push(n);
    // where a node is in the inner ring: in its room in its shard's cell (Cursor.rooms)
    const inner = n => {
      const q = c.shard[n], rooms = c.rooms[q];
      return rooms[c.room[n]] === n ? g.room(g.shard(q), c.room[n], rooms.length) : null;
    };

    const hover = view.hover;
    // the lines, over both rings: a node that serves another shard than it started on, from its place to its room there; a
    // point goes along one that is not there yet. pointed: only those of what the pointer is on
    const lines = pointed => {
      for (let n = 0; n < p.N; n++) {
        const q = c.shard[n];
        if (!c.on[n] || q < 0 || q === p.home[n] || p.place[n] < 0 || n === c.coordinator) continue;
        if (!c.on[n] || q === p.home[n]) continue;
        const [x0, y0] = g.centre(g.node(n)), [x1, y1] = g.centre(inner(n)), going = !c.ready[n];
        const bx = g.cx + ((x0 + x1) / 2 - g.cx) * 0.18, by = g.cy + ((y0 + y1) / 2 - g.cy) * 0.18;
        const shown = hover.node === n || hover.shard === q, bright = lit(q);
        if (pointed && !shown) continue;
        ctx.beginPath(); ctx.moveTo(x0, y0); ctx.quadraticCurveTo(bx, by, x1, y1);
        ctx.globalAlpha = shown ? 1 : going ? 0.35 : 0.08; edge(going ? k.mint : k.lit);
        if (!going && bright > 0) { ctx.globalAlpha = 0.45 * bright; edge(k.mint); }
        ctx.globalAlpha = 1;
        if (going) {
          const u = (view.wall * 0.35 + n * 0.618) % 1, v = 1 - u;
          ctx.fillStyle = k.mint;
          ctx.fillRect(v * v * x0 + 2 * v * u * bx + u * u * x1 - 1.5, v * v * y0 + 2 * v * u * by + u * u * y1 - 1.5, 3, 3);
        }
      }
    };
    for (let n = 0; n < p.N; n++) mark(g.node(n), n);

    // the shards: a cell of the nodes that serve it. With none it is rose; with one getting the weights, only its edge is
    const shard = q => {
      const cell = g.shard(q), lacks = c.full && !c.count[q], rooms = c.rooms[q];
      g.path(ctx, cell); fill(k.ground, 1);
      if (lacks && !c.coming[q]) { fill(k.rose, 0.9); return; }
      rooms.forEach((n, i) => mark(g.room(cell, i, rooms.length), n));
      if (lacks) { g.path(ctx, cell); edge(k.rose); }
    };
    for (let q = 0; q < p.S; q++) shard(q);
    lines(false);

    // what the pointer is on, with all else dimmed: a node, in both rings, and the shards it stores; or a shard, and in
    // the outer ring the nodes that store it, those that serve it framed
    const outline = box => { g.path(ctx, box); edge(k.text, 2); };
    const node = hover.node;
    if (node >= 0 || hover.shard >= 0) {
      ctx.beginPath(); ctx.arc(g.cx, g.cy, g.r1 + 4, 0, TAU); fill(k.ground, 0.72);
    }
    if (node >= 0) {
      if (c.on[node]) for (let q = 0; q < p.S; q++) if (c.has(node, q)) shard(q);
      mark(g.node(node), node); outline(g.node(node));
      if (inner(node)) { mark(inner(node), node); outline(inner(node)); }
    } else if (hover.shard >= 0) {
      const q = hover.shard;
      shard(q); outline(g.shard(q));
      for (let n = 0; n < p.N; n++) {
        const kept = p.stores(n), serves = c.shard[n] === q && n !== c.coordinator;
        if (!c.on[n]) continue;
        const serves = c.shard[n] === q;
        if (serves || c.has(n, q)) mark(g.node(n), n);
        if (serves) outline(g.node(n));
      }
    }
    if (node >= 0 || hover.shard >= 0) lines(true);

    // the requester: a box level with the ring's middle, where the ring closes; lit once it has them all. Its
    // prompt goes to the first stage, under that level, and the last stage's token comes to it over it: that arrow is
    // green while tokens come
    if (p.requester >= 0) {
      const size = Math.max(0.85, Math.min(1.12, g.r1 / REQUESTER.of)), bw = REQUESTER.w * size, bh = REQUESTER.h * size;
      const edge = g.cx + g.r1 + 8, x0 = Math.min(w - 16 - bw, edge + REQUESTER.apart), y0 = g.cy - bh / 2;
      const bx = x0 + bw / 2, by = g.cy, mid = (edge + x0 - 6) / 2, SIDE = 13 * size;
      const coming = c.tokens > 0 && !c.done && c.hitAt < 0, asking = c.requested && !c.tokens;
      arrow(ctx, [edge, by - SIDE], [x0 - 6, by - SIDE], coming ? k.mint : k.dim, coming ? 1 : 0.6);
      arrow(ctx, [x0 - 6, by + SIDE], [edge, by + SIDE], asking ? k.text : k.dim, asking ? 1 : 0.6);
      ctx.fillStyle = k.dim; ctx.font = `10px ${k.face}`; ctx.textAlign = 'center';
      ctx.fillText('TOKEN', mid, by - SIDE - 10); ctx.fillText('PROMPT', mid, by + SIDE + 11);
      ctx.fillStyle = k.panel; ctx.fillRect(x0, y0, bw, bh);
      if (c.done) { ctx.globalAlpha = 0.2; ctx.fillStyle = k.lit; ctx.fillRect(x0, y0, bw, bh); ctx.globalAlpha = 1; }
      ctx.lineWidth = 1.5; ctx.strokeStyle = c.requested ? k.lit : k.strong; ctx.strokeRect(x0, y0, bw, bh); ctx.lineWidth = 1;
      ctx.textAlign = 'center';
      ctx.fillStyle = k.text; ctx.font = `${11 * size}px ${k.face}`; ctx.fillText('REQUESTER', bx, by - 12 * size);
      ctx.font = `${19 * size}px ${k.face}`;
      ctx.fillText(p.total ? `${c.tokens} / ${p.total}` : String(c.tokens), bx, by + 10 * size);
    }
  }

  // the node or the shard (x, y) is on: {node, shard}, -1 for none
  function hit(x, y) {
    const none = {node: -1, shard: -1};
    if (!drawn) return none;
    const {g, p} = drawn, dx = x - g.cx, dy = y - g.cy, r = Math.hypot(dx, dy);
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

  return {draw, hit, colours};
})();
