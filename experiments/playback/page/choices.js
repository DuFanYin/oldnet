'use strict';
// The column of choices, on the left: each choice of the catalog (catalog.js) as buttons, as a list, or, when it is an
// amount, as a bar with a point for each option, at which it stops. Every option is there and can be taken; one that
// there is no run of is paler, and says so when pointed at. And over the request, when the run shown is not of what
// is chosen, in which choices it is not.
const Choices = (() => {
  const {$, make} = Dom;
  let take = () => {}, pick = () => {};     // what an option does: take(key, value); and one of those alike: pick(run)

  // an option: lit when it is what is chosen, paler when there is no run of it; `does` when it is pressed (none: it
  // cannot be)
  function button(label, on, has, why, does) {
    const b = make('button', {textContent: label, className: `${on ? 'on' : ''}${has ? '' : ' none'}`, disabled: !does, title: why});
    b.onclick = does;
    return b;
  }

  // A bar. points: {v, at (percent of the bar), has, can: it can be taken, why, names: [[text, where it is said, its
  // title]]}; at: where the bar is now; beyond: from where on too few nodes would be left
  let drag = null;                          // the bar's choice, points and place, while it is held
  function bar(key, now, points, at, beyond) {
    const box = make('div', {className: `bar ${key}`}), part = (name, style) => {
      const el = make('span', {className: name});
      Object.assign(el.style, style);
      box.append(el);
      return el;
    };
    part('track', {});
    part('fill', {width: `${at}%`});
    if (beyond !== undefined) part('beyond', {left: `${beyond}%`}).title = 'too few nodes would be left: the request could not be answered';
    for (const x of points) {
      part(`point${x.has ? '' : ' none'}`, {left: `${x.at}%`});
      for (const [label, where, title] of x.names) {
        const b = button(label, x.v === now, x.has, [title, x.why].filter(Boolean).join('\n'), x.can ? () => take(key, x.v) : null);
        if (where) b.classList.add(where);
        b.style.left = `${x.at}%`;
        box.append(b);
      }
    }
    part('knob', {left: `${at}%`});
    box.onpointerdown = e => {
      if (e.target.tagName === 'BUTTON') return;
      const r = box.getBoundingClientRect();
      drag = {key, v: now, left: r.left, width: r.width, points: points.filter(x => x.can)};
      slide(e);
    };
    return box;
  }
  function slide(e) {
    if (!drag?.points.length) return;
    const at = 100 * (e.clientX - drag.left) / drag.width;
    const x = drag.points.reduce((a, b) => Math.abs(b.at - at) < Math.abs(a.at - at) ? b : a);
    if (x.v === drag.v) return;
    drag.v = x.v;
    take(drag.key, x.v);
  }
  addEventListener('pointermove', slide);
  for (const ends of ['pointerup', 'pointercancel']) addEventListener(ends, () => { drag = null; });

  // how many nodes there are, by how many a shard has (k)
  function nodesBar({now, options}) {
    const at = k => 100 * k / options.at(-1).v;
    return bar('nodes', now, options.map(x => ({...x, can: true, at: at(x.v), names: [[x.label, at(x.v) === 100 ? 'end' : '', x.what]]})),
               at(now));
  }

  // the share of them destroyed, of all of them (Catalog.amounts): its percent under each point, aside from one that
  // is too near for both; MAX has its name over it as well. One past the most is taken only when there is a run of it
  function destroyedBar({now, options}, want) {
    const limit = Catalog.mostOf(want.nodes), points = Catalog.amounts(options, want);
    const MOST = 'the most the request can go on after: a node left for each shard';
    for (const x of points) {
      const next = points.some(y => y.at > x.at && y.at - x.at < 13), last = points.some(y => y.at < x.at && x.at - y.at < 13);
      x.can = x.has || !x.past;
      x.names = [[`${x.at}%`, last ? 'after' : next ? 'before' : '', x.max ? MOST : '']];
      if (x.max) x.names.push(['MAX', 'over', MOST]);
    }
    const at = points.find(x => x.v === now)?.at ?? 0;
    return [bar('destroyed', now, points, at, limit), at];
  }

  // a choice of many options, as a list that opens: the one chosen, or a line when none of this choice is
  function list(key, {now, options}) {
    const select = make('select', {}, make('option', {textContent: '–', value: '', disabled: true, selected: now === undefined}));
    options.forEach((x, i) => select.append(
      make('option', {textContent: x.has ? x.label : `${x.label} ·`, value: String(i), selected: x.v === now, title: x.what})));
    select.title = [options.find(x => x.v === now)?.what, 'a point after a name: no run of it yet'].filter(Boolean).join('\n');
    select.onchange = () => { const x = options[Number(select.value)]; if (x) take(key, x.v); };
    return select;
  }

  // runs: those there are; want: what is chosen; shown: {run, lacks} (Catalog.show); taken(key, value): what taking an
  // option does; picked(run): what choosing one of those alike does
  function draw(runs, want, shown, taken, picked) {
    const box = $('#choices'), S = shown.run.stages * shown.run.shards_per_stage;
    [take, pick] = [taken, picked];
    box.textContent = '';
    const add = (title, content, row) => box.append(
      make('div', {className: `choice${row ? ' row' : ''}`}, make('h3', {innerHTML: title}), content));
    const buttons = items => {
      // two to a line, when they are too many for one line, or too long
      const two = items.length > 3 || (items.length > 2 && items.some(([label]) => label.length > 9));
      return make('div', {className: two ? 'two' : ''}, ...items.map(args => button(...args)));
    };
    for (const group of Catalog.groups(runs, want)) {
      const {key, title, as, now, options} = group;
      if (key === 'nodes') add(`${title}<b>${now * S}</b>`, nodesBar(group));
      else if (key === 'destroyed') {
        const [amount, at] = destroyedBar(group, want);
        add(`${title}<b>${now === undefined ? '–' : `${at}%`}</b>`, amount);
      } else if (as === 'list') add(title, list(key, group), true);
      else add(title, buttons(options.map(x => [x.label, x.v === now, x.has, [x.what, x.why].filter(Boolean).join('\n'), () => take(key, x.v)])));
    }
    // those the choices do not tell apart: each by its number, its arguments when pointed at
    const alikes = Catalog.alikes(runs, shown.run, want.fault);
    add('OF THESE', buttons(alikes.map((r, i) => [String(i + 1), r === shown.run, true, r.command ?? r.file ?? '', () => pick(r)])));

    // the run shown is not of what is chosen: in which choices, what was chosen and what it is of
    const place = $('#instead');
    place.hidden = !shown.lacks.length;
    place.textContent = '';
    if (shown.lacks.length) {
      place.append(make('b', {textContent: 'NO RUN OF THIS YET'}), make('span', {textContent: 'shown in its place, the nearest there is:'}),
                   ...shown.lacks.map(x => make('i', {textContent: `${x.title} ${x.shown}, not ${x.wanted}`})));
    }
  }

  return {draw};
})();
