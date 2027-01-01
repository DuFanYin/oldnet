'use strict';
// What every part of the page draws with: an element by its selector, an element made, a canvas's size, the page's
// colors (page.css has them).
const Dom = (() => {
  const $ = s => document.querySelector(s);

  // an element's text, written when it is another
  function text(selector, s) { const el = $(selector); if (el.textContent !== s) el.textContent = s; }

  // a new element with these properties and these children
  function make(tag, props = {}, ...children) {
    const el = Object.assign(document.createElement(tag), props);
    el.append(...children);
    return el;
  }

  // A canvas's size, and how many of its pixels go to one of the page's: the screen's, and as many times more as the
  // page is pinched larger, so that it is drawn again and not stretched (up to MAX_PIXELS)
  const MAX_PIXELS = 2.4e7;
  function size(canvas) {
    const w = canvas.clientWidth, h = canvas.clientHeight, own = devicePixelRatio || 1;
    const dpr = Math.max(own, Math.min(own * (visualViewport?.scale ?? 1), Math.sqrt(MAX_PIXELS / Math.max(1, w * h))));
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
      canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr);
    }
    return [w, h, dpr];
  }

  let read = null;
  function colors() {
    if (read) return read;
    const s = getComputedStyle(document.documentElement), v = name => s.getPropertyValue(name).trim();
    read = {ground: v('--ground'), panel: v('--panel'), line: v('--line'), strong: v('--line-strong'), text: v('--text'),
            dim: v('--dim'), faint: v('--faint'), lit: v('--lit'), off: v('--off'), rose: v('--rose'), mint: v('--mint'),
            face: v('--face')};
    return read;
  }

  return {$, text, make, size, colors};
})();
