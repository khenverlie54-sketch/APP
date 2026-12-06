// Touch gestures for the whole screen, so a user who can't see the buttons never has to find one.
//   tap        scan now (or read the total again)
//   hold       switch between "all bills at once" and "one bill at a time"
//   swipe right  repeat the last message      swipe left   undo the last bill (one-at-a-time mode)
//   swipe up     clear the total              swipe down   light on / off
// A screen reader (TalkBack, VoiceOver) takes over touches and sends a plain click instead; that counts as a tap.

export const GESTURE = {
  tapMove: 18,        // px a finger may wander and still be a tap or a hold
  swipeMin: 60,       // px a swipe must travel
  swipeMaxMs: 900,    // slower drags are not swipes
  holdMs: 650,        // press this long without moving = hold
  dominance: 1.5,     // a swipe must be clearly more horizontal than vertical (or the reverse)
};

/** What a finished touch was. dx, dy in px, dt in ms. null = unclear (a slow or diagonal drag): do nothing. */
export function classify({ dx, dy, dt }, g = GESTURE) {
  const ax = Math.abs(dx), ay = Math.abs(dy), d = Math.max(ax, ay);
  if (d <= g.tapMove) return dt >= g.holdMs ? "hold" : "tap";
  if (d >= g.swipeMin && dt <= g.swipeMaxMs) {
    if (ax >= ay * g.dominance) return dx > 0 ? "right" : "left";
    if (ay >= ax * g.dominance) return dy > 0 ? "down" : "up";
  }
  return null;
}

/**
 * Listen on `target` and call handlers.tap / hold / left / right / up / down.
 * A hold fires while the finger is still down (so it can buzz right away); the lift after it does nothing.
 * Two fingers cancel the gesture, so a stray palm never counts.
 */
export function attachGestures(target, handlers, g = GESTURE) {
  let cur = null;          // the touch in progress
  let lastEnd = -Infinity; // when the last touch ended, to tell a real tap's click from a screen-reader click

  const stop = () => { if (cur && cur.timer) clearTimeout(cur.timer); };
  const done = () => { stop(); cur = null; lastEnd = performance.now(); };

  target.addEventListener("pointerdown", (e) => {
    if (cur) { cur.cancelled = true; return; }   // a second finger
    cur = { id: e.pointerId, x: e.clientX, y: e.clientY, t: performance.now(), held: false, cancelled: false, timer: null };
    try { target.setPointerCapture && target.setPointerCapture(e.pointerId); } catch { /* ignore */ }
    const mine = cur;
    mine.timer = setTimeout(() => {
      if (cur === mine && !mine.cancelled) { mine.held = true; handlers.hold && handlers.hold(); }
    }, g.holdMs);
  });

  target.addEventListener("pointermove", (e) => {
    if (!cur || e.pointerId !== cur.id) return;
    if (Math.max(Math.abs(e.clientX - cur.x), Math.abs(e.clientY - cur.y)) > g.tapMove) stop();   // moving: no longer a hold
  });

  target.addEventListener("pointerup", (e) => {
    if (!cur || e.pointerId !== cur.id) return;
    const c = cur;
    done();
    if (c.cancelled || c.held) return;
    const kind = classify({ dx: e.clientX - c.x, dy: e.clientY - c.y, dt: performance.now() - c.t }, g);
    if (kind && handlers[kind]) handlers[kind]();
  });

  target.addEventListener("pointercancel", () => { if (cur) done(); });

  // Keyboard and screen readers send a click without any pointer events. A finger tap also ends in a click: skip that one.
  target.addEventListener("click", () => {
    if (performance.now() - lastEnd > 700 && handlers.tap) handlers.tap();
  });
  target.addEventListener("contextmenu", (e) => e.preventDefault());   // a long press must not open a menu
}
