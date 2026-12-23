"use strict";
// Runs in a Web Worker: browsers slow the timers of hidden tabs down to one per minute, but not those of workers.
// The worker ends with its tab, also when the browser crashes, and the app then stops the camera by itself.
let page = null;
const beat = () => fetch("/api/heartbeat", {
  method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ page }), cache: "no-store",
  signal: AbortSignal.timeout(4000),
}).catch(() => {});
onmessage = (e) => { page = e.data; beat(); setInterval(beat, 2000); };
