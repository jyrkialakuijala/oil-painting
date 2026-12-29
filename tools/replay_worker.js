// Runs the engine (replay.wasm) beside the page. Messages in: {open: {wasm, strokes, shrink, optics}} or {to: stroke, from
// the start if it lies behind}. Out: {ready, sizes}, {at, target, finished, rects, data} after each slice of work, {problem}.
let x, opened, optics, target = 0, busy = false;
const bytes = () => new Uint8Array(x.memory.buffer);
function open() {
  const at = x.replayInput(opened.strokes.length);  // may grow the memory: the view is made after it
  bytes().set(opened.strokes, at);
  const count = x.replayOpen(opened.shrink, optics);
  if (count < 0) throw new Error('the recording of the strokes is damaged, or from another version of the engine');
  return count;
}
function send() {
  const place = x.malloc(4 * 4 * 32 + 4), levels = x.replayUpdate(place, place + 512);
  const words = new Int32Array(x.memory.buffer, place, 129), rects = Array.from(words.subarray(0, 4 * levels));
  let size = 0;
  for (let l = 0; l < levels; l++) size += rects[4 * l + 2] * rects[4 * l + 3] * 24;
  const from = words[128] >>> 0, data = levels ? x.memory.buffer.slice(from, from + size) : new ArrayBuffer(0);
  x.free(place);
  postMessage({at: x.replayAt(), target, finished: target >= opened.count && x.replayAt() >= opened.count, rects, data}, [data]);
}
function work() {
  busy = false;
  try {
    if (target < x.replayAt()) open();
    const start = performance.now();
    while (performance.now() - start < 120 && x.replayAt() < target) x.replayAdvance(Math.min(target - x.replayAt(), 8));
    send();
    if (x.replayAt() < target) busy = true, setTimeout(work);
  } catch (e) { postMessage({problem: String(e.message || e)}); }
}
onmessage = async ({data: m}) => {
  try {
    if (m.open) {
      opened = m.open;
      const module = await WebAssembly.compile(opened.wasm), imports = {};
      for (const i of WebAssembly.Module.imports(module)) (imports[i.module] ||= {})[i.name] = i.name === 'proc_exit' ? () => { throw new Error('the engine stopped'); } : () => 0;
      x = (await WebAssembly.instantiate(module, imports)).exports;
      if (x._initialize) x._initialize();
      optics = x.malloc(4 * opened.optics.length);
      new Float32Array(x.memory.buffer, optics, opened.optics.length).set(opened.optics);
      opened.count = open();
      const sizes = [];
      for (let l = 0; l < x.replayLevels(); l++) sizes.push([x.replayWidth(l), x.replayHeight(l)]);
      postMessage({ready: opened.count, sizes});
      return;
    }
    target = m.to;
    if (!busy) work();
  } catch (e) { postMessage({problem: String(e.message || e)}); }
};
