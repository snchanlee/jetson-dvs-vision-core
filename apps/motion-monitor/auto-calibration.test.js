// Offline checks for the planar estimator; these do not replace a live test.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const path = require('node:path');

const elements = new Map();
function element(id) {
  if (!elements.has(id)) elements.set(id, {
    textContent: '', disabled: false, checked: false,
    getContext: () => ({clearRect() {}}),
  });
  return elements.get(id);
}
const context = {
  document: {getElementById: element}, window: {},
  localStorage: {getItem: () => null, removeItem() {}, setItem() {}},
  setInterval() {}, console, Math, performance: {now: () => 0},
};
vm.runInNewContext(fs.readFileSync(path.join(__dirname, 'spatial.js'), 'utf8'), context);
const {estimateAuto, project} = context.window.MotionLabSpatial;
const pairs = Array.from({length: 50}, (_, i) => {
  const x = 80 + (i * 173) % 720, y = 60 + (i * 211) % 560;
  return {src: [x, y], dst: [0.55*x + 0.06*y + 10, -0.03*x + 0.48*y + 15], time: i};
});
const result = estimateAuto(pairs);
for (const pair of pairs) {
  const point = project(result.h, ...pair.src);
  assert.ok(Math.hypot(point[0] - pair.dst[0], point[1] - pair.dst[1]) < 1e-4);
}
assert.ok(result.validation_count >= 4);
assert.throws(() => estimateAuto(pairs.slice(0, 8)));
const unrelated = pairs.map((pair, i) => ({...pair, dst: [(i*257)%640, (i*347)%480]}));
assert.throws(() => estimateAuto(unrelated));
const badHeldOut = pairs.map((pair, i) => i%5 ? pair : {...pair, dst: [pair.dst[0]+100, pair.dst[1]+90]});
assert.throws(() => estimateAuto(badHeldOut));
console.log('Synthetic homography and rejection checks passed.');
