const assert = require('node:assert/strict');
const { Tracker, tileCounts } = require('./motion-region.js');

function frame(cells) {
  const packed = new Uint8Array(172800);
  for (const [x, y] of cells) {
    for (let row = 120*y; row < 120*(y+1); row += 4) {
      packed.fill(0x55, row*240 + 30*x, row*240 + 30*(x+1));
    }
  }
  return packed;
}
function track(cells) {
  const tracker = new Tracker();
  const background = frame([]);
  const meta = {has_frame:true, state:'live', last_good_age:0, session_pid:1};
  for (let id = 0; id <= 8; id++) {
    tracker.observe(id === 8 ? frame(cells) : background, {...meta, snapshot_id:id}, id*100);
  }
  return {tracker, meta};
}
assert.equal(tileCounts(frame([[0,0]]))[0], 900);
const {tracker, meta} = track([[0,0], [1,0]]);
assert.deepEqual(tracker.roi(800, false, false), [0, 0, 2/3, 2/3]);
assert.deepEqual(tracker.roi(800, true, true), [1-2/3, 1-2/3, 1, 1]);
tracker.observe(frame([]), {...meta, snapshot_id:8}, 1080);
assert.equal(tracker.roi(1300, false, false), null);
tracker.observe(frame([]), {...meta, snapshot_id:9, session_pid:2}, 1300);
assert.equal(tracker.roi(1300, true, true), null);
assert.equal(track([[0,0], [7,5]]).tracker.roi(800, false, false), null);
assert.equal(track([]).tracker.roi(800, true, true), null);
const stopped = track([[7,5]]).tracker;
stopped.observe(frame([]), {...meta, has_frame:false}, 801);
assert.equal(stopped.roi(801, false, false), null);

const {RgbBounds, rgbWidth, rgbHeight, unpackPreview} = require('./motion-region.js');
const packed = Uint8Array.from({length:256}, (_,i) => i);
const decoded = new Uint32Array(packed.length*4);
unpackPreview(packed, decoded);
const bytes = new Uint8Array(decoded.buffer);
for (let i = 0; i < decoded.length; i++) {
  const gray = [128,255,0,128][(packed[i >> 2] >> ((i & 3)*2)) & 3];
  assert.deepEqual([...bytes.subarray(i*4,i*4+4)], [gray,gray,gray,255]);
}

const rgb = new RgbBounds();
const camera = new Uint8Array(rgbWidth*rgbHeight*4);
const live = {lastFrame:120, lastActivity:120};
rgb.observe(camera,0);
camera.fill(48);
rgb.observe(camera,60);
assert.equal(rgb.roi(live,120),null); // Uniform lighting change.
for (let y = 23; y < 33; y++)
  camera.fill(200,(y*rgbWidth+60)*4,(y*rgbWidth+72)*4);
rgb.observe(camera,120);
const bounds = rgb.roi(live,120);
assert.ok(bounds && bounds[0] <= 60/rgbWidth && bounds[2] >= 72/rgbWidth);
assert.equal(rgb.roi({lastFrame:120,lastActivity:-Infinity},120),null);
assert.equal(rgb.roi(live,790),null);
const compact = rgb.roi(live,120,'adaptive');
assert.ok(compact[0] <= 60/rgbWidth && compact[2] >= 72/rgbWidth);
assert.ok(compact[2]-compact[0] < bounds[2]-bounds[0]);
assert.equal(rgb.roi(live,790,'adaptive'),null);

function cropFor(x, y, w, h, sensor = live, mode = 'grid') {
  const bounds = new RgbBounds();
  const image = new Uint8Array(rgbWidth*rgbHeight*4);
  bounds.observe(image,0);
  for (let row=y; row<y+h; row++)
    image.fill(200,4*(row*rgbWidth+x),4*(row*rgbWidth+x+w));
  bounds.observe(image,120);
  return bounds.roi(sensor,120,mode);
}
assert.deepEqual(cropFor(36,27,6,5), [1/3,1/3,2/3,2/3]);
assert.deepEqual(cropFor(23,27,8,5), [0,1/3,2/3,2/3]);
assert.deepEqual(cropFor(36,17,6,7), [1/3,0,2/3,2/3]);
assert.deepEqual(cropFor(0,0,6,5), [0,0,1/3,1/3]);
assert.equal(cropFor(23,17,8,7), null);
assert.equal(cropFor(2,27,70,4), null);
assert.equal(cropFor(36,27,6,5,{lastFrame:120,lastActivity:-Infinity}), null);
assert.ok(cropFor(23,17,8,7,live,'adaptive')); // Small object across a grid corner.
assert.ok(cropFor(12,10,44,33,live,'continuous'));
assert.equal(cropFor(12,10,44,33,live,'adaptive'),null);
