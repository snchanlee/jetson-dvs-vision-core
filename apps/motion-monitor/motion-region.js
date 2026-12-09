// Estimate a broad RGB crop from changes in the spatial distribution of DVS events.
// The browser already receives the packed preview. Keep only per-tile statistics.
const MotionRegion = (() => {
  const columns = 8, rows = 6, count = columns * rows;
  const cropSize = 2 / 3;

  function tileCounts(packed) {
    const tiles = new Float64Array(count);
    for (let y = 0; y < 720; y += 4) {
      const row = Math.floor(y / 120) * columns;
      for (let x = 0; x < 960; x += 4) {
        const polarity = packed[y * 240 + x / 4] & 3;
        if (polarity === 1 || polarity === 2) tiles[row + Math.floor(x / 120)]++;
      }
    }
    return tiles;
  }

  class Tracker {
    constructor() { this.reset(); }

    reset() {
      this.baseline = null;
      this.deviation = new Float64Array(count);
      this.samples = 0;
      this.focus = null;
      this.lastActivity = -Infinity;
      this.lastFrame = -Infinity;
      this.id = null;
    }

    observe(packed, meta, now) {
      if (!meta.has_frame || meta.state !== 'live' || !(meta.last_good_age < 0.5)) {
        this.reset();
        return;
      }
      if (now - this.lastFrame > 750 || this.pid !== meta.session_pid) this.reset();
      if (this.id === meta.snapshot_id) return;
      this.pid = meta.session_pid;
      this.id = meta.snapshot_id;
      this.lastFrame = now;
      this.update(tileCounts(packed), now);
    }

    update(tiles, now) {
      const total = tiles.reduce((a, b) => a + b, 0);
      // Keep the spatial pattern stable during whole-room brightness changes.
      const scale = count / Math.max(total, 8 * count);
      const shares = tiles.map(value => value * scale);
      if (!this.baseline) this.baseline = shares.slice();
      const weights = new Float64Array(count);
      for (let i = 0; i < count; i++) {
        const delta = shares[i] - this.baseline[i];
        if (tiles[i] >= 12) weights[i] = Math.max(0, delta - Math.max(0.15, 2 * this.deviation[i]));
        const rate = this.samples < 6 ? 0.25 : 0.07;
        this.baseline[i] += rate * delta;
        this.deviation[i] += rate * (Math.abs(delta) - this.deviation[i]);
      }
      if (++this.samples < 7) return;
      const mass = weights.reduce((a, b) => a + b, 0);
      if (mass < 1) return;
      this.lastActivity = now;
      let best = { mass: 0 };
      for (let top = 0; top <= rows - 3; top++) {
        for (let left = 0; left <= columns - 4; left++) {
          let sum = 0, x = 0, y = 0;
          for (let j = top; j < top + 3; j++) {
            for (let i = left; i < left + 4; i++) {
              const w = weights[j * columns + i];
              sum += w; x += (i + 0.5) * w; y += (j + 0.5) * w;
            }
          }
          if (sum > best.mass) best = { mass: sum, x: x / sum / columns, y: y / sum / rows };
        }
      }
      // Separated or widespread activity cannot be described reliably by one crop.
      this.focus = best.mass >= 0.65 * mass ? { x: best.x, y: best.y, time: now } : null;
    }

    roi(now, flipX, flipY) {
      if (!this.focus || now - this.lastFrame > 450 || now - this.focus.time > 450) return null;
      const start = center => Math.min(1 - cropSize, Math.max(0, center - cropSize / 2));
      const x = start(flipX ? 1 - this.focus.x : this.focus.x);
      const y = start(flipY ? 1 - this.focus.y : this.focus.y);
      return [x, y, x + cropSize, y + cropSize];
    }
  }
  // The DVS supplies the trigger. Bound the moving foreground directly in RGB
  // coordinates so parallax and a displaced camera mount do not shift the crop.
  const rgbWidth = 80, rgbHeight = 60;
  function quantile(histogram, total, fraction) {
    const rank = Math.max(1, Math.ceil(fraction * total));
    let sum = 0;
    for (let i = 0; i < histogram.length; i++) {
      sum += histogram[i];
      if (sum >= rank) return i;
    }
    return histogram.length - 1;
  }
  class RgbBounds {
    constructor() {
      this.previous = null;
      this.updated = -Infinity;
      this.box = this.gridBox = this.adaptiveBox = null;
      const pixels = rgbWidth * rgbHeight;
      this.grayA = new Uint8Array(pixels);
      this.grayB = new Uint8Array(pixels);
      this.mask = new Uint8Array(pixels);
      this.queue = new Int32Array(pixels);
      this.histogram = new Uint16Array(511);
      this.xs = new Uint16Array(rgbWidth);
      this.ys = new Uint16Array(rgbHeight);
    }

    observe(rgba, now) {
      if (now - this.updated > 700) this.previous = null;
      this.updated = now;
      const gray = this.previous === this.grayA ? this.grayB : this.grayA;
      for (let i = 0; i < gray.length; i++)
        gray[i] = (rgba[4*i] + 2*rgba[4*i+1] + rgba[4*i+2]) >> 2;
      const prior = this.previous;
      this.previous = gray;
      this.box = null;
      this.gridBox = null;
      this.adaptiveBox = null;
      if (!prior) return;

      const {histogram,mask,queue,xs,ys} = this;
      histogram.fill(0);
      for (let i = 0; i < gray.length; i++) histogram[gray[i]-prior[i]+255]++;
      const exposureShift = quantile(histogram, gray.length, 0.5) - 255;
      for (let i = 0; i < gray.length; i++)
        mask[i] = Math.abs(gray[i] - prior[i] - exposureShift) >= 16;

      // Remove isolated compression noise. Eight-neighbour components preserve
      // diagonal edges on the downsampled preview.
      xs.fill(0); ys.fill(0);
      let total = 0;
      for (let i = 0; i < mask.length; i++) {
        if (mask[i] !== 1) continue;
        let head = 0, tail = 1;
        queue[0] = i; mask[i] = 2;
        while (head < tail) {
          const index = queue[head++], x = index % rgbWidth, y = Math.floor(index/rgbWidth);
          for (let dy = -1; dy <= 1; dy++) {
            for (let dx = -1; dx <= 1; dx++) {
              if (x+dx < 0 || x+dx >= rgbWidth || y+dy < 0 || y+dy >= rgbHeight) continue;
              const next = index + dx + dy*rgbWidth;
              if (mask[next] === 1) { mask[next] = 2; queue[tail++] = next; }
            }
          }
        }
        if (tail < 6) continue;
        total += tail;
        for (let j = 0; j < tail; j++) {
          const index = queue[j];
          mask[index] = 3;
          xs[index % rgbWidth]++; ys[Math.floor(index/rgbWidth)]++;
        }
      }
      if (total < 12 || total > gray.length * 0.4) return;
      // Trim sparse edge responses before fitting either crop.
      const extent = bins => [quantile(bins,total,0.03)/bins.length,
                              (quantile(bins,total,0.97)+1)/bins.length];
      const horizontal = extent(xs), vertical = extent(ys);
      // Reserve two preview pixels on either side of the moving edges.
      const cells = ([low,high], length) => [
        Math.max(0, Math.floor(3*(low-2/length))),
        Math.min(3, Math.ceil(3*(high+2/length)))
      ];
      const [left,right] = cells(horizontal,rgbWidth), [top,bottom] = cells(vertical,rgbHeight);
      if ((right-left)*(bottom-top) <= 2)
        this.gridBox = [left/3,top/3,right/3,bottom/3];
      // Continuous crops add context and keep a 48–64% span on each axis.
      const axis = ([low,high], minimum = 0.48, padding = 0.20) => {
        const size = Math.min(0.64, Math.max(minimum, high-low+padding));
        const start = Math.max(0, Math.min(1-size, (low+high-size)/2));
        return [start,start+size];
      };
      const [x0,x1] = axis(horizontal), [y0,y1] = axis(vertical);
      let inside = 0;
      for (let y = Math.ceil(y0*rgbHeight); y < y1*rgbHeight; y++) {
        for (let x = Math.ceil(x0*rgbWidth); x < x1*rgbWidth; x++)
          if (mask[y*rgbWidth+x] === 3) inside++;
      }
      if (inside < 0.6 * total) return;
      this.box = [x0,y0,x1,y1];
      // If both dimensions hit the cap the crop can cut through a large
      // object. The overview already bounds the cost of the full view.
      if (horizontal[1]-horizontal[0] >= 0.44 && vertical[1]-vertical[0] >= 0.44) return;
      this.adaptiveBox = this.box;
      // Compact motion can straddle a grid line. Center the crop on its
      // measured extent, retaining context for partially moving objects.
      if (horizontal[1]-horizontal[0] <= 0.42 && vertical[1]-vertical[0] <= 0.42) {
        const [left,right] = axis(horizontal,1/3,0.14);
        const [top,bottom] = axis(vertical,1/3,0.14);
        this.adaptiveBox = [left,top,right,bottom];
      }
    }
    roi(tracker, now, mode = 'continuous') {
      if (now-this.updated > 360 || now-tracker.lastFrame > 450 ||
          now-tracker.lastActivity > 650) return null;
      if (mode === true || mode === 'grid') return this.gridBox;
      return mode === 'adaptive' ? this.adaptiveBox : this.box;
    }
  }

  // Grayscale RGBA words for each possible four-pixel byte in the DVS preview.
  const shades = new Uint32Array(Uint8Array.from([
    128,128,128,255, 255,255,255,255, 0,0,0,255, 128,128,128,255
  ]).buffer);
  const colors = new Uint32Array(256 * 4);
  for (let byte = 0; byte < 256; byte++)
    for (let j = 0; j < 4; j++) colors[byte*4+j] = shades[(byte >> (2*j)) & 3];

  function unpackPreview(packed, words) {
    for (let i = 0; i < packed.length; i++) {
      const palette = packed[i]*4, pixel = i*4;
      words[pixel] = colors[palette];
      words[pixel+1] = colors[palette+1];
      words[pixel+2] = colors[palette+2];
      words[pixel+3] = colors[palette+3];
    }
  }

  // Both live requests and replay capture use normalized coordinates in the
  // RGB camera frame. Model choice never changes a recorded selection.
  function selectRegion(policy, tracker, bounds, now, flipX = false, flipY = false) {
    switch (policy) {
      case 'full': return null;
      case 'directional': return tracker.roi(now, flipX, flipY);
      case 'adaptive':
      case 'continuous':
      case 'grid': return bounds.roi(tracker, now, policy);
      default: throw new RangeError('Unknown region policy: '+policy);
    }
  }
  return { Tracker, tileCounts, RgbBounds, rgbWidth, rgbHeight, unpackPreview, selectRegion };
})();
if (typeof module !== 'undefined') module.exports = MotionRegion;
