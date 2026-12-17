// On-device hand + phone detection with MediaPipe Tasks Vision.
// The library, its WebAssembly runtime and both models are served from this
// site (vendor/ and models/), so no frame or request ever leaves the device.

import {
  FilesetResolver,
  HandLandmarker,
  ObjectDetector
} from '../vendor/mediapipe/vision_bundle.mjs';

const WASM_PATH = new URL('../vendor/mediapipe/wasm', import.meta.url).href;
const HAND_MODEL = new URL('../models/hand_landmarker.task', import.meta.url).href;
const OBJECT_MODEL = new URL('../models/efficientdet_lite0.tflite', import.meta.url).href;

export const SENSITIVITY_THRESHOLD = { low: 0.5, normal: 0.36, high: 0.24 };

// Fingertips + palm landmarks used to decide whether a hand touches the phone.
const CONTACT_POINTS = [3, 4, 6, 7, 8, 10, 11, 12, 14, 15, 16, 18, 19, 20];

// Map a normalized box seen in a 90° CW rotated canvas back to the original frame.
const mapBackCW = ({ x, y, w, h }) => ({
  x: y,
  y: 1 - x - w,
  w: h,
  h: w
});

// Map a normalized box seen in a 90° CCW rotated canvas back to the original frame.
const mapBackCCW = ({ x, y, w, h }) => ({
  x: 1 - y - h,
  y: x,
  w: h,
  h: w
});

const clamp01 = (v) => Math.min(1, Math.max(0, v));
const clampBox = (b) => ({
  x: clamp01(b.x),
  y: clamp01(b.y),
  w: clamp01(b.x+b.w)-clamp01(b.x),
  h: clamp01(b.y+b.h)-clamp01(b.y),
  score: b.score
});

function iou(a, b) {
  const ix = Math.max(0, Math.min(a.x + a.w, b.x + b.w) - Math.max(a.x, b.x));
  const iy = Math.max(0, Math.min(a.y + a.h, b.y + b.h) - Math.max(a.y, b.y));
  const inter = ix * iy;
  const union = a.w * a.h + b.w * b.h - inter;
  return union > 0 ? inter / union : 0;
}

function mergeAndDedupe(boxes) {
  const kept = [];
  for (const box of boxes.slice().sort((a, b) => b.score - a.score)) {
    const dup = kept.some((k) => iou(k, box) > 0.45);
    if (!dup) kept.push(clampBox(box));
  }
  return kept;
}

export class PhoneDetector {
  constructor() {
    this.hands = null;
    this.objects = null;
    this.frame = 0;
    this.lastTs = -1;
    this.lastHands = [];
    this.lastPhones = [];
    this.failures = 0;
    this.broken = false; // set when detection cannot run in this browser at all
    this.rotCache = {};
  }

  async init(threshold) {
    this.threshold = threshold;
    this.fileset = await FilesetResolver.forVisionTasks(WASM_PATH);
    try {
      if (!hasWebGL2()) throw new Error('WebGL2 unavailable');
      await this.create('GPU');
    } catch (e) {
      console.warn('GPU delegate unavailable, using CPU', e);
      await this.create('CPU');
    }
  }

  async create(delegate) {
    const baseOptions = (modelAssetPath) => ({ modelAssetPath, delegate });
    const [hands, objects] = await Promise.all([
      HandLandmarker.createFromOptions(this.fileset, {
        baseOptions: baseOptions(HAND_MODEL),
        runningMode: 'VIDEO',
        numHands: 2,
        minHandDetectionConfidence: 0.43,
        minHandPresenceConfidence: 0.45,
        minTrackingConfidence: 0.5
      }),
      ObjectDetector.createFromOptions(this.fileset, {
        baseOptions: baseOptions(OBJECT_MODEL),
        runningMode: 'VIDEO',
        scoreThreshold: this.threshold,
        maxResults: 3,
        categoryAllowlist: ['cell phone']
      })
    ]);
    this.close();
    this.hands = hands;
    this.objects = objects;
    this.delegate = delegate;
  }

  // GPU init can succeed and still fail on every frame (blocklisted or lost
  // WebGL). Switch to CPU once instead of silently detecting nothing.
  fallBackToCpu(err) {
    if (this.delegate !== 'GPU' || this.switching) return;
    console.warn('GPU detection failed, switching to CPU', err);
    this.switching = true;
    this.create('CPU').catch(console.error).finally(() => { this.switching = false; });
  }

  async setThreshold(threshold) {
    this.threshold = threshold;
    if (this.objects) await this.objects.setOptions({ scoreThreshold: threshold });
  }

  /**
   * Runs detection on the current video frame.
   * Hands run every frame; the heavier object detector every 2nd frame.
   * Coordinates are normalised to 0..1.
   *
   * When the phone is sideways the upright object detector can miss it, so on
   * empty results we also scan 90° CW / CCW rotated copies of the frame and map
   * any found boxes back to the original orientation.
   */
  detect(video) {
    if (!this.hands || this.switching || this.broken || video.readyState < 2 || !video.videoWidth) return null;
    try {
      const res = this.run(video);
      this.failures = 0;
      return res;
    } catch (e) {
      if (this.delegate === 'GPU') this.fallBackToCpu(e);
      // Repeated failures on CPU mean no usable WebGL at all. Stop calling
      // into the runtime: hundreds of failed calls eventually hang the page.
      else if (++this.failures >= 20) { this.broken = true; console.error('Detection unavailable', e); }
      return null;
    }
  }

  run(video) {
    const now = performance.now();
    if (video.currentTime === this.videoTime && now - this.lastFrame < 400)
      return { ...this.result, fresh: false };
    if (video.currentTime === this.videoTime)
      return { hands: [], phones: [], inHand: false, phoneVisible: false, fresh: false };
    const ts = Math.max(Math.ceil(now), this.lastTs + 1);
    this.lastTs = ts;
    this.lastHands = this.hands.detectForVideo(video, ts).landmarks || [];
    const fresh = this.frame++ % 2 === 0 || now - this.lastFrame > 300;
    if (fresh) {
      const boxes = this.detectPhones(video);
      this.lastPhones = boxes.map(box => {
        const old = this.lastPhones.find(p => iou(p, box) > 0.55);
        if (old && now - this.lastFrame < 250) {
          for (const key of ['x','y','w','h']) box[key] += 0.25 * (old[key] - box[key]);
        }
        return box;
      });
    }
    this.lastFrame = now;
    this.videoTime = video.currentTime;
    const phoneVisible = this.lastPhones.length > 0;
    const inHand = this.lastPhones.some((p) => this.lastHands.some((hand) => touches(hand, p)));
    this.result = { hands: this.lastHands, phones: this.lastPhones, phoneVisible, inHand, fresh };
    return this.result;
  }

  detectPhones(video) {
    const runOn = (target) => {
      const res = this.objects.detectForVideo(target, ++this.lastTs);
      const dw = target.videoWidth != null ? target.videoWidth : target.width;
      const dh = target.videoHeight != null ? target.videoHeight : target.height;
      return (res.detections || []).map((d) => ({
        x: d.boundingBox.originX / dw,
        y: d.boundingBox.originY / dh,
        w: d.boundingBox.width / dw,
        h: d.boundingBox.height / dh,
        score: d.categories[0]?.score ?? 0
      }));
    };

    // Upright frame first — fast path for the common case.
    const found = runOn(video);
    if (found.length) return mergeAndDedupe(found);

    // One extra view per missed scan. Cycle crops and sideways views.
    const step = this.misses = (this.misses ?? -1) + 1;
    const hands = this.lastHands;
    if (hands.length && step % 2 === 0) {
      const attempt = step / 2;
      const hand = hands[attempt % hands.length];
      const w = video.videoWidth, h = video.videoHeight;
      const xs = hand.map(p => p.x * w), ys = hand.map(p => p.y * h);
      const left = Math.min(...xs), right = Math.max(...xs);
      const top = Math.min(...ys), bottom = Math.max(...ys);
      const size = Math.min(w, h, Math.max(Math.min(w,h)*0.46, 2.6*Math.max(right-left,bottom-top)));
      const x = Math.max(0, Math.min(w-size, (left+right-size)/2));
      const y = Math.max(0, Math.min(h-size, (top+bottom-size)/2));
      if (!this.crop) {
        this.crop = document.createElement('canvas');
        this.crop.width = this.crop.height = 384;
      }
      const ctx = this.crop.getContext('2d');
      // Keep native colour in the main view. Alternate luminance treatments
      // to recover edges in shadow, glare and saturated cases.
      ctx.filter = ['grayscale(1) contrast(1.25)', 'brightness(1.35) contrast(1.08)',
        'brightness(0.85) contrast(1.2)'][Math.floor(attempt/hands.length)%3];
      ctx.drawImage(video,x,y,size,size,0,0,384,384);
      return mergeAndDedupe(runOn(this.crop).map(p => ({
        x:(x+p.x*size)/w, y:(y+p.y*size)/h,
        w:p.w*size/w, h:p.h*size/h, score:p.score
      }))).filter(p => touches(hand,p));
    }
    const cw = (hands.length ? Math.floor(step/2) : step) % 2 === 0;
    return mergeAndDedupe(runOn(this.rotateVideo(video,cw ? 90 : 270)).map(cw ? mapBackCW : mapBackCCW));
  }

  rotateVideo(video, deg) {
    const w = video.videoWidth;
    const h = video.videoHeight;
    const is90 = deg === 90 || deg === 270;
    let slot = this.rotCache[deg];
    if (!slot || slot.w !== w || slot.h !== h) {
      const c = document.createElement('canvas');
      c.width = is90 ? h : w;
      c.height = is90 ? w : h;
      slot = { canvas: c, ctx: c.getContext('2d'), w, h };
      this.rotCache[deg] = slot;
    }
    const { canvas, ctx } = slot;
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.translate(canvas.width / 2, canvas.height / 2);
    ctx.rotate((deg * Math.PI) / 180);
    ctx.drawImage(video, -w / 2, -h / 2);
    return canvas;
  }

  close() {
    this.hands?.close();
    this.objects?.close();
    this.hands = this.objects = null;
    this.rotCache = {};
  }
}

function hasWebGL2() {
  try {
    return !!document.createElement('canvas').getContext('webgl2');
  } catch {
    return false;
  }
}

function touches(hand, phone) {
  if (phone.w <= 0 || phone.h <= 0) return false;
  const near = (p, margin) =>
    p.x >= phone.x - margin*phone.w && p.x <= phone.x + (1+margin)*phone.w &&
    p.y >= phone.y - margin*phone.h && p.y <= phone.y + (1+margin)*phone.h;
  // Require evidence from separate fingers or a finger and the palm.
  const fingers = new Set(CONTACT_POINTS.filter(i => near(hand[i],0.09))
    .map(i => Math.floor((i-1)/4)));
  return fingers.size >= 2 || (fingers.size === 1 && [5,9,13,17].some(i => near(hand[i],0.04)));
}

export const HAND_CONNECTIONS = HandLandmarker.HAND_CONNECTIONS;
