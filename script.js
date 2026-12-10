const VERSION = 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14';
const MODEL = 'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task';
const $ = id => document.getElementById(id);
const video = $('video'), stage = $('stage'), canvas = $('overlay'), ctx = canvas.getContext('2d');

// Invented records. hole = circle window [x, y, radius] on a 400px sleeve.
const STYLES = [
  { bg: '#3a1f3d', fg: '#f2b8a2', label: '#b9526a', title: 'Slow Hours', artist: 'Mira Vale', hole: [200, 210, 112], art: 'rings' },
  { bg: '#122c33', fg: '#d9c48f', label: '#d9c48f', title: 'Porch Light', artist: 'The Low Harbors', hole: [255, 165, 100], art: 'waves' }
];
// Each sleeve is painted once and reused, which keeps animation light.
const sleeves = STYLES.map((s, n) => {
  const c = document.createElement('canvas');
  c.width = c.height = 400;
  const g = c.getContext('2d'), [hx, hy, r] = s.hole;
  g.fillStyle = s.bg;
  g.fillRect(0, 0, 400, 400);
  g.strokeStyle = g.fillStyle = s.fg;
  g.lineWidth = 5;
  for (let i = 1; i < 9; i++) {
    g.beginPath();
    if (s.art === 'rings') { g.arc(hx, hy, r + i * 17, i * .7, i * .7 + 4.2); g.stroke(); }
    if (s.art === 'waves') { for (let x = 0; x <= 400; x += 8) g.lineTo(x, 190 + i * 24 + Math.sin(x / 32 + i) * 11); g.stroke(); }
    if (s.art === 'bars') g.fillRect(i * 44 - 20, 85, 9, 60 + (i * 97) % 240);
    if (s.art === 'dots') for (let k = 0; k < 9; k++) { g.beginPath(); g.arc(25 + k * 44, 90 + i * 36, 3 + (i + k) % 4 * 2, 0, 7); g.fill(); }
  }
  g.fillStyle = s.bg;
  g.fillRect(0, 0, 400, 72);
  g.fillRect(0, 350, 400, 50);
  g.fillStyle = s.fg;
  g.font = 'bold 40px Georgia, serif';
  g.fillText(s.title, 22, 50);
  g.font = '20px sans-serif';
  g.fillText(s.artist, 22, 381);
  g.fillText('LP ' + (n + 1) + ' / ' + STYLES.length, 305, 381);
  return c;
});
let target = null, seen = 0, lastTick = 0, leaving = [], leftAt = 0;

let stream, tracker, loading, raf, session = 0, facing = 'user', enabled = true;
let hands = [], lastVideoTime = -1;
let frame = null, layers = [], anchor = null, stillSince = 0, last = null, closeSince = 0;

async function startCamera() {
  const id = ++session;
  stopTracks();
  $('start').disabled = true;
  $('stop').disabled = false;
  try {
    if (!window.isSecureContext || !navigator.mediaDevices) throw new Error('Camera needs HTTPS or localhost.');
    say('Waiting for camera permission...');
    const s = await navigator.mediaDevices.getUserMedia({ audio: false,
      video: { facingMode: { ideal: facing }, width: { ideal: 960 }, height: { ideal: 540 } } });
    if (id !== session) return s.getTracks().forEach(t => t.stop());
    stream = s;
    video.srcObject = s;
    await video.play();
    video.classList.toggle('mirror', s.getVideoTracks()[0].getSettings().facingMode !== 'environment' && facing === 'user');
    $('switch').disabled = false;
    raf = requestAnimationFrame(loop);
    say('Loading hand tracking...');
    await loadTracker();
    if (id === session) say('');
  } catch (e) {
    if (id !== session) return;
    stopCamera();
    say(e.name === 'NotAllowedError' ? 'Camera blocked. Allow it in site settings.' : 'Could not start: ' + e.message);
  }
}
function stopTracks() {
  cancelAnimationFrame(raf);
  if (stream) stream.getTracks().forEach(t => t.stop());
  stream = null;
  video.srcObject = null;
}
function stopCamera() {
  session++;
  stopTracks();
  reset();
  hands = [];
  face = null;
  frame = target = null;
  leaving = [];
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  $('start').disabled = false;
  $('stop').disabled = $('switch').disabled = true;
  $('gesture').textContent = 'Camera off';
}
function loadTracker() {
  loading = loading || (async () => {
    const { FilesetResolver, HandLandmarker } = await import(VERSION + '/vision_bundle.mjs');
    const files = await FilesetResolver.forVisionTasks(VERSION + '/wasm');
    const make = delegate => HandLandmarker.createFromOptions(files, {
      baseOptions: { modelAssetPath: MODEL, delegate }, runningMode: 'VIDEO', numHands: 2 });
    tracker = await make('GPU').catch(() => make('CPU'));
  })().catch(e => { loading = null; throw e; });
  return loading;
}

const dist = (a, b) => Math.hypot(a.x - b.x, a.y - b.y);
function cover() {
  const W = stage.clientWidth, H = stage.clientHeight;
  const k = Math.max(W / video.videoWidth, H / video.videoHeight);
  const w = video.videoWidth * k, h = video.videoHeight * k;
  return { W, H, w, h, x: (W - w) / 2, y: (H - h) / 2, mirror: video.classList.contains('mirror') };
}
function readHand(marks) {
  const c = cover();
  const p = marks.map(m => {
    const x = c.x + m.x * c.w;
    return { x: c.mirror ? c.W - x : x, y: c.y + m.y * c.h };
  });
  const fist = [[8, 6], [12, 10], [16, 14], [20, 18]].every(([t, j]) => dist(p[t], p[0]) < dist(p[j], p[0]) * 1.1);
  return { p, fist, palm: p[9] };
}

// Two hands are opposite corners of the frame. Hold still to place a layer.
function update(now) {
  const c = cover(), unit = Math.min(c.W, c.H);
  let label = hands.length ? 'Raise both hands' : 'No hands';
  const fists = hands.length > 0 && hands.every(h => h.fist);
  const together = hands.length === 2 && dist(hands[0].palm, hands[1].palm) < unit * .2;
  if (fists || together) {
    closeSince = closeSince || now;
    frame = target = anchor = null;
    if (now - closeSince > 400) reset();
    $('gesture').textContent = fists ? 'Fist: clear' : 'Hands together: clear';
    return;
  }
  closeSince = 0;
  if (hands.length === 2) {
    seen = now;
    const [a, b] = hands.map(h => h.palm);
    const w = Math.max(unit * .3, Math.abs(a.x - b.x) * .85);
    const h = Math.max(unit * .3, Math.abs(a.y - b.y), w * .6);
    target = { x: (a.x + b.x) / 2, y: (a.y + b.y) / 2, w, h };
    if (!frame) { frame = { ...target }; anchor = null; }
    const moved = (p, q) => Math.abs(p.x - q.x) + Math.abs(p.y - q.y) + Math.abs(p.w - q.w) + Math.abs(p.h - q.h);
    if (!anchor || moved(frame, anchor) > unit * .12) { anchor = { ...frame }; stillSince = now; }
    const full = layers.length === STYLES.length;
    const fresh = !full && (!last || moved(frame, last) > unit * .2);
    frame.progress = fresh ? Math.min(1, (now - stillSince) / 550) : 0;
    label = full ? 'Stack full: bring hands together' : fresh ? 'Hold still' : 'Move for the next record';
    if (frame.progress === 1) {
      last = { ...frame };
      layers.push({ ...frame, n: layers.length, born: now });
    }
  } else if (now - seen > 300) frame = target = anchor = null; // ride out brief tracking dropouts
  $('gesture').textContent = label;
}

function drawLayer(layer, now, out) {
  const c = cover(), unit = Math.min(c.W, c.H), s = STYLES[layer.n];
  const t = Math.min(1, (now - layer.born) / 700);
  const pop = 1 + 2.4 * Math.pow(t - 1, 3) + 1.4 * Math.pow(t - 1, 2);
  const size = Math.min(unit * .62, Math.max(unit * .38, Math.max(layer.w, layer.h) * .85));
  const side = size * (.5 + .5 * pop) * (1 - out * .4);
  const slide = 1 - Math.pow(1 - Math.max(0, Math.min(1, (now - layer.born - 250) / 1100)), 3);
  const x = layer.x - side / 2, y = layer.y - side / 2 + out * 60;
  ctx.save();
  ctx.globalAlpha = Math.min(1, t * 2.5) * (1 - out);

  // Vinyl slides out from behind the sleeve and spins.
  ctx.save();
  ctx.translate(x + side / 2 + side * .34 * slide, y + side / 2);
  ctx.rotate(now / 1100);
  const disc = (r, color) => { ctx.beginPath(); ctx.arc(0, 0, side * r, 0, 7); ctx.fillStyle = color; ctx.fill(); };
  disc(.47, '#111');
  ctx.strokeStyle = '#444';
  ctx.lineWidth = 1;
  [.42, .35, .28, .22].forEach(r => { ctx.beginPath(); ctx.arc(0, 0, side * r, 0, 5); ctx.stroke(); });
  disc(.16, s.label);
  ctx.fillStyle = '#fff';
  ctx.fillRect(side * .04, -2, side * .09, 4);
  ctx.restore();

  ctx.fillStyle = '#0006';
  ctx.fillRect(x + 6, y + 10, side, side);
  ctx.drawImage(sleeves[layer.n], x, y, side, side);
  const [hx, hy, r] = s.hole.map(v => v * side / 400);
  ctx.beginPath();
  ctx.arc(x + hx, y + hy, r, 0, 7);
  ctx.strokeStyle = s.fg;
  ctx.lineWidth = 4;
  ctx.stroke();
  ctx.clip();
  if (c.mirror) { ctx.translate(c.W, 0); ctx.scale(-1, 1); }
  ctx.drawImage(video, c.x, c.y, c.w, c.h);
  const d = window.devicePixelRatio || 1;
  ctx.setTransform(d, 0, 0, d, 0, 0);
  drawFace();
  ctx.restore();
}

let faceTime = -1;
function loop(now) {
  if (video.readyState >= 2) {
    if (tracker && enabled && video.currentTime !== lastVideoTime) {
      lastVideoTime = video.currentTime;
      hands = tracker.detectForVideo(video, performance.now()).landmarks.map(readHand);
      update(now);
    }
    if (video.currentTime !== faceTime) { faceTime = video.currentTime; trackFace(); }
    const W = stage.clientWidth, H = stage.clientHeight, d = window.devicePixelRatio || 1;
    if (canvas.width !== Math.round(W * d) || canvas.height !== Math.round(H * d)) {
      canvas.width = Math.round(W * d);
      canvas.height = Math.round(H * d);
    }
    ctx.setTransform(d, 0, 0, d, 0, 0);
    ctx.clearRect(0, 0, W, H);
    const ease = 1 - Math.exp(-Math.min(.05, (now - lastTick) / 1000) * 14);
    lastTick = now;
    if (frame && target) for (const k in target) frame[k] += (target[k] - frame[k]) * ease;
    drawFace();
    const out = Math.min(1, (now - leftAt) / 350);
    if (out < 1) leaving.forEach(l => drawLayer(l, now, out));
    layers.forEach(l => drawLayer(l, now, 0));
    if (frame) {
      ctx.strokeStyle = ctx.fillStyle = '#6dff5a';
      ctx.lineWidth = 1.5;
      const x = frame.x - frame.w / 2, y = frame.y - frame.h / 2;
      ctx.strokeRect(x, y, frame.w, frame.h);
      ctx.fillRect(x, y + frame.h - 4, frame.w * (frame.progress || 0), 4);
    }
  }
  raf = requestAnimationFrame(loop);
}

function say(text) { $('message').textContent = text; }
function reset() { if (layers.length) { leaving = layers; leftAt = performance.now(); } layers = []; last = anchor = null; }
$('start').onclick = startCamera;
$('stop').onclick = () => { stopCamera(); say('Camera stopped.'); };
$('switch').onclick = () => { facing = facing === 'user' ? 'environment' : 'user'; reset(); hands = []; startCamera(); };
$('toggle').onclick = e => {
  enabled = !enabled;
  hands = [];
  frame = null;
  e.target.textContent = 'Gestures: ' + (enabled ? 'on' : 'off');
};
$('reset').onclick = reset;
$('full').onclick = () => {
  if (document.fullscreenElement) document.exitFullscreen();
  else if ($('app').requestFullscreen) $('app').requestFullscreen();
};
say('Press Start camera, raise both hands wide, then hold still.');

// ---------- Face filters ----------
const FACE_MODEL = 'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task';
const FILTERS = ['off', 'cat ears', 'heart glasses', 'flower crown'];
let filter = 0, faceTracker = null, faceLoading = false, face = null, faceTick = 0;

const filterButton = document.createElement('button');
filterButton.textContent = 'Filter: off';
filterButton.onclick = () => {
  filter = (filter + 1) % FILTERS.length;
  filterButton.textContent = 'Filter: ' + FILTERS[filter];
  face = null;
  if (filter) loadFace();
};
document.querySelector('nav').appendChild(filterButton);

async function loadFace() {
  if (faceTracker || faceLoading) return;
  faceLoading = true;
  say('Loading face filter...');
  try {
    const { FilesetResolver, FaceLandmarker } = await import(VERSION + '/vision_bundle.mjs');
    const files = await FilesetResolver.forVisionTasks(VERSION + '/wasm');
    faceTracker = await FaceLandmarker.createFromOptions(files, {
      baseOptions: { modelAssetPath: FACE_MODEL }, runningMode: 'VIDEO', numFaces: 1 });
    say('');
  } catch (e) { say('Face filter did not load. Tap Filter to retry.'); }
  faceLoading = false;
}
// Every other video frame, to keep hand tracking smooth.
function trackFace() {
  if (!filter || !faceTracker || faceTick++ % 2) return;
  const marks = faceTracker.detectForVideo(video, performance.now()).faceLandmarks[0];
  if (!marks) { face = null; return; }
  const c = cover();
  const next = [33, 263, 234, 454, 10, 1].map(i => {
    const x = c.x + marks[i].x * c.w;
    return { x: c.mirror ? c.W - x : x, y: c.y + marks[i].y * c.h };
  });
  face = face ? next.map((p, i) => ({ x: (p.x + face[i].x) / 2, y: (p.y + face[i].y) / 2 })) : next;
}
function drawFace() {
  if (!filter || !face) return;
  const [e1, e2, side1, side2, top, nose] = face;
  const [l, r] = e1.x < e2.x ? [e1, e2] : [e2, e1];
  const w = dist(side1, side2), angle = Math.atan2(r.y - l.y, r.x - l.x);
  const eyes = { x: (l.x + r.x) / 2, y: (l.y + r.y) / 2 };
  ctx.save();
  ctx.translate(eyes.x, eyes.y);
  ctx.rotate(angle);
  const up = -dist(eyes, top), down = dist(eyes, nose), gap = dist(l, r) * .36;
  const shape = (color, pts) => {
    ctx.beginPath();
    pts.forEach(([x, y]) => ctx.lineTo(x * w, y));
    ctx.fillStyle = color;
    ctx.fill();
  };
  const circle = (x, y, radius, color) => { ctx.beginPath(); ctx.arc(x, y, radius, 0, 7); ctx.fillStyle = color; ctx.fill(); };
  if (filter === 1) {
    [-1, 1].forEach(k => {
      shape('#2b2230', [[k * .5, up * .7], [k * .45, up - w * .36], [k * .12, up * 1.08]]);
      shape('#f28ca8', [[k * .43, up * .9], [k * .41, up - w * .23], [k * .22, up * 1.08]]);
      ctx.strokeStyle = '#fff';
      ctx.lineWidth = 2;
      [-.06, 0, .06].forEach(dy => {
        ctx.beginPath();
        ctx.moveTo(k * w * .16, down + dy * w * .4);
        ctx.lineTo(k * w * .55, down + dy * w);
        ctx.stroke();
      });
    });
    circle(0, down, w * .05, '#f28ca8');
  }
  if (filter === 2) {
    ctx.strokeStyle = '#ff3d7f';
    ctx.lineWidth = w * .025;
    [-gap / .72, gap / .72].forEach(x => {
      const s = w * .19;
      ctx.beginPath();
      ctx.moveTo(x, s);
      ctx.bezierCurveTo(x - s * 1.8, -s * .1, x - s * .8, -s * 1.3, x, -s * .4);
      ctx.bezierCurveTo(x + s * .8, -s * 1.3, x + s * 1.8, -s * .1, x, s);
      ctx.fillStyle = '#ff3d7f66';
      ctx.fill();
      ctx.stroke();
    });
    ctx.beginPath();
    ctx.moveTo(-w * .07, -w * .03);
    ctx.lineTo(w * .07, -w * .03);
    ctx.stroke();
  }
  if (filter === 3) {
    for (let i = -3; i <= 3; i++) {
      const x = i * w * .16, y = up + i * i * w * .014;
      for (let p = 0; p < 5; p++) circle(x + Math.cos(p * 1.26) * w * .05, y + Math.sin(p * 1.26) * w * .05, w * .045, i % 2 ? '#ffd1e0' : '#c9b6ff');
      circle(x, y, w * .035, '#ffc93c');
    }
  }
  ctx.restore();
}
