const VERSION = 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14';
const MODEL = 'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task';

const $ = id => document.getElementById(id);
const video = $('video'), stage = $('stage'), overlay = $('overlay'), ctx = overlay.getContext('2d');
const redEl = $('red');
const cards = [...document.querySelectorAll('.card')].map((el, i) => ({
  el, i, x: 0, y: 0, dragX: 0, dragY: 0, w: 0, h: 0
}));
// Optional own portraits: assets/portrait1.jpg to portrait3.jpg replace the live feed.
cards.forEach(c => {
  const img = new Image();
  img.onload = () => c.img = img;
  img.src = `assets/portrait${c.i + 1}.jpg`;
});

let stream, tracker, loading, raf, session = 0, facing = 'user';
let enabled = true, lastVideoTime = -1, lastTime = 0, hands = [];
let order = [0, 1, 2], showRed = false, showCards = false, userScale = 1, expand = 1;
let box = null, redPos = null, grab = null, pinching = [], prevSpread = 0;
let candidate = '', since = 0, fired = '', lastFire = 0, waveTrail = [], lastWave = 0, spreadTrail = [];

/* ---------- camera ---------- */
async function startCamera() {
  const id = ++session;
  stopTracks();
  $('start').disabled = true;
  $('stop').disabled = false;
  try {
    if (!window.isSecureContext || !navigator.mediaDevices?.getUserMedia)
      throw new Error('Camera needs HTTPS or localhost.');
    say('Waiting for camera permission...');
    const s = await navigator.mediaDevices.getUserMedia({
      audio: false,
      video: { facingMode: { ideal: facing }, width: { ideal: 1280 }, height: { ideal: 720 } }
    });
    if (id !== session) return s.getTracks().forEach(t => t.stop());
    stream = s;
    video.srcObject = s;
    await video.play();
    const actual = s.getVideoTracks()[0].getSettings().facingMode || facing;
    video.classList.toggle('mirror', actual !== 'environment');
    $('switch').disabled = false;
    lastVideoTime = -1;
    raf = requestAnimationFrame(loop);
    say('Loading hand tracking...');
    await loadTracker();
    if (id === session) { say(''); $('gesture').textContent = enabled ? 'No hands' : 'Gestures off'; }
  } catch (e) {
    if (id !== session) return;
    const errors = {
      NotAllowedError: 'Camera blocked. Allow camera access in site settings, then press Start.',
      NotFoundError: 'No camera found on this device.',
      NotReadableError: 'The camera is busy. Close other camera apps and retry.'
    };
    const text = errors[e.name] || `Could not start: ${e.message}`;
    stopCamera();
    say(text);
  }
}
function stopTracks() {
  cancelAnimationFrame(raf);
  stream?.getTracks().forEach(t => t.stop());
  stream = null;
  video.srcObject = null;
}
function stopCamera() {
  session++;
  stopTracks();
  resetEffect();
  document.querySelectorAll('.fx').forEach(el => el.classList.remove('on', 'off'));
  hands = [];
  ctx.clearRect(0, 0, overlay.width, overlay.height);
  $('start').disabled = false;
  $('stop').disabled = $('switch').disabled = true;
  $('gesture').textContent = 'Camera off';
  say('Camera stopped.');
}
function loadTracker() {
  loading ||= (async () => {
    const { FilesetResolver, HandLandmarker } = await import(`${VERSION}/vision_bundle.mjs`);
    const files = await FilesetResolver.forVisionTasks(`${VERSION}/wasm`);
    const make = delegate => HandLandmarker.createFromOptions(files, {
      baseOptions: { modelAssetPath: MODEL, delegate },
      runningMode: 'VIDEO', numHands: 2,
      minHandDetectionConfidence: .6, minTrackingConfidence: .5
    });
    tracker = await make('GPU').catch(() => make('CPU'));
  })().catch(e => { loading = null; throw e; });
  return loading;
}

/* ---------- geometry and gestures ---------- */
const dist = (a, b) => Math.hypot(a.x - b.x, a.y - b.y);
const mid = pts => ({
  x: pts.reduce((s, p) => s + p.x, 0) / pts.length,
  y: pts.reduce((s, p) => s + p.y, 0) / pts.length
});
// Landmark (0..1) to screen pixels, matching object-fit: cover and mirroring.
function toScreen(p) {
  const W = stage.clientWidth, H = stage.clientHeight;
  const k = Math.max(W / video.videoWidth, H / video.videoHeight);
  const w = video.videoWidth * k, h = video.videoHeight * k;
  const x = p.x * w - (w - W) / 2;
  return { x: video.classList.contains('mirror') ? W - x : x, y: p.y * h - (h - H) / 2 };
}
function readHand(landmarks, i) {
  const p = landmarks.map(toScreen);
  const size = dist(p[0], p[9]) || 1;
  const up = [[8, 6], [12, 10], [16, 14], [20, 18]].map(([t, j]) => dist(p[t], p[0]) > dist(p[j], p[0]) * 1.15);
  const [index, middle, ring, pinky] = up;
  const gap = dist(p[4], p[8]) / size;
  // Hysteresis: easier to keep a pinch than to start one.
  pinching[i] = gap < (pinching[i] ? .55 : .3) && dist(p[8], p[0]) > size * 1.1;
  let pose = '';
  if (pinching[i]) pose = 'pinch';
  else if (up.every(Boolean)) pose = 'open';
  else if (!up.some(Boolean)) pose = 'fist';
  else if (index && middle && !ring && !pinky) pose = 'peace';
  else if (index && !middle && !ring && !pinky && p[8].y < p[5].y) pose = 'point';
  return { p, size, pose, palm: mid([p[0], p[5], p[17]]), tip: mid([p[4], p[8]]) };
}
function isWave(now) {
  const h = hands.find(h => h.pose === 'open');
  if (!h || hands.length > 1) { waveTrail = []; return false; }
  waveTrail.push({ x: h.palm.x, t: now });
  waveTrail = waveTrail.filter(s => now - s.t < 1100);
  let dir = 0, turns = 0, edge = waveTrail[0].x;
  for (const { x } of waveTrail) {
    if (dir && (x - edge) * dir > 0) edge = x;
    else if (Math.abs(x - edge) > h.size * .45) {
      if (dir) turns++;
      dir = Math.sign(x - edge);
      edge = x;
    }
  }
  return turns >= 2;
}
const LABELS = { open: 'Open palm', fist: 'Closed fist', peace: 'Peace sign', point: 'One finger up',
  pinch: 'Pinch', both: 'Both palms open', raised: 'Two hands raised' };

function recognise(now) {
  const two = hands.length === 2;
  const has = pose => hands.some(h => h.pose === pose);
  let g = '';
  if (has('pinch')) g = 'pinch';
  else if (two && hands.every(h => h.pose === 'open')) g = 'both';
  else if (has('fist')) g = 'fist';
  else if (has('peace')) g = 'peace';
  else if (has('point')) g = 'point';
  else if (has('open')) g = 'open';
  else if (two && hands.every(h => h.palm.y < stage.clientHeight * .6)) g = 'raised';

  if (g !== candidate) { candidate = g; since = now; }
  // Hold 250 ms, fire once per new pose, with a cooldown.
  if (now - since > 250 && g !== fired && now - lastFire > 600) {
    fired = g;
    if (g) lastFire = now;
    if (g === 'open' || g === 'both') showRed = true;
    if (g === 'peace') showCards = true;
    if (g === 'fist') resetEffect();
  }
  expand = fired === 'both' ? 1.3 : 1;
  let label = LABELS[g] || (hands.length ? 'Hand detected' : 'No hands');

  if (isWave(now) && now - lastWave > 1200) {
    lastWave = now;
    waveTrail = [];
    if (showCards) order.push(order.shift());
  }
  if (now - lastWave < 700) label = 'Wave';

  // Distance between hands resizes the effect.
  if (two) {
    const spread = dist(hands[0].palm, hands[1].palm);
    if (prevSpread > 40 && !has('pinch') && !has('fist'))
      userScale = Math.min(1.8, Math.max(.55, userScale * spread / prevSpread));
    prevSpread = spread;
    spreadTrail.push({ spread, t: now });
    spreadTrail = spreadTrail.filter(s => now - s.t < 350);
    const change = spread - spreadTrail[0].spread;
    if (Math.abs(change) > 45) label = change > 0 ? 'Hands moving apart' : 'Hands moving closer';
  } else { prevSpread = 0; spreadTrail = []; }
  $('gesture').textContent = label;
}

/* ---------- rendering ---------- */
function setOn(el, on) {
  if (on) { el.classList.add('on'); el.classList.remove('off'); }
  else if (el.classList.contains('on')) el.classList.replace('on', 'off');
}
function place(el, x, y, w, h, extra = '') {
  el.style.width = w + 'px';
  el.style.height = h + 'px';
  el.style.transform = `translate3d(${x - w / 2}px,${y - h / 2}px,0) ${extra}`;
}
function drawPhoto(canvas, img) {
  const w = img?.width || video.videoWidth, h = img?.height || video.videoHeight;
  const side = Math.min(w, h) * (img ? 1 : .7);
  const g = canvas.getContext('2d');
  g.save();
  if (!img && video.classList.contains('mirror')) { g.translate(240, 0); g.scale(-1, 1); }
  g.drawImage(img || video, (w - side) / 2, (h - side) * .35, side, side, 0, 0, 240, 240);
  g.restore();
}
function drawTracking(ease, now) {
  const W = stage.clientWidth, H = stage.clientHeight, d = devicePixelRatio || 1;
  if (overlay.width !== Math.round(W * d) || overlay.height !== Math.round(H * d)) {
    overlay.width = Math.round(W * d);
    overlay.height = Math.round(H * d);
  }
  ctx.setTransform(d, 0, 0, d, 0, 0);
  ctx.clearRect(0, 0, W, H);
  if (!hands.length) { box = null; return; }
  const pts = hands.flatMap(h => h.p), xs = pts.map(p => p.x), ys = pts.map(p => p.y);
  const target = [Math.min(...xs) - 14, Math.min(...ys) - 14, Math.max(...xs) + 14, Math.max(...ys) + 14];
  box = box ? box.map((v, i) => v + (target[i] - v) * ease) : target;
  const pulse = Math.sin(now / 180) * 2;
  const [l, t, r, b] = box;
  ctx.strokeStyle = ctx.fillStyle = '#6dff5a';
  ctx.lineWidth = 1.2;
  ctx.strokeRect(l - pulse, t - pulse, r - l + pulse * 2, b - t + pulse * 2);
  pts.forEach(p => ctx.fillRect(p.x - 1.5, p.y - 1.5, 3, 3));
}
function animate(now, dt) {
  const W = stage.clientWidth, H = stage.clientHeight, unit = Math.min(W, H);
  const ease = 1 - Math.exp(-dt * 12);
  drawTracking(ease, now);
  const anchor = hands.length ? mid(hands.map(h => h.palm)) : { x: W / 2, y: H / 2 };
  const scale = userScale * expand;

  setOn(redEl, showRed);
  const rw = Math.min(W * .92, unit * .8 * scale), rh = rw * .64;
  const goal = { x: W / 2 + (anchor.x - W / 2) * .35, y: H / 2 + (anchor.y - H / 2) * .35 };
  if (!redPos || !showRed) redPos = showRed ? goal : null;
  else { redPos.x += (goal.x - redPos.x) * ease; redPos.y += (goal.y - redPos.y) * ease; }
  if (redPos) {
    place(redEl, redPos.x, redPos.y, rw, rh);
    drawPhoto(redEl.querySelector('canvas'));
  }

  // Pinch grabs the topmost card under the fingers.
  const pinch = hands.find(h => h.pose === 'pinch');
  if (!pinch || !showCards) grab = null;
  else if (!grab) {
    const c = [...order].reverse().map(i => cards[i])
      .find(c => Math.abs(pinch.tip.x - c.x) < c.w / 2 && Math.abs(pinch.tip.y - c.y) < c.h / 2);
    if (c) {
      grab = { c, dx: c.x - pinch.tip.x, dy: c.y - pinch.tip.y };
      order = [...order.filter(i => i !== c.i), c.i];
    }
  }
  order.forEach((i, depth) => {
    const c = cards[i];
    const w = Math.min(W * .7, unit * .46 * scale), h = w * 1.28;
    const fan = depth - 1;
    let tx = anchor.x + fan * w * .3 + c.dragX;
    let ty = anchor.y - fan * w * .06 + c.dragY + Math.sin(now / 600 + i) * 4;
    tx = Math.min(W - w * .3, Math.max(w * .3, tx));
    ty = Math.min(H - h * .3, Math.max(h * .3, ty));
    if (grab?.c === c) {
      tx = pinch.tip.x + grab.dx;
      ty = pinch.tip.y + grab.dy;
      c.dragX = tx - anchor.x - fan * w * .3;
      c.dragY = ty - anchor.y + fan * w * .06;
    }
    if (!c.el.classList.contains('on') && showCards) { c.x = tx; c.y = ty; }
    setOn(c.el, showCards);
    if (!showCards) { tx = c.x; ty = c.y; }
    const vx = (tx - c.x) * ease;
    c.x += vx; c.y += (ty - c.y) * ease; c.w = w; c.h = h;
    const tilt = fan * 3 + Math.max(-8, Math.min(8, vx * .4));
    place(c.el, c.x, c.y, w, h, `rotate(${tilt}deg)`);
    c.el.style.zIndex = depth;
    c.el.style.filter = Math.abs(vx) > 12 ? 'blur(1.5px)' : 'none';
    if (showCards) drawPhoto(c.el.querySelector('canvas'), c.img);
  });
}
function loop(now) {
  const dt = Math.min(.05, (now - lastTime) / 1000 || .016);
  lastTime = now;
  if (video.readyState >= 2) {
    if (tracker && enabled && video.currentTime !== lastVideoTime) {
      lastVideoTime = video.currentTime;
      hands = tracker.detectForVideo(video, performance.now()).landmarks.map(readHand);
      recognise(now);
    }
    animate(now, dt);
  }
  raf = requestAnimationFrame(loop);
}

/* ---------- controls ---------- */
function say(text) { $('message').textContent = text; }
function resetEffect() {
  showRed = showCards = false;
  userScale = expand = 1;
  order = [0, 1, 2];
  grab = null;
  cards.forEach(c => c.dragX = c.dragY = 0);
}
$('start').onclick = startCamera;
$('stop').onclick = stopCamera;
$('switch').onclick = () => { facing = facing === 'user' ? 'environment' : 'user'; hands = []; startCamera(); };
$('toggle').onclick = e => {
  enabled = !enabled;
  e.target.textContent = `Gestures: ${enabled ? 'on' : 'off'}`;
  hands = []; pinching = []; fired = candidate = '';
  $('gesture').textContent = enabled ? 'No hands' : 'Gestures off';
};
$('reset').onclick = resetEffect;
$('full').onclick = () => {
  if (document.fullscreenElement) document.exitFullscreen();
  else if ($('app').requestFullscreen) $('app').requestFullscreen().catch(() => say('Fullscreen was refused.'));
  else say('This browser has no fullscreen. On iPhone, use Share, then Add to Home Screen.');
};
