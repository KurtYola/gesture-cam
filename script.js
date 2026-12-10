const VERSION = 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14';
const MODEL = 'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task';
const $ = id => document.getElementById(id);
const video = $('video'), stage = $('stage'), canvas = $('overlay'), ctx = canvas.getContext('2d');

// Stacking order. win = live camera window as [x, y, width, height] fractions.
const STYLES = [
  { color: '#e3163d', win: [.3, .2, .4, .6], title: 'ON AIR', ink: '#fff' },
  { color: '#8c7fd0', win: [.08, .2, .84, .72], title: 'Side A', ink: '#14151a' },
  { color: '#f1f0ec', win: [.12, .22, .76, .66], title: 'Still Life', ink: '#14151a' },
  { color: '#4f78a8', win: [.08, .08, .84, .72], title: 'Afterglow', ink: '#fff' }
];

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
      video: { facingMode: { ideal: facing }, width: { ideal: 1280 }, height: { ideal: 720 } } });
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
  frame = null;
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
    frame = anchor = null;
    if (now - closeSince > 400) reset();
    $('gesture').textContent = fists ? 'Fist: clear' : 'Hands together: clear';
    return;
  }
  closeSince = 0;
  if (hands.length === 2) {
    const [a, b] = hands.map(h => h.palm);
    const w = Math.max(unit * .3, Math.abs(a.x - b.x) * .85);
    const h = Math.max(unit * .3, Math.abs(a.y - b.y), w * .6);
    const target = { x: (a.x + b.x) / 2, y: (a.y + b.y) / 2, w, h };
    if (!frame) frame = { ...target };
    for (const k in target) frame[k] += (target[k] - frame[k]) * .3;

    const moved = (p, q) => Math.abs(p.x - q.x) + Math.abs(p.y - q.y) + Math.abs(p.w - q.w) + Math.abs(p.h - q.h);
    if (!anchor || moved(frame, anchor) > unit * .09) { anchor = { ...frame }; stillSince = now; }
    const fresh = !last || moved(frame, last) > unit * .18;
    const progress = Math.min(1, (now - stillSince) / 650);
    frame.progress = fresh && layers.length < STYLES.length ? progress : 0;
    if (layers.length === STYLES.length) label = 'Stack full: bring hands together';
    else label = fresh ? 'Hold still' : 'Move for the next layer';
    if (fresh && progress === 1 && layers.length < STYLES.length) {
      last = { ...frame };
      layers.push({ ...frame, style: STYLES[layers.length], born: now });
    }
  } else frame = anchor = null;
  $('gesture').textContent = label;
}

function drawLayer(layer, now) {
  const c = cover(), s = layer.style;
  const t = Math.min(1, (now - layer.born) / 350);
  const pop = 1 + 2.7 * Math.pow(t - 1, 3) + 1.7 * Math.pow(t - 1, 2);
  const w = layer.w * (.6 + .4 * pop), h = layer.h * (.6 + .4 * pop);
  const x = layer.x - w / 2, y = layer.y - h / 2;
  ctx.save();
  ctx.globalAlpha = Math.min(1, t * 3);
  ctx.shadowColor = '#0009';
  ctx.shadowBlur = 24;
  ctx.shadowOffsetY = 10;
  ctx.fillStyle = s.color;
  ctx.fillRect(x, y, w, h);
  ctx.shadowColor = 'transparent';
  const [fx, fy, fw, fh] = s.win;
  ctx.beginPath();
  ctx.rect(x + w * fx, y + h * fy, w * fw, h * fh);
  ctx.strokeStyle = '#f4c64e';
  ctx.lineWidth = 3;
  ctx.stroke();
  ctx.clip();
  if (c.mirror) { ctx.translate(c.W, 0); ctx.scale(-1, 1); }
  ctx.drawImage(video, c.x, c.y, c.w, c.h);
  ctx.restore();
  ctx.fillStyle = s.ink;
  ctx.font = '900 ' + Math.round(Math.min(w, h) * .11) + 'px Georgia, serif';
  ctx.fillText(s.title, x + w * .08, y + h * (s.win[1] > .15 ? .15 : .94));
}

function loop(now) {
  if (video.readyState >= 2) {
    if (tracker && enabled && video.currentTime !== lastVideoTime) {
      lastVideoTime = video.currentTime;
      hands = tracker.detectForVideo(video, performance.now()).landmarks.map(readHand);
      update(now);
    }
    const W = stage.clientWidth, H = stage.clientHeight, d = window.devicePixelRatio || 1;
    if (canvas.width !== Math.round(W * d) || canvas.height !== Math.round(H * d)) {
      canvas.width = Math.round(W * d);
      canvas.height = Math.round(H * d);
    }
    ctx.setTransform(d, 0, 0, d, 0, 0);
    ctx.clearRect(0, 0, W, H);
    layers.forEach(l => drawLayer(l, now));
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
function reset() { layers = []; last = anchor = null; }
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
