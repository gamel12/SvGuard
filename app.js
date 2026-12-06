/* ═══════════════════════════════════════════════════
   SVGuard v2 — app.js
   Fitur: Alarm · Evidence · Owner Tracking · In-Use Detection
   ═══════════════════════════════════════════════════ */
'use strict';

// ── State ────────────────────────────────────────────
let model              = null;
let stream             = null;
let detecting          = false;
let alarmEnabled       = true;
let alarmPlaying       = false;
let alertTimeSec       = 10;
let ownerRadiusPct     = 0.20;   // 20% of frame width = "near" threshold
let threshold          = 0.40;
let stationaryObjs     = {};     // key → item state object
let totalAlerts        = 0;
let totalEvidence      = 0;
let sessionStart       = null;
let durationTimer      = null;
let loopHandle         = null;
let frameCount         = 0;
let fpsCounter         = 0;
let fpsTimer           = 0;
let audioCtx           = null;
let alarmInterval      = null;
let currentEvidenceUrl = null;

// ── Whitelist state ───────────────────────
// Set berisi class COCO (misal 'chair','laptop') yang di-whitelist by category
let whitelist = new Set();
// Map posisi spesifik yang di-scan langsung dari video: key → {class, label, bbox, ts}
let whitelistPositions = {};
let wlScanActive = false;

// ── Suspicious behavior state ─────────────
// Lacak setiap orang berdasarkan posisi grid (key → data)
let personTracks     = {};   // key → { positions[], firstSeen, zonesVisited, lastAlerted, suspScore, label }
let suspAlertCount   = 0;    // total alert perilaku mencurigakan
let suspTrackMaxSec  = 30;   // berapa detik riwayat posisi disimpan
let suspEnabled      = true; // bisa dimatikan user

// Ambang batas perilaku
const SUSP = {
  PACE_ZONE_COUNT   : 3,    // masuk ≥N zona berbeda = mondar-mandir
  PACE_MIN_SEC      : 8,    // dalam waktu N detik
  LINGER_NEAR_ITEM  : 12,   // diam dekat barang orang lain N detik
  APPROACH_THEN_LEAVE: 5,   // mendekati lalu pergi dalam N detik
  ZONE_GRID         : 80,   // ukuran grid zona (px)
};

// Key unik untuk melacak orang berdasarkan posisi (grid lebih kasar dari item)
function personKey(bbox) {
  const c = center(bbox);
  return `P_${Math.round(c.x / 60) * 60}_${Math.round(c.y / 60) * 60}`;
}

// ── Zone state ────────────────────────────
let zones       = [];        // [{id, label, x, y, w, h, color, active}]
let zoneCounter = 0;
let zoneMode    = false;     // apakah sedang dalam mode gambar zona
let zoneDrawing = false;     // sedang drag
let zoneStart   = null;      // {x,y} titik awal drag (koordinat video)
let zoneCurrent = null;      // rect sementara saat drag

// Warna zona yang tersedia (siklus)
const ZONE_COLORS = [
  '#5ab4ff','#3dd68c','#f5a623','#c084fc','#f472b6','#34d399','#fbbf24'
];

// Canvas zona (overlay di atas canvas deteksi)
const zoneCanvas = document.getElementById('zoneCanvas');
const zoneCtx    = zoneCanvas.getContext('2d');

// ── People counter state ──────────────────
let peopleCountNow    = 0;   // jumlah orang di frame saat ini
let peoplePeak        = 0;   // tertinggi sepanjang sesi
let peopleSamples     = [];  // array hitungan per detik (max 60)
let peopleTotal       = 0;   // akumulasi untuk rata-rata
let peopleSampleCount = 0;
let aloneItemsCount   = 0;   // barang tanpa orang dekat
let lastSampleTime    = 0;   // kapan terakhir sample diambil
let crowdAlertShown   = false;
let lastPredictions   = [];   // hasil deteksi frame terakhir, dipakai oleh wl scan

// ── Crowd surge state ─────────────────────
let crowdHistory      = [];   // [{count, t}] — riwayat jumlah orang per detik
let crowdSurgeActive  = false;// apakah surge sedang aktif
let crowdSurgeAlerted = false;// sudah alert untuk surge ini
let lastCrowdSample   = 0;    // timestamp sample terakhir
let crowdSurgeEnabled = true;

const CROWD = {
  WINDOW_SEC   : 10,   // jendela waktu pengamatan (detik)
  SURGE_DELTA  : 3,    // kenaikan jumlah orang dalam window = surge
  SURGE_RATIO  : 2.0,  // atau rasio × lipat dari rata-rata
  DISPERSE_DELTA: 3,   // penurunan cepat = dispersi mencurigakan
  MIN_PEOPLE   : 2,    // minimum orang agar surge bisa terpicu
  COOLDOWN_SEC : 20,   // jeda minimum antar alert surge
};
let lastSurgeAlertTime = 0;

const FRAMES_PER_SEC = 5;

// Barang yang bisa "tertinggal"
const ITEM_CATEGORIES = new Set([
  'backpack','handbag','suitcase','umbrella','cell phone',
  'laptop','book','bottle','cup','bowl','knife','fork','spoon',
  'scissors','remote','keyboard','mouse','vase','clock',
  'sports ball','frisbee','skateboard','tennis racket','wine glass','camera'
]);

const LABEL_ID = {
  'backpack':'Tas Ransel','handbag':'Tas Tangan','suitcase':'Koper',
  'umbrella':'Payung','cell phone':'Ponsel','laptop':'Laptop',
  'book':'Buku','bottle':'Botol','cup':'Gelas','bowl':'Mangkuk',
  'knife':'Pisau','fork':'Garpu','spoon':'Sendok','scissors':'Gunting',
  'remote':'Remote','keyboard':'Keyboard','mouse':'Mouse',
  'vase':'Vas','clock':'Jam','sports ball':'Bola','frisbee':'Frisbee',
  'skateboard':'Skateboard','tennis racket':'Raket',
  'wine glass':'Gelas Anggur','camera':'Kamera',
  'person':'Orang','chair':'Kursi','couch':'Sofa','tv':'TV',
  'car':'Mobil','bicycle':'Sepeda','motorcycle':'Motor'
};

const video  = document.getElementById('videoEl');
const canvas = document.getElementById('canvasEl');
const ctx    = canvas.getContext('2d');

// ── Init ─────────────────────────────────────────────
window.addEventListener('load', async () => {
  sysLog('Memuat model AI...', 'info');
  animateLoadBar();
  try {
    model = await cocoSsd.load({ base: 'mobilenet_v2' });
    document.getElementById('globalLoading').style.display = 'none';
    setpill('modelPill', 'active', 'MODEL: SIAP');
    sysLog('Model AI berhasil dimuat', 'ok');
  } catch (e) {
    document.getElementById('globalLoading').innerHTML =
      `<div style="font-family:var(--mono);color:#ff5f5f;font-size:12px;letter-spacing:2px;text-align:center">
        ⚠ GAGAL MEMUAT MODEL<br>
        <span style="font-size:10px;opacity:.6">${e.message}</span>
       </div>`;
    sysLog('Gagal memuat model: ' + e.message, 'err');
  }
});

function animateLoadBar() {
  const bar = document.getElementById('loadingBar');
  if (!bar) return;
  const steps = [20, 45, 65, 80, 92, 100];
  let i = 0;
  const iv = setInterval(() => {
    if (i >= steps.length) { clearInterval(iv); return; }
    bar.style.width = steps[i++] + '%';
  }, 500);
}

// ── Camera ───────────────────────────────────────────
async function toggleCamera() {
  const btn = document.getElementById('btnCam');
  if (!stream) {
    try {
      stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 1280 }, height: { ideal: 720 } }, audio: false
      });
      video.srcObject = stream;
      video.style.display = 'block';
      document.getElementById('noCam').style.display = 'none';
      document.getElementById('scanAnim').style.display = 'block';
      document.getElementById('objCounter').style.display = 'block';
      document.getElementById('fpsBadge').style.display = 'block';
      setpill('camPill', 'active', 'CAM: ON');
      setHud('KAMERA AKTIF — SIAP DETEKSI');
      btn.textContent = '⏹ Matikan Kamera';
      document.getElementById('btnDetect').disabled    = false;
      document.getElementById('btnBgCapture').disabled = false;
      video.onloadedmetadata = () => {
        canvas.width  = video.videoWidth;
        canvas.height = video.videoHeight;
        syncZoneCanvas();
      };
      fpsTimer = Date.now();
      sysLog('Kamera berhasil diaktifkan', 'ok');
    } catch (e) {
      sysLog('Akses kamera ditolak: ' + e.message, 'err');
      alert('Tidak dapat mengakses kamera. Pastikan izin sudah diberikan.');
    }
  } else {
    if (detecting) toggleDetection();
    stream.getTracks().forEach(t => t.stop());
    stream = null;
    video.style.display = 'none';
    video.srcObject = null;
    document.getElementById('noCam').style.display = 'flex';
    document.getElementById('scanAnim').style.display = 'none';
    document.getElementById('objCounter').style.display = 'none';
    document.getElementById('fpsBadge').style.display = 'none';
    document.getElementById('alertBanner').classList.remove('show');
    setpill('camPill', 'off', 'CAM: OFF');
    setHud('SISTEM STANDBY');
    btn.textContent = '▶ Aktifkan Kamera';
    document.getElementById('btnDetect').disabled    = true;
    document.getElementById('btnBgCapture').disabled = true;
    clearBackground();
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    sysLog('Kamera dimatikan', 'info');
  }
}

// ── Detection toggle ─────────────────────────────────
function toggleDetection() {
  const btn = document.getElementById('btnDetect');
  if (!detecting) {
    detecting    = true;
    sessionStart = Date.now();
    durationTimer = setInterval(updateDuration, 1000);
    btn.textContent = '⏹ Hentikan Deteksi';
    setpill('detPill', 'active', 'DETEKSI: ON');
    setHud('DETEKSI AKTIF — MEMANTAU AREA');
    stationaryObjs = {};
    sysLog('Deteksi dimulai', 'ok');
    runLoop();
  } else {
    detecting = false;
    clearInterval(durationTimer);
    clearTimeout(loopHandle);
    btn.textContent = '⬡ Mulai Deteksi';
    setpill('detPill', 'off', 'DETEKSI: OFF');
    setHud('DETEKSI DIHENTIKAN');
    document.getElementById('alertBanner').classList.remove('show');
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    stationaryObjs = {};
    pendingItems   = {};
    stopAlarm();
    resetPeopleCounter();
    resetSuspicious();
    resetCrowdSurge();
    sysLog('Deteksi dihentikan', 'info');
  }
}

// ── Main detection loop ──────────────────────────────
async function runLoop() {
  if (!detecting || !model) return;

  if (video.readyState >= 2) {
    canvas.width  = video.videoWidth  || canvas.width;
    canvas.height = video.videoHeight || canvas.height;
    try {
      const preds = await model.detect(video, 16, threshold);
      lastPredictions = preds;
      frameCount++;
      fpsCounter++;

      const now = Date.now();
      if (now - fpsTimer >= 1000) {
        document.getElementById('fpsBadge').textContent = `${fpsCounter} FPS`;
        fpsCounter = 0;
        fpsTimer   = now;
      }

      // Pisahkan orang vs barang dari hasil deteksi
      const persons = preds.filter(p => p.class === 'person');
      const items   = preds.filter(p => ITEM_CATEGORIES.has(p.class));

      analyzeOwnership(items, persons);
      if (suspEnabled) analyzeSuspicious(persons, items);
      if (crowdSurgeEnabled) analyzeCrowdSurge(persons);
      drawScene(items, persons);
      updatePeopleCounter(persons, items);

      const total = preds.length;
      document.getElementById('objCounter').textContent = `${items.length} barang · ${persons.length} orang`;
      document.getElementById('statCurrent').textContent = total;
    } catch (_) {}
  }

  loopHandle = setTimeout(runLoop, 200);
}

// ── Helper geometri ──────────────────────────────────

// Tengah bounding box
function center(bbox) {
  return { x: bbox[0] + bbox[2] / 2, y: bbox[1] + bbox[3] / 2 };
}

// Jarak antara dua titik
function dist(a, b) {
  return Math.sqrt((a.x - b.x) ** 2 + (a.y - b.y) ** 2);
}

// Cek apakah dua bbox beririsan (overlap) atau sangat dekat
function isOverlapping(bboxA, bboxB, margin = 0) {
  const [ax, ay, aw, ah] = bboxA;
  const [bx, by, bw, bh] = bboxB;
  return !(ax + aw + margin < bx ||
           bx + bw + margin < ax ||
           ay + ah + margin < by ||
           by + bh + margin < ay);
}

// Cari orang terdekat dengan suatu item, kembalikan {person, distance}
function nearestPerson(itemBbox, persons) {
  if (!persons.length) return null;
  const ic = center(itemBbox);
  let best = null, bestD = Infinity;
  persons.forEach(p => {
    const d = dist(ic, center(p.bbox));
    if (d < bestD) { bestD = d; best = p; }
  });
  return { person: best, distance: bestD };
}

// ═══════════════════════════════════════════════
// PERBAIKAN AKURASI DETEKSI
// 1. IoU tracking  — ganti grid 50px kasar
// 2. Background subtraction — frame referensi awal
// 3. Multi-frame confirmation — konfirmasi 3 frame
// 4. Countdown timer per barang
// ═══════════════════════════════════════════════

// ── 1. IoU Tracking ─────────────────────────────────
// Hitung Intersection over Union dua bbox
function calcIoU(bboxA, bboxB) {
  const [ax, ay, aw, ah] = bboxA;
  const [bx, by, bw, bh] = bboxB;
  const ix = Math.max(0, Math.min(ax + aw, bx + bw) - Math.max(ax, bx));
  const iy = Math.max(0, Math.min(ay + ah, by + bh) - Math.max(ay, by));
  const inter = ix * iy;
  if (inter === 0) return 0;
  return inter / (aw * ah + bw * bh - inter);
}

// Cari objek yang sudah ada di stationaryObjs yang paling cocok dengan
// prediksi baru menggunakan IoU ≥ threshold (0.35)
const IOU_THRESHOLD = 0.35;
const MAX_MISSED_FRAMES = 12; // toleransi deteksi putus-putus (~3 detik pada 4 FPS)

function findMatchingKey(pred) {
  let bestKey   = null;
  let bestScore = IOU_THRESHOLD;
  Object.entries(stationaryObjs).forEach(([k, obj]) => {
    const iou = calcIoU(pred.bbox, obj.bbox);
    // kelas sama: IoU >= 0.35; kelas beda (AI ragu-ragu): wajib IoU >= 0.6
    const need = (obj.label === pred.class) ? IOU_THRESHOLD : 0.6;
    if (iou >= need && iou > bestScore) { bestScore = iou; bestKey = k; }
  });
  return bestKey;
}

// Key unik per item — TETAP dipakai untuk inisialisasi awal
function objKey(pred) {
  const [x, y] = pred.bbox;
  return `${pred.class}_${Math.round(x / 50) * 50}_${Math.round(y / 50) * 50}`;
}

// ── 2. Background Subtraction ────────────────────────
let bgFrame        = null;   // ImageData frame referensi
let bgReady        = false;  // apakah bg sudah diambil
let bgCaptureMode  = false;  // sedang menunggu capture manual
let bgThreshold    = 30;     // sensitivitas perbedaan piksel (0-255)
let bgEnabled      = true;   // bisa dimatikan user
let bgCanvas       = null;   // canvas offscreen untuk diff
let bgCtx          = null;

// Ambil frame referensi dari video saat ini
function captureBackground() {
  if (!stream || video.readyState < 2) {
    sysLog('Kamera belum siap untuk capture background', 'err');
    return;
  }
  if (!bgCanvas) {
    bgCanvas = document.createElement('canvas');
    bgCtx    = bgCanvas.getContext('2d');
  }
  bgCanvas.width  = video.videoWidth;
  bgCanvas.height = video.videoHeight;
  bgCtx.drawImage(video, 0, 0);
  bgFrame = bgCtx.getImageData(0, 0, bgCanvas.width, bgCanvas.height);
  bgReady = true;

  setpill('bgPill', 'active', 'BG: SIAP');
  document.getElementById('btnBgCapture').textContent  = '📷 Perbarui Referensi';
  document.getElementById('btnBgClear').style.display   = 'inline-block';
  sysLog(`Background referensi diambil (${bgCanvas.width}×${bgCanvas.height})`, 'ok');
}

function clearBackground() {
  bgFrame = null; bgReady = false;
  setpill('bgPill', 'off', 'BG: OFF');
  document.getElementById('btnBgClear').style.display  = 'none';
  document.getElementById('btnBgCapture').textContent  = '📷 Ambil Frame Referensi';
  sysLog('Background referensi dihapus', 'info');
}

function toggleBgSubtraction() {
  bgEnabled = !bgEnabled;
  const btn = document.getElementById('btnBgToggle');
  if (btn) btn.textContent = bgEnabled ? 'BG Sub: ON' : 'BG Sub: OFF';
  if (!bgEnabled) setpill('bgPill', 'off', 'BG: OFF');
  else if (bgReady) setpill('bgPill', 'active', 'BG: SIAP');
  sysLog(`Background subtraction ${bgEnabled ? 'aktif' : 'nonaktif'}`, 'info');
}

// Cek apakah area sekitar bbox "berbeda" dari frame referensi
function isSignificantlyDifferentFromBg(bbox) {
  if (!bgReady || !bgEnabled || !bgFrame) return true; // tidak ada bg → anggap semua berbeda
  if (!bgCanvas) return true;

  const [x, y, w, h] = bbox.map(Math.round);
  const fw = bgCanvas.width, fh = bgCanvas.height;

  // Clamp ke batas frame
  const x1 = Math.max(0, x), y1 = Math.max(0, y);
  const x2 = Math.min(fw, x + w), y2 = Math.min(fh, y + h);
  if (x2 <= x1 || y2 <= y1) return true;

  const data = bgFrame.data;
  let diffPixels = 0;
  const totalPixels = (x2 - x1) * (y2 - y1);
  const sampleStep = 4; // sample setiap N piksel untuk performa

  for (let py = y1; py < y2; py += sampleStep) {
    for (let px = x1; px < x2; px += sampleStep) {
      const idx = (py * fw + px) * 4;
      // Ambil warna frame saat ini dari canvas deteksi utama
      // Kita pakai bgCanvas yang kita update tiap detik
      const r = data[idx], g = data[idx + 1], b = data[idx + 2];
      // Bandingkan dengan frame terkini
      if (!bgCanvas._currentData) break;
      const cd  = bgCanvas._currentData.data;
      const dr  = Math.abs(cd[idx] - r);
      const dg  = Math.abs(cd[idx + 1] - g);
      const db  = Math.abs(cd[idx + 2] - b);
      if ((dr + dg + db) / 3 > bgThreshold) diffPixels++;
    }
  }

  const sampledTotal = Math.ceil((x2 - x1) / sampleStep) * Math.ceil((y2 - y1) / sampleStep);
  const diffRatio    = diffPixels / sampledTotal;
  return diffRatio > 0.25; // >25% piksel berbeda = objek baru
}

// Update frame terkini ke bgCanvas untuk dibandingkan
function updateCurrentFrame() {
  if (!bgReady || !bgEnabled || !bgCanvas) return;
  bgCanvas.width  = video.videoWidth  || bgCanvas.width;
  bgCanvas.height = video.videoHeight || bgCanvas.height;
  bgCtx.drawImage(video, 0, 0);
  bgCanvas._currentData = bgCtx.getImageData(0, 0, bgCanvas.width, bgCanvas.height);
}

// ── 3. Multi-frame Confirmation ──────────────────────
// Sebelum objek dimasukkan ke stationaryObjs, konfirmasi dulu
// bahwa objek muncul di N frame berturut-turut
const CONFIRM_FRAMES = 3;
let pendingItems = {}; // key → {count, pred, firstSeen}

function confirmItem(pred) {
  const key = objKey(pred);
  if (!pendingItems[key]) {
    pendingItems[key] = { count: 1, pred, firstSeen: Date.now() };
    return false; // belum terkonfirmasi
  }
  pendingItems[key].count++;
  pendingItems[key].pred = pred; // update bbox terbaru
  return pendingItems[key].count >= CONFIRM_FRAMES;
}

function cleanPendingItems(seenKeys) {
  Object.keys(pendingItems).forEach(k => {
    if (!seenKeys.has(k)) delete pendingItems[k];
  });
}

// ── Ownership & in-use logic ─────────────────────────
/*
  Status setiap barang:
    'with_owner'   — pemilik masih berada dekat/overlap → tidak alert
    'monitoring'   — tidak ada orang dekat, sedang dihitung
    'abandoned'    — sudah melebihi waktu alert → trigger alert
    'in_use'       — orang aktif overlap langsung (memegang/memakai)
*/
function analyzeOwnership(items, persons) {
  const now           = Date.now();
  const framesNeeded  = alertTimeSec * FRAMES_PER_SEC;
  const nearRadius    = canvas.width * ownerRadiusPct;
  const seen          = new Set();
  let hasAlert        = false;

  // Update frame terkini untuk background subtraction
  updateCurrentFrame();

  // Kumpulkan key yang terlihat dari IoU matching
  const matchedKeys = new Set();

  items.forEach(item => {
    if (isWhitelisted(item)) return;
    if (hasActiveZones() && !isInsideAnyZone(center(item.bbox))) return;

    // ── Multi-frame confirmation: barang harus muncul CONFIRM_FRAMES kali ──
    const pendingKey = objKey(item);
    seen.add(pendingKey);
    if (!findMatchingKey(item) && !confirmItem(item)) return; // sudah dilacak → lewati konfirmasi

    // ── Background subtraction: skip jika sama dengan frame referensi ──
    if (bgEnabled && bgReady && !isSignificantlyDifferentFromBg(item.bbox)) return;

    // ── IoU Tracking: cari objek yang sudah ada ──
    let key = findMatchingKey(item);
    if (!key) {
      // Objek benar-benar baru → buat entry dengan key posisi
      key = objKey(item);
    }
    matchedKeys.add(key);

    // Inisialisasi jika belum ada
    if (!stationaryObjs[key]) {
      const np = nearestPerson(item.bbox, persons);
      stationaryObjs[key] = {
        count:        0,
        firstSeen:    now,
        alerted:      false,
        label:        item.class,
        conf:         item.score,
        bbox:         item.bbox,
        ownerBbox:    np ? np.person.bbox : null,
        ownerDist:    np ? np.distance    : null,
        status:       'monitoring',
        confirmCount: CONFIRM_FRAMES, // sudah terkonfirmasi
        // Akurasi tracking
        iouHistory:   [],  // riwayat IoU per frame
        confHistory:  [],  // riwayat confidence
      };
      const lbl = LABEL_ID[item.class] || item.class;
      if (np && np.distance < nearRadius) {
        stationaryObjs[key].status = 'with_owner';
        sysLog(`${lbl} — pemilik teridentifikasi (jarak ${Math.round(np.distance)}px)`, 'ok');
      }
      // Hapus dari pending setelah dikonfirmasi
      delete pendingItems[objKey(item)];
      return;
    }

    const obj = stationaryObjs[key];
    obj.missed = 0;

    // Update bbox dengan smooth interpolation (EWMA) agar tidak jumping
    const alpha = 0.3; // bobot update baru vs lama
    obj.bbox = [
      obj.bbox[0] * (1 - alpha) + item.bbox[0] * alpha,
      obj.bbox[1] * (1 - alpha) + item.bbox[1] * alpha,
      obj.bbox[2] * (1 - alpha) + item.bbox[2] * alpha,
      obj.bbox[3] * (1 - alpha) + item.bbox[3] * alpha,
    ];
    obj.conf = item.score;

    // Rekam IoU dengan prediksi lama untuk estimasi kestabilan
    const iou = calcIoU(item.bbox, obj.bbox);
    obj.iouHistory.push(iou);
    if (obj.iouHistory.length > 10) obj.iouHistory.shift();
    obj.confHistory.push(item.score);
    if (obj.confHistory.length > 10) obj.confHistory.shift();

    const np    = nearestPerson(item.bbox, persons);
    const inUse = persons.some(p => isOverlapping(item.bbox, p.bbox, 10));

    if (inUse) {
      obj.status  = 'in_use';
      obj.count   = 0;
      obj.alerted = false;
      return;
    }

    const ownerNearby = np && np.distance < nearRadius;
    if (ownerNearby) {
      obj.status    = 'with_owner';
      obj.ownerBbox = np.person.bbox;
      obj.ownerDist = np.distance;
      obj.count     = 0;
      obj.alerted   = false;
      return;
    }

    if (obj.status === 'with_owner' || obj.status === 'in_use') {
      const lbl = LABEL_ID[obj.label] || obj.label;
      sysLog(`${lbl} — pemilik meninggalkan barang, memantau...`, 'info');
    }
    obj.status = 'monitoring';
    obj.count++;

    const dwellSec = Math.round((now - obj.firstSeen) / 1000);

    if (obj.count >= framesNeeded && !obj.alerted) {
      obj.alerted = true;
      obj.status  = 'abandoned';
      const lbl   = LABEL_ID[obj.label] || obj.label;
      onAlert(lbl, dwellSec, obj.conf, obj.bbox, obj.ownerBbox);
    }

    if (obj.alerted) hasAlert = true;
  });

  // Bersihkan objek yang tidak cocok dengan IoU maupun tidak terlihat
  Object.keys(stationaryObjs).forEach(k => {
    if (!matchedKeys.has(k)) {
      const o = stationaryObjs[k];
      o.missed = (o.missed || 0) + 1;
      if (o.missed > MAX_MISSED_FRAMES) delete stationaryObjs[k];
    }
  });

  // Bersihkan pending items yang tidak terlihat lagi
  cleanPendingItems(seen);

  document.getElementById('alertBanner').classList.toggle('show', hasAlert);
  setHud(hasAlert ? '⚠ BARANG TERTINGGAL TERDETEKSI!' : 'DETEKSI AKTIF — MEMANTAU AREA');
}

// ── Drawing ──────────────────────────────────────────
function drawScene(items, persons) {
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  const nearRadius   = canvas.width * ownerRadiusPct;
  const framesNeeded = alertTimeSec * FRAMES_PER_SEC;

  // 1. Gambar orang (biru tipis) + overlay mencurigakan
  persons.forEach(p => {
    const [x, y, w, h] = p.bbox;
    const pkey  = personKey(p.bbox);
    const track = personTracks[pkey];
    const susp  = track && track.suspScore >= 1;

    // Warna frame: merah-oranye jika mencurigakan, biru normal
    ctx.strokeStyle = susp ? '#ff8c42' : 'rgba(90,180,255,0.5)';
    ctx.lineWidth   = susp ? 2 : 1.5;
    ctx.fillStyle   = susp ? 'rgba(255,140,66,0.07)' : 'rgba(90,180,255,0.05)';
    ctx.setLineDash([]);
    ctx.strokeRect(x, y, w, h);
    ctx.fillRect(x, y, w, h);

    // Label bar
    ctx.fillStyle = susp ? 'rgba(255,140,66,0.88)' : 'rgba(15,22,45,0.80)';
    ctx.fillRect(x, y - 16, w, 16);
    ctx.fillStyle = susp ? '#1a0800' : '#5ab4ff';
    ctx.font      = 'bold 9px "Space Mono", monospace';

    const suspLabel = susp ? `⚠ ${track.behaviorLabel || 'MENCURIGAKAN'}` : `ORANG  ${Math.round(p.score * 100)}%`;
    ctx.fillText(suspLabel, x + 3, y - 4);

    // Gambar jejak posisi (trail) jika mencurigakan
    if (susp && track && track.positions.length > 1) {
      ctx.beginPath();
      ctx.setLineDash([3, 4]);
      ctx.strokeStyle = 'rgba(255,140,66,0.4)';
      ctx.lineWidth   = 1.5;
      const trail = track.positions.slice(-12);
      trail.forEach((pos, i) => {
        const alpha = (i / trail.length) * 0.6;
        if (i === 0) ctx.moveTo(pos.x, pos.y);
        else ctx.lineTo(pos.x, pos.y);
      });
      ctx.stroke();
      ctx.setLineDash([]);

      // Titik-titik jejak
      trail.forEach((pos, i) => {
        ctx.beginPath();
        ctx.arc(pos.x, pos.y, 2, 0, Math.PI * 2);
        ctx.fillStyle = `rgba(255,140,66,${0.15 + (i / trail.length) * 0.5})`;
        ctx.fill();
      });
    }

    // Sudut oranye jika mencurigakan
    if (susp) {
      const cs = 8;
      ctx.strokeStyle = '#ff8c42'; ctx.lineWidth = 1.5; ctx.setLineDash([]);
      [[x,y,cs,0,0,cs],[x+w,y,-cs,0,0,cs],[x,y+h,cs,0,0,-cs],[x+w,y+h,-cs,0,0,-cs]].forEach(([ax,ay,dx1,dy1,dx2,dy2]) => {
        ctx.beginPath(); ctx.moveTo(ax+dx1,ay+dy1); ctx.lineTo(ax,ay); ctx.lineTo(ax+dx2,ay+dy2); ctx.stroke();
      });
    }
  });

  // 2. Gambar barang
  items.forEach(item => {
    const [x, y, w, h] = item.bbox;

    // Tampilkan barang whitelist dengan overlay khusus (abu-abu dengan tanda ☰)
    if (isWhitelisted(item)) {
      ctx.strokeStyle = 'rgba(85,96,112,0.4)';
      ctx.lineWidth   = 1;
      ctx.fillStyle   = 'rgba(85,96,112,0.04)';
      ctx.setLineDash([3, 5]);
      ctx.strokeRect(x, y, w, h);
      ctx.fillRect(x, y, w, h);
      ctx.setLineDash([]);
      const lbl = LABEL_ID[item.class] || item.class;
      ctx.fillStyle = 'rgba(30,40,60,0.80)';
      ctx.fillRect(x - 0.5, y - 16, w + 1, 16);
      ctx.fillStyle = '#556070';
      ctx.font = '9px "Space Mono", monospace';
      ctx.fillText(`☰ ${lbl} (whitelist)`, x + 3, y - 4);
      return;
    }

    const key    = objKey(item);
    const obj    = stationaryObjs[key];
    const status = obj ? obj.status : 'monitoring';
    const label  = LABEL_ID[item.class] || item.class;
    const conf   = Math.round(item.score * 100);

    let strokeColor, fillColor, tagBg, tagText, dashPattern = [];

    switch (status) {
      case 'in_use':
        // Hijau — sedang dipakai
        strokeColor = '#3dd68c'; fillColor = 'rgba(61,214,140,0.07)';
        tagBg = 'rgba(61,214,140,0.88)'; tagText = '#03301a';
        break;
      case 'with_owner':
        // Kuning muda — pemilik masih dekat
        strokeColor = '#f5a623'; fillColor = 'rgba(245,166,35,0.05)';
        tagBg = 'rgba(245,166,35,0.88)'; tagText = '#1a0f00';
        break;
      case 'abandoned':
        // Merah berkedip — tertinggal, alert aktif
        strokeColor = '#ff5f5f'; fillColor = 'rgba(255,95,95,0.08)';
        tagBg = 'rgba(255,95,95,0.90)'; tagText = '#1a0000';
        dashPattern = [8, 4];
        ctx.lineDashOffset = -frameCount * 0.5;
        break;
      case 'monitoring':
      default:
        // Abu — sedang dipantau, belum ada pemilik
        strokeColor = 'rgba(200,200,200,0.6)'; fillColor = 'rgba(200,200,200,0.04)';
        tagBg = 'rgba(40,50,70,0.85)'; tagText = '#aab4c8';
    }

    ctx.strokeStyle = strokeColor;
    ctx.lineWidth   = status === 'abandoned' ? 2 : 1.5;
    ctx.fillStyle   = fillColor;
    ctx.setLineDash(dashPattern);
    ctx.strokeRect(x, y, w, h);
    ctx.fillRect(x, y, w, h);
    ctx.setLineDash([]);

    // Label bar
    const tagH = 18;
    ctx.fillStyle = tagBg;
    ctx.fillRect(x - 0.5, y - tagH, w + 1, tagH);
    ctx.fillStyle = tagText;
    ctx.font      = 'bold 9px "Space Mono", monospace';

    let prefix = '';
    if (status === 'abandoned') prefix = '⚠ ';
    else if (status === 'in_use')    prefix = '✓ ';
    else if (status === 'with_owner') prefix = '👤 ';

    ctx.fillText(`${prefix}${label} ${conf}%`, x + 3, y - 5);

    // Progress bar untuk monitoring + countdown timer
    if (status === 'monitoring' && obj) {
      const progress  = Math.min(obj.count / (alertTimeSec * FRAMES_PER_SEC), 1);
      const barW      = w * progress;
      // Bar background
      ctx.fillStyle   = 'rgba(245,166,35,0.15)';
      ctx.fillRect(x, y + h - 4, w, 4);
      // Bar fill
      ctx.fillStyle   = `rgba(245,166,35,${0.4 + progress * 0.5})`;
      ctx.fillRect(x, y + h - 4, barW, 4);

      // ── Countdown timer ──
      const secRemaining = Math.max(0, Math.ceil(alertTimeSec - (obj.count / FRAMES_PER_SEC)));
      const timerX = x + w - 2;
      const timerY = y + h - 8;
      ctx.fillStyle = 'rgba(8,12,24,0.80)';
      ctx.fillRect(timerX - 36, timerY - 12, 38, 14);
      ctx.fillStyle = secRemaining <= 3 ? '#ff5f5f' : '#f5a623';
      ctx.font      = 'bold 10px "Space Mono", monospace';
      ctx.textAlign = 'right';
      ctx.fillText(`${secRemaining}s`, timerX, timerY);
      ctx.textAlign = 'left';
    }

    // Barang abandoned — countdown selesai
    if (status === 'abandoned') {
      const cs = 10;
      ctx.strokeStyle = '#ff5f5f'; ctx.lineWidth = 2; ctx.setLineDash([]);
      [[x,y,cs,0,0,cs],[x+w,y,-cs,0,0,cs],[x,y+h,cs,0,0,-cs],[x+w,y+h,-cs,0,0,-cs]].forEach(([ax,ay,dx1,dy1,dx2,dy2]) => {
        ctx.beginPath(); ctx.moveTo(ax+dx1,ay+dy1); ctx.lineTo(ax,ay); ctx.lineTo(ax+dx2,ay+dy2); ctx.stroke();
      });
    }

    // Garis penghubung antara barang dan pemilik terakhir (jika status monitoring)
    if ((status === 'monitoring') && obj && obj.ownerBbox) {
      const ic = center(item.bbox);
      const oc = center(obj.ownerBbox);
      ctx.beginPath();
      ctx.setLineDash([4, 6]);
      ctx.strokeStyle = 'rgba(245,166,35,0.3)';
      ctx.lineWidth   = 1;
      ctx.moveTo(ic.x, ic.y);
      ctx.lineTo(oc.x, oc.y);
      ctx.stroke();
      ctx.setLineDash([]);
    }
  });

  // 3. Gambar barang pending (belum cukup frame konfirmasi) — sangat transparan
  Object.values(pendingItems).forEach(p => {
    if (p.count >= CONFIRM_FRAMES) return;
    const [x, y, w, h] = p.pred.bbox;
    ctx.strokeStyle = 'rgba(150,150,150,0.25)';
    ctx.lineWidth   = 1;
    ctx.fillStyle   = 'transparent';
    ctx.setLineDash([2, 6]);
    ctx.strokeRect(x, y, w, h);
    ctx.setLineDash([]);
    ctx.fillStyle = 'rgba(100,100,100,0.5)';
    ctx.font      = '8px "Space Mono", monospace';
    ctx.fillText(`mengonfirmasi ${p.count}/${CONFIRM_FRAMES}`, x + 3, y - 3);
  });

  // 4. Gambar legenda status di pojok kanan atas
  drawLegend();
}

function drawLegend() {
  const entries = [
    { color: 'rgba(150,150,150,0.5)', label: 'Mengonfirmasi' },
    { color: '#3dd68c',               label: 'Dipakai' },
    { color: '#f5a623',               label: 'Ada pemilik' },
    { color: 'rgba(200,200,200,0.7)', label: 'Dipantau' },
    { color: '#ff5f5f',               label: 'Tertinggal' },
    { color: '#ff8c42',               label: 'Mencurigakan' },
  ];
  const pad = 8, lh = 16, boxW = 100, boxH = entries.length * lh + pad * 2;
  const lx = canvas.width - boxW - 10, ly = 10;

  ctx.fillStyle = 'rgba(8,12,24,0.70)';
  ctx.beginPath();
  ctx.roundRect(lx, ly, boxW, boxH, 4);
  ctx.fill();

  entries.forEach((e, i) => {
    const ey = ly + pad + i * lh + lh / 2;
    ctx.fillStyle = e.color;
    ctx.fillRect(lx + 8, ey - 4, 8, 8);
    ctx.fillStyle = '#ccd5e0';
    ctx.font      = '9px "Space Mono", monospace';
    ctx.fillText(e.label, lx + 20, ey + 3);
  });
}

// ── Alert handler ────────────────────────────────────
function onAlert(label, dwellSec, conf, itemBbox, ownerBbox) {
  totalAlerts++;
  document.getElementById('statAlerts').textContent = totalAlerts;

  const evidenceUrl = captureEvidence(label, itemBbox, ownerBbox);
  addAlertLog(label, dwellSec, conf, evidenceUrl);
  if (alarmEnabled) triggerAlarm(label);
  sysLog(`ALERT: ${label} tertinggal selama ${dwellSec} detik`, 'err');
}

// ── Evidence capture ─────────────────────────────────
function captureEvidence(label, itemBbox, ownerBbox) {
  const snap = document.createElement('canvas');
  snap.width  = video.videoWidth;
  snap.height = video.videoHeight;
  const sc   = snap.getContext('2d');

  // Frame video
  sc.drawImage(video, 0, 0);

  // Kotak merah di item
  if (itemBbox) {
    const [x, y, w, h] = itemBbox;
    sc.strokeStyle = '#ff5f5f'; sc.lineWidth = 3;
    sc.strokeRect(x, y, w, h);
    sc.fillStyle = 'rgba(255,95,95,0.10)';
    sc.fillRect(x, y, w, h);
    sc.fillStyle = 'rgba(255,95,95,0.90)';
    sc.fillRect(x, y - 22, w, 22);
    sc.fillStyle = '#fff';
    sc.font = 'bold 11px "Space Mono", monospace';
    sc.fillText(`⚠ ${label.toUpperCase()} — TERTINGGAL`, x + 4, y - 7);
  }

  // Kotak biru untuk posisi pemilik terakhir (jika ada)
  if (ownerBbox) {
    const [ox, oy, ow, oh] = ownerBbox;
    sc.strokeStyle = '#5ab4ff'; sc.lineWidth = 2;
    sc.setLineDash([6, 4]);
    sc.strokeRect(ox, oy, ow, oh);
    sc.setLineDash([]);
    sc.fillStyle = 'rgba(90,180,255,0.85)';
    sc.fillRect(ox, oy - 18, ow, 18);
    sc.fillStyle = '#fff';
    sc.font = 'bold 9px "Space Mono", monospace';
    sc.fillText('POSISI PEMILIK TERAKHIR', ox + 3, oy - 5);

    // Garis putus dari pemilik ke barang
    if (itemBbox) {
      const ic = center(itemBbox);
      const oc = center(ownerBbox);
      sc.beginPath();
      sc.setLineDash([6, 5]);
      sc.strokeStyle = 'rgba(90,180,255,0.5)';
      sc.lineWidth = 1.5;
      sc.moveTo(ic.x, ic.y); sc.lineTo(oc.x, oc.y);
      sc.stroke();
      sc.setLineDash([]);
    }
  }

  // Watermark
  const ts = new Date().toLocaleString('id-ID');
  sc.fillStyle = 'rgba(8,12,24,0.75)';
  sc.fillRect(0, snap.height - 22, snap.width, 22);
  sc.fillStyle = '#5ab4ff';
  sc.font = '10px "Space Mono", monospace';
  sc.fillText(`SVGuard v2  ·  ${ts}`, 6, snap.height - 7);

  const url = snap.toDataURL('image/jpeg', 0.90);
  addEvidenceThumb(url, label, ts);
  totalEvidence++;
  document.getElementById('statEvidence').textContent = totalEvidence;
  return url;
}

function addEvidenceThumb(url, label, ts) {
  const strip = document.getElementById('evidenceThumbs');
  const noEv  = strip.querySelector('.no-evidence');
  if (noEv) noEv.remove();
  const div = document.createElement('div');
  div.className = 'evidence-thumb';
  div.innerHTML = `<div class="ev-dot"></div><img src="${url}" alt="bukti"><div class="ev-badge">${label}</div>`;
  div.addEventListener('click', () => openEvidenceModal(url, label, ts));
  strip.prepend(div);
}

function openEvidenceModal(url, label, ts) {
  currentEvidenceUrl = url;
  document.getElementById('evidenceImg').src  = url;
  document.getElementById('evidenceMeta').textContent = `${label} · ${ts}`;
  document.getElementById('evidenceModal').style.display = 'flex';
}
function closeEvidenceModal() {
  document.getElementById('evidenceModal').style.display = 'none';
  currentEvidenceUrl = null;
}
function downloadEvidence() {
  if (!currentEvidenceUrl) return;
  const a = document.createElement('a');
  a.href     = currentEvidenceUrl;
  a.download = `svguard_bukti_${Date.now()}.jpg`;
  a.click();
}
function clearEvidence() {
  document.getElementById('evidenceThumbs').innerHTML = '<span class="no-evidence">Tangkapan otomatis saat alert</span>';
  totalEvidence = 0;
  document.getElementById('statEvidence').textContent = '0';
}

// ── Alarm ────────────────────────────────────────────
function toggleAlarm() {
  alarmEnabled = !alarmEnabled;
  const btn = document.getElementById('btnAlarm');
  if (alarmEnabled) {
    btn.classList.remove('alarm-on'); btn.textContent = '🔔';
    setpill('alarmPill', 'active', 'ALARM: ON');
    sysLog('Alarm diaktifkan', 'ok');
  } else {
    btn.classList.add('alarm-on'); btn.textContent = '🔕';
    setpill('alarmPill', 'off', 'ALARM: OFF');
    stopAlarm();
    sysLog('Alarm dimatikan', 'info');
  }
}

function triggerAlarm(label) {
  if (alarmPlaying) return;
  alarmPlaying = true;
  playBeep();
  document.getElementById('modalBody').innerHTML =
    `Barang tertinggal terdeteksi (pemilik telah pergi):<br>
     <span style="color:var(--amber);font-size:14px">⚠ ${label}</span><br><br>
     Segera periksa area tersebut.<br>
     <span style="opacity:.5;font-size:10px">Posisi pemilik terakhir tersimpan di bukti tangkapan.</span>`;
  document.getElementById('alarmModal').style.display = 'flex';
}

function playBeep() {
  try {
    if (!audioCtx) audioCtx = new (window.AudioContext || window.webkitAudioContext)();
    const beep = (freq, start, dur) => {
      const osc = audioCtx.createOscillator();
      const gain = audioCtx.createGain();
      osc.connect(gain); gain.connect(audioCtx.destination);
      osc.frequency.value = freq; osc.type = 'square';
      gain.gain.setValueAtTime(0.18, start);
      gain.gain.exponentialRampToValueAtTime(0.001, start + dur);
      osc.start(start); osc.stop(start + dur + 0.05);
    };
    const t = audioCtx.currentTime;
    for (let i = 0; i < 3; i++) { beep(880, t+i*0.5, 0.18); beep(1100, t+i*0.5+0.2, 0.18); }
    alarmInterval = setInterval(() => {
      if (!alarmPlaying) { clearInterval(alarmInterval); return; }
      const t2 = audioCtx.currentTime;
      for (let i = 0; i < 3; i++) { beep(880, t2+i*0.5, 0.18); beep(1100, t2+i*0.5+0.2, 0.18); }
    }, 4000);
  } catch (e) { sysLog('Web Audio tidak tersedia', 'err'); }
}

function stopAlarm() { alarmPlaying = false; clearInterval(alarmInterval); }
function acknowledgeAlarm() { stopAlarm(); closeModal(); sysLog('Alarm diakui oleh operator', 'info'); }
function closeModal() { document.getElementById('alarmModal').style.display = 'none'; }

// ── Alert log ────────────────────────────────────────
function addAlertLog(label, dwellSec, conf, evidenceUrl) {
  const log   = document.getElementById('alertLog');
  const empty = log.querySelector('.log-empty');
  if (empty) empty.remove();
  const confPct = Math.round(conf * 100);
  const ts      = new Date().toLocaleTimeString('id-ID');
  const item    = document.createElement('div');
  item.className = 'log-item';
  item.innerHTML = `
    <div class="log-item-icon">⚠</div>
    <div class="log-item-body">
      <div class="log-item-title">${label}</div>
      <div class="log-item-meta">Pemilik pergi · diam ${dwellSec}dtk · ${confPct}% · ${ts}</div>
    </div>
    <div class="log-item-ev" onclick='openEvidenceModal("${evidenceUrl}","${label}","${ts}")'>📸</div>
  `;
  log.prepend(item);
  const badge = document.getElementById('alertBadge');
  badge.style.display = 'inline';
  badge.textContent   = totalAlerts;
}

// ── People counter ────────────────────────
function updatePeopleCounter(persons, items) {
  const count    = persons.length;
  peopleCountNow = count;
  const now      = Date.now();

  // Update peak
  if (count > peoplePeak) peoplePeak = count;

  // Sample sekali per detik untuk sparkline & rata-rata
  if (now - lastSampleTime >= 1000) {
    lastSampleTime = now;
    peopleSamples.push(count);
    if (peopleSamples.length > 60) peopleSamples.shift();
    peopleTotal += count;
    peopleSampleCount++;
  }

  // Hitung barang yang tidak ada orang dekat
  const nearRadius = canvas.width * ownerRadiusPct;
  aloneItemsCount  = items.filter(item => {
    if (!persons.length) return true;
    const ic  = center(item.bbox);
    const min = Math.min(...persons.map(p => dist(ic, center(p.bbox))));
    return min > nearRadius;
  }).length;

  // Deteksi "area sepi tapi ada barang" → crowd alert khusus
  const hasItems       = items.length > 0;
  const areaSunyi      = count === 0 && hasItems;
  const crowdAlertEl   = document.getElementById('crowdAlert');
  if (areaSunyi && !crowdAlertShown) {
    crowdAlertEl.style.display = 'block';
    crowdAlertShown = true;
    sysLog('Area sepi — ada barang tanpa pengawasan orang', 'info');
  } else if (!areaSunyi) {
    crowdAlertEl.style.display = 'none';
    crowdAlertShown = false;
  }

  // Density level
  const MAX_DENSITY   = 8;
  const densityPct    = Math.min(count / MAX_DENSITY * 100, 100);
  const densityFill   = document.getElementById('densityFill');
  const densityLabel  = document.getElementById('densityLabel');
  let   densityColor  = '#3dd68c'; // green
  let   densityText   = 'Sepi';
  if (count >= 1 && count <= 2)       { densityColor = '#3dd68c'; densityText = 'Sepi'; }
  else if (count >= 3 && count <= 4)  { densityColor = '#5ab4ff'; densityText = 'Normal'; }
  else if (count >= 5 && count <= 6)  { densityColor = '#f5a623'; densityText = 'Ramai'; }
  else if (count >= 7)                { densityColor = '#ff5f5f'; densityText = 'Sangat Ramai'; }
  else if (count === 0)               { densityColor = '#556070'; densityText = 'Kosong'; }

  if (densityFill)  { densityFill.style.width = densityPct + '%'; densityFill.style.background = densityColor; }
  if (densityLabel) densityLabel.textContent = densityText;

  // Update sidebar number color
  const numEl = document.getElementById('sidebarPeopleCount');
  if (numEl) {
    numEl.textContent = count;
    numEl.className   = 'people-num' + (count === 0 ? ' empty' : count >= 7 ? ' danger' : count >= 5 ? ' crowd' : '');
  }

  // Update peak & avg & alone
  const avg = peopleSampleCount > 0 ? Math.round(peopleTotal / peopleSampleCount) : 0;
  const peakEl  = document.getElementById('peoplePeak');
  const avgEl   = document.getElementById('peopleAvg');
  const aloneEl = document.getElementById('peopleAloneItems');
  if (peakEl)  peakEl.textContent  = peoplePeak;
  if (avgEl)   avgEl.textContent   = avg;
  if (aloneEl) aloneEl.textContent = aloneItemsCount;

  // Update HUD on video
  const hud = document.getElementById('peopleHud');
  const hudNum = document.getElementById('peopleCount');
  if (hud && hudNum) {
    hud.style.display = 'block';
    hudNum.textContent = count;
    hud.className = 'people-hud' + (count === 0 ? ' empty' : count >= 7 ? ' danger' : count >= 5 ? ' crowd' : '');
  }

  // Update header pill
  const pill = document.getElementById('crowdPill');
  if (pill) {
    pill.textContent = `ORANG: ${count}`;
    pill.className   = 'pill' + (count >= 7 ? ' danger' : count >= 5 ? ' warn' : count > 0 ? ' active' : ' off');
  }

  // Draw sparkline
  drawSparkline();
}

function drawSparkline() {
  const cvs = document.getElementById('sparklineCanvas');
  if (!cvs) return;
  const w   = cvs.offsetWidth || 260;
  cvs.width = w;
  const sc  = cvs.getContext('2d');
  sc.clearRect(0, 0, w, 36);

  if (peopleSamples.length < 2) return;

  const maxVal = Math.max(...peopleSamples, 1);
  const step   = w / (peopleSamples.length - 1);

  // Background area fill
  sc.beginPath();
  peopleSamples.forEach((v, i) => {
    const x = i * step;
    const y = 32 - (v / maxVal) * 28;
    i === 0 ? sc.moveTo(x, y) : sc.lineTo(x, y);
  });
  sc.lineTo((peopleSamples.length - 1) * step, 36);
  sc.lineTo(0, 36);
  sc.closePath();
  sc.fillStyle = 'rgba(90,180,255,0.10)';
  sc.fill();

  // Line
  sc.beginPath();
  peopleSamples.forEach((v, i) => {
    const x = i * step;
    const y = 32 - (v / maxVal) * 28;
    i === 0 ? sc.moveTo(x, y) : sc.lineTo(x, y);
  });
  sc.strokeStyle = '#5ab4ff';
  sc.lineWidth   = 1.5;
  sc.stroke();

  // Dot at latest value
  const lx = (peopleSamples.length - 1) * step;
  const ly = 32 - (peopleSamples[peopleSamples.length - 1] / maxVal) * 28;
  sc.beginPath();
  sc.arc(lx, ly, 3, 0, Math.PI * 2);
  sc.fillStyle = '#5ab4ff';
  sc.fill();
}

function resetPeopleCounter() {
  peopleCountNow  = 0; peoplePeak = 0;
  peopleSamples   = []; peopleTotal = 0; peopleSampleCount = 0;
  aloneItemsCount = 0; lastSampleTime = 0; crowdAlertShown = false;
  const hud = document.getElementById('peopleHud');
  if (hud) hud.style.display = 'none';
  document.getElementById('crowdAlert').style.display = 'none';
  document.getElementById('sidebarPeopleCount').textContent = '0';
  document.getElementById('peoplePeak').textContent  = '0';
  document.getElementById('peopleAvg').textContent   = '0';
  document.getElementById('peopleAloneItems').textContent = '0';
  setpill('crowdPill', 'off', 'ORANG: 0');
  const cvs = document.getElementById('sparklineCanvas');
  if (cvs) cvs.getContext('2d').clearRect(0, 0, cvs.width, cvs.height);
}

// ── Whitelist functions ───────────────────────────────

function isWhitelisted(pred) {
  if (whitelist.has(pred.class)) return true;
  return !!whitelistPositions[objKey(pred)];
}

function openWhitelist() {
  renderWlList();
  document.getElementById('whitelistModal').style.display = 'flex';
}

function closeWhitelist() {
  closeWlScan();
  document.getElementById('whitelistModal').style.display = 'none';
  sysLog(`Whitelist: ${whitelist.size} kategori, ${Object.keys(whitelistPositions).length} posisi`, 'ok');
}

function addToWhitelist() {
  const sel = document.getElementById('wlSelect');
  const val = sel.value;
  if (!val) return;
  if (whitelist.has(val)) { sysLog(`${LABEL_ID[val]||val} sudah di whitelist`, 'info'); return; }
  whitelist.add(val);
  Object.keys(stationaryObjs).forEach(k => { if (stationaryObjs[k].label === val) delete stationaryObjs[k]; });
  sel.value = '';
  renderWlList();
  sysLog(`${LABEL_ID[val]||val} → whitelist`, 'ok');
}

function removeFromWhitelist(val, isPosition) {
  if (isPosition) delete whitelistPositions[val];
  else whitelist.delete(val);
  renderWlList();
  sysLog('Item dihapus dari whitelist', 'info');
}

function clearWhitelist() {
  whitelist.clear();
  whitelistPositions = {};
  renderWlList();
  sysLog('Whitelist dikosongkan', 'info');
}

function renderWlList() {
  const list  = document.getElementById('wlList');
  const count = whitelist.size + Object.keys(whitelistPositions).length;
  document.getElementById('wlCount').textContent = count;
  if (count === 0) { list.innerHTML = '<div class="wl-empty">Belum ada barang di whitelist</div>'; return; }
  list.innerHTML = '';
  whitelist.forEach(cls => {
    const lbl = LABEL_ID[cls] || cls;
    const tag = document.createElement('div');
    tag.className = 'wl-tag';
    tag.innerHTML = `<span>☰ ${lbl}</span><span class="wl-pill">semua posisi</span><button onclick="removeFromWhitelist('${cls}',false)" title="Hapus">✕</button>`;
    list.appendChild(tag);
  });
  Object.entries(whitelistPositions).forEach(([key, obj]) => {
    const tag = document.createElement('div');
    tag.className = 'wl-tag scan-origin';
    tag.innerHTML = `<span>📍 ${obj.label}</span><span class="wl-pill">posisi spesifik</span><button onclick="removeFromWhitelist('${key}',true)" title="Hapus">✕</button>`;
    list.appendChild(tag);
  });
}

// ── Scan mode: klik objek langsung di video ───────────

function startWlScan() {
  if (!stream) { alert('Aktifkan kamera terlebih dahulu.'); return; }
  wlScanActive = true;
  const box   = document.getElementById('wlScanBox');
  box.style.display = 'block';
  const wlCvs = document.getElementById('wlCanvas');
  wlCvs.width  = video.videoWidth  || 640;
  wlCvs.height = video.videoHeight || 360;
  const wlCtx  = wlCvs.getContext('2d');
  wlCtx.drawImage(video, 0, 0, wlCvs.width, wlCvs.height);
  if (lastPredictions.length) {
    lastPredictions.forEach(pred => {
      const [x, y, w, h] = pred.bbox;
      const isItem = ITEM_CATEGORIES.has(pred.class);
      const lbl    = LABEL_ID[pred.class] || pred.class;
      wlCtx.strokeStyle = isItem ? '#f5a623' : 'rgba(90,180,255,0.5)';
      wlCtx.lineWidth   = 1.5; wlCtx.setLineDash([]);
      wlCtx.strokeRect(x, y, w, h);
      wlCtx.fillStyle = isItem ? 'rgba(245,166,35,0.85)' : 'rgba(15,22,45,0.75)';
      wlCtx.fillRect(x - 0.5, y - 16, w + 1, 16);
      wlCtx.fillStyle = isItem ? '#080c18' : '#5ab4ff';
      wlCtx.font = 'bold 9px "Space Mono", monospace';
      wlCtx.fillText(lbl, x + 3, y - 4);
    });
  } else {
    wlCtx.fillStyle = 'rgba(8,12,24,0.6)'; wlCtx.fillRect(0, 0, wlCvs.width, wlCvs.height);
    wlCtx.fillStyle = '#556070'; wlCtx.font = '12px "Space Mono", monospace'; wlCtx.textAlign = 'center';
    wlCtx.fillText('Mulai deteksi terlebih dahulu', wlCvs.width/2, wlCvs.height/2 - 10);
    wlCtx.fillText('agar objek terlihat di sini',   wlCvs.width/2, wlCvs.height/2 + 10);
    wlCtx.textAlign = 'left';
  }
  wlCvs.onclick = (e) => handleWlClick(e, wlCvs);
}

function handleWlClick(e, wlCvs) {
  if (!lastPredictions.length) return;
  const rect   = wlCvs.getBoundingClientRect();
  const scaleX = wlCvs.width  / rect.width;
  const scaleY = wlCvs.height / rect.height;
  const cx     = (e.clientX - rect.left) * scaleX;
  const cy     = (e.clientY - rect.top)  * scaleY;
  let hit = null;
  for (const pred of lastPredictions) {
    if (!ITEM_CATEGORIES.has(pred.class)) continue;
    const [x,y,w,h] = pred.bbox;
    if (cx>=x && cx<=x+w && cy>=y && cy<=y+h) { hit = pred; break; }
  }
  if (!hit) {
    for (const pred of lastPredictions) {
      const [x,y,w,h] = pred.bbox;
      if (cx>=x && cx<=x+w && cy>=y && cy<=y+h) { hit = pred; break; }
    }
  }
  if (!hit) return;
  const key = objKey(hit);
  const lbl = LABEL_ID[hit.class] || hit.class;
  if (whitelistPositions[key] || whitelist.has(hit.class)) { sysLog(`${lbl} sudah di whitelist`, 'info'); return; }
  whitelistPositions[key] = { label: lbl, class: hit.class, bbox: hit.bbox, ts: new Date().toLocaleTimeString('id-ID') };
  if (stationaryObjs[key]) delete stationaryObjs[key];
  const wlCtx = wlCvs.getContext('2d');
  const [x,y,w,h] = hit.bbox;
  wlCtx.fillStyle = 'rgba(61,214,140,0.30)'; wlCtx.fillRect(x,y,w,h);
  wlCtx.strokeStyle = '#3dd68c'; wlCtx.lineWidth = 2; wlCtx.setLineDash([]); wlCtx.strokeRect(x,y,w,h);
  wlCtx.fillStyle = 'rgba(61,214,140,0.9)'; wlCtx.fillRect(x-0.5, y-16, w+1, 16);
  wlCtx.fillStyle = '#03301a'; wlCtx.font = 'bold 9px "Space Mono", monospace';
  wlCtx.fillText(`✓ ${lbl} — DITAMBAHKAN`, x+3, y-4);
  renderWlList();
  sysLog(`📍 ${lbl} (posisi spesifik) → whitelist via scan`, 'ok');
}

function closeWlScan() {
  wlScanActive = false;
  const box = document.getElementById('wlScanBox');
  if (box) box.style.display = 'none';
  const wlCvs = document.getElementById('wlCanvas');
  if (wlCvs) wlCvs.onclick = null;
}

// ── Suspicious behavior engine ────────────────────────
/*
  3 pola yang dideteksi:
  1. MONDAR-MANDIR  — masuk ≥3 zona berbeda dalam waktu singkat
  2. MENGINTAI      — diam dekat barang orang lain terlalu lama
  3. DEKATI-PERGI   — mendekati barang lalu pergi tiba-tiba dalam waktu singkat
*/
function analyzeSuspicious(persons, items) {
  const now        = Date.now();
  const seen       = new Set();
  const zoneSize   = SUSP.ZONE_GRID;

  persons.forEach(p => {
    // Skip orang di luar zona aktif
    if (hasActiveZones() && !isInsideAnyZone(center(p.bbox))) return;

    const pkey = personKey(p.bbox);
    seen.add(pkey);
    const c = center(p.bbox);

    // Init track jika orang baru
    if (!personTracks[pkey]) {
      personTracks[pkey] = {
        positions    : [],          // [{x,y,t}]
        zonesVisited : new Set(),   // zona yang pernah dimasuki
        firstSeen    : now,
        lastAlerted  : 0,
        suspScore    : 0,           // 0=normal, 1=mencurigakan, 2=sangat mencurigakan
        behaviorLabel: '',
        nearItemSince: null,        // kapan mulai dekat barang orang lain
        approachItem : null,        // key item yang didekati
        approachTime : null,        // kapan mulai mendekati
      };
    }

    const track = personTracks[pkey];

    // ── Rekam posisi (max 150 titik = ~30 dtk) ──
    track.positions.push({ x: c.x, y: c.y, t: now });
    if (track.positions.length > 150) track.positions.shift();

    // Hapus posisi yang lebih lama dari suspTrackMaxSec
    track.positions = track.positions.filter(pos => now - pos.t < suspTrackMaxSec * 1000);

    // Catat zona saat ini
    const zoneX = Math.round(c.x / zoneSize);
    const zoneY = Math.round(c.y / zoneSize);
    track.zonesVisited.add(`${zoneX}_${zoneY}`);

    // Reset zona lama (hanya lihat 15 detik terakhir)
    const recentPositions = track.positions.filter(pos => now - pos.t < SUSP.PACE_MIN_SEC * 1000);
    const recentZones = new Set(recentPositions.map(pos =>
      `${Math.round(pos.x / zoneSize)}_${Math.round(pos.y / zoneSize)}`
    ));

    let newScore  = 0;
    let newLabel  = '';

    // ── Pola 1: MONDAR-MANDIR ──
    // Banyak zona berbeda dalam waktu singkat
    if (recentZones.size >= SUSP.PACE_ZONE_COUNT) {
      const elapsed = (now - track.firstSeen) / 1000;
      if (elapsed >= SUSP.PACE_MIN_SEC * 0.5) {
        newScore  = Math.min(2, Math.floor(recentZones.size / SUSP.PACE_ZONE_COUNT));
        newLabel  = 'MONDAR-MANDIR';
      }
    }

    // ── Pola 2: MENGINTAI — diam dekat barang orang lain ──
    const nearRadius = canvas.width * ownerRadiusPct * 1.5;
    let nearStranger = false;

    items.forEach(item => {
      if (isWhitelisted(item)) return;
      const ikey = objKey(item);
      const obj  = stationaryObjs[ikey];
      // Barang punya pemilik tapi orang INI bukan pemiliknya
      if (!obj) return;
      const distToItem = dist(c, center(item.bbox));
      if (distToItem < nearRadius) {
        nearStranger = true;
        if (!track.nearItemSince) track.nearItemSince = now;
        const lingerSec = (now - track.nearItemSince) / 1000;
        if (lingerSec >= SUSP.LINGER_NEAR_ITEM) {
          if (newScore < 2) { newScore = 2; newLabel = 'MENGINTAI'; }
        } else if (lingerSec >= SUSP.LINGER_NEAR_ITEM * 0.5 && newScore < 1) {
          newScore = 1; newLabel = 'MENCURIGAKAN';
        }
      }
    });
    if (!nearStranger) track.nearItemSince = null;

    // ── Pola 3: DEKATI-PERGI — mendekati barang lalu pergi cepat ──
    items.forEach(item => {
      if (isWhitelisted(item)) return;
      const ikey     = objKey(item);
      const distNow  = dist(c, center(item.bbox));
      const nearNow  = distNow < canvas.width * ownerRadiusPct;

      if (nearNow && !track.approachItem) {
        // Baru mulai mendekati
        track.approachItem = ikey;
        track.approachTime = now;
      } else if (!nearNow && track.approachItem === ikey) {
        // Meninggalkan item yang tadi didekati
        const dwellSec = (now - track.approachTime) / 1000;
        if (dwellSec < SUSP.APPROACH_THEN_LEAVE && dwellSec > 1) {
          // Cepat datang dan pergi → mencurigakan
          if (newScore < 2) { newScore = 2; newLabel = 'DEKATI-PERGI'; }
        }
        track.approachItem = null;
        track.approachTime = null;
      }
    });

    // Update skor dan label
    track.suspScore    = newScore;
    track.behaviorLabel = newLabel;

    // ── Trigger alert jika skor ≥ 2 dan belum alert dalam 20 detik ──
    if (newScore >= 2 && (now - track.lastAlerted) > 20000) {
      track.lastAlerted = now;
      onSuspiciousAlert(newLabel, pkey, p.bbox);
    }
  });

  // Hapus track orang yang sudah tidak terlihat > 5 detik
  Object.keys(personTracks).forEach(k => {
    if (!seen.has(k)) {
      const track = personTracks[k];
      const lastPos = track.positions[track.positions.length - 1];
      if (!lastPos || now - lastPos.t > 5000) delete personTracks[k];
    }
  });

  // Update pill status mencurigakan di header
  const suspCount = Object.values(personTracks).filter(t => t.suspScore >= 1).length;
  setpill('suspPill', suspCount > 0 ? 'danger' : 'off',
    suspCount > 0 ? `MENCURIGAKAN: ${suspCount}` : 'PERILAKU: NORMAL');
}

// ── Suspicious alert handler ──────────────────────────
function onSuspiciousAlert(behaviorType, pkey, bbox) {
  suspAlertCount++;
  totalAlerts++;
  document.getElementById('statAlerts').textContent = totalAlerts;

  const ts  = new Date().toLocaleTimeString('id-ID');
  const url = captureSuspEvidence(behaviorType, bbox);

  // Tambah ke log alert
  addSuspLog(behaviorType, ts, url);

  // Alarm
  if (alarmEnabled) triggerSuspAlarm(behaviorType);

  sysLog(`PERILAKU MENCURIGAKAN: ${behaviorType}`, 'err');
}

// Screenshot bukti perilaku mencurigakan
function captureSuspEvidence(label, bbox) {
  const snap = document.createElement('canvas');
  snap.width  = video.videoWidth;
  snap.height = video.videoHeight;
  const sc   = snap.getContext('2d');
  sc.drawImage(video, 0, 0);

  // Gambar overlay canvas deteksi saat ini
  sc.drawImage(canvas, 0, 0, snap.width, snap.height);

  if (bbox) {
    const [x, y, w, h] = bbox;
    sc.strokeStyle = '#ff8c42'; sc.lineWidth = 3; sc.setLineDash([]);
    sc.strokeRect(x, y, w, h);
    sc.fillStyle = 'rgba(255,140,66,0.12)'; sc.fillRect(x, y, w, h);
    sc.fillStyle = 'rgba(255,140,66,0.90)';
    sc.fillRect(x, y - 22, w, 22);
    sc.fillStyle = '#1a0800';
    sc.font = 'bold 11px "Space Mono", monospace';
    sc.fillText(`⚠ ${label}`, x + 4, y - 7);
  }

  const tsStr = new Date().toLocaleString('id-ID');
  sc.fillStyle = 'rgba(8,12,24,0.75)';
  sc.fillRect(0, snap.height - 22, snap.width, 22);
  sc.fillStyle = '#ff8c42';
  sc.font = '10px "Space Mono", monospace';
  sc.fillText(`SVGuard v2 · PERILAKU MENCURIGAKAN · ${tsStr}`, 6, snap.height - 7);

  const url = snap.toDataURL('image/jpeg', 0.88);

  // Tambah ke evidence strip
  const strip = document.getElementById('evidenceThumbs');
  const noEv  = strip.querySelector('.no-evidence');
  if (noEv) noEv.remove();
  const div = document.createElement('div');
  div.className = 'evidence-thumb susp-thumb';
  div.innerHTML = `<div class="ev-dot" style="background:#ff8c42"></div><img src="${url}" alt="bukti"><div class="ev-badge" style="color:#ff8c42">${label}</div>`;
  const ts2 = new Date().toLocaleString('id-ID');
  div.addEventListener('click', () => openEvidenceModal(url, label, ts2));
  strip.prepend(div);

  totalEvidence++;
  document.getElementById('statEvidence').textContent = totalEvidence;
  return url;
}

// Log khusus perilaku mencurigakan
function addSuspLog(behaviorType, ts, url) {
  const log   = document.getElementById('alertLog');
  const empty = log.querySelector('.log-empty');
  if (empty) empty.remove();

  const item = document.createElement('div');
  item.className = 'log-item';
  item.style.borderLeftColor = '#ff8c42';
  item.innerHTML = `
    <div class="log-item-icon">👁</div>
    <div class="log-item-body">
      <div class="log-item-title" style="color:#ff8c42">${behaviorType}</div>
      <div class="log-item-meta">Perilaku mencurigakan · ${ts}</div>
    </div>
    <div class="log-item-ev" style="background:rgba(255,140,66,.12);color:#ff8c42"
      onclick='openEvidenceModal("${url}","${behaviorType}","${ts}")'>📸</div>
  `;
  log.prepend(item);

  const badge = document.getElementById('alertBadge');
  badge.style.display = 'inline';
  badge.textContent   = totalAlerts;
}

// Alarm khusus perilaku mencurigakan (nada berbeda)
function triggerSuspAlarm(label) {
  try {
    if (!audioCtx) audioCtx = new (window.AudioContext || window.webkitAudioContext)();
    const beep = (freq, start, dur, type = 'sine') => {
      const osc = audioCtx.createOscillator();
      const gain = audioCtx.createGain();
      osc.connect(gain); gain.connect(audioCtx.destination);
      osc.frequency.value = freq; osc.type = type;
      gain.gain.setValueAtTime(0.14, start);
      gain.gain.exponentialRampToValueAtTime(0.001, start + dur);
      osc.start(start); osc.stop(start + dur + 0.05);
    };
    const t = audioCtx.currentTime;
    // Nada menurun — berbeda dari alarm barang tertinggal
    beep(1200, t,       0.12, 'sine');
    beep(900,  t + 0.15, 0.12, 'sine');
    beep(600,  t + 0.30, 0.20, 'sine');
  } catch (_) {}

  // Tampilkan modal khusus
  document.getElementById('modalBody').innerHTML =
    `Perilaku mencurigakan terdeteksi:<br>
     <span style="color:#ff8c42;font-size:14px">👁 ${label}</span><br><br>
     Segera periksa area dan amati orang tersebut.<br>
     <span style="opacity:.5;font-size:10px">Bukti otomatis tersimpan di panel bawah.</span>`;
  document.getElementById('alarmModal').style.display = 'flex';
}

// Toggle fitur suspicious behavior
function toggleSuspicious() {
  suspEnabled = !suspEnabled;
  const btn = document.getElementById('btnSusp');
  if (btn) btn.textContent = suspEnabled ? '👁 Perilaku: ON' : '👁 Perilaku: OFF';
  if (!suspEnabled) {
    personTracks = {};
    setpill('suspPill', 'off', 'PERILAKU: OFF');
  }
  sysLog(`Deteksi perilaku ${suspEnabled ? 'diaktifkan' : 'dimatikan'}`, 'info');
}

// Reset saat deteksi dihentikan
function resetSuspicious() {
  personTracks   = {};
  suspAlertCount = 0;
  setpill('suspPill', 'off', 'PERILAKU: NORMAL');
}

// ── Crowd surge detection ─────────────────────────────
/*
  3 kondisi yang dideteksi:
  1. LONJAKAN KERUMUNAN  — jumlah orang naik ≥ SURGE_DELTA dalam WINDOW_SEC detik
  2. KERUMUNAN PADAT     — jumlah orang jauh di atas rata-rata sesi (× SURGE_RATIO)
  3. DISPERSI MENDADAK   — kerumunan tiba-tiba bubar cepat (turun ≥ DISPERSE_DELTA)
*/
function analyzeCrowdSurge(persons) {
  const now   = Date.now();
  const count = persons.length;

  // Ambil sample per detik
  if (now - lastCrowdSample < 1000) return;
  lastCrowdSample = now;

  crowdHistory.push({ count, t: now });
  // Pertahankan hanya dalam window
  const windowMs = CROWD.WINDOW_SEC * 1000;
  crowdHistory = crowdHistory.filter(s => now - s.t <= windowMs);

  if (crowdHistory.length < 3) return; // butuh minimal 3 data point

  const oldest  = crowdHistory[0].count;
  const newest  = count;
  const delta   = newest - oldest;                             // selisih awal-akhir window
  const avg     = crowdHistory.reduce((s, x) => s + x.count, 0) / crowdHistory.length;
  const minInWindow = Math.min(...crowdHistory.map(s => s.count));
  const maxInWindow = Math.max(...crowdHistory.map(s => s.count));
  const disperse    = minInWindow >= CROWD.MIN_PEOPLE && (newest - maxInWindow) <= -CROWD.DISPERSE_DELTA;

  const cooldownOk  = (now - lastSurgeAlertTime) > CROWD.COOLDOWN_SEC * 1000;

  let surgeType = null;

  // Pola 1 — Lonjakan tiba-tiba
  if (delta >= CROWD.SURGE_DELTA && newest >= CROWD.MIN_PEOPLE && cooldownOk) {
    surgeType = 'LONJAKAN KERUMUNAN';
  }

  // Pola 2 — Kerumunan jauh di atas rata-rata sesi
  const sessionAvg = peopleSampleCount > 0 ? peopleTotal / peopleSampleCount : 0;
  if (!surgeType && sessionAvg >= 1 && newest >= sessionAvg * CROWD.SURGE_RATIO
      && newest >= CROWD.MIN_PEOPLE + 2 && cooldownOk) {
    surgeType = 'KERUMUNAN PADAT';
  }

  // Pola 3 — Dispersi mendadak (kerumunan bubar cepat)
  if (!surgeType && disperse && cooldownOk) {
    surgeType = 'DISPERSI MENDADAK';
  }

  // Update status surge
  const wasSurge = crowdSurgeActive;
  crowdSurgeActive = (delta >= CROWD.SURGE_DELTA && newest >= CROWD.MIN_PEOPLE)
    || (sessionAvg >= 1 && newest >= sessionAvg * CROWD.SURGE_RATIO && newest >= CROWD.MIN_PEOPLE + 2);

  // Tampilkan / sembunyikan banner surge
  const surgeEl = document.getElementById('surgeBanner');
  if (surgeEl) {
    if (crowdSurgeActive) {
      surgeEl.style.display = 'block';
      surgeEl.textContent   = `👥 ${surgeType || 'KERUMUNAN AKTIF'} — ${newest} ORANG`;
    } else {
      surgeEl.style.display = 'none';
    }
  }

  // Update pill
  setpill('surgePill',
    crowdSurgeActive ? 'danger' : 'off',
    crowdSurgeActive ? `SURGE: ${newest} ORG` : 'SURGE: NORMAL'
  );

  // Update stat delta di sidebar
  const deltaEl = document.getElementById('surgeDelta');
  const maxEl2  = document.getElementById('surgeMax');
  if (deltaEl) deltaEl.textContent = (delta >= 0 ? '+' : '') + delta;
  if (maxEl2)  maxEl2.textContent  = peoplePeak;

  // Update grafik mini di sidebar
  drawCrowdGraph();

  // Trigger alert
  if (surgeType && cooldownOk) {
    lastSurgeAlertTime = now;
    onCrowdSurgeAlert(surgeType, newest, oldest, delta);
  }

  // Kalau surge reda
  if (wasSurge && !crowdSurgeActive) {
    sysLog(`Kerumunan mereda — kini ${newest} orang`, 'info');
    setpill('surgePill', 'off', 'SURGE: NORMAL');
  }
}

function onCrowdSurgeAlert(type, current, previous, delta) {
  totalAlerts++;
  document.getElementById('statAlerts').textContent = totalAlerts;

  // Update counter surge khusus
  const surgeCountEl = document.getElementById('surgeCount');
  if (surgeCountEl) surgeCountEl.textContent = parseInt(surgeCountEl.textContent || 0) + 1;

  const ts  = new Date().toLocaleTimeString('id-ID');
  const url = captureCrowdEvidence(type, current);

  addCrowdLog(type, current, previous, delta, ts, url);
  if (alarmEnabled) triggerCrowdAlarm(type, current);
  sysLog(`SURGE ALERT: ${type} — ${current} orang (Δ${delta > 0 ? '+' : ''}${delta})`, 'err');
}

// Screenshot bukti kerumunan — gambar seluruh frame + overlay highlight tiap orang
function captureCrowdEvidence(type, count) {
  const snap = document.createElement('canvas');
  snap.width  = video.videoWidth  || 640;
  snap.height = video.videoHeight || 360;
  const sc   = snap.getContext('2d');

  sc.drawImage(video, 0, 0, snap.width, snap.height);
  // Salin overlay canvas deteksi (bounding box) ke snapshot
  sc.drawImage(canvas, 0, 0, snap.width, snap.height);

  // Overlay jumlah kerumunan besar di tengah atas
  const msg   = `⚠ ${type}`;
  const sub   = `${count} orang terdeteksi`;
  sc.fillStyle = 'rgba(255,95,95,0.88)';
  sc.fillRect(0, 0, snap.width, 36);
  sc.fillStyle = '#fff';
  sc.font      = 'bold 13px "Space Mono", monospace';
  sc.textAlign = 'center';
  sc.fillText(msg, snap.width / 2, 15);
  sc.font      = '10px "Space Mono", monospace';
  sc.fillText(sub, snap.width / 2, 29);
  sc.textAlign = 'left';

  // Watermark
  const ts2 = new Date().toLocaleString('id-ID');
  sc.fillStyle = 'rgba(8,12,24,0.75)';
  sc.fillRect(0, snap.height - 22, snap.width, 22);
  sc.fillStyle = '#ff5f5f';
  sc.font      = '10px "Space Mono", monospace';
  sc.fillText(`SVGuard v2 · KERUMUNAN · ${ts2}`, 6, snap.height - 7);

  const url = snap.toDataURL('image/jpeg', 0.88);

  // Thumbnail ke evidence strip
  const strip = document.getElementById('evidenceThumbs');
  const noEv  = strip.querySelector('.no-evidence');
  if (noEv) noEv.remove();
  const div = document.createElement('div');
  div.className = 'evidence-thumb';
  div.innerHTML = `<div class="ev-dot" style="background:#ff5f5f"></div>
    <img src="${url}" alt="kerumunan">
    <div class="ev-badge" style="color:#ff5f5f">${type}</div>`;
  const ts3 = new Date().toLocaleString('id-ID');
  div.addEventListener('click', () => openEvidenceModal(url, type, ts3));
  strip.prepend(div);

  totalEvidence++;
  document.getElementById('statEvidence').textContent = totalEvidence;
  return url;
}

// Log entry kerumunan di sidebar
function addCrowdLog(type, current, previous, delta, ts, url) {
  const log   = document.getElementById('alertLog');
  const empty = log.querySelector('.log-empty');
  if (empty) empty.remove();

  const item = document.createElement('div');
  item.className = 'log-item';
  item.style.borderLeftColor = '#ff5f5f';
  item.innerHTML = `
    <div class="log-item-icon">👥</div>
    <div class="log-item-body">
      <div class="log-item-title" style="color:#ff5f5f">${type}</div>
      <div class="log-item-meta">${current} orang (Δ${delta > 0 ? '+' : ''}${delta}) · ${ts}</div>
    </div>
    <div class="log-item-ev" style="background:rgba(255,95,95,.12);color:#ff5f5f"
      onclick='openEvidenceModal("${url}","${type}","${ts}")'>📸</div>
  `;
  log.prepend(item);

  const badge = document.getElementById('alertBadge');
  badge.style.display = 'inline';
  badge.textContent   = totalAlerts;
}

// Alarm surge — nada berbeda dari alarm barang/perilaku
function triggerCrowdAlarm(type, count) {
  try {
    if (!audioCtx) audioCtx = new (window.AudioContext || window.webkitAudioContext)();
    const beep = (freq, start, dur) => {
      const osc  = audioCtx.createOscillator();
      const gain = audioCtx.createGain();
      osc.connect(gain); gain.connect(audioCtx.destination);
      osc.frequency.value = freq; osc.type = 'square';
      gain.gain.setValueAtTime(0.13, start);
      gain.gain.exponentialRampToValueAtTime(0.001, start + dur);
      osc.start(start); osc.stop(start + dur + 0.05);
    };
    const t = audioCtx.currentTime;
    // Nada cepat naik — berbeda dari beep barang tertinggal dan perilaku
    [400, 600, 800, 1000].forEach((f, i) => beep(f, t + i * 0.12, 0.10));
  } catch (_) {}

  document.getElementById('modalBody').innerHTML =
    `Kerumunan mendadak terdeteksi:<br>
     <span style="color:#ff5f5f;font-size:15px">👥 ${type}</span><br>
     <span style="color:var(--amber);font-size:13px">${count} orang di area</span><br><br>
     Periksa situasi — bisa jadi insiden, keributan, atau kepanikan.<br>
     <span style="opacity:.5;font-size:10px">Bukti tersimpan di panel bawah.</span>`;
  document.getElementById('alarmModal').style.display = 'flex';
}

// Gambar grafik mini riwayat kerumunan di sidebar
function drawCrowdGraph() {
  const cvs = document.getElementById('crowdGraphCanvas');
  if (!cvs) return;
  const w  = cvs.offsetWidth || 260;
  cvs.width = w;
  const gc  = cvs.getContext('2d');
  gc.clearRect(0, 0, w, 50);

  if (crowdHistory.length < 2) return;
  const maxVal = Math.max(...crowdHistory.map(s => s.count), 1);
  const step   = w / (crowdHistory.length - 1);

  // Garis threshold surge
  const surgeY = 50 - (CROWD.SURGE_DELTA / maxVal) * 46;
  gc.beginPath();
  gc.setLineDash([3, 4]);
  gc.strokeStyle = 'rgba(255,95,95,0.35)';
  gc.lineWidth   = 1;
  gc.moveTo(0, surgeY); gc.lineTo(w, surgeY);
  gc.stroke(); gc.setLineDash([]);

  // Area fill
  gc.beginPath();
  crowdHistory.forEach((s, i) => {
    const x = i * step;
    const y = 50 - (s.count / maxVal) * 46;
    i === 0 ? gc.moveTo(x, y) : gc.lineTo(x, y);
  });
  gc.lineTo((crowdHistory.length - 1) * step, 50);
  gc.lineTo(0, 50); gc.closePath();
  gc.fillStyle = crowdSurgeActive
    ? 'rgba(255,95,95,0.12)' : 'rgba(90,180,255,0.10)';
  gc.fill();

  // Line
  gc.beginPath();
  crowdHistory.forEach((s, i) => {
    const x = i * step;
    const y = 50 - (s.count / maxVal) * 46;
    i === 0 ? gc.moveTo(x, y) : gc.lineTo(x, y);
  });
  gc.strokeStyle = crowdSurgeActive ? '#ff5f5f' : '#5ab4ff';
  gc.lineWidth   = 1.5;
  gc.stroke();

  // Dot titik terkini
  const lx = (crowdHistory.length - 1) * step;
  const ly = 50 - (crowdHistory[crowdHistory.length - 1].count / maxVal) * 46;
  gc.beginPath();
  gc.arc(lx, ly, 3, 0, Math.PI * 2);
  gc.fillStyle = crowdSurgeActive ? '#ff5f5f' : '#5ab4ff';
  gc.fill();

  // Label max
  gc.fillStyle = 'rgba(85,96,112,0.8)';
  gc.font      = '8px "Space Mono", monospace';
  gc.fillText(maxVal, 2, 10);
  gc.fillText('0', 2, 48);
}

// Toggle fitur crowd surge
function toggleCrowdSurge() {
  crowdSurgeEnabled = !crowdSurgeEnabled;
  const btn = document.getElementById('btnCrowdSurge');
  if (btn) btn.textContent = crowdSurgeEnabled ? '👥 Surge: ON' : '👥 Surge: OFF';
  if (!crowdSurgeEnabled) {
    resetCrowdSurge();
  }
  sysLog(`Deteksi surge ${crowdSurgeEnabled ? 'diaktifkan' : 'dimatikan'}`, 'info');
}

function resetCrowdSurge() {
  crowdHistory       = [];
  crowdSurgeActive   = false;
  crowdSurgeAlerted  = false;
  lastCrowdSample    = 0;
  lastSurgeAlertTime = 0;
  setpill('surgePill', 'off', 'SURGE: NORMAL');
  const surgeEl = document.getElementById('surgeBanner');
  if (surgeEl) surgeEl.style.display = 'none';
  const cvs = document.getElementById('crowdGraphCanvas');
  if (cvs) cvs.getContext('2d').clearRect(0, 0, cvs.width, cvs.height);
  const surgeCountEl = document.getElementById('surgeCount');
  if (surgeCountEl) surgeCountEl.textContent = '0';
  const deltaEl = document.getElementById('surgeDelta');
  if (deltaEl) deltaEl.textContent = '+0';
}

// ── Zone functions ────────────────────────────────────

// Cek apakah ada zona yang aktif
function hasActiveZones() {
  return zones.some(z => z.active);
}

// Cek apakah titik {x,y} berada di dalam salah satu zona aktif
function isInsideAnyZone(pt) {
  return zones.some(z => z.active &&
    pt.x >= z.x && pt.x <= z.x + z.w &&
    pt.y >= z.y && pt.y <= z.y + z.h
  );
}

// Toggle mode gambar zona
function toggleZoneMode() {
  zoneMode = !zoneMode;
  const btn     = document.getElementById('btnZone');
  const btnSide = document.getElementById('btnZoneSidebar');
  const hint    = document.getElementById('zoneDrawHint');
  const zCvs    = document.getElementById('zoneCanvas');

  if (zoneMode) {
    // Sinkronisasi ukuran canvas zona dengan video
    syncZoneCanvas();
    zCvs.style.display = 'block';
    zCvs.className     = 'drawing';
    hint.style.display = 'block';
    if (btn)     btn.textContent     = '✕ Selesai Gambar';
    if (btnSide) btnSide.textContent = '✕ Selesai Gambar';
    sysLog('Mode gambar zona aktif — klik & seret di video', 'info');

    // Pasang event mouse
    zCvs.addEventListener('mousedown',  onZoneMouseDown);
    zCvs.addEventListener('mousemove',  onZoneMouseMove);
    zCvs.addEventListener('mouseup',    onZoneMouseUp);
    // Touch support
    zCvs.addEventListener('touchstart', onZoneTouchStart, { passive: false });
    zCvs.addEventListener('touchmove',  onZoneTouchMove,  { passive: false });
    zCvs.addEventListener('touchend',   onZoneTouchEnd);
  } else {
    zCvs.className     = 'idle';
    hint.style.display = 'none';
    if (btn)     btn.textContent     = '⬡ Zona Pantau';
    if (btnSide) btnSide.textContent = '✏ Gambar Zona Baru';

    // Lepas event
    zCvs.removeEventListener('mousedown',  onZoneMouseDown);
    zCvs.removeEventListener('mousemove',  onZoneMouseMove);
    zCvs.removeEventListener('mouseup',    onZoneMouseUp);
    zCvs.removeEventListener('touchstart', onZoneTouchStart);
    zCvs.removeEventListener('touchmove',  onZoneTouchMove);
    zCvs.removeEventListener('touchend',   onZoneTouchEnd);

    // Sembunyikan canvas jika tidak ada zona
    if (zones.length === 0) zCvs.style.display = 'none';

    // Redraw zona final (tanpa preview)
    redrawZoneCanvas();
    sysLog(`Mode gambar selesai — ${zones.length} zona aktif`, 'ok');
  }
}

// Sinkronisasi ukuran zoneCanvas dengan ukuran render video
function syncZoneCanvas() {
  const wrap = document.querySelector('.cam-wrap');
  const zCvs = document.getElementById('zoneCanvas');
  if (!wrap || !zCvs) return;
  const rect      = wrap.getBoundingClientRect();
  zCvs.width      = rect.width;
  zCvs.height     = rect.height;
  // Skala: video asli ke tampilan
  zCvs._scaleX    = (video.videoWidth  || rect.width)  / rect.width;
  zCvs._scaleY    = (video.videoHeight || rect.height) / rect.height;
}

// Ambil koordinat relatif terhadap zoneCanvas (dalam skala VIDEO asli)
function getZoneCoords(e, zCvs) {
  const rect  = zCvs.getBoundingClientRect();
  const rawX  = (e.clientX - rect.left);
  const rawY  = (e.clientY - rect.top);
  return {
    // Koordinat dalam ruang tampilan (untuk gambar di canvas zona)
    dispX: rawX, dispY: rawY,
    // Koordinat dalam ruang video asli (untuk filtering objek)
    vidX: rawX * (zCvs._scaleX || 1),
    vidY: rawY * (zCvs._scaleY || 1),
  };
}

// ── Mouse events ──
function onZoneMouseDown(e) {
  const zCvs = document.getElementById('zoneCanvas');
  const co   = getZoneCoords(e, zCvs);
  zoneDrawing  = true;
  zoneStart    = co;
  zoneCurrent  = { x: co.dispX, y: co.dispY, w: 0, h: 0 };
}

function onZoneMouseMove(e) {
  if (!zoneDrawing) return;
  const zCvs = document.getElementById('zoneCanvas');
  const co   = getZoneCoords(e, zCvs);
  zoneCurrent = {
    x: Math.min(zoneStart.dispX, co.dispX),
    y: Math.min(zoneStart.dispY, co.dispY),
    w: Math.abs(co.dispX - zoneStart.dispX),
    h: Math.abs(co.dispY - zoneStart.dispY),
  };
  redrawZoneCanvas(zoneCurrent);
}

function onZoneMouseUp(e) {
  if (!zoneDrawing) return;
  zoneDrawing = false;
  const zCvs  = document.getElementById('zoneCanvas');
  const co    = getZoneCoords(e, zCvs);

  const dispX = Math.min(zoneStart.dispX, co.dispX);
  const dispY = Math.min(zoneStart.dispY, co.dispY);
  const dispW = Math.abs(co.dispX - zoneStart.dispX);
  const dispH = Math.abs(co.dispY - zoneStart.dispY);

  // Minimal ukuran zona 30x30 px tampilan
  if (dispW < 30 || dispH < 30) { redrawZoneCanvas(); return; }

  // Simpan dalam koordinat VIDEO asli untuk filtering
  const sx = zCvs._scaleX || 1;
  const sy = zCvs._scaleY || 1;
  addZone({
    dispX, dispY, dispW, dispH,           // koordinat tampilan (untuk gambar)
    x: dispX * sx, y: dispY * sy,         // koordinat video asli (untuk filter)
    w: dispW * sx, h: dispH * sy,
  });

  zoneStart   = null;
  zoneCurrent = null;
  redrawZoneCanvas();
}

// ── Touch events ──
function onZoneTouchStart(e) {
  e.preventDefault();
  const t  = e.touches[0];
  onZoneMouseDown({ clientX: t.clientX, clientY: t.clientY });
}
function onZoneTouchMove(e) {
  e.preventDefault();
  const t  = e.touches[0];
  onZoneMouseMove({ clientX: t.clientX, clientY: t.clientY });
}
function onZoneTouchEnd(e) {
  const t  = e.changedTouches[0];
  onZoneMouseUp({ clientX: t.clientX, clientY: t.clientY });
}

// ── Tambah zona ke daftar ──
function addZone(coords) {
  zoneCounter++;
  const color = ZONE_COLORS[(zoneCounter - 1) % ZONE_COLORS.length];
  const zone  = {
    id: zoneCounter,
    label: `Zona ${zoneCounter}`,
    color,
    active: true,
    ...coords,
  };
  zones.push(zone);
  updateZonePill();
  renderZoneList();
  sysLog(`Zona ${zoneCounter} ditambahkan`, 'ok');
}

// ── Gambar ulang semua zona di canvas zona ──
function redrawZoneCanvas(preview) {
  const zCvs = document.getElementById('zoneCanvas');
  if (!zCvs) return;
  const zc   = zCvs.getContext('2d');
  zc.clearRect(0, 0, zCvs.width, zCvs.height);

  // Gambar zona yang tersimpan
  zones.forEach(z => {
    if (!z.active) {
      // Zona nonaktif: outline putus-putus redup
      zc.strokeStyle = `${z.color}55`;
      zc.lineWidth   = 1;
      zc.fillStyle   = 'transparent';
      zc.setLineDash([4, 6]);
    } else {
      zc.strokeStyle = z.color;
      zc.lineWidth   = 2;
      zc.fillStyle   = `${z.color}18`;
      zc.setLineDash([]);
    }
    zc.strokeRect(z.dispX, z.dispY, z.dispW, z.dispH);
    zc.fillRect(z.dispX, z.dispY, z.dispW, z.dispH);
    zc.setLineDash([]);

    // Label zona
    zc.fillStyle = z.active ? z.color : `${z.color}66`;
    zc.font      = 'bold 10px "Space Mono", monospace';
    zc.fillText(z.label, z.dispX + 6, z.dispY + 14);

    // Sudut kecil
    if (z.active) {
      const cs = 8;
      zc.strokeStyle = z.color; zc.lineWidth = 2; zc.setLineDash([]);
      [[z.dispX,z.dispY,cs,0,0,cs],[z.dispX+z.dispW,z.dispY,-cs,0,0,cs],
       [z.dispX,z.dispY+z.dispH,cs,0,0,-cs],[z.dispX+z.dispW,z.dispY+z.dispH,-cs,0,0,-cs]]
      .forEach(([ax,ay,dx1,dy1,dx2,dy2])=>{
        zc.beginPath(); zc.moveTo(ax+dx1,ay+dy1); zc.lineTo(ax,ay); zc.lineTo(ax+dx2,ay+dy2); zc.stroke();
      });
    }
  });

  // Preview saat sedang drag
  if (preview && preview.w > 5 && preview.h > 5) {
    const previewColor = ZONE_COLORS[zones.length % ZONE_COLORS.length];
    zc.strokeStyle = previewColor;
    zc.lineWidth   = 1.5;
    zc.fillStyle   = `${previewColor}12`;
    zc.setLineDash([6, 4]);
    zc.strokeRect(preview.x, preview.y, preview.w, preview.h);
    zc.fillRect(preview.x, preview.y, preview.w, preview.h);
    zc.setLineDash([]);
    zc.fillStyle = previewColor;
    zc.font      = '9px "Space Mono", monospace';
    zc.fillText(`${Math.round(preview.w)} × ${Math.round(preview.h)}`, preview.x + 4, preview.y + 12);
  }

  // Update HUD jumlah zona
  const hud = document.getElementById('zoneHud');
  if (hud) {
    const activeCount = zones.filter(z => z.active).length;
    hud.style.display = zones.length > 0 ? 'block' : 'none';
    document.getElementById('zoneHudCount').textContent = activeCount;
  }
}

// ── Toggle aktif/nonaktif satu zona ──
function toggleZone(id) {
  const z = zones.find(z => z.id === id);
  if (!z) return;
  z.active = !z.active;
  renderZoneList();
  redrawZoneCanvas();
  updateZonePill();
  sysLog(`${z.label} ${z.active ? 'diaktifkan' : 'dinonaktifkan'}`, 'info');
}

// ── Hapus satu zona ──
function removeZone(id) {
  zones = zones.filter(z => z.id !== id);
  if (zones.length === 0) {
    document.getElementById('zoneCanvas').style.display = 'none';
  }
  renderZoneList();
  redrawZoneCanvas();
  updateZonePill();
  sysLog(`Zona ${id} dihapus`, 'info');
}

// ── Hapus semua zona ──
function clearAllZones() {
  zones       = [];
  zoneCounter = 0;
  if (zoneMode) toggleZoneMode();
  const zCvs = document.getElementById('zoneCanvas');
  if (zCvs) { zCvs.getContext('2d').clearRect(0,0,zCvs.width,zCvs.height); zCvs.style.display='none'; }
  renderZoneList();
  updateZonePill();
  sysLog('Semua zona dihapus', 'info');
}

// ── Render daftar zona di sidebar ──
function renderZoneList() {
  const list = document.getElementById('zoneList');
  if (!list) return;
  if (zones.length === 0) {
    list.innerHTML = '<div class="zone-empty">Belum ada zona — klik gambar zona baru</div>';
    return;
  }
  list.innerHTML = '';
  zones.forEach(z => {
    const item = document.createElement('div');
    item.className = 'zone-item';
    item.innerHTML = `
      <div class="zone-color-dot" style="background:${z.color}"></div>
      <span class="zone-item-label">${z.label}</span>
      <button class="zone-toggle ${z.active ? 'active' : ''}"
        onclick="toggleZone(${z.id})">${z.active ? 'ON' : 'OFF'}</button>
      <button class="zone-item-btn" onclick="removeZone(${z.id})" title="Hapus zona">✕</button>
    `;
    list.appendChild(item);
  });
}

// ── Update pill zona di header ──
function updateZonePill() {
  const active = zones.filter(z => z.active).length;
  const badge  = document.getElementById('zoneBadge');
  if (badge) {
    badge.style.display  = active > 0 ? 'inline' : 'none';
    badge.textContent    = active;
  }
  setpill('zonePill', active > 0 ? 'active' : 'off',
    active > 0 ? `ZONA: ${active} AKTIF` : 'ZONA: OFF');
}

// ── Helpers ──────────────────────────────────────────
function updateDuration() {
  if (!sessionStart) return;
  document.getElementById('statDuration').textContent = Math.round((Date.now() - sessionStart) / 1000);
}
function updateThreshold(val) {
  threshold = val / 100;
  document.getElementById('sensVal').textContent = val + '%';
}
function updateAlertTime(val) {
  alertTimeSec = parseInt(val);
  stationaryObjs = {};
  sysLog(`Waktu alert: ${val} detik`, 'info');
}
function updateOwnerRadius(val) {
  ownerRadiusPct = parseInt(val) / 100;
  document.getElementById('radiusVal').textContent = val + '%';
  sysLog(`Radius pemilik: ${val}% lebar frame`, 'info');
}
function toggleFullscreen() {
  if (!document.fullscreenElement) document.documentElement.requestFullscreen().catch(() => {});
  else document.exitFullscreen().catch(() => {});
}
function clearAll() {
  clearEvidence();
  document.getElementById('alertLog').innerHTML = '<div class="log-empty">Belum ada alert</div>';
  document.getElementById('alertBadge').style.display = 'none';
  totalAlerts = 0;
  document.getElementById('statAlerts').textContent = '0';
  stationaryObjs = {};
  stopAlarm(); closeModal();
  resetPeopleCounter();
  resetSuspicious();
  resetCrowdSurge();
  clearAllZones();
  sysLog('Semua data direset', 'info');
}
function setHud(text) { document.getElementById('hudTop').textContent = text; }
function setpill(id, cls, text) {
  const el = document.getElementById(id);
  if (el) { el.className = `pill ${cls}`; el.textContent = text; }
}
function sysLog(msg, type = 'info') {
  const panel = document.getElementById('sysLog');
  const ts    = new Date().toLocaleTimeString('id-ID');
  const line  = document.createElement('div');
  line.className = 'sys-log-line';
  line.innerHTML = `<span class="ts">[${ts}]</span> <span class="${type}">${msg}</span>`;
  panel.appendChild(line);
  panel.scrollTop = panel.scrollHeight;
}
document.addEventListener('click', e => {
  if (e.target.id === 'alarmModal')      closeModal();
  if (e.target.id === 'evidenceModal')   closeEvidenceModal();
  if (e.target.id === 'whitelistModal')  closeWhitelist();
});