'use strict';

// ============================================================
// HẰNG SỐ CÀI ĐẶT — chỉnh các giá trị này để thay đổi hành vi
// ============================================================

/** Thời gian (ms) tất cả điều kiện phải đạt LIÊN TIẾP trước khi chụp */
const STABLE_DURATION_MS = 500;

/**
 * Ngưỡng YAW (xoay đầu trái/phải).
 * Công thức: (vị trí X mũi − trung điểm X hai má) / chiều rộng mặt
 * 0 = thẳng mặt; ±0.10 ≈ ±10 độ; giảm để nghiêm hơn, tăng để dễ hơn.
 */
const YAW_THRESHOLD = 0.10;

/**
 * Ngưỡng PITCH (cúi/ngẩng đầu).
 * Công thức: độ lệch của mũi so với vị trí trung lập trong chiều dọc mặt
 * 0 = thẳng mặt; ±0.08 ≈ ±10 độ; giảm để nghiêm hơn.
 */
const PITCH_THRESHOLD = 0.08;

/**
 * Tỉ lệ trung lập của mũi trong chiều dọc (trán=0, cằm=1) khi mặt thẳng.
 * Giá trị ~0.55 đã được hiệu chỉnh thực nghiệm với Face Mesh landmarks.
 */
const NEUTRAL_NOSE_RATIO = 0.55;

/**
 * Ngưỡng Laplacian variance để đánh giá độ sắc nét.
 * > 100 = đủ sắc nét; tăng nếu muốn yêu cầu ảnh sắc hơn.
 */
const SHARPNESS_THRESHOLD = 100;

/**
 * Ngưỡng độ sáng trung bình (0–255) trên vùng khuôn mặt.
 * > 50 = đủ sáng; tăng nếu muốn yêu cầu sáng hơn.
 */
const BRIGHTNESS_THRESHOLD = 50;

// ============================================================
// DOM ELEMENTS
// ============================================================

const video             = document.getElementById('video');
const overlayCanvas     = document.getElementById('overlay-canvas');
const overlayCtx        = overlayCanvas.getContext('2d');
const captureCanvas     = document.getElementById('capture-canvas');
const captureCtx        = captureCanvas.getContext('2d');
const statusEl          = document.getElementById('status');
const progressContainer = document.getElementById('progress-container');
const progressBar       = document.getElementById('progress-bar');
const capturedSection   = document.getElementById('captured-section');
const previewImg        = document.getElementById('preview-img');
const savedFilename     = document.getElementById('saved-filename');
const retakeBtn         = document.getElementById('retake-btn');

// Canvas phụ nhỏ dùng để tính sharpness / brightness trên vùng mặt
const tempCanvas = document.createElement('canvas');
const tempCtx    = tempCanvas.getContext('2d');

// ============================================================
// BIẾN TRẠNG THÁI
// ============================================================

let faceMeshModel   = null;   // Instance MediaPipe FaceMesh
let videoStream     = null;   // MediaStream đang mở
let isPaused        = false;  // true sau khi đã chụp, chờ người dùng nhấn "Chụp lại"
let isSending       = false;  // guard tránh gọi faceMesh.send() đồng thời
let stableStartTime = null;   // Thời điểm bắt đầu đạt tất cả điều kiện
let animFrameId     = null;   // ID của requestAnimationFrame hiện tại

// ============================================================
// ĐIỂM VÀO — khởi động toàn bộ ứng dụng
// ============================================================

async function init() {
  // Kiểm tra hỗ trợ WebRTC
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    setStatus('Trình duyệt không hỗ trợ camera (WebRTC). Vui lòng dùng Chrome mới nhất.', 'error');
    return;
  }

  retakeBtn.addEventListener('click', handleRetake);

  try {
    await startCamera();
  } catch (err) {
    handleCameraError(err);
    return;
  }

  try {
    await setupFaceMesh();
  } catch (err) {
    console.error('[FaceMesh] Lỗi khởi tạo:', err);
    setStatus('Không thể tải mô hình nhận diện mặt. Kiểm tra kết nối mạng.', 'error');
    return;
  }

  // Bắt đầu vòng lặp detection
  runDetectionLoop();
}

// ============================================================
// CAMERA
// ============================================================

/** Xin quyền và mở camera trước (facing user) */
async function startCamera() {
  setStatus('Đang xin quyền camera...', 'waiting');

  videoStream = await navigator.mediaDevices.getUserMedia({
    video: {
      facingMode: 'user',
      width:  { ideal: 640 },
      height: { ideal: 480 },
    },
    audio: false,
  });

  video.srcObject = videoStream;

  // Chờ video sẵn sàng play
  await new Promise((resolve, reject) => {
    video.onloadedmetadata = () => video.play().then(resolve).catch(reject);
    video.onerror = reject;
  });

  // Đồng bộ kích thước overlay canvas ngay và mỗi khi video thay đổi
  syncCanvasSize();
  video.addEventListener('resize', syncCanvasSize);
}

/** Đồng bộ kích thước pixel của overlay canvas với video */
function syncCanvasSize() {
  overlayCanvas.width  = video.videoWidth  || 640;
  overlayCanvas.height = video.videoHeight || 480;
}

// ============================================================
// MEDIAPIPE FACE MESH
// ============================================================

/** Khởi tạo và cấu hình MediaPipe FaceMesh */
async function setupFaceMesh() {
  setStatus('Đang tải mô hình nhận diện mặt (lần đầu có thể mất vài giây)...', 'waiting');

  // locateFile() trả về URL để tải WASM + model files từ cùng CDN
  faceMeshModel = new FaceMesh({
    locateFile: (file) =>
      `https://cdn.jsdelivr.net/npm/@mediapipe/face_mesh@0.4.1633559619/${file}`,
  });

  faceMeshModel.setOptions({
    maxNumFaces: 2,               // Detect tối đa 2 mặt để biết khi có >1 người
    refineLandmarks: false,        // Không cần iris landmarks → nhanh hơn
    minDetectionConfidence: 0.5,
    minTrackingConfidence: 0.5,
  });

  // Đăng ký callback nhận kết quả
  faceMeshModel.onResults(onFaceMeshResults);

  // Preload WASM & model weights (nếu version hỗ trợ)
  if (typeof faceMeshModel.initialize === 'function') {
    await faceMeshModel.initialize();
  }

  setStatus('Sẵn sàng — nhìn thẳng vào camera', 'ready');
}

// ============================================================
// VÒNG LẶP DETECTION
// ============================================================

/** Gửi từng frame video lên FaceMesh, tránh gọi đồng thời */
async function runDetectionLoop() {
  if (isPaused) return;

  if (!isSending && video.readyState >= HTMLMediaElement.HAVE_ENOUGH_DATA) {
    isSending = true;
    try {
      await faceMeshModel.send({ image: video });
    } catch (e) {
      // Lỗi riêng lẻ không dừng vòng lặp
      console.warn('[FaceMesh] send error:', e);
    } finally {
      isSending = false;
    }
  }

  animFrameId = requestAnimationFrame(runDetectionLoop);
}

// ============================================================
// XỬ LÝ KẾT QUẢ DETECTION
// ============================================================

/**
 * Callback được gọi mỗi khi FaceMesh xử lý xong một frame.
 * Thứ tự kiểm tra: số mặt → góc nghiêng → độ sắc nét → độ sáng → stable timer.
 * @param {Object} results  Kết quả từ MediaPipe FaceMesh
 */
function onFaceMeshResults(results) {
  if (isPaused) return;

  const faces = results.multiFaceLandmarks || [];

  // Xóa overlay bounding box cũ
  overlayCtx.clearRect(0, 0, overlayCanvas.width, overlayCanvas.height);

  // ── Điều kiện 1: đúng 1 khuôn mặt ──────────────────────────
  if (faces.length === 0) {
    resetStableTimer();
    setStatus('Không tìm thấy mặt', 'warning');
    return;
  }
  if (faces.length > 1) {
    resetStableTimer();
    setStatus('Phát hiện >1 mặt — chỉ để 1 người trước camera', 'warning');
    return;
  }

  const landmarks = faces[0];

  // Vẽ bounding box lên overlay (bình luận dòng dưới nếu không muốn)
  drawFaceBox(landmarks);

  // ── Điều kiện 2: mặt chính diện (yaw & pitch) ───────────────
  const { yawRatio, pitchOffset } = estimateFacePose(landmarks);

  if (Math.abs(yawRatio) > YAW_THRESHOLD) {
    resetStableTimer();
    const dir = yawRatio > 0 ? 'sang trái' : 'sang phải';
    setStatus(`Giữ mặt chính diện (đang xoay ${dir})`, 'warning');
    return;
  }

  if (Math.abs(pitchOffset) > PITCH_THRESHOLD) {
    resetStableTimer();
    const dir = pitchOffset > 0 ? 'xuống' : 'lên';
    setStatus(`Giữ mặt chính diện (đang cúi/ngẩng ${dir})`, 'warning');
    return;
  }

  // ── Lấy crop khuôn mặt để tính sharpness & brightness ───────
  const faceCrop = getFaceCrop(landmarks);
  if (!faceCrop) {
    resetStableTimer();
    setStatus('Không thể đọc vùng khuôn mặt', 'warning');
    return;
  }

  // ── Điều kiện 3: độ sắc nét ─────────────────────────────────
  const sharpness = computeSharpness(faceCrop);
  if (sharpness < SHARPNESS_THRESHOLD) {
    resetStableTimer();
    setStatus(`Ảnh bị mờ (${sharpness.toFixed(0)} < ${SHARPNESS_THRESHOLD}) — giữ yên tay`, 'warning');
    return;
  }

  // ── Điều kiện 4: độ sáng ────────────────────────────────────
  const brightness = computeBrightness(faceCrop);
  if (brightness < BRIGHTNESS_THRESHOLD) {
    resetStableTimer();
    setStatus(`Ánh sáng yếu (${brightness.toFixed(0)} < ${BRIGHTNESS_THRESHOLD}) — cần thêm ánh sáng`, 'warning');
    return;
  }

  // ── Tất cả điều kiện đạt → chạy stable timer ────────────────
  const now = Date.now();
  if (stableStartTime === null) {
    stableStartTime = now;
  }

  const elapsed     = now - stableStartTime;
  const percentage  = Math.min(100, (elapsed / STABLE_DURATION_MS) * 100);
  showProgressBar(percentage);
  setStatus('Đủ điều kiện, đang chụp...', 'capturing');

  if (elapsed >= STABLE_DURATION_MS) {
    takePhoto();
  }
}

// ============================================================
// ƯỚC LƯỢNG GÓC NGHIÊNG (YAW / PITCH)
// ============================================================

/**
 * Tính tỉ lệ yaw và pitch từ face landmarks.
 * Không cần calibrate camera — dùng hình học tương đối.
 *
 * Landmark indices (MediaPipe Face Mesh 468 points):
 *   4   = đầu mũi
 *   10  = trán giữa
 *   152 = cằm
 *   234 = má trái (gần tai trái)
 *   454 = má phải (gần tai phải)
 *
 * @param {Array} landmarks   Mảng 468 NormalizedLandmark {x,y,z}
 * @returns {{ yawRatio: number, pitchOffset: number }}
 */
function estimateFacePose(landmarks) {
  const nose   = landmarks[4];
  const fore   = landmarks[10];
  const chin   = landmarks[152];
  const lCheek = landmarks[234];  // má trái
  const rCheek = landmarks[454];  // má phải

  // --- YAW: offset X mũi so với trung điểm hai má, chuẩn hoá theo chiều rộng ---
  // 0 = thẳng; ±0.10 ≈ ±10°; ±0.5 ≈ ±90°
  const cheekMidX = (lCheek.x + rCheek.x) / 2;
  const faceWidth = Math.abs(rCheek.x - lCheek.x);
  const yawRatio  = faceWidth > 0.01 ? (nose.x - cheekMidX) / faceWidth : 0;

  // --- PITCH: vị trí Y mũi trong khoảng [trán, cằm], lệch so với trung lập ---
  // NEUTRAL_NOSE_RATIO (~0.55) là vị trí tự nhiên khi mặt thẳng
  // offset > 0 = ngẩng; offset < 0 = cúi; ±0.08 ≈ ±10°
  const faceHeight  = Math.abs(chin.y - fore.y);
  const noseRatio   = faceHeight > 0.01 ? (nose.y - fore.y) / faceHeight : NEUTRAL_NOSE_RATIO;
  const pitchOffset = noseRatio - NEUTRAL_NOSE_RATIO;

  return { yawRatio, pitchOffset };
}

// ============================================================
// LẤY CROP KHUÔN MẶT
// ============================================================

/**
 * Cắt vùng khuôn mặt từ video dựa trên bounding box landmarks,
 * sau đó resize về tối đa 96×96 px để tăng tốc tính toán.
 *
 * @param {Array} landmarks
 * @returns {ImageData|null}
 */
function getFaceCrop(landmarks) {
  try {
    // Tìm bounding box bao tất cả 468 landmarks
    let minX = Infinity, maxX = -Infinity;
    let minY = Infinity, maxY = -Infinity;

    for (const lm of landmarks) {
      if (lm.x < minX) minX = lm.x;
      if (lm.x > maxX) maxX = lm.x;
      if (lm.y < minY) minY = lm.y;
      if (lm.y > maxY) maxY = lm.y;
    }

    // Thêm padding 15% mỗi chiều
    const padX = (maxX - minX) * 0.15;
    const padY = (maxY - minY) * 0.15;
    minX = Math.max(0, minX - padX);
    maxX = Math.min(1, maxX + padX);
    minY = Math.max(0, minY - padY);
    maxY = Math.min(1, maxY + padY);

    const vw = video.videoWidth;
    const vh = video.videoHeight;
    const sx = Math.floor(minX * vw);
    const sy = Math.floor(minY * vh);
    const sw = Math.max(1, Math.floor((maxX - minX) * vw));
    const sh = Math.max(1, Math.floor((maxY - minY) * vh));

    // Resize về tối đa 96×96 để giảm tải CPU trong tính toán
    const dw = Math.min(sw, 96);
    const dh = Math.min(sh, 96);

    tempCanvas.width  = dw;
    tempCanvas.height = dh;
    tempCtx.drawImage(video, sx, sy, sw, sh, 0, 0, dw, dh);

    return tempCtx.getImageData(0, 0, dw, dh);
  } catch (e) {
    return null;
  }
}

// ============================================================
// TÍNH ĐỘ SẮC NÉT — Laplacian Variance
// ============================================================

/**
 * Áp dụng Laplacian kernel 3×3 lên ảnh grayscale, tính variance.
 * Variance cao → ảnh nhiều cạnh sắc → không bị mờ.
 * Kernel: [[-1,-1,-1], [-1,8,-1], [-1,-1,-1]]
 *
 * @param {ImageData} imageData
 * @returns {number}
 */
function computeSharpness(imageData) {
  const { data, width, height } = imageData;
  if (width < 3 || height < 3) return 0;

  // Bước 1: chuyển sang grayscale (công thức luminance BT.601)
  const gray = new Uint8Array(width * height);
  for (let i = 0; i < gray.length; i++) {
    gray[i] = Math.round(
      0.299 * data[i * 4] +
      0.587 * data[i * 4 + 1] +
      0.114 * data[i * 4 + 2]
    );
  }

  // Bước 2: tính Laplacian và cộng dồn sum / sumSq
  let sum   = 0;
  let sumSq = 0;
  const count = (width - 2) * (height - 2);

  for (let y = 1; y < height - 1; y++) {
    for (let x = 1; x < width - 1; x++) {
      // Áp kernel bằng cách tổng có dấu 8 neighbor + 8×trung tâm
      const lap = (
        (-gray[(y - 1) * width + (x - 1)]) + (-gray[(y - 1) * width + x]) + (-gray[(y - 1) * width + (x + 1)]) +
        (-gray[y       * width + (x - 1)]) + (8 * gray[y * width + x])    + (-gray[y       * width + (x + 1)]) +
        (-gray[(y + 1) * width + (x - 1)]) + (-gray[(y + 1) * width + x]) + (-gray[(y + 1) * width + (x + 1)])
      );
      sum   += lap;
      sumSq += lap * lap;
    }
  }

  // Bước 3: variance = E[X²] − E[X]²
  const mean     = sum / count;
  const variance = (sumSq / count) - (mean * mean);
  return Math.max(0, variance);
}

// ============================================================
// TÍNH ĐỘ SÁNG — Average Luminance
// ============================================================

/**
 * Trung bình luminance của tất cả pixel trong ImageData (0–255).
 * @param {ImageData} imageData
 * @returns {number}
 */
function computeBrightness(imageData) {
  const { data } = imageData;
  const pixelCount = data.length / 4;
  if (pixelCount === 0) return 0;

  let total = 0;
  for (let i = 0; i < data.length; i += 4) {
    total += 0.299 * data[i] + 0.587 * data[i + 1] + 0.114 * data[i + 2];
  }
  return total / pixelCount;
}

// ============================================================
// CHỤP VÀ TỰ ĐỘNG TẢI XUỐNG
// ============================================================

/** Chụp frame hiện tại, tạo file JPEG và trigger download tự động */
function takePhoto() {
  // Dừng vòng lặp detection tránh chụp nhiều lần
  isPaused = true;
  if (animFrameId) {
    cancelAnimationFrame(animFrameId);
    animFrameId = null;
  }

  hideProgressBar();
  setStatus('Đang lưu ảnh...', 'capturing');

  // Vẽ frame video lên capture canvas
  captureCanvas.width  = video.videoWidth;
  captureCanvas.height = video.videoHeight;

  // Lật ảnh để khớp với hiệu ứng gương trên video (scaleX(-1))
  captureCtx.save();
  captureCtx.translate(captureCanvas.width, 0);
  captureCtx.scale(-1, 1);
  captureCtx.drawImage(video, 0, 0);
  captureCtx.restore();

  // Tên file: photo_YYYY-MM-DD_HH-MM-SS.jpg
  const ts = new Date()
    .toISOString()
    .replace('T', '_')
    .replace(/:/g, '-')
    .split('.')[0];
  const filename = `photo_${ts}.jpg`;

  // Encode sang JPEG chất lượng 95%
  const dataURL = captureCanvas.toDataURL('image/jpeg', 0.95);

  // Tạo thẻ <a> ẩn, set download và gọi .click() — trình duyệt sẽ lưu file
  const link = document.createElement('a');
  link.href     = dataURL;
  link.download = filename;
  link.style.display = 'none';
  document.body.appendChild(link);
  link.click();
  // Dọn dẹp sau 1 tick
  setTimeout(() => document.body.removeChild(link), 100);

  // Hiển thị ảnh vừa chụp trong khu vực preview
  previewImg.src              = dataURL;
  savedFilename.textContent   = `Đã lưu: ${filename}`;
  capturedSection.style.display = 'block';
  setStatus(`Đã lưu: ${filename}`, 'success');
}

// ============================================================
// VẼ BOUNDING BOX LÊN OVERLAY
// ============================================================

/**
 * Vẽ khung chữ nhật bao quanh khuôn mặt trên overlay canvas.
 * Màu xanh cyan khi phát hiện mặt.
 * @param {Array} landmarks
 */
function drawFaceBox(landmarks) {
  let minX = Infinity, maxX = -Infinity;
  let minY = Infinity, maxY = -Infinity;

  for (const lm of landmarks) {
    if (lm.x < minX) minX = lm.x;
    if (lm.x > maxX) maxX = lm.x;
    if (lm.y < minY) minY = lm.y;
    if (lm.y > maxY) maxY = lm.y;
  }

  const cw = overlayCanvas.width;
  const ch = overlayCanvas.height;

  overlayCtx.strokeStyle = '#22d3ee';
  overlayCtx.lineWidth   = 2.5;
  overlayCtx.strokeRect(
    minX * cw,
    minY * ch,
    (maxX - minX) * cw,
    (maxY - minY) * ch
  );
}

// ============================================================
// UI HELPERS
// ============================================================

/**
 * Cập nhật nội dung và màu sắc của trạng thái.
 * @param {string} message
 * @param {'waiting'|'error'|'warning'|'ready'|'capturing'|'success'} type
 */
function setStatus(message, type = 'waiting') {
  statusEl.textContent = message;
  statusEl.className   = `status status-${type}`;
}

/** Hiển thị thanh tiến trình với % nhất định */
function showProgressBar(percentage) {
  progressContainer.style.display = 'block';
  progressBar.style.width = percentage + '%';
}

/** Ẩn và reset thanh tiến trình */
function hideProgressBar() {
  progressContainer.style.display = 'none';
  progressBar.style.width = '0%';
}

/** Reset timer đếm thời gian ổn định */
function resetStableTimer() {
  stableStartTime = null;
  hideProgressBar();
}

// ============================================================
// CHỤP LẠI
// ============================================================

/** Xử lý nút "Chụp lại" — reset toàn bộ về trạng thái ban đầu */
function handleRetake() {
  capturedSection.style.display = 'none';
  previewImg.src              = '';
  savedFilename.textContent   = '';
  isPaused                    = false;
  stableStartTime             = null;
  setStatus('Sẵn sàng — nhìn thẳng vào camera', 'ready');
  runDetectionLoop();
}

// ============================================================
// XỬ LÝ LỖI CAMERA
// ============================================================

/** Hiển thị thông báo lỗi phù hợp theo loại lỗi camera */
function handleCameraError(err) {
  console.error('[Camera Error]', err.name, err.message);

  const msgs = {
    NotAllowedError:      'Bạn chưa cấp quyền camera. Nhấn vào icon ổ khoá trên thanh địa chỉ và cho phép Camera.',
    PermissionDeniedError:'Bạn chưa cấp quyền camera. Nhấn vào icon ổ khoá trên thanh địa chỉ và cho phép Camera.',
    NotFoundError:        'Không tìm thấy camera. Kiểm tra kết nối thiết bị và thử lại.',
    DevicesNotFoundError: 'Không tìm thấy camera. Kiểm tra kết nối thiết bị và thử lại.',
    NotReadableError:     'Camera đang bị ứng dụng khác chiếm dụng. Đóng chúng và tải lại trang.',
    OverconstrainedError: 'Camera không hỗ trợ cài đặt yêu cầu. Thử trình duyệt khác.',
  };

  const msg = msgs[err.name] || `Lỗi camera: ${err.message || err.name}`;
  setStatus(msg, 'error');
}

// ============================================================
// KHỞI CHẠY
// ============================================================
init();
