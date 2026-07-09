import os
import cv2
import onnxruntime as ort
import numpy as np
import threading
import time
import shutil
import psutil
import json
import glob
from flask import Flask, Response, request, jsonify, send_from_directory

app = Flask(__name__)

# ─── Config ───────────────────────────────────────────────────────────────────
MODEL_PATH    = "/home/leminh1356/helmet_detection/best.onnx"
CLASS_NAMES   = ["helmet", "no_helmet"]
NO_HELMET_ID  = 1
CONF_THRES    = 0.4
IOU_THRES     = 0.45
JPEG_QUALITY  = 75
INFER_EVERY   = 3
STREAM_FPS    = 15
SHUTDOWN_TOKEN = "raspberry-shutdown-2024"
CONFIG_FILE = "config.json"

# ─── Violation capture & management ──────────────────────────────────────────
VIOLATIONS_DIR = os.path.join("static", "violations")
os.makedirs(VIOLATIONS_DIR, exist_ok=True)

def load_config_from_file():
    """Đọc config từ file, nếu không có thì trả về mặc định."""
    default_config = {
        "capture_interval_sec": 5,
        "max_images": 10,
        "deletion_cycle_sec": 60,
        "deletion_batch_size": 1
    }
    try:
        with open(CONFIG_FILE, 'r') as f:
            saved = json.load(f)
        # Kiểm tra đủ key, nếu thiếu thì bổ sung từ mặc định
        for key in default_config:
            if key not in saved:
                saved[key] = default_config[key]
        return saved
    except (FileNotFoundError, json.JSONDecodeError):
        return default_config

def save_config_to_file(cfg):
    """Ghi config hiện tại ra file."""
    with open(CONFIG_FILE, 'w') as f:
        json.dump(cfg, f, indent=2)

# User‑adjustable settings
config = load_config_from_file()
config_lock = threading.Lock()

# ─── Load model ───────────────────────────────────────────────────────────────
session = ort.InferenceSession(MODEL_PATH, providers=["CPUExecutionProvider"])
input_meta = session.get_inputs()[0]
input_name = input_meta.name
input_shape = input_meta.shape
MODEL_H = input_shape[2] if isinstance(input_shape[2], int) else 640
MODEL_W = input_shape[3] if isinstance(input_shape[3], int) else 640

# ─── Shared state ─────────────────────────────────────────────────────────────
current_frame = None
no_helmet_count = 0
lock = threading.Lock()
frame_event = threading.Event()

# ─── Preprocessing, NMS, Inference (unchanged) ────────────────────────────────
def preprocess(frame):
    img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (MODEL_W, MODEL_H))
    img = img.astype(np.float32) / 255.0
    img = np.transpose(img, (2, 0, 1))
    img = np.expand_dims(img, axis=0)
    return img

def nms(boxes, scores, iou_thres):
    if len(boxes) == 0:
        return []
    x1 = boxes[:, 0]; y1 = boxes[:, 1]
    x2 = boxes[:, 2]; y2 = boxes[:, 3]
    areas = (x2 - x1) * (y2 - y1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        w = np.maximum(0, xx2 - xx1)
        h = np.maximum(0, yy2 - yy1)
        inter = w * h
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-6)
        order = order[np.where(iou <= iou_thres)[0] + 1]
    return keep

def run_inference(frame):
    orig_h, orig_w = frame.shape[:2]
    inp = preprocess(frame)
    outputs = session.run(None, {input_name: inp})
    preds = outputs[0][0].T
    boxes_raw = preds[:, :4]
    class_scores = preds[:, 4:]
    class_ids = np.argmax(class_scores, axis=1)
    confidences = np.max(class_scores, axis=1)
    mask = confidences >= CONF_THRES
    boxes_raw = boxes_raw[mask]
    confidences = confidences[mask]
    class_ids = class_ids[mask]
    scale_x = orig_w / MODEL_W
    scale_y = orig_h / MODEL_H
    boxes = np.zeros_like(boxes_raw)
    boxes[:, 0] = (boxes_raw[:, 0] - boxes_raw[:, 2] / 2) * scale_x
    boxes[:, 1] = (boxes_raw[:, 1] - boxes_raw[:, 3] / 2) * scale_y
    boxes[:, 2] = (boxes_raw[:, 0] + boxes_raw[:, 2] / 2) * scale_x
    boxes[:, 3] = (boxes_raw[:, 1] + boxes_raw[:, 3] / 2) * scale_y
    keep = nms(boxes, confidences, IOU_THRES)
    boxes = boxes[keep].astype(int)
    confidences = confidences[keep]
    class_ids = class_ids[keep]
    annotated = frame.copy()
    no_helmet = 0
    for box, conf, cls_id in zip(boxes, confidences, class_ids):
        x1, y1, x2, y2 = box
        label = CLASS_NAMES[cls_id] if cls_id < len(CLASS_NAMES) else str(cls_id)
        color = (0, 255, 0) if cls_id != NO_HELMET_ID else (0, 0, 255)
        if cls_id == NO_HELMET_ID:
            no_helmet += 1
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        cv2.putText(annotated, f"{label} {conf:.2f}",
                    (x1, max(y1 - 8, 0)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    cv2.putText(annotated, f"No Helmet: {no_helmet}",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
    return annotated, no_helmet

def save_violation_image(annotated_img):
    ts = time.strftime("%Y%m%d_%H%M%S")
    fname = f"violation_{ts}.jpg"
    path = os.path.join(VIOLATIONS_DIR, fname)
    cv2.imwrite(path, annotated_img, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])

# ─── Capture & Inference Loop ─────────────────────────────────────────────────
def capture_loop():
    global current_frame, no_helmet_count
    last_no_helmet = 0
    count = 0
    last_capture_time = 0.0
    while True:
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            time.sleep(2.0)
            continue
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    time.sleep(0.1)
                    continue
                count += 1
                if count % INFER_EVERY == 0:
                    annotated, last_no_helmet = run_inference(frame)
                    with lock:
                        current_frame = annotated
                        no_helmet_count = last_no_helmet
                    frame_event.set()
                    if last_no_helmet > 0:
                        with config_lock:
                            interval = config["capture_interval_sec"]
                        now = time.monotonic()
                        if now - last_capture_time >= interval:
                            save_violation_image(annotated)
                            last_capture_time = now
        except Exception as e:
            print(f"[capture_loop] error: {e}")
        finally:
            cap.release()
        time.sleep(1.0)

threading.Thread(target=capture_loop, daemon=True).start()

# ─── Auto‑deletion thread ─────────────────────────────────────────────────────
def deletion_loop():
    while True:
        with config_lock:
            cycle = config["deletion_cycle_sec"]
            max_img = config["max_images"]
            batch = config["deletion_batch_size"]
        time.sleep(cycle)
        files = sorted(glob.glob(os.path.join(VIOLATIONS_DIR, "violation_*.jpg")))
        total = len(files)
        if total > max_img:
            delete_count = min(total - max_img, batch)
            for i in range(delete_count):
                os.remove(files[i])
                print(f"[deletion] removed {files[i]}")

threading.Thread(target=deletion_loop, daemon=True).start()

# ─── Placeholder frame ────────────────────────────────────────────────────────
def make_placeholder():
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    cv2.putText(img, "Waiting for camera...", (120, 240),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (200, 200, 200), 2)
    _, buf = cv2.imencode('.jpg', img)
    return buf.tobytes()

PLACEHOLDER_JPEG = make_placeholder()
_frame_interval = 1.0 / STREAM_FPS

def generate():
    last_sent = 0.0
    while True:
        frame_event.wait(timeout=1.0)
        frame_event.clear()
        now = time.monotonic()
        if now - last_sent < _frame_interval:
            continue
        with lock:
            frame = current_fram e.copy() if current_frame is not None else None
        if frame is None:
            jpeg = PLACEHOLDER_JPEG
        else:
            ok, buf = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
            if not ok:
                continue
            jpeg = buf.tobytes()
        last_sent = now
        yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + jpeg + b'\r\n')

# ─── Helper functions for status ──────────────────────────────────────────────
def get_disk_usage(path='/'):
    try:
        total, used, free = shutil.disk_usage(path)
        return {"total_gb": round(total / (1024**3), 2),
                "used_gb": round(used / (1024**3), 2),
                "free_gb": round(free / (1024**3), 2)}
    except Exception:
        return {"error": "disk info unavailable"}

def get_ram_usage():
    try:
        mem = psutil.virtual_memory()
        return {"total_gb": round(mem.total / (1024**3), 2),
                "used_gb": round(mem.used / (1024**3), 2),
                "free_gb": round(mem.available / (1024**3), 2),
                "percent": mem.percent}
    except NameError:
        return {"info": "psutil not installed"}
    except Exception:
        return {"error": "RAM info unavailable"}


# ─── NEW API endpoints ─────────────────────────────────────────────────────────
@app.route('/api/stats')
def api_stats():
    with lock:
        count = no_helmet_count
    return jsonify({"no_helmet_count": count, "timestamp": time.time()})

@app.route('/api/config', methods=['GET'])
def api_get_config():
    with config_lock:
        return jsonify({**config})

@app.route('/api/config', methods=['POST'])
def api_set_config():
    data = request.get_json()
    if not data:
        return jsonify({"error": "Invalid JSON"}), 400
    with config_lock:
        if "capture_interval_sec" in data:
            config["capture_interval_sec"] = max(1, int(data["capture_interval_sec"]))
        if "max_images" in data:
            config["max_images"] = max(1, int(data["max_images"]))
        if "deletion_cycle_sec" in data:
            config["deletion_cycle_sec"] = max(10, int(data["deletion_cycle_sec"]))
        if "deletion_batch_size" in data:
            config["deletion_batch_size"] = max(1, int(data["deletion_batch_size"]))
        save_config_to_file(config)
    return jsonify({"success": True, "config": config})

@app.route('/api/recent_violations')
def api_recent_violations():
    limit = request.args.get('limit', default=8, type=int)
    files = sorted(glob.glob(os.path.join(VIOLATIONS_DIR, "violation_*.jpg")),
                   key=os.path.getmtime, reverse=True)[:limit]
    result = []
    for f in files:
        basename = os.path.basename(f)
        result.append({
            "name": basename,
            "url": f"/static/violations/{basename}",
            "timestamp": os.path.getmtime(f)
        })
    return jsonify(result)

@app.route('/api/delete_violation', methods=['POST'])
def api_delete_violation():
    data = request.get_json()
    filename = data.get('filename')
    if not filename:
        return jsonify({"error": "No filename"}), 400
    path = os.path.join(VIOLATIONS_DIR, filename)
    if os.path.exists(path):
        os.remove(path)
        return jsonify({"success": True})
    return jsonify({"error": "File not found"}), 404

# ─── Redesigned Homepage (two‑column layout) ──────────────────────────────────
@app.route('/')
def index():
    return """
    <!DOCTYPE html>
    <html>
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>Helmet Detection System</title>
        <style>
            * {
                box-sizing: border-box;
            }
            body {
                margin: 0;
                padding: 20px;
                font-family: 'Segoe UI', Roboto, sans-serif;
                background: #0a0f1c;
                color: #eef4ff;
            }
            .dashboard {
                display: grid;
                grid-template-columns: 1fr 360px;
                gap: 24px;
                max-width: 1400px;
                margin: 0 auto;
            }
            /* Left column: video stream */
            .stream-panel {
                background: #111827;
                border-radius: 24px;
                padding: 20px;
                box-shadow: 0 8px 20px rgba(0,0,0,0.5);
                border: 1px solid #2d3a5e;
            }
            .stream-title {
                font-size: 1.4rem;
                margin-bottom: 16px;
                display: flex;
                justify-content: space-between;
                align-items: baseline;
                flex-wrap: wrap;
            }
            .no-helmet-badge {
                background: #dc2626;
                padding: 4px 12px;
                border-radius: 40px;
                font-weight: bold;
                font-size: 1.2rem;
            }
            .video-container {
                background: #000;
                border-radius: 16px;
                overflow: hidden;
                text-align: center;
            }
            .video-container img {
                width: 100%;
                height: auto;
                display: block;
            }
            /* Right column: controls */
            .controls-panel {
                display: flex;
                flex-direction: column;
                gap: 24px;
            }
            .card {
                background: #111827;
                border-radius: 20px;
                padding: 18px;
                border: 1px solid #2d3a5e;
                backdrop-filter: blur(2px);
            }
            .card h3 {
                margin-top: 0;
                margin-bottom: 16px;
                font-size: 1.25rem;
                border-left: 4px solid #3b82f6;
                padding-left: 12px;
            }
            .status-grid {
                display: flex;
                justify-content: space-between;
                gap: 12px;
                flex-wrap: wrap;
            }
            .status-item {
                background: #1e293b;
                padding: 8px 12px;
                border-radius: 16px;
                flex: 1;
                text-align: center;
            }
            .status-label {
                font-size: 0.75rem;
                text-transform: uppercase;
                opacity: 0.7;
            }
            .status-value {
                font-size: 1.2rem;
                font-weight: bold;
            }
            .config-form {
                display: flex;
                flex-direction: column;
                gap: 12px;
            }
            .input-row {
                display: flex;
                justify-content: space-between;
                align-items: center;
                gap: 12px;
                flex-wrap: wrap;
            }
            .input-row label {
                font-weight: 500;
            }
            .input-row input {
                background: #1e293b;
                border: 1px solid #334155;
                color: white;
                padding: 6px 12px;
                border-radius: 12px;
                width: 100px;
            }
            button {
                background: #3b82f6;
                border: none;
                color: white;
                padding: 10px 16px;
                border-radius: 30px;
                font-weight: bold;
                cursor: pointer;
                transition: 0.2s;
            }
            button:hover {
                background: #2563eb;
                transform: scale(0.98);
            }
            .btn-danger {
                background: #dc2626;
            }
            .btn-danger:hover {
                background: #b91c1c;
            }
            .gallery-thumbs {
                display: flex;
                flex-wrap: wrap;
                gap: 12px;
                margin-top: 12px;
                max-height: 260px;
                overflow-y: auto;
                padding-right: 6px;
            }
            .thumb {
                position: relative;
                width: 90px;
                background: #1e293b;
                border-radius: 12px;
                overflow: hidden;
                cursor: pointer;
                transition: 0.1s;
            }
            .thumb img {
                width: 100%;
                height: 70px;
                object-fit: cover;
                display: block;
            }
            .thumb .delete-icon {
                position: absolute;
                top: 4px;
                right: 4px;
                background: rgba(0,0,0,0.6);
                border-radius: 20px;
                padding: 2px 6px;
                font-size: 12px;
                font-weight: bold;
                color: #ff8888;
            }
            .thumb .delete-icon:hover {
                background: red;
                color: white;
            }
            .btn-small {
                padding: 6px 12px;
                font-size: 0.8rem;
            }
            hr {
                border-color: #2d3a5e;
                margin: 12px 0;
            }
            .footer-links {
                text-align: center;
                margin-top: 8px;
            }
            a {
                color: #60a5fa;
                text-decoration: none;
            }
            a:hover {
                text-decoration: underline;
            }
            @media (max-width: 780px) {
                .dashboard {
                    grid-template-columns: 1fr;
                }
                body {
                    padding: 12px;
                }
            }
        </style>
    </head>
    <body>
    <div class="dashboard">
        <!-- LEFT: LIVE STREAM -->
        <div class="stream-panel">
            <div class="stream-title">
                <span>📡 Live Detection</span>
                <span class="no-helmet-badge" id="noHelmetBadge">0</span>
            </div>
            <div class="video-container">
                <img src="/video_feed" alt="live stream" style="width:100%;">
            </div>
            <div class="footer-links" style="margin-top: 12px;">
                <small>⚠️ Violation images are saved automatically</small>
            </div>
        </div>

        <!-- RIGHT: CONTROLS & INFO -->
        <div class="controls-panel">
            <!-- System Status -->
            <div class="card">
                <h3>🖥️ System Status</h3>
                <div class="status-grid" id="systemStatus">
                    <div class="status-item"><span class="status-label">SD Used</span><br><span id="diskUsed">--</span></div>
                    <div class="status-item"><span class="status-label">SD Free</span><br><span id="diskFree">--</span></div>
                    <div class="status-item"><span class="status-label">RAM</span><br><span id="ramPercent">--</span></div>
                </div>
            </div>

            <!-- Settings -->
            <div class="card">
                <h3>⚙️ Capture Settings</h3>
                <div class="config-form">
                    <div class="input-row"><label>Save interval (sec)</label><input type="number" id="capInterval" min="1" step="1"></div>
                    <div class="input-row"><label>Max images</label><input type="number" id="maxImages" min="1"></div>
                    <div class="input-row"><label>Deletion check (sec)</label><input type="number" id="delCycle" min="10"></div>
                    <div class="input-row"><label>Delete batch size</label><input type="number" id="delBatch" min="1"></div>
                    <button id="applyConfigBtn">💾 Apply Changes</button>
                </div>
                <hr>
                <button id="shutdownBtn" class="btn-danger" style="width:100%">🔌 SHUTDOWN PI</button>
            </div>

            <!-- Recent Violations Gallery -->
            <div class="card">
                <h3>📸 Recent Violations</h3>
                <div id="galleryContainer" class="gallery-thumbs">
                    <div style="color:#aaa;">Loading...</div>
                </div>
                <div style="margin-top: 12px; text-align:center;">
                    <a href="/violations" target="_blank">📂 Open Full Gallery</a>
                </div>
            </div>
        </div>
    </div>

    <script>
        // Helper: fetch JSON
        async function fetchJSON(url, options={}) {
            const res = await fetch(url, options);
            if(!res.ok) throw new Error(res.status);
            return res.json();
        }

        // Update no-helmet badge
        async function updateStats() {
            try {
                const stats = await fetchJSON('/api/stats');
                document.getElementById('noHelmetBadge').innerText = stats.no_helmet_count;
            } catch(e) { console.warn(e); }
        }

        // System status (disk & RAM)
        async function updateSystemStatus() {
            try {
                const res = await fetch('/system_status');
                const data = await res.json();
                if(data.disk) {
                    document.getElementById('diskUsed').innerText = data.disk.used_gb + ' GB';
                    document.getElementById('diskFree').innerText = data.disk.free_gb + ' GB';
                }
                if(data.ram) {
                    document.getElementById('ramPercent').innerText = data.ram.percent + '%';
                }
            } catch(e) { console.warn(e); }
        }

        // Load current config
        async function loadConfig() {
            try {
                const cfg = await fetchJSON('/api/config');
                document.getElementById('capInterval').value = cfg.capture_interval_sec;
                document.getElementById('maxImages').value = cfg.max_images;
                document.getElementById('delCycle').value = cfg.deletion_cycle_sec;
                document.getElementById('delBatch').value = cfg.deletion_batch_size;
            } catch(e) { console.error(e); }
        }

        // Apply config via POST JSON
        document.getElementById('applyConfigBtn').addEventListener('click', async () => {
            const payload = {
                capture_interval_sec: parseInt(document.getElementById('capInterval').value),
                max_images: parseInt(document.getElementById('maxImages').value),
                deletion_cycle_sec: parseInt(document.getElementById('delCycle').value),
                deletion_batch_size: parseInt(document.getElementById('delBatch').value)
            };
            try {
                const resp = await fetch('/api/config', {
                    method: 'POST',
                    headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify(payload)
                });
                const result = await resp.json();
                if(result.success) alert('✅ Settings updated');
                else alert('Error: ' + JSON.stringify(result));
            } catch(e) { alert('Update failed'); }
        });

        // Shutdown with confirmation
        document.getElementById('shutdownBtn').addEventListener('click', async () => {
            if(confirm('⚠️ SHUTDOWN RASPBERRY PI? This will power off the system.')) {
                const formData = new FormData();
                formData.append('token', 'raspberry-shutdown-2024');
                try {
                    await fetch('/shutdown', { method: 'POST', body: formData });
                    alert('Shutting down... system will go offline.');
                } catch(e) { alert('Shutdown request failed'); }
            }
        });

        // Load recent violations (thumbnails + delete)
        async function loadRecentViolations() {
            try {
                const list = await fetchJSON('/api/recent_violations?limit=8');
                const container = document.getElementById('galleryContainer');
                if(list.length === 0) {
                    container.innerHTML = '<div style="color:#aaa;">No violations saved yet.</div>';
                    return;
                }
                let html = '';
                for(let img of list) {
                    html += `
                        <div class="thumb" data-filename="${img.name}">
                            <img src="${img.url}" alt="violation" loading="lazy">
                            <div class="delete-icon" data-file="${img.name}">✖</div>
                        </div>
                    `;
                }
                container.innerHTML = html;
                // Attach delete events
                container.querySelectorAll('.delete-icon').forEach(el => {
                    el.addEventListener('click', async (e) => {
                        e.stopPropagation();
                        const filename = el.getAttribute('data-file');
                        if(confirm(`Delete ${filename}?`)) {
                            await fetch('/api/delete_violation', {
                                method: 'POST',
                                headers: {'Content-Type': 'application/json'},
                                body: JSON.stringify({filename})
                            });
                            loadRecentViolations();  // refresh
                        }
                    });
                });
            } catch(e) {
                console.warn(e);
                document.getElementById('galleryContainer').innerHTML = '<div style="color:#aaa;">Error loading gallery</div>';
            }
        }

        // Periodically refresh UI
        setInterval(updateStats, 1000);
        setInterval(updateSystemStatus, 5000);
        setInterval(loadRecentViolations, 8000);
        // initial load
        updateStats();
        updateSystemStatus();
        loadConfig();
        loadRecentViolations();
    </script>
    </body>
    </html>
    """

# ─── Remaining routes (video_feed, shutdown, system_status, etc.) ─────────────
@app.route('/video_feed')
def video_feed():
    return Response(generate(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/shutdown', methods=['POST'])
def shutdown():
    token = request.form.get('token', '')
    if token != SHUTDOWN_TOKEN:
        return "<h1>Unauthorized</h1>", 403
    os.system("sudo shutdown -h now")
    return "<h1>Shutting down...</h1><p>System will power off.</p>"

@app.route('/system_status')
def system_status():
    disk = get_disk_usage('/')
    ram = get_ram_usage()
    return jsonify(disk=disk, ram=ram)

# Legacy config update (kept for compatibility, but frontend uses new API)
@app.route('/update_config', methods=['POST'])
def update_config():
    try:
        with config_lock:
            config["capture_interval_sec"] = max(1, int(request.form.get("capture_interval_sec", 5)))
            config["max_images"] = max(1, int(request.form.get("max_images", 10)))
            config["deletion_cycle_sec"] = max(10, int(request.form.get("deletion_cycle_sec", 60)))
            config["deletion_batch_size"] = max(1, int(request.form.get("deletion_batch_size", 1)))
    except ValueError:
        return "Invalid number", 400
    return "<script>alert('Settings updated'); window.location.href='/'</script>"

# Violation gallery page (full page, unchanged but functional)
@app.route('/violations')
def violation_gallery():
    files = sorted(glob.glob(os.path.join(VIOLATIONS_DIR, "violation_*.jpg")))
    file_list = []
    for f in files:
        basename = os.path.basename(f)
        url = "/static/violations/" + basename
        file_list.append((basename, url))
    html = """
    <html>
    <head><title>Violation Gallery</title>
    <style>
        body { background: #121212; color: white; font-family: sans-serif; padding: 20px; }
        .thumb { display: inline-block; margin: 10px; text-align: center; }
        .thumb img { width: 200px; border: 2px solid #555; border-radius: 10px; }
        a { color: #00ff88; }
        .delete-btn { background: #ff4d4d; color: white; border: none; padding: 10px 20px; margin: 10px; cursor: pointer; }
        .delete-btn:hover { background: #ff1a1a; }
    </style>
    </head>
    <body>
    <h1>Violation Gallery</h1>
    <form id="deleteForm" action="/delete_violations" method="post">
    """
    for idx, (name, url) in enumerate(file_list):
        html += f"""
        <div class="thumb">
            <input type="checkbox" name="files" value="{name}"><br>
            <a href="{url}" target="_blank"><img src="{url}" alt="{name}"></a><br>
            <small>{name}</small>
        </div>
        """
    html += """
    <br><button class="delete-btn" type="submit" onclick="return confirm('Delete selected images?')">Delete Selected</button>
    </form>
    <p><a href="/">Back to Live View</a></p>
    </body>
    </html>
    """
    return html

@app.route('/delete_violations', methods=['POST'])
def delete_violations():
    selected = request.form.getlist("files")
    if not selected:
        return "<script>alert('No files selected'); window.location.href='/violations'</script>"
    for fname in selected:
        path = os.path.join(VIOLATIONS_DIR, fname)
        if os.path.exists(path):
            os.remove(path)
    return "<script>alert('Deleted successfully'); window.location.href='/violations'</script>"

# ─── Main ─────────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=False, threaded=True)
