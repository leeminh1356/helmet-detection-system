import os
import cv2
import onnxruntime as ort  # FIX #1: correct import name
import numpy as np
import threading
import time
from flask import Flask, Response, request

app = Flask(__name__)

# ─── Config ───────────────────────────────────────────────────────────────────
MODEL_PATH   = "/home/leminh1356/helmet_detection/best.onnx"
CLASS_NAMES  = ["helmet", "no_helmet"]
NO_HELMET_ID = 1
CONF_THRES   = 0.4
IOU_THRES    = 0.45
JPEG_QUALITY = 75
INFER_EVERY  = 3
STREAM_FPS   = 15
SHUTDOWN_TOKEN = "raspberry-shutdown-2024"  # FIX #5: secret token for /shutdown

# ─── Load model ───────────────────────────────────────────────────────────────
session    = ort.InferenceSession(MODEL_PATH, providers=["CPUExecutionProvider"])
input_meta = session.get_inputs()[0]
input_name = input_meta.name
input_shape = input_meta.shape
MODEL_H    = input_shape[2] if isinstance(input_shape[2], int) else 640
MODEL_W    = input_shape[3] if isinstance(input_shape[3], int) else 640

# ─── Shared state ─────────────────────────────────────────────────────────────
current_frame   = None
no_helmet_count = 0
lock            = threading.Lock()
frame_event     = threading.Event()

# ─── Preprocessing ────────────────────────────────────────────────────────────
def preprocess(frame):
    """Resize + normalize frame to model input format."""
    img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (MODEL_W, MODEL_H))
    img = img.astype(np.float32) / 255.0
    img = np.transpose(img, (2, 0, 1))          # HWC → CHW
    img = np.expand_dims(img, axis=0)            # add batch dim
    return img

# ─── Non-Maximum Suppression ──────────────────────────────────────────────────
def nms(boxes, scores, iou_thres):
    """Simple NMS. Returns indices of kept boxes."""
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

# ─── Inference ────────────────────────────────────────────────────────────────
def run_inference(frame):
    """
    Run ONNX inference on frame.
    Returns (annotated_frame, no_helmet_count).
    Expects YOLOv8 output shape: [1, num_classes+4, num_anchors]
    """
    orig_h, orig_w = frame.shape[:2]
    inp = preprocess(frame)
    outputs = session.run(None, {input_name: inp})
    preds = outputs[0]  # shape: [1, 6, 8400] for 2-class YOLOv8

    # Transpose to [num_anchors, num_classes+4]
    preds = preds[0].T  # [8400, 6]

    boxes_raw = preds[:, :4]
    class_scores = preds[:, 4:]

    class_ids = np.argmax(class_scores, axis=1)
    confidences = np.max(class_scores, axis=1)

    mask = confidences >= CONF_THRES
    boxes_raw = boxes_raw[mask]
    confidences = confidences[mask]
    class_ids = class_ids[mask]

    # Convert cx,cy,w,h → x1,y1,x2,y2 (model coords → original image coords)
    scale_x = orig_w / MODEL_W
    scale_y = orig_h / MODEL_H
    boxes = np.zeros_like(boxes_raw)
    boxes[:, 0] = (boxes_raw[:, 0] - boxes_raw[:, 2] / 2) * scale_x
    boxes[:, 1] = (boxes_raw[:, 1] - boxes_raw[:, 3] / 2) * scale_y
    boxes[:, 2] = (boxes_raw[:, 0] + boxes_raw[:, 2] / 2) * scale_x
    boxes[:, 3] = (boxes_raw[:, 1] + boxes_raw[:, 3] / 2) * scale_y

    keep = nms(boxes, confidences, IOU_THRES)
    boxes      = boxes[keep].astype(int)
    confidences = confidences[keep]
    class_ids  = class_ids[keep]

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

    # FIX #3: show no_helmet count on frame
    cv2.putText(annotated, f"No Helmet: {no_helmet}",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)

    return annotated, no_helmet

# ─── Capture & Inference Loop ─────────────────────────────────────────────────
def capture_loop():
    global current_frame, no_helmet_count
    last_no_helmet = 0
    count = 0

    while True:  # FIX #7: outer loop allows camera reconnect
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            time.sleep(2.0)
            continue

        try:
            while True:
                ret, frame = cap.read()
                if not ret:  # FIX #7: retry on read failure instead of breaking
                    time.sleep(0.1)
                    continue

                count += 1
                if count % INFER_EVERY == 0:
                    annotated, last_no_helmet = run_inference(frame)  # FIX #2: real inference
                    with lock:
                        current_frame   = annotated
                        no_helmet_count = last_no_helmet
                    frame_event.set()
        except Exception as e:
            print(f"[capture_loop] error: {e}")
        finally:
            cap.release()

        time.sleep(1.0)  # brief pause before reconnect

threading.Thread(target=capture_loop, daemon=True).start()

# ─── Placeholder frame ────────────────────────────────────────────────────────
def make_placeholder():
    """FIX #8: return a simple 'waiting' JPEG for clients that connect early."""
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    cv2.putText(img, "Waiting for camera...", (120, 240),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (200, 200, 200), 2)
    _, buf = cv2.imencode('.jpg', img)
    return buf.tobytes()

PLACEHOLDER_JPEG = make_placeholder()

# ─── Stream generator ─────────────────────────────────────────────────────────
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
            frame = current_frame.copy() if current_frame is not None else None

        if frame is None:  # FIX #8: send placeholder until first frame arrives
            jpeg = PLACEHOLDER_JPEG
        else:
            ok, buf = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
            if not ok:
                continue
            jpeg = buf.tobytes()

        last_sent = now
        yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + jpeg + b'\r\n')

# ─── Routes ───────────────────────────────────────────────────────────────────

@app.route('/')
def index():
    return f"""
    <html>
        <head>
            <title>Helmet Detection System</title>
            <style>
                body {{ font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; text-align: center; background: #121212; color: white; margin: 0; padding: 20px; }}
                .container {{ max-width: 900px; margin: auto; background: #1e1e1e; padding: 20px; border-radius: 15px; box-shadow: 0 4px 15px rgba(0,0,0,0.5); }}
                h1 {{ color: #00ff88; margin-bottom: 20px; }}
                img {{ width: 100%; max-width: 720px; border-radius: 10px; border: 3px solid #333; }}
                .footer {{ margin-top: 30px; padding: 20px; border-top: 1px solid #333; }}
                .btn-shutdown {{
                    background-color: #ff4d4d; color: white; border: none;
                    padding: 15px 40px; font-size: 18px; cursor: pointer;
                    border-radius: 30px; font-weight: bold; transition: 0.3s;
                    box-shadow: 0 4px 10px rgba(255, 77, 77, 0.3);
                }}
                .btn-shutdown:hover {{ background-color: #ff1a1a; transform: scale(1.05); box-shadow: 0 6px 15px rgba(255, 77, 77, 0.5); }}
            </style>
        </head>
        <body>
            <div class="container">
                <h1>HELMET DETECTION LIVE</h1>
                <img src="/video_feed">
                <div class="footer">
                    <!-- FIX #5: send token with shutdown request -->
                    <form action="/shutdown" method="post">
                        <input type="hidden" name="token" value="{SHUTDOWN_TOKEN}">
                        <button class="btn-shutdown" type="submit" onclick="return confirm('Xác nhận tắt nguồn Raspberry Pi?')">
                            SHUTDOWN PI
                        </button>
                    </form>
                </div>
            </div>
        </body>
    </html>
    """

@app.route('/video_feed')
def video_feed():
    return Response(generate(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/shutdown', methods=['POST'])
def shutdown():
    # FIX #5: validate token before executing shutdown
    token = request.form.get('token', '')
    if token != SHUTDOWN_TOKEN:
        return "<h1>Unauthorized</h1><p>Invalid shutdown token.</p>", 403
    os.system("sudo shutdown -h now")  # FIX #6: ensure /etc/sudoers grants this
    return "<h1>Đang tắt nguồn...</h1><p>Hệ thống đang đóng các tiến trình an toàn. Bạn có thể rút nguồn sau 15 giây.</p>"

# ─── Main ─────────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=False, threaded=True)