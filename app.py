import os
import cv2
import numpy as np
import pickle
import base64
import tempfile
import json
from flask import Flask, render_template, request, jsonify
from ultralytics import YOLO

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 500 * 1024 * 1024

# Downloads yolov8n-pose.pt (~6 MB) on first run
pose_model = YOLO('yolov8n-pose.pt')

MODEL_PATH = 'tennis_model.pkl'
SCALER_PATH = 'scaler.pkl'
LABEL_ENCODER_PATH = 'label_encoder.pkl'

model = None
scaler = None
label_encoder = None


def load_models():
    global model, scaler, label_encoder
    try:
        with open(MODEL_PATH, 'rb') as f:
            model = pickle.load(f)
        with open(SCALER_PATH, 'rb') as f:
            scaler = pickle.load(f)
        with open(LABEL_ENCODER_PATH, 'rb') as f:
            label_encoder = pickle.load(f)
        return True
    except FileNotFoundError:
        return False


def compute_angle(a, b, c):
    a, b, c = np.array(a, dtype=float), np.array(b, dtype=float), np.array(c, dtype=float)
    radians = np.arctan2(c[1] - b[1], c[0] - b[0]) - np.arctan2(a[1] - b[1], a[0] - b[0])
    angle = np.abs(np.degrees(radians))
    return 360 - angle if angle > 180 else angle


def extract_features(kps):
    """kps: (17, 3) numpy array — COCO keypoints (x, y, confidence).
    Must match the training notebook exactly: 51 raw + 8 angles = 59 dims."""
    flat = kps.flatten().tolist()

    def pt(i):
        return [float(kps[i, 0]), float(kps[i, 1])]

    angles = [
        compute_angle(pt(6),  pt(8),  pt(10)),
        compute_angle(pt(5),  pt(7),  pt(9)),
        compute_angle(pt(12), pt(6),  pt(8)),
        compute_angle(pt(11), pt(5),  pt(7)),
        compute_angle(pt(12), pt(14), pt(16)),
        compute_angle(pt(11), pt(13), pt(15)),
        compute_angle(pt(6),  pt(12), pt(14)),
        compute_angle(pt(5),  pt(11), pt(13)),
    ]
    return flat + angles


def process_frame_image(frame):
    if model is None:
        return frame, 'Model Not Loaded', 0.0, False, {}

    results = pose_model(frame, verbose=False)

    if results[0].keypoints is not None and len(results[0].keypoints.data) > 0:
        kps = results[0].keypoints.data[0].cpu().numpy()  # (17, 3)

        if kps.shape[0] != 17:
            return frame, 'No Pose', 0.0, False, {}

        annotated = results[0].plot()  # BGR frame with skeleton drawn

        features = extract_features(kps)
        features_scaled = scaler.transform([features])
        pred_idx = model.predict(features_scaled)[0]
        proba = model.predict_proba(features_scaled)[0]

        label = label_encoder.inverse_transform([pred_idx])[0]
        confidence = float(np.max(proba))
        all_proba = {
            label_encoder.inverse_transform([i])[0]: round(float(p), 4)
            for i, p in enumerate(proba)
        }
        return annotated, label, confidence, True, all_proba

    return frame, 'No Pose', 0.0, False, {}


def frame_to_b64(frame):
    _, buf = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
    return base64.b64encode(buf).decode('utf-8')


@app.route('/')
def index():
    models_loaded = load_models()
    return render_template('index.html', models_loaded=models_loaded)


@app.route('/process_video', methods=['POST'])
def process_video():
    if 'video' not in request.files:
        return jsonify({'error': 'No video file'}), 400

    video_file = request.files['video']
    frame_interval = int(request.form.get('frame_interval', 15))
    max_frames = int(request.form.get('max_frames', 80))

    if model is None:
        load_models()

    with tempfile.NamedTemporaryFile(delete=False, suffix='.mp4') as tmp:
        video_file.save(tmp.name)
        tmp_path = tmp.name

    cap = None
    try:
        cap = cv2.VideoCapture(tmp_path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = total_frames / fps

        results = []
        frame_count = 0
        processed = 0

        while cap.isOpened() and processed < max_frames:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_count % frame_interval == 0:
                h, w = frame.shape[:2]
                if w > 960:
                    scale = 960 / w
                    frame = cv2.resize(frame, (int(w * scale), int(h * scale)))

                timestamp = round(frame_count / fps, 2)
                original_b64 = frame_to_b64(frame)
                annotated, label, confidence, pose_detected, all_proba = process_frame_image(frame)

                results.append({
                    'frame_index': frame_count,
                    'timestamp': timestamp,
                    'label': label,
                    'confidence': round(confidence, 3),
                    'pose_detected': pose_detected,
                    'original_b64': original_b64,
                    'image_b64': frame_to_b64(annotated),
                    'all_proba': all_proba
                })
                processed += 1

            frame_count += 1

        valid = [r for r in results if r['pose_detected']]
        label_counts = {}
        for r in valid:
            label_counts[r['label']] = label_counts.get(r['label'], 0) + 1

        avg_conf = float(np.mean([r['confidence'] for r in valid])) if valid else 0.0

        return jsonify({
            'frames': results,
            'stats': {
                'total_frames_extracted': processed,
                'total_video_frames': total_frames,
                'poses_detected': len(valid),
                'label_counts': label_counts,
                'avg_confidence': round(avg_conf, 3),
                'duration': round(duration, 2),
                'fps': round(fps, 2)
            }
        })

    finally:
        if cap is not None:
            cap.release()
        try:
            os.unlink(tmp_path)
        except OSError:
            pass  # Windows may hold the handle briefly; temp file will be cleaned by OS


@app.route('/analyze_with_groq', methods=['POST'])
def analyze_with_groq():
    data = request.json
    stats = data.get('stats', {})
    groq_api_key = data.get('groq_api_key', os.environ.get('GROQ_API_KEY', ''))

    if not groq_api_key:
        return jsonify({'error': 'Groq API key not provided'}), 400

    label_counts = stats.get('label_counts', {})
    total_detected = stats.get('poses_detected', 0)
    avg_conf = stats.get('avg_confidence', 0)
    duration = stats.get('duration', 0)

    dist_lines = []
    for label, count in sorted(label_counts.items(), key=lambda x: -x[1]):
        pct = (count / total_detected * 100) if total_detected > 0 else 0
        dist_lines.append(f'  - {label}: {count} frames ({pct:.1f}%)')

    prompt = f"""You are an expert tennis coach reviewing AI-powered pose analysis of a player.

Video Analysis Data:
- Duration: {duration:.1f}s
- Frames analyzed: {stats.get('total_frames_extracted', 0)}
- Poses detected: {total_detected}
- Average confidence: {avg_conf * 100:.1f}%

Stroke Distribution:
{chr(10).join(dist_lines)}

Provide a professional coaching report with:

**1. Performance Overview** — What does this data reveal about the player overall?
**2. Stroke Pattern Analysis** — Insights from the dominant strokes and distribution
**3. Technical Observations** — What does the stroke balance suggest about technique?
**4. Player Profile** — Defensive, aggressive, all-court? What does the data indicate?
**5. Improvement Recommendations** — 4 specific, actionable coaching tips
**6. Training Drills** — Suggested practice focus areas

Use tennis terminology. Be insightful and specific."""

    try:
        from groq import Groq
        client = Groq(api_key=groq_api_key)
        completion = client.chat.completions.create(
            model='llama-3.3-70b-versatile',
            messages=[{'role': 'user', 'content': prompt}],
            temperature=0.7,
            max_tokens=1400
        )
        return jsonify({'analysis': completion.choices[0].message.content})
    except Exception as e:
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    load_models()
    app.run(debug=False, port=5000, use_reloader=False, threaded=True)
