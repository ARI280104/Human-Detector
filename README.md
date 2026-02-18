# Human-Detector
# Raspberry Pi 4B Human Detection System
## Complete Beginner's Step-by-Step Guide

---

## What You Need (Hardware)

- Raspberry Pi 4 Model B (4GB RAM recommended)
- MicroSD card 32GB or larger (Class 10 / A1 rated)
- Official Raspberry Pi 4 Power Supply (5V 3A USB-C)
- Ethernet cable (Cat5e or Cat6)
- Network switch or router with spare Ethernet ports
- IP CCTV camera(s) — any RTSP-capable camera works
- Bluetooth adapter (RPi 4 has built-in Bluetooth 5.0 — no extra adapter needed)
- PC or laptop (for setup only)
- Optional: USB keyboard, mouse, HDMI cable + monitor (for first-time headless setup)

---

## PART 1 — Preparing Your Raspberry Pi

### Step 1: Flash Raspberry Pi OS

1. On your PC, download **Raspberry Pi Imager** from: https://www.raspberrypi.com/software/
2. Insert your MicroSD card into your PC.
3. Open Raspberry Pi Imager and choose:
   - Device: **Raspberry Pi 4**
   - OS: **Raspberry Pi OS Lite (64-bit)** — choose this for headless/server use
4. Click the **gear icon (⚙)** before writing. Enable:
   - Set hostname: `hdsys.local`
   - Enable SSH: checked
   - Username: `pi`, Password: (set a strong one, remember it)
   - Configure WiFi (optional, we'll use Ethernet primarily)
   - Locale settings: your timezone and country
5. Write to SD card. Wait for it to complete.
6. Eject SD card and insert into Raspberry Pi.

### Step 2: Connect and Power On

1. Connect your Raspberry Pi to your router/switch via Ethernet cable.
2. Power it on (plug in USB-C).
3. Wait 60 seconds for first boot.

### Step 3: SSH Into Your Pi

On your PC terminal (Windows: use PuTTY or Windows Terminal; Mac/Linux: use Terminal):

```bash
ssh pi@hdsys.local
```

If that doesn't work, find the Pi's IP address from your router admin panel (usually http://192.168.1.1) and use:

```bash
ssh pi@192.168.1.XXX
```

Enter your password when prompted.

---

## PART 2 — System Setup

### Step 4: Update the System

```bash
sudo apt update && sudo apt upgrade -y
```

This takes 5–15 minutes. Let it finish completely.

### Step 5: Install Required System Packages

```bash
sudo apt install -y python3-pip python3-venv git cmake build-essential \
    libopencv-dev python3-opencv libatlas-base-dev libjpeg-dev libpng-dev \
    libtiff-dev libavcodec-dev libavformat-dev libswscale-dev \
    libv4l-dev v4l-utils libxvidcore-dev libx264-dev \
    bluetooth bluez python3-bluez libbluetooth-dev \
    net-tools curl wget htop
```

### Step 6: Create Python Virtual Environment

```bash
mkdir ~/hdsys && cd ~/hdsys
python3 -m venv venv
source venv/bin/activate
```

You'll see `(venv)` appear in your terminal prompt. Always activate this before running your code:

```bash
source ~/hdsys/venv/bin/activate
```

### Step 7: Install Python Libraries

```bash
pip install --upgrade pip
pip install opencv-python-headless numpy flask flask-socketio
pip install ultralytics   # YOLOv8
pip install pybluez2 pynput requests pillow
pip install scipy filterpy
```

**Note:** `ultralytics` (YOLOv8) installation may take 10–20 minutes on Pi.

---

## PART 3 — Setting Up Camera Connections

### Understanding Connection Types

**Ethernet RTSP Camera:**
Your CCTV camera broadcasts video using RTSP (Real Time Streaming Protocol) over Ethernet. Your Pi connects to the same network switch and reads that stream.

**Bluetooth:**
Bluetooth is used for control signals, status updates, and small data (not full video streams — video must go through Ethernet due to bandwidth).

### Step 8: Connect CCTV Camera via Ethernet

1. Plug your CCTV camera into the same network switch as your Raspberry Pi.
2. Log into your camera's web interface (check camera label for IP or use network scan):

```bash
# Scan your network for devices (replace with your subnet)
sudo nmap -sn 192.168.1.0/24
```

3. In your camera's web settings, enable **RTSP stream**. The URL format is typically:
   ```
   rtsp://admin:password@192.168.1.XXX:554/stream1
   ```
   Check your camera's manual for the exact RTSP URL format.

4. Test the stream from your Pi:

```bash
ffplay rtsp://admin:password@192.168.1.201:554/stream1
```

If you see video output, your camera is working correctly.

### Step 9: Set Up Bluetooth

```bash
# Check Bluetooth is active
sudo systemctl enable bluetooth
sudo systemctl start bluetooth

# Open Bluetooth control
bluetoothctl
```

Inside bluetoothctl:
```
power on
agent on
scan on
# Wait for your device to appear, note its MAC address (e.g., AA:BB:CC:DD:EE:FF)
pair AA:BB:CC:DD:EE:FF
trust AA:BB:CC:DD:EE:FF
connect AA:BB:CC:DD:EE:FF
quit
```

---

## PART 4 — The Human Detection Code

### Step 10: Download YOLOv8 Pose Model

```bash
cd ~/hdsys
source venv/bin/activate
python3 -c "from ultralytics import YOLO; YOLO('yolov8n-pose.pt')"
```

This downloads the YOLOv8 nano-pose model (~6MB). The pose model is specifically trained on human keypoints (17 body joints), which means it detects the IRREGULAR SHAPE of humans — not rectangles. It uses skeletal keypoints (head, shoulders, elbows, wrists, hips, knees, ankles) to confirm something is human, not just any bounding-box-shaped object.

### Step 11: Create the Main Detection Script

Create the file:
```bash
nano ~/hdsys/detector.py
```

Paste this complete code:

```python
#!/usr/bin/env python3
"""
Human Detection System for Raspberry Pi 4B
Uses YOLOv8-pose for human-specific detection (keypoint-based)
Connects to CCTV cameras via Ethernet (RTSP)
Sends alerts via Bluetooth
"""

import cv2
import numpy as np
import time
import json
import threading
import queue
import datetime
import os
from pathlib import Path
from ultralytics import YOLO
from flask import Flask, Response, jsonify, request, render_template_string
from flask_socketio import SocketIO

# ─────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────
CAMERAS = [
    {"id": "CAM-01", "name": "Entrance A",  "url": "rtsp://admin:pass@192.168.1.201:554/stream1"},
    {"id": "CAM-02", "name": "Hall B",      "url": "rtsp://admin:pass@192.168.1.202:554/stream1"},
    # Add more cameras here
]

CONFIDENCE_THRESHOLD = 0.72   # Minimum confidence to count as human
IOU_THRESHOLD = 0.45          # Non-max suppression overlap threshold
FPS_LIMIT = 15                # Max frames per second per camera
INFER_FPS = 5                 # Inference frames per second (save CPU)
POSE_KEYPOINT_MIN = 5         # Minimum keypoints visible to count as human
SNAPSHOT_DIR = Path("snapshots")
SNAPSHOT_DIR.mkdir(exist_ok=True)

# ─────────────────────────────────────────────
# HUMAN-ONLY FILTER USING POSE KEYPOINTS
# ─────────────────────────────────────────────
# This is the core of human-only detection:
# YOLOv8-pose outputs 17 keypoints per detected person.
# We require a minimum number of keypoints with sufficient
# confidence — this ensures only HUMANS pass the filter,
# since animals, bags, chairs etc. will NOT have human keypoints.

def is_human_by_keypoints(keypoints, min_visible=5, kp_conf_threshold=0.3):
    """
    Returns True only if the detection has enough visible human keypoints.
    
    COCO keypoint indices:
    0:nose  1:left_eye  2:right_eye  3:left_ear  4:right_ear
    5:left_shoulder  6:right_shoulder  7:left_elbow  8:right_elbow
    9:left_wrist  10:right_wrist  11:left_hip  12:right_hip
    13:left_knee  14:right_knee  15:left_ankle  16:right_ankle
    
    Critical pairs that must be visible for a human:
    - At least one shoulder pair
    - At least one hip point
    - Head keypoint (nose or eyes)
    """
    if keypoints is None or len(keypoints) == 0:
        return False
    
    kp = np.array(keypoints)
    
    # Count keypoints with sufficient confidence
    if kp.shape[-1] == 3:  # x, y, confidence
        visible = kp[kp[:, 2] > kp_conf_threshold]
        visible_count = len(visible)
        visible_indices = np.where(kp[:, 2] > kp_conf_threshold)[0]
    else:
        visible_count = min_visible + 1  # assume all visible
        visible_indices = np.arange(len(kp))
    
    if visible_count < min_visible:
        return False
    
    # Check for body structure: require head OR shoulders AND hips
    has_head = any(i in visible_indices for i in [0, 1, 2])       # nose or eyes
    has_shoulder = any(i in visible_indices for i in [5, 6])       # shoulders
    has_hip = any(i in visible_indices for i in [11, 12])          # hips
    
    # Human shape requires: (head OR shoulders) AND hips
    # This rejects bags, animals, furniture even if they trigger detection
    return (has_head or has_shoulder) and has_hip


# ─────────────────────────────────────────────
# MOTION SCORE CALCULATOR
# ─────────────────────────────────────────────
class MotionAnalyzer:
    """Calculates motion score using frame differencing."""
    
    def __init__(self):
        self.prev_frame = None
        self.motion_history = []
        self.history_len = 30
        
    def compute(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (21, 21), 0)
        
        if self.prev_frame is None:
            self.prev_frame = gray
            return 0.0
        
        # Frame difference
        delta = cv2.absdiff(self.prev_frame, gray)
        thresh = cv2.threshold(delta, 25, 255, cv2.THRESH_BINARY)[1]
        thresh = cv2.dilate(thresh, None, iterations=2)
        
        # Score: percentage of pixels that changed
        score = np.sum(thresh > 0) / thresh.size * 100.0
        
        self.prev_frame = gray
        self.motion_history.append(score)
        if len(self.motion_history) > self.history_len:
            self.motion_history.pop(0)
        
        return min(score * 3, 100.0)  # scale and clamp


# ─────────────────────────────────────────────
# CAMERA STREAM CLASS
# ─────────────────────────────────────────────
class CameraStream:
    def __init__(self, cam_config, model):
        self.config = cam_config
        self.model = model
        self.frame_queue = queue.Queue(maxsize=2)
        self.result_queue = queue.Queue(maxsize=10)
        self.motion = MotionAnalyzer()
        self.running = False
        self.last_frame = None
        self.detection_count = 0
        self.fps_actual = 0
        self.last_infer_time = 0
        self.infer_interval = 1.0 / INFER_FPS
        self._lock = threading.Lock()
        
    def start(self):
        self.running = True
        threading.Thread(target=self._capture_loop, daemon=True).start()
        threading.Thread(target=self._infer_loop, daemon=True).start()
        
    def _capture_loop(self):
        cap = None
        frame_time = 1.0 / FPS_LIMIT
        
        while self.running:
            if cap is None or not cap.isOpened():
                print(f"[{self.config['id']}] Connecting to {self.config['url']}...")
                cap = cv2.VideoCapture(self.config['url'])
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                if not cap.isOpened():
                    print(f"[{self.config['id']}] Failed to connect. Retrying in 5s...")
                    time.sleep(5)
                    continue
            
            t0 = time.time()
            ret, frame = cap.read()
            if not ret:
                cap.release(); cap = None
                time.sleep(1)
                continue
            
            with self._lock:
                self.last_frame = frame.copy()
            
            # Non-blocking put
            try:
                self.frame_queue.put_nowait(frame)
            except queue.Full:
                pass
            
            # FPS throttle
            elapsed = time.time() - t0
            if elapsed < frame_time:
                time.sleep(frame_time - elapsed)
                
    def _infer_loop(self):
        while self.running:
            now = time.time()
            if now - self.last_infer_time < self.infer_interval:
                time.sleep(0.01)
                continue
                
            try:
                frame = self.frame_queue.get(timeout=1)
            except queue.Empty:
                continue
            
            self.last_infer_time = time.time()
            detections = self._detect(frame)
            motion_score = self.motion.compute(frame)
            
            result_frame = self._annotate(frame.copy(), detections)
            
            result = {
                "cam_id": self.config['id'],
                "cam_name": self.config['name'],
                "frame": result_frame,
                "detections": detections,
                "motion_score": motion_score,
                "timestamp": datetime.datetime.now().isoformat(),
                "count": len(detections),
            }
            
            self.detection_count += len(detections)
            
            try:
                self.result_queue.put_nowait(result)
            except queue.Full:
                try:
                    self.result_queue.get_nowait()
                    self.result_queue.put_nowait(result)
                except:
                    pass
            
            # Auto-snapshot if humans detected
            if len(detections) > 0:
                self._maybe_snapshot(frame, detections)
    
    def _detect(self, frame):
        """Run YOLOv8 pose detection and filter for humans only."""
        results = self.model(
            frame, 
            conf=CONFIDENCE_THRESHOLD,
            iou=IOU_THRESHOLD,
            classes=[0],          # class 0 = person in COCO
            verbose=False,
        )
        
        humans = []
        for r in results:
            boxes = r.boxes
            keypoints = r.keypoints
            
            if boxes is None:
                continue
            
            for i, box in enumerate(boxes):
                conf = float(box.conf[0])
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                
                # Get keypoints for this detection
                kps = None
                if keypoints is not None and i < len(keypoints.data):
                    kps = keypoints.data[i].cpu().numpy()
                
                # *** HUMAN-ONLY FILTER ***
                # Use pose keypoints to verify this is actually a human
                # and not a rectangular object, animal, or mannequin
                if not is_human_by_keypoints(kps, min_visible=POSE_KEYPOINT_MIN):
                    continue
                
                humans.append({
                    "bbox": [int(x1), int(y1), int(x2), int(y2)],
                    "conf": conf,
                    "keypoints": kps.tolist() if kps is not None else [],
                    "track_id": int(box.id[0]) if box.id is not None else i,
                })
        
        return humans
    
    def _annotate(self, frame, detections):
        """Draw bounding boxes and skeleton on frame."""
        for det in detections:
            x1, y1, x2, y2 = det['bbox']
            conf = det['conf']
            tid = det['track_id']
            
            # Bounding box (NOT a simple rectangle filter — this is drawn AFTER pose verification)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 136), 2)
            
            # Label
            label = f"HUMAN #{tid} {conf:.0%}"
            cv2.rectangle(frame, (x1, y1-20), (x1+len(label)*7, y1), (0, 255, 136), -1)
            cv2.putText(frame, label, (x1+2, y1-5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0,0,0), 1)
            
            # Draw skeleton keypoints
            if det['keypoints']:
                draw_skeleton(frame, det['keypoints'])
        
        # Timestamp overlay
        ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        cv2.putText(frame, ts, (10, frame.shape[0]-10), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200,200,200), 1)
        
        return frame
    
    def _maybe_snapshot(self, frame, detections):
        """Save snapshot when humans detected (max once per 10 seconds)."""
        snap_path = SNAPSHOT_DIR / f"{self.config['id']}_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
        if not any(SNAPSHOT_DIR.glob(f"{self.config['id']}_*.jpg")):
            cv2.imwrite(str(snap_path), frame)
            return
        # Check last snapshot time
        snaps = sorted(SNAPSHOT_DIR.glob(f"{self.config['id']}_*.jpg"))
        if snaps:
            last_snap = snaps[-1].stem.split('_', 1)[1]
            try:
                last_t = datetime.datetime.strptime(last_snap, '%Y%m%d_%H%M%S')
                if (datetime.datetime.now() - last_t).seconds > 10:
                    cv2.imwrite(str(snap_path), frame)
            except:
                cv2.imwrite(str(snap_path), frame)


def draw_skeleton(frame, keypoints):
    """Draw human skeleton from COCO keypoints."""
    CONNECTIONS = [
        (0,1),(0,2),(1,3),(2,4),                    # head
        (5,6),(5,7),(7,9),(6,8),(8,10),             # arms
        (5,11),(6,12),(11,12),                       # torso
        (11,13),(13,15),(12,14),(14,16)              # legs
    ]
    kp = np.array(keypoints)
    
    for a, b in CONNECTIONS:
        if a >= len(kp) or b >= len(kp): continue
        if kp.shape[-1] == 3:
            if kp[a][2] < 0.3 or kp[b][2] < 0.3: continue
        pa = (int(kp[a][0]), int(kp[a][1]))
        pb = (int(kp[b][0]), int(kp[b][1]))
        if pa == (0,0) or pb == (0,0): continue
        cv2.line(frame, pa, pb, (0, 200, 100), 1, cv2.LINE_AA)
    
    for i, p in enumerate(kp):
        if kp.shape[-1] == 3 and p[2] < 0.3: continue
        px, py = int(p[0]), int(p[1])
        if px == 0 and py == 0: continue
        cv2.circle(frame, (px, py), 3, (0, 255, 136), -1, cv2.LINE_AA)


# ─────────────────────────────────────────────
# FLASK WEB SERVER + API
# ─────────────────────────────────────────────
app = Flask(__name__)
socketio = SocketIO(app, cors_allowed_origins="*")

model = None
camera_streams = {}

def init_system():
    global model
    print("Loading YOLOv8 pose model...")
    model = YOLO("yolov8n-pose.pt")
    
    for cam in CAMERAS:
        stream = CameraStream(cam, model)
        stream.start()
        camera_streams[cam['id']] = stream
        print(f"Started stream: {cam['id']} — {cam['name']}")

def stream_results():
    """Background task: push detection results via WebSocket."""
    while True:
        for cam_id, stream in camera_streams.items():
            try:
                result = stream.result_queue.get_nowait()
                # Don't send full frame over socket — just metadata
                socketio.emit('detection', {
                    "cam_id": result['cam_id'],
                    "count": result['count'],
                    "motion_score": round(result['motion_score'], 1),
                    "timestamp": result['timestamp'],
                    "detections": [{
                        "conf": d['conf'],
                        "track_id": d['track_id'],
                        "bbox": d['bbox'],
                    } for d in result['detections']],
                })
            except queue.Empty:
                pass
        time.sleep(0.1)

def gen_mjpeg(cam_id):
    """MJPEG stream generator for a single camera."""
    stream = camera_streams.get(cam_id)
    if not stream:
        return
    while True:
        with stream._lock:
            if stream.last_frame is not None:
                frame = stream.last_frame.copy()
            else:
                time.sleep(0.05)
                continue
        
        ret, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
        if not ret:
            continue
        yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
        time.sleep(1.0/FPS_LIMIT)

@app.route('/video/<cam_id>')
def video_feed(cam_id):
    return Response(gen_mjpeg(cam_id), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/api/status')
def api_status():
    status = {}
    for cam_id, stream in camera_streams.items():
        status[cam_id] = {
            "name": stream.config['name'],
            "fps": FPS_LIMIT,
            "total_detections": stream.detection_count,
        }
    return jsonify(status)

@app.route('/api/cameras')
def api_cameras():
    return jsonify(CAMERAS)

if __name__ == '__main__':
    init_system()
    threading.Thread(target=stream_results, daemon=True).start()
    print("\n✓ Human Detection System running!")
    print("  Dashboard: http://hdsys.local:5000")
    print("  Video feeds: http://hdsys.local:5000/video/CAM-01")
    socketio.run(app, host='0.0.0.0', port=5000, debug=False)
```

Save and exit: `Ctrl+O`, `Enter`, `Ctrl+X`.

### Step 12: Test Detection

```bash
cd ~/hdsys
source venv/bin/activate
python3 detector.py
```

You should see:
```
Loading YOLOv8 pose model...
[CAM-01] Connecting to rtsp://...
Started stream: CAM-01 — Entrance A
✓ Human Detection System running!
  Dashboard: http://hdsys.local:5000
```

Open your browser on any PC on the same network and go to: `http://hdsys.local:5000`

---

## PART 5 — Bluetooth Integration

### Step 13: Bluetooth Alert Service

Create `~/hdsys/bt_alert.py`:

```bash
nano ~/hdsys/bt_alert.py
```

```python
"""Sends detection alerts to paired Bluetooth device."""
import bluetooth
import json
import time

BT_TARGET_MAC = "AA:BB:CC:DD:EE:FF"  # Replace with your device MAC

def send_alert(message: dict):
    try:
        sock = bluetooth.BluetoothSocket(bluetooth.RFCOMM)
        sock.connect((BT_TARGET_MAC, 1))
        sock.send(json.dumps(message).encode())
        sock.close()
        print(f"[BT] Alert sent: {message}")
    except Exception as e:
        print(f"[BT] Alert failed: {e}")

def notify_detection(cam_id, count, confidence):
    send_alert({
        "type": "detection",
        "cam": cam_id,
        "count": count,
        "conf": round(confidence, 2),
        "time": time.strftime("%H:%M:%S"),
    })
```

---

## PART 6 — Autostart on Boot

### Step 14: Create a systemd Service

```bash
sudo nano /etc/systemd/system/hdsys.service
```

Paste:

```ini
[Unit]
Description=Human Detection System
After=network-online.target bluetooth.target
Wants=network-online.target

[Service]
Type=simple
User=pi
WorkingDirectory=/home/pi/hdsys
Environment=PATH=/home/pi/hdsys/venv/bin:/usr/bin:/bin
ExecStart=/home/pi/hdsys/venv/bin/python3 /home/pi/hdsys/detector.py
Restart=always
RestartSec=10
StandardOutput=journal
StandardError=journal

[Install]
WantedBy=multi-user.target
```

Enable and start:

```bash
sudo systemctl daemon-reload
sudo systemctl enable hdsys
sudo systemctl start hdsys
sudo systemctl status hdsys
```

Your system now auto-starts after every reboot.

---

## PART 7 — Using the Dashboard (Frontend)

### Connecting the Dashboard to Your Pi

Open `dashboard.html` in a browser on your local network. The dashboard will connect to your Pi via WebSocket.

**Key features in the dashboard:**

The **CAMERAS** dropdown lets you select which cameras to display (up to 6 at once). Click any camera name to toggle it on/off in the grid.

The **DETECTION** dropdown controls the AI model, confidence threshold, and whether pose skeletons are shown on screen.

The **STREAM** dropdown sets FPS limit, resolution, and recording options.

The **ALERTS** dropdown configures when you get notified — you can set a motion score threshold and cooldown period between alerts.

The **NETWORK** dropdown shows live Ethernet and Bluetooth statistics.

The **SYSTEM** dropdown shows Raspberry Pi CPU temperature, RAM usage, and lets you export detection logs.

The grid view at bottom-right selects how many cameras are shown simultaneously (1×1 up to 3×3).

The detection log on the left sidebar shows every human detected with confidence score, camera ID, and timestamp.

The motion score bar at the bottom of the sidebar shows the live motion analysis score — this reflects actual pixel movement in the scene, not just human detections.

---

## PART 8 — Troubleshooting

**Camera not connecting?**
Check your RTSP URL is correct. Test with: `ffplay rtsp://user:pass@ip:554/stream`
Make sure your camera and Pi are on the same network subnet.

**Model loading slowly?**
First-time load takes 30–60 seconds on Pi. After that it's cached.

**High CPU temperature?**
Add a heatsink and small fan to the Pi. Keep ambient temperature below 30°C.
Reduce `INFER_FPS` to 2–3 in the config to lower CPU load.

**False positives (detecting non-humans)?**
Increase `CONFIDENCE_THRESHOLD` to 0.82 and `POSE_KEYPOINT_MIN` to 7. This makes detection stricter.

**Missing humans (false negatives)?**
Decrease `CONFIDENCE_THRESHOLD` to 0.60 and `POSE_KEYPOINT_MIN` to 4.

**Bluetooth not pairing?**
Run `sudo bluetoothctl` and try: `remove AA:BB:CC:DD:EE:FF` then pair again.

**Service not starting?**
Check logs: `sudo journalctl -u hdsys -f`

---

## Quick Reference — Important File Locations

| File | Purpose |
|------|---------|
| `~/hdsys/detector.py` | Main detection engine |
| `~/hdsys/bt_alert.py` | Bluetooth notification service |
| `~/hdsys/snapshots/` | Auto-saved detection images |
| `~/hdsys/venv/` | Python virtual environment |
| `/etc/systemd/system/hdsys.service` | Auto-start service |

---

## How Human-Only Detection Works (Technical Summary)

Standard object detectors (like basic YOLO) draw bounding boxes around ANY object — including chairs, bags, pillars, or animals. This system avoids false detections using **pose estimation**:

1. YOLOv8-pose first locates a person-shaped object.
2. It then predicts 17 keypoints on that object (head, shoulders, elbows, wrists, hips, knees, ankles).
3. The `is_human_by_keypoints()` function checks whether at least 5 keypoints are visible AND that the keypoints form a plausible human body structure (head/shoulders + hips present).
4. Only if this check passes is the detection counted as a human.

This means a rectangular box, a mannequin with no hip keypoints, or an animal with different body structure will be filtered out — even if the initial bounding box detector flagged them.
