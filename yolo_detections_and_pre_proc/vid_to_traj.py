import cv2, json, numpy as np, pandas as pd
from ultralytics import YOLO
from pathlib import Path
from collections import deque
from tqdm import tqdm
import plotly.graph_objects as go

# =========================================================
# CONFIG
# =========================================================
DATASET_DIR = Path("/teamspace/studios/this_studio/try2/lstm_final_fast/dataset")
RESULTS_DIR = Path("/teamspace/studios/this_studio/try2/lstm_final_fast/results_spin")
MODEL_PATH = Path("/teamspace/studios/this_studio/ball.pt")

BALL_CLASS = 0
CONF_THRESH = 0.3
CROP_SIZE = 800
FPS_DEFAULT = 144
SAVE_VIDEO = True
SAVE_CSV = True
SAVE_JSONL = False
TRAIL_LENGTH = 30  # number of frames to keep in trail

# Create results dir
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# =========================================================
# CROP FUNCTION
# =========================================================
def center_crop(frame, crop_w=800, crop_h=800):
    h, w = frame.shape[:2]
    cx, cy = w // 2, h // 2
    x1, y1 = max(0, cx - crop_w // 2), max(0, cy - crop_h // 2)
    x2, y2 = min(w, x1 + crop_w), min(h, y1 + crop_h)
    return frame[y1:y2, x1:x2]

# =========================================================
# PROCESS SINGLE VIDEO
# =========================================================
def process_video(video_path: Path, model: YOLO):
    print(f"\n🎥 Processing: {video_path.name}")
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"❌ Cannot open {video_path}")
        return
    
    fps = cap.get(cv2.CAP_PROP_FPS) or FPS_DEFAULT
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    rows = []  # one row per frame for training
    trail = deque(maxlen=TRAIL_LENGTH)

    overlay_path = RESULTS_DIR / f"{video_path.stem}_overlay.mp4"
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    if SAVE_VIDEO:
        out = cv2.VideoWriter(
            str(overlay_path), fourcc, fps,
            (CROP_SIZE, CROP_SIZE) if CROP_SIZE else (width, height)
        )

    print(f"▶ Frames: {total_frames}, FPS: {fps:.1f}")
    frame_idx = 0
    pbar = tqdm(total=total_frames, unit="frames")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Apply center crop if needed
        if CROP_SIZE:
            frame = center_crop(frame, CROP_SIZE, CROP_SIZE)

        # Prepare default row (no detection)
        h_c, w_c = frame.shape[:2]
        row = {
            "video": video_path.stem,
            "frame": frame_idx,
            "t": frame_idx / fps,
            "fps": fps,
            "detected": 0,
            "cx": np.nan,
            "cy": np.nan,
            "cx_norm": np.nan,
            "cy_norm": np.nan,
            "size": np.nan,
            "conf": np.nan,
        }

        # Run detection
        results = model(frame, verbose=False)

        if len(results) > 0 and results[0].boxes is not None:
            boxes = results[0].boxes
            candidates = []
            for i in range(len(boxes)):
                if int(boxes[i].cls[0]) == BALL_CLASS and boxes[i].conf[0] >= CONF_THRESH:
                    x1, y1, x2, y2 = boxes[i].xyxy[0].cpu().numpy()
                    area = (x2 - x1) * (y2 - y1)
                    candidates.append((i, area, boxes[i].conf[0]))
            
            if candidates:
                # Choose smallest area candidate (ball is usually smallest object)
                best_idx = min(candidates, key=lambda x: x[1])[0]
                x1, y1, x2, y2 = boxes[best_idx].xyxy[0].cpu().numpy()
                cx = float((x1 + x2) / 2.0)
                cy = float((y1 + y2) / 2.0)
                conf = float(boxes[best_idx].conf[0])
                size = float((x2 - x1) * (y2 - y1))

                # Update row with detection info
                row["detected"] = 1
                row["cx"] = cx
                row["cy"] = cy
                row["cx_norm"] = cx / w_c
                row["cy_norm"] = cy / h_c
                row["size"] = size
                row["conf"] = conf

                # Add to trail buffer (for visualisation only)
                trail.append((int(cx), int(cy)))

                # Draw bounding box + center + conf on frame
                cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
                cv2.circle(frame, (int(cx), int(cy)), 4, (0, 0, 255), -1)
                cv2.putText(
                    frame, f"{conf:.2f}", (int(cx) + 5, int(cy) - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA
                )

                # Draw trail
                for j in range(1, len(trail)):
                    if trail[j - 1] is None or trail[j] is None:
                        continue
                    thickness = int(4 * (1 - j / len(trail))) + 1
                    cv2.line(frame, trail[j - 1], trail[j], (0, 0, 255), thickness)

        # Append row for this frame (even if no detection)
        rows.append(row)

        if SAVE_VIDEO:
            out.write(frame)

        frame_idx += 1
        pbar.update(1)

    pbar.close()
    cap.release()
    if SAVE_VIDEO:
        out.release()
    print(f"✅ {sum(r['detected'] for r in rows)} detected frames | 🎞 Overlay saved → {overlay_path}")

    # Save detections to CSV / JSONL
    df = pd.DataFrame(rows)
    csv_path = RESULTS_DIR / f"{video_path.stem}.csv"
    if SAVE_CSV:
        df.to_csv(csv_path, index=False)
        print(f"💾 CSV saved → {csv_path}")
    if SAVE_JSONL:
        jsonl_path = RESULTS_DIR / f"{video_path.stem}.jsonl"
        with open(jsonl_path, "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        print(f"💾 JSONL saved → {jsonl_path}")

# =========================================================
# MAIN EXECUTION
# =========================================================
if __name__ == "__main__":
    print(f"🚀 Loading YOLO model: {MODEL_PATH}")
    model = YOLO(str(MODEL_PATH))
    video_files = sorted(DATASET_DIR.glob("*.mp4"))

    if not video_files:
        print(f"❌ No .mp4 files found in {DATASET_DIR}")
    else:
        print(f"Found {len(video_files)} video(s) to process.")
        for video_path in video_files:
            process_video(video_path, model)

    print("\n✅ Batch Processing Complete")
