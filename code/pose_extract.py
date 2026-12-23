#!/usr/bin/env python3
"""
pose_extract.py - step 1: find 33 body points in every frame with MediaPipe.

    python code/pose_extract.py --video data/handstand_01.mov

Writes results/NAME_landmarks.csv (the points) and results/NAME_overlay.mp4 (the video
with the points drawn on it). Needs pose_landmarker_heavy.task in code/models/; the
README says where to download it.
"""
import argparse
import csv
import os
import sys

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(HERE, "models")
DEFAULT_OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")

# 33 BlazePose landmarks, in index order.
LANDMARK_NAMES = [
    "nose", "left_eye_inner", "left_eye", "left_eye_outer", "right_eye_inner",
    "right_eye", "right_eye_outer", "left_ear", "right_ear", "mouth_left",
    "mouth_right", "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_pinky", "right_pinky", "left_index",
    "right_index", "left_thumb", "right_thumb", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle", "left_heel",
    "right_heel", "left_foot_index", "right_foot_index",
]

# BlazePose skeleton edges (index pairs) for drawing overlays.
POSE_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 7), (0, 4), (4, 5), (5, 6), (6, 8), (9, 10),
    (11, 12), (11, 13), (13, 15), (15, 17), (15, 19), (15, 21), (17, 19),
    (12, 14), (14, 16), (16, 18), (16, 20), (16, 22), (18, 20),
    (11, 23), (12, 24), (23, 24),
    (23, 25), (25, 27), (27, 29), (29, 31), (27, 31),
    (24, 26), (26, 28), (28, 30), (30, 32), (28, 32),
]


def resolve_model(name):
    """Map 'heavy'/'full'/'lite' (or a path) to a model file that exists."""
    if name and os.path.isfile(name):
        return name
    order = [name] if name else []
    order += ["heavy", "full", "lite"]
    for n in order:
        if not n:
            continue
        path = os.path.join(MODELS_DIR, f"pose_landmarker_{n}.task")
        if os.path.isfile(path):
            return path
    sys.exit(f"ERROR: no pose model found in {MODELS_DIR}. "
             "Expected pose_landmarker_heavy.task or _full.task.")


def make_landmarker(model_path, running_mode):
    opts = vision.PoseLandmarkerOptions(
        base_options=mp_tasks.BaseOptions(model_asset_path=model_path),
        running_mode=running_mode,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
        output_segmentation_masks=False,
    )
    return vision.PoseLandmarker.create_from_options(opts)


def _csv_header():
    cols = ["frame", "time_s", "width", "height"]
    for name in LANDMARK_NAMES:
        cols += [f"{name}_x", f"{name}_y", f"{name}_z", f"{name}_vis"]
    for name in LANDMARK_NAMES:
        cols += [f"{name}_wx", f"{name}_wy", f"{name}_wz"]
    return cols


def _row(frame_idx, t_s, size, result):
    row = [frame_idx, round(t_s, 4), *size]
    has = bool(result.pose_landmarks)
    if not has:
        row += [""] * (len(LANDMARK_NAMES) * 4)
        row += [""] * (len(LANDMARK_NAMES) * 3)
        return row, False
    for lm in result.pose_landmarks[0]:
        vis = getattr(lm, "visibility", 0.0) or 0.0
        row += [round(lm.x, 6), round(lm.y, 6), round(lm.z, 6), round(vis, 4)]
    if result.pose_world_landmarks:
        for lm in result.pose_world_landmarks[0]:
            row += [round(lm.x, 6), round(lm.y, 6), round(lm.z, 6)]
    else:
        row += [""] * (len(LANDMARK_NAMES) * 3)
    return row, True


def draw_overlay(frame, norm_landmarks):
    h, w = frame.shape[:2]
    pts = [(int(lm.x * w), int(lm.y * h)) for lm in norm_landmarks]
    for a, b in POSE_CONNECTIONS:
        cv2.line(frame, pts[a], pts[b], (0, 255, 0), 2)
    for p in pts:
        cv2.circle(frame, p, 3, (0, 0, 255), -1)


def process_video(path, out_dir, model="heavy", draw=True):
    if not os.path.exists(path):
        sys.exit(f"ERROR: video not found: {path}")
    name = os.path.splitext(os.path.basename(path))[0]
    os.makedirs(out_dir, exist_ok=True)
    csv_path = os.path.join(out_dir, f"{name}_landmarks.csv")
    overlay_path = os.path.join(out_dir, f"{name}_overlay.mp4")

    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        sys.exit(f"ERROR: could not open video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0

    writer = None
    if draw:
        writer = cv2.VideoWriter(overlay_path, cv2.VideoWriter_fourcc(*"mp4v"),
                                 fps, (w, h))

    landmarker = make_landmarker(resolve_model(model), vision.RunningMode.VIDEO)
    detected, frame_idx, prev_ts = 0, 0, -1
    with open(csv_path, "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(_csv_header())
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            t_s = frame_idx / fps
            ts_ms = max(prev_ts + 1, int(round(t_s * 1000)))
            prev_ts = ts_ms
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = landmarker.detect_for_video(mp_image, ts_ms)
            row, ok_det = _row(frame_idx, t_s, (frame.shape[1], frame.shape[0]), result)
            wr.writerow(row)
            detected += int(ok_det)
            if draw and writer is not None:
                if result.pose_landmarks:
                    draw_overlay(frame, result.pose_landmarks[0])
                writer.write(frame)
            frame_idx += 1
            if total and frame_idx % 30 == 0:
                print(f"  ...{frame_idx}/{total} frames", end="\r")
    cap.release()
    if writer is not None:
        writer.release()
    rate = (detected / frame_idx * 100) if frame_idx else 0
    print(f"\nDONE {name}: {frame_idx} frames, pose detected in {detected} ({rate:.1f}%).")
    print(f"  landmarks -> {csv_path}")
    if draw:
        print(f"  overlay   -> {overlay_path}")
    return csv_path


def main():
    ap = argparse.ArgumentParser(description="Find 33 body points in every frame.")
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--model", default="heavy", help="heavy or full")
    args = ap.parse_args()
    process_video(args.video, args.out, model=args.model)


if __name__ == "__main__":
    main()
