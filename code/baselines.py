#!/usr/bin/env python3
"""
baselines.py - the motion score: how much the picture changes, with no body tracking.

It is the mean absolute difference between one gray 160 x 120 frame and the next.
More change means a less steady hold.
"""
import cv2
import numpy as np


def b1_motion(video_path, size=(160, 120), start_s=None, end_s=None):
    """Mean pixel change per frame between start_s and end_s."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"  WARN: could not open {video_path}")
        return float("nan")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    f0 = int(start_s * fps) if start_s is not None else 0
    f1 = int(end_s * fps) if end_s is not None else None
    prev, diffs, idx = None, [], 0
    while True:
        ok, frame = cap.read()
        if not ok or (f1 is not None and idx > f1):
            break
        if idx >= f0:
            g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
            g = cv2.resize(g, size)
            if prev is not None:
                diffs.append(float(np.mean(np.abs(g - prev))))
            prev = g
        idx += 1
    cap.release()
    return float(np.mean(diffs)) if diffs else float("nan")
