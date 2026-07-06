"""
realtime_webcam.py
-------------------
Part 3 (HW4, Multimedia Systems): real-time face detection + identification
on a live webcam feed using a YOLOv8 model fine-tuned in the companion
notebook.

Two independent confidence thresholds are used, deliberately kept separate:
  --conf      : passed to model.predict(). Answers "is there a face here at
                all" (localization/objectness). Low-ish by design (0.5) so
                real faces aren't missed.
  --min-conf  : NEW. Answers a different question -- "do I trust WHICH
                identity this is". A detection with conf between --conf and
                --min-conf is a real, localized face whose identity is NOT
                confirmed; it is drawn and labeled "Unknown" rather than
                being forced into one of the trained classes. This exists
                because the underlying model is a CLOSED-SET classifier
                (nc = number of trained identities, no built-in "none of
                the above" output) -- it will always assign an unseen
                person to whichever known identity's learned region they
                fall nearest to. --min-conf does not fix that architectural
                fact, but it stops the demo from silently reporting those
                forced guesses as if they were confirmed matches.

Usage:
    python realtime_webcam.py --weights best.pt --conf 0.5 --min-conf 0.85 \
        --record-seconds 5 --output demo.mp4

Controls while running:
    q       quit
    r       start/stop manual recording (in addition to the automatic
            --record-seconds clip captured at startup)
"""

import argparse
import time
from pathlib import Path

import cv2
from ultralytics import YOLO


def parse_args():
    p = argparse.ArgumentParser(description="Real-time YOLOv8 face detection demo.")
    p.add_argument("--weights", type=str, required=True,
                    help="Path to fine-tuned YOLOv8 weights")
    p.add_argument("--conf", type=float, default=0.5,
                    help="Confidence threshold for a detection to be shown at all "
                         "(localization/objectness threshold, passed to model.predict)")
    p.add_argument("--min-conf", type=float, default=0.85,
                    help="Separate, stricter threshold to CONFIRM an identity label. "
                         "Detections with conf in [--conf, --min-conf) are real faces "
                         "of unconfirmed identity and are drawn as 'Unknown' rather "
                         "than the model's raw class guess. Set equal to --conf to "
                         "disable this behavior and restore the original always-label "
                         "output.")
    p.add_argument("--cam-index", type=int, default=0,
                    help="OpenCV camera index (0 = default webcam)")
    p.add_argument("--record-seconds", type=float, default=5.0,
                    help="Duration (s) of the automatic demo clip saved on startup")
    p.add_argument("--output", type=str, default="demo.mp4",
                    help="Output path for the automatically recorded clip")
    p.add_argument("--device", type=str, default=None,
                    help="Inference device override, e.g. 'cpu' or '0' (GPU). "
                         "Default: let Ultralytics auto-select.")
    return p.parse_args()


def draw_detections(frame, result, min_conf):
    """
    Manually draw boxes instead of using result.plot(), so we can override the
    label text based on --min-conf rather than always showing the model's raw
    top-1 class guess. Green = identity confirmed (conf >= min_conf). Orange =
    face detected, identity NOT confirmed (conf in [args.conf, min_conf)).
    """
    annotated = frame.copy()
    for box in result.boxes:
        conf = float(box.conf[0])
        cls_id = int(box.cls[0])
        x1, y1, x2, y2 = map(int, box.xyxy[0])

        if conf >= min_conf:
            label = f"{result.names[cls_id]} {conf:.2f}"
            color = (0, 255, 0)       # green: identity confirmed
        else:
            label = f"Unknown ({conf:.2f})"
            color = (0, 165, 255)     # orange: face detected, identity unconfirmed

        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        text_y = max(y1 - 8, 15)
        cv2.putText(annotated, label, (x1, text_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    return annotated


def main():
    args = parse_args()

    if args.min_conf < args.conf:
        raise ValueError(
            f"--min-conf ({args.min_conf}) cannot be lower than --conf ({args.conf}): "
            f"the identity-confirmation threshold must be at least as strict as the "
            f"detection threshold, or the two-stage logic is meaningless."
        )

    model = YOLO(args.weights)

    cap = cv2.VideoCapture(args.cam_index)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open webcam at index {args.cam_index}.")

    fps_cap = cap.get(cv2.CAP_PROP_FPS) or 20.0
    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    auto_writer = cv2.VideoWriter(args.output, fourcc, fps_cap, (frame_w, frame_h))
    manual_writer = None  # created on demand when user presses 'r'

    t_start = time.time()
    auto_recording = True
    fps_history = []
    unknown_count = 0
    confirmed_count = 0

    print(f"[INFO] Starting real-time inference. conf={args.conf}, min_conf={args.min_conf}")
    print("[INFO] Press 'q' to quit, 'r' to toggle manual recording.")

    while True:
        ok, frame = cap.read()
        if not ok:
            print("[WARN] Failed to read frame from webcam; stopping.")
            break

        t0 = time.time()
        result = model.predict(frame, conf=args.conf, device=args.device, verbose=False)[0]
        annotated = draw_detections(frame, result, args.min_conf)
        dt = time.time() - t0
        fps = 1.0 / dt if dt > 0 else 0.0
        fps_history.append(fps)

        for box in result.boxes:
            if float(box.conf[0]) >= args.min_conf:
                confirmed_count += 1
            else:
                unknown_count += 1

        cv2.putText(annotated, f"FPS: {fps:.1f}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        # automatic startup clip (first --record-seconds seconds)
        if auto_recording:
            auto_writer.write(annotated)
            if time.time() - t_start >= args.record_seconds:
                auto_recording = False
                auto_writer.release()
                print(f"[INFO] Automatic {args.record_seconds:.0f}s clip saved to {args.output}")

        if manual_writer is not None:
            manual_writer.write(annotated)

        cv2.imshow("YOLOv8 Real-Time Face Detection", annotated)
        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break
        elif key == ord("r"):
            if manual_writer is None:
                manual_path = f"manual_recording_{int(time.time())}.mp4"
                manual_writer = cv2.VideoWriter(fourcc=fourcc, fps=fps_cap,
                                                 frameSize=(frame_w, frame_h),
                                                 filename=manual_path)
                print(f"[INFO] Manual recording started -> {manual_path}")
            else:
                manual_writer.release()
                manual_writer = None
                print("[INFO] Manual recording stopped.")

    avg_fps = sum(fps_history) / len(fps_history) if fps_history else 0.0
    print(f"[INFO] Session ended. Average inference FPS: {avg_fps:.2f}")
    print(f"[INFO] Confirmed-identity detections: {confirmed_count} | "
          f"Unconfirmed ('Unknown') detections: {unknown_count}")

    cap.release()
    if auto_recording:
        auto_writer.release()
    if manual_writer is not None:
        manual_writer.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()