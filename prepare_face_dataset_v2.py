"""
Converts a raw, per-identity folder structure:

    raw_dataset/
    ├── person1/   *.jpg *.png ...
    ├── person2/
    └── person3/

into the YOLO detection format required by YOLOv8:

    dataset/
    ├── images/{train,val}/
    ├── labels/{train,val}/     one .txt per image: "<class_id> xc yc w h" (normalized)
    └── data.yaml

USAGE
    python prepare_face_dataset.py \
        --input_dir raw_dataset \
        --output_dir dataset \
        --val_split 0.2 \
        --padding 0.25 \
        --preview

Arguments:
    --input_dir     
    --output_dir    
    --val_split     
    --padding       Fractional padding added around each detected face box
                     (0.25 = expand box by 25% on each side), since a tight
                     face-only crop often excludes chin/forehead/ears that
                     help the detector generalize.
    --min_size      Minimum face box side length (px) to accept a detection;
                     filters out spurious tiny false-positive detections.
    --seed          RNG seed, for a reproducible split.
    --preview       If set, saves preview_<identity>.png grids of drawn
                     boxes to <output_dir>/../preview/ for manual auditing.
    --dry_run       Detect and report statistics only; do not write any
                     files. Used to check detection-failure rate first.
"""

import argparse
import random
import shutil
import sys
from pathlib import Path

import cv2
import yaml


# Face detection
# Frontal cascade covers ~+-15-20 deg yaw. Profile cascade
# is added as a fallback, tried on both the original and the
# horizontally mirrored image, so right-facing profiles are also covered without
# a second cascade file.
_CASCADE_DIR = cv2.data.haarcascades
_face_detector = cv2.CascadeClassifier(_CASCADE_DIR + "haarcascade_frontalface_default.xml")
_profile_detector = cv2.CascadeClassifier(_CASCADE_DIR + "haarcascade_profileface.xml")
if _face_detector.empty() or _profile_detector.empty():
    raise RuntimeError(f"Failed to load Haar cascades from {_CASCADE_DIR}. "
                        f"Check your opencv-python installation.")


def _run_cascade(detector, gray, min_size, min_neighbors):
    return detector.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=min_neighbors,
        minSize=(min_size, min_size),
    )


def _is_plausible(box, img_w, img_h, border_frac=0.02, min_area_frac=0.015,
                   aspect_range=(0.55, 1.8)):
    """
    Geometric sanity filter, applied BEFORE padding.

    Rejects candidate boxes that are very unlikely to be a genuine close-up
    portrait face, even though they survived the cascade's own internal
    thresholds. This exists because detectMultiScale's returned boxes carry
    no calibrated confidence score in this pipeline, and "pick the largest
    box" silently accepts any single spurious match when it's the only
    candidate returned (the failure mode behind the corner-artifact boxes).

    - border_frac:   reject boxes whose center sits within this fraction of
                      the image border (spurious matches cluster at edges/
                      corners; portrait subjects are ~centered).
    - min_area_frac: reject boxes covering less than this fraction of the
                      image area (these portraits are close-up headshots,
                      so a genuine face should occupy a substantial region).
    - aspect_range:  reject boxes whose width/height ratio falls outside the
                      plausible range for a human face bounding box.
    """
    x, y, w, h = box
    if w <= 0 or h <= 0:
        return False

    cx, cy = x + w / 2, y + h / 2
    if not (border_frac * img_w < cx < (1 - border_frac) * img_w and
            border_frac * img_h < cy < (1 - border_frac) * img_h):
        return False

    if (w * h) / (img_w * img_h) < min_area_frac:
        return False

    aspect = w / h
    if not (aspect_range[0] <= aspect <= aspect_range[1]):
        return False

    return True


def detect_face_box(image_bgr, min_size: int, padding: float):
    """
    Detect the most prominent face in a BGR image and return a padded
    bounding box.

    Detection order (first plausible candidate set wins):
      1. Frontal cascade on the original image.
      2. Profile cascade on the original image (left-facing profiles).
      3. Profile cascade on the horizontally mirrored image (right-facing
         profiles), with the resulting box mirrored back to original
         coordinates.

    Every candidate is passed through _is_plausible() before acceptance, so
    a technically-surviving-the-cascade but geometrically implausible box
    (background texture, image-corner artifact) is discarded rather than
    silently becoming a training label. If no plausible candidate survives
    any stage, the image is reported as a detection failure (returns None)
    rather than mislabeled -- a missing label is a known, filterable
    problem; a wrong label is not.
    """
    H, W = image_bgr.shape[:2]
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)  # improves detection under uneven lighting

    candidates = []

    frontal = _run_cascade(_face_detector, gray, min_size, min_neighbors=6)
    candidates += [tuple(b) for b in frontal if _is_plausible(b, W, H)]

    if not candidates:
        profile = _run_cascade(_profile_detector, gray, min_size, min_neighbors=5)
        candidates += [tuple(b) for b in profile if _is_plausible(b, W, H)]

    if not candidates:
        gray_flipped = cv2.flip(gray, 1)
        profile_flipped = _run_cascade(_profile_detector, gray_flipped, min_size, min_neighbors=5)
        for x, y, w, h in profile_flipped:
            x_mirrored = W - x - w  # map box back to original (unflipped) coordinates
            box = (x_mirrored, y, w, h)
            if _is_plausible(box, W, H):
                candidates.append(box)

    if not candidates:
        return None

    # among surviving plausible candidates, keep the largest as the primary face
    x, y, w, h = max(candidates, key=lambda box: box[2] * box[3])

    # apply symmetric padding, then clip to image bounds
    pad_w, pad_h = int(w * padding), int(h * padding)
    x1 = max(0, x - pad_w)
    y1 = max(0, y - pad_h)
    x2 = min(W, x + w + pad_w)
    y2 = min(H, y + h + pad_h)
    return x1, y1, x2, y2


def to_yolo_line(class_id: int, box, img_w: int, img_h: int) -> str:
    """Convert an absolute-pixel (x1,y1,x2,y2) box to a normalized YOLO label line."""
    x1, y1, x2, y2 = box
    xc = ((x1 + x2) / 2) / img_w
    yc = ((y1 + y2) / 2) / img_h
    w = (x2 - x1) / img_w
    h = (y2 - y1) / img_h
    return f"{class_id} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}"


# Dataset assembly
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def collect_identity_folders(input_dir: Path):
    folders = sorted([p for p in input_dir.iterdir() if p.is_dir()])
    if not folders:
        sys.exit(f"[ERROR] No identity sub-folders found in {input_dir.resolve()}")
    return folders


def build_dataset(args):
    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    identity_folders = collect_identity_folders(input_dir)
    class_names = [f.name for f in identity_folders]

    print(f"[INFO] Found {len(class_names)} identities: {class_names}")

    random.seed(args.seed)

    # per-class staging: list of (image_path, yolo_label_line)
    per_class_samples = {name: [] for name in class_names}
    failed_detection = {name: [] for name in class_names}
    preview_samples = {name: [] for name in class_names}  # (image, box) for --preview

    for class_id, folder in enumerate(identity_folders):
        name = folder.name
        image_paths = sorted([p for p in folder.iterdir() if p.suffix.lower() in IMG_EXTS])
        print(f"[INFO] {name}: {len(image_paths)} raw images found")

        for img_path in image_paths:
            img = cv2.imread(str(img_path))
            if img is None:
                print(f"[WARN] Could not read {img_path}, skipping.")
                continue

            box = detect_face_box(img, min_size=args.min_size, padding=args.padding)
            if box is None:
                failed_detection[name].append(img_path.name)
                continue

            h, w = img.shape[:2]
            label_line = to_yolo_line(class_id, box, w, h)
            per_class_samples[name].append((img_path, label_line))

            if args.preview and len(preview_samples[name]) < 6:
                preview_samples[name].append((img.copy(), box))

    # ---- report detection statistics (accept/reject rate per identity) ----
    print("\n[SUMMARY] Face-detection yield per identity:")
    for name in class_names:
        n_ok, n_fail = len(per_class_samples[name]), len(failed_detection[name])
        total = n_ok + n_fail
        rate = (n_ok / total * 100) if total else 0.0
        print(f"  - {name:15s}: {n_ok:4d} accepted / {total:4d} total  ({rate:5.1f}% detection rate)")
        if n_fail:
            preview_list = ", ".join(failed_detection[name][:5])
            more = "..." if n_fail > 5 else ""
            print(f"      failed on: {preview_list}{more}")

    if args.dry_run:
        print("\n[DRY RUN] No files written. Re-run without --dry_run once the "
              "detection rate above looks acceptable (inspect failures manually "
              "if the rate is low).")
        return

    # ---- optional visual audit grid ----
    if args.preview:
        save_preview_grids(preview_samples, output_dir.parent / "preview")

    # ---- stratified split + write YOLO structure ----
    for split in ("train", "val"):
        (output_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (output_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    split_counts = {"train": 0, "val": 0}
    for name, samples in per_class_samples.items():
        if not samples:
            print(f"[WARN] {name} contributed 0 usable images — it will be "
                  f"absent from the dataset entirely.")
            continue

        random.shuffle(samples)
        n_val = max(1, round(len(samples) * args.val_split)) if len(samples) > 1 else 0
        val_samples, train_samples = samples[:n_val], samples[n_val:]

        for split, split_samples in [("train", train_samples), ("val", val_samples)]:
            for img_path, label_line in split_samples:
                dst_name = f"{name}_{img_path.stem}{img_path.suffix}"
                shutil.copy(img_path, output_dir / "images" / split / dst_name)
                (output_dir / "labels" / split / f"{name}_{img_path.stem}.txt").write_text(label_line + "\n")
            split_counts[split] += len(split_samples)

    print(f"\n[INFO] Final dataset: {split_counts['train']} train images, "
          f"{split_counts['val']} val images, written to {output_dir.resolve()}")

    # ---- data.yaml ----
    data_yaml = {
        "path": str(output_dir.resolve()),
        "train": "images/train",
        "val": "images/val",
        "names": {i: name for i, name in enumerate(class_names)},
    }
    yaml_path = output_dir / "data.yaml"
    with open(yaml_path, "w") as f:
        yaml.dump(data_yaml, f, sort_keys=False, allow_unicode=True)
    print(f"[INFO] Wrote {yaml_path}")
    print("\nContents of data.yaml:")
    print(yaml_path.read_text())


def save_preview_grids(preview_samples: dict, preview_dir: Path):
    """Save one PNG per identity with drawn boxes, for a quick manual sanity check."""
    import math
    import numpy as np

    preview_dir.mkdir(parents=True, exist_ok=True)
    for name, samples in preview_samples.items():
        if not samples:
            continue
        thumbs = []
        for img, (x1, y1, x2, y2) in samples:
            vis = img.copy()
            cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 3)
            thumbs.append(cv2.resize(vis, (240, 240)))

        cols = min(3, len(thumbs))
        rows = math.ceil(len(thumbs) / cols)
        grid = np.zeros((rows * 240, cols * 240, 3), dtype=np.uint8)
        for i, thumb in enumerate(thumbs):
            r, c = divmod(i, cols)
            grid[r * 240:(r + 1) * 240, c * 240:(c + 1) * 240] = thumb

        out_path = preview_dir / f"preview_{name}.png"
        cv2.imwrite(str(out_path), grid)
        print(f"[INFO] Saved detection preview: {out_path}")


# CLI
def parse_args():
    p = argparse.ArgumentParser(
        description="Build a YOLOv8-format face dataset from per-identity image folders."
    )
    p.add_argument("--input_dir", type=str, required=True)
    p.add_argument("--output_dir", type=str, default="dataset")
    p.add_argument("--val_split", type=float, default=0.2)
    p.add_argument("--padding", type=float, default=0.25)
    p.add_argument("--min_size", type=int, default=60)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--preview", action="store_true",
                    help="Save preview grids of detected boxes per identity for manual audit.")
    p.add_argument("--dry_run", action="store_true",
                    help="Only report detection statistics; write no files.")
    return p.parse_args()


if __name__ == "__main__":
    build_dataset(parse_args())
