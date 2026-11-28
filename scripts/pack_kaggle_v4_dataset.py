"""
WeldGuard-AI: Pack External & Factory Welding Videos into Camera-Conditioned 640x640-Context NPZ Archives
for Training Camera-Conditioned Spatiotemporal ConvLSTM on Kaggle GPU.

Each archive stores:
  - frames: [N, 128, 128, 3] uint8 RGB crops (from 640x640 context or full frame)
  - state_labels: [N] int8 (0 = standby/non-weld/flash, 1 = nominal_weld, 2 = welding_defect)
  - camera_mode: scalar int8 (0 = fixed camera, 1 = moving_with_torch)
  - anchor: [128, 128, 3] uint8 median of initial frames
"""

import json
from pathlib import Path
import sys
import cv2
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.realtime_surveillance import RealTimeSurveillanceEngine

OUT_DIR = ROOT_DIR / "kaggle_dataset_v4"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def pack_video_to_npz(
    video_path: Path,
    out_name: str,
    camera_mode: int = 0,
    roi_size: int = 640,
    max_frames: int = 900,
    defect_frame_ranges=None,
    step: int = 1,
):
    if not video_path.exists():
        print(f"[Packer] Skipping missing video: {video_path}")
        return None

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"[Packer] Failed to open: {video_path}")
        return None

    orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    engine = RealTimeSurveillanceEngine(
        video_source=str(video_path),
        use_torch_roi=True,
        roi_size=roi_size,
        auto_halt=False,
    )

    frames_out = []
    state_labels_out = []

    f_idx = 0
    while True:
        ret, raw_frame = cap.read()
        if not ret:
            break
        if max_frames and f_idx >= max_frames:
            break

        engine.anchor_engine.update_calibration(raw_frame)
        norm_frame = engine.anchor_engine.normalize_color(raw_frame)
        is_arc_on, arc_c = engine._detect_arc_with_proximity(raw_frame)
        standby_tip = None if is_arc_on else engine._detect_torch_tip_standby(norm_frame)
        target_c = arc_c if is_arc_on else standby_tip

        x1, y1, x2, y2 = engine.torch_tracker.update(orig_w, orig_h, target_c, is_arc_on)

        if f_idx % step == 0:
            # For fixed camera during pre-arc, use full frame context resized so NN sees full env
            if camera_mode == 0 and not is_arc_on:
                crop = norm_frame
            else:
                crop = norm_frame[y1:y2, x1:x2]
                if crop.size == 0:
                    crop = norm_frame

            resized = cv2.resize(crop, (128, 128), interpolation=cv2.INTER_AREA)
            rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
            frames_out.append(rgb)

            # 0: standby_or_flash, 1: nominal_weld, 2: welding_defect
            state = 1 if is_arc_on else 0
            if defect_frame_ranges:
                for (s, e) in defect_frame_ranges:
                    if s <= f_idx <= e:
                        state = 2
                        break
            state_labels_out.append(state)

        f_idx += 1

    cap.release()

    frames_arr = np.asarray(frames_out, dtype=np.uint8)
    labels_arr = np.asarray(state_labels_out, dtype=np.int8)
    cam_arr = np.asarray(camera_mode, dtype=np.int8)

    n_anchor = min(10, len(frames_arr))
    anchor_rgb = np.median(frames_arr[:n_anchor], axis=0).astype(np.uint8)

    out_path = OUT_DIR / out_name
    np.savez_compressed(
        out_path,
        frames=frames_arr,
        state_labels=labels_arr,
        camera_mode=cam_arr,
        anchor=anchor_rgb,
    )
    print(
        f"[Packer] Saved {out_path.name} (cam={camera_mode}): shape={frames_arr.shape}, "
        f"standby={int((labels_arr == 0).sum())}, nominal={int((labels_arr == 1).sum())}, "
        f"defect={int((labels_arr == 2).sum())}, size={out_path.stat().st_size / 1e6:.2f} MB"
    )
    return out_path


def main():
    ext_dir = ROOT_DIR / "data" / "external_videos"

    # 1. Panasonic Nominal (After) - FIXED camera (0)
    pack_video_to_npz(
        ext_dir / "panasonic_burn_through_after.mp4",
        "panasonic_nominal_640.npz",
        camera_mode=0,
        roi_size=640,
        max_frames=700,
    )

    # 2. Panasonic Defect (Before) - FIXED camera (0), blowout 745..850
    pack_video_to_npz(
        ext_dir / "panasonic_burn_through_before.mp4",
        "panasonic_defect_640.npz",
        camera_mode=0,
        roi_size=640,
        max_frames=850,
        defect_frame_ranges=[(745, 850)],
    )

    # 3. KML Robotic Inspection - MOVING WITH TORCH (1)
    pack_video_to_npz(
        ext_dir / "kml_robotic_inspection.mp4",
        "kml_robotic_640.npz",
        camera_mode=1,
        roi_size=640,
        max_frames=1200,
        step=2,
    )

    # 4. Xiris HDR Burn-Through - FIXED camera (0)
    pack_video_to_npz(
        ext_dir / "xiris_burn_through.mp4",
        "xiris_hdr_640.npz",
        camera_mode=0,
        roi_size=640,
        max_frames=1200,
        step=2,
    )

    # 5. Repack existing robotic/manual compact archives as MOVING WITH TORCH (1)
    compact_dir = ROOT_DIR / "kaggle_dataset_compact"
    for name in ["robot_seam1_compact.npz", "robot_seam2_compact.npz", "manual_fabrication_compact.npz"]:
        src = compact_dir / name
        if src.exists():
            data = np.load(src)
            frames = data["frames"]
            n_anchor = min(10, len(frames))
            anchor = np.median(frames[:n_anchor], axis=0).astype(np.uint8)
            labels = np.ones(len(frames), dtype=np.int8)  # nominal_weld
            cam_arr = np.asarray(1, dtype=np.int8)        # moving_with_torch
            dst = OUT_DIR / name
            np.savez_compressed(
                dst,
                frames=frames,
                state_labels=labels,
                camera_mode=cam_arr,
                anchor=anchor,
            )
            print(f"[Packer] Repacked {name} -> {dst.name} (cam=1, {dst.stat().st_size / 1e6:.2f} MB)")

    meta = {
        "title": "WeldGuard Welding Telemetry Dataset",
        "id": "deepark121/weldguard-welding-telemetry",
        "licenses": [{"name": "CC0-1.0"}],
    }
    with open(OUT_DIR / "dataset-metadata.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"\n[Packer] All camera-conditioned archives ready in {OUT_DIR}")


if __name__ == "__main__":
    main()
