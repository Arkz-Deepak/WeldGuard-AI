"""
WeldGuard-AI v4: End-to-End Neural Network Video Verification Script
Runs the newly trained Kaggle T4 checkpoint (models/convlstm_weldguard_v4_kaggle.pth)
on downloaded real welding videos and saves:
  1. Annotated output videos (with NN state, MSE, ROI=640, and residual heatmap PiP)
  2. Quantitative NN probability & MSE timeline plots (output/nn_v4_inference_showcase.png)
  3. JSON summary (output/nn_v4_video_test_report.json)
"""

import json
from pathlib import Path
import sys
import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.realtime_surveillance import RealTimeSurveillanceEngine

MODEL_PATH = ROOT_DIR / "models" / "convlstm_weldguard_v4_kaggle.pth"
OUT_DIR = ROOT_DIR / "output"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def trace_nn_on_video(video_path: Path, camera_mode: str, max_frames: int = 850):
    """Runs frame-by-frame NN inference + full surveillance engine on a downloaded video."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")

    orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    engine = RealTimeSurveillanceEngine(
        video_source=str(video_path),
        model_path=str(MODEL_PATH),
        camera_mode=camera_mode,
        roi_size=640,
        convlstm_stride=2,
        auto_halt=False,
    )

    p_standby, p_nominal, p_defect, mses, frame_ids = [], [], [], [], []
    f_idx = 0
    while True:
        ret, raw_frame = cap.read()
        if not ret or (max_frames and f_idx >= max_frames):
            break
        f_idx += 1

        engine.anchor_engine.update_calibration(raw_frame)
        norm_frame = engine.anchor_engine.normalize_color(raw_frame)
        is_arc_on, arc_c = engine._detect_arc_with_proximity(raw_frame)
        standby_tip = None if is_arc_on else engine._detect_torch_tip_standby(norm_frame)
        target_c = arc_c if is_arc_on else standby_tip
        x1, y1, x2, y2 = engine.torch_tracker.update(orig_w, orig_h, target_c, is_arc_on)

        tensor_frame = engine._prepare_neural_frame(norm_frame, x1, y1, x2, y2, is_arc_on)
        engine.frame_buffer.append(tensor_frame)

        if f_idx % 2 == 0 and len(engine.frame_buffer) > engine.seq_len:
            mse, _, probs = engine._evaluate_convlstm()
            frame_ids.append(f_idx)
            mses.append(mse)
            p_standby.append(probs["standby_or_flash"])
            p_nominal.append(probs["nominal_weld"])
            p_defect.append(probs["welding_defect"])

    cap.release()
    return {
        "video": video_path.name,
        "camera_mode": camera_mode,
        "frames_processed": f_idx,
        "fps": round(fps, 2),
        "frame_ids": frame_ids,
        "p_standby": p_standby,
        "p_nominal": p_nominal,
        "p_defect": p_defect,
        "mses": mses,
    }


def main():
    ext_dir = ROOT_DIR / "data" / "external_videos"
    tests = [
        (ext_dir / "panasonic_burn_through_after.mp4", "fixed", 700, "Panasonic Nominal (Fixed Cam)"),
        (ext_dir / "panasonic_burn_through_before.mp4", "fixed", 850, "Panasonic Blowout Defect (Fixed Cam)"),
        (ext_dir / "kml_robotic_inspection.mp4", "moving_with_torch", 600, "KML Robotic Seam (Moving Torch Cam)"),
    ]

    traces = []
    for vid_p, cam_m, max_f, title in tests:
        print(f"\n[NN Test] Running v4 ConvLSTM on {vid_p.name} (camera_mode={cam_m})...")
        tr = trace_nn_on_video(vid_p, cam_m, max_frames=max_f)
        tr["title"] = title
        traces.append(tr)
        p_def_arr = np.array(tr["p_defect"])
        triggers = int(np.sum(p_def_arr >= 0.65))
        print(
            f"  --> Frames={tr['frames_processed']} | Max P(defect)={p_def_arr.max():.4f} | "
            f"Defect Triggers (>=0.65)={triggers}/{len(p_def_arr)} windows | Mean MSE={np.mean(tr['mses']):.5f}"
        )

    # Generate annotated output video on Panasonic Defect (Before) using v4 NN
    print("\n[NN Test] Rendering full annotated surveillance video on panasonic_burn_through_before.mp4...")
    annot_out = OUT_DIR / "nn_v4_panasonic_defect_verified.mp4"
    engine_vis = RealTimeSurveillanceEngine(
        video_source=str(ext_dir / "panasonic_burn_through_before.mp4"),
        model_path=str(MODEL_PATH),
        camera_mode="fixed",
        roi_size=640,
        convlstm_stride=2,
        output_video_path=str(annot_out),
        stressor_bound=80.0,
        auto_halt=True,
    )
    session_metrics = engine_vis.run(max_frames=850, show_display=False)

    # Plot NN State Probabilities across all 3 downloaded videos
    fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=False)
    for ax, tr in zip(axes, traces):
        fids = tr["frame_ids"]
        ax.plot(fids, tr["p_standby"], label="P(standby / flash)", color="#3b82f6", alpha=0.7, linewidth=1.4)
        ax.plot(fids, tr["p_nominal"], label="P(nominal weld)", color="#10b981", alpha=0.85, linewidth=1.5)
        ax.plot(fids, tr["p_defect"], label="P(welding defect)", color="#ef4444", linewidth=2.0)
        ax.axhline(0.65, color="#f59e0b", linestyle="--", linewidth=1.1, label="Defect Trigger (0.65)")
        ax.set_title(f"{tr['title']} — {tr['video']}", fontsize=11, fontweight="bold")
        ax.set_ylabel("NN Probability")
        ax.set_ylim(-0.05, 1.05)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right", fontsize=8, ncol=4)

    axes[-1].set_xlabel("Video Frame Index")
    plt.tight_layout()
    plot_path = OUT_DIR / "nn_v4_inference_showcase.png"
    plt.savefig(plot_path, dpi=150)
    plt.close()

    summary = {
        "checkpoint": str(MODEL_PATH.name),
        "videos": [
            {
                "video": tr["video"],
                "camera_mode": tr["camera_mode"],
                "frames_processed": tr["frames_processed"],
                "max_p_defect": round(float(np.max(tr["p_defect"])), 4),
                "defect_windows_triggered": int(np.sum(np.array(tr["p_defect"]) >= 0.65)),
                "total_windows": len(tr["p_defect"]),
                "mean_mse": round(float(np.mean(tr["mses"])), 6),
            }
            for tr in traces
        ],
        "annotated_defect_video": str(annot_out),
        "defect_session_metrics": session_metrics,
        "plot_path": str(plot_path),
    }
    report_path = OUT_DIR / "nn_v4_video_test_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\n[NN Test] Saved report: {report_path}")
    print(f"[NN Test] Saved plot:   {plot_path}")
    print(f"[NN Test] Saved video:  {annot_out}")


if __name__ == "__main__":
    main()
