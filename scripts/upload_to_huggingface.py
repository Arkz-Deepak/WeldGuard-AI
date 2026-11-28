"""
WeldGuard-AI: Upload Camera-Conditioned ConvLSTM v4 Checkpoint & Reports to HuggingFace Hub.
Usage:
  HF_TOKEN=hf_xxx .venv/bin/python scripts/upload_to_huggingface.py --repo-id <username>/weldguard-convlstm-v4
"""

import argparse
from pathlib import Path
from huggingface_hub import HfApi, get_token

ROOT_DIR = Path(__file__).resolve().parent.parent


def main():
    parser = argparse.ArgumentParser(description="Upload WeldGuard-AI v4 weights to HuggingFace Hub")
    parser.add_argument("--repo-id", type=str, default="Arkz-Deepak/weldguard-convlstm-v4", help="HuggingFace model repo ID")
    parser.add_argument("--token", type=str, default=None, help="HuggingFace write token (or set HF_TOKEN env / hf auth login)")
    args = parser.parse_args()

    token = args.token or get_token()
    if not token:
        raise RuntimeError(
            "No HuggingFace token found. Set HF_TOKEN=<your_write_token> or run `.venv/bin/hf auth login` first."
        )

    api = HfApi(token=token)
    api.create_repo(repo_id=args.repo_id, repo_type="model", exist_ok=True)

    files_to_upload = [
        (ROOT_DIR / "models" / "convlstm_weldguard_v4_kaggle.pth", "convlstm_weldguard_v4_kaggle.pth"),
        (ROOT_DIR / "output" / "kaggle_v4_run" / "training_report_v4.json", "training_report_v4.json"),
        (ROOT_DIR / "output" / "kaggle_v4_run" / "eval_report_v4.json", "eval_report_v4.json"),
        (ROOT_DIR / "output" / "kaggle_v4_run" / "training_loss_curve_v4.png", "training_loss_curve_v4.png"),
        (ROOT_DIR / "output" / "kaggle_v4_run" / "eval_curves_v4.png", "eval_curves_v4.png"),
    ]

    for local_p, remote_p in files_to_upload:
        if local_p.exists():
            print(f"[HF] Uploading {local_p.name} -> {args.repo_id}/{remote_p}...")
            api.upload_file(
                path_or_fileobj=str(local_p),
                path_in_repo=remote_p,
                repo_id=args.repo_id,
                repo_type="model",
            )

    print(f"[HF] Upload complete: https://huggingface.co/{args.repo_id}")


if __name__ == "__main__":
    main()
