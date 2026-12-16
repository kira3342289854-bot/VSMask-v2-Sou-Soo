"""
Prepare a minimal, 100% self-contained deployment archive for Huawei Cloud ECS.

Packages ONLY inference-essential files (zero raw datasets, zero HuggingFace
internet downloads needed in mainland China!):
  - code/*.py (core protection & VSMask v2 modules)
  - frontend/ (FastAPI backend + offline single-page UI)
  - code/checkpoints/v2_step5_mech_d/universal_film_vsmask.pt (0-sec Universal D-2)
  - code/checkpoints/v2_step4_sub8/V2_MechA_plus_C/*.pt       (8-spk Mech A+C)
  - code/checkpoints/exp3_robust_eps010/orig_eps010/*.pt      (8-spk 2023 Orig baseline)
  - code/checkpoints/exp3_robust_eps010/robust_eps010/*.pt    (8-spk Robust v1 ref)
  - code/target_models/weights/ecapa_voxceleb/                (bundled offline ECAPA-TDNN)
  - code/target_models/weights/openvoice_v2/                  (bundled offline OpenVoice V2)
  - code/openvoice/                                           (bundled OpenVoice python pkg, zero GitHub clone!)
  - outputs/figures/*.png + outputs/v2_listening_demo/ + summary JSONs
  - deploy/ (setup script, requirements, Dockerfile)

Usage:
  python 02_VSMask/deploy/prepare_cloud_bundle.py
  # Produces: 02_VSMask/deploy/vsmask_v2_cloud_bundle.tar.gz
"""

from __future__ import annotations

import os
import shutil
import tarfile
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"

DEPLOY_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = DEPLOY_DIR.parent
WORKSPACE_ROOT = PROJECT_ROOT.parent
OUT_TAR = DEPLOY_DIR / "vsmask_v2_cloud_bundle.tar.gz"


def add_path(tf: tarfile.TarFile, src: Path, arc_rel: str, exclude_exts=(".pyc",), exclude_dirs=("__pycache__", "sessions")):
    if not src.exists():
        print(f"  [SKIP missing] {src}")
        return
    if src.is_file():
        tf.add(str(src), arcname=arc_rel)
        return
    for root, dirs, files in os.walk(src):
        dirs[:] = [d for d in dirs if d not in exclude_dirs]
        for fn in files:
            if any(fn.endswith(ext) for ext in exclude_exts):
                continue
            fp = Path(root) / fn
            rel = fp.relative_to(src)
            tf.add(str(fp), arcname=str(Path(arc_rel) / rel).replace("\\", "/"))


def main():
    print(f"Building Huawei Cloud offline deployment bundle -> {OUT_TAR}", flush=True)
    if OUT_TAR.exists():
        OUT_TAR.unlink()

    with tarfile.open(OUT_TAR, "w:gz", compresslevel=1) as tf:
        # 1. Core Python code (inference modules only)
        for py in [
            "constraints.py", "predictive_net.py", "protect_audio.py", "robust_vsmask.py",
            "train_header.py", "train_predictive.py", "vsmask_v2_core.py", "vsmask_v2_mech_d.py",
        ]:
            add_path(tf, PROJECT_ROOT / "code" / py, f"code/{py}")

        # 2. Frontend & Deploy scripts
        add_path(tf, PROJECT_ROOT / "frontend", "frontend")
        for f in ["requirements_cloud_cpu.txt", "setup_huawei_ecs.sh", "Dockerfile", "docker-compose.yml", "DEPLOY_GUIDE.md"]:
            add_path(tf, DEPLOY_DIR / f, f"deploy/{f}")

        # 3. Self-trained VSMask + VSMask v2 Checkpoints (SUB8 + Universal D-2)
        add_path(tf, PROJECT_ROOT / "code" / "checkpoints" / "v2_step5_mech_d" / "universal_film_vsmask.pt",
                 "code/checkpoints/v2_step5_mech_d/universal_film_vsmask.pt")
        add_path(tf, PROJECT_ROOT / "code" / "checkpoints" / "v2_step4_sub8" / "V2_MechA_plus_C",
                 "code/checkpoints/v2_step4_sub8/V2_MechA_plus_C")
        add_path(tf, PROJECT_ROOT / "code" / "checkpoints" / "exp3_robust_eps010" / "orig_eps010",
                 "code/checkpoints/exp3_robust_eps010/orig_eps010")
        add_path(tf, PROJECT_ROOT / "code" / "checkpoints" / "exp3_robust_eps010" / "full",
                 "code/checkpoints/exp3_robust_eps010/full")

        # 4. Figures, Curated Listening Demo, & Summary JSONs
        add_path(tf, PROJECT_ROOT / "outputs" / "figures", "outputs/figures")
        add_path(tf, PROJECT_ROOT / "outputs" / "v2_listening_demo", "outputs/v2_listening_demo")
        for j_rel in [
            "outputs/exp2_main/exp2_table1_ablation_waveguard.json",
            "outputs/exp_v2_diag/step1_teacher_vs_mechanism_diag4.json",
            "outputs/exp_v2_core/step3_abl_diag4_bal.json",
            "outputs/exp_v2_step4/step4_mech_c_sub8.json",
            "outputs/exp_v2_step5/step5_mech_d_full.json",
        ]:
            add_path(tf, PROJECT_ROOT / j_rel, j_rel)

        # 5. Bundle ECAPA-TDNN weights offline (zero HuggingFace network needed on ECS!)
        ecapa_src = WORKSPACE_ROOT / "01_DP-VOXLET" / "data" / "pretrained_asv" / "ecapa_voxceleb"
        if not ecapa_src.exists():
            ecapa_src = PROJECT_ROOT / "code" / "target_models" / "weights" / "ecapa_voxceleb"
        add_path(tf, ecapa_src, "code/target_models/weights/ecapa_voxceleb")

        # 6. Bundle OpenVoice V2 converter weights offline from local HF cache
        try:
            from huggingface_hub import hf_hub_download
            ov_cfg = Path(hf_hub_download("myshell-ai/OpenVoiceV2", "converter/config.json", local_files_only=True))
            ov_ckpt = Path(hf_hub_download("myshell-ai/OpenVoiceV2", "converter/checkpoint.pth", local_files_only=True))
            add_path(tf, ov_cfg, "code/target_models/weights/openvoice_v2/config.json")
            add_path(tf, ov_ckpt, "code/target_models/weights/openvoice_v2/checkpoint.pth")
            print(f"  [OK] Bundled OpenVoice V2 weights from local HF cache")
        except Exception as e:
            print(f"  [WARN] Could not bundle OpenVoice V2 weights: {e}")

        # 7. Bundle pure-Python openvoice package directly into code/openvoice (zero GitHub clone on ECS!)
        try:
            import openvoice
            ov_pkg_dir = Path(openvoice.__file__).resolve().parent
            add_path(tf, ov_pkg_dir, "code/openvoice")
            print(f"  [OK] Bundled openvoice python package from {ov_pkg_dir}")
        except Exception as e:
            print(f"  [WARN] Could not bundle openvoice package: {e}")

    size_mb = OUT_TAR.stat().st_size / (1024 * 1024)
    print(f"\nDONE! Cloud bundle created: {OUT_TAR} ({size_mb:.1f} MB)")


if __name__ == "__main__":
    main()
