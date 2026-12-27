"""
One-command downloader & verifier for VSMask & VSMask v2 model weights.

Downloads pre-packaged self-trained checkpoints and target VC/ASV model weights
from GitHub Releases (`v1.0-weights`), with automatic mainland China proxy fallback
and skip-if-present verification so TAs can run the project immediately after `git clone`.

Usage:
  # 1. Recommended default: download runtime + V2 evaluation weights (Web UI, CLI, smoke tests, V2 evals)
  python deploy/download_weights.py

  # 2. Download ALL weights including legacy 2018-2019 AutoVC & SV2TTS reproduction targets
  python deploy/download_weights.py --all

  # 3. Force mainland China GitHub Release mirror acceleration
  python deploy/download_weights.py --china-mirror
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RELEASE_BASE = "https://github.com/kira3342289854-bot/VSMask-v2-Sou-Soo/releases/download/v1.0-weights"

CHINA_PROXIES = [
    "https://ghfast.top/",
    "https://gh-proxy.com/",
]

PACKAGES = [
    {
        "name": "vsmask_v2_self_trained_core.tar.gz",
        "required_by_default": True,
        "desc": "自研核心权重（0秒在线 FiLM v1/v2 + 8说话人 VSMask v2 机制 A+C）",
        "markers": [
            "code/checkpoints/v2_step5_mech_d/universal_film_vsmask.pt",
            "code/checkpoints/v2_step4_sub8/V2_MechA_plus_C/p275.pt",
        ],
    },
    {
        "name": "vsmask_baselines_and_ablations.tar.gz",
        "required_by_default": True,
        "desc": "对比基线与消融权重（2023 原版 VSMask + Robust v1 + 仅机制 A）",
        "markers": [
            "code/checkpoints/exp3_robust_eps010/orig_eps010/p275.pt",
            "code/checkpoints/exp3_robust_eps010/full/p275.pt",
        ],
    },
    {
        "name": "vsmask_web_and_eval_backbones.tar.gz",
        "required_by_default": True,
        "desc": "Web 实时攻防与评测骨干权重（ECAPA-TDNN + OpenVoice V2 + AdaIN-VC + MetricGAN+）",
        "markers": [
            "code/target_models/weights/ecapa_voxceleb/embedding_model.ckpt",
            "code/target_models/weights/openvoice_v2/checkpoint.pth",
            "code/target_models/weights/adain_vc/vctk_model.ckpt",
        ],
    },
    {
        "name": "vsmask_legacy_vc_backbones.tar.gz",
        "required_by_default": False,
        "desc": "早期跨模型复现权重（AutoVC + SV2TTS，仅重跑原论文 Table 2 跨模型矩阵需要）",
        "markers": [
            "code/target_models/weights/autovc/checkpoint_noopt.pth",
            "code/target_models/weights/sv2tts/synthesizer.pt",
        ],
    },
]


def is_package_present(markers: list[str]) -> bool:
    return all((PROJECT_ROOT / m).exists() for m in markers)


def candidate_urls(asset_name: str, china_mirror: bool) -> list[str]:
    raw_url = f"{RELEASE_BASE}/{asset_name}"
    mirrored = [f"{p}{raw_url}" for p in CHINA_PROXIES]
    return (mirrored + [raw_url]) if china_mirror else ([raw_url] + mirrored)


def download_file_with_fallback(urls: list[str], dest: Path) -> None:
    last_err = None
    for url in urls:
        try:
            print(f"  -> 正在下载: {url}", flush=True)
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (VSMask-Weight-Downloader)"})
            with urllib.request.urlopen(req, timeout=120) as resp, open(dest, "wb") as out:
                total = int(resp.headers.get("Content-Length", "0") or "0")
                downloaded = 0
                last_pct = -10
                while True:
                    chunk = resp.read(4 * 1024 * 1024)
                    if not chunk:
                        break
                    out.write(chunk)
                    downloaded += len(chunk)
                    if total > 0:
                        pct = int(downloaded * 100 / total)
                        if pct >= last_pct + 20:
                            last_pct = pct
                            print(f"     进度: {pct}% ({downloaded / 1024**2:.1f} / {total / 1024**2:.1f} MB)", flush=True)
            if dest.stat().st_size > 1024 * 100:
                return
        except Exception as e:
            last_err = e
            print(f"  [切换备用源] 当前源连接失败: {e}", flush=True)
    raise RuntimeError(f"所有下载源均失败，请检查网络连接或直接从 GitHub Releases 手动下载解压至项目根目录: {last_err}")


def extract_tar_to_root(tar_path: Path, root: Path) -> None:
    print(f"  -> 正在解压 {tar_path.name} 至 {root} ...", flush=True)
    with tarfile.open(tar_path, "r:gz") as tf:
        tf.extractall(path=str(root))


def main() -> None:
    parser = argparse.ArgumentParser(description="一键下载与校验 VSMask & VSMask v2 模型权重")
    parser.add_argument("--all", action="store_true", help="同时下载早期 AutoVC / SV2TTS 复现权重包")
    parser.add_argument("--china-mirror", action="store_true", help="优先使用国内 GitHub Release 加速代理")
    parser.add_argument("--force", action="store_true", help="强制重新下载并覆盖本地已有权重")
    args = parser.parse_args()

    selected = [p for p in PACKAGES if p["required_by_default"] or args.all]
    print("=" * 72)
    print(f"[VSMask Weight Manager] 目标目录: {PROJECT_ROOT}")
    print("=" * 72)

    for idx, pkg in enumerate(selected, 1):
        name = pkg["name"]
        print(f"\n[{idx}/{len(selected)}] {name} — {pkg['desc']}")
        if not args.force and is_package_present(pkg["markers"]):
            print("  [已就绪] 本地权重文件完整，跳过下载。")
            continue

        with tempfile.TemporaryDirectory() as td:
            tar_p = Path(td) / name
            download_file_with_fallback(candidate_urls(name, args.china_mirror), tar_p)
            extract_tar_to_root(tar_p, PROJECT_ROOT)

        if not is_package_present(pkg["markers"]):
            raise RuntimeError(f"解压后未找到预期权重文件，请核查: {pkg['markers']}")
        print("  [校验通过] 权重部署完成！")

    print("\n" + "=" * 72)
    print("全部所需模型权重已准备就绪！现在可直接运行：")
    print("  1. 野生音频一键保护 CLI : python code/run_protect.py -i outputs/v2_listening_demo/audio/zh_victim_1.wav -o outputs/demo_out.wav")
    print("  2. 启动 Web 实时攻防前端: python frontend/app.py --host 0.0.0.0 --port 8000")
    print("  3. 全功能自动化冒烟测试 : python frontend/test_smoke.py")
    print("=" * 72)


if __name__ == "__main__":
    main()
