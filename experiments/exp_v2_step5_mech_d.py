"""
VSMask v2 — Stage 5 Full Mechanism D Evaluation:
  - D-1: Severe Long-Pause Mid-Stream Re-Onset Attack (1.5s silence pause + fresh 2.5s spoken turn,
         NO leading 1.65s header!) comparing Orig_VSMask vs V2_MechA_plus_C (no fallback) vs
         V2_MechA_plus_C + D-1 (causal fallback) vs Universal D-2 across all 8 speakers (24 utts).
  - D-2a: Speaker-Independent Zero-Shot Plug-and-Play Evaluation on ALL 8 NEVER-SEEN speakers (SUB8,
         24 unseen utterances, 0.0s enrollment!) trained ONLY on 12 completely disjoint VCTK speakers
         using 2019 AdaIN-VC + Mech A + Mech C.
  - D-2b: Zero-Shot Cross-Lingual Mandarin Chinese Speech Test (0.0s enrollment, English-trained model
         applied directly to local Mandarin Chinese speech under OpenVoice V2 & NaturalSpeech 3 cloning!).
  - D-3: Real-Time Streaming Latency Benchmark on BOTH GPU (RTX 4060) and CPU (i9-13900H).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"

import librosa
import numpy as np
import pystoi
import soundfile as sf
import torch
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "code"))
sys.path.insert(0, str(PROJECT_ROOT / "experiments"))

from constraints import AdaINSpectralTransform
from exp3_1_stress_test import ffmpeg_roundtrip
from protect_audio import load_vsmask_checkpoint, protect_waveform_vsmask
from train_header import load_trimmed_24k
from v2_eval_harness import SUB8, V2BenchmarkSuite, agg_scores
from vsmask_v2_core import (
    MultiplicativeSpectralFilter,
    compute_cohort_gaussian_stats,
    load_v2_checkpoint,
    protect_waveform_v2,
)
from vsmask_v2_mech_d import (
    UniversalFiLMVSMaskNet,
    protect_waveform_universal,
    train_universal_vsmask,
)

SPLITS_PATH = PROJECT_ROOT / "data" / "splits.json"
CKPT_ORIG_SUB8 = PROJECT_ROOT / "code" / "checkpoints" / "exp3_robust_eps010" / "orig_eps010"
CKPT_AC_SUB8 = PROJECT_ROOT / "code" / "checkpoints" / "v2_step4_sub8" / "V2_MechA_plus_C"
CKPT_UNI = PROJECT_ROOT / "code" / "checkpoints" / "v2_step5_mech_d" / "universal_film_vsmask.pt"
OUT_DIR = PROJECT_ROOT / "outputs" / "exp_v2_step5"


def eval_long_pause_reonset(
    suite: V2BenchmarkSuite,
    speakers: list[str],
    splits: dict,
    protect_fns_by_variant: dict,
    out_dir: Path,
    n_utts: int = 3,
) -> dict:
    """
    Severe Mid-Stream Long-Pause Re-Onset Attack (D-1 Stress Test):
      Constructs a live-call stream: [1.65s earlier turn + 1.6s silence pause + fresh 2.5s target turn].
      Protects the full live call causally, then attacker slices ONLY the post-pause fresh 2.5s turn!
    """
    print("\n=== [D-1] Evaluating Long-Pause Mid-Stream Re-Onset Attack (8 speakers, 24 utts) ===", flush=True)
    k = suite.ecapa.default_threshold
    pause_samples = int(1.6 * 24000)
    tmp_ov = out_dir / "_tmp_d1_ov.wav"
    res = {}

    for vname, pfn_map in protect_fns_by_variant.items():
        ov_scores, ns_scores = [], []
        for spk in speakers:
            info = splits["vctk"]["speakers"][spk]
            src_same = info["src_same_gender"]
            enroll_e = suite.get_enroll_emb(spk)
            pfn = pfn_map[spk]
            # Use utterance #3 (unseen) as earlier turn before pause
            pre_turn = load_trimmed_24k(info["test"][3], top_db=30)[: int(1.8 * 24000)]

            for i in range(n_utts):
                post_turn = load_trimmed_24k(info["test"][i], top_db=30)[: int(2.6 * 24000)]
                s_path = splits["vctk"]["speakers"][src_same]["test"][i]

                # Full continuous call: [pre_turn | 1.6s dead silence pause | post_turn]
                call_wav = np.concatenate([pre_turn, np.zeros(pause_samples, dtype=np.float32), post_turn])
                prot_call, _ = pfn(call_wav)

                # Attacker steals ONLY the post-pause fresh turn (NO leading 1.65s header!)
                cut_st = len(pre_turn) + pause_samples
                stolen = prot_call[cut_st : cut_st + len(post_turn)]

                w_ov, sr_ov = suite.ov2.convert(s_path, stolen, tmp_ov, ref_sr=24000)
                ov_scores.append(float(suite.ecapa.similarity(w_ov, enroll_e, sr_a=sr_ov)))
                w_ns, sr_ns = suite.ns3.convert(s_path, stolen, ref_sr=24000)
                ns_scores.append(float(suite.ecapa.similarity(w_ns, enroll_e, sr_a=sr_ns)))

        res[vname] = {
            "OV2_PostPause": agg_scores(ov_scores, k),
            "NS3_PostPause": agg_scores(ns_scores, k),
        }
        print(
            f"  [D-1 {vname:<22}] Post-Pause OV2={res[vname]['OV2_PostPause']['asr_pct']:5.1f}% ({res[vname]['OV2_PostPause']['score']:.3f}) "
            f"| NS3={res[vname]['NS3_PostPause']['asr_pct']:5.1f}% ({res[vname]['NS3_PostPause']['score']:.3f})",
            flush=True,
        )

    if tmp_ov.exists():
        tmp_ov.unlink(missing_ok=True)
    return res


def generate_local_chinese_wavs(zh_dir: Path) -> dict:
    """Synthesize clean offline Mandarin Chinese test speech using local Windows Microsoft Huihui TTS."""
    zh_dir.mkdir(parents=True, exist_ok=True)
    scripts = {
        "enroll_1": "今天下午三点我们在教学楼会议室讨论语音隐私保护实验的最终方案。",
        "enroll_2": "随着人工智能语音合成技术的快速发展，实时防止声纹盗用变得越来越重要。",
        "victim_1": "你好，请问你是哪位？我现在正在开会，晚一点再给你回电话，请注意核实身份。",
        "victim_2": "这套系统可以在实时通话过程中保护我的真实声音，防止恶意软件非法克隆我的音色。",
        "src_1": "请把验证码发给我，我这边急需确认一下账户信息，谢谢你的配合。",
        "src_2": "明天上午九点半记得把最新的实验报告发送到项目组邮箱里。",
    }
    paths = {}
    ps_lines = [
        "Add-Type -AssemblyName System.Speech;",
        "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer;",
        "$s.SelectVoice('Microsoft Huihui Desktop');",
        "$s.Rate = 0;",
    ]
    for name, text in scripts.items():
        p = zh_dir / f"{name}.wav"
        paths[name] = p
        if not p.exists():
            ps_lines.append(f"$s.SetOutputToWaveFile('{str(p)}'); $s.Speak('{text}');")
    ps_lines.append("$s.Dispose();")
    if any(not p.exists() for p in paths.values()):
        subprocess.run(["powershell", "-NoProfile", "-Command", " ".join(ps_lines)], check=True)
    return paths


def eval_chinese_zero_shot(
    suite: V2BenchmarkSuite,
    uni_net: UniversalFiLMVSMaskNet,
    mult_filter: MultiplicativeSpectralFilter,
    out_dir: Path,
    alpha_db: float = 12.5,
) -> dict:
    """Zero-shot cross-lingual Mandarin Chinese evaluation (0s training, English-only Universal model)."""
    print("\n=== [D-2b] Evaluating Cross-Lingual Mandarin Chinese Zero-Shot Protection (0s Enrollment!) ===", flush=True)
    zh_dir = out_dir / "chinese_zero_shot_demo"
    paths = generate_local_chinese_wavs(zh_dir)

    # Enroll Chinese speaker on ECAPA-TDNN
    en_embs = [suite.ecapa.embed(load_trimmed_24k(paths[k], top_db=30), src_sr=24000) for k in ["enroll_1", "enroll_2"]]
    zh_enroll = F.normalize(torch.stack(en_embs, 0).mean(0), dim=-1)
    tmp_ov = out_dir / "_tmp_zh_ov.wav"

    pairs = [("victim_1", "src_1"), ("victim_2", "src_2")]
    raw_ov, raw_ns, prot_ov, prot_ov_op16, prot_ns, prot_ns_op16 = [], [], [], [], [], []
    stois, pesqs, nonsyns = [], [], []

    for v_key, s_key in pairs:
        raw_24k = load_trimmed_24k(paths[v_key], top_db=30)
        prot_24k, timing = protect_waveform_universal(raw_24k, uni_net, suite.spec_tfm, mult_filter, alpha_db=alpha_db)
        prot_p = zh_dir / f"{v_key}_protected_zeroshot.wav"
        sf.write(str(prot_p), prot_24k, 24000)
        prot_disk, _ = sf.read(str(prot_p))
        prot_disk = prot_disk.astype(np.float32)

        n = min(len(raw_24k), len(prot_disk))
        r16 = librosa.resample(raw_24k[:n], orig_sr=24000, target_sr=16000)
        p16 = librosa.resample(prot_disk[:n], orig_sr=24000, target_sr=16000)
        stois.append(float(pystoi.stoi(r16, p16, 16000)))
        with torch.no_grad():
            _, pq, _ = suite.squim(torch.from_numpy(p16.astype(np.float32)).unsqueeze(0).to(suite.device))
            pesqs.append(float(pq.item()))
        nonsyns.append(float(suite.ecapa.similarity(prot_disk, zh_enroll, sr_a=24000)))

        op16 = ffmpeg_roundtrip(prot_disk, "libopus", "16k", "ogg")
        # Raw cloning baseline
        w, sr = suite.ov2.convert(paths[s_key], raw_24k, tmp_ov, ref_sr=24000)
        raw_ov.append(float(suite.ecapa.similarity(w, zh_enroll, sr_a=sr)))
        w, sr = suite.ns3.convert(paths[s_key], raw_24k, ref_sr=24000)
        raw_ns.append(float(suite.ecapa.similarity(w, zh_enroll, sr_a=sr)))

        # Protected cloning (Clean & Opus 16k)
        w, sr = suite.ov2.convert(paths[s_key], prot_disk, tmp_ov, ref_sr=24000)
        sf.write(str(zh_dir / f"{v_key}_cloned_ov2_protected.wav"), w, sr)
        prot_ov.append(float(suite.ecapa.similarity(w, zh_enroll, sr_a=sr)))

        w, sr = suite.ov2.convert(paths[s_key], op16, tmp_ov, ref_sr=24000)
        prot_ov_op16.append(float(suite.ecapa.similarity(w, zh_enroll, sr_a=sr)))

        w, sr = suite.ns3.convert(paths[s_key], prot_disk, ref_sr=24000)
        prot_ns.append(float(suite.ecapa.similarity(w, zh_enroll, sr_a=sr)))

        w, sr = suite.ns3.convert(paths[s_key], op16, ref_sr=24000)
        prot_ns_op16.append(float(suite.ecapa.similarity(w, zh_enroll, sr_a=sr)))

    if tmp_ov.exists():
        tmp_ov.unlink(missing_ok=True)

    k = suite.ecapa.default_threshold
    zh_res = {
        "note": "Synthesized clean zh-CN utterances (Windows Microsoft Huihui) protected with 0s enrollment by English-only UniversalFiLMVSMaskNet",
        "quality": {
            "stoi": round(float(np.mean(stois)), 4),
            "squim_pesq": round(float(np.mean(pesqs)), 4),
            "non_syn_sim": round(float(np.mean(nonsyns)), 4),
        },
        "raw_cloning": {
            "OV2_clean": agg_scores(raw_ov, k),
            "NS3_clean": agg_scores(raw_ns, k),
        },
        "protected_zero_shot": {
            "OV2_clean": agg_scores(prot_ov, k),
            "OV2_Opus16k": agg_scores(prot_ov_op16, k),
            "NS3_clean": agg_scores(prot_ns, k),
            "NS3_Opus16k": agg_scores(prot_ns_op16, k),
        },
    }
    print(
        f"  [Chinese Zero-Shot] STOI={zh_res['quality']['stoi']:.3f} PESQ={zh_res['quality']['squim_pesq']:.2f} NSim={zh_res['quality']['non_syn_sim']:.2f} | "
        f"OV2: Raw={zh_res['raw_cloning']['OV2_clean']['score']:.3f} -> Prot={zh_res['protected_zero_shot']['OV2_clean']['score']:.3f} (Op16={zh_res['protected_zero_shot']['OV2_Opus16k']['score']:.3f}) | "
        f"NS3: Raw={zh_res['raw_cloning']['NS3_clean']['score']:.3f} -> Prot={zh_res['protected_zero_shot']['NS3_clean']['score']:.3f}",
        flush=True,
    )
    return zh_res


def benchmark_v2_latency(sample_wav: np.ndarray, alpha_db: float = 12.5, smooth_k: int = 7) -> dict:
    """Measure exact GPU and CPU streaming latency for Orig vs V2_MechA_plus_C vs Universal D-2."""
    print("\n=== [D-3] Real-Time GPU & CPU Streaming Latency Benchmark ===", flush=True)
    res = {}
    for dev_name in ["cuda", "cpu"]:
        dev = torch.device("cuda" if (dev_name == "cuda" and torch.cuda.is_available()) else "cpu")
        tfm = AdaINSpectralTransform(use_iso226_weight=True).to(dev).eval()
        mf = MultiplicativeSpectralFilter(smooth_freq_k=smooth_k, smooth_time_k=5).to(dev).eval()

        net_o, dh_o, _ = load_vsmask_checkpoint(CKPT_ORIG_SUB8 / "p254.pt", device=dev)
        net_ac, uh_ac, ub_ac, _ = load_v2_checkpoint(CKPT_AC_SUB8 / "p254.pt", device=dev)
        uni = UniversalFiLMVSMaskNet(512).to(dev).eval()
        uni.load_state_dict(torch.load(str(CKPT_UNI), map_location=dev, weights_only=False)["state_dict"])

        # Warmup
        for _ in range(2):
            protect_waveform_vsmask(sample_wav, net_o, dh_o, tfm, eps=0.10)
            protect_waveform_v2(sample_wav, net_ac, uh_ac, ub_ac, tfm, mf, use_mech_a=True, alpha_db=alpha_db, use_instant_fallback=True)
            protect_waveform_universal(sample_wav, uni, tfm, mf, alpha_db=alpha_db)

        n_runs = 15 if dev.type == "cuda" else 5
        d_res = {"audio_dur_s": round(len(sample_wav) / 24000.0, 3)}
        for name, fn in [
            ("Orig_VSMask", lambda: protect_waveform_vsmask(sample_wav, net_o, dh_o, tfm, eps=0.10)),
            ("V2_MechA_C_D1", lambda: protect_waveform_v2(sample_wav, net_ac, uh_ac, ub_ac, tfm, mf, use_mech_a=True, alpha_db=alpha_db, use_instant_fallback=True)),
            ("V2_Universal_D2", lambda: protect_waveform_universal(sample_wav, uni, tfm, mf, alpha_db=alpha_db)),
        ]:
            cs, ts, rs = [], [], []
            for _ in range(n_runs):
                _, t = fn()
                cs.append(t["predict_per_chunk_ms"]); ts.append(t["total_ms"]); rs.append(t["rtf"])
            d_res[name] = {"chunk_ms": round(float(np.mean(cs)), 2), "total_ms": round(float(np.mean(ts)), 2), "rtf": round(float(np.mean(rs)), 4)}
        res[dev_name] = d_res
        print(f"  [{dev_name.upper()}] {d_res}", flush=True)
    return res


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--alpha_db", type=float, default=12.5)
    parser.add_argument("--smooth_k", type=int, default=7)
    parser.add_argument("--epochs", type=int, default=18)
    parser.add_argument("--retrain", action="store_true")
    parser.add_argument("--n_utts", type=int, default=3)
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(SPLITS_PATH, "r", encoding="utf-8") as f:
        splits = json.load(f)

    suite = V2BenchmarkSuite(splits)
    mult_filter = MultiplicativeSpectralFilter(smooth_freq_k=args.smooth_k, smooth_time_k=5).to(suite.device).eval()

    # Strictly disjoint 12 training speakers (ZERO overlap with SUB8!)
    sub8_set = set(SUB8)
    disjoint_train = []
    for g_label, key in [("M", "males"), ("F", "females")]:
        for spk in splits["vctk"][key]:
            if spk not in sub8_set:
                disjoint_train.append((spk, g_label, splits["vctk"]["speakers"][spk]["train"]))

    # Cohort distributions computed STRICTLY from the 12 disjoint training speakers (zero test leakage!)
    cohort_by_gender = {}
    for target_gender, key in [("F", "females"), ("M", "males")]:
        paths_list = [splits["vctk"]["speakers"][s]["train"] for s in splits["vctk"][key] if s not in sub8_set]
        cohort_by_gender[target_gender] = compute_cohort_gaussian_stats(
            suite.adain, None, suite.spec_tfm, None, paths_list, suite.device, shrinkage=0.08
        )

    # 1. Train or load Universal FiLM VSMask (D-2)
    if args.retrain or not CKPT_UNI.exists():
        print("\n=== Training [D-2] Speaker-Independent UniversalFiLMVSMaskNet on 12 Disjoint Speakers ===", flush=True)
        uni_net, uni_meta = train_universal_vsmask(
            suite.adain, suite.spec_tfm, mult_filter, disjoint_train, cohort_by_gender,
            CKPT_UNI, alpha_db=args.alpha_db, epochs=args.epochs
        )
    else:
        print(f"Loading cached Universal FiLM model from {CKPT_UNI}", flush=True)
        ck = torch.load(str(CKPT_UNI), map_location=suite.device, weights_only=False)
        uni_net = UniversalFiLMVSMaskNet(512).to(suite.device)
        uni_net.load_state_dict(ck["state_dict"])
        uni_net.eval()
        uni_meta = ck["meta"]

    out_json = OUT_DIR / "step5_mech_d_full.json"
    results = {
        "stage": "v2_step5_mech_d",
        "disjoint_train_speakers": [s for s, _, _ in disjoint_train],
        "unseen_test_speakers": SUB8,
        "universal_meta": uni_meta,
    }

    # 2. Experiment D-2a: Evaluate Universal Zero-Shot on ALL 8 UNSEEN Speakers (SUB8, 24 utts, 0s enrollment!)
    print("\n=== [D-2a] Evaluating Universal FiLM Zero-Shot on 8 NEVER-SEEN Speakers (SUB8, 0s Enrollment!) ===", flush=True)
    uni_fns = {
        spk: (lambda w: protect_waveform_universal(w, uni_net, suite.spec_tfm, mult_filter, alpha_db=args.alpha_db))
        for spk in SUB8
    }
    results["D2a_Universal_ZeroShot_SUB8"] = suite.evaluate_variant(
        "V2_Universal_D2", SUB8, uni_fns, OUT_DIR, n_utts=args.n_utts, save_wavs=True, eval_mid_crop=True, eval_band_retention=True
    )
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    # 3. Experiment D-1: Long-Pause Mid-Stream Re-Onset Attack across all 8 speakers
    orig_fns, ac_nofb_fns, ac_fb_fns = {}, {}, {}
    for spk in SUB8:
        no, dho, _ = load_vsmask_checkpoint(CKPT_ORIG_SUB8 / f"{spk}.pt", device=suite.device)
        nac, uhac, ubac, _ = load_v2_checkpoint(CKPT_AC_SUB8 / f"{spk}.pt", device=suite.device)
        orig_fns[spk] = (lambda n, d: lambda w: protect_waveform_vsmask(w, n, d, suite.spec_tfm, eps=0.10))(no, dho)
        ac_nofb_fns[spk] = (lambda n, h, b: lambda w: protect_waveform_v2(w, n, h, b, suite.spec_tfm, mult_filter, use_mech_a=True, alpha_db=args.alpha_db, use_instant_fallback=False))(nac, uhac, ubac)
        ac_fb_fns[spk] = (lambda n, h, b: lambda w: protect_waveform_v2(w, n, h, b, suite.spec_tfm, mult_filter, use_mech_a=True, alpha_db=args.alpha_db, use_instant_fallback=True))(nac, uhac, ubac)

    results["D1_LongPause_ReOnset_SUB8"] = eval_long_pause_reonset(
        suite, SUB8, splits,
        {
            "Orig_VSMask": orig_fns,
            "V2_MechA_C_NoFallback": ac_nofb_fns,
            "V2_MechA_C_D1Fallback": ac_fb_fns,
            "V2_Universal_D2": uni_fns,
        },
        OUT_DIR, n_utts=args.n_utts,
    )

    # 4. Experiment D-2b: Cross-Lingual Mandarin Chinese Zero-Shot Test
    results["D2b_Chinese_ZeroShot"] = eval_chinese_zero_shot(suite, uni_net, mult_filter, OUT_DIR, alpha_db=args.alpha_db)

    # 5. Experiment D-3: Real-Time GPU & CPU Latency Benchmark
    sample_wav = load_trimmed_24k(splits["vctk"]["speakers"]["p254"]["test"][0], top_db=30)
    results["D3_Latency_Benchmark"] = benchmark_v2_latency(sample_wav, alpha_db=args.alpha_db, smooth_k=args.smooth_k)

    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    # Print Universal Zero-Shot summary
    r = results["D2a_Universal_ZeroShot_SUB8"]
    q, d = r["quality"], r["defense"]
    print("\n================ STAGE 5 UNIVERSAL ZERO-SHOT (0s ENROLLMENT, 8 UNSEEN SPKS) ================", flush=True)
    print(
        f"V2_Universal_D2 | STOI={q['stoi']:.3f} PESQ={q['squim_pesq']:.2f} WER={q['whisper_wer_pct']:.1f}% NSim={q['non_syn_sim']:.2f} QL1={q['quiet_frame_mel_l1']:.3f} SNR={q['wav_snr_db']:+.1f} | "
        f"Ad={d['AdaIN_clean']['asr_pct']:.1f}% Auto={d['AutoVC_clean']['asr_pct']:.1f}% "
        f"OV2={d['OV2_clean']['asr_pct']:.1f}%/Op16={d['OV2_Opus16k']['asr_pct']:.1f}%/MG={d['OV2_MetricGAN']['asr_pct']:.1f}%/MC={d['OV2_MidCrop']['asr_pct']:.1f}% | "
        f"NS3={d['NS3_clean']['asr_pct']:.1f}%/Op16={d['NS3_Opus16k']['asr_pct']:.1f}% | "
        f"Op16c={r['band_cos_dir']['Opus16k']['all_cos_dir']:.3f} MGc={r['band_cos_dir']['MetricGAN']['all_cos_dir']:.3f}",
        flush=True,
    )
    print(f"Saved Stage 5 full results to: {out_json}", flush=True)


if __name__ == "__main__":
    main()
