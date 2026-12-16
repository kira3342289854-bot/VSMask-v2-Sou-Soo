"""Automated GPU + Pure-CPU smoke test for VSMask v2 FastAPI Web Studio."""

import os
import sys
from pathlib import Path

FRONTEND_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = FRONTEND_DIR.parent
sys.path.insert(0, str(FRONTEND_DIR))

from fastapi.testclient import TestClient


def main():
    os.environ["VSMASK_DEVICE"] = "auto"
    import app as web_app

    client = TestClient(web_app.app)

    r = client.get("/")
    assert r.status_code == 200 and "VSMask v2" in r.text, f"index fail: {r.status_code}"

    h = client.get("/api/health").json()
    print(
        f"HEALTH: dev={h['device']} ({h['gpu_name']}) | ffmpeg={h['ffmpeg']} | uni={h['universal_ready']} | spks={len(h['speakers'])} | samples={len(h['samples'])}",
        flush=True,
    )
    assert h["status"] == "ok" and h["ffmpeg"] and h["universal_ready"]

    b = client.get("/api/benchmarks").json()
    print(f"BENCHMARKS: figures={len(b['figures'])} | step4={'step4' in b} | step5={'step5' in b} | demo={'demo_manifest' in b}", flush=True)
    assert len(b["figures"]) == 6

    sessions = {}
    for eng, sid in [
        ("v2_mech_ac", "p275_en"),
        ("orig_vsmask", "p275_en"),
        ("v2_universal", "zh_1"),
        ("robust_v1", "p275_en"),
    ]:
        resp = client.post(
            "/api/protect",
            data={"engine": eng, "speaker": "p275", "alpha_db": "12.5", "eps": "0.10", "channel": "opus16k", "sample_id": sid},
        )
        assert resp.status_code == 200, f"{eng} fail: {resp.text}"
        d = resp.json()
        sessions[eng] = d["session_id"]
        t, q = d["timing"], d["quality"]
        print(
            f"PROTECT [{eng:<12}] dev={d['device']} chunk={t['chunk_ms']}ms ({t['realtime_x']}xRT) "
            f"STOI={q['stoi']} PESQ={q['pesq_prot']} SNR={q['snr_db']}dB quietL1={q['quiet_mel_l1']}",
            flush=True,
        )
        assert client.get(d["urls"]["spectrogram_png"]).status_code == 200
        assert client.get(d["urls"]["protected_wav"]).status_code == 200

    # Wild file upload with 0-second Universal FiLM engine
    raw_wav = PROJECT_ROOT / "outputs" / "v2_listening_demo" / "audio" / "p266_prot_raw.wav"
    with open(raw_wav, "rb") as f:
        resp = client.post(
            "/api/protect",
            data={"engine": "v2_universal", "channel": "clean"},
            files={"file": ("wild_p266.wav", f, "audio/wav")},
        )
    assert resp.status_code == 200, f"upload fail: {resp.text}"
    print("UPLOAD_WILD [v2_universal]:", resp.json()["quality"], flush=True)

    # One-click 2024 OpenVoice V2 Attack Simulation on v2_mech_ac after Opus 16k
    atk = client.post("/api/simulate_attack", json={"session_id": sessions["v2_mech_ac"]})
    assert atk.status_code == 200, f"attack fail: {atk.text}"
    ad = atk.json()
    print(
        f"ATTACK_OV2_OP16 [v2_mech_ac]: raw={ad['raw_attack']['score']} -> prot={ad['protected_attack']['score']} "
        f"[{ad['protected_attack']['verdict']}] ({ad['elapsed_ms']}ms)",
        flush=True,
    )
    assert client.get(ad["protected_attack"]["wav_url"]).status_code == 200

    # Pure-CPU mode verification (Huawei Cloud ECS simulation)
    web_app.ENGINE = web_app.EngineManager("cpu")
    resp_cpu = client.post(
        "/api/protect",
        data={"engine": "v2_universal", "channel": "opus16k", "sample_id": "p275_en"},
    )
    assert resp_cpu.status_code == 200, f"cpu protect fail: {resp_cpu.text}"
    dc = resp_cpu.json()
    tc, qc = dc["timing"], dc["quality"]
    print(
        f"CPU_PROTECT [v2_universal]: dev={dc['device']} chunk={tc['chunk_ms']}ms ({tc['realtime_x']}xRT) PESQ={qc['pesq_prot']}",
        flush=True,
    )
    atk_cpu = client.post("/api/simulate_attack", json={"session_id": dc["session_id"]})
    assert atk_cpu.status_code == 200, f"cpu attack fail: {atk_cpu.text}"
    ac = atk_cpu.json()
    print(
        f"CPU_ATTACK_OV2 [v2_universal]: raw={ac['raw_attack']['score']} -> prot={ac['protected_attack']['score']} ({ac['elapsed_ms']}ms)",
        flush=True,
    )
    print("ALL WEB APP GPU & PURE-CPU TESTS PASSED 100%!", flush=True)


if __name__ == "__main__":
    main()
