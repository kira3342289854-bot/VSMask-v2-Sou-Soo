# Containerized CPU Deployment for Huawei Cloud ECS / SWR / CCE
FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    VSMASK_DEVICE=cpu \
    VSMASK_PORT=8000 \
    HF_HUB_OFFLINE=1 \
    OMP_NUM_THREADS=4

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg libsndfile1 curl fonts-noto-cjk \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY deploy/requirements_cloud_cpu.txt /app/deploy/requirements_cloud_cpu.txt
RUN pip install --no-cache-dir torch==2.5.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir -r /app/deploy/requirements_cloud_cpu.txt -i https://pypi.tuna.tsinghua.edu.cn/simple

COPY code /app/code
COPY frontend /app/frontend
COPY outputs/figures /app/outputs/figures
COPY outputs/v2_listening_demo /app/outputs/v2_listening_demo
COPY outputs/exp2_main/exp2_table1_ablation_waveguard.json /app/outputs/exp2_main/exp2_table1_ablation_waveguard.json
COPY outputs/exp_v2_diag/step1_teacher_vs_mechanism_diag4.json /app/outputs/exp_v2_diag/step1_teacher_vs_mechanism_diag4.json
COPY outputs/exp_v2_core/step3_abl_diag4_bal.json /app/outputs/exp_v2_core/step3_abl_diag4_bal.json
COPY outputs/exp_v2_step4/step4_mech_c_sub8.json /app/outputs/exp_v2_step4/step4_mech_c_sub8.json
COPY outputs/exp_v2_step5/step5_mech_d_full.json /app/outputs/exp_v2_step5/step5_mech_d_full.json

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
  CMD curl -sf http://127.0.0.1:8000/api/health || exit 1

CMD ["python", "frontend/app.py", "--host", "0.0.0.0", "--port", "8000", "--device", "cpu"]
