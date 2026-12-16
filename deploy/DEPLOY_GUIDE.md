# VSMask v2 华为云平台部署指南（ECS 一键自动化部署 + Docker 备选）

本目录提供一套**100% 离线自包含（免海外 HuggingFace / GitHub 访问）**的华为云部署方案。得益于 VSMask v2 极高的推理效率（**纯 CPU 即可达 `11.8×–13.5×` 实时**，单窗仅 `49–57 ms`），只需按需开通一台低成本 CPU 云服务器即可流畅运行完整「实时保护 + Opus 微信压缩 + OpenVoice V2 克隆攻防演示」Web 系统。

---

## 一、华为云 ECS 推荐配置

| 配置项 | 推荐选项 | 说明 |
|---|---|---|
| **计费模式** | **按需计费** | 用几天仅需几元人民币，验收结束可随时释放 |
| **规格** | **4 vCPU / 16 GiB RAM**（或 `4核 8G`，脚本会自动补 6GB Swap） | 流畅承载保护推理 + OpenVoice V2 + ECAPA-TDNN |
| **镜像** | **Ubuntu 22.04 server 64bit** | 脚本原生适配 |
| **系统盘** | **50 GB** 通用型 SSD | 装环境 + 权重绰绰有余 |
| **弹性公网 IP** | 按流量计费（5–10 Mbit/s） | 给验收助教直接浏览器访问 |
| **安全组入方向规则** | **放行 TCP `22`（SSH）与 TCP `8000`（Web 演示端口）** | 关键步骤，未放行 `8000` 将无法公网打开网页 |

---

## 二、两步一键部署（本地打包 → SSH 自动部署）

### 第 1 步：在本地生成精简离线部署包（已内置所有自研权重、ECAPA 与 OpenVoice V2）
```powershell
python 02_VSMask/deploy/prepare_cloud_bundle.py
```
生成文件：`02_VSMask/deploy/vsmask_v2_cloud_bundle.tar.gz`（不包含原始 VCTK/LibriSpeech 数据集，体积精简且 100% 离线启动，不依赖海外网络）。

### 第 2 步：上传至华为云 ECS 并执行一键脚本
将 `<ECS_PUBLIC_IP>` 替换为你的华为云弹性公网 IP：
```powershell
# 1. 上传离线部署包与安装脚本
scp 02_VSMask/deploy/vsmask_v2_cloud_bundle.tar.gz 02_VSMask/deploy/setup_huawei_ecs.sh root@<ECS_PUBLIC_IP>:/root/

# 2. SSH 远程一键安装依赖、配置 systemd 后台常驻并自动做健康检查
ssh root@<ECS_PUBLIC_IP> "bash /root/setup_huawei_ecs.sh /root/vsmask_v2_cloud_bundle.tar.gz"
```

部署完成后，直接在浏览器打开：
```
http://<ECS_PUBLIC_IP>:8000/
```
即可体验完整交互演示（支持上传任意野生音频、选择 0 秒通用版 / 机制 A+C / 2023 原版、勾选微信 `Opus 16k` 压缩并一键发起 2024 `OpenVoice V2` 克隆攻防对比）。

---

## 三、常用运维命令（ECS 上执行）

```bash
# 查看后台服务运行状态
systemctl status vsmask-demo

# 查看实时日志
journalctl -u vsmask-demo -f

# 重启服务
systemctl restart vsmask-demo

# 命令行验证健康接口
curl http://127.0.0.1:8000/api/health
```

---

## 四、备选方案：Docker Compose 部署 / 华为云 ModelArts 适配

1. **Docker 部署**（若 ECS 已安装 Docker 或需推送至华为云 SWR 容器镜像服务）：
   ```bash
   cd /opt/vsmask
   docker compose -f deploy/docker-compose.yml up -d --build
   ```
2. **ModelArts Notebook 适配**：将 `vsmask_v2_cloud_bundle.tar.gz` 上传至 OBS / ModelArts Notebook 工作目录解压，执行 `pip install -r deploy/requirements_cloud_cpu.txt` 后运行 `python frontend/app.py --host 0.0.0.0 --port 8000` 并通过 ModelArts 端口转发打开即可。
