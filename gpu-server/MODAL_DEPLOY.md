# AeroStage 3D — Modal 云端 L4 GPU 部署指南（$30/月赠金版）

本目录的 [`modal_app.py`](./modal_app.py) 采用 **CPU 网关 + 按需 L4 (24GB) GPU 分离架构**：
- 上传音频、轮询进度、下载 6 条 MP3 分轨全部在 **CPU 网关**完成（0 GPU 费用）。
- 仅在执行分轨 + 扒谱时拉起 **NVIDIA L4 (24GB)**，并在 **45 秒无任务后自动缩容为 0**。
- 模型权重持久化在 `modal.Volume("aerostage-models")`，冷启动免重复下载。
- 实测单首 3–4 分钟歌曲耗费约 **\$0.01–\$0.015**，\$30/月赠金大约可跑 **2,000–2,800 首**。

---

## 3 步上线部署

### 1. 安装并登录 Modal
```bash
pip install modal
modal setup
```
按提示在浏览器完成账号授权登录（本机生成 `~/.modal.toml`）。

### 2. 创建公网鉴权 Secret（防赠金被盗刷）
```bash
modal secret create aerostage-secret AEROSTAGE_API_TOKEN=把这里换成你的强随机Token
```
> 网关默认**强鉴权**（未配置 Secret 时返回 HTTP 503，防止公网裸奔消耗赠金）。

### 3. （可选）预热模型缓存 & 部署上线
```bash
# 可选：提前将 BS-RoFormer-SW / HTDemucs / YourMT3+ 权重缓存到云端 Volume
modal run gpu-server/modal_app.py

# 正式部署并获取你的公网 HTTPS 入口地址
modal deploy gpu-server/modal_app.py
```
部署成功后终端会输出类似地址：
```text
https://<你的workspace>--aerostage-gpu-cloud-web-app.modal.run
```

---

## 在 AeroStage 客户端（手机 / 电脑）连接

1. 打开 AeroStage 3D → 顶部「引擎设置」→ 算力模式选 **「远程 GPU (4060 / 云端)」**。
2. 填入上面获得的 `https://...modal.run` 地址与你设置的 `AEROSTAGE_API_TOKEN`。
3. 点击「检测连接」看到 `L4 · RoFormer` 即表示就绪；客户端已内置纯 Rust `rustls` HTTPS 原生后台传输，手机息屏锁屏也不会中断上传或下载。
