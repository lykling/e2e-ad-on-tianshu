# Dataset landing (Phase A milestone 1) — BLOCKED

**状态：被磁盘阻塞。** 根分区当前 100% 占用（仅剩 ~14G）；已批准的方案是清理到
≥50G 后再落数据（见与维护者的方案讨论）。本目录在解锁前只保留本文档。

## 计划数据

| 项 | 值 |
|---|---|
| 数据集 | Udacity Self-Driving Car Dataset（CH2 系列） |
| 内容 | 中心相机 JPG + `steering.csv`（时间戳、方向盘角度、速度） |
| 规模 | 单 bag 段约 2–3GB（清理后先落一段） |
| 用途 | 回放推理（milestone 1）+ PilotNet 训练（milestone 2，开环 steering MAE 评估） |
| 许可 | 数据集为 Udacity 公开发布（MIT）；再分发前核对原始页面条款 |

## 解锁后的落地步骤

1. `scripts/download_data.sh --name <segment> --url <下载链接> [--sha256 <校验和>]`：
   校验目标文件系统 ≥20G（不足即拒绝退出）→ 下载 → sha256 校验（可选）→ 解包到 `data/raw/<segment>/`
2. 目录约定：`data/raw/<segment>/center/*.jpg` + `data/raw/<segment>/steering.csv`
3. `E2E_DATA_DIR=data/raw/<segment> ./build/pilotnet_drive` 进入回放模式（10Hz 定步长循环回放，输出逐帧 steering、MAE 与血缘）
4. M2 训练前先装 PyTorch（本机当前未安装，满盘状态也装不下；清理后随数据一起落）

回放代码已就绪并经本地 fixture 验证（`tools/make_fixture.py` 生成 8 帧 PPM +
CSV，走通 解析→解码→缩放→前向→MAE 全路径）；本目录等真实数据落盘：
`E2E_DATA_DIR=data/raw/<segment> ./build/pilotnet_drive` 即进入真实回放。
在那之前，合成冒烟（不设 `E2E_DATA_DIR`）与 fixture 回放均可正常使用。
