# Dataset landing (Phase A milestone 1) — ✅

数据已落盘（磁盘清理后）：

- **Ch2_002**（训练语料）：archive.org 直链镜像官方种子（MD5 `f3178f88d9b970ed19be01d700b52a9f` 校验一致），
  5 个 HMB bag 解于 `data/raw/Ch2_002/`，经 `tools/extract_bags.py` 提取为
  `data/raw/Ch2_002_segments/<HMB_x>/{steering.csv, center/}`，共 **33,808 帧**（与社区规范样本数一致）。
- **Ch2_001**（⚠️ 假标签）：`final_example.csv` 是官方 README 明示的**模板假角度**；
  实证：以其为标签做自分割训练，val corr≈0 且预测塌缩为常数（模型对噪声标签的最优解）。
  只作视觉/演示素材，**永不作为评估集**。
- 官方评估协议（本项目采用）：HMB 段留出——训练 HMB_1/2/4/6，验证 HMB_5。

## 获取命令（复现）

```sh
sh scripts/download_data.sh --name Ch2_002 \
  --url "https://archive.org/download/academictorrents_72dfc74e541cb2c53c027d233007808bc42bf103/Ch2_002.tar.gz"
.venv/bin/python tools/extract_bags.py data/raw/Ch2_002
```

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
