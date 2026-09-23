# e2e-ad-on-tianshu

**真实的端到端自动驾驶在 [TIANSHU](https://github.com/lykling/tianshu) 上跑通**——不是 mock：
真实网络、真实数据（或仿真引擎）、真实推理，全部编排为一条声明式 flow。

## 这是什么

把 NVIDIA PilotNet（Bojarski et al. 2017，camera → steering 的一段式端到端网络）
部署为 TIANSHU flow 中的算子，用开源驾驶数据集回放做开环评估：

```
camera 回放 source ──map──> 预处理（BT.601 RGB→YUV、归一化）──map──> PilotNet 前向 ──sink──> 评估
 (10Hz, Udacity)              with_wcet(2ms)                        with_wcet(20ms)   SLA 100ms + 逐帧血缘
```

- **训练在框架外**（Python/PyTorch，`tools/`），**推理在框架内**（C++ 手写前向，
  权重平坦二进制，零推理引擎依赖）——恰好是 TIANSHU 的定位：编排与 SLA 归框架，
  模型归算子。
- 每条 steering 预测携带血缘，可回溯到产生它的那一帧相机输入。
- 端到端 deadline（camera → steering）加载期验证，运行期直方图核对。

## 里程碑

| # | 内容 | 状态 |
|---|---|---|
| M0 | 仓库骨架 + tianshu 子项目集成 + PilotNet C++ 前向 + 合成帧冒烟 | ✅ |
| M1 | Udacity CH2 数据回放推理（逐帧 steering + 血缘 + MAE） | 🟡 代码侧就绪：容错 CSV 解析 + 解码 + 缩放 + MAE 路径已用本地 fixture 验证（`tools/make_fixture.py`）；**真实数据落盘仍被磁盘阻塞**（见 `data/README.md`） |
| M2 | PilotNet 训练（RTX 5060）+ 开环 steering MAE 评估 | ⏳ 依赖 M1 数据 |
| M3 | CARLA 闭环（Phase B）：仿真引擎传感器桥 + 同一 flow 闭环行驶 | ⏳ |

## 构建与运行

依赖：CMake ≥ 3.24、C++20 编译器、同级目录的 tianshu 检出（或
`-DTIANSHU_SOURCE_DIR=` 指定）、LZ4/ZSTD（pkg-config）。

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
python3 tools/gen_weights.py            # 随机权重（管路测试）；M2 后换训练产物
./build/pilotnet_drive                  # 合成帧冒烟（M0）
python3 tools/make_fixture.py data/fixture
E2E_DATA_DIR=data/fixture ./build/pilotnet_drive   # 数据集回放模式（M1，含 MAE 输出）
```

环境变量：`E2E_WEIGHTS`（权重路径，默认 `weights/pilotnet.bin`）、
`E2E_DATA_DIR`（回放模式：指向含 `steering.csv` + `center/` 帧的目录；
列名容错解析，帧图支持 jpg/png/ppm，解码后最近邻缩放到网络输入尺寸）。

## 权重文件布局

单一 float32 blob，层序展开；镜像表在 `src/pilotnet.h` 与
`tools/gen_weights.py`（改其中一处必须同步另一处）：

- 每 conv 层：`[out*in*k*k 权重 (out,in,kh,kw) 行主序] + [out 偏置]`
- conv 链后展平 1152，接 FC 100→50→10→1，每层 `[out*in 权重] + [out 偏置]`
- 总量 252,219 float（约 1MB）

## tianshu 集成方式

tianshu 尚无 `install()` 规则，本仓库以**同级源码子项目**方式消费：
`add_subdirectory(... EXCLUDE_FROM_ALL)` 只构建库目标本身，其 tests/examples/cli
不进默认构建；消息格式后端全关（只用 POD 路径），跨机传输关闭。tianshu 提供
`find_package()` 支持后切换。

## 维护者与许可

Pride Leong · 2026 · Apache License 2.0（见 [LICENSE](LICENSE)）
