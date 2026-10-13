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
| M1 | 真实数据回放推理（Ch2_002 HMB bags → 中心帧 + 转向配对 → flow 内逐帧 steering/MAE/血缘） | ✅ 33,808 帧提取（与社区规范数一致），flow 回放 PASS |
| M2 | PilotNet 训练 + 开环评估 | ✅ 训练 HMB_1/2/4/6（29,573 帧）→ 留出段 HMB_5：**corr 0.70 / MAE 0.185**（均值基线 0.37）；C++ flow 内 MAE 0.107（前 521 帧）；torch↔C++ 前向逐点一致（fwd_check 6 位小数） |
| M3 | CARLA 闭环（Phase B）：传感器桥 + 同一 flow 闭环行驶 | ✅ TCP 锁步桥（协议 v0：`[u32 len][RGB]` 下行 / `[f32 steer]` 上行）；验收 30s：flow 410 消息 PASS、桥 250 帧 **0 超时**、车辆行驶 ~30m（峰值 16.3 km/h，转向随场景变化）后撞墙停止——真路权重在仿真域差下属预期，**验收项为环路完整性而非驾驶质量**（域差微调见下） |
| M4 | CARLA 闭环驾驶距离迭代（曲线均衡微调 × 速度策略） | ✅ 71 m → **~91 m**（`--steer-balance 0.5` + `--export-last` sim-only 微调；桥 `--throttle 0.12` ≈5 km/h；归因到 x≈25.5 路口路缘：先偏左车道再 S 回正削右路缘，跨 4.4-7.9 km/h 均复现，属车道居中精度（数据问题）而非标定问题） |
| M5 | 恢复数据迭代（三相机 PilotNet 式左右视角 + 标签修正） | ✅ ~91 m → **~108 m**（采集器 `--lr-cameras`：左右 y=±1 m 相机配 ±0.15 rad 回正标签，922×3 帧；重训后 mean\|车道偏离\| 0.43→0.25 m，三连跑 107.6/107.0/108.0 m，两个路口弯正常通过；终点=108 m 处 junction 内 +2-3 m 右偏——剩余缺口在路口行为，见下阶段） |
| M6 | 导航指令输入（CILR 条件模仿） | ✅ ~108 m → **1.4 km 持续巡航**（协议 v1 下行加 1 字节指令；conv1 输入 3ch YUV + 3ch one-hot 指令平面，legacy 3ch 权重零填充热启动；轨迹前瞻 3.5 s 自动标注指令，符号自检 L=−0.116/R=+0.127；桥 `--turn-plan l,l` 按前方 20 m junction 触发。600 s 长跑：1406 m 零碰撞、8 个路口全过、车道偏离有界（分季度 mean\|off\| 0.39/0.30/0.33/0.33 无增长）；boot 方差偶发路口内右漂早撞（35 m，内存偏紧时复现）。torch↔C++ 前向三指令值 1e-6 对齐） |
| M7 | 速度通道（Phase S：P 控纵向 + 红灯规则壳，"从巡航到会停"） | ✅ 协议 v3（下行加 1 字节量化速度 `v_q=v*17`）/ 上行 v2（`[f32 steer][f32 v_des]`）；conv1 7ch（+自车速度平面），末层 2 宽（steer + v_des/15）；四格式 blob 兼容扩展（254630/254030/254019/252219，steer 位等价可验）；桥 P 控油门/刹车 + 红灯壳（红灯停/保持/绿灯再起步）+ vfloor 防死锁。采集 14,083 帧（10 NPC + 红灯，990 停止帧）。**600 s 验收：1904 m 零碰撞、30 次转弯、10 次减速事件、红灯完整停-走循环（1667 tick 停止）**。两级探针定案：速度决定变量（灯态/NPC）不在单帧 66×200 可见信息内（联合微调 corr −0.07、冻结全特征新头 corr −0.05）→ 网络速度头 = 边际调制器，"会停"由规则壳承担（System-2 分工）；联合微调会稀释转向 authority（闭环路口发散而离线指标正常）→ `--freeze-trunk` 只训速度行（steer 位等价 1406 m 权重）。转向闭环包络实证：命令 >2.2 m/s（实际 ~1.5）在出生路口 14 km/h 撞——默认 vmax 2.2/vfloor 1.5 即验证包络；boot 方差仍在（同配置 26 m↔1904 m） |

数据事实：官方 `Ch2_001/final_example.csv` 是**模板假角度**（官方 README 有警告；实证：以其为标签自分割训练 corr≈0 且预测塌缩为常数）——仅作视觉素材，不作评估集；真实评估用 HMB 留出段。

## 构建与运行

依赖：CMake ≥ 3.24、C++20 编译器、同级目录的 tianshu 检出（或
`-DTIANSHU_SOURCE_DIR=` 指定）、LZ4/ZSTD（pkg-config）。

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
# 一次性：数据获取与提取（见 data/README.md）
sh scripts/download_data.sh --name Ch2_002 --url <archive.org 直链> --dest data/raw
.venv/bin/python tools/extract_bags.py data/raw/Ch2_002      # 33,808 帧
# 训练（留出 HMB_5 作验证）
.venv/bin/python tools/train_pilotnet.py \
  --data data/raw/Ch2_002_segments/HMB_1,data/raw/Ch2_002_segments/HMB_2,data/raw/Ch2_002_segments/HMB_4,data/raw/Ch2_002_segments/HMB_6 \
  --val-data data/raw/Ch2_002_segments/HMB_5 --epochs 20
# TIANSHU flow 内全量回放评估（逐帧血缘 + SLA + MAE）
E2E_DATA_DIR=data/raw/Ch2_002_segments/HMB_5 E2E_REPLAY_INTERVAL_MS=1 ./build/pilotnet_drive
# torch↔C++ 前向契约探针（同张量逐点比对）
./build/fwd_check weights/pilotnet.bin <tensor.f32>
# M3 CARLA 闭环（三个进程：服务器 / Python 桥 / flow）
# 直播观看（窗口模式）：Low 画质 3 倍流畅；笔记本 GPU 上 Epic 档是主要卡顿源，
# 且上屏相对离屏仍有固有开销（本机实测 Epic 4.7 / Low 13.6 / 离屏 38 sim-ticks/s）
~/carla/CarlaUE4.sh -windowed -ResX=1280 -ResY=720 -quality-level=Low   # 1a. 窗口服务器
# 录制回放（离屏满速，出 MP4 平滑观看）：
~/carla/CarlaUE4.sh -RenderOffScreen -nosound                            # 1b. 无头服务器
.venv-carla/bin/python tools/carla_bridge.py --duration 60 --sync --record /tmp/rec  # 2. 桥+控制(+录制)
#    纵向（M7 起）：网络输出 v_des，桥 P 控油门/刹车跟踪；默认包络 --vmax 2.2/--vfloor 1.5
#    （闭环验证值：命令 2.2 经 P 下垂实际 ~1.5 m/s；红灯由规则壳停/保持/绿灯再起步）；
#    转向标定旋钮（默认关）：--steer-alpha EMA / --steer-rate 每帧限幅；--log-every 10 细化遥测
ffmpeg -framerate 10 -i /tmp/rec/%06d.png -c:v libx264 -pix_fmt yuv420p -r 30 loop.mp4
E2E_CARLA=1 E2E_WEIGHTS=weights/pilotnet_carla.bin ./build/pilotnet_drive  # 3. flow（微调权重）
```

环境变量：`E2E_WEIGHTS`（权重路径，默认 `weights/pilotnet.bin`）、
`E2E_DATA_DIR`（回放模式：含元数据 csv + `center/` 帧的目录；列名容错解析，
帧图支持 jpg/png/ppm，解码后裁剪[140,440)行再最近邻缩放到网络输入——常量与训练器镜像）、
`E2E_REPLAY_INTERVAL_MS`（回放步进，默认 100；设 1 为离线快扫）、
`E2E_CARLA[=host:port]`（闭环模式，默认 127.0.0.1:24567）、
`E2E_CARLA_SECONDS`（闭环时长，默认 30）。

## 权重文件布局

单一 float32 blob，层序展开；镜像表在 `src/pilotnet.h`、
`tools/gen_weights.py` 与 `tools/train_pilotnet.py`（改其中一处必须同步其余）：

- 每 conv 层：`[out*in*k*k 权重 (out,in,kh,kw) 行主序] + [out 偏置]`
- conv1 输入 7ch（YUV + 3 指令平面 + 速度平面），conv 链后展平 1152，
  接 FC 100→50→10→**2**（steer rad + v_des/15），每层 `[out*in 权重] + [out 偏置]`
- 当前 254,630 float；历史格式 254,030（6ch 2 宽）/ 254,019（6ch 1 宽）/
  252,219（3ch 1 宽）由加载器按尺寸自动零填充扩展（steer 路径位等价），
  新增平面/输出的 taps 零初始化，速度偏置以巡航值起步

## tianshu 集成方式

tianshu 尚无 `install()` 规则，本仓库以**同级源码子项目**方式消费：
`add_subdirectory(... EXCLUDE_FROM_ALL)` 只构建库目标本身，其 tests/examples/cli
不进默认构建；消息格式后端全关（只用 POD 路径），跨机传输关闭。tianshu 提供
`find_package()` 支持后切换。

## 维护者与许可

Pride Leong · 2026 · Apache License 2.0（见 [LICENSE](LICENSE)）
