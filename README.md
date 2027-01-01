# heuristic-dexhand（启发式灵巧手）— Unitree Dex5-S 零神经网络灵巧操作（88 键双手钢琴 + 单手盘双球 + 网页版）

基于 **MuJoCo 物理引擎** 与 **双手 Unitree Dex5-S 官方 22 自由度灵巧手（左 + 右共 44 关节自由度）+ 物理制音延音踏板**，在 **完整 88 键（A0–C8）独立铰链钢琴** 上，用纯代码启发式学习（**零神经网络、零强化学习、零人类示范**）对任意标准 MIDI 自动完成双手分手、Beam-Search 动态规划指法、DLS 数值逆运动学、标称物理模型自动排练与 50 Hz 闭环传感物理击键发声。

| 双手 88 键《致爱丽丝》物理击键（GIF） | 单手盘双球 40 mm / 50 mm 双圈（GIF） |
| :---: | :---: |
| ![Dex5-S 双手演奏《致爱丽丝》](docs/media/piano_fur_elise.gif) | ![Dex5-S 盘双球 40x50 mm](docs/media/baoding_40x50.gif) |

![Dex5-S 双手 88 键大钢琴全景截图](docs/media/piano_bimanual.png)

## 纯前端网页版（MuJoCo 4.2 WASM + Three.js + Web Audio）

项目现已内置纯静态前端网页版（[web/](web/)），与本地 Python 桌面版共享同一套 **MuJoCo 4.2.0** 物理引擎与零神经网络启发式控制逻辑——**无需后端推理服务、无需 GPU，直接用访客浏览器本地 CPU 实时运行物理仿真**：

- **物理引擎**：`@mujoco/mujoco@4.2.0`（官方 Emscripten 编译 MuJoCo WASM），浏览器内实跑完整 88 键独立铰链钢琴（51 执行器）与单手盘双球（22 执行器 + 两颗 6-DoF 自由木球）及 Unitree Dex5-S Stribeck 动态关节摩擦。
- **3D 渲染**：Three.js + WebGL 直接从 MuJoCo `mesh_vert` / `geom_xpos` / `geom_xmat` 实时同步渲染，支持多机位切换、自由环绕与手指透视。
- **双手 88 键钢琴模式**：TypeScript 50 Hz 闭环控制策略（[web/src/piano/policy.ts](web/src/piano/policy.ts)）+ 李斯特《钟》快速大跳演奏（[web/src/piano/rapidPolicy.ts](web/src/piano/rapidPolicy.ts)，与桌面版 `make play-liszt` 共用同一条排练轨迹）与 12 首预排练曲目 + **拖入/上传任意 `.mid` 乐谱浏览器内毫秒级启发式规划** + 底部 88 键实时点击物理击键 + 纯物理触键触发 Web Audio API 复音钢琴音源。
- **单手盘双球模式**：闭环 `SWAP + RECENTER` 控制器与多组 20–50 mm 球径切换、独立掌面转角/圈数裁判、环绕镜头、手指半透明透视与 20 ms 延迟丢帧注入（`D`）。

```bash
make web-install  # 安装 web/ 前端依赖（Node.js / npm）
make web-dev      # 启动本地开发预览（http://localhost:5173）
make web-build    # 构建纯静态部署包到 web/dist/（可直接托管至 Cloudflare Pages / GitHub Pages / Vercel）
make web-preview  # 本地预览构建后的静态产物（http://localhost:4173）
make web-assets   # （可选）重新从 Python 模型导出轻量化网格、预排练曲谱与 88 键 IK 表
```

> 网页版《钟》使用本地 `logs/la_campanella_sheet.mxl` 前 40 秒排练出的 50 Hz 物理轨迹（已随静态资源导出）；`make web-assets` 可用 `LISZT_SCORE=... LISZT_SECONDS=...` 重新生成，本地乐谱缺失时会跳过该曲目。

## 一键运行（`uv` + `Makefile`）

本仓库使用 **`uv`** 管理 Python 3.12 环境，所有常用操作都封装在 [Makefile](Makefile) 中：

```bash
make help         # 查看所有命令
make setup        # 用 uv 安装/同步依赖（mujoco, numpy, sounddevice, mido）
make build        # 生成 MuJoCo 场景（单独机械手 / 4键 MVP / 完整 88 键钢琴）
make calibrate    # 运行阶段 0 物理能力扫描（1,377 次试验 -> capabilities.json）
make eval         # 用冻结独立裁判 eval.py 评测开发集 benchmarks/dev/（12 首 .mid）
make eval-perturb # 在物理扰动（琴键刚度 ±20% / 键床微偏 ±1.5 mm）下运行开发集评测
make eval-blind   # 运行阶段 7 封板盲测集 benchmarks/blind_test/（12 首公版古典曲目）
make ablation     # 运行 6 组模块消融实验（标定 / DP 搜索 / 排练 / 闭环反馈 / 双手）
make render       # 离线导出 1280x720 50fps 画中画 .mp4 录像（带真实物理接触音轨）
make play         # 打开 3D 窗口连续演奏双手伴奏 +《致爱丽丝》+ 延音踏板练习曲 +《欢乐颂》（或传 MIDI=path.mid）
make baoding-fast # 打开双圈面板，默认橙球 40 mm、蓝球 50 mm
uv run python view_baoding.py --single-turn  # 30 mm 双球转一圈后托稳
make baoding      # 打开单手盘双球（健身球 / 保定球）实时 3D 旋转窗口
make eval-baoding # 运行单手盘双球标称 + 7 组物理扰动评测（输出 logs/baoding/eval_report.json）
make render-baoding # 导出 1280x720 50fps 掌心俯视 + 斜视画中画连续 3+ 圈录像（logs/baoding/baoding_topdown.mp4）
make test         # 运行全部无窗口物理、裁判、标定重放、钢琴与盘双球回归测试
make demo         # 打开阶段 1A 单指按 C4 近景演示
```

> macOS 提示：`make play` / `make demo` 会自动解析 `uv` 独立版 Python 的 `libpython3.12.dylib` 并切换到 `mjpython` 启动原生 3D 窗口，无需手动配置环境变量。
> 窗口操作：**左键拖拽**旋转、**右键拖拽**平移、**滚轮**缩放、按 **`[` / `]`** 切换预设机位（自由视角 / `full_piano` 全景 / `overview` / `hand_closeup` 近景 / `top_view` 俯视）、**空格**暂停/继续。

## 李斯特《钟》快速跳奏复测

用本地双谱表 MusicXML 的前 40 秒核对音高和落拍。默认文件为 `logs/la_campanella_sheet.mxl`，不随仓库分发。若另存了乐谱，可传入 `LISZT_SCORE=/path/to/score.mxl`。运行 `make clean-logs` 会删除 `logs/` 中的本地乐谱和导出文件。

```bash
make play-liszt       # 排练后打开窗口，演奏一遍并输出实际命中和音频逾期统计
make eval-liszt       # 使用独立裁判，写入 logs/liszt_physical.json
make render-liszt     # 导出带物理触键声音的 logs/liszt_physical.mp4
```

三个入口共用 `LISZT_SECONDS`，默认 40。评测入口要求所有目标音都命中、无多余触发、物理检查通过，且 95% 的起音误差不超过 20 毫秒。起音以琴键越过物理阈值的时间为准。不同版本的 MusicXML 或 MIDI 可能有不同的声部、速度和装饰音，需分别评测。

读谱时，各声部和踏板共用小节内的分段速度。对连续快速大跳，[双手规划器](src/rapid_piano.py) 根据键距和间隔分配手指，按实时腕位与速度控制滑轨。[局部排练](src/rapid_rehearsal.py) 从相同的仿真状态试弹，先排除物理违规和错漏音，再微调指尖和腕部的落键时间。短促跳奏会较早离键，力度和延音仍可能与谱面有明显差异。窗口把实测琴键和踏板事件按采样点排入音频队列，用同一段仿真产生的画面同步显示。

## 场景与物理特性

- **完整 88 键大钢琴**（[dex5s_piano_88.xml](scene/dex5s_piano_88.xml)）：`A0`（MIDI 21）到 `C8`（MIDI 108），共 **52 个白键 + 36 个黑键**，全部独立后端铰链、质量、限位、回弹弹簧与阻尼；中央 C（`C4`）位于 `x = 0`，总宽 `1.22 m`。
- **Unitree Dex5-S 右手 + 原版 Stribeck 动态关节摩擦**（22 自由度 + 三轴手腕滑轨 `wrist_x/y/z`，共 113 自由度、25 执行器）：模型与 45 个机械/硅胶指腹 STL 网格来自官方 [`unitreerobotics/unitree_ros`](https://github.com/unitreerobotics/unitree_ros/tree/aba18f45d1bc4398b9e78293c63f4e2e6c520b71/robots/dexterous_hand_description/dex5_s)（BSD-3-Clause），关节 SysID 参数与每步动态 Stribeck 摩擦公式 `dynamic + (static - dynamic) * exp(-(qvel/speed)^2)` 来自 [`unitreerobotics/unitree_dex5s_pen_spin`](https://github.com/unitreerobotics/unitree_dex5s_pen_spin/tree/c94e1e8496f743f469d14475475166b14923747c) 与 [`unitree/eval.py`](https://github.com/Trinkle23897/beating-neural-nets/blob/main/unitree/eval.py)，详见 [SOURCE.md](assets/dex5s_right/SOURCE.md)。
- **纯物理接触发声**（[piano_audio.py](src/piano_audio.py) / [pianoAudio.ts](web/src/audio/pianoAudio.ts)）：仅当 MuJoCo 琴键铰链被硅胶指腹真实压过阈值时才触发 **Yamaha C5 真实三角钢琴采样（Salamander Grand Piano, CC BY 3.0）** 并点亮金色键面，结合物理角速度力度映射与 CC64 延音踏板制音器模型，绝不按乐谱假发声。

## 实测验收结果（阶段 0 → 阶段 7 全流程闭环）

1. **阶段 5 & 6 开发集最终成绩（[pianist_policy.py](src/pianist_policy.py)，12 首 `.mid` / 313 音）**
   - **`11/12 PASS`**，总命中率 **`310/313 (99.0%)`**，总误触仅 **`2`** 次，平均起音误差 **`7.7 ms`**，求解器告警 **`0`**、双手碰撞 **`0`**。
   - 单项 **100% 零误触通过**：C 大调音阶（`15/15`）、G/D 大调黑键音阶（`16/16`）、13 音半音阶（`13/13`）、`250 ms & 125 ms` 白/黑键极速同键连击（`24/24`）、跨八度大跳（`14/14`）、五档力度阶梯（`20/20`）、《小星星》（`42/42`）、《欢乐颂》（`62/62`）、《Jingle Bells》（`51/51`）、**双手伴奏+主旋律（`23/23`）**、**CC64 物理延音踏板练习曲（`12/12`）**。
   - **6 组模块消融实验**（详见 [HEURISTIC_RULES_AND_ABLATION.md](docs/HEURISTIC_RULES_AND_ABLATION.md)）：
     - 完整策略：`11/12 PASS | 99.0% Recall | 7.7 ms MAE | 2 误触`
     - 关闭自动排练（Stage 4）：误差升至 `21.7 ms`（退化近 3 倍），误触升至 `6`
     - 关闭物理标定（Stage 0）：误差升至 `42.5 ms`（退化 5.5 倍），Recall 降至 `94.9%`
     - 关闭左手仅用单右手（Stage 6）：Recall 降至 `93.9%`（漏掉 16 个低音伴奏音）
2. **阶段 7 冻结一次性盲测（[FREEZE_MANIFEST.json](FREEZE_MANIFEST.json)，`bundle_sha256=03188ec8e48ec92e`，12 首从未见过的古典 `.mid`）**
   - **零事后调参**，全程 4,745 次音符评测 **求解器告警 `0`、双手碰撞 `0`**：
   - 代表曲目：**贝多芬《致爱丽丝》`69/69 (100.0%, 0 误触, 8.1 ms)` PASS（且 4 组物理扰动 4/4 全 PASS）**、《绿袖子》`85/85 (100.0% Recall, 8.4 ms)`、柴可夫斯基《天鹅湖》`73/78 (93.6%, 0 误触)`、巴赫/佩措尔德《小步舞曲》`68/74 (91.9%, 8.3 ms)`、勃拉姆斯《摇篮曲》（降 E 大调高黑键密度）`55/60 (91.7%)`、帕赫贝尔《卡农》`59/67 (88.1%)`、莫扎特《土耳其进行曲》`70/83 (84.3%)`。
   - **物理扰动泛化（刚度 ±20% / 键床偏移 ±1.5 mm）**：盲测总命中率从标称 `70.1% (665/949)` 仅微降至 `69.1% (2624/3796)`（衰减仅 `1.0%`）。
3. **阶段 0 物理能力标定（[capabilities.json](capabilities.json)，1,377 次仿真试验 + 88/88 全键逐键验证）**
   - 88 键（`A0..C8`）单音命中 **`88/88 (100.0%)` 零误触**，支持 `--replay <sample_id>` 逐比特确定性重放与模型哈希变更自动失效校验。
4. **独立小实验：单手盘双球 / 保定球（[view_baoding.py](view_baoding.py) / [baoding_policy.py](src/baoding_policy.py)，零神经网络）**

   ![Dex5-S 单手盘双球 40 mm / 50 mm 关键帧](docs/media/baoding_40x50_frames.jpg)

   - **双圈面板**。运行 `make baoding` 或 `make baoding-fast`。右侧 A、B 滑块分别连续调节 20–50 mm 直径。面板显示两位小数，仿真保留未取整的直径。拖动时暂停并预览球径，松开后按木材密度重建两个球的质量、惯量、碰撞体与初始位置，重新计圈。空格暂停或继续，R 重播，T 切换手指透明度。默认橙球 40 mm、蓝球 50 mm，两圈用时 9.52 秒，保持 1 秒后净转 747.0°（[动图预览](docs/media/baoding_40x50.gif)，本地录像导出路径 `logs/baoding/two_laps_40x50.mp4`）。
   - **环绕镜头**。默认围绕掌心缓慢旋转，90 秒一圈，双球停稳后继续环绕。按 O 或点击右侧 Orbit 开关，空格同时暂停动作和镜头。拖动画面可接管镜头，滚轮缩放，再按 O 从当前角度继续。点击 Top view 切换到固定俯视，或用 `make baoding BAODING_ARGS="--camera palm_top"` 直接以俯视启动。
   - **控制方式**。手腕固定，两球自由运动。动作文件只提供手指关节目标，球位由接触和摩擦决定。松开滑块后，面板按两个球的实际直径和顺序查找动作，在独立的 MuJoCo 仿真里跑完整段动作，包括最后 1 秒的拢指保持。通过后才开始播放。重播会重建初始状态，沿用本次已验证的动作并清空反馈状态。
   - **50 Hz 闭环控制**。预演时记录每个控制时刻的球心位置、速度、接触区域和手指接触点的雅可比矩阵。运行时每 20 毫秒读取两个球在掌心坐标系下的位置、速度和接触变化，通过[反馈控制器](src/baoding_feedback.py)微调关节目标。面板的毫米数是两球中较大的位置误差。预测 40 毫秒后偏差超过 2.5 毫米时，通常会切换到保护托球。球正在滚向掌根且手指尚未接住时，允许短暂继续拦截。
   - **延迟测试**。转动时按 D 模拟漏执行一次手指指令，物理仿真继续运行。出现 `Protective hold` 后，控制器以切换时的手形和球位为目标稳定两球，误差也改为相对该球位计算。本轮不会自动续转，按 R 从头重播。保护不能保证在所有时刻接住球。运行 `uv run python scripts/eval_baoding_feedback.py` 对照相同动作的开环和闭环结果，报告写入 `logs/baoding/feedback_report.json`，分别记录托住双球和完成两圈。
   - **新尺寸**。没有可用动作时，[规划器](scripts/plan_baoding.py) 会在后台搜索，可能需要几分钟。`Planning` 显示搜索进度，此时窗口里的球保持静止。再次拖动会取消旧任务。成功的动作缓存在 `logs/baoding/plans/`。两轮搜索均未通过时，面板显示 `No verified motion`，可按 `Retry` 换种子重试，或复位到 40/50 mm。20–50 mm 是可调范围，不能保证每一对尺寸都能找到双圈动作。
   - **复测**。运行 `uv run python scripts/eval_baoding.py --grid` 检查 26、28、30 mm 的 9 种配对。用 `make baoding BAODING_ARGS="--diameters 30.25 26.25 --duration 30"` 打开指定尺寸，动作结束后自动关闭。用 `uv run python tests/baoding_window.py` 在真实窗口自动检查连续拖动、重播、无缓存规划和复位。用 `uv run python scripts/render_baoding_video.py --fast --diameters 40 50` 导出录像。
   - **30 mm 双球单圈演示**用水平固定手掌，按观测到的球心连线转角收手。运行 `uv run python scripts/render_baoding_video.py --single-turn` 可导出 26 秒录像至 `logs/baoding/single_turn.mp4`。俯视图将手指设为半透明，右下角保留实体视图。标称仿真在 21.2 秒转满一圈，收手后净转 367.5°。食指侧摆最大越限约 1.64°，仅用于仿真。下面的数据对应原有的 27 mm 连续模式。
   - 固定腕部掌心朝上（`nu == 22`、`neq == 0`、零外力、两颗 6-DoF 自由木球 `D = 27.0 mm`、`8.04 g`），通过 `SWAP + RECENTER` 双阶段闭环启发式接力状态机实现连续稳定旋转：
   - **标称成绩（125 s）**：净转角 **`+1214.6°`（连续 `3` 整圈、`6` 次换位，`three_laps_pass = True`，平均 `37.14 s/圈`；240 s 持续转至 `+1750.8° / 4+ 整圈`）**，掉球 `False`，最大接触穿透 `1.76 mm`，求解器告警 `0`。
   - **固定策略物理扰动（7 组）**：`7/7` 零掉球、`7/7` 零求解器告警，其中 `4/7`（`dia_minus_1mm`、`dia_plus_1mm`、`fric_high`、`pos_shift_x`）零调参完成 `180°–675°` 换位/整圈（运行 `make eval-baoding` / `make render-baoding` 可分别生成 `logs/baoding/eval_report.json` 与 `logs/baoding/baoding_topdown.mp4`）。

## 目录结构

```text
heuristic-dexhand/
├── Makefile                    # 一键命令入口（setup / build / calibrate / eval / play / baoding / test）
├── eval.py                     # 阶段 1 冻结独立裁判（六维指标 / 物理扰动 / 实时 3D 观赏）
├── capabilities.json           # 阶段 0 版本化机器人物理能力标定表（含模型 SHA-256 指纹）
├── FREEZE_MANIFEST.json        # 阶段 7 盲测封板校验清单
├── pyproject.toml              # uv 项目依赖定义（mujoco, numpy, sounddevice, mido, glfw）
├── uv.lock                     # 锁定依赖版本
├── assets/
│   ├── dex5s_left/             # 官方 Dex5-S 左手 URDF 与 STL 网格
│   ├── dex5s_right/            # 官方 Dex5-S 右手 URDF、STL 网格、SysID v2 参数与许可
│   ├── baoding/                # 预规划的各尺寸双球动作文件（20–50 mm）
│   └── baoding_fast.json       # 默认快速盘双球动作
├── benchmarks/
│   ├── dev/                    # 开发集（12 首技能单测与基础曲目 .mid）
│   └── blind_test/             # 独立封存盲测集（12 首公版古典 .mid，开发期隔离禁读）
├── docs/
│   ├── HEURISTIC_RULES_AND_ABLATION.md
│   └── media/                  # README 展示截图与动图
├── scene/
│   ├── build_scene.py          # 钢琴 MJCF 场景生成器
│   ├── build_baoding_scene.py  # 盘双球 MJCF 场景生成器
│   ├── dex5s_hand_only.xml     # 单独机械手
│   ├── dex5s_piano_mvp.xml     # 阶段 1A 4 键小场景
│   ├── dex5s_piano_88.xml      # 完整 88 键大钢琴场景
│   └── dex5s_baoding.xml       # 单手盘双球场景
├── web/                        # 纯前端 MuJoCo 4.2 WASM + Three.js 交互式网页版（双手钢琴 + 盘双球）
├── scripts/
│   ├── export_web_assets.py    # 导出网页版静态网格、预排练曲谱、88 键 IK 表与盘双球目录
│   ├── build_dev_benchmarks.py # 开发集标准 .mid 生成器
│   ├── seal_blind_benchmarks.py# 盲测集封存与校验脚本
│   ├── freeze_and_blind_eval.py# 阶段 7 冻结与盲测脚本
│   ├── run_ablation.py         # 6 组模块消融实验
│   ├── render_video.py         # 钢琴演奏离线录像渲染
│   ├── eval_baoding.py         # 盘双球评测
│   ├── eval_baoding_feedback.py# 盘双球反馈评测
│   ├── plan_baoding.py         # 新球径后台动作规划器
│   ├── search_baoding.py       # 盘双球动作搜索
│   └── render_baoding_video.py # 盘双球离线录像渲染
├── src/
│   ├── physics.py              # 88 键几何、Stribeck 动态摩擦、物理扰动与滞回事件检测
│   ├── protocol.py             # 冻结评测配置与统一 plan/step 策略接口协议
│   ├── midi_io.py              # 基于 mido 的多轨变速/CC64 标准 MIDI 解析与写出
│   ├── calibrate.py            # 阶段 0 单指/组合物理扫描、首批回归与样本重放
│   ├── fingering.py            # 双手分手与 Beam-Search 动态规划指法
│   ├── ik.py                   # DLS 数值逆运动学
│   ├── rehearsal.py            # 标称物理模型自动排练
│   ├── pianist_policy.py       # 阶段 2–6 完整启发式双手钢琴演奏策略
│   ├── baseline_policy.py      # 阶段 1 全键盘参考启发式策略
│   ├── press_demo.py           # 阶段 1A 单指按键策略与日志
│   ├── jingle_bells.py         # 88 键五指《Jingle Bells》独立闭环演示
│   ├── piano_audio.py          # 实时物理接触触发钢琴音源
│   ├── visual_style.py         # 统一 3D 场景配色与视觉风格
│   └── baoding_*.py            # 盘双球物理、动作、面板、反馈与策略模块
├── tests/
│   ├── test_stage1a.py         # 阶段 1A 无窗口回归测试
│   ├── test_jingle_bells.py    # 88 键《Jingle Bells》无窗口回归测试
│   ├── test_eval_judge.py      # 独立裁判 DP 匹配与合成边界事件单元测试
│   ├── test_stage0_stage1.py   # Stribeck 公式、协议隔离、标定失效与重放测试
│   ├── test_stages2_to_6.py    # 阶段 2–6 IK/DP/踏板/排练回归测试
│   ├── test_baoding.py         # 盘双球物理与策略回归测试
│   └── baoding_window.py       # 盘双球交互窗口自动检查
├── view_piano.py               # 双手 88 键钢琴 3D 演奏查看器
├── view_baoding.py             # 单手盘双球交互式 3D 查看器
├── view_demo.py                # 阶段 1A 3D 查看器
├── view_jingle_bells.py        # 88 键《Jingle Bells》3D 演奏查看器
├── README.md
└── TODO.md
```

## 参考资料

- **灵感与方法论来源（Jiayi Weng / [@Trinkle23897](https://x.com/Trinkle23897)）**：
  - X 原贴：[Jiayi Weng (@Trinkle23897) — 365 字节无神经网络 Dex5-S 转笔](https://x.com/Trinkle23897/status/2137789994047852852)
  - 博客原文：[Beating Neural Nets with Code](https://trinkle23897.github.io/beating-neural-nets/)
  - 开源仓库：[Trinkle23897/beating-neural-nets/unitree](https://github.com/Trinkle23897/beating-neural-nets/tree/main/unitree)（`eval.py`、`365b.py` 与 `prompts/unitree/`）
- **Unitree 官方 Dex5-S 模型与参数**：
  - URDF 与 STL 网格：[unitreerobotics/unitree_ros (`dex5_s`)](https://github.com/unitreerobotics/unitree_ros/tree/aba18f45d1bc4398b9e78293c63f4e2e6c520b71/robots/dexterous_hand_description/dex5_s)
  - 关节 SysID 参数：[unitreerobotics/unitree_dex5s_pen_spin](https://github.com/unitreerobotics/unitree_dex5s_pen_spin/tree/c94e1e8496f743f469d14475475166b14923747c)
- **真实三角钢琴采样音源**：
  - [Salamander Grand Piano (Yamaha C5)](https://github.com/Tonejs/audio/tree/master/salamander) — Alexander Holm 录制（[CC BY 3.0](https://creativecommons.org/licenses/by/3.0/)），Web MP3 分发自 Tone.js Audio 仓库。
