# dex-piano — Unitree Dex5-S 双手通用 88 键钢琴演奏（MuJoCo / Heuristic Learning / 无神经网络）

基于 **MuJoCo 物理引擎** 与 **双手 Unitree Dex5-S 官方 22 自由度灵巧手（左 + 右共 44 关节自由度）+ 物理制音延音踏板**，在 **完整 88 键（A0–C8）独立铰链钢琴** 上，用纯代码启发式学习（**零神经网络、零强化学习、零人类示范**）对任意标准 MIDI 自动完成双手分手、Beam-Search 动态规划指法、DLS 数值逆运动学、标称物理模型自动排练与 50 Hz 闭环传感物理击键发声。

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
make test         # 运行全部无窗口物理、裁判、标定重放与精度回归测试
make demo         # 打开阶段 1A 单指按 C4 近景演示
```

> macOS 提示：`make play` / `make demo` 会自动解析 `uv` 独立版 Python 的 `libpython3.12.dylib` 并切换到 `mjpython` 启动原生 3D 窗口，无需手动配置环境变量。
> 窗口操作：**左键拖拽**旋转、**右键拖拽**平移、**滚轮**缩放、按 **`[` / `]`** 切换预设机位（自由视角 / `full_piano` 全景 / `overview` / `hand_closeup` 近景 / `top_view` 俯视）、**空格**暂停/继续。

## 场景与物理特性

- **完整 88 键大钢琴**（[dex5s_piano_88.xml](scene/dex5s_piano_88.xml)）：`A0`（MIDI 21）到 `C8`（MIDI 108），共 **52 个白键 + 36 个黑键**，全部独立后端铰链、质量、限位、回弹弹簧与阻尼；中央 C（`C4`）位于 `x = 0`，总宽 `1.22 m`。
- **Unitree Dex5-S 右手 + 原版 Stribeck 动态关节摩擦**（22 自由度 + 三轴手腕滑轨 `wrist_x/y/z`，共 113 自由度、25 执行器）：模型与 45 个机械/硅胶指腹 STL 网格来自官方 [`unitreerobotics/unitree_ros`](https://github.com/unitreerobotics/unitree_ros/tree/aba18f45d1bc4398b9e78293c63f4e2e6c520b71/robots/dexterous_hand_description/dex5_s)（BSD-3-Clause），关节 SysID 参数与每步动态 Stribeck 摩擦公式 `dynamic + (static - dynamic) * exp(-(qvel/speed)^2)` 来自 [`unitreerobotics/unitree_dex5s_pen_spin`](https://github.com/unitreerobotics/unitree_dex5s_pen_spin/tree/c94e1e8496f743f469d14475475166b14923747c) 与 [`unitree/eval.py`](https://github.com/Trinkle23897/beating-neural-nets/blob/main/unitree/eval.py)，详见 [SOURCE.md](assets/dex5s_right/SOURCE.md)。
- **纯物理接触发声**（[piano_audio.py](src/piano_audio.py)）：仅当 MuJoCo 琴键铰链被硅胶指腹真实压过阈值时才触发 `sounddevice` 44.1 kHz 复音合成器并点亮金色键面，绝不按乐谱假发声。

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

## 目录结构

```text
dex-piano/
├── Makefile                 # 一键命令入口（setup / build / calibrate / eval / play / test）
├── eval.py                  # 阶段 1 冻结独立裁判（六维指标 / 物理扰动 / 实时 3D 观赏）
├── capabilities.json        # 阶段 0 版本化机器人物理能力标定表（含模型 SHA-256 指纹）
├── pyproject.toml           # uv 项目依赖定义（mujoco, numpy, sounddevice, mido）
├── uv.lock                  # 锁定依赖版本
├── assets/dex5s_right/      # 官方 Dex5-S URDF、45 STL 网格、SysID v2 参数与许可
├── benchmarks/
│   ├── dev/                 # 开发集（10 首技能单测与基础曲目 .mid）
│   └── blind_test/          # 独立封存盲测集（12 首公版古典 .mid，开发期隔离禁读）
├── scene/
│   ├── build_scene.py       # MJCF 场景生成器
│   ├── dex5s_hand_only.xml  # 单独机械手
│   ├── dex5s_piano_mvp.xml  # 阶段 1A 4 键小场景
│   └── dex5s_piano_88.xml   # 完整 88 键大钢琴场景
├── scripts/
│   ├── build_dev_benchmarks.py # 开发集标准 .mid 生成器
│   └── seal_blind_benchmarks.py# 盲测集封存与校验脚本
├── src/
│   ├── physics.py           # 88 键几何、Stribeck 动态摩擦、物理扰动与滞回事件检测
│   ├── protocol.py          # 冻结评测配置与统一 plan/step 策略接口协议
│   ├── midi_io.py           # 基于 mido 的多轨变速/CC64 标准 MIDI 解析与写出
│   ├── calibrate.py         # 阶段 0 单指/组合物理扫描、首批回归与样本重放
│   ├── baseline_policy.py   # 阶段 1 全键盘参考启发式策略
│   ├── press_demo.py        # 阶段 1A 单指按键策略与日志
│   ├── jingle_bells.py      # 88 键五指《Jingle Bells》独立闭环演示
│   └── piano_audio.py       # 实时物理接触触发钢琴音源
├── tests/
│   ├── test_stage1a.py      # 阶段 1A 无窗口回归测试
│   ├── test_jingle_bells.py # 88 键《Jingle Bells》无窗口回归测试
│   ├── test_eval_judge.py   # 独立裁判 DP 匹配与合成边界事件单元测试
│   └── test_stage0_stage1.py# Stribeck 公式、协议隔离、标定失效与重放测试
├── view_demo.py             # 阶段 1A 3D 查看器
├── view_jingle_bells.py     # 88 键《Jingle Bells》3D 演奏查看器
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
