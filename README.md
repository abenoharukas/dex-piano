# dex-piano — Unitree Dex5-S 虚拟灵巧手弹 88 键钢琴（MuJoCo / 无神经网络）

基于 **MuJoCo 物理引擎** 与 **Unitree Dex5-S 官方 22 自由度灵巧手**，在 **完整 88 键（A0–C8）独立铰链钢琴** 上，用纯代码启发式控制（零神经网络、零人类示范）实现真实物理接触按键与实时钢琴发声。

## 一键运行（`uv` + `Makefile`）

本仓库使用 **`uv`** 管理 Python 3.12 环境，所有常用操作都封装在 [Makefile](Makefile) 中：

```bash
make help    # 查看所有命令
make setup   # 用 uv 安装/同步依赖（mujoco, numpy, sounddevice）
make build   # 生成 MuJoCo 场景（单独机械手 / 4键 MVP / 完整 88 键钢琴）
make play    # 打开 3D 窗口，五指在 88 键钢琴上实时弹奏《Jingle Bells》（带声音）
make test    # 运行全部无窗口物理与精度回归测试
make demo    # 打开阶段 1A 单指按 C4 近景演示
```

> macOS 提示：`make play` / `make demo` 会自动解析 `uv` 独立版 Python 的 `libpython3.12.dylib` 并切换到 `mjpython` 启动原生 3D 窗口，无需手动配置环境变量。
> 窗口操作：**左键拖拽**旋转、**右键拖拽**平移、**滚轮**缩放、按 **`[` / `]`** 切换预设机位（自由视角 / `full_piano` 全景 / `overview` / `hand_closeup` 近景 / `top_view` 俯视）、**空格**暂停/继续。

## 场景与物理特性

- **完整 88 键大钢琴**（[dex5s_piano_88.xml](scene/dex5s_piano_88.xml)）：`A0`（MIDI 21）到 `C8`（MIDI 108），共 **52 个白键 + 36 个黑键**，全部独立后端铰链、质量、限位、回弹弹簧与阻尼；中央 C（`C4`）位于 `x = 0`，总宽 `1.22 m`。
- **Unitree Dex5-S 右手**（22 自由度 + 三轴手腕滑轨 `wrist_x/y/z`，共 113 自由度、25 执行器）：模型与 45 个机械/硅胶指腹 STL 网格来自官方 [`unitreerobotics/unitree_ros`](https://github.com/unitreerobotics/unitree_ros/tree/aba18f45d1bc4398b9e78293c63f4e2e6c520b71/robots/dexterous_hand_description/dex5_s)（BSD-3-Clause），关节动力学参数来自 [`unitreerobotics/unitree_dex5s_pen_spin`](https://github.com/unitreerobotics/unitree_dex5s_pen_spin/tree/c94e1e8496f743f469d14475475166b14923747c)，详见 [SOURCE.md](assets/dex5s_right/SOURCE.md)。
- **纯物理接触发声**（[piano_audio.py](src/piano_audio.py)）：仅当 MuJoCo 琴键铰链被硅胶指腹真实压过阈值时才触发 `sounddevice` 44.1 kHz 复音合成器并点亮金色键面，绝不按乐谱假发声。

## 实测验收结果（`make test`）

1. **88 键《Jingle Bells》五指弹奏（51 音，±80 ms 窗口）**
   - 命中率（Recall）：`51/51 (100.0%)`
   - 邻键 / 黑键误触（含 `B3` 左侧相邻键）：`0`
   - 起音时机误差：平均 `< 5 ms`
   - 物理健康度：最大穿透 `0.33 mm`，关节越限 `0`，求解器告警 `0`，悬空测试 `0` 触发
2. **阶段 1A 单指按 C4 回归测试**
   - 连续 10 次按 `C4`：`Note On = 10`、`Note Off = 10`、邻键误触 `0`、悬空 `0` 触发、偏移一键准确检出 `D4`

## 目录结构

```text
dex-piano/
├── Makefile                 # 一键命令入口（setup / build / play / demo / test）
├── pyproject.toml           # uv 项目依赖定义
├── uv.lock                  # 锁定依赖版本
├── assets/dex5s_right/      # 官方 Dex5-S URDF、45 STL 网格、SysID 参数与许可
├── scene/
│   ├── build_scene.py       # MJCF 场景生成器
│   ├── dex5s_hand_only.xml  # 单独机械手
│   ├── dex5s_piano_mvp.xml  # 阶段 1A 4 键小场景
│   └── dex5s_piano_88.xml   # 完整 88 键大钢琴场景
├── src/
│   ├── press_demo.py        # 阶段 1A 单指按键策略与日志
│   ├── jingle_bells.py      # 88 键五指启发式策略与独立评测器
│   └── piano_audio.py       # 实时物理接触触发钢琴音源
├── tests/
│   ├── test_stage1a.py      # 阶段 1A 无窗口回归测试
│   └── test_jingle_bells.py # 88 键《Jingle Bells》无窗口回归测试
├── view_demo.py             # 阶段 1A 3D 查看器
├── view_jingle_bells.py     # 88 键《Jingle Bells》3D 演奏查看器
├── README.md
└── TODO.md
```
