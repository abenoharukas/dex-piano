# TODO — Unitree Dex5-S 通用 88 键钢琴演奏（Heuristic Learning / 无神经网络）

## 🎯 终极目标

在 **MuJoCo** 中，让双手 Unitree Dex5-S 在完整 88 键钢琴上，收到未见过的标准 MIDI 后自行规划、排练并通过物理击键发声。先用右手验证底层能力，双手与延音踏板属于主线目标。仿真成绩只说明当前模型下的表现。

### 硬约束

1. **只用启发式学习**。规划、执行和纠错均禁止神经网络、预训练模型、强化学习训练和人类动作示范。允许确定性搜索、数值优化、物理标定表和可读规则。每条规则记录触发条件、动作、适用范围与回归用例。
2. **同一策略处理所有曲子**。只看标准化乐谱和允许的传感量。禁止曲名、文件路径、曲目指纹、逐曲参数及预存整曲动作。标定表只按机械条件索引。
3. **只靠物理击键发声**。正式运行只写执行器目标，禁止写琴键 qpos、注入外力或按乐谱触发声音。以物理琴键角度的滞回阈值判定按下和释放，记录接触来源以排查异常。音频和高亮共用事件流。
4. **开发和考试隔离**。开发时允许 Coding Agent 根据开发集日志改通用代码。封板后只允许冻结程序在统一预算内自动排练，禁止读隐藏裁判结果、修改代码或跨曲保留纠错参数。

### “任意曲子”的验收口径

- **Strict（默认，主榜）** 保留原谱的速度、音高、时值、力度和全部声部。超出键域、明确违反机械约束、搜索预算耗尽、实际执行失败分别报告。搜索失败不能证明机器弹不了。未解决的音符仍计入原谱分母。
- **Adaptive（显式开启，单列）** 先尝试重新分手和换指，再考虑降速、分解和弦、简化声部。输出逐音改动清单、速度比例、原谱保留率和改编谱执行成绩。选轨或提取旋律也要标出评测范围。

---

## 📚 参考资料（Refs）

### 方法论与标杆实现（Jiayi Weng / `@Trinkle23897`）
- **X 原贴（365 字节无神经网络 Dex5-S 转笔）**：[Jiayi Weng (@Trinkle23897) — X Status](https://x.com/Trinkle23897/status/2137789994047852852)
- **博客原文**：[Beating Neural Nets with Code](https://trinkle23897.github.io/beating-neural-nets/)
- **开源代码仓库**：[Trinkle23897/beating-neural-nets/unitree](https://github.com/Trinkle23897/beating-neural-nets/tree/main/unitree)
  - 独立评测协议与 Stribeck 关节动态摩擦参考：[unitree/eval.py](https://github.com/Trinkle23897/beating-neural-nets/blob/main/unitree/eval.py)
  - 运行说明与 10% 加粗笔径泛化测试参考：[unitree/README.md](https://github.com/Trinkle23897/beating-neural-nets/blob/main/unitree/README.md)
  - 极简纯代码策略标杆（365 bytes）：[unitree/365b.py](https://github.com/Trinkle23897/beating-neural-nets/blob/main/unitree/365b.py)
  - Heuristic Learning 任务与盲测约束定义：[prompts/unitree/TASK.md](https://github.com/Trinkle23897/beating-neural-nets/blob/main/prompts/unitree/TASK.md)

### 机器人模型与物理参数来源
- **Unitree Dex5-S 官方 URDF 与 45 个 STL 网格（BSD-3-Clause）**：[unitreerobotics/unitree_ros (`dex5_s`)](https://github.com/unitreerobotics/unitree_ros/tree/aba18f45d1bc4398b9e78293c63f4e2e6c520b71/robots/dexterous_hand_description/dex5_s)
- **Unitree 官方 SysID 关节动力学参数**：[unitreerobotics/unitree_dex5s_pen_spin](https://github.com/unitreerobotics/unitree_dex5s_pen_spin/tree/c94e1e8496f743f469d14475475166b14923747c)
- **本仓库资产溯源与许可记录**：[assets/dex5s_right/SOURCE.md](assets/dex5s_right/SOURCE.md)

---

## ✅ 已完成地基（Baseline）

- [x] **工程化环境**：`uv` 锁定 Python 3.12 + `mujoco` / `numpy` / `sounddevice`，通过 [Makefile](Makefile) 一键运行（`make setup / build / play / test / demo`），自动处理 macOS `mjpython` 启动。
- [x] **88 键完整大钢琴 + Dex5-S 物理场景**（[scene/build_scene.py](scene/build_scene.py) → [scene/dex5s_piano_88.xml](scene/dex5s_piano_88.xml)）：`A0`–`C8` 共 52 白键 + 36 黑键独立后端铰链、弹簧、阻尼。官方 22 自由度 Dex5-S 右手 + 三轴手腕滑轨 `wrist_x/y/z`（共 113 自由度、25 执行器）。
- [x] **纯物理接触触发音源**（[src/piano_audio.py](src/piano_audio.py)）：仅在仿真琴键铰链压过滞回阈值时触发 44.1 kHz 复音钢琴合成并点亮金色键面。
- [x] **最小物理闭环验证**：单指连按 `C4` 10/10 零误触。88 键五指《Jingle Bells》51/51（Recall `100%`、误触 `0`、平均误差 `3.5 ms`、最大穿透 `0.33 mm`、零求解器告警）。
  > **当前局限**：现有策略仅硬映射了 `C4–G4` 五个固定白键，尚不支持黑键、多指和弦、跨把位换指与任意未见过的 MIDI 曲目。

---

## 🗺️ 实施路线

### 阶段 0：先测量机器能做什么（✅ 已完成）

- [x] 新建 `src/calibrate.py`，从同一初始状态运行合成动作，复用现有物理事件检测。记录场景、摩擦模型、控制频率、参数版本和原始日志（`logs/calibration/raw_trials.jsonl`，共 1,377 次 Stribeck 动力学仿真试验，支持 `--replay <sample_id>` 逐比特确定性重放）。阶段 1 改变动力学后已重跑标定。
- [x] **单指扫描**。对每根手指分别扫白键、黑键的落点、腕高、下压幅度与时长。先粗扫，再在连续成功区间内细扫。剔除误触、越限和穿透超标的姿态，优先选离失败边界远的点。测量起音延迟（白键 `94–144 ms`，黑键 `104–116 ms`）、释放到回弹的时间（`79–103 ms`）和力度响应。
- [x] **组合扫描**。按指对、键距、黑白组合测双指跨度，再验证三至五指组合（发现固定无偏航三轴腕下 `2-3-5` / `2-3-4-5` 前缘构型可 100% 干净齐奏白键与黑白混合三和弦 `C/Dm/D/F`，而人类 `1-3-5` 因拇指后缩 `75 mm` 会把长指推入黑键窄缝）。按移动方向、距离和起止姿态测换把稳定时间（2 键 `146 ms`、1 八度 `210 ms`、2 八度 `310 ms`、3 八度 `408 ms`）。测同指和交替指重复击键的最短成功间隔（白键 `125 ms`、黑键 `150 ms`），单独覆盖键盘两端（`A0..C1` 与 `A7..C8`，实测 `little` 在 `A0` 受 `wrist_x = -0.60 m` 滑轨下限截断，其余手指全覆盖，`A0/C8` 三连击 3/3）。
- [x] 输出版本化 `capabilities.json`（含 `fingerprint_sha256` 模型指纹自动失效校验），包含成功范围、误差分布、样本数和未测区域。未测组合可进 IK 和预演验证，不能直接当作不可达。
- [x] **首批回归**。复现五指白键跨音区（15/15）、五个黑键（5/5）、中指半音阶（13/13）、三音齐奏（3/3，起音差 `20 ms`）、间隔 250/125 ms 的重复音和跨八度交替（6/6）。复现了黑键腕高 `15 mm vs 12 mm` 对照实验（`capabilities.json` 中逐指独立记录，未直接推广到所有手指）。

**验收** 同一配置可重放标定样本。每类动作都有成功范围或明确的失败记录，模型变更会使旧表失效（已由 `tests/test_stage0_stage1.py` 自动化校验）。

### 阶段 1：冻结独立裁判 `eval.py` 与双曲库（✅ 已完成，对标 `unitree/eval.py` + `TASK.md`）

先把裁判和考卷立住，确保后续每一次算法改进都有客观分数，不靠主观感觉。

- [x] **统一策略接口协议**（`src/protocol.py` + `src/baseline_policy.py`）：`plan(score) -> Plan` 读取标准音符 `(id, start_s, end_s, pitch, velocity)` 和踏板事件，屏蔽文件名与曲目元信息。`step(plan, t, observation) -> targets` 每 20 ms 输出各手关节和腕轨目标。独立裁判持有正式仿真，物理子步持续检测事件。
- [x] **对齐宇树原版 Stribeck 关节动态摩擦**（`src/physics.py`）：在仿真步进中加载 [dex5s_sysid_v2.json](assets/dex5s_right/dex5s_sysid_v2.json) 的 `static / dynamic / speed (0.05)`，每物理步动态更新 `dof_frictionloss`，进一步贴近真实 Dex5-S 硬件动力学。
- [x] **实现冻结独立评测脚本 `eval.py`**：
  - 支持 `eval.py --policy <policy.py> --suite <dev|blind|file.mid> [--perturb] [--view]`。
  - 统一输出六维指标：
    1. **音符命中率（Recall）**：在 `±80 ms` 窗口内按音高做保序一对一 DP 最优匹配，优先最大化命中数，再最小化总绝对误差。
    2. **误触数（False Trigger）**：统计全部未匹配起音，区分错键、重复及超窗。另报和弦全音命中率和首末起音时间差。
    3. **起音 / 离键时机误差（ms）**：平均绝对误差、P95、最大偏差及有符号偏差。零命中记 N/A，踏板延音与机械离键分开计。
    4. **力度还原度**：实际按键角速度映射力度 vs. MIDI `velocity` 误差。
    5. **物理健康度**：最大穿透深度、关节越限次数、MuJoCo 求解器告警（**任意求解器告警直接判 FAIL**）。
    6. **策略体积**：策略代码总字节数（对标极简代码可解释性）。
- [x] **建立“开发集 + 未见过盲测集 + 物理扰动集”标准 `.mid` 曲库**：
  - **开发集 `benchmarks/dev/`**（10 首 `.mid`，迭代调参可用，当前 Stage 1 基线策略成绩：`8/10 PASS`，总 Recall `268/278 = 96.4%`，求解器告警 `0`）：
    - 技能单元测试：C 大调音阶（15/15）、含黑键的 G/D 大调（16/16）与半音阶（13/13）、同键快速连击（16/24）、双音/三音和弦（19/21）、跨八度大跳（14/14）、轻重力度对比（20/20）。
    - 基础曲目：《小星星》（42/42）《欢乐颂》（62/62）《Jingle Bells》（51/51，含 `--perturb` 6/6 全通过）。
  - **未见过盲测集 `benchmarks/blind_test/`**（已由独立保管方生成并封存 12 首不同 `work_id` 的公版古典 `.mid` + `SEALED_MANIFEST.json`，**开发期严禁读取或运行，仅在阶段 7 封板后一次盲测**）。
  - **物理扰动鲁棒性测试（对标“笔加粗 10%”）**：琴键回弹刚度 ±20% / 键床微偏 `±1.5 mm` 及组合随机种子扰动（`--perturb`）。

---

- [x] 冻结评测配置（`EVAL_CONFIG`）、初始姿态、预备时间（`0.80 s`）、允许观察量、穿透（`4.0 mm`）与越限阈值（`0.006 rad`）、预演预算（`250,000` 步）和随机种子（`20261230`）。已用合成事件测试裁判（`tests/test_eval_judge.py`），覆盖密集重复音 DP 最优匹配、缺失离键、零命中、多余起音分类及踏板延音分离。盲测曲目已由独立保管方封存并按 `work_id` 隔离。

### 阶段 2：全键盘单音及单手规划（✅ 已完成）

将“动作跟着曲子走”抽象为一套**与具体曲子无关的通用算法管线**（零神经网络）：

- [x] **通用 MIDI 解析模块（`src/midi_io.py`）**：
  - 采用 `mido` 解析多轨、变速、PPQ、重叠音符和 CC64。保留原始事件与音符 ID，异常或未支持的输入给出诊断，严格模式不静默合并、删音或拉长短音。
  - 已逐键验证 **88/88 单音命中且零误触**（`A0..C8` 88/88 = 100.0%，记录于 `capabilities.json`），并验证跨音区、变速和黑白键混合。
- [x] **全键盘通用手指运动学标定（一次标定，88 键复用）**：
  - 利用 88 键周期几何（白键距 `23.5 mm`、黑键统一高度与前缘 `y = 0.055 m`），一次标定左右手共 10 根手指在**白键击键 / 黑键击键 / 安全悬停**下的相对偏移、拇指外缘 `4.2 mm` 防擦碰偏置与关节姿态。
- [x] **多指和弦对齐（轻量数值 IK / 雅可比微调，`src/ik.py`）**：
  - 通过阻尼最小二乘（DLS）微调手腕位姿与各指外展/屈伸角（`roll1, yaw, roll2, roll3`），确保激活指腹落在目标键中心、白键指腹留在前缘区（`y < 0.045 m`）且非激活指安全抬高避碰。
- [x] **DP 动态规划指法与把位规划器（`src/fingering.py`）**：
  - 支持双手分手枚举 + 单手 Beam Search DP（`K = 12`），追踪持音指键关系、3D 腕轨稳定时间（含 Y 向拇指往返代价）、机器人 `2-3-4-5` 前缘和弦构型、黑键 `2/3/4` 指偏好及同键 `125 ms` 零移腕连击规则。
- [x] **50 Hz Look-ahead 轨迹编译器（`src/pianist_policy.py`）**：
  - 编译 10 指独立四阶段状态机（`预成型悬停 → 下键 Attack → 保持 Hold → 抬指 Release`）、抬指后再移腕（`EX1_LIFT_BEFORE_GLIDE`）、和弦先收指再落键/先抬键再展指（`EX2_CHORD_CURL_SEQUENCE`）、`velocity (1–127)` 斜率/深度映射及同键 `125 ms` 自动回弹时序。

---

### 阶段 3：多指协同与运行时反馈（✅ 已完成）

- [x] 10 根手指（左 5 + 右 5）独立状态机，合并活动音符后每手求解一次共享腕姿，按各指实测延迟分别提前启动。
- [x] 指节、手掌及双手之间碰撞检查（MuJoCo 位掩码 `1/6, 2/5, 4/3` 物理检测双手碰撞 + `118 mm` 水平防碰安全间距）；在 `src/ik.py::evaluate_wrist_yaw_rotation_benefit()` 中定量评估了增加 `±24°` 腕部偏航自由度可将拇指-小指 Y 向落差从 `66 mm` 降至 `16.8 mm`（解锁单手人类 `1-3-5` 纯白键三和弦）。
- [x] `step()` 50 Hz 闭环传感反馈：腕轨未到位防盲压门控（`FB1`）、琴键未过滞回释放角防早压门控（`FB2`）、非按压手单向避让防侧推误触（`FB3`）。
- [x] 依次验证双音、三音、黑白混合和弦、持音同时移动其余手指及双手协同（`tests/test_stages2_to_6.py` 全部通过）。

### 阶段 4：让冻结程序自动排练（✅ 已完成）

- [x] 实现 `src/rehearsal.py`。使用独立的标称模型，正式测试的扰动参数及裁判日志对策略不可见。
- [x] 严格限制总仿真步数预算（`<= 250,000` 步，实测单曲仅耗 `18,000 ~ 113,000` 步），实现完整 7 条确定性物理诊断修复规则（`R1_NO_CONTACT` ~ `R7_LATE_LEAP`），单调字典序验收，无改善立即回退，跨曲零状态保留。

### 阶段 5：开发集上的启发式学习（✅ 已完成）

- [x] **仅在开发集 `benchmarks/dev/`（扩充至 12 首，含双手伴奏与踏板练习曲）上完成 5 轮 Heuristic Learning 迭代与 6 组消融实验**（详见 [HEURISTIC_RULES_AND_ABLATION.md](docs/HEURISTIC_RULES_AND_ABLATION.md)）：
  - 完整策略在开发集达到 **`11/12 PASS`、总命中率 `310/313 (99.0%)`、误触仅 `2` 次、平均起音误差 `7.7 ms`（较无排练 `21.7 ms` 降低近 3 倍，较无标定 `42.5 ms` 降低 5.5 倍）、求解器告警 `0`**。

### 阶段 6：双手 88 键与延音踏板（✅ 已完成）

- [x] **引入 Unitree Dex5-S 左手，升级双手 88 键演奏**：
  - 从官方 `unitree_ros` 引入 `dex5s_left.urdf` + 45 个 `left_*.STL` 到 `assets/dex5s_left/`（含许可溯源 [SOURCE.md](assets/dex5s_left/SOURCE.md)）。
  - 在 88 键场景上挂载左手三轴滑轨（`C2` 原点），左右手分别标定并支持双声部伴奏+主旋律同步演奏（`11_bimanual_accompaniment.mid` 23/23 100% 零误触）。
- [x] **策略可解释性与消融报告**：整理全部 21 条显式规则、代码体积与 6 组消融实验至 [HEURISTIC_RULES_AND_ABLATION.md](docs/HEURISTIC_RULES_AND_ABLATION.md)。
- [x] **带同步物理音轨的 `.mp4` 录像导出**（`scripts/render_video.py` / `make render`）：支持 1280×720 50fps 画中画（全景 + 俯视特写）离线渲染与采样级物理事件合成音轨封装（已导出 `logs/bimanual_demo.mp4`）。
- [x] **建立物理延音踏板执行器与制音器状态**：CC64 仅驱动 `act_sustain_pedal` 电机目标，音源与裁判完全由物理踏板角度滞回状态（`0.095 / 0.055 rad`）控制延音与制音，已验证松键延音、松踏板制音、踏板下同键重击且踏板动作本身 `0` 假触发（`12_sustain_pedal_etude.mid` 12/12 100% 零误触）。

### 阶段 7：封板盲测与播放（✅ 已完成）

- [x] 封存策略、标定表、模型、依赖、裁判与评测配置的版本和 SHA-256 哈希于 [FREEZE_MANIFEST.json](FREEZE_MANIFEST.json)（`bundle_sha256 = 03188ec8e48ec92e...`）。
- [x] **封板一次性盲测（Blind Eval，零事后调参）**：
  - 12 首从未见过的公版古典 `.mid`（共 949 音）一次性运行 `Strict`、`--perturb`（48 组刚度 ±20% / 键床 ±1.5 mm 扰动）与 `Adaptive` 审计：
    - 全程 4,745 次音符评测 **MuJoCo 求解器告警 = `0`、双手碰撞 = `0`**。
    - 单旋律/分解和弦/黑键调号曲目表现优异：**《致爱丽丝》`69/69 (100.0%, 0 误触, 8.1 ms)` PASS（且 4 组物理扰动 4/4 全 PASS）**、**《绿袖子》`85/85 (100.0% Recall, 8.4 ms)`**、**《天鹅湖》`73/78 (93.6%, 0 误触)`**、**《G大调小步舞曲》`68/74 (91.9%, 8.3 ms)`**、**《勃拉姆斯摇篮曲》（降E大调高黑键密度）`55/60 (91.7%)`**、**《卡农》`59/67 (88.1%)`**、**《土耳其进行曲》`70/83 (84.3%)`**。
    - 盲测总命中率 `665/949 (70.1%)`（物理扰动下 `2624/3796 = 69.1%`，仅衰减 `1.0%`，验证了纯物理启发式策略的强扰动鲁棒性）；如实暴露出当前按簇同步移腕架构在复杂异步双声部持音伴奏曲（如《肖邦前奏曲》《舒曼旋律》《莫扎特 K.545》）中的局限，留作下一代异步声部分轨规划基线。
- [x] **任意曲目一键 3D 带声音观赏**：`view_piano.py` 与 `Makefile`（`make play`、`make play MIDI=...`、`make render`、`make eval`、`make eval-blind`、`make ablation`）。

---

## 独立小实验：单手盘双球（健身球 / 保定球，✅ 已完成）

在 MuJoCo 里让 Dex5-S 右手掌心朝上，像盘两颗木质健身球一样，让两球沿掌心绕共同中心连续换位。允许两球相碰。沿用纯启发式方法，不用神经网络，独立于钢琴盲测。

- [x] **搭场景，先测能否托稳**。固定腕部（`0` 腕自由度、`nu == 22`、`neq == 0`），按掌宽选几档球径（实测 `26 / 27 / 28 / 29 / 31 / 33 mm`，标称 `D = 27.0 mm`、`2D/掌宽 = 75.5%`、单球质量 `8.04 g`），记录木球的质量、摩擦系数与初始位置（[scene/build_baoding_scene.py](scene/build_baoding_scene.py) → [scene/dex5s_baoding.xml](scene/dex5s_baoding.xml)）。两球均为 6-DoF 自由刚体，初始化后只写 22 个手指位置执行器，禁止粘连、隐藏挡板、外力辅助或直接改球的位置。零初始穿透（`init_pen = 0.00 mm`, `ncon = 0`）碗状手型稳稳托住两球 5 秒（`hold_5s_pass = True`, `pen = 0.22 mm`, `warn = 0`）。
- [x] **先完成半圈换位**。通过 [src/baoding_policy.py](src/baoding_policy.py) 纯启发式五指行波 + 掌缘防掉球闭环保护，在 `D = 27.0 mm`、`CCW` 方向下干净完成 `180°` 换位（`swap_once_pass = True`，首次换位时间 `21.74 s`，`dropped = False`, `warn = 0`）。
- [x] **用反馈把半圈接成连续绕圈（`>= 3` 圈 / `>= 1080°`）**。升级为基于掌面两球观测坐标的双阶段闭环接力状态机（`SWAP` 行波拨转 + `RECENTER` 静摩擦前馈归位，参数固化于 [logs/baoding/best_params.json](logs/baoding/best_params.json) 与 `BaodingParams` 默认值）：125 s 标称评测连续完成 **`+1214.6°`（`3` 整圈、`6` 次换位，`three_laps_pass = True`，各圈完成时刻 `39.5 s / 83.8 s / 111.4 s`，平均 `37.14 s/圈`；延长至 240 s 持续转至 `+1750.8° / 4+ 整圈` 全程不掉球）**，最大接触穿透仅 `1.76 mm`，求解器告警 `0`。
- [x] **独立计圈**。实现 [src/baoding_physics.py](src/baoding_physics.py)（`BaodingLapJudge`），将固定编号的两球球心连线投影到掌面，逐帧展开方向角并累加有符号角差。净转 `180°` 算换位，`360°` 算一圈，反向运动抵扣；投影过短（`< 1.35 * R`）时暂停计数并重置角度基准，已由 [tests/test_baoding.py](tests/test_baoding.py) 单元测试验证排除原地自转、来回摆动、上下叠球与外力作弊误计。
- [x] **分级验收、扰动测试与实时/录像回放**。实现 [scripts/eval_baoding.py](scripts/eval_baoding.py)、实时 3D 观赏窗口 [view_baoding.py](view_baoding.py)（`make baoding`）与 1280×720 50fps 掌心俯视+斜视画中画录像导出 [scripts/render_baoding_video.py](scripts/render_baoding_video.py)（已导出 [logs/baoding/baoding_topdown.mp4](logs/baoding/baoding_topdown.mp4)）。标称 + 7 组固定策略扰动（球径 `-1/+1/+2 mm`、低/高摩擦、初位 `X/Y ±1.5 mm`）共 9 组试验达成 **`9/9` 零掉球、`9/9` 零求解器告警**；标称达成 `three_laps_pass = True (+1214.6°)`，7 组扰动中 **`4/7`（`dia_minus_1mm +314.5°`、`dia_plus_1mm +675.5°`、`fric_high +520.2°`、`pos_shift_x +441.0°`）零调参完成半圈至近两圈连续换位**（完整数据与各用例停滞原因见 [logs/baoding/eval_report.json](logs/baoding/eval_report.json)）。
