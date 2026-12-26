# DefectScope v1 设计草案

- 日期：2026-12-26
- 目标：从实验 STEM 图像恢复体相（3D bulk）晶体结构，最终以 SIREN 作为缺陷识别基座。
- 状态：设计确认稿，待补充真实样例与已知相/候选库信息后进入实现。

## 1. 目标与边界

DefectScope 是一个面向实验电子显微图像的结构重建与缺陷分析平台。它不替代 SIREN，而是在 SIREN 前面增加两步：

1. 图像 → 体相候选结构；
2. 体相候选结构 → 适合 SIREN 分析的周期超胞。

SIREN 只负责最后的缺陷识别与结构文件标注。

### 1.1 必须明确的物理边界

单张 STEM 图像是三维结构的二维投影，不能唯一恢复一般三维体相晶体。相同投影可能对应不同的堆垛、层序、z 坐标和缺陷深度。因此 v1 不声称从单张图“唯一解出”任意未知 3D 结构，而采用：

> 图像分析 + 3D 候选生成/检索 + 投影一致性评分 → 输出带置信度排序的 3D 候选结构。

可用的 3D 先验包括：

- 用户提供的候选 CIF、空间群或已知材料；
- 本地 CIF/结构数据库按化学式和空间群检索得到的候选；
- 后续加入的多倾角/倾转系列（tilt series）或三维重构数据；
- 后续加入的生成式 3D 晶体模型。

如果只有一张投影且没有任何候选/先验，DefectScope 输出的是候选集和置信度，不是唯一答案。

### 1.2 当前硬件约束

当前调试机器没有可用 CUDA GPU（`torch.cuda.is_available()` 为 false）。因此 v1 的主链路必须 CPU 可运行：

- 图像处理、2D 晶格/原子列检测、候选检索和几何评分使用 CPU；
- 可选的深度模型（AutoMat MOE-DIVAESR、STEM2Crystal SCCD/MicroscopyGPT 等）作为独立 GPU 适配器，不阻塞主链路；
- `abTEM` 多 slice 投影模拟作为可选评分后端，CPU 上可用于小晶胞/少量候选。

## 2. 技术路线

### 2.1 参考仓库的使用方式

- **STEM2Crystal-Bench**：作为图像→结构模块的评测协议和 `Method` 接口参考；其 synthetic 数据主要是 2D slab，real5 是 2D 单层，不把它当作体相重建后端。
- **AutoMat**：参考其分阶段 harness、artifact 目录、图像质量评估、置信度报告和本地浏览器 demo；其模板库和主 MOE 权重不属于仓库内容，且主要面向 2D 材料，因此作为可选适配器而非核心依赖。

### 2.2 v1 主流程

```text
图像 + 标尺 + 化学式/元素 + 成像模式 + 可选候选 CIF/空间群
        ↓
图像预处理：去噪、背景、对比度、扫描畸变/质量检查
        ↓
2D 图像分析：原子列检测、2D 晶格、投影方向候选
        ↓
3D 候选生成：用户 CIF / 本地 CIF 库 / 后续生成模型
        ↓
投影一致性评分：晶格几何、原子列强度、可选 abTEM 模拟匹配
        ↓
排序候选 3D CIF + 置信度
        ↓
构建与图像对应的周期超胞（SIREN-ready）
        ↓
SIREN 缺陷识别 → 3D/投影缺陷叠图 + extxyz/CIF/JSON
```

### 2.3 图像到结构的关键设计

输出不能只有一个理想晶胞，而应至少包含：

- `image_atoms`：图像坐标系下的原子列/原子位置及强度；
- `lattice_2d`：图像平面的晶格基矢和标尺；
- `candidate_structures`：一个或多个 3D CIF，按投影一致性排序；
- `confidence`：候选置信度、匹配指标和不可判定原因；
- `siren_structure`：把选定候选扩展为带有观测占位/位移信息的周期超胞，供 SIREN 分析。

没有明确 3D 先验时，`candidate_structures` 保留多个候选，不强行选择一个“真结构”。

## 3. 模块边界

```text
defectscope/
  backend/defectscope/
    contracts.py          # 请求、候选、结果的数据契约
    image/                # 图像读取、标尺、去噪、质量检查
    lattice2d/            # 2D FFT、原子列检测、晶格
    candidates/           # 候选 CIF 检索/生成
    ranking/              # 投影一致性、可选 abTEM
    siren_bridge/         # 候选→超胞→SIREN→叠图
    service/              # FastAPI 任务 API
  frontend/               # 最小浏览器页面
  runs/                   # 每次运行的不可变输入/中间/输出
  tests/
  docs/superpowers/specs/
```

每个模块通过纯数据契约通信；图像算法、候选生成器、SIREN 分析器都可以替换，不把模型细节写死到平台层。

## 4. 数据契约（草案）

### 4.1 请求

```json
{
  "image_path": "...",
  "pixel_size_angstrom": null,
  "elements": ["Ga", "O"],
  "composition": "Ga2O3",
  "imaging_mode": "HAADF",
  "candidate_cifs": [],
  "space_group": null,
  "structure_library": "local",
  "projection": "auto",
  "run_siren": true
}
```

`pixel_size_angstrom` 必须由用户提供或通过带标尺图像标定；缺失时只能给出相对几何结果，不进入定量 3D 排序。

### 4.2 结果

结果至少包含：

- `candidates`: 每个候选的 CIF 路径、匹配分数、空间群、晶格、化学式和置信度；
- `selected_candidate`: 选中的候选（仅在分数具有显著优势时）；
- `warnings`: 例如“单投影歧义”“成分缺失”“未标尺”“候选库为空”；
- `siren`: SIREN 摘要、extxyz/CIF 路径、缺陷计数；
- `artifacts`: 图像、CIF、叠加图、日志和 run 目录。

## 5. API 与浏览器

先做后端 CLI/HTTP API，再在同一个 API 上做最小浏览器：

1. `defectscope run ...`：本地可复现运行；
2. `POST /api/runs`：上传图像与元数据，创建后台任务；
3. `GET /api/runs/{id}`：查看阶段、日志、候选与结果；
4. 最小页面：上传图像 → 填写标尺/元素/模式/先验 → 运行 → 查看候选与 SIREN 结果 → 下载。

浏览器第一版只做这条垂直链路，不先做用户系统、数据库、消费级美术和复杂权限。

## 6. 调试与复现协议

每次运行写入：

```text
defectscope/runs/<run-id>/
  request.json
  input/
  01_preprocess/
  02_image_lattice/
  03_candidates/
  04_ranking/
  05_siren/
  result.json
  logs/
```

所有阶段产物、参数、代码版本和随机种子写入 `request.json`/`result.json`。CLI 与网页使用同一个 run 目录结构；反馈问题时只需要提供 run-id。运行 ID 建议使用时间戳加短随机串。

## 7. 分阶段交付

### P0：骨架与契约

- 建立 `defectscope` 包和 CLI；
- 写死数据契约与 run 目录；
- 用一个已知体相 CIF 生成模拟投影，跑通“投影图 → 候选检索”的假数据/最小真实数据链路。

### P1：图像分析

- 实现图像读取、标尺、去噪、质量评分；
- 实现 2D FFT/原子列检测和 2D 晶格；
- 接入本地 CIF 库按化学式/空间群检索候选；
- 用几何/原子列强度做第一版候选排序。

### P2：SIREN 桥

- 候选 CIF 标准化、扩超胞、生成观测结构；
- 调用 SIREN，输出 extxyz 和缺陷统计；
- 将 SIREN 结果映射回图像坐标；
- 先以已知 CIF 的模拟/真实样例验证。

### P3：最小浏览器

- FastAPI + 静态前端；
- 上传、参数、进度、候选卡、结构查看、下载；
- 用户用 run-id 反馈。

### P4：模型适配与 3D 增强

- 评估 AutoMat/STEM2Crystal 适配器（需权重/GPU）；
- 加入 `abTEM` 投影模拟评分；
- 加入多倾角/倾转系列或生成式 3D 候选。

## 8. 验收标准

- 一条真实图像可以完整走通“上传/命令 → 候选 CIF → SIREN → extxyz/叠图”；
- 候选结果保留不确定性和候选排序，不隐藏单投影歧义；
- 相同 run 在相同环境可复现；
- 至少有一个已知体相 CIF 的模拟投影测试和一个真实实验图回归样例；
- SIREN 只作为最终缺陷识别器，不把 SIREN 的检测阈值带进图像重建阶段。

## 9. 依赖

基础依赖：`numpy`、`scipy`、`pymatgen`、`ase`、`spglib`、`scikit-image`、`pyyaml`、`fastapi`/`uvicorn`（后端）。
可选依赖：`abtem`（投影模拟）、`opencv-python`（图像处理）、`torch`/GPU 模型适配器。

当前环境已具备 `pymatgen`、`ase`、`spglib`、`scikit-image`、`torch`（CPU）；`abtem` 和 `opencv-python` 尚未安装。
