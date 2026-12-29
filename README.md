# CT 人体骨骼重构 · Three.js

把 **975 张**真实临床全身 CT 横断图像按 2 mm 层距叠加，做骨阈值分割与 Marching Cubes 等值面提取，再在浏览器里用 Three.js 实时查看重建出的人体骨骼。体绘制还可以加载 TotalSegmentator 的 AI 骨掩膜，过滤掉腹腔钙化、血管等非骨结构。页面上可以直接上传新的 CT（DICOM zip / NIfTI），后台用 CPU 重建新的 3D 病例。整个应用默认只依赖本地静态文件（Three.js 已内置在 `web/vendor`），不需要 Node/npm。

> 本版已从 1993 年的 Visible Human Project 切换到 **2019 年发布的 CPTAC-SAR 全身 CT**。旧版本备份在 `data/previous_vhp/`，旧脚本保留为 `scripts/fetch_vhp_ct.py` 与 `scripts/build_assets_vhp.py`。

![骨骼网格视图](docs/skeleton.png)

| 切片堆叠 | 体绘制 |
| --- | --- |
| ![切片堆叠](docs/stack.png) | ![体绘制](docs/volume.png) |

## 三种视图

- **骨骼**：`skeleton.glb` 是真实的 3D 网格（当前约 139.7 万三角面、24 MB），采用象牙色 PBR 材质与三向布光；可切换线框、自动旋转、切片平面。当前网格由 AI+阈值混合骨掩膜直接生成，并做了闭运算和孔洞填充来补全断纹。
- **切片堆叠**：把 180 张 CT 横断图像放在同一三维空间中叠加，可调切片数量、层间距、不透明度与骨窗/软组织窗；当前层会高亮。
- **体绘制**：WebGL2 3D 纹理 + 光线步进（ray marching），可调骨阈值、采样步数，并叠加一层软组织幽灵轮廓；新增 **AI 骨掩膜** 开关。
- **切片平面**（骨骼模式下的开关）：当前横断面在 3D 中切过骨架，右侧 2D 切片同步联动；打开时相机会自动抬高，方便看到这个水平层面。
- 右下角始终有一个 **2D 横断面查看器**：可拖动或自动播放，查看每一层 CT 图像及其 z 位置。

![切片平面](docs/slice-plane.png)

### AI 骨掩膜（体绘制）

在体绘制控制面板打开 **AI 骨掩膜**：

- 自动把骨阈值切到 120 HU、关闭软组织轮廓，并只显示骨掩膜内的骨骼；
- 再次关闭时恢复之前的阈值和软组织轮廓设置；
- 腹腔里的血管壁钙化、淋巴结钙化等孤立高密度结构会被过滤，同时保留肋骨、脊柱、骨盆、手和脚。

![AI 骨掩膜体绘制](docs/ai-mask.png)

同样的 120 HU 阈值，腹腔区域对比（左：原始体绘制；右：打开 AI 骨掩膜）：

| 120 HU 原始 | AI 骨掩膜 |
| --- | --- |
| ![120 HU 腹腔](docs/ai-compare-raw120.png) | ![AI 骨掩膜腹腔](docs/ai-compare-mask.png) |

原始 120 HU 下，腹腔里能明显看到血管壁钙化、肋软骨钙化、淋巴结钙化等非骨高密度结构；AI 掩膜把它们过滤掉，同时保留脊柱、肋骨、骨盆、股骨和双手/双足。

掩膜由 TotalSegmentator 2.18.0 的 `total` 任务（`--fast`，3 mm 模型）生成。该任务提供 62 个骨骼标签与 117 类中的其他软组织标签；`total` 不包含手、脚、小腿，因此远端肢体由阈值 120 HU 的结果补全（详见下文）。

### 原始 CT / 复原骨骼对照窗口

点击侧栏里的 **「原始 CT / 复原骨骼 对照窗口」**：

- 左侧是当前层的原始 CT 图像（使用主界面的骨窗/软组织窗设置）；
- 右侧是同一层、同一坐标下的复原骨骼（AI 骨掩膜 + 原始 HU）；
- 底部滑块可逐层查看，也可以用右上角 ×、点击遮罩或 Esc 关闭；
- 打开窗口时如果 AI 掩膜还没有加载，会显示加载状态。

![原始 CT / 复原骨骼对照窗口](docs/compare-window.png)

其它交互：拖拽旋转、滚轮缩放、右键平移、重置视角、面板折叠；窄屏下自动收起面板。页面底部显示实时 FPS。

### 上传新数据重建新的 3D 骨骼

点击侧栏的 **「上传新数据（DICOM / NIfTI）」**：

- 支持 DICOM 序列压缩包（`.zip`）和 NIfTI（`.nii` / `.nii.gz`）；输入必须是 CT（带 HU 值），JPG/PNG 截图不行。
- 上传后后台使用 **TotalSegmentator total-fast（CPU 默认）** 生成 AI 骨标签，再用阈值补全手、脚、小腿，生成新病例的 `volume.bin`、`bone_mask.bin`、`skeleton.glb` 和 `meta.json`。
- 处理完成后会出现 **「打开新骨骼」** 按钮，链接形如 `/?case=<case-id>`；不同病例的数据分别保存在 `web/cases/<case-id>/`。
- 当前机器完整全身 CT 的 CPU 处理约需 10–20 分钟；界面上会显示后台状态，可以离开窗口，后台任务仍继续（不要关闭服务进程）。
- 上传文件和中间结果分别放在 `data/uploads/` 与 `data/uploads/<case-id>/work/`（本地处理，不会上传到云端）。

![上传新病例窗口](docs/upload-window.png)

后台接口：

- `POST /api/upload?filename=ct.zip`：请求体是文件二进制；返回 `{case_id, state}`。
- `GET /api/cases/<case-id>`：返回 `queued/running/done/error` 状态和日志尾部。

也可以从命令行直接处理：

```powershell
.\.venv_dl\Scripts\python scripts\process_upload_case.py `
  --input "D:\data\yourct.nii.gz" `
  --case-id demo01 --out web/cases/demo01 --device cpu
# 完成后打开 http://127.0.0.1:8090/?case=demo01
```

### 关于放大后的断纹/未补全

旧版网格直接用 120 HU 阈值做 Marching Cubes，低剂量 CT 的薄肋骨和胸骨会出现很多断裂与缺口。当前改为：

1. 用 AI 骨标签 + 阈值 120 HU 的支持区域构造混合骨掩膜；
2. 在 320×320×975 网格上做 **3D 闭运算 ×2 + 孔洞填充**，补小裂隙；
3. 直接在混合掩膜上做 Gaussian 平滑 → Marching Cubes → Taubin 平滑。

这样骨骼网格与体绘制的 AI 掩膜使用同一份分割，断纹明显减少，同时不把腹腔钙化重新带回。肋软骨（AI 标签 117 `costal_cartilages`）仍然被排除，所以胸骨与肋骨之间的软骨连接若本就没有骨化，会表现为解剖性的间隙；这不是阈值漏分割，而是当前“只要骨”策略的结果。

## 数据来源

- **数据集**：TCIA **CPTAC-SAR**（The Clinical Proteomic Tumor Analysis Consortium Sarcomas Collection），全身 PET/CT 的 CT 部分；患者 `C3N-00875`，60 岁男性，检查描述 `PET^WHOLEBODY_LONG_LD90 (Adult)`。
- **序列**：`CT WB  3.0  B30f`，975 层，**512×512**，像素间距 **0.9765625 mm**，层厚 3 mm，重建层距 **2 mm**，z 范围 −11…1937 mm（覆盖约 1.95 m，包含头颅、双臂、双腿与双足）；扫描仪 Siemens Biograph20。
- **获取渠道**：NCI Imaging Data Commons（IDC）公开存储桶，collection `cptac_sar`，SeriesInstanceUID `1.3.6.1.4.1.14519.5.2.1.3320.3273.193828570195012288011029757668`，S3 目录 `75472328-7a9a-4261-a611-04332f929f14`。
- **许可**：**CC BY 4.0**（TCIA，DOI [10.7937/tcia.2019.9bt23r95](https://doi.org/10.7937/tcia.2019.9bt23r95)）。使用时请引用/署名 TCIA CPTAC-SAR。
- **注意**：这是真实肿瘤队列病例（肉瘤），不是健康志愿者，扫描中可能包含病变或治疗相关改变，仅供三维可视化与教学演示。

### 选型说明

我实际比较过几个更“新”的候选：

| 候选 | 情况 |
| --- | --- |
| FDG-PET-CT-Lesions / autoPET（2022；2014–2018 采集） | 1 mm 层距、全身，但该数据在去标识化时移除了头部，只剩抬起的双上肢，无法得到完整颅骨 |
| Healthy-Total-Body-CTs（2023/2024） | 头到脚的完整全身 CT，但需要签署 TCIA 限制性许可，无法直接下载 |
| TotalSegmentator v2（2023） | 公开样例分辨率 1.5 mm，但只覆盖“头 → 大腿中段”，没有小腿和双足 |
| **CPTAC-SAR（2019 发布）** | 完整从头顶到双足的真实临床全身 CT，512×512、0.977 mm 像素、2 mm 层距、975 层，CC BY 4.0，IDC 直接可取 |

因此在当前网络与许可条件下，选择了画质/覆盖/获取都最合适的 CPTAC-SAR 病例。

## 快速开始

### 直接运行（仓库内已包含构建结果）

```powershell
python serve.py --open
# 或
python serve.py 8090
```

浏览器打开 `http://127.0.0.1:8080/` 即可。`web/data/` 中已经放着：

- `volume.bin`：320×320×975 的 8 位体数据（95.2 MB，HU 窗口 −1024 … 1800）
- `bone_mask.bin`：320×320×975 的 AI+阈值混合骨掩膜（95.2 MB，0/1，按需加载）
- `skeleton.glb`：AI+阈值混合骨掩膜生成的骨骼表面网格（1,397,486 三角面，24 MB）
- `meta.json`：尺寸、层距、阈值、网格统计、AI 掩膜信息、来源与许可

需要现代浏览器并支持 **WebGL2**（体绘制使用 3D 纹理）。当前构建的原始 CT 纹理约 95 MB、AI 骨掩膜约 95 MB（打开 AI 开关时才加载）、网格约 140 万三角面；桌面独显/较新的核显都能运行，无头 SwiftShader 软件渲染会明显偏慢。

### 从原始数据重新构建

```powershell
python -m pip install -r requirements.txt

# 1) 下载 CPTAC-SAR 全身 CT（约 491 MB）
python scripts/fetch_cptac_ct.py --step 1 --out data/cptac_ct

# 2) 生成 web/data：体数据 + 骨骼网格 + meta.json（约 90 秒）
python scripts/build_assets.py

# 3) 本地启动
python serve.py --open
```

### 重新生成 AI 骨掩膜（可选）

需要额外的 PyTorch + TotalSegmentator 环境（推荐 Python 3.13；默认使用 CPU，total-fast 约 10 分钟；本机可按需改为 GPU，但当前流程默认不启用）：

```powershell
py -3.13 -m venv .venv_dl
.\.venv_dl\Scripts\python -m pip install torch torchvision
.\.venv_dl\Scripts\python -m pip install "TotalSegmentator==2.18.0" trimesh

# TotalSegmentator 默认从 GitHub Releases 下载权重。
# 本机直接下载很慢，实际使用了镜像下载 Task 297 的 3 mm fast 权重；
# 也可以手动把 Dataset297_TotalSegmentator_total_3mm_1559subj.zip 解压到
# %USERPROFILE%\.totalsegmentator\nnunet\results。

# 1) 把 CPTAC DICOM 转成带正确方向的 NIfTI
.\.venv_dl\Scripts\python scripts\prepare_ct_nifti.py --dicom data/cptac_ct --out data/dl/cptac_ct.nii.gz

# 2) 运行 total-fast，输出 117 类多标签 NIfTI
.\.venv_dl\Scripts\TotalSegmentator.exe -i data/dl/cptac_ct.nii.gz -o data/dl/seg_total.nii.gz -ta total -ml -f -d cpu

# 3) 生成 AI 骨掩膜和预览
.\.venv_dl\Scripts\python scripts\build_dl_bone_mask.py

# 4) AI 标签 + 阈值补全远端肢体，闭运算+填充，生成 web/data/bone_mask.bin 并更新 meta.json
.\.venv_dl\Scripts\python scripts\build_hybrid_bone_mask.py

# 5) 直接从最终混合掩膜生成骨架网格并写回 meta.json
python scripts\build_mesh_from_hybrid.py --closing 0 --update-meta --out web/data/skeleton.glb
```

重新运行 `build_assets.py` 会覆盖 `skeleton.glb` 和 `meta.json`，因此之后需要再运行第 4、5 步。旧版的高分辨率阈值网格清理脚本 `clean_skeleton_with_hybrid_mask.py` 保留作参考，当前默认流程不再使用。

可选：`scripts/screenshot.py` 用 Playwright + 系统 Edge 做无头截图/冒烟测试（先安装 `playwright`）。

## 重建流程

1. **读 DICOM**：975 层，按 z 排序，解析 HU（`RescaleSlope/RescaleIntercept`）。
2. **重采样**：
   - 网格用：512×512 → 384×384（1.302×1.302 mm），z 步长保留 2 mm；
   - 网页体数据用：512×512 → 320×320（1.5625×1.5625 mm），z 保留 2 mm，线性映射到 `uint8`（HU −1024…1800）。
3. **骨骼分割**：阈值 `HU > 120`（这套低剂量 PET/CT 的肋骨需要更低阈值），3D 孔洞填充，6 连通域标记。
4. **骨骼连通域筛选**：用“强骨证据”（`HU > 600` 的体素数）选择主骨架；其他连通域只要 ≥200 体素且含任意 ≥1 个强骨体素就保留。CT 床板/托架最高约 549 HU（没有强骨体素），因此被排除；肋骨/胸骨等碎片被保留。
5. **基础网格**：`build_assets.py` 仍会生成 384 网格的阈值 Marching Cubes 网格，作为兼容流程与备份；当前默认病例的最终网格在 AI/混合掩膜步骤重新生成。
6. **体积清理（仅用于显示）**：在 −500 HU 上取最大软组织连通域（患者身体），把床板/托架及零散噪声置为空气，使 2D 切片、切片堆叠和体绘制只显示身体；原始 DICOM 不做修改。
7. **坐标**：单位毫米、Y 轴向上、+Z 朝前；整体以体数据包围盒中心为原点。

重跑时可调参数（见 `--help`）：`--threshold`、`--bone-hu`、`--min-high-voxels`、`--min-voxels`、`--sigma`、`--mesh-cols/--mesh-rows`、`--vol-cols/--vol-rows`、`--no-clean-volume`（保留床板）等。

8. **AI 骨掩膜**：TotalSegmentator `total-fast` 输出 117 类标签；取 62 个骨骼类（排除 `costal_cartilages`）作为 AI 骨。`total` 任务不包含手、脚、小腿，因此在 320 网格上把阈值 120 HU 的连通域中“与 AI 骨重叠”或“距 AI 肱骨/股骨 ≤35 mm”的肢体部分加入，得到混合骨掩膜。未与 AI 骨重叠、且远离肱骨/股骨的孤立高密度团块（腹腔钙化、肋软骨钙化等）被丢弃。随后做 2 次 3D 闭运算和孔洞填充，补小裂隙。
9. **骨架网格重建**：用最终混合骨掩膜做 Gaussian 平滑（σ = 0.9）→ Marching Cubes → Taubin 平滑 5 次，导出 `skeleton.glb`。当前网格为 1,397,486 三角面；旧版高分辨率阈值网格备份在 `data/dl/skeleton_before_hybrid_mesh.glb`。
10. **上传新病例**：`serve.py` 的 `POST /api/upload` 接收 DICOM zip 或 NIfTI，后台 `process_upload_case.py` 用 CPU 版 TotalSegmentator total-fast 重新走同样的 AI+阈值+闭运算+Marching Cubes 流程，输出到 `web/cases/<case-id>/`；前端通过 `/?case=<case-id>` 加载。

## 目录结构

```
.
├─ serve.py                    # 本地静态服务器 + 上传 API（默认 127.0.0.1:8080）
├─ requirements.txt
├─ scripts/
│  ├─ fetch_cptac_ct.py        # 从 IDC 公开 S3 下载 CPTAC-SAR 病例（当前默认）
│  ├─ build_assets.py          # DICOM → volume.bin + skeleton.glb + meta.json（当前默认）
│  ├─ prepare_ct_nifti.py      # DICOM → NIfTI（AI 推理输入）
│  ├─ build_dl_bone_mask.py    # TotalSegmentator 标签 → AI 骨掩膜与预览
│  ├─ build_hybrid_bone_mask.py# AI + 阈值 → web/data/bone_mask.bin
│  ├─ build_mesh_from_hybrid.py# 混合掩膜 → 最终 3D 网格
│  ├─ process_upload_case.py   # 上传文件 → 新病例（DICOM/NIfTI）
│  ├─ clean_skeleton_with_hybrid_mask.py # 旧版阈值网格清理（参考）
│  ├─ analyze_dl_hybrid.py     # AI/阈值掩膜对比分析（调试用）
│  ├─ test_ai_mask.py          # AI 掩膜体绘制的浏览器冒烟测试
│  ├─ test_compare_window.py   # 原始/复原对照窗口的浏览器冒烟测试
│  ├─ test_upload_flow.py      # 上传→重建→新病例的端到端测试
│  ├─ screenshot.py            # 无头浏览器截图/冒烟测试（可选）
│  ├─ fetch_fdg_ct.py          # 选型时用过的 autoPET 下载脚本（未采用，头被移除）
│  ├─ fetch_vhp_ct.py          # 旧版 Visible Human Project 下载脚本
│  └─ build_assets_vhp.py      # 旧版 VHP 重建脚本
├─ docs/                       # README 截图
├─ web/
│  ├─ index.html  styles.css
│  ├─ src/main.js              # 三种视图 + 2D 切片器 + UI
│  ├─ vendor/three/            # three.js r160（本地离线，MIT）
│  ├─ data/                    # 默认病例构建结果
│  └─ cases/                   # 上传生成的新病例（web/cases/<case-id>/）
└─ data/
   ├─ cptac_ct/                # 当前 975 层 DICOM + manifest/headers
   ├─ dl/                      # NIfTI、TotalSegmentator 输出、掩膜与预览（中间产物）
   ├─ uploads/                 # 上传的原始文件和后台处理日志
   ├─ previous_vhp/            # 上一版 VHP 的网页数据、README、截图备份
   ├─ dicom/                   # 旧版 VHP DICOM（保留）
   └─ ...
```

## 已知限制

- 骨骼网格现在由 AI+阈值混合掩膜**加闭运算与孔洞填充**后做 Marching Cubes。它能明显减少旧版阈值网格的断纹，但仍不是临床级骨分割；低剂量 CT 的肋骨/胸骨在 3 mm 层厚下仍可能有细小缺损。肋软骨被排除，因此胸骨-肋骨之间正常的未骨化软骨间隙仍会可见。
- TotalSegmentator 的 `total` 任务不包含手、脚、小腿；这部分目前仍来自阈值，所以 AI 骨掩膜不是 100% AI 结果。官方的 `appendicular_bones` 任务需要单独许可，无法直接下载权重；如果后续获得许可，可以替换现在的阈值补全部分。
- AI 骨掩膜使用 3 mm fast 模型，分辨率低于原始 CT；体绘制中骨骼细节仍来自 120 HU 的原始体素，掩膜主要起“允许区域”的作用。钙化灶如果和骨皮质在阈值下连成一体（比如钙化肋软骨），仍可能残留。
- 患者有肉瘤，扫描为真实临床病例，可能包含病变；不要当作正常解剖图谱。
- 网页体数据为 320×320×975（1.5625 mm 平面 / 2 mm 层距），原始序列为 512×512（0.977 mm 像素 / 2 mm 层距，3 mm 层厚）；更细的 xy 细节保留在原始 DICOM 中。
- 从显示用体数据中移除了 CT 床板/托架；原始 `data/cptac_ct/` 保留原样。
- 约 140 万三角面的网格 + 95 MB CT 3D 纹理对低端集成显卡有压力；打开 AI 骨掩膜还会再加载约 95 MB 掩膜纹理。体绘制默认 140 步。
- 上传流程默认 CPU 推理，完整全身 CT 约需 10–20 分钟；上传接口一次只接受一个文件、最大 2 GB，DICOM 多序列时自动选择切片数最多的 CT 序列。NIfTI 必须已经包含 CT 的 HU 值。
- 上传病例的质量取决于输入：需要完整/足够覆盖的 CT、正确 HU、薄层与较高骨对比度；手/脚/小腿仍然来自阈值补全，局部扫描可能无法得到与当前全身病例一样的完整性。
- 未做 DICOM 标签叠加、MPR 任意斜面、分割编辑或骨密度测量。

## 许可与致谢

- 本项目代码：MIT（见 `LICENSE`）。
- 数据：**CPTAC-SAR**（TCIA，CC BY 4.0，DOI 10.7937/tcia.2019.9bt23r95）；经 NCI Imaging Data Commons 获取。请引用 TCIA 数据。
- 选型时参考/试用了 FDG-PET-CT-Lesions（autoPET，DOI 10.7937/gkr0-xv29，CC BY 4.0）与 TotalSegmentator v2 的公开数据样例；它们都没有作为默认 CT 数据。TotalSegmentator 现在用于 AI 骨掩膜。
- 深度学习骨掩膜使用 **TotalSegmentator 2.18.0**（`total` 任务，Apache-2.0；权重来自 GitHub Release）；请引用 Wasserthal 等，*Radiology: Artificial Intelligence* 2023。`total` 中的 `appendicular_bones` 等许可任务未使用。
- 前端：Three.js r160（MIT，已内置于 `web/vendor/three`）。
- 重建库：scikit-image（Marching Cubes）、SciPy/NumPy、pydicom、trimesh、fast-simplification。
