# Human2Sim Reconstruction & Viewer Samples

基于真实第一人称操作数据（简智 [`genrobot2025/Gen-HumanEgo`](https://huggingface.co/datasets/genrobot2025/Gen-HumanEgo)）及内置示例场景，在 `.h2s` v2 Viewer（Spark 2.4 WebGL 3DGS + MANO 手部网格 + GenIA 物体 + 物理诊断）中的九宫格代表性截图总览。

> **重建链路**：`AnyCalib` / `GeoCalib` + `Depth Pro 2-L` + `ViDiHand2`（MANO）+ `SAM 3.1` + `ViPE4D`（Pi4 SLAM）+ `GenIA`（SAM-3D 多视角物体网格/3DGS）+ `Point2Pose` / `EgoMatrix` + `GaussianWrapping`（`filter_3D` 烘焙静态 3DGS SPZ + 重力对齐）。

## 总览九宫格

![Human2Sim 3x3 Sample Overview](docs/figures/sample/overview_3x3.jpg)

---

## 分图明细（点击可看 1440×900 原图）

| | | |
| :---: | :---: | :---: |
| [![1. Bakery EgoCam](docs/figures/sample/01_bakery_egocam.jpg)](docs/figures/sample/01_bakery_egocam.jpg)<br>**1. 商业面包房 · EgoCam 联合渲染**<br>706k 静态 3DGS（`filter_3D` 烘焙）+ 双手 MANO 表面网格，水槽、25 个面团烤盘与保鲜膜面盆纹理清晰 | [![2. Bakery Compare Split Wipe](docs/figures/sample/02_bakery_compare.jpg)](docs/figures/sample/02_bakery_compare.jpg)<br>**2. 面包房 · Split Wipe 分屏对比**<br>左：原始去畸变 RGB 视频 / 右：3DGS + MANO 重建 + 2D 重投影叠加与实时 Frame Telemetry | [![3. Bakery Inspect Collision](docs/figures/sample/03_bakery_inspect.jpg)](docs/figures/sample/03_bakery_inspect.jpg)<br>**3. 面包房 · Inspect 碰撞线框 & 轨迹**<br>Orbit 视角叠加物理 Collision Wireframe、相机视锥路径（Camera Frustum）与时间轴状态彩带 |
| [![4. Kitchen EgoCam](docs/figures/sample/04_kitchen_egocam.jpg)](docs/figures/sample/04_kitchen_egocam.jpg)<br>**4. 家庭厨房 · EgoCam 复杂反光场景**<br>344k 静态 3DGS + GenIA Pass-2 四视角物体 + 双手 MANO，还原水龙头、窗框、喷壶、碗架与胶手套 | [![5. Kitchen Side-by-Side](docs/figures/sample/05_kitchen_side_by_side.jpg)](docs/figures/sample/05_kitchen_side_by_side.jpg)<br>**5. 厨房 · Side-by-Side (2×1) 并排对比**<br>左右同步对比真实视频与 3DGS 重建（重投影误差 `2.94 px`），同时标记多碗场景旧版 SAM 3.1 选碗案例 | [![6. Kitchen Wireframe + Object 3DGS](docs/figures/sample/06_kitchen_wireframe.jpg)](docs/figures/sample/06_kitchen_wireframe.jpg)<br>**6. 厨房 · 拓扑线框 + 物体 3DGS**<br>MANO 双手粉/青色 Wireframe 拓扑 + 场景碰撞线框 + 754k `Object as 3DGS` 联合检视 |
| [![7. Bakery Orbit](docs/figures/sample/07_bakery_orbit.jpg)](docs/figures/sample/07_bakery_orbit.jpg)<br>**7. 面包房 · 重力对齐 Orbit 全局视角**<br>按第 0 帧 EgoCam 光轴自动构图，完整呈现操作台空间布局与双臂相对位置 | [![8. Dough filter_3D SPZ](docs/figures/sample/08_dough_filter3d.jpg)](docs/figures/sample/08_dough_filter3d.jpg)<br>**8. 称面团 · 新版 `filter_3D` 重导出**<br>静态 3DGS 经 `filter_3D` 烘焙后长宽比 p99 由 `461.4` 降至 `38.5`，显著消除细长飞点 | [![9. Contacts Heatmap & Sim Rollout](docs/figures/sample/09_sample_contacts_sim.jpg)](docs/figures/sample/09_sample_contacts_sim.jpg)<br>**9. 物理诊断 · 接触热力图 & 仿真回放**<br>展示 `6 active contacts`（间隙 `0.60 mm` / 穿透 `0.46 mm`）、Contact Heatmap、法向箭头与 Sim Rollout 轨迹 |

---

## 数据集指标汇总

| 场景 | 数据来源 | 帧数 | 静态 3DGS（`filter_3D` 长宽比 med/p90/p99） | 动态资产 |
| --- | --- | :---: | --- | --- |
| `bakery_cream_buns` | `Gen-HumanEgo` / 商业面包房 | 240 | 706,026（`5.75 / 14.69 / 42.52`） | GenIA `visual.glb` + 242k object SPZ，MANO `(240, 778, 3)` |
| `kitchen_patterned_bowl` | `Gen-HumanEgo` / 家庭厨房洗碗 | 240 | 344,125（`6.13 / 17.73 / 48.18`） | GenIA Pass-2 四视角 `visual.glb` + 754k object SPZ，MANO `(240, 778, 3)` |
| `bakery_weigh_dough` | `Gen-HumanEgo` / 面包房称面团 | 255 | `filter_3D` 重导出（p99 `461.4 -> 38.5`） | 动态物体 `visual.glb` + 手部轨迹 |
| `sample_scene` | 内置标准物理交互示例包 | 120 | 桌面 3DGS 场景 | 含接触力/法向、Contact Heatmap 与 Sim Policy Rollout |

---

## 本地交互预览

```bash
cd viewer
npm install
npm run dev -- --host 0.0.0.0 --port 5173
```

浏览器打开并可通过 `?scene=` 切换场景：
- `http://localhost:5173/?scene=bakery_cream_buns`
- `http://localhost:5173/?scene=kitchen_patterned_bowl`
- `http://localhost:5173/?scene=bakery_weigh_dough`
- `http://localhost:5173/?scene=sample_scene`
