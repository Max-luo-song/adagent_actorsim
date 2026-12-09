# Exp1：复用原生 LiDAR 监督的最小接线

无LiDAR场景训练历史的全新随机起点与6/300步独立对照，见 [CLEAN_START.md](CLEAN_START.md)。这与带LiDAR父权重的微调对照是不同实验，结果不可混称。

后续短程A/B入口与冻结协议见 [SHORT_AB.md](SHORT_AB.md)。冒烟入口保留原样；新增`run_ab.sh`提供prepare、6步pilot、60步short和独立evaluate/report。

本目录是独立离线验证入口，不修改训练核心、NovelView 默认加载行为或闭环控制。`run_smoke.sh` 已实现 check / grad-save / reload 三阶段；GPU阶段尚未在当前无CUDA环境执行。原先 PLAN.md 中的100步训练和正式评测仍是计划，未执行。

## 现成源码盘点

当前 PBR checkpoint 运行时实际选择的是 `integrations/chain-repair/phase26/framework_repo/`，下表的相对路径以此目录为起点。`code/scene_reconstruction/` 和 `integrations/sr-origin-main/` 中也有祖先/副本实现，不能混用其 `datasets` / `models` 导入而误加载另一个版本。新入口通过已有 `common.configure()` 和 `backend.F` 选择当前版本，并把被调用函数的实际文件路径与SHA写入plan。

| 文件、函数 | 已有功能 | 本次复用方式 |
|---|---|---|
| `datasets/waymo/waymo_preprocess.py::WaymoProcessor.save_lidar`，`waymo_utils.py::convert_range_image_to_point_cloud_flow` | 解析Waymo range image、第一回波、运动补偿、导出Nx14 .bin | 551已有199个预处理文件，不再重跑TensorFlow/原始range image预处理 |
| `datasets/base/lidar_source.py::SceneLidarSource` | 世界点、射线、时间索引、采样基础设施 | 由已有Waymo子类直接继承 |
| `datasets/waymo/waymo_sourceloader.py::WaymoLiDARSource`、`load_calibrations`、`load_lidar`、`get_lidar_rays` | 读取Nx14、laser过滤、ego前向截断、以起始ego为原点转世界、射线/flow标签 | 直接构造，不新写二进制loader或坐标变换 |
| `datasets/driving_dataset.py::DrivingDataset.build_data_source`、`project_lidar_pts_on_images` | `load_lidar`开关、相机稀疏深度、sf_raw/sf_static/mf_static | 作为原训练接线参考；不整段复制进入在线NovelView |
| `datasets/driving_dataset.py::_get_static_mask_for_frame` | 用原场景3D box排除物体点 | 后续正式数据适配可复用；本smoke使用第1帧已知background标签0，未知-1及物体标签均不参与几何监督 |
| `datasets/utils/base_utils.py::project_points_to_image` | 世界点经RT/K投影，输出UV、相机Z、视野有效mask | 直接调用，外层只加同K约束、有限性检查与最近Z归约 |
| `models/losses.py::DepthLoss` | L1/L2/SmoothL1、逆深度、归一化、有效深度过滤 | 直接使用父配置L1、不归一化、不逆深度，权重0.01 |
| `models/trainers/base.py::_init_losses`、`compute_losses` | `image_infos.lidar_depth_map`进入深度损失，与RGB/SSIM/道路等项汇总 | 本smoke只路由RGB及可选DepthLoss；不把整套额外正则误带进“RGB-only”臂 |
| `models/trainers/base.py::resume_from_checkpoint`、`state_dict`、`save_checkpoint` | 各节点及GlobalLighting checkpoint装载与保存 | 复用原生完整重载；保存时只替换父checkpoint中4个批准张量，保留PBR、光照、动态节点、LPIPS等其余字段 |
| `configs/datasets/waymo/3cams.yaml`；`configs/omnire_extended_cam_lidar.yaml`、`omnire_extended_cam_lidar_wo_depth_loss.yaml`、`omnire_visual.yaml` | 已有load_lidar及depth loss配置对照 | 区分“读LiDAR”“用LiDAR损失”，不是只认配置文件名 |

其它实现及职责：

- `code/HUGSIM/scene/dataset_readers.py`、`scene/gaussian_model.py::create_from_pcd`：原生HUGSIM的点云/PLY初始化。`code/HUGSIM/train.py` 的当前训练损失没有接本项目PBR的 `DepthLoss`；不能拿其纯SH优化器直接恢复当前多节点PBR权重。smoke只复用 `code/HUGSIM/utils/loss_utils.py::l1_loss/ssim` 两个可微RGB叶函数。
- `code/scene_reconstruction/lidargs/`、`sim_render/lidar/render.py`：另一条LiDARGS深度/强度/raydrop渲染链。当前只需实测XYZ几何监督，不需要训练新强度头或换渲染器。
- `waymo23-native-import/depth_contract.py`、`depth_sensor_map.py`、`pseudo_lidar_adapter.py`、`infer_virtual_lidar.py`：深度/虚拟LiDAR与模型适配实验，不是实测LiDAR离线场景监督loader。不将这些可能影响检测/选择的接口接入纯视觉决策。
- `integrations/scene-platform/sensor_contracts.py`、`optional_sensors.py`、`sensor_packets.py::PointCloudSource/to_model_input`：已有在线模拟点云导出/回放，全向/前向/关闭模式。独立于离线监督开关；Gaussian期望深度扫描不是实测LiDAR监督真值，更不是毫米波Radar。
- `integrations/novel-view-distillation/framework.py::Renderer.frame/rgb/original/align_trainer_device`：复用现有完整时钟/相机数据构造、GT预处理、可微forward及所有普通tensor的设备对齐。禁止用有no_grad的 `backend.render()` 做训练。

## 父权重与断点

551父权重目录：

```
${HUGSIM_EXTERNAL_ROOT}/adscenegraph/Omniscenegraph/tmp/outputs/waymo/waymo_551/20260419_lidar+cam0_1_2adstudiov_pbr_3view/
```

其 `config.yaml` 记录 `data.lidar_source.type=datasets.waymo.waymo_sourceloader.WaymoLiDARSource`、`load_lidar=true`、全部laser、前向x范围(-2,80)，`trainer.losses.depth={w:0.01,inverse_depth:false,normalize:false,loss_type:l1}`。兼容源码调用链是：`tools/train.py → DrivingDataset.build_data_source → WaymoLiDARSource → project_lidar_pts_on_images → image_infos.lidar_depth_map → trainer.compute_losses → DepthLoss`。这是父配置及当前兼容源码的溯源，不声称重新执行了历史40k训练。

`DrivingDatasetNovelView.build_data_source()` 则明确 `lidar_source=None`，构造/时钟检查分支被注释；pixel_source以render_only加载。渲染入口只forward，不调用compute_losses。所以父配置仍写load_lidar=true也不会自动产生点云监督。新入口在**离线适配层**显式调用原loader与loss；不需要为恢复监督改在线默认loader。

### 最小契约修补

1. 原loader中点位已经在vehicle/ego坐标，复用其 `inv(ego_start) @ ego_frame` 世界变换，不加虚拟扫描1.8m高度。smoke加载0..2帧但按完整199帧的frame_id渲染，不用这3帧局部归一化时钟驱动场景。
2. 原训练投影在undistort分支使用optimalNewCameraMatrix，而图像预处理使用原K去畸变；本adapter直接使用实际渲染 `cam_infos.intrinsics/camera_to_world`。不改历史标定。
3. 原投影同像素写入是最后一个点覆盖；本adapter复用原UV/Z后用 `scatter_reduce(amin)` 取最近正Z。像素中心i+.5对应 `floor(uv)`，不是再次给外参加旋转或平移。
4. 原 `DepthLoss` 默认只计GT Z在(0.01,80)且pred Z>0.0001的点；不设误差percentile、不按当前残差筛选。它与loader的ego-x裁剪是两个不同规则。后续正式评测仍须保留完整及分层误差，不能把loss筛选后的数字冒充全量扫描精度。
5. 已实测第0帧背景标签0数量为0（该帧全是未知-1），第1帧有89576个标签0点，第2帧89109个。因此smoke取第1帧前相机，不把未知点当静态。正式训练仍需原生box/动态掩膜的可见性检查，不能直接扩展此单帧smoke为已验收训练器。

## 两个开关，三步验证

最小正式配置应为：

| 模式 | 离线load_lidar | 几何loss | 在线pointcloud.enabled | 视觉决策读取点云 |
|---|---|---|---|---|
| A RGB-only微调 | false | 不构造/不调用，若走原trainer则`trainer.losses.depth=null` | 独立设置，默认false | false |
| B RGB+LiDAR微调 | true | 原生DepthLoss，w=0.01 | 独立设置，默认false | false |

只设depth.w=0不够：原compute_losses仍可能索取缺失的lidar_depth_map。只设load_lidar=false也不会清掉loss配置。smoke在每臂的loss路由处显式选择；A不构造真实LiDAR loader、不读LiDAR数据，B才调用它。两臂相同4个可训练张量（Background/RoadNodes的means及features_dc）、相同Adam/seed/图像；各自重新加载父权重，**每臂仅1次更新**。不进行增密、道路正则或动态物体参数更新。

共享父权重已经含LiDAR历史，因此这只是共同初始化后监督方式的微调消融，不是从零RGB-only基准，不可标注为原版HUGSIM成绩。

在仓库根目录执行，保持同一个终端的变量：

```bash
export HUGSIM_EXTERNAL_ROOT=/inspire/hdd/global_user/guoluosong-253108120129
D="$PWD/integrations/exp1-joint-supervision"
R="$PWD/outputs/exp1_radar_vs_image/scene551_real_ablation/lidar_reuse_$(date -u +%Y%m%dT%H%M%SZ)"

# 1. CPU：真实loader/资产/标定hash、最近Z单元检查、原生DepthLoss叶梯度
bash "$D/run_smoke.sh" check --output "$R"

# 2. GPU：A/B独立加载，各1步；查RGB梯度、B几何梯度并各保存完整checkpoint
bash "$D/run_smoke.sh" grad-save --output "$R"

# 3. GPU：原生PBR加载器逐臂重载，核对张量及重新渲染一致性
bash "$D/run_smoke.sh" reload --output "$R"
```

GPU阶段检查worker.lock、STOP及nvidia-smi占用，不启动闭环或UniAD。默认检查物理GPU0；使用其它GPU需一致设置CUDA_VISIBLE_DEVICES及--gpu-id。失败目录保留；不要在已有A/B文件上重复grad-save，重新check到新R。

输出：plan.json；A/B/checkpoint_final.pth（每份约1GB）、receipt.json、post_update_rgb.npy、reload.json；summary.json。验收包含B对静态means非零有限梯度、实际参数更新、两臂实际张量不同、完整重载后同输入RGB最大误差≤1e-5。没有GPU执行回执前，不宣称这几项已通过。

本地CPU预检输出：`outputs/exp1_radar_vs_image/scene551_real_ablation/native_lidar_reuse_smoke_v2/plan.json`；退出码0。扫描三帧有效点分别91527/91002/90550；未发现非有限点或零range。原loader只读memmap转tensor会打印不可写数组提示，本入口不原位修改这些源tensor。

在线点云接口、to_uniad输入构造和决策权重均未改动；本入口完全不实例化决策模型。此边界不等于已经完成实际UniAD forward的端到端隔离认证。
