# Exp1：无 LiDAR 场景训练历史的独立起点

## 代码核查结论

存在视觉配置，但不能仅凭名称声称没有LiDAR历史：

- `integrations/chain-repair/phase26/framework_repo/configs/omnire_visual.yaml`（以及`code/scene_reconstruction`祖先配置）注释了depth loss和Background.from_lidar，提供near/far randoms。
- 它仍继承`configs/datasets/waymo/3cams.yaml`，后者默认`load_lidar=true`。`DrivingDataset.get_aabb`会优先使用LiDAR边界。
- 当前`models/trainers/scene_graph.py::init_gaussians_from_dataset`的Background分支，即使from_lidar为空，仍调用`dataset.project_aggregated_lidar_pts_wo_box`。该函数直接调用`self.lidar_source.find_closest_timestep/get_lidar_rays`。因此只关开关不能安全走通现有完整初始化；道路分割也有LIDAR/LIDAR_AND_IMAGE先验。
- `tools/train.py`的无resume分支确实是从头初始化入口，但会进入上述依赖。仅用它的CLI覆盖depth.w=0不能消除历史/初始化中的LiDAR。
- `code/HUGSIM/scene/dataset_readers.py::readHUGSIMInfo`要求输入`points3d.ply`；文件名不能证明它来自纯RGB SfM。551处理目录中没有可核验的COLMAP/SfM初始化或干净场景checkpoint。仓库中的车辆模板PLY和UniAD data_template也不是551纯视觉初始化。
- 现有551父配置明确记录Background.from_lidar.num_samples=800000、seg_road_type=LIDAR_AND_IMAGE、data.load_lidar=true、depth.w=0.01、use_pbr=true。因此原来6/60步方案只能用于“带LiDAR父权重的微调方式对照”，不能改名为无点云历史基线。

## 本次实际实现

新增`clean_ab.py`与`run_clean_ab.sh`，不修改上述核心或已冻结冒烟/短程文件：

1. CPU根据**训练帧**的已知相机rig位姿，计算空间范围并加固定通用余量；在该范围生成30000个随机位置和随机颜色。没有读取点云坐标来确定范围、道路、高斯位置或颜色，也没有初始化或蒸馏自旧场景模型。相机标定/定位元数据仍是允许的外部信息，不声称完全无外部几何元数据。
2. GPU复用原生`VanillaGaussians.create_from_pcd`，这里输入的“pcd”是CPU生成的随机数组，**不是传感器点云**；Sky/Affine从原生构造器新建。采用静态SH degree0、Background/Sky/Affine三类，不加载PBR、道路或参与者权重。原生save/reload验证后保存共同随机checkpoint，更新次数为0。
3. A/B分别重新加载该共同checkpoint，使用相同参数组、优化器、seed、样本顺序、更新次数。A训练阶段用运行时构造器阻断器禁止任何WaymoLiDARSource实例化；只调用RGB L1/SSIM。B调用已有真实LiDAR加载、同K最近Z投影和0.01×原生DepthLoss。只更新Background的means/features_dc/scales/opacities/quats；Sky/Affine固定，两臂一致。
4. 复用已有短程训练、保存、原生完整重载及独立GPU重渲染代码。仅在这个独立进程注入新后端工厂和固定指标权重来源，不改共享源码。每臂真正生成自己的RGB文件，不复制另一臂或旧实验的RGB。
5. LPIPS只作评测。CPU从旧文件提取22个已核验的`lpips.net.*`张量到`lpips_metric_only.pth`；旧场景的几何、颜色、光照、车辆权重不进入新模型。该指标包不放入新场景checkpoint、不参与训练损失。审计过程可读B需要的点云作检查；这与A训练的构造器隔离分别记录。

这是一项**共同全新随机初始化、无LiDAR场景监督历史的静态SH短程控制实验**。初始化干净，不代表质量已经达到论文主结果标准：缺少纯RGB SfM几何、增密、多节点运动/路面/PBR重建，整图指标包含未显式建模的动态区域；300步远短于收敛训练。不能将此结果直接称为完整平台从头训练、完整原版HUGSIM基线或与旧PBR模型公平的架构比较。后续若具备可溯源的纯RGB SfM，可替换共同初始化并预注册新实验；不能拿未知来源PLY或旧模型几何假充SfM。

## 冻结预算及数据划分

- 延用源时间测试10,20,...190；训练候选1..198排除全部测试，第0帧标签未知，排除。完整199帧源时钟及标定不变。
- pilot每臂6步，2个训练时刻×3相机；独立重渲染固定测试10/90/170的9张图。
- short每臂300步，100个训练时刻×3相机；再次从共同**未训练**checkpoint开始，不从pilot或另一臂继续。重渲染全部57张测试图，另18张NovelView定性图。完整样本表在各protocol.json中。
- 这9张pilot测试图是公开探索，不是密封验证。测试集及学习率/损失权重已冻结，不根据pilot分数调参或只保留B赢的视角。6步未显著拉开差距不等于链路失败；不得制造差距或承诺300步必然改善。训练/评测失败与没有质量收益分别报告。
- 指标：全图PSNR/SSIM/LPIPS，真实LiDAR固定支持上的MAE/RMSE/median/p95/bias及距离分层。保留完整长尾；不按预测opacity/残差丢点。NovelView没有实拍GT，不编造其RGB/几何精度。
- 在线模拟点云开关独立且关闭；不实例化UniAD或控制器，训练GT不写入决策输入。A在离线评测阶段允许使用真实LiDAR计算误差，不属于A的训练监督。

## 命令与产物

当前最终准备目录：`outputs/exp1_radar_vs_image/scene551_real_ablation/clean_rgb_start_20261124_v4`。

v4补全`MultiTrainer._init_losses()`所需schema：`mask.opacity_loss_type=bce`、`mask.w=0`，RGB/SSIM默认0.8/0.2，B深度参数保持0.01×L1且无归一化/逆深度，显式depth=null仍保持关闭；road/affine/其他可选正则默认null。mask仅满足原生构造契约，不进入独立A/B训练的损失路由。`check-trainer --output "$R"`会实际在CPU构造Background/Sky/Affine的MultiTrainer并检查depth两种初始化；只有Sky硬编码CUDA坐标常量在该CPU检查期间临时重定向到CPU，GPU执行不使用此重定向，不代表GPU forward已验证。audit现自动包含此检查。

v3修复旧视觉YAML缺少`data.pixel_source.load_road_mask`：缺省false（当前没有RoadNodes，也不需要road mask监督），保留显式配置值。集中补全可选mask/sampler字段、检查必选data/pixel_source字段；audit会在CPU实际构造完整NovelView数据集和指定三相机，并强制阻断LiDAR构造器。可用`check-config --output "$R"`单独复查。旧v1/v2协议及失败目录不改写，不通过替换旧hash绕过冻结。

```bash
cd /inspire/hdd3/project/intelligent-driving-agent/guoluosong-253108120129/hugsim-reproduction
export HUGSIM_EXTERNAL_ROOT=/inspire/hdd/global_user/guoluosong-253108120129
D="$PWD/integrations/exp1-joint-supervision"
R="$PWD/outputs/exp1_radar_vs_image/scene551_real_ablation/clean_rgb_start_20261124_v4"

# CPU：已有预检时可直接复用；新目录才必须先运行
bash "$D/run_clean_ab.sh" audit --output "$R"

# GPU：共同干净checkpoint，各6步及9图/臂独立重渲染
bash "$D/run_clean_ab.sh" initialize --output "$R" &&
bash "$D/run_clean_ab.sh" pilot --output "$R" &&
bash "$D/run_clean_ab.sh" evaluate-pilot --output "$R"

# GPU：固定300步/臂，再独立完整评测；不继承pilot优化状态
bash "$D/run_clean_ab.sh" short --output "$R" &&
bash "$D/run_clean_ab.sh" evaluate --output "$R"
```

检查GPU服务锁、STOP和占用；单臂墙钟上限1800秒，更新未完成不报成功。已有兼容且完成的臂复用；失败目录保留，不覆盖。源码变更会使冻结协议失效，必须新目录重新audit。

目录布局复用旧训练器内部的`short/`层：

- `initialization/checkpoint_final.pth`、`initialization/receipt.json`：共同未训练起点与来源。
- `pilot/short/{A,B}/checkpoint_final.pth`：6步独立模型。
- `pilot/REPORT.md`、`pilot/metrics.csv`、`pilot/summary.json`：9图探索结果。
- `short/short/{A,B}/checkpoint_final.pth`：300步独立模型。
- `short/evaluation/{A,B}/`、`short/REPORT.md`、`short/metrics.csv`、`short/summary.json`：完整独立重渲染及分项结论。
- 两个阶段的`comparisons/`：固定帧GT/A/B及ROI放大图。

当前执行环境没有CUDA：已完成CPU审计、真实loader等价性/LPIPS检查，以及32个随机高斯的原生create/save-state/reload CPU验证；尚未生成GPU共同checkpoint或训练/测试分数。GPU initialize曾明确被`CUDA unavailable; no GPU training or evaluation executed`阻断，不能把CPU通过写成已完成论文实验。
