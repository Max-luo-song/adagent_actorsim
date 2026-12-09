# Exp1 可切换点云联合建模／观测接入计划

状态：等待用户确认。本文件是改造与运行计划，不是已实现训练器，不包含已训练A/B权重或渲染成绩。禁止用现有同一RGB或checkpoint充当独立模型消融。

## 当前实现与边界

- 已验证场景后端：phase46 framework_snapshot + phase26/framework_repo 的 PBR/GlobalLighting/多节点加载链；原配置和checkpoint完整保留。
- Background日志中的12个ckpt_keys是几何、PBR材质与辐射参数字段，不等于12路传感器输入；实际PBR着色输出RGB，附带深度/opacity。新增几何监督不把点云XYZ拼到RGB材质通道。
- 551有真实Waymo LiDAR，199个Nx14 float32 .bin；没有已发现的物理Radar/RCS/Doppler数据。对外保留radar别名时，必须声明modality=lidar，几何监督称LiDAR-assisted。
- 已有 `sensor_packets.PointCloudSource` / `to_model_input` 及全向、前向、关闭观测模式。当前Gaussian扫描是期望深度模拟，不是实测LiDAR或物理首回波。
- 原source配置已经load_lidar=true、depth.w=0.01。共享该checkpoint微调得到的A只能称“共同初始化后RGB-only微调”，不能声称从未使用点云，也不能直接称原版HUGSIM复现。

## 两个独立开关

1. `modeling.geometry_supervision.enabled`：仅决定离线场景优化是否读真实点云并增加几何损失。
2. `observation.pointcloud.enabled`：仅决定当前场景是否导出/记录模拟点云。

CLI可提供 `--enable_radar` 兼容别名，展开后的两个值必须写入frozen_plan；不把一个开关隐式传给决策模型。纯视觉决策固定 `decision.allow_pointcloud=false`。联合训练B完成后也可以关闭观测点云、只输出RGB进行纯视觉驾驶评测；B的离线几何训练不等于在线模型读取了点云。

## 拟新增代码（确认后实现）

| 模块 | 职责 |
|---|---|
| contracts.py | 两臂共同配置、资产/代码hash、参数组、预算、数据划分、开关与输出schema |
| data.py | 原始LiDAR、RGB、掩膜、K/pose/source clock；逐像素最近Z、有效性与静态监督 |
| losses.py | A图像损失；B同图像损失+真实LiDAR几何损失；明确损失路由 |
| trainer.py | 复用已验证PBR后端的微调封装；独立optimizer/seed；显式保存与重载检查 |
| evaluate.py | 分别加载两份权重重新GPU渲染；真实GT指标、分层几何指标、固定ROI图表 |
| observation_adapter.py | 已有PointCloudSource桥接、独立旁路sink、模型输入允许列表及隔离审计 |

旧新视角蒸馏的 `contracts.merge_checkpoint` 仅允许颜色参数，不能直接拿它保存几何联合训练；需要本实验独立的几何/颜色白名单保存器，并验证其它PBR/光照/动态节点状态未变。

不改闭环主循环、UniAD权重、当前全局驾驶版本或历史标定；共享源码若必须修复，先做独立回归并固定新版本，不能只给B使用。

## 已发现的接入障碍

- 当前渲染链的 `DrivingDatasetNovelView.build_data_source()` 把 LiDAR loader 注释掉并返回 None；仅把配置中的load_lidar设为true并不会产生联合监督。需要独立真实点云data adapter和损失路由。
- 原生PBR运行树与code/scene_reconstruction的训练树并非可直接互换；必须先完整加载/重载当前PBR checkpoint，不能让纯SH训练器丢弃材质与GlobalLighting字段。
- 当前angular-match扫描滤波对右前共同波束MAE/p95退化，保持实验选项，不作为统一观测默认。

## 数据与投影改造

1. `.bin`每行14列：0:3射线原点，3:6点位，6:9 flow，9 flow_class，10 ground，11 intensity，12 elongation，13 laser_id。点位已在当前vehicle/ego坐标，不再加虚拟扫描的1.8m安装平移。
2. `ego_world=inv(ego_pose_000)@ego_pose_frame`；`camera_world=ego_world@raw_camera_extrinsic@OPENCV2DATASET`。K、畸变处理、像素中心约定与实际RGB渲染保持一致。
3. 需修正/隔离原loader中的潜在契约问题：RGB `cv2.undistort(src,K,D)`，LiDAR投影分支却使用 `getOptimalNewCameraMatrix(alpha=1)`；不能将该缓存直接当相同K下的监督。新adapter统一使用实际渲染K，不改变历史标定。
4. 原loader同像素深度是数组覆盖赋值，不保证最近返回。新adapter对正Z做最近Z归约，并记录重复投影及无效点；不通过点的读取顺序决定深度。
几何有效掩膜来自GT有效性、静态标注、声明量程/FOV与事先冻结的可见性规则，不根据当前模型残差或opacity自动丢弃监督。源truncated_max_range=80在loader里是ego前向x裁剪，不是80m欧氏距离；prepare必须区分并冻结这两种范围。

5. 第一版只更新静态Background/Road，动态节点继续参与RGB遮挡但参数冻结；LiDAR监督使用单帧静态点并排除动态掩膜。禁止将多帧动态点堆叠成伪GT。
6. 真实点云只用于原场景离线训练/评估。编辑后的参与者已变轨时，不能回放原录制LiDAR冒充编辑后的观测；应从同一已编辑场景产生模拟观测并标明provider。
7. 不使用独立Gaussian扫描作为训练GT，不给缺失的intensity/Doppler补零冒充真值。第一版仅XYZ/Z监督，不复用可见光PBR材质直接预测雷达反射。

## A/B 公平微调方案（首轮链路试验）

- 同一不可变source checkpoint，分别独立加载，两个独立进程、两个新optimizer、相同seed=0、相同100次更新、相同图像/时刻顺序及分辨率。B禁止从A训练后的权重继续训练。
- A：`0.8*RGB_L1 + 0.2*(1-SSIM)`，不构建几何监督，不暗中加入LiDAR深度、点平面或道路几何损失。
- B：同上图像损失，再加原配置量级 `0.01*LiDAR_Z_L1`。第一轮不同时改变鲁棒损失、增加可学习Radar head或调参搜索；以后若加Huber另注册消融。
- 两臂可训练参数组完全相同：静态Background/Road的几何位置/尺度/opacity以及实际使用的颜色参数；动态刚体、Deformable、SMPL、TrafficLight、PBR额外材质和GlobalLighting冻结。两臂均关闭增密、裁剪、在线地图修正。不得沿用只改颜色的新视角蒸馏器来宣称几何联合建模。
- 原40k训练阶段的学习率作为来源，微调统一用其0.1倍；prepare阶段计算并冻结实际数值（包括scene_radius缩放），不按测试结果分别调整。冻结相机appearance-ID、GlobalLighting时间/插值策略，两臂一致。
- 100步仅证明微调/对比链路，不保证显著画质收益或论文性能。每臂预算30分钟；预算停止/缺梯度/未达100更新不当成可比完成。
- 若需要真正“从未用LiDAR”的A，应另立从图像/SfM初始化的训练实验，控制两臂初始化来源，不能通过删除checkpoint内的一个字段消除历史点云信息。当前建议先做明确标注的共享初始化微调消融。

## 输出与真实性门禁

拟输出到 `outputs/exp1_radar_vs_image/scene551_real_ablation/<new_ablation_id>/`：

- `A/ckpt_wo_radar/checkpoint_final.pth` 与其 `config.yaml`、训练receipt；
- `B/ckpt_w_radar/checkpoint_final.pth` 与其 `config.yaml`、训练receipt；
- 独立source_report_A/B和场景清单，不覆盖父checkpoint；
- A/B独立的fresh render目录、输入权重hash、逐相机运行日志/指标；
- 实际参数差分、RGB/几何梯度检查、初始化与最终tensor hash。A/B若仅metadata不同或全部实际权重相同，不能宣称得到两套有效消融模型。

不能直接照搬原 `tools/train.py --resume_from`：本地保存分支有 `args.resume_from is None` 条件，resume后可能不写新checkpoint。新wrapper显式保存每臂输出，并用同一PBR加载器完整重载验证全部参数字段、GlobalLighting与节点schema。

渲染A/B时分别启动加载对应checkpoint并实际执行GPU渲染。可以合法得到非常接近甚至像素相同的结果，但必须有独立执行证据；禁止复制文件冒充，也不通过加噪声强制制造差别。

## 数据划分与指标

- 沿用源训练/测试时间划分，先冻结明确帧列表。默认每10帧测试：10,20,...190；这19个时刻不参与新微调的RGB或LiDAR损失。
- 已用于本轮诊断的10/30/50单列为diagnostic；其余16时刻×3相机=48张作为主源测试表。它们是同场景回顾式评估，不是密封盲测试或跨场景泛化证据。
- A/B全图PSNR、SSIM、LPIPS-Alex使用同一真实GT预处理；完整PBR光照策略一致。
- 几何主参考使用真实LiDAR，记录可见性/静态/量程/FOV/边界支持；保留未经残差裁剪的MAE/RMSE/median/p95，分层不能替换原始指标。
- 同一checkpoint的“扫描对相机期望深度”保留为自一致诊断，不能当实测雷达精度或标定误差，也不能拿其接近0作为开始训练的必要条件。
- 输出GT/A/B/绝对误差图及预先冻结的固定ROI放大图；不只挑B好看的局部。没有收益/有退化均照实报告，不自动晋升默认模型。

## 纯视觉决策旁路隔离

- 离线场景优化可用LiDAR；在线纯视觉决策只接RGB与必需的标定、ego状态、时钟。`lidar2img`等坐标元数据名字不意味着提供了点云特征。
- 不把points/range_image、真值box/标签、场景脚本未来轨迹或训练监督对象并入策略输入。
- 现有to_uniad摘要对照保留，并新增实际模型forward参数审计。点云哨兵置换实验保持RGB与完整时序状态相同，检查点云变化不会改变决策输入/输出；不只看日志的feeds_controller=false。
- 观测开关关闭时不额外扫描，不复用上一帧点云；没有回波的空云与关闭模式None保持不同。

## 确认后的分阶段执行顺序

1. CPU prepare：资产/标定hash、同K去畸变与Z-buffer测试、开关损失路由、两臂配置唯一差异、输出目录及纯视觉允许列表；无GPU训练。
2. GPU短smoke：每臂独立3步，覆盖三路相机，验证B深度损失确实对几何参数产生梯度、A没有几何监督、参数可保存并完整重载。smoke权重不用于正式100步初始化或最终评分。
3. 从同一父权重重新启动A/B各100步，单GPU顺序执行，服务锁/占用/STOP检查，保存两套独立权重。
4. 各自加载新权重，重新渲染固定测试视角；计算真实GT指标、独立LiDAR指标与局部图，不读取旧RGB当新渲染。
5. 汇报实际收益/退化和采纳决定；增加训练预算、学习Radar强度或改变控制模型属于后续单独确认事项。

本轮没有执行以上训练步骤；确认后才开始新增训练入口和GPUsmoke。
