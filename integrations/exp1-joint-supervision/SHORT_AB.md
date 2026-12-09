# 场景551短程监督微调对照

新增入口是 `run_ab.sh`，复用已通过的 `reuse_smoke.py`，未修改其冻结源码或原报告。不存在新闭环、UniAD训练、在线点云注入或新雷达反射模型。

## 冻结协议

- 输入冒烟：`outputs/exp1_radar_vs_image/scene551_real_ablation/lidar_reuse_20261124T070656Z`。只复用其通过证据、代码和参数；不用冒烟A/B权重初始化。
- 两臂从同一个原始551父checkpoint分别加载，静态Background/RoadNodes的means和features_dc共4组参数可更新，其他PBR、光照、动态节点、相机参数保留。相同seed=0、Adam、means LR=1e-5、features_dc LR=1e-4，无增密/裁剪/调参搜索。
- A：`0.8*L1 + 0.2*(1-SSIM)`，训练不构造LiDAR loader。B：相同RGB损失，另加`0.01*DepthLoss`，原生L1、不归一化、不逆深度。
- 每臂先做6步pilot（2帧×3相机）；通过后，**重新加载原始父权重和新optimizer**，每臂做60步short（20帧×3相机）。不把pilot训练延续到short，不根据测试集决定早停/参数。单臂墙钟预算1800秒；未达完整更新次数即失败，不把部分结果作为可比完成。
- 帧以0为起点，完整时钟199帧/10Hz不变。测试为10,20,...190，共19帧。训练候选为1..198排除测试，共179帧；第0帧因flow标签全未知而排除。对179帧以独立NumPy RNG(seed=0)排列，取前20帧，每帧三相机，完整样本表写入protocol.json。未抽到的训练候选帧本轮不参与优化。
- 三相机始终是0前、1左前、2右前；完整GT分辨率、原GT resize/undistort与渲染K沿用冒烟。曝光/GlobalLighting采用同一个现有Renderer原生策略，不同时改变光照插值策略。
- 测试原始视角共57张，每臂单独加载新权重后重新GPU渲染。输出PSNR/SSIM/严格完整checkpoint LPIPS-Alex，逐图及宏平均；另列排除曾诊断的10/30/50帧后的48张RGB均值。这不是密封盲测试，也不声称跨场景泛化。
- 几何参考是真实单帧Waymo点云label=0，经原生loader、相机K/pose和最近Z投影；只计固定GT Z在(0.01,80)m的支持。所有有限预测深度均计误差，不按alpha、残差或当前模型剔除；非有限预测直接失败。保留MAE/RMSE/median/p95/bias和0.01–20、20–40、40–80m分层。全量点池统计与RGB逐图宏平均明确分开。此误差包括稀疏点可见性/期望深度的表征差异，不等同于外参标定误差。
- 单帧适配子类只修正原loader单时间戳归一化的0/0；二进制读取/截断/坐标变换仍由原WaymoLiDARSource执行。再把该帧局部世界重定位到原场景第0帧世界；CPU与冒烟0..2帧原加载器逐点比较，阈值1e-4m。时间始终显式用源frame_id，不拿单帧局部时钟驱动演员。
- NovelView另取测试帧50/100/150，在ego系左右各偏移0.5m、保持原朝向，共18张/臂。保存重新渲染图，但没有实拍RGB或新位姿首回波GT，**不输出其PSNR/LPIPS/几何精度结论**。
- 在线点云导出开关独立，当前关闭；不实例化驾驶决策模型。离线训练/评测中的LiDAR不写入在线策略包。这不是实际UniAD forward的端到端隔离认证。

## 运行

在仓库根目录运行。已准备的最终协议目录为：

```
outputs/exp1_radar_vs_image/scene551_real_ablation/short_ab_20261124_v2
```

首次CPU准备、GPU分阶段命令：

```bash
export HUGSIM_EXTERNAL_ROOT=/inspire/hdd/global_user/guoluosong-253108120129
D="$PWD/integrations/exp1-joint-supervision"
R="$PWD/outputs/exp1_radar_vs_image/scene551_real_ablation/short_ab_20261124_v2"

bash "$D/run_ab.sh" prepare --output "$R"
bash "$D/run_ab.sh" pilot --output "$R"
bash "$D/run_ab.sh" short --output "$R"
bash "$D/run_ab.sh" evaluate --output "$R"
```

每一步成功后再执行下一步；可用`&&`连接GPU三步。GPU阶段检查服务worker.lock、STOP和GPU0占用，遇冲突停止，不杀其他任务。若需其他GPU，同时设CUDA_VISIBLE_DEVICES与--gpu-id匹配。当前环境CUDA不可用，尚未执行GPU pilot/short/evaluate。

已完成且hash、协议兼容的臂会复用，不重训。失败/未完成目录保留并拒绝覆盖；修复代码后需在新R重新prepare，不能改旧protocol的源hash绕过冻结。CPU report可独立重做：

```bash
bash "$D/run_ab.sh" report --output "$R"
```

## 产物与结论边界

- `protocol.json`：显式帧表、60个训练样本、全部测试/NovelView、来源hash、指标协议。
- `pilot/{A,B}/`、`short/{A,B}/`：完整checkpoint、config.yaml、逐步progress.json、receipt.json。每个阶段独立从父权重起步。`pair.json`核对同初始化、同顺序、同预算和初始RGB损失；记录实际耗时。CUDA原子操作的bitwise确定性未认证。
- `evaluation/{A,B}/`：独立重载与真实GPU渲染回执、每图RGB/GT/几何参考残差、逐图指标；`novel/`为新位姿图。
- `metrics.csv`、`summary.json`、`REPORT.md`：完整分项、分层及B−A增减；`comparisons/`为预先固定帧10/90/170的三相机GT/A/B及固定ROI放大图。
- 两份微调模型分别是`short/A/checkpoint_final.pth`、`short/B/checkpoint_final.pth`。检查实际参数差异，不用文件名/hash或复用RGB冒充有效对照。

明确称为**共同LiDAR监督父权重初始化下，RGB-only与RGB+LiDAR的监督微调对照**。不称“从未用LiDAR的A”“原版HUGSIM成绩”或“物理毫米波Radar联合建模”。60步是短程探索，不预设B提分；指标改善、持平或退化都原样报告，不自动采纳到默认平台。
