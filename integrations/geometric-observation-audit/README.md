# 同源观察点云与几何审计

只读取scene-0383_hard_00的执行前归档状态，重放第0/3/6帧（0/0.75/1.5s）的原生HUGSIM前向。不训练、不重跑策略、不改参与者轨迹或模型。OFF/ON共用同一冻结RGB/期望相机Z深度，只改变诊断支路。

```bash
python3 integrations/geometric-observation-audit/run.py --gpu 0
```

需要该命令的执行进程能访问CUDA；不需要LiDARGS或Chamfer扩展。各阶段命令、退出码及日志写入 `paper_assets_export/hugsim_vs_lidargs_gpu/geometric_audit_scene0383/execution.json`。只对本脚本启动的子进程设置300s上限，不干预其他进程。

阶段顺序：prepare → 原版Gaussian renderer导出3帧RGB/期望Z/alpha/semantic → 实际PointCloudSource.capture → CPU几何审计 → 300 DPI图 → 新4.1节及同源CSV。

重要口径：

- `infos.pkl`与RGB是执行前状态；`data.pkl`同行是动作执行后状态，不可直接配对。
- 原版HUGSIM已有深度/语义输出，也有基于场景点云的碰撞检测；比较的是新增显式审计，不是声称原版只有RGB。
- source数据目录depth/*.pt来自UniDepthV2预处理，不可作为闭环渲染深度。着色深度图和初始化点云也不能替代数值渲染深度。
- 点云覆盖是CAM_FRONT有效视场，不是360°实测LiDAR。传感器安装变换为本次声明的自车原点虚拟传感器。
- 动态距离对比使用同像素相机射线的OBB入射面，转成距同一ego原点的距离后相减。另报框内点数与覆盖比例；OBB包络不是精确车身mesh真值，遮挡与框松弛可形成残差。
- 路面残差是固定语义/空间ROI上的内部平面性，不是独立路面测量真值。RANSAC只拟合参考平面，RMSE仍对全部ROI点计算，不只报内点。
- 纯视觉检查为实际RGB输入张量不变与观测包契约，不宣称本任务重新运行了完整UniAD网络。
- `report`只有存在真实native*.npz并完成审计后才写数值论文；没有渲染输入时拒绝造图或填零。

## 2026-12-01 CPU缓存重算与消融

已有3帧数值导出时自动跳过prepare/export。显式禁止GPU：

```bash
/path/to/existing/python -B integrations/geometric-observation-audit/run.py --skip-export --cpu-only
```

严格核对native_export_status与protocol哈希；缓存缺失/不匹配时CPU模式拒绝导出。旧协议/数值缓存不改，当前后处理代码哈希写入execution_ablation.json。修正OBB为底中心[z,z+dz]；A及Ours统一使用该修正，不把错误高度作为劣化基线。

表4-2的A为复现的“data同行动作后框+中心测距”朴素核验，不是HUGSIM官方精度算法；Ours为执行前配对+射线入射面核验。两者共用3DGS深度，不能据此声称提高重建精度。UniDepth原采集位姿和hard_00参与者内容不同（第0帧也有0.3m相机偏移），本次三个闭环帧均不可配对；主表B填N/A，独立原始帧自检保留在unidepth_alignment.json与正文附表。没有将单目先验强套至偏航闭环帧。

最终产物：table_4_1_mechanisms.csv、table_4_2_ablation.csv/.md、section_4_1_draft.md、fig4_1_geometric_audit_comparison.png/.pdf；审计子目录含ablation_frame_details.csv（含A两项分解）、ours_frame_stability.csv、unidepth_alignment.json。PNG为300DPI；PDF文字/框线保留矢量，密集点图栅格化以减少编码耗时。实际耗时按execution_ablation.json记录，不承诺固定10秒。
