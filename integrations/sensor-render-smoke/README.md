# Scene551 图像与模拟点云旁路 Smoke

本模块只做独立的盘点和历史真实观测重放，不修改训练、渲染后端、控制器、闭环主逻辑或模型输入。当前传感器是高斯期望深度模拟点云，不是物理毫米波雷达，也不是实测 LiDAR。

三组使用同一源帧的三路 RGB：A 无点云；B 复用独立 Gaussian 扫描但不做运行前同步门禁；C 使用同一份点云并做时空一致性校验。B 仍在事后计算同一套几何指标，避免只对 C 选择性报告。C 的校验不修补点云，不改善 RGB；正确情况下三组图像指标相同。这是旁路接入 smoke，不是雷达辅助渲染质量或驾驶增益消融。Baseline 表示 image-only 配置，不代表重跑原版 HUGSIM。

默认复用场景551历史作业 `mock_197adce33a9987459f49d5ba` 与 `sensor_scan_sync_v1` 的源帧10。按相同场景清单、车辆轨迹脚本、原始自车位姿、时钟、修订号验证；不同历史作业的 generation UUID 不直接比较。原始/编辑轨迹在此时尚未分化。只接纳共同初态，不将后续已经运动的相机与固定自车位姿的历史扫描拼接比较。

## 命令

在仓库根目录，先设置可写缓存和 CPU 线程限制：

```bash
export LD_LIBRARY_PATH="$PWD/outputs/gpu_test_service/jobs/unified-open-closed-172-20261022-v4/chain_repair/phase46/cutin551_white_edge_v1/native_runtime/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export MPLCONFIGDIR=/tmp/hugsim-radar-image-mpl
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
PY=code/HUGSIM/.pixi/envs/default/bin/python
OUT=outputs/exp1_radar_vs_image/scene551_smoke_v5
"$PY" -B integrations/sensor-render-smoke/run.py inventory --output "$OUT"
"$PY" -B -m unittest discover -s integrations/sensor-render-smoke -p 'test_*.py' -v
"$PY" -B integrations/sensor-render-smoke/run.py smoke --output "$OUT"
```

如果资产在仓外，请设置 `HUGSIM_EXTERNAL_ROOT` 为包含 `adscenegraph/` 的资产根目录。缺省映射为仓内 `assets/external`；目录不存在时会按实际错误退出，不猜测或篡改原清单。

`--source-job`、`--scan-job` 可覆盖两个历史作业路径。smoke 目录存在时拒绝覆盖；失败时保留 error.json，不自动删实验。新的重试使用新输出目录。命令及退出码保存在 `commands.jsonl`，外部探针标准输出/错误保存在 `logs/`。

## 指标与隔离

- PSNR、SSIM：全图 RGB 对真实源相机 JPG，参考图按源数据加载器以 PIL bilinear 严格缩小0.5倍，再按 source config 的 undistort 开关、源 K/畸变参数执行 cv2.undistort。无掩码、不伪称留出帧泛化。完全相同图像的 PSNR 用 null + psnr_infinite=true 表示，不写非标准 JSON Infinity。
- LPIPS-Alex：优先复用场景 checkpoint 内全部 `lpips.net.*` 参数，使用本地 torchmetrics 实现并 strict load。网络初始化后全部参数/缓冲严格覆盖，不用随机网络测量；无下载。若缺参数/接口不匹配，记录完整错误并置 null，结果为 partial_missing_lpips。
- 跨模态几何：独立六面扫描生成的点云变换到原生相机坐标，投影到相机期望深度图，计算相机 Z 残差的 MAE、RMSE、median、p95 和0.25m内比例。只要求投影可见、正深度、alpha>=0.9，不按残差筛掉遮挡错误。这个误差包括低分辨率 cubemap、多视角不透明度混合及遮挡，不是实测雷达精度。
- 时空门禁：源帧/时间、修订、安装矩阵与位姿链、NPZ/receipt一致性及历史共享对象张量证据。不将零元数据残差解释为零跨模态几何误差。
- 隔离：调用实际 `uniad_bridge.to_uniad` 比较 A/B/C 输出摘要，确认点云旁路字段不会进入该桥的模型输入。实验不实例化决策模型/控制器；此探针不代替完整模型运行时隔离认证。
- 独立负对照：人为注入0.5m安装误差、0.1s时间误差，只测试检查器是否拒绝，明确不作为 B 组真实数据或“改进”证据。

## 产物

`inventory.json`/`INVENTORY.md`：代码、资产、历史结果及探针日志。

`smoke/inputs.json`：输入和实现 SHA256，含 checkpoint。

`smoke/summary.json`、`metrics.csv`：三组图像与几何逐项结果。

`smoke/image_comparison.png`：真实 GT 与 A/B/C；`scan_projection_comparison.png`：点云投影及残差颜色。绿色<=0.25m，黄色<=1m，红色>1m，不代表类别或安全等级。

`smoke/calibration.json`、`sync_checks.json`、`isolation.json`、`negative_controls.json`：标定、时钟、旁路与检查器敏感性证据。

所有图像/点云为已有实际 GPU 输出的重放/导出，未执行新 GPU 渲染、训练或闭环。要验证“传感器开关是否影响实际渲染器状态”，还需 GPU 上重新运行成对渲染；本 smoke 不越过历史驱动冻结检查。

兼容性：历史 checkpoint 含 NumPy 标量，weights_only=True 读取失败时仅对本项目可信历史 checkpoint 使用旧加载器，并记录异常；LPIPS 的两个标准缩放缓冲在 torchmetrics 中不持久化，显式复制核验后，对其余全部状态 strict load。原 checkpoint 和环境依赖均不修改。

## GPU 单帧对齐诊断（Exp1 第一步）

`gpu_alignment_probe.py` 是新的独立渲染诊断入口，不调用历史闭环 release 的运行入口，不修改/晋升其准入状态。复用现有初始化支持及 backend，记录本次实际源文件哈希与 checkpoint。当前仅验证了语法、CLI 和无CUDA失败路径，GPU路径待实际执行。

```bash
export HUGSIM_EXTERNAL_ROOT=/path/to/external-assets
export CUDA_VISIBLE_DEVICES=0
OUT=outputs/exp1_radar_vs_image/scene551_real_ablation/alignment_gpu_new_run
bash integrations/sensor-render-smoke/run_gpu_alignment.sh check --output "$OUT" --gpu-id 0
bash integrations/sensor-render-smoke/run_gpu_alignment.sh run --output "$OUT" --gpu-id 0 --resolutions 128 512
```

仅在 check 成功后运行 run。GPU须空闲；脚本遵守已有服务锁、GPU进程占用和 STOP 文件，不启动 UniAD/控制器/训练。

输出 `report.json`、`fresh/native_before|native_after/<camera>/raw.npz`、`fresh/cube_128|cube_512/face_*/raw.npz`、扫描点云及 `fresh/alignment_128.png` / `alignment_512.png`。每次 ray builder 的实际 camera_to_world 与声明外参都会核对并保存。记录扫描前后原相机的 RGB/深度/标定是否精确恢复；不会通过坐标缩放拟合、残差过滤等办法强行通过。

进程失败会保留 `check_error.json` 或 `run_error.json`。失败 run 目录不覆盖，重试使用新的 OUT。诊断完成不自动意味着对齐验收通过，也不自动进入训练。

标定迁移兼容修复：`probe_assets.prepare_scene_spec` 会把本次诊断的局部 source report 中 inputs 指向原生 data_dir，先逐文件核验 source report 已登记的内外参 SHA256，再执行真正的 SceneSpec.read。原清单及标定数值保持不变。check 阶段现已包含该完整场景预检；CPU 环境可用 `check --assets-only` 只测资产和接口（不会宣称GPU通过）。本次CPU验证见 `outputs/exp1_radar_vs_image/scene551_real_ablation/calibration_path_fix_cpu_v1/preflight.json`。

## CPU 残差分解与扫描角尺度滤波假设

`decompose_alignment.py --source <已有GPU输出> --output <新的目录>` 会复现全部原始MAE，并按真实天空/动态掩膜、声明量程/垂直FOV、真实LiDAR邻域支持分层；同时在共同波束上比较半像素及插值方式。`report_decomposition.py <新目录>` 生成独立图表和结论。历史目录所有文件会在分析前后核验SHA256，不写回。

2026-11-24离线结果见 `outputs/exp1_radar_vs_image/scene551_real_ablation/offline_decomposition_v2/REPORT.md`。量程/语义分层不得替换原始MAE当作通过验收；LiDAR两像素邻域只作对应支持代理，不是真值精确匹配。

新增GPU诊断可选参数 `--scan-angular-match --compare-native-to <已有GPU输出>`：只对独立扫描临时设置 `eps2d=0.3*(cube_fx/native_front_fx)^2`，保持原生相机默认参数；进入扫描前核对新原相机RGB-D/标定与历史基线逐数组相同，退出后再核对恢复。report的 `paired_scan_control` 同时保存可见点数、共同波束数及共同波束上的新旧误差，防止把覆盖率下降当作改善。该机制尚未GPU验证，默认不启用，不更改生产provider/旧指标。可复制的命令在离线结果目录 `NEXT_GPU.md`。
