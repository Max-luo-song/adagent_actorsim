# 六相机环视 RGB 与背景点云

新增的可选记录通道复用当前 HUGSIM 后端、实际自车位姿、源帧时钟和编辑后的参与者状态。UniAD 仍使用原三路相机；新通道不参与规划、控制或评分，不加载第二套模型。

## 配置

参见 [examples/cutin_surround_background_30.json](examples/cutin_surround_background_30.json)：

```json
"sensors": {
  "surround_rgb": {
    "enabled": true,
    "record_every_n_steps": 10,
    "width": 640,
    "height": 360,
    "horizontal_fov_deg": 90,
    "scene_layers": "all"
  },
  "lidar": {
    "enabled": true,
    "provider": "gaussian_depth_scan_v1",
    "scene_layers": "background_only",
    "record_every_n_steps": 10
  }
}
```

两通道均默认关闭。六相机 yaw 为 0、60、120、180、-120、-60 度，右手系 x 前/y 左/z 上；相机采用 OpenCV x 右/y 下/z 前。默认虚拟安装点为自车坐标 (0,0,1.8)m，可通过刚性矩阵 `sensor_to_ego` 修改。水平视场范围 60–140 度；六相机覆盖水平一周。这是虚拟针孔相机组，不是实测环视标定，也不保证原场景未观测方向的渲染质量。六相机共用原前相机 appearance ID，避免把三个曝光 ID 随意轮换到虚拟相机。

`scene_layers=background_only` 在 Gaussian collect 完成（包括 managed 资产追加）后、光栅化前，仅保留 Background 和 RoadNodes，过滤原生动态对象、交通灯、行人以及 managed 资产。恢复原生图层发生在 finally 中。不会修改对象状态或碰撞表示。Sky 仍可参与 RGB 合成，但不产生点云回波。如果背景训练时已经混入车辆残影，筛选无法清除此类背景错误；没有重建的遮挡区域也不会凭空补全。

背景筛选只适用于独立 Gaussian 扫描，不能用于原三相机深度回投 provider：后者无法恢复车辆遮住的背景。点云仍是高斯期望深度采样，未模拟物理首回波、反射强度、多径、运动畸变，也不是毫米波雷达。

## 产物与校验

实际闭环记录目录：`<job>/work/surround_rgb/`。

每个记录时刻包含六张 RGB PNG、带方向标签的 `surround_grid.png`、`calibration.npz`（六组 K/camera_to_world、自车位姿、安装矩阵、源时钟）和带 SHA256 的 receipt；序列 manifest 汇总所有帧。背景点云在 `<job>/work/optional_sensors/`，包含 NPZ、PLY、BEV 和筛选计数。平台结果校验源帧/修订号、图层配置及文件哈希，并把环视成员文件列为任务产物。

`record_every_n_steps=10` 对应每秒记录一次（现注册驱动 dt=0.1s）。两通道同时记录时，每个记录时刻增加 12 个视角渲染；不会承诺原来的实时帧率。连续视频需要设为 1，并承担额外耗时。

## 验证与运行

在仓库根目录执行 CPU 回归：

```bash
code/HUGSIM/.pixi/envs/default/bin/python -B -m unittest discover -s integrations/scene-platform/tests -p 'test_*.py' -v
```

GPU 分阶段命令（使用新 request ID，保留所有旧任务）：

```bash
D=integrations/scene-platform
T="$D/examples/cutin_surround_background_30.json"
bash "$D/run.sh" check "$T" --request-id surround_background_preflight_v1
bash "$D/run.sh" sensor-validate "$T" --request-id surround_background_diff_v1
bash "$D/run.sh" run "$T" --request-id surround_background_closedloop_v1
```

先检查 preflight，再做相同自车位姿/源帧 10、30、50 的 original/edited/reset 差分；差分不执行控制、不调用 UniAD。背景点云应对车辆轨迹编辑保持一致；全图层 RGB 应在干预后发生变化、reset 后恢复。通过后才运行 30 步真实闭环。全图层 RGB 的变化检查仅证明编辑影响观测，不认证视觉质量。

本次实际执行 check，在启动前被历史冻结检查阻断：`integrations/light-cutin-diagnostic/runtime.py` 与旧实验哈希不一致。目录解耦迁移后应由驱动维护流程重新核验并发布对应 release，然后再执行上面的 GPU 阶段。不要修改历史哈希或删除检查来绕过。新记录通道不自动晋升或更换控制器版本。

当前本次实现完成 CPU 校验；开发会话无 CUDA，尚未完成这两个新增模式的真实 GPU 差分或视频验收。合成测试中的遮挡恢复和方向正确不等于真实场景视觉质量通过。
