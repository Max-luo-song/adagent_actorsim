# ActorSim source collection

本目录集中保存 ActorSim 项目源码副本，原工作区源码和实验产物保持原样。为保留现有 import 与脚本调用关系，内部沿用仓库相对布局；没有把不同运行环境的模块强行合并成一个 Python 包。

| 目录 | 内容 |
| --- | --- |
| `code/scene_reconstruction/` | 异构高斯场景图重建、PBR/光照、动态节点、相机渲染及独立 `lidargs` 源码 |
| `code/HUGSIM/` | 上游 HUGSIM 仿真、运动学、评分、原生重建与渲染代码 |
| `code/UniAD_SIM/` 等 | 驾驶模型及其依赖源码；模型权重另行获取 |
| `integrations/scene-platform/` | 统一 JSON 工具协议、编辑调度、传感器旁路与仿真生命周期 |
| `integrations/chain-repair/` | 已迁移的历史运行依赖，保留 phase 层级 |
| `integrations/novel-view-*/` | 新视角、换位、DiFix 伪目标、ROI 处理及离线蒸馏 |
| `integrations/exp1-joint-supervision/` | RGB / RGB+深度监督实验入口 |
| `integrations/_shared/` | 根路径与外部资源定位 |
| `waymo23-native-import/` | Waymo 原生数据接入与公共适配 |
| `tools/` | 本次源码归集与 CPU 核验脚本 |

从 [平台说明](integrations/scene-platform/README.md)、[传感器接口](integrations/scene-platform/SENSORS.md) 和各重建模块 README 开始。各上游 LICENSE、NOTICE 保留原许可；本整理没有将第三方实现重新声明为原创或更改许可。

## 使用与核验

```bash
cd actorsim
source env.sh
python3 -B tools/verify_snapshot.py
python3 -B integrations/scene-platform/cli.py --help
```

`env.sh` 将源码根目录定位到本目录，输出默认写到本目录 `outputs/`。可通过 `ACTORSIM_OUTPUT_ROOT` 与 `ACTORSIM_EXTERNAL_ROOT` 分别指定实验存储和外部资产目录。GPU 模块需安装各自依赖；不要把 CPU 入口检查解释为重建或闭环实测通过。

## 资源与边界

此处仅整理源码和文本配置，不包含数据集、归档 checkpoint、编译扩展、虚拟环境、视频、论文渲染输出、外部软链接目标或密钥。独立 LiDARGS 的 CUDA 扩展需要按其源码与环境重新构建；观测点云旁路、训练态 DepthLoss 与独立 LiDARGS 是不同模块，不能互相替代。

私有补丁代理目录、campaigns 与密封验证材料不复制；已有保护目录与后台任务不读取或修改。公开控制器及平台适配源码保留，但依赖冻结资产、旧代码哈希或私有任务材料的历史流程不会因复制源码自动恢复。某模块缺少资产时应按其 README 单独配置，不能把历史结果当成本目录的运行结果。

`source_manifest.json` 记录每个复制文件的相对路径、大小、SHA256 和显式排除项，`verification.json` 记录实际 CPU 检查。`tools/collect_sources.py` 可从父工作区重新归集；遇到本目录已修改的副本会拒绝覆盖。此目录不是经完整 GPU 回归认证的独立发布版。

整理副本仅对 `integrations/_shared/paths.py` 增加了嵌套根路径的重复展开保护，防止在 `actorsim/` 下解析配置时反复追加目录名。清单同时记录该文件的原始 SHA256 与整理后 SHA256；父工作区对应文件没有修改。重新归集时该适配文件会触发覆盖保护，应先审阅差异。
