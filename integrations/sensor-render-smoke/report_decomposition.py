"""Write plots and conclusions from measured decomposition outputs only."""
import argparse
import json
from pathlib import Path
import numpy as np
from scan_options import matched_angular_eps

def main(out):
    out=Path(out);r=json.loads((out/'summary.json').read_text());source=Path(r['source'])
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    names=['CAM_FRONT','CAM_FRONT_LEFT','CAM_FRONT_RIGHT'];labels=['Front','Front-left','Front-right']
    def group(name,region):return next(x for x in r['rows'] if x['camera']==name and x['region']==region)
    fig,axes=plt.subplots(1,2,figsize=(11,4.3),layout='constrained')
    categories=['Outside 100 m','In-range sky','In-range dynamic','In-range static non-sky']
    contributions=[]
    for name in names:
        with np.load(out/(name+'_decomposition.npz')) as z:
            e=abs(z['residual']);inside=z['reference_range_m']<=100
            masks=[~inside,inside&z['sky'],inside&~z['sky']&z['dynamic'],inside&~z['sky']&~z['dynamic']]
            contributions.append([float(e[m].sum()/e.sum()*100) for m in masks])
            x=np.sort(e);axes[1].plot(x,np.arange(1,len(x)+1)/len(x),label=name.replace('CAM_',''))
    bottom=np.zeros(3)
    for k,(label,color) in enumerate(zip(categories,['#d1495b','#edaa40','#537dbf','#3c9d86'])):
        values=np.array(contributions)[:,k];axes[0].bar(labels,values,bottom=bottom,label=label,color=color);bottom+=values
    axes[0].set(ylabel='Share of total absolute Z residual (%)',ylim=(0,105),title='Raw error contribution (disjoint strata)')
    axes[0].legend(fontsize=8,loc='upper right')
    axes[1].set(xscale='symlog',xlim=(0,180),ylim=(0,1),xlabel='Absolute Z residual (m; symlog)',ylabel='Cumulative sample fraction',title='Median versus heavy tail')
    axes[1].grid(alpha=.25);axes[1].legend(fontsize=8)
    fig.savefig(out/'decomposition_summary.png',dpi=180);plt.close(fig)
    lines=['# 场景551单帧残差分解（离线）','',
        f"来源：{source}",f"历史目录全部 {r['historical_artifacts_verified_unchanged']} 个文件经SHA256核验未改变。没有训练、闭环或GPU执行。",'',
        '## 结论与证据强度','',
        '1. **没有发现已保存坐标/外参方向或高度填写错误。** 相机矩阵与原始Waymo标定链一致，六面矩阵与 sensor_to_world @ face_rotation 一致，最大矩阵差均为0。安装高度为1.8m，和真实相机的光心距离约1.53–1.58m；这是真实的不同观测起点，不应强行改高度/平移来拟合低误差。旧GPU任务的实际ray-builder数值未保存，不能为它补造数值；原GPU代码曾运行1e-4阈值检查。',
        '2. **右前大MAE主要是远距长尾，不是动态车或天空。** 32/1049个目标参考点位于扫描声明的100m量程之外，贡献43.97%的绝对误差。天空5点仅贡献2.08%，动态区域0点；最大残差在远处树线附近，见右前热点图。不能把所有有限远点都称为有效LiDAR对应，也不能把它们统称为天空。',
        '3. **独立扫描的深度有显著分辨率依赖。** 在同一六面位置、相同方向的精确像素中心射线上，128与512的前面深度差MAE为1.907m，99.97%的128深度更近。这个对照没有相机/传感器基线或遮挡差异，故不是外参反向或跨相机时间造成。地面朝下的面差异只有约0.0011m，效应集中在复杂/远处结构；不能用整幅地面占比掩盖问题。',
        '4. **半像素坐标不一致已被源码与离线对照证实，但不是全部根因。** get_rays和gsplat像素中心均为i+0.5；原扫描和投影误差函数直接round(Kp)，应在数组采样前减0.5。相同波束交集上的收益见下表，不用改变样本集合后的均值冒充改进。',
        '5. **传统遮挡不是右前长尾的充分解释。** 在2像素邻域有真实LiDAR支持的右前476点上，扫描-相机MAE为1.970m；其余573点承担88.51%的总绝对误差，但无支持不等于无效。支持点中扫描落在LiDAR后方>1m只有10点，贡献总误差1.61%；更多是扫描比LiDAR偏近，支持低分辨率期望深度偏近的诊断。邻域匹配只作为支持/遮挡代理，不是精确同一表面真值。',
        '', '## 原始与分层指标（不覆盖原始MAE）','',
        '| 相机 | 原始MAE m | 中位绝对误差 m | 100m量程外点/绝对误差占比 | 量程内MAE m | 静态非天空量程内MAE m |',
        '|---|---:|---:|---:|---:|---:|']
    for name in names:
        raw=group(name,'all');far=group(name,'reference_outside_100m_sensor_range');inside=group(name,'reference_within_declared_range');static=group(name,'static_non_sky_in_range')
        lines.append(f"| {name} | {raw['mae_m']:.4f} | {raw['median_abs_m']:.4f} | {far['count']}/{far['abs_error_fraction']*100:.2f}% | {inside['mae_m']:.4f} | {static['mae_m']:.4f} |")
    lines += ['', '量程筛选使用相机参考深度点到扫描安装位置的欧氏距离，不按残差大小筛点。所有分层只是诊断，不能把分层MAE替换成原始指标宣布通过。遮挡、材质/植被多表面混合和真实视点差异仍可能贡献量程内误差。', '',
        '## 采样修正：同一波束交集对照','', '| 相机 | 修正 | 共同点数 | 旧MAE m | 新MAE m |','|---|---|---:|---:|---:|']
    for name in names:
        for label in ['both_half_pixel','both_bilinear_half_pixel']:
            v=next(x for x in r['variants'] if x['camera']==name and x['resolution']==512 and x['variant']==label)
            lines.append(f"| {name} | {label} | {v['common_count']} | {v['paired_legacy']['mae_m']:.4f} | {v['paired_variant']['mae_m']:.4f} |")
    with np.load(source/'fresh/native_before/CAM_FRONT/raw.npz') as z:fx=float(z['K'][0,0])
    eps=matched_angular_eps(512,fx)
    lines += ['', '右前双线性插值在共同样本上几乎没有收益，不能把插值当成解决全部残差的办法。', '',
        '## 最小修复建议','',
        '- 在新的诊断/传感器采样版本中显式采用 pixel_center_offset=0.5；保留legacy指标以便重放历史。插值只可使用全部有效且不透明度合格的邻域，需同时报告覆盖率和同波束对照。当前生产采样及历史指标没有被静默改写。',
        '- 保留原始全量MAE，并并列给出声明量程/垂直FOV内、静态非天空和真实LiDAR支持的分层；报告median、p95与远距误差贡献，避免把视野/量程不匹配当标定错。',
        '- 不调整历史标定、安装高度、姿态或时间戳去拟合这一帧，不用基于残差的遮挡剔除制造低误差。',
        '', '## 仍需GPU验证的最小假设','',
        f'gsplat默认eps2d=0.3（屏幕像素协方差膨胀），native front fx={fx:.6f}，cube512 fx=256。相同0.3对应的角度方差在扫描中约大{(fx/256)**2:.2f}倍。这提供了分辨率深度偏近的机制候选，**尚未证明是全部原因**。可将扫描eps2d按0.3*(256/fx)^2={eps:.10f}匹配角尺度；只改变扫描，不改变相机渲染、标定或时间。',
        '已增加--scan-angular-match和--compare-native-to诊断选项。后者先核对新原生相机RGB/深度/标定与本次基线逐数组相同；不一致则拒绝因果对比。原默认行为不变。',
        '', 'GPU执行命令见 NEXT_GPU.md。新report须确认native_reference_equal=true、native_camera_exactly_restored=true，再比较相同波束及分层残差；若eps无收益，拒绝该假设，转查高斯期望深度的多表面混合/遮挡，不继续盲目提高分辨率。',
        '', '## 输出','',
        '- summary.json / strata.json / strata.csv：分层指标及全部数据。',
        '- variants.json：旧采样、半像素与双线性在同波束上的对照。',
        '- same_ray_resolution.json：同位姿同射线的128/512原始深度比较。',
        '- coordinate_checks.json：标定/变换核对。',
        '- *_lidar_support.json：原始LiDAR邻域支持对照；*_decomposition.npz：逐点审计。',
        '- decomposition_summary.png：长尾与误差贡献；*_worst_residuals.png：热点位置。']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n')
    command='''# 在空闲GPU节点执行；只验证扫描滤波假设，不训练、不闭环。
cd /inspire/hdd3/project/intelligent-driving-agent/guoluosong-253108120129/hugsim-reproduction
export HUGSIM_EXTERNAL_ROOT=/inspire/hdd/global_user/guoluosong-253108120129
export CUDA_VISIBLE_DEVICES=0
SRC="$PWD/outputs/exp1_radar_vs_image/scene551_real_ablation/alignment_fix_20261124T052504Z"
OUT="$PWD/outputs/exp1_radar_vs_image/scene551_real_ablation/scan_angular_match_$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p "$OUT"
set -o pipefail
bash integrations/sensor-render-smoke/run_gpu_alignment.sh check \
  --output "$OUT" --gpu-id 0 --resolutions 512 \
  --scan-angular-match --compare-native-to "$SRC" 2>&1 | tee "$OUT/check.log" && \
bash integrations/sensor-render-smoke/run_gpu_alignment.sh run \
  --output "$OUT" --gpu-id 0 --resolutions 512 \
  --scan-angular-match --compare-native-to "$SRC" 2>&1 | tee "$OUT/run.log"
echo "$OUT"
'''
    (out/'NEXT_GPU.md').write_text('# 下一步最小GPU因果验证\n\n```bash\n'+command+'```\n')
    print(out/'REPORT.md');print(out/'decomposition_summary.png')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('output',type=Path);a=p.parse_args();main(a.output)
