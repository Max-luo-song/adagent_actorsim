"""Plots/report for measured angular tail attribution, plus a proposal link."""
import argparse
import json
from pathlib import Path
import numpy as np

def main(out):
    out=Path(out);r=json.loads((out/'summary.json').read_text())
    names=['CAM_FRONT_LEFT','CAM_FRONT','CAM_FRONT_RIGHT'];labels=['Front-left','Front','Front-right']
    def find(name,key):return next(x for x in r['strata'] if x['camera']==name and x['stratum']==key)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(7,4.5),layout='constrained')
    for name,label in zip(names,labels):
        with np.load(out/(name+'_point_audit.npz')) as z:e=np.sort(abs(z['residual']))[::-1]
        ax.plot(np.arange(1,len(e)+1)/len(e)*100,np.cumsum(e*e)/(e*e).sum()*100,label=label)
    ax.axvline(5,color='gray',ls='--',lw=1);ax.set(xlim=(0,25),ylim=(0,100),xlabel='Largest residual samples (% of points)',ylabel='Cumulative squared error (%)',title='A small tail dominates RMSE')
    ax.legend();ax.grid(alpha=.25);fig.savefig(out/'tail_concentration.png',dpi=180);plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(12,3.8),layout='constrained')
    controls={x['camera']:x for x in r['paired_scan_control']}
    for ax,metric,title in zip(axes,['mae_m','median_abs_m','p95_abs_m'],['MAE on common rays','Median abs error on common rays','p95 on common rays']):
        x=np.arange(3);b=[controls[n]['baseline_on_common'][metric] for n in names];c=[controls[n]['candidate_on_common'][metric] for n in names]
        ax.bar(x-.18,b,.36,label='Original eps2d');ax.bar(x+.18,c,.36,label='Angular matched');ax.set(xticks=x,xticklabels=labels,ylabel='metres',title=title)
        ax.grid(axis='y',alpha=.2)
    axes[0].legend(fontsize=8);fig.savefig(out/'paired_metrics.png',dpi=180);plt.close(fig)
    lines=['# angular_match_20261124T055624Z 长尾分析','',
        '本轮只做CPU分析和接入方案，没有新GPU渲染、训练或闭环。原GPU目录47个文件经SHA256核验未变。',
        f"实际ray-builder最大矩阵误差 {r['ray_builder_max_matrix_error']:.9g}，原生RGB-D与历史基线一致，扫描前后精确恢复。",'',
        '## 长尾集中度','',
        '| 相机 | 点数 | MAE m | RMSE m | median m | p95 m | 最大5%点数 | 绝对误差贡献 | 平方误差贡献 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for n in names:
        a=find(n,'all');t=find(n,'top_5pct_abs_residual')
        lines.append(f"| {n} | {a['count']} | {a['mae_m']:.3f} | {a['rmse_m']:.3f} | {a['median_abs_m']:.3f} | {a['p95_abs_m']:.3f} | {t['count']} | {t['abs_error_fraction']*100:.2f}% | {t['squared_error_fraction']*100:.2f}% |")
    lines += ['', '中位数只描述中间样本；RMSE平方放大稀少的大残差。三相机最大10%残差点贡献96%以上平方误差。因此低median和高p95/RMSE同时成立，并非统计程序相互矛盾。', '',
        '## 已确认的误差集中区域（重叠分层，不可直接相加）','',
        '| 相机 | 范围 | 点数 | MAE m | 绝对误差贡献 | 平方误差贡献 |', '|---|---|---:|---:|---:|---:|']
    for n in names:
        for key in ['beyond_100m','depth_edge_5x5_gt2m','seam_lt1deg','seam_1_to3deg','sky','dynamic','no_lidar_support_2px']:
            a=find(n,key);mae='NA' if a['mae_m'] is None else f"{a['mae_m']:.3f}"
            lines.append(f"| {n} | {key} | {a['count']} | {mae} | {a['abs_error_fraction']*100:.2f}% | {a['squared_error_fraction']*100:.2f}% |")
    lines += ['',
        '- 右前：35个参考点超出100m声明量程，占45.26%绝对误差、77.89%平方误差；热点位于远树线。313个深度边界代理点贡献92.58%绝对误差、98.63%平方误差，其中包含上述远点。',
        '- 右前接缝：<1度38点只贡献3.34%绝对误差，1–3度99点贡献9.58%；>=10度仍贡献54.96%。接缝不是右前总体长尾的充分或主要解释，face3右侧面更高的67.33%绝对误差贡献也可能来自它所观测的树线内容，不能单凭face编号判定拼接坏了。',
        '- 左前：没有>100m参考点；342个深度边界代理点贡献60.05%绝对误差。648个LiDAR邻域支持点中，83个扫描点比近邻LiDAR更深>1m，承担总平方误差55.91%，与遮挡/多表面或变窄滤波下近景漏覆盖一致；2px匹配仅是代理，不是严格可见性真值。',
        '- 前视：317个深度边界代理点承担85.62%平方误差；高误差以边界/多表面和少量远点为主，所有投影点都来自前方cube face0，接缝不是该相机的解释。',
        '- 天空/动态：右前天空仅7点，动态0点；左前动态98点也只承担4.67%绝对误差。不能将长尾主要归因于天空或运动物体。',
        '- 现有六面FOV=90度，边界没有足够宽的真实重叠带，不能靠夹住越界像素伪造跨面一致性。如果需证明接缝不连续，应单独做带overscan的同射线双面渲染对照，而非直接删掉接缝点。',
        '', '## 滤波改动的结论：不推广为全局默认','',
        '| 相机 | 共同波束数 | 原MAE→新MAE m | 原p95→新p95 m |', '|---|---:|---:|---:|']
    for n in names:
        c=controls[n];b=c['baseline_on_common'];a=c['candidate_on_common']
        lines.append(f"| {n} | {c['common_count']} | {b['mae_m']:.3f} → {a['mae_m']:.3f} | {b['p95_abs_m']:.3f} → {a['p95_abs_m']:.3f} |")
    lines += ['',
        '角尺度匹配改善典型样本和前视整体，但在右前共同波束上退化，左前p95也变差。这与滤波足迹变窄后边界/植被射线落入不同表面的机制相容，尚不足以断言单一光栅化因素。保持scan-angular-match为实验选项，生产默认不更改。',
        '', '## 最小修复／分层方案','',
        '1. 保留全量MAE/RMSE/median/p95，不通过截断高残差或删除top5%制造通过。并列报告100m量程/FOV内、静态非天空、5x5深度边界、距cube接缝角度及LiDAR支持分层；阈值与分母固定。',
        '2. 报告样本数、共同波束与绝对/平方误差贡献；区分评价集合变化和真实同波束改进。当前CSV已给出全部3575个投影样本的ray_index、uv、面编号、接缝距离、深度、误差、边界和语义标签。',
        '3. 原始统计保留legacy，新增采样版显式使用像素中心i+0.5；双线性只在四邻域均有效且非强边界时使用，边界报告不作自动修补。半像素修正不是本轮全部长尾的解释。',
        '4. 接入几何监督使用真实单帧LiDAR、同K去畸变及最近Z-buffer；不要把独立Gaussian期望深度当训练GT。可用第一回波/表面一致性作为后续独立provider研究，不能把已有expected-depth改个名字当首回波。',
        '5. 当前证据足以规划模块，不需继续扩大GPU分辨率或再调eps。训练之前先通过真实点云投影和梯度契约smoke；跨视角期望深度原始MAE继续作为诊断，不要求它伪造为零。',
        '', '## 联合模块接入计划','',
        '详细计划：integrations/exp1-joint-supervision/PLAN.md。状态：等待确认，不执行训练。',
        '两开关独立：离线modeling.geometry_supervision.enabled、在线observation.pointcloud.enabled；纯视觉decision.allow_pointcloud=false固定。第一版只用Waymo LiDAR几何，不宣称物理Radar。',
        '拟流程：CPU准备及损失/坐标契约测试 → 每臂独立3步GPU梯度/保存重载smoke → 同一父权重各自100步、相同参数与seed的独立微调 → 分别加载新权重重新GPU渲染固定视角，计算真实GT指标和几何分层。smoke输出不得当正式初始化；当前不执行这些步骤。',
        'A=0.8 RGB L1+0.2(1-SSIM)；B=同上+0.01真实LiDAR Z L1。两臂训练容量一致，静态几何与实际颜色参数可训练，动态节点/PBR额外材质/GlobalLighting冻结，关闭增密裁剪与额外几何正则。',
        '共同父checkpoint本身已有点云历史监督，因此A应标成RGB-only微调，不宣称从未用LiDAR或原版HUGSIM基准。若需严格无点云A，从图像/SfM初始化另立实验。',
        '第一版真实联合建模是共享高斯几何接受LiDAR监督，不将XYZ拼到RGB材质通道；当前日志12项是PBR/几何参数字段。保持GlobalLighting/多节点完整schema。',
        '已发现需修的接入点：NovelView loader固定不建LiDAR源；原图像与LiDAR缓存投影可能使用不同K；原同像素深度覆盖不保证最近Z；原resume保存条件可能不写新checkpoint。不能只改yaml开关就声称模块接通。',
        '独立两份权重、独立optimizer和真实参数差分、各自重新渲染是强制门禁。即使两张实际渲染图恰好相同也如实报告，不复制旧RGB、不伪造视觉差别。',
        '点云只在离线训练和旁路观察中使用；评测时另审计实际决策forward允许列表，使用相同RGB与时序状态的点云哨兵置换检查隔离。',
        '', '## 文件','',
        '- point_attribution.csv：全部逐点归因，含ray_index和投影位置；*_point_audit.npz：逐点数组。',
        '- strata.csv、summary.json：分层与共同波束统计。',
        '- *_top20.png：长尾热点；tail_concentration.png：平方误差集中度；paired_metrics.png：共同波束对比。']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n')
    print(out/'REPORT.md');print(out/'tail_concentration.png')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('output',type=Path);a=p.parse_args();main(a.output)
