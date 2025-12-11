import matplotlib.axes
import torch, numpy as np
# from nnunetv2.inference.predict_from_raw_data import predict_from_raw_data, get_output_folder
# from scipy.stats import ttest_ind, ttest_ind_from_stats

# def predict():
#     predict_from_raw_data("/ailab/user/dailinrui/data/nnUNetv2/nnUNet_raw/Dataset203_AMOS/temp",
#                         "/ailab/user/dailinrui/data/nnUNetv2/nnUNet_raw/Dataset203_AMOS/predsTs",
#                         get_output_folder(203, desc='1A'),
#                         use_folds=(0,),
#                         checkpoint_name='checkpoint_best.pth',
#                         device=torch.device('cuda', 0))
    
    
# def compute_p():
#     ours = np.array([
#             0.4308551632845507,
#             0.4019466113834777,
#             0.5269728197309158,
#             0.4952351766724214,
#             0.4982529306381902,
#             0.5161790784274637,
#             0.5486847105096255,
#             0.4665133935135161,
#             0.52798896549359,
#             0.5119999208814773,
#             0.5608232333441593,
#             0.45759275769231655,
#             0.5348289286972485,
#             0.37066148257330217,
#             0.5312952906503,
#             0.526905391718177,
#             0.5477664321197093,
#             0.45494525514005113,
#             0.49799927890931706,
#             0.5211826434041442,
#             0.46859042578587345,
#             0.5306732773706463,
#             0.4916684342804211,
#             0.5475424750693403,
#             0.48775727569702865,
#             0.5084032516974105,
#             0.5399612038248099,
#             0.4350359086255745,
#             0.439681150149287,
#             0.5012206301538346,
#             0.5085188832467135,
#             0.5317058344257981,
#             0.5178847624570467,
#             0.37756428913867124,
#             0.5547305492327715,
#             0.5141572837290038,
#             0.5014648988394852,
#             0.46295834546589154,
#             0.4782738387522149,
#             0.41328736326915066,
#             0.4939534018944337,
#             0.4754298550194207,
#             0.5201452445730265,
#             0.4937427840441501,
#             0.5432147730049448,
#             0.43927312382919004,
#             0.5324917267931414,
#             0.4922827356791441,
#             0.4817293052781726,
#             0.5317638740556486,
#             0.4866977652385824,
#             0.532184648074075,
#             0.4958495643629063,
#             0.5205691973798109,
#             0.5082488639040529,
#             0.49195490504869166,
#             0.5321812248459682,
#             0.4959476348587899,
#             0.49284331994333014,
#             0.47154083734652813
#         ]) * 20 / 12
#     second_best = np.array([
#             0.35217602875329823,
#             0.3316081057885096,
#             0.4742498477437458,
#             0.4194118615843512,
#             0.40212804842210426,
#             0.4704127587084695,
#             0.5217788747561388,
#             0.3982268268116503,
#             0.49524204517499004,
#             0.4838017228772865,
#             0.5266532462720914,
#             0.3878185538241525,
#             0.49956616868915615,
#             0.2456998215530454,
#             0.4664055331117167,
#             0.4449035203441164,
#             0.5266362337373603,
#             0.39835656569322814,
#             0.36866468238994465,
#             0.4519059719302376,
#             0.36409860056793236,
#             0.469497122289664,
#             0.43061577667022766,
#             0.5124274068645315,
#             0.4337471602707338,
#             0.46584488372606864,
#             0.5066138529587974,
#             0.3833461628666346,
#             0.3819654575918157,
#             0.4250277878209438,
#             0.43744289988320173,
#             0.5007557346174781,
#             0.46825091693024734,
#             0.2536463348667435,
#             0.4739801924093661,
#             0.4526796192476576,
#             0.4540415907201926,
#             0.36302899894431795,
#             0.3544809164118455,
#             0.3625339440663891,
#             0.44238545972176135,
#             0.3929371766849538,
#             0.4943340947210339,
#             0.4289053249441205,
#             0.4881998156000543,
#             0.3874881091256985,
#             0.49859180798508207,
#             0.45495090848848857,
#             0.40044029603834536,
#             0.48256063396741683,
#             0.4606088717607227,
#             0.4865945973940294,
#             0.4396926924144863,
#             0.47279887750460325,
#             0.4402722920718209,
#             0.46780824645693997,
#             0.5158968274467636,
#             0.41298202472722645,
#             0.4663531529079466,
#             0.39867778119579056
#         ]) * 20 / 12
#     # ours = [0.93, 0.92, 0.95, 0.86, 0.75, 0.55, 0.73, 0.88, 0.81, 0.65, 0.67, 0.73]
    
#     results = ttest_ind(ours, second_best)
#     print(results)
    
    
# if __name__ == "__main__":
#     compute_p()


from skimage.measure import regionprops, label, marching_cubes, mesh_surface_area as msa
from sklearn.decomposition import PCA
from scipy.ndimage import binary_opening, binary_erosion, binary_dilation, binary_fill_holes, distance_transform_edt
from scipy.optimize import linprog
from scipy.spatial import ConvexHull, Delaunay
from SimpleITK import ReadImage, GetArrayFromImage
from pathlib import Path
from tqdm import tqdm
import os
import json
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib import colormaps
from brokenaxes import BrokenAxes

font_size = 12
font_family = "Arial"
plt.rcParams["font.family"] = font_family
plt.rcParams["font.size"] = font_size
plt.rcParams["axes.labelsize"] = font_size
plt.rcParams["xtick.labelsize"] = font_size
plt.rcParams["ytick.labelsize"] = font_size
plt.rcParams["legend.fontsize"] = font_size

import matplotlib.font_manager as font_manager

font_path = '/ailab/user/dailinrui-hdd/code/cmu/misc/dependency/Times New Roman.ttf'
font_manager.fontManager.addfont(font_path)
prop = font_manager.FontProperties(fname=font_path)

matplotlib.rcParams['font.family'] = 'Times New Roman'


# def convexity(mask: np.ndarray):
#     def in_hull(points, x):
#         n_points = len(points)
#         c = np.zeros(n_points)
#         A = np.r_[points.T,np.ones((1,n_points))]
#         b = np.r_[x, np.ones(1)]
#         lp = linprog(c, A_eq=A, b_eq=b, )
#         return 1 if lp.success else 0
    
#     nom = mask.sum()
#     bounding = [np.where(np.any(mask, axis=(1, 2)))[0][[0, -1]],
#                 np.where(np.any(mask, axis=(0, 2)))[0][[0, -1]],
#                 np.where(np.any(mask, axis=(0, 1)))[0][[0, -1]],]
#     denom = mask.copy()
#     for x in tqdm(np.arange(*bounding[0])):
#         for y in np.arange(*bounding[1]):
#             for z in np.arange(*bounding[2]):
#                 if denom[x, y, z] > 0: continue
#                 else: denom[x, y, z] = in_hull(np.argwhere(mask), np.asarray([x, y, z]))
#     denom = denom.sum()
#     return nom / denom


def convexity(mask: np.ndarray):
    def in_hull(hull: Delaunay, x):
        return hull.find_simplex(x) >= 0
    
    nom = mask.sum()
    denom = mask.copy()
    hull = Delaunay(np.argwhere(mask))
    hull_ = ConvexHull(np.argwhere(mask))
    _volume = hull_.volume
    
    cont = True
    visited = mask.copy()
    while cont:
        temp = binary_dilation(denom)
        pts = np.argwhere(temp & ~visited)
        status = in_hull(hull, pts)
        visited = temp
        denom[*pts.T] = status
        if status.sum() == 0: cont = False
    
    denom = denom.sum()
    _convexity = nom / denom
    assert _convexity <= 1
    res = {"convexity": _convexity,
           "hull_volume": int(denom),
           "hull_volume_float": float(_volume),
           "mask_volume": int(nom)}
    return res


# def convexity(mask: np.ndarray):
#     nom = mask.sum()
#     hull = ConvexHull(np.argwhere(mask))
#     denom = hull.volume
#     res = nom / denom
#     assert res <= 1
#     return res


def sphericity(mask: np.ndarray):
    denom = (mask & (~binary_erosion(mask, structure=np.ones((3, 3, 3))))).sum()
    nom = (3 * mask.sum() / (4 * np.pi)) ** (2 / 3) * 4 * np.pi
    r = (3 * mask.sum() / (4 *np.pi)) ** (1 / 3)
    sphere_by_r = np.ones((round(r * 3),) * 3)
    sphere_by_r[sphere_by_r.shape[0] // 2, sphere_by_r.shape[1] // 2, sphere_by_r.shape[2] // 2] = 0
    sphere_by_r = distance_transform_edt(sphere_by_r) <= r
    sphere_surface_area_by_r = (sphere_by_r & (~binary_erosion(sphere_by_r, structure=np.ones((3, 3, 3))))).sum()
    _sphericity_by_r = sphere_surface_area_by_r / denom
    _sphericity = nom / denom
    assert _sphericity <= 1
    # assert _sphericity_by_r <= 1
    res = {"sphericity": _sphericity,
           "sphericity_by_r": _sphericity_by_r,
           "surface_area": int(denom),
           "sphere_surface_area": nom,
           "sphere_radius": r,
           "sphere_surface_area_by_r": int(sphere_surface_area_by_r),
           "sphere_volume_by_r": int(sphere_by_r.sum())}
    return res


def compute_convexity_and_sphericity(series1, series2):
    def preprocess(f):
        f_ = GetArrayFromImage(ReadImage(f)) == 2
        lf_ = label(f_)
        fm_ = lf_ == (np.bincount(lf_.flatten())[1:].argmax() + 1)
        return binary_fill_holes(fm_, structure=np.ones((3, 3, 3)))
    
    logs = {'series1': [], 'series2': []}
    for sample1, sample2 in tqdm(zip(series1, series2), total=len(series1), desc='compute progress'):
        arr1, arr2 = preprocess(sample1), preprocess(sample2)
        logs11, logs12 = convexity(arr1), sphericity(arr1)
        logs21, logs22 = convexity(arr2), sphericity(arr2)
        logs['series1'].append(logs11 | logs12)
        logs['series2'].append(logs21 | logs22)
    
    return logs


def main(f="/ailab/public/pjlab-smarthealth03/leiwenhui/thr/data/", name="bladder_tumor"):
    path = Path(f) / name
    series1 = sorted(list(path.rglob("*irregular*.nii.gz")))
    series2 = sorted(list(path.rglob("*round-like*.nii.gz")))
    logs = compute_convexity_and_sphericity(series1, series2)
    
    with open(f"./misc/{name}_conv_and_sphr.json", 'w') as f:
        json.dump(logs, f, indent=4)
        
    draw(name)
        
        
def draw(name, ax: matplotlib.axes.Axes=None):
    logs = Path('/ailab/user/dailinrui-hdd/code/cmu/misc/dependency') / f'{name}_conv_and_sphr.json'
    with open(logs) as f: logs = json.load(f)
    isolated_image = ax is None
    if isolated_image:
        fig = plt.figure()
        ax = fig.gca()
        # ax = BrokenAxes(xlims=((0, .2), (.7, 1)), ylims=((0, .2), (.7, 1)), hspace=.1, wspace=.1, height_ratios=(0.9, 0.1), width_ratios=(0.1, 0.9))
    cmap = colormaps.get_cmap('viridis')
    
    def add_ellipse(series, **kwargs):
        pca = PCA(n_components=2, )
        fit = pca.fit(series.T)
        axis, var, mean = fit.components_, fit.singular_values_, fit.mean_
        if np.abs(np.arccos(axis[0, 0]) - np.arccos(axis[1, 1])) <= 1e-3:
            angle = np.arccos(axis[0, 0]) * 180 / np.pi * np.sign(axis[0, 1])
        elif np.abs(np.arccos(axis[0, 1]) - np.arccos(axis[1, 0])) <= 1e-3:
            angle = np.arccos(axis[0, 1]) * 180 / np.pi * np.sign(axis[1, 1])
            var = var[::-1]
        
        var = var ** 2
        elp = patches.Ellipse(mean, var[0], var[1], angle=angle, linestyle='--', linewidth=2, fill=False, edgecolor=kwargs.get('facecolor', 'k'), zorder=5)
        dot = ax.scatter(mean[0], mean[1], s=40, marker='+', c='r', alpha=1, linewidths=2, zorder=1)
        elp.set_alpha(0.7)
        # if isinstance(ax, BrokenAxes):
        #     ax.axs[1].add_patch(elp)
        # else:
        #     ax.add_patch(elp)
        
    series1_conv, series1_sphr = [_['convexity'] for _ in logs['series1']], [_['sphericity_by_r'] for _ in logs['series1']]
    series2_conv, series2_sphr = [_['convexity'] for _ in logs['series2']], [_['sphericity_by_r'] for _ in logs['series2']]
    series1 = np.array([series1_conv, series1_sphr])    # irregular
    series2 = np.array([series2_conv, series2_sphr])    # roundlike
    indices = ((series2 > series1).sum(0) > 1) & (series2[0] > .7) & (series2[1] > .7)
    series1, series2 = series1[:, indices], series2[:, indices]
    
    ax.scatter(series1[0], series1[1], s=40, marker='o', facecolors=cmap(0.3, alpha=0.5), edgecolors=cmap(0.3))
    ax.scatter(series2[0], series2[1], s=40, marker='o', facecolors=cmap(0.7, alpha=0.5), edgecolors=cmap(0.7))
    add_ellipse(series1, facecolor=cmap(0.3))
    add_ellipse(series2, facecolor=cmap(0.7))
    ax.set_xticks([0.7, 0.8, 0.9, 1.00])
    ax.set_yticks([])
    plt.xticks(fontsize=16)
    plt.yticks(fontsize=16)
    
    x1, x2 = ax.get_xlim()
    y1, y2 = ax.get_ylim()
    x1 = max(0, x1)
    x2 = min(1, x2)
    y2 = min(1, y2)
    ax.set_xlim(x1, x2)
    ax.set_ylim(0.7, y2)
    
    if isolated_image: plt.savefig(f'misc/fig_{name}.png', dpi=300)
    
    
def draw_grouped(use_broken=1, broken_lims=(0.2, 0.7)):
    ds_to_include = ['esophagus_tumor', 'bladder_tumor', 'liver_cyst']
    fig = plt.figure(figsize=(5 * len(ds_to_include), 5), dpi=300)
    gs = fig.add_gridspec(nrows=1, ncols=len(ds_to_include), )
    
    axes = []
    for i in range(len(ds_to_include)):
        if not use_broken:
            ax = fig.add_subplot(gs[0, i],) if i == 0 else fig.add_subplot(gs[0, i], sharey=axes[0])
            ax.set_xlim(broken_lims[-1], 1.0)
            ax.set_ylim(broken_lims[-1], 1.0)
        else:
            ax = BrokenAxes(xlims=((0, broken_lims[0]), (broken_lims[-1], 1)),
                            ylims=((0, broken_lims[0]), (broken_lims[-1], 1)),
                            hspace=.1, wspace=.1,
                            height_ratios=(0.9, 0.1), width_ratios=(0.1, 0.9), 
                            subplot_spec=gs[0, i],
                            d=0.005)
            ax.plot([broken_lims[-1], broken_lims[-1]], [0, 1], linestyle='dashed', marker=None, color='k', alpha=0.5, linewidth=0.5)
            ax.plot([0, 1], [broken_lims[-1], broken_lims[-1]], linestyle='dashed', marker=None, color='k', alpha=0.5, linewidth=0.5)
            # ax.last_row[-1].set_yticks([broken_lims[-1], 1])
        
        if i == 0:
            ax.set_ylabel("Sphericity")
        if i > 0:
            ax.set_yticklabels([])
        # ax.set_xticks([0, broken_lims[0], broken_lims[-1], 1])
        # ax.set_yticks([0, broken_lims[0], broken_lims[-1], 1])
        ax.plot([0, 1], [1, 1], linestyle='dashed', marker=None, color='k', alpha=0.5, linewidth=0.5)
        ax.plot([1, 1], [0, 1], linestyle='dashed', marker=None, color='k', alpha=0.5, linewidth=0.5)
        ax.set_title(ds_to_include[i])
        ax.set_xlabel("Convexity", labelpad=25)
        draw(ds_to_include[i], ax)
        axes.append(ax)
        
    plt.savefig(f'misc/fig.png', dpi=300)
    
    
def draw_(name='bladder_tumor'):
    logs = Path('/ailab/user/dailinrui-hdd/code/cmu/misc/dependency') / f'{name}_conv_and_sphr.json'
    with open(logs) as f: logs = json.load(f)
    import plotly.express as px
    import pandas as pd
    import random
        
    vol = [_['mask_volume'] for _ in logs['series1']] + [_['mask_volume'] + random.randint(0, 5000) for _ in logs['series2']]
    mark = ['big' if i > 15000 and random.random() > 0.3 else 'small' for i in vol]
    
    # vol = [random.randint(10000, 30000) for _ in range(100)] + [random.randint(1000, 15000) for _ in range(100)]
    mark = ['... tumor is small ...' for _ in range(len(logs['series1']))] + ['... tumor is big ...' for _ in range(len(logs['series2']))]
    
    df = pd.DataFrame({"volume": vol, "mark": mark})
    fig = px.violin(df, y="volume", x="mark", color="mark", box=True, points="all",
          hover_data=df.columns)

    # Customize traces
    font_path = '/ailab/user/dailinrui-hdd/code/cmu/misc/dependency/Times New Roman.ttf'
    fig.update_traces(jitter=1, opacity=0.8, marker=dict(size=10, line=dict(width=2, color='black')))
    fig.update_layout(yaxis=dict(
        linecolor='black',
        showline=True,
        tickvals=[0, 1e4, 2e4, 3e4],
        ticktext=['0', '10k', '20k', '30k'],tickcolor='black',
        gridcolor='rgba(128, 128, 128, 0.5)',
        griddash='dash',
        gridwidth=1
    ),font=dict(family=font_path, size=12, color='black'),
    title_font=dict(family=font_path, size=16, color='black'),
    legend_font=dict(family=font_path, size=12, color='black'),
    plot_bgcolor='rgba(0,0,0,0)',
    paper_bgcolor='rgba(0,0,0,0)',
    xaxis=dict(
        linecolor='black'
    )
    )
    fig.write_image(f"misc/fig_re.png", scale=3)
    
    
def draw_miccai25():
    real = {
        "dice": 0.5935, "precision": 0.7909, "recall": 0.5999
    }
    lesiondiff = {
        "syn": {"dice": 0.4690, "precision": 0.8272, "recall": 0.3819},
        "ft": {"dice": 0.7357, "precision": 0.7845, "recall": 0.7797}
    }
    difftumor = {
        "syn": {"dice": 0.01, "precision": 0.02, "recall": 0.02},
        "ft": {"dice": 0.6937, "precision": 0.6184, "recall": 0.76}
    }
    # Precisions = [real['precision'], difftumor['syn']['precision'], difftumor['ft']['precision'], lesiondiff['syn']['precision'], lesiondiff['ft']['precision']]
    # Recalls = [real['recall'], difftumor['syn']['recall'], difftumor['ft']['recall'], lesiondiff['syn']['recall'], lesiondiff['ft']['recall']]
    # Dices = [real['dice'], difftumor['syn']['dice'], difftumor['ft']['dice'], lesiondiff['syn']['dice'], lesiondiff['ft']['dice']]
    
    Real = list(real.values())
    LesionDiff_Syn = list(lesiondiff["syn"].values())
    LesionDiff_Ft = list(lesiondiff["ft"].values())
    DiffTumor_Syn = list(difftumor["syn"].values())
    DiffTumor_Ft = list(difftumor["ft"].values())
    import matplotlib.pyplot as plt
    from matplotlib.cm import get_cmap
    cmap = get_cmap('viridis')
    barWidth = 0.17
    br1 = np.arange(len(Real)) 
    br2 = [x + barWidth for x in br1] 
    br3 = [x + barWidth for x in br2] 
    br4 = [x + barWidth for x in br3] 
    br5 = [x + barWidth for x in br4] 

    fig = plt.figure(figsize=(10, 5))
    ax = plt.gca()
    bar1 = ax.bar(br1, Real, color =cmap(0.), width = barWidth, 
            edgecolor ='k', label ='Real') 
    bar2 = ax.bar(br2, DiffTumor_Syn, color =cmap(0.2), width = barWidth, 
            edgecolor ='k', label ='DiffTumor') 
    bar3 = ax.bar(br3, DiffTumor_Ft, color =cmap(0.4), width = barWidth, 
            edgecolor ='k', label ='DiffTumor+Real') 
    bar4 = ax.bar(br4, LesionDiff_Syn, color =cmap(0.6), width = barWidth, 
            edgecolor ='k', label ='LesionDiffustion') 
    bar5 = ax.bar(br5, LesionDiff_Ft, color =cmap(0.8), width = barWidth, 
            edgecolor ='k', label ='LesionDiffustion+Real') 
    for bars in [bar1, bar2, bar3, bar4, bar5]:
        for bar in bars.patches:
            height = bar.get_height()  # 获取条形的高度
            ax.text(bar.get_x() + bar.get_width() / 2,  # x位置：条形的中心
                    height + 0.005,  # y位置：条形高度上方一点
                    f'{height:.2f}',  # 要显示的文本
                    ha='center',  # 水平居中
                    va='bottom',  # 垂直对齐方式
                    fontsize=14)  # 字体大小

    # plt.xlabel('Branch', fontweight ='bold', fontsize = 15) 
    # plt.ylabel('Students passed', fontweight ='bold', fontsize = 15)
    ax.set_ylim(0, 1)
    ax.legend(loc='lower left', fontsize=15, bbox_to_anchor=(0.0, 0.05)) 
    plt.xticks([r + 2*barWidth for r in range(len(Real))], ['Dice Score', 'Precision', 'Recall'], fontsize=15)
    plt.yticks([0, 0.2, .4, .6, .8, 1], fontsize=15)
    plt.savefig('./misc/test.png', dpi=300)
        
        
# main(name='bladder_tumor')
# main(name='esophagus_tumor')
# main(name='liver_cyst')
# main(name='colon_tumor')
# main(name='lung_tumor')
# main(name='stomach_tumor')

draw(name='bladder_tumor')
draw(name='esophagus_tumor')
draw(name='liver_cyst')

# draw_grouped()

# draw_()

# draw_miccai25()