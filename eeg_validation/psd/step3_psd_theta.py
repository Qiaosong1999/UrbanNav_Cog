# -*- coding: utf-8 -*-
"""Step 3: participant-level Theta power, statistics and topomaps.
Reads the revised MATLAB band-power outputs; no FFT or integration repeated.
Run independently. Relative power is a fraction, not a percentage.
"""
from pathlib import Path
from itertools import combinations
import numpy as np
import pandas as pd
import h5py
import matplotlib.pyplot as plt
from matplotlib.transforms import ScaledTranslation
from matplotlib import font_manager, ticker
from scipy import stats
from statsmodels.stats.multitest import multipletests

# ==================== Paths and analysis configuration ====================
PROJECT_ROOT = Path(__file__).resolve().parents[3]
BAND = 'theta'
F_BAND = (4, 8)
F_TOTAL = (1, 30)
TASKS = [f'task{i}' for i in range(1, 7)]
USE_TEST_INPUT = False
USE_ALL_WINDOWS = True  # False: first 1 s; True: stimulus-weighted all windows
METRIC = 'relative'       # 'relative' or 'absolute'
# Same complete-case participants for overall test, post-hoc and figures.
INPUT_DIR = PROJECT_ROOT / 'data' / 'eeg_validation' / 'psd' / ('psd_topomap_test' if USE_TEST_INPUT else 'psd_topomap')
MODE = ('all_windows' if USE_ALL_WINDOWS else 'first_1s') + ('_test' if USE_TEST_INPUT else '')
OUT_DIR = PROJECT_ROOT / 'data' / 'eeg_validation' / 'psd' / BAND / MODE / METRIC
FIGURE_DIR = PROJECT_ROOT / 'figure' / 'eeg_validation' / 'psd' / BAND / MODE / METRIC
ALPHA = 0.05
ROI = {
    "Frontal": [
        "Fp1", "Fp2", "AF3", "AF4",
        "F3", "F4", "F7", "F8", "Fz"
    ],
    "Central": [
        "FC1", "FC2", "FC5", "FC6",
        "C3", "C4", "Cz"
    ],
    "Parietal": [
        "CP1", "CP2", "CP5", "CP6",
        "P3", "P4", "P7", "P8", "Pz"
    ],
    "Occipital": [
        "PO3", "PO4",
        "O1", "O2", "Oz"
    ],
    "Temporal": [
        "T7", "T8"
    ],
}
# ==================== Boxplot configuration ====================
DPI = 300
FIG_SIZE = (8, 6)
WHIS = (5, 95)
BOX_GAP = 0.8
BOX_WIDTH = 0.55
XTICK_ROTATION = 20
PAD_SIZE = 3
XTICK_X_OFFSET = -20
XTICK_FONT_SIZE = 28
YTICK_FONT_SIZE = 26
YLABEL_FONT_SIZE = 28
AXIS_LINEWIDTH = 1.2
TICK_WIDTH = 1.2
XTICK_LENGTH = 8
YTICK_LENGTH = 6
Y_LIM = None
Y_TICKS = None
PALETTE = dict(zip(TASKS, ['#4C72B0','#DD8452','#55A868','#C44E52','#8172B2','#937860']))
TASK_DISPLAY = {t: f'Task{i}' for i,t in enumerate(TASKS, 1)}
FONT = 'Arial' if any(f.name == 'Arial' for f in font_manager.fontManager.ttflist) else 'DejaVu Sans'
plt.rcParams.update({'font.family': FONT, 'font.weight': 'bold', 'axes.unicode_minus': False})
# ==================== Topomap and independent colorbar ====================
PLOT_TOPO = True
FIGSIZE_SINGLE = (3.2, 3.2)
CBAR_FIGSIZE = (2.8, 3.2)  # wider than old script to fit large font
CMAP = 'RdYlBu_r'
CONTOURS = 6
VMIN = None
VMAX = None
COLORBAR_TICKS = None
COLORBAR_TICK_SIZE = 26
COLORBAR_LABEL_SIZE = 28
COLORBAR_LABEL = None  # None uses the metric title


def read_cellstr(h, key):
    """MATLAB v7.3 cellstr (references to UTF-16 character arrays)."""
    refs = np.asarray(h[key]).ravel()
    if h5py.check_dtype(ref=refs.dtype) is None:
        raise ValueError(f'{key} is not a MATLAB cellstr')
    out = []
    for ref in refs:
        if not ref:
            raise ValueError(f'Null reference in {key}')
        out.append(''.join(chr(int(x)) for x in np.asarray(h[ref]).ravel() if x).strip())
    if any(not x for x in out) or len(set(x.casefold() for x in out)) != len(out):
        raise ValueError(f'Empty or duplicate labels in {key}')
    return out


def read_all_tasks():
    """Read subject x channel matrices and align by channel names, not row order."""
    frames = {}
    counts = []
    ref_labels = None
    key = ('rel' if METRIC == 'relative' else 'abs') + f'_{BAND}_ch' + ('_all' if USE_ALL_WINDOWS else '')
    for task in TASKS:
        path = INPUT_DIR / f'{task}_rel{BAND}_channel_subject.mat'
        with h5py.File(path, 'r') as h:
            for field, expected in [(f'F_{BAND.upper()}', F_BAND), ('F_TOTAL', F_TOTAL)]:
                if not np.array_equal(np.asarray(h[field]).ravel(), expected):
                    raise ValueError(f'{path}: incorrect {field}; rerun revised MATLAB script')
            for field, expected in [('fs_used',500),('NFFT',1024),('WIN_SEC',1),('OVERLAP_RATIO',0)]:
                if np.asarray(h[field]).item() != expected:
                    raise ValueError(f'{path}: incorrect {field}')
            ids = [s.upper() for s in read_cellstr(h, 'sub_ids')]
            if 'P77_2' in ids:
                raise ValueError('P77_2 should already have been consolidated into P77')
            labels = read_cellstr(h, 'chan_labels')
            if len(labels) != 32:
                raise ValueError(f'{path}: expected 32 channels')
            # MATLAB v7.3 reverses axes in HDF5, including square matrices.
            raw = np.asarray(h[key], dtype=float)
            if raw.shape != (len(labels),len(ids)):
                raise ValueError(f'{path}: unexpected {key} shape {raw.shape}')
            values = raw.T
            used = np.asarray(h['n_used']).ravel()
            if len(used) != len(ids) or not np.all(np.isfinite(used) & (used >= 0) & (used == np.floor(used))):
                raise ValueError(f'{path}: invalid epoch counts')
            if np.any(~np.isfinite(values[used>0])) or np.any(values[used>0]<0):
                raise ValueError(f'{path}: invalid power for processed subjects')
            if METRIC == 'relative' and np.any(values[used>0]>1+1e-8):
                raise ValueError(f'{path}: relative power above 1')
            if np.any(np.isfinite(values[used==0])):
                raise ValueError(f'{path}: unexpected values for subjects without epochs')
        if ref_labels is None:
            ref_labels = labels
        if set(x.casefold() for x in labels) != set(x.casefold() for x in ref_labels):
            raise ValueError(f'{path}: inconsistent channel set')
        lookup = {x.casefold():i for i,x in enumerate(labels)}
        values = values[:, [lookup[x.casefold()] for x in ref_labels]]
        frames[task] = pd.DataFrame(values, index=pd.Index(ids,name='subject_id'), columns=ref_labels)
        counts.extend({'subject_id':s, 'task':task, 'n_epochs':int(n)} for s,n in zip(ids,used))
        print(f'[Loaded] {task}: {len(ids)} subjects, {sum(used>0)} valid')
    return frames, ref_labels, pd.DataFrame(counts)


def aggregate(frames, labels):
    """Average channel-level powers within ROI, then weight the five ROIs equally."""
    lookup = {x.casefold(): x for x in labels}
    missing = [x for members in ROI.values() for x in members if x.casefold() not in lookup]
    if missing:
        raise ValueError(f'Missing predefined ROI channels: {missing}')
    rows = []
    for task, frame in frames.items():
        roi = pd.DataFrame({name:frame[[lookup[x.casefold()] for x in members]].mean(axis=1, skipna=False) for name,members in ROI.items()})
        roi['value'] = roi.mean(axis=1, skipna=False)
        roi['task'] = task
        rows.append(roi.reset_index())
    long = pd.concat(rows, ignore_index=True)
    wide = long.pivot(index='subject_id', columns='task', values='value').reindex(columns=TASKS)
    complete = wide.dropna(how='any')
    return long, wide, complete


def overall(complete):
    n, k = complete.shape
    if n < 3:
        return np.nan,np.nan,np.nan
    if np.all(np.ptp(complete.to_numpy(),axis=1)==0):
        return 0.,1.,0.  # all paired observations identical across tasks
    chi,p = stats.friedmanchisquare(*(complete[t].to_numpy() for t in TASKS))
    return float(chi),float(p),float(chi/(n*(k-1)))


def pairwise(complete):
    """Paired Wilcoxon; Holm within this band; signed rank-biserial effect size."""
    rows=[]
    for a,b in combinations(TASKS,2):
        d = (complete[a]-complete[b]).to_numpy()
        nz = d[d!=0]
        W=p=r=np.nan
        if len(d)>=3:
            if not len(nz):
                W,p,r=0.,1.,0.
            else:
                test=stats.wilcoxon(d,alternative='two-sided',zero_method='wilcox')
                W,p=float(test.statistic),float(test.pvalue)
                ranks=stats.rankdata(abs(nz),method='average')
                r=float(np.sum(np.sign(nz)*ranks)/np.sum(ranks))
        rows.append(dict(task_a=a,task_b=b,n_pair=len(d),n_nonzero=len(nz),W=W,p_raw=p,
                         effect_rank_biserial=r,median_diff=float(np.median(d)) if len(d) else np.nan))
    df=pd.DataFrame(rows)
    valid=df.p_raw.notna()
    df['p_adj']=np.nan
    df['reject']=False
    if valid.any():
        reject,p_adj,_,_=multipletests(df.loc[valid,'p_raw'],alpha=ALPHA,method='holm')
        df.loc[valid,'p_adj']=p_adj
        df.loc[valid,'reject']=reject
    return df


def plot_box(complete, ylabel, path):
    fig,ax=plt.subplots(figsize=FIG_SIZE)
    pos=np.arange(len(TASKS))*BOX_GAP+1
    bp=ax.boxplot([complete[t].to_numpy() for t in TASKS],positions=pos,widths=BOX_WIDTH,
                  patch_artist=True,showfliers=False,whis=WHIS,notch=False)
    for i,t in enumerate(TASKS):
        c=PALETTE[t]
        bp['boxes'][i].set(facecolor=c,edgecolor=c,linewidth=2,alpha=.7)
        for line in bp['whiskers'][2*i:2*i+2]+bp['caps'][2*i:2*i+2]:
            line.set(color=c,linewidth=2)
        bp['medians'][i].set(color='white',linewidth=2.4)
    ax.set_xticks(pos)
    ax.set_xticklabels([TASK_DISPLAY[t] for t in TASKS],fontsize=XTICK_FONT_SIZE,fontname=FONT,
                       fontweight='bold',rotation=-XTICK_ROTATION,rotation_mode='anchor',ha='left',va='top')
    ax.set_ylabel(ylabel,fontsize=YLABEL_FONT_SIZE,fontname=FONT,fontweight='bold')
    ax.tick_params(axis='x',width=TICK_WIDTH,length=XTICK_LENGTH,labelsize=XTICK_FONT_SIZE,pad=PAD_SIZE)
    ax.tick_params(axis='y',width=TICK_WIDTH,length=YTICK_LENGTH,labelsize=YTICK_FONT_SIZE,pad=6)
    for label in ax.get_xticklabels():
        label.set_transform(label.get_transform()+ScaledTranslation(XTICK_X_OFFSET/72,0,fig.dpi_scale_trans))
    if Y_LIM is not None: ax.set_ylim(*Y_LIM)
    if Y_TICKS is not None: ax.set_yticks(Y_TICKS)
    # Display numeric axis ticks with two decimal places.
    ax.yaxis.set_major_formatter(ticker.FormatStrFormatter('%.2f'))
    for label in ax.get_yticklabels():
        label.set_fontname(FONT); label.set_fontweight('normal'); label.set_fontsize(YTICK_FONT_SIZE)
    ax.grid(True,axis='y',alpha=.18); ax.set_axisbelow(True)
    for s in ['left','bottom','top','right']: ax.spines[s].set_linewidth(AXIS_LINEWIDTH)
    # for s in ['top','right']: ax.spines[s].set_visible(False)
    fig.tight_layout(); fig.savefig(path,dpi=DPI,bbox_inches='tight',facecolor='white'); plt.close(fig)


def plot_topos(frames, labels, subjects, ylabel, stem):
    import mne
    montage=mne.channels.make_standard_montage('standard_1020')
    canonical={s.casefold():s for s in montage.ch_names}
    missing=[s for s in labels if s.casefold() not in canonical]
    if missing: raise ValueError(f'Channels absent from standard_1020: {missing}')
    info=mne.create_info([canonical[s.casefold()] for s in labels],sfreq=500,ch_types='eeg')
    info.set_montage(montage,on_missing='raise')
    means=pd.DataFrame({t:frames[t].loc[subjects].mean(axis=0) for t in TASKS})
    means.index.name='channel'
    means.to_csv(OUT_DIR/'topomap_channel_means.csv',encoding='utf-8-sig')
    lo=float(means.min().min()) if VMIN is None else VMIN
    hi=float(means.max().max()) if VMAX is None else VMAX
    if lo==hi and VMIN is None and VMAX is None:
        delta=max(abs(lo)*.01,1e-8); lo=max(0,lo-delta); hi+=delta
    if not np.isfinite([lo,hi]).all() or lo>=hi: raise ValueError('Invalid colorbar range')
    if (means.to_numpy()<lo).any() or (means.to_numpy()>hi).any(): print('[WARNING] Manual colorbar range clips values')
    for t in TASKS:
        fig=plt.figure(figsize=FIGSIZE_SINGLE); ax=fig.add_axes([0,0,1,1])
        mne.viz.plot_topomap(means[t].to_numpy(),info,axes=ax,show=False,vlim=(lo,hi),cmap=CMAP,
                             contours=CONTOURS,outlines='head',sensors=True)
        ax.set_axis_off(); fig.savefig(FIGURE_DIR/f'topomap_{stem}_{t}.png',dpi=DPI,bbox_inches='tight',pad_inches=0,facecolor='white'); plt.close(fig)
    fig=plt.figure(figsize=CBAR_FIGSIZE); ax=fig.add_axes([.15,.1,.14,.8])
    sm=plt.cm.ScalarMappable(norm=plt.Normalize(lo,hi),cmap=CMAP)
    cb=fig.colorbar(sm,cax=ax,ticks=COLORBAR_TICKS if COLORBAR_TICKS is not None else np.linspace(lo,hi,5))
    cb.formatter=ticker.FormatStrFormatter('%.2f'); cb.update_ticks()
    cb.set_label(COLORBAR_LABEL or ylabel,fontsize=COLORBAR_LABEL_SIZE,fontweight='bold',fontname=FONT)
    cb.ax.tick_params(labelsize=COLORBAR_TICK_SIZE,width=1.2,length=6)
    for lab in cb.ax.get_yticklabels(): lab.set_fontname(FONT); lab.set_fontweight('normal')
    fig.savefig(FIGURE_DIR/f'colorbar_{stem}.png',dpi=DPI,bbox_inches='tight',facecolor='white'); plt.close(fig)
    pd.DataFrame([dict(vmin=lo,vmax=hi,n_subjects=len(subjects))]).to_csv(OUT_DIR/'colorbar_range.csv',index=False)


def main():
    if METRIC not in ('relative','absolute'): raise ValueError('Invalid METRIC')
    OUT_DIR.mkdir(parents=True,exist_ok=True); FIGURE_DIR.mkdir(parents=True,exist_ok=True)
    frames,labels,counts=read_all_tasks()
    long,wide,complete=aggregate(frames,labels)
    long=long.merge(counts,on=['subject_id','task'],validate='one_to_one')
    long['included_complete_case']=long.subject_id.isin(complete.index)
    long.to_csv(OUT_DIR/'subject_power_long.csv',index=False,encoding='utf-8-sig')
    wide.to_csv(OUT_DIR/'subject_power_wide.csv',encoding='utf-8-sig')
    complete.to_csv(OUT_DIR/'subject_power_complete.csv',encoding='utf-8-sig')
    pd.DataFrame({'subject_id':wide.index,'included':wide.index.isin(complete.index)}).to_csv(OUT_DIR/'sample_coverage.csv',index=False)
    if len(complete)<3: raise ValueError(f'Only {len(complete)} complete subjects; need at least 3 for this workflow. Coverage CSV saved.')
    chi,p,w=overall(complete)
    pd.DataFrame([dict(band=BAND,metric=METRIC,mode=MODE,n=len(complete),df=5,chi2=chi,p=p,kendalls_w=w)]).to_csv(OUT_DIR/'friedman_overall.csv',index=False)
    pairs=pairwise(complete); pairs.to_csv(OUT_DIR/'pairwise_wilcoxon_holm.csv',index=False,encoding='utf-8-sig')
    desc=complete.describe(percentiles=[.05,.25,.5,.75,.95]).T
    desc.to_csv(OUT_DIR/'descriptive_statistics.csv',encoding='utf-8-sig')
    ylabel=f'{METRIC.title()} {BAND.title()} Power'+(' (µV²)' if METRIC=='absolute' else '')
    stem=('rel' if METRIC=='relative' else 'abs')+BAND
    plot_box(complete,ylabel,FIGURE_DIR/f'{stem}_boxplot_subject_level.png')
    if PLOT_TOPO: plot_topos(frames,labels,complete.index,ylabel,stem)
    print(f'[Friedman] n={len(complete)}, chi2={chi:.6g}, p={p:.6g}, Kendall W={w:.6g}')
    print(f'[Done] {OUT_DIR}\n[Figures] {FIGURE_DIR}')


if __name__=='__main__':
    main()
