"""Four-panel results summary figure -> figures/results_summary.png

Run from the repository root:  python analysis/make_summary_figure.py
Inputs: results/stage2/*.csv and results/stage3/*.csv (copied from the Kaggle outputs).
"""
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from scipy import stats
from statsmodels.stats.multitest import multipletests

META_GREY = "#888888"


def apply_figure_style(*, frame="open", font=None, sizes=(8, 7, 6), grid=False):
    import matplotlib as mpl
    if frame not in ("open", "boxed", "none"):
        raise ValueError(f"frame must be 'open'|'boxed'|'none', got {frame!r}")

    try:
        import os, sys, glob, matplotlib.font_manager as fm
        fdir = os.path.join(os.environ.get("CONDA_PREFIX") or sys.prefix, "fonts")
        if os.path.isdir(fdir):
            known = {f.fname for f in fm.fontManager.ttflist}
            for f in glob.glob(os.path.join(fdir, "*.ttf")):
                if f not in known:
                    fm.fontManager.addfont(f)
    except Exception:
        pass
    base, secondary, tick = sizes
    boxed = (frame == "boxed")
    rc = {
        "font.family": "sans-serif",
        "font.size": base,
        "axes.labelsize": base,
        "axes.titlesize": base,
        "legend.fontsize": secondary,
        "xtick.labelsize": tick,
        "ytick.labelsize": tick,
        "axes.linewidth": 0.6,
        "xtick.direction": "out", "ytick.direction": "out",
        "xtick.major.size": 3, "ytick.major.size": 3,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "axes.spines.top": boxed, "axes.spines.right": boxed,
        "axes.spines.left": frame != "none", "axes.spines.bottom": frame != "none",
        "axes.grid": bool(grid),
        "legend.frameon": False,
        "figure.dpi": 200,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "axes.titleweight": "normal",
        "axes.titlelocation": "left",
        "axes.labelweight": "normal",
        "lines.linewidth": 1.2,
        "patch.linewidth": 0.6,
        "pdf.fonttype": 42, "ps.fonttype": 42,
    }
    if font:
        rc["font.sans-serif"] = [font, "DejaVu Sans"]
    mpl.rcParams.update(rc)


def panel_letter(ax, letter, dx=-0.18, dy=1.02, case="lower", fontsize=None):
    import matplotlib.pyplot as plt
    if fontsize is None:
        fontsize = plt.rcParams.get("font.size", 8) + 1
    s = letter.lower() if case == "lower" else letter.upper()
    ax.text(dx, dy, s, transform=ax.transAxes,
            fontweight="bold", fontsize=fontsize, va="bottom", ha="left")


lam = pd.read_csv('results/stage2/lam_summary.csv')
ex = pd.read_csv('results/stage3/explore_runs.csv')
lev = pd.read_csv('results/stage3/lam_alignment_levels.csv').rename(columns={'s':'seed'})
ctl = pd.read_csv('results/stage2/control_summary.csv')

ex = ex[ex.run.str.startswith('lam_')].copy(); ex['seed']=ex.run.str.extract(r'_s(\d)').astype(int)
R = lam.merge(ex[['k','seed','bal_map_10','bal_map_100','bal_map_all','effect_acc_bal','button h(t)','velocity v(t)']],on=['k','seed']).merge(lev[['k','seed','V3','h3','c3','maxfreq']],on=['k','seed'])

p = np.array([2,1,8,1,2,1])/15; HL = -(p*np.log2(p)).sum()
R['H_code']=np.log2(R.perplexity)
R['I_h']=R.homogeneity*HL
R['I_c']=R.completeness*R.H_code
R['nonaction_bits']=R.H_code-R.I_h
R['map_frac_ceiling']=(R.bal_map_all-1/6)/(R.idm_ceiling-1/6)

ctl['se']=ctl.dpsnr_std/np.sqrt(128)

apply_figure_style(sizes=(8,7,6))
ks=[4,6,8,12]; kc=dict(zip(ks, plt.cm.viridis([0.05,0.35,0.6,0.85]))); xpos={k:i for i,k in enumerate(ks)}
rng=np.random.default_rng(0)
fig,axs=plt.subplots(2,2,figsize=(7.2,5.6)); (a,b),(c,d)=axs
# a
for k,g in R.groupby('k'):
    x=xpos[k]+rng.uniform(-.08,.08,len(g)); a.scatter(x,g.bal_map_all,s=18,color=kc[k],alpha=.7,zorder=3)
    a.hlines(g.bal_map_all.mean(),xpos[k]-.22,xpos[k]+.22,color='k',lw=1.5,zorder=4)
a.axhline(1/6,color=META_GREY,ls=':',lw=1); a.text(3.45,1/6+.006,'chance (1/6)',ha='right',fontsize=7,color=META_GREY)
a.axhline(.497,color=META_GREY,ls='--',lw=1); a.text(3.45,.497-.022,'supervised action classifier',ha='right',fontsize=7,color=META_GREY)
a.set_xticks(range(4),ks); a.set_xlabel('codebook size k'); a.set_ylabel('balanced code→action accuracy'); a.set_ylim(.13,.53)
a.set_title('Codes close ≤30% of the chance-to-reference gap',loc='left')
# b
Hm=R.groupby('k').H_code.mean(); Im=R.groupby('k').I_h.mean()
a_=b.bar(range(4),Hm.values,color='0.85',width=.6,label='non-action information')
b.bar(range(4),Im.values,color=[kc[k] for k in ks],width=.6,label='information about the action')
for k,g in R.groupby('k'):
    b.scatter(xpos[k]+rng.uniform(-.12,.12,len(g)),g.H_code,s=10,color='0.4',zorder=3)
for i,k in enumerate(ks): b.text(i,Im[k]+.06,f'{Im[k]:.2f}',ha='center',fontsize=7)
b.set_xticks(range(4),ks); b.set_xlabel('codebook size k'); b.set_ylabel('bits per transition'); b.set_ylim(0,3.8)
b.legend(frameon=False,loc='upper left',fontsize=7); b.set_title('More codes add bits, not action bits',loc='left')
# c
for i,k in enumerate(ks):
    r_=ctl[ctl.k==k].iloc[0]; c.vlines(i,0,r_.dpsnr,color='0.7',lw=1); c.errorbar(i,r_.dpsnr,yerr=1.96*r_.se,fmt='o',color=kc[k],ms=6,capsize=3)
    c.text(i+.12,r_.dpsnr,f'{r_.dpsnr:.1f}',va='center',fontsize=7)
c.set_xticks(range(4),ks); c.set_xlabel('codebook size k'); c.set_ylabel('ΔPSNR, inferred vs random codes (dB)'); c.set_ylim(0,10); c.set_xlim(-.5,3.6)
c.set_title('Codes steer the generated video at every k',loc='left')
# d
xr=(R.shuffle_gap-R.groupby('k').shuffle_gap.transform('mean'))*1e3; yr=R.V3-R.groupby('k').V3.transform('mean')
for k in ks:
    m=R.k==k; d.scatter(xr[m],yr[m],s=24,color=kc[k],label=f'k={k}',zorder=3)
sl,ic=np.polyfit(xr,yr,1); xx=np.linspace(xr.min(),xr.max(),10); d.plot(xx,sl*xx+ic,color='0.5',lw=1)
rw=np.corrcoef(xr,yr)[0,1]; tstat=rw*np.sqrt(8/(1-rw**2)); pw=2*stats.t.sf(abs(tstat),8)
d.text(.03,.95,f'r = {rw:.2f}, p = {pw:.4f} (df = 8)',transform=d.transAxes,va='top',fontsize=7)
d.axhline(0,color='0.85',lw=.8,zorder=0); d.axvline(0,color='0.85',lw=.8,zorder=0)
d.set_xlabel('reliance on codes: shuffle gap −k mean (×10⁻³)'); d.set_ylabel('effect-label V-measure −k mean')
d.legend(frameon=False,loc='lower right',fontsize=7,ncol=2,handletextpad=.2,columnspacing=.6)
d.set_title('Within k, more code reliance → better effect alignment',loc='left')
for ax_,l in zip([a,b,c,d],'abcd'): panel_letter(ax_,l); ax_.margins(x=.04)
fig.tight_layout(); fig.savefig('figures/results_summary.png',dpi=300)

d.set_xlabel('reliance on codes: shuffle gap, minus k mean (×10⁻³)'); d.set_ylabel('effect-label V-measure, minus k mean')
fig.savefig('figures/results_summary.png',dpi=300)