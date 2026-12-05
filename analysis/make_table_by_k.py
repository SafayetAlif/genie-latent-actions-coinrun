"""Per-k summary table (mean ± std over 3 seeds) -> results/analysis/analysis_by_k.csv

Run from the repository root:  python analysis/make_table_by_k.py
Inputs: results/stage2/*.csv and results/stage3/*.csv (copied from the Kaggle outputs).
"""
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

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

cols=['homogeneity','completeness','V','V3','perplexity','H_code','I_h','bal_map_10','bal_map_100','bal_map_all','map_frac_ceiling','effect_acc_bal','shuffle_gap','maxfreq','button h(t)']
def ci(x): n=len(x); return stats.t.ppf(.975,n-1)*x.std(ddof=1)/np.sqrt(n)
S = R.groupby('k')[cols].agg(['mean','std',ci]); S.columns=['%s|%s'%c for c in S.columns]
tab = pd.DataFrame({c:[f"{S.loc[k,c+'|mean']:.3f} ± {S.loc[k,c+'|std']:.3f}" for k in S.index] for c in cols}, index=S.index).T

tab.to_csv('results/analysis/analysis_by_k.csv')