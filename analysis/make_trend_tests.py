"""Spearman/ANOVA trend tests over k with Holm correction -> results/analysis/analysis_trend_tests.csv

Run from the repository root:  python analysis/make_trend_tests.py
Inputs: results/stage2/*.csv and results/stage3/*.csv (copied from the Kaggle outputs).
"""
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

lam = pd.read_csv('results/stage2/lam_summary.csv')
ex = pd.read_csv('results/stage3/explore_runs.csv')
lev = pd.read_csv('results/stage3/lam_alignment_levels.csv').rename(columns={'s':'seed'})

ex = ex[ex.run.str.startswith('lam_')].copy(); ex['seed']=ex.run.str.extract(r'_s(\d)').astype(int)
R = lam.merge(ex[['k','seed','bal_map_10','bal_map_100','bal_map_all','effect_acc_bal','button h(t)','velocity v(t)']],on=['k','seed']).merge(lev[['k','seed','V3','h3','c3','maxfreq']],on=['k','seed'])

p = np.array([2,1,8,1,2,1])/15; HL = -(p*np.log2(p)).sum()
R['H_code']=np.log2(R.perplexity)
R['I_h']=R.homogeneity*HL
R['I_c']=R.completeness*R.H_code
R['nonaction_bits']=R.H_code-R.I_h
R['map_frac_ceiling']=(R.bal_map_all-1/6)/(R.idm_ceiling-1/6)

tests=[]
for c in ['homogeneity','completeness','V','V3','I_h','bal_map_all','effect_acc_bal','shuffle_gap']:
    rho,pr=stats.spearmanr(R.k,R[c]); fa,pa=stats.f_oneway(*[g[c] for _,g in R.groupby('k')])
    tests.append((c,rho,pr,pa))
T=pd.DataFrame(tests,columns=['metric','spearman_rho','p_spearman','p_anova'])
T['p_spearman_holm']=multipletests(T.p_spearman,method='holm')[1]

T.round(5).to_csv('results/analysis/analysis_trend_tests.csv',index=False)