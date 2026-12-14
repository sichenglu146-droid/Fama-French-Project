"""Stage 1: genuine archived factor data, separate from original industry momentum pipeline."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .data import load_data
from .models import fit_models, rolling_betas


def run(root):
    root=Path(root)
    cfg=json.loads((root/'config.json').read_text())['stage1']
    out=root/'outputs/tables'; fig=root/'outputs/figures'
    out.mkdir(parents=True,exist_ok=True); fig.mkdir(parents=True,exist_ok=True)
    ff3,ff5,mom,history,spy,audit=load_data(root,cfg['start'],cfg['end'])
    returns=history.loc[ff5.index]
    for key,frame in [('ff3',ff3),('ff5',ff5),('momentum',mom),('industry_returns',returns)]:
        frame.to_csv(root/f'data/processed/{key}.csv')
    coefs,diagnostics,fits=fit_models(returns,ff3,ff5,mom,cfg['hac_lags'])
    from statsmodels.stats.multitest import multipletests
    mask=coefs.term.eq('const')
    coefs.loc[mask,'alpha_p_fdr_bh']=multipletests(coefs.loc[mask,'p_hac'],method='fdr_bh')[1]
    coefs.to_csv(out/'stage1_coefficients.csv',index=False)
    diagnostics.to_csv(out/'stage1_diagnostics.csv',index=False)
    rolling=rolling_betas(returns.iloc[:,0],ff5,cfg['rolling_window'])
    rolling.to_csv(out/'stage1_rolling_betas.csv')
    r2=coefs.query("term == 'const'").pivot(index='asset',columns='model',values='adj_r2')
    r2.to_csv(out/'stage1_model_adj_r2.csv')
    ax=r2[['CAPM','FF3','FF5','FF5+Mom']].plot.bar(figsize=(12,5));ax.set_ylabel('Adjusted R-squared');ax.set_title('Industry factor-model fit');plt.tight_layout();plt.savefig(fig/'stage1_model_fit.png',dpi=160);plt.close()
    rolling.drop(columns='const').plot(figsize=(12,5),title='First industry: 60-month rolling FF5 betas');plt.tight_layout();plt.savefig(fig/'stage1_rolling_betas.png',dpi=160);plt.close()
    corr=ff5.drop(columns='RF').corr(); fig0,ax=plt.subplots(figsize=(6,5));im=ax.imshow(corr,vmin=-1,vmax=1,cmap='RdBu_r');ax.set_xticks(range(len(corr)),corr.columns);ax.set_yticks(range(len(corr)),corr.columns)
    for i in range(len(corr)):
        for j in range(len(corr)):ax.text(j,i,f'{corr.iloc[i,j]:.2f}',ha='center',va='center',fontsize=9)
    fig0.colorbar(im,ax=ax);fig0.tight_layout();fig0.savefig(fig/'stage1_factor_correlation.png',dpi=160);plt.close(fig0)
    (1+ff5.drop(columns='RF')).cumprod().plot(figsize=(11,5),title='Compounded published factor return series');plt.tight_layout();plt.savefig(fig/'stage1_factor_cumulative.png',dpi=160);plt.close()
    residual=fits[(returns.columns[0],'FF5')].resid;residual.to_timestamp().plot(figsize=(11,4),title='First industry FF5 residuals');plt.tight_layout();plt.savefig(fig/'stage1_residuals.png',dpi=160);plt.close()
    audit['stage1_config']=cfg
    (out/'stage1_validation.json').write_text(json.dumps(audit,indent=2))
    return {'coefficients':coefs,'diagnostics':diagnostics,'model_fit':r2,'validation':audit}
