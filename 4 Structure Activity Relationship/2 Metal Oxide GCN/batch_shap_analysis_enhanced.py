import pandas as pd
from batch_train import OXIDES, surfaces
from shap_analysis import explain

if __name__ == '__main__':
    frame = pd.concat([explain(s) for s in surfaces()], ignore_index=True)
    frame.to_csv(OXIDES/'group_summary.csv',index=False)
    for col in ('mean_abs_shap_eV','mean_shap_eV','mean_target_eV'):
        frame.pivot(index='group',columns='surface',values=col).to_csv(OXIDES/(col+'.csv'))
