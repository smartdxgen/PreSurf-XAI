"""Sensitivity of grouped estimates to split seed and gestational age eligibility."""
import argparse
import json
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score
import run_corrected_analysis as c
from run_reporting_audit import fit

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('encoded','raw','group-overrides','output'):
        parser.add_argument('--'+key,type=Path,required=True)
    args=parser.parse_args()
    f,_=c.read_inputs(args.encoded,args.raw,args.group_overrides)
    doses=f[c.DOSE].to_numpy(); groups=f[c.GROUP].to_numpy()
    train,test=c.grouped_splits(doses,groups,5,c.SEED)[0]
    eligible=f['Gestational_Age_Days_total'].to_numpy()<245
    sets={'broad':[x for x in f if x not in c.EXCLUDED],'restricted':c.EARLY}
    result={}
    for stage in (1,2):
        subset=np.flatnonzero(doses>0) if stage==2 else np.arange(len(f))
        y=(doses>=stage).astype(int)
        for label,features in sets.items():
            name=f'stage{stage}_{label}'
            print(name,flush=True)
            block={}
            for seed in [42,43,44]:
                oof=np.full(len(subset),np.nan)
                for tr,va in c.grouped_splits(y[subset],groups[subset],5,seed):
                    train_rows,validation_rows=subset[tr],subset[va]
                    m=fit(f.iloc[train_rows],y[train_rows],features,stage)
                    oof[va]=m.predict_proba(f[features].iloc[validation_rows])[:,1]
                assert np.isfinite(oof).all()
                block[str(seed)]=roc_auc_score(y[subset],oof)
            tr=train[eligible[train]];te=test[eligible[test]]
            if stage==2:
                tr=tr[doses[tr]>0];te=te[doses[te]>0]
            m=fit(f.iloc[tr],y[tr],features,stage)
            pred=m.predict_proba(f[features].iloc[te])[:,1]
            result[name]={'pooled_oof_auroc_by_seed':block,'ga_eligibility_holdout_n':len(te),'ga_eligibility_holdout_auroc':roc_auc_score(y[te],pred)}
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')
if __name__=='__main__':
    main()
