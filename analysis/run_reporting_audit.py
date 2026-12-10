"""Post hoc aggregate reporting checks on the reviewed grouped split."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, precision_recall_fscore_support, brier_score_loss, confusion_matrix
from sklearn.pipeline import Pipeline
import run_corrected_analysis as c

def fit(x,y,features,stage,baseline=False):
    model,_=c.pipeline_and_grid(features,stage)
    if baseline:
        model=Pipeline([('preprocess',model.named_steps['preprocess']),('model',LogisticRegression(C=1e6,max_iter=2000))])
    elif stage==1:
        model.set_params(model__depth=5, model__l2_leaf_reg=3)
    else:
        model.set_params(model__max_depth=4,model__min_samples_leaf=4,model__class_weight='balanced')
    return model.fit(x[features],y)

def interval(values):
    return [float(v) for v in np.quantile(values,[.025,.975])]

def report(pred,y,pg,reps):
    cut=pred>=.5
    def metrics(yy,p):
        p0, _, f, _ = precision_recall_fscore_support(yy,p>=.5,labels=[0,1],zero_division=0)
        model=LogisticRegression(C=1e6,max_iter=1000).fit(logit(np.clip(p,1e-6,1-1e-6)).reshape(-1,1),yy)
        return [roc_auc_score(yy,p),brier_score_loss(yy,p),float(model.intercept_[0]),float(model.coef_[0,0]),p0[0],p0[1],f[0],f[1]]
    keys=['auroc','brier','calibration_intercept','calibration_slope','precision_negative','precision_positive','f1_negative','f1_positive']
    ii=list(c.patient_bootstrap_indices(y,pg,reps))
    vals=np.array([metrics(y[i],pred[i]) for i in ii])
    return {'metrics':dict(zip(keys,metrics(y,pred),strict=True)),
            'ci':{k:interval(vals[:,n]) for n,k in enumerate(keys)},
            'valid_replicates':len(ii),'matrix':confusion_matrix(y,cut).tolist()}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ['encoded','raw','group-overrides','output','shap-figure']:
        parser.add_argument('--'+key,type=Path,required=True)
    parser.add_argument('--bootstrap',type=int,default=1000)
    args=parser.parse_args()
    frame,audit=c.read_inputs(args.encoded,args.raw,args.group_overrides)
    doses=frame[c.DOSE].to_numpy(); groups=frame[c.GROUP].to_numpy()
    train,test=c.grouped_splits(doses,groups,5,c.SEED)[0]
    broad=[x for x in frame if x not in c.EXCLUDED]
    ga='Gestational_Age_Days_total'; weight='Birth_Weight'; fio='FiO2'
    antenatal=[x for x in c.EARLY if x not in {'Delivery_Mode','Infant_Gender',weight}]
    birth=list(c.EARLY)+['Birth_Height','Head_Circumference']
    apgar=birth+['Apgar_1min','Apgar_5min','Umbilical_pH','Base_Excess']
    delivery=[x for x in broad if x!=fio]
    tiers={'Gestational age only':[ga],'Gestational age + birth weight':[ga,weight],
           'Antenatal fields':antenatal,'Antenatal plus delivery/birth':birth,
           'Add Apgar and cord gas':apgar,'Add delivery-room observations/interventions':delivery,
           'Add first-hour NICU FiO2':broad,'Restricted original':c.EARLY}
    result={'primary_extra':{},'stage1_tiers':{},'rank_stability':{},'prevalence_scenarios':{}}
    y=(doses>0).astype(int); yh=y[test]
    strata=[('<30 weeks',frame[ga].to_numpy()[test]<210),('30-31 weeks',(frame[ga].to_numpy()[test]>=210)&(frame[ga].to_numpy()[test]<224)),('�32 weeks',frame[ga].to_numpy()[test]>=224)]
    scores={}; shap_panels={}
    for name,features in tiers.items():
        print(name,flush=True)
        model=fit(frame.iloc[train],y[train],features,1,baseline=name.startswith('Gestational age'))
        pred=model.predict_proba(frame[features].iloc[test])[:,1]; scores[name]=pred
        bs=[roc_auc_score(yh[i],pred[i]) for i in c.patient_bootstrap_indices(yh,groups[test],args.bootstrap)]
        result['stage1_tiers'][name]={'n_features':len(features),'auroc':roc_auc_score(yh,pred),
                 'ci':interval(bs),'valid_replicates':len(bs),'strata':[{'group':n,'n':int(mask.sum()),'positive':int(yh[mask].sum()),
                    'auroc':roc_auc_score(yh[mask],pred[mask]) if len(np.unique(yh[mask]))==2 else None} for n,mask in strata]}
        if name not in ('Add first-hour NICU FiO2','Restricted original'):
            continue
        label='broad' if name.startswith('Add') else 'restricted'
        result['primary_extra']['stage1_'+label]=report(pred,yh,groups[test],args.bootstrap)
        tn,fp,fn,tp=np.array(result['primary_extra']['stage1_'+label]['matrix']).ravel()
        se=tp/(tp+fn); sp=tn/(tn+fp)
        result['prevalence_scenarios'][label]=[{'prevalence':q,'ppv':se*q/(se*q+(1-sp)*(1-q)),
            'npv':sp*(1-q)/(sp*(1-q)+(1-se)*q)} for q in [.2,.3,.4,.5]]
        pre=model.named_steps['preprocess']; cb=model.named_steps['model']
        values=cb.get_feature_importance(c.Pool(pre.transform(frame[features].iloc[test])),type='ShapValues')[:,:-1]
        grouped={}; off=0
        for feat in pre.transformers_[0][2]:
            grouped[feat]=values[:,off]; off+=1
        encoder=pre.named_transformers_['categorical'].named_steps['encode']
        for feat, cats in zip(pre.transformers_[1][2],encoder.categories_,strict=True):
            grouped[feat]=values[:,off:off+len(cats)].sum(axis=1); off+=len(cats)
        assert off==values.shape[1]
        names=list(grouped); magnitude=np.abs(np.column_stack(list(grouped.values())))
        imp=magnitude.mean(axis=0); order=np.argsort(-imp)
        sample=np.array([magnitude[i].mean(axis=0) for i in c.patient_bootstrap_indices(yh,groups[test],args.bootstrap)])
        ranks=np.argsort(np.argsort(-sample,axis=1),axis=1)+1
        result['rank_stability'][label]=[{'feature':names[k],'magnitude':float(imp[k]),'rank_ci':interval(ranks[:,k]),
                  'top3_fraction':float((ranks[:,k]<=3).mean())} for k in order[:10]]
        shap_panels[label]=result['rank_stability'][label]
    result['paired_tier_difference']={}
    for name,pred in scores.items():
        baseline=scores['Gestational age + birth weight']
        bs=[roc_auc_score(yh[i],pred[i])-roc_auc_score(yh[i],baseline[i]) for i in c.patient_bootstrap_indices(yh,groups[test],args.bootstrap)]
        result['paired_tier_difference'][name]={'difference':roc_auc_score(yh,pred)-roc_auc_score(yh,baseline),'ci':interval(bs)}
    y2=(doses>=2).astype(int); tr=train[doses[train]>0]; te=test[doses[test]>0]
    for label,features in [('broad',broad),('restricted',c.EARLY)]:
        model=fit(frame.iloc[tr],y2[tr],features,2)
        result['primary_extra']['stage2_'+label]=report(model.predict_proba(frame[features].iloc[te])[:,1],y2[te],groups[te],args.bootstrap)
    flagged=~frame['Umbilical_pH'].between(6.8,7.6)
    if flagged.any():
        amended=frame.copy(); amended.loc[flagged,'Umbilical_pH']=np.nan
        for stage,tr,te,yy in [(1,train,test,y),(2,tr,te,y2)]:
            model=fit(amended.iloc[tr],yy[tr],broad,stage)
            pred=model.predict_proba(amended[broad].iloc[te])[:,1]
            result['ph_sensitivity_stage'+str(stage)]={'n_flagged':int(flagged.sum()),'auroc':roc_auc_score(yy[te],pred),'brier':brier_score_loss(yy[te],pred)}
    result['cohort_audit']={'ga_days_above_238':int((frame[ga]>238).sum()),'ga_days_at_least_245':int((frame[ga]>=245).sum()),
                            'ga_below_28_by_group':{str(k):int(((frame[ga]<196)&(doses==k)).sum()) for k in [0,1,2]},
                            'no_recorded_distress':int((frame['Respiratory_Distress']==0).sum()),'dose_counts':{str(k):int((doses==k).sum()) for k in [0,1,2]},
                            'records':len(frame),'patients':int(frame[c.GROUP].nunique()),
                            'development_patients':int(np.unique(groups[train]).size),'holdout_patients':int(np.unique(groups[test]).size)}
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(10,4.2),layout='constrained')
    names={'FiO2':'First-hour NICU FiO2','Gestational_Age_Days_total':'Gestational age','Birth_Weight':'Birth weight',
           'Delivery_Mode':'Delivery mode','Resuscitation_Needed':'Resuscitation required','Maternal_Blood_Pressure':'Maternal hypertension',
           'Maternal_Age':'Maternal age','Maternal_Education':'Maternal education','Antenatal_Steroid':'Antenatal corticosteroids',
           'Respiratory_Distress':'Respiratory distress','Substance_Use_Pregnancy':'Substance use in pregnancy','Infant_Gender':'Infant sex'}
    for ax,(label,rows) in zip(axes,shap_panels.items(),strict=True):
        rows=rows[:8][::-1]
        ax.barh([names.get(r['feature'],r['feature'].replace('_',' ')) for r in rows],[r['magnitude'] for r in rows],color='#2D6877')
        ax.set(title=label.capitalize()+' predictors',xlabel='Mean absolute SHAP value (raw model score)')
        ax.spines[['top','right']].set_visible(False)
    fig.savefig(args.shap_figure,dpi=240)
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')

if __name__=='__main__':
    main()
