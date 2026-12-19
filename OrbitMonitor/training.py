"""Leakage controls and model selection. Run from the companion notebook."""
import warnings
import optuna
import pandas as pd
import numpy as np
import torch
from torch import nn
from sklearn.model_selection import StratifiedGroupKFold, StratifiedShuffleSplit
from sklearn.metrics import average_precision_score as ap
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, IsolationForest
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTENC
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from orbit import SEED, BASE, TAB, SignalNet, transform, nn_scores, seed_all, design, calibrated
from threadpoolctl import threadpool_limits

def align(features, dataset):
    # Accept supplied statistics where they agree at model precision. Inference has raw data only.
    out = features.copy()
    ref = dataset.loc[features.index,BASE].astype(float)
    same = (features[BASE].astype('float32') == ref.astype('float32'))
    out[BASE] = ref.where(same,features[BASE])
    return out

def split5(f,y,n=5,seed=SEED):
    ids = f.index.to_numpy()
    assert f.index.is_unique
    folds = list(StratifiedGroupKFold(n,shuffle=True,random_state=seed).split(f,y,ids))
    seen = set()
    for i,j in folds:
        assert not (set(ids[i]) & set(ids[j])) and not (seen & set(ids[j]))
        assert len(np.unique(y[i])) == len(np.unique(y[j])) == 2
        seen.update(ids[j])
    assert seen == set(ids)
    return folds

def params(trial,name):
    p = {'balance':trial.suggest_categorical('balance',['none','weighted','smote'])}
    if name=='Logistic':
        p.update(C=trial.suggest_float('C',.002,20,log=True))
    elif name in ['RandomForest','ExtraTrees']:
        p.update(max_features=trial.suggest_float('max_features',.12,.7),
                 min_samples_leaf=trial.suggest_int('min_samples_leaf',1,7),
                 max_depth=trial.suggest_int('max_depth',6,24))
    else:
        p.update(n_estimators=trial.suggest_int('n_estimators',80,320,step=40),
                 learning_rate=trial.suggest_float('learning_rate',.025,.22,log=True),
                 max_depth=trial.suggest_int('max_depth',3,6))
        if name=='XGBoost':
            p.update(subsample=trial.suggest_float('subsample',.65,1.),
                     colsample_bytree=trial.suggest_float('colsample_bytree',.5,1.),
                     min_child_weight=trial.suggest_float('min_child_weight',.5,8,log=True),
                     reg_lambda=trial.suggest_float('reg_lambda',.2,10,log=True))
        elif name=='LightGBM':
            p.update(num_leaves=trial.suggest_int('num_leaves',7,35),
                     min_child_samples=trial.suggest_int('min_child_samples',6,45),
                     colsample_bytree=trial.suggest_float('colsample_bytree',.55,1.))
        else:
            p.update(l2_leaf_reg=trial.suggest_float('l2_leaf_reg',.4,12,log=True))
    return p

def build(name,params,y,seed,search=False):
    p = params.copy()
    weighted = p.pop('balance')=='weighted'
    ratio = float((y==0).sum()/(y==1).sum()) if weighted else 1.
    cw = 'balanced' if weighted else None
    if name=='Logistic':
        return LogisticRegression(**p,max_iter=1500,class_weight=cw,random_state=seed)
    if name in ('RandomForest','ExtraTrees'):
        cls = RandomForestClassifier if name=='RandomForest' else ExtraTreesClassifier
        return cls(**p,n_estimators=72 if search else 360,n_jobs=1,class_weight=cw,random_state=seed)
    kw = dict(**p,scale_pos_weight=ratio,random_state=seed)
    if name=='XGBoost':
        return XGBClassifier(**kw,n_jobs=1,tree_method='hist',eval_metric='logloss',max_bin=128)
    if name=='LightGBM':
        return LGBMClassifier(**kw,n_jobs=1,verbosity=-1,force_col_wise=True)
    return CatBoostClassifier(**kw,verbose=False,allow_writing_files=False,thread_count=1,border_count=64)

def variants(prep,arr,y,seed):
    # SMOTENC works on standardized continuous inputs and two discrete metadata codes.
    # Restore a valid one-hot vector and invert scaling for tree learners.
    raw,std,_ = arr
    n = prep['scale'].n_features_in_
    codes = std[:,n:].argmax(1)
    mat = np.c_[std[:,:n],codes]
    sm = SMOTENC(categorical_features=[0,n],random_state=seed,k_neighbors=4)
    syn,ys = sm.fit_resample(mat,y)
    one = np.eye(std.shape[1]-n)[syn[:,n].astype(int)]
    syn_std = np.c_[syn[:,:n],one].astype('float32')
    syn_raw = np.c_[prep['scale'].inverse_transform(syn[:,:n]),one].astype('float32')
    return {False:(raw,std,y), True:(syn_raw,syn_std,ys)}

def fit_tree_or_lr(name,p,sets,seed,search=False):
    a,b,y = sets[p['balance']=='smote']
    model = build(name,p,y,seed,search)
    return model.fit(b if name=='Logistic' else a,y)

def tune(name,cache,trials,seed):
    def objective(t):
        p = params(t,name)
        vals = []
        for k,(sets,val,yv) in enumerate(cache):
            clf = fit_tree_or_lr(name,p,sets,seed+k,True)
            pred = clf.predict_proba(val[int(name=='Logistic')])[:,1]
            vals.append(ap(yv,pred))
            t.report(float(np.mean(vals)),k)
            if k==1 and t.should_prune():
                raise optuna.TrialPruned()
        return np.mean(vals)
    study = optuna.create_study(direction='maximize',sampler=optuna.samplers.TPESampler(seed=seed),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=10,n_warmup_steps=1))
    for how in ['none','weighted','smote']:
        study.enqueue_trial({'balance':how})
    study.optimize(objective,n_trials=trials)
    history = [dict(model=name,trial=t.number,inner_AP=t.value,state=t.state.name,**t.params) for t in study.trials]
    return study.best_params, history

def train_net(x, f, y, seed, hybrid, epochs, gpu):
    """Select epoch and LR schedule on an inner validation partition. Then refit from scratch."""
    seed_all(seed)
    device = 'cuda' if gpu and torch.cuda.is_available() else 'cpu'
    t,v = next(StratifiedShuffleSplit(1,test_size=.18,random_state=seed).split(x,y))
    assert not set(f.index[t]) & set(f.index[v])
    pos = 1 if hybrid else 2
    pp,train = transform(f.iloc[t])
    val = transform(f.iloc[v],pp)[1][pos]
    def run(idx,side,rates=None):
        seed_all(seed)
        net = SignalNet(side.shape[1]).to(device)
        optim = torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.002)
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(optim,mode='max',factor=.45,patience=4)
        ys = y[idx]
        lossfn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((ys==0).sum()/(ys==1).sum(),dtype=torch.float32,device=device))
        X,S,Y = [torch.as_tensor(q,dtype=torch.float32,device=device) for q in (x[idx],side,ys)]
        best,stop,history = -1,0,[]
        for ep in range(epochs if rates is None else len(rates)):
            net.train()
            if rates is not None:
                optim.param_groups[0]['lr'] = rates[ep]
            history.append(optim.param_groups[0]['lr'])
            for b in torch.randperm(len(idx),device=device).split(64):
                # Shift without wrapping. The side information describes the original segment.
                amp = 1+.045*torch.randn(len(b),1,1,device=device)
                ix = torch.arange(x.shape[-1],device=device)[None,None,:]+torch.randint(-3,4,(len(b),1,1),device=device)
                noisy = X[b].gather(2,ix.clamp(0,x.shape[-1]-1))*amp + .02*torch.randn_like(X[b])
                optim.zero_grad(set_to_none=True)
                loss = lossfn(net(noisy,S[b]),Y[b])
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(),3.)
                optim.step()
            if rates is None:
                score = ap(y[v],nn_scores(net,x[v],val))
                sched.step(score)
                if score>best+1e-5:
                    best,stop = score,ep+1
                if ep+1-stop>=11:
                    break
        return net.cpu().eval(),history[:stop]
    _,rates = run(t,train[pos])
    return run(np.arange(len(y)),transform(f)[1][pos],rates)[0],len(rates)

def fit_partition(f,x,y,number,trials=30,epochs=75,gpu=True):
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    warnings.filterwarnings('ignore',message='X does not have valid feature names.*')
    seed = SEED + number*101
    seed_all(seed)
    with threadpool_limits(1):
        cache = []
        for i,j in split5(f,y,3,seed):
            prep,a = transform(f.iloc[i])
            cache.append((variants(prep,a,y[i],seed),transform(f.iloc[j],prep)[1],y[j]))
        pp,arr = transform(f)
        sets = variants(pp,arr,y,seed)
        models,config,logs = {},{},[]
        for name in TAB:
            p,h = tune(name,cache,trials,seed)
            logs.extend(h)
            models[name] = fit_tree_or_lr(name,p,sets,seed)
            config[name] = p
            print('Partition',number,name,'finished',flush=True)
        models['Isolation'] = IsolationForest(n_estimators=300,random_state=seed,n_jobs=1).fit(arr[0][y==0])
        for name in ['CNN','Hybrid']:
            models[name],config[name] = train_net(x,f,y,seed,name=='Hybrid',epochs,gpu)
            print('Partition',number,name,config[name],'epochs',flush=True)
        return pp,models,config,pd.DataFrame(logs).assign(partition=number)

def run_fold(f,x,y,i,j,k,**options):
    from orbit import base_scores
    assert set(f.index[i]).isdisjoint(f.index[j])
    pp,models,config,hist = fit_partition(f.iloc[i],x[i],y[i],k,**options)
    score = base_scores(models,transform(f.iloc[j],pp)[1],x[j])
    score.index = f.index[j]
    return score,config,hist

def platt(raw,y):
    return {k:make_pipeline(StandardScaler(),LogisticRegression(C=5,max_iter=1000,random_state=SEED))
            .fit(design(raw[k],k),y) for k in raw}

def cross_calibrate(raw,y,folds):
    out = raw.astype(float).copy()*np.nan
    for i,j in folds:
        out.iloc[j] = calibrated(raw.iloc[j],platt(raw.iloc[i],y[i])).values
    assert out.notna().all().all()
    return out

def stack_model():
    return LogisticRegression(C=1.,max_iter=1000,random_state=SEED)

def fusion(raw,y,folds):
    # Refit the calibrators inside each outer meta split. The base OOF matrix stays fixed.
    core = ['XGBoost','CNN']
    choices = {'Stack':core, 'Stack + IF':core+['Isolation'],
               'Stack + Hybrid':core+['Hybrid'],'Stack + IF + Hybrid':core+['Isolation','Hybrid']}
    probs = cross_calibrate(raw,y,folds)
    scores = probs.copy()
    scores['Mean'] = probs[core].mean(axis=1)
    for name in choices:
        scores[name] = np.nan
    for i,j in folds:
        sub = raw.iloc[i]
        inner = split5(sub,y[i],4)
        a = cross_calibrate(sub,y[i],inner)
        b = probs.iloc[j]
        for name,cols in choices.items():
            meta = stack_model().fit(a[cols],y[i])
            scores.loc[b.index,name] = meta.predict_proba(b[cols])[:,1]
    assert scores.notna().all().all()
    # Add each branch only on a strict AP improvement over the previous specification.
    quality = {k:ap(y,scores[k]) for k in choices}
    best = 'Stack'
    if quality['Stack + IF']>quality[best]:
        best = 'Stack + IF'
    if quality[best+' + Hybrid']>quality[best]:
        best += ' + Hybrid'
    # Both optional inputs must improve their corresponding leave-one-out ablation.
    if best=='Stack + IF + Hybrid' and quality[best]<=quality['Stack + Hybrid']:
        best = 'Stack + Hybrid'
    metas = {k:stack_model().fit(probs[cols],y) for k,cols in choices.items()}
    return scores,dict(cals=platt(raw,y),metas=metas,choices=choices,stack=best)

def cut(y,p):
    from sklearn.metrics import precision_recall_curve
    pr,rc,t = precision_recall_curve(y,p)
    f = 2*pr[:-1]*rc[:-1]/np.maximum(pr[:-1]+rc[:-1],1e-15)
    return float(t[np.argmax(f)])

def compare(y,scores,cuts):
    from sklearn.metrics import (precision_score,recall_score,f1_score,roc_auc_score,
        matthews_corrcoef,accuracy_score,confusion_matrix)
    rows = []
    for name,p in scores.items():
        pred = (p>=cuts[name]).astype(int)
        tn,fp,fn,tp = confusion_matrix(y,pred,labels=[0,1]).ravel()
        rows.append(dict(model=name,threshold=cuts[name],precision=precision_score(y,pred,zero_division=0),
            recall=recall_score(y,pred,zero_division=0),F1=f1_score(y,pred,zero_division=0),
            PR_AUC=ap(y,p),ROC_AUC=roc_auc_score(y,p),MCC=matthews_corrcoef(y,pred),
            TP=tp,FP=fp,TN=tn,FN=fn,accuracy=accuracy_score(y,pred)))
    result = pd.DataFrame(rows).set_index('model')
    result['joint'] = (result.F1+result.PR_AUC)/2
    return result.sort_values(['joint','PR_AUC'],ascending=False)
