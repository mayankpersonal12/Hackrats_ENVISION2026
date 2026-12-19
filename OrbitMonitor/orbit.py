"""Shared input contract and inference for Orbit. Only load trusted local artifacts."""
from pathlib import Path
import random
import numpy as np
import pandas as pd
import joblib
import torch
from torch import nn
from scipy.signal import find_peaks
from scipy.special import logit
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer

SEED = 1729
WIDTH = 160
ROOT = Path(__file__).resolve().parent
ART = ROOT / 'artifacts'
BASE = ['duration','len','mean','var','std','kurtosis','skew','n_peaks',
        'smooth10_n_peaks','smooth20_n_peaks','diff_peaks','diff2_peaks',
        'diff_var','diff2_var','gaps_squared','len_weighted','var_div_duration','var_div_len']
REQUIRED = ['segment','channel','sampling','timestamp','value']
LOG = ['duration','len','len_weighted','gaps_squared','diff_peaks','diff2_peaks','n_peaks']
TAB = ['Logistic','RandomForest','ExtraTrees','XGBoost','LightGBM','CatBoost']
NAMES = TAB + ['Isolation','CNN','Hybrid']

def seed_all(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def clean(raw):
    missing = set(REQUIRED) - set(raw)
    if missing:
        raise ValueError('Missing columns: ' + ', '.join(sorted(missing)))
    df = raw[REQUIRED].copy()
    if df.empty or df.isna().any().any():
        raise ValueError('Supply non-empty, complete readings.')
    for c in ['segment','channel']:
        df[c] = df[c].astype(str).str.strip()
        if df[c].eq('').any():
            raise ValueError(f'Empty {c}')
    df['timestamp'] = pd.to_datetime(df.timestamp, format='mixed', utc=True, errors='raise')
    for c in ['value','sampling']:
        df[c] = pd.to_numeric(df[c],errors='raise')
    if not np.isfinite(df[['value','sampling']]).all().all() or (df.sampling <= 0).any():
        raise ValueError('Readings must be finite and sampling must be positive.')
    groups = df.groupby('segment',sort=False)
    if (groups[['channel','sampling']].nunique() != 1).any().any():
        raise ValueError('Each segment must have a unique ID and a single channel and sampling interval.')
    if (groups.size() < 3).any() or df.duplicated(['segment','timestamp']).any() or df.timestamp.isna().any():
        raise ValueError('Each segment needs at least three distinct, valid timestamps and no duplicates.')
    return df.sort_values('timestamp',kind='stable').reset_index(drop=True)

def peaks(a):
    return len(find_peaks(a, prominence=.1*np.ptp(a))[0])

def one_signal(x, t, sampling):
    """Return generator-compatible statistics plus shape, change and spectral features."""
    n = len(x)
    dt = np.diff(t)/1e9
    duration = (t[-1]-t[0])/1e9
    d, dd = np.diff(x), np.diff(x,2)
    mu, v = x.mean(), x.var()
    z = (x-mu)/np.sqrt(v) if np.ptp(x)>0 and v>0 else np.zeros_like(x)
    smooth = [peaks(np.convolve(x, np.ones(k)/k, 'same')) for k in (10,20)]
    stats = [duration,n,mu,v,np.sqrt(v),np.mean(z**4)-3,np.mean(z**3),peaks(x),
             *smooth,peaks(d),peaks(dd),d.var(),dd.var(),dt@dt,n*sampling,v/duration,v/n]
    # Sample order is the signal axis. Frequencies are normalized cycles per sample.
    energy = abs(np.fft.rfft(z)[1:])**2
    power = energy / max(energy.sum(),1.e-30)
    freq = np.fft.rfftfreq(n)[1:]
    q = np.quantile(x,[.05,.10,.25,.50,.75,.90,.95])
    u, w = z[:-1]-z[:-1].mean(), z[1:]-z[1:].mean()
    extra = dict(zip(['q05','q10','q25','median','q75','q90','q95'],q))
    extra.update(min=x.min(), max=x.max(), value_range=np.ptp(x), iqr=q[4]-q[2],
        mean_abs_diff=np.abs(d).mean(), zero_cross=np.mean(np.diff(np.signbit(x))),
        center_cross=np.mean(np.diff(np.signbit(z))), lag1=(u@w)/max(np.linalg.norm(u)*np.linalg.norm(w),1.e-30),
        fft_low=power[freq<.05].sum(), fft_mid=power[(freq>=.05)&(freq<.2)].sum(),
        fft_high=power[freq>=.2].sum(), spectral_entropy=-(power@np.log(power+1.e-30))/np.log(max(len(power),2)),
        max_jump=np.max(np.abs(np.diff(z))), peak_fraction=stats[7]/n, roughness=np.std(np.diff(z)),
        end_change=z[-1]-z[0], edge_max=max(abs(z[0]),abs(z[-1])),
        gap_ratio=np.max(dt)/sampling, flat_fraction=np.mean(d==0), crest=np.max(abs(z)),
        total_variation=np.abs(np.diff(z)).sum(), fft_dominant=power.max())
    seq = np.interp(np.linspace(0,n-1,WIDTH), np.arange(n),z)
    return dict(zip(BASE,stats)) | extra, seq

def extract(df):
    rows, signals = [], []
    for sid, g in df.groupby('segment',sort=False):
        ts = g.timestamp.to_numpy(dtype='datetime64[ns]').astype('int64')
        a = float(g.sampling.iloc[0])
        row, sig = one_signal(g.value.to_numpy(float),ts,a)
        rows.append(dict(segment=sid,channel=g.channel.iloc[0],sampling=a,start=g.timestamp.iloc[0],**row))
        signals.append(sig)
    return pd.DataFrame(rows).set_index('segment'), np.asarray(signals,dtype='float32')[:,None,:]

def numeric(frame):
    out = frame.drop(columns=['channel','start']).replace([np.inf,-np.inf],np.nan).copy()
    assert not set(out).intersection(['anomaly','train','label','segment','timestamp'])
    out[LOG] = np.log1p(out[LOG])
    for c in ['var','diff_var','diff2_var','var_div_len','var_div_duration']:
        out[c] = np.log10(out[c].clip(lower=1.e-30))
    return out

def transform(frame, prep=None):
    """Only the training partition can create fitted preprocessing state."""
    nums = numeric(frame)
    cat = frame[['channel']]
    if prep is None:
        imp = SimpleImputer(strategy='median',keep_empty_features=True).fit(nums)
        enc = OneHotEncoder(handle_unknown='ignore',sparse_output=False).fit(cat)
        scale = StandardScaler().fit(imp.transform(nums))
        prep = dict(imp=imp,enc=enc,scale=scale,cols=list(nums)+list(enc.get_feature_names_out()))
    a = prep['imp'].transform(nums)
    b = prep['enc'].transform(cat)
    standard = prep['scale'].transform(a)
    return prep, tuple(np.ascontiguousarray(arr,dtype=np.float32) for arr in
        (np.c_[a,b], np.c_[standard,b], np.c_[standard[:,0],b]))

class SignalNet(nn.Module):
    def __init__(self, side):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv1d(1,16,7,padding=3),nn.BatchNorm1d(16),nn.SiLU(),
            nn.MaxPool1d(2),nn.Conv1d(16,24,5,padding=2),nn.BatchNorm1d(24),nn.SiLU(),
            nn.MaxPool1d(2),nn.Conv1d(24,32,5,padding=2),nn.BatchNorm1d(32),nn.SiLU())
        self.head = nn.Sequential(nn.Linear(64+side,32),nn.SiLU(),nn.Dropout(.32),nn.Linear(32,1))

    def forward(self, x, side):
        h = self.conv(x)
        return self.head(torch.cat((h.mean(2),h.amax(2),side),dim=1)).flatten()

def nn_scores(net, x, side):
    dev = next(net.parameters()).device
    net.eval()
    with torch.no_grad():
        return np.concatenate([net(torch.as_tensor(x[i:i+256],device=dev),
            torch.as_tensor(side[i:i+256],device=dev)).sigmoid().cpu().numpy() for i in range(0,len(x),256)])

def design(score, name):
    a = np.asarray(score,dtype=float)
    return (a if name=='Isolation' else logit(np.clip(a,1e-6,1-1e-6))).reshape(-1,1)

def calibrated(raw, cals):
    return pd.DataFrame({k:cals[k].predict_proba(design(raw[k],k))[:,1] for k in cals},index=raw.index)

def base_scores(models, arrays, x):
    a,b,c = arrays
    pred = {k:models[k].predict_proba(b if k=='Logistic' else a)[:,1] for k in TAB}
    pred['Isolation'] = -models['Isolation'].score_samples(a)
    for k,side in [('CNN',c),('Hybrid',b)]:
        pred[k] = nn_scores(models[k],x,side)
    return pd.DataFrame(pred)

def save_bundle(pp, models, meta, folder=ART):
    folder.mkdir(exist_ok=True,parents=True)
    for key in ['CNN','Hybrid']:
        torch.save(models[key].state_dict(),folder/(key+'.pt'))
    joblib.dump(dict(prep=pp,models={k:models[k] for k in TAB+['Isolation']},**meta),
                folder/'orbit.joblib',compress=3)

def load_bundle(folder=ART):
    seed_all()
    pack = joblib.load(folder/'orbit.joblib')
    n = len(pack['prep']['cols'])
    for key,size in [('CNN',1+n-pack['prep']['scale'].n_features_in_),('Hybrid',n)]:
        net = SignalNet(size)
        net.load_state_dict(torch.load(folder/(key+'.pt'),map_location='cpu',weights_only=True))
        pack['models'][key] = net.eval()
    return pack

def all_scores(pack,arr,x,index):
    import warnings
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore',message='X does not have valid feature names.*')
        raw = base_scores(pack['models'],arr,x)
    raw.index = index
    p = calibrated(raw,pack['cals'])
    p['Mean'] = p[['XGBoost','CNN']].mean(axis=1)
    for k,cols in pack['choices'].items():
        p[k] = pack['metas'][k].predict_proba(p[cols])[:,1]
    return p

def shap_values(pack,raw,index):
    # XGBoost's native exact TreeSHAP. Last column is the expected raw margin.
    import xgboost as xgb
    booster = pack['models']['XGBoost'].get_booster()
    mat = xgb.DMatrix(raw,nthread=1)
    values = booster.predict(mat,pred_contribs=True)
    np.testing.assert_allclose(values.sum(1),booster.predict(mat,output_margin=True),atol=3e-5,rtol=1e-5)
    return pd.DataFrame(values[:,:-1],columns=pack['prep']['cols'],index=index)

def top_three(row):
    ordered = row.abs().nlargest(3).index
    return ' · '.join(f'{k} {row[k]:+.2f}' for k in ordered)

def regions(pack,signals,side,lengths,steps=48):
    """Integrated gradients relative to a flat signal. Return inclusive raw sample offsets."""
    model = pack['models']['CNN'].eval()
    result = []
    for i in range(0,len(signals),32):
        x = torch.as_tensor(signals[i:i+32])
        s = torch.as_tensor(side[i:i+32])
        total = torch.zeros_like(x)
        for a in (np.arange(steps)+.5)/steps:
            h = (x*float(a)).requires_grad_()
            total += torch.autograd.grad(model(h,s).sum(),h)[0]
        for at,n in zip((x*total/steps).detach().numpy()[:,0],lengths[i:i+32]):
            strength = np.abs(at)
            window = WIDTH//8
            k = int(np.argmax(np.convolve(strength,np.ones(window),'valid')))
            if strength.sum()<=1.e-12:
                result.append((None,None))
            else:
                result.append((int(np.floor(k*(n-1)/(WIDTH-1))),
                               int(np.ceil((k+window-1)*(n-1)/(WIDTH-1)))))
    return result

def assemble(pack,f,x,arr,scores,sv):
    out = f[['channel','start','sampling','len']].copy()
    out['score'] = scores[pack['winner']]
    out['cnn_score'] = scores.CNN
    out['cnn_flag'] = out.cnn_score >= pack['cuts']['CNN']
    out['top_features'] = sv.apply(top_three,axis=1)
    out['region_start'] = pd.Series(pd.NA,index=out.index,dtype='Int64')
    out['region_end'] = pd.Series(pd.NA,index=out.index,dtype='Int64')
    ix = out.cnn_flag.to_numpy()
    for sid,(a,b) in zip(out.index[ix],regions(pack,x[ix],arr[2][ix],out['len'].to_numpy()[ix])):
        out.loc[sid,['region_start','region_end']] = [a,b]
    return out.sort_values('score',ascending=False)

def score(raw,pack):
    df = clean(raw)
    f,x = extract(df)
    arr = transform(f,pack['prep'])[1]
    p = all_scores(pack,arr,x,f.index)
    sv = shap_values(pack,arr[0],f.index)
    return assemble(pack,f,x,arr,p,sv),sv,df

def predict(segment,pack=None):
    if pack is None:
        pack = load_bundle()
    df = clean(segment)
    if df.segment.nunique()!=1:
        raise ValueError('predict accepts one complete segment.')
    f,x = extract(df)
    arr = transform(f,pack['prep'])[1]
    p = float(all_scores(pack,arr,x,f.index)[pack['winner']].iloc[0])
    return dict(probability=p,label=int(p>=pack['threshold']),channel=f.channel.iloc[0])

def contributions(scored,threshold):
    work = scored.copy()
    work['flag'] = work.score.ge(threshold)
    group = work.groupby('channel',sort=True)
    c = group.agg(segments=('score','size'),alerts=('flag','sum'),mean_score=('score','mean'))
    c['alert_share_pct'] = 100*c.alerts/max(1,c.alerts.sum())
    c['alert_rate'] = c.alerts/c.segments
    c['mean_alert_score'] = work[work.flag].groupby('channel').score.mean()
    if 'anomaly' in work:
        work['tp'] = work.flag & work.anomaly.eq(1)
        c['TP'] = work.groupby('channel').tp.sum()
        c['FP'] = c.alerts-c.TP
        c['precision'] = c.TP/c.alerts.replace(0,np.nan)
        c['recall'] = c.TP/group.anomaly.sum().replace(0,np.nan)
    return c.sort_values(['alerts','mean_score'],ascending=False)

def describe_alert(scored,segment_id):
    sid = str(segment_id)
    r = scored.loc[sid]
    region = None if pd.isna(r.region_start) else (int(r.region_start),int(r.region_end))
    return dict(segment=sid,channel=r.channel,score=float(r.score),top_features=r.top_features,
                cnn_flag=bool(r.cnn_flag),signal_region=region)
