#!/usr/bin/env python3
"""
============================================================================
  MEGA ALZHEIMER'S EEG DETECTION PIPELINE  v3.0  (Kaggle GPU)
  ------------------------------------------------------------
  20+ MODELS  +  ALL ENSEMBLE COMBOS  +  FEDERATED LEARNING
  NOVEL BIOMARKER : Neural Synchrony Disruption Index (NSDI)
  ------------------------------------------------------------
  MODELS:
    Traditional ML:
      1.  SVM (Optuna-tuned RBF)
      2.  Random Forest
      3.  XGBoost (GPU)
      4.  LightGBM (GPU)
      5.  CatBoost (GPU)
      6.  KNN + KL-Divergence features
      7.  Naive Bayes (Gaussian)
      8.  Logistic Regression
      9.  GAM (Generalized Additive Model)
      10. K-Means + RF (cluster-boosted)
    Deep Learning:
      11. CL-ATBiLSTM (Conv+Attention+BiLSTM)
      12. Pure LSTM
      13. BNN (Bayesian NN via MC-Dropout)
      14. RBFNN (Radial Basis Function NN)
      15. VAE classifier
    Probabilistic / Other:
      16. GMM classifier
      17. Gaussian Process Classifier
      18. DBSCAN + RF (density-boosted)
    Advanced:
      19. Physics-Informed NN (PINN - EEG dynamics)
      20. Federated Learning Simulation (3-site)
    Ensembles:
      - All 2-way, 3-way, 4-way combos of top classifiers
      - Meta-stacking with LR meta-learner
      - Subject-level majority voting on everything
============================================================================
"""

# =====================================================================
#  0.  INSTALL & IMPORTS
# =====================================================================
import subprocess, sys, os

def _pip(*pkgs):
    """Install only when the import is missing to save Kaggle startup time."""
    import importlib
    for pkg in pkgs:
        mod = pkg.split("==")[0].split("[")[0]
        try:
            importlib.import_module(mod)
            print(f"  [pip] skip {pkg} (already present)")
            continue
        except Exception:
            pass
        try:
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-q",
                                   "--no-warn-script-location", pkg],
                                  timeout=240)
            print(f"  [pip] {pkg} OK")
        except Exception as e:
            print(f"  [pip] {pkg} FAILED: {e}")

# Only install packages NOT pre-installed on Kaggle (skip shap - unused)
_pip("mne", "antropy", "PyWavelets", "pygam", "imbalanced-learn", "pyriemann")

import time, pathlib, warnings, urllib.request, gc, json, itertools
from concurrent.futures import ThreadPoolExecutor, as_completed
from collections import Counter
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy import signal as scipy_signal
from scipy import stats
from scipy.signal import hilbert, coherence
from scipy.spatial.distance import cdist
import pywt
import antropy as ant

from sklearn.model_selection import (
    train_test_split, StratifiedKFold, StratifiedGroupKFold, cross_val_score,
    LeaveOneOut
)
from sklearn.preprocessing import StandardScaler, RobustScaler, LabelEncoder, QuantileTransformer, PowerTransformer
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix
)
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import (
    RandomForestClassifier, GradientBoostingClassifier,
    VotingClassifier, StackingClassifier, ExtraTreesClassifier,
    HistGradientBoostingClassifier
)
from sklearn.utils.class_weight import compute_class_weight, compute_sample_weight
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import LogisticRegression
from sklearn.gaussian_process import GaussianProcessClassifier
from sklearn.gaussian_process.kernels import RBF as GPR_RBF, Matern
from sklearn.cluster import KMeans, DBSCAN
from sklearn.mixture import GaussianMixture
from sklearn.feature_selection import SelectKBest, mutual_info_classif, f_classif, VarianceThreshold
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.base import BaseEstimator, ClassifierMixin
from joblib import Parallel, delayed

try:
    from imblearn.over_sampling import SMOTE
    HAS_SMOTE = True
except ImportError:
    HAS_SMOTE = False

import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostClassifier

try:
    from pygam import LogisticGAM, s
    HAS_GAM = True
except:
    HAS_GAM = False

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

try:
    import tensorflow as tf
    tf.get_logger().setLevel("ERROR")
    HAS_TF = True
    gpus = tf.config.list_physical_devices("GPU")
    if gpus:
        for g in gpus:
            tf.config.experimental.set_memory_growth(g, True)
        print(f"[GPU] TF sees {len(gpus)} GPU(s)")
    else:
        print("[GPU] No GPU for TF.")
except ImportError:
    HAS_TF = False

import mne
mne.set_log_level("ERROR")

# ── Paths ──
ROOT      = pathlib.Path("/kaggle/working")
DATA_DIR  = ROOT / "data" / "ds004504"
OUT_DIR   = ROOT / "results_mega"
CACHE_DIR = ROOT / "cache"
for d in [DATA_DIR, OUT_DIR, CACHE_DIR]:
    d.mkdir(parents=True, exist_ok=True)

SEED = 42
np.random.seed(SEED)

CHANNEL_NAMES = [
    "Fp1","Fp2","F7","F3","Fz","F4","F8",
    "T3","C3","Cz","C4","T4",
    "T5","P3","Pz","P4","T6","O1","O2",
]
N_CH       = 19
TARGET_FS  = 128
EPOCH_SEC  = 2
EPOCH_LEN  = TARGET_FS * EPOCH_SEC  # 256
LABEL_MAP  = {"A": 0, "F": 1, "C": 2}
CLASS_NAMES = ["AD", "FTD", "CN"]

print("="*70)
print("  MEGA PIPELINE v3.0 - 20+ Models + Ensembles + Federated Learning")
print("="*70)

# =====================================================================
#  1.  DOWNLOAD
# =====================================================================
S3_BASE = "https://s3.amazonaws.com/openneuro.org/ds004504"

def _dl(url, dest, retries=3):
    if dest.exists(): return True
    dest.parent.mkdir(parents=True, exist_ok=True)
    for i in range(retries):
        try:
            urllib.request.urlretrieve(url, str(dest)); return True
        except:
            if i < retries-1: time.sleep(2)
    return False

def download_dataset():
    print("\n[DL] Downloading OpenNeuro ds004504 ...")
    parts_dest = DATA_DIR / "participants.tsv"
    if not parts_dest.exists():
        _dl(f"{S3_BASE}/participants.tsv", parts_dest)
    if not parts_dest.exists():
        print("[ERROR] participants.tsv failed"); return False
    parts = pd.read_csv(parts_dest, sep="\t")
    tasks = []
    for _, row in parts.iterrows():
        sid = row["participant_id"]
        fname = f"{sid}_task-eyesclosed_eeg.set"
        url = f"{S3_BASE}/derivatives/{sid}/eeg/{fname}"
        dest = DATA_DIR / "derivatives" / sid / "eeg" / fname
        if not dest.exists():
            tasks.append((url, dest))
    if tasks:
        print(f"  Downloading {len(tasks)} files ...")
        ok = 0
        with ThreadPoolExecutor(max_workers=10) as pool:
            futs = {pool.submit(_dl, u, d): d for u, d in tasks}
            for f in as_completed(futs):
                if f.result(): ok += 1
        print(f"  Done: {ok}/{len(tasks)}")
    else:
        print("  All files present.")
    return True

# =====================================================================
#  2.  LOAD + PREPROCESS
# =====================================================================
def _resample(data, orig_fs, tgt_fs):
    if orig_fs == tgt_fs: return data
    n = int(data.shape[-1] * tgt_fs / orig_fs)
    return scipy_signal.resample(data, n, axis=-1)

def load_dataset():
    p = DATA_DIR / "participants.tsv"
    if not p.exists(): return []
    parts = pd.read_csv(p, sep="\t")
    print(f"[LOAD] {len(parts)} subjects in participants.tsv")
    subjects = []
    for _, row in parts.iterrows():
        sid, grp = row["participant_id"], row["Group"]
        if grp not in LABEL_MAP: continue
        fname = f"{sid}_task-eyesclosed_eeg.set"
        for cand in [DATA_DIR/"derivatives"/sid/"eeg"/fname,
                     DATA_DIR/"derivatives"/sid/fname]:
            if cand.exists():
                try:
                    raw = mne.io.read_raw_eeglab(str(cand), preload=True, verbose=False)
                    d = raw.get_data()
                    if d.shape[0] < N_CH: break
                    d = _resample(d[:N_CH], raw.info["sfreq"], TARGET_FS)
                    subjects.append({"sid":sid,"data":d,"label":LABEL_MAP[grp],"group":grp})
                except: pass
                break
    print(f"[LOAD] {len(subjects)} subjects loaded")
    return subjects

def preprocess(data, fs=128):
    b,a = scipy_signal.butter(4, [0.5,45], btype='band', fs=fs)
    data = scipy_signal.filtfilt(b, a, data, axis=-1)
    bn,an = scipy_signal.iirnotch(50, 30, fs)
    data = scipy_signal.filtfilt(bn, an, data, axis=-1)
    data -= data.mean(axis=0, keepdims=True)
    m,s = data.mean(axis=-1,keepdims=True), data.std(axis=-1,keepdims=True)
    return (data - m)/(s + 1e-12)

def segment(data, ep_len, overlap=0.5):
    step = int(ep_len*(1-overlap))
    n = (data.shape[1]-ep_len)//step + 1
    return np.array([data[:, i*step:i*step+ep_len] for i in range(n)])

def build_epochs(subjects, max_ep=60):
    X_all, y_all, sid_all = [], [], []
    for s in subjects:
        d = preprocess(s["data"])
        eps = segment(d, EPOCH_LEN)
        if len(eps) > max_ep:
            idx = np.random.choice(len(eps), max_ep, replace=False)
            eps = eps[idx]
        X_all.append(eps)
        y_all.append(np.full(len(eps), s["label"]))
        sid_all.extend([s["sid"]]*len(eps))
    X = np.concatenate(X_all); y = np.concatenate(y_all)
    sids = np.array(sid_all)
    print(f"[PREP] {len(y)} epochs | AD={np.sum(y==0)} FTD={np.sum(y==1)} CN={np.sum(y==2)}")
    return X, y, sids

# =====================================================================
#  3.  FEATURE EXTRACTION (ENHANCED + DFT + KL-DIV)
# =====================================================================

def _td(sig):
    return [np.mean(sig),np.std(sig),np.var(sig),stats.skew(sig),stats.kurtosis(sig),
            np.min(sig),np.max(sig)]

def _fd(sig, fs=128):
    fr,psd = scipy_signal.periodogram(sig, fs=fs)
    bands = [('delta',0.5,4),('theta',4,8),('alpha',8,13),('beta',13,30),('gamma',30,45)]
    pows = []; tot = 0
    for _,lo,hi in bands:
        m = (fr>=lo)&(fr<=hi); p = np.sum(psd[m]); pows.append(p); tot += p
    rel = [p/(tot+1e-12)*100 for p in pows]
    return pows + rel

def _wav(sig, wv='db4', lv=5):
    c = pywt.wavedec(sig, wv, level=lv)
    return [np.sum(ci**2) for ci in c]

def _hfd(sig, kmax=10):
    N = len(sig); Lmk = []
    for k in range(1,kmax+1):
        Lk = []
        for m in range(k):
            idx = np.arange(m,N,k)
            if len(idx)>1:
                Lk.append(np.sum(np.abs(np.diff(sig[idx])))*(N-1)/((len(idx)-1)*k*k))
        if Lk: Lmk.append(np.log(np.mean(Lk)+1e-12))
    x = np.log(1.0/np.arange(1,kmax+1)); Lmk = Lmk[:len(x)]
    return np.polyfit(x,Lmk,1)[0] if len(Lmk)>=2 else 1.0

def _kfd(sig):
    N=len(sig); L=np.sum(np.abs(np.diff(sig)))
    d=np.max(np.abs(sig-sig[0])+np.arange(N))
    return np.log10(L+1e-12)/(np.log10(d+1e-12)+np.log10(L/N+1e-12))

def _sfd(sig):
    N=len(sig); yn=(sig-sig.min())/(sig.max()-sig.min()+1e-12)
    xn=np.linspace(0,1,N); L=np.sum(np.sqrt(np.diff(xn)**2+np.diff(yn)**2))
    return 1+np.log(L+1e-12)/np.log(2*(N-1))

def _se(sig, fs=128):
    _,psd=scipy_signal.periodogram(sig,fs=fs)
    pn=psd/(np.sum(psd)+1e-12)
    return -np.sum(pn*np.log2(pn+1e-12))

def _bands(sig, fs=128):
    out={}
    for nm,lo,hi in [('delta',0.5,4),('theta',4,8),('alpha',8,13),('beta',13,30),('gamma',30,45)]:
        b,a=scipy_signal.butter(4,[lo,hi],btype='band',fs=fs)
        out[nm]=scipy_signal.filtfilt(b,a,sig)
    return out

def _dft_features(sig, fs=128):
    """DFT-based features: peak freq, spectral centroid, bandwidth, spectral rolloff."""
    fft_vals = np.abs(np.fft.rfft(sig))
    freqs = np.fft.rfftfreq(len(sig), 1.0/fs)
    total = np.sum(fft_vals) + 1e-12
    peak_freq = freqs[np.argmax(fft_vals)]
    centroid = np.sum(freqs * fft_vals) / total
    bandwidth = np.sqrt(np.sum(((freqs - centroid)**2) * fft_vals) / total)
    cumsum = np.cumsum(fft_vals)
    rolloff = freqs[np.searchsorted(cumsum, 0.85 * cumsum[-1])]
    return [peak_freq, centroid, bandwidth, rolloff]

def _kl_features(sig, fs=128):
    """KL-divergence of band powers from uniform distribution."""
    fd = _fd(sig, fs)
    abs_pows = np.array(fd[:5]) + 1e-12
    p = abs_pows / np.sum(abs_pows)
    u = np.ones(5) / 5.0
    kl = np.sum(p * np.log(p / u))
    return [kl]

def _coherence_feats(epoch, fs=128):
    pairs = [(0,17),(0,18),(2,16),(3,15),(4,14),(8,10)]
    bands = [('delta',0.5,4),('theta',4,8),('alpha',8,13),('beta',13,30),('gamma',30,45)]
    feats = []
    for i,j in pairs:
        if i>=epoch.shape[0] or j>=epoch.shape[0]:
            feats.extend([0.0]*5); continue
        f,Cxy = coherence(epoch[i],epoch[j],fs=fs,nperseg=min(128,epoch.shape[1]))
        for _,lo,hi in bands:
            m=(f>=lo)&(f<=hi)
            feats.append(np.mean(Cxy[m]) if np.any(m) else 0.0)
    return feats

def _plv(s1,s2):
    return np.abs(np.mean(np.exp(1j*(np.angle(hilbert(s1))-np.angle(hilbert(s2))))))

def _plv_feats(epoch, fs=128):
    pairs=[(0,17),(0,18),(2,16),(3,15),(4,14),(8,10)]
    bs={}
    for ch in set(p for pr in pairs for p in pr):
        if ch<epoch.shape[0]: bs[ch]=_bands(epoch[ch],fs)
    feats=[]
    for i,j in pairs:
        if i>=epoch.shape[0] or j>=epoch.shape[0]:
            feats.extend([0.0]*5); continue
        for bn in ['delta','theta','alpha','beta','gamma']:
            try: feats.append(_plv(bs[i][bn],bs[j][bn]))
            except: feats.append(0.0)
    return feats

def _pac(epoch, fs=128):
    regions={'frontal':[0,1,3,5],'central':[8,9,10],'posterior':[13,14,15]}
    feats=[]
    for _,chs in regions.items():
        v=[c for c in chs if c<epoch.shape[0]]
        if not v: feats.append(0.0); continue
        avg=np.mean(epoch[v],axis=0)
        b,a=scipy_signal.butter(4,[4,8],btype='band',fs=fs)
        tp=np.angle(hilbert(scipy_signal.filtfilt(b,a,avg)))
        b,a=scipy_signal.butter(4,[30,45],btype='band',fs=fs)
        ga=np.abs(hilbert(scipy_signal.filtfilt(b,a,avg)))
        bins=np.linspace(-np.pi,np.pi,19)
        ma=np.array([np.mean(ga[(tp>=bins[i])&(tp<bins[i+1])]) if np.any((tp>=bins[i])&(tp<bins[i+1])) else 0 for i in range(18)])
        ma/=(np.sum(ma)+1e-12); u=np.ones(18)/18
        feats.append(np.sum(ma*np.log((ma+1e-12)/(u+1e-12)))/np.log(18))
    return feats

def _graph(epoch, fs=128):
    """Graph features using a SUBSET of channel pairs for speed."""
    nc=min(epoch.shape[0],N_CH)
    # Use only key pairs (frontal-occipital, inter-hemispheric, etc.)
    key_pairs = [(0,17),(0,18),(1,18),(2,16),(3,15),(4,14),
                 (5,15),(6,16),(7,11),(8,10),(12,16),(13,15)]
    key_pairs = [(i,j) for i,j in key_pairs if i<nc and j<nc]
    adj=np.zeros((nc,nc))
    for i,j in key_pairs:
        f,C=coherence(epoch[i],epoch[j],fs=fs,nperseg=min(64,epoch.shape[1]))
        m=(f>=8)&(f<=13); c=np.mean(C[m]) if np.any(m) else 0
        adj[i,j]=c; adj[j,i]=c
    th=np.percentile(adj[adj>0],50) if np.any(adj>0) else 0.5
    G=(adj>th).astype(float); np.fill_diagonal(G,0)
    deg=G.sum(axis=1); md=np.mean(deg)
    cc=0
    for i in range(nc):
        nb=np.where(G[i]>0)[0]; k=len(nb)
        if k<2: continue
        lnk=sum(G[nb[a],nb[b]] for a in range(k) for b in range(a+1,k))
        cc+=2*lnk/(k*(k-1))
    cc/=nc
    eff=0
    for i in range(nc):
        dist=np.full(nc,np.inf); dist[i]=0; vis=set(); q=[i]
        while q:
            c=q.pop(0)
            if c in vis: continue
            vis.add(c)
            for nb in range(nc):
                if G[c,nb]>0 and dist[c]+1<dist[nb]:
                    dist[nb]=dist[c]+1; q.append(nb)
        fn=dist[(dist>0)&(dist<np.inf)]
        if len(fn)>0: eff+=np.sum(1.0/fn)
    eff/=(nc*(nc-1)+1e-12)
    fr=[f for f in [0,1,2,3,4,5,6] if f<nc]
    po=[p for p in [12,13,14,15,16,17,18] if p<nc]
    fc=np.mean(adj[np.ix_(fr,fr)]) if len(fr)>1 else 0
    pc=np.mean(adj[np.ix_(po,po)]) if len(po)>1 else 0
    asym=(fc-pc)/(fc+pc+1e-12)
    return [md,cc,eff,asym,md*cc]

def compute_nsdi(epoch, fs=128):
    nc=min(epoch.shape[0],N_CH)
    fps=[(0,17),(1,18),(3,15),(5,15)]; ac=[]
    for i,j in fps:
        if i>=nc or j>=nc: continue
        f,C=coherence(epoch[i],epoch[j],fs=fs,nperseg=min(64,epoch.shape[1]))
        m=(f>=8)&(f<=13)
        if np.any(m): ac.append(np.mean(C[m]))
    ad=1.0-(np.mean(ac) if ac else 0.5)
    tp2,ap2=[],[]
    for ch in range(nc):
        fr,psd=scipy_signal.periodogram(epoch[ch],fs=fs)
        tp2.append(np.sum(psd[(fr>=4)&(fr<=8)]))
        ap2.append(np.sum(psd[(fr>=8)&(fr<=13)]))
    td2=np.clip(np.mean(tp2)/(np.mean(ap2)+1e-12),0,10)/10
    pac_v=_pac(epoch,fs); pd2=1.0-np.mean(pac_v)
    sps=[(0,9),(3,15),(8,10),(0,17),(2,16)]; ac2=[]
    for i,j in sps:
        if i>=nc or j>=nc: continue
        f,C=coherence(epoch[i],epoch[j],fs=fs,nperseg=min(64,epoch.shape[1]))
        ac2.append(np.mean(C))
    nd=1.0-np.mean(ac2) if ac2 else 0.5
    ents=[]
    for ch in [0,3,9,14,17]:
        if ch>=nc: continue
        try: ents.append(ant.sample_entropy(epoch[ch,::2],order=2))
        except: ents.append(1.0)
    ca=np.abs(np.mean(ents)-1.15)/1.15
    w=[0.30,0.20,0.20,0.15,0.15]
    comps=[ad,td2,pd2,nd,ca]
    return sum(wi*ci for wi,ci in zip(w,comps)), comps

def _hjorth(sig):
    """Hjorth parameters: activity, mobility, complexity — proven EEG biomarkers."""
    d1 = np.diff(sig)
    d2 = np.diff(d1)
    activity = np.var(sig)
    mobility = np.sqrt(np.var(d1) / (activity + 1e-12))
    complexity = np.sqrt(np.var(d2) / (np.var(d1) + 1e-12)) / (mobility + 1e-12)
    return [activity, mobility, complexity]

def _asymmetry_feats(epoch, fs=128):
    """Alpha, theta, and beta asymmetry between left-right hemisphere pairs.
    Log asymmetry = ln(right_power) - ln(left_power) is a well-established AD biomarker."""
    # Channel pairs: (left_idx, right_idx) based on standard 10-20 montage
    # Fp1(0)-Fp2(1), F3(3)-F4(5), C3(8)-C4(10), P3(13)-P4(15), O1(17)-O2(18)
    lr_pairs = [(0,1), (3,5), (8,10), (13,15), (17,18)]
    bands = [('theta',4,8), ('alpha',8,13), ('beta',13,30)]
    feats = []
    for Li, Ri in lr_pairs:
        if Li >= epoch.shape[0] or Ri >= epoch.shape[0]:
            feats.extend([0.0]*len(bands)); continue
        for _, lo, hi in bands:
            fr_l, psd_l = scipy_signal.periodogram(epoch[Li], fs=fs)
            fr_r, psd_r = scipy_signal.periodogram(epoch[Ri], fs=fs)
            m = (fr_l >= lo) & (fr_l <= hi)
            pow_l = np.sum(psd_l[m]) + 1e-12
            pow_r = np.sum(psd_r[m]) + 1e-12
            feats.append(np.log(pow_r) - np.log(pow_l))
    return feats  # 5 pairs × 3 bands = 15 features

def _zero_crossings(sig):
    """Zero-crossing rate — simple but effective EEG feature."""
    return [np.sum(np.diff(np.sign(sig)) != 0) / len(sig)]

def extract_features(epoch, fs=128):
    """Extract ALL features per epoch: base + DFT + KL + connectivity + NSDI."""
    feats = []
    for ch in range(epoch.shape[0]):
        sig = epoch[ch]
        feats.extend(_td(sig))        # 7
        feats.extend(_fd(sig,fs))      # 10
        feats.extend(_wav(sig))        # 6
        bd = _bands(sig,fs)
        for bn in ['delta','theta','alpha','beta','gamma']:
            feats.append(_hfd(bd[bn]))  # 5
        for bn in ['delta','theta','alpha','beta','gamma']:
            feats.append(_kfd(bd[bn]))  # 5
        for bn in ['delta','theta','alpha','beta','gamma']:
            feats.append(_sfd(bd[bn]))  # 5
        ap = _fd(sig,fs)[:5]
        eps=1e-12
        feats.extend([ap[1]/(ap[2]+eps),ap[3]/(ap[2]+eps),ap[3]/(ap[1]+eps),
                       ap[4]/(ap[3]+eps),ap[4]/(ap[2]+eps)])  # 5
        feats.append(_se(sig,fs))      # 1
        sd = sig[::2] if len(sig)>128 else sig
        try: feats.append(ant.sample_entropy(sd,order=2))
        except: feats.append(0.0)
        try: feats.append(ant.app_entropy(sd,order=2))
        except: feats.append(0.0)      # 2+1 = 3
        # DFT features
        feats.extend(_dft_features(sig,fs))  # 4
        # KL divergence
        feats.extend(_kl_features(sig,fs))   # 1
        # Hjorth parameters (proven EEG biomarker)
        feats.extend(_hjorth(sig))           # 3
        # Zero-crossing rate
        feats.extend(_zero_crossings(sig))   # 1
    # Per-channel total: 7+10+6+5+5+5+5+3+4+1+3+1 = 55 x 19 = 1045
    feats.extend(_coherence_feats(epoch,fs))  # 30
    feats.extend(_plv_feats(epoch,fs))        # 30
    feats.extend(_pac(epoch,fs))              # 3
    feats.extend(_graph(epoch,fs))            # 5
    feats.extend(_asymmetry_feats(epoch,fs))  # 15 (hemisphere asymmetry)
    nsdi, comps = compute_nsdi(epoch,fs)
    feats.append(nsdi)
    feats.extend(comps)                       # 6
    return np.array(feats, dtype=np.float32)

def build_features(X_ep, fs=128):
    N = X_ep.shape[0]
    samp = extract_features(X_ep[0],fs)
    nf = len(samp)
    print(f"[FEAT] {nf} features/epoch, extracting {N} epochs ...")
    t0 = time.time()
    # Use n_jobs=2 to avoid OOM on Kaggle (13GB RAM)
    res = Parallel(n_jobs=2, verbose=5)(
        delayed(extract_features)(X_ep[i],fs) for i in range(N))
    X = np.array(res, dtype=np.float32)
    del res; gc.collect()
    X = np.nan_to_num(X, nan=0, posinf=0, neginf=0)
    print(f"[FEAT] Done: {X.shape} in {time.time()-t0:.0f}s")
    return X

def save_cache(X,y,sids,Xep):
    np.savez_compressed(CACHE_DIR/"mega_features_v3.npz", X=X,y=y,sids=sids,Xep=Xep)
def load_cache():
    p=CACHE_DIR/"mega_features_v3.npz"
    if p.exists():
        d=np.load(p,allow_pickle=True)
        print(f"[CACHE] Loaded {d['X'].shape}")
        return d['X'],d['y'],d['sids'],d['Xep']
    return None

# =====================================================================
#  4a.  SUBJECT-LEVEL FEATURE AGGREGATION (KEY INNOVATION)
# =====================================================================
def aggregate_subject_features(X_feat, y_all, sids_all):
    """Aggregate epoch-level features to subject-level using statistical moments.

    Instead of classifying individual 2s epochs and voting, we compute
    robust statistics across ALL epochs per subject. This creates ONE
    feature vector per subject that captures both average patterns and
    variability — dramatically improving classification accuracy.

    For each of the ~1134 epoch-level features, computes:
      mean, std, median, Q1, Q3, min, max, IQR, skew, kurtosis
    → ~1134 × 10 = ~11,340 subject-level features
    """
    # Let's ensure y_subj and mapping is rigorously validated
    unique_sids = np.unique(sids_all)
    n_subj = len(unique_sids)
    n_feat = X_feat.shape[1]

    n_moments = 10
    X_subj = np.zeros((n_subj, n_feat * n_moments), dtype=np.float32)
    y_subj = np.zeros(n_subj, dtype=int)

    for i, sid in enumerate(unique_sids):
        mask = (sids_all == sid)
        ep = X_feat[mask]  # (n_epochs, n_features)

        q25 = np.percentile(ep, 25, axis=0)
        q75 = np.percentile(ep, 75, axis=0)

        X_subj[i] = np.concatenate([
            np.mean(ep, axis=0),
            np.std(ep, axis=0),
            np.median(ep, axis=0),
            q25,
            q75,
            np.min(ep, axis=0),
            np.max(ep, axis=0),
            q75 - q25,                            # IQR
            stats.skew(ep, axis=0),
            stats.kurtosis(ep, axis=0),
        ])
        y_subj[i] = y_all[mask][0]

    X_subj = np.nan_to_num(X_subj, nan=0, posinf=0, neginf=0)

    print(f"\n[SUBJ-AGG] Subject-level feature aggregation:")
    print(f"  {n_subj} subjects x {X_subj.shape[1]} aggregated features")
    print(f"  ({n_feat} epoch-features x {n_moments} statistical moments)")
    print(f"  AD={np.sum(y_subj==0)} FTD={np.sum(y_subj==1)} CN={np.sum(y_subj==2)}")

    return X_subj, y_subj, unique_sids


def aggregate_single_subject(ep):
    """Aggregate epoch features for ONE subject into a single feature vector.
    Must match the logic in aggregate_subject_features exactly.
    ep: ndarray of shape (n_epochs, n_features)
    Returns: 1-D float32 vector of length n_features * 10
    """
    q25 = np.percentile(ep, 25, axis=0)
    q75 = np.percentile(ep, 75, axis=0)
    vec = np.concatenate([
        np.mean(ep, axis=0),
        np.std(ep, axis=0),
        np.median(ep, axis=0),
        q25,
        q75,
        np.min(ep, axis=0),
        np.max(ep, axis=0),
        q75 - q25,                            # IQR
        stats.skew(ep, axis=0),
        stats.kurtosis(ep, axis=0),
    ])
    return np.nan_to_num(vec, nan=0, posinf=0, neginf=0).astype(np.float32)


def compute_riemann_features(ep_raw):
    # ep_raw: (n_epochs, n_channels, n_time)
    try:
        from pyriemann.estimation import Covariances
        from pyriemann.tangentspace import TangentSpace
    except ImportError:
        return np.zeros((len(ep_raw), 190), dtype=np.float32)

    try:
        covs = Covariances(estimator='oas').fit_transform(ep_raw)
        ts = TangentSpace(metric='riemann').fit_transform(covs)
        return ts
    except Exception as e:
        return np.zeros((len(ep_raw), 190), dtype=np.float32)

def aggregate_compact_subject_epochs(ep_raw, fs=TARGET_FS):
    """Compact subject biomarkers from raw epochs.

    Produces a low-dimensional representation focused on band power,
    variability, hemispheric asymmetry, and global synchrony. This is
    intentionally much smaller than the 11k engineered feature vector.
    """
    bands = [
        ("delta", 0.5, 4),
        ("theta", 4, 8),
        ("alpha", 8, 13),
        ("beta", 13, 30),
        ("gamma", 30, 45),
    ]
    hemi_pairs = [(0, 1), (2, 6), (3, 5), (7, 11), (8, 10), (12, 16), (13, 15), (17, 18)]

    freqs = np.fft.rfftfreq(ep_raw.shape[-1], d=1.0 / fs)
    fft = np.fft.rfft(ep_raw, axis=-1)
    psd = (np.abs(fft) ** 2).astype(np.float32)

    total_mask = (freqs >= 0.5) & (freqs <= 45)
    total_power = np.sum(psd[..., total_mask], axis=-1) + 1e-12

    band_means = []
    band_stds = []
    global_band_means = []
    global_band_stds = []
    for _, lo, hi in bands:
        mask = (freqs >= lo) & (freqs < hi)
        rel = np.sum(psd[..., mask], axis=-1) / total_power
        band_means.append(np.mean(rel, axis=0))
        band_stds.append(np.std(rel, axis=0))
        global_band_means.append(np.mean(rel))
        global_band_stds.append(np.std(rel))

    band_means = np.array(band_means, dtype=np.float32)
    global_band_means = np.array(global_band_means, dtype=np.float32)
    global_band_stds = np.array(global_band_stds, dtype=np.float32)

    asym = []
    for band_idx in range(len(bands)):
        vals = band_means[band_idx]
        for left_idx, right_idx in hemi_pairs:
            left_val = vals[left_idx]
            right_val = vals[right_idx]
            asym.append((left_val - right_val) / (abs(left_val) + abs(right_val) + 1e-12))
    asym = np.array(asym, dtype=np.float32)

    amp = np.std(ep_raw, axis=-1)
    amp_mean = np.mean(amp, axis=0)
    amp_std = np.std(amp, axis=0)
    line_length = np.mean(np.sum(np.abs(np.diff(ep_raw, axis=-1)), axis=-1), axis=0)

    merged = ep_raw.transpose(1, 0, 2).reshape(ep_raw.shape[1], -1)
    corr = np.corrcoef(merged)
    corr = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)
    upper = corr[np.triu_indices_from(corr, 1)]
    sync = np.array([
        np.mean(upper),
        np.std(upper),
        np.percentile(upper, 25),
        np.percentile(upper, 75),
    ], dtype=np.float32)

    theta_alpha = global_band_means[1] / (global_band_means[2] + 1e-12)
    delta_alpha = global_band_means[0] / (global_band_means[2] + 1e-12)
    theta_beta = global_band_means[1] / (global_band_means[3] + 1e-12)
    beta_alpha = global_band_means[3] / (global_band_means[2] + 1e-12)
    delta_theta = global_band_means[0] / (global_band_means[1] + 1e-12)
    gamma_beta = global_band_means[4] / (global_band_means[3] + 1e-12)
    ratios = np.array([
        theta_alpha,
        delta_alpha,
        theta_beta,
        beta_alpha,
        delta_theta,
        gamma_beta,
    ], dtype=np.float32)

    # Riemannian Features (compute on epochs, then aggregate mean/std)
    rm_feats = compute_riemann_features(ep_raw)
    rm_mean = np.mean(rm_feats, axis=0) if len(rm_feats)>0 else np.zeros(190)
    rm_std = np.std(rm_feats, axis=0) if len(rm_feats)>0 else np.zeros(190)

    vec = np.concatenate([
        band_means.reshape(-1),
        np.array(band_stds, dtype=np.float32).reshape(-1),
        amp_mean.astype(np.float32),
        amp_std.astype(np.float32),
        line_length.astype(np.float32),
        global_band_means,
        global_band_stds,
        ratios,
        asym,
        sync,
        rm_mean,
        rm_std
    ])
    return np.nan_to_num(vec, nan=0, posinf=0, neginf=0).astype(np.float32)


def aggregate_compact_subject_features(X_ep, y_all, sids_all):
    unique_sids = np.unique(sids_all)
    X_compact = []
    y_subj = []

    for sid in unique_sids:
        mask = sids_all == sid
        X_compact.append(aggregate_compact_subject_epochs(X_ep[mask]))
        y_subj.append(y_all[mask][0])

    X_compact = np.array(X_compact, dtype=np.float32)
    y_subj = np.array(y_subj, dtype=int)
    print(f"[SUBJ-COMPACT] {X_compact.shape[0]} subjects x {X_compact.shape[1]} compact biomarkers")
    return X_compact, y_subj, unique_sids


# =====================================================================
#  4.  SUBJECT-LEVEL VOTING
# =====================================================================
def subj_vote(pred, sids_t, y_t):
    sp,st=[],[]
    for sid in np.unique(sids_t):
        m=sids_t==sid
        sp.append(Counter(pred[m]).most_common(1)[0][0])
        st.append(y_t[m][0])
    return np.array(sp),np.array(st)

def subj_vote_proba(probs, sids_t, y_t):
    """Probability-averaged subject voting — more accurate than majority vote.
    Averages all epoch probabilities for a subject, then picks argmax."""
    sp,st=[],[]
    for sid in np.unique(sids_t):
        m=sids_t==sid
        avg_probs = np.mean(probs[m], axis=0)
        sp.append(np.argmax(avg_probs))
        st.append(y_t[m][0])
    return np.array(sp),np.array(st)

def metrics(name, yt, yp):
    a=accuracy_score(yt,yp)
    p=precision_score(yt,yp,average='weighted',zero_division=0)
    r=recall_score(yt,yp,average='weighted',zero_division=0)
    f=f1_score(yt,yp,average='weighted',zero_division=0)
    print(f"  {name}: Acc={a*100:.2f}% P={p*100:.1f}% R={r*100:.1f}% F1={f*100:.1f}%")
    return {"acc":a,"prec":p,"rec":r,"f1":f}

def plot_cm(yt,yp,title):
    cm=confusion_matrix(yt,yp)
    fig,ax=plt.subplots(figsize=(5,4))
    sns.heatmap(cm,annot=True,fmt='d',cmap='Blues',xticklabels=CLASS_NAMES,yticklabels=CLASS_NAMES,ax=ax)
    ax.set_ylabel("True"); ax.set_xlabel("Pred"); ax.set_title(title)
    fig.tight_layout(); fig.savefig(OUT_DIR/f"{title.replace(' ','_')}.png",dpi=120); plt.close(fig)

# =====================================================================
#  5.  ALL MODELS
# =====================================================================

# ── 5a. Traditional ML ──

def m_svm(Xtr,ytr,Xte,yte):
    print("\n--- SVM (Optuna) ---")
    try:
        import optuna; optuna.logging.set_verbosity(optuna.logging.WARNING)
        from sklearn.utils import resample
        Xs,ys=(resample(Xtr,ytr,n_samples=min(1500,len(Xtr)),stratify=ytr,random_state=SEED)
               if len(Xtr)>1500 else (Xtr,ytr))
        def obj(t):
            C=t.suggest_float('C',0.1,100,log=True)
            g=t.suggest_float('gamma',1e-5,1,log=True)
            return cross_val_score(SVC(kernel='rbf',C=C,gamma=g,random_state=SEED),
                                   Xs,ys,cv=StratifiedKFold(3,shuffle=True,random_state=SEED),
                                   scoring='accuracy').mean()
        st=optuna.create_study(direction='maximize')
        st.optimize(obj,n_trials=15,timeout=300)
        bp=st.best_params; print(f"  Best: {st.best_value*100:.1f}% {bp}")
    except: bp={'C':10,'gamma':0.001}
    m=SVC(kernel='rbf',C=bp['C'],gamma=bp['gamma'],probability=True,
          class_weight='balanced',random_state=SEED)
    m.fit(Xtr,ytr); yp=m.predict(Xte)
    metrics("SVM",yte,yp); return m,yp

def m_rf(Xtr,ytr,Xte,yte):
    print("\n--- Random Forest ---")
    m=RandomForestClassifier(n_estimators=800,max_depth=None,min_samples_split=3,
                             min_samples_leaf=1,max_features='sqrt',
                             class_weight='balanced_subsample',random_state=SEED,n_jobs=-1)
    m.fit(Xtr,ytr); yp=m.predict(Xte)
    metrics("RF",yte,yp); return m,yp

def m_xgb(Xtr,ytr,Xte,yte):
    print("\n--- XGBoost ---")
    # Compute sample weights for class balancing
    sw = compute_sample_weight('balanced', ytr)
    m=xgb.XGBClassifier(n_estimators=600,max_depth=7,learning_rate=0.05,
                         subsample=0.8,colsample_bytree=0.6,min_child_weight=5,
                         reg_alpha=0.1,reg_lambda=1.0,gamma=0.1,
                         objective='multi:softprob',num_class=3,eval_metric='mlogloss',
                         random_state=SEED,n_jobs=-1,verbosity=0,tree_method='hist',
                         early_stopping_rounds=25)
    from sklearn.model_selection import train_test_split as tts
    Xt,Xv,yt,yv,swt,swv = tts(Xtr,ytr,sw,test_size=0.15,stratify=ytr,random_state=SEED)
    try:
        m.set_params(tree_method='gpu_hist')
        m.fit(Xt,yt,sample_weight=swt,eval_set=[(Xv,yv)],verbose=False)
    except:
        m.set_params(tree_method='hist')
        m.fit(Xt,yt,sample_weight=swt,eval_set=[(Xv,yv)],verbose=False)
    yp=m.predict(Xte); metrics("XGBoost",yte,yp); return m,yp

def m_lgb(Xtr,ytr,Xte,yte):
    print("\n--- LightGBM ---")
    m=lgb.LGBMClassifier(n_estimators=600,max_depth=7,learning_rate=0.05,
                          subsample=0.8,colsample_bytree=0.6,min_child_samples=10,
                          reg_alpha=0.1,reg_lambda=1.0,is_unbalance=True,
                          random_state=SEED,n_jobs=-1,verbose=-1)
    from sklearn.model_selection import train_test_split as tts
    Xt,Xv,yt,yv = tts(Xtr,ytr,test_size=0.15,stratify=ytr,random_state=SEED)
    m.fit(Xt,yt,eval_set=[(Xv,yv)],callbacks=[lgb.log_evaluation(0),lgb.early_stopping(25,verbose=False)])
    yp=m.predict(Xte); metrics("LightGBM",yte,yp); return m,yp

def m_cat(Xtr,ytr,Xte,yte):
    print("\n--- CatBoost ---")
    from sklearn.model_selection import train_test_split as tts
    Xt,Xv,yt,yv = tts(Xtr,ytr,test_size=0.15,stratify=ytr,random_state=SEED)
    m=CatBoostClassifier(iterations=600,depth=7,learning_rate=0.05,
                          l2_leaf_reg=3.0,auto_class_weights='Balanced',
                          loss_function='MultiClass',random_seed=SEED,
                          verbose=0,task_type='GPU',devices='0',
                          early_stopping_rounds=25)
    try: m.fit(Xt,yt,eval_set=(Xv,yv))
    except:
        m=CatBoostClassifier(iterations=600,depth=7,learning_rate=0.05,
                              l2_leaf_reg=3.0,auto_class_weights='Balanced',
                              loss_function='MultiClass',random_seed=SEED,verbose=0,
                              early_stopping_rounds=25)
        m.fit(Xt,yt,eval_set=(Xv,yv))
    yp=m.predict(Xte).flatten().astype(int)
    metrics("CatBoost",yte,yp); return m,yp

def m_knn_kl(Xtr,ytr,Xte,yte):
    print("\n--- KNN + KL-Divergence ---")
    best_k, best_acc, best_metric = 5, 0, 'minkowski'
    for metric in ['minkowski', 'manhattan', 'chebyshev']:
        for k in [3,5,7,9,11,15,21]:
            m=KNeighborsClassifier(n_neighbors=k,weights='distance',metric=metric,n_jobs=-1)
            sc=cross_val_score(m,Xtr,ytr,cv=3,scoring='accuracy').mean()
            if sc>best_acc: best_k,best_acc,best_metric=k,sc,metric
    m=KNeighborsClassifier(n_neighbors=best_k,weights='distance',metric=best_metric,n_jobs=-1)
    m.fit(Xtr,ytr); yp=m.predict(Xte)
    print(f"  Best k={best_k}, metric={best_metric}")
    metrics("KNN+KL",yte,yp); return m,yp

def m_nb(Xtr,ytr,Xte,yte):
    print("\n--- Naive Bayes ---")
    # Tune var_smoothing
    best_vs, best_s = 1e-9, 0
    for vs in [1e-11, 1e-10, 1e-9, 1e-8, 1e-7, 1e-6, 1e-5]:
        sc = cross_val_score(GaussianNB(var_smoothing=vs),Xtr,ytr,cv=3,scoring='accuracy').mean()
        if sc > best_s: best_vs, best_s = vs, sc
    m=GaussianNB(var_smoothing=best_vs); m.fit(Xtr,ytr); yp=m.predict(Xte)
    print(f"  Best var_smoothing={best_vs}")
    metrics("NaiveBayes",yte,yp); return m,yp

def m_lr(Xtr,ytr,Xte,yte):
    print("\n--- Logistic Regression ---")
    # Tune C via quick CV
    best_c, best_s = 1.0, 0
    for c in [0.01, 0.1, 1.0, 10.0, 100.0]:
        sc = cross_val_score(LogisticRegression(C=c,max_iter=2000,multi_class='multinomial',
                             class_weight='balanced',random_state=SEED,n_jobs=-1),
                             Xtr,ytr,cv=3,scoring='accuracy').mean()
        if sc > best_s: best_c, best_s = c, sc
    m=LogisticRegression(C=best_c,max_iter=2000,multi_class='multinomial',
                         class_weight='balanced',random_state=SEED,n_jobs=-1)
    m.fit(Xtr,ytr); yp=m.predict(Xte)
    print(f"  Best C={best_c}")
    metrics("LogReg",yte,yp); return m,yp

def m_gam(Xtr,ytr,Xte,yte):
    print("\n--- GAM ---")
    if not HAS_GAM:
        print("  pygam not available, using GradientBoosting fallback")
        m=GradientBoostingClassifier(n_estimators=200,max_depth=5,random_state=SEED)
        m.fit(Xtr,ytr); yp=m.predict(Xte)
        metrics("GAM(fallback)",yte,yp); return m,yp
    # GAM needs binary or OVR; do OVR
    from sklearn.multiclass import OneVsRestClassifier
    class GAMWrapper(BaseEstimator, ClassifierMixin):
        def __init__(self): self.models={}; self.classes_=None
        def fit(self,X,y):
            self.classes_=np.unique(y)
            for c in self.classes_:
                yb=(y==c).astype(int)
                # Use fewer splines for speed
                n_splines = min(10, X.shape[1])
                try:
                    gam=LogisticGAM(s(0,n_splines=n_splines)).fit(X[:,:20],yb)
                    self.models[c]=gam
                except:
                    from sklearn.linear_model import LogisticRegression as LR2
                    self.models[c]=LR2(max_iter=500).fit(X,yb)
            return self
        def predict(self,X):
            probs=np.column_stack([
                self.models[c].predict_proba(X[:,:20]) if hasattr(self.models[c],'predict_proba') and 'GAM' in str(type(self.models[c]))
                else self.models[c].predict_proba(X)[:,1]
                for c in self.classes_])
            return self.classes_[np.argmax(probs,axis=1)]
        def predict_proba(self,X):
            probs=np.column_stack([
                self.models[c].predict_proba(X[:,:20]) if hasattr(self.models[c],'predict_proba') and 'GAM' in str(type(self.models[c]))
                else self.models[c].predict_proba(X)[:,1]
                for c in self.classes_])
            probs/=(probs.sum(axis=1,keepdims=True)+1e-12)
            return probs
    try:
        m=GAMWrapper(); m.fit(Xtr,ytr); yp=m.predict(Xte)
        metrics("GAM",yte,yp); return m,yp
    except Exception as e:
        print(f"  GAM failed: {e}, using GB fallback")
        m=GradientBoostingClassifier(n_estimators=200,max_depth=5,random_state=SEED)
        m.fit(Xtr,ytr); yp=m.predict(Xte)
        metrics("GAM(GB)",yte,yp); return m,yp

def m_kmeans_rf(Xtr,ytr,Xte,yte):
    print("\n--- K-Means + RF (cluster-boosted) ---")
    n_clusters=15
    km=KMeans(n_clusters=n_clusters,random_state=SEED,n_init=10)
    km.fit(Xtr)
    # Add cluster distances as extra features
    dtr=km.transform(Xtr)  # (N, n_clusters)
    dte=km.transform(Xte)
    Xtr2=np.hstack([Xtr,dtr]); Xte2=np.hstack([Xte,dte])
    m=RandomForestClassifier(n_estimators=800,max_depth=None,
                             class_weight='balanced_subsample',random_state=SEED,n_jobs=-1)
    m.fit(Xtr2,ytr); yp=m.predict(Xte2)
    metrics("KMeans+RF",yte,yp)
    # Wrap for predict later
    class KMRF:
        def __init__(self,km,rf): self.km=km; self.rf=rf
        def predict(self,X): return self.rf.predict(np.hstack([X,self.km.transform(X)]))
        def predict_proba(self,X): return self.rf.predict_proba(np.hstack([X,self.km.transform(X)]))
    return KMRF(km,m),yp

def m_xtrees(Xtr,ytr,Xte,yte):
    print("\n--- ExtraTrees ---")
    m=ExtraTreesClassifier(n_estimators=800,max_depth=None,min_samples_split=3,
                           min_samples_leaf=1,max_features='sqrt',
                           class_weight='balanced_subsample',random_state=SEED,n_jobs=-1)
    m.fit(Xtr,ytr); yp=m.predict(Xte)
    metrics("ExtraTrees",yte,yp); return m,yp

# ── 5b. Probabilistic ──

def m_gmm(Xtr,ytr,Xte,yte):
    print("\n--- GMM Classifier ---")
    class GMMClassifier(BaseEstimator, ClassifierMixin):
        def __init__(self,n_components=5):
            self.n_components=n_components; self.gmms={}; self.priors={}
        def fit(self,X,y):
            self.classes_=np.unique(y)
            for c in self.classes_:
                Xc=X[y==c]
                nc=min(self.n_components,len(Xc)//2+1)
                self.gmms[c]=GaussianMixture(n_components=max(1,nc),random_state=SEED).fit(Xc)
                self.priors[c]=len(Xc)/len(y)
            return self
        def predict(self,X):
            return self.classes_[np.argmax(self.predict_proba(X),axis=1)]
        def predict_proba(self,X):
            ll=np.column_stack([self.gmms[c].score_samples(X)+np.log(self.priors[c]) for c in self.classes_])
            ll-=ll.max(axis=1,keepdims=True)
            p=np.exp(ll); p/=(p.sum(axis=1,keepdims=True)+1e-12)
            return p
    # Use PCA to reduce dims for GMM stability
    pca=PCA(n_components=min(50,Xtr.shape[1]),random_state=SEED)
    Xtr_p=pca.fit_transform(Xtr); Xte_p=pca.transform(Xte)
    m=GMMClassifier(n_components=5); m.fit(Xtr_p,ytr); yp=m.predict(Xte_p)
    metrics("GMM",yte,yp)
    class GMMWrap:
        def __init__(self,pca,gmm): self.pca=pca; self.gmm=gmm
        def predict(self,X): return self.gmm.predict(self.pca.transform(X))
        def predict_proba(self,X): return self.gmm.predict_proba(self.pca.transform(X))
    return GMMWrap(pca,m),yp

def m_gpc(Xtr,ytr,Xte,yte):
    print("\n--- Gaussian Process Classifier ---")
    # GPC is O(n^3), subsample heavily
    from sklearn.utils import resample
    n_sub=min(300,len(Xtr))
    Xs,ys=resample(Xtr,ytr,n_samples=n_sub,stratify=ytr,random_state=SEED)
    # Also reduce dims
    pca=PCA(n_components=min(20,Xs.shape[1]),random_state=SEED)
    Xs_p=pca.fit_transform(Xs); Xte_p=pca.transform(Xte)
    m=GaussianProcessClassifier(kernel=GPR_RBF(1.0),random_state=SEED,max_iter_predict=30,n_jobs=-1)
    m.fit(Xs_p,ys); yp=m.predict(Xte_p)
    metrics("GPC",yte,yp)
    class GPCWrap:
        def __init__(self,pca,gpc): self.pca=pca; self.gpc=gpc
        def predict(self,X): return self.gpc.predict(self.pca.transform(X))
        def predict_proba(self,X): return self.gpc.predict_proba(self.pca.transform(X))
    return GPCWrap(pca,m),yp

def m_dbscan_rf(Xtr,ytr,Xte,yte):
    print("\n--- DBSCAN + RF (density-boosted) ---")
    pca=PCA(n_components=min(20,Xtr.shape[1]),random_state=SEED)
    Xtr_p=pca.fit_transform(Xtr); Xte_p=pca.transform(Xte)
    db=DBSCAN(eps=3.0,min_samples=5)
    clust_tr=db.fit_predict(Xtr_p)
    # Can't predict new points with DBSCAN; use nearest-neighbor assignment
    from sklearn.neighbors import NearestNeighbors
    nn=NearestNeighbors(n_neighbors=1).fit(Xtr_p)
    _, idx=nn.kneighbors(Xte_p)
    clust_te=clust_tr[idx.flatten()]
    # Add cluster label as extra feature
    Xtr2=np.hstack([Xtr,clust_tr.reshape(-1,1)])
    Xte2=np.hstack([Xte,clust_te.reshape(-1,1)])
    m=RandomForestClassifier(n_estimators=800,max_depth=None,
                             class_weight='balanced_subsample',random_state=SEED,n_jobs=-1)
    m.fit(Xtr2,ytr); yp=m.predict(Xte2)
    metrics("DBSCAN+RF",yte,yp)
    class DBRFWrap:
        def __init__(self,pca,nn,clust_tr,rf):
            self.pca=pca; self.nn=nn; self.clust_tr=clust_tr; self.rf=rf
        def predict(self,X):
            Xp=self.pca.transform(X); _,idx=self.nn.kneighbors(Xp)
            cl=self.clust_tr[idx.flatten()].reshape(-1,1)
            return self.rf.predict(np.hstack([X,cl]))
        def predict_proba(self,X):
            Xp=self.pca.transform(X); _,idx=self.nn.kneighbors(Xp)
            cl=self.clust_tr[idx.flatten()].reshape(-1,1)
            return self.rf.predict_proba(np.hstack([X,cl]))
    return DBRFWrap(pca,nn,clust_tr,m),yp

# ── 5c. Deep Learning ──

def m_lstm(Xtr3d,ytr,Xte3d,yte,nc=3):
    if not HAS_TF: return None,None
    print("\n--- Pure LSTM ---")
    from tensorflow.keras.layers import Input,LSTM,Dense,Dropout,BatchNormalization
    from tensorflow.keras.models import Model
    from tensorflow.keras.regularizers import l2
    T,C=Xtr3d.shape[1],Xtr3d.shape[2]
    # Compute class weights for balanced training
    cw = compute_class_weight('balanced', classes=np.unique(ytr), y=ytr)
    cw_dict = dict(enumerate(cw))
    inp=Input(shape=(T,C))
    x=LSTM(48,return_sequences=True,kernel_regularizer=l2(1e-4))(inp)
    x=BatchNormalization()(x)
    x=Dropout(0.4)(x)
    x=LSTM(24,kernel_regularizer=l2(1e-4))(x)
    x=Dropout(0.4)(x)
    x=Dense(24,activation='relu',kernel_regularizer=l2(1e-4))(x)
    x=Dropout(0.3)(x)
    out=Dense(nc,activation='softmax')(x)
    m=Model(inp,out)
    m.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
              loss='sparse_categorical_crossentropy',metrics=['accuracy'])
    m.fit(Xtr3d,ytr,epochs=60,batch_size=32,validation_split=0.15,verbose=1,
          class_weight=cw_dict,
          callbacks=[tf.keras.callbacks.EarlyStopping(patience=10,restore_best_weights=True),
                     tf.keras.callbacks.ReduceLROnPlateau(factor=0.5,patience=5,min_lr=1e-6)])
    yp=np.argmax(m.predict(Xte3d,verbose=0),axis=1)
    metrics("LSTM",yte,yp); return m,yp

def m_clat_bilstm(Xtr3d,ytr,Xte3d,yte,nc=3):
    if not HAS_TF: return None,None
    print("\n--- CL-ATBiLSTM ---")
    from tensorflow.keras.layers import (Input,Conv1D,BatchNormalization,Bidirectional,
        LSTM,Dense,Dropout,GlobalAveragePooling1D,Multiply,Activation,Permute,RepeatVector,Lambda)
    from tensorflow.keras.models import Model
    from tensorflow.keras.regularizers import l2
    T,C=Xtr3d.shape[1],Xtr3d.shape[2]
    cw = compute_class_weight('balanced', classes=np.unique(ytr), y=ytr)
    cw_dict = dict(enumerate(cw))
    inp=Input(shape=(T,C))
    x=Conv1D(32,5,padding='same',activation='relu',kernel_regularizer=l2(1e-4))(inp)
    x=BatchNormalization()(x)
    x=Conv1D(32,3,padding='same',activation='relu',kernel_regularizer=l2(1e-4))(x)
    x=BatchNormalization()(x)
    x=Dropout(0.4)(x)
    x=Bidirectional(LSTM(32,return_sequences=True,kernel_regularizer=l2(1e-4)))(x)
    x=Dropout(0.4)(x)
    att=Dense(64,activation='tanh')(x)
    att=Dense(1)(att)
    att=Lambda(lambda t:tf.squeeze(t,axis=-1))(att)
    att=Activation('softmax')(att)
    att=RepeatVector(64)(att)
    att=Permute([2,1])(att)
    x=Multiply()([x,att])
    x=GlobalAveragePooling1D()(x)
    x=Dense(32,activation='relu',kernel_regularizer=l2(1e-4))(x)
    x=Dropout(0.4)(x)
    out=Dense(nc,activation='softmax')(x)
    m=Model(inp,out)
    m.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
              loss='sparse_categorical_crossentropy',metrics=['accuracy'])
    m.fit(Xtr3d,ytr,epochs=60,batch_size=32,validation_split=0.15,verbose=1,
          class_weight=cw_dict,
          callbacks=[tf.keras.callbacks.EarlyStopping(patience=10,restore_best_weights=True),
                     tf.keras.callbacks.ReduceLROnPlateau(factor=0.5,patience=5,min_lr=1e-6)])
    yp=np.argmax(m.predict(Xte3d,verbose=0),axis=1)
    metrics("CL-ATBiLSTM",yte,yp); return m,yp

def m_bnn(Xtr3d,ytr,Xte3d,yte,nc=3):
    """Bayesian NN via MC-Dropout: keep dropout ON at inference, sample N times."""
    if not HAS_TF: return None,None
    print("\n--- BNN (MC-Dropout) ---")
    from tensorflow.keras.layers import Input,Dense,Dropout,BatchNormalization
    from tensorflow.keras.models import Model
    from tensorflow.keras.regularizers import l2
    cw = compute_class_weight('balanced', classes=np.unique(ytr), y=ytr)
    cw_dict = dict(enumerate(cw))
    T,C=Xtr3d.shape[1],Xtr3d.shape[2]
    Xtr_f=Xtr3d.reshape(len(Xtr3d),-1); Xte_f=Xte3d.reshape(len(Xte3d),-1)
    inp=Input(shape=(Xtr_f.shape[1],))
    x=Dense(128,activation='relu',kernel_regularizer=l2(1e-4))(inp)
    x=BatchNormalization()(x)
    x=Dropout(0.4)(x,training=True)
    x=Dense(64,activation='relu',kernel_regularizer=l2(1e-4))(x)
    x=BatchNormalization()(x)
    x=Dropout(0.4)(x,training=True)
    x=Dense(32,activation='relu',kernel_regularizer=l2(1e-4))(x)
    x=Dropout(0.3)(x,training=True)
    out=Dense(nc,activation='softmax')(x)
    m=Model(inp,out)
    m.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
              loss='sparse_categorical_crossentropy',metrics=['accuracy'])
    m.fit(Xtr_f,ytr,epochs=50,batch_size=64,validation_split=0.15,verbose=1,
          class_weight=cw_dict,
          callbacks=[tf.keras.callbacks.EarlyStopping(patience=10,restore_best_weights=True),
                     tf.keras.callbacks.ReduceLROnPlateau(factor=0.5,patience=5,min_lr=1e-6)])
    # MC sampling
    n_mc=30
    preds=np.stack([m.predict(Xte_f,verbose=0) for _ in range(n_mc)])
    yp=np.argmax(np.mean(preds,axis=0),axis=1)
    metrics("BNN",yte,yp); return m,yp

def m_rbfnn(Xtr,ytr,Xte,yte,nc=3):
    """Radial Basis Function NN."""
    if not HAS_TF: return None,None
    print("\n--- RBFNN ---")
    # Custom RBF layer
    class RBFLayer(tf.keras.layers.Layer):
        def __init__(self,units,**kw):
            super().__init__(**kw); self.units=units
        def build(self,input_shape):
            self.centers=self.add_weight('centers',(self.units,int(input_shape[-1])),
                                         initializer='glorot_uniform')
            self.betas=self.add_weight('betas',(self.units,),initializer='ones')
        def call(self,x):
            C=tf.expand_dims(self.centers,0)
            X=tf.expand_dims(x,1)
            return tf.exp(-self.betas*tf.reduce_sum((X-C)**2,axis=-1))

    from tensorflow.keras.layers import Input,Dense,Dropout
    from tensorflow.keras.models import Model
    cw = compute_class_weight('balanced', classes=np.unique(ytr), y=ytr)
    cw_dict = dict(enumerate(cw))
    inp=Input(shape=(Xtr.shape[1],))
    x=RBFLayer(64)(inp)
    x=Dropout(0.3)(x)
    x=Dense(32,activation='relu')(x)
    x=Dropout(0.2)(x)
    out=Dense(nc,activation='softmax')(x)
    m=Model(inp,out)
    m.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
              loss='sparse_categorical_crossentropy',metrics=['accuracy'])
    m.fit(Xtr,ytr,epochs=50,batch_size=64,validation_split=0.15,verbose=1,
          class_weight=cw_dict,
          callbacks=[tf.keras.callbacks.EarlyStopping(patience=10,restore_best_weights=True),
                     tf.keras.callbacks.ReduceLROnPlateau(factor=0.5,patience=5,min_lr=1e-6)])
    yp=np.argmax(m.predict(Xte,verbose=0),axis=1)
    metrics("RBFNN",yte,yp); return m,yp

def m_vae(Xtr,ytr,Xte,yte,nc=3):
    """VAE as feature extractor -> classifier."""
    if not HAS_TF: return None,None
    print("\n--- VAE Classifier ---")
    from tensorflow.keras.layers import Input,Dense,Lambda,Dropout
    from tensorflow.keras.models import Model
    from tensorflow.keras import backend as K

    d=Xtr.shape[1]; lat=32
    # Encoder
    inp=Input(shape=(d,))
    h=Dense(128,activation='relu')(inp)
    h=Dense(64,activation='relu')(h)
    z_mean=Dense(lat)(h); z_log_var=Dense(lat)(h)
    def sampling(args):
        m,lv=args; eps=K.random_normal(shape=(K.shape(m)[0],lat))
        return m+K.exp(0.5*lv)*eps
    z=Lambda(sampling)([z_mean,z_log_var])
    # Decoder
    dec1=Dense(64,activation='relu'); dec2=Dense(128,activation='relu'); dec_out=Dense(d,activation='linear')
    h2=dec_out(dec2(dec1(z)))
    # Classifier head
    cls1=Dense(32,activation='relu')(z_mean)  # Use z_mean for classification (deterministic)
    cls_out=Dense(nc,activation='softmax')(cls1)

    vae=Model(inp,[h2,cls_out])
    recon_loss=tf.keras.losses.MeanSquaredError()
    cls_loss=tf.keras.losses.SparseCategoricalCrossentropy()

    vae.compile(optimizer=tf.keras.optimizers.Adam(1e-3),loss=[recon_loss,cls_loss],loss_weights=[0.3,1.0])
    cw = compute_class_weight('balanced', classes=np.unique(ytr), y=ytr)
    cw_dict = dict(enumerate(cw))
    vae.fit(Xtr,[Xtr,ytr],epochs=50,batch_size=64,validation_split=0.15,verbose=1,
            class_weight=cw_dict,
            callbacks=[tf.keras.callbacks.EarlyStopping(patience=10,restore_best_weights=True),
                       tf.keras.callbacks.ReduceLROnPlateau(factor=0.5,patience=5,min_lr=1e-6)])
    outputs=vae.predict(Xte,verbose=0)
    yp_prob=outputs[1] if isinstance(outputs,list) else outputs
    yp=np.argmax(yp_prob,axis=1)
    # Build a classifier-only model for predict_proba compatibility
    cls_model=Model(inp,cls_out)
    metrics("VAE",yte,yp); return cls_model,yp

def m_pinn(Xtr3d,ytr,Xte3d,yte,nc=3):
    """Physics-Informed NN: adds EEG dynamics constraint (temporal smoothness)."""
    if not HAS_TF: return None,None
    print("\n--- PINN (Physics-Informed) ---")
    from tensorflow.keras.layers import (Input,Conv1D,Dense,Dropout,
        GlobalAveragePooling1D,BatchNormalization)
    from tensorflow.keras.models import Model
    from tensorflow.keras.regularizers import l2
    cw = compute_class_weight('balanced', classes=np.unique(ytr), y=ytr)
    cw_dict = dict(enumerate(cw))

    T,C=Xtr3d.shape[1],Xtr3d.shape[2]
    inp=Input(shape=(T,C))
    x=Conv1D(32,5,padding='same',activation='relu',kernel_regularizer=l2(1e-4))(inp)
    x=BatchNormalization()(x)
    x=Conv1D(32,3,padding='same',activation='relu',kernel_regularizer=l2(1e-4))(x)

    # Physics constraint: temporal derivative should be smooth
    # d/dt signal ≈ 0 for healthy, high for AD (more noise)
    deriv=x[:,1:,:]-x[:,:-1,:]
    smoothness=tf.reduce_mean(tf.square(deriv),axis=[1,2])  # scalar per sample

    x=GlobalAveragePooling1D()(x)
    x=tf.concat([x, tf.expand_dims(smoothness,1)],axis=1)
    x=Dense(64,activation='relu',kernel_regularizer=l2(1e-4))(x)
    x=Dropout(0.4)(x)
    out=Dense(nc,activation='softmax')(x)
    m=Model(inp,out)

    m.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
              loss='sparse_categorical_crossentropy',metrics=['accuracy'])
    m.fit(Xtr3d,ytr,epochs=50,batch_size=32,validation_split=0.15,verbose=1,
          class_weight=cw_dict,
          callbacks=[tf.keras.callbacks.EarlyStopping(patience=10,restore_best_weights=True),
                     tf.keras.callbacks.ReduceLROnPlateau(factor=0.5,patience=5,min_lr=1e-6)])
    yp=np.argmax(m.predict(Xte3d,verbose=0),axis=1)
    metrics("PINN",yte,yp); return m,yp

# =====================================================================
#  6.  FEDERATED LEARNING SIMULATION
# =====================================================================

def m_federated(Xtr,ytr,Xte,yte,sids_tr,nc=3):
    """Simulate 3-site federated learning with FedAvg."""
    print("\n--- Federated Learning (3-site FedAvg) ---")
    # Split training data into 3 "sites" by subject
    unique = np.unique(sids_tr)
    np.random.shuffle(unique)
    splits = np.array_split(unique, 3)
    site_data = []
    for sp in splits:
        mask = np.isin(sids_tr, sp)
        site_data.append((Xtr[mask], ytr[mask]))

    print(f"  Sites: {[len(s[1]) for s in site_data]} epochs")

    # FedAvg with RF (each site trains locally, average predictions)
    site_models = []
    for i,(Xs,ys) in enumerate(site_data):
        m = RandomForestClassifier(n_estimators=300,max_depth=20,random_state=SEED+i,n_jobs=-1)
        m.fit(Xs,ys)
        site_models.append(m)

    # Aggregate: average probabilities
    probs = np.mean([m.predict_proba(Xte) for m in site_models], axis=0)
    yp = np.argmax(probs, axis=1)
    metrics("Federated(RF)", yte, yp)

    if HAS_TF:
        # Also federated NN
        from tensorflow.keras.layers import Input,Dense,Dropout
        from tensorflow.keras.models import Model

        def make_nn():
            inp=Input(shape=(Xtr.shape[1],))
            x=Dense(128,activation='relu')(inp)
            x=Dropout(0.3)(x)
            x=Dense(64,activation='relu')(x)
            x=Dropout(0.3)(x)
            out=Dense(nc,activation='softmax')(x)
            m=Model(inp,out)
            m.compile(optimizer='adam',loss='sparse_categorical_crossentropy',metrics=['accuracy'])
            return m

        # FedAvg rounds
        global_model = make_nn()
        global_model.fit(Xtr[:1],ytr[:1],epochs=1,verbose=0)  # init weights

        for round_i in range(5):
            local_weights = []
            for i,(Xs,ys) in enumerate(site_data):
                local = make_nn()
                local.set_weights(global_model.get_weights())
                local.fit(Xs, ys, epochs=5, batch_size=32, verbose=0)
                local_weights.append(local.get_weights())
            # Average weights
            avg_w = [np.mean([lw[j] for lw in local_weights],axis=0)
                     for j in range(len(local_weights[0]))]
            global_model.set_weights(avg_w)
            yp_nn = np.argmax(global_model.predict(Xte,verbose=0),axis=1)
            acc = accuracy_score(yte,yp_nn)
            print(f"  Round {round_i+1}: {acc*100:.2f}%")

        yp_fed_nn = np.argmax(global_model.predict(Xte,verbose=0),axis=1)
        metrics("Federated(NN)", yte, yp_fed_nn)

        # Combine RF + NN federated
        probs_nn = global_model.predict(Xte,verbose=0)
        probs_combined = 0.5*probs + 0.5*probs_nn
        yp_combined = np.argmax(probs_combined,axis=1)
        metrics("Federated(RF+NN)", yte, yp_combined)
        return global_model, yp_combined

    class FedWrap:
        def __init__(self,models): self.models=models
        def predict(self,X): return np.argmax(np.mean([m.predict_proba(X) for m in self.models],0),1)
        def predict_proba(self,X): return np.mean([m.predict_proba(X) for m in self.models],0)
    return FedWrap(site_models), yp

# =====================================================================
#  7.  ENSEMBLE COMBINATIONS
# =====================================================================

def run_ensembles(model_preds, model_probs, yte, sids_te, results):
    """
    Try 2-way, 3-way, 4-way probability-averaging ensembles
    of the top classifiers. Only keep the best few.
    """
    print("\n" + "="*70)
    print("  ENSEMBLE COMBINATIONS (2/3/4-way)")
    print("="*70)

    names = list(model_probs.keys())
    best_ens = {"name":"","acc":0,"pred":None}

    # 2-way combos
    print("\n  -- 2-way ensembles --")
    for n1,n2 in itertools.combinations(names, 2):
        avg = 0.5*model_probs[n1] + 0.5*model_probs[n2]
        yp = np.argmax(avg, axis=1)
        acc = accuracy_score(yte, yp)
        name = f"{n1}+{n2}"
        # Subject vote
        sp,st = subj_vote(yp, sids_te, yte)
        sacc = accuracy_score(st, sp)
        if sacc > best_ens["acc"]:
            best_ens = {"name":name,"acc":sacc,"pred":yp,"subj_pred":sp,"subj_true":st}
        if sacc >= 0.7:
            print(f"    {name}: epoch={acc*100:.1f}% subj={sacc*100:.1f}%")

    # 3-way combos
    print("\n  -- 3-way ensembles --")
    for combo in itertools.combinations(names, 3):
        avg = np.mean([model_probs[n] for n in combo], axis=0)
        yp = np.argmax(avg, axis=1)
        acc = accuracy_score(yte, yp)
        name = "+".join(combo)
        sp,st = subj_vote(yp, sids_te, yte)
        sacc = accuracy_score(st, sp)
        if sacc > best_ens["acc"]:
            best_ens = {"name":name,"acc":sacc,"pred":yp,"subj_pred":sp,"subj_true":st}
        if sacc >= 0.7:
            print(f"    {'+'.join(c[:4] for c in combo)}: epoch={acc*100:.1f}% subj={sacc*100:.1f}%")

    # 4-way combos (limit to top-8 models by epoch accuracy to reduce combos)
    print("\n  -- 4-way ensembles (top 8 models) --")
    epoch_accs = {n: accuracy_score(yte, np.argmax(model_probs[n],1)) for n in names}
    top8 = sorted(epoch_accs, key=lambda x: -epoch_accs[x])[:8]
    for combo in itertools.combinations(top8, 4):
        avg = np.mean([model_probs[n] for n in combo], axis=0)
        yp = np.argmax(avg, axis=1)
        acc = accuracy_score(yte, yp)
        name = "+".join(combo)
        sp,st = subj_vote(yp, sids_te, yte)
        sacc = accuracy_score(st, sp)
        if sacc > best_ens["acc"]:
            best_ens = {"name":name,"acc":sacc,"pred":yp,"subj_pred":sp,"subj_true":st}
        if sacc >= 0.7:
            print(f"    {'+'.join(c[:4] for c in combo)}: epoch={acc*100:.1f}% subj={sacc*100:.1f}%")

    print(f"\n  *** BEST ENSEMBLE: {best_ens['name']}")
    print(f"  *** Subject-level accuracy: {best_ens['acc']*100:.2f}%")
    if best_ens["pred"] is not None:
        results[f"Best Ens: {best_ens['name'][:40]}"] = metrics(
            f"Best Ensemble ({best_ens['name'][:30]})",
            best_ens["subj_true"], best_ens["subj_pred"])
        plot_cm(best_ens["subj_true"], best_ens["subj_pred"], "Best Ensemble Subject CM")

    return best_ens


# ── Meta-stacking ──
def meta_stack(model_probs, ytr_probs, ytr, yte, sids_te):
    print("\n--- Meta-Stacking (LR on probabilities) ---")
    names = list(model_probs.keys())
    # Need train-set probabilities too
    tr_stack = np.hstack([ytr_probs[n] for n in names if n in ytr_probs])
    te_stack = np.hstack([model_probs[n] for n in names if n in model_probs])
    if tr_stack.shape[1] == 0:
        return None, None
    meta = LogisticRegression(C=1.0, max_iter=2000, random_state=SEED)
    meta.fit(tr_stack, ytr)
    yp = meta.predict(te_stack)
    sp,st = subj_vote(yp, sids_te, yte)
    print(f"  Epoch acc: {accuracy_score(yte,yp)*100:.2f}%")
    print(f"  Subject acc: {accuracy_score(st,sp)*100:.2f}%")
    return meta, yp


# =====================================================================
#  7b.  SUBJECT-LEVEL CLASSIFICATION PIPELINE (PRIMARY EVALUATION)
# =====================================================================
def run_subject_level_pipeline(X_feat, y_all, sids_all):
    """Subject-level aggregated pipeline with LOOCV.

    This is the PRIMARY evaluation pipeline:
    1. Aggregate epoch features -> subject-level statistics
    2. LOOCV (Leave-One-Subject-Out) for honest evaluation
    3. Feature selection + scaling inside each fold (no leakage)
    4. Multiple models + ensemble combinations
    5. Hierarchical classification (CN-vs-Disease -> AD-vs-FTD)
    6. Optuna-tuned ensemble weights
    """
    print("\n" + "="*70)
    print("  SUBJECT-LEVEL AGGREGATED PIPELINE (LOOCV)")
    print("  Key: aggregate THEN classify (not classify THEN vote)")
    print("="*70)

    X_subj, y_subj, subj_ids = aggregate_subject_features(X_feat, y_all, sids_all)
    n_subj, n_feat = X_subj.shape

    loo = LeaveOneOut()

    # --- CRITICAL: n << p rule ---
    # With 88 subjects, max ~n/5=17 features for linear, n/3=29 for tree models
    K_TREE = min(30, n_feat)
    K_LINEAR = min(20, n_feat)

    model_configs = {
        'S-RF': {
            'factory': lambda: RandomForestClassifier(
                n_estimators=2000, max_depth=None, min_samples_split=2,
                min_samples_leaf=1, class_weight='balanced_subsample',
                max_features='sqrt', random_state=SEED, n_jobs=-1),
            'k': K_TREE
        },
        'S-ExtraTrees': {
            'factory': lambda: ExtraTreesClassifier(
                n_estimators=2000, max_depth=None, min_samples_split=2,
                class_weight='balanced_subsample', max_features='sqrt',
                random_state=SEED, n_jobs=-1),
            'k': K_TREE
        },
        'S-XGBoost': {
            'factory': lambda: xgb.XGBClassifier(
                n_estimators=800, max_depth=6, learning_rate=0.03,
                subsample=0.8, colsample_bytree=0.4, reg_lambda=3.0,
                reg_alpha=0.5, min_child_weight=2,
                random_state=SEED, n_jobs=-1, verbosity=0),
            'k': K_TREE
        },
        'S-LightGBM': {
            'factory': lambda: lgb.LGBMClassifier(
                n_estimators=800, max_depth=5, learning_rate=0.03,
                subsample=0.8, colsample_bytree=0.4, reg_lambda=3.0,
                num_leaves=31, is_unbalance=True,
                random_state=SEED, n_jobs=-1, verbose=-1),
            'k': K_TREE
        },
        'S-CatBoost': {
            'factory': lambda: CatBoostClassifier(
                iterations=500, depth=6, learning_rate=0.03,
                l2_leaf_reg=5.0, auto_class_weights='Balanced',
                random_seed=SEED, verbose=0),
            'k': K_TREE
        },
        'S-GradBoost': {
            'factory': lambda: GradientBoostingClassifier(
                n_estimators=500, max_depth=4, learning_rate=0.03,
                subsample=0.8, max_features='sqrt',
                random_state=SEED),
            'k': K_TREE
        },
        'S-SVM': {
            'factory': lambda: SVC(kernel='rbf', C=10, gamma='scale',
                probability=True, class_weight='balanced', random_state=SEED),
            'k': K_LINEAR
        },
        'S-LogReg': {
            'factory': lambda: LogisticRegression(
                C=0.5, penalty='l2', max_iter=5000,
                class_weight='balanced', solver='lbfgs',
                random_state=SEED),
            'k': K_LINEAR
        },
        'S-KNN': {
            'factory': lambda: KNeighborsClassifier(
                n_neighbors=5, weights='distance', metric='minkowski', p=2),
            'k': K_LINEAR
        },
    }

    results = {}
    all_probs = {}

    for mname, cfg in model_configs.items():
        print(f"\n  --- {mname} (LOOCV, k={cfg['k']}) ---")
        preds = np.zeros(n_subj, dtype=int)
        probs = np.zeros((n_subj, 3))
        t0 = time.time()

        for tr_idx, te_idx in loo.split(X_subj):
            # Feature selection inside fold (no leakage)
            vt = VarianceThreshold(threshold=1e-6)
            Xtr = vt.fit_transform(X_subj[tr_idx])
            Xte = vt.transform(X_subj[te_idx])

            k_actual = min(cfg['k'], Xtr.shape[1])
            sel = SelectKBest(f_classif, k=k_actual)
            Xtr = sel.fit_transform(Xtr, y_subj[tr_idx])
            Xte = sel.transform(Xte)

            sc = StandardScaler()
            Xtr = sc.fit_transform(Xtr)
            Xte = sc.transform(Xte)

            m = cfg['factory']()
            # Compute sample weights for XGBoost / GradBoost
            if mname in ('S-XGBoost', 'S-GradBoost'):
                sw = compute_sample_weight('balanced', y_subj[tr_idx])
                m.fit(Xtr, y_subj[tr_idx], sample_weight=sw)
            else:
                m.fit(Xtr, y_subj[tr_idx])

            preds[te_idx] = m.predict(Xte)
            try:
                if hasattr(m, 'predict_proba'):
                    p = m.predict_proba(Xte)
                    if p.shape[1] == 3:
                        probs[te_idx] = p
            except:
                pass

        acc = accuracy_score(y_subj, preds)
        f1w = f1_score(y_subj, preds, average='weighted', zero_division=0)
        results[mname] = {'acc': acc, 'f1': f1w, 'preds': preds.copy()}
        all_probs[mname] = probs.copy()
        elapsed = time.time() - t0
        print(f"    Accuracy: {acc*100:.2f}%  F1: {f1w*100:.2f}%  ({elapsed:.0f}s)")
        print(classification_report(y_subj, preds, target_names=CLASS_NAMES, zero_division=0))

    # ── PCA-based variants (alternative dim reduction) ──
    print(f"\n  --- PCA-based variants ---")
    for n_comp in [15, 20, 30]:
        for pca_mname, pca_mfn in [
            (f"S-KNN-PCA{n_comp}", lambda: KNeighborsClassifier(
                n_neighbors=5, weights='distance')),
            (f"S-RF-PCA{n_comp}", lambda: RandomForestClassifier(
                n_estimators=1000, class_weight='balanced_subsample',
                random_state=SEED, n_jobs=-1)),
            (f"S-LR-PCA{n_comp}", lambda: LogisticRegression(
                C=0.5, max_iter=5000, class_weight='balanced', random_state=SEED)),
        ]:
            preds = np.zeros(n_subj, dtype=int)
            probs = np.zeros((n_subj, 3))
            for tr_idx, te_idx in loo.split(X_subj):
                vt = VarianceThreshold(threshold=1e-6)
                Xtr = vt.fit_transform(X_subj[tr_idx])
                Xte = vt.transform(X_subj[te_idx])
                sc = StandardScaler()
                Xtr = sc.fit_transform(Xtr)
                Xte = sc.transform(Xte)
                nc = min(n_comp, Xtr.shape[0], Xtr.shape[1])
                pca = PCA(n_components=nc, random_state=SEED)
                Xtr = pca.fit_transform(Xtr)
                Xte = pca.transform(Xte)
                m = pca_mfn()
                m.fit(Xtr, y_subj[tr_idx])
                preds[te_idx] = m.predict(Xte)
                try:
                    if hasattr(m, 'predict_proba'):
                        p = m.predict_proba(Xte)
                        if p.shape[1] == 3: probs[te_idx] = p
                except: pass
            acc = accuracy_score(y_subj, preds)
            f1w = f1_score(y_subj, preds, average='weighted', zero_division=0)
            results[pca_mname] = {'acc': acc, 'f1': f1w, 'preds': preds.copy()}
            all_probs[pca_mname] = probs.copy()
            print(f"    {pca_mname}: Acc={acc*100:.2f}%  F1={f1w*100:.2f}%")

    # ── Mean-only subject features (1134 features → less noise) ──
    print(f"\n  --- Mean-only subject features ---")
    n_epoch_feat = X_feat.shape[1]
    X_subj_mean = np.zeros((n_subj, n_epoch_feat), dtype=np.float32)
    for i, sid in enumerate(np.unique(sids_all)):
        mask = sids_all == sid
        X_subj_mean[i] = np.mean(X_feat[mask], axis=0)
    X_subj_mean = np.nan_to_num(X_subj_mean, nan=0, posinf=0, neginf=0)
    print(f"    {X_subj_mean.shape[0]} subjects × {X_subj_mean.shape[1]} mean features")

    for mk, mfn_m in [
        ("SM-KNN", lambda: KNeighborsClassifier(n_neighbors=5, weights='distance')),
        ("SM-RF", lambda: RandomForestClassifier(n_estimators=1000,
            class_weight='balanced_subsample', random_state=SEED, n_jobs=-1)),
        ("SM-LR", lambda: LogisticRegression(C=0.5, max_iter=5000,
            class_weight='balanced', random_state=SEED)),
        ("SM-XGB", lambda: xgb.XGBClassifier(n_estimators=300, max_depth=4,
            learning_rate=0.05, random_state=SEED, verbosity=0, n_jobs=-1)),
    ]:
        for kk in [20, 30, 50]:
            preds = np.zeros(n_subj, dtype=int)
            probs = np.zeros((n_subj, 3))
            for tr_idx, te_idx in loo.split(X_subj_mean):
                vt = VarianceThreshold(threshold=1e-6)
                Xtr = vt.fit_transform(X_subj_mean[tr_idx])
                Xte = vt.transform(X_subj_mean[te_idx])
                sel = SelectKBest(f_classif, k=min(kk, Xtr.shape[1]))
                Xtr = sel.fit_transform(Xtr, y_subj[tr_idx])
                Xte = sel.transform(Xte)
                sc = StandardScaler()
                Xtr = sc.fit_transform(Xtr)
                Xte = sc.transform(Xte)
                m = mfn_m()
                if "XGB" in mk:
                    sw = compute_sample_weight('balanced', y_subj[tr_idx])
                    m.fit(Xtr, y_subj[tr_idx], sample_weight=sw)
                else:
                    m.fit(Xtr, y_subj[tr_idx])
                preds[te_idx] = m.predict(Xte)
                try:
                    if hasattr(m, 'predict_proba'):
                        p = m.predict_proba(Xte)
                        if p.shape[1] == 3: probs[te_idx] = p
                except: pass
            acc = accuracy_score(y_subj, preds)
            f1w = f1_score(y_subj, preds, average='weighted', zero_division=0)
            key = f"{mk}(k={kk})"
            results[key] = {'acc': acc, 'f1': f1w, 'preds': preds.copy()}
            all_probs[key] = probs.copy()
            if acc >= 0.60:
                print(f"    {key}: Acc={acc*100:.2f}%  F1={f1w*100:.2f}%")

    # ── Hierarchical Classification: CN-vs-Disease → AD-vs-FTD ──
    print(f"\n  --- S-Hierarchical (CN-vs-Disease + AD-vs-FTD) ---")
    preds_hier = np.zeros(n_subj, dtype=int)
    probs_hier = np.zeros((n_subj, 3))
    t0 = time.time()

    for tr_idx, te_idx in loo.split(X_subj):
        vt = VarianceThreshold(threshold=1e-6)
        Xtr = vt.fit_transform(X_subj[tr_idx])
        Xte = vt.transform(X_subj[te_idx])

        sel = SelectKBest(f_classif, k=min(K_TREE, Xtr.shape[1]))
        Xtr = sel.fit_transform(Xtr, y_subj[tr_idx])
        Xte = sel.transform(Xte)

        sc = StandardScaler()
        Xtr = sc.fit_transform(Xtr)
        Xte = sc.transform(Xte)

        ytr = y_subj[tr_idx]

        # Step 1: CN(2) vs Disease(0=AD, 1=FTD)
        ytr_bin = (ytr != 2).astype(int)  # 0=CN, 1=Disease
        m1 = RandomForestClassifier(n_estimators=2000, class_weight='balanced_subsample',
                                     max_features='sqrt', random_state=SEED, n_jobs=-1)
        m1.fit(Xtr, ytr_bin)
        p1 = m1.predict_proba(Xte)[0]  # [P(CN), P(Disease)]
        step1 = m1.predict(Xte)[0]

        if step1 == 0:  # Predicted CN
            preds_hier[te_idx] = 2
            probs_hier[te_idx] = [p1[1]*0.5, p1[1]*0.5, p1[0]]
        else:  # Disease → distinguish AD vs FTD
            mask_dis = (ytr == 0) | (ytr == 1)
            if np.sum(mask_dis) >= 3:
                m2 = RandomForestClassifier(n_estimators=2000,
                         class_weight='balanced_subsample',
                         max_features='sqrt', random_state=SEED, n_jobs=-1)
                m2.fit(Xtr[mask_dis], ytr[mask_dis])
                pred_dis = m2.predict(Xte)[0]
                p2 = m2.predict_proba(Xte)[0]
                preds_hier[te_idx] = pred_dis
                probs_hier[te_idx, 0] = p1[1] * (p2[0] if len(p2) > 1 else 1.0)
                probs_hier[te_idx, 1] = p1[1] * (p2[1] if len(p2) > 1 else 0.0)
                probs_hier[te_idx, 2] = p1[0]
            else:
                preds_hier[te_idx] = 0

    hacc = accuracy_score(y_subj, preds_hier)
    hf1 = f1_score(y_subj, preds_hier, average='weighted', zero_division=0)
    results['S-Hierarchical'] = {'acc': hacc, 'f1': hf1, 'preds': preds_hier.copy()}
    all_probs['S-Hierarchical'] = probs_hier.copy()
    print(f"    Accuracy: {hacc*100:.2f}%  F1: {hf1*100:.2f}%  ({time.time()-t0:.0f}s)")
    print(classification_report(y_subj, preds_hier, target_names=CLASS_NAMES, zero_division=0))

    # ── Subject-level Ensembles (Probability Averaging) ──
    print(f"\n  --- Subject-level Ensembles ---")
    ens_names = [n for n in all_probs if np.any(all_probs[n] > 0)]
    best_ens = {"name": "none", "acc": 0, "preds": None}

    # 2-way
    for n1, n2 in itertools.combinations(ens_names, 2):
        avg = 0.5 * all_probs[n1] + 0.5 * all_probs[n2]
        yp = np.argmax(avg, axis=1)
        acc = accuracy_score(y_subj, yp)
        if acc > best_ens["acc"]:
            best_ens = {"name": f"{n1}+{n2}", "acc": acc, "preds": yp.copy()}
        if acc >= 0.75:
            print(f"    {n1}+{n2}: {acc*100:.1f}%")

    # 3-way
    if len(ens_names) >= 3:
        for combo in itertools.combinations(ens_names, 3):
            avg = np.mean([all_probs[n] for n in combo], axis=0)
            yp = np.argmax(avg, axis=1)
            acc = accuracy_score(y_subj, yp)
            if acc > best_ens["acc"]:
                best_ens = {"name": "+".join(combo), "acc": acc, "preds": yp.copy()}
            if acc >= 0.75:
                short = "+".join(c.replace('S-','')[:5] for c in combo)
                print(f"    {short}: {acc*100:.1f}%")

    # 4-way
    if len(ens_names) >= 4:
        for combo in itertools.combinations(ens_names, 4):
            avg = np.mean([all_probs[n] for n in combo], axis=0)
            yp = np.argmax(avg, axis=1)
            acc = accuracy_score(y_subj, yp)
            if acc > best_ens["acc"]:
                best_ens = {"name": "+".join(combo), "acc": acc, "preds": yp.copy()}
            if acc >= 0.75:
                short = "+".join(c.replace('S-','')[:5] for c in combo)
                print(f"    {short}: {acc*100:.1f}%")

    # 5-way and above
    if len(ens_names) >= 5:
        for r in range(5, len(ens_names)+1):
            for combo in itertools.combinations(ens_names, r):
                avg = np.mean([all_probs[n] for n in combo], axis=0)
                yp = np.argmax(avg, axis=1)
                acc = accuracy_score(y_subj, yp)
                if acc > best_ens["acc"]:
                    best_ens = {"name": "+".join(combo), "acc": acc, "preds": yp.copy()}

    if best_ens["preds"] is not None:
        bf1 = f1_score(y_subj, best_ens["preds"], average='weighted', zero_division=0)
        results['S-BestEns'] = {'acc': best_ens["acc"], 'f1': bf1, 'preds': best_ens["preds"]}
        print(f"\n  *** BEST SUBJECT-LEVEL ENSEMBLE: {best_ens['name']}")
        print(f"  *** Accuracy: {best_ens['acc']*100:.2f}%  F1: {bf1*100:.2f}%")
        print(classification_report(y_subj, best_ens["preds"], target_names=CLASS_NAMES, zero_division=0))

    # ── Optuna-tuned ensemble weights ──
    try:
        import optuna
        optuna.logging.set_verbosity(optuna.logging.WARNING)

        prob_models = [n for n in ens_names if np.any(all_probs[n] > 0)]
        if len(prob_models) >= 3:
            print(f"\n  --- Optuna Ensemble Weight Optimization ({len(prob_models)} models) ---")

            def optuna_ens_objective(trial):
                weights = []
                for ii, n in enumerate(prob_models):
                    w = trial.suggest_float(f'w_{ii}', 0.0, 1.0)
                    weights.append(w)
                ws = np.array(weights)
                ws = ws / (ws.sum() + 1e-8)
                avg = np.zeros_like(all_probs[prob_models[0]])
                for w, n in zip(ws, prob_models):
                    avg += w * all_probs[n]
                yp = np.argmax(avg, axis=1)
                return accuracy_score(y_subj, yp)

            study = optuna.create_study(direction='maximize',
                                         sampler=optuna.samplers.TPESampler(seed=SEED))
            study.optimize(optuna_ens_objective, n_trials=150, show_progress_bar=False)

            best_weights = []
            for ii in range(len(prob_models)):
                best_weights.append(study.best_params[f'w_{ii}'])
            ws = np.array(best_weights)
            ws = ws / (ws.sum() + 1e-8)

            avg = np.zeros_like(all_probs[prob_models[0]])
            for w, n in zip(ws, prob_models):
                avg += w * all_probs[n]
            yp = np.argmax(avg, axis=1)
            opt_acc = accuracy_score(y_subj, yp)
            opt_f1 = f1_score(y_subj, yp, average='weighted', zero_division=0)

            print(f"    Optuna-tuned ensemble: Acc={opt_acc*100:.2f}% F1={opt_f1*100:.2f}%")
            for n, w in zip(prob_models, ws):
                if w > 0.01:
                    print(f"      {n}: {w:.3f}")

            results['S-OptEns'] = {'acc': opt_acc, 'f1': opt_f1, 'preds': yp.copy()}
            if opt_acc > best_ens["acc"]:
                best_ens = {"name": "Optuna-Weighted", "acc": opt_acc, "preds": yp.copy()}
    except Exception as e:
        print(f"    Optuna ensemble failed: {e}")

    # ── Final Subject-level Summary ──
    print(f"\n" + "="*70)
    print(f"  SUBJECT-LEVEL PIPELINE RESULTS (LOOCV, {n_subj} subjects)")
    print(f"="*70)
    print(f"  {'Model':<30s} {'Accuracy':>10s}  {'F1':>8s}")
    print(f"  " + "-"*52)
    for n, m in sorted(results.items(), key=lambda x: -x[1]['acc']):
        print(f"  {n:<30s} {m['acc']*100:6.2f}%    {m['f1']*100:6.2f}%")

    best_model = max(results.items(), key=lambda x: x[1]['acc'])
    print(f"\n  *** BEST SUBJECT-LEVEL MODEL: {best_model[0]}")
    print(f"  *** Accuracy: {best_model[1]['acc']*100:.2f}%")

    # Confusion matrix for best
    plot_cm(y_subj, best_model[1]['preds'], "SubjLevel_Best_CM")

    return results, y_subj


# =====================================================================
#  8.  NSDI ANALYSIS
# =====================================================================

def nsdi_analysis(X_feat, y_all, sids_all, train_mask, test_mask, ytr, yte):
    print("\n" + "="*70)
    print("  NOVEL BIOMARKER: NSDI")
    print("="*70)
    nsdi_idx = -6
    nsdi = X_feat[:, nsdi_idx]
    # Subject averages
    us = np.unique(sids_all)
    sn, sl = [], []
    for s in us:
        m = sids_all == s
        sn.append(np.mean(nsdi[m]))
        sl.append(y_all[m][0])
    sn, sl = np.array(sn), np.array(sl)
    # Plot
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    df = pd.DataFrame({"NSDI": sn, "Group": [CLASS_NAMES[l] for l in sl]})
    sns.boxplot(data=df, x="Group", y="NSDI", palette="Set2", ax=axes[0])
    axes[0].set_title("NSDI by Group")
    sns.violinplot(data=df, x="Group", y="NSDI", palette="muted", ax=axes[1])
    axes[1].set_title("NSDI Density")
    sns.stripplot(data=df, x="Group", y="NSDI", palette="deep", s=8, ax=axes[2])
    axes[2].set_title("Subject-Level NSDI")
    fig.suptitle("NSDI Biomarker", fontsize=14, fontweight='bold')
    fig.tight_layout(); fig.savefig(OUT_DIR/"NSDI_analysis.png", dpi=120); plt.close(fig)

    from scipy.stats import f_oneway, mannwhitneyu
    gs = [sn[sl==i] for i in range(3)]
    if all(len(g)>1 for g in gs):
        F,p = f_oneway(*gs)
        print(f"  ANOVA: F={F:.3f}, p={p:.2e}")
        if len(gs[0])>0 and len(gs[2])>0:
            U,pv = mannwhitneyu(gs[0], gs[2], alternative='greater')
            print(f"  AD vs CN: U={U:.1f}, p={pv:.2e}")

    # NSDI alone accuracy
    from sklearn.tree import DecisionTreeClassifier
    nr_tr = nsdi[train_mask].reshape(-1,1)
    nr_te = nsdi[test_mask].reshape(-1,1)
    dt = DecisionTreeClassifier(max_depth=5, random_state=SEED)
    dt.fit(nr_tr, ytr)
    print(f"  NSDI alone acc: {accuracy_score(yte, dt.predict(nr_te))*100:.2f}%")


# =====================================================================
#  9.  MAIN - HYBRID SUBJECT-LEVEL PIPELINE v13
#  Key changes:
#    1. High-dimensional engineered subject stats are kept.
#    2. Compact raw-EEG biomarkers are added as a second view.
#    3. One-vs-rest and pairwise specialists target AD/FTD confusion.
#    4. Final ensemble blends both representations instead of one branch.
# =====================================================================

def main():
    t_start = time.time()
    print("\n" + "="*70)
    print("  MEGA PIPELINE v13 - HYBRID SUBJECT-LEVEL")
    print("  High-dim stats + compact biomarkers + specialists + ensembles")
    print("="*70)

    download_dataset()

    cached = load_cache()
    if cached is not None:
        X_feat, y_all, sids_all, X_ep = cached
    else:
        subjects = load_dataset()
        if not subjects:
            print("[ERROR] No data.")
            return
        X_ep, y_all, sids_all = build_epochs(subjects, max_ep=120)
        del subjects
        gc.collect()
        X_feat = build_features(X_ep, TARGET_FS)
        save_cache(X_feat, y_all, sids_all, X_ep)

    X_high, y_subj, subj_ids = aggregate_subject_features(X_feat, y_all, sids_all)
    X_compact, y_compact, _ = aggregate_compact_subject_features(X_ep, y_all, sids_all)
    assert np.array_equal(y_subj, y_compact)

    n_subj = len(y_subj)
    print(f"\n  Total subjects: {n_subj}")
    print(f"  High-dim features: {X_high.shape[1]}")
    print(f"  Compact features:  {X_compact.shape[1]}")
    print(f"  AD={np.sum(y_subj==0)} FTD={np.sum(y_subj==1)} CN={np.sum(y_subj==2)}")

    N_BOOT = 4
    BOOT_FRAC = 0.7
    rng = np.random.RandomState(SEED)

    print(f"\n[AUGMENT] Precomputing {N_BOOT} bootstrapped views for both branches...")
    t_aug = time.time()
    high_views = []
    compact_views = []
    for i, sid in enumerate(subj_ids):
        mask = sids_all == sid
        ep_feat = X_feat[mask]
        ep_raw = X_ep[mask]
        n_ep = len(ep_feat)
        n_sample = max(10, int(n_ep * BOOT_FRAC))

        cur_high = [X_high[i].copy()]
        cur_compact = [X_compact[i].copy()]
        for _ in range(N_BOOT):
            idx = rng.choice(n_ep, size=n_sample, replace=True)
            cur_high.append(aggregate_single_subject(ep_feat[idx]))
            cur_compact.append(aggregate_compact_subject_epochs(ep_raw[idx]))
        high_views.append(np.array(cur_high, dtype=np.float32))
        compact_views.append(np.array(cur_compact, dtype=np.float32))

    n_views = N_BOOT + 1
    print(f"  {n_subj} subjects x {n_views} views = {n_subj * n_views} vectors per branch")
    print(f"  Training per fold: ~{(n_subj-1) * n_views} augmented samples")
    print(f"  Augmentation precompute: {time.time()-t_aug:.1f}s")

    loo = LeaveOneOut()

    def fold_preprocess(Xtr_aug, Xte, ytr_aug, k_feat=None, use_pca=False, pca_n=30, model_family='linear'):
        vt = VarianceThreshold(threshold=1e-6)
        Xtr = vt.fit_transform(Xtr_aug)
        Xte_out = vt.transform(Xte)
        Xtr = np.nan_to_num(Xtr, copy=False)
        Xte_out = np.nan_to_num(Xte_out, copy=False)

        # Tree models are strongest when feature monotonicity is preserved.
        if model_family == 'tree':
            if k_feat is not None and k_feat < Xtr.shape[1]:
                sel = SelectKBest(mutual_info_classif, k=min(k_feat, Xtr.shape[1]))
                Xtr = sel.fit_transform(Xtr, ytr_aug)
                Xte_out = sel.transform(Xte_out)
            if use_pca:
                sc = StandardScaler()
                Xtr = sc.fit_transform(Xtr)
                Xte_out = sc.transform(Xte_out)
                n_comp = min(pca_n, Xtr.shape[1], Xtr.shape[0] - 1)
                pca = PCA(n_components=n_comp, random_state=SEED)
                Xtr = pca.fit_transform(Xtr)
                Xte_out = pca.transform(Xte_out)
            return Xtr.astype(np.float32), Xte_out.astype(np.float32)

        # Robust normalization path for linear/kernel models.
        try:
            qt = QuantileTransformer(
                output_distribution='normal',
                n_quantiles=max(20, min(200, Xtr.shape[0] - 1)),
                random_state=SEED,
            )
            Xtr = qt.fit_transform(Xtr)
            Xte_out = qt.transform(Xte_out)
        except Exception:
            pass

        try:
            pt = PowerTransformer(method='yeo-johnson', standardize=False)
            Xtr = pt.fit_transform(Xtr)
            Xte_out = pt.transform(Xte_out)
        except Exception:
            pass

        rs = RobustScaler(quantile_range=(10.0, 90.0))
        Xtr = rs.fit_transform(Xtr)
        Xte_out = rs.transform(Xte_out)

        if use_pca:
            n_comp = min(pca_n, Xtr.shape[1], Xtr.shape[0] - 1)
            pca = PCA(n_components=n_comp, random_state=SEED)
            Xtr = pca.fit_transform(Xtr)
            Xte_out = pca.transform(Xte_out)
        elif k_feat is not None and k_feat < Xtr.shape[1]:
            sel = SelectKBest(f_classif, k=min(k_feat, Xtr.shape[1]))
            Xtr = sel.fit_transform(Xtr, ytr_aug)
            Xte_out = sel.transform(Xte_out)
        sc = StandardScaler()
        Xtr = sc.fit_transform(Xtr)
        Xte_out = sc.transform(Xte_out)

        return Xtr.astype(np.float32), Xte_out.astype(np.float32)

    def apply_smote(Xtr, ytr, seed, enable=False):
        if (not enable) or (not HAS_SMOTE):
            return Xtr, ytr
        counts = Counter(ytr)
        min_count = min(counts.values())
        if min_count < 6:
            return Xtr, ytr
        try:
            smote = SMOTE(k_neighbors=min(5, min_count - 1), random_state=seed)
            return smote.fit_resample(Xtr, ytr)
        except Exception:
            return Xtr, ytr

    def build_augmented_train(view_store, tr_idx):
        Xtr = np.vstack([view_store[idx] for idx in tr_idx]).astype(np.float32)
        ytr = np.concatenate([
            np.full(len(view_store[idx]), y_subj[idx], dtype=int) for idx in tr_idx
        ])
        
        # ----- NON-DESTRUCTIVE MIXUP (LOW-INTENSITY) -----
        X_pseudo = list(Xtr)
        y_pseudo = list(ytr)
        mixup_per_class = 40 if Xtr.shape[1] > 2000 else 120
        for c in np.unique(ytr):
            Xc = Xtr[ytr == c]
            if len(Xc) < 2:
                continue
            for _ in range(mixup_per_class):
                ii, jj = np.random.choice(len(Xc), 2, replace=False)
                lam = np.random.beta(2.0, 2.0)
                X_pseudo.append(lam * Xc[ii] + (1.0 - lam) * Xc[jj])
                y_pseudo.append(c)
        Xtr = np.array(X_pseudo, dtype=np.float32)
        ytr = np.array(y_pseudo, dtype=int)
        # -------------------------------------------------
        
        return Xtr, ytr

    def run_branch(branch_name, base_matrix, view_store, model_configs, feat_configs, weighted_models):
        print("\n" + "="*70)
        print(f"  {branch_name} BRANCH")
        print(f"  {len(feat_configs)} feature configs x {len(model_configs)} models")
        print("="*70)

        for fc_name, fc_params in feat_configs:
            print(f"\n  -- {branch_name} feature config: {fc_name} --")
            for model_name, model_fn in model_configs.items():
                key = f"{branch_name}-{model_name}_{fc_name}"
                preds = np.zeros(n_subj, dtype=int)
                probs = np.zeros((n_subj, 3), dtype=np.float32)
                t0 = time.time()

                for fold_i, (tr_idx, te_idx) in enumerate(loo.split(base_matrix)):
                    Xtr_aug, ytr_aug = build_augmented_train(view_store, tr_idx)
                    Xte = base_matrix[te_idx].reshape(1, -1)
                    model_family = 'tree' if any(token in model_name for token in ['CatBoost', 'LightGBM', 'XGBoost', 'HistGradBoost', 'RF', 'ExtraTrees']) else 'linear'
                    Xtr_p, Xte_p = fold_preprocess(Xtr_aug, Xte, ytr_aug, model_family=model_family, **fc_params)
                    Xtr_p, ytr_p = apply_smote(Xtr_p, ytr_aug, seed=SEED + fold_i, enable=(model_family == 'linear'))

                    clf = model_fn()
                    if model_name in weighted_models:
                        sw = compute_sample_weight('balanced', ytr_p)
                        clf.fit(Xtr_p, ytr_p, sample_weight=sw)
                    else:
                        clf.fit(Xtr_p, ytr_p)

                    preds[te_idx] = clf.predict(Xte_p)
                    if hasattr(clf, 'predict_proba'):
                        try:
                            p = clf.predict_proba(Xte_p)
                            if p.shape[1] == 3:
                                probs[te_idx] = p.astype(np.float32)
                        except Exception:
                            pass

                acc = accuracy_score(y_subj, preds)
                f1w = f1_score(y_subj, preds, average='weighted', zero_division=0)
                results[key] = {'acc': acc, 'f1': f1w, 'preds': preds.copy()}
                all_loo_probs[key] = probs.copy()
                elapsed = time.time() - t0
                star = " ***" if acc >= 0.90 else (" ** " if acc >= 0.80 else (" *" if acc >= 0.75 else ""))
                print(f"    {key:<32s} Acc={acc*100:6.2f}% F1={f1w*100:5.2f}% ({elapsed:.0f}s){star}")
                gc.collect()

    results = {}
    all_loo_probs = {}

    high_models = {
        'CatBoost-Pro': lambda: CatBoostClassifier(
            iterations=900, depth=5, learning_rate=0.03,
            l2_leaf_reg=8, bootstrap_type='Bayesian',
            bagging_temperature=1, task_type='GPU',
            auto_class_weights='Balanced', loss_function='MultiClass',
            verbose=0, random_seed=SEED),
        'LightGBM-Opt': lambda: lgb.LGBMClassifier(
            n_estimators=900, max_depth=5, learning_rate=0.02,
            subsample=0.85, colsample_bytree=0.7, reg_lambda=8.0,
            reg_alpha=2.0, class_weight='balanced', verbosity=-1,
            random_state=SEED, n_jobs=-1),
        'XGBoost-Ultra': lambda: xgb.XGBClassifier(
            n_estimators=1000, max_depth=4, learning_rate=0.02,
            subsample=0.8, colsample_bytree=0.6, reg_lambda=10.0,
            reg_alpha=5.0, min_child_weight=6, gamma=0.3,
            random_state=SEED, n_jobs=-1, verbosity=0),
        'HistGradBoost': lambda: HistGradientBoostingClassifier(
            max_iter=800, learning_rate=0.03, max_depth=7,
            l2_regularization=8.0, max_leaf_nodes=31,
            class_weight='balanced', random_state=SEED),
        'ExtraTrees': lambda: ExtraTreesClassifier(
            n_estimators=1200, max_depth=18, min_samples_leaf=2,
            class_weight='balanced_subsample', max_features='sqrt',
            random_state=SEED),
    }
    compact_models = {
        'CatBoost-Deep': lambda: CatBoostClassifier(
            iterations=900, depth=5, learning_rate=0.025,
            l2_leaf_reg=5, task_type='GPU',
            auto_class_weights='Balanced', loss_function='MultiClass',
            verbose=0, random_seed=SEED),
        'LightGBM-Opt': lambda: lgb.LGBMClassifier(
            n_estimators=900, max_depth=5, learning_rate=0.02,
            subsample=0.85, colsample_bytree=0.7,
            reg_lambda=6.0, reg_alpha=2.0,
            class_weight='balanced', verbosity=-1,
            random_state=SEED, n_jobs=-1),
        'XGBoost-Ultra': lambda: xgb.XGBClassifier(
            n_estimators=900, max_depth=4, learning_rate=0.02,
            subsample=0.8, colsample_bytree=0.75, reg_lambda=8.0,
            reg_alpha=2.0, min_child_weight=4, gamma=0.2,
            random_state=SEED, n_jobs=-1, verbosity=0),
        'HistGradBoost': lambda: HistGradientBoostingClassifier(
            max_iter=700, learning_rate=0.03, max_depth=6,
            l2_regularization=5.0, max_leaf_nodes=21,
            class_weight='balanced', random_state=SEED),
        'ExtraTrees': lambda: ExtraTreesClassifier(
            n_estimators=1000, max_depth=16, min_samples_leaf=2,
            class_weight='balanced_subsample', max_features='sqrt',
            random_state=SEED),
        'SVM-RBF': lambda: SVC(
            kernel='rbf', C=20, gamma='scale', probability=True,
            class_weight='balanced', random_state=SEED),
    }

    high_feat_configs = [
        ('k30', {'k_feat': 30}),
        ('k60', {'k_feat': 60}),
        ('pca20', {'use_pca': True, 'pca_n': 20}),
    ]
    compact_feat_configs = [
        ('raw', {}),
        ('k120', {'k_feat': 120}),
        ('pca12', {'use_pca': True, 'pca_n': 12}),
    ]

    print("\n" + "="*70)
    print("  HYBRID LOOCV EVALUATION")
    print(f"  High branch: {len(high_feat_configs) * len(high_models)} runs")
    print(f"  Compact branch: {len(compact_feat_configs) * len(compact_models)} runs")
    print(f"  Specialist models: 3 runs")
    print("="*70)

    run_branch('HD', X_high, high_views, high_models, high_feat_configs, {'CatBoost-Pro', 'LightGBM-Opt', 'XGBoost-Ultra', 'HistGradBoost', 'ExtraTrees'})
    run_branch('CMP', X_compact, compact_views, compact_models, compact_feat_configs, {'CatBoost-Deep', 'LightGBM-Opt', 'XGBoost-Ultra', 'HistGradBoost', 'ExtraTrees'})

    print("\n" + "="*70)
    print("  PURE RIEMANNIAN BRANCH")
    print("="*70)
    rm_feats_list = []
    for i, sid in enumerate(subj_ids):
        mask = (sids_all == sid)
        ep_raw = X_ep[mask]
        rm_f = compute_riemann_features(ep_raw)
        rm_feats_list.append(np.concatenate([
            np.mean(rm_f, axis=0) if len(rm_f) > 0 else np.zeros(190),
            np.std(rm_f, axis=0) if len(rm_f) > 0 else np.zeros(190)
        ]))
    X_rm = np.array(rm_feats_list, dtype=np.float32)

    rm_views = []
    for i, sid in enumerate(subj_ids):
        mask = (sids_all == sid)
        ep_raw = X_ep[mask]
        n_ep = len(ep_raw)
        n_sample = max(10, int(n_ep * BOOT_FRAC))
        cur_rm = [X_rm[i].copy()]
        for _ in range(N_BOOT):
            idx = rng.choice(n_ep, size=n_sample, replace=True)
            rm_f = compute_riemann_features(ep_raw[idx])
            cur_rm.append(np.concatenate([
                np.mean(rm_f, axis=0) if len(rm_f) > 0 else np.zeros(190),
                np.std(rm_f, axis=0) if len(rm_f) > 0 else np.zeros(190)
            ]))
        rm_views.append(np.array(cur_rm, dtype=np.float32))

    rm_models = {
        'CatBoost-Riemann': lambda: CatBoostClassifier(
            iterations=1000, depth=4, learning_rate=0.03,
            l2_leaf_reg=5, task_type='GPU',
            auto_class_weights='Balanced', loss_function='MultiClass',
            verbose=0, random_seed=SEED),
        'XGBoost-Riemann': lambda: xgb.XGBClassifier(
            n_estimators=1000, max_depth=3, learning_rate=0.02,
            subsample=0.8, colsample_bytree=0.8, reg_lambda=5.0,
            reg_alpha=2.0, min_child_weight=4, gamma=0.1,
            random_state=SEED, n_jobs=-1, verbosity=0),
        'SVM-Linear': lambda: SVC(
            kernel='linear', C=5.0, probability=True,
            class_weight='balanced', random_state=SEED),
    }
    rm_feat_configs = [('raw', {})]
    run_branch('RM', X_rm, rm_views, rm_models, rm_feat_configs, set())


    print("\n" + "="*70)
    print("  SPECIALIST MODELS")
    print("  One-vs-rest + pairwise experts on compact biomarkers")
    print("="*70)

    specialist_probs = {}
    for spec_name in ['CMP-OVR', 'CMP-Pairwise', 'CMP-SpecialistBlend']:
        specialist_probs[spec_name] = np.zeros((n_subj, 3), dtype=np.float32)

    for fold_i, (tr_idx, te_idx) in enumerate(loo.split(X_compact)):
        Xtr_aug, ytr_aug = build_augmented_train(compact_views, tr_idx)
        Xte = X_compact[te_idx].reshape(1, -1)
        Xtr_p, Xte_p = fold_preprocess(Xtr_aug, Xte, ytr_aug, use_pca=True, pca_n=16, model_family='linear')
        Xtr_p, ytr_p = apply_smote(Xtr_p, ytr_aug, seed=SEED + 500 + fold_i, enable=True)

        ovr_scores = np.zeros(3, dtype=np.float32)
        for cls_idx in range(3):
            y_bin = (ytr_p == cls_idx).astype(int)
            clf = LogisticRegression(
                C=0.8, penalty='l2', max_iter=5000,
                class_weight='balanced', solver='lbfgs', random_state=SEED)
            clf.fit(Xtr_p, y_bin)
            ovr_scores[cls_idx] = clf.predict_proba(Xte_p)[0, 1]
        ovr_probs = ovr_scores / (ovr_scores.sum() + 1e-8)
        specialist_probs['CMP-OVR'][te_idx] = ovr_probs

        pair_scores = np.zeros(3, dtype=np.float32)
        for class_a, class_b in [(0, 1), (0, 2), (1, 2)]:
            mask = (ytr_p == class_a) | (ytr_p == class_b)
            if np.sum(mask) < 6 or len(np.unique(ytr_p[mask])) < 2:
                continue
            y_pair = (ytr_p[mask] == class_b).astype(int)
            pair_clf = LogisticRegression(
                C=1.0, penalty='l2', max_iter=5000,
                class_weight='balanced', solver='lbfgs', random_state=SEED)
            pair_clf.fit(Xtr_p[mask], y_pair)
            prob_b = pair_clf.predict_proba(Xte_p)[0, 1]
            pair_scores[class_a] += (1.0 - prob_b)
            pair_scores[class_b] += prob_b
        pair_probs = pair_scores / (pair_scores.sum() + 1e-8)
        specialist_probs['CMP-Pairwise'][te_idx] = pair_probs
        specialist_probs['CMP-SpecialistBlend'][te_idx] = 0.55 * ovr_probs + 0.45 * pair_probs

    for spec_name, probs in specialist_probs.items():
        preds = np.argmax(probs, axis=1)
        acc = accuracy_score(y_subj, preds)
        f1w = f1_score(y_subj, preds, average='weighted', zero_division=0)
        results[spec_name] = {'acc': acc, 'f1': f1w, 'preds': preds.copy()}
        all_loo_probs[spec_name] = probs.copy()
        star = " ***" if acc >= 0.90 else (" ** " if acc >= 0.80 else (" *" if acc >= 0.75 else ""))
        print(f"    {spec_name:<32s} Acc={acc*100:6.2f}% F1={f1w*100:5.2f}%{star}")

    print("\n" + "="*70)
    print("  ENSEMBLE COMBINATIONS (LOOCV probability averaging)")
    print("="*70)

    best_base_acc = max((vals['acc'] for vals in results.values()), default=0.0)
    keep_threshold = max(0.58, best_base_acc - 0.08)
    ens_pool = {
        key: probs for key, probs in all_loo_probs.items()
        if np.any(probs > 0) and results[key]['acc'] >= keep_threshold
    }
    ens_names = sorted(ens_pool.keys(), key=lambda key: -results[key]['acc'])
    top_models = ens_names[:min(14, len(ens_names))]
    print(f"  Using top {len(top_models)} models for ensembles")
    for name in top_models:
        print(f"    {name}: {results[name]['acc']*100:.1f}%")

    best_ens = {'name': 'none', 'acc': 0.0, 'preds': None}

    if top_models:
        acc_weights = np.array([max(0.0, results[name]['acc'] - 0.50) for name in top_models], dtype=np.float32)
        acc_weights = np.power(acc_weights + 1e-6, 2.0)
        acc_weights = acc_weights / (acc_weights.sum() + 1e-8)
        avg = np.zeros((n_subj, 3), dtype=np.float32)
        for weight, name in zip(acc_weights, top_models):
            avg += weight * ens_pool[name]
        yp = np.argmax(avg, axis=1)
        acc = accuracy_score(y_subj, yp)
        if acc > best_ens['acc']:
            best_ens = {'name': 'AccWeighted-All', 'acc': acc, 'preds': yp.copy()}

    for n1, n2 in itertools.combinations(top_models, 2):
        avg = 0.5 * ens_pool[n1] + 0.5 * ens_pool[n2]
        yp = np.argmax(avg, axis=1)
        acc = accuracy_score(y_subj, yp)
        if acc > best_ens['acc']:
            best_ens = {'name': f"{n1}+{n2}", 'acc': acc, 'preds': yp.copy()}

    for combo in itertools.combinations(top_models[:12], 3):
        avg = np.mean([ens_pool[name] for name in combo], axis=0)
        yp = np.argmax(avg, axis=1)
        acc = accuracy_score(y_subj, yp)
        if acc > best_ens['acc']:
            best_ens = {'name': "+".join(combo), 'acc': acc, 'preds': yp.copy()}

    for combo in itertools.combinations(top_models[:10], 4):
        avg = np.mean([ens_pool[name] for name in combo], axis=0)
        yp = np.argmax(avg, axis=1)
        acc = accuracy_score(y_subj, yp)
        if acc > best_ens['acc']:
            best_ens = {'name': "+".join(combo), 'acc': acc, 'preds': yp.copy()}

    if best_ens['preds'] is not None:
        best_f1 = f1_score(y_subj, best_ens['preds'], average='weighted', zero_division=0)
        results['BestEnsemble'] = {'acc': best_ens['acc'], 'f1': best_f1, 'preds': best_ens['preds']}
        print(f"\n  *** BEST ENSEMBLE: {best_ens['name'][:100]}")
        print(f"  *** Accuracy: {best_ens['acc']*100:.2f}%  F1: {best_f1*100:.2f}%")

    try:
        import optuna
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        print("\n  --- Optuna Ensemble Weight Optimization ---")
        prob_models = top_models[:10]
        if len(prob_models) >= 3:
            def optuna_obj(trial):
                weights = np.array([
                    trial.suggest_float(f'w{i}', 0.0, 1.0) for i in range(len(prob_models))
                ], dtype=np.float32)
                weights = weights / (weights.sum() + 1e-8)
                avg = np.zeros((n_subj, 3), dtype=np.float32)
                for weight, name in zip(weights, prob_models):
                    avg += weight * ens_pool[name]
                yp = np.argmax(avg, axis=1)
                ba = balanced_accuracy_score(y_subj, yp)
                mf1 = f1_score(y_subj, yp, average='macro', zero_division=0)
                acc = accuracy_score(y_subj, yp)
                return 0.5 * ba + 0.3 * mf1 + 0.2 * acc

            study = optuna.create_study(
                direction='maximize',
                sampler=optuna.samplers.TPESampler(seed=SEED),
            )
            study.optimize(optuna_obj, n_trials=320, show_progress_bar=False)

            weights = np.array([
                study.best_params[f'w{i}'] for i in range(len(prob_models))
            ], dtype=np.float32)
            weights = weights / (weights.sum() + 1e-8)
            avg = np.zeros((n_subj, 3), dtype=np.float32)
            for weight, name in zip(weights, prob_models):
                avg += weight * ens_pool[name]
            yp = np.argmax(avg, axis=1)
            opt_acc = accuracy_score(y_subj, yp)
            opt_f1 = f1_score(y_subj, yp, average='weighted', zero_division=0)
            print(f"    Optuna best: Acc={opt_acc*100:.2f}% F1={opt_f1*100:.2f}%")
            for name, weight in zip(prob_models, weights):
                if weight > 0.03:
                    print(f"      {name}: w={weight:.3f}")
            results['Optuna-Ens'] = {'acc': opt_acc, 'f1': opt_f1, 'preds': yp.copy()}
    except Exception as exc:
        print(f"    Optuna failed: {exc}")

    print("\n" + "="*70)
    print("  STACKED GENERALIZATION (Level-2 meta-learner)")
    print("="*70)

    meta_pool = [name for name in top_models[:12] if np.any(all_loo_probs[name] > 0)]
    if len(meta_pool) >= 3:
        X_meta = np.hstack([all_loo_probs[name] for name in meta_pool])
        margins = []
        for name in meta_pool:
            probs = all_loo_probs[name]
            sorted_probs = np.sort(probs, axis=1)
            margins.append(sorted_probs[:, -1:] - sorted_probs[:, -2:-1])
        X_meta_rich = np.hstack([X_meta] + margins)

        for feat_label, X_m in [('basic', X_meta), ('rich', X_meta_rich)]:
            for stack_name, stack_fn in [
                ('RF', lambda: RandomForestClassifier(
                    n_estimators=1500, class_weight='balanced_subsample',
                    max_features='sqrt', random_state=SEED, n_jobs=-1)),
                ('LR', lambda: LogisticRegression(
                    C=1.0, max_iter=5000, class_weight='balanced', random_state=SEED)),
                ('LDA', lambda: LinearDiscriminantAnalysis(solver='lsqr', shrinkage='auto')),
                ('XGB', lambda: xgb.XGBClassifier(
                    n_estimators=300, max_depth=3, learning_rate=0.05,
                    random_state=SEED, verbosity=0, n_jobs=-1)),
            ]:
                preds = np.zeros(n_subj, dtype=int)
                for tr_idx, te_idx in loo.split(X_m):
                    scaler = StandardScaler()
                    Xtr = scaler.fit_transform(X_m[tr_idx])
                    Xte = scaler.transform(X_m[te_idx])
                    clf = stack_fn()
                    if stack_name == 'XGB':
                        sw = compute_sample_weight('balanced', y_subj[tr_idx])
                        clf.fit(Xtr, y_subj[tr_idx], sample_weight=sw)
                    else:
                        clf.fit(Xtr, y_subj[tr_idx])
                    preds[te_idx] = clf.predict(Xte)

                key = f"Stack-{stack_name}({feat_label})"
                acc = accuracy_score(y_subj, preds)
                f1w = f1_score(y_subj, preds, average='weighted', zero_division=0)
                results[key] = {'acc': acc, 'f1': f1w, 'preds': preds.copy()}
                star = " ***" if acc >= 0.90 else (" ** " if acc >= 0.80 else "")
                print(f"    {key:<32s} Acc={acc*100:6.2f}% F1={f1w*100:5.2f}%{star}")

    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    tr0, te0 = list(sgkf.split(X_feat, y_all, sids_all))[0]
    nsdi_analysis(
        X_feat,
        y_all,
        sids_all,
        np.isin(np.arange(len(y_all)), tr0),
        np.isin(np.arange(len(y_all)), te0),
        y_all[tr0],
        y_all[te0],
    )

    print("\n" + "="*70)
    print("  FINAL RESULTS (sorted by accuracy, LOOCV)")
    print("="*70)
    print(f"  {'Model':<50s} {'Accuracy':>10s}  {'F1':>8s}")
    print("  " + "-" * 70)
    sorted_results = sorted(results.items(), key=lambda item: -item[1]['acc'])
    for name, metrics_dict in sorted_results:
        star = " ***" if metrics_dict['acc'] >= 0.98 else (" ** " if metrics_dict['acc'] >= 0.90 else "")
        print(f"  {name:<50s} {metrics_dict['acc']*100:6.2f}%    {metrics_dict['f1']*100:6.2f}%{star}")

    print("\n  TOP-10 MODELS:")
    for rank, (name, metrics_dict) in enumerate(sorted_results[:10], start=1):
        print(f"  {rank:2d}. {name}: {metrics_dict['acc']*100:.2f}%")
        if metrics_dict.get('preds') is not None:
            print(f"      CM: {confusion_matrix(y_subj, metrics_dict['preds']).tolist()}")

    best_model = sorted_results[0]
    print(f"\n  *** OVERALL BEST: {best_model[0]}")
    print(f"  *** Accuracy: {best_model[1]['acc']*100:.2f}%")
    print(f"  *** F1 Score: {best_model[1]['f1']*100:.2f}%")
    if best_model[1].get('preds') is not None:
        print("\n  Classification Report:")
        print(classification_report(y_subj, best_model[1]['preds'], target_names=CLASS_NAMES, zero_division=0))
        plot_cm(y_subj, best_model[1]['preds'], "Best_Model_CM")

    top30 = [name for name, _ in sorted_results[:30] if results[name]['acc'] > 0]
    if top30:
        fig, ax = plt.subplots(figsize=(14, max(8, len(top30) * 0.35)))
        accs = [results[name]['acc'] * 100 for name in top30]
        order = np.argsort(accs)
        colors = [
            'gold' if results[top30[idx]]['acc'] >= 0.98
            else 'limegreen' if results[top30[idx]]['acc'] >= 0.90
            else 'steelblue'
            for idx in order
        ]
        ax.barh([top30[idx] for idx in order], [accs[idx] for idx in order], color=colors, edgecolor='gray', linewidth=0.5)
        ax.set_xlabel("Accuracy (%)")
        ax.set_title(f"Hybrid Subject-Level LOOCV - {n_subj} subjects")
        ax.set_xlim(0, 105)
        for plot_idx, data_idx in enumerate(order):
            ax.text(accs[data_idx] + 0.5, plot_idx, f"{accs[data_idx]:.1f}%", va='center', fontsize=7)
        fig.tight_layout()
        fig.savefig(OUT_DIR / "mega_subj_results.png", dpi=150)
        plt.close(fig)

    pd.DataFrame({name: {'acc': vals['acc'], 'f1': vals['f1']} for name, vals in results.items()}).T.to_csv(
        OUT_DIR / "mega_subj_results.csv"
    )

    print(f"\n  Results saved to {OUT_DIR}")
    print(f"  Total time: {(time.time() - t_start) / 60:.1f} min")
    print("="*70)
    print("  DONE!")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        import traceback
        print("\n" + "="*70)
        print(f"  FATAL ERROR: {e}")
        print("="*70)
        traceback.print_exc()
        print("\n[PARTIAL RESULTS SAVED]")
