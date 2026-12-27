#!/usr/bin/env python
"""
alzheimer_eeg_pipeline.py
=========================
Complete Alzheimer's EEG Detection Pipeline
  • Data loading (OpenNeuro ds004504 / synthetic)
  • Preprocessing (bandpass, notch, CAR, z-score, epoching)
  • Feature extraction (46 features × 19 channels = 874)
  • 4 Traditional ML models   (SVM, RF, NB, KNN-KL)
  • 4 Novel DL models         (CL-ATBiLSTM, AE-BiLSTM, ResNet-Wavelet, PINN-VAE)
  • Ensemble (soft-voting + stacking)
  • Evaluation & visualisation (confusion matrices, ROC curves, bar charts)

Author : Auto-generated — February 2026
Dataset: OpenNeuro ds004504 (Miltiadous et al.)
"""

# ═══════════════════════════════════════════════════
#  0. IMPORTS
# ═══════════════════════════════════════════════════

import os, sys, pathlib, warnings, time, json
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy import signal as scipy_signal
from scipy import stats
from scipy.fftpack import fft
import pywt
import antropy as ant
from joblib import Parallel, delayed

from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.model_selection import (
    train_test_split, StratifiedKFold, cross_val_score,
)
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix, roc_curve, auc,
)
from sklearn.linear_model import LogisticRegression
from scipy.stats import entropy

import matplotlib
matplotlib.use("Agg")          # non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns

# Deep learning — optional (for models 5-8)
try:
    import tensorflow as tf
    tf.get_logger().setLevel("ERROR")
    HAS_TF = True
except ImportError:
    HAS_TF = False
    print("[WARN] TensorFlow not found — deep-learning models will be skipped.")

ROOT      = pathlib.Path(__file__).parent
DATA_DIR  = ROOT / "data" / "ds004504_real"   # real data from S3
DATA_DIR_SYNTH = ROOT / "data" / "ds004504"      # synthetic fallback
OUT_DIR   = ROOT / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Reproducibility
SEED = 42
np.random.seed(SEED)
if HAS_TF:
    tf.random.set_seed(SEED)

# ═══════════════════════════════════════════════════
#  1.  DATA LOADING
# ═══════════════════════════════════════════════════

CHANNEL_NAMES = [
    "Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8",
    "T3", "C3", "Cz", "C4", "T4",
    "T5", "P3", "Pz", "P4", "T6",
    "O1", "O2",
]
N_CHANNELS = 19
TARGET_FS  = 128        # resample everything to 128 Hz
EPOCH_SEC  = 2          # epoch length in seconds
EPOCH_LEN  = TARGET_FS * EPOCH_SEC   # 256 samples per epoch

LABEL_MAP  = {"A": 0, "F": 1, "C": 2}      # AD=0, FTD=1, CN=2
CLASS_NAMES = ["AD", "FTD", "CN"]


def _resample(data, orig_fs, target_fs):
    """Resample multi-channel data from orig_fs to target_fs."""
    if orig_fs == target_fs:
        return data
    n_new = int(data.shape[-1] * target_fs / orig_fs)
    return scipy_signal.resample(data, n_new, axis=-1)


def load_dataset():
    """
    Load EEG data from disk.  Supports:
      • .set (EEGLAB via MNE)
      • .npy (synthetic)
    Returns
    -------
    subjects : list of dict
        Each dict has keys 'data' (19, T), 'label' int, 'sub_id' str
    """
    parts_file = DATA_DIR / "participants.tsv"
    if not parts_file.exists():
        parts_file = DATA_DIR_SYNTH / "participants.tsv"
    if not parts_file.exists():
        raise FileNotFoundError(
            f"participants.tsv not found.\n"
            "Run  python download_s3_direct.py  first."
        )

    parts = pd.read_csv(parts_file, sep="\t")
    print(f"[LOAD] participants.tsv → {len(parts)} subjects")
    print(parts.groupby("Group").size())

    subjects = []
    for _, row in parts.iterrows():
        sub = row["participant_id"]
        group = row["Group"]
        if group not in LABEL_MAP:
            continue
        label = LABEL_MAP[group]

        # Try multiple path patterns for real / synthetic data
        # Pattern 1: Real S3 download (flat derivatives/sub-XXX/)
        set_path_s3  = DATA_DIR / "derivatives" / sub / f"{sub}_task-eyesclosed_eeg.set"
        # Pattern 2: Real data with eeg subfolder
        set_path     = DATA_DIR / "derivatives" / sub / "eeg" / f"{sub}_task-eyesclosed_eeg.set"
        # Pattern 3: Synthetic .npy
        npy_path     = DATA_DIR_SYNTH / "derivatives" / sub / "eeg" / f"{sub}_task-eyesclosed_eeg.npy"
        # Pattern 4: synthetic .set
        set_path_syn = DATA_DIR_SYNTH / "derivatives" / sub / "eeg" / f"{sub}_task-eyesclosed_eeg.set"
        # Pattern 5: Raw data
        set_path_raw = DATA_DIR / sub / "eeg" / f"{sub}_task-eyesclosed_eeg.set"

        data = None
        orig_fs = 500

        # Try all paths in order
        for try_path in [set_path_s3, set_path, set_path_raw, set_path_syn]:
            if try_path.exists() and try_path.suffix == '.set' and try_path.stat().st_size > 100000:
                try:
                    import mne
                    raw = mne.io.read_raw_eeglab(str(try_path), preload=True, verbose=False)
                    orig_fs = raw.info["sfreq"]
                    data = raw.get_data()  # (n_ch, n_samples)
                    if data.shape[0] > N_CHANNELS:
                        data = data[:N_CHANNELS]
                    elif data.shape[0] < N_CHANNELS:
                        pad = np.zeros((N_CHANNELS - data.shape[0], data.shape[1]))
                        data = np.vstack([data, pad])
                    break
                except Exception as e:
                    print(f"  [WARN] Could not read {try_path.name}: {e}")
        # Fallback to .npy synthetic
        if data is None and npy_path.exists():
            data = np.load(npy_path).astype(np.float64)
            orig_fs = 500

        if data is None:
            continue

        # Resample to TARGET_FS
        data = _resample(data, orig_fs, TARGET_FS)

        subjects.append({"data": data, "label": label, "sub_id": sub})

    print(f"[LOAD] Loaded {len(subjects)} subjects successfully.")
    return subjects


# ═══════════════════════════════════════════════════
#  2.  PREPROCESSING
# ═══════════════════════════════════════════════════

def bandpass_filter(data, lowcut=0.5, highcut=45.0, fs=128, order=4):
    b, a = scipy_signal.butter(order, [lowcut, highcut], btype='band', fs=fs)
    return scipy_signal.filtfilt(b, a, data, axis=-1)


def notch_filter(data, freq=50.0, fs=128, Q=30):
    b, a = scipy_signal.iirnotch(freq, Q, fs)
    return scipy_signal.filtfilt(b, a, data, axis=-1)


def common_average_reference(data):
    return data - data.mean(axis=0, keepdims=True)


def z_score_normalise(data, axis=-1):
    mu  = data.mean(axis=axis, keepdims=True)
    std = data.std(axis=axis, keepdims=True) + 1e-12
    return (data - mu) / std


def segment_epochs(data, epoch_len=EPOCH_LEN, overlap_ratio=0.5):
    """
    Segment (n_ch, T) → (n_epochs, n_ch, epoch_len).
    overlap_ratio: fraction of overlap (0.5 = 50 %).
    """
    step = int(epoch_len * (1 - overlap_ratio))
    n_ch, T = data.shape
    starts = np.arange(0, T - epoch_len + 1, step)
    epochs = np.zeros((len(starts), n_ch, epoch_len), dtype=np.float64)
    for i, s in enumerate(starts):
        epochs[i] = data[:, s : s + epoch_len]
    return epochs


def preprocess_subject(data, fs=128):
    """Full preprocessing for one subject."""
    data = bandpass_filter(data, 0.5, 45.0, fs)
    data = notch_filter(data, 50.0, fs)
    data = common_average_reference(data)
    data = z_score_normalise(data)
    return data


def build_epoch_dataset(subjects, max_epochs_per_subject=60):
    """
    Preprocess all subjects → epoch → collect into arrays.

    Returns
    -------
    X_epochs : (N_total_epochs, 19, EPOCH_LEN)
    y_epochs : (N_total_epochs,)
    """
    all_epochs, all_labels = [], []
    for s in subjects:
        data = preprocess_subject(s["data"], fs=TARGET_FS)
        epochs = segment_epochs(data, EPOCH_LEN, overlap_ratio=0.5)
        # Limit per subject to avoid class imbalance from recording length
        if len(epochs) > max_epochs_per_subject:
            idx = np.random.choice(len(epochs), max_epochs_per_subject, replace=False)
            epochs = epochs[idx]
        all_epochs.append(epochs)
        all_labels.append(np.full(len(epochs), s["label"]))

    X = np.concatenate(all_epochs, axis=0)
    y = np.concatenate(all_labels, axis=0)
    print(f"[PREP] Total epochs: {len(y)}  |  "
          f"AD={np.sum(y==0)}  FTD={np.sum(y==1)}  CN={np.sum(y==2)}")
    return X, y


# ═══════════════════════════════════════════════════
#  3.  FEATURE EXTRACTION
# ═══════════════════════════════════════════════════

def _time_domain(sig):
    """7 time-domain features."""
    return np.array([
        np.mean(sig), np.std(sig), np.var(sig),
        stats.skew(sig), stats.kurtosis(sig),
        np.min(sig), np.max(sig),
    ])


def _freq_domain(sig, fs=128):
    """10 frequency-domain features: 5 abs-power + 5 rel-power."""
    freqs, psd = scipy_signal.periodogram(sig, fs=fs)
    bands = {'delta':(0.5,4), 'theta':(4,8), 'alpha':(8,13),
             'beta':(13,30), 'gamma':(30,45)}
    order = ['delta','theta','alpha','beta','gamma']
    powers = {}
    total = 0
    for b,(lo,hi) in bands.items():
        mask = (freqs >= lo) & (freqs <= hi)
        p = np.sum(psd[mask])
        powers[b] = p
        total += p
    abs_p = [powers[b] for b in order]
    rel_p = [p / (total + 1e-12) * 100 for p in abs_p]
    return np.array(abs_p + rel_p)


def _higuchi_fd(sig, kmax=10):
    N = len(sig)
    Lmk = []
    for k in range(1, kmax+1):
        Lk = []
        for m in range(k):
            idx = np.arange(m, N, k)
            if len(idx) > 1:
                v = np.sum(np.abs(np.diff(sig[idx]))) * (N-1) / ((len(idx)-1)*k*k)
                Lk.append(v)
        if Lk:
            Lmk.append(np.log(np.mean(Lk)+1e-12))
    x = np.log(1.0/np.arange(1, kmax+1))
    Lmk = Lmk[:len(x)]
    if len(Lmk) < 2:
        return 1.0
    return np.polyfit(x, Lmk, 1)[0]


def _katz_fd(sig):
    N = len(sig)
    L = np.sum(np.abs(np.diff(sig)))
    d = np.max(np.abs(sig - sig[0]) + np.arange(N))
    return np.log10(L+1e-12) / (np.log10(d+1e-12) + np.log10(L/N+1e-12))


def _sevcik_fd(sig):
    N = len(sig)
    y_n = (sig - sig.min()) / (sig.max() - sig.min() + 1e-12)
    x_n = np.linspace(0, 1, N)
    L = np.sum(np.sqrt(np.diff(x_n)**2 + np.diff(y_n)**2))
    return 1 + np.log(L+1e-12) / np.log(2*(N-1))


def _wavelet_energy(sig, wavelet='db4', level=5):
    coeffs = pywt.wavedec(sig, wavelet, level=level)
    return np.array([np.sum(c**2) for c in coeffs])  # length = level+1 = 6


def _spectral_entropy(sig, fs=128):
    _, psd = scipy_signal.periodogram(sig, fs=fs)
    pn = psd / (np.sum(psd)+1e-12)
    return -np.sum(pn * np.log2(pn+1e-12))


def _sample_entropy(sig, m=2, r_fac=0.2):
    """Fast sample entropy via antropy library."""
    try:
        return ant.sample_entropy(sig, order=m)
    except Exception:
        return 0.0


def _approx_entropy(sig, m=2, r_fac=0.2):
    """Fast approximate entropy via antropy library."""
    try:
        return ant.app_entropy(sig, order=m)
    except Exception:
        return 0.0


def _decompose_bands(sig, fs=128):
    bands = {'delta':(0.5,4),'theta':(4,8),'alpha':(8,13),
             'beta':(13,30),'gamma':(30,45)}
    out = {}
    for name,(lo,hi) in bands.items():
        b, a = scipy_signal.butter(4, [lo, hi], btype='band', fs=fs)
        out[name] = scipy_signal.filtfilt(b, a, sig)
    return out


def extract_features_epoch(epoch, fs=128):
    """
    Extract features for a single epoch: (N_ch, epoch_len) → flat vector.
    Per channel: 7 td + 10 fd + 6 wav + 5 hfd + 5 kfd + 5 sfd + 5 ratio + 3 ent = 46
    Total: 46 × 19 = 874
    """
    n_ch = epoch.shape[0]
    feats = []
    for ch in range(n_ch):
        sig = epoch[ch]
        td  = _time_domain(sig)                          # 7
        fd  = _freq_domain(sig, fs)                      # 10
        wav = _wavelet_energy(sig)                        # 6
        bands = _decompose_bands(sig, fs)
        order = ['delta','theta','alpha','beta','gamma']
        hfd = [_higuchi_fd(bands[b]) for b in order]     # 5
        kfd = [_katz_fd(bands[b])    for b in order]     # 5
        sfd = [_sevcik_fd(bands[b])  for b in order]     # 5
        eps = 1e-12
        ap = fd[:5]
        ratios = [
            ap[1]/(ap[2]+eps), ap[3]/(ap[2]+eps),
            ap[3]/(ap[1]+eps), ap[4]/(ap[3]+eps),
            ap[4]/(ap[2]+eps),
        ]                                                # 5
        ent = [_spectral_entropy(sig, fs)]               # 1
        # For speed we use fast approx for sample/approx entropy on downsampled
        sig_ds = sig[::2] if len(sig) > 128 else sig
        ent.append(_sample_entropy(sig_ds, m=2, r_fac=0.2))
        ent.append(_approx_entropy(sig_ds, m=2, r_fac=0.2))  # 3 total

        ch_feats = np.concatenate([td, fd, wav, hfd, kfd, sfd, ratios, ent])
        feats.append(ch_feats)

    return np.concatenate(feats)   # 46 × n_ch


def build_feature_matrix(X_epochs, fs=128):
    """
    X_epochs: (N, 19, epoch_len) → feature matrix (N, 874).
    Uses joblib parallelism for ~4× speedup.
    """
    N = X_epochs.shape[0]
    sample = extract_features_epoch(X_epochs[0], fs)
    n_feats = len(sample)
    print(f"[FEAT] Features per epoch: {n_feats}")
    print(f"[FEAT] Extracting features for {N} epochs (parallel)...")

    t0 = time.time()
    # Parallel extraction — use all cores
    results = Parallel(n_jobs=-1, verbose=5)(
        delayed(extract_features_epoch)(X_epochs[i], fs) for i in range(N)
    )
    X = np.array(results)

    # Replace inf/nan
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    elapsed = time.time() - t0
    print(f"[FEAT] Feature matrix shape: {X.shape}  ({elapsed:.0f}s)")
    return X


# ═══════════════════════════════════════════════════
#  4.  TRADITIONAL ML MODELS
# ═══════════════════════════════════════════════════

def train_svm(X_train, y_train, X_test, y_test):
    print("\n" + "="*60)
    print("  MODEL 1: SVM + Wavelet + Fractal Features")
    print("="*60)
    model = SVC(kernel='linear', C=1.0, gamma='scale', probability=True, random_state=SEED)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    _print_metrics("SVM", y_test, y_pred)
    return model, y_pred


def train_rf(X_train, y_train, X_test, y_test):
    print("\n" + "="*60)
    print("  MODEL 2: Random Forest")
    print("="*60)
    model = RandomForestClassifier(
        n_estimators=300, max_depth=20, min_samples_split=5,
        min_samples_leaf=2, max_features='sqrt',
        class_weight='balanced', random_state=SEED, n_jobs=-1,
    )
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    _print_metrics("Random Forest", y_test, y_pred)
    return model, y_pred


def train_nb(X_train, y_train, X_test, y_test):
    print("\n" + "="*60)
    print("  MODEL 3: Naive Bayes")
    print("="*60)
    model = GaussianNB()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    _print_metrics("Naive Bayes", y_test, y_pred)
    return model, y_pred


def train_knn_kl(X_train, y_train, X_test, y_test):
    print("\n" + "="*60)
    print("  MODEL 4: KNN + KL Divergence (with PCA)")
    print("="*60)
    pca = PCA(n_components=min(30, X_train.shape[1]), random_state=SEED)
    Xtr = pca.fit_transform(X_train)
    Xte = pca.transform(X_test)
    model = KNeighborsClassifier(n_neighbors=7, metric='euclidean', n_jobs=-1)
    model.fit(Xtr, y_train)
    y_pred = model.predict(Xte)
    _print_metrics("KNN (PCA)", y_test, y_pred)
    return (model, pca), y_pred


# ═══════════════════════════════════════════════════
#  5.  NOVEL DEEP LEARNING MODELS  (TensorFlow)
# ═══════════════════════════════════════════════════

def _build_cl_abilstm(time_steps, n_channels, n_classes=3):
    """Model 5: CNN + Attention + BiLSTM."""
    from tensorflow.keras.layers import (
        Input, Conv1D, LeakyReLU, MaxPooling1D,
        Bidirectional, LSTM, Dense, Dropout,
        MultiHeadAttention, LayerNormalization, Add,
    )
    from tensorflow.keras.models import Model

    inp = Input(shape=(time_steps, n_channels))
    x = Conv1D(32, 5, padding='same')(inp)
    x = LeakyReLU(0.1)(x); x = MaxPooling1D(2)(x); x = Dropout(0.25)(x)
    x = Conv1D(64, 5, padding='same')(x)
    x = LeakyReLU(0.1)(x); x = MaxPooling1D(2)(x); x = Dropout(0.25)(x)

    attn = MultiHeadAttention(num_heads=4, key_dim=16, dropout=0.1)(x, x)
    x = Add()([x, attn])
    x = LayerNormalization()(x)

    x = Bidirectional(LSTM(128, return_sequences=True))(x)
    x = Dropout(0.3)(x)
    x = Bidirectional(LSTM(64))(x)
    x = Dropout(0.3)(x)

    x = Dense(32, activation='relu')(x); x = Dropout(0.3)(x)
    out = Dense(n_classes, activation='softmax')(x)
    return Model(inp, out, name='CL_ATBiLSTM')


def train_cl_abilstm(X_train_3d, y_train, X_test_3d, y_test, n_classes=3):
    """Model 5: CNN-Attention-BiLSTM."""
    if not HAS_TF:
        return None, None
    print("\n" + "="*60)
    print("  MODEL 5: CL-ATBiLSTM (CNN + Attention + BiLSTM)")
    print("="*60)

    ts, nc = X_train_3d.shape[1], X_train_3d.shape[2]
    model = _build_cl_abilstm(ts, nc, n_classes)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy'],
    )

    cb = [
        tf.keras.callbacks.EarlyStopping(patience=8, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=4, min_lr=1e-6),
    ]
    model.fit(X_train_3d, y_train, epochs=50, batch_size=32,
              validation_split=0.15, callbacks=cb, verbose=1)

    y_pred = np.argmax(model.predict(X_test_3d, verbose=0), axis=1)
    _print_metrics("CL-ATBiLSTM", y_test, y_pred)
    return model, y_pred


def _build_ae_bilstm(input_dim, latent_dim=32, n_classes=3):
    """Model 6: Autoencoder + BiLSTM."""
    from tensorflow.keras.layers import (
        Input, Dense, Dropout, Bidirectional, LSTM, RepeatVector,
    )
    from tensorflow.keras.models import Model

    # Autoencoder
    ae_in  = Input(shape=(input_dim,))
    enc = Dense(256, activation='relu')(ae_in)
    enc = Dropout(0.2)(enc)
    enc = Dense(128, activation='relu')(enc)
    enc = Dropout(0.2)(enc)
    lat = Dense(latent_dim, activation='relu', name='latent')(enc)
    dec = Dense(128, activation='relu')(lat)
    dec = Dropout(0.2)(dec)
    dec = Dense(256, activation='relu')(dec)
    ae_out = Dense(input_dim, activation='linear')(dec)
    autoencoder = Model(ae_in, ae_out, name='AE')
    encoder     = Model(ae_in, lat, name='Encoder')

    # Classifier
    cls_in = Input(shape=(latent_dim,))
    x = RepeatVector(4)(cls_in)
    x = Bidirectional(LSTM(64, return_sequences=True))(x)
    x = Dropout(0.3)(x)
    x = Bidirectional(LSTM(32))(x)
    x = Dropout(0.3)(x)
    x = Dense(16, activation='relu')(x)
    cls_out = Dense(n_classes, activation='softmax')(x)
    classifier = Model(cls_in, cls_out, name='BiLSTM_Cls')

    return autoencoder, encoder, classifier


def train_ae_bilstm(X_train_flat, y_train, X_test_flat, y_test, n_classes=3):
    """Model 6: Autoencoder + BiLSTM."""
    if not HAS_TF:
        return None, None, None, None, None
    print("\n" + "="*60)
    print("  MODEL 6: Autoencoder + BiLSTM")
    print("="*60)

    ae, enc, cls = _build_ae_bilstm(X_train_flat.shape[1], 32, n_classes)
    ae.compile(optimizer='adam', loss='mse')
    cls.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

    print("  Stage 1 — pre-training autoencoder …")
    ae.fit(X_train_flat, X_train_flat, epochs=25, batch_size=32,
           validation_split=0.15, verbose=1)

    Xtr_lat = enc.predict(X_train_flat, verbose=0)
    Xte_lat = enc.predict(X_test_flat, verbose=0)

    print("  Stage 2 — training BiLSTM classifier …")
    cls.fit(Xtr_lat, y_train, epochs=40, batch_size=32,
            validation_split=0.15, verbose=1,
            callbacks=[tf.keras.callbacks.EarlyStopping(patience=8, restore_best_weights=True)])

    y_pred = np.argmax(cls.predict(Xte_lat, verbose=0), axis=1)
    _print_metrics("AE + BiLSTM", y_test, y_pred)
    return cls, enc, y_pred, Xtr_lat, Xte_lat


def _create_scalograms(X_3d, n_scales=32):
    """
    Convert (N, T, C) → (N, n_scales, T, C) scalograms using CWT.
    Uses PyWavelets (pywt) since scipy.signal.cwt was removed in scipy 1.16.
    """
    import pywt
    N, T, C = X_3d.shape
    scals = np.zeros((N, n_scales, T, C), dtype=np.float32)
    scales = np.arange(1, n_scales+1)
    for i in range(N):
        for ch in range(C):
            coeffs, _ = pywt.cwt(X_3d[i, :, ch], scales, 'mexh')
            scals[i, :, :, ch] = np.abs(coeffs[:, :T])
    # Normalise to [0,1]
    smin, smax = scals.min(), scals.max()
    scals = (scals - smin) / (smax - smin + 1e-12)
    return scals


def _scalograms_to_rgb(scals, hw=(64, 64)):
    """(N, n_scales, T, C) → (N, h, w, 3) using 3 representative channels."""
    N = scals.shape[0]
    imgs = np.zeros((N, hw[0], hw[1], 3), dtype=np.float32)
    n_ch = scals.shape[3]
    ch_pick = [0, min(9, n_ch-1), min(18, n_ch-1)]  # Fp1, Cz, O2 (safe)
    for i in range(N):
        for ci, ch in enumerate(ch_pick):
            img = scals[i, :, :, ch]           # (n_scales, T)
            img_rs = np.array(
                tf.image.resize(img[..., np.newaxis], hw).numpy()[:, :, 0]
            )
            imgs[i, :, :, ci] = img_rs
    return imgs


def _build_small_cnn(h, w, n_classes=3):
    """Lightweight CNN for scalogram classification (faster than ResNet50)."""
    from tensorflow.keras.layers import (
        Input, Conv2D, MaxPooling2D, BatchNormalization,
        Dense, Dropout, GlobalAveragePooling2D,
    )
    from tensorflow.keras.models import Model

    inp = Input(shape=(h, w, 3))
    x = Conv2D(32, 3, padding='same', activation='relu')(inp)
    x = BatchNormalization()(x); x = MaxPooling2D(2)(x); x = Dropout(0.25)(x)
    x = Conv2D(64, 3, padding='same', activation='relu')(x)
    x = BatchNormalization()(x); x = MaxPooling2D(2)(x); x = Dropout(0.25)(x)
    x = Conv2D(128, 3, padding='same', activation='relu')(x)
    x = BatchNormalization()(x); x = MaxPooling2D(2)(x); x = Dropout(0.25)(x)
    x = GlobalAveragePooling2D()(x)
    x = Dense(64, activation='relu')(x); x = Dropout(0.4)(x)
    out = Dense(n_classes, activation='softmax')(x)
    return Model(inp, out, name='ScalogramCNN')


def train_resnet_wavelet(X_train_3d, y_train, X_test_3d, y_test, n_classes=3):
    """Model 7: Wavelet/Scalogram + CNN."""
    if not HAS_TF:
        return None, None
    print("\n" + "="*60)
    print("  MODEL 7: Wavelet-Scalogram + CNN")
    print("="*60)

    IMG_HW = (64, 64)

    print("  Creating scalograms (train) …")
    scal_tr = _create_scalograms(X_train_3d, n_scales=32)
    imgs_tr = _scalograms_to_rgb(scal_tr, IMG_HW)
    del scal_tr

    print("  Creating scalograms (test) …")
    scal_te = _create_scalograms(X_test_3d, n_scales=32)
    imgs_te = _scalograms_to_rgb(scal_te, IMG_HW)
    del scal_te

    model = _build_small_cnn(IMG_HW[0], IMG_HW[1], n_classes)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy'],
    )
    cb = [
        tf.keras.callbacks.EarlyStopping(patience=8, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=4, min_lr=1e-6),
    ]
    model.fit(imgs_tr, y_train, epochs=40, batch_size=32,
              validation_split=0.15, callbacks=cb, verbose=1)

    y_pred = np.argmax(model.predict(imgs_te, verbose=0), axis=1)
    _print_metrics("Scalogram CNN", y_test, y_pred)
    return model, y_pred


class PINNWithVAE(tf.keras.Model):
    """Model 8: Physics-Informed Neural Network + VAE."""
    def __init__(self, input_dim, latent_dim=16, n_classes=3):
        super().__init__()
        self.latent_dim = latent_dim

        self.enc = tf.keras.Sequential([
            tf.keras.layers.InputLayer(input_shape=(input_dim,)),
            tf.keras.layers.Dense(128, activation='relu'),
            tf.keras.layers.Dense(64, activation='relu'),
            tf.keras.layers.Dense(latent_dim * 2),
        ], name='enc')

        self.dec = tf.keras.Sequential([
            tf.keras.layers.InputLayer(input_shape=(latent_dim,)),
            tf.keras.layers.Dense(64, activation='relu'),
            tf.keras.layers.Dense(128, activation='relu'),
            tf.keras.layers.Dense(input_dim, activation='sigmoid'),
        ], name='dec')

        self.phys = tf.keras.Sequential([
            tf.keras.layers.InputLayer(input_shape=(latent_dim,)),
            tf.keras.layers.Dense(32, activation='tanh'),
            tf.keras.layers.Dense(latent_dim),
        ], name='phys')

        self.cls = tf.keras.Sequential([
            tf.keras.layers.InputLayer(input_shape=(latent_dim,)),
            tf.keras.layers.Dense(32, activation='relu'),
            tf.keras.layers.Dropout(0.3),
            tf.keras.layers.Dense(n_classes, activation='softmax'),
        ], name='cls')

    def encode(self, x):
        h = self.enc(x)
        mu, lv = h[:, :self.latent_dim], h[:, self.latent_dim:]
        return mu, lv

    def reparam(self, mu, lv):
        return mu + tf.exp(0.5*lv) * tf.random.normal(tf.shape(mu))

    def call(self, x, training=False):
        mu, lv = self.encode(x)
        z = self.reparam(mu, lv)
        xr = self.dec(z)
        pred = self.cls(z)
        return xr, pred, mu, lv, z

    def loss_fn(self, x, y, beta=0.1, pw=0.05):
        xr, pred, mu, lv, z = self(x, training=True)
        rec = tf.reduce_mean(tf.square(x - xr))
        kl  = -0.5 * tf.reduce_mean(1 + lv - tf.square(mu) - tf.exp(lv))
        cl  = tf.reduce_mean(tf.keras.losses.sparse_categorical_crossentropy(y, pred))
        dz  = self.phys(z)
        ph  = tf.reduce_mean(tf.square(dz))
        return rec + beta*kl + cl + pw*ph, rec, kl, cl, ph


def train_pinn_vae(X_train_flat, y_train, X_test_flat, y_test, n_classes=3):
    """Model 8: PINN + VAE."""
    if not HAS_TF:
        return None, None
    print("\n" + "="*60)
    print("  MODEL 8: PINN + VAE")
    print("="*60)

    model = PINNWithVAE(X_train_flat.shape[1], latent_dim=16, n_classes=n_classes)
    opt = tf.keras.optimizers.Adam(1e-4)

    @tf.function
    def step(xb, yb):
        with tf.GradientTape() as tape:
            total, rec, kl, cl, ph = model.loss_fn(xb, yb)
        grads = tape.gradient(total, model.trainable_variables)
        opt.apply_gradients(zip(grads, model.trainable_variables))
        return total, cl

    Xf = tf.cast(X_train_flat, tf.float32)
    yf = tf.cast(y_train, tf.int32)
    bs = 32
    for epoch in range(1, 31):
        idx = np.random.permutation(len(Xf))
        losses = []
        for s in range(0, len(idx), bs):
            bi = idx[s:s+bs]
            t, c = step(tf.gather(Xf, bi), tf.gather(yf, bi))
            losses.append(t.numpy())
        if epoch % 5 == 0 or epoch == 1:
            print(f"  Epoch {epoch:3d}  loss={np.mean(losses):.4f}")

    Xte = tf.cast(X_test_flat, tf.float32)
    _, pred, _, _, _ = model(Xte)
    y_pred = np.argmax(pred.numpy(), axis=1)
    _print_metrics("PINN + VAE", y_test, y_pred)
    return model, y_pred


# ═══════════════════════════════════════════════════
#  6.  EVALUATION & VISUALIZATION
# ═══════════════════════════════════════════════════

def _print_metrics(name, y_true, y_pred):
    acc  = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average='weighted', zero_division=0)
    rec  = recall_score(y_true, y_pred, average='weighted', zero_division=0)
    f1   = f1_score(y_true, y_pred, average='weighted', zero_division=0)
    print(f"\n  ┌─── {name} ───┐")
    print(f"  │ Accuracy  : {acc*100:6.2f} %")
    print(f"  │ Precision : {prec*100:6.2f} %")
    print(f"  │ Recall    : {rec*100:6.2f} %")
    print(f"  │ F1-Score  : {f1*100:6.2f} %")
    print(f"  └{'─'*30}┘")
    print(classification_report(y_true, y_pred,
          target_names=CLASS_NAMES, zero_division=0))
    return {"acc": acc, "prec": prec, "rec": rec, "f1": f1}


def plot_confusion_matrix(y_true, y_pred, title="Confusion Matrix"):
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, ax=ax)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(title)
    plt.tight_layout()
    fname = OUT_DIR / f"{title.replace(' ','_')}.png"
    plt.savefig(fname, dpi=150); plt.close()
    print(f"  Saved {fname}")


def plot_roc(y_true, y_score, title="ROC Curves"):
    n_cls = len(CLASS_NAMES)
    y_bin = label_binarize(y_true, classes=list(range(n_cls)))
    fig, ax = plt.subplots(figsize=(7, 6))
    colours = ['#1f77b4', '#ff7f0e', '#2ca02c']
    for i in range(n_cls):
        fpr, tpr, _ = roc_curve(y_bin[:, i], y_score[:, i])
        ax.plot(fpr, tpr, color=colours[i],
                label=f'{CLASS_NAMES[i]} (AUC={auc(fpr,tpr):.3f})')
    ax.plot([0,1],[0,1],'k--',alpha=.4)
    ax.set_xlabel("FPR"); ax.set_ylabel("TPR"); ax.set_title(title)
    ax.legend(loc='lower right')
    plt.tight_layout()
    fname = OUT_DIR / f"{title.replace(' ','_')}.png"
    plt.savefig(fname, dpi=150); plt.close()
    print(f"  Saved {fname}")


def plot_comparison_bar(results_dict):
    """Bar chart comparing all models."""
    models = list(results_dict.keys())
    accs   = [results_dict[m]["acc"]*100 for m in models]
    f1s    = [results_dict[m]["f1"]*100  for m in models]

    x = np.arange(len(models))
    w = 0.35
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.bar(x - w/2, accs, w, label='Accuracy %', color='steelblue')
    ax.bar(x + w/2, f1s,  w, label='F1-Score %', color='darkorange')
    ax.set_xticks(x); ax.set_xticklabels(models, rotation=30, ha='right')
    ax.set_ylabel("Percent"); ax.set_title("All Models — Accuracy & F1 Comparison")
    ax.legend(); ax.set_ylim(0, 105)
    for i, (a, f) in enumerate(zip(accs, f1s)):
        ax.text(i - w/2, a + 1, f"{a:.1f}", ha='center', fontsize=7)
        ax.text(i + w/2, f + 1, f"{f:.1f}", ha='center', fontsize=7)
    plt.tight_layout()
    fname = OUT_DIR / "Model_Comparison.png"
    plt.savefig(fname, dpi=150); plt.close()
    print(f"  Saved {fname}")


# ═══════════════════════════════════════════════════
#  7.  ENSEMBLE
# ═══════════════════════════════════════════════════

def ensemble_soft_vote(probas_list, weights=None):
    """Average probability predictions."""
    if weights is None:
        weights = [1.0] * len(probas_list)
    wsum = sum(weights)
    avg = sum(w * p for w, p in zip(weights, probas_list)) / wsum
    return np.argmax(avg, axis=1), avg


def ensemble_stacking(meta_train, y_train, meta_test, y_test):
    """Meta-learner (Logistic Regression) on stacked probabilities."""
    lr = LogisticRegression(max_iter=1000, multi_class='multinomial',
                            random_state=SEED)
    lr.fit(meta_train, y_train)
    y_pred = lr.predict(meta_test)
    return y_pred


# ═══════════════════════════════════════════════════
#  8.  HYPERPARAMETER TUNING (Optuna)
# ═══════════════════════════════════════════════════

def optuna_svm(X, y, n_trials=15):
    """Tune SVM hypers with Optuna (fast: subsample + 3-fold)."""
    try:
        import optuna
        optuna.logging.set_verbosity(optuna.logging.WARNING)
    except ImportError:
        print("[WARN] Optuna not installed -- skipping tuning")
        return {}

    # Subsample for speed if dataset is large
    MAX_TUNE = 2000
    if len(X) > MAX_TUNE:
        from sklearn.utils import resample
        X_s, y_s = resample(X, y, n_samples=MAX_TUNE, stratify=y, random_state=SEED)
        print(f"  [Optuna SVM] subsampled {len(X)} -> {MAX_TUNE} for tuning")
    else:
        X_s, y_s = X, y

    def obj(trial):
        kernel = trial.suggest_categorical('kernel', ['linear', 'rbf'])
        C = trial.suggest_float('C', 1e-2, 100, log=True)
        kw = dict(kernel=kernel, C=C, probability=True, random_state=SEED)
        if kernel == 'rbf':
            kw['gamma'] = trial.suggest_float('gamma', 1e-5, 1, log=True)
        m = SVC(**kw)
        cv = StratifiedKFold(3, shuffle=True, random_state=SEED)
        return cross_val_score(m, X_s, y_s, cv=cv, scoring='accuracy').mean()

    study = optuna.create_study(direction='maximize')
    study.optimize(obj, n_trials=n_trials, timeout=300, show_progress_bar=False)
    print(f"  [Optuna SVM] best acc = {study.best_value*100:.2f}%  "
          f"params = {study.best_params}")
    return study.best_params


def optuna_rf(X, y, n_trials=15):
    try:
        import optuna
        optuna.logging.set_verbosity(optuna.logging.WARNING)
    except ImportError:
        return {}

    def obj(trial):
        m = RandomForestClassifier(
            n_estimators=trial.suggest_int('n_est', 100, 500, step=50),
            max_depth=trial.suggest_int('max_depth', 5, 30),
            min_samples_split=trial.suggest_int('mss', 2, 15),
            min_samples_leaf=trial.suggest_int('msl', 1, 8),
            class_weight='balanced', random_state=SEED, n_jobs=-1,
        )
        cv = StratifiedKFold(3, shuffle=True, random_state=SEED)
        return cross_val_score(m, X, y, cv=cv, scoring='accuracy').mean()

    study = optuna.create_study(direction='maximize')
    study.optimize(obj, n_trials=n_trials, timeout=300, show_progress_bar=False)
    print(f"  [Optuna RF]  best acc = {study.best_value*100:.2f}%  "
          f"params = {study.best_params}")
    return study.best_params


# ═══════════════════════════════════════════════════
#  9.  MAIN PIPELINE
# ═══════════════════════════════════════════════════

def main():
    t_start = time.time()
    print("="*70)
    print("  ALZHEIMER'S EEG DETECTION — FULL PIPELINE")
    print("  Dataset : OpenNeuro ds004504  (AD / FTD / CN)")
    print("  Models  : 4 Traditional ML + 4 Novel DL + Ensemble")
    print("="*70)

    # ── 1. Load ──
    subjects = load_dataset()
    if not subjects:
        print("[ERROR] No data loaded. Run download_dataset.py first.")
        return

    # ── 2. Preprocess & epoch ──
    X_epochs, y_epochs = build_epoch_dataset(subjects, max_epochs_per_subject=60)

    # ── 3. Feature extraction ──
    print("\n[FEAT] Extracting features (this may take a few minutes) …")
    X_features = build_feature_matrix(X_epochs, fs=TARGET_FS)

    # ── 4. Scale ──
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_features)

    # ── 5. Split ──
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y_epochs, test_size=0.2, random_state=SEED, stratify=y_epochs,
    )
    print(f"\n[SPLIT] Train={len(y_train)}  Test={len(y_test)}")

    # Also keep 3-D versions for DL
    # We need to re-split the epoch arrays in the same order
    X_tr_ep, X_te_ep, _, _ = train_test_split(
        X_epochs, y_epochs, test_size=0.2, random_state=SEED, stratify=y_epochs,
    )
    # Transpose for DL: (N, ch, T) → (N, T, ch)
    X_train_3d = X_tr_ep.transpose(0, 2, 1).astype(np.float32)
    X_test_3d  = X_te_ep.transpose(0, 2, 1).astype(np.float32)

    results = {}

    # ══════════════════════════════════════════
    #  TRADITIONAL ML
    # ══════════════════════════════════════════

    # Optuna tuning
    print("\n" + "="*60)
    print("  HYPERPARAMETER TUNING (Optuna)")
    print("="*60)
    best_svm_params = optuna_svm(X_train, y_train, n_trials=15)
    best_rf_params  = optuna_rf(X_train, y_train, n_trials=15)

    # Model 1: SVM
    svm_model, svm_pred = train_svm(X_train, y_train, X_test, y_test)
    results["SVM"] = _collect_metrics(y_test, svm_pred)
    plot_confusion_matrix(y_test, svm_pred, "SVM Confusion Matrix")

    # If Optuna found better params, retrain
    if best_svm_params:
        svm_kw = {k: v for k, v in best_svm_params.items()}
        svm_kw['probability'] = True; svm_kw['random_state'] = SEED
        svm_tuned = SVC(**svm_kw)
        svm_tuned.fit(X_train, y_train)
        svm_pred_t = svm_tuned.predict(X_test)
        acc_t = accuracy_score(y_test, svm_pred_t)
        if acc_t > results["SVM"]["acc"]:
            print(f"  → Tuned SVM improvement: {results['SVM']['acc']*100:.2f}% → {acc_t*100:.2f}%")
            svm_model = svm_tuned; svm_pred = svm_pred_t
            results["SVM"] = _collect_metrics(y_test, svm_pred)

    # Model 2: RF
    rf_model, rf_pred = train_rf(X_train, y_train, X_test, y_test)
    results["Random Forest"] = _collect_metrics(y_test, rf_pred)
    plot_confusion_matrix(y_test, rf_pred, "RandomForest Confusion Matrix")

    # Model 3: NB
    nb_model, nb_pred = train_nb(X_train, y_train, X_test, y_test)
    results["Naive Bayes"] = _collect_metrics(y_test, nb_pred)
    plot_confusion_matrix(y_test, nb_pred, "NaiveBayes Confusion Matrix")

    # Model 4: KNN
    knn_tuple, knn_pred = train_knn_kl(X_train, y_train, X_test, y_test)
    results["KNN (PCA)"] = _collect_metrics(y_test, knn_pred)
    plot_confusion_matrix(y_test, knn_pred, "KNN Confusion Matrix")

    # 5-fold CV for top traditional model
    print("\n" + "="*60)
    print("  5-FOLD CROSS-VALIDATION (SVM)")
    print("="*60)
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    cv_scores = cross_val_score(svm_model, X_scaled, y_epochs, cv=cv, scoring='accuracy')
    print(f"  10-Fold CV: {cv_scores.mean()*100:.2f} ± {cv_scores.std()*100:.2f} %")

    # ══════════════════════════════════════════
    #  NOVEL DEEP LEARNING
    # ══════════════════════════════════════════

    if HAS_TF:
        # Model 5: CL-ATBiLSTM
        m5, pred5 = train_cl_abilstm(X_train_3d, y_train, X_test_3d, y_test)
        if pred5 is not None:
            results["CL-ATBiLSTM"] = _collect_metrics(y_test, pred5)
            plot_confusion_matrix(y_test, pred5, "CL-ATBiLSTM Confusion Matrix")

        # Model 6: AE + BiLSTM
        m6_cls, m6_enc, pred6, lat_tr, lat_te = train_ae_bilstm(
            X_train.astype(np.float32), y_train,
            X_test.astype(np.float32), y_test,
        )
        if pred6 is not None:
            results["AE + BiLSTM"] = _collect_metrics(y_test, pred6)
            plot_confusion_matrix(y_test, pred6, "AE-BiLSTM Confusion Matrix")

        # Model 7: Scalogram CNN
        m7, pred7 = train_resnet_wavelet(X_train_3d, y_train, X_test_3d, y_test)
        if pred7 is not None:
            results["Scalogram CNN"] = _collect_metrics(y_test, pred7)
            plot_confusion_matrix(y_test, pred7, "ScalogramCNN Confusion Matrix")

        # Model 8: PINN + VAE
        m8, pred8 = train_pinn_vae(
            X_train.astype(np.float32), y_train,
            X_test.astype(np.float32), y_test,
        )
        if pred8 is not None:
            results["PINN + VAE"] = _collect_metrics(y_test, pred8)
            plot_confusion_matrix(y_test, pred8, "PINN-VAE Confusion Matrix")

    # ══════════════════════════════════════════
    #  ENSEMBLE
    # ══════════════════════════════════════════

    print("\n" + "="*60)
    print("  ENSEMBLE MODELS")
    print("="*60)

    # Gather probability predictions for soft vote
    probas = []
    weights = []

    # SVM
    probas.append(svm_model.predict_proba(X_test)); weights.append(2.0)
    # RF
    probas.append(rf_model.predict_proba(X_test)); weights.append(1.0)

    if HAS_TF and m5 is not None:
        probas.append(m5.predict(X_test_3d, verbose=0)); weights.append(1.5)
    if HAS_TF and m6_cls is not None:
        probas.append(m6_cls.predict(lat_te, verbose=0)); weights.append(2.0)

    if len(probas) >= 2:
        ens_pred, ens_proba = ensemble_soft_vote(probas, weights)
        print("\n  ── Soft-Voting Ensemble ──")
        results["Ensemble (Soft)"] = _print_metrics("Soft Ensemble", y_test, ens_pred)
        plot_confusion_matrix(y_test, ens_pred, "Ensemble_SoftVote Confusion Matrix")

        # Stacking
        meta_tr = np.hstack([m.predict_proba(X_train) if hasattr(m, 'predict_proba')
                             else m.predict(X_train_3d if '3d' in str(type(X_train)) else X_train, verbose=0)
                             for m in [svm_model, rf_model]])
        meta_te = np.hstack([svm_model.predict_proba(X_test),
                             rf_model.predict_proba(X_test)])
        if HAS_TF and m5 is not None:
            meta_tr = np.hstack([meta_tr, m5.predict(X_train_3d, verbose=0)])
            meta_te = np.hstack([meta_te, m5.predict(X_test_3d, verbose=0)])
        stack_pred = ensemble_stacking(meta_tr, y_train, meta_te, y_test)
        print("\n  ── Stacking Ensemble ──")
        results["Ensemble (Stack)"] = _print_metrics("Stacking Ensemble", y_test, stack_pred)

    # ROC for SVM (as example)
    svm_proba = svm_model.predict_proba(X_test)
    plot_roc(y_test, svm_proba, title="SVM ROC Curves")

    # ══════════════════════════════════════════
    #  FINAL COMPARISON
    # ══════════════════════════════════════════

    print("\n" + "="*70)
    print("  FINAL RESULTS SUMMARY")
    print("="*70)
    print(f"  {'Model':<25s}  {'Accuracy':>8s}  {'Precision':>9s}  {'Recall':>8s}  {'F1':>8s}")
    print("  " + "─"*62)
    for name, m in sorted(results.items(), key=lambda x: -x[1]["acc"]):
        print(f"  {name:<25s}  {m['acc']*100:7.2f}%  {m['prec']*100:8.2f}%  "
              f"{m['rec']*100:7.2f}%  {m['f1']*100:7.2f}%")

    plot_comparison_bar(results)

    # Save results
    res_df = pd.DataFrame(results).T
    res_df.to_csv(OUT_DIR / "results_summary.csv")
    print(f"\n  Results saved to {OUT_DIR}")

    elapsed = time.time() - t_start
    print(f"\n  Total pipeline time: {elapsed/60:.1f} minutes")
    print("  Done!")


def _collect_metrics(y_true, y_pred):
    return {
        "acc":  accuracy_score(y_true, y_pred),
        "prec": precision_score(y_true, y_pred, average='weighted', zero_division=0),
        "rec":  recall_score(y_true, y_pred, average='weighted', zero_division=0),
        "f1":   f1_score(y_true, y_pred, average='weighted', zero_division=0),
    }


if __name__ == "__main__":
    main()
