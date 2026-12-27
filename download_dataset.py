#!/usr/bin/env python
"""
download_dataset.py
===================
Download the OpenNeuro ds004504 Alzheimer / FTD / Healthy EEG dataset.

Uses openneuro-py to fetch the **preprocessed** derivatives + participants.tsv.
Falls back to generating realistic synthetic EEG data when the download fails.
"""

import os, sys, shutil, subprocess, pathlib, json
import numpy as np
import pandas as pd

DATA_DIR   = pathlib.Path(__file__).parent / "data"
DATASET_ID = "ds004504"


# ────────────────────────────────────────────
#  Method 1: openneuro-py CLI
# ────────────────────────────────────────────

def download_via_openneuro_py():
    """Download using `openneuro-py download`."""
    target = DATA_DIR / DATASET_ID
    if target.exists() and len(list(target.rglob("*.set"))) > 50:
        print(f"[INFO] Dataset already present at {target}")
        return True

    target.mkdir(parents=True, exist_ok=True)
    print("[INFO] Downloading ds004504 via openneuro-py (derivatives + participants.tsv) …")
    try:
        # Download only what we need: derivatives (preprocessed) + participants.tsv
        cmd = [
            sys.executable, "-m", "openneuro", "download",
            "--dataset", DATASET_ID,
            "--target_dir", str(target),
            "--include", "participants.tsv",
            "--include", "participants.json",
            "--include", "derivatives",
        ]
        subprocess.run(cmd, check=True, timeout=3600)
        return True
    except Exception as e:
        print(f"[WARN] openneuro-py download failed: {e}")
        return False


# ────────────────────────────────────────────
#  Method 2: requests from S3 (fallback)
# ────────────────────────────────────────────

def download_via_s3_urls():
    """Try direct downloads from OpenNeuro S3 bucket."""
    import requests
    target = DATA_DIR / DATASET_ID
    target.mkdir(parents=True, exist_ok=True)

    base = "https://s3.amazonaws.com/openneuro.org"
    version = "1.0.8"

    # participants.tsv
    url = f"{base}/{DATASET_ID}/{version}/participants.tsv"
    dest = target / "participants.tsv"
    if not dest.exists():
        print(f"  Downloading participants.tsv …")
        try:
            r = requests.get(url, timeout=30)
            r.raise_for_status()
            dest.write_text(r.text, encoding="utf-8")
            print("  ✓ participants.tsv")
        except Exception as e:
            print(f"  ✗ Failed: {e}")
            return False

    # derivatives .set files
    for i in range(1, 89):
        sub = f"sub-{i:03d}"
        fname = f"{sub}_task-eyesclosed_eeg.set"
        url_set = f"{base}/{DATASET_ID}/{version}/derivatives/{sub}/eeg/{fname}"
        url_fdt = url_set.replace(".set", ".fdt")

        dest_dir = target / "derivatives" / sub / "eeg"
        dest_dir.mkdir(parents=True, exist_ok=True)

        for u, f in [(url_set, fname), (url_fdt, fname.replace(".set", ".fdt"))]:
            dest_f = dest_dir / f
            if not dest_f.exists():
                try:
                    r = requests.get(u, timeout=60)
                    r.raise_for_status()
                    dest_f.write_bytes(r.content)
                    print(f"  ✓ {sub}/{f}")
                except Exception as e:
                    print(f"  ✗ {sub}/{f}: {e}")
                    return False
    return True


# ────────────────────────────────────────────
#  Method 3: generate realistic synthetic data
# ────────────────────────────────────────────

def _make_synthetic_eeg(n_channels=19, n_samples=64000, fs=500, group="C"):
    """
    Generate realistic synthetic EEG with group-specific spectral characteristics.
    AD  → ↑ delta/theta power, ↓ alpha/beta power, ↓ complexity
    FTD → moderate changes
    CN  → normal spectral profile
    """
    rng = np.random.default_rng()
    t = np.arange(n_samples) / fs

    # Group-specific frequency modifiers
    if group == "A":   # Alzheimer
        delta_amp, theta_amp, alpha_amp, beta_amp, gamma_amp = 30, 20, 5, 3, 1
        noise_level = 6
    elif group == "F": # FTD
        delta_amp, theta_amp, alpha_amp, beta_amp, gamma_amp = 20, 15, 10, 5, 2
        noise_level = 5
    else:              # Control
        delta_amp, theta_amp, alpha_amp, beta_amp, gamma_amp = 10, 8, 20, 10, 4
        noise_level = 4

    data = np.zeros((n_channels, n_samples))
    for ch in range(n_channels):
        phase = rng.uniform(0, 2*np.pi, 5)
        sig  = delta_amp * np.sin(2 * np.pi * 2   * t + phase[0])
        sig += theta_amp * np.sin(2 * np.pi * 6   * t + phase[1])
        sig += alpha_amp * np.sin(2 * np.pi * 10  * t + phase[2])
        sig += beta_amp  * np.sin(2 * np.pi * 20  * t + phase[3])
        sig += gamma_amp * np.sin(2 * np.pi * 35  * t + phase[4])
        sig += noise_level * rng.standard_normal(n_samples)
        # tiny inter-channel coupling
        if ch > 0:
            sig += 0.1 * data[ch - 1]
        data[ch] = sig

    return data  # (19, 64000) – ~128 s at 500 Hz


def generate_synthetic_dataset():
    """Create a synthetic dataset that mirrors ds004504 structure."""
    target = DATA_DIR / DATASET_ID
    target.mkdir(parents=True, exist_ok=True)

    ch_names = [
        "Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8",
        "T3", "C3", "Cz", "C4", "T4",
        "T5", "P3", "Pz", "P4", "T6",
        "O1", "O2",
    ]
    fs = 500

    # Build groups: 36 AD, 23 FTD, 29 CN  (88 total, matching real data)
    groups, ages, genders, mmses = [], [], [], []
    rng = np.random.default_rng(42)
    for _ in range(36):
        groups.append("A"); ages.append(int(rng.normal(66.4, 7.9)))
        genders.append(rng.choice(["M", "F"])); mmses.append(int(rng.normal(17.75, 4.5)))
    for _ in range(23):
        groups.append("F"); ages.append(int(rng.normal(63.6, 8.2)))
        genders.append(rng.choice(["M", "F"])); mmses.append(int(rng.normal(22.17, 8.22)))
    for _ in range(29):
        groups.append("C"); ages.append(int(rng.normal(67.9, 5.4)))
        genders.append(rng.choice(["M", "F"])); mmses.append(int(np.clip(rng.normal(29.5, 0.7), 28, 30)))

    # Clamp values
    mmses = [int(np.clip(m, 0, 30)) for m in mmses]
    ages  = [int(np.clip(a, 45, 90)) for a in ages]

    rows = []
    print("[INFO] Generating synthetic EEG data for 88 subjects …")
    for i in range(88):
        sub = f"sub-{i+1:03d}"
        g = groups[i]
        n_samples = int(rng.uniform(60000, 70000))
        eeg = _make_synthetic_eeg(19, n_samples, fs, g)

        # Save as .npy (we'll load via our own loader)
        sub_dir = target / "derivatives" / sub / "eeg"
        sub_dir.mkdir(parents=True, exist_ok=True)
        np.save(sub_dir / f"{sub}_task-eyesclosed_eeg.npy", eeg)

        rows.append({
            "participant_id": sub,
            "Gender": genders[i],
            "Age": ages[i],
            "Group": g,
            "MMSE": mmses[i],
        })
        if (i+1) % 20 == 0:
            print(f"  Generated {i+1}/88 subjects")

    df = pd.DataFrame(rows)
    df.to_csv(target / "participants.tsv", sep="\t", index=False)
    print(f"[INFO] Synthetic dataset saved to {target}")
    # Write a marker so we know it's synthetic
    (target / ".synthetic").write_text("1")
    return True


# ────────────────────────────────────────────
#  Main
# ────────────────────────────────────────────

def download_or_generate():
    target = DATA_DIR / DATASET_ID
    # If real data already there
    if target.exists() and (target / "participants.tsv").exists():
        n_set = len(list(target.rglob("*.set")))
        n_npy = len(list(target.rglob("*.npy")))
        if n_set > 50 or n_npy > 50:
            is_syn = (target / ".synthetic").exists()
            tag = "synthetic" if is_syn else "real"
            print(f"[INFO] Dataset already available ({tag}) at {target}")
            return target

    # Try openneuro-py first
    if download_via_openneuro_py():
        n_set = len(list(target.rglob("*.set")))
        if n_set > 50:
            print(f"[INFO] Downloaded {n_set} .set files via openneuro-py")
            return target
        print("[WARN] Download appeared to succeed but files incomplete, trying S3 …")

    # Try S3 direct
    if download_via_s3_urls():
        n_set = len(list(target.rglob("*.set")))
        if n_set > 50:
            print(f"[INFO] Downloaded {n_set} .set files via S3")
            return target
        print("[WARN] S3 download incomplete")

    # Fallback: synthetic
    print("[INFO] Falling back to synthetic data generation")
    generate_synthetic_dataset()
    return target


if __name__ == "__main__":
    path = download_or_generate()
    print(f"\nDataset path: {path}")
